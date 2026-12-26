# MegaMoEGrad 反向调度流水

目标是缩短输入可读到最后一个计算 rank 收齐分发数据的时间。**反向直接复用同一微批次正向保存的 metadata**。以下用 S 表示原 token 所在的源 rank，E 表示专家计算 rank，W 表示权重持有 rank。W22 对应原图 A3 的 W2 分片，W11 对应 A4 的 W1 分片。

| 任务 | 访存方式 | 发起方和操作 | 数据流向 |
| --- | --- | --- | --- |
| A12 Dispatch(X, dO) | **读远端 GET** | E 从 S 的 GM 读取同一块的 D、XH 和两组 scale | S → E |
| A7 Combine(dX) | **写远端 PUT** | E 将每条有效路由的 dX 分块写到 S 的独立归并槽 | E → S |
| A34 权重下发（A3 + A4） | **写远端 PUT** | W 将同一专家的 W1、W2、W1_scale、W2_scale 合并写入 E 的 symbuffer | W → E |
| A68 权重梯度回传（A6 + A8） | **写远端 PUT** | E 合并回传 dW22、dW11，W 分别归约两组梯度 | E → W |

GET 和 PUT 表示数据访问方向。就绪通知、读完确认和额度返还走独立的控制通路。同 rank 的分支直接使用本地数据并发布相同的就绪事件。

本文是调度设计。现有每核就绪队列可用于验证本地依赖，跨 rank 的读写、完成通知和可见性保证由设备通信后端提供。

## 1. 复用正向 metadata，合并分发 X 和 dO

正向保存只读的路由与专家分配信息，反向从对应的正向上下文直接引用，直到最后一个消费者完成。反向不重新分桶、排序、统计 token、计算路由前缀和或交换各 rank 的计数与落点。微批次交错执行时，每次反向绑定各自的正向上下文。

| 任务 | 直接复用的正向信息 | 反向用途 |
| --- | --- | --- |
| A12 合并分发 | 各 rank 的收发范围、有效行数、源端排列和专家内行号 | S 上的 F1、F2 按同一排列写入本地 GM，E 按原行号读取并落位，与已保存的 O1、P 对齐。空范围直接跳过 |
| A34 权重下发 | 正向保存的 `planned_input` 及副本槽映射 | W 将 W22、W11 合并写入 E 的副本槽。本地原始专家直接使用已有权重 |
| A5、A7 回传 | 专家行到源 rank、原 token、TopK 槽的逆映射和有效路由 | dP 写回原 TopK 槽，dX 按原 token 汇合有效贡献 |
| A68 权重梯度回传 | 同一份副本槽映射和每个逻辑专家的实际贡献者集合 | E 沿 A34 的反方向将 dW22、dW11 合并回传至 W，按逻辑专家归约 |

复用的是逻辑行号和映射。反向用本次缓冲区基址和布局定位数据，独立维护就绪位、完成计数、槽代次和可写额度。正向的完成标记不能当作反向数据已就绪的依据。

### 负载均衡计划 planned_input

正向决定哪些路由由原始专家执行、哪些交给副本。**权重分配表采用 MoonEP 的 `MoonEPCommPlan.experts_to_copy`，执行编号采用 MegaMoE FlexBal W8A8 的固定归属规则。** 权重归属保持不变，负载均衡只改变路由的执行位置。

定义 `R` 为 EP 组的 rank 数，`G` 为全局路由专家数，`L = G / R` 为每个 rank 的原始专家数。这里要求 `G % R == 0`，共享专家不参与编号。下文用 `d` 表示计算 rank E 的组内编号，用 `w` 表示权重持有 rank W 的组内编号。

| 项目 | 约定 |
| --- | --- |
| 计划字段 | `planned_input = plan.experts_to_copy`，连续、行主序的 `int32[R, L]`，步长为 `(L, 1)`，共 `4 * R * L` 字节 |
| 行、列 | `planned_input[d, j]` 对应计算 rank `d` 的第 `j` 个副本槽，线性下标为 `d * L + j` |
| 元素值 | `-1` 表示空槽，其他值为全局逻辑专家号 `g ∈ [0, G)`。原始专家由 rank 隐式确定，不写入副本表 |
| 输入约束 | 同一行内有效 `g` 不能重复，也不能归属当前 rank。不同 rank 可复制同一个 `g`。同一微批次的各参与 rank 使用一致的表和槽序 |

沿用 [正向接口](api.md) 的 `planner_inputs` 参数名。`planned_input` 专指计划中的权重分配表，可直接引用 MoonEP 的该字段。正向完成计划后，将表与执行映射一起保存在 `saved_metadata`。内部规划路径也产生相同格式，关闭副本时表全为 `-1`。反向不再传入或生成这张表。

副本表只描述权重放置。每条路由去哪个槽由正向的路由计划决定。若正向使用 FlexBal 的 `source_quota[s, g, d]`，按源 rank 内 token、TopK 槽的顺序为每个逻辑专家的路由编号，再按各目的 rank 的累计配额选择执行位置。每个 `(s, g)` 的配额之和必须等于实际有效路由数。每条路由恰好执行一次，不能向所有副本广播同一条路由。正向只激活有实际执行行的副本，超出容量时调整正向分配或报错，不能静默截断。

数据结构依据 [MoonEP 计划定义](https://github.com/MoonshotAI/MoonEP/blob/d86fda40329de4002e0cade6817df7b4b5512ee5/moonep/planning.py#L31-L61)、[副本表生成](https://github.com/MoonshotAI/MoonEP/blob/d86fda40329de4002e0cade6817df7b4b5512ee5/moonep/planning.py#L806-L843)和[权重预取接口](https://github.com/MoonshotAI/MoonEP/blob/d86fda40329de4002e0cade6817df7b4b5512ee5/moonep/prefetch.py#L635-L653)。

### 原始专家和副本专家编号

每个 rank 固定保留 `L` 个原始槽和 `L` 个副本槽，物理槽跨度 `stride = 2 * L`。即使部分副本槽为空，跨度也不变。`symbuffer.indices` 保存全局逻辑专家号，正向将每条路由实际选中的物理编号单独保存。

| 执行位置 | rank 内物理槽 slot | 全局物理编号 physical_id | 对应的全局逻辑编号 g |
| --- | --- | --- | --- |
| 原始专家 | `i ∈ [0, L)` | `d * stride + i` | `d * L + i` |
| 副本专家 | `L + j`，其中 `j ∈ [0, L)` | `d * stride + L + j` | `planned_input[d, j]` |

```text
d, slot = divmod(physical_id, 2 * L)                    # 实际执行 rank 与本地槽
g = d * L + slot if slot < L else planned_input[d, slot - L]
if g >= 0:
    w, home_slot = divmod(g, L)                        # 权重归属与原始槽
```

即 `physical_to_logical[d, :L]` 依次为本地原始专家号，`physical_to_logical[d, L:] = planned_input[d, :]`。保留原表中的列序，不因空槽或调度顺序而重排。查到 `-1` 时跳过该槽，禁止据此计算权重地址或等待梯度。编号依据 [FlexBal W8A8 的 BuildReplicaMapSimt](https://github.com/wanhaozhang/DeepEP/blob/162c2abd19694287264ab0023ef6f54592c067ef/experiments/megamoe/csrc/kernels/mega_moe/moonep_rank.cpp#L578-L599) 与 [固定归属参考实现](https://github.com/wanhaozhang/DeepEP/blob/162c2abd19694287264ab0023ef6f54592c067ef/experiments/megamoe/python/deep_ep_experimental/megamoe/balancing_plan.py#L149-L204)。

**示例。** 取 `R = 4`、`G = 8`、`L = 2`，每个 rank 有 4 个物理槽。

| 计算 rank d | planned_input[d] | 物理槽 0、1、2、3 对应的逻辑专家 | 全局物理编号范围 |
| --- | --- | --- | --- |
| 0 | `[-1, -1]` | `[0, 1, -1, -1]` | 0–3 |
| 1 | `[0, 6]` | `[2, 3, 0, 6]` | 4–7 |
| 2 | `[-1, -1]` | `[4, 5, -1, -1]` | 8–11 |
| 3 | `[0, -1]` | `[6, 7, 0, -1]` | 12–15 |

逻辑专家 6 的原始槽为 rank 3 的槽 0，物理编号为 12。它在 rank 1 的副本列为 1，对应槽 3、物理编号 7。A34 将权重从 rank 3 的槽 0 写到 rank 1 的槽 3，A68 将该副本的梯度写回 rank 3 的独立梯度槽。逻辑专家 0 有两个副本，物理编号分别为 6 和 14，最终由 rank 0 归约。

### 正向保存与反向复用

- 正向保存 `planned_input`、各有效路由的 `physical_id` 或等价行映射、各槽有效行数与偏移、逆映射以及按 `g` 组织的贡献者集合。所有引用与微批次绑定，计划缓冲复用前要保留对应版本。
- A12 按正向选定的 `(d, slot)` 读取并落位。A5、A7 按逆映射回到原 token 和 TopK 槽。核间均衡只能调整同一 rank 内的执行核和顺序。
- A34 由 `w` 遍历本地专家对应的有效 `(d, j)`，将权重写到 `d` 的槽 `L+j`。原始槽直接读本地权重。同一份副本权重供多个源 rank 的 token 使用，不按源 rank 重复下发。
- A68 只收集实际有有效行的 `(d, slot)` 贡献。同一逻辑专家可以同时有原始槽与多个副本参与。原始槽零行时不等待本地计算，权重归属和梯度归约仍在 `w`。无任何贡献时按接口的覆盖或累加语义处理。

### A12 由 S 准备数据，E 发起远端读

| 对象 | 约定 |
| --- | --- |
| 任务键 | `(epoch, S, E, chunk, slot_gen)`。chunk 标识正向收发范围内的一段行，S 和 E 按相同规则定位，允许乱序读取 |
| 载荷 | F1 生成 D = QH(dO)，F2 生成 XH = QH(X)，dO 不乘 P。只读 D、XH 和各自的 scale，不重传路由表或 token 索引 |
| 源端发布 | F1、F2 在 S 的同一个 GM 槽内写不同区间。两路数据及 scale 均对远端可见后，S 向 E 发布一次带代次的 `pair_ready`。S 不主动发送载荷 |
| 计算端读取 | E 收到 `pair_ready` 后将一个 A12 加入本核就绪队列。有本地落点和读请求槽时发起 GET。连续布局优先一次读取，分段时所有段共用一个任务 |
| 读完确认 | E 确认所有段本地可读且传输层不再访问源槽后，向 S 返回一次 `read_done`。直接落位时即可发布本地输入就绪，若需展开或转存则等相应行落位再发布 |
| 多路命中 | 保持正向的去重和展开方式。若正向按目的 rank 对 token 去重，E 沿用原映射展开到各专家行。反向不重新去重 |

**启动粒度**先试每块 8 或 16 行，稳态再扫 32 行，实际按 H、scale 和传输开销换算字节。分块只切分正向保存的收发范围，不改变行序。首块和尾块允许不满。量化边界要覆盖完整的 scale 分组。GET 不等 64 行 dX 或 128 行 dW。若正向路由按专家分散，E 用行位图拼 tile，优先读取能补齐一个 tile 的块。

对块 i，S 上的两路数据最早在 `max(t_F1[i], t_F2[i])` 配齐。F1 仍单独唤醒共享专家 C1d。优先让两路 AIV 做同一批行，若只缺 F2，下一次可用的量化资源先补 F2，限制单边领先的块数。分开记录量化配齐、通知可见、GET 提交和读取完成四个时点。

在现有队列上，S 的发布任务订阅同代次的 `D_ready` 和 `XH_ready`。E 的 A12 只订阅 `pair_ready`，读请求槽和本地落点由取任务时的可执行掩码检查。C3、F3、F4 订阅 E 的本地输入就绪事件，不能由源端通知直接触发。

## 2. 1C2V 的职责和队列

每个 AIC、AIV 保留自己的就绪位图。数据生产者只发布事件，队列所有者负责消费事件、扣减依赖和选任务。通信角色按 **rank 内少量 1C2V 组** 分配，组数由能否持续填满链路决定。全核都可以做准备和计算。

| 核组 | AIV0 | AIV1 | AIC |
| --- | --- | --- | --- |
| 通信组 | 按源 rank 选择 A12 GET，按目标 rank 选择 A7、A34、A68 PUT，在独立请求窗口内提交 | 推进读写完成、发布就绪事件、返回读完确认和写额度。空闲时帮忙补缺的量化块 | 承担能直接写 GM 的独立 tile，如一个 dW 累加块。只在输入与输出空间已具备时启动 |
| 计算组 | 启动期优先 F1，稳态处理本半块的 F5、P1 等 | 启动期优先 F2，稳态处理另半块的 F5、P1 等 | 优先能产生下一批回传数据的 C3、C5，交错执行 C4、C6 和共享专家 |

通信组不接要求两路 AIV 立即消费 UB 的长任务，也不借出预留的收发缓冲和事件。若只有一个 1C2V 组，AIV0 负责推进，AIV1 切小块交替做接收与 F1/F2，AIC 先走 GM 输出。双 AIV 都有空槽并且消费时间有界时再启用双 UB。

计算组按 `(expert, 行块, N块)` 分摊工作，优先把新就绪的大专家 tile 分给预计剩余工作量较小的组。空闲组从其他组领取尚未启动的独立 tile，一次只转移一个所有权。已占用 L0C 的 K 累加序列固定在原 AIC，dW 固定输出块的归约所有者，避免跨核搬运半成品。若分割 dW 的 K，必须增加显式局部归约步骤。

## 3. 关键流水与就绪条件

### 每个专家在 symbuffer 中的连续布局

每个专家占用一段连续的 **symbuffer** 空间。W 和 E 使用相同的字段顺序与相对偏移。**四个字段的起始地址均按 512 B 对齐**，每段独立补齐到 512 B 的整数倍。最后一段也补齐，保证下一个专家的起始地址对齐。就绪标记、代次和额度放在独立控制区。

```text
symbuffer 权重区
  expert 0  [ W1 | pad ][ W2 | pad ][ W1_scale | pad ][ W2_scale | pad ]
  expert 1  [ W1 | pad ][ W2 | pad ][ W1_scale | pad ][ W2_scale | pad ]
  ...
```

按实际存储格式取四个字段的有效字节数，包含各自格式要求的内部填充。下面的偏移和长度均以字节为单位，使用 64 位无符号整数，在初始化 symbuffer 时计算并检查边界。

```text
align512(n)  = ((n + 511) // 512) * 512
off.W1       = 0
off.W2       = off.W1       + align512(bytes.W1)
off.W1_scale = off.W2       + align512(bytes.W2)
off.W2_scale = off.W1_scale + align512(bytes.W1_scale)
expert_stride                = off.W2_scale + align512(bytes.W2_scale)

expert_base(rank, slot) = symbuffer_base(rank) + weights_offset + slot * expert_stride
addr(rank, slot, field) = expert_base(rank, slot) + off[field]
```

各 rank 的权重区首地址 `symbuffer_base(rank) + weights_offset` 必须按 512 B 对齐。等规格专家使用固定步长，权重区按这套编号预留 `2 * L * expert_stride` 字节。对于 `g = planned_input[d, j] >= 0`，A34 源基址为 `expert_base(g // L, g % L)`，目标基址为 `expert_base(d, L + j)`。地址使用 rank 内槽号，不能直接以全局 `physical_id` 或副本列号 `j` 作槽号。若专家规格不同，初始化时为各槽保存对齐偏移，副本槽容量须覆盖可放入该槽的专家。反向直接引用正向保存的映射。

例如四段有效大小依次为 16,384、8,192、512、256 B，起始偏移依次为 0、16,384、24,576、25,088 B，专家步长为 25,600 B。最后 256 B 是对齐填充，不参与计算。

### A34 合并下发 W22、W11，A68 合并回传 dW22、dW11

按正向映射中的同一对 W、E 和同一专家，将两组权重组织在同一个传输窗口。每个窗口只分配 **一个 A34 描述符和一个 A68 描述符**。两个方向各自占一个队列位，互不等待。跨不同对端的分片分别进入对应窗口。

| 合并任务 | 22 段 | 11 段 |
| --- | --- | --- |
| A34，W → E | W2 与 W2_scale 的对应分片均在 E 可读后发布 `W22_ready`，配合 D 启动 C3 | W1 与 W1_scale 的对应分片均在 E 可读后发布 `W11_ready`，配合 ZH 启动 C5 |
| A68，E → W | C4 完成本地 K 归约后提交 dW22 段，W 按贡献者归约到 dW22 | C6 完成本地 K 归约后提交 dW11 段，W 按贡献者归约到 dW11 |

**窗口与提交。** 描述符键为 `(epoch, w, d, g, window, direction)`，同时记录正向选定的执行槽 `slot`。窗口内两段各自记录分片范围、源和目标偏移、有效字节数、槽代次与完成状态。两组矩阵形状可以不同，无需按相同 tile 编号一一配对。尾窗缺失的段不计入预期集合。

- A34 传整份专家权重时，四段均就绪且目标整槽可写，优先从 W 的源槽基址向 E 的目标槽基址提交一次连续 PUT，长度为 `expert_stride`。源槽的对齐填充预先清零，传输范围只覆盖该专家，不额外拼包。
- 分片传输时，W11 对应 W1 和 W1_scale 两个区间，W22 对应 W2 和 W2_scale 两个区间。各区间按 `addr + 字段内字节偏移` 定位，共用 A34 描述符。只提交需要的区间，不能跨过中间字段做覆盖式写入。
- A68 使用独立的 FP32 梯度槽，不覆盖 symbuffer 中的权重和 scale。dW22、dW11 同时可发时合并批量提交，源和目标均连续时可合为一次 PUT。
- 只有一段可发时，沿用同一描述符先提交该段。另一段就绪后更新原队列位，不新建任务，也不重发已提交的段。每段可独立提交、完成和归还额度。
- A34 优先保障首批 W22，尽早启动 C3。W11 可与 C3、F5 重叠传输。C4 完成的 dW22 经 FIX 搬到 GM 后即可释放 dW 累加槽供 C6 使用，A68 可同时回传 dW22。两组梯度各自保留 FP32 结果，互不相加。
- 一次物理 PUT 只在整次写入可见后通知相应各段。若整槽写会推迟首个 C3，优先提交首块 W2 及其 W2_scale 的两个区间。调度优先级不改变 symbuffer 的物理布局。整个描述符在全部有效段完成后回收，单段消费者不等整个窗口完成。

### A7 Combine 由 E 发起远端写

1. E 上的 C5 完成一个 dX 分块的 K 归约。FIX 写 GM 后等数据对通信方可见，走 UB 时等两路 AIV 完成各自负责的输出准备。
2. E 按正向逆映射找到 S 及对应的 `(token, TopK 槽, H 分块)`，取得该槽的写额度后发起 PUT。不同专家的贡献写入不同位置，避免多个 rank 并发覆盖同一个 dX。
3. 写入对 S 可见后，有序发布带代次的 `combine_ready`。S 只对首次到达的有效贡献计数。一个 token 的同一 H 分块收齐后本地求和，对应的共享专家结果也就绪时即可执行 V4，无需等其他 token。

### 数据依赖

下面每一行都按数据块或输出 tile 触发。表的行序不代表必须顺序执行。

| 数据就绪 | 立即可调度的任务 | 后继 |
| --- | --- | --- |
| S 上的 dO、X | F1 与 F2 各自在输入可读时启动 | F1 + F2 → 发布 pair_ready → E 提交 A12 GET。F1 → 共享 C1d |
| A12 GET 完成且 D、XH 在 E 落位 | F3、F4 按量化分组的行就绪启动，生成沿 token 轴量化的 DS、XS | F3、F4 不等 A34 |
| A12 的 D 与 A34 的 W22 对应分块可读 | C3 计算 dU | C3 不等 F3、F4 或 W11 |
| 已保存的 O1、P | V1 重算激活 A，U1 计算加权激活并生成 US | V1 只依赖 O1。U1 等 A 和 P。C4 等 US 和 DS，可先于 C3 完成 |
| 对应 dU 区间可读 | F5 读 dU、P、O1 做激活反向并生成 ZH、ZS。P1 读 dU、A 做 dP 局部点积 | F5 与 P1 共用 dU，各自完成后释放读引用。P1 的所需维度归约完成即可 A5 回传 dP |
| F5 的 ZH 与 A34 的 W11 对应分块可读 | C5 计算路由专家 dX | dX 分块输出可见后，E 发起 A7 PUT，S 按有效路由合并 |
| US、DS 或 ZS、XS 的归约片可读 | C4 累加 dW22，C6 累加 dW11 | 每块本地归约完成并写入可供通信读取的 GM 后，置位同一个 A68 任务的对应段。每个局部结果只回传一次 |
| 本地共享分支可运行 | C1d → F6 → C2d，S0 + S1 → C1w，S2 + F6 → C2w | C2d 与同一 token 的 A7 全部有效贡献到齐才做 V4。共享分支无需等待 A12 |

在图示布局下，dX 用 64×256×128，dW 用 128×256×128，顺序为 M×N×K。**token 是 dX 的 M、dW 的 K**。同一块接收数据分别更新两套就绪掩码。尾块依据已知的有效行数补零，不能等待不存在的 token。dW 的单个驻留槽一次只容纳一个 C4 或 C6 输出 tile，优先完成已驻留的归约，避免把两个半成品相互覆盖。

F5 和 P1 没有先后依赖。C3 通过双 UB 按 M 切分时，两路 AIV 各自负责一半行，在本地复用 dU 完成 F5 和 P1。不能让只拿到半块的 AIV 单独处理整块。若二者需要独立调度，C3 可把 dU 写入两者都能读取的 GM 工作区，代价是多一次中间结果落地。

### 一个有反压的例子

计算 rank E 需要从 S1、S2、S3 读取小块 A、B、C。E 有两个读请求槽，并为 A7 预留独立的写请求槽。S1 的 X 晚到，S2 的一个旧 dX 归并槽尚未归还。以下为事件顺序示例。

| 事件 | E 的调度动作 | 可并行推进的工作 |
| --- | --- | --- |
| S2、S3 先发布 B、C | 分别向 S2、S3 提交 GET，跳过尚未就绪的 A | W 可同时推进 A34，优先写首批 W22 |
| C 先读完 | 归还读请求槽，向 S3 确认读完，按行落位 | 若 W22 已到，启动 C3。否则先执行 F3、F4 |
| S1 发布 A，S2 的写额度仍未归还 | 用空出的读请求槽向 S1 提交 GET | 暂缓写往 S2 旧槽的 A7，其他有额度的 PUT 继续 |
| B、A 陆续落位 | 分别发布本地输入就绪事件，按对应数据启动计算 | S2 的旧槽归还后，立即恢复该 A7 PUT |

S2 的 Combine 写额度不参与从 S2 读取 B 的判断。反过来，即便所有 GET 请求槽都在使用，已有写额度且数据就绪的 A7 仍能提交。读写共用链路时仍受实际带宽限制。

## 4. 通信推进规则

每核维护独立就绪位图。E 按**源 rank** 仲裁 A12 GET，按**目标 rank** 仲裁 A7 和 A68 PUT。W 按目标 E 仲裁 A34 PUT。每个合并描述符只有一个提交者。多个核分担同一对端时按窗口划分所有权，两段就绪事件投递给同一队列所有者。

1. 每轮先处理一小批完成通知和额度返还，再选择新的读写任务。为控制通知保留独立空间，避免数据窗口占满后无法推进。
2. A12 的可执行条件为源块已发布、本地有落点、GET 窗口有余量。A7、A34、A68 的 PUT 要求本地数据已可读、目标槽有写额度、PUT 窗口有余量。A34、A68 逐段检查，任一段可发即可选中合并任务。
3. 读写请求分别预留容量。A7、A34、A68 各保留最低服务份额。共享链路按实际提交的字节轮转，未用份额可借出。A12 尚在量化时可先写首块 W22。读请求开始积压时，限制连续权重写的字节数，在分块边界重新仲裁。
4. 对可读源优先选择能补齐计算 tile 的块，再按剩余字节和有效速率估算拖尾，平局错位轮转。对可写目标优先服务能释放积压输出的 A7 和即将断供的 W22、W11。A5 独立推进，A68 按等待年龄提升优先级，避免大块梯度堆到末尾。
5. S 限制单个 E 占用的已发布槽数量，防止慢读者挤占其他 E 的准备空间。只差一个量化输入的块优先补齐，通信核不在单一事件上自旋。

以下是调度语义伪代码。事件均校验微批次、块号及槽代次并去重。A34 的提交和完成位按物理区间维护，整槽 PUT 一次覆盖四个字段，分片 PUT 只更新实际覆盖的区间。计算就绪按权重及其 scale 成对判断。GET 和 PUT 的完成语义需由通信后端实现。

```text
start_backward(forward_context, epoch):
    bind meta[epoch] to forward_context.metadata by read-only reference
    reuse planned_input, route_to_slot, slot_offsets and contributors from meta[epoch]
    initialize local readiness, counters, slot generations and read/write windows
    schedule F1 and F2 over nonempty ranges in meta[epoch] as inputs become readable

on_pair_visible_at_source(S, E, chunk, version):
    when D, XH and both scales are remotely readable:
        publish pair_ready to E once

on_pair_ready_at_compute(S, E, chunk, version):
    if S == E: place local inputs and retain the source until its last local read
    else: enqueue one A12 GET on E from S

on_all_get_segments_complete(S, E, chunk, version):
    release local GET request resources
    acknowledge read_done to S once the source is no longer accessed
    publish local input rows after placement on E

on_weight_range_ready(w, home_slot, window, field_range, epoch):
    g = w * L + home_slot
    for d, slot in meta[epoch].contributors[g]:
        if d == w: mark local range visible and test weight/scale pair readiness
        else: mark_ready_once(A34[epoch, w, d, g, window], field_range)

on_reduced_gradient_visible_in_gm(d, slot, window, part, epoch):
    g = d * L + slot if slot < L else meta[epoch].planned_input[d, slot - L]
    if g < 0 or (d, slot) not in meta[epoch].contributors[g]: return
    w = g // L
    if w == d: contribute locally to the reduction for part
    else: mark_ready_once(A68[epoch, w, d, g, window], part)

eligible_parts(task):
    return task.expected & task.ready & task.write_credit & ~(task.inflight | task.done)

on_batch_completion(task, completed, version):
    validate descriptor key and slot generation for each completed part
    finished = completed & task.inflight
    task.inflight &= ~finished
    task.done |= finished
    if task.done == task.expected: retire the descriptor

on_dx_output_ready(E, route, h_tile, version):
    S, slot = meta[version.epoch].inverse_route(route)
    if S == E: place the local contribution and signal combine_ready
    else: enqueue A7 PUT on E targeting S at (slot, h_tile)

on_ordered_put_notification(task, version):
    if task is A34:
        mark only newly visible symbuffer ranges for this slot generation on E
        if W2 and W2_scale ranges of this tile are visible: publish W22_ready once
        if W1 and W1_scale ranges of this tile are visible: publish W11_ready once
    for each newly visible part in this notification:
        if task is A68: reduce that part once on W for this contributing E
    if task is A7: mark this contribution ready on S and reduce when complete

progress_step():
    retire_completions_and_return_credits(bounded_batch)
    for each submission opportunity within this turn:
        reads  = get_ready & local_space & free_get_window
        writes = eligible_A7_and_nonempty_A34_A68(eligible_parts, free_put_window)
        other  = eligible_A5()
        if empty(reads, writes, other): break
        task = choose_class_then_peer_then_chunk(reads, writes, other)
        if task is A34 or A68:
            accepted = try_post_batch(task, eligible_parts(task))
            move only accepted parts to inflight and release unused reservations
            mask rejected parts for this turn and keep the same descriptor
        else if try_post(task): move task from ready to inflight
        else: restore reservation and mask only the blocked resource for this turn
```

提交失败的任务保留在就绪队列。提交成功只表示操作在途，不能替代数据完成事件。若通信后端只有阻塞接口，需要隔离独立执行通路或提供可查询完成的异步操作。

## 5. 缓冲区、握手与无环条件

- **A12 源槽**由 S 本地写入并发布。收到本代全部预期读者的 `read_done` 且本地读者也已释放后才允许覆写。若每个 E 独占一个源槽，只需该 E 的确认。重复确认不重复减计数。
- **A12 本地落点**由 E 在 GET 前预留。若先读入短环，转存结束后才复用短环。若直接读入专家输入区，保留至 C3、F3、F4 等实际读者完成。S 的源槽释放无需等待这些计算。
- **A7 归并槽**由 S 授信。E 在本地传输完成后可回收发送缓冲，S 收到有序完成通知并读完该贡献后才归还下一代写额度。每个有效路由槽只计入一次。
- **A34 权重槽**由 E 按段授信。W 写入对应权重及 scale 后，二者在 E 均可见才发布该段就绪通知。E 完成本代最后一次读取后才归还对应区间。整槽写入前必须取得所有区间的写额度。
- **A68 梯度槽**由 W 按贡献者和段分别授信。各副本写入独立槽，W 按 `(epoch, g, part, tile, d, slot, slot_gen)` 去重，将贡献累加到原始槽 `g % L` 对应的 FP32 梯度后返还额度。各段按正向保存的 `contributors[g]` 独立结束归约。
- **防止互等**为可完成的计算窗口预留输入、所需权重和输出空间。A12 读完确认不等 A7 回传，A7 的写额度不依赖其他 A12 读完。控制消息不能与数据争用最后一个请求槽。
- **核内与跨核**UnitFlag 负责最后一次 MMAD 和 FIXPIPE 的 L0C 读写配对。FIX 写 UB 完成后分别通知两路 AIV，分别确认最后一个消费者读完再复用对应槽。跨 rank 读写完成只认传输协议规定的可见性与代次。
- **结束**根据正向 metadata 确定预期集合。A12 按 E 上已落位的有效行统计，A7 按每个 token 和 H 分块的有效贡献统计，A5 按路由槽写回。A34、A68 在所有有效段的传输完成确认到达后回收各自的描述符。A68 的发送完成不代表 W 已收齐其他 E 的梯度。

## 6. 如何定量调优

主指标从输入可用开始，到所有 E 的最后一个 A12 块**在本地落位并可供计算读取**为止。单列全部 A7 在 S 可读的时间，以及全算子末个回传归约完成时间。跨 rank 测量要使用校准时钟或共同起点。

- GET 分别记录量化配齐、通知到达、等待读请求槽、读取和本地落位耗时。另记 S 等待读完确认的时间，判断是否需要增加源槽。
- PUT 分别记录等待写额度、提交到远端可见、远端消费到归还额度的时间。单独统计已有合格请求却没有提交的空闲时间。
- 对 A34、A68 分别统计描述符数、实际 PUT 次数、两段合并提交比例，以及首块 W22 可读和最后一个 dW 归约完成的时间。
- 用各方向实测有效带宽乘以相应的 P95 窗口占用时间，估算 GET 和 PUT 各自所需的在途字节数。共享链路按并发读写时的实际带宽调参。

用正向保存的 metadata 回放均衡、热点源、热点目标、单侧量化晚到、零 token 专家、尾块和乱序完成。验证两个微批次交错时映射不串用，延迟某个源的发布不阻塞其他 GET，耗尽某个目标的写额度不阻塞 GET，乱序或重复通知不导致早释放和重复累加。检查每个块只提交一次，全部槽最终归还，反向没有新增计数交换或路由表传输。

针对 A34、A68，覆盖两段同时就绪、任一段晚到、单段无额度、尾窗仅一段、批量提交部分成功和多 E 乱序回传。检查每个窗口每个方向只有一个描述符，已接受的段不重发，dW22、dW11 分别与独立归约结果一致。

针对 symbuffer，检查四段起址及相邻专家起址的 512 B 对齐、区间不重叠和最后一段不越界。分别回放整槽写、单独写 W2 与 W2_scale，以及 scale 先到和晚到的情况。确认分片写不改动其他字段或相邻专家，权重和 scale 齐备后只发布一次对应就绪事件。

针对负载均衡，回放全空副本表、单专家多副本、原始槽零行、两轮交换副本槽位等情况。逐路由验证逻辑编号经物理槽反查后保持一致，核对 A34 的目标槽和 A68 的归约归属。拒绝越界编号、同 rank 重复副本、复制本地原始专家以及副本表与实际路由不一致的计划。

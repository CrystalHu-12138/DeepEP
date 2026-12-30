# MegaMoEGrad 反向调度流水

目标是缩短输入可读到所有 rank 的 dX、dP、dW 和共享分支梯度全部完成的时间。**反向直接复用同一微批次正向保存的 metadata**。以下用 S 表示原 token 所在的源 rank，E 表示专家计算 rank，W 表示权重持有 rank。W22 对应原图 A3 的 W2 分片，W11 对应 A4 的 W1 分片。

**每个 AIC 固定配一个通信 AIV0 和一个计算 AIV1。** AIV0 持续推进可执行的收发和完成通知。AIV1 和 AIC 按数据就绪事件启动计算。三核各有独立队列，任一块缺数据、缺额度或计算未完成时，只跳过受影响的任务。

| 任务 | 访存方式 | 发起方和操作 | 数据流向 |
| --- | --- | --- | --- |
| A12 Dispatch(X, dO) | **读远端 GET** | E 从 S 的 GM 读取同一块的 D、XH 和两组 scale | S → E |
| A5 路由梯度回传 | **写远端 PUT** | E 将归约完成的 dP 写回 S 上对应的 token 和 TopK 槽 | E → S |
| A7 Combine(dX) | **写远端 PUT** | E 将每条有效路由的 dX 分块写到 S 的独立归并槽 | E → S |
| A34 权重下发（A3 + A4） | **写远端 PUT** | W 将同一专家的 W1、W2、W1_scale、W2_scale 合并写入 E 的 symbuffer | W → E |
| A68 权重梯度回传（A6 + A8） | **写远端 PUT** | E 合并回传 dW22、dW11，W 分别归约两组梯度 | E → W |

GET 和 PUT 表示数据访问方向。就绪通知、读完确认和额度返还走独立的控制通路。同 rank 的分支直接使用本地数据并发布相同的就绪事件。

## 256 行分块与就绪队列

[主循环](csrc/mega_moe_grad.hpp)将共享专家和路由专家分别按 256 行切分，卡数由实际 EP 组决定。设备端读取正向行表与 `planned_input`，按计算 rank、槽号的顺序确定 A68 落点。每个 rank 发布实际有效 token 数，检查来源时以源 rank 的长度为准。所有配置使用同一套[独立就绪队列](README.md)。下表采用 H=3584、I=1792、每卡 4096 个 token、TopK=8、每物理槽 2048 行的均衡例子。

| 工序 | 逻辑 M×N×K | 均衡路由槽 / 共享槽的输出网格 | 就绪条件 |
| --- | --- | --- | --- |
| C4 / C1w | 128×256×256 | 14×14 / 14×14 | 各块的 US 和 DS 完成，US 由保存的激活和 P 生成，可先于 C3 |
| C3 / C1d | 256×256×128 | 8×7 / 16×7 | 本块 D 和 W2 及其 scale 可读 |
| C5 / C2d | 256×256×128 | 8×14 / 16×14 | 本块 7 列 F5 全部完成，W1 和 scale 可读 |
| C6 / C2w | 128×256×256 | 28×14 / 28×14 | 所有 token 块的 XS 和列 j 对应的 ZS 就绪，j 同时供应 Gate 列 j 和 Up 列 j+7 |

在此例中，每个 AIC 按共享、R0～R7、H0～H7 扫描本核可执行的工作。同一槽内按表中顺序分配，缺输入就检查其他 Tile。[均衡分配](csrc/scheduler/mega_moe_grad.hpp)保存每四核一组的单核工作量，按完整轮次和尾块映射到具体坐标。编译期核对 13020 个输出 Tile、169344 个逻辑 K 步及各核的工作量。核 12～15 各 5296 步，核 24～27 各 5288 步，其余各 5292 步。仅在上述 H、I、L 对应的 32 个核组、共享槽 16 块或路由槽 8 块时使用对应配额。其余情况按实际块数和核组数跨核分配。设备根据真实就绪事件发射，具体 Tile 的起止时间和核号可与离线表不同。

每个核用 32 位掩码跟踪当前窗口，任务清空后将起点推进 32，槽内块数由有效行数决定。AIV1 独立检查各块输入、dU 和激活的就绪状态。未保存 GateUp 的槽还会派发 Recompute，按 H 归约并生成 2I 列。Gate 和 Up 对应的两个 tile 完成后，AIV1 按 BF16 保存精度读取这两列。共享分支按自己的中间维和保存策略执行。

[Cube](csrc/ascend/gemm.hpp)使用 Ascend C C API。Dgrad 的 256×256 FP32 结果占 256 KiB L0C，FIX 写 GM。Wgrad 在全部 K 输入可读后启动，逻辑 K=256 对应两次 K=128 的 MX 指令，每条链只在末次 FIX 写出。尾块补零。AIV1 分列执行 [U1、F5 和 P1](csrc/simd/mega_moe_grad.hpp)，同一块的 F5 全部读完 dU 后，C5 可复用这块 GM，无需等待其他块。

[通信](csrc/comm/mega_moe_grad.hpp)每个窗口最多处理 8 对副本与原始槽。AIV0 在每槽按 W2、首块 A12、W1、其余 A12 的顺序发起，各段分别确认数据和 scale。回传可跳过未就绪的行，优先级为 dW2、dP、dX、dW1。在上述均衡例子中，A68 每 128 行等齐 14 个列块，dW2 和 dW1 分别回传 14 段和 28 段。A7 在本块 14 个 C5 输出完成并转换成 BF16 后回传。各通信核完成 Ri 后补入 Hi，Hi 在首块所有分片完成后才复用 Ri 的打包权重区。A12 和 A7 按实际行表分解为 DMA，A5 逐路由写 4 字节。每个 AIV0 等当前批次 MTE 完成后再选任务。

### Cube 的 L1 多槽流水

[gemm.hpp](csrc/ascend/gemm.hpp) 在每个 AIC 的 L1 中按物理 K=128 切分。每槽顺序存放 A 的 NZ 数据、A 的 MX scale、B 的 NZ 数据和 B 的 MX scale。每 32 个 FP8 元素配一个 E8M0 指数，槽步长为 `(M + N) × (128 + 4)` 字节。GM 和 L1 偏移按字节计算，GM2L1 的 `len_burst` 以 32 字节为单位。

| 路径 | M×N | A 含 scale | B 含 scale | 单槽 | 默认四槽 |
| --- | --- | ---: | ---: | ---: | ---: |
| Dgrad | 256×256 | 33,792 B | 33,792 B | 67,584 B | 264 KiB |
| Wgrad | 128×256 | 16,896 B | 33,792 B | 50,688 B | 198 KiB |

1. MTE2 顺序预取本核已分配的工作，直到槽满或输入用尽。就绪队列只在已就绪的当前输出 Tile 内预取，Wgrad 每两片 K=128 后按 panel 步长切换。
2. 每槽使用编号 `2 + 槽号` 的 MTE2→MTE1 就绪事件和 MTE1→MTE2 空闲事件。MTE1 等 A、B 和 scale 全部搬入，再将它们载入 L0。两份数据和两份 scale 读完后才允许 MTE2 复用该槽。L0A/B 保持双缓冲，使用事件 0、1。
3. 读取位置按槽号循环前进，MMAD 始终按原 K 顺序累加，最后一步才写出。没有工作时不初始化事件，短链只回收实际使用过的槽。最大六槽占用 396 KiB，编译期检查容量、事件编号和 32 字节对齐。

### 确定性

- 一个输出 Tile 只有一个写者，K 按递增顺序累加。就绪时刻只影响独立任务的交错次序。
- dP 的 I / 256 份 FP32 局部和分别落位，按列号递增相加。dX 先读共享分支 FP32，再按 TopK 槽号递增加入 BF16 路由贡献，最后舍入到 BF16。
- 各副本向独占的 FP32 梯度槽写入。回传排空后，权重持有端先处理原有梯度与本地贡献，再按计算 rank、槽号依次加上副本贡献。每个输出片段由同一个 AIV1 负责。
- 原子操作只更新整数计数、就绪位和元数据检查状态。梯度结果和浮点局部和均不使用原子加。正向需保证每个有效逆映射在全组唯一。

以下章节保留通用调度与通信协议的设计说明，包括可选的 UB 直送、异步额度和更细粒度的流水优化。就绪队列当前采用上述 GM 路径，实机带宽、等待时间和重复运行的一致性仍需验证。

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
| 源端发布 | S 的 AIV1 在同一个 GM 槽内分区写入 D、XH 和各自的 scale。相应写入完成后分别发布 `D_ready`、`XH_ready`。AIV0 确认同代两项齐备且远端可读后，向 E 发布一次 `pair_ready` |
| 计算端读取 | E 的 AIV0 收到 `pair_ready` 后将一个 A12 加入自己的就绪队列。有本地落点和读请求槽时发起 GET。连续布局优先一次读取，分段时所有段共用一个任务 |
| 读完确认 | E 的 AIV0 确认所有段本地可读且传输层不再访问源槽后，向 S 返回一次 `read_done`。直接落位即可通知计算核。需要按路由展开时，先通知 AIV1，待其完成展开后再发布对应行就绪 |
| 多路命中 | 保持正向的去重和展开方式。若正向按目的 rank 对 token 去重，E 沿用原映射展开到各专家行。反向不重新去重 |

**启动粒度**先试每块 8 或 16 行，稳态再扫 32 行，实际按 H、scale 和传输开销换算字节。分块只切分正向保存的收发范围，不改变行序。首块和尾块允许不满。量化边界要覆盖完整的 scale 分组。GET 可在完整 256 行计算块到齐前推进。若正向路由按专家分散，E 用行位图拼 tile，优先读取能补齐一个 tile 的块。

S 的同一个 AIV1 优先连续做完同一小块的 F1、F2，再准备下一块。F1 完成即可单独唤醒共享专家 C1d。若一个输入晚到，保留已就绪位，转去处理其他可配齐的块。输入到齐后优先补齐缺项，避免所有源槽都被只完成一项的块占满。不同组的 AIV1 可并行准备不同块。

在现有队列上，S 的发布任务订阅同代次的 `D_ready` 和 `XH_ready`。E 的 A12 只订阅 `pair_ready`，读请求槽和本地落点由取任务时的可执行掩码检查。C3、F3、F4 订阅 E 的本地输入就绪事件，不能由源端通知直接触发。

## 2. 每个 1C2V 组固定分工

所有组使用相同的分工，单组运行也不切换角色。每核独占自己的任务描述符和就绪位图。生产者向接收核发布带代次的事件，接收核更新依赖并从 `ready & resource_available` 中选任务。无需三核按同一块号同步前进。

| 核与独立队列 | 职责 | 调度边界 |
| --- | --- | --- |
| **AIV0 通信** | A12 GET，A5、A7、A34、A68 PUT，处理就绪通知、完成、确认和额度 | 只负责传输和控制。即使空闲也不接量化、格式转换、向量归约或共享专家计算 |
| **AIV1 向量计算** | F1～F5、V1、U1、P1，接收后的本地展开，dX 和 dW 归约、V4，S0～S2、F6 | 读写本地数据，发布数据就绪和槽已读完事件。跨 rank 提交、轮询和确认均交给 AIV0 |
| **AIC 矩阵计算** | C3、C5 优先产生后续计算和回传所需数据，交错执行 C4、C6 与共享专家 C1d、C1w、C2d、C2w | 输入和输出槽齐备后启动。FIX 直写 GM 或只写 AIV1 的 UB，不占用 AIV0 的 UB |

### 三核握手

| 生产者 → 消费者 | 触发条件 | 消费者动作 |
| --- | --- | --- |
| AIV1 → AIV0 | D 与 XH 配齐，或 dP、需处理的 dX 已写入 GM 并可供通信读取 | 发布 A12 源就绪，或把 A5、A7 放入可写候选集 |
| AIV0 → AIC / AIV1 | A12 在 E 直接落位，或 A34 对应权重及 scale 均可读 | 按实际所需行和区间唤醒消费者。需展开的 A12 先只通知 AIV1 |
| AIV1 → AIC | D、DS、XS、US、ZH、ZS 等对应分块可读 | 与其余输入就绪位相交，启动可算的矩阵块 |
| AIC → AIV1 | C3 的 dU 或其他需要向量处理的输出可读 | AIV1 消费，最后一次读取后返还槽给 AIC |
| AIC → AIV0 | C5 的 dX 或 C4、C6 的 dW 已按传输格式写入 GM 且可读 | 直接将 A7 或 A68 对应段置为就绪，省去 AIV1 中转 |
| AIV0 → AIV1 → AIV0 | S 收到 A7 或 W 收到 A68 的有效贡献 | AIV0 登记并通知，AIV1 本地归约后发布槽释放事件，AIV0 据此返还远端写额度 |

### 让准备、收发和计算重叠

源槽和接收槽各自从双缓冲起步，按实际在途字节数扩展。S 的 AIV1 准备块 i+1 时，S 的 AIV0 可发布块 i 并回收更早的源槽。E 的 AIV0 提交块 i 的 GET 时，E 的 AIC 和 AIV1 可处理已落位的块。若某块停滞，其他块仍按各自的就绪条件运行。

为避免单个计算 AIV 供数不足，AIV1 在小块边界重新选任务。

1. 接收槽或输出槽即将耗尽时，先完成能释放槽的展开、归约或最后一次读取。
2. 按目的 E 统计待发布和已发布未读完的完整块字节数。低于供给水位时优先补齐该 E 的 F1、F2。初始水位按本组对该 E 的实测 A12 消耗速率乘以准备下一块的 P95 耗时估算，启动时先备一个完整块。
3. 其余时间推进 F5、P1 和其他向量任务。各类任务都按等待时长提升优先级，防止持续补数推迟回传。

**跨组均衡只在同类核之间进行。** AIV0 按对端和窗口分担字节量，AIV1 按行块分担准备与归约，AIC 按 `(expert, 行块, N块)` 分摊 tile。空闲核只领取尚未启动、未绑定本地缓冲的工作，同步转移事件归属，保证唯一提交者。在途传输、驻留 L0C 的 K 累加序列和已写 UB 的结果固定在原组。dW 固定输出块的归约所有者，若分割 K 则增加显式局部归约。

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

1. E 上的 C5 完成一个 dX 分块的 K 归约。若 FIX 可直接生成传输格式，写 GM 后直接通知 AIV0。需转换时由 AIV1 完成转换并写 GM。两条路径都在数据对通信方可见后发布就绪事件。
2. E 的 AIV0 按正向逆映射找到 S 及对应的 `(token, TopK 槽, H 分块)`，有该槽的写额度即可发起 PUT。不同专家的贡献写入不同位置，避免多个 rank 并发覆盖同一个 dX。
3. 写入对 S 可见后，有序发布带代次的 `combine_ready`。S 的 AIV0 只登记首次到达的有效贡献，交给 AIV1 按 token 和 H 分块在本地累加。每份贡献读完即可释放对应槽。该分块全部有效贡献累加完成且共享专家结果就绪时执行 V4，无需等其他 token。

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

dX 用 256×256×128，dW 用 128×256×256，顺序为 M×N×K。**token 是 dX 的 M、dW 的 K**。同一块接收数据分别更新两套就绪掩码。尾块依据已知的有效行数补零，不能等待不存在的 token。dW 的单个驻留槽一次只容纳一个 C4 或 C6 输出 tile，优先完成已驻留的归约，避免把两个半成品相互覆盖。

### C3 的 dU 只交给 AIV1

F5 和 P1 没有先后依赖。当前 256×256 的 FP32 结果由 FIX 写入 GM，AIV1 读取 dU。若单独考虑较小分片的 UB 直送方案，按组内 AIV1 对应 SUB BLOCK1 的约定，[asc_copy_l0c2ub](https://gitcode.com/cann/asc-devkit/blob/aa78efd4b058d9d204ff675e7250c4ffbbdf6569/docs/en/api/SIMD-API/c_api/cube_datamove/cube_compute_store/asc_copy_l0c2ub.md) 采用 `asc_dual_dst_mode::DUAL_DST_DISABLE` 和 `sub_blockid = 1`，禁止沿 M 或 N 拆给两个 UB。一个 64×256 的 FP32 结果占 64 KiB，双缓冲仅 dU 就占 128 KiB。启动 C3 前先核算 AIV1 上的输入、临时量和输出空间。

若 AIV1 的 UB 容量不足、没有空槽或后继输入尚未齐备而可能长期占槽，优先预留 GM 工作区让 FIX 整块写出。若 GM 也无可用槽，AIC 改选其他可执行 tile。F5、P1 分别释放 dU 读引用，最后一次读取完成才复用槽。AIV0 不参与这条握手。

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

每个 AIV0 独立推进通信。E 按**源 rank** 仲裁 A12 GET，按**目标 rank** 仲裁 A5、A7 和 A68 PUT。W 按目标 E 仲裁 A34 PUT。每个合并描述符只有一个提交者。多个 AIV0 分担同一对端时按窗口划分所有权，两段就绪事件投递给同一队列所有者。

1. 每轮先限量处理传输完成、跨核事件和控制消息，再限量提交新请求。完成通知使用预留的事件位或槽，计算核暂时忙时保留待处理位。AIV0 不阻塞等待某个 CV 信号、对端确认或队列空位。若事件涉及大量副本或分片，保存处理游标，超出本轮预算的部分留到下一轮。
2. A12 的可执行条件为源块已发布、本地有落点、GET 窗口有余量。A5、A7、A34、A68 的 PUT 要求本地数据已可读、目标槽有写额度、PUT 窗口有余量。A34、A68 逐段检查，任一段可发即可选中合并任务。
3. 读写请求分别预留容量。A5、A7、A34、A68 各保留最低服务份额。共享链路按实际提交的字节轮转，未用份额可借出。A12 尚在量化时可先写首块 W22。读请求开始积压时，限制连续权重写的字节数，在分块边界重新仲裁。
4. 对可读源优先选择能补齐计算 tile 的块，再按剩余字节和有效速率估算拖尾，平局错位轮转。对可写目标优先服务能释放积压输出的 A7 和即将断供的 W22、W11。A5 独立推进，A68 按等待年龄提升优先级，避免大块梯度堆到末尾。
5. S 限制单个 E 占用的已发布槽数量，防止慢读者挤占其他 E 的准备空间。接收端同样限制单个对端占用的落点。AIV0 只在资源齐备时提交，遇到忙返回就跳过受限资源，下一轮重试。没有可发请求时继续检查完成和控制事件。控制消息按对端轮转，为 `read_done` 和额度返还保留提交机会，避免被新一批 `pair_ready` 挤占。

以下是调度语义伪代码。事件均校验微批次、块号及槽代次并去重。A34 的提交和完成位按物理区间维护，整槽 PUT 一次覆盖四个字段，分片 PUT 只更新实际覆盖的区间。计算就绪按权重及其 scale 成对判断。GET 和 PUT 的完成语义需由通信后端实现。

```text
start_backward(forward_context, epoch):
    bind meta[epoch] to forward_context.metadata by read-only reference
    reuse planned_input, route_to_slot, slot_offsets and contributors from meta[epoch]
    initialize local readiness, counters, slot generations and read/write windows
    enqueue F1 and F2 on AIV1 for nonempty ranges as inputs become readable

AIV0.on_source_event(S, E, chunk, version, ready_bit):
    merge ready_bit into the D/XH mask for this chunk and version
    if both payloads and scales are visible and not yet announced:
        if S == E: retain local source and signal placement once
        else: queue pair_ready to E once

AIV0.on_remote_pair_ready(S, E, chunk, version):
    enqueue one A12 GET on E from S

AIV0.on_all_get_segments_complete(S, E, chunk, version):
    release local GET request resources
    queue read_done to S once the source is no longer accessed
    if already in final layout: publish local input rows on E
    else: signal AIV1 to expand rows and publish readiness after placement

AIV0.on_weight_range_ready(w, home_slot, window, field_range, epoch):
    g = w * L + home_slot
    for d, slot in meta[epoch].contributors[g]:
        if d == w: mark local range visible and test weight/scale pair readiness
        else: mark_ready_once(A34[epoch, w, d, g, window], field_range)

AIV0.on_reduced_gradient_visible_in_gm(d, slot, window, part, epoch):
    g = d * L + slot if slot < L else meta[epoch].planned_input[d, slot - L]
    if g < 0 or (d, slot) not in meta[epoch].contributors[g]: return
    w = g // L
    if w == d: signal AIV1 to consume the local contribution for part
    else: mark_ready_once(A68[epoch, w, d, g, window], part)

eligible_parts(task):
    return task.expected & task.ready & task.write_credit & ~(task.inflight | task.done)

AIV0.on_batch_completion(task, completed, version):
    validate descriptor key and slot generation for each completed part
    finished = completed & task.inflight
    retain ordered remote notifications for finished parts until delivered
    task.inflight &= ~finished
    task.done |= finished
    if task.done == task.expected: retire the descriptor

AIV0.on_dx_output_ready(E, route, h_tile, version):
    S, slot = meta[version.epoch].inverse_route(route)
    if S == E: signal AIV1 to consume the local contribution
    else: enqueue A7 PUT on E targeting S at (slot, h_tile)

AIV0.on_dp_output_ready(E, route, version):
    S, slot = meta[version.epoch].inverse_route(route)
    if S == E: publish the local dP result in its final slot
    else: enqueue A5 PUT on E targeting S at slot

AIV0.on_ordered_put_notification(task, version):
    if task is A34:
        mark only newly visible symbuffer ranges for this slot generation on E
        if W2 and W2_scale ranges of this tile are visible: publish W22_ready once
        if W1 and W1_scale ranges of this tile are visible: publish W11_ready once
    if task is A7 or A68:
        for each newly visible contribution: signal its AIV1 reduction owner once
    if task is A5: mark the corresponding dP slot readable on S

AIV1.on_contribution_ready(part, version):
    accumulate the contribution once into the local dX or dW result
    after last read: signal slot_consumed(part, version) to AIV0
    if all expected contributions accumulated: publish the local reduction result

AIV0.on_slot_consumed(part, version):
    if local: release local storage
    else: queue next write credit once for this consumed slot

AIV0.progress_step():
    clear this turn's temporary resource masks
    poll_completions_and_retire_requests(completion_budget)
    poll_local_and_remote_events(event_budget)
    try_send_pending_notices_acks_and_credits(control_budget)
    for each submission opportunity within this turn:
        reads  = get_ready & local_space & free_get_window & unmasked_get
        writes = eligible_A5_A7_and_nonempty_A34_A68(eligible_parts, free_put_window, unmasked_put)
        if empty(reads, writes): break
        task = choose_class_then_peer_then_chunk(reads, writes)
        if task is A34 or A68:
            accepted = try_post_batch(task, eligible_parts(task) & unmasked_put)
            move only accepted parts to inflight and release unused reservations
            mask rejected parts for this turn and keep the same descriptor
        else if try_post(task): move task from ready to inflight
        else: restore reservation and mask only the blocked resource for this turn
```

每次 `progress_step` 的轮询、控制消息和数据提交都设独立预算，循环调用直到本组没有待发、在途或待确认工作且预期事件全部收齐。暂时无法提交的任务保留在就绪队列。控制消息也保留至成功提交。提交成功只表示操作在途，不能替代数据完成事件。通信后端需要支持非阻塞提交与可查询的完成状态，或提供独立的异步执行通路。若只能同步等待某个对端，固定分工本身无法保证其他传输继续推进。

## 5. 缓冲区、握手与无环条件

- **A12 源槽**由 S 本地写入并发布。收到本代全部预期读者的 `read_done` 且本地读者也已释放后才允许覆写。若每个 E 独占一个源槽，只需该 E 的确认。重复确认不重复减计数。
- **A12 本地落点**由 E 在 GET 前预留。若先读入短环，AIV1 转存结束后才复用短环。若直接读入专家输入区，保留至 C3、F3、F4 等实际读者完成。S 的源槽释放无需等待这些计算。
- **A5 回传槽**按有效路由独占，S 确认本代 dP 已消费或转存到最终输出后才允许复用。直接落入最终输出时保留至调用方释放。
- **A7 归并槽**由 S 授信。E 在本地传输完成后可回收发送缓冲，S 收到有序完成通知并读完该贡献后才归还下一代写额度。每个有效路由槽只计入一次。
- **A34 权重槽**由 E 按段授信。W 写入对应权重及 scale 后，二者在 E 均可见才发布该段就绪通知。E 完成本代最后一次读取后才归还对应区间。整槽写入前必须取得所有区间的写额度。
- **A68 梯度槽**由 W 按贡献者和段分别授信。各副本写入独立槽，W 按 `(epoch, g, part, tile, d, slot, slot_gen)` 去重，将贡献累加到原始槽 `g % L` 对应的 FP32 梯度后返还额度。各段按正向保存的 `contributors[g]` 独立结束归约。
- **防止互等**为可完成的计算窗口预留输入、所需权重和输出空间。A12 读完确认不等 A7 回传，A7 的写额度不依赖其他 A12 读完。控制消息不能与数据争用最后一个请求槽。
- **核内与跨核** UnitFlag 负责最后一次 MMAD 和 FIXPIPE 的 L0C 读写配对。FIX 写 UB 完成后只通知 AIV1，由 AIV1 在最后一次读取后向 AIC 返还槽。AIV0 独占通信缓冲与控制事件。跨 rank 读写完成只认传输协议规定的可见性与代次。
- **结束**根据正向 metadata 确定预期集合。A12 按 E 上已落位的有效行统计，A7 按每个 token 和 H 分块的有效贡献统计，A5 按路由槽写回。A34、A68 在所有有效段的传输完成确认到达后回收各自的描述符。A68 的发送完成不代表 W 已收齐其他 E 的梯度。

## 6. 如何定量调优

主指标从输入可用开始，到所有 rank 的末个回传归约完成为止。单列所有 E 的最后一个 A12 块落位时间，以及全部 A7 在 S 可读的时间。跨 rank 测量要使用校准时钟或共同起点。

- GET 分别记录量化配齐、通知到达、等待读请求槽、读取和本地落位耗时。另记 S 等待读完确认的时间，判断是否需要增加源槽。
- PUT 分别记录等待写额度、提交到远端可见、远端消费到归还额度的时间。单独统计已有合格请求却没有提交的空闲时间。
- 每个 AIV0 记录连续两轮检查完成队列的最大间隔，以及请求满足全部条件到实际提交的 P95、P99。分别统计缺源数据、缺落点、缺写额度、窗口已满和后端忙的时间。每个 AIV1 记录 F1/F2 配齐耗时和待归约槽数，判断是否需要调小计算粒度或提高供给水位。
- 对 A34、A68 分别统计描述符数、实际 PUT 次数、两段合并提交比例，以及首块 W22 可读和最后一个 dW 归约完成的时间。
- 用各方向实测有效带宽乘以相应的 P95 窗口占用时间，估算 GET 和 PUT 各自所需的在途字节数。共享链路按并发读写时的实际带宽调参。

用正向保存的 metadata 回放均衡、热点源、热点目标、单侧量化晚到、零 token 专家、尾块和乱序完成。验证两个微批次交错时映射不串用，延迟某个源的发布不阻塞其他 GET，耗尽某个目标的写额度不阻塞 GET，乱序或重复通知不导致早释放和重复累加。检查每个块只提交一次，全部槽最终归还，反向没有新增计数交换或路由表传输。

针对固定分工，暂停一个组的 AIV1 消费 dU 和归约槽，保留另一个对端可用的落点、数据和额度。检查同组 AIV0 仍能发出 GET、PUT 和读完确认，未消费的槽不提前返还额度。恢复 AIV1 后应能排空积压。分别覆盖单组、多组、UB 无空槽转 GM 和所有数据窗口占满但仍有控制消息的情况。

针对 A34、A68，覆盖两段同时就绪、任一段晚到、单段无额度、尾窗仅一段、批量提交部分成功和多 E 乱序回传。检查每个窗口每个方向只有一个描述符，已接受的段不重发，dW22、dW11 分别与独立归约结果一致。

针对 symbuffer，检查四段起址及相邻专家起址的 512 B 对齐、区间不重叠和最后一段不越界。分别回放整槽写、单独写 W2 与 W2_scale，以及 scale 先到和晚到的情况。确认分片写不改动其他字段或相邻专家，权重和 scale 齐备后只发布一次对应就绪事件。

针对负载均衡，回放全空副本表、单专家多副本、原始槽零行、两轮交换副本槽位等情况。逐路由验证逻辑编号经物理槽反查后保持一致，核对 A34 的目标槽和 A68 的归约归属。拒绝越界编号、同 rank 重复副本、复制本地原始专家以及副本表与实际路由不一致的计划。

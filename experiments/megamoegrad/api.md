# MegaMoE 正反向接口草案

目标场景为路由专家、一个可选的共享专家和 Clipped SwiGLU。沿用调用方预分配输出、算子原地写入的方式。反向接口已绑定到 [单次启动的混合核](csrc/backward.asc)，正向签名仍为草案。正向保存的 NPU 张量格式与多卡初始化见 [README](README.md)。

## 路由专家正反向计算图

[![MegaMoE 路由专家的正反向计算流程，包含量化、Dispatch、两层 GMM、SwiGLU、Combine 和梯度计算](figures/megamoe-forward-backward.png)](figures/megamoe-forward-backward.png)

## 建议签名

```python
def megamoe_forward(
    symbuffer,
    y,                         # 输出
    saved_metadata,            # 输出，本次正向独占的上下文
    *,
    num_tokens=None,           # symbuffer 仅给出容量时传入
    gate_up_out=None,          # 可选输出，路由专家裁剪前的 gate 和 up
    shared_gate_up_out=None,   # 可选输出，共享专家裁剪前的 gate 和 up
    shared_l1_weight=None,
    shared_l2_weight=None,
    shared_l1_weight_sf=None,  # 仅量化权重且 scale 未内嵌时需要
    shared_l2_weight_sf=None,
    activation=None,
    activation_clamp=None,
    planner_inputs=None,
    timer=False,
):
    ...


def megamoe_backward(
    symbuffer,
    y_grad,                    # 输入
    x_grad,                    # 输出，路由与共享专家的贡献之和
    prob_grad,                 # 输出，对输入 prob 求导
    w1_grad,                   # 输出，路由专家第一层
    w2_grad,                   # 输出，路由专家第二层
    saved_metadata,            # 输入，对应正向上下文
    *,
    shared_l1_weight_grad=None,  # 输出，共享专家第一层
    shared_l2_weight_grad=None,  # 输出，共享专家第二层
    gate_up_out=None,            # 输入，与正向配对
    shared_gate_up_out=None,
    shared_l1_weight=None,
    shared_l2_weight=None,
    shared_l1_weight_sf=None,
    shared_l2_weight_sf=None,
    accumulate_weight_grad=False,
    timer=False,
):
    ...
```

保留原来的必选张量位置，`*` 后的可选项按名字传入，避免多个形状或类型相近的缓冲区填错。反向函数名采用 `megamoe_backward`。

## 需要补齐的参数

| 项目 | 何时需要 | 用途 |
| --- | --- | --- |
| `shared_l1_weight_grad`、`shared_l2_weight_grad` | 训练对应共享权重时 | 分别接收 C2w、C1w 的结果。共享权重梯度与路由权重梯度的归属和布局不同，不能混写 |
| `shared_gate_up_out` | 启用共享专家且要省掉其第一层重算时 | 保存共享分支的第一层输出，供 S0 重算激活、F6 计算激活反向。路由专家的 `gate_up_out` 不能替代它 |
| `shared_l1_weight_sf`、`shared_l2_weight_sf` | 共享权重是 MXFP8 裸张量且没有内嵌 scale 时 | 提供两层权重的量化系数。若权重对象已封装 scale，可省略这两个参数 |
| `num_tokens` | 无法从输入视图或 symbuffer 描述符确定有效行数时 | 区分本轮有效 token 数与缓冲区容量。仅正向需要，反向沿用保存值 |
| `accumulate_weight_grad` | 需要在同一组梯度缓冲里累加多个微批次时 | 默认覆盖，开启后仅对传入的四个权重梯度做累加。它与单次反向内部的跨 rank 归约相互独立 |

## 张量和保存量

令 `T` 为本 rank 有效 token 数，`H` 为隐藏维，`K` 为 TopK，`I`、`Is` 为路由和共享专家的中间维。令 `M` 为本计算 rank 按正向专家布局展开后的有效路由行数。允许物理布局包含对齐填充。

| 张量 | 逻辑形状与建议精度 | 语义 |
| --- | --- | --- |
| `y`、`y_grad`、`x_grad` | `[T, H]`，BF16 | `x_grad` 在 V4 合并 A7 的路由贡献及共享分支 C2d 的贡献。若仅有路由专家，直接输出路由结果 |
| `prob_grad` | `[T, K]`，FP32 | 按原 token 和 TopK 槽回写。失效或被丢弃的路由写零。若 softmax 在算子外，外部继续计算 logits 梯度 |
| `gate_up_out` | `[M, 2I]`，BF16 | 保存在专家计算 rank，行序与正向 metadata 一致。使用裁剪前的值，以便重现裁剪导数 |
| `shared_gate_up_out` | `[T, 2Is]`，BF16 | 保存在原 token 所在 rank，遵循本地 token 顺序 |
| 路由和共享权重梯度 | 与对应可训练权重的逻辑形状、归属一致，FP32 | 路由权重梯度在 W 端完成 A68 归约。共享权重梯度为本 rank 的局部结果，副本间同步按训练框架约定处理 |

### 可选输出如何影响反向

- 传入某一路的 `gate_up_out` 缓冲时，正向保存该路的第一层输出，反向使用对应数据。两路独立选择是否保存。
- 未保存时，反向用该微批次的原始 X、第一层权重及正向量化配置重算该路第一层。路由专家用保存的行映射和 A34 的 W1 及其 scale，重算不得触发新的专家分配或路由统计。若重算需要的输入不可用，启动前报错。
- 共享专家的两层权重同时缺省表示禁用，启用时必须成对提供。共享权重梯度缓冲可按层省略，例如冻结权重时。即使两层都冻结，只要需要 `x_grad`，仍要计算共享分支的输入梯度。

### 共享专家的激活量化

激活 scale 由算子内部动态生成。正向第一层与路由专家采用相同量化配置时，复用路由重排前 X 的量化结果及 scale。第二层对共享专家自己的 SwiGLU 输出做动态量化。反向计算共享专家第一层权重梯度时，按 token 维重新量化 X，生成该方向的 scale。

## symbuffer 中的输入 Tensor

沿用正向接口的 7 个输入视图。调用方写入输入区，算子在通信区准备实际跨 rank 访问的载荷及接收槽。反向复用对应微批次的输入和正向映射，新增的 `y_grad` 沿用独立入参。

下表按正向 `X @ W1`、`A @ W2` 的逻辑方向描述形状，权重按单个路由专家列出。实际物理排布、分片范围及量化方向由 symbuffer 描述符给出。

| 输入视图 | 逻辑形状 | 建议 dtype | 使用方式 |
| --- | --- | --- | --- |
| `x` | `[T, H]` | BF16 | 正反向的原始输入。在源 rank 量化，专家计算 rank 读取量化结果和 scale |
| `indices` | `[T, K]` | INT32 | 正向的 TopK 专家编号，用于建立路由。反向沿用 saved_metadata，不再分发索引 |
| `prob` | `[T, K]` | FP32 | 正向路由权重。计算 rank 保留按专家行对齐的 P 供反向使用，不加入反向 A12 |
| `w1` | `[H, 2I]` | MXFP8 数据 | 路由专家 Gate、Up 权重，随 A34 写入计算 rank |
| `w2` | `[I, H]` | MXFP8 数据 | 路由专家 Down 权重，随 A34 写入计算 rank |
| `scale_1` | 与 W1 的量化分组对应 | E8M0 | 即 `W1_scale`，与 W1 对应分块一起就绪 |
| `scale_2` | 与 W2 的量化分组对应 | E8M0 | 即 `W2_scale`，与 W2 对应分块一起就绪 |

每个专家的物理顺序为 `W1 → W2 → W1_scale → W2_scale`，四段分别按 512 B 对齐。各组 scale 沿实际量化轴每 32 个元素一个。若正向和反向采用不同的 K 轴分组，应提供对应方向的权重与 scale 视图或在内部重排、重新量化，不能仅转置 scale 就假设两种分组等价。

### symbuffer 内部通信区

| 访问路径 | 放在 symbuffer 的数据 | 生命周期 |
| --- | --- | --- |
| 正向 Dispatch | 量化 X、X 的 scale，以及正向跨 rank 传递的有效路由信息和 P | 远端读完才可复用源槽。反向需要的 P 在计算 rank 保留至最后一次使用 |
| 反向 A12 合并 GET | 源端同一槽内的 `x_q`、`x_sf`、`y_grad_q`、`y_grad_sf` | F1、F2 配齐后发布，全部读者确认读完后释放 |
| A34 合并 PUT | 计算端的 W1、W2 和两组 scale 落点 | 对应权重和 scale 均可见才供计算使用 |
| 正向 Combine、反向 A7 和 A5 | 原 token 所在 rank 的输出贡献槽、dX 归并槽和 dP 回传槽 | 按原路由落位，消费完成后归还 |
| 反向 A68 合并 PUT | 权重持有端的 dW1、dW2 梯度贡献槽 | 按贡献者独立存放，FP32 归约后归还 |

启用 ownerpack 时，只有内部 A34 接收槽使用紧凑的 W2、W1 计算布局，每个 tile 包含 NZ 数据和配对 scale。前 L 个原始专家的输入视图、每专家跨度和对称区大小不变。后 L 个通信槽在算子执行后不可当作原始 ND 权重读取。按本次编译版本重新查询私有工作区大小。

这些通信区由算子管理，无需调用方额外填入。若 `y_grad` 已由上游写入 symbuffer，可直接传入该视图。若位于普通本地 GM，F1 直接将量化结果和 scale 写入 A12 槽，无需先复制一份 BF16 的 `y_grad`。保留 `x`、`indices`、`prob` 作为输入视图是为了沿用正向接口，远端只访问各阶段实际需要的数据。

共享专家的权重及 scale、两路 `gate_up_out`、`saved_metadata` 按本地使用管理。通信控制信息另设独立区域。最终输出若直接作为远端写入落点，其对应视图也必须映射到 symbuffer。

## saved_metadata 的职责

**saved_metadata** 按微批次保存或引用以下信息。当前实现通过 `save_metadata` 引用正向的 NPU 行表、P 和可选副本计划。Host 不从这些张量提取值。物理槽的行区间、当前活动副本、权重梯度贡献者、收发地址与任务依赖均在反向核中确定。

1. 有效 token 数、有效路由、收发范围、专家行排列、去重展开映射、逆映射和权重分片归属。反向直接复用这些信息。
2. 正向最终采用的激活类型、裁剪参数、量化布局、共享专家开关及两路保存策略。配置按正向调用时的有效值记录，避免默认参数或外部配置随后变化。
3. 对应的缓冲区版本和存活引用。正向保留 X、prob、仍需读取的索引、权重及其 scale，直到反向最后一次使用。若 symbuffer 会提前复用，应预留多代槽或另存所需张量。只有版本号无法恢复被覆盖的数据。

反向不再接收原始 `planner_inputs`、`activation`、`activation_clamp`。若需要单独调整反向核数或分块大小，可单独传执行策略，不能改变正向专家分配。反向重新初始化自己的就绪位、写额度和完成计数。

### 边界约定

- 默认 indices、路由计划及 MXFP8 scale 为不可训练信息。若启用可训练量化系数，需要另行定义量化梯度和对应的输出。
- 默认不含 bias、独立共享门控和 dropout，因此无需为这些功能增加参数。
- `accumulate_weight_grad=False` 时，无有效贡献的权重梯度区域写零。为真时保持该区域原值。`x_grad` 与 `prob_grad` 始终覆盖写。
- `timer=False` 直接写输出，`timer=True` 返回一对 NPU Event。传入 `timer=traces[i]` 时使用 [Kernel Timer](README.md#核内-timer)，时间戳写入当前 rank 预分配的设备张量并返回 None，接口不回读、不等待。
- `allocate_timer(symbuffer, capacity=4096, steps=1)` 返回连续 INT64 张量，形状为 `[steps, 3 * num_aic, capacity + 2, 4]`。每次启动传一个不同切片，禁止与输入或输出重叠。每个核的前两行保存协议版本、实际事件数、起止 cycle、rank、核编号、执行路径和状态。容量按每核每次启动计算，溢出时保留实际计数，解析器拒绝截断的记录。

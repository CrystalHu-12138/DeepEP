# MegaMoEGrad · Ascend 950 DT

## EP8 整专家拉取实验

在已配置 CANN 和 SHMEM_HOME 的环境执行 `MEGAMOEGRAD_URMA=1 MEGAMOEGRAD_EXPERT_PULL=1 bash build.sh`。仅支持 EP8、每卡 8 个原始专家、32 个核组。默认关闭实验，后文的 AIV 分工描述默认路径。两种路径本地 MX 权重打包都使用单个 UB 缓冲，避免第二个缓冲影响后续 SIMT 尾块。远端发布路径保留双缓冲。

* 元数据确定 R 个有行的副本后，最后 R 个 AIV0 各拉取一个专家，按 W2 和 W1 的顺序分别搬入权重和 Scale，写完一层就发布该层就绪。其余 AIV0 处理向量任务，AIC 保持 32 核。调度扫描共享、副本、原始槽，跳过未就绪任务。
* AIV1 轮转 Dispatch，处理输入打包、dX/dP 和 dW 回传。dW2 保留 14 个 128 行窗口，每窗 8 核，dW1 保留 28 个 128 行窗口，每窗 4 核。
* dX 区分源缓冲回收与接收端可读。各 AIV1 确认发送完成后计数，最后一核发布本轮 dX 就绪，不等待 dW 发布。专家行序与 token 序不同，4096 token 作为一个完整窗口。保留本卡汇合，随后 AIV1 等待所需来源并执行 Gather 和 Combine，AIV0 规约 dW。
* 独立运行 EP8 精度用例时可将参数换为 `--timer-dir <新目录>` 采集单独的 30 步 Timer 批次，不能与 `--perf` 同时使用。用 `timer.export_trace(np.load(path, mmap_mode="r")[18], directory, step=19)` 导出第 19 步。协议 v3 新增 PullPlan、PullW2、PullW1 和 DxPrefix，解析器按物理核标识时间轴。

## 默认执行路径

每次 [megamoe_backward](backward.py) 只启动一次 [mega_moe_grad_impl 混合核](csrc/backward.asc)。Host 检查张量、申请一块临时空间并传入地址和形状。设备端处理[行映射与副本](csrc/comm/metadata.hpp)、[工作区划分](csrc/layout/mega_moe_grad.hpp)、[任务选择](csrc/scheduler/mega_moe_grad.hpp)和[跨 rank 同步](csrc/comm/mega_moe_grad.hpp)。接口沿用 [api.md](api.md)，调用方预分配输出。

[主流程](csrc/mega_moe_grad.hpp)将设备任务分给 AIC、AIV0 和 AIV1。目录组织参考 [DeepGEMM MegaMoE](https://github.com/baimangmang3/DeepGEMM-Ascend-public/tree/5b92e1354ea343784a65ec564bdd7ff173cd4ca8/deep_gemm/include/deep_gemm)，实现位于 `deep_ep::mega_moe_grad`，编译时无需安装 DeepGEMM。

| 模块 | 职责 |
| --- | --- |
| [layout](csrc/layout/mega_moe_grad.hpp) | `Config` 定义形状，`Workspace` 用 `Buffer<T>` 描述对称窗口，`Arena` 按形状分配核内队列和计算区 |
| [scheduler](csrc/scheduler/mega_moe_grad.hpp) | 256 行分块、各核就绪队列、跨窗口任务分配 |
| [comm](csrc/comm/mega_moe_grad.hpp) | 解析行表，分发权重，执行 GET、PUT 和跨 rank 握手 |
| [simd](csrc/simd/mega_moe_grad.hpp) | SIMD 与 SIMT 向量函数，覆盖量化、激活反向和归约 |
| [ascend](csrc/ascend/gemm.hpp) | Cube C API、L1/L0 分块和[流水事件](csrc/ascend/sync.hpp) |
| [Timer](csrc/ascend/timer.hpp) | 每个核独立写入任务起止时间和坐标，[离线解析](timer.py)导出 CSV 与 Perfetto 时间线 |

## 编译设备代码

```sh
source /usr/local/Ascend/cann/set_env.sh
cd experiments/megamoegrad
bash build.sh
```

使用 CANN 9.2.1、Bisheng 和 `--npu-arch=dav-3510`，生成当前目录的 `libmegamoegrad.so`。更新设备代码后请重新构建动态库。Python 侧需要 PyTorch 和 torch_npu。[测试指南](tests/README.md)提供 CPU 基准、单卡数值与设备输入检查、`torchrun` 多卡路由回放、跨 EP 的 256 行分块精度与确定性验证，以及可选的 NPU Event 计时。

[Cube L1 流水](schedule.md#cube-的-l1-多槽流水)默认使用 4 槽。编译时可用 `MEGAMOEGRAD_L1_SLOTS=6 bash build.sh` 调整槽数，支持 2 至 6。更换槽数后请用新进程加载动态库。在仓库根目录运行 `python -m pytest -q experiments/megamoegrad/tests/test_backward.py -k l1_tile_ring` 可检查短链、跨 32 块的长链、L1 槽回绕和多核分配。就绪队列的跨 panel 情况使用[多卡 EP 用例](tests/README.md#按-ep-卡数模拟原始专家与副本)检查。

## 正向接入

正向保留原始 NPU 张量 `rows`，类型为 INT32[M,4]。每行依次存放本地物理槽、源 rank、原 token、TopK 槽。有效行按物理槽递增排列，同一槽内严格沿用正向的顺序，与 `gate_up_out` 和 `row_prob` 逐行对应。槽 0 至 L−1 属于本地原始专家，L 至 2L−1 为副本。无效路由和填充行不进入此表。`save_metadata` 只保留设备引用和正向配置，不接受 Python 行列表、专家计数或预计算的远端地址。

```python
from experiments.megamoegrad import Layout, SymBuffer, save_metadata, megamoe_backward

cfg = Layout(H, I, L, capacity, topk)
storage = torch.empty(cfg.size, dtype=torch.uint8, device=x.device)
buf = SymBuffer(cfg, storage, x, indices, prob)
buf.w1[:L].copy_(w1)
buf.w2[:L].copy_(w2)
buf.scale_1[:L].copy_(scale_1)
buf.scale_2[:L].copy_(scale_2)
meta = save_metadata(buf, rows, num_tokens=T, activation_clamp=limit, save_gate=True)
megamoe_backward(buf, dy, dx, dp, dw1, dw2, meta, gate_up_out=gate_up_out)
```

- H、I 和共享中间维为 256 的正整数倍，TopK 在 1 至 32 之间。T 可以为零，专家行数可任意，尾块由打包核补零。默认使用设备报告的 Cube 核数，可用 `cores` 指定更小的值。
- `x` 为 BF16，`indices` 为 INT32，`prob` 为 FP32，按容量分配。输出按有效 T 分配，形状见 [API](api.md)。使用 ND 连续张量，起始地址对齐 32 B。每个微批次独占 512 B 对齐的 storage。输出之间、输出与输入之间不能重叠。
- 单专家 W1、W2 采用 E4M3FN 原始字节，形状为 [H, 2I]、[I, H]。E8M0 原始字节形状为 [H/32, 2I]、[I/32, H]。四段按此顺序独立对齐 512 B。反向解码后沿实际归约轴重新量化。动态量化每 32 个值使用可容纳组内最大绝对值的最小二次幂 scale，零组使用 1。输入应为有限值。
- 第一层输出按 gate、up 两半连续排列。gate 只裁上界，up 双边裁剪，边界等号保留导数。未保存时复用正向 X 和 W1 重算并舍入到 BF16。共享专家由 `shared=True` 开启，可独立指定 `save_shared_gate`。共享权重可传 BF16 或同格式 MXFP8，省略某层梯度输出即冻结该层。
- `timer=True` 返回当前流的起止事件。传入 `timer=traces[i]` 可采集核内任务。调用异步提交，所有输入、保存量、对称窗口和映射必须保持有效至流执行完成。保存后不要重绑定或原地修改输入。原始地址写入不受 PyTorch 版本计数器保护。

## 核内 Timer

参考 [DeepGEMM 的 PipelineTimer](https://github.com/baimangmang3/DeepGEMM-Ascend-public/blob/5b92e1354ea343784a65ec564bdd7ff173cd4ca8/deep_gemm/include/deep_gemm/mega_moe_timer_device.hpp)，同一个动态库编译普通与计时两个入口，每次只启动其中一个混合核。普通入口编译期关闭打点。计时入口使用 `asc_get_system_cycle()`，不为打点额外插入 `asc_sync()`。读时钟和写记录仍有开销，评估正式性能时使用普通入口。

```python
from experiments.megamoegrad import allocate_timer

traces = allocate_timer(buf, capacity=4096)
megamoe_backward(buf, dy, dx, dp, dw1, dw2, meta, gate_up_out=gate_up_out, timer=traces[0])
```

每组按 AIC、AIV0、AIV1 顺序记录。每个任务保存起止 cycle、任务 ID、专家槽和两个坐标。专家槽 −1 为共享专家，−2 为全局任务。协议 `0x4d470002` 用任务 ID 的第 31 位标记 `ISSUE`。离线工具兼容旧协议 `0x4d470001`，保留旧记录的计时边界。

保存 BF16 Gate/Up 的 256 行满块使用 SIMD 计算 `Activation` 和 `ActivationGrad`，包含共享专家和路由专家、有截断和无截断的情况。前向每次处理 16 行 × 256 列，反向每次处理 8 行 × 256 列。尾块和重算使用通用 `SIMT`。

反向在 UB 的 [16, 89) KiB 区间存放 1 KiB 概率、两组各 4 KiB 的累加值和两个各 32 KiB 的输入输出槽。每个 lane 按原有列顺序执行 8 次 FP32 融合乘加。路由专家每 32 行写回一组累加值，暂存在当前条带的 Gate MX 输出区，共 32 KiB。待 MTE3 写回后，SIMT 从 GM 读取并执行原有 warp 归约。归约完成后 `PackZ` 覆盖该区域，所有条带就绪后 Cube 才读取 Z。共享专家跳过 dP 及暂存步骤。

两个激活阶段都计到写回完成。原始 x 的第 30 位表示 SIMD，第 31 位表示旧版展开 SIMT，两者互斥。`ActivationGrad` 第 29 位标记 8 行 SIMD，解析后 x 为行块号，y 为条带号。路由专家的 `GradDot` 单独记录每个条带的 warp 归约，`ReduceDp` 记录跨条带求和。与旧版 4 行 SIMD 或展开 SIMT 对比时，需合计同一条带的 `ActivationGrad` 和 `GradDot`，旧版本已在 `ActivationGrad` 中计入归约。

完整 256 行块使用 SIMD 双缓冲，`PackUTokens`、`PackZTokens` 每次处理 128 行 × 64 列，横向 `PackZ` 每次处理 64 行 × 128 列。三者都计到写回完成。尾块走 SIMT 补零，`PackUTokens` 计到写回完成，两个 Z 量化任务记录下发区间。原始 x 的第 31 位标记 SIMD，离线解析后 x 仍为行块号。时间线和逐核 CSV 的 `implementation` 标记实际路径。

`MakePair` 使用两个 AIV，按 `worker = 2 * core + sub_block` 分配整行。每行依次写入 X 的 H 个 E4M3 字节和 H/32 个指数、dY 的同样两段，行尾补零至 32 字节对齐。每个 AIV 在 UB 的 [16, 96) KiB 区间使用双槽，按 256 列分块直接量化 BF16。H 为 256 的倍数且不超过 6656、行数至少等于 worker 总数时启用 SIMD，其余情况沿用 SIMT。计时结束于本 AIV 写回完成，早于核间等待。原始 x 的第 31 位标识 SIMD，解析后 `x`、`y` 分别保留 worker 编号和总数，详情显示 `implementation`。

路由专家的输入由 AIV0 打包，空闲 AIV1 可协助处理已就绪的满块分片。共享专家仍由 AIV1 打包。`PackDy` 按 128 行 × 128 列重排已量化的 256 行满块，尾块用 SIMT 补齐。`PackDy`、重算时的 `PackX` 和所需的 `PackDyTokens`、`PackXTokens` 分别计到写回完成，坐标为行块号和分片号。解析器保留旧版 `ISSUE` 记录的下发语义。

共享专家的 `PackXTokens` 从原始 BF16 X 沿 token 轴每 32 行量化一次。满块用单槽 SIMD，每次搬入 128 行 × 128 列，尾块沿用 SIMT 补零。路由专家沿用 A12 的 MXFP8 输入。时间线详情的 `input_format` 区分两种输入，`implementation` 标识实际执行路径。

共享专家的 `PackW1` 和 `PackW2` 将每个 256 × 128 的 BF16 权重块分为四个 64 行分片。AIV1 在 UB 的 [16, 64.5) KiB 区间交替使用两个槽，按行每 32 列计算指数，用 FP32 缩放并按 RNE 转为 E4M3，直接写回 NZ 数据和配对指数。时间线的 `SIMD_BF16` 事件覆盖两个槽的写回。非完整块或分片数少于核组数时沿用 SIMT。

32 个核组下，`MakePair` 由 64 个 AIV 分工。SIMD 分支在元数据阶段收回事件 2、3，并在 `asc_sync()` 完成后记录结束时间。组间同步后 AIV1 可复用这两个事件和 UB 打包共享权重。共享 X 使用事件 4，八行反向使用事件 4、5。每个阶段都先收回本阶段的事件并完成写回，再由同一 AIV1 复用 UB。

TopK 为 8 且 H 为 64 的倍数时，`AIV_COMBINE` 计时到两个 SIMD 槽全部写回完成。GatherDp 在进入 Combine 前完成，dW 在 Combine 写回后复用 UB。其他配置的 `AIV_COMBINE_ISSUE` 记录 SIMT 下发区间。

`ISSUE` 记录标量侧下发区间。Cube 从输入就绪屏障后计到 GEMM 调用返回，后续 `retire` 的写回同步和发布不计入该区间。已有完成点的 Vector 和通信任务计至原有完成点。AIV0 的 `AIV_METADATA` 覆盖整个元数据构建，包含内部等待。AIC 的 `AIC_END_SYNC` 对应计算结束后的 `SyncReturns`，多卡回收阶段另记 `AIC_RETIRE_SYNC`。

| 范围 | 任务与坐标 |
| --- | --- |
| Cube | C3 DownDgrad、C4 DownWgrad、C5 GateUpDgrad、C6 GateUpWgrad 和 Recompute。每个输出 tile 记录 `(m, n)` |
| Vector | 元数据、MakePair、打包、激活与反向、dP 归约、dX 转换、Combine、权重梯度累加。就绪队列使用 `(行块号, 条带号或分片号)`，归并远端权重梯度时 x 为贡献槽。PackW1、PackW2 的 x 为 0、1、2 时分别表示 SIMT、MXFP8 SIMD 和 BF16 SIMD。Combine 的 x 为 0、1 时分别表示 SIMT、SIMD。时间线详情显示 `implementation` |
| 通信 | 每次权重发送记录 `(目标 rank, 副本编号)`，GetPair、PutDp、PutDx、PutDw1、PutDw2 记录 `(块号, 行数)`。Sync 事件包含组内汇合和跨 rank 等待 |

[采集与导出指南](tests/README.md#核内-timer-采集与离线分析)给出连续 30 次采集及离线波动检查方法。

## 跨 rank 与调度

多卡需要可由 MTE 和标量指令直接访问的对称窗口。各 rank 使用相同的 Layout，`replica_returns` 至少为任一权重持有 rank 收到的活动副本数上限。`SymBuffer.from_shmem` 在创建窗口时解析当前 SHMEM 实例的映射。也可以传入本进程已映射的 `peers` 基址。普通远端进程的 data_ptr 不能直接使用。当前支持至多 64 个 rank。

**多卡初始化**时，各 rank 在窗口首次发布前一次性清零 storage 的前 512 字节，并确保所有窗口初始化完毕。该区域保存设备端递增的代次，后续调用之间不得清零。所有 rank 必须按相同顺序使用同一组窗口，零 token 的 rank 也参与。反向调用期间无需 Host 屏障。

有副本时向 `save_metadata` 传入正向保存的 NPU INT32[R,L] 张量 `planned_input`，空槽填 −1。多卡计算端还需保留 FP32[M] 的 `row_prob`。单卡可由核内依据行映射从原始 prob 读取。正向需保证每个有效路由在全组只执行一次。A12 当前逐条展开读取，相同源 token 命中多个本地专家时会重复 GET。

### 默认按 256 行切分

[设备入口](csrc/mega_moe_grad.hpp)对每个专家槽按 256 行分块。Dgrad 使用 256×256×128，Wgrad 使用 128×256×256，每个 Wgrad 归约步对应两次 K=128 的 MX 指令。尾块补零，只回传有效行。切分与 EP 卡数无关，工作区的 512 字节对齐要求保持不变。

[设备调度器](csrc/scheduler/mega_moe_grad.hpp)对所有配置使用同一套就绪队列。H、I、共享中间维、L、有效行数和核组数决定任务网格。均衡规格可使用预计算的核间配额，其他规格按实际核组数分配。

- 每个核一次跟踪最多 32 个同类任务，处理完后继续取下一批。单槽超过 8192 行时，Wgrad 仍按递增的 K 顺序在同一个 AIC 上完成整个输出 tile。L 大于 8 时，每次扫描最多 8 对副本与原始槽。
- 未保存 GateUp 时，AIV1 打包 X 和转置的 W1，AIC 执行 Recompute。每列的 Gate 与 Up 均就绪后，AIV1 才使用这两列进行激活和反向。共享分支可独立重算，也可冻结任意一层共享梯度。
- 多卡均保存路由 GateUp、H 和 I 为 256 的倍数、W2 tile 数不少于核组数且每个原始专家至多有一个活动副本时，使用 [ownerpack](tests/OWNERPACK.md)。AIV0 在双槽内逐 tile 转换路由权重，直接写入副本通信区并保留本地副本。各卡在 SyncPlan 前投票，若任一卡不适用则全组沿用原始发送及两端打包。共享专家不参与。
- AIV0 依次发起 W2、首个 A12 块、W1 和其余 A12 块。回传优先检查 dW2、dP、dX、dW1。A7 传 BF16，A5 和 A68 传 FP32。源端先取共享 dX，再按 TopK 顺序累加各路贡献。
- 多卡已保存 Gate/Up、核组数至少 8、H 为 128 的倍数且槽内至少有两个满块时，AIV1 扫完当前窗口且没有常规任务可发，才尝试打包已收齐的路由满块。AIV0 保留原队列。两个 AIV 只竞争同一物理核的同一分片，每块新增 8 个内部调度计数。首先认领的一方完成该分片全部打包，另一方跳过。AIV1 使用单槽进行 token 方向量化。
- 认领不发布数据。8 个分片写回完成后才允许 C3 读取，随后经反向激活、C5，回退路径的 CastDx 才可复用 pair。回退时原始槽与副本共用打包权重，使用独立的输出面板。单卡、重算、小槽及尾块保留 AIV0 路径。
- dW 的每个 128 行窗口等整排输出列完成后回传。当 rank 数至少为 4、核组数 N 至少为 16 且能被 4 整除、H 和 2I 均不小于 64N 时，AIV0 分成四组。物理副本槽 s 的第 i 个窗口由 `(目标 rank + 2s + i) % 4` 组搬运。组内核从 `core / 4` 开始，每隔 N/4 个 32 KiB 块搬一次。其他配置由全部 AIV0 分担同一个窗口。发送权重的双组顺序、dP/dX 的物理行分工和最终 FP32 归并顺序保持不变。
- 满足输入打包协助条件、核组数不超过 32 时，空闲 AIV1 在输入打包后可协助满块 PutDx，先查副本再查原始槽。四个 DxReady 或 CastDx 分片完成后，两个通道用每块的认领位图竞争同一核的行条带。每核只发一次，行号仍为核号加核组数的整数倍，独立于 dW 分组。AIV1 发完并 flush 后才置完成位，AIV0 观察到该位才能移除被协助的任务。AIV1 无需等待未就绪的任务。常规路径在同核副本输入、dP、dX 清空后打开原始槽。对于使用四组 dW 且满足 dX 协助条件、由 2 到 32 个满块构成的副本，同核输入任务结束且全部块的 dX 就绪分片和 ReduceDp 已发布时，也可打开对应原始槽。此时所有依赖打包权重的 C5 已退休，副本待发数据仍保留在独立面板。两条路径均须清空所有回传才能退出。接收端仍在 SyncReturns 后合并。
- 满足 dX 协助条件的满块支持联合回传。每 16 个物理核共用一个 32 位认领字和一个完成字，低半部表示 dX，高半部表示 dP。AIV0 可先保留独立 dP，或在两者就绪时一起认领。AIV1 赢得 dX 后，仅在先前没有 dP 保留位且 ReduceDp 已写回时顺带发送 dP。每行只读取一次逆路由，按原地址写一行 BF16 dX 和一个 FP32 dP，收回两个 DMA 槽并 flush 后一次发布实际完成的结果。AIV0 依据完成位移除对应任务，若只发了 dX 则独立补发 dP。先就绪的结果可独立发送，尾块和不满足协助条件的配置仍分别发送。
- 非共享 256 行满块、核组数不超过 32、H 为 256 的倍数且不超过 8192 时，四个 DxReady 分片确认 C5 完成，发送方从独立面板读取 FP32 dX，在 UB 用原 SIMD 舍入逻辑转换为 BF16 并直接回传。尾块及不满足条件的路由块保留 CastDx 落地再发送。共享专家沿用原路径。
- PutDx 的 x 第 28 位表示融合转换，CSV 中 dx_stream=1。联合与独立融合分别显示为 SIMD_CAST_SEND_DP 和 SIMD_CAST_SEND。回放旧 dmastream 请使用其版本解析器，该版本用第 29 位标记转换。
- PutDx 的 x 坐标第 30 位标识 AIV1 协助。PutDx 的 x 第 29 位标记联合发送。一次联合发送只记录一个 PutDx，CSV 中 `joint_dp=1` 表示同时完成 dP，`assisted` 表示实际通道。AIV1 的记录在 Combine 轨道，AIV0 的记录在原轨道。
- 对单卡单轮完整记录运行 `timer.validate_dx_returns(timer.decode(raw), rows=rows, workers=workers, hidden=H)`。rows 依次为原始槽和副本槽的实际行数，空槽填 0。按逻辑结果校验每块四个同类 dX 就绪分片和一个 ReduceDp 的前驱，以及每个同核条带的唯一完成。常规路径需核验同核副本所有 PutDp 与 PutDx 的结束早于对应原始槽首次 GetPair。提前打开时，GetPair 的 x 第 30 位为 1，离线导出 cast_open，核验全部副本 dX 就绪分片、ReduceDp 已完成。禁用协助的配置传入 `assist=False`。
- 四组路径中，每个 AIV0 将两个 32 KiB UB 槽连续用于相邻的就绪 dW 任务，包括切换副本、目标 rank 和梯度层的情况。每次复用均等待对应槽的 MTE3 完成。探测到输入未到齐、分片已被 AIV1 认领或仅确认 AIV1 的 dX 或 dX/dP 联合写回时，保留两个槽。AIV0 实际开始输入打包、GetPair、独立或联合回传 dP、dX 之前，以及退出调度窗口或超时时，收回两个槽并完成写回。所有副本 dW 的源和目标在 SyncReturns 前保持独立，跨卡同步和最终累加次序不变。
- [工作区](csrc/layout/mega_moe_grad.hpp)随行数、槽数、特征维度和激活保存策略变化。每个块都要保留中间结果，长序列的临时显存需求随块数增加。Host 只查询容量。设备端解析正向表、分配副本回传槽和调度任务。
- 更新后重新构建动态库，按当前 `Layout.size` 分配对称窗口。成功执行时 `buf.used_pipeline` 为 1，`buf.used_token256` 是同一状态的兼容别名。

[多卡检查](tests/README.md)提供 EP2 和 EP32 命令。分列依赖、同步位置和固定归约次序见[调度说明](schedule.md)。

异步状态张量 `buf.status` 在流执行完成后读取。0 表示设备检查通过。位值 1 表示行顺序或索引错误，2 表示副本计划无效，4 表示 A68 槽不足，8 表示同一计算 rank 内有重复回传目标，16 表示跨 rank 等待超时。状态非零时梯度无效。超时后应结束本轮分布式作业并重新初始化窗口。

按 [DeepGEMM 的布局](https://github.com/baimangmang3/DeepGEMM-Ascend-public/blob/5b92e1354ea343784a65ec564bdd7ff173cd4ca8/deep_gemm/include/deep_gemm/layout/mega_moe.hpp) 分离缓冲区偏移和行映射。参考[昇腾 SIMD 优化指南](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/simd_operator_optimization.html)和[混合编程优化指南](https://asc.gitcode.com/guide/operator_practice/simd_simt_hybrid_optimization/overview.html)，连续归并用 SIMD，跨行量化、布局映射和离散回写用 SIMT。就绪队列在计算循环内独立推进，阶段边界仍使用跨组和跨 rank 同步。

## 独立的 CPU 就绪队列模型

以下 C11 程序使用三个 CPU 线程验证 1 AIC + 2 AIV 的任务调度与缓冲区复用协议，无需 CANN、PyTorch 或 NPU。

在仓库根目录执行以下命令。测试需要支持 pthread 的 C11 编译器，并保留断言。

```sh
cd experiments/megamoegrad
cc -std=c11 -pthread -O2 -Wall -Wextra -Werror -pedantic -Icsrc \
  tests/core_ready_test.c -o /tmp/megamoegrad_core_ready_test
timeout 15s /tmp/megamoegrad_core_ready_test
```

成功时输出 `PASS` 和实际结构体大小。测试覆盖 1,000 轮、16,000 个 tile 和 32,000 份模拟输出。它让 tile 0 的一个输入晚到，并让 AIV0 暂停读取 tile 1，直到 AIV1 独立完成该 tile 的模拟发送。测试检查 AIC 能先执行 tile 1、两个读者都能读到正确版本、结束时每个槽都已归还。模拟发送只检查数值和执行顺序，不能衡量硬件带宽或通信延时。

## 数据如何触发计算

每个核独占一份 [cv_coreq](csrc/core_ready.h)，只读的订阅表可在同类核之间共享。一个窗口最多容纳 64 个本地数据事件和 64 个本地任务。编排时为每个数据版本分配独立事件编号，跨窗口保留物理槽的代次。

1. `cv_subscribe` 建立从输入数据到消费者的映射。没有输入的任务订阅一个显式启动事件。
2. 数据可读时，消费者调用 `cv_arrive`。它忽略重复或过期的通知，只递减该数据所对应任务的剩余依赖数。最后一个依赖满足时，任务进入本核就绪位图。
3. `cv_pop` 从就绪且资源允许的任务中选择一个。受限任务保留就绪位。连续选择四个紧急任务后，下一次选择可执行的普通任务，若有的话。
4. 各输出可读时分别发布。输入的最后一次读取结束后调用 `cv_finish`。只有 `cv_consumed` 确认所有本地消费者均已完成，才向生产者归还对应槽。

[通信策略辅助函数](csrc/comm_policy.h) 提供位图选择、错位轮转和缺料判断。测试单独检查这些辅助函数，三个线程之间没有真实网络传输。

## 1C2V 握手

每路 AIV 各有一条到 AIC 的输入通道和一条从 AIC 返回的结果通道。每条通道使用两个槽。槽号由 tile 编号取模得到，同一槽按固定代次复用，不同槽允许乱序执行。

| 数据 | 可读条件 | 覆写条件 |
|---|---|---|
| AIV0、AIV1 的独立输入 | 对应 AIV 完成写入 | AIC 读完该输入 |
| AIC 的共享结果 | AIC 完成写入，分别通知两路 AIV | 两路 AIV 都已读完 |

[主机握手模型](tests/host_handshake.h) 使用 C11 acquire/release 原子操作。`2k` 表示第 k 代可写，`2k+1` 表示可读，`2k+2` 表示已归还。代次回绕前须排空并重新初始化。移植到设备时还需验证流水完成、跨核可见性、非阻塞通知和跨组负载均衡。

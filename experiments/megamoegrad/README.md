# MegaMoEGrad · Ascend 950 DT

本目录包含 [MXFP8 反向入口](backward.py)、[正向保存的映射](metadata.py) 和 [1C2V 混合核](csrc/backward.asc)。接口沿用 [api.md](api.md)，调用方预分配输出。设备代码作为仓库实验独立构建，不改变 DeepEP 安装包。

## 编译设备代码

```sh
source /usr/local/Ascend/cann/set_env.sh
cd experiments/megamoegrad
bash build.sh
```

使用 CANN 9.2.1、Bisheng 和 `--npu-arch=dav-3510`，生成当前目录的 `libmegamoegrad.so`。主机架构变化时需在目标环境重新构建。Python 侧需要 PyTorch 和 torch_npu。运行数值对照时，在仓库根目录执行 `python -m pytest experiments/megamoegrad/tests/test_backward.py`。该用例覆盖单卡计算和副本地址构造，不能验证跨卡可见性。

## 正向接入

正向按本轮实际执行顺序导出 `rows_by_slot`，含 L 个原始槽和 L 个副本槽。每槽只列有效行，每行是 `(源 rank, token, TopK 槽)`，槽内顺序与 `gate_up_out` 相同。以下示例使用调用方已有的正向输入和路由结果，完整的构造示例见[数值用例](tests/test_backward.py)。

```python
from experiments.megamoegrad import Layout, SymBuffer, save_metadata, megamoe_backward

cfg = Layout(H, I, L, capacity, topk)
storage = torch.empty(cfg.size, dtype=torch.uint8, device=x.device)
buf = SymBuffer(cfg, storage, x, indices, prob)
buf.w1[:L].copy_(w1)
buf.w2[:L].copy_(w2)
buf.scale_1[:L].copy_(scale_1)
buf.scale_2[:L].copy_(scale_2)
meta = save_metadata(buf, rows_by_slot, num_tokens=T, activation_clamp=limit, save_gate=True)
megamoe_backward(buf, dy, dx, dp, dw1, dw2, meta, gate_up_out=gate_up_out)
```

- H、I 和共享中间维为 256 的正整数倍，TopK 在 1 至 32 之间。T 可以为零，专家行数可任意，尾块由打包核补零。默认使用设备报告的 Cube 核数，可用 `cores` 指定更小的值。
- `x` 为 BF16，`indices` 为 INT32，`prob` 为 FP32，按容量分配。输出按有效 T 分配，形状见 [API](api.md)。使用 ND 连续张量，起始地址对齐 32 B。每个微批次独占 512 B 对齐的 storage。输出之间、输出与输入之间不能重叠。
- 单专家 W1、W2 采用 E4M3FN 原始字节，形状为 [H, 2I]、[I, H]。E8M0 原始字节形状为 [H/32, 2I]、[I/32, H]。四段按此顺序独立对齐 512 B。反向解码后沿实际归约轴重新量化。动态量化每 32 个值使用可容纳组内最大绝对值的最小二次幂 scale，零组使用 1。输入应为有限值。
- 第一层输出按 gate、up 两半连续排列。gate 只裁上界，up 双边裁剪，边界等号保留导数。未保存时复用正向 X 和 W1 重算并舍入到 BF16。共享专家由 `shared=True` 开启，可独立指定 `save_shared_gate`。共享权重可传 BF16 或同格式 MXFP8，省略某层梯度输出即冻结该层。
- `timer=True` 返回当前流的起止事件。调用异步提交，所有输入、保存量、对称窗口和映射必须保持有效至流执行完成。保存后不要重绑定或原地修改输入。原始地址写入不受 PyTorch 版本计数器保护。

## 跨 rank 与调度

多卡需要已初始化的 MTE 对称窗口。各 rank 使用相同的 Layout，`replica_returns` 至少为任一权重持有 rank 收到的活动副本数上限。`SymBuffer.from_shmem` 可接收当前 SHMEM 实例的 ctypes 动态库句柄、已分配的对称张量及 rank、world。也可以显式传入本进程映射的 `peers` 地址和有序的 `fence()` 回调。普通远端进程的 data_ptr 不能直接使用。

正向传入一致的 `planned_input` 和 `active_replicas` 两张 [R,L] 表，按计算端行序传入 FP32 `row_prob`。正向需保证每个有效路由在全组只执行一次。反向沿用行表和副本归属，不再读取 indices 或交换计数。A12 当前逐条展开读取，相同源 token 命中多个本地专家时会重复 GET。

1. AIV1 打包 X 和 dO，AIV0 合并下发 A34。所有 rank 在源行和副本权重就绪后执行第一次流上屏障。
2. AIV0 用双缓冲预取下一槽 A12，并回传 A5、A7 和 A68。AIC 通过 [C API](csrc/gemm.hpp) 执行 C3/C4/C5/C6，dX 用 64×256×128，dW 用 128×256×128。C3 的 FIX 写 GM，AIV1 复用 dU 计算激活梯度和 dP。
3. 第二次流上屏障确认回传可见后，AIV1 在 W 端逐份累加 FP32 dW，在 S 端合并路由和共享 dX。无效路由的 dP、dX 贡献为零。

按 [DeepGEMM 的布局](https://github.com/baimangmang3/DeepGEMM-Ascend-public/blob/5b92e1354ea343784a65ec564bdd7ff173cd4ca8/deep_gemm/include/deep_gemm/layout/mega_moe.hpp) 分离缓冲区偏移和行映射。参考[昇腾 SIMD 优化指南](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/simd_operator_optimization.html)和[混合编程优化指南](https://asc.gitcode.com/guide/operator_practice/simd_simt_hybrid_optimization/overview.html)，连续归并用 SIMD，跨行量化、布局映射和离散回写用 SIMT。当前按专家提交固定阶段，核内使用组内握手和全 AIV 同步。[schedule.md](schedule.md) 的按 tile 动态选任务、分片额度与 URMA 非直访传输尚未接入。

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

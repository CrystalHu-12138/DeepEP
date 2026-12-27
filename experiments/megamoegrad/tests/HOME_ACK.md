# 原始槽批量确认

直接基线为双行 dX `b02bfd4`，只叠加 `eabdf09` 的 AIV0 原始槽确认。两臂都保留双行读取、独立的远端 dX 写入和联合 dP。执行依据是实际槽状态，未增加固定形状调度、预处理、跨卡握手或 Host 操作。没有引入 dW 协助。

## 安全条件

1. `layout::Block` 的 row_claim 和 row_sent 位于本地 scratch 的 arena.block。每个非空槽使用独立 block 区间。前向检查占用的 visited 退役后，vf_clear_queues 清空整个 control_bytes，随后 sync_groups、SyncPlan 和状态检查完成才运行流水。沿用原有同流工作区生命周期与 SyncReturns、SyncRetire。不得让并发调用共享同一份在用的 scratch。
2. 每个 16 核 bank 的低、高半字分别给同一核 dX、dP。row_claim 只是预留，不能确认。row_sent 的唯一发布点为 RowStripe::put_dx。原有 dX 原子认领选出唯一写者，只有该写者在未观察到先行的 dP 预留且 dP 已就绪时才联合发送。send 完成 flush 后才计时结束并执行 asc_atomic_or。独立 dP 不写这个高位。
3. 同一代内 row_sent 只做按位或。读路径复用现有 asc_load_dev 和 DSB_DDR，在每个槽读取后、修改私有位图前执行屏障。低高两位必须在同一次同地址读取里同时出现。看不到位时交回原逐笔逻辑。可见性假设与旧 issue_rows 读取同一完成字一致，不把另一个地址上的认领当成数据发布。跳过的 dP 预留不影响其他写者，因为 dX 唯一写者已完成，dP 的独立竞争者只有当前 AIV0。
4. 每窗口 pending_dw 先包含全部副本。普通路径检查初始化或确认空槽后才允许清位，改选后也检查实际目标的两层 dW 窗口。所有分页用完才会为空。最后一个待发 dW 清掉后，仍须 opened 全满且 pending 为零才能批量处理。这里指本核已下发，未强行等待持有的 DMA 槽。
5. 只读一次每个符合条件的 home，候选是本核 dX、dP 同时未完成的交集。只清当前读到双位的私有项。该槽没有输入、两路行任务都空时才完成。独立 dP、部分发布、只认领、尾块、跨页、空槽、重算或不满足协助条件的部分保留原路径。保留发送确认、超时、最后一次 pipe.drain 及两次跨卡同步。没有改动浮点计算、规约顺序、载荷与逐条结果写入。

## 构建与检查

在 `experiments/megamoegrad` 下运行。复现本节两臂时均关闭后续的 [dW 目标交错](DW_QUEUE.md)。

```bash
source /usr/local/Ascend/cann/set_env.sh
MEGAMOEGRAD_DW_QUEUE=0 bash build.sh /tmp/dxack.so
MEGAMOEGRAD_DW_QUEUE=0 MEGAMOEGRAD_HOME_ACK=0 bash build.sh /tmp/dxstride.so
python3 -B tests/test_dx_stream.py
python3 -B tests/test_pipeline.py
python3 -B tests/test_dw_group.py
python3 -B tests/test_timer.py
```

CPU 调度测试覆盖三轮队列清零、两个 16 核 bank、64 线程竞争、31 号高位、单项完成、跨页回退、改选、未确认超时及排空。CPU 模拟不能证明设备时序。上板需先做原有逐位精度、重复性、跨代哨兵与多轮依赖检查，失败即停止正式测量。不得改变既有连续下发和无额外同步的测试流程。

在标准 EP8 运行根目录，对已保存的 30 轮 Timer 文件离线运行。关闭开关的对照去掉 `--home-ack`。

```bash
python3 -B src/experiments/megamoegrad/tests/runner/check_ownerpack.py --dx-stride --home-ack > dxack.json
```

保留原有 owner 生产与发布、dW 全覆盖、dX/dP 逐条归属与时序检查。两臂均核对 16384 次双行读取、32768 行 dX 及 dP、C4/C6 全列下发与发送边界、两路 AIV 的 dW 归约顺序及同步边界。列下发时间无法独自证明 FIX 已退休，设备仍按原有逐列完成字决定发送。

每轮 `tail` 按 AIV0 进入 SyncReturns 的时刻降序排列，分别给出最后一笔 dW 后到首次实际行发送的间隔、剩余物理发送次数和服务时间。没有实际发送时，间隔计算到 SyncReturns。候选还会输出 `ack` 与最晚核的 `last`。核验将每个确认位追溯到本轮同核、同槽、同块 AIV1 的联合 PutDx。发送完成戳须不晚于本槽确认结束戳。前五轮单列。正式成绩另取无 Timer 的 kernel_details 第 6～30 轮。

## 诊断事件

每个窗口每个 AIV0 至多新增 `2 × count + 2` 条。AIC、AIV1 不增加事件。按槽计时，不对每次轮询打点。关闭 Timer 后不执行诊断读取、计数或时间戳。AIV0 的 AckDrain 对原来的最终排空计时，没有额外的 DMA 等待。

| 设备事件 | x | y |
|---|---|---|
| AckEarly | 未确认 dX 或 dP 的并集 | 两者都待确认且已观察到双位的块 |
| AckHome | 处理前并集 | 实际批量确认块 |
| AckEarlySkip / AckSkip | 已建队的剩余 dX 数 | 已建队的剩余 dP 数 |
| AckScans | dW 队列清空后开始的外层趟数 | 其中原始槽逐条回传尝试未取得进展的次数 |
| AckDrain | 清空后原始槽逐条回传尝试数 | 排空前是否持有 dW 信用 |

首轮观察在软件确认本窗口没有待发 dW 的当趟结束，不能等同于最后一次 MTE3 的物理完成时刻。若开槽或输入条件未满足，先做一次只读 AckEarly，随后只做一次 AckHome。否则 AckHome 自身就是首轮观察。每槽依次读，观察不具有整卡原子性。first_skipped 非零时首轮掩码统计不含跳过槽。fallback 是处理后仍需原路径的块数，attempts 和 misses 是实际尝试次数。

双行 dX 两批第 19 轮最晚 AIV0 从最后一笔 dW 到 SyncReturns 分别为 112.475 和 102.727 µs。64 条积压是待验证估计。检查 first_pending、first_available、confirmed、passes、misses、batch_us、drain_us 和 post_dw_us，并重选所有核中的末核。若观察前已清空、主要成本在排空、尾段收益转移到其他核，或正式无计时整核没有可重复改善，停止扩展。

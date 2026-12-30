# AIV0 的两层 dW 目标交错

候选基线为 dxack `8d396dcdcd4274a9d6af94e8ca192ce8395e137b`。本轮仅调整已就绪的分组 dW 队首选择，对应 dwqueue-study 的 q-both。freeAll 是该轮换的乐观计价情景，假定访问免费且新增开销可以被原有空档吸收。设备执行保留全部访问和依赖，不使用回放中的时间、最晚核、已知目标或未来负载。

## 设备路径

- 只在本核当前窗口的全部原始槽已经打开、窗口多于一个槽且已有四组物理分工时使用。开槽依据仍为原有的输入和行发布条件。此时该窗口的每个非空副本已经初始化并释放输入，空槽没有 dW。一次性从私有队列建立两个非空位图，此后只在原有 pop 完成整个滑窗时清位。窗口切换重新建立位图。
- 原调用顺序保留。打包、开槽、行抢占、同槽 dW2 优先和逐列完成字照常执行。主任务已经就绪才允许改选。以组内 worker 对当前窗口大小取余作为初始游标，在当前槽之后的同层非空槽中环选。跳过同目标只读本地元数据。最多检查一个不同目标的队首，任一列未就绪立即发主任务。命中后游标移至候选的下一槽。两层共享原有连续改选上限，两次后必发主任务。只改变本核的下发顺序。
- 未激活、单槽、全宽传输和关闭开关走旧路径。物理写者、FP32 有效字节、两槽信用、dX/dP 协助、原始槽确认、归约顺序、超时排空和同步都不变。候选实际发送后才清该层位图。仅当被选槽两层工作全部下发才允许清 pending_dw。无新等待、原子认领、跨核消息和外部接口改动。

## 构建与离线回归

在 experiments/megamoegrad 目录用相同 CANN 环境生成两臂。标准构建默认开启交错，关闭对照保留双行 dX 和原始槽确认。

```bash
source /usr/local/Ascend/cann/set_env.sh
bash build.sh /tmp/dwqueue.so
MEGAMOEGRAD_DW_QUEUE=0 bash build.sh /tmp/dxack-control.so
python3 -B tests/test_timer.py
python3 -B tests/test_dw_group.py
python3 -B tests/test_pipeline.py
```

## Timer

保持每个 PutDw1、PutDw2 原有的完成时间，选槽发生在原有的 DSB 和 PUT 起点之前。标记复用同一条记录，不新增事件或等待。无标记的旧记录、关闭对照和未激活段沿用原协议。关闭 Timer 后不读取诊断时钟、不计算统计字段。

|字段|解释|
|---|---|
|dw_primary、dw_primary_slot|原目标 rank 及主槽，实际目标与槽仍为 target_rank、slot|
|dw_probe、dw_visits|候选前向距离，零表示无异目标探测。访问数含同目标的本地跳过|
|dw_hit、dw_forced|是否改选及是否因连续两次改选而强制回主槽|
|dw_select_cycles、dw_saturated|从主任务已就绪至选定发送者，含候选检查，不含提交、更新位图和一次性建表。以 32 周期向下取整，4064 表示达到编码上限|

y 位 14～19、20～22、23～25、26、27 分别记录原目标、候选距离、访问数、强制回主槽、交错启用。行号由 uint32 维度除以 128 得到，x 的低 25 位足够容纳全部合法行号，高 7 位记录选槽时间。每核 select_lower_us 只给出选槽总耗时下界。有饱和记录时不能据此判定探测免费。

## 两批对照

基线为同机 dxack、dxackrep，正式八卡逐轮最大值的中位分别为 9836.378 和 9814.341 µs。保留原 EP8 均衡输入、精度、逐位重复性、跨代及累加检查。先执行原精度组，任一失败即停止。正式组与 Timer 组独立，各组使用现有连续下发方式。一次 AllReduce 和唯一一次 NPU 同步后，同流 20 次预分配的 20000 × 30000 exp、30 次算子，无额外同步。离线逐卡检查 kernel_details 的 30 条记录，仅统计第 6～30 轮的最小值、中位数、最大值、CV、同轮卡差和异常。建议同机复测两批并运行关闭对照。

在各自已经采集完整 Timer 的运行根目录执行对应命令。历史对照也可用本版解析器和脚本只读复核。

```bash
python3 -B src/experiments/megamoegrad/tests/runner/check_ownerpack.py --dx-stride --home-ack --dw-queue > dwqueue.json
python3 -B src/experiments/megamoegrad/tests/runner/check_ownerpack.py --dx-stride --home-ack > dxack-control.json
```

检查 30 轮并单列前 5 轮，原有 owner、C4/C6 全列下发、dW 唯一覆盖、dX/dP、确认位、同步和累加顺序均须通过。按每核实际打开时刻重建当前层非空槽、候选游标、原目标、实际写者、访问数和改选预算。首笔交错前可能沿用旧路径的 0～2 次改选，脚本保留所有相容状态直至下一次主槽发送。从设备 Timer 无法证明未选中队首的完成字在当时是否可见，原逐列检查仍是唯一就绪依据。

每轮 queue 给出启动笔数、探测、命中、dW1 命中、强制回主槽和选槽时间下界。tail 按 AIV0 进入 SyncReturns 时刻降序排列，包含逐核统计。return_profile 按本源有效字节记录 50%、90%、100% 完成时刻、末段目标分布、同目标 dW 在途数。该项使用 check_ep32.forward_fixture 的均衡来源顺序，仅用于该用例的离线诊断。各卡时间相对本卡 Kernel 起点。关注最晚核和最晚源是否一起提前，不能把目标份额的下降当成吞吐提升。

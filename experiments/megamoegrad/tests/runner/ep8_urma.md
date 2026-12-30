# 950DT 上的 MegaMoEGrad EP8 流水测试

本轮起点为 PR #2 的 3b3b06aa。单机 8 张 Ascend 950DT，每卡 28 组 AIC、AIV0、AIV1。保留原有 32 组路径。新增的 28 组模式使用 28 个 QP，每个远端方向的 QP 由对应物理核管理。

## 复现

在独立工作树里加载 CANN 和本机已安装的 DeepEP 虚拟环境，设置 SHMEM_HOME 指向与运行时匹配的非 Relay SHMEM 源码。实测环境为 CANN 9.2.1、torch 2.10.0、torch_npu 2.10.0.post7，使用机器现有 DeepEP wheel 及其配套 SHMEM，后者版本为 89b76a211a5229c55f14b86c3f90499c56d98885。PR 代码只编译 MegaMoEGrad。

从 experiments/megamoegrad 目录执行。每次指定一个未使用的输出路径，以下示例分别运行基础调度、按行完成 Wgrad 和分核对照。测试入口会检查八卡是否空闲，脚本按精度、普通 profiling、Timer 顺序运行，再离线检查。每个版本的 stamps 约 5 GiB。

```bash
MEGAMOEGRAD_CARDS=0,1 MEGAMOEGRAD_QPS=32 bash tests/runner/ep8_urma.sh /path/to/ep2
bash tests/runner/ep8_urma.sh /path/to/u2
MEGAMOEGRAD_WIDE_DW=1 MEGAMOEGRAD_ROW_DW=1 \
    bash tests/runner/ep8_urma.sh /path/to/u15
MEGAMOEGRAD_WIDE_DW=1 MEGAMOEGRAD_DGRAD_CORES=12 \
    bash tests/runner/ep8_urma.sh /path/to/u17
MEGAMOEGRAD_WIDE_DW=1 MEGAMOEGRAD_DGRAD_CORES=12 MEGAMOEGRAD_ROW_DW=1 \
    MEGAMOEGRAD_PAIR_DX=1 bash tests/runner/ep8_urma.sh /path/to/u21
```

### 流水实验参数

表中的变量都带有 `MEGAMOEGRAD_` 前缀。每次对照都从干净的 shell 启动，保留输出目录中的 build.env 和源码快照。

| 参数 | 作用 |
|---|---|
| WIDE_DW | 1 将路由 Wgrad 的两个相邻 128 行块合并为 256 行，2 同时作用于共享专家。回放仍沿用原来的分片和确认位。 |
| ROW_DW | C6 优先计算同一行，满足整行就绪条件后即可发送。 |
| DGRAD_CORES | 在 28 个核中为路由 Dgrad 分配指定数量的核，余下的核负责路由 Wgrad。0 使用混合调度。 |
| SHARED_TEAM | 与 WIDE_DW=2 和分核配合，把共享 Wgrad 限定到 Wgrad 核组。 |
| FIX_PAIR | 2 允许前一块写回和下一块取数并行，FIX 完成并执行内存屏障后发布结果。 |
| PAIR_DX | 为相邻且目标不同的 dX 分片使用两个缓冲区，每个目标独立等待 URMA 完成。 |
| PRIVATE_ROWS | 单缓冲且发送端独占行任务时，从核内队列直接消费行任务。 |
| DW_SWEEP | AIV0 在向量任务结束时额外扫描一次已确认的 dW 分片。 |
| UNROLL_RING | 使用 4 个 L1 槽时展开完整循环，余数路径使用逐步调度。 |

脚本默认的测试参数为 balanced FlexBal、seq 4096、hidden 3584、ffn 1792、topk 8、每 rank 8 个原始专家和 8 个副本、seed 20260825、融合共享专家、MX 权重、保留 BF16 门控输入。使用原始 CPU 精度参考。实测批次在设备验证前用相同参考函数预计算 CPU 结果和门控输入，以减少每次启动时间。参考快照及哈希单独归档，不依赖预计算即可复现。

## 约束及校验

- 权重拉取由权重所属 rank 通过 URMA Write 响应。权重和 scale 分开提交，在 Quiet 之后发布完成标志。发送核清理队列状态，再将 QP 交还同组的通信核。
- Combine 的远端 BF16 dX 始终通过 URMA 发送。原有独立的 FP32 dP 仍走标量写回。Dispatch 仍由原先的 GetPair 读入 X、dY 和 scale。
- dW 从已注册的 FP32 源以 URMA 写入原有接收槽。每个副本保留 294 个分片，每个分片为 262144 字节。维护每个 peer 的提交数、完成顺序和确认位。归约仍按贡献者原顺序执行。
- 256 行 Wgrad 保持两条逻辑 128 行的寻址和确认，原始 K 累加顺序不变。共享专家保持 128 行。按行分配仅改变 C6 任务顺序。分核仅对路由专家生效。
- 性能使用一次 AllReduce、一次设备同步、同流连续 20 个 exp 和 30 个算子。初始化与校验在外。两批均在最后一次提交后注册流回调，回调触发后才释放资源。普通 profiling 不启用内核 Timer。HCCL 首次建链内部流同步在实际 AllReduce 之前，由离线脚本单独核对。
- 离线以 msprof 的 op_summary 作为设备任务明细，对照主机 API 时序。每卡 30 个目标核必须完整、按序、同流。只取第 6 至 30 轮，每轮取八卡最大耗时。保留异常样本，使用总体标准差计算 CV，以每卡 1.5 倍四分位距标记异常。

## 带宽与流水

双卡模式下，按实际可用卡号设置 `MEGAMOEGRAD_CARDS`，按物理核组数选择 28 或 32 个 QP。两卡均衡路由时每卡远端行数为 16384，每卡单向载荷为 1014136832 B，300 GB/s 对应 3380.456 µs。脚本核对精度数据中的 EP 数、性能数据的 rank 数和逐轮 dX 远端行数。

沿用 [EP2 单向口径](ep2_bandwidth.md)。单卡单向有 28672 条远端路由。权重和 scale 158957568 B，dW 616562688 B，BF16 dX 加 FP32 dP 205635584 B，Dispatch 211943424 B。总计 1193099264 B，排除本地路由、控制字、对齐和反向流量。300 GB/s 需要慢卡 P50 不超过 3976.998 µs。

- analyze_ep8.py 计算每个 rank 每轮的阶段耗时，并给出最晚进入 SyncReturns 的核和尾部。Timer 时间在各卡内相对本卡起点计算，不比较不同卡的绝对时钟。
- pipeline_ep8.py 取每轮最晚进入 SyncReturns 的卡，对齐输入、W2、C3、激活梯度、C5、dX 和 dW 确认。输出时间间隔、每 250 µs 的平均活跃核数和并行区间。区间表示软件可见任务。未打点间隙包含排队及调度开销。不同阶段可能重叠，不能相加换算整算子收益。
- pipeline.json 的 matrix 按核组给出路由矩阵发射和写回用时。tail 中 queued 和 sending 取最后完成的 dX 分片，after_ready 从所有 dX 就绪算起。最终完成的分片有可能比其他分片更早就绪。
- windows_ep8.py 用 6～11 轮与 12～30 轮诊断耗时变化，正式汇总仍取 25 轮。若另行启用频率采集，独立进程在普通 profiling 期间运行 sample_clocks.py，随后 frequency_ep8.py 将查询中点映射到各卡设备时间。两个脚本均以输出目录为位置参数。
- check_data_flag.py 检查 8 × 30 步的矩阵任务覆盖、写回顺序、权重发布、QP 交还、dW 确认及归约顺序、dX 逆路由和事件容量。直接源提交使用 --direct。

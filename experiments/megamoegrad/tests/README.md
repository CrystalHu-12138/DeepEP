# MegaMoEGrad 测试

用例沿用 [DeepEP FlexBal 训练测试](https://github.com/wanhaozhang/DeepEP/tree/162c2abd19694287264ab0023ef6f54592c067ef/experiments/megamoe/tests/w8a8) 的路由生成、物理槽参考计算、权重归并和多卡统计方式，按本分支的 MXFP8 反向接口构造输入。以下命令从仓库根目录执行。

## CPU 基准

可先运行 `python experiments/megamoegrad/tests/test_pipeline.py`。它用 C++17 编译实际调度器，模拟就绪信号，在 1、3、32、64 个核组下检查任务的坐标、覆盖和唯一性，包括单槽 8193 行、共享分支 16385 行、GateUp 重算和冻结共享梯度。该项不依赖 CANN 或 PyTorch。

调度测试还覆盖 AIV0 和 AIV1 先后认领同一输入分片、首块晚到、跨 32 项窗口、尾块、重算和单卡回退。实际计算队列必须先发可执行的常规任务，只有空闲 AIV1 能协助路由输入打包。
运行 `python experiments/megamoegrad/tests/test_dw_group.py` 在 CPU 上执行 dW 调度和 DMA 地址循环。模拟 DMA 逐个核对 32 KiB 块的源、目的和唯一性，同时检查缺列阻塞、组内步长、长窗口、双缓冲奇偶交替、中途收尾重启、Timer 开关和全核回退。调度测试同时核对跨窗口的权重发送和 dP/dX。

运行 `python experiments/megamoegrad/tests/test_combine.py` 可用 C++17 在 CPU 上逐位对比八路 SIMD Combine 和原 SIMT 路径，覆盖共享分支、跨面板、尾列、舍入中点、低 16 KiB 保留区和 dW 事件隔离。

运行 `python experiments/megamoegrad/tests/test_mx_pack.py` 可逐字节对照 dY 横向重排、FP32 U/Z 的 token 方向量化和 Z 的横向量化，比较 SIMD 和 SIMT 的 NZ 数据与配对指数，并检查舍入中点、全零组、UB 上下界和事件回收。dY 用例覆盖 H 为 256、768、3584，逐分片检查写入区域和 256 种指数值。

同一测试还将 `MakePair` 与原 SIMT 逐字节比较，覆盖两个 BF16 输入、每 32 列的指数、行尾补零、不同 worker 分配、舍入中点及全部有限 BF16 峰值。检查 UB 的两端和事件回收，并验证小行数和超宽的回退条件。

连续复用测试以 64 个 worker 执行 4096 × 3584 的 `MakePair`，随后保留 UB 内容，按顺序执行共享 W2、X、W1 打包。W2 和 W1 分别为 1792 × 3584、3584 × 3584，使用 32 个 AIV1，X 按 8 个分片处理。各阶段逐字节对照 SIMT，并检查 UB 边界与事件回收。`test_pipeline.py` 另检查 W1、W2 的 BF16 和 MXFP8 输入、小矩阵回退、重算路径与完成事件。

运行 `python experiments/megamoegrad/tests/test_activation.py` 可在 CPU 上逐位核对 SIMD 前反向与 SIMT。反向对照按 Bisheng 生成的两个 FFMA 位置显式使用融合乘加，逐位比较两路 Z 和每行 32 个 lane 在归约前的累加值，同时检查 UB 边界和事件回收。CPU 共用数学库，设备端的指数、除法和 warp 归约需要另行对照。`test_backward.py::test_saved_activation_unbounded_clamp` 在设备上比较无限截断与 FP32 最大截断值两种配置。

后续参考测试需要支持 `torch.float8_e4m3fn` 的 PyTorch、pytest 和 NumPy。CPU 用例不依赖 torch_npu，也不加载设备动态库。

```sh
python -m pytest -q experiments/megamoegrad/tests/test_reference.py
```

[reference.py](reference.py) 生成正向留存数据。路由表按计算 rank 的物理槽排列，记录来源 rank、token 和 TopK 位置。每个槽独立执行 32 元素分组的 MX 量化、SwiGLU 反向和两层矩阵乘。dX、dP 按逆映射回到源 token。dW 先计算本地原始槽，再按计算 rank 和副本槽顺序累加到权重持有端。跨槽合并后再量化会改变 Wgrad 结果。

CPU 测试用自动求导核对激活截断、边界点和零概率下的 dP，并检查 MX 尾组、逆映射唯一性、四个物理槽归并到一个专家、EP32 行数、回放文件和计时统计。测试生成的 `rows`、`row_prob`、`planned_input` 和可选激活模拟正向输出。它不调用真实的正向算子或 FlexBal 规划器。反向算子的元数据解析和任务调度仍全部在设备端执行。

## 单卡

在 `experiments/megamoegrad` 目录可独立验证 `MakePair`。探针在两个 AIV 上先后运行原 SIMT 和生产代码，逐字节核对 X、dY 的数据、指数和行尾填充，并检查输出保护行、worker 编号、总数和完成事件。该探针会读回数据，仅用于精度校验。

```sh
source /usr/local/Ascend/cann/set_env.sh
bisheng -DMEGAMOEGRAD_L1_SLOTS=4 -x asc --npu-arch=dav-3510 -std=c++17 -O3 -fPIC -shared \
    -Icsrc -I"$ASCEND_HOME_PATH/include" tests/make_pair_probe.asc \
    -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime -o /tmp/make_pair_probe.so
python tests/check_make_pair.py /tmp/make_pair_probe.so --device 0 --cores 32
```

共 8 组，前 6 组走 SIMD，包含 4096 × 3584、非均匀行数和 6656 列上界。后 2 组验证行数不足、6912 列时的 SIMT 回退。每组均应输出 `MX=0 SF=0 PAD=0`。

在 `experiments/megamoegrad` 目录运行独立 `ActivationGrad` 精度探针。每组在同一 AIV1 上先执行基线 SIMT，再执行 8 行 SIMD。无截断时基线使用展开 SIMT，有限截断时使用通用 SIMT。两路都调用实际的 `PackZ`、`PackZTokens` 和所需的 `ReduceDp`，同时校验完成事件。路由 SIMD 每个条带还需紧接一条 `GradDot`，共享分支跳过这一步。探针读回设备结果，仅用于精度校验。

```sh
source /usr/local/Ascend/cann/set_env.sh
bisheng -DMEGAMOEGRAD_L1_SLOTS=4 -x asc --npu-arch=dav-3510 -std=c++17 -O3 -fPIC -shared \
    -Icsrc -I"$ASCEND_HOME_PATH/include" tests/activation_grad_probe.asc \
    -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime -o /tmp/activation_grad_probe.so
python tests/check_activation_grad.py /tmp/activation_grad_probe.so --device 0 --seed 47
```

探针使用随机 BF16 Gate/Up、FP32 dU 和概率，并插入正负零、截断边界、零概率和单位概率。宽度 256 和 1792、共享和路由两种模式、无限和 1、2.71828 三种截断共 12 组。每组的差异数均应为 0。`Gate`、`Up` 比较两条 Z 的 FP32 位模式，`row`、`token` 比较两种方向的 MX 数据与配对指数。路由模式还比较逐条带的 `partial` 和最终 `dP`，共享模式检查 `dP_writes` 为 0。

在 `experiments/megamoegrad` 目录单独验证共享 BF16 权重。探针在同一 AIV1 上分别执行 SIMT 和 SIMD，检查 `PackW1`、`PackW2` 的完成事件和写回结果。两种实际矩阵尺寸、分片不均、舍入中点、全部有限 BF16 峰值这五组均应输出 `MX=0 SF=0`。探针读回数据，仅用于精度校验。

```sh
source /usr/local/Ascend/cann/set_env.sh
bisheng -DMEGAMOEGRAD_L1_SLOTS=4 -x asc --npu-arch=dav-3510 -std=c++17 -O3 -fPIC -shared \
    -Icsrc -I"$ASCEND_HOME_PATH/include" tests/bf16_weight_probe.asc \
    -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime -o /tmp/bf16_weight_probe.so
python tests/check_bf16_weight.py /tmp/bf16_weight_probe.so --device 0 --cores 32
```

在 `experiments/megamoegrad` 目录运行以下命令可逐字节核对共享专家 `PackXTokens`。八个 AIV1 分片分别执行原 SIMT 和 BF16 SIMD，检查随机值、舍入中点、正负零、所有有限 BF16 峰值及大范围指数。每组应输出 `MX=0 SF=0`。探针仅用于精度校验，CPU 对照在 `tests/test_mx_pack.py`。

```sh
source /usr/local/Ascend/cann/set_env.sh
bisheng -DMEGAMOEGRAD_L1_SLOTS=4 -x asc --npu-arch=dav-3510 -std=c++17 -O3 -fPIC -shared \
    -Icsrc -I"$ASCEND_HOME_PATH/include" tests/bf16_tokens_probe.asc \
    -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime -o /tmp/bf16_tokens_probe.so
python tests/check_bf16_tokens.py /tmp/bf16_tokens_probe.so --device 0
```

在 `experiments/megamoegrad` 目录可单独验证前向 Activation。精度探针在同一 AIV1 依次执行 SIMT、SIMD，两次都做相同的 U 量化。输出 `FP32`、`MX`、`SF` 分别为 U 的 FP32 位模式、MXFP8 数据和指数的差异数量。探针会读回结果，仅用于精度验证。整核路径与尾块覆盖见 `test_backward.py::test_saved_activation_timer`。

```sh
source /usr/local/Ascend/cann/set_env.sh
bisheng -DMEGAMOEGRAD_L1_SLOTS=4 -x asc --npu-arch=dav-3510 -std=c++17 -O3 -fPIC -shared \
    -Icsrc -I"$ASCEND_HOME_PATH/include" tests/activation_probe.asc \
    -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime -o /tmp/activation_probe.so
python tests/check_activation.py /tmp/activation_probe.so --device 0
```

在 950 DT 上准备匹配的 CANN、PyTorch、torch_npu，先构建本分支的反向动态库。

```sh
source /usr/local/Ascend/cann/set_env.sh
(cd experiments/megamoegrad && bash build.sh)
python -m pytest -q experiments/megamoegrad/tests/test_backward.py
runner=experiments/megamoegrad/tests/run_megamoegrad.py
python "$runner" --seq 513 --shared-expert fused --save-gmm1-output none --swiglu-limit 1
```

单卡覆盖保存与重算两路激活、BF16/MX 共享权重、仅请求共享第一层梯度、无有效 token、全丢弃路由、跨 256 行块累加和单槽 8193 行长链。异常用例检查行索引越界、未分配副本、重复回传、上下文被覆盖及输入输出重叠。

## 多卡随机精度

多卡额外需要从本分支以 `DEEPEP_BUILD_MEGAMOE=ON` 构建并安装 DeepEP wheel。每个进程绑定一张可见 NPU。各 rank 使用同一 `DEEPEP_SHMEM_ENDPOINT`，选择 rank 0 可达的 IPv4 地址与空闲端口，和 torchrun 的端口分开。运行脚本时应使用已安装的 DeepEP 原生扩展。

```sh
runner=experiments/megamoegrad/tests/run_megamoegrad.py
export DEEPEP_SHMEM_ENDPOINT=tcp://127.0.0.1:19877
torchrun --standalone --nproc-per-node=8 "$runner" \
  --routing-mode imbalanced --flexbal --shared-expert fused --shared-weight mx \
  --save-shared-gate-up --swiglu-limit 1 --output reports/ep8-hot.json
torchrun --standalone --nproc-per-node=8 "$runner" \
  --routing-mode rank-balanced-empty --flexbal --save-gmm1-output none \
  --shared-expert fused --no-save-shared-gate-up --output reports/ep8-empty.json
```

小规模默认每卡 129 个 token、H=I=256、TopK=2、两个本地专家。每个进程用相同的种子生成各 rank 的 CPU 输入，适合随机精度回归。用 `--seq`、`--hidden`、`--ffn`、`--topk`、`--expert-per-rank` 和 `--seed` 调整。

| `--routing-mode` | 覆盖范围 |
| --- | --- |
| `balanced` | 全局轮转 |
| `random` | 每个 token 随机选择互不重复的专家 |
| `imbalanced` | 所有 rank 访问专家 0，TopK 大于 1 时丢弃最后一个 token 的末路 |
| `rank-balanced-random` | 各目标 rank 的总行数相同，rank 内随机选专家 |
| `rank-balanced-empty` | 仅使用各目标 rank 的第一个专家 |
| `rank-balanced-tails` | 各目标 rank 的首个专家仅接收 TopK 行，其余行进入第二个专家 |

`--flexbal` 将同一逻辑专家的行分配给原始槽和远端副本。热点模式把专家 0 分到所有 rank，其他模式为每个专家安排至多一个远端副本。三种 rank-balanced 分布在切分前保证各 rank 负载相等。

回放使用 `--routes path.npy` 读取 INT32 的 `[world, seq, topk]` 逻辑专家 ID，或用 `--routes path.npz --route-key skew --microbatch 0` 选择 `[microbatch, world, seq, topk]` 中的一批。形状须与命令行匹配，-1 代表丢弃。文件仅替换路由，权重和输入仍由种子生成。各 rank 在启动前核对所选路由的摘要。

## EP 主用例：回放 FlexBal 设备规划和量化权重

`--ep N`、`--case ep` 和 `--case epN` 默认读取 `reports/flexbal-epN`，也可用 `--flexbal-input DIR` 指定。导出与反向分开运行，避免两个版本的 DeepEP 扩展在同一进程加载。缺少快照时会报错，不会自动切换到固定副本。

1. 在 [wanhaozhang/DeepEP 4776adff](https://github.com/wanhaozhang/DeepEP/tree/4776adffea3123eb87b076011b2055a9bbc19699) 对应的 W8A8 FlexBal wheel 环境里导出。以下命令从本 PR 仓库根目录运行，`FLEXBAL_ROOT` 指向该版本源码。使用新目录，多机时所有 rank 需要看到全部文件。

```sh
tests=experiments/megamoegrad/tests
torchrun --standalone --nproc-per-node=8 "$tests/export_flexbal.py" \
  --root "$FLEXBAL_ROOT" --output reports/flexbal-ep8 --routing-mode imbalanced
```

导出使用上游 `make_inputs`、`regression_routes`、设备 `rank_plan` 和 `prepare_w8a8_weights(weight_quant="2d")`。与 `run_flexbal_training.py --flexbal --flexbal-planner device --fuse-shared-and-redispatch` 对齐。默认 seed 20260825、随机权重、FP32 路由概率，默认路由为 balanced，可能没有副本。支持六种生成路由、`--flexbal-proportional` 和 `--max-recv-tokens`。EP8 默认每卡 8 个原始专家，全局共 64 个。与全局 256 专家的 EP8 对比时，两步都传 `--expert-per-rank 32`。

2. 切回本 PR 的 MegaMoEGrad 环境，使用相同 EP 和尺寸进行精度验证。

```sh
torchrun --standalone --nproc-per-node=8 experiments/megamoegrad/tests/run_megamoegrad.py \
  --ep 8 --output reports/ep8.json
```

每个 rank 文件保存逻辑与物理 ID、副本映射、X、dY、概率和路由/共享专家的 MXFP8 数据与 Scale。回放先检查所有 rank 的批次和物理 ID，再按物理槽、源 rank、token、TopK 位置排列反向元数据。只对实际参与计算的副本分配归主容量。`slot_rows` 给出槽位行数，`replica_experts` 中 -1 为空槽。导出不执行完整训练，Gate/Up 和梯度仍由本 PR 的独立 CPU 参考实现计算，大尺寸需要充足的主机内存和准备时间。快照只从可信来源读取。

CPU 回归可运行 `python -m pytest -q experiments/megamoegrad/tests/test_flexbal_snapshot.py`。

## 旧解析用例（显式指定 --analytical）

使用 `--analytical` 按 torchrun 的 `WORLD_SIZE` 生成固定路由和副本表。以下命令在两张卡上运行，每卡 8 个原始专家，并从另一张卡拉取 8 个专家。

```sh
EP=2
runner=experiments/megamoegrad/tests/run_megamoegrad.py
export DEEPEP_SHMEM_ENDPOINT=tcp://127.0.0.1:19877
torchrun --standalone --nproc-per-node="$EP" "$runner" \
  --ep "$EP" --analytical --expert-per-rank 8 --output "reports/ep${EP}.json"
```

- 默认 H=3584、I=1792、4096 个 token、TopK=8、每卡 L=8，启用共享分支并保存两路 BF16 激活。可通过 `--hidden`、`--ffn`、`--seq`、`--topk`、`--expert-per-rank` 调整。要求至少两卡，TopK 不超过 EP × L，每卡路由条数至少为 2L，确保所有原始槽和副本槽均有输入。
- 每卡只持有 L 个原始专家。副本槽 j 从距离为 `1 + (L - 1 + j) % (EP - 1)` 的前序 rank 拉取其原始专家 j。每个专家恰有一份远端副本。EP2 的两张卡分别拉取专家 8 至 15 和 0 至 7。EP 较大时，L 个副本分散到多个对端。TopK 大于 EP 时同一 token 再次访问同一卡会换一个专家。
- 默认每卡共 32768 条路由，16 个物理槽各 2048 行。报告的 `ranks[].replica_experts` 给出拉取的逻辑专家 ID，`ranks[].slot_rows` 按原始槽在前、副本槽在后的顺序列出行数。可用 `--routing-mode rank-balanced-tails` 调整部分槽的行数，同时保持每卡总行数不变。
- 按 256 行切分，EP 卡数决定副本映射。默认规格下，EP2 和 EP32 均检查 `used_pipeline=true`，并逐字节比较重复运行的输出。小尺寸、重算和单槽超过 8192 行也都检查同一套就绪队列。报告中 `block_rows` 记录分块行数，`used_token256` 兼容原有读者。

### EP32 多节点示例

以下示例每节点 8 卡，共 4 个节点。各节点设置相同的 `MASTER_ADDR` 和不同的 `NODE_RANK`（0 至 3）。需要所有 rank 之间可通过 MTE 直接寻址。单机 32 卡可改成 `torchrun --standalone --nproc-per-node=32`。

```sh
runner=experiments/megamoegrad/tests/run_megamoegrad.py
export DEEPEP_SHMEM_ENDPOINT="tcp://${MASTER_ADDR}:19877"
torchrun --nnodes=4 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port=19876 "$runner" \
  --case ep32 --analytical --routing-mode rank-balanced-tails --output reports/ep32-tails.json
```

[check_ep32.py](check_ep32.py) 用每列或每行仅一个非零元素的权重矩阵和按专家变化的二次幂增益，直接推导六项梯度。默认 TopK=8 时首路概率为 0，第二路为 1/4，其余为 1/8。EP32 默认形状的 `rank-balanced-tails` 将前两个物理槽改为 2040 和 2056 行。

已有对称窗口时也可以直接调用 `check_ep32(storage, peers, rank, barrier, tails=True)`。每个 rank 须提供独占的全新窗口和同一组 peer 映射，`barrier` 在每次启动前同步所有 rank。命令行入口使用 DeepEP 训练运行时分配窗口，通过 [PyTorch 内部存储接口](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/_C/__init__.pyi.in) 借用设备内存，依赖匹配的 PyTorch 与 torch_npu 版本。

## 判定与计时

- 每次启动检查 `status` 和 `used_pipeline`。覆盖模式将输出预填 NaN，累加模式将权重梯度预填 1。两种模式均独立启动两次，逐字节比较对应输出。
- 小规模和 FlexBal 回放逐张量检查有限值，路由 dW 逐个原始专家检查。误差要求为 `||actual - ref||₂ ≤ 0.01 × ||ref||₂ + 1e-5`，额外检查被丢弃的 dP 为零，空专家权重梯度保持预期初值。`--analytical` 的 dX 和四项权重梯度要求精确相等，dP 的绝对和相对容差均为 `1e-5`。
- 默认检查精度和确定性。rank 0 打印 JSON，`--output` 另存同一报告。报告包括物理行数、各梯度最大绝对误差和相对 L2 误差。任何状态、路径、精度或重复性检查失败都会使作业异常退出。

## 单算子性能测试

在已加载 CANN 环境、`msprof` 可用的机器上运行。各 rank 由独立的 `msprof` 进程采集。修改 `EP` 可以切换模拟卡数。

```sh
runner=experiments/megamoegrad/tests/run_megamoegrad.py
EP=8
export DEEPEP_SHMEM_ENDPOINT=tcp://127.0.0.1:19877
torchrun --standalone --nproc-per-node="$EP" "$runner" \
  --ep "$EP" --perf --profile-dir reports/raw --output "reports/ep${EP}-perf.json"
# 单卡使用小规模用例
python "$runner" --perf --output reports/small-perf.json
```

`--perf` 单独测普通核，跳过精度计算与校验。保留 `--loops 30` 作为等价入口。额外算子预热及其他正数循环次数会被拒绝。精度验证需单独执行一次不带性能参数的命令。

采集进程预分配输入输出、工作区和两个 `[20000, 30000]` FP32 张量。各 rank 发起一次 HCCL AllReduce，随后仅调用一次 `torch.npu.synchronize()`。在同一条流上对相同输入连续下发 20 次 exp，再连续下发 30 次反向。批次内和末尾不打 Event、不读状态、不插入屏障或同步。性能子进程设置 `TASK_QUEUE_ENABLE=0`，让 PyTorch 的 exp 与直接调用 C 接口的反向按序下发，同时设置 `ASCEND_LAUNCH_BLOCKING=0`。

批次提交函数直接返回。多卡独立进程退出时，DeepEP 的 `Runtime.close()` 会等待流完成以安全释放对称窗口，清理时间不计入目标核耗时。已有长驻运行时时可以直接调用 `case.enqueue_batch(group=hccl_group)`，窗口由调用方继续持有。

父进程在采集进程退出后读取每个 rank 独立目录中的 `kernel_details*.csv`。独立 CANN msprof 导出 `op_summary*.csv` 时，使用其中目标核的 Task Start Time 和 Task Duration。只接受同一入口的 30 个独立时间戳，按时间排序后保留第 6～30 次。报告保留原始文件路径、每卡 25 个样本、最小值、中位数、最大值、变异系数、异常 rank 和轮次、每轮最快与最慢卡的耗时差以及最大差距。总体均值、P50、P95 使用各轮最慢卡耗时。详见下方离线分析。

## 核内 Timer 采集与离线分析

先重新运行 `bash build.sh`。在已有 HCCL 进程组和对称窗口的测试环境中，所有 rank 使用相同的窗口代次和调用顺序。以下示例复用已准备好的 `DeviceCase`。进程组必须和窗口的 rank 顺序一致，默认使用已初始化的 HCCL 全局组。仅用于 CPU 协调的 `StoreGroup` 不能执行 AllReduce。

```python
# case 来自 prepare_ep32(...) 或 prepare_random(...)
traces = case.enqueue_timer(group=hccl_group, capacity=4096)
```

该接口提前分配输出、工作区、每次独立的 Timer 缓冲区及两个 `[20000, 30000]` FP32 张量。AllReduce 后执行唯一一次 `torch.npu.synchronize()`，在当前流连续下发 20 次 exp 和 30 次反向，直接返回设备张量。不要在采集过程中或末尾追加同步、精度检查、主机等待或读回。保留输入和映射至设备完成使用。

快照导出放在采集流程外。可事先分配同形状、同类型的锁页 CPU 缓冲区 `snapshot`，在采集窗口外用同一条流异步提交 `snapshot.copy_(traces, non_blocking=True)`。仅在外部流程确认拷贝完成后保存 `np.save(f"rank{rank}.npy", snapshot.numpy())`，也可直接调用 `export_trace(snapshot[i], directory, step=i+1)`。解码器拒绝设备张量、异常状态、协议不匹配、缺失核和容量溢出。容量不足时增大 `capacity` 后重新采集。

```sh
cd experiments/megamoegrad
python timer.py rank0.npy reports/timer
python timer.py --kernel-details rank0/kernel_details.csv rank1/kernel_details.csv
python tests/test_timer.py -v
```

- [ownerpack 专项核验](OWNERPACK.md) 区分逐 tile 发送下发、双槽排空、唯一发布与副本接收，回退仍使用 SendW 和 PackW。
- [双行 dX 与原始槽批量确认](HOME_ACK.md) 的候选使用 `--dx-stride --home-ack`，关闭批量确认的对照仅传 `--dx-stride`。
- 单次快照导出第 1 次，连续采集只导出第 6～30 次。每轮的 `.csv` 保存逐核任务、原始 cycle、微秒、事件族和计时类别，`.summary.csv` 按核类型和任务汇总。每个 rank 的时间原点独立，不能直接对齐不同卡的绝对时间。
- `.json` 可用 MindStudio Insight 或 Perfetto 打开。按 [DeepGEMM 的顺序](https://github.com/baimangmang3/DeepGEMM-Ascend-public/blob/5b92e1354ea343784a65ec564bdd7ff173cd4ca8/deep_gemm/mega/timer.py) 为每个 `group_XX` 排列 `AIC_0`、`AIV_0`、`AIV_1_Dispatch`、`AIV_1_SwiGLU`、`AIV_1_Combine`。反向的跨卡传输在 AIV0，AIV1 三轨分别展示输入准备、激活及梯度、结果归并。没有独立 CQE 任务时不建 CQE 轨。
- 动态事件在各物理核内按事件族从 0 编号，共享专家单独编号。点击事件可查 `stage`、`slot`、`x`、`y` 和原始序号 `index`。整核区间和 AIV0 元数据子任务用同轨标记表示，时长在 `args.duration_us`。
- 路由 `PackDy`、`PackDyTokens` 和 `PackXTokens` 以 `lane` 记录执行通道。AIV1 协助时原始 x 的第 30 位为 1，解析后保留块号，时间线显示 `assisted=true`，逐核 CSV 显示 `assisted=1`。共享和旧记录不计入协助量。按每个 `(stage, slot, x, y)` 跨通道检查唯一性，同一分片的各阶段应落在同一核与通道。实际协助量随就绪顺序变化。
- 路由满块的 `DxReady` 标记 C5 已完成，实际转换计入 `PutDx`，其 x 第 28 位对应 `dx_stream=1`。独立与联合融合分别导出 `SIMD_CAST_SEND` 和 `SIMD_CAST_SEND_DP`。回退时记录 `CastDx`，发送的第 28 位为零。`test_dx_stream.py` 逐位核验转换、联合 dP、目标路由和未写填充区。
- `PutDx` 的原始 x 第 30 位表示 AIV1 协助，第 29 位表示联合 dP。每次联合发送只记录一个物理区间，独立的 dP 仍记录为 `PutDp`。CSV 和时间线中 `joint_dp` 标记联合发送，`result_mask` 的 1、2、3 分别表示 dX、dP、两者均完成，`stripe_rows` 是该物理核负责的实际行数。运行 `python experiments/megamoegrad/tests/test_dw_group.py` 核对联合路径和独立回退的 dX 地址、dP 位模式和目标地址。
- 对解码结果调用 `timer.validate_dx_returns(events, rows=slot_rows, workers=workers, hidden=H)`。联合记录同时占用 dX 和 dP 两个逻辑键，须晚于同块四个同类就绪分片（DxReady 或 CastDx）和 ReduceDp，重复记录任一结果均报错。常规路径等同核副本两类结果都完成后才能开始对应原始槽 GetPair。提前开槽的 GetPair 在 x 第 30 位记录 `cast_open=1`，须等对应副本全部块的 dX 就绪分片和 ReduceDp 完成。两条路径都要核对回传的唯一性和最终完成，dW 可继续回传。旧版摘录可只提供提前开槽依赖的副本 ReduceDp，含联合记录的轨迹必须提供全部 ReduceDp。
- `timer.row_return_stats(events, hidden=3584)` 返回逻辑条带数 `dx`、`dp`、联合数 `joint`、联合比例 `joint_fraction` 和物理区间数 `physical`。默认 EP8 单卡每轮应有 4096 个 dX 和 4096 个 dP 逻辑条带，物理区间数为 8192 减联合数。`service_cycles` 按物理区间累计，仅表示各核服务量。`dx_bytes` 和 `dp_bytes` 按每行 2H 字节和 4 字节计算，包含本卡目标，不含对齐填充。跨卡带宽仍需依据逆路由排除本卡目标。
- PutDw1/2 的原始 y 中，第 28 位标记复用前一任务的 DMA 槽，第 29 位表示包含目标 rank，第 30 位标记四组路径，位 8～13 为目标 rank。旧记录仍按原坐标解码。CSV 和时间线显示 `group4` 或 `all_cores`、`target_rank`、`dw_group`、`dw_worker`、`dw_workers` 和 `dw_continued`。解码后的 x 是物理行窗号，y 是 128 行。
- 四组路径的计时入口逐个窗口等待 MTE3 写回后打点，记录完成时间并保留两个 DMA 槽的事件状态。普通入口省去这次标量等待，允许下一窗口的 MTE2 与上一窗口的 MTE3 重叠。用计时入口核对覆盖和连续任务数，用普通入口的 `kernel_details` 评估实际收益。
- `test_pipeline.py` 覆盖未到齐的输入、AIV1 已认领的分片、AIV0 实际开始打包和延迟回传确认。`test_dw_group.py` 分开模拟两条 AIV 通道的 DMA 槽，检查 AIV0 确认 AIV1 联合回传时保留 dW 两个槽，亲自回传或补发 dP 前收回两个槽。
- 对完整单轮记录调用 `timer.check_dw_returns(timer.decode(raw), H, I, replicas, expected_groups=4)`。其中 `replicas` 将本卡每个有行的物理副本槽映射到其原始专家所在 rank。全核回退用 `expected_groups=1`。该检查拒绝缺失、重复、错组、错对端和意外路径。32 核组、8 个非空副本、H=3584、I=1792 时，四组路径每个窗口 8 条记录，PutDw1 共 1792 条、PutDw2 共 896 条。
- `.tasks.csv` 给出每项任务最早起点到最晚终点的跨度，包含中间的等待或其他工作。带 `ISSUE` 的任务终点只代表下发结束。同一专家同一 GEMM 合并全部 tile，其他任务按专家槽和坐标分组。并行或嵌套任务的耗时不可相加作为算子延迟。
- 历史波次数据可用 `python timer.py worker-0.npz reports/timer --worker-step 19` 单独转换第 19 轮。仅展示当时采集的专家任务活跃区间，`joined_cycles` 保存从波次开始到汇合的周期数。该格式没有完整的元数据、收尾和指令下发时间戳。
- `--kernel-details` 使用外部 profiler 导出的文件，按 rank 顺序传入。每份文件应包含单一入口的 30 次调用。脚本按开始时间排序，剔除前 5 次，报告各 rank 的最小值、中位数、最大值和变异系数，并用 1.5 倍四分位距标记异常轮次。检查各轮最快与最慢 rank 的差距和最大差距所在轮次。样本不完整或混用普通与计时入口时应重新采集。
- 离线测试使用 NumPy、Python 3.10+ 和 C++17 编译器。设备端结果一致性回归位于 `test_backward.py::test_timer_preserves_pipeline_results`，与性能采集分开执行。

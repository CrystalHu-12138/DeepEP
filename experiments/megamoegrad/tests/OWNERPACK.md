# Ownerpack 单独对照

基线为 streamjoint cc4f737。只改变路由权重生成和 A34，保留双槽 dW、流式 dX、联合 dP、提前开槽条件、共享权重和 FP32 归约顺序。没有新增主机同步或跨步缓存。

## 生产与消费

- 每张卡的 BindPlan 按真实活动请求标记 home。多目标请求同一 home、未保存路由 GateUp、单卡、非完整 tile 或 W2 tile 少于物理核数均否决本轮优化。SyncPlan 前在原控制区空隙 640 写入各卡投票，ExchangeStatus 只读各卡投票，在本地 644 写交集，组同步后各角色读取同一选择。状态位 672、权重起点 1024、所有对称地址和原始输入视图不变。私有 Slot 增加一个清零标记，使用本版工作区查询。
- 原始输入仍为 W1、W2、scale1、scale2。每次取 256×128 个 E4M3 和 8×128 个 E8M0，用原 vf_mx_weight 重新分组，生成 32768 B NZ 及 1024 B 配对 scale，逐字节复用同一份 UB 结果。每 tile 共 33792 B，即 66×512 B。AIV0 使用 [16,148) KiB 两个 66 KiB 槽，每槽输入、输出各 33 KiB。MTE2 → V → MTE3 顺序不变，远端和本地两个写入全部排在返还槽事件之前。发完本核分片才排空，既不等待原始槽 GetPair，也不等待整个 PackW 结束才发第一片。
- N=H×I。W2 从 0 开始，占 N×33/32 B。W1 紧随，占 2N×33/32 B。总长度等于原 A34 步长，均为 512 B 倍数。原始专家读私有 packed[home]，副本读本卡对称 weights[L+j]，不再交替覆盖同一私有区。后 L 个槽由通信独占，不能解释为原始 ND 输入。未被请求的 home 保留原 AIV1 转换。零行 home 只要有活动请求也会发送。共享 BF16、重算和其他回退读取原格式。
- 每个 t 只归 t % workers。每核沿用 W2、首块 GetPair、W1、其余 GetPair 的原顺序。每个分片模板结束时等两个 MTE3 槽并 flush，然后在 home 的 packed2 或 packed1 原子加一。最后一个核唯一发布远端 ready，按现有协议交接，接收侧使用 DSB 后逐核确认。C3/C5 仍检查全部核计数及输入或激活依赖。AIV0 生成权重不读远端 ready，不等待 AIV1 或 C3/C5。副本消费不阻塞发送。SyncReturns 和 SyncRetire 不变。
- 本地测试覆盖 32 核乱序完成、空 home、重复请求和重算否决、不同核数、含溢出与舍入边界的双写逐位比对、哨兵及事件负例。CPU 模拟不证明实际跨卡时序。

## 专项核验

在具有 src、precision 和 timer 的采集根目录执行，或将脚本复制到同一根目录。使用本版 timer.py。

```sh
python3 src/experiments/megamoegrad/tests/runner/check_ownerpack.py > ownerpack.json
```

- OwnerTileW2/W1 是融合转换和两次写出的下发区间，x 是 tile，y 是 peer×L+j。OwnerDrainW2/W1 单独计末尾排空时间，OwnerPublishW2/W1 计唯一发布，两者的 x、y 为 peer、j。AcceptW2/W1 在接收端 AIV1 记录确认，slot 为 L+j。只比较同卡时间戳。逐卡用同一份精度计划核对收发，不能由事件证明跨卡字节正确。
- 均衡 EP8 每卡每轮 8×(196+392)=4704 个 tile，158957568 B，512 个排空、16 个发布、512 个确认。共享 PackW 保留。脚本复核 dW 归属、dX/dP 和提前开槽。前五轮单列，正式统计仅用第 6～30 轮无 Timer 的 kernel_details。
- 实验前固定判据。先独立做多次精度检查，零差和全量归属通过后再看性能。旧路径在相同 home 和副本均活跃时，按原始发送读写及两端打包读写计算为 6P，融合后为 3P，P=158957568 B，省 476872704 B 逻辑 GM 访问。跨卡字节不变。原 AIV1 少做两端转换，AIV0 增加 SIMD、非连续 MTE2 和一次本地写，可能拖慢首个 C3 与 A12。
- 对照两批 cc4f737 正式 10.120715、10.112862 ms。rank 0 第 19 轮原首个副本 C3 下发结束为 1020.262、1001.639 µs，末次 SendW 结束为 2433.350、2310.280 µs。核对 first_replica_c3_us、last_publish_us、latest_aiv0_us、max_aiv0_service_us。若首个副本 C3、末次发送或最后 AIV0 退化耗尽 113 µs 保守预算，停止组合。该预算来自假设 dW 同降 20% 的模型，不能直接视为单项提速。两批正式慢卡未改善则不宣称性能收益。

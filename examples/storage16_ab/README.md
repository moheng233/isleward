# Chunk16 CPU 存储 A/B：复跑协议

只测实体 CPU 内容存储。旧模型是正确性参照，也是单列的旧 `32³` 编辑/扫描/持有成本；两种候选共用 `Chunk16` CoW、Brick-major 次序、事务和目录，只改变混合叶密铺/块内稀疏编码。无 GPU、渲染发布、网络或跨实体原子事务。**本例不决定生产布局。**

## 运行

仓库根目录、仓库现有 Rust 工具链和 Python 3 标准库。先构建固定二进制，再逐配置启新进程。输出目录必须尚不存在，不覆盖原始证据。

```sh
cargo test --locked -p voxel --test storage16_oracle
cargo build --release --locked --example storage16_ab

# 9 个新进程串行：每深度依序运行 legacy、dense、sparse。
python3 -B scripts/storage16_ab.py --out results/storage16-primary \
  --layouts legacy,dense,sparse --retains 1,3,6 --rounds 120 --warmup 2 --scan-reps 5

# 深度 3 反序；验证二进制 SHA-256、参数与逐样本输入/输出签名仍一致。
python3 -B scripts/storage16_ab.py --out results/storage16-reverse \
  --layouts sparse,dense --retains 3 --rounds 120 --warmup 2 --scan-reps 5 \
  --compare results/storage16-primary/summary.json

# 单配置功能冒烟（仍是全岛；不作性能基线）。
python3 -B scripts/storage16_ab.py --out results/storage16-smoke \
  --layouts sparse --retains 3 --rounds 1 --warmup 1 --scan-reps 1
```

`--binary` 可指定被冻结的可执行文件路径；也可直接向 `target/release/examples/storage16_ab --layout dense --retain 3` 取 JSONL。正式跑不与编译、GPU 或其他基准重叠。runner 对每个子进程保留 JSONL、stderr、参数、退出码、二进制和原始文件 SHA-256；程序校验或 runner 复核失败即非零退出，已产出的行、错误和未通过摘要留在输出目录。不要拿未完成配置作对照。

## 输入、回放与核验

- 每个进程调用 `isleward::demo::island::world(24301, DVec3::ZERO)`；不可换用重写的地形、缩图或只把岛的计数写入日志。生成物为岛和四架飞机，非空旧块应为 `[20742,24,24,24,24]`，岛占用 `355311360`。在每个非空旧块的八个八分体中各取两个不对称探针，对比完整符号；这不是宣称遍历了每个候选体素。冷清点还核对岛体 `316` Sector、`115664` 个非空 Chunk16（`43044` 均质、`72620` 混合）、`1513968` 个混合砖，与混合纯载荷 `72620×8192` / `1513968×128 B`。飞机不计入这些岛体锚点。
- 冻结前从同一旧模型 clone 出独立旧仓库，先回放所有事务。逐事务用前后旧快照得到被操作坐标的完整符号序列哈希、各 Chunk16 **净**脏砖掩码和旧块坐标；坐标和掩码用 `div_euclid` / `rem_euclid` 推导，不用新解码器。新布局从旧快照直接导入，验证后**丢弃旧源**。比较使用同一事务次序并检查实体、generation、事务号、版本、按 `(x,y,z)` 排好的整个差分。旧模型检查其自己的 `32³` 脏集，不伪造 `16³` 脏日志。
- 每轮四个事务分别发布，每项有 `--rounds` 个正式样本；不是把四项混在一个分位数里。① 从岛中固定种子拒绝空气、选未挖过的分散坐标，每次挖一格。② 四架飞机轮转，在实体局部同一 Chunk16 的 64 个砖各取一点，重复覆盖 8 遍，共 512 次写；飞机再次轮到时翻转最终材质。③ 岛上跑道闭区间 `(-31,-30,23)..(30,30,23)`，材质 31/23 交替；`3782` 格、`256` 净脏砖、`16` Chunk16、`4` 旧块均验。④ 岛上闭区间 `(256,-288,64)..(319,-241,79)` 批量建造/换材质，`64×48×16=49152` 格，12 个对齐叶。两端应用的是同一次 `fill`，不是一边发 49152 个事务。
- 最终快照上单线程读两类相同查询。六邻域：8192 个确定性中心，75% 属岛、25% 均分四架飞机，各查六个相邻点，49152 次读。大范围：岛内跨 Sector 的 `512×256×24` 窗口（含跑道和塔），以及每架飞机 `72×96×24` 局部盒，合计 `3809280` 次读；以 Z、Y、X 循环，X 连续，无步长跳点，没有称为“扫描全岛”。扫描器同样计顺序哈希，结果与最终旧模型比对。每个 pass 输出 `reads/ns/content_hash`；吞吐 `Σreads/Σduration`（M 读/秒）。
- 所有编辑均从版本 1 的五个真实根继续；一个“旧世界版本”是五个实体快照的组合，未改实体共享。开始请求前，若已满先验证队首被该事务覆盖的所有位置的旧内容哈希，然后单独计时 drop；入队本次基线。发布后保有目标及最近精确 `min(tx,retain)` 个旧世界状态。最后逐项验证并排空。每一轮中的实体提交是独立事务，组合根仅用于持有测试，不是实现了跨实体原子发布。

## 原始字段和成本边界

| 字段 | 口径 |
|---|---|
| `request_to_publish_ns` | 同线程 `Instant`，从开始 `begin_edit` 前到新目标根已安装可读；含 `set/fill`、发布和候选自身的阶段仪表。不包括生成、旧 oracle、分配器计数快照读取、队列维护、退休、验证、输出及终局扫描。不是输入事件到 tick 或 GPU 的端到端时间。|
| `begin_write_ns` / `publish_ns` | 同一请求中以结束 `set/fill` 的采样为分界，相加等于该请求整体时间；**分位数不能相加**。每项去预热，按 nearest-rank `ceil(p·n)` 算 p50/p95/p99，不把单次或单机尾值当承诺。|
| `metrics16` | 产品候选返回的实际工作：`expand_ns`（首次分配/展开/填充）、`seal_ns`（净差、分类和封存）、`directory_ns`（实际目录分组/重建）；另报展开叶数、从旧混合载荷复制的字节、累计私有工作载荷、净差比较砖数、封存叶数和封存后的混合纯载荷、稀疏编码实际写入的 `packed_bytes`，及根、Sector、Region 复制数。均质重复填充不是从旧载荷复制；密铺封存移交工作体也不是再复制 8192 B。分段不是完整互斥 CPU 帐单，不能代替整体延迟。旧版无此插桩，值为 `null`。|
| `alloc_calls`, `alloc_requested_bytes` | 同一个可执行使用 `#[global_allocator]` 包装 `System`，三条路径全程插桩。只计成功的 Rust `alloc`、`alloc_zeroed`、`realloc`；realloc 在本列按**新**尺寸计一次，在 live 列只增减尺寸差。成功申请量不是复制量；看不到 allocator 内部临时双份、碎片/size class、栈、驱动或系统物理驻留。不据此推 RSS。|
| `steady_store_requested_bytes` | 五实体初始存储的实测申请量 + 从准备完成基线起的进程 live 增量；每项在目标发布、差分与校验临时对象已丢弃、旧根仍在时取样。稳定非存储输入、语料、预分配队列/样本/输出缓冲均已在基线，固定扣除。对旧 `32³` 同样含模型自己的 revision 日志，不把旧模型当作额外保存所有版本。`heap_baseline` 公开扣除项与初始 store；`fixture` 分列旧源和语料。|
| `request_peak_store_requested_bytes` | 一次请求窗内，逐次成功申请后观测的 live 最大值减同一固定扣除额，含事务工作区、目录暂态与返回差分；与“发布后旧版共存”稳态峰独立。`complete` 仅对正式行取两类峰。生成时新旧并存不进入上述峰。|
| `retired_before_request`, `drain` | `tx_being_preserved` 指本次释放的是哪一笔事务的**基线世界**。计时只包裹丢弃它的五个根，`released_bytes` 是该时段 Rust 实际 live 降量；仍被共享的对象不会误算已释放。末尾 `drain` 不丢失最后几个旧版。|
| `cold_retained` | 开始单版以及末尾“当前 + 全部旧版”两次做全树共享身份去重，均**不进**发布/退休/扫描时钟。新布局列出目录、叶及其中的混合纯载荷、稀疏均质符号。旧 `32³` 仅列 `Slot::retained_chunk_bytes` 的唯一 Chunk 租约（包含 Arc 头与 Chunk 实际拥有的分配，不含模型目录/日志），不能与新树总字节直接比较。两方整存储的横比请用前两行的相同 `System` 口径。|

编辑验证按统一顺序置于计时窗外：每次重读请求所覆盖的坐标，退休前重读旧版本；无热路径全岛清点。这个访问节奏影响缓存，结果描述的是**这组回放**，不是无仪表、无验证客户端或未知玩法比例。扫描时间含公共循环、寻址和顺序哈希。短功能冒烟只验证门禁与输出，不用于选型。

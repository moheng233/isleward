# STATUS — voxel_render 重构进度

> 更新于 2026-08-09
> 契约文档：[`crates/voxel_render/PLAN.md`](crates/voxel_render/PLAN.md)（v2 分阶段实施清单 §15）

## 当前阶段

**Phase 3 完成**（CPU 区域展开和合并 oracle）——`CanonicalGreedy` 神谕落地、CPU 区域展开与合并 oracle 发布、增量重建与全量重建逐字节一致。

**计划已转向 v2**（2026-08-09）：废弃 v1 的 GPU G0-G6 平面展开/合并路线，改为“**CPU 直接矩形生成 + 自适应实体合并 + 全局调度**”。新计划见 [PLAN.md](crates/voxel_render/PLAN.md) v2，核心变化：

- **跳过 GPU 平面展开/合并**：GPU 不再执行 G0-G6 compute 网格化，合并逻辑全部留在 CPU。
- **去掉条带中间层与 PlaneGrid 展开**：CPU 编辑时直接从体素生成矩形 IR。
- **模板实例 CPU 预展开**：不再上传 `SHAPE_TEMPLATES` 到 GPU，CPU 直接生成三角形顶点/索引。
- **自适应合并 profile**：按空间实体大小选择 32³/64³/128³/256³，上限 256，不再全局固定。
- **区块级 LOD**：LOD0（全分辨率）+ LOD1（降采样矩形）。
- **延迟渲染 GBuffer**：矩形/模板输出到 GBuffer，延迟光照。
- **全局调度器**：新增 `MeshScheduler`（网格化）与 `RenderScheduler`（渲染）手写管理器，由游戏层手动调度，双向反馈，异步网格化；不依赖 bootstarp_ecs 的 system/Resource（该 crate 后续也会重构）。
- **多空间实体**：空岛/载具/门均为动态空间实体，每实体一个渲染单元，Transform 从 hecs World 查询（hecs 仅作 EC 存储）。

```text
Phase 0 基线与契约冻结 ......... ✅ 完成（v1）
Phase 1 共享形状表面和 IR ....... ✅ 完成（v1）
Phase 2 CPU 条带/模板池/脏日志 ... ✅ 完成（v1）
Phase 3 CPU 区域展开和合并 oracle . ✅ 完成（v1，保留为全量对照）

v2 新阶段（PLAN.md v2 §15）：
Phase A 自适应 MergeProfile + CPU 直接矩形 ⬜ 未开始
Phase B 模板 CPU 预展开 ................... ⬜ 未开始
Phase C GPU ABI 与实体缓冲 ................ ⬜ 未开始
Phase D 矩形 Vertex Pulling + GBuffer ..... ⬜ 未开始
Phase E 模板三角形渲染 + GBuffer .......... ⬜ 未开始
Phase F Compute 剔除 + Indirect ........... ⬜ 未开始
Phase G 区块级 LOD ........................ ⬜ 未开始
Phase H 全局调度器与多空间实体集成 ......... ⬜ 未开始
Phase I 延迟渲染光照与优化（后续） ......... ⬜ 未开始
```

## 已完成

### Phase 0：基线与契约冻结 ✅（v1）

**目标**：消除旧 tile 语义漂移，冻结共享坐标、版本和依赖边界。

落点：

- `crates/voxel/src/consts.rs`
  - 新增 `BLOCK_SIZE` / `BLOCK_SHIFT`（存储区块尺寸统一入口）
  - 新增 `STORAGE_REGION_BLOCKS_AXIS=8` / `STORAGE_REGION_SHIFT=3`（存储层 `RegionKey` 组织契约，独立于渲染 profile）
  - 新增 `RegionProfile` trait / `Profile8` / `DefaultRegionProfile`（渲染区域 profile，`8×8×8` 区块 = `256³` 体素）
  - 编译期断言：`VOXELS_AXIS <= 256`、`BLOCKS_AXIS` 为 2 的幂、渲染 profile 与存储区域当前恒等
- `crates/voxel/src/model/{mod,coord,edit,regions}.rs`
  - 模型 revision 全面 `u32 → u64`：`ModelHeader.version`、`VersionLog`、`ModelVersion::version`、`VoxelModel::version`、`ModelEdit::version`、`dirty_blocks_between`
  - 版本溢出语义：`wrapping_add` → `checked_add().expect()`（不静默绕回）
  - 坐标换算改用 `BLOCK_SIZE` / `STORAGE_REGION_*` 常量，不再散落硬编码 `32`/`>>3`/`&7`
- `crates/voxel_render/Cargo.toml`
  - `wgpu` / `bytemuck` 移入正式依赖（GPU 模块的依赖边界就绪）
- `crates/voxel_render/src/{cache,bake}.rs`
  - `MeshCache::version` / `baked_version` 与测试辅助 `edit()` 全部 `u64`

归因并修复的旧问题：

- **旧 tile 语义漂移**（pre-existing bug）：`cache::neighbor_tile_rebaked_with_dirty` 测试参数按过时的 `TILE_SIZE=64` 写死且取瓦片 `(4,0,0)`，与当前 `TILE_SIZE=128` 不符 → `cache.tile().unwrap()` 在 `None` 上 panic。修正为取瓦片 `(1,0,0)`、体素 `(127,128)` 跨瓦片 `(0,1)` 边界。
- 关键换算公式（写入仓库记忆）：**瓦片坐标 =（体素 >> 5）>> TILE_SHIFT**，不是 体素/TILE_SIZE（`TILE_SIZE=128` 时 `TILE_SHIFT=2`）。
- clippy 新 lint：`manual_is_multiple_of`（`x % N == 0` → `x.is_multiple_of(N)`，fuzz 测试两处）。

### Phase 1 第二切片：四态遮挡 + 孤立几何模板 + 互补升整格 ✅（v1）

**目标**：把遮挡判定细化为四态，用独立于数值积分的解析几何模板锁定 26 个形状的边界语义，并确定互补半格升整格的兼容规则。

落点：

- `crates/voxel/src/shape/adjacency.rs`
  - 表项位扩为 6 位：`A_SEEN`/`B_SEEN`/`A_SUBSET_B`/`B_SUBSET_A`/`DISJOINT`/`UNION_FULL`
  - 新增 `FaceOcclusion` 四态枚举 + `occlusion_four_state` / `occlusion_four_state_neg`（±axis 方向严格分离，禁止对称查询推断 -axis 面）
  - ★ **互补半格语义**：`DISJOINT` 用**开内部**判定（新增 `ShapeSpec::contains_open`，严格不等）——闭合采样会把共享边界（如斜面接触面对角线）计为重叠而漏判互补；开内部无重叠 + 闭并集完整才是"可升整格"的几何前提
  - ★ **修复 SIMD 采样覆盖 bug**（pre-existing）：原 `occlusion_pair` 的 u/v 都是 8 车道向量，lane-wise 求交只采样每个 8×8 块的对角线（1152/9216 点），`DISJOINT`/`UNION_FULL` 会漏采。改为 u 方向 8 车道 + v 方向标量外循环，覆盖全部 96² 点，与标量神谕逐位一致
- `crates/voxel/src/shape/mod.rs`：新增 `ShapeSpec::contains_open`（开内部判定）
- `crates/voxel/src/shape/template.rs`（新增）
  - `TemplateTriangle` / `ShapeTemplate` / `SHAPE_TEMPLATES`：把每个形状的边界曲面**解析三角化**（底面/顶面图形 + 四条侧壁，顶点恒为格角精确值），零面积退化面跳过
  - 图形折痕判定：`f(0.5,0.5)` 中点值匹配哪条对角即取哪条（扁平四边形任取）
  - 测试锁定：闭流形（每条边恰好 2 个三角形共享）、外向法线、无退化三角形、体积≈解析值（1/½/⅓/⅔）
- `crates/voxel/src/surface_ir/template.rs`
  - 新增 `complementary_can_upgrade`：两侧都是 `Complementary` 且合并键兼容才升整格
- `crates/voxel/src/surface_ir/codec.rs`
  - 新增 `MergeKey::complementary_compatible`（材质/渲染类/纹理/采样/几何标志一致；`family_variant` 不参与）
  - 新增 `surface_family_layer_bias_roundtrip`（全族合法层逐层偏置 roundtrip）与 `negative_slope_layer_is_not_unsigned_region_coord`（负层拒绝，不作无符号区域坐标截断）

## 验证状态

| 项 | 结果 |
|---|---|
| `cargo test -p voxel --lib` | 全绿（124，含四态遮挡/模板/层偏置新增 12 个） |
| `cargo test -p voxel --lib shape::template` | 5 passed（闭流形/外向法线/非退化/体积/空气空模板） |
### Phase 2：CPU 条带、模板池与 RenderDirtyJournal ✅（v1）

**目标**：让 CPU 条带成为渲染侧输入权威，发布不可变源段，并保证增量缓存与全量扫描逐字节一致。

落点：

- `crates/voxel/src/model/{mod,edit}.rs`
  - 发布 `ChangeJournal` / `BlockChange`：**体素粒度**变更日志（PLAN §6.1 铁律——不发布面粒度）
  - `local_aabb` 精确投影输入（单点 `1×1×1`、连续盒取并集）；`whole_block` 逃逸阀覆盖整块清空 / `Uniform` 升降态 / `set_block` 整块替换 / Uniform→Chunk 升态
  - 事务内逐区块 `BlockJournal` 簿记（`note`/`note_block`/`note_range` 三路径统一记账）；发布时排序去重
- `crates/voxel/src/shape/template.rs`：`SHAPE_FACES` 模板面划分——6 轴面覆盖三角形（完整/半格/无覆盖，面积 0/0.5/1）+ 非轴面法线簇（45 度斜面，掩码位 6..）；`AxisCoverage` 供条带/模板分流
- `crates/voxel_render/src/cpu/journal.rs`（新增）：`RenderDirtyJournal`
  - `BuildToken`（source/target/dependency/epoch）与 `full_rebuild` 缓存删除语义
  - **正交脏任务投影**：中心区块 + 最多 6 个正交邻居 slab；角点编辑绝不产生棱/对角任务
  - 14 族 `PlaneKey` 面粒度去重；**区域局部**层编码（负区域不产生负层）
  - 版本关系分派：直接前驱→精确增量；多版本间隙→脏区块整块回退；历史淘汰/首次/倒退→全量重建
  - Phase 2 保守提交组：整个 journal 一个组，跨区域光晕原子提交
- `crates/voxel_render/src/cpu/strips.rs`（新增）：`StripeTask` → `StripeBatch`
  - 四态遮挡（`occlusion_four_state` / `_neg`）+ `SHAPE_FACES` 覆盖分流；互补半格同区块升整格、跨区块/不可升保留模板
  - 行内 RLE 仅同 `MergeKey` 一维极大段，**区块 32 列内合并**（跨块记录首尾相接，Phase 3 平面展开无缝合并）
  - 记录坐标**区域局部**；斜面族不伪装为轴向完整格条带
- `crates/voxel_render/src/cpu/cache.rs`（新增）：`CpuStripeCache`
  - 区块/扫描线索引（`LineKey`），空行销槽；模板按受影响体素重建
  - **Phase 2 固定键空间**（256 材质，ID=材质号）：增量与全量逐字节一致的关键（追加式键表会让旧行 key_id 漂移）
  - `rebuild_journal`：`full_rebuild` 先清空旧行/模板，再从目标快照全量重建（删除块清除 + 未变化块保留）
  - `plane_surfaces` / `pack_plane_segment` / `unpack_plane_segment`：完整平面来源描述
- `crates/voxel_render/src/cpu/source_arena.rs`（新增）：不可变源段 + 延迟回收 + 碎片整理（旧段不被覆盖，`SubmissionId` 驱动回收）

### Phase 3：CPU 区域展开和合并 oracle ✅（v1）

**目标**：在没有 GPU 的情况下锁定区域平面真值和两种合并规则，为 GPU 实现提供逐矩形对照基准。

落点：

- `crates/voxel/src/surface_ir/merge.rs`（新增）
  - `PlaneGrid`：256×256 面键网格 + 覆盖位图 + 冲突诊断（`clear` → `set_cell` 逐单元展开 → `merge_plane`）
  - `MergeMode::{RunMerge, CanonicalGreedy}` + `merge_plane`：`CanonicalGreedy` 按 row→column 找首个未覆盖单元为锚点、先宽后高扩展，输出顺序 = 锚点发现顺序（row→column 升序）；`RunMerge` 行内同 key 极大连续段 + 纵向合并，输出按 `(row, start)` 升序
  - 重复写入返回 `PlaneCellError::AlreadyOccupied`，首写保留并记录冲突（诊断信息，不吞错）
- `crates/voxel/src/surface_ir/region.rs`（新增）
  - `CpuFaceGeometry` / `CpuRegionFace` / `CpuRegionSurface` + `canonicalize`：faces 按 family→layer→row→start→key 稳定排序，与 GPU `CanonicalGreedy` 对照顺序一致
- `crates/voxel_render/src/cpu/oracle.rs`（新增）：区域展开与合并 oracle
  - `expand_plane`：逐段 unpack + 侧车 zip 校验（行数/记录数/记录 family·layer·row/高度=1）+ 逐格写入 provenance（首写保存来源，重复写入生成 `OracleConflict`）
  - `build_region_surface`：region/revision/template 校验、重复 plane key 拒绝、冲突升级为 `OracleError::Conflicts`，输出 `CpuRegionSurface`
  - `OracleError` 结构化错误；错误路径 7 变体单点测试 + 负区域全链路测试
- `crates/voxel_render/src/cpu/cache.rs`
  - `PlaneSource.stripe_line_sources`：行来源侧车（与 `stripe_segments` 外层成对）
  - `PlaneSurface.line_sources`：`plane_surfaces` 行表与来源元数据**成对同键排序**，键固定 `(row, owner_block.x, owner_block.y, owner_block.z)`，同 row 跨区块多条按索引各自保留，不得按 row 去重
  - `templates_for_region`：用 `REGION_SHIFT` 算术右移推导区域坐标（负区块正确 floor），不借用存储层 `I3Ops::region()`
- 加固：`unpack_plane_segment` 防御校验（行表项 `offset < table_end` → None，损坏段不得把行表区当记录解出）

## 验证状态

| 项 | 结果 |
|---|---|
| `cargo test -p voxel --lib` | 全绿（147） |
| `cargo test -p voxel_render --lib` | 全绿（62，含 oracle 集成测试 16 个与 PLAN 六个验收测试） |
| `cargo test -p voxel -p voxel_render --all-targets` | 全绿（示例/集成目标无回归） |
| `cargo clippy -p voxel -p voxel_render --all-targets -- -D warnings` | 零告警 |

PLAN §Phase 3 六个验收测试全部通过：`one_material_wall_across_8x8_blocks_is_one_rect` / `block_boundary_is_not_a_rect_boundary` / `region_boundary_is_a_hard_boundary` / `incremental_region_surface_equals_full_rebuild` / `stripe_pool_and_template_pool_partition_surface_set` / `canonical_greedy_matches_cpu_oracle_rect_by_rect`。

## 下一步（v2 Phase A）

1. `crates/voxel/src/consts.rs`：`RegionProfile` 泛型化，新增 `Profile1`/`Profile2`/`Profile4`/`Profile8`（32³/64³/128³/256³）
2. `crates/voxel/src/surface_ir/codec.rs`：`SurfaceRecord` 坐标域按 profile 参数化（保留 64 位 ABI，上限 256）
3. `crates/voxel_render/src/cpu/rect_builder.rs`【新增】：编辑 AABB → 四态遮挡 → 直接矩形生成（以 `bake.rs::scan_layer` 二维贪婪合并为参考）；读取层 `PlaneReader` 替代 `TileReader`（`SmallVec<[Option<&Slot>; 81]>` 平面预取 + 行内 halo）；合并优化（u16 键压缩、行 RLE、covered 矩形列表、平面级并行）
4. `crates/voxel_render/src/cpu/rect_cache.rs`【新增】：按 `(MergeRegionKey, family, layer)` 缓存矩形，增量重建
5. 删除 `cpu/strips.rs`、`cpu/cache.rs` 条带路径（保留 `journal.rs`、`source_arena.rs`）

CPU oracle（`build_region_surface` + `merge_plane`）已就绪，作为 v2 Phase A 增量矩形的全量对照基准。

## 已知坑（勿重犯）

- 瓦片/区块换算：一律用 `TILE_SHIFT` 或 profile 常量，禁止硬编码位移；`TILE_SIZE` 改动须复核全部坐标断言（见仓库记忆 `voxel-render-tile-greedy.md` / `voxel-render-phase0-refactor.md`）
- 轴向面层上界是区域体素长度（256），不是区块内层（32）
- 存储层 `RegionKey` 与渲染 `RegionProfile` 语义分离：未来渲染 profile 改变时，渲染代码用 `DefaultRegionProfile`，不得借用存储层 `I3Ops::region()`
- **互补半格判定必须用开内部（`contains_open`）**：闭合采样把共享边界（斜面接触面对角线）计为重叠，`DISJOINT` 漏判 → 互补降级为 Partial
- **SIMD 双车道共享索引只采样块对角线**：u/v 都是 8 车道向量时 lane-wise 求交只覆盖 8×8 块的 8 个对角点（1152/9216）。覆盖类位（DISJOINT/UNION_FULL）会漏采，必须一轴车道 + 另一轴标量外循环
- **增量缓存键表禁止追加式累积**：`MergeKeyId` 只在批次内有意义；按“已见过的键”累积会让新键改变既有 ID，旧行仍持旧编码 → 增量与全量逐字节不一致。Phase 2 用 256 材质固定键空间；引入可变渲染属性时必须改为带 provenance 的行缓存并在批次提交时整体重编码
- **全量回退必须重建目标快照全部非空区块**：只重放脏块任务会丢失未变化区块；同时必须清空旧行/模板（历史淘汰中已删除的区块没有任务可销行）
- **脏 AABB 投影禁止三维笛卡尔切分**：角点编辑会被切成 27 个任务（含棱/对角邻居）。正确做法是中心区块 + 6 个正交邻居各一格边界 slab
- **IR 坐标为区域局部**（层 ∈ [0, REGION_VOXELS]，负区域不产生负层）；`RegionKey::encode` 接受区域坐标，不能对其再次调用 `block→region` 换算
- **`unpack_plane_segment` 行表项偏移必须 `>= table_end`**（N+1）：损坏段若把行表项偏移指回行表区内部，会把行表区当记录解出；防御校验一律返回 `None`
- **`plane_surfaces` 的行表与 sidecar 必须成对同键排序**（`(row, owner_block.x, owner_block.y, owner_block.z)`）：不得行表与来源各自排序（分叉）或按 row 去重——同 row 跨区块多条是常态
- **`CanonicalGreedy` 锚点顺序 = row→column 扫描发现顺序**：输出顺序不得依赖 `HashMap` 迭代，否则同一网格多次构建输出不稳定
- **负区域**：`RegionKey` 偏置编码支持负坐标，但 IR 层仍是区域局部 `[0, 256]`；`templates_for_region` 用 `REGION_SHIFT` 算术右移（负区块 floor）推导，不得借用存储层 `I3Ops::region()`

# STATUS — voxel_render 重构进度

> 更新于 2026-08-08
> 契约文档：[`crates/voxel_render/PLAN.md`](crates/voxel_render/PLAN.md)（分阶段实施清单 §13）

## 当前阶段

**Phase 4 进行中**（切片一+二完成）——切片一冻结 `gpu::abi` POD 与位段常量、`RecordWords` 派生 `bytemuck::Pod`、5 个 G0-G6 WGSL 接口骨架通过 naga；切片二落地持久 `SourceHeap`、key/模板上传、稳定 `GpuPlaneTask` 构造、固定容量拒绝与延迟回收，并把用户提议的区块位掩码落在 `GpuSourceSegment.column_block_mask`。剩余切片（workspace+mesher G0-G6 RunMerge / headless 读回 + CPU oracle 覆盖等价）见下文"Phase 4 剩余子切片"。

```text
Phase 0 基线与契约冻结 ......... ✅ 完成
Phase 1 共享形状表面和 IR ....... ✅ 完成
Phase 2 CPU 条带/模板池/脏日志 ... ✅ 完成
Phase 3 CPU 区域展开和合并 oracle . ✅ 完成
Phase 4 GPU ABI/源堆/G0-G6 ....... 🟡 进行中（切片一 ✅ / 切片二 ✅ / 切片三⬜ / 切片四⬜）
Phase 5 CanonicalGreedy 对照 ..... ⬜ 未开始
Phase 6 构建代/活跃代/提交组 ...... ⬜ 未开始
Phase 7 Vertex Pulling/剔除/indirect ⬜ 未开始
Phase 8 容量/设备恢复/清理 ....... ⬜ 未开始
```

## 已完成

### Phase 0：基线与契约冻结 ✅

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

### Phase 1 第二切片：四态遮挡 + 孤立几何模板 + 互补升整格 ✅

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
### Phase 2：CPU 条带、模板池与 RenderDirtyJournal ✅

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

### Phase 3：CPU 区域展开和合并 oracle ✅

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

### Phase 4 切片一：ABI 与 WGSL 接口框架冻结 ✅

**目标**：冻结 CPU/WGSL 共享 POD ABI（PLAN §9.1）与 64 位记录位段（§5.2），落地 G0-G6 计算 WGSL 的接口骨架（资源绑定 + 入口签名），全部通过 naga 校验。不实现 buffer 分配、mesher 或合并算法——那些归后续子切片。

落点：

- `crates/voxel/Cargo.toml`：`[dependencies]` 新增 `bytemuck = { version = "1", features = ["derive"] }`（renderer-neutral 依据：bytemuck 是纯内存布局标记宏库，不引入渲染/并行/序列化/网络语义，不违反 PLAN §3.1）
- `crates/voxel/src/surface_ir/codec.rs`：`RecordWords` 派生追加 `bytemuck::Pod, bytemuck::Zeroable`；原"不派生 Pod"注释更新为派生依据；**未动**字段顺序/`#[repr(C)]`/size_of/align_of 断言/encode/decode/位段值/其他类型派生
- `crates/voxel_render/src/gpu/mod.rs`（新增）：`pub mod abi;` + 模块文档
- `crates/voxel_render/src/gpu/abi.rs`（新增）：CPU/WGSL 共享 POD ABI 唯一权威
  - 类型别名：`pub use voxel::surface_ir::RecordWords;` + `GpuRecord`/`GpuStripeRecord` 直接复用（无薄包装）；`TemplateInstance` 未派生 Pod，留 TODO 指向后续切片
  - 64 位位段常量组（`*_BITS/_SHIFT/_MASK`，逐字段对齐 codec.rs 内联实现）+ 编译期断言（总宽 64、`RecordWords` size/align、`REGION_VOXELS==256`、`PLANE_CELL_COUNT % 32 == 0`、`is_power_of_two`）
  - 几何常量：`REGION_VOXELS=256`、`PLANE_CELL_COUNT=65536`、`COVERAGE_WORDS=2048`、`PLANE_KEY_COUNT=65536`
  - PLAN §9.1 POD 结构（全部 `#[repr(C)]` + `bytemuck::Pod` + `Zeroable`）：`GpuSourceSegment`(16B)、`GpuPlaneTask`(32B)、`GpuFamilySegment`(16B)、`DrawIndirectArgs`(16B)、`GpuBuildStatus`(16B)
  - 占位常量：`EMPTY_KEY=0xFFFF`、`MERGE_MODE_RUN_MERGE=0`、`MERGE_MODE_CANONICAL_GREEDY=1`（G1 mode 核定逻辑随 mesher 切片）
  - 7 个测试：位段总宽、位段与 `SurfaceRecord::encode` 一致性（构造全字段非零边界记录 encode 后用 abi 常量解位逐字段比对）、几何常量、POD 尺寸/对齐、`RecordWords` Pod cast round-trip、`EMPTY_KEY` 与 `MergeKeyId::EMPTY` 一致、mode 编码稳定
- `crates/voxel_render/src/lib.rs`：新增 `pub mod gpu;`
- `crates/voxel_render/src/shaders/expand.wgsl`（新增，G0）：`@workgroup_size(64)` cell 粒度，6 binding；骨架复用 PLAN §9.3 G0 示意（清空 `plane_keys` + 每 32 cell `atomicStore` 清覆盖字），竞态注释标注留 mesher 切片固定单写者
- `crates/voxel_render/src/shaders/stats.wgsl`（新增，G1）：`@workgroup_size(1)` plane 粒度，4 binding；`PlaneStats{density,run_count,material_switches,merge_mode}` 占位 0/0/0/RUN_MERGE，mode 核定按 density 阈值留 mesher 切片；`TaskCount{value:u32}` uniform
- `crates/voxel_render/src/shaders/merge_count.wgsl`（新增，G2）：`@workgroup_size(1)` plane 粒度，5 binding；`plane_rect_counts[plane]=0` 占位
- `crates/voxel_render/src/shaders/merge_emit.wgsl`（新增，G4）：`@workgroup_size(1)` plane 粒度（按 PLAN §9.4 一个 workgroup 处理一个 plane），7 binding；early return + TODO 冻结 binding
- `crates/voxel_render/src/shaders/compact.wgsl`（新增，G5+G6 双入口）：`@workgroup_size(1)` family 粒度，4 binding；两个入口 early return + TODO
- `crates/voxel_render/src/lib.rs` `mod tests`：新增 `wgsl_compute_modules_validate` 测试，对 5 个新 WGSL 文件用 `include_str!` 嵌入后逐个 naga parse + validate（naga 30 前端不支持跨文件组合）；**保留旧 `wgsl_shaders_parse_and_validate` 不动**

### Phase 4 切片二：持久 SourceHeap 与稳定 PlaneTask 构造 ✅

**目标**：落地 `gpu/source_heap.rs`——持久条带/源段/模板/key 四缓冲、稳定 `GpuPlaneTask` 构造、固定容量拒绝、延迟回收，并把用户提议的"Profile8 用 u8 位掩码表示条带跨过的区块"落在 `GpuSourceSegment.column_block_mask`。不接入 mesher/workspace/headless 读回（切片三/四）。

落点：

- `crates/voxel_render/src/gpu/abi.rs`：
  - `GpuSourceSegment` 第三字段 `owner_block_id: u32` → `column_block_mask: u32`（物理仍 u32；低 `REGION_BLOCKS_AXIS` 位有效）
  - 新增 `REGION_BLOCKS_AXIS=8`、`REGION_COLUMN_BLOCK_MASK=0xFF`、`SOURCE_SEGMENT_FLAG_PACKED_PLANE=1`、`SOURCE_SEGMENT_FLAG_COLUMN_MASK_VALID=2`；编译期断言 `1<=REGION_BLOCKS_AXIS<=32`，文档明确"Profile16 需新 `SurfaceRecord` ABI（16×32=512 超 row/start 8 位与 `REGION_VOXELS<=256`），不能只换掩码类型就启用"
  - 新增 `GpuMergeKey`(32B, Pod) + `From<MergeKey>`（`render_class` 显式 match，不 transmute；reserved 恒 0）
  - 新增 `GpuTemplateInstance`(32B, Pod) + `From<TemplateInstance>`（position 展开为三标量；**不修改** voxel 侧 `TemplateInstance` 派生）
  - 新增 `GpuTaskCount`(4B, Pod) 以对齐 `stats/merge_count/merge_emit.wgsl` 的 `TaskCount{value:u32}`
- `crates/voxel_render/src/gpu/source_heap.rs`（新增，~2335 行）：`SourceHeap` + `SourceHeapState` + `RangeAllocator` + `PlannedUpload`
  - 4 缓冲：`stripe_records`/`source_segments`/`templates`/`keys`，全部 `STORAGE | COPY_DST`（前两个 debug 可加 `COPY_SRC`）；`validate_config` 逐个检查零容量、`checked_mul` 字节、`max_storage_buffer_binding_size`、`max_buffer_size`
  - 事务性：`plan_upload` 在可 Clone 的 `RangeAllocator` 副本上 dry-run，任一校验/分配失败返回 `SourceHeapError`，不修改 state、不产生 upload id、不调用 `queue.write_buffer`；只有 plan 全成功才 commit + 写入
  - 稳定 `GpuPlaneTask`：按 `(family, layer)` 规范排序 source（不信任调用方顺序），`plane_order` 连续；`build_epoch` u64→u32 用 `try_into`（溢出显式拒绝）；`layer_code` 用 dummy `SurfaceRecord::encode` 提取位段（与 codec 一致，正族 `layer=32` 边界不做有符号 cast）
  - 校验全路径：`TokenRevisionMismatch`/`PlaneRegionMismatch`/`PlaneRevisionMismatch`/`DuplicatePlane`/`BuildEpochOverflow`/`LayerOutOfRange`/`StripesMismatch`/`MissingSegment`/`TemplateSegmentsUnsupported`/`KeyTableMismatch`/`Capacity`/`ColumnBlockOutOfRange`/`ColumnBlockCoordinateOverflow`/`CountOverflow`
  - 回收纪律：`SourceHeap` **不主动**调用 `arena.retire_after`（同 SegmentId 可能仍是当前 CPU source）；descriptor/template range 经 `retire_upload`+`collect_completed_uploads` 释放；条带物理 range 仅在 `arena.collect_retired` 返回该 ID 后才释放（`collect_retired_segments`）；`retire_upload` 单调（只能推迟，不能调早）
  - key 表：首次上传后保留 CPU shadow，相同复用、不同返回 `KeyTableMismatch`（不静默覆盖在途 key buffer）；空 key 表不分配、不建 shadow（不锁死后续非空表）；key offset 恒 0 已文档化
  - 边界加固：所有 `usize→u32` 经 `count_to_u32` checked；mask `world - origin` 用 `checked_sub`（i32 溢出返回结构化错误而非 UB/wrap）
- `crates/voxel_render/src/gpu/mod.rs`：追加 `pub mod source_heap;` + 模块文档
- `crates/voxel_render/src/shaders/expand.wgsl`：`SourceSegment` 字段名同步为 `column_block_mask`（仅字段名/注释，binding 与 struct 大小不变）

**用户位掩码设计落地**（已写入仓库记忆 `voxel-render-phase4-slice2.md`）：

- 一个固定 `family/layer` 的整面段最多含 $1×8×8=64$ 个 owner block（法向轴固定 1、row 轴 8、column 轴 8）；单 `u8` 不能表达整面全部 owner block，只能精确表达"沿 plane column/u 轴覆盖哪些区块"
- `column_block_mask` 低 `REGION_BLOCKS_AXIS` 位有效：bit `b` 置位 = 该段沿 `family.mapping().u_axis` 覆盖区域第 `b` 个区块；全跨=`0xFF`、跨 block 4/5/6=`0x70`、负区域 `world -8..-1`→LSB 0..7
- 物理字段仍 `u32`：WGSL storage ABI 不使用 u8/u16 标量（避免对齐/打包差异）；Profile16 的低 16 位可容纳 mask，但启用前必须先设计新 `SurfaceRecord` ABI
- 精确 provenance 不丢：法向 block 由 `(family, layer)` 推导（正族先 `layer-1` 再除 32），row block 由 `row / 32` 推导，column block 由每条记录 `start / 32` 推导；mask 是快速摘要/诊断，**不替代** CPU `PlaneSource.stripe_line_sources` 侧车的逐行 provenance
- `flags` 有 `PACKED_PLANE` 与 `COLUMN_MASK_VALID`；mask==0 不置 `COLUMN_MASK_VALID`

## 验证状态

| 项 | 结果 |
|---|---|
| `cargo test -p voxel --lib` | 全绿（160） |
| `cargo test -p voxel_render --lib` | 全绿（112，含 abi 12 + source_heap 33；切片一 73 基线上 +39） |
| `cargo test -p voxel_render --lib gpu::` | 46 passed（abi 12 + source_heap 33，新增 4 加固测试） |
| `cargo test -p voxel_render --lib wgsl` | 2 passed（旧 voxel.wgsl + 新 5 模块） |
| `cargo test -p voxel -p voxel_render --all-targets` | 全绿（voxel 160 / voxel_render 112 + perf_determinism 1） |
| `cargo clippy -p voxel -p voxel_render --all-targets -- -D warnings` | 零告警 |
| `rustfmt --check --edition 2024 gpu/source_heap.rs gpu/abi.rs` | 通过（全仓 `cargo fmt --check` 有 pre-existing 格式债，非本切片引入） |

切片一关键决策（写入仓库记忆 `voxel-render-phase4-slice1.md`）：

- **`voxel` 侧加 bytemuck 依赖 + `RecordWords` 派生 Pod**：避免在 abi.rs 重复定义薄包装；`RecordWords` 已是 `#[repr(C)] { lo, hi }` 8B，派生 Pod 后 `bytemuck::cast_slice` 直接可用。bytemuck 是纯内存布局标记库，不违反 renderer-neutral 契约
- **`gpu/abi` 是 CPU/WGSL POD 唯一权威**：位段常量组以 abi.rs 为单一来源，codec.rs 的 encode/decode 不变；WGSL 内硬编码数值 + `// 对应 gpu::abi::<NAME>` 注释对齐，漂移由 abi 测试 + 未来上传代码锁定
- **WGSL 文件自包含**（naga 30 不支持跨文件组合）：每个文件独立 parse + validate；共享 struct 按 abi 字段顺序重声明
- **G4 选 plane 粒度**（`@workgroup_size(1)` + `let plane = id.x`）：与 G2 计数粒度一致，符合 PLAN §9.4 "RunMerge 首版一个 workgroup 处理一个 plane"；若 mesher 切片改用 tile 分片，binding 布局不受影响
- **`TaskCount{value:u32}` uniform 占位**：stats/merge_count/merge_emit 三文件统一 binding 布局，mesher 切片需新增 Rust 侧 `GpuTaskCount` POD
- **G0 coverage_words 竞态**：PLAN §9.3 示意已知竞态，mesher 切片须固定单写者映射（每字唯一 invocation 或固定单写者映射）

## Phase 4 剩余子切片

切片一+二已完成（ABI/WGSL 框架 + SourceHeap）。剩余 Phase 4 工作按依赖顺序细分（每切片独立验收，依赖前一切片）：

### 切片三：workspace 与 G0-G6 RunMerge 编排（`gpu/workspace.rs` + `gpu/mesher.rs`）

**目标**：打通 GPU 区域平面重建闭环，G0-G6 全 pass 编码，RunMerge 输出与 CPU oracle 覆盖等价。

落点：`crates/voxel_render/src/gpu/workspace.rs`（新增）、`crates/voxel_render/src/gpu/mesher.rs`（新增）、`gpu/mod.rs` 追加模块声明、5 个 WGSL 文件填充实际逻辑。

工作：
1. `Workspace`：面键网格 + 覆盖位图 + 计数 scratch（`STORAGE`，工作波次复用，按固定波次分配而非永久）
2. `Mesher`：G0-G6 compute 编排，单 `CommandEncoder` 顺序提交；bind group 按 pass 切换
3. G0 清空 + 条带展开：**修复 G0 coverage_words 竞态**（固定单写者映射，每字唯一 invocation）
4. G1 统计 + mode 选择：按 density 阈值在 `MERGE_MODE_RUN_MERGE`/`CANONICAL_GREEDY` 间核定（首版可恒选 RunMerge，Phase 5 引入 CanonicalGreedy GPU 路径）
5. G2 计数、G3 稳定前缀和、G4 emit：RunMerge 行内极大段 + 纵向合并，等离子体不补逻辑（CanonicalGreedy GPU 留 Phase 5）
6. G5 族段压紧、G6 状态/溢出输出（构建代描述符，indirect args 占位，DrawIndirectArgs 写入留 Phase 7）
7. 固定容量：溢出只设 `GpuBuildStatus.overflow`，拒绝提交，不污染 active（本切片无 active，仅 build buffer）
8. 填充 5 个 WGSL 的实际算法（骨架 early return 替换为真实逻辑）

完成条件：跨区块长墙 GPU 面键网格连续；GPU RunMerge 输出与 CPU oracle 覆盖等价；计数/前缀和/发射不使用竞争式原子决定记录顺序；固定容量不足只产生 overflow。

### 切片四：headless 读回测试框架 + CPU oracle 覆盖等价

**目标**：建立 headless wgpu 读回测试，验证 GPU 输出与 CPU oracle 逐矩形对照（PLAN §14.3 `gpu_*` 测试矩阵）。

落点：`crates/voxel_render/src/gpu/mesher.rs` 内测试模块或 `tests/gpu_readback.rs`（新增集成测试）。

工作：
1. headless 适配器创建：`Instance::new(InstanceDescriptor::new_without_display_handle())` + `request_adapter(compatible_surface=None)` + `request_device`（参考 `bootstarp_render/src/graphics.rs`）；无 Vulkan 适配器时测试失败（用户已批准硬性要求真实 GPU）
2. `test_device_or_skip` 工具函数：探测 Vulkan adapter，失败则 panic（非 skip，按用户决策）
3. 读回辅助：`buffer.slice(..).map_async` + `device.poll(Maintain::Wait)` 同步等待
4. 测试用例：`gpu_expand_matches_cpu_plane_grid`（G0）、`gpu_run_merge_matches_cpu_coverage`（RunMerge 覆盖等价）、`gpu_order_is_stable_across_repeated_runs`（V9 确定性）、`gpu_overflow_rejects_generation`（V6 容量）、`gpu_conflict_sets_diagnostic`（重复写入诊断）

完成条件：所有 `gpu_*` 测试通过；GPU 与 CPU oracle 覆盖逐 cell 一致；同网格多次构建输出逐字节相同；溢出只设状态不裁剪几何。**Phase 4 完成定义**：切片二三四全部通过，STATUS 移至"Phase 4 完成"。

## 下一步（Phase 4）

按上方"Phase 4 剩余子切片"顺序推进：切片三（workspace + mesher G0-G6 RunMerge）→ 切片四（headless 读回 + CPU oracle 覆盖等价）。

切片二已就绪的契约供切片三消费：`SourceHeap` 的 4 个 buffer getter + `SourceUpload.plane_tasks`/`segment_begin/count` + `GpuTaskCount`/`GpuMergeKey`/`GpuTemplateInstance` POD + fixed 容量溢出语义。

CPU oracle（`build_region_surface` + `merge_plane`）已就绪，作为 Phase 4 切片三/四 GPU 输出的覆盖等价与逐矩形对照基准。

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

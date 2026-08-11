# STATUS — voxel_render 重构进度

> 更新于 2026-08-11
> 契约文档：[`crates/voxel_render/PLAN.md`](crates/voxel_render/PLAN.md)（v2 分阶段实施清单 §15）

## 当前阶段

**Phase A 完成**（自适应 MergeProfile + CPU 直接矩形）——`RegionProfile` 泛型化（Profile1/2/4/8）落地、编辑驱动直接矩形生成与增量缓存（rect_builder/rect_cache）发布、条带路径删除、增量矩形与全量 oracle 逐字节一致。

**Phase B/C 完成**（2026-08-09）：Phase B 模板 CPU 预展开（`cpu::template_mesh`）与 Phase C GPU ABI 与实体缓冲（`gpu::{abi, merge_profile, entity_buffers}` + 无 surface headless 测试基建）均已实现并通过结算验收。

**Phase D 完成**（2026-08-09）：矩形 Vertex Pulling + GBuffer（`shaders/rect_pull.wgsl` / `gpu::{gbuffer, draw_rect}` / `examples/rect_demo`）已实现并通过结算验收（见下「已完成」），v2 实施已推进到 Phase E（模板三角形渲染 + GBuffer）。

**Phase E 完成**（2026-08-10）：模板三角形渲染 + GBuffer（`shaders/template_mesh.wgsl` / `gpu/draw_template.rs`）已实现并通过结算验收（见下「已完成」）。关键裁决：**模板绕序 `front_face: Ccw`**（与 rect 路径 `Cw` 独立共存）——`SHAPE_TEMPLATES` 右手定则外向三角形在 NDC 恒为 CCW（全 26 shape 204 三角形实证），rect 顶点序为匹配 Cw 手工设计（flip 表），两条独立 RenderPipeline 各自匹配自身顶点序来源。v2 实施已推进到 Phase F（Compute 剔除 + Indirect）。

**Phase F 完成**（2026-08-10）：Compute 剔除 + Indirect（`shaders/cull.wgsl` / `gpu/cull.rs` / `gpu/draw_rect.rs::draw_indirect`）已实现并通过结算验收（见下「已完成」）；`rect_demo` 已接入剔除链路（compute pass 逐区域 dispatch → GBuffer 矩形 `draw_indirect`，模板路径不变）。v2 实施已推进到 Phase G（区块级 LOD）。

**Phase G 完成**（2026-08-11）：区块级 LOD——`cpu/lod.rs` 降采样生成（2×2×2 膨胀占据 + 首非空气材质 + boxify 全 Full）+ `gpu/lod.rs` LodSelector/hysteresis + LOD1 2× 缩放 headless 集成（view_proj·T(origin)·S(2.0) 与 LOD0 同位置命中），验收通过（见下「已完成」）。v2 实施已推进到 Phase H（全局调度器与多空间实体集成）。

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
Phase A 自适应 MergeProfile + CPU 直接矩形 ✅ 完成
Phase B 模板 CPU 预展开 ................... ✅ 完成
Phase C GPU ABI 与实体缓冲 ................ ✅ 完成
Phase D 矩形 Vertex Pulling + GBuffer ..... ✅ 完成
Phase E 模板三角形渲染 + GBuffer .......... ✅ 完成
Phase F Compute 剔除 + Indirect ........... ✅ 完成
Phase G 区块级 LOD ........................ ✅ 完成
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

### Phase A：自适应 MergeProfile 与 CPU 直接矩形 ✅（v2）

**目标**：泛型化 RegionProfile + 编辑驱动直接矩形生成与增量缓存 + 删除条带路径。

落点：

- `crates/voxel/src/consts.rs`：Profile1/2/4/8（32³/64³/128³/256³）+ `MergeProfile` 运行期枚举（`voxels_axis`/`blocks_axis`/`region_shift`/`profile_of_region`）；编译期断言按 profile 自不变式（`VOXELS_AXIS == BLOCK_SIZE * BLOCKS_AXIS`、2 的幂、≤256），存储区域恒等断言仅 Profile8
- `crates/voxel/src/surface_ir/codec.rs`：`SurfaceRecord::encode/decode(profile)` 按 profile 校验上界（64 位位段 ABI 不变）；`RecordError::ProfileMismatch`；层编码按 `valid_layer_in` 收窄
- `crates/voxel/src/surface_ir/family.rs`：`PlaneMapping::valid_layer_in`/`SurfaceFamilyInfo::project(voxel, profile)`；project 补法线轴体素域检查（修复负方向面越域体素被放行的缺陷）
- `crates/voxel/src/surface_ir/merge.rs`：`PlaneGrid<P: RegionProfile>` 泛型化；u64 掩码对齐断言 64→32（Profile1 兼容）
- `crates/voxel/src/surface_ir/region.rs`：`canonicalize(profile)`
- `crates/voxel_render/src/cpu/rect_builder.rs`【新增】：`RectBuildTask`/`build_rects`；`PlaneReader`（SmallVec 81 槽栈上平面预取 + 行 halo + `plane_summary` 空段跳过）；u16 键矩阵 + 行 RLE + 二维贪婪（输出顺序对齐 `CanonicalGreedy` 锚点 row→column）+ covered 矩形列表 + 平面级 rayon 并行；四态遮挡分流（None+Full→整格、Full→跳过、Partial/Complementary→互补判定/模板、Half/非轴面→模板）
- `crates/voxel_render/src/cpu/rect_cache.rs`【新增】：`RectPlaneKey{merge_region: [i32;3], family, layer}` BTreeMap 平面缓存；`rebuild_journal`（full_rebuild 清空全量 / 增量按平面替换销槽）；键表「先还原 MergeKey→canonicalize→重编码全局 ID→入库」；BuildToken 四元组全匹配才提交；region_surface 结算输出 `canonicalize(profile)`
- 删除 `cpu/strips.rs`、`cpu/cache.rs` 条带路径；`cpu/oracle.rs` 迁移为 rect 链路全量构建器（`build_region_surface(snapshot, profile, merge_region, mode)`，仅 CanonicalGreedy）；benches/surface_ir.rs 与 tests/perf_determinism.rs 重写为 rect 链路

**测试/验证**：`cargo test -p voxel --all-targets` 169 全绿；`cargo test -p voxel_render --all-targets` 55 lib + 4 集成全绿；clippy 双 crate 零告警。关键验收：增量矩形 == 全量 oracle 逐字节一致（Profile256/64/32 三档，source_revision 属簿记不入指纹）。

**基准**（2026-08-09）：

| `cargo bench -p voxel_render --bench surface_ir` | full_generation/profile256: journal 1.56ms / rebuild_full 81.9ms / region_surface 3.65µs / oracle 81.6ms；profile32: journal 1.55ms / rebuild_full 28.8ms / oracle 416µs；sparse 场景 profile256 rebuild_full 15.3ms vs oracle 15.2ms |

⚠ profile32 oracle(416µs) 远快于 rebuild_full(28.8ms)、incremental/profile256 单版本 3.6ms 偏高——两者语义/性能矛盾待诊断（见下一步）。

### Phase B：模板 CPU 预展开 ✅（v2）

**目标**：模板实例 CPU 预展开为三角形顶点/索引，不再上传 `SHAPE_TEMPLATES` 到 GPU 做解析重建。

落点：

- `crates/voxel_render/src/cpu/template_mesh.rs`【新增】：`build_template_mesh(&[TemplateInstance]) -> CpuTemplateMesh`
  - 几何来源：`SHAPE_TEMPLATES[shape]`（权威三角形）+ `SHAPE_FACES[shape].triangle_mask_bits`（平行同序同长过滤标注），发射 ⟺ `mask_bit & visible_face_mask != 0`
  - 顶点数组 `[f32;3]`/`[f32;2]`；UV = 确定性切向投影（按法线绝对值主轴 x→y→z tie-break）；material = `key.0 as u8`
  - 索引紧凑重编号
- `crates/voxel_render/src/cpu/mod.rs`：导出 `{CpuTemplateMesh, TemplateVertex, build_template_mesh}`

**测试/验证**：`cargo test -p voxel_render --lib cpu::template_mesh` 10 测试全绿；lib 65 全绿；clippy 零告警。

### Phase C：GPU ABI 与实体缓冲 ✅（v2）

**目标**：锁定 GPU 侧 POD ABI 与每实体 GPU 缓冲（矩形/模板/key 表），打通 CPU 数据上传/读回链路。

落点：

- `crates/voxel_render/src/gpu/merge_profile.rs`【新增】：`select_profile` 薄封装 voxel `MergeProfile::from_aabb` + `merge_regions_for_aabb`——体素 >> (BLOCK_SHIFT+region_shift)，负坐标算术右移 floor，区域并集恰好覆盖 AABB
- `crates/voxel_render/src/gpu/abi.rs`【新增】：`GpuTemplateVertex` 36B / `EntityTransformUniform` 80B / `DrawIndirectArgs` 16B 三 POD，编译期 const 断言 + 运行期测试双份锁 size/align/offset
- `crates/voxel_render/src/gpu/entity_buffers.rs`【新增】：`GpuEntityBuffers` 四缓冲
  - rect STORAGE+COPY_DST 8B/条、模板 VBO VERTEX+COPY_DST 36B/顶点、IBO INDEX+COPY_DST、key 表 STORAGE+COPY_DST 16B/键 `GpuMergeKey`
  - `EntityRenderState` active/building 双缓冲 + `commit_building`：`BuildToken` source_id/dependency_revision/build_epoch 逐字段比对 + target_revision 单调性防御，拒绝保留原 active/building
  - `RetiredQueue` SubmissionId 延迟回收，真实 submission 驱动留 Phase D/F
- `crates/voxel_render/src/gpu/test_support/headless.rs`【新增】（`#[cfg(test)]` 无 surface headless device 基建；无 GPU 环境 `eprintln` skip 原因后 return，不静默通过）
- voxel 侧：`MergeProfile::from_aabb`（最大轴跨度+1 分档 32/64/128/256，>128 一律 256；超 256 巨型实体多区域拆分归渲染侧）
- **RecordWords 去薄包装**（用户决策）：`RecordWords` 直接派生 `bytemuck::Pod/Zeroable`（voxel 正式依赖 bytemuck，定位为零成本序列化依赖、非渲染依赖，「零渲染依赖」纪律保持）；删除 `GpuRecordWords` 薄包装及 From impl；`GpuEntityBuffers::build` 的 rects 参数直接 `&[RecordWords]`，消除转换拷贝；PLAN.md §3.2/§9.1/Phase C 第 1 条三处契约同步

**测试/验证**：`cargo test -p voxel_render --lib gpu::abi` 3 passed（退出条件）；gpu 模块 20 passed 全部真实执行（本环境 llvmpipe/lavapipe 软渲染可用，6 个真实 device 测试无跳过，含 write_buffer→compute→map_async 完整字节链路逐字断言）；`cargo test -p voxel -p voxel_render --all-targets` voxel 176 + voxel_render 85 + perf 4 全绿（3 ignored 为预置 SIMD 性能基准）；`cargo clippy -p voxel -p voxel_render --all-targets -- -D warnings` 零告警。

**结算说明**：骨架数据链路（demo 切 `journal → rect_cache → region_surface` 的 dump 断言）由策划裁定划入 Phase D rect_demo 范围，Phase C 结算豁免。

**遗留风险**（不阻断，Phase D 关注）：

- ① `merge_regions_for_aabb` 的 count 为 i32 三轴乘积，超大实体理论溢出 → `with_capacity` 负值 panic，建议 Phase D 加 `debug_assert`
- ② `commit_building` 单调性只比 target_revision、不校验 source_id 一致性（注释已声明为调用方职责）
- ③ size 0 STORAGE buffer 绑定仅 llvmpipe 下验证过

### Phase D：矩形 Vertex Pulling + GBuffer ✅（v2）

**目标**：矩形渲染管线输出到 GBuffer，落地【最小矩形 demo】作为 GPU 管线首个可视化对照，并承接 Phase C 结算豁免的骨架数据链路断言。

落点：

- `crates/voxel_render/src/shaders/rect_pull.wgsl`【新增】：族参数常量表（14 族，含 flip 绕序位）+ 64 位 `RecordWords` 位段解码 + `GpuMergeKey` 键表消费 + 无顶点缓冲 6 顶点/实例 → GBuffer 三附件（albedo 材质哈希色 / 世界法线 / aux）
- `crates/voxel_render/src/gpu/gbuffer.rs`【新增】：GBuffer 三附件（A=Rgba8Unorm / B=Rgba16Float / C=Rgba8Unorm）+ Depth32Float 反向深度；usage=RENDER_ATTACHMENT|COPY_SRC|TEXTURE_BINDING（color 纹理，TEXTURE_BINDING 供 resolve 采样）；resize / attachments 辅助
- `crates/voxel_render/src/gpu/draw_rect.rs`【新增】：`RectDrawPipeline`（无顶点缓冲、front_face=Cw + cull_mode=Some(Back)、反向深度 Greater）+ `create_frame_uniform_buffer` / `create_bind_group` / `draw`；7 个 headless 测试（GBuffer 读回逐像素断言四角/法线/材质、六族绕序实测、退化记录、空实体、NDC 纯数学断言、cull 诊断）
- `crates/voxel_render/src/shader.rs`：`RECT_PULL_WGSL_SRC` + `WGSL_MODULES` + `all_wgsl_modules_validate_with_naga`（覆盖 voxel.wgsl + rect_pull.wgsl）；lib.rs 旧单文件校验删除
- `crates/voxel_render/src/gpu/test_support/headless.rs`：`read_back_texture`（256B 对齐 padded → 去 padding 紧密字节）
- `crates/voxel_render/src/gpu/merge_profile.rs`：Phase C 遗留风险① `debug_assert`（count i32 溢出防御）
- `crates/voxel_render/examples/rect_demo.rs`【新增，骨架前置最小矩形 demo】：单 merge 区域 Profile256（山丘 + 6 树 + 玻璃 + 远距塔）；数据走 `journal → rect_cache → region_surface → GpuEntityBuffers → GBuffer pass → resolve pass → surface`；启动时 v1 全量 + v2 增量两条「与全量 oracle 逐字节一致」断言，承接 Phase C 结算豁免的骨架数据链路断言

**绕序裁决**：`FAMILY_PARAMS` flip 表 {1,2,5}（PosX/NegY/PosZ），经逐族 NDC 手算 + 六族实测双重确认；flip 与正负方向**非一一对应**（族 2 NegY flip=1、族 3 PosY flip=0），只认逐族 NDC 手算裁决，禁止按 is_pos 推断。

**测试/验证**：

| 项 | 结果 |
|---|---|
| `cargo test -p voxel --all-targets` | 176 全绿（3 ignored 性能基准） |
| `cargo test -p voxel_render --lib` | 96 全绿 |
| `cargo test -p voxel_render --all-targets` | 含 perf 4 全绿 |
| `cargo clippy -p voxel -p voxel_render --all-targets -- -D warnings` | 零告警 |
| `cargo test -p voxel_render --lib gpu::draw_rect` | 7 测试真实执行（llvmpipe，无 skip） |
| naga 校验 | `all_wgsl_modules_validate_with_naga` 通过（voxel + rect_pull） |
| `rect_demo` | 可运行（启动日志两条件断言 + GPU 上传 12442 矩形/5 键；timeout 退出 124 属正常） |

**遗留缺口**（Phase F 随行补齐）：layer 位段非 1 值、wm1=0（1 体素宽）、key_id 非零、depth 附件读回；附件 C 断言较弱（仅 alpha==255，fract UV 语义属后续）。

### Phase E：模板三角形渲染 + GBuffer ✅（v2）

**目标**：把 Phase B 预展开的模板三角形（VBO/IBO）渲染到 Phase D 的同一 GBuffer，落地模板渲染管线。

落点：

- `crates/voxel_render/src/shaders/template_mesh.wgsl`【新增】：顶点缓冲（槽 0，`GpuTemplateVertex` 36B：position/normal/uv/material）+ key 表（`GpuMergeKey`）→ GBuffer 三附件。顶点 material 作 key 表下标查真实材质号（`key_table[material].packed_low & 0xFF`，与 rect 路径同构）；albedo=材质哈希色+material/255、normal=世界法线 f16、aux=fract(切向投影 UV)。无 discard 防御（CPU 预展开已保证非退化）。
- `crates/voxel_render/src/gpu/draw_template.rs`【新增】：`TemplateDrawPipeline`（1 顶点缓冲 stride 36 + u32 IBO，TriangleList，反向深度 Greater，三 color target）+ `create_frame_uniform_buffer`/`create_bind_group`/`draw`；`template_index_count==0` 空安全直接 return（不 set size-0 VBO/IBO）。7 个 headless 测试。
- `crates/voxel_render/src/shader.rs`：`TEMPLATE_MESH_WGSL_SRC` + 登记 `WGSL_MODULES`（naga 校验自动覆盖）。
- `crates/voxel_render/src/gpu/mod.rs`：`pub mod draw_template` + 导出 `TemplateDrawPipeline`。

**绕序裁决（本阶段关键，勿重犯）**：管线 `front_face: Ccw` + `cull_mode: Back`——`SHAPE_TEMPLATES` 全部边界三角形经 `push_tri_oriented` 右手定则外向（voxel 侧 `shape_template_has_outward_normals` 锁定），跨方向/全 26 shape 204 三角形在「法线侧取景+反向深度正交」下 NDC 2D 叉积恒 > 0（CCW 正面）。**与 rect 路径的 `Cw` 不矛盾**：两条独立 RenderPipeline，rect 顶点序为匹配 Cw 手工设计（FAMILY_PARAMS flip 表 {1,2,5}），模板顶点序是右手定则外向几何不变量。渲染侧不得翻转顶点序适配剔除（会破坏外向法线/体积累积符号/闭流形定向）。`with_cull_mode` 仍接受 `Cw` 供诊断对比。

**材质语义**：顶点 `material` = `MergeKeyId` 低 8 位（Phase B 固定键空间契约：id==材质号），shader 经 key 表查回真实材质号，与 rect 路径 `key_table[key_id]` 对齐，消除「顶点 material 直接当颜色」的脆弱性。

**测试/验证**：

| 项 | 结果 |
|---|---|
| `cargo test -p voxel_render --lib gpu::draw_template` | 6 全绿（真实执行 llvmpipe，无 skip）：f16 转换自检、RampUpYPos 斜坡 GBuffer 逐像素（哈希色/斜法线 f16/aux alpha）、Full PosY 位 mask 过滤全屏覆盖 + 零掩码空实体、三 shape 绕序诊断（Back==None 计数）、空模板 no-op、多实例共享 key 表 |
| `cargo test -p voxel_render --lib shader` | naga 校验通过（voxel + rect_pull + template_mesh） |
| `cargo test -p voxel --all-targets` | 176 全绿（3 ignored 性能基准） |
| `cargo test -p voxel_render --all-targets` | 104 lib + 4 perf 全绿 |
| `cargo clippy -p voxel -p voxel_render --all-targets -- -D warnings` | 零告警 |

**退出条件**：`cargo test -p voxel_render --lib gpu::draw_template` 全绿 ✅。

### Phase F：Compute 剔除 + Indirect ✅（v2）

**目标**：矩形级 Compute 剔除（视锥 + 背面 + 渲染类 Blend 剔除 + family>5/reserved≠0 退化防御）→ visible 列表 + `DrawIndirectArgs`，GBuffer 矩形绘制改用 `draw_indirect`；`rect_demo` 渲染主循环接入剔除链路。

落点：

- `crates/voxel_render/src/shaders/cull.wgsl`【新增】：五条剔除规则 + `visible_ids`（紧凑可见列表）+ `DrawIndirectArgs`（vertex_count=6 / instance_count=可见数）生成；位段解码与族参数表与 rect_pull.wgsl 逐字一致（禁止分叉）。dispatch 恒 (1,1,1) 单 workgroup 256 线程步进。
- `crates/voxel_render/src/gpu/cull.rs`【新增】：`RectCullPipeline`（new / create_frame_buffers / create_bind_group / run / set_rect_count）+ `RectCullFrame`（visible_buffer / indirect_buffer / params_buffer）；indirect_buffer usage 含 `INDIRECT`。15 个 headless 测试（含端到端 `indirect_draw_matches_direct_draw`：cull+indirect 与 direct 的 GBuffer A/B/C 逐像素一致 + depth 附件读回断言）。
- `crates/voxel_render/src/gpu/draw_rect.rs`：`draw_indirect`（读 `DrawIndirectArgs` 提交，与 direct `draw` 独立；空实体 instance_count=0 空操作）。
- `crates/voxel_render/src/gpu/mod.rs` / `shader.rs`：`pub mod cull` + 导出 + `CULL_WGSL_SRC` 登记（naga 校验自动覆盖）。
- `crates/voxel_render/examples/rect_demo.rs`：渲染主循环接入——每 merge 区域一套 `RectCullFrame`（区域创建时构建 + `set_rect_count` 一次性上传；v2 热替换重建），新增 compute cull pass（逐区域 dispatch）→ GBuffer pass 矩形改 `draw_indirect`（消费该区域 indirect buffer），模板三角形路径不变；`frame_buf` 的 camera_pos 改传**区域局部**相机位置（eye - origin，与区域局部 AABB 同空间，背面剔除正确；rect_pull/模板不消费 camera_pos，无兼容影响）。空区域（rect_count==0）不建 cull 帧（size-0 storage 绑定非法），渲染侧跳过。

**测试/验证**：

| 项 | 结果 |
|---|---|
| `cargo test -p voxel_render --lib gpu::cull` | 15 全绿（真实执行 llvmpipe，无 skip）：五规则各场景 + 随机场景 CPU 参考对照 + 空实体 + >256 步进 + 端到端 indirect==direct |
| `cargo test -p voxel_render --lib shader` | naga 校验通过（voxel + rect_pull + template_mesh + cull） |
| `cargo build -p voxel_render --example rect_demo` | 通过 |
| `rect_demo` 冒烟（timeout 30） | 可启动渲染、v1/v2 骨架断言通过、无 panic/validation error（退出 124 属正常） |
| `cargo clippy -p voxel -p voxel_render --all-targets -- -D warnings` | 零告警 |

**遗留缺口**（Phase G/H 随行补齐）：

- **indirect 路径尚未消费 `visible_ids`**：`rect_pull.wgsl` 的 `vs_main` 以 `instance_index` 直接索引 `rects[]`，`draw_indirect` 只消费 `indirect_args.instance_count`——可见集合为**连续前缀**时与 direct 逐像素一致（端到端测试已证），非前缀（中间矩形被剔除）时绘制错位。消费方接入（rect_pull 增 visible_ids 绑定 + 实例重映射）或跨区域合并统一编排（Phase H 调度器）时落地。
- `depth` 附件读回仅在设备支持 `DEPTH_TEXTURE_AND_BUFFER_COPIES` 时断言（llvmpipe 软件后端降级跳过，color 断言不受影响）。

**退出条件**：`cargo test -p voxel_render --lib gpu::cull` 全绿 ✅。

### Phase G：区块级 LOD ✅（v2）

**目标**：LOD0（全分辨率）+ LOD1（降采样矩形）双级生成与选择，落地区块级 LOD；T0 一并修复既有失败 `cpu::rect_builder::tests::ramps_emit_templates_and_complementary_upgrades`。

落点：

- **T0（前置修复）**：`cpu::rect_builder::tests` 按策划决策 c45ddd9 方案 B 语义更新测试 4b 段匹配（斜面簇归属水平法线主轴平面：RampUpXPos→PosX、RampDownXNeg→NegX）——PosY@11 保留升整格 1×1 rect 断言、改为断言无 [10,10,10] 模板；新增 PosX@11 断言存在归属模板（簇位 1<<6 置位、+Y 半格位 1<<3 为零）。只改测试，未回滚语义。
- **T1**：`crates/voxel_render/src/cpu/lod.rs`【新增】+ `cpu/lod/tests.rs` + `cpu/mod.rs` 导出
  - API：`lod1_profile`（256→128 / 128→64 / 64→32 / 32→32 不降级）、`downsample_model_2x`、`build_lod1_region_surface`
  - 语义：2×2×2 膨胀占据（≥1 非空气即占据，**禁止多数票**；遍历 z 最慢 x 最快取首非空气材质）、形状 boxify 为 Full（shape=1，模板自然为空）、目标区块经 `Chunk::from_fn` + `set_block` 整块写入（空块跳过）、LOD1 与 LOD0 同坐标域（`merge_region` 恒等，区域原点 = merge_region × 半档 voxels_axis，恰为 LOD0 内容缩放 ½，无平移）。7 测试
- **T2**：`crates/voxel_render/src/gpu/lod.rs`【新增】+ `gpu/lod/tests.rs` + `gpu/mod.rs` 导出
  - `LodSelector{enter_lod1, exit_lod1}` + `new(enter, ratio)`（`DEFAULT_HYSTERESIS_RATIO=1.5`，exit=enter/ratio，参数非法 panic）+ `select_instant`（distance>enter → Lod1）+ `select(current, distance)`（带宽 [exit,enter] 内保持当前级）+ helper `region_center`/`distance`；复用既有 `gpu::entity_buffers::LodLevel`。距离度量（屏幕面积）留 Phase H
  - headless 集成测试：LOD1 经 CPU 侧 `view_proj·T(origin)·S(2.0)` 缩放 + camera_pos 同空间缩放 2× 绘制，与 LOD0 同位置命中（覆盖掩码双向断言 TOL=3px、盒内 albedo 逐像素相等、法线 f16 位模式 (0,1,0)、中心深度 |Δ|<1e-3，llvmpipe 真实执行含 depth 断言）。7 测试（2 should_panic）

**测试/验证**：

| 项 | 结果 |
|---|---|
| `cargo test -p voxel_render --lib lod` | 14 passed; 0 failed（退出条件 ✅） |
| `cargo test -p voxel --all-targets` | 176 passed; 0 failed; 3 ignored（既有性能基准） |
| `cargo test -p voxel_render --all-targets` | lib 139 + perf 4 全绿 |
| `cargo clippy -p voxel --all-targets -- -D warnings` / `cargo clippy -p voxel_render --all-targets -- -D warnings` | 零告警 |

**退出条件**：`cargo test -p voxel_render --lib lod` 全绿 ✅。

**遗留缺口**（Phase H 随行补齐）：

- 非零 merge_region 无端到端集成（Phase H 多区域场景覆盖）
- Profile32 [16,32) 区块域界外恒空气仅隐式覆盖
- 屏幕面积度量留 Phase H
- `EntityTransformUniform`/`profile_scale` 死代码 Phase H 统一处理
- `rect_demo` 未接线 LOD（Phase H）

## 下一步（v2 Phase H）

1. `crates/voxel_render/src/scheduler/{mesh,render,feedback,mod}.rs`【新增】：MeshScheduler（`mesh_intake`/`mesh_dispatch`/`mesh_finalize`）与 RenderScheduler（`entity_cull`/`lod_select`/`gpu_upload`/`draw_submit`）手写管理器，游戏层手动调度；双向反馈通道；异步网格化不阻塞帧；不依赖 bootstarp_ecs 的 system/Resource。
2. `crates/voxel_render/src/entity_renderer.rs`【新增】：实体注册/注销/编辑通知 API；预留装饰管线钩子。
3. `crates/voxel_render/examples/spatial_entities_demo.rs`【新增】：在 `rect_demo` 骨架上扩写为多实体 demo（空岛/载具/门，支持编辑/移动），接入 MeshScheduler/RenderScheduler 双向反馈与多实体管理，**不另起炉灶**。
4. 删除旧模块：`bake.rs`、`cache.rs`（旧 MeshCache）、`encode.rs`、`mesh_types.rs`；同时删除 v1 示例 `bootstarp_demo.rs` 与纯 CPU 的 `model_demo.rs`（其神谕自检角色由 `cpu` 链路测试承接）；更新 `lib.rs` re-export 与文档。

退出条件：新 demo 渲染与预期一致（无缺失面/裂缝）；旧 API 不再存在；`cargo test -p voxel -p voxel_render --all-targets` 与 `cargo clippy -p voxel -p voxel_render --all-targets -- -D warnings` 全绿。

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
- **glam `I3`（IVec3）无 `Ord`**：BTreeMap 键须用 `[i32; 3]`（如 `RectPlaneKey.merge_region`），不得给外部类型加 impl
- **smallvec 栈上数组容量 >64**（如 81/258）：需 workspace 声明 `const_generics` feature，否则 `[T; N]: Array` 不满足
- **Rust 默认类型参数仅对类型位置生效**：表达式路径（`PlaneGrid::new`/`PlaneGrid::AXIS_LEN`）必须显式 `PlaneGrid::<P>` 或经类型别名
- **`PlaneReader` 切向原点数组必须按坐标轴下标存放**（`[origin[0], origin[1], origin[2]]`）：禁止按 (u,v,n) 顺序写入——轴置换会让特定法线族误读邻居区块原点、平面被误判为空（Phase A 实测 X 法线族中招）
- **键表簿记字段（如 `CachedRectPlane.source_revision`）不属于一致性指纹**：增量==全量断言只比较几何内容/key_table/target_revision
- **Rust 2024 edition 闭包绑定模式变更**：`filter(|(_, &m)| ...)` 报 "reference pattern not allowed when implicitly borrowing"，须 `.iter().copied().enumerate()` 后 `filter(|&(_, m)| ...)`
- **`TemplateInstance.template_id` 为 u16 而 shape 为 u8**：测试 helper 构造须 `template_id: shape as u16`
- **glam 多版本并存（0.30/0.31/0.32/0.33.3）**：测试中 `use glam::Vec3` 与 voxel 返回类型一致可用；正式代码不写 glam 类型注解
- **Rust 不消费传递依赖**：pollster 虽是 bootstarp_render 传递依赖，dev-dependencies 仍须直接声明
- **headless device**：`Instance::new_without_display_handle()` + `request_adapter(compatible_surface: None)`；storage/compute/indirect 是 wgpu 核心能力，无需额外 feature
- **`RecordWords` 已直接派生 bytemuck::Pod**（voxel 依赖 bytemuck）；不要再为其新增薄包装
- **`merge_regions_for_aabb` 的 count 为 i32 三轴乘积**：超大实体理论溢出 → `with_capacity` 负值 panic；Phase D 加 `debug_assert`
- **rect_pull 绕序 flip 与正负方向非一一对应**：flip 位表 {1,2,5}（PosX/NegY/PosZ）只认逐族 NDC 手算裁决，禁止按 is_pos 推断（族 2 NegY flip=1、族 3 PosY flip=0）
- **模板绕序 `front_face: Ccw`，与 rect 路径 `Cw` 独立共存**：`SHAPE_TEMPLATES` 右手定则外向三角形在「法线侧取景+反向深度正交」下 NDC 2D 叉积恒 > 0（CCW 正面，全 26 shape 204 三角形实证）。两条独立 RenderPipeline 各自匹配自身顶点序来源（rect 顶点序手工设计匹配 Cw，模板顶点序是几何不变量）。禁止在渲染侧翻转模板顶点序适配剔除（破坏外向法线/体积符号/闭流形定向）。
- **wgpu 30 clip 深度域为 [0,1]**（Vulkan 风格）：正交/透视投影必须用反向深度域（near→1、far→0），直接用 glam `opengl::orthographic` 的 [-1,1] 域会整面裁剪
- **GBuffer color 纹理被 resolve pass 采样须加 TEXTURE_BINDING usage**：仅 RENDER_ATTACHMENT|COPY_SRC 时 resolve 采样绑定会报 usage 错误
- **断言守卫**：掩码越界断言必须按「被测掩码为真」守卫（`if m1[i]` 才断言 `m0_dilated[i]`），否则对背景像素误报（Phase G 集成测试实测踩坑）
- **对称场景陷阱**：渲染等价性集成测试必须用非对称场景（偏角盒+视外元素），对称场景会掩盖缩放/平移/镜像错误

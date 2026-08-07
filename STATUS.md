# STATUS — voxel_render 重构进度

> 更新于 2026-08-07
> 契约文档：[`crates/voxel_render/PLAN.md`](crates/voxel_render/PLAN.md)（分阶段实施清单 §13）

## 当前阶段

**Phase 1 完成**（共享形状表面与 IR）——第一切片（表面族、合并键、64 位编解码、模板实例）+ 第二切片（四态遮挡、孤立几何模板、互补升整格、层偏置 roundtrip）全部落地，退出条件满足。

```text
Phase 0 基线与契约冻结 ......... ✅ 完成
Phase 1 共享形状表面和 IR ....... ✅ 完成
Phase 2 CPU 条带/模板池/脏日志 ... ⬜ 未开始
Phase 3 CPU 区域展开和合并 oracle . ⬜ 未开始
Phase 4 GPU ABI/源堆/G0-G6 ....... ⬜ 未开始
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
| `cargo test -p voxel_render --lib` | 25 passed（依赖兼容无回归） |
| `cargo clippy -p voxel -p voxel_render --all-targets -- -D warnings` | 零告警 |

## 下一步（Phase 2）

1. `crates/voxel/src/model/{mod,edit}.rs`：发布 `ChangeJournal`（`BlockChange`：区块键 + `local_aabb` + 整块逃逸阀）
2. `crates/voxel_render/src/cpu/journal.rs`：`RenderDirtyJournal`（脏 AABB 扩张 + 14 族平面去重 + 光晕依赖 + 提交组）
3. `crates/voxel_render/src/cpu/strips.rs`：只读快照任务、边界光晕读取、区块独立条带生成（RLE 不跨区块二维合并）
4. `crates/voxel_render/src/cpu/cache.rs` / `source_arena.rs`：`CpuStripeCache` + 不可变源段
5. 通过 Phase 2 退出条件后进入 Phase 3：CPU 区域平面 oracle（`surface_ir/merge.rs` + `cpu/oracle.rs`）

## 已知坑（勿重犯）

- 瓦片/区块换算：一律用 `TILE_SHIFT` 或 profile 常量，禁止硬编码位移；`TILE_SIZE` 改动须复核全部坐标断言（见仓库记忆 `voxel-render-tile-greedy.md` / `voxel-render-phase0-refactor.md`）
- 轴向面层上界是区域体素长度（256），不是区块内层（32）
- 存储层 `RegionKey` 与渲染 `RegionProfile` 语义分离：未来渲染 profile 改变时，渲染代码用 `DefaultRegionProfile`，不得借用存储层 `I3Ops::region()`
- **互补半格判定必须用开内部（`contains_open`）**：闭合采样把共享边界（斜面接触面对角线）计为重叠，`DISJOINT` 漏判 → 互补降级为 Partial
- **SIMD 双车道共享索引只采样块对角线**：u/v 都是 8 车道向量时 lane-wise 求交只覆盖 8×8 块的 8 个对角点（1152/9216）。覆盖类位（DISJOINT/UNION_FULL）会漏采，必须一轴车道 + 另一轴标量外循环

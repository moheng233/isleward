# STATUS — voxel_render 重构进度

> 更新于 2026-08-07
> 契约文档：[`crates/voxel_render/PLAN.md`](crates/voxel_render/PLAN.md)（分阶段实施清单 §13）

## 当前阶段

**Phase 1 进行中**（共享形状表面与 IR）——已完成第一切片（表面族、合并键、64 位编解码、模板实例），剩余遮挡四态 API 与 CPU 区域平面 oracle。

```text
Phase 0 基线与契约冻结 ......... ✅ 完成
Phase 1 共享形状表面和 IR ....... 🔄 进行中（第一切片完成）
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

### Phase 1 第一切片：共享表面 IR 基础 ✅

**目标**：先把 14 族、编码和模板契约定义清楚，避免 GPU 先实现错误几何。

落点（`crates/voxel/src/surface_ir/`，不依赖 wgpu/rayon/serde）：

- `family.rs`
  - `SurfaceFamily`（14 族：6 轴向 + 8 斜面）+ `SURFACE_FAMILY_COUNT`
  - `PlaneMapping`（normal/u/v 轴 + layer_bias/min/max）+ 静态表 `FAMILY_MAPPINGS`
  - `PlaneCell`（layer + row + column）
  - `SurfaceFamilyInfo` trait（`mapping` / `project` / `valid_layer`）
  - ★ 轴向面层上界 = **REGION_VOXELS=256**（区域体素长度），不是 BLOCK_SIZE=32；正方向面层 = 体素层 + 1，可落到 256
- `codec.rs`
  - `MergeKey`（material + render_class + family_variant + uv/geometry/sample flags）
  - `MergeKeyId` / `KeyTable::canonicalize`（sort_unstable + dedup 后按下标分配 ID，**禁 HashMap 乱序**）
  - `SurfaceRecord` + `RecordWords`（`#[repr(C)]`，64 位：族 4 + 层 10 + row 8 + start 8 + width-1 8 + height-1 8 + key_id 16 + 保留 2）
  - 编解码边界校验：宽高 1..=256、半开区间 `start+width <= 256`、`row+height <= 256`、层/族/保留位
  - `RecordWords` 不派生 `bytemuck`（保 voxel 零渲染依赖；voxel_render 侧自行薄包装）
- `template.rs`
  - `TemplateInstance`（template_id + shape + visible_face_mask + position + key + flags）
  - `sort_key`：`template_id → z → y → x → key`（确定性排序契约）

## 验证状态

| 项 | 结果 |
|---|---|
| `cargo test -p voxel --lib` | 全绿（98 + 新增 profile/坐标契约） |
| `cargo test -p voxel --lib surface_ir` | 14 passed（family 5 + codec 7 + template 1 + 其余） |
| `cargo test -p voxel_render --lib` | 25 passed（单线程；含归因修正后的瓦片边界测试） |
| `cargo clippy -p voxel -p voxel_render --all-targets -- -D warnings` | 零告警 |

## 下一步（Phase 1 剩余 → Phase 2）

1. `crates/voxel/src/shape/adjacency.rs`：遮挡 API 扩展为四态（完整覆盖 / 部分覆盖 / 互补半格 / 无覆盖）
2. 每个形状建立孤立几何模板，验证外向法线、三角形不退化、体积比例（测试入口见 PLAN §13 Phase 1）
3. `crates/voxel/src/surface_ir/merge.rs`：CPU 区域平面 oracle（`RunMerge` + `CanonicalGreedy`）
4. 通过 Phase 1 退出条件后进入 Phase 2：CPU 条带管线 + `RenderDirtyJournal` + `CpuStripeCache`

## 已知坑（勿重犯）

- 瓦片/区块换算：一律用 `TILE_SHIFT` 或 profile 常量，禁止硬编码位移；`TILE_SIZE` 改动须复核全部坐标断言（见仓库记忆 `voxel-render-tile-greedy.md` / `voxel-render-phase0-refactor.md`）
- 轴向面层上界是区域体素长度（256），不是区块内层（32）
- 存储层 `RegionKey` 与渲染 `RegionProfile` 语义分离：未来渲染 profile 改变时，渲染代码用 `DefaultRegionProfile`，不得借用存储层 `I3Ops::region()`

# voxel_render 重构实施计划 v2

> 状态：旧原型迁移参考，不是当前架构入口。当前唯一架构与阶段验收见根 DESIGN.md / STATUS.md。
>
> 版本：v2（2026-08-09），替代 v1（GPU G0-G6 平面展开/合并路线）。
>
> 目标：把当前“CPU 在 render tile 内直接二维贪婪、GPU 按 tile 直接绘制”的实现，重构为“**CPU 直接矩形生成 + 自适应实体合并 + 全局调度**”的架构：编辑时直接从体素生成矩形 IR，模板实例 CPU 预展开为三角形，GPU 只做 Vertex Pulling 矩形绘制、预展开模板三角形绘制、compute 剔除 + indirect、GBuffer 输出。
>
> 本文保留旧原型的数据结构与迁移背景，不再约束新运行时；本文旧阶段编号不等于根 STATUS 的 D1–D5。

## D1 当前入口（2026-10-19）

- `bootstarp_render::scene` 管理通用场景身份、generation、刚体位姿和边界，不反向依赖 voxel。
- `voxel_render::scene` 提供 `CellCoord`、`GridVertex`、不可变 `ContentRequest`、Cell-local 边界和 CPU 几何仓库，初期 Profile32 与 Brick 一一对应；内容更新暂按实体完整构建，不宣称已实现 D2 有界调度。
- `gpu::scene::SceneRenderer` 按几何句柄持有上传适配和逐 Cell uniform，使用 CPU 实体/Cell 两级剔除、普通 draw。该缓存与所属 RenderWorld 配对，句柄不是跨世界身份。
- 矩形/模板共享实际 144 字节 `DrawUniform`：列主序 view_proj、camera_pos、local_to_world；旧未使用的 `EntityTransformUniform` 已删除。模板顶点的 material 字段为完整 u16 键索引，GPU 零扩展为 u32 查表。
- 游戏层 `isleward::demo` 持有模型与绝对模拟时间脚本，`demo_host` 手动提取、构建、绘制。运行 `cargo run -p isleward --example d1_demo`；重放与设备实测记录见根 STATUS §2.4。
- 仍未完成 D2 调度/几何语义、D3 共享页/预算上传/真实完成回收、D4 LOD 和 D5 透明/端到端验收，不将旧阶段原型标为这些阶段完成。

## 1. 目标与已冻结决策

### 1.1 目标管线

```text
每个空间实体（hecs Entity，含动态空岛/载具/门）
  ├─ Transform（世界位姿，每帧从 hecs World 查询）
  ├─ VoxelModel（voxel crate，Slab/RegionTable）
  │     └─ ModelVersion + ChangeJournal
  └─ 体素渲染组件（本计划新增）
        ├─ MergeProfile（按实体 AABB 自适应选择 32³/64³/128³/256³）
        ├─ CpuRectCache（区块/平面级矩形缓存，由编辑增量驱动）
        ├─ CpuTemplateMesh（CPU 预展开三角形，随实体变化更新）
        └─ GpuEntityBuffers（矩形/三角形/key 表 buffer，双缓冲 active/building）

全局调度层（本计划新增，手写管理器 + 手动调度）
  ├─ MeshScheduler：接收实体编辑/注册 → 任务队列（优先级/去重/预算）
  │   → 并行工作池执行矩形/模板/LOD 生成 → 产出 CpuRectCache/CpuTemplateMesh
  └─ RenderScheduler：接收 MeshScheduler 产出 → 实体剔除/排序/LOD 选择
      → GPU 缓冲调度/批次合并 → 提交 indirect draw

渲染管线（全局）
  1. RenderScheduler 实体级视锥剔除 → 可见实体列表
  2. 双向反馈：RenderScheduler 把可见性/LOD 需求反馈给 MeshScheduler，指导优先重建
  3. 每实体：区块级 LOD 选择（按相机距离/屏幕面积）
  4. 矩形：Vertex Pulling 解码 → GBuffer
  5. 模板三角形：预展开 VBO/IBO → GBuffer
  6. 延迟光照/后处理
```

### 1.2 决策

以下决策在本轮已经确定，后续实现不得重新引入相反的所有权模型：

1. **跳过 GPU 平面展开/合并**。GPU 不再执行 G0-G6 compute 网格化；合并逻辑全部留在 CPU。
2. **去掉条带中间层与 PlaneGrid 展开**。CPU 编辑时直接从体素生成矩形 IR，不再生成 `CpuStripeCache` 行级条带，不再 `expand_plane` 到 256×256 PlaneGrid。
3. **模板实例 CPU 预展开**。不再上传 `SHAPE_TEMPLATES` 到 GPU 做解析重建；CPU 侧把 `TemplateInstance` 展开为三角形顶点/索引，GPU 直接绘制。
4. **合并 profile 按空间实体大小自适应**。小实体 32³、中型 64³/128³、巨型 256³+多区域，不再全局固定 256³；Profile 上限 256，SurfaceRecord 64 位 ABI 保持不变。
5. **区块级 LOD**。每实体按距离选择 LOD0/LOD1/LOD2，首期实现 LOD0 + LOD1（降采样矩形）。
6. **矩形/模板输出到 GBuffer**。采用延迟渲染；透明材质（Blend）保留前向 pass 或 OIT 扩展。
7. **每空间实体一个渲染单元**。实体级视锥剔除、距离排序、LOD 选择、buffer 提交。
8. **新增全局调度器**。`MeshScheduler`（网格化）与 `RenderScheduler`（渲染）双向反馈，异步网格化；游戏层通过实体注册/注销/编辑通知交互。
9. **调度器为手写管理器，手动调度**。游戏不直接使用 ECS 调度；hecs World 仅作实体/组件存储。`MeshScheduler`/`RenderScheduler` 是普通管理器结构体，由游戏层手动调用其 `tick`/`begin_frame`/`end_frame` 等方法驱动；每实体渲染状态用 hecs 组件承载。bootstarp_ecs 后续重构时调度器不受影响。
10. **继续使用工作区 `voxel` crate**。废弃 voxelis 迁移计划；渲染层接口保持与 `voxel::ModelVersion`/`ChangeJournal` 对齐。
11. **空岛动态性**。空岛不是静态的，也是可移动/旋转的空间实体；渲染管线与载具同构处理。
12. **旧代优先可见**。已有区域重建时继续绘制旧 active generation；首次流入区域先绘制占位 LOD，数据就绪后异步升级。
13. **网络同步边界**。游戏层完成体素数据同步/差分应用后调用 `register_entity`/`notify_edit`；渲染管线不直接感知网络。
14. **装饰管线预留**。在 `entity_renderer` 中预留装饰组件字段与渲染钩子，当前版本只渲染体素。
15. **超小型实体实例化**。仅数个体素的实体合并到全局小实体池，用实例化渲染共享矩形数据，减少独立 buffer 开销。

### 1.3 不属于本计划的内容

- 网络协议、体素差分格式和空间实体兴趣管理（`bootstarp_net` 负责）。
- 碰撞求解器本身。碰撞可读取 `voxel` 中的 CPU 表面 IR。
- 装饰管线的具体实现（仅预留接口）。
- 完整 OIT、复杂透明排序算法和级联阴影算法。
- 整个 `bootstarp_render` ECS 六阶段框架的重写。调度器为手写管理器，不依赖 bootstarp_ecs 的 system 调度（bootstarp_ecs 后续也会重构）。

## 2. 当前实现与重构边界

当前控制路径位于：

- [`src/bake.rs`](src/bake.rs)：`bake_tile`、`scan_layer` 在 CPU 的 `128³` tile 窗口内完成二维贪婪。
- [`src/cache.rs`](src/cache.rs)：`MeshCache` 按 tile 保存 `TileMesh`。
- [`src/mesh_types.rs`](src/mesh_types.rs)：`FaceRect` 是旧 CPU 增量索引。
- [`examples/bootstarp_demo.rs`](examples/bootstarp_demo.rs)：每个 tile 建立顶点/索引 buffer，然后调用 `draw_indexed`。
- [`src/shaders/voxel.wgsl`](src/shaders/voxel.wgsl)：从顶点属性读取 CPU 已展开的顶点字。

已完成 Phase 0-3（v1）的 CPU 侧基础设施：

- `voxel::surface_ir`：64 位 `SurfaceRecord`、`MergeKey`/`KeyTable`、`PlaneGrid`/`merge_plane`、`CpuRegionSurface`、14 族 `SurfaceFamily`。
- `voxel_render::cpu`：`RenderDirtyJournal`/`BuildToken`、`CpuStripeCache`（行级条带）、`StripeSourceArena`、`build_region_surface`/`expand_plane`（全量 oracle）。

重构后的所有权变化：

| 数据 | 新权威方 | 生命周期 | 允许的消费者 |
|---|---|---|---|
| 体素快照 | `voxel::ModelVersion` | 版本快照 | 网络、碰撞、CPU 渲染任务 |
| CPU 矩形记录 | `voxel_render::cpu::rect_cache` | 区块/区域缓存 | GPU 上传、CPU oracle、碰撞适配 |
| CPU 模板网格 | `voxel_render::cpu::template_mesh` | 实体缓存 | GPU 模板 VBO/IBO、CPU 几何回退 |
| CPU 区域面片 IR | `voxel::surface_ir::region` | 任务或 oracle 生命周期 | 碰撞适配、全量对照 |
| GPU 矩形/模板缓冲 | `voxel_render::gpu` | build/active generation | 剔除、Vertex Pulling、GBuffer |
| 间接参数 | `voxel_render::gpu` | 当前帧或 active generation | Graphics indirect draw |

核心规则：**最终矩形不保存来源区块所有权**。CPU 矩形可以保存来源区块和版本依赖；GPU 展开到实体级缓冲后，区块边界必须消失。

## 3. 目标模块布局

### 3.1 `voxel` 共享逻辑层

```text
crates/voxel/src/
├── consts.rs              # RegionProfile 泛型化（Profile32/64/128/256）
├── model/                 # ModelVersion、Revision、ChangeJournal（不变）
├── shape/
│   ├── mod.rs
│   ├── adjacency.rs
│   └── template.rs        # 补充三角形法线/UV/簇位标注
└── surface_ir/
    ├── mod.rs
    ├── codec.rs           # SurfaceRecord 按 profile 参数化（≤256）
    ├── family.rs
    ├── template.rs        # TemplateInstance（position 域按 profile）
    └── merge.rs           # PlaneGrid/merge_plane 保留为全量 oracle
```

### 3.2 `voxel_render` 客户端层

```text
crates/voxel_render/src/
├── lib.rs
├── cpu/
│   ├── mod.rs
│   ├── journal.rs          # RenderDirtyJournal（保留，消费方式改）
│   ├── rect_builder.rs     # 【新增】编辑 AABB → 四态遮挡 → 直接矩形生成
│   ├── rect_cache.rs       # 【新增】平面级矩形缓存，增量重建
│   ├── template_mesh.rs    # 【新增】TemplateInstance → CpuTemplateMesh
│   ├── lod.rs              # 【新增】降采样体素、LOD 矩形生成
│   ├── oracle.rs           # 保留为全量对照
│   └── source_arena.rs     # 保留 SubmissionId，用于 GPU buffer 回收
├── gpu/
│   ├── mod.rs
│   ├── abi.rs              # 【新增】POD ABI（RecordWords 复用 voxel::surface_ir、GpuTemplateVertex、EntityTransformUniform、DrawIndirectArgs）
│   ├── entity_buffers.rs   # 【新增】每实体矩形/模板/key 表 buffer 管理
│   ├── merge_profile.rs    # 【新增】按实体 AABB 选择 profile，计算区域划分
│   ├── gbuffer.rs          # 【新增】GBuffer 创建/绑定/清除
│   ├── draw_rect.rs        # 【新增】矩形 Vertex Pulling 管线
│   ├── draw_template.rs    # 【新增】模板三角形管线
│   ├── cull.rs             # 【新增】compute 剔除 + indirect
│   └── lod.rs              # 【新增】LOD 选择执行
├── scheduler/
│   ├── mod.rs              # 【新增】调度器模块导出
│   ├── mesh.rs             # 【新增】MeshScheduler（手写管理器）
│   ├── render.rs           # 【新增】RenderScheduler（手写管理器）
│   └── feedback.rs         # 【新增】双向反馈通道
├── entity_renderer.rs      # 【新增】实体注册/注销/编辑通知 API，装饰管线钩子
├── shaders/
│   ├── rect_pull.wgsl      # 【新增】矩形解码 → GBuffer
│   ├── template_mesh.wgsl  # 【新增】预展开三角形 → GBuffer
│   ├── cull.wgsl           # 【新增】剔除 compute
│   └── voxel.wgsl          # 片元逻辑保留，顶点阶段被替代
└── ...

旧的 `bake.rs`、`cache.rs`（旧 MeshCache）、`encode.rs`、`mesh_types.rs`、`cpu/strips.rs`、`cpu/cache.rs` 条带路径在迁移完成后删除。
```

### 3.3 调度器与 EC 存储集成

游戏架构为「ECS 仅作存储（EC）+ 手写管理器 + 手动调度」：hecs World 仅承载实体与组件，不存在 Resource 概念，system 不由框架调度。

- `MeshScheduler`：普通管理器结构体（自有状态 `MeshSchedulerState`），由游戏层在客户端 tick（如 30Hz）中手动按序调用 `mesh_intake()` → `mesh_dispatch()` → `mesh_finalize()`。
- `RenderScheduler`：普通管理器结构体（自有状态 `RenderSchedulerState`），由游戏层在主线程渲染帧中手动按序调用 `entity_cull()` → `lod_select()` → `gpu_upload()` → `draw_submit()`。
- 每实体渲染状态组件（hecs 仅作存储）：
  - 逻辑侧：`VoxelEntity { model: Arc<VoxelModel>, profile: MergeProfile, dirty: bool, last_synced_revision: u64 }` + `DecorationList`（预留）。
  - 渲染侧：`RenderVoxelEntity { transform: Mat4, profile: MergeProfile, active_buffers: Option<GpuEntityBuffers>, building_buffers: Option<GpuEntityBuffers>, lod_level: LodLevel, visible: bool }`。
- 逻辑→渲染同步：由游戏层在固定同步点手动把 `VoxelEntity` + `Transform` 拷贝/派生为 `RenderVoxelEntity`（同步窗口由游戏层管理器决定，不依赖 Extract 框架机制）。

### 3.4 Cargo 依赖边界

最终 `crates/voxel_render/Cargo.toml` 的方向：

```toml
[dependencies]
voxel = { path = "../voxel" }
rayon.workspace = true
wgpu.workspace = true
bytemuck = { version = "1", features = ["derive"] }
smallvec = { version = "1", features = ["union", "const_generics"] }
bootstarp_ecs = { path = "../bootstarp_ecs" }
hecs.workspace = true

[dev-dependencies]
naga = { version = "30", features = ["wgsl-in"] }
criterion = "0.8"
bootstarp_render = { path = "../bootstarp_render", default-features = false, features = ["egui"] }
glam.workspace = true
```

`bootstarp_render` 只提供通用的 `Device`、`Queue`、surface 和帧生命周期，不反向依赖体素语义。示例依赖 `bootstarp_render`，正式的 GPU 资源和 pass 编排必须位于 `voxel_render::gpu`。

## 4. 空间与坐标契约

### 4.1 自适应合并 profile

存储区块固定为 `32³`。合并区域通过 `MergeProfile` 按空间实体大小选择：

```rust
pub const BLOCK_SIZE: usize = 32;

pub trait RegionProfile {
    const BLOCKS_AXIS: usize;
    const VOXELS_AXIS: usize;
    const BLOCK_SHIFT: u32;
    const REGION_SHIFT: u32;
}

pub enum Profile1 {}   // 32³
pub enum Profile2 {}   // 64³
pub enum Profile4 {}   // 128³
pub enum Profile8 {}   // 256³

pub type DefaultRegionProfile = Profile8;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MergeProfile {
    Profile32,
    Profile64,
    Profile128,
    Profile256,
}

impl MergeProfile {
    pub fn voxels_axis(self) -> u16 { ... }
    pub fn blocks_axis(self) -> u16 { ... }
    pub fn from_aabb(aabb: Aabb, storage_kind: StorageKind) -> Self { ... }
}
```

实现注意：

- 不能把 `>> 3`、`* 32`、`255` 散落到渲染代码中。
- `SurfaceRecord`/`TemplateInstance` 坐标域按 profile 参数化；Profile≤256 时 64 位 ABI 不变。
- 巨型实体用多个 256³ 区域拆分；渲染 profile 不再与存储层 `RegionKey` 恒等，渲染代码使用 `MergeProfile`，不得借用存储层 `I3Ops::region()`。
- 记录编码最多支持 256 格/轴。

### 4.2 表面族

14 个族表示平面方向，不表示形状数量。定义与 v1 相同，见 [`voxel/src/surface_ir/family.rs`](../voxel/src/surface_ir/family.rs)。

每个族提供固定坐标映射 `PlaneMapping`；斜面层使用族相关有符号编码。任何将斜面方程常数直接转换为 `u16` 的代码都应在 code review 中拒绝。

## 5. 共享 IR 契约

### 5.1 合并键

`MergeKey` 与 v1 相同：决定两条面能否并入同一矩形。`KeyTable::canonicalize` 必须排序后去重再分配 ID，禁止 `HashMap` 迭代顺序。

### 5.2 64 位表面记录

条带和矩形逻辑上都使用 64 位记录，GPU 只读取两个 32 位字。位段与 v1 相同：

| 位段 | 宽度 | 含义 |
|---|---:|---|
| `family` | 4 | 0..13 |
| `layer_code` | 10 | 族相关偏置后的层常数 |
| `row` | 8 | 平面内行坐标 |
| `start` | 8 | 平面内起点 |
| `width_minus_one` | 8 | 宽度减一，支持 1..256 |
| `height_minus_one` | 8 | 高度减一；条带固定为 0 |
| `key_id` | 16 | 当前批次的合并键 ID |
| 保留 | 2 | 必须为 0 |

坐标域按 `MergeProfile` 参数化：`start + width <= profile.voxels_axis()`、`row + height <= profile.voxels_axis()`。

### 5.3 模板实例

`TemplateInstance` 定义与 v1 相同，但 `position` 的域按 `MergeProfile` 确定（`0..profile.voxels_axis()`）。

### 5.4 CPU 区域面片 IR

`CpuRegionSurface` 保留为全量对照 oracle 输出格式，与 v1 相同。

## 6. 版本、脏日志与过期规则

### 6.1 voxel 版本变更记录

`ModelVersion`/`ChangeJournal`/`BlockChange` 与 v1 相同。**分层纪律不变**：`voxel::ModelVersion` 只存「体素粒度变更」，渲染侧派生「面粒度变更」。

### 6.2 RenderDirtyJournal

`voxel_render::cpu::journal` 与 v1 相同，负责把 `ChangeJournal` 变成渲染任务。`affected_planes` 供 `rect_builder` 直接消费。

### 6.3 过期检查

所有 CPU job、GPU task 和提交结果都带 `BuildToken`。提交前必须检查 `source_id`、`target_revision`、`dependency_revision`、`build_epoch` 全匹配，否则作废。

## 7. CPU 直接矩形生成

### 7.1 任务边界

```rust
pub struct RectBuildTask {
    pub snapshot: Arc<ModelVersion>,
    pub token: BuildToken,
    pub profile: MergeProfile,
    pub block: I3,
    pub local_aabb: Aabb,
    pub affected_planes: Vec<PlaneKey>,
}
```

任务只持有不可变快照，不接受 `&mut VoxelModel`。

**读取层**：`RectBuilder` 不使用 `TileReader` 的 `HashMap` 逐体素查找，改用**平面预取数组**（`PlaneReader`）：

```rust
struct PlaneReader<'a> {
    /// 切向区块槽数组（SmallVec 栈上存储，依 MergeProfile 定长：
    /// Profile32=1×1、Profile64=3×3、Profile128=5×5、Profile256=9×9，含 halo。
    /// 栈上容量取最大 9×9=81，小 profile 不触发堆分配）。
    slots: SmallVec<[Option<&'a Slot>; 81]>,
    /// 区块坐标原点（切向 u/v 轴的区块起点）。
    block_origin: I3,
    /// 切向区块数（u/v 轴各 blocks_axis + halo）。
    blocks_uv: usize,
}

impl<'a> PlaneReader<'a> {
    /// 预取受影响平面涉及的全部区块：一次性调用 `ModelVersion::block_slot`
    /// 填充 `slots`（O(区块数)，而非 O(w×h) 次哈希查找）。
    fn prefetch(
        version: &'a ModelVersion,
        profile: MergeProfile,
        region: MergeRegionKey,
        family: SurfaceFamily,
        layer: i16,
    ) -> Self;

    /// 读单个体素（区域局部坐标）：`u >> BLOCK_SHIFT` 直接索引 `slots`，
    /// 零哈希、零分支（数组连续内存，CPU 预取器友好）。
    #[inline]
    fn read(&self, u: i32, v: i32, n: i32) -> Symbol;

    /// 预取整行 + halo（左 1 + blocks_axis*32 + 右 1），供行扫描批量处理。
    /// 返回行切片与左右端点，邻居查询零成本（数组偏移，不重复查找区块）。
    fn read_row_with_halo(&self, v: i32, n: i32) -> RowWithHalo<'a>;
}
```

### 7.2 直接矩形生成流程

算法以现有 `bake.rs::scan_layer` 的**二维贪婪网格合并**为参考实现（键矩阵 + 行扩展 + 列扩展 + 已用标记），差异仅在于：扫描窗口从 tile 内窗口改为 `MergeProfile` 区域，键从旧 `FaceRect` 材质号改为 `MergeKey`，输出从 `FaceRect` 改为 `SurfaceRecord`，并叠加四态遮挡与半格分流。

1. **平面枚举**：对 `affected_planes` 中每个 `(family, layer)` 平面，在 `MergeProfile` 区域内建立 `voxels_axis × voxels_axis` 的平面窗口（内存临时结构，不持久化 256×256 网格）。**空段跳过**：`PlaneReader::prefetch` 时查询各区块 `Slot::plane_summary`，全空气/全遮挡的 `(family, layer)` 平面直接跳过，不构建键矩阵、不进入合并循环。
2. **键矩阵构建**：按 `PlaneMapping` 把平面格 `(row, start)` 映射回体素坐标，逐格计算面键：
   - 从 `PlaneReader::read_row_with_halo` 一次取一行（含左右 halo），邻居查询零成本。
   - 从 `Slot`/稀疏掩码判断空气；`Uniform` 走壳层快路径，`Chunk` 优先使用 `plane_summary`、`nonempty_rows` 和行掩码跳过空行/空段。
   - 使用有方向的覆盖查询（`occlusion_four_state`/`occlusion_four_state_neg`）判定面是否发射。
   - 完整格面键 = `MergeKey`（材质/渲染类/纹理/采样/几何标志）；半格面写入模板候选，键置空。
   - **键压缩**：键矩阵用 `u16`（`MergeKey` 哈希或 `KeyTable` 临时 ID ≤ 65535）而非 `u32`，内存减半（256×256×2B = 128KiB → 64KiB），缓存行利用率翻倍。
3. **二维贪婪合并**（与 `scan_layer` 同构）：
   - **行 RLE 预压缩**：对每行键矩阵先做 Run-Length Encoding（同键连续段），合并时以「段」为单位而非「格」为单位；行扩展直接跳到段尾，列扩展用位掩码批量比较（`u64` AND）。
   - 按 `row → start` 扫描顺序找首个未覆盖且键非空的段为锚点。
   - **行扩展**（宽度方向）：沿 `start` 轴延伸，直到遇到已用段、空键或不同 `MergeKey`。
   - **列扩展**（高度方向）：沿 `row` 轴延伸，整行内所有段必须键相同且未用，否则停止。
   - 标记矩形覆盖的所有格为已用，生成一个 `SurfaceRecord`（`width_minus_one`/`height_minus_one` 记录宽高）。
   - 重复直到平面扫描完。
4. **跨区块合并**：键矩阵在 `MergeProfile` 区域整域构建，区块边界不硬分割；只有 `MergeProfile` 区域边界是合并硬边界。
5. **半格与斜面**：互补半格同区块升整格参与合并；不可升面与斜面写入模板候选列表，进入 §8 的 CPU 预展开流程。
6. **covered 矩形列表**（增量重建时）：保留矩形用 `SmallVec<[(u0, u1, v0, v1); N]>` 矩形列表表示（而非 w×h 位图），合并时检查锚点是否在任一矩形内；稀疏增量编辑避免位图分配与填充。
7. **平面级并行**：不同 `(family, layer)` 平面独立，用 rayon `par_iter` 并行构建键矩阵和合并；行 RLE 阶段也可行内并行（列扩展需顺序）。

`PlaneGrid`/`merge_plane` 保留为全量对照 oracle（`CanonicalGreedy`），`RectBuilder` 的增量结果必须与其逐矩形一致。

### 7.3 CPU 矩形缓存

```rust
pub struct RectPlaneKey {
    pub merge_region: MergeRegionKey,
    pub family: SurfaceFamily,
    pub layer: i16,
}

pub struct CachedRectPlane {
    pub rects: Vec<SurfaceRecord>,
    pub source_revision: u64,
    pub merge_mode: MergeMode,
}

pub struct CpuRectCache {
    pub planes: BTreeMap<RectPlaneKey, CachedRectPlane>,
    pub target_revision: u64,
}
```

更新规则：

- 脏编辑只重建受影响 `(family, layer)` 平面的矩形，未受影响平面复用。
- 同一版本内多次编辑先合并到最新目标 revision；尚未提交的中间 CPU 结果可以取消。
- 结算时按确定顺序生成实体级完整矩形描述。

### 7.4 不可变源段与延迟回收

`StripeSourceArena` 保留，用于管理 CPU 矩形段的不可变引用与 `SubmissionId` 延迟回收。

## 8. 模板实例 CPU 预展开

### 8.1 展开流程

每个 `TemplateInstance` 按 `SHAPE_TEMPLATES[shape]` 展开为三角形列表：

- 顶点坐标 = 区域局部 `position` + 模板三角形单位立方体顶点。
- 顶点包含位置、法线、UV、材质索引。
- 按 `visible_face_mask` 过滤三角形（需 `shape/template.rs` 补充三角形→簇位标注）。

### 8.2 输出

```rust
pub struct TemplateVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub material: u8,
}

pub struct CpuTemplateMesh {
    pub vertices: Vec<TemplateVertex>,
    pub indices: Vec<u32>,
}
```

GPU 每实体一个模板 VBO/IBO，直接 `draw_indexed` 或并入 GBuffer 管线。

## 9. GPU ABI 与资源所有权

### 9.1 GPU POD

GPU ABI 只使用标量和 `[u32; N]`/`[f32; N]`，避免 `vec3` 对齐差异：

```rust
// 矩形记录 64 位位段：直接复用 voxel::surface_ir::RecordWords（已派生
// bytemuck::Pod/Zeroable），渲染侧不再定义 GpuRecordWords 薄包装。
pub struct RecordWords { pub lo: u32, pub hi: u32 } // voxel::surface_ir，已派生 Pod

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuTemplateVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub material: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct EntityTransformUniform {
    pub transform: [[f32; 4]; 4],
    pub profile_scale: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DrawIndirectArgs {
    pub vertex_count: u32,
    pub instance_count: u32,
    pub first_vertex: u32,
    pub first_instance: u32,
}
```

### 9.2 缓冲区清单

| 缓冲 | Usage | 生命周期 | 所有者 |
|---|---|---|---|
| 矩形缓冲 | `STORAGE + COPY_DST` | 每实体 active/building | `GpuEntityBuffers` |
| 模板 VBO/IBO | `VERTEX + INDEX + COPY_DST` | 每实体 active/building | `GpuEntityBuffers` |
| key 表 | `STORAGE + COPY_DST` | 每实体构建批次 | `GpuEntityBuffers` |
| GBuffer A/B/C | `RENDER_ATTACHMENT` | 每帧 | `GBuffer` |
| 可见 ID | `STORAGE` | 当前帧 | `Cull` |
| indirect 参数 | `STORAGE + INDIRECT` | 当前帧/代 | `Draw` |
| 状态/溢出 | `STORAGE + COPY_SRC` | 低频诊断 | `RenderScheduler` |

### 9.3 渲染 pass 契约

| Pass | 输入 | 输出 | 必须保证 |
|---|---|---|---|
| Cull Compute | 矩形缓冲、key 表、相机 uniform、区域变换表 | visible_rect_ids、DrawIndirectArgs | 只读矩形源数据；剔除不修改内容 |
| Rect GBuffer | 矩形缓冲、visible 列表、族参数表 | GBuffer A/B/C | Vertex Pulling 解码；无顶点属性 |
| Template GBuffer | 模板 VBO/IBO、实体变换 | GBuffer A/B/C | 预展开三角形直接绘制 |
| Deferred Lighting | GBuffer | 最终颜色 | 统一光照/阴影/后处理 |

## 10. 区块级 LOD

### 10.1 LOD 层级

- LOD0：全分辨率矩形 + 模板三角形。
- LOD1：降采样体素（如 2×2×2 合并为单一体素）后重新矩形化，或直接用更粗 `MergeProfile` 生成。
- LOD2：实体包围盒/公告牌（后续）。

### 10.2 LOD 选择与切换

- 每区域/区块计算屏幕空间误差或相机距离。
- `RenderScheduler` 按距离/屏幕面积选择当前帧 LOD；切换用 hysteresis 避免抖动。
- 每区域维护多个 LOD 的 `CpuRectCache` 版本；`MeshScheduler` 调度 LOD 生成。

## 11. 多空间实体渲染组织

### 11.1 实体渲染单元

- 实体级视锥剔除（用实体 AABB + Transform）。
- 可见实体按距离排序（近→远，透明远→近）。
- 每实体提交其 LOD 后的矩形 buffer + 模板 VBO。
- 变换：每实体一个 256B 动态偏移 uniform（`entity_transform` + `profile_scale`）。

### 11.2 超小型实体实例化

- 识别仅数个体素的实体，合并到全局小实体池。
- 用实例化渲染共享矩形数据，减少独立 buffer 开销。

### 11.3 流式加载

- 实体注册后立即可渲染，初始 LOD 为占位（包围盒/空）。
- 体素数据就绪后由 `MeshScheduler` 异步升级为完整 LOD。

## 12. 全局调度器

### 12.1 MeshScheduler（网格化调度器）

- **职责**：任务队列（优先级/去重/预算）、并行工作池、增量合并、LOD 生成调度、内存/缓存压力控制。
- **异步模型**：后台线程执行，渲染帧继续绘制旧数据；完成后双缓冲原子交换。
- **API**：`register_entity(entity, voxel_model)` / `unregister_entity(entity)` / `notify_edit(entity, journal)` / `request_lod(entity, lod_level)`。
- **EC 集成**：`MeshScheduler` 为手写管理器结构体，由游戏层在客户端 tick 中手动按序调用 `mesh_intake()` → `mesh_dispatch()` → `mesh_finalize()`；状态为自有字段，不存 Resource。

### 12.2 RenderScheduler（渲染调度器）

- **职责**：实体剔除与排序、GPU 缓冲/资源调度、渲染批次与 indirect 合并、LOD 选择执行、帧 pacing 与预算。
- **双向反馈**：把可见性/LOD 需求实时反馈给 MeshScheduler。
- **Transform 获取**：每帧直接查询 hecs World 获取注册实体的 Transform 组件。
- **API**：`begin_frame(camera)` / `submit_entity(entity, buffers)` / `end_frame(encoder)` / `get_visibility_feedback()`。
- **EC 集成**：`RenderScheduler` 为手写管理器结构体，由游戏层在主线程渲染帧中手动按序调用 `entity_cull()` → `lod_select()` → `gpu_upload()` → `draw_submit()`；状态为自有字段，不存 Resource。

### 12.3 调度器协作流程

```text
游戏层：register_entity / notify_edit（网络同步完成后调用）
    ↓
MeshScheduler：合并/去重/排队 → 后台线程生成矩形/模板
    ↓ 完成通知 + 双缓冲交换
RenderScheduler：可见性反馈 → 指导 MeshScheduler 优先级
    ↓
RenderScheduler：剔除/排序/LOD 选择 → GPU 上传/绘制
```

## 13. 构建代与区域生命周期

### 13.1 状态机

```text
Absent
  -> Placeholder（流式加载，占位 LOD）
  -> CpuBuilding（MeshScheduler 后台生成矩形/模板）
  -> GpuUploading（RenderScheduler 上传 buffer）
  -> Active
  -> StaleRebuilding（编辑触发重建）
  -> Active（新代原子交换）
```

### 13.2 generation 数据结构

```rust
pub struct GpuEntityBuffers {
    pub rect_buffer: wgpu::Buffer,
    pub template_vbo: wgpu::Buffer,
    pub template_ibo: wgpu::Buffer,
    pub key_table_buffer: wgpu::Buffer,
    pub rect_count: u32,
    pub template_index_count: u32,
    pub token: BuildToken,
}

pub struct EntityRenderState {
    pub active: Option<GpuEntityBuffers>,
    pub building: Option<GpuEntityBuffers>,
    pub state: EntityRenderStateKind,
    pub lod_level: LodLevel,
}
```

### 13.3 提交规则

Compute/上传只能写 `building`。提交 pass 只在以下条件全部成立时交换 active：

- 矩形/模板构建完成且无溢出/冲突。
- 所有源段已上传。
- `BuildToken` 仍匹配当前 source。
- 旧 active 进入 retired 队列，按真实 GPU submission 完成序号回收。

## 14. 调度、预算与提交顺序

### 14.1 单帧阶段

`RenderScheduler::begin_frame` → `entity_cull()` → `lod_select()` → `gpu_upload()` → `draw_submit()` → `end_frame`，全部由游戏层在主线程手动按序调用。

`MeshScheduler` 在客户端 tick 中由游戏层手动运行 `mesh_intake()` → `mesh_dispatch()` → `mesh_finalize()`；后台 rayon 任务异步完成矩形/模板构建，完成后通过双缓冲交换提交给 RenderScheduler。

### 14.2 预算

`MeshScheduler` 维护：CPU 脏平面数、上传字节、矩形发射数、并发任务数上限。

`RenderScheduler` 维护：每帧 GPU 上传字节、绘制实体数、矩形/三角形数、indirect draw call 数上限。

任务优先级按以下因素组合：首次可见、屏幕面积、相机距离、旧 active 版本年龄、当前编辑交互性、实体类型（载具 > 静态岛）。

## 15. 分阶段实施清单

以下阶段严格按顺序推进。每阶段都必须先通过“退出条件”，再进入下一阶段。

### 15.0 迁移策略：骨架前置（skeleton-first）

为避免 C/D/E/F 五个 GPU 阶段在无可视化验证的情况下憋到 Phase H 一次性重写，本计划采用**骨架前置**路线：从 Phase C 起，把 demo 的 CPU 数据生产与 GPU 渲染逐步切到新链路，让每一步都有可渲染的对照物，尽早暴露 ABI/解码错误。最终 Phase H 的 `spatial_entities_demo` 是这条骨架线的收官与扩写，而非另起炉灶。

```text
Phase C 完成时：demo 骨架先把 CPU 数据生产从 MeshCache::bake 切到
  journal → rect_cache → region_surface（矩形 dump 断言验证，尚无 GPU 管线）
Phase D 完成时：接 rect_pull.wgsl Vertex Pulling →【最小矩形 demo】（单实体、
  仅矩形、无模板/剔除/调度），与旧 bootstarp_demo 同场景对照画面正确性
Phase E 完成时：补模板三角形 → 视觉 parity（斜坡/半格/斜面可显示）
Phase F 完成时：补 compute 剔除 + indirect → 目标渲染形态
Phase H：骨架扩写为 spatial_entities_demo（多实体 + 调度器），删除旧代码
```

约束：

- 骨架 demo 复用 `bootstarp_render` 宿主（窗口/帧循环/输入），v1 的 `BucketGpu`/`BlockGpu` 每瓦片 buffer 管理不进骨架，直接以 Phase C 的 `GpuEntityBuffers` 为准。
- 骨架 demo 只消费新 `cpu`/`gpu` 公共 API，不回退调用 v1 的 `bake`/`cache`/`encode`/`mesh_types`。
- 每个骨架阶段都必须能通过对应阶段的退出条件测试；可视化对照为附加冒烟，不替代 headless 断言（§16.3）。

### Phase A：自适应 MergeProfile 与 CPU 直接矩形

**目的**：泛型化 RegionProfile，实现编辑驱动直接矩形生成与增量缓存。

**修改落点**：

- `crates/voxel/src/consts.rs`
- `crates/voxel/src/surface_ir/codec.rs`
- `crates/voxel_render/src/cpu/rect_builder.rs`【新增】
- `crates/voxel_render/src/cpu/rect_cache.rs`【新增】
- `crates/voxel_render/src/cpu/mod.rs`

**具体工作**：

1. `RegionProfile` 泛型化，新增 `Profile1`/`Profile2`/`Profile4`/`Profile8`。
2. `SurfaceRecord` 坐标域按 profile 参数化，保留 64 位 ABI（≤256）。
3. `rect_builder`：编辑 AABB → 四态遮挡 → 直接矩形生成（以 `bake.rs::scan_layer` 二维贪婪合并为参考：键矩阵 + 行扩展 + 列扩展 + 已用标记，跨区块在 `MergeProfile` 区域整域合并）。**读取层用 `PlaneReader` 替代 `TileReader`**：平面预取区块槽数组（`SmallVec<[Option<&Slot>; 81]>` 栈上存储，一次性 `block_slot`，数组索引零哈希），行内 halo 预取（邻居查询零成本），`Slot::plane_summary`/`nonempty_rows` 跳过空段。**合并优化**：键矩阵 `u16` 压缩（内存减半）、行 RLE 预压缩（段为单位合并，均匀大平面 O(w×h) → O(h)）、covered 矩形列表（替代位图，稀疏增量无分配）、平面级 rayon 并行。
4. `rect_cache`：按 `(MergeRegionKey, family, layer)` 缓存矩形，增量重建。
5. 删除 `cpu/strips.rs`、`cpu/cache.rs` 条带相关代码（保留 `source_arena.rs`、`journal.rs`）。

**测试**：随机编辑后增量矩形 == 全量 oracle；不同 profile 下坐标正确；跨区块合并无缝。

**退出条件**：

- 增量矩形与 `build_region_surface` 全量结果逐字节一致（各 profile）。
- `CpuRectCache` 内存占用显著低于旧 `CpuStripeCache` + `PlaneGrid` 组合。
- `cargo test -p voxel_render --lib cpu::rect` 全绿。

### Phase B：模板 CPU 预展开

**目的**：把 `TemplateInstance` 展开为 CPU 三角形网格。

**修改落点**：

- `crates/voxel_render/src/cpu/template_mesh.rs`【新增】
- `crates/voxel/src/shape/template.rs`

**具体工作**：

1. `shape/template.rs` 补充三角形法线/UV/簇位标注。
2. `template_mesh`：`TemplateInstance` → `CpuTemplateMesh`（顶点/索引）。
3. 按 `visible_face_mask` 过滤三角形。

**测试**：模板三角形与神谕几何一致；法线外向；无退化。

**退出条件**：`cargo test -p voxel_render --lib cpu::template_mesh` 全绿。

### Phase C：GPU ABI 与实体缓冲

**目的**：固定 CPU/WGSL POD ABI，实现每实体 GPU buffer 管理。

**修改落点**：

- `crates/voxel_render/src/gpu/abi.rs`【新增】
- `crates/voxel_render/src/gpu/entity_buffers.rs`【新增】
- `crates/voxel_render/src/gpu/merge_profile.rs`【新增】

**具体工作**：

1. POD 定义（`RecordWords` 复用 voxel、`GpuTemplateVertex`、`EntityTransformUniform`、`DrawIndirectArgs`）。
2. 每实体矩形/模板/key 表 buffer 创建/更新/回收。
3. 按实体 AABB 选择 profile，计算区域划分。

**测试**：POD 大小/对齐断言；buffer 上传/读回正确。

**骨架前置（§15.0）**：本阶段完成后，demo 骨架把 CPU 数据生产从 `MeshCache::bake` 切到 `journal → rect_cache → region_surface`；尚无 GPU 绘制管线，先把矩形/模板 dump 出做断言验证（数量、键表、坐标域正确）。骨架不复用 v1 的 `BucketGpu`/`BlockGpu`，buffer 管理直接以 `GpuEntityBuffers` 为准。

**退出条件**：`cargo test -p voxel_render --lib gpu::abi` 全绿；骨架数据链路断言通过。

### Phase D：矩形 Vertex Pulling + GBuffer ✅（2026-08-09 完成）

**目的**：矩形渲染管线输出到 GBuffer；落地【最小矩形 demo】作为 GPU 管线首个可视化对照。

**修改落点**：

- `crates/voxel_render/src/shaders/rect_pull.wgsl`【新增】
- `crates/voxel_render/src/gpu/draw_rect.rs`【新增】
- `crates/voxel_render/src/gpu/gbuffer.rs`【新增】
- `crates/voxel_render/examples/rect_demo.rs`【新增，骨架前置最小 demo】

**具体工作**：

1. 族参数常量表 + 矩形解码 → GBuffer 输出。
2. 矩形渲染管线，每实体/每区域 draw。
3. GBuffer 创建/绑定/清除。
4. 【骨架前置】`rect_demo.rs`：单空间实体、仅矩形（完整方块墙面等）、无模板/无剔除/无调度器；数据走 `journal → rect_cache → region_surface → GpuEntityBuffers → rect_pull`，与旧 `bootstarp_demo` 同场景对照画面正确性。它是 Phase H `spatial_entities_demo` 的前身骨架，后续阶段在其上增量补模板/剔除/调度，不重复建设。

**测试**：headless 读回 GBuffer，矩形四角/法线/材质正确；`rect_demo` 与 `bootstarp_demo` 同场景矩形区域像素一致（冒烟）。

**退出条件**：`cargo test -p voxel_render --lib gpu::draw_rect` 全绿；naga 校验通过；`rect_demo` 可运行且矩形渲染正确。

### Phase E：模板三角形渲染 + GBuffer

**目的**：模板三角形渲染管线输出到 GBuffer。

**修改落点**：

- `crates/voxel_render/src/shaders/template_mesh.wgsl`【新增】
- `crates/voxel_render/src/gpu/draw_template.rs`【新增】

**具体工作**：

1. 预展开三角形 → GBuffer。
2. 模板 VBO/IBO 管线。

**测试**：模板三角形与 CPU 展开一致；GBuffer 输出正确。

**退出条件**：`cargo test -p voxel_render --lib gpu::draw_template` 全绿。

### Phase F：Compute 剔除 + Indirect

**目的**：实现实体级 + 矩形级剔除，生成 indirect draw。

**修改落点**：

- `crates/voxel_render/src/gpu/cull.rs`【新增】
- `crates/voxel_render/src/shaders/cull.wgsl`【新增】
- `crates/voxel_render/src/gpu/draw_rect.rs`

**具体工作**：

1. 矩形 AABB 计算、视锥/背面/渲染类剔除。
2. visible 列表 + indirect args 生成。
3. 使用 indirect draw。

**测试**：剔除结果与 CPU 参考一致；无额外 feature 下工作。

**退出条件**：`cargo test -p voxel_render --lib gpu::cull` 全绿。

### Phase G：区块级 LOD

**目的**：实现 LOD0 + LOD1 生成与选择。

**修改落点**：

- `crates/voxel_render/src/cpu/lod.rs`【新增】
- `crates/voxel_render/src/gpu/lod.rs`【新增】

**具体工作**：

1. 降采样体素、LOD 矩形生成。
2. 按距离/屏幕面积选择 LOD，hysteresis。

**测试**：LOD 切换无裂缝；远处 LOD1 矩形数显著减少。

**退出条件**：`cargo test -p voxel_render --lib lod` 全绿。

### Phase H：全局调度器与多空间实体集成

**目的**：实现 MeshScheduler、RenderScheduler、多实体 Demo，删除旧代码。

**修改落点**：

- `crates/voxel_render/src/scheduler/mesh.rs`【新增】
- `crates/voxel_render/src/scheduler/render.rs`【新增】
- `crates/voxel_render/src/scheduler/feedback.rs`【新增】
- `crates/voxel_render/src/scheduler/mod.rs`【新增】
- `crates/voxel_render/src/entity_renderer.rs`【新增】
- `examples/spatial_entities_demo.rs`【新增】
- `crates/voxel_render/src/lib.rs`

**具体工作**：

1. MeshScheduler（手写管理器：`mesh_intake`/`mesh_dispatch`/`mesh_finalize` 方法，游戏层手动调用）。
2. RenderScheduler（手写管理器：`entity_cull`/`lod_select`/`gpu_upload`/`draw_submit` 方法，游戏层手动调用）。
3. 双向反馈通道。
4. 实体注册/注销/编辑通知 API；预留装饰管线钩子。
5. 多实体 Demo（空岛/载具/门，支持编辑/移动）：在 Phase D 的 `rect_demo` 骨架上扩写为 `spatial_entities_demo`，接入 MeshScheduler/RenderScheduler 双向反馈与多实体管理，**不另起炉灶**。
6. 删除旧模块：`bake.rs`、`cache.rs`（旧 MeshCache）、`encode.rs`、`mesh_types.rs`、`cpu/strips.rs`、`cpu/cache.rs` 条带路径；同时删除 v1 示例 `bootstarp_demo.rs` 与纯 CPU 的 `model_demo.rs`（其神谕自检角色由 `cpu` 链路测试承接）。
7. 更新 `lib.rs` re-export 与文档。

**测试**：多实体渲染正确；异步网格化不阻塞帧；反馈影响优先级；编辑/移动/LOD 切换正常；性能达标。

**退出条件**：

- 新 demo 渲染与预期一致（无缺失面/裂缝）。
- 旧 API 不再存在。
- `cargo test -p voxel -p voxel_render --all-targets`、`cargo clippy -- -D warnings` 全绿。

### Phase I：延迟渲染光照与优化（后续）

**目的**：完成延迟光照、透明、跨区域合并等优化。

**修改落点**：

- `crates/voxel_render/src/gpu/lighting.rs`【新增】
- `crates/voxel_render/src/gpu/transparent.rs`【新增】
- `crates/voxel_render/src/gpu/merge_group.rs`【新增】

**具体工作**：

1. 延迟光照 pass、阴影、后处理。
2. 透明材质前向/OIT。
3. 跨区域静态合并、GPU 驱动 LOD、遮挡剔除。

**退出条件**：光照正确；透明无排序错误；合并组接缝消除。

## 16. 测试与验收矩阵

### 16.1 逻辑 IR

| 测试 | 覆盖 |
|---|---|
| `surface_record_roundtrip_all_boundaries` | 所有族、层、行、起点、宽高边界（各 profile） |
| `surface_record_rejects_zero_extent` | 宽高为零拒绝 |
| `merge_profile_from_aabb` | 自适应 profile 选择 |
| `key_table_is_canonical` | key 表不依赖 HashMap 顺序 |
| `template_mesh_matches_oracle` | 模板 CPU 展开几何一致 |

### 16.2 CPU 生成

| 测试 | 对应不变量 |
|---|---|
| `single_edit_marks_orthogonal_halo` | dirty AABB 和邻居影响 |
| `incremental_rects_equal_full_rects` | 增量等于全量 |
| `wall_across_blocks_is_one_rect` | 跨区块合并 |
| `merge_region_boundary_is_hard` | 区域边界硬分割 |
| `same_snapshot_has_byte_identical_rects` | CPU 确定性 |

### 16.3 GPU compute

| 测试 | 对应不变量 |
|---|---|
| `all_wgsl_modules_validate_with_naga` | WGSL ABI |
| `gpu_rect_pull_matches_cpu_decode` | Vertex Pulling |
| `gpu_cull_matches_cpu_reference` | 剔除正确性 |
| `gpu_order_is_stable_across_repeated_runs` | 确定性 |
| `gpu_does_not_modify_active_buffer` | 代际隔离 |

### 16.4 调度与绘制

| 测试 | 对应不变量 |
|---|---|
| `mesh_scheduler_async_does_not_block_frame` | 异步网格化 |
| `render_scheduler_visibility_feedback_guides_priority` | 双向反馈 |
| `old_generation_remains_drawable_while_rebuilding` | 旧代可见 |
| `placeholder_lod_for_streaming_entity` | 流式加载 |
| `small_entity_instancing_shares_rect_data` | 小实体优化 |
| `entity_transform_updates_render_position` | 动态空岛/载具 |
| `device_epoch_rebuilds_from_cpu_source` | 设备恢复 |

### 16.5 必跑命令

阶段性 CPU 验证：

```powershell
cargo test -p voxel --all-targets
cargo test -p voxel_render --all-targets
cargo clippy -p voxel --all-targets -- -D warnings
cargo clippy -p voxel_render --all-targets -- -D warnings
```

GPU shader 和 headless 验证：

```powershell
cargo test -p voxel_render --lib gpu -- --nocapture
cargo test -p voxel_render --lib shader -- --nocapture
```

窗口 smoke test：

```powershell
cargo run -p voxel_render --example spatial_entities_demo
```

## 17. 旧代码迁移表

| 旧项 | 处理方式 |
|---|---|
| `TILE_SIZE` / `TILE_SHIFT` | Phase A 后删除，改用 `MergeProfile` |
| `bake_tile` / `rebake_region` | 替换为 `rect_builder` 直接矩形生成 |
| `FaceRect` | 替换为共享 `SurfaceRecord` |
| `TileMesh` | 替换为 `CpuRectCache`、`CpuTemplateMesh`、`GpuEntityBuffers` |
| `[Vec<FaceRect>; 6]` | 替换为 14 族矩形/模板描述 |
| `VertexWord` / `FaceWord` | 删除旧顶点展开 ABI |
| `rebuild_buckets` | 删除，改为 Vertex Pulling |
| `MeshCache`（旧） | 替换为 `CpuRectCache` + `MeshScheduler` |
| `CpuStripeCache` / 条带路径 | Phase A 后删除，改为直接矩形 |
| example 中的 `BucketGpu` / `BlockGpu` | 移入正式 renderer 或删除 |
| 每 tile `draw_indexed` | 替换为实体级 indirect draw |
| GPU 最终矩形按来源 tile 删除 | 禁止；只按实体 generation 整体替换 |

## 18. 故障处理和不可妥协的不变量

### 18.1 容量不足

- 设置 `overflow` 和诊断计数。
- build generation 标记失败。
- 保留旧 active 或占位 LOD。
- 在后续预算窗口扩容并重试。
- 正常帧不等待 GPU 回读。

### 18.2 版本过期

- 比较 `source_id`、目标 revision、依赖 revision 和 build epoch。
- 任何一项不匹配都丢弃结果。
- 不允许“因为结果大部分没变”而部分提交旧结果。

### 18.3 设备丢失

- 增加 `device_epoch`。
- 丢弃所有 GPU handle、bind group、pipeline 和 generation。
- 以 CPU 矩形/模板缓存为唯一恢复源。
- 重新上传完整实体数据，再按正常流程重建。

### 18.4 不变量清单

1. 同一不可变快照生成相同 CPU 矩形序列。
2. 矩形记录和模板实例覆盖发射面全集，且互不重叠。
3. 区块边界不阻止最终区域内合并。
4. 合并区域边界是最终合并硬边界。
5. GPU 每次从完整当前实体数据重建，不修补旧矩形。
6. GPU 最终顺序不依赖原子竞争、线程调度或物理地址。
7. Compute/上传不能覆盖正在绘制的 active generation。
8. 过期、取消、溢出结果不能改变 active。
9. 重建期间始终有旧代或占位 LOD 可绘制。
10. 网络、碰撞和内容指纹不读取 GPU 矩形。

## 19. 完成定义

只有以下条件全部满足，才认为本次重构完成：

- CPU 矩形、模板和 CPU 区域面片 IR 已在 `voxel`/`voxel_render` 中稳定公开，并有独立测试。
- `voxel_render` 已从 tile mesh API 切换到实体级矩形/模板渲染 API。
- GPU 已完成 Vertex Pulling、模板三角形、compute 剔除、indirect draw、GBuffer 输出。
- MeshScheduler/RenderScheduler 以手写管理器运行（hecs 仅作存储，无 Resource 依赖），双向反馈、异步网格化可用。
- active/building generation、过期拒绝、溢出回退和设备恢复可用。
- 区块级 LOD0 + LOD1 可用，切换无裂缝。
- 多空间实体（动态空岛/载具/门）渲染正确，Transform 变化实时反映。
- `spatial_entities_demo` 不再自己管理每 tile 顶点/索引缓冲。
- 旧 `TileMesh`、`FaceRect`、`TILE_SIZE`、条带路径和 direct draw 路径已删除或仅存在于明确标记的测试 oracle 中。
- `DESIGN.md`、crate 文档和示例描述与实际所有权一致。

后续每次实现提交都应在提交说明中标注：

```text
Phase: <阶段号>
Invariants: <受影响的不变量编号>
Tests: <本阶段新增/运行的测试>
Fallback: <失败时保持的旧代或占位 LOD 路径>
```

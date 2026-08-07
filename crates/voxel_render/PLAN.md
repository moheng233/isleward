# voxel_render 重构实施计划

> 状态：架构实施计划
>
> 目标：把当前“CPU 在 render tile 内直接二维贪婪、GPU 按 tile 直接绘制”的实现，重构为“不可变体素快照 → CPU 区块条带 IR → GPU 区域平面重建 → GPU 矩形 IR → 压紧、剔除、间接绘制”。
>
> 本文是后续实现的工作契约。每个阶段都规定了文件落点、数据结构、控制流、测试和进入下一阶段的门槛。示意代码用于固定接口和所有权，不保证可以直接复制编译；真正实现时必须以本计划中的不变量和测试为准。

## 1. 目标与已冻结决策

### 1.1 目标管线

```text
不可变 ModelVersion 快照 + RenderDirtyJournal
        |
        v
CPU 区块任务：遮挡判定 -> 面分类 -> 行内极大段
        |
        v
规范化 Stripe IR + TemplateInstance IR
        |
        | 只上传脏段；平面任务引用完整当前来源
        v
GPU 条带源堆 + 区域平面任务
        |
        v
G0 展开面键网格
G1 复杂度统计
G2 矩形计数
G3 稳定前缀和
G4 确定地址发射
G5 族段压紧
G6 族段和间接参数
        |
        v
Compute 剔除 -> indirect 参数 -> Vertex Pulling -> 光栅化
```

### 1.2 决策

以下决策在本轮已经确定，后续实现不得重新引入相反的所有权模型：

1. **区域尺寸由编译常量决定**。首个 profile 使用 `8 x 8 x 8` 个 `32^3` 区块，即 `256^3` 体素。运行时不动态改变区域尺寸；后续通过遥测决定是否编译新的 profile。
2. **完整几何语义是最终目标**。目标包含 6 个轴向族、8 个 45 度斜面族、斜面/角形模板以及互补半格升整格规则。可以先实现轴向面和 `RunMerge`，但不得把当前“斜面近似为整格轴面”当成最终契约。
3. **共享逻辑 IR 放在 `voxel`**。条带 IR、模板实例 IR 和 CPU 区域面片 IR 不依赖 wgpu，可以被渲染和碰撞适配共同消费。
4. **GPU 矩形 IR 只属于 `voxel_render`**。它是区域级可丢弃派生缓存，不进入网络、碰撞、存档或内容指纹。
5. **`voxel_render` 直接依赖 wgpu**。它是客户端体素渲染库；服务器/headless 通过不依赖 `voxel_render`，而直接依赖 `voxel` 的方式保持无 GPU 栈。
6. **一次性切换公共 API**。不长期保留 `TileMesh`、`FaceRect`、`TILE_SIZE` 和每瓦片 VBO 的兼容层。迁移期间可以保留 CPU oracle 和临时条带路径，但它们必须属于新架构。
7. **单队列、跨帧流水**。wgpu 的 Compute 和 Graphics 按同一队列提交；架构不假设存在可移植的独立异步计算队列。
8. **确定性优先**。最终 IR 顺序由任务排序、固定锚点和前缀和决定，不能由竞争式原子追加、线程调度或物理分配地址决定。
9. **旧代优先可见**。已有区域重建时继续绘制旧 active generation；首次流入区域先绘制完整临时条带代，再切换到矩形代。

### 1.3 不属于本计划的内容

- 网络协议、体素差分格式和空间实体兴趣管理。
- 碰撞求解器本身。本文只规定碰撞可以读取 `voxel` 中的 CPU 表面 IR。
- 完整 OIT、复杂透明排序算法和级联阴影算法。它们可以复用矩形 IR，但不应阻塞条带和矩形管线。
- 整个 `bootstarp_render` ECS 六阶段框架的重写。只在现有 device/queue/frame 生命周期无法满足统一提交时做最小适配。

## 2. 当前实现与重构边界

当前控制路径位于：

- [`src/bake.rs`](src/bake.rs)：`bake_tile`、`scan_layer` 在 CPU 的 `128^3` tile 窗口内完成二维贪婪。
- [`src/cache.rs`](src/cache.rs)：`MeshCache` 按 tile 保存 `TileMesh`，并用 tile 作为增量和删除单位。
- [`src/mesh_types.rs`](src/mesh_types.rs)：`FaceRect` 是旧 CPU 增量索引，不是稳定的 GPU ABI。
- [`examples/bootstarp_demo.rs`](examples/bootstarp_demo.rs)：每个 tile 建立顶点/索引 buffer，然后调用 `draw_indexed`。
- [`src/shaders/voxel.wgsl`](src/shaders/voxel.wgsl)：从顶点属性读取 CPU 已经展开的顶点字，不是 storage-buffer vertex pulling。

重构后的所有权变化如下：

| 数据 | 新权威方 | 生命周期 | 允许的消费者 |
|---|---|---|---|
| 体素快照 | `voxel::ModelVersion` | 版本快照 | 网络、碰撞、CPU 渲染任务 |
| CPU 条带记录 | `voxel::surface_ir` + `voxel_render::cpu` | 区块/扫描线缓存 | GPU 上传、CPU oracle、碰撞适配 |
| 模板实例 | `voxel::surface_ir` + CPU 缓存 | 区块/区域构建周期 | GPU 模板绘制、CPU 几何回退 |
| CPU 区域面片 | `voxel::surface_ir` | 任务或 oracle 生命周期 | 碰撞适配、GPU 对照、无 GPU 回退 |
| GPU 矩形记录 | `voxel_render::gpu` | build/active generation | 剔除、阴影、Vertex Pulling |
| 间接参数 | `voxel_render::gpu` | 当前帧或 active generation | Graphics indirect draw |

核心规则：**最终矩形不保存来源区块所有权**。CPU 条带可以保存来源区块和版本依赖；GPU 展开到完整区域平面后，区块边界必须消失。

## 3. 目标模块布局

### 3.1 `voxel` 共享逻辑层

```text
crates/voxel/src/
├── consts.rs
├── model/
│   ├── mod.rs              # ModelVersion、Revision、变更日志
│   └── edit.rs             # AABB、删除标记和区块版本发布
├── shape/
│   ├── mod.rs              # Shape、精确表面模板
│   └── adjacency.rs        # 完整覆盖与部分覆盖关系
└── surface_ir/
    ├── mod.rs              # 公共 IR、区域 profile、导出接口
    ├── codec.rs            # 64 位记录编解码和范围检查
    ├── family.rs           # 14 个表面族和坐标映射
    ├── template.rs         # 斜面/角形模板和互补半格
    └── merge.rs             # CPU 区域面片 oracle
```

`surface_ir` 只能依赖 `voxel` 自身已有的数学和存储类型，不依赖 wgpu、rayon、serde 或网络库。若将来碰撞需要三角面，应该复用这里的 CPU 几何描述，而不是读取 GPU buffer。

### 3.2 `voxel_render` 客户端层

```text
crates/voxel_render/src/
├── lib.rs
├── cpu/
│   ├── mod.rs
│   ├── journal.rs          # RenderDirtyJournal 和任务去重
│   ├── strips.rs           # 不可变快照 -> 区块条带/模板
│   ├── cache.rs            # CpuStripeCache
│   ├── source_arena.rs     # 不可变源段和延迟回收
│   └── oracle.rs           # CPU 区域展开/对照封装
├── gpu/
│   ├── mod.rs
│   ├── abi.rs              # CPU/WGSL 共享 POD 布局
│   ├── source_heap.rs      # 条带源堆、key 表、模板表
│   ├── workspace.rs        # 面键网格、覆盖位图和计数 scratch
│   ├── mesher.rs           # G0-G6 compute 编排
│   ├── generation.rs       # build/active/retired 代
│   ├── cull.rs             # 区域/族/实体剔除
│   ├── draw.rs             # Vertex Pulling、indirect draw
│   └── scheduler.rs        # 预算、优先级、取消和提交组
└── shaders/
    ├── expand.wgsl
    ├── stats.wgsl
    ├── merge_count.wgsl
    ├── merge_emit.wgsl
    ├── compact.wgsl
    ├── cull.wgsl
    ├── voxel_pull.wgsl
    └── voxel.wgsl           # 迁移期间保留片元逻辑，逐步拆分
```

旧的 `bake.rs`、`mesh_types.rs`、`encode.rs` 和 tile 版 `cache.rs` 在迁移完成后删除。迁移阶段可以先把 CPU oracle 从旧实现复制成新模块，再删去旧类型，避免把旧类型继续扩展为 14 族 ABI。

### 3.3 Cargo 依赖边界

最终 `crates/voxel_render/Cargo.toml` 的方向如下：

```toml
[dependencies]
voxel = { path = "../voxel" }
rayon.workspace = true
wgpu.workspace = true
bytemuck = { version = "1", features = ["derive"] }

[dev-dependencies]
naga = { version = "30", features = ["wgsl-in"] }
```

`bootstarp_render` 只提供通用的 `Device`、`Queue`、surface 和帧生命周期，不反向依赖体素语义。窗口示例依赖 `bootstarp_render`，正式的 GPU 资源和 pass 编排必须位于 `voxel_render::gpu`，不能继续堆在 example 的 `MainState` 中。

## 4. 空间与坐标契约

### 4.1 编译期区域 profile

存储区块固定为 `32^3`。渲染区域通过编译期 profile 选择，首个 profile 为 8 个区块/轴：

```rust
pub const BLOCK_SIZE: usize = 32;

pub trait RegionProfile {
    const BLOCKS_AXIS: usize;
    const VOXELS_AXIS: usize;
    const BLOCK_SHIFT: u32;
    const REGION_SHIFT: u32;
}

pub enum Profile8 {}

impl RegionProfile for Profile8 {
    const BLOCKS_AXIS: usize = 8;
    const VOXELS_AXIS: usize = BLOCK_SIZE * Self::BLOCKS_AXIS;
    const BLOCK_SHIFT: u32 = 5;
    const REGION_SHIFT: u32 = 3;
}

pub type DefaultRegionProfile = Profile8;

const _: () = assert!(<Profile8 as RegionProfile>::VOXELS_AXIS <= 256);
const _: () = assert!(<Profile8 as RegionProfile>::BLOCKS_AXIS.is_power_of_two());
```

实现注意：

- 不能把 `>> 3`、`* 32`、`255` 散落到渲染代码中。
- 如果遥测后选择 4 或 2 个区块/轴，应编译出新的 profile，并重新运行全部 IR/GPU 验收。
- 如果渲染 profile 不再等于 `voxel` 存储层的 8^3 区域，新增 `RenderRegionKey` 适配层；不要偷偷改变 `voxel::RegionKey` 的语义。
- 记录编码最多支持 256 格/轴。若未来 profile 超过 256，必须先设计新 ABI，不能静默溢出。

### 4.2 表面族

14 个族表示平面方向，不表示形状数量：

```rust
#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum SurfaceFamily {
    NegX,
    PosX,
    NegY,
    PosY,
    NegZ,
    PosZ,
    SlopeUpXPos,
    SlopeUpXNeg,
    SlopeUpYPos,
    SlopeUpYNeg,
    SlopeDownXPos,
    SlopeDownXNeg,
    SlopeDownYPos,
    SlopeDownYNeg,
}

pub const SURFACE_FAMILY_COUNT: usize = 14;
```

约定：

- 前 6 个族是轴向完整格面。
- 后 8 个族是四个水平朝向乘以 `Up/Down` 的 45 度斜面。
- 外凸角和内凹角不是额外的平面族。它们由两个或多个斜面模板面组合，并通过 `TemplateInstance` 保存形状特有的面掩码。
- 族编号是规范顺序的一部分，不能依赖 Rust 枚举当前排列以外的隐式排序。GPU 和 CPU 都使用显式族参数表。

每个族必须提供固定坐标映射：

```rust
pub struct PlaneMapping {
    pub normal_axis: u8,
    pub u_axis: u8,
    pub v_axis: u8,
    pub layer_bias: i16,
    pub layer_min: i16,
    pub layer_max: i16,
}

pub trait SurfaceFamilyInfo {
    fn mapping(self) -> PlaneMapping;
    fn project(self, voxel: [i32; 3]) -> Option<PlaneCell>;
    fn valid_layer(self, layer: i16) -> bool;
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PlaneCell {
    pub layer: i16,
    pub row: u16,
    pub column: u16,
}
```

斜面层使用族相关的有符号编码。任何将斜面方程常数直接转换为 `u16` 的代码都应在 code review 中拒绝。

## 5. 共享 IR 契约

### 5.1 合并键

面是否可以合并，不只由材质决定。键必须包含所有影响几何、法线、纹理连续性或渲染队列的字段：

```rust
#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum RenderClass {
    Opaque,
    Masked,
    Blend,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct MergeKey {
    pub material: u8,
    pub render_class: RenderClass,
    pub family_variant: u8,
    pub uv_mode: u8,
    pub uv_flags: u16,
    pub geometry_flags: u16,
    pub sample_flags: u16,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct MergeKeyId(pub u16);
```

每个批次先建立 `Vec<MergeKey>`，按 `MergeKey` 的规范字典序排序、去重，再分配 `MergeKeyId`。不要用 `HashMap` 的迭代顺序直接分配 ID。

```rust
pub struct KeyTable {
    pub keys: Vec<MergeKey>,
}

impl KeyTable {
    pub fn canonicalize(input: impl IntoIterator<Item = MergeKey>) -> Self {
        let mut keys: Vec<_> = input.into_iter().collect();
        keys.sort_unstable();
        keys.dedup();
        Self { keys }
    }

    pub fn id(&self, key: MergeKey) -> Option<MergeKeyId> {
        self.keys.binary_search(&key).ok()
            .map(|i| MergeKeyId(i as u16))
    }
}
```

`MergeKeyId` 只在一个规范构建批次内有意义。它不是网络 ID，也不是材质永久 ID。GPU 上传时同时上传规范排序后的 key 表。

### 5.2 64 位表面记录

条带和矩形逻辑上都使用 64 位记录，GPU 只读取两个 32 位字。建议使用同一套字段布局：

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

总计 64 位。逻辑 Rust 类型和编码入口如下：

```rust
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SurfaceRecord {
    pub family: SurfaceFamily,
    pub layer: i16,
    pub row: u16,
    pub start: u16,
    pub width: u16,
    pub height: u16,
    pub key: MergeKeyId,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RecordWords {
    pub lo: u32,
    pub hi: u32,
}

impl SurfaceRecord {
    pub fn encode(self) -> Result<RecordWords, RecordError> {
        if self.width == 0 || self.height == 0 {
            return Err(RecordError::ZeroExtent);
        }
        if self.width > 256 || self.height > 256 {
            return Err(RecordError::ExtentOverflow);
        }
        if self.row > 255 || self.start > 255 {
            return Err(RecordError::CoordinateOverflow);
        }
        let layer_code = encode_layer(self.family, self.layer)?;
        let bits = pack_fields(
            self.family as u64,
            layer_code as u64,
            self.row as u64,
            self.start as u64,
            (self.width - 1) as u64,
            (self.height - 1) as u64,
            self.key.0 as u64,
        );
        Ok(RecordWords {
            lo: bits as u32,
            hi: (bits >> 32) as u32,
        })
    }

    pub fn decode(words: RecordWords) -> Result<Self, RecordError> {
        let bits = (words.lo as u64) | ((words.hi as u64) << 32);
        let record = unpack_fields(bits)?;
        validate_record(record)
    }
}
```

编码实现必须额外验证半开区间：`start + width <= REGION_VOXELS`、`row + height <= REGION_VOXELS`。记录字段的物理布局属于 ABI，必须通过 round-trip 测试和编译期尺寸断言锁定。

### 5.3 条带来源元数据

64 位记录本身不塞入区块坐标和版本。来源信息放在条带行/源段描述中，避免破坏记录位宽：

```rust
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct StripeSource {
    pub owner_block: I3,
    pub block_revision: u64,
    pub dependency_revision: u64,
    pub region: RegionKey,
    pub source_epoch: u64,
}

pub struct StripeLine {
    pub source: StripeSource,
    pub family: SurfaceFamily,
    pub layer: i16,
    pub row: u16,
    pub records: Vec<RecordWords>,
}

pub struct StripeBatch {
    pub source: StripeSource,
    pub lines: Vec<StripeLine>,
    pub templates: Vec<TemplateInstance>,
    pub key_table: KeyTable,
}
```

排序规则固定为：

```text
region -> owner_block -> family -> layer -> row -> start -> key
```

如果需要记录原始体素用于调试，应放在 debug-only provenance buffer；不得把来源区块写入最终 GPU 矩形。

### 5.4 模板实例

半格三角面、角形面和无法表达为完整连续格面的几何进入模板池：

```rust
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TemplateInstance {
    pub template_id: u16,
    pub shape: u8,
    pub visible_face_mask: u16,
    pub position: [u16; 3],
    pub key: MergeKeyId,
    pub flags: u16,
}
```

模板实例必须满足：

- 位置是区域局部体素坐标，范围为 `0..REGION_VOXELS`。
- 完整格面与半格模板面互不重复。
- `visible_face_mask` 由形状模板和邻接覆盖关系共同决定，不能只复制 `ShapeInfo::faces`。
- 模板排序使用 `template_id -> position.z -> position.y -> position.x -> key`，不能使用 `HashMap` 顺序。

### 5.5 CPU 区域面片 IR

CPU 区域面片 IR 是共享逻辑输出，既可以供碰撞适配，也可以作为 GPU 神谕。它不是 GPU 矩形缓存：

```rust
pub enum CpuFaceGeometry {
    FullRect(SurfaceRecord),
    Template(TemplateInstance),
}

pub struct CpuRegionFace {
    pub region: RegionKey,
    pub family: SurfaceFamily,
    pub geometry: CpuFaceGeometry,
    pub key: MergeKeyId,
}

pub struct CpuRegionSurface {
    pub region: RegionKey,
    pub target_revision: u64,
    pub key_table: KeyTable,
    pub faces: Vec<CpuRegionFace>,
    pub templates: Vec<TemplateInstance>,
}
```

`CpuRegionSurface` 的规范顺序与 GPU `CanonicalGreedy` 对照顺序相同；它的记录不得包含 GPU 地址、页号、submission 序号或分配时间。

## 6. 版本、脏日志与过期规则

### 6.1 voxel 版本变更记录

当前 `ModelVersion` 只有脏区块集合，`ModelEdit::WorkLedger` 中的 `touched_aabb` 在发布后不可见。阶段 0/1 要把必要信息发布为不可变日志：

```rust
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct BlockChange {
    pub block: I3,
    pub local_aabb: Aabb,
    pub block_revision: u64,
    pub cleared: bool,
    pub whole_block: bool,
}

#[derive(Clone, Debug)]
pub struct ChangeJournal {
    pub source_revision: u64,
    pub changes: Vec<BlockChange>,
}

pub struct ModelVersion {
    pub(crate) storage: Storage,
    pub(crate) header: ModelHeader,
    pub(crate) journal: ChangeJournal,
}
```

**字段语义**（三者并存是有意为之，不是过渡设计）：

- `block: I3` 是**分层键**，不是性能妥协。它对齐 `voxel::Slot`/`RegionKey` 的存储组织，用于：① 条带缓存的 `LineKey.block` 索引基（§7.3）；② 六面邻居光晕来源定位（§7.2 第 3 步）；③ 历史淘汰或无法精确归档时的回退单位（整个区块全族平面标脏）。
- `local_aabb: Aabb` 是**精确投影输入**。单点编辑产生 `1×1×1`，沿长条编辑产生连续盒；renderer 把它向 14 个族做保守扩张+投影，得到精确的脏 `PlaneCell` 集合，避免整区块全平面重扫。
- `whole_block: bool` 是**逃逸阀**。`work_storage` 迁移、slab 扩档、整块清空、`Uniform` 升降态等无法用单 AABB 精确描述的修改置 `true`，renderer 把该区块可能贡献的全部族平面标脏，不再使用 `local_aabb`。

**分层纪律（核心铁律）**：`voxel::ModelVersion` 只存「体素粒度变更」，`voxel_render::cpu::journal` 派生「面粒度变更」。

| 拒绝的反模式 | 原因 | 正确做法 |
|---|---|---|
| 把变更记录改成**纯脏 AABB**（世界坐标连续盒，丢弃区块键） | 条带缓存按 `LineKey.block` 索引、邻居光晕按区块取、历史淘汰按区块回退，三者都需要区块粒度；AABB 无法表达"这个区块我全忘了改了哪里" | 区块键做主键 + AABB 做附属精确字段（即当前 `BlockChange`） |
| 把**脏面簇**（14 族 `PlaneKey`/`PlaneCell`）下沉到 `voxel::ModelVersion` | 让纯存储 crate 反向依赖渲染几何（族/层/邻接），迫使其在发布时跑遮挡判定；网络、碰撞、存档消费不了面粒度；违反 §6.1 既定的 renderer-neutral 契约 | 脏面簇作为 §6.2 `RenderChange.affected_planes` 的派生，留在 `voxel_render::cpu` |
| 在 voxel 侧预计算"哪些面真的可见了" | 半格互补、部分遮挡依赖邻接表 `ADJACENCY`，属于 §7.2 面分类职责 | voxel 只发布"符号变了哪些体素"，可见面判定全部在 renderer 条带任务内完成 |

`DirtySet`（区块坐标集合）可继续服务存储和网络的粗粒度场景，但渲染不得从脏区块坐标猜测精确平面影响——必须读 `ChangeJournal.local_aabb`，否则按整区块全族平面回退。历史淘汰（版本日志被环形缓冲逐出的条目）也必须回退到整区块可能贡献的全部族平面，不得假设更小影响范围。

### 6.2 RenderDirtyJournal

`voxel_render::cpu` 将 `ChangeJournal` 变成渲染任务：

```rust
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct BuildToken {
    pub source_id: u64,
    pub target_revision: u64,
    pub dependency_revision: u64,
    pub build_epoch: u64,
}

pub struct RenderChange {
    pub block: I3,
    pub local_aabb: Aabb,
    pub affected_planes: Vec<PlaneKey>,
    pub halo_dependencies: Vec<BlockDependency>,
    pub commit_group: CommitGroupId,
}

pub struct RenderDirtyJournal {
    pub token: BuildToken,
    pub changes: Vec<RenderChange>,
    pub affected_regions: Vec<RegionKey>,
    pub commit_groups: Vec<CommitGroup>,
}
```

推导规则：

1. 编辑 AABB 先按正交方向扩张一格。
2. 投影到 14 个族的层和扫描行。
3. 中心区块负责生成自身面；六个正交邻居只提供边界光晕遮挡数据。
4. 同一个区域、族、层的多个变化合并为一个 plane task。
5. 当只能取得脏区块时，标记该区块可能贡献的全部族平面，不推断更小范围。
6. 相邻区域依赖同一光晕快照时，归入同一个 `CommitGroup`。

### 6.3 过期检查

所有 CPU job、GPU task 和提交结果都带 `BuildToken`。提交前必须检查：

```rust
fn can_commit(current: &CurrentSource, result: &BuildResult) -> bool {
    current.source_id == result.token.source_id
        && current.revision == result.token.target_revision
        && current.dependency_revision == result.token.dependency_revision
        && current.build_epoch == result.token.build_epoch
}
```

不匹配、取消、容量溢出或设备 epoch 不一致时，结果作废。作废结果不能修改 active generation，也不能推进缓存版本。

## 7. CPU 条带生成

### 7.1 任务边界

建议的 CPU API：

```rust
pub struct StripeTask {
    pub snapshot: Arc<ModelVersion>,
    pub token: BuildToken,
    pub block: I3,
    pub local_aabb: Aabb,
    pub affected_planes: Vec<PlaneKey>,
}

pub fn build_stripes(task: StripeTask) -> Result<StripeBatch, CpuBuildError>;
```

任务只持有不可变快照。它不接受 `&mut VoxelModel`，也不允许通过全局单例读取编辑工作区。

### 7.2 面分类顺序

每个受影响体素按以下顺序处理：

1. 从 `Slot`/稀疏掩码判断空气；`Uniform` 可以走壳层快路径，`Chunk` 优先使用 `plane_summary`、`nonempty_rows` 和行掩码。
2. 从公开形状模板读取完整轴面、斜面和模板面候选。
3. 从中心区块读取邻接体素的形状；邻居跨块时只读取一格边界光晕。
4. 使用有方向的覆盖查询：正向面使用 `occlusion(a, b, axis)`，负向面使用 `occludes_neg(a, b, axis)`。禁止用对称查询替代。
5. 完整格面写入对应族的扫描线键；半格面写入模板候选；互补半格只有在覆盖、材质、采样和几何标志全部匹配时才能升整格。
6. 运行长度编码，仅把相同 `MergeKey` 的连续完整面压成一维极大段。

伪代码：

```rust
for voxel in task.local_aabb.iter() {
    let symbol = snapshot.symbol_at(voxel);
    if symbol.is_air() {
        continue;
    }

    let shape = shapes.info(symbol.shape());
    for surface in shape.surfaces() {
        let neighbor = snapshot.symbol_at(voxel + surface.normal_offset());
        let visibility = adjacency.visible(surface, shape, neighbor.shape());
        if !visibility.visible {
            continue;
        }

        if let Some(full_face) = visibility.full_face {
            lines[full_face.family()][full_face.layer()][full_face.row()]
                .push(full_face.column(), merge_key(symbol, full_face));
        } else {
            templates.push(template_instance(symbol, surface, visibility));
        }
    }
}

for line in lines.in_stable_order() {
    output.extend(line.maximal_runs());
}
```

### 7.3 CPU 缓存

`CpuStripeCache` 以区块和扫描线为索引，不以最终矩形为索引：

```rust
pub struct LineKey {
    pub block: I3,
    pub family: SurfaceFamily,
    pub layer: i16,
    pub row: u16,
}

pub struct CachedLine {
    pub source: StripeSource,
    pub records: Arc<[RecordWords]>,
}

pub struct CpuStripeCache {
    pub lines: BTreeMap<LineKey, CachedLine>,
    pub templates: BTreeMap<TemplateKey, TemplateInstance>,
    pub target_revision: u64,
}
```

更新规则：

- 脏扫描线写入新的 `Arc<[RecordWords]>`，旧线保持不变。
- 模板实例按受影响体素重建；不通过 GPU 矩形反查删除。
- 同一版本内多次编辑先合并到最新目标 revision；尚未提交的中间 CPU 结果可以取消。
- 结算时按确定顺序生成区域平面的完整来源描述。

### 7.4 不可变源段

GPU 上传使用不可变源段，避免在 GPU 仍引用旧段时覆盖其内容：

```rust
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct SegmentId(pub u32);

pub struct ImmutableSegment<T> {
    pub id: SegmentId,
    pub data: Arc<[T]>,
    pub logical_order: u64,
    pub created_revision: u64,
    pub retire_after: Option<SubmissionId>,
}

pub struct StripeSourceArena {
    pub segments: BTreeMap<SegmentId, ImmutableSegment<RecordWords>>,
    pub next_id: u32,
}
```

整理只改变物理段地址，不改变逻辑顺序、记录内容和版本。小段数或碎片率超过阈值时，可以为同一区块/区域创建新连续页；旧页等待 GPU submission 完成后再回收。

## 8. CPU 区域平面 oracle

### 8.1 平面工作区

每个 plane task 逻辑上拥有一个 `REGION_VOXELS x REGION_VOXELS` 面键网格：

```rust
pub struct PlaneGrid {
    pub family: SurfaceFamily,
    pub layer: i16,
    pub keys: Vec<MergeKeyId>,
    pub occupied: BitVec,
    pub conflict_count: u32,
}
```

首个 profile 下：

- `256 x 256` 个 `u32` 面键约为 `256 KiB`。
- 覆盖位图约为 `8 KiB`。
- 工作区按固定波次复用，不为所有潜在区域/族/层永久分配。

展开条带时必须先清空网格：

```rust
for cell in grid.keys.iter_mut() {
    *cell = MergeKeyId::EMPTY;
}
for word in grid.occupied.words_mut() {
    *word = 0;
}
```

重复写入是错误，不是“后写覆盖前写”的合法更新机制。调试构建应记录两次写入的来源区块、扫描线和记录位置。

### 8.2 两种合并模式

#### `RunMerge`

1. 每一行按 `u` 顺序生成极大连续段。
2. 相邻行中字段完全相同、且 `u0/u1/key/family/layer` 相同的段纵向合并。
3. 结果确定，适合 GPU 并行和实时降级。

#### `CanonicalGreedy`

1. 按 `row -> column` 找到第一个未覆盖单元。
2. 先向 `u` 方向扩展最大宽度。
3. 在宽度固定后向 `v` 方向扩展最大高度。
4. 写入覆盖位图，继续寻找下一个锚点。

CPU oracle 必须提供：

```rust
pub fn merge_plane(
    grid: &PlaneGrid,
    mode: MergeMode,
) -> Vec<SurfaceRecord>;
```

`CanonicalGreedy` 是 GPU 逐矩形对照标准；`RunMerge` 只要求覆盖和字段等价，不要求矩形数量等于 canonical 结果。

## 9. GPU ABI 与资源所有权

### 9.1 GPU POD

GPU ABI 只使用标量和 `[u32; N]`，避免 `vec3` 对齐差异：

```rust
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuSourceSegment {
    pub word_offset: u32,
    pub word_count: u32,
    pub owner_block_id: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuPlaneTask {
    pub segment_begin: u32,
    pub segment_count: u32,
    pub template_begin: u32,
    pub template_count: u32,
    pub family: u32,
    pub layer_code: u32,
    pub plane_order: u32,
    pub build_epoch: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuFamilySegment {
    pub rect_begin: u32,
    pub rect_count: u32,
    pub visible_begin: u32,
    pub visible_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DrawIndirectArgs {
    pub vertex_count: u32,
    pub instance_count: u32,
    pub first_vertex: u32,
    pub first_instance: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuBuildStatus {
    pub rect_count: u32,
    pub overflow: u32,
    pub conflict_count: u32,
    pub build_epoch: u32,
}
```

`GpuRectRecord` 和 `GpuStripeRecord` 都是 `RecordWords` 的 `[u32; 2]`。最终矩形不包含 `owner_block_id`；来源段只在展开和调试阶段使用。

### 9.2 缓冲区清单

| 缓冲 | Usage | 生命周期 | 所有者 |
|---|---|---|---|
| 条带源堆 | `STORAGE + COPY_DST`，调试可加 `COPY_SRC` | 持久不可变段 | `SourceHeap` |
| 模板源堆 | `STORAGE + COPY_DST` | 持久不可变段 | `SourceHeap` |
| key 表 | `STORAGE + COPY_DST` | 构建批次 | `SourceHeap` |
| 平面任务 | `STORAGE + COPY_DST` | 每批次 | `Mesher` |
| 面键网格 | `STORAGE` | 工作波次 | `Workspace` |
| 覆盖位图 | `STORAGE` | 工作波次 | `Workspace` |
| 平面计数/偏移 | `STORAGE` | 工作波次 | `Workspace` |
| build rect | `STORAGE + COPY_SRC` | build generation | `Generation` |
| active rect | `STORAGE` | active generation | `Generation` |
| 可见 ID | `STORAGE` | 当前帧 | `Cull` |
| indirect 参数 | `STORAGE + INDIRECT` | 当前帧/代 | `Draw` |
| 状态/溢出 | `STORAGE + COPY_SRC` | 低频诊断 | `Scheduler` |

上表中的 `+` 表示多个 wgpu usage 的按位组合。所有 GPU buffer 的大小都要和 `device.limits()` 对照，超过单 binding 限制时按页拆分。

### 9.3 G0-G6 pass 契约

| Pass | 输入 | 输出 | 必须保证 |
|---|---|---|---|
| G0 | 完整 `PlaneTask`、条带源段、key 表 | 面键网格、占用位图 | 工作区先清空；区块边界不参与合并 |
| G1 | 面键网格 | 密度、行程数、材料切换数、merge mode | 选择结果确定并写入 plane descriptor |
| G2 | 面键网格、merge mode | 每 plane 矩形数量 | 只计数，不写最终记录；顺序规则固定 |
| G3 | plane counts | prefix offsets、总容量 | 任务排序稳定；输出区间不重叠 |
| G4 | 面键网格、prefix offsets | build rect buffer | 重放 G2 的同一合并逻辑，写确定地址 |
| G5 | build rect buffer | family segment | 按族、层、行压紧，不能改变规范顺序 |
| G6 | family segments、计数 | active descriptor、indirect args | 溢出则拒绝提交，不裁剪几何 |

示意的 G0 WGSL：

```wgsl
struct PlaneTask {
    segment_begin: u32,
    segment_count: u32,
    template_begin: u32,
    template_count: u32,
    family: u32,
    layer_code: u32,
    plane_order: u32,
    build_epoch: u32,
};

@group(0) @binding(0)
var<storage, read> plane_tasks: array<PlaneTask>;

@group(0) @binding(1)
var<storage, read_write> plane_keys: array<u32>;

@group(0) @binding(2)
var<storage, read_write> coverage_words: array<atomic<u32>>;

@compute @workgroup_size(64)
fn g0(@builtin(global_invocation_id) id: vec3<u32>) {
    let cell = id.x;
    if (cell >= REGION_VOXELS * REGION_VOXELS) {
        return;
    }
    plane_keys[cell] = EMPTY_KEY;
    if ((cell & 31u) == 0u) {
        atomicStore(&coverage_words[cell >> 5u], 0u);
    }
}
```

实际实现必须避免多个 invocation 同时清空同一个位图字导致竞态。可以由每个字唯一负责一个 invocation，或使用固定的单写者映射。上述代码只用于说明资源关系。

### 9.4 物理 workgroup 与确定性

“一个 workgroup 负责一个 plane”是逻辑任务粒度，不意味着把 `256 x 256` 个 cell 放进一个 workgroup。wgpu 设备通常只支持有限的 workgroup invocation 数：

- `RunMerge` 首版可以按 tile 分片并使用固定 tile 顺序，再用 prefix sum 合并边界段。
- `CanonicalGreedy` 首版允许一个 workgroup 的单个 invocation 按规范顺序串行扫描完整 plane，先锁定正确性；后续再做固定分块的确定性并行化。
- 任何并行优化都必须保持相同的逻辑锚点顺序，不能把调度顺序当作规范顺序。

## 10. GPU Vertex Pulling 与间接绘制

### 10.1 矩形 pulling

矩形顶点阶段不再使用 `@location(0/1)` 顶点属性：

```wgsl
@group(1) @binding(0)
var<storage, read> rect_words: array<vec2<u32>>;

@group(1) @binding(1)
var<storage, read> visible_rect_ids: array<u32>;

struct PullParams {
    visible_begin: u32,
    rect_begin: u32,
    region_origin_x: i32,
    region_origin_y: i32,
    region_origin_z: i32,
};

@group(1) @binding(2)
var<uniform> pull: PullParams;

@vertex
fn vs_main(
    @builtin(vertex_index) vertex_index: u32,
    @builtin(instance_index) instance_index: u32,
) -> VertexOutput {
    let visible_index = pull.visible_begin + instance_index;
    let local_rect = visible_rect_ids[visible_index];
    let rect_index = pull.rect_begin + local_rect;
    let record = decode_rect(rect_words[rect_index]);
    let corner = QUAD_CORNERS[vertex_index];
    return make_rect_vertex(record, corner, pull);
}
```

固定 quad 顶点顺序为 `[0, 1, 2, 0, 2, 3]`。族参数表现场提供：

- 四角位置。
- 几何法线。
- 面内 `u/v` 坐标。
- 纹理投影和旋转。
- 材质/key 表索引。

模板实例使用独立入口或独立族段，不能将斜面三角模板假装成完整矩形。

### 10.2 剔除和 indirect

剔除分三级：

1. 实体级：模型矩阵和整体 AABB。
2. 区域级：区域 AABB 与相机六平面。
3. 族/段级：族法向和区域平面范围。

普通能力的基线是每个区域、每个族一个 `draw_indirect`：

```rust
pub struct IndirectBatch {
    pub family: SurfaceFamily,
    pub args_offset: u64,
    pub visible_offset: u64,
    pub rect_offset: u64,
}
```

`multi_draw_indirect` 和 `multi_draw_indirect_count` 只在能力探测通过时启用。缺少能力时逐族提交，不改变矩形 ABI、排序和 generation 所有权。

Blend 材质必须和 opaque/masked 分开分段。无序 GPU 压紧可以用于 opaque/masked；透明需要远到近排序或明确的后续透明 fallback，不能把原子追加的随机顺序当成正确透明顺序。

## 11. 构建代与区域生命周期

### 11.1 状态机

```text
Absent
  -> CpuStripsBuilding
  -> StripsReady
  -> GpuMeshing
  -> RectanglesReady
  -> Active
  -> StaleRebuilding
  -> GpuMeshing / Active
```

已有 active 区域收到编辑时直接进入 `StaleRebuilding`，但 active generation 继续只读绘制。首次流入区域没有 active 时，必须先达到 `StripsReady`，然后创建临时条带 draw list。

### 11.2 generation 数据结构

```rust
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct GenerationId(pub u64);

pub struct BuildGeneration {
    pub id: GenerationId,
    pub token: BuildToken,
    pub region: RegionKey,
    pub rect_buffer: wgpu::Buffer,
    pub family_segments: wgpu::Buffer,
    pub indirect_args: wgpu::Buffer,
    pub status: wgpu::Buffer,
}

pub struct ActiveGeneration {
    pub id: GenerationId,
    pub token: BuildToken,
    pub region: RegionKey,
    pub rect_buffer: wgpu::Buffer,
    pub family_segments: wgpu::Buffer,
    pub indirect_args: wgpu::Buffer,
}

pub struct RetiredGeneration {
    pub generation: ActiveGeneration,
    pub retire_after: SubmissionId,
}

pub struct RegionSlot {
    pub active: Option<ActiveGeneration>,
    pub building: Option<BuildGeneration>,
    pub retired: Vec<RetiredGeneration>,
    pub state: RegionState,
}
```

Compute 只能写 `building`。提交 pass 只在以下条件全部成立时交换 active 描述：

- G0-G6 全部完成。
- `overflow == 0` 且 `conflict_count == 0`。
- 所有来源段和模板段已上传。
- `BuildToken` 仍匹配当前 source。
- 同一 `CommitGroup` 中所有相关区域均 ready。

旧 active 进入 retired 队列，按照真实 GPU submission 完成序号回收。不能用固定帧数代替完成证明。

### 11.3 首次区域与已有区域

首次区域：

```text
CPU strips ready
    -> upload strips
    -> build temporary strip list
    -> draw complete height=1 strips
    -> G0-G6
    -> swap to rectangle generation
```

已有区域：

```text
active generation N remains drawable
    -> build strips N+1
    -> upload immutable source segments
    -> build rectangles N+1
    -> validate token and commit group
    -> atomic descriptor swap to N+1
    -> retire N after submission completion
```

任何阶段失败都保持旧 active 或完整临时条带代，不暴露半更新数据。

## 12. 调度、预算与提交顺序

### 12.1 单帧阶段

`voxel_render::gpu::Renderer::prepare_frame` 建议按以下顺序调用：

```rust
pub fn prepare_frame(&mut self, input: FrameInput<'_>) -> PrepareReport {
    self.scheduler.collect_latest_journal(input.journal);
    self.scheduler.run_cpu_budget(input.cpu_budget);
    self.source_heap.upload_dirty_segments(input.device, input.queue);
    self.mesher.encode_g0_to_g6(input.encoder, input.gpu_budget);
    self.culler.encode(input.encoder, input.camera);
    self.generation.finalize_ready_groups(input.queue);
    self.retire.poll_completed(input.device);
}

pub fn render<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>) {
    self.draw.encode_active_indirect(pass);
    self.draw.encode_template_fallback(pass);
}
```

正式代码需要根据 wgpu 的生命周期调整借用，但阶段职责不能混淆：

- CPU worker 不直接调用 wgpu。
- Upload 只发布不可变源段和 build 资源。
- Compute 只写 build/workspace/indirect scratch。
- Graphics 只读 active generation 和当前帧可见列表。
- Cleanup 只处理完成回收和低频状态。

### 12.2 预算

至少维护以下计数器：

```rust
pub struct RenderBudget {
    pub cpu_dirty_lines: usize,
    pub upload_bytes: usize,
    pub plane_cells: usize,
    pub estimated_runs: usize,
    pub rect_emissions: usize,
    pub compact_bytes: usize,
}
```

任务优先级按以下整数化因素组合：

1. 首次可见区域。
2. 屏幕面积。
3. 相机距离。
4. 旧 active 版本年龄。
5. 当前编辑交互性。
6. 预计面键格数和矩形发射数。

新区域优先达到“条带可见”，已有区域优先保持旧代稳定。连续编辑合并到最新 revision，中间 build 可以取消。

## 13. 分阶段实施清单

以下阶段严格按顺序推进。每阶段都必须先通过“退出条件”，再进入下一阶段。

### Phase 0：基线和契约冻结

**目的**：消除当前 128/64/256 语义漂移，冻结共享坐标、版本和依赖边界。

**修改落点**：

- `crates/voxel/src/consts.rs`
- `crates/voxel/src/model/mod.rs`
- `crates/voxel/src/model/edit.rs`
- `crates/voxel_render/Cargo.toml`
- `crates/voxel_render/src/lib.rs`
- `DESIGN.md`

**具体工作**：

1. 运行并保存当前基线：

   ```powershell
   cargo test -p voxel --all-targets
   cargo test -p voxel_render --all-targets
   cargo clippy -p voxel --all-targets -- -D warnings
   cargo clippy -p voxel_render --all-targets -- -D warnings
   cargo run -p voxel_render --example model_demo
   ```

2. 把阻断迁移的旧 tile 语义单独归因并修正。不要通过改变测试参数掩盖 `TILE_SIZE`、`BakeMode` 或 dirty 摘要问题。
3. 添加 `BLOCK_SIZE` 和 `RegionProfile`，首个 profile 固定为 `Profile8`。
4. 将 `ModelVersion` 的内部 revision 规划为 `u64`，并补上 source/build token 的边界说明。
5. 把 `wgpu`、`bytemuck` 移入 `voxel_render` 正式依赖，但此阶段不启用新 GPU pass。
6. 更新 crate 顶层文档，删除“最终按 tile 所有”的描述。

**测试**：常量 round-trip、负坐标 block/region 换算、revision 单调性、旧基线测试。

**退出条件**：

- 能明确区分既有失败和本阶段回归。
- 所有新坐标换算测试通过。
- 后续代码不再需要硬编码 `>> 3`、`>> 2`、`128` 或 `256`。
- `voxel_render` 能在未创建 GPU device 的情况下编译其 CPU 模块。

**禁止推进**：如果区域 profile、版本语义或 `voxel` 与 `voxel_render` 的依赖边界仍未冻结，不进入 Phase 1。

### Phase 1：共享形状表面和 IR

**目的**：先把 14 族、精确模板、编码和部分遮挡定义清楚，避免 GPU 先实现错误几何。

**修改落点**：

- `crates/voxel/src/shape/mod.rs`
- `crates/voxel/src/shape/adjacency.rs`
- 新增 `crates/voxel/src/surface_ir/`
- `crates/voxel/src/lib.rs`

**具体工作**：

1. 实现 `SurfaceFamily`、`PlaneMapping` 和族相关层编码。
2. 实现 `MergeKey`、规范 key 表和 `RecordWords` 编解码。
3. 实现 `TemplateInstance` 和形状到模板面的稳定映射。
4. 扩展遮挡 API，明确完整覆盖、部分覆盖、互补半格和无覆盖四种结果。
5. 对每个形状建立孤立几何模板，验证外向法线、三角形不退化和体积比例。

**测试入口**：

```text
surface_record_roundtrip_all_boundaries
surface_record_rejects_zero_extent
surface_record_accepts_length_256
surface_family_layer_bias_roundtrip
shape_template_is_closed
shape_template_has_outward_normals
shape_pair_partial_occlusion_is_directional
complementary_half_faces_upgrade_only_when_compatible
```

**退出条件**：

- 所有记录都能逐字节 round-trip。
- 任意记录宽高始终大于零。
- 轴向层边界 `0` 和 `256` 通过，斜面有符号层不会溢出。
- 26 个形状的模板语义由独立测试锁定。
- `voxel` 不依赖 `voxel_render` 或 wgpu。

### Phase 2：CPU 条带、模板池和 RenderDirtyJournal

**目的**：让 CPU 条带成为渲染侧输入权威，并建立不可变源段发布。

**修改落点**：

- `crates/voxel/src/model/mod.rs`
- `crates/voxel/src/model/edit.rs`
- `crates/voxel_render/src/cpu/journal.rs`
- `crates/voxel_render/src/cpu/strips.rs`
- `crates/voxel_render/src/cpu/cache.rs`
- `crates/voxel_render/src/cpu/source_arena.rs`

**具体工作**：

1. 发布 `ChangeJournal`，让编辑 AABB、删除和区块 revision 随不可变版本可读。
2. 实现 dirty AABB 扩张和 14 族平面去重。
3. 实现只读快照任务、边界光晕读取和区块独立条带生成。
4. 对每条扫描线稳定 RLE，禁止跨区块二维合并。
5. 建立 `CpuStripeCache` 和 `StripeSourceArena`。
6. 生成引用完整平面当前条带的 `PlaneSource`；plane task 不能只携带本次变化的段。
7. 增加源段碎片整理和 submission 延迟回收接口，但此阶段可以先使用 CPU completion 模拟。

**推荐接口**：

```rust
pub struct PlaneSource {
    pub region: RegionKey,
    pub family: SurfaceFamily,
    pub layer: i16,
    pub stripe_segments: Vec<SegmentId>,
    pub template_segments: Vec<SegmentId>,
    pub target_revision: u64,
}

pub fn build_render_dirty_journal(
    previous: Option<&ModelVersion>,
    target: Arc<ModelVersion>,
    source_id: u64,
) -> RenderDirtyJournal;

pub fn rebuild_dirty_lines(
    cache: &mut CpuStripeCache,
    tasks: impl IntoIterator<Item = StripeTask>,
) -> Result<StripeDelta, CpuBuildError>;
```

**退出条件**：

- 同一快照重复构建得到逐字节相同的条带和模板序列。
- 单点编辑只影响自身和正交邻居的保守集合。
- 区块边界只影响来源条带，不成为条带之外的二维合并边界。
- 随机编辑的增量条带缓存等于同 revision 全量条带扫描。
- 旧段不会在逻辑上被覆盖；新段发布后旧段仍可被引用。

### Phase 3：CPU 区域展开和合并 oracle

**目的**：在没有 GPU 的情况下锁定区域平面真值和两种合并规则。

**修改落点**：

- `crates/voxel/src/surface_ir/merge.rs`
- `crates/voxel_render/src/cpu/oracle.rs`
- `crates/voxel_render/examples/model_demo.rs`

**具体工作**：

1. 从每个 plane 的完整来源段展开 `PlaneGrid`。
2. 开启 debug 冲突检测；重复写入输出来源信息。
3. 实现 `RunMerge`。
4. 实现 `CanonicalGreedy`。
5. 实现覆盖栅格化和逐字节比较工具。
6. 用旧 `bake_tile` 的测试场景重写为区域场景，不保留旧 `FaceRect` 类型。

**必须先通过的验收**：

```text
one_material_wall_across_8x8_blocks_is_one_rect
block_boundary_is_not_a_rect_boundary
region_boundary_is_a_hard_boundary
incremental_region_surface_equals_full_rebuild
stripe_pool_and_template_pool_partition_surface_set
canonical_greedy_matches_cpu_oracle_rect_by_rect
```

**退出条件**：

- `256 x 256` 单材质墙在同区域得到一个矩形。
- 相邻区域允许额外矩形，但同区域内不能按区块切断。
- 增量结果和同配置全量结果逐字节一致。
- `RunMerge` 与 `CanonicalGreedy` 的差异只体现在矩形数量，不体现在覆盖和字段。

### Phase 4：GPU ABI、源堆和 G0-G6 RunMerge

**目的**：先打通 GPU 区域平面重建和稳定输出，不接入最终绘制切换。

**修改落点**：

- `crates/voxel_render/src/gpu/abi.rs`
- `crates/voxel_render/src/gpu/source_heap.rs`
- `crates/voxel_render/src/gpu/workspace.rs`
- `crates/voxel_render/src/gpu/mesher.rs`
- `crates/voxel_render/src/shaders/expand.wgsl`
- `crates/voxel_render/src/shaders/stats.wgsl`
- `crates/voxel_render/src/shaders/merge_count.wgsl`
- `crates/voxel_render/src/shaders/merge_emit.wgsl`
- `crates/voxel_render/src/shaders/compact.wgsl`

**具体工作**：

1. 固定 CPU/WGSL POD ABI 和 buffer usage。
2. 将脏源段上传到持久 source heap。
3. 每个 plane task 引用完整当前段列表。
4. 实现 G0 清空和条带展开。
5. 实现 G1 统计并选择 `RunMerge`。
6. 实现 G2/G3/G4 的 count/prefix/emit。
7. 实现 G5/G6 族段和状态输出。
8. 先用固定容量；溢出只设置状态并拒绝提交。
9. 通过 naga 和 headless wgpu 读回测试验证输出。

**headless 测试框架示意**：

```rust
fn run_mesher_case(case: &PlaneCase) -> GpuReadback {
    let (device, queue) = test_device_or_skip();
    let mut renderer = GpuMesher::new(&device, Profile8);
    let upload = renderer.upload_case(&queue, case);
    let mut encoder = device.create_command_encoder(&Default::default());
    renderer.encode_g0_to_g6(&mut encoder, upload);
    queue.submit([encoder.finish()]);
    renderer.readback_for_test(&device)
}
```

测试可以同步等待 GPU；正常帧路径禁止为取得矩形数量而同步回读。

**退出条件**：

- 所有 WGSL 通过 naga。
- 跨区块长墙的 GPU 面键网格连续。
- GPU `RunMerge` 输出与 CPU oracle 覆盖等价。
- 计数、前缀和和发射不使用竞争式原子决定记录顺序。
- 固定容量不足时只产生 overflow，不污染 active 数据。

### Phase 5：CanonicalGreedy 和 GPU/CPU 逐矩形一致

**目的**：建立确定性质量基准，并验证 GPU 合并不是只在面积上“看起来相同”。

**修改落点**：

- `crates/voxel/src/surface_ir/merge.rs`
- `crates/voxel_render/src/gpu/mesher.rs`
- `crates/voxel_render/src/shaders/merge_count.wgsl`
- `crates/voxel_render/src/shaders/merge_emit.wgsl`

**具体工作**：

1. CPU 和 GPU 使用相同的 anchor、宽度扩展、高度扩展规则。
2. G2 计数和 G4 发射使用同一逻辑判定。
3. 为复杂度阈值建立确定的 `MergeMode` 选择函数。
4. 对碎片平面验证降级不改变面覆盖、key、族和模板。
5. 随机改变任务提交顺序、源段物理地址和工作区容量，比较规范输出而不是物理地址。

**退出条件**：

- `CanonicalGreedy` CPU/GPU 逐矩形字段和顺序相同。
- 同一面键网格多次 GPU 构建输出相同。
- `RunMerge` 与 canonical 的差异有明确测试覆盖。
- V1 至 V5 通过后，才允许引入 active generation 切换。

### Phase 6：构建代、活跃代、提交组和渐进式渲染

**目的**：让重建过程中画面始终完整，并解决跨区域边界的一致切换。

**修改落点**：

- `crates/voxel_render/src/gpu/generation.rs`
- `crates/voxel_render/src/gpu/scheduler.rs`
- `crates/voxel_render/src/gpu/source_heap.rs`
- `crates/voxel_render/src/gpu/mesher.rs`

**具体工作**：

1. 实现区域状态机和 `BuildToken` 检查。
2. build buffer 与 active buffer 完全分离。
3. 首次区域建立临时条带 draw list。
4. 已有区域保留旧矩形直到目标矩形完整。
5. 相邻区域由 `CommitGroup` 原子切换。
6. 连续编辑合并到最新 epoch；中间 build 可取消。
7. 使用真实 submission completion 驱动 retired generation 和 source segment 回收。
8. 增加 CPU、上传和 GPU 预算，按优先级取任务。

**测试**：

```text
stale_build_cannot_replace_new_active
cancelled_build_does_not_change_active
overflow_keeps_old_active
first_region_draws_complete_strip_fallback
commit_group_switches_regions_together
retired_generation_waits_for_submission_completion
```

**退出条件**：

- V6：过期、溢出和取消结果不修改 active。
- V7：已有区域重建期间旧代持续可绘制，首次区域有完整临时条带代。
- V8：提交组切换无跨区域短暂裂缝。

### Phase 7：Vertex Pulling、剔除和 indirect draw

**目的**：切换到最终矩形 IR 绘制路径，去除每瓦片 CPU 顶点/索引扩展。

**修改落点**：

- `crates/voxel_render/src/gpu/cull.rs`
- `crates/voxel_render/src/gpu/draw.rs`
- `crates/voxel_render/src/shaders/cull.wgsl`
- `crates/voxel_render/src/shaders/voxel_pull.wgsl`
- `crates/voxel_render/src/shaders/voxel.wgsl`
- `examples/bootstarp_demo.rs`

**具体工作**：

1. 顶点状态不再声明旧 `@location(0/1)` buffer。
2. 顶点阶段从 storage buffer 解码两个 `u32`。
3. 使用 14 个族参数表现场推导四角、法线、UV 和材质。
4. 模板实例使用第 15 个段和独立模板绘制逻辑。
5. Compute 生成可见 rect ID 和 `DrawIndirectArgs`。
6. 基线使用逐族普通 indirect；有能力时再启用 multi-draw。
7. Opaque、masked、blend 分开分段；blend 保留明确的排序 fallback。
8. 从 example 移除 `BucketGpu`、`BlockGpu` 和全量 rebuild，把 GPU 资源交给正式 `VoxelRenderer`。

**退出条件**：

- CPU 解码的矩形四角与 Vertex Pulling 输出一致。
- 空区域、单矩形、跨区域、模板实例均可绘制。
- 剔除不会修改矩形源数据。
- 普通 indirect 在缺少 multi-draw 能力时仍正确工作。
- V9：最终 IR 顺序不依赖原子竞争、线程调度或物理地址。

### Phase 8：容量、设备恢复和清理

**目的**：完成正式运行时的容量治理、设备丢失恢复和旧代码删除。

**修改落点**：

- `crates/voxel_render/src/gpu/source_heap.rs`
- `crates/voxel_render/src/gpu/generation.rs`
- `crates/voxel_render/src/gpu/scheduler.rs`
- `crates/voxel_render/src/lib.rs`
- `examples/model_demo.rs`
- `examples/bootstarp_demo.rs`
- `Cargo.toml`
- `DESIGN.md`

**具体工作**：

1. 按设备 limits 分页 storage buffer 和族段。
2. 处理 build 容量扩展、重试和 overflow 状态。
3. 设备丢失时递增 `device_epoch`，重建 pipeline、bind group、source heap 和所有 generation。
4. 从 CPU 条带/模板缓存全量恢复，不从 GPU 矩形回读。
5. 记录区域 profile、merge mode、面密度、上传字节、矩形数、可见数、draw call 和 frame time。
6. 删除旧 tile API 和每 tile VBO/IBO 路径。
7. 更新 crate 文档、示例和根设计文档，使所有描述与最终所有权一致。

**退出条件**：

- 设备丢失恢复后与 CPU source 重新构建出的 active 结果一致。
- 超容量不会静默裁剪几何。
- 旧 `TileMesh`/`FaceRect`/`TILE_SIZE` 公共路径已删除。
- 所有 V1 至 V9 验收和 release 基准完成。

## 14. 测试与验收矩阵

### 14.1 逻辑 IR

| 测试 | 覆盖 |
|---|---|
| `surface_record_roundtrip_all_boundaries` | 所有族、层、行、起点、宽高边界 |
| `surface_record_rejects_zero_extent` | 宽高为零拒绝 |
| `surface_record_accepts_256_extent` | 长度 256 可编码 |
| `negative_slope_layer_is_not_unsigned_region_coord` | 斜面层偏置 |
| `key_table_is_canonical` | key 表不依赖 HashMap 顺序 |
| `template_and_stripe_cover_partition` | 条带/模板不交不漏 |

### 14.2 CPU 生成

| 测试 | 对应不变量 |
|---|---|
| `single_edit_marks_orthogonal_halo` | dirty AABB 和邻居影响 |
| `halo_only_reads_neighbor_boundary` | 邻居不替中心生成面 |
| `same_snapshot_has_byte_identical_stripes` | CPU 确定性 |
| `incremental_stripes_equal_full_stripes` | 增量等于全量 |
| `wall_crossing_eight_by_eight_blocks` | V1 |
| `block_boundary_does_not_split_plane` | V2 |
| `region_boundary_is_hard` | V2 |
| `negative_coordinates_round_trip` | 负坐标 |
| `history_eviction_falls_back_to_full` | 日志淘汰 |

### 14.3 GPU compute

| 测试 | 对应不变量 |
|---|---|
| `all_wgsl_modules_validate_with_naga` | WGSL ABI |
| `gpu_expand_matches_cpu_plane_grid` | G0 |
| `gpu_run_merge_matches_cpu_coverage` | RunMerge 覆盖 |
| `gpu_canonical_matches_cpu_rect_by_rect` | V3 |
| `gpu_order_is_stable_across_repeated_runs` | V9 |
| `gpu_conflict_sets_diagnostic` | 面归属正确性 |
| `gpu_overflow_rejects_generation` | V6 |
| `gpu_does_not_modify_active_buffer` | 代际隔离 |

### 14.4 generation 和绘制

| 测试 | 对应不变量 |
|---|---|
| `old_generation_remains_drawable_while_rebuilding` | V7 |
| `first_region_has_strip_fallback` | 首次渐进渲染 |
| `commit_group_switch_is_atomic` | V8 |
| `stale_result_cannot_overwrite_new_revision` | V6 |
| `retirement_waits_for_gpu_completion` | 延迟回收 |
| `pulling_matches_cpu_rect_vertices` | Vertex Pulling |
| `indirect_fallback_without_multi_draw` | 能力退化 |
| `device_epoch_rebuilds_from_cpu_source` | 设备恢复 |

### 14.5 必跑命令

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
cargo run -p voxel_render --example bootstarp_demo
```

无 adapter 的 CI 环境可以跳过实际 GPU 读回，但必须仍执行 naga 校验和 CPU oracle；GPU skip 必须被报告为 capability skip，不能统计为逻辑通过。

## 15. 旧代码迁移表

| 旧项 | 处理方式 |
|---|---|
| `TILE_SIZE` / `TILE_SHIFT` | Phase 0 后删除，改用 `RegionProfile` |
| `bake_tile` | 替换为 snapshot -> stripes -> plane source |
| `rebake_region` | 删除；增量改为脏扫描线缓存 |
| `FaceRect` | 替换为共享 `SurfaceRecord` 和 CPU/GPU rect 类型 |
| `TileMesh` | 替换为 `CpuStripeCache`、`CpuRegionSurface`、GPU generation |
| `[Vec<FaceRect>; 6]` | 替换为 14 族平面/段描述 |
| `VertexWord` / `FaceWord` | 删除旧顶点展开 ABI，保留必要片元表逻辑 |
| `rebuild_buckets` | 删除，改为 Vertex Pulling |
| `MeshCache` | 替换为 `CpuStripeCache + SourceArena + RegionGeneration` |
| example 中的 `BucketGpu` / `BlockGpu` | 移入正式 renderer 或删除 |
| 每 tile `draw_indexed` | 替换为族段 `draw_indirect` |
| GPU 最终矩形按来源 tile 删除 | 禁止；只按区域 generation 整体替换 |

迁移期间的原则是“一次性新 API，内部阶段性验证”：不要为了暂时兼容而把旧 `FaceRect` 扩成 14 族，也不要让旧 tile 所有权继续渗入新 generation。

## 16. 故障处理和不可妥协的不变量

### 16.1 容量不足

- 设置 `overflow` 和诊断计数。
- build generation 标记失败。
- 保留旧 active 或临时条带代。
- 在后续预算窗口扩容并重试。
- 正常帧不等待 GPU 回读。

### 16.2 版本过期

- 比较 `source_id`、目标 revision、依赖 revision 和 build epoch。
- 任何一项不匹配都丢弃结果。
- 不允许“因为结果大部分没变”而部分提交旧结果。

### 16.3 设备丢失

- 增加 `device_epoch`。
- 丢弃所有 GPU handle、bind group、pipeline 和 generation。
- 以 CPU 条带/模板缓存为唯一恢复源。
- 重新上传完整 plane source，再按正常 G0-G6 流程重建。

### 16.4 不变量清单

1. 同一不可变快照生成相同 CPU 条带序列。
2. 条带记录和模板实例覆盖发射面全集，且互不重叠。
3. 区块边界不阻止最终区域内合并。
4. 区域边界是最终合并硬边界。
5. GPU 每次从完整当前平面来源重建，不修补旧矩形。
6. GPU 最终顺序不依赖原子竞争、线程调度或物理地址。
7. Compute 不能覆盖正在绘制的 active generation。
8. 过期、取消、溢出结果不能改变 active。
9. 重建期间始终有旧代或完整临时条带代可绘制。
10. 网络、碰撞和内容指纹不读取 GPU 矩形。

## 17. 完成定义

只有以下条件全部满足，才认为本次重构完成：

- CPU 条带、模板和 CPU 区域面片 IR 已在 `voxel` 中稳定公开，并有独立测试。
- `voxel_render` 已从 tile mesh API 切换到 snapshot/stripe/region renderer API。
- GPU 已完成 G0-G6、`RunMerge`、`CanonicalGreedy` 对照和 Vertex Pulling。
- active/build/retired generation、提交组、过期拒绝、溢出回退和设备恢复可用。
- 普通 indirect 在缺少 multi-draw 能力时仍可绘制。
- V1 至 V9 验收测试通过：跨块合并、区域边界、CPU/GPU 确定性、增量等于全量、池覆盖互斥、旧代可见和无裂缝切换。
- `bootstarp_demo` 不再自己管理每 tile 顶点/索引缓冲。
- 旧 `TileMesh`、`FaceRect`、`TILE_SIZE` 和 direct draw 路径已删除或仅存在于明确标记的测试 oracle 中。
- `DESIGN.md`、crate 文档和示例描述与实际所有权一致。

后续每次实现提交都应在提交说明中标注：

```text
Phase: <阶段号>
Invariants: <受影响的不变量编号>
Tests: <本阶段新增/运行的测试>
Fallback: <失败时保持的旧代或临时条带路径>
```

//! CPU/WGSL 共享 POD ABI（PLAN §9.1）。
//!
//! 本模块是 GPU 侧 64 位记录与平面/区域几何常量的**唯一权威**：
//!
//! - 记录字直接复用 [`voxel::surface_ir::RecordWords`]（64 位 POD），
//!   `GpuRecord`/`GpuStripeRecord` 都是它的 `[u32; 2]` 视图，**不在本模块
//!   重复定义薄包装**。最终矩形不包含来源区块所有权；来源区块只在
//!   条带源段与调试阶段使用（PLAN §9.1 末尾）。
//! - 位段常量与 `voxel::surface_ir::codec` 的 encode/decode 内联实现一致，
//!   由 round-trip 测试锁定，防止漂移（见 [`FAMILY_BITS`] 及其后位段组）。
//! - 所有 POD 结构 `#[repr(C)]` + `bytemuck::Pod` + `bytemuck::Zeroable`，
//!   只使用标量字段，避免 `vec3` 对齐差异（PLAN §9.1 开头）。
//!
//! 本模块**不创建** wgpu buffer / bind group / pipeline——资源与编排归
//! source_heap/workspace/mesher 等后续切片。

pub use voxel::surface_ir::RecordWords;

/// GPU 矩形/条带记录字（与 CPU 共享同一 64 位 POD）。
///
/// 物理上就是 `RecordWords` 的 `[u32; 2]`（`lo`/`hi`）。`GpuStripeRecord`
/// 与 `GpuRectRecord` 位段布局相同，仅消费端不同（PLAN §5.2、§9.1）。
pub type GpuRecord = RecordWords;
/// 条带源记录字（与 [`GpuRecord`] 同布局，语义上描述一维极大段）。
pub type GpuStripeRecord = RecordWords;

// TODO(Phase 4 后续切片): `voxel::surface_ir::TemplateInstance` 未派生
// `bytemuck::Pod`/`Zeroable`（含 `MergeKeyId` 字段且无 `#[repr(C)]`）。
// 模板表上传需在后续切片做 Pod 派生或薄包装 `GpuTemplateInstance`；
// 本切片只冻结 `RecordWords` ABI，不触碰 voxel 侧 TemplateInstance 派生。
// use voxel::surface_ir::TemplateInstance;

// ---------------------------------------------------------------------------
// 64 位记录位段常量（对齐 voxel::surface_ir::codec 内联实现）
// ---------------------------------------------------------------------------

/// 64 位表面记录的位段布局（与 `voxel::surface_ir::codec` 内联实现一致）。
/// 任何改动必须与 codec.rs 的 encode/decode 同步，并通过 round-trip 测试锁定。
///
/// | 位段 | 宽度 | 偏移 | 掩码（含偏移） |
/// |---|---:|---:|---|
/// | `family` | 4 | 0 | [`FAMILY_MASK`] |
/// | `layer_code` | 10 | 4 | [`LAYER_CODE_MASK`] |
/// | `row` | 8 | 14 | [`ROW_MASK`] |
/// | `start` | 8 | 22 | [`START_MASK`] |
/// | `width_minus_one` | 8 | 30 | [`WIDTH_MINUS_ONE_MASK`] |
/// | `height_minus_one` | 8 | 38 | [`HEIGHT_MINUS_ONE_MASK`] |
/// | `key_id` | 16 | 46 | [`KEY_ID_MASK`] |
/// | 保留 | 2 | 62 | [`RECORD_RESERVED_MASK`]（必须为 0） |
pub const FAMILY_BITS: u32 = 4;
pub const LAYER_CODE_BITS: u32 = 10;
pub const ROW_BITS: u32 = 8;
pub const START_BITS: u32 = 8;
pub const WIDTH_MINUS_ONE_BITS: u32 = 8;
pub const HEIGHT_MINUS_ONE_BITS: u32 = 8;
pub const KEY_ID_BITS: u32 = 16;
pub const RESERVED_BITS: u32 = 2;

pub const FAMILY_SHIFT: u32 = 0;
pub const LAYER_CODE_SHIFT: u32 = FAMILY_SHIFT + FAMILY_BITS; // 4
pub const ROW_SHIFT: u32 = LAYER_CODE_SHIFT + LAYER_CODE_BITS; // 14
pub const START_SHIFT: u32 = ROW_SHIFT + ROW_BITS; // 22
pub const WIDTH_MINUS_ONE_SHIFT: u32 = START_SHIFT + START_BITS; // 30
pub const HEIGHT_MINUS_ONE_SHIFT: u32 = WIDTH_MINUS_ONE_SHIFT + WIDTH_MINUS_ONE_BITS; // 38
pub const KEY_ID_SHIFT: u32 = HEIGHT_MINUS_ONE_SHIFT + HEIGHT_MINUS_ONE_BITS; // 46
pub const RESERVED_SHIFT: u32 = KEY_ID_SHIFT + KEY_ID_BITS; // 62

pub const FAMILY_MASK: u64 = ((1u64 << FAMILY_BITS) - 1) << FAMILY_SHIFT;
pub const LAYER_CODE_MASK: u64 = ((1u64 << LAYER_CODE_BITS) - 1) << LAYER_CODE_SHIFT;
pub const ROW_MASK: u64 = ((1u64 << ROW_BITS) - 1) << ROW_SHIFT;
pub const START_MASK: u64 = ((1u64 << START_BITS) - 1) << START_SHIFT;
pub const WIDTH_MINUS_ONE_MASK: u64 = ((1u64 << WIDTH_MINUS_ONE_BITS) - 1) << WIDTH_MINUS_ONE_SHIFT;
pub const HEIGHT_MINUS_ONE_MASK: u64 =
    ((1u64 << HEIGHT_MINUS_ONE_BITS) - 1) << HEIGHT_MINUS_ONE_SHIFT;
pub const KEY_ID_MASK: u64 = ((1u64 << KEY_ID_BITS) - 1) << KEY_ID_SHIFT;
pub const RECORD_RESERVED_MASK: u64 = ((1u64 << RESERVED_BITS) - 1) << RESERVED_SHIFT;

// 位段总宽 == 64（与 codec.rs 的编译期断言等价）。
const _: () = assert!(
    FAMILY_BITS
        + LAYER_CODE_BITS
        + ROW_BITS
        + START_BITS
        + WIDTH_MINUS_ONE_BITS
        + HEIGHT_MINUS_ONE_BITS
        + KEY_ID_BITS
        + RESERVED_BITS
        == 64,
    "位段总和必须 == 64"
);

// RecordWords 的尺寸/对齐是 ABI，编译期锁定（与 codec.rs 断言一致）。
const _: () = assert!(std::mem::size_of::<RecordWords>() == 8);
const _: () = assert!(std::mem::align_of::<RecordWords>() == std::mem::align_of::<u32>());

// ---------------------------------------------------------------------------
// 平面/区域几何常量（PLAN §4.1、§8.1）
// ---------------------------------------------------------------------------

use voxel::{DefaultRegionProfile, RegionProfile};

/// 区域单轴体素数（首版 Profile8 = 256）。
pub const REGION_VOXELS: u32 = DefaultRegionProfile::VOXELS_AXIS as u32;
/// 平面 cell 总数 = REGION_VOXELS²（面键网格单元数）。
pub const PLANE_CELL_COUNT: u32 = REGION_VOXELS * REGION_VOXELS;
/// 覆盖位图字数（u32 为单位，每字 32 cell）。
pub const COVERAGE_WORDS: u32 = PLANE_CELL_COUNT / 32;
/// 面键网格 u32 数 = PLANE_CELL_COUNT。
pub const PLANE_KEY_COUNT: u32 = PLANE_CELL_COUNT;

const _: () = assert!(REGION_VOXELS == 256, "首版区域必须为 256³ 体素");
const _: () = assert!(
    PLANE_CELL_COUNT.is_multiple_of(32),
    "覆盖位图必须按 32 cell/字对齐"
);
const _: () = assert!(REGION_VOXELS.is_power_of_two(), "区域轴长必须为 2 的幂");

/// 区域每轴区块数（当前 Profile8 = 8）。
///
/// [`GpuSourceSegment::column_block_mask`] 的语义宽度由本常量决定；物理
/// 字段固定 `u32`（WGSL storage ABI 不使用 u8/u16 标量，避免对齐/打包
/// 差异）。Profile16（`BLOCKS_AXIS == 16`）的低 16 位可容纳掩码，但
/// **16×32=512 已超过当前 `RecordWords` 的 `row/start` 各 8 位与
/// `REGION_VOXELS <= 256` 契约**——启用 Profile16 前必须先设计新
/// `SurfaceRecord` ABI，不能只换掩码类型就启用。
pub const REGION_BLOCKS_AXIS: u32 = DefaultRegionProfile::BLOCKS_AXIS as u32;
/// 区域沿 column/u 轴全部区块的掩码（Profile8 = 0xFF）。
pub const REGION_COLUMN_BLOCK_MASK: u32 = if REGION_BLOCKS_AXIS == 32 {
    u32::MAX
} else {
    (1u32 << REGION_BLOCKS_AXIS) - 1
};

const _: () = assert!(
    REGION_BLOCKS_AXIS > 0 && REGION_BLOCKS_AXIS <= 32,
    "区域轴长必须在 1..=32，超出 u32 掩码位宽"
);

/// 源段标志：段描述一个打包的平面段（header + 行表 + 记录池）。
pub const SOURCE_SEGMENT_FLAG_PACKED_PLANE: u32 = 1 << 0;
/// 源段标志：`column_block_mask` 有效（非零；零 = 无来源区块信息）。
pub const SOURCE_SEGMENT_FLAG_COLUMN_MASK_VALID: u32 = 1 << 1;

// ---------------------------------------------------------------------------
// PLAN §9.1 POD 结构
// ---------------------------------------------------------------------------

/// 条带源段描述（PLAN §9.1）：引用条带源堆内的连续记录区间。
///
/// `column_block_mask` 是来源区块的快速摘要：物理字段保持 `u32`（WGSL
/// storage ABI 不使用 u8/u16 标量，避免对齐/打包差异）。低
/// [`REGION_BLOCKS_AXIS`] 位有效——当前 Profile8 下使用低 8 位，bit `b`
/// 置位表示该段沿 plane 的 column/u 轴（`SurfaceFamilyInfo::mapping` 的
/// `u_axis`）覆盖了区域第 `b` 个区块：全跨 = `0xFF`
/// （[`REGION_COLUMN_BLOCK_MASK`]），跨 block 4/5/6 = `0x70`。这是快速
/// 摘要/诊断，**不替代** CPU `PlaneSource::stripe_line_sources` 侧车里的
/// 逐行 provenance（PLAN §1.3：最终矩形不包含来源区块所有权）。
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuSourceSegment {
    /// 源堆内起始记录字偏移（`RecordWords` 为单位）。
    pub word_offset: u32,
    /// 段内记录字数。
    pub word_count: u32,
    /// 沿 plane column/u 轴的区块覆盖掩码（低 [`REGION_BLOCKS_AXIS`] 位有效）。
    pub column_block_mask: u32,
    /// 段标志位（[`SOURCE_SEGMENT_FLAG_PACKED_PLANE`] /
    /// [`SOURCE_SEGMENT_FLAG_COLUMN_MASK_VALID`]）。
    pub flags: u32,
}

/// 区域平面任务描述（PLAN §9.1、§9.3 G0 输入）：一个 family/layer 平面
/// 的完整来源区间与模板区间。
///
/// `family`/`layer_code` 为 `u32` 标量（非枚举/非 i16），与 WGSL 布局一致，
/// 避免枚举对齐差异（PLAN §9.1 开头）。`build_epoch` 为 32 位截断版本
/// 时间戳，用于任务过期判定。
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuPlaneTask {
    /// 来源段起始下标（segment 数组）。
    pub segment_begin: u32,
    /// 来源段数量。
    pub segment_count: u32,
    /// 模板区间起始（模板表，PLAN §9.2）。
    pub template_begin: u32,
    /// 模板数量。
    pub template_count: u32,
    /// 表面族编号（0..=13，[`SurfaceFamily`](voxel::surface_ir::SurfaceFamily)
    /// 的 u32 标量编码）。
    pub family: u32,
    /// 族相关偏置后的层常数（与记录位段的 `layer_code` 一致）。
    pub layer_code: u32,
    /// 平面批次内顺序号（G3 前缀和稳定排序用，PLAN §9.4）。
    pub plane_order: u32,
    /// 构建纪元（32 位截断，任务过期判定）。
    pub build_epoch: u32,
}

/// 族段描述（PLAN §9.1、§9.3 G5 输出）：压紧后的矩形区间与可见 ID 区间。
///
/// `PartialEq, Eq` 供读回断言与确定性比对（纯数据 POD，派生不改布局）。
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuFamilySegment {
    /// 矩形区间起始（build rect buffer）。
    pub rect_begin: u32,
    /// 矩形数量。
    pub rect_count: u32,
    /// 可见 ID 区间起始。
    pub visible_begin: u32,
    /// 可见数量。
    pub visible_count: u32,
}

/// DrawIndirect 参数（PLAN §9.1、§10.1）：`vertex_pulling` + `instance` 间接绘制。
///
/// `PartialEq, Eq` 供读回断言与确定性比对（纯数据 POD，派生不改布局）。
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DrawIndirectArgs {
    /// 顶点数（固定 quad 展开后 = 矩形数 × 6）。
    pub vertex_count: u32,
    /// 实例数（可见矩形数）。
    pub instance_count: u32,
    /// 首顶点偏移。
    pub first_vertex: u32,
    /// 首实例偏移。
    pub first_instance: u32,
}

/// 构建状态/溢出诊断（PLAN §9.1、§9.2 状态缓冲）：GPU 回写，CPU 低频读取。
///
/// `PartialEq, Eq` 供读回断言与确定性比对（纯数据 POD，派生不改布局）。
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuBuildStatus {
    /// 本批矩形总数。
    pub rect_count: u32,
    /// 溢出标志（非 0 = 容量不足，拒绝提交，不裁剪几何——PLAN §9.3 G6）。
    pub overflow: u32,
    /// 冲突写入计数（重复单元检测，PLAN §8.1 调试纪律）。
    pub conflict_count: u32,
    /// 构建纪元（与任务一致，用于过期判定）。
    pub build_epoch: u32,
}

/// GPU 合并键表项（PLAN §9.2 key 表上传）。
///
/// [`voxel::surface_ir::codec::MergeKey`] 的 32B 薄包装（`MergeKey` 含枚举
/// 字段且未派生 Pod，不能直接 `cast_slice`）。`render_class` 显式 match 编码：
/// Opaque=0 / Masked=1 / Blend=2，**不依赖**枚举布局做 transmute。
/// `reserved` 恒 0（避免未初始化内存参与 GPU 侧比较/哈希）。
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuMergeKey {
    /// 材质号（0..=255）。
    pub material: u32,
    /// 渲染类（Opaque=0 / Masked=1 / Blend=2）。
    pub render_class: u32,
    /// 族内变体。
    pub family_variant: u32,
    /// 纹理映射模式。
    pub uv_mode: u32,
    /// 纹理上下文标志。
    pub uv_flags: u32,
    /// 几何标志。
    pub geometry_flags: u32,
    /// 采样标志。
    pub sample_flags: u32,
    /// 保留（恒 0）。
    pub reserved: u32,
}

impl From<voxel::surface_ir::codec::MergeKey> for GpuMergeKey {
    fn from(key: voxel::surface_ir::codec::MergeKey) -> Self {
        use voxel::surface_ir::codec::RenderClass;
        Self {
            material: u32::from(key.material),
            render_class: match key.render_class {
                RenderClass::Opaque => 0,
                RenderClass::Masked => 1,
                RenderClass::Blend => 2,
            },
            family_variant: u32::from(key.family_variant),
            uv_mode: u32::from(key.uv_mode),
            uv_flags: u32::from(key.uv_flags),
            geometry_flags: u32::from(key.geometry_flags),
            sample_flags: u32::from(key.sample_flags),
            reserved: 0,
        }
    }
}

/// GPU 模板实例（PLAN §9.2 模板源堆上传）。
///
/// [`voxel::surface_ir::TemplateInstance`] 的 32B 薄包装（原类型未派生
/// `#[repr(C)]`/Pod；本模块**不修改** voxel 侧类型）。字段级转换，位置
/// 展开为三个标量，避免 `[u16; 3]` 的对齐/打包差异。
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuTemplateInstance {
    /// 模板 ID。
    pub template_id: u32,
    /// 形状编号（0..=25）。
    pub shape: u32,
    /// 可见面掩码。
    pub visible_face_mask: u32,
    /// 区域局部体素坐标 X。
    pub position_x: u32,
    /// 区域局部体素坐标 Y。
    pub position_y: u32,
    /// 区域局部体素坐标 Z。
    pub position_z: u32,
    /// 批内合并键 ID。
    pub key: u32,
    /// 模板标志位。
    pub flags: u32,
}

impl From<voxel::surface_ir::TemplateInstance> for GpuTemplateInstance {
    fn from(t: voxel::surface_ir::TemplateInstance) -> Self {
        Self {
            template_id: u32::from(t.template_id),
            shape: u32::from(t.shape),
            visible_face_mask: u32::from(t.visible_face_mask),
            position_x: u32::from(t.position[0]),
            position_y: u32::from(t.position[1]),
            position_z: u32::from(t.position[2]),
            key: u32::from(t.key.0),
            flags: u32::from(t.flags),
        }
    }
}

/// GPU 平面任务计数（对齐 `stats/merge_count/merge_emit.wgsl` 的
/// `TaskCount { value: u32 }` uniform；4B，天然 4 字节对齐）。
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuTaskCount {
    /// 任务数。
    pub value: u32,
}

// ---------------------------------------------------------------------------
// 常量与枚举占位
// ---------------------------------------------------------------------------

/// 空合并键 ID 标记（网格未占据单元，G0 清空用）。
///
/// 对应 [`MergeKeyId::EMPTY`](voxel::surface_ir::codec::MergeKeyId::EMPTY) 的
/// 低 16 位（`u16::MAX`）。
pub const EMPTY_KEY: u32 = 0xFFFF;

/// MergeMode 选择（PLAN §9.3 G1 输出；Phase 4 切片只需常量占位，G1 实现在
/// 后续切片）。
pub const MERGE_MODE_RUN_MERGE: u32 = 0;
pub const MERGE_MODE_CANONICAL_GREEDY: u32 = 1;

// G1 按 density 阈值核定 mode（PLAN §9.3）：阈值与核定逻辑随 mesher 切片
// 落地，abi 只冻结 mode 编码。

/// 工作波次最大平面任务数（Workspace/Mesher 固定容量，不自动扩容）。
///
/// 面键网格/覆盖位图按每平面独立网格分配（容量 = `MAX_PLANE_TASKS ×
/// PLANE_CELL_COUNT` 个 u32），G0 清空按固定容量执行（expand.wgsl 无
/// task_count uniform binding，清空不依赖任务数）。WGSL 硬编码常量
/// `MAX_PLANE_TASKS` 必须与本值同步。单个 256³ 区域最多 ~140 个非空平面
/// （14 族 × 每族若干层），256 留足裕量。
pub const MAX_PLANE_TASKS: u32 = 256;

/// G1 每平面复杂度统计（对应 stats.wgsl 的 `PlaneStats`；读回测试用）。
///
/// `merge_mode` 编码与 [`MERGE_MODE_RUN_MERGE`] / [`MERGE_MODE_CANONICAL_GREEDY`]
/// 一致（0 = RunMerge / 1 = CanonicalGreedy）。
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuPlaneStats {
    /// 非空 cell 数（0..=65536）。
    pub density: u32,
    /// 行内极大段总数。
    pub run_count: u32,
    /// 行内段间材料切换次数。
    pub material_switches: u32,
    /// 本 plane 选定的合并模式（0 = RUN_MERGE / 1 = CANONICAL_GREEDY）。
    pub merge_mode: u32,
}

#[cfg(test)]
mod tests {
    use super::*;
    use voxel::surface_ir::codec::{MergeKey, MergeKeyId, RenderClass};
    use voxel::surface_ir::{SurfaceFamily, SurfaceRecord, TemplateInstance};

    /// 最小合法合并键（测试转换映射用）。
    fn sample_key() -> MergeKey {
        MergeKey {
            material: 0,
            render_class: RenderClass::Opaque,
            family_variant: 0,
            uv_mode: 0,
            uv_flags: 0,
            geometry_flags: 0,
            sample_flags: 0,
        }
    }

    /// 从 64 位值取出（已含偏移的）掩码字段。
    fn field(bits: u64, mask: u64, shift: u32) -> u64 {
        (bits & mask) >> shift
    }

    #[test]
    fn bit_layout_total_width_is_64() {
        assert_eq!(
            FAMILY_BITS
                + LAYER_CODE_BITS
                + ROW_BITS
                + START_BITS
                + WIDTH_MINUS_ONE_BITS
                + HEIGHT_MINUS_ONE_BITS
                + KEY_ID_BITS
                + RESERVED_BITS,
            64
        );
    }

    #[test]
    fn bit_layout_matches_codec_encode() {
        // 边界值记录：family=PosX(bias=0 → layer_code=128)、row/start/宽高/key 全非零。
        let record = SurfaceRecord {
            family: SurfaceFamily::PosX,
            layer: 128,
            row: 200,
            start: 100,
            width: 50,
            height: 1,
            key: MergeKeyId(1234),
        };
        let words = record.encode().expect("encode 失败");
        let bits = (words.lo as u64) | ((words.hi as u64) << 32);

        assert_eq!(
            field(bits, FAMILY_MASK, FAMILY_SHIFT) as u8,
            SurfaceFamily::PosX.as_u8()
        );
        assert_eq!(field(bits, LAYER_CODE_MASK, LAYER_CODE_SHIFT), 128);
        assert_eq!(field(bits, ROW_MASK, ROW_SHIFT), 200);
        assert_eq!(field(bits, START_MASK, START_SHIFT), 100);
        assert_eq!(
            field(bits, WIDTH_MINUS_ONE_MASK, WIDTH_MINUS_ONE_SHIFT) + 1,
            50
        );
        assert_eq!(
            field(bits, HEIGHT_MINUS_ONE_MASK, HEIGHT_MINUS_ONE_SHIFT) + 1,
            1
        );
        assert_eq!(field(bits, KEY_ID_MASK, KEY_ID_SHIFT), 1234);
        // 保留位必须为 0。
        assert_eq!(field(bits, RECORD_RESERVED_MASK, RESERVED_SHIFT), 0);

        // 高 16 位只含 key_id 与保留位，位段组在 64 位内的偏移正确。
        assert!(bits >> 62 == 0, "保留位被污染：{bits:#066b}");
    }

    #[test]
    fn plane_geometry_constants_are_correct() {
        assert_eq!(REGION_VOXELS, 256);
        assert_eq!(PLANE_CELL_COUNT, 256 * 256);
        assert_eq!(COVERAGE_WORDS, PLANE_CELL_COUNT / 32);
        assert_eq!(PLANE_KEY_COUNT, PLANE_CELL_COUNT);
        assert_eq!(PLANE_CELL_COUNT, 65_536);
        assert_eq!(COVERAGE_WORDS, 2_048);
    }

    #[test]
    fn pod_struct_sizes_are_expected() {
        assert_eq!(std::mem::size_of::<GpuSourceSegment>(), 16);
        assert_eq!(std::mem::size_of::<GpuPlaneTask>(), 32);
        assert_eq!(std::mem::size_of::<GpuFamilySegment>(), 16);
        assert_eq!(std::mem::size_of::<DrawIndirectArgs>(), 16);
        assert_eq!(std::mem::size_of::<GpuBuildStatus>(), 16);
        // 无内部填充：对齐均为 4。
        assert_eq!(std::mem::align_of::<GpuSourceSegment>(), 4);
        assert_eq!(std::mem::align_of::<GpuPlaneTask>(), 4);
        assert_eq!(std::mem::align_of::<GpuFamilySegment>(), 4);
        assert_eq!(std::mem::align_of::<DrawIndirectArgs>(), 4);
        assert_eq!(std::mem::align_of::<GpuBuildStatus>(), 4);
    }

    #[test]
    fn record_words_is_pod_and_castable() {
        let records = [
            RecordWords {
                lo: 0x1122_3344,
                hi: 0x5566_7788,
            },
            RecordWords::ZERO,
        ];
        // Pod 派生生效：可整块按字节切片上传。
        let bytes: &[u8] = bytemuck::cast_slice(&records);
        assert_eq!(bytes.len(), 16);
        // 取回后字段不变（round-trip 保真）。
        let back: &[RecordWords] = bytemuck::cast_slice(bytes);
        assert_eq!(back, &records);
    }

    #[test]
    fn empty_key_matches_merge_key_id_empty() {
        assert_eq!(EMPTY_KEY, MergeKeyId::EMPTY.0 as u32);
    }

    #[test]
    fn merge_mode_codes_are_stable() {
        // mode 编码是 ABI（G1 写、G2-G4 读），冻结后不得漂移。
        assert_eq!(MERGE_MODE_RUN_MERGE, 0);
        assert_eq!(MERGE_MODE_CANONICAL_GREEDY, 1);
    }

    #[test]
    fn gpu_merge_key_maps_fields_and_render_class() {
        let key = MergeKey {
            material: 7,
            render_class: RenderClass::Masked,
            family_variant: 3,
            uv_mode: 2,
            uv_flags: 0x1122,
            geometry_flags: 0x3344,
            sample_flags: 0x5566,
        };
        let gpu = GpuMergeKey::from(key);
        assert_eq!(gpu.material, 7);
        assert_eq!(gpu.render_class, 1);
        assert_eq!(gpu.family_variant, 3);
        assert_eq!(gpu.uv_mode, 2);
        assert_eq!(gpu.uv_flags, 0x1122);
        assert_eq!(gpu.geometry_flags, 0x3344);
        assert_eq!(gpu.sample_flags, 0x5566);
        assert_eq!(gpu.reserved, 0, "reserved 必须恒 0");
        // 三种 RenderClass 显式映射（Opaque=0 / Masked=1 / Blend=2）。
        let rc = |rc: RenderClass| {
            GpuMergeKey::from(MergeKey {
                render_class: rc,
                ..sample_key()
            })
            .render_class
        };
        assert_eq!(rc(RenderClass::Opaque), 0);
        assert_eq!(rc(RenderClass::Masked), 1);
        assert_eq!(rc(RenderClass::Blend), 2);
        assert_eq!(std::mem::size_of::<GpuMergeKey>(), 32);
        assert_eq!(std::mem::align_of::<GpuMergeKey>(), 4);
        // 8 字段全零的默认值也能当 key 表初始内容。
        assert_eq!(GpuMergeKey::default().reserved, 0);
    }

    #[test]
    fn gpu_template_instance_maps_fields() {
        let t = TemplateInstance {
            template_id: 9,
            shape: 12,
            visible_face_mask: 0b101010,
            position: [1, 2, 300],
            key: MergeKeyId(0xABCD),
            flags: 7,
        };
        let gpu = GpuTemplateInstance::from(t);
        assert_eq!(gpu.template_id, 9);
        assert_eq!(gpu.shape, 12);
        assert_eq!(gpu.visible_face_mask, 0b101010);
        assert_eq!(
            (gpu.position_x, gpu.position_y, gpu.position_z),
            (1, 2, 300)
        );
        assert_eq!(gpu.key, 0xABCD);
        assert_eq!(gpu.flags, 7);
        assert_eq!(std::mem::size_of::<GpuTemplateInstance>(), 32);
        assert_eq!(std::mem::align_of::<GpuTemplateInstance>(), 4);
    }

    #[test]
    fn gpu_task_count_is_4_bytes() {
        assert_eq!(std::mem::size_of::<GpuTaskCount>(), 4);
        assert_eq!(std::mem::align_of::<GpuTaskCount>(), 4);
        assert_eq!(GpuTaskCount { value: 42 }.value, 42);
    }

    #[test]
    fn region_blocks_axis_constants_match_profile8() {
        assert_eq!(REGION_BLOCKS_AXIS, 8);
        assert_eq!(REGION_COLUMN_BLOCK_MASK, 0xFF);
        assert_eq!(SOURCE_SEGMENT_FLAG_PACKED_PLANE, 1);
        assert_eq!(SOURCE_SEGMENT_FLAG_COLUMN_MASK_VALID, 2);
        // 全跨 = 低 8 位全置位。
        assert_eq!((1u32 << REGION_BLOCKS_AXIS) - 1, REGION_COLUMN_BLOCK_MASK);
        // 编译期断言保证轴长在 u32 掩码位宽内（const block 由编译器求值，
        // 改动常量破坏该契约会在编译期失败而非运行时；clippy 接受此写法）。
        const {
            assert!(REGION_BLOCKS_AXIS > 0 && REGION_BLOCKS_AXIS <= 32);
        }
    }

    #[test]
    fn gpu_source_segment_field_is_column_block_mask() {
        // 字段改名后尺寸/对齐 ABI 不变，且默认 flags=0。
        let seg = GpuSourceSegment {
            word_offset: 16,
            word_count: 8,
            column_block_mask: 0x70,
            flags: SOURCE_SEGMENT_FLAG_PACKED_PLANE | SOURCE_SEGMENT_FLAG_COLUMN_MASK_VALID,
        };
        assert_eq!(std::mem::size_of::<GpuSourceSegment>(), 16);
        assert_eq!(seg.column_block_mask, 0x70);
    }
}

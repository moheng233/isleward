//! CPU/WGSL 共享 POD ABI（PLAN §9.1）。
//!
//! 本模块是 GPU 侧 64 位记录与平面/区域几何常量的**唯一权威**：
//!
//! - 记录字直接复用 [`voxel::surface_ir::RecordWords`]（64 位 POD），
//!   `GpuRecord`/`GpuStripeRecord` 都是它的 `[u32; 2]` 视图，**不在本模块
//!   重复定义薄包装**。最终矩形不包含 `owner_block_id`；来源区块只在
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
pub const HEIGHT_MINUS_ONE_MASK: u64 = ((1u64 << HEIGHT_MINUS_ONE_BITS) - 1) << HEIGHT_MINUS_ONE_SHIFT;
pub const KEY_ID_MASK: u64 = ((1u64 << KEY_ID_BITS) - 1) << KEY_ID_SHIFT;
pub const RECORD_RESERVED_MASK: u64 = ((1u64 << RESERVED_BITS) - 1) << RESERVED_SHIFT;

// 位段总宽 == 64（与 codec.rs 的编译期断言等价）。
const _: () = assert!(
    FAMILY_BITS + LAYER_CODE_BITS + ROW_BITS + START_BITS
        + WIDTH_MINUS_ONE_BITS + HEIGHT_MINUS_ONE_BITS + KEY_ID_BITS + RESERVED_BITS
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
const _: () = assert!(PLANE_CELL_COUNT.is_multiple_of(32), "覆盖位图必须按 32 cell/字对齐");
const _: () = assert!(REGION_VOXELS.is_power_of_two(), "区域轴长必须为 2 的幂");

// ---------------------------------------------------------------------------
// PLAN §9.1 POD 结构
// ---------------------------------------------------------------------------

/// 条带源段描述（PLAN §9.1）：引用条带源堆内的连续记录区间。
///
/// `owner_block_id` 只在展开/调试阶段使用——最终矩形不包含来源区块所有权
/// （PLAN §1.3 核心规则）。
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuSourceSegment {
    /// 源堆内起始记录字偏移（`RecordWords` 为单位）。
    pub word_offset: u32,
    /// 段内记录字数。
    pub word_count: u32,
    /// 来源区块 ID（调试/展开期用，最终矩形不含）。
    pub owner_block_id: u32,
    /// 段标志位（保留，后续切片定义）。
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
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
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
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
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
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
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

#[cfg(test)]
mod tests {
    use super::*;
    use voxel::surface_ir::codec::MergeKeyId;
    use voxel::surface_ir::{SurfaceFamily, SurfaceRecord};

    /// 从 64 位值取出（已含偏移的）掩码字段。
    fn field(bits: u64, mask: u64, shift: u32) -> u64 {
        (bits & mask) >> shift
    }

    #[test]
    fn bit_layout_total_width_is_64() {
        assert_eq!(
            FAMILY_BITS + LAYER_CODE_BITS + ROW_BITS + START_BITS
                + WIDTH_MINUS_ONE_BITS + HEIGHT_MINUS_ONE_BITS + KEY_ID_BITS + RESERVED_BITS,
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
        assert_eq!(field(bits, WIDTH_MINUS_ONE_MASK, WIDTH_MINUS_ONE_SHIFT) + 1, 50);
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
            RecordWords { lo: 0x1122_3344, hi: 0x5566_7788 },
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
}

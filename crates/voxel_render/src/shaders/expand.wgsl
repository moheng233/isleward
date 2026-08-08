// ============================================================================
// expand.wgsl —— G0：清空 + 条带展开（接口骨架）
//
// PLAN §9.3 G0 契约：
//   输入：完整 PlaneTask、条带源段、key 表
//   输出：面键网格（plane_keys）、占用位图（coverage_words）
//   必须保证：工作区先清空；区块边界不参与合并
//
// 本文件为接口骨架，完整展开逻辑（条带源堆 → 面键网格 → key_id）在
// mesher 切片落地。数值常量均硬编码并标注对应 gpu::abi 来源
// （WGSL 不能跨语言 import Rust 常量）。
// ============================================================================

// 常量（对应 gpu::abi::<NAME>，任何改动必须与 abi.rs 同步）
const REGION_VOXELS: u32 = 256u; // 对应 gpu::abi::REGION_VOXELS
const PLANE_CELL_COUNT: u32 = 65536u; // 对应 gpu::abi::PLANE_CELL_COUNT（256*256）
const PLANE_KEY_COUNT: u32 = 65536u; // 对应 gpu::abi::PLANE_KEY_COUNT（= PLANE_CELL_COUNT）
const COVERAGE_WORDS: u32 = 2048u; // 对应 gpu::abi::COVERAGE_WORDS（65536/32）
const EMPTY_KEY: u32 = 0xFFFFu; // 对应 gpu::abi::EMPTY_KEY

// 区域平面任务描述（对应 gpu::abi::GpuPlaneTask，8 字段顺序一致）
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

// 条带源段描述（对应 gpu::abi::GpuSourceSegment，4 字段顺序一致）
struct SourceSegment {
    word_offset: u32,
    word_count: u32,
    column_block_mask: u32, // 沿 plane column/u 轴的区块覆盖掩码（低 REGION_BLOCKS_AXIS=8 位有效）
    flags: u32,
};

// 64 位记录字（对应 gpu::abi::RecordWords 的 lo/hi 视图，布局同
// voxel::surface_ir::RecordWords）
struct RecordWords {
    lo: u32,
    hi: u32,
};

// 构建状态/溢出诊断（对应 gpu::abi::GpuBuildStatus，4 字段顺序一致）
struct BuildStatus {
    rect_count: u32,
    overflow: u32,
    conflict_count: u32,
    build_epoch: u32,
};

@group(0) @binding(0) var<storage, read> plane_tasks: array<PlaneTask>;
@group(0) @binding(1) var<storage, read> source_segments: array<SourceSegment>;
@group(0) @binding(2) var<storage, read> source_records: array<RecordWords>;
@group(0) @binding(3) var<storage, read_write> plane_keys: array<u32>;
// 覆盖位图用 atomic 表达清空竞态规避（PLAN §9.3 G0 注释）
@group(0) @binding(4) var<storage, read_write> coverage_words: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> build_status: array<BuildStatus>;

// G0：清空面键网格与占用位图（cell 粒度，workgroup_size(64)）。
//
// 已知竞态：多个 invocation 可能同时 atomicStore 同一覆盖字。实际 mesher
// 切片需固定单写者映射（PLAN §9.3 注释），本骨架复用 PLAN 示意以冻结接口。
@compute @workgroup_size(64)
fn g0(@builtin(global_invocation_id) id: vec3<u32>) {
    let cell = id.x;
    if (cell >= PLANE_CELL_COUNT) {
        return;
    }
    plane_keys[cell] = EMPTY_KEY;
    if ((cell & 31u) == 0u) {
        atomicStore(&coverage_words[cell >> 5u], 0u);
    }
}

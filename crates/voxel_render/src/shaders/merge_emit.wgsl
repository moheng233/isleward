// ============================================================================
// merge_emit.wgsl —— G4：RunMerge 发射（写确定地址的最终矩形）（接口骨架）
//
// PLAN §9.3 G4 契约：
//   输入：面键网格（plane_keys）、merge mode（plane_stats）、
//         prefix offsets（G3 前缀和输出，每 plane 起始偏移）
//   输出：build rect buffer（build_rects）
//   必须保证：重放 G2 的同一合并逻辑，写确定地址
//
// 本文件为接口骨架，G4 发射逻辑在 mesher 切片落地。
// 数值常量均硬编码并标注对应 gpu::abi 来源。
// ============================================================================

// 常量（对应 gpu::abi::<NAME>，任何改动必须与 abi.rs 同步）
const PLANE_CELL_COUNT: u32 = 65536u; // 对应 gpu::abi::PLANE_CELL_COUNT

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

// G1 输出统计（同 stats.wgsl / merge_count.wgsl 的字段布局）
struct PlaneStats {
    density: u32,
    run_count: u32,
    material_switches: u32,
    merge_mode: u32,
};

// 64 位记录字（对应 gpu::abi::RecordWords 的 lo/hi 视图）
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

// 任务数量 uniform（同 stats.wgsl 的 TaskCount 布局）
struct TaskCount {
    value: u32,
};

@group(0) @binding(0) var<storage, read> plane_tasks: array<PlaneTask>;
@group(0) @binding(1) var<storage, read> plane_keys: array<u32>;
@group(0) @binding(2) var<storage, read> plane_stats: array<PlaneStats>;
@group(0) @binding(3) var<storage, read> prefix_offsets: array<u32>;
@group(0) @binding(4) var<storage, read_write> build_rects: array<RecordWords>;
@group(0) @binding(5) var<storage, read_write> build_status: array<BuildStatus>;
@group(0) @binding(6) var<uniform> task_count: TaskCount;

// G4：按 plane 串行发射（workgroup_size(1)，与 G2 计数粒度一致）。
// PLAN §9.4 RunMerge 首版"一个 workgroup 处理一个 plane"更易锁定正确性，
// 后续若按 tile 分片 + prefix sum 合并边界段再做并行化。
@compute @workgroup_size(1)
fn g4(@builtin(global_invocation_id) id: vec3<u32>) {
    let plane = id.x;
    if (plane >= task_count.value) {
        return;
    }
    // TODO(G4): 重放 G2 同一合并逻辑，写确定地址
    // （build_rects[prefix_offsets[plane] + i]，PLAN §9.3 G4）。
    // 本轮骨架只占位以冻结 binding；完整发射在 mesher 切片落地。
}

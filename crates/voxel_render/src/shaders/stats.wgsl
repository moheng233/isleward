// ============================================================================
// stats.wgsl —— G1：复杂度统计 + MergeMode 选择（接口骨架）
//
// PLAN §9.3 G1 契约：
//   输入：面键网格（plane_keys）
//   输出：密度、行程数、材料切换数、merge mode（plane_stats）
//   必须保证：选择结果确定并写入 plane descriptor
//
// 本文件为接口骨架，G1 统计扫描与 mode 核定（按 density 阈值）在
// mesher 切片落地。数值常量均硬编码并标注对应 gpu::abi 来源。
// ============================================================================

// 常量（对应 gpu::abi::<NAME>，任何改动必须与 abi.rs 同步）
const PLANE_CELL_COUNT: u32 = 65536u; // 对应 gpu::abi::PLANE_CELL_COUNT
const MERGE_MODE_RUN_MERGE: u32 = 0u; // 对应 gpu::abi::MERGE_MODE_RUN_MERGE
const MERGE_MODE_CANONICAL_GREEDY: u32 = 1u; // 对应 gpu::abi::MERGE_MODE_CANONICAL_GREEDY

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

// 构建状态/溢出诊断（对应 gpu::abi::GpuBuildStatus，4 字段顺序一致）
struct BuildStatus {
    rect_count: u32,
    overflow: u32,
    conflict_count: u32,
    build_epoch: u32,
};

// G1 输出：每 plane 复杂度统计（PLAN §9.3 G1）
struct PlaneStats {
    density: u32,
    run_count: u32,
    material_switches: u32,
    // 0=RUN_MERGE / 1=CANONICAL_GREEDY（对应 gpu::abi::MERGE_MODE_*）
    merge_mode: u32,
};

// 任务数量 uniform（mesher 切片上传真实值；本骨架以 uniform 形式冻结最终 ABI）
struct TaskCount {
    value: u32,
};

@group(0) @binding(0) var<storage, read> plane_keys: array<u32>;
@group(0) @binding(1) var<storage, read_write> plane_stats: array<PlaneStats>;
@group(0) @binding(2) var<storage, read_write> build_status: array<BuildStatus>;
@group(0) @binding(3) var<uniform> task_count: TaskCount;

// G1：按 plane 串行统计（workgroup_size(1)，PLAN §9.4 CanonicalGreedy 首版策略）。
@compute @workgroup_size(1)
fn g1(@builtin(global_invocation_id) id: vec3<u32>) {
    let plane = id.x;
    if (plane >= task_count.value) {
        return;
    }
    // 骨架：占位统计 0/0/0 + RUN_MERGE。
    // G1 mode 核定按 density 阈值（PLAN §9.3），mesher 切片实现。
    plane_stats[plane] = PlaneStats(0u, 0u, 0u, MERGE_MODE_RUN_MERGE);
}

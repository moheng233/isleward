// ============================================================================
// merge_count.wgsl —— G2：RunMerge 计数（只计数，不写最终记录）（接口骨架）
//
// PLAN §9.3 G2 契约：
//   输入：面键网格（plane_keys）、merge mode（plane_stats）
//   输出：每 plane 矩形数量（plane_rect_counts）
//   必须保证：只计数，不写最终记录；顺序规则固定
//
// 本文件为接口骨架，RunMerge 实际计数逻辑（按 mode 扫描面键网格）在
// mesher 切片落地。数值常量均硬编码并标注对应 gpu::abi 来源。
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

// G1 输出统计（对应 gpu::abi 的 PlaneStats 概念；WGSL 不能跨文件 import，
// 本文件按与 stats.wgsl 相同的字段布局重声明）
struct PlaneStats {
    density: u32,
    run_count: u32,
    material_switches: u32,
    merge_mode: u32,
};

// 任务数量 uniform（同 stats.wgsl 的 TaskCount 布局）
struct TaskCount {
    value: u32,
};

@group(0) @binding(0) var<storage, read> plane_tasks: array<PlaneTask>;
@group(0) @binding(1) var<storage, read> plane_keys: array<u32>;
@group(0) @binding(2) var<storage, read> plane_stats: array<PlaneStats>;
@group(0) @binding(3) var<storage, read_write> plane_rect_counts: array<u32>;
@group(0) @binding(4) var<uniform> task_count: TaskCount;

// G2：按 plane 串行计数（workgroup_size(1)，与 G4 发射粒度一致，一个
// workgroup 处理一个 plane，PLAN §9.4 RunMerge 首版策略）。
@compute @workgroup_size(1)
fn g2(@builtin(global_invocation_id) id: vec3<u32>) {
    let plane = id.x;
    if (plane >= task_count.value) {
        return;
    }
    // 骨架：只计数不写最终记录（PLAN §9.3 G2）。
    // 实际 RunMerge 计数在 mesher 切片落地。
    plane_rect_counts[plane] = 0u;
}

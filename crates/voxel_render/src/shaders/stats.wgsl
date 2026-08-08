// ============================================================================
// stats.wgsl —— G1：复杂度统计 + MergeMode 选择
//
// PLAN §9.3 G1 契约：
//   输入：面键网格（plane_keys）
//   输出：密度、行程数、材料切换数、merge mode（plane_stats）
//   必须保证：选择结果确定并写入 plane descriptor
//
// 统计语义（本切片自定义，供后续 mode 核定使用）：
//   - density：非空 cell 数（0..=65536）；
//   - run_count：行内极大段数（同 key 连续段，按 (row, column) 升序扫）；
//   - material_switches：行内段间 key 变化次数（每行首个非空段计一次
//     切换，段间 key 变化各计一次；统计行内复杂度）；
//   - merge_mode：首版恒 `MERGE_MODE_RUN_MERGE`（Phase 4 退出条件只要求
//     RunMerge 覆盖等价；CanonicalGreedy GPU 路径留 Phase 5）。
//
// plane_keys 为每平面独立网格（偏移 = plane * PLANE_CELL_COUNT），
// 一个 workgroup 处理一个 plane（workgroup_size(1)，PLAN §9.4 首版策略）。
// 数值常量均硬编码并标注对应 gpu::abi 来源。
// ============================================================================

// 常量（对应 gpu::abi::<NAME>，任何改动必须与 abi.rs 同步）
const REGION_VOXELS: u32 = 256u; // 对应 gpu::abi::REGION_VOXELS
const PLANE_CELL_COUNT: u32 = 65536u; // 对应 gpu::abi::PLANE_CELL_COUNT
const EMPTY_KEY: u32 = 0xFFFFu; // 对应 gpu::abi::EMPTY_KEY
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
    let base = plane * PLANE_CELL_COUNT;
    var density = 0u;
    var run_count = 0u;
    var material_switches = 0u;
    for (var row = 0u; row < REGION_VOXELS; row++) {
        // 行内上一段 key（行首初始 EMPTY：首个非空段计一次切换）。
        var prev_key = EMPTY_KEY;
        var col = 0u;
        while (col < REGION_VOXELS) {
            let key = plane_keys[base + row * REGION_VOXELS + col];
            if (key == EMPTY_KEY) {
                col += 1u;
                continue;
            }
            density += 1u;
            // 行内极大段：同 key 贪婪右扩（RunMerge 语义第一步）。
            var width = 1u;
            while (col + width < REGION_VOXELS && plane_keys[base + row * REGION_VOXELS + col + width] == key) {
                width += 1u;
            }
            if (prev_key != key) {
                material_switches += 1u;
            }
            run_count += 1u;
            prev_key = key;
            col += width;
        }
    }
    // 首版恒选 RunMerge（PLAN §9.3 G1 首版策略；density 阈值核定留 Phase 5）。
    plane_stats[plane] = PlaneStats(density, run_count, material_switches, MERGE_MODE_RUN_MERGE);
}

// ============================================================================
// merge_count.wgsl —— G2：RunMerge 计数（只计数，不写最终记录）
//
// PLAN §9.3 G2 契约：
//   输入：面键网格（plane_keys）、merge mode（plane_stats）
//   输出：每 plane 矩形数量（plane_rect_counts）
//   必须保证：只计数，不写最终记录；顺序规则固定
//
// ## RunMerge 精确语义（与 CPU `voxel::surface_ir::merge::run_merge` 逐条
//    复刻，PLAN §8.2）
//
// 1. 行内极大段：每行按 column 升序扫，EMPTY 跳过，同 key 贪婪右扩成段
//    `(row, start, width, key)`；
// 2. 纵向合并四条件全满足才吞并：`last.key == key && last.start == start &&
//    last.width == width && last.row + last.height == row`，满足则 height += 1。
//
// CPU 实现先把段按 `(start, key, width, row)` 排序再扫描合并。本实现用
// **逐行扫描 + 上一行段表** 复刻同一语义（避免显式排序；确定性不受调度
// 影响）：
//   - 段 `(row, start, width, key)` 能被纵向合并 ⟺ 上一行 `row-1` 存在
//     同 `(start, key, width)` 的段（同 `(start,key,width)` 组的段按 row
//     升序，CPU 排序后组内相邻扫描；`last.row + last.height == row` 等价于
//     "矩形上一行恰好有该段"，即上一行有同键段）。
//   - 上一行段表用 workgroup 本地数组（每行最多 256 段：256 个 cell 每
//     cell 一段），固定大小 256 无越界。
//
// 平面网格为每平面独立（偏移 = plane * PLANE_CELL_COUNT）。一个 workgroup
// 处理一个 plane（workgroup_size(1)）。
// ============================================================================

// 常量（对应 gpu::abi::<NAME>，任何改动必须与 abi.rs 同步）
const REGION_VOXELS: u32 = 256u; // 对应 gpu::abi::REGION_VOXELS
const PLANE_CELL_COUNT: u32 = 65536u; // 对应 gpu::abi::PLANE_CELL_COUNT
const EMPTY_KEY: u32 = 0xFFFFu; // 对应 gpu::abi::EMPTY_KEY
const MERGE_MODE_RUN_MERGE: u32 = 0u; // 对应 gpu::abi::MERGE_MODE_RUN_MERGE
// 单行段数上界：256 个 cell 每 cell 一段（行内极大段 ≥ 1 cell）。
const MAX_ROW_SEGMENTS: u32 = 256u;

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

// 上一行段表（workgroup_size(1)：每个 workgroup 恰好一个 invocation 使用）。
var<workgroup> prev_start: array<u32, 256>;
var<workgroup> prev_key: array<u32, 256>;
var<workgroup> prev_width: array<u32, 256>;
var<workgroup> this_start: array<u32, 256>;
var<workgroup> this_key: array<u32, 256>;
var<workgroup> this_width: array<u32, 256>;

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
    // 本切片只实现 RunMerge（G1 首版恒选）；其他 mode 留 Phase 5，计数 0。
    if (plane_stats[plane].merge_mode != MERGE_MODE_RUN_MERGE) {
        plane_rect_counts[plane] = 0u;
        return;
    }
    let base = plane * PLANE_CELL_COUNT;
    var prev_rows = 0u;
    var count = 0u;
    for (var row = 0u; row < REGION_VOXELS; row++) {
        var this_rows = 0u;
        var col = 0u;
        while (col < REGION_VOXELS) {
            let key = plane_keys[base + row * REGION_VOXELS + col];
            if (key == EMPTY_KEY) {
                col += 1u;
                continue;
            }
            let start = col;
            // 行内极大段（RunMerge 语义第 1 步）。
            var width = 1u;
            while (col + width < REGION_VOXELS && plane_keys[base + row * REGION_VOXELS + col + width] == key) {
                width += 1u;
            }
            // 纵向合并判定：上一行是否有同 (start, key, width) 段。
            // 有 → 并入既有矩形，不产生新矩形；无 → 新矩形计数 +1。
            var merged = false;
            for (var i = 0u; i < prev_rows; i++) {
                if (prev_start[i] == start && prev_key[i] == key && prev_width[i] == width) {
                    merged = true;
                    break;
                }
            }
            if (!merged) {
                count += 1u;
            }
            // 登记本行段（无论是否合并，下一行都以此判定连续性）。
            // 数学上界保证 this_rows ≤ 256 ≤ 数组容量，不越界。
            this_start[this_rows] = start;
            this_key[this_rows] = key;
            this_width[this_rows] = width;
            this_rows += 1u;
            col = start + width;
        }
        // 行交换：本行段表 → 上一行段表。
        for (var i = 0u; i < this_rows; i++) {
            prev_start[i] = this_start[i];
            prev_key[i] = this_key[i];
            prev_width[i] = this_width[i];
        }
        prev_rows = this_rows;
    }
    plane_rect_counts[plane] = count;
}

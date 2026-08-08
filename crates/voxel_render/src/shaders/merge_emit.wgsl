// ============================================================================
// merge_emit.wgsl —— G4：RunMerge 发射（写确定地址的最终矩形）
//
// PLAN §9.3 G4 契约：
//   输入：面键网格（plane_keys）、merge mode（plane_stats）、
//         prefix offsets（G3 前缀和输出，每 plane 起始偏移）
//   输出：build rect buffer（build_rects）
//   必须保证：重放 G2 的同一合并逻辑，写确定地址
//
// ## 与 G2 的一致性（两遍同一逻辑）
//
// G4 重放 G2 的逐行扫描 + 上一行段表算法（完全相同判定），因此
// G4 写出的矩形数 == G2 计出的矩形数 == `plane_rect_counts[plane]`，
// 输出区间 `[prefix_offsets[plane], prefix_offsets[plane] + count)` 不重叠
// （G3 前缀和保证）。**不**使用竞争式原子追加决定顺序。
//
// ## 输出顺序 = (row, start) 升序
//
// 外层 row、内层 column 升序扫描；新矩形按出现顺序写入 `write_pos`。
// 同 start 的矩形按 row 严格递增（同 start 同 row 只有一个段），跨 start
// 的同 row 矩形按 start 升序，因此写入顺序恰为 (row, start) 升序——与
// CPU `run_merge` 第三步 `sort_by_key(|r| (r.row, r.start))` 一致。
// 纵向合并时对既有矩形 `build_rects[merge_pos]` 就地 height += 1（单
// invocation 独占，无并发）。
//
// ## 溢出保护
//
// G3 已比较总矩形数 vs build_rects 容量并置 `build_status[0].overflow`。
// G4 检查 overflow 非 0 则直接返回（不写 build_rects），**不写越界、
// 不裁剪几何**（PLAN §9.3 G6 / §16.1）。
//
// 平面网格为每平面独立（偏移 = plane * PLANE_CELL_COUNT）。一个 workgroup
// 处理一个 plane（workgroup_size(1)）。
// ============================================================================

// 常量（对应 gpu::abi::<NAME>，任何改动必须与 abi.rs 同步）
const REGION_VOXELS: u32 = 256u; // 对应 gpu::abi::REGION_VOXELS
const PLANE_CELL_COUNT: u32 = 65536u; // 对应 gpu::abi::PLANE_CELL_COUNT
const EMPTY_KEY: u32 = 0xFFFFu; // 对应 gpu::abi::EMPTY_KEY
const MERGE_MODE_RUN_MERGE: u32 = 0u; // 对应 gpu::abi::MERGE_MODE_RUN_MERGE
// 单行段数上界（与 merge_count.wgsl 一致）：256 个 cell 每 cell 一段。
const MAX_ROW_SEGMENTS: u32 = 256u;

// 64 位记录位段偏移（对应 gpu::abi::*_SHIFT；lo 含位 0..32，hi 含位 32..64）。
// 编码（对应 `voxel::surface_ir::codec::SurfaceRecord::encode`）：
//   lo = family | (layer_code << 4) | (row << 14) | (start << 22) | ((w-1) << 30)
//   hi = ((w-1) >> 2) | ((h-1) << 6) | (key_id << 14)     （w-1 高 2 位在 hi 位 0..2）
const LAYER_CODE_SHIFT: u32 = 4u;
const ROW_SHIFT: u32 = 14u;
const START_SHIFT: u32 = 22u;
const WIDTH_MINUS_ONE_SHIFT: u32 = 30u;
const HEIGHT_MINUS_ONE_SHIFT: u32 = 38u; // hi 位 38-32=6
const KEY_ID_SHIFT: u32 = 46u; // hi 位 46-32=14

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

// 上一行段表（workgroup_size(1)：每个 workgroup 恰好一个 invocation 使用）。
// `pos` = 该段所属矩形在 build_rects 中的下标（合并时就地更新高度）。
var<workgroup> prev_start: array<u32, 256>;
var<workgroup> prev_key: array<u32, 256>;
var<workgroup> prev_width: array<u32, 256>;
var<workgroup> prev_pos: array<u32, 256>;
var<workgroup> this_start: array<u32, 256>;
var<workgroup> this_key: array<u32, 256>;
var<workgroup> this_width: array<u32, 256>;
var<workgroup> this_pos: array<u32, 256>;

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
    // 本切片只实现 RunMerge（G1 首版恒选）；其他 mode 留 Phase 5。
    if (plane_stats[plane].merge_mode != MERGE_MODE_RUN_MERGE) {
        return;
    }
    // 溢出保护：容量不足拒绝提交，不写越界、不裁剪几何。
    if (build_status[0].overflow != 0u) {
        return;
    }
    let task = plane_tasks[plane];
    let family = task.family;
    let layer_code = task.layer_code;
    let base = plane * PLANE_CELL_COUNT;
    var write_pos = prefix_offsets[plane];
    var prev_rows = 0u;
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
            // 行内极大段（RunMerge 语义第 1 步，与 G2 相同）。
            var width = 1u;
            while (col + width < REGION_VOXELS && plane_keys[base + row * REGION_VOXELS + col + width] == key) {
                width += 1u;
            }
            // 纵向合并判定（与 G2 相同）：上一行是否有同 (start, key, width) 段。
            var merged = false;
            var merge_pos = 0u;
            for (var i = 0u; i < prev_rows; i++) {
                if (prev_start[i] == start && prev_key[i] == key && prev_width[i] == width) {
                    merged = true;
                    merge_pos = prev_pos[i];
                    break;
                }
            }
            if (merged) {
                // 四条件满足：height += 1（就地更新既有矩形的高度位段）。
                let words = build_rects[merge_pos];
                let height_m1 = ((words.hi >> (HEIGHT_MINUS_ONE_SHIFT - 32u)) & 0xFFu) + 1u;
                let hi = (words.hi & ~(0xFFu << (HEIGHT_MINUS_ONE_SHIFT - 32u))) | (height_m1 << (HEIGHT_MINUS_ONE_SHIFT - 32u));
                build_rects[merge_pos] = RecordWords(words.lo, hi);
                // 本行段所属矩形 = 被合并的既有矩形。
                this_pos[this_rows] = merge_pos;
            } else {
                // 新矩形：写确定地址（(row, start) 升序）。
                let w_m1 = width - 1u;
                let lo = family | (layer_code << LAYER_CODE_SHIFT) | (row << ROW_SHIFT)
                    | (start << START_SHIFT) | (w_m1 << WIDTH_MINUS_ONE_SHIFT);
                // height = 1（高度位段 = 0）；width 高 2 位在 hi 位 0..2；
                // key_id 在 64 位视角偏移 46（KEY_ID_SHIFT），落在 hi 的
                // 46-32=14 位——u32 移位量必须 < 32。
                let hi = (w_m1 >> 2u) | (key << (KEY_ID_SHIFT - 32u));
                build_rects[write_pos] = RecordWords(lo, hi);
                // 登记本行段所属矩形下标（供下一行合并时就地更新）。
                this_pos[this_rows] = write_pos;
                write_pos += 1u;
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
            prev_pos[i] = this_pos[i];
        }
        prev_rows = this_rows;
    }
}

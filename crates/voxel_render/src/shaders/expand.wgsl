// ============================================================================
// expand.wgsl —— G0：清空 + 条带展开
//
// PLAN §9.3 G0 契约：
//   输入：完整 PlaneTask、条带源段、key 表
//   输出：面键网格（plane_keys）、占用位图（coverage_words）
//   必须保证：工作区先清空；区块边界不参与合并
//
// 本文件含两个 compute 入口（naga 支持同模块多入口）：
//   - g0_clear  ：清空全部工作波次的面键网格/覆盖位图与构建状态
//   - g0_expand ：展开条带源段 → 面键网格 + 覆盖位图
// 数值常量均硬编码并标注对应 gpu::abi 来源（WGSL 不能跨语言 import）。
//
// ## 工作区布局（与 gpu::workspace 对应）
//
// 面键网格与覆盖位图是 **每平面独立** 的固定容量网格：plane p 的网格
// 起始偏移 = p * PLANE_CELL_COUNT（coverage 同理 * COVERAGE_WORDS）。
// 容量 = gpu::abi::MAX_PLANE_TASKS（256），g0_clear 按固定容量清空，
// 不依赖任务计数（expand.wgsl 无 task_count uniform binding，布局已冻结）。
//
// ## G0 竞态修复（PLAN §9.3 注释遗留问题）
//
// 旧骨架按 cell 粒度清空，多个 invocation 可能同时 atomicStore 同一覆盖
// 字。本实现固定单写者映射：**每个 (plane, word) 恰好一个 invocation**
// 负责清空（invocation `w` 负责所有 plane 的第 `w` 个覆盖字与对应 32 个
// 键），无并发写。展开阶段平面网格区域互不重叠，coverage 置位用
// atomicOr、键写入用 atomicCompareExchangeWeak 保首写（冲突只累计
// conflict_count，不后写覆盖，等价 CPU `PlaneGrid::set_cell_unchecked`）。
//
// ## build_status 的原子视图
//
// G0 把 build_status 当作 `array<atomic<u32>>` 访问（同一 storage buffer
// 的 16B 物理布局 = 一个 GpuBuildStatus 的 4 个 u32 字段）：
//   [0] rect_count / [1] overflow / [2] conflict_count / [3] build_epoch
// G3/G5/G6 以 `array<BuildStatus>` struct 视图读写同一 buffer。
// ============================================================================

// 常量（对应 gpu::abi::<NAME>，任何改动必须与 abi.rs 同步）
const REGION_VOXELS: u32 = 256u; // 对应 gpu::abi::REGION_VOXELS
const PLANE_CELL_COUNT: u32 = 65536u; // 对应 gpu::abi::PLANE_CELL_COUNT（256*256）
const PLANE_KEY_COUNT: u32 = 65536u; // 对应 gpu::abi::PLANE_KEY_COUNT（= PLANE_CELL_COUNT）
const COVERAGE_WORDS: u32 = 2048u; // 对应 gpu::abi::COVERAGE_WORDS（65536/32）
const EMPTY_KEY: u32 = 0xFFFFu; // 对应 gpu::abi::EMPTY_KEY
const MAX_PLANE_TASKS: u32 = 256u; // 对应 gpu::abi::MAX_PLANE_TASKS

// 64 位记录位段偏移（对应 gpu::abi::*_SHIFT，与 voxel::surface_ir::codec
// 的 encode/decode 一致；lo 含位 0..32，hi 含位 32..64）
const FAMILY_SHIFT: u32 = 0u;
const LAYER_CODE_SHIFT: u32 = 4u;
const ROW_SHIFT: u32 = 14u;
const START_SHIFT: u32 = 22u;
const WIDTH_MINUS_ONE_SHIFT: u32 = 30u;
const HEIGHT_MINUS_ONE_SHIFT: u32 = 38u;
const KEY_ID_SHIFT: u32 = 46u;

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

@group(0) @binding(0) var<storage, read> plane_tasks: array<PlaneTask>;
@group(0) @binding(1) var<storage, read> source_segments: array<SourceSegment>;
@group(0) @binding(2) var<storage, read> source_records: array<RecordWords>;
// 面键网格：原子比较保首写（物理仍是 u32 数组，与 G1/G2/G4 的普通读视图共用）。
@group(0) @binding(3) var<storage, read_write> plane_keys: array<atomic<u32>>;
// 覆盖位图：LSB-first（字索引 cell>>5、位 cell&31，与 gpu::abi 注释一致）。
@group(0) @binding(4) var<storage, read_write> coverage_words: array<atomic<u32>>;
// 构建状态（G0 原子视图：array<atomic<u32>>，物理 16B = 一个 GpuBuildStatus）。
@group(0) @binding(5) var<storage, read_write> build_status: array<atomic<u32>>;

// G0 清空：每个 invocation 固定负责一个覆盖字 `w`，循环清空全部
// MAX_PLANE_TASKS 个平面在该字的 32 个键与 1 个覆盖字（固定单写者，
// 无并发写同一地址）。invocation `w == 0` 同时重置构建状态
// （rect_count/overflow/conflict_count；build_epoch 由 g0_expand 写）。
@compute @workgroup_size(64)
fn g0_clear(@builtin(global_invocation_id) id: vec3<u32>) {
    let w = id.x;
    if (w >= COVERAGE_WORDS) {
        return;
    }
    for (var p = 0u; p < MAX_PLANE_TASKS; p++) {
        let key_base = p * PLANE_CELL_COUNT + w * 32u;
        let coverage_base = p * COVERAGE_WORDS + w;
        atomicStore(&coverage_words[coverage_base], 0u);
        for (var c = 0u; c < 32u; c++) {
            atomicStore(&plane_keys[key_base + c], EMPTY_KEY);
        }
    }
    // 单写者重置构建状态（每个 dispatch 只有 w == 0 的 invocation 写）。
    if (w == 0u) {
        atomicStore(&build_status[0], 0u); // rect_count
        atomicStore(&build_status[1], 0u); // overflow
        atomicStore(&build_status[2], 0u); // conflict_count
    }
}

// G0 展开：一个 workgroup 处理一个 plane（dispatch = 实际任务数）。
// 逐段解析打包平面段（header 行数 + 行表项 + 记录池，布局见
// cpu::cache::pack_plane_segment），校验 family/layer_code/row/height/key
// 与任务一致，逐 cell 用 CAS 保首写（等价 CPU `expand_plane` 的
// `set_cell_unchecked`：重复写入保留首写并累计冲突）。
@compute @workgroup_size(1)
fn g0_expand(@builtin(global_invocation_id) id: vec3<u32>) {
    let plane = id.x;
    let task = plane_tasks[plane];
    // 构建纪元：同一批次所有任务共享 build_epoch，plane 0 为全局单写者。
    if (plane == 0u) {
        atomicStore(&build_status[3], task.build_epoch);
    }
    let key_base = plane * PLANE_CELL_COUNT;
    let coverage_base = plane * COVERAGE_WORDS;
    for (var s = 0u; s < task.segment_count; s++) {
        let seg = source_segments[task.segment_begin + s];
        let base = seg.word_offset;
        if (seg.word_count < 1u) {
            // 防御：空段（无 header）计冲突，不静默忽略。
            atomicAdd(&build_status[2], 1u);
            continue;
        }
        let header = source_records[base];
        let row_count = header.lo & 0xFFFFu;
        // 行表区间 [1, 1+N)（lo 恒 0，与 pack_plane_segment 一致）。
        let table_end = 1u + row_count;
        if (table_end > seg.word_count) {
            atomicAdd(&build_status[2], 1u);
            continue;
        }
        for (var t = 0u; t < row_count; t++) {
            let entry = source_records[base + 1u + t];
            let row = entry.hi >> 16u;
            let count = entry.hi & 0xFFFFu;
            let offset = entry.lo;
            // 防御校验（对齐 cpu::cache::unpack_plane_segment）：记录池偏移
            // 必须落在行表区之后，且计数不越出段尾。
            if (offset < table_end) {
                atomicAdd(&build_status[2], 1u);
                continue;
            }
            if (offset + count > seg.word_count) {
                atomicAdd(&build_status[2], 1u);
                continue;
            }
            for (var r = 0u; r < count; r++) {
                let words = source_records[base + offset + r];
                let lo = words.lo;
                let hi = words.hi;
                // 位段解码（对应 gpu::abi::RecordWords 位段布局；width 的 8 位
                // 跨 lo 高 2 位与 hi 低 2 位）。
                let family = lo & 0xFu; // FAMILY 4@0
                let layer_code = (lo >> LAYER_CODE_SHIFT) & 0x3FFu; // LAYER 10@4
                let rec_row = (lo >> ROW_SHIFT) & 0xFFu; // ROW 8@14
                let start = (lo >> START_SHIFT) & 0xFFu; // START 8@22
                let width_m1 = ((hi & 0x3u) << 2u) | ((lo >> WIDTH_MINUS_ONE_SHIFT) & 0x3u);
                let width = width_m1 + 1u;
                let height_m1 = (hi >> (HEIGHT_MINUS_ONE_SHIFT - 32u)) & 0xFFu;
                let height = height_m1 + 1u;
                let key_id = (hi >> (KEY_ID_SHIFT - 32u)) & 0xFFFFu;
                // 校验（对齐 CPU expand_plane 的防御分支）。
                var bad = 0u;
                if (family != task.family) { bad = 1u; }
                if (layer_code != task.layer_code) { bad = 1u; }
                if (rec_row != row) { bad = 1u; }
                if (height != 1u) { bad = 1u; }
                if (key_id == EMPTY_KEY) { bad = 1u; }
                if (start + width > REGION_VOXELS) { bad = 1u; }
                if (bad != 0u) {
                    atomicAdd(&build_status[2], 1u);
                    continue;
                }
                let cell_base = rec_row * REGION_VOXELS + start;
                for (var c = 0u; c < width; c++) {
                    let cell = cell_base + c;
                    if (cell >= PLANE_CELL_COUNT) {
                        atomicAdd(&build_status[2], 1u);
                        continue;
                    }
                    // 原子比较保首写：CAS(EMPTY → key_id)。成功 = 首写，置位
                    // 覆盖位图；失败 = 重复写入，只累计 conflict_count，
                    // **不后写覆盖**（等价 CPU `PlaneGrid::set_cell_unchecked`）。
                    let res = atomicCompareExchangeWeak(&plane_keys[key_base + cell], EMPTY_KEY, key_id);
                    if (res.exchanged) {
                        atomicOr(&coverage_words[coverage_base + (cell >> 5u)], 1u << (cell & 31u));
                    } else {
                        atomicAdd(&build_status[2], 1u);
                    }
                }
            }
        }
    }
}

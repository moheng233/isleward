// ============================================================================
// compact.wgsl —— G5/G6：族段压紧 + 状态/indirect 输出
//
// PLAN §9.3 G5/G6 契约：
//   G5 输入：build rect buffer
//   G5 输出：family segment（按族、层、行压紧，不能改变规范顺序）
//   G6 输入：family segments、计数
//   G6 输出：active descriptor、indirect args（溢出则拒绝提交，不裁剪几何）
//
// PLAN §13 将 G5/G6 落在同一文件：本模块含两个 compute 入口（naga 支持
// 同模块多入口）。
//
// ## G5 压紧语义
//
// build_rects 的顺序 = plane 排序 (family, layer) + 每 plane 内 (row, start)
// 升序（G4 保证），因此同 family 的矩形区间连续。G5 用单 invocation 顺序
// 扫描 `build_rects[0..rect_count]`（rect_count 由 G3 写入 build_status）：
//   1. 清零全部 family_segments（工作波次复用，无残留）；
//   2. 按记录低 4 位 family 累加 rect_count；
//   3. 前缀累加写回 rect_begin。
// 输出区间 `[rect_begin, rect_begin + rect_count)` 连续且不重叠，
// **不改变规范顺序**。
//
// ## 溢出保护（G5/G6）
//
// `build_status[0].overflow != 0` 时 G5/G6 均直接返回：不扫描未初始化
// 数据、不写 family_segments/indirect_args，build 结果整体不可用由
// 调用方按 overflow 丢弃（PLAN §16.1），不污染任何下游状态。
//
// 数值常量均硬编码并标注对应 gpu::abi 来源。
// ============================================================================

// 常量（对应 gpu::abi::<NAME> / voxel::surface_ir::family，任何改动必须
// 与 abi.rs 同步）
const FAMILY_COUNT: u32 = 16u; // 记录 family 位段 4 位全空间（0..=15）；实际族 14 个
// 64 位记录位段偏移：FAMILY 4@0（对应 gpu::abi::FAMILY_SHIFT）。

// 族段描述（对应 gpu::abi::GpuFamilySegment，4 字段顺序一致）
struct FamilySegment {
    rect_begin: u32,
    rect_count: u32,
    visible_begin: u32,
    visible_count: u32,
};

// 构建状态/溢出诊断（对应 gpu::abi::GpuBuildStatus，4 字段顺序一致）
struct BuildStatus {
    rect_count: u32,
    overflow: u32,
    conflict_count: u32,
    build_epoch: u32,
};

// DrawIndirect 参数（对应 gpu::abi::DrawIndirectArgs，4 字段顺序一致；
// PLAN §9.3 G6 输出、§10.1 Vertex Pulling 消费）
struct DrawIndirectArgs {
    vertex_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
};

// 64 位记录字（对应 gpu::abi::RecordWords 的 lo/hi 视图）
struct RecordWords {
    lo: u32,
    hi: u32,
};

@group(0) @binding(0) var<storage, read> build_rects: array<RecordWords>;
@group(0) @binding(1) var<storage, read_write> family_segments: array<FamilySegment>;
@group(0) @binding(2) var<storage, read_write> build_status: array<BuildStatus>;
@group(0) @binding(3) var<storage, read_write> indirect_args: array<DrawIndirectArgs>;

// G5：按族/层/行压紧 family_segments（单 invocation 顺序扫描，dispatch(1)）。
// 输出族段 `[rect_begin, rect_begin + rect_count)` 连续，规范顺序不变。
@compute @workgroup_size(1)
fn g5(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x != 0u) {
        return;
    }
    let status = build_status[0];
    // 溢出保护：拒绝提交，不扫描未初始化数据。
    if (status.overflow != 0u) {
        return;
    }
    // 清零族段（工作波次复用，避免残留污染）。
    for (var f = 0u; f < FAMILY_COUNT; f++) {
        family_segments[f] = FamilySegment(0u, 0u, 0u, 0u);
    }
    // 顺序扫描 build_rects[0..rect_count]，按 family 计数。
    for (var i = 0u; i < status.rect_count; i++) {
        let family = build_rects[i].lo & 0xFu; // FAMILY 4@0
        if (family >= FAMILY_COUNT) {
            continue;
        }
        family_segments[family].rect_count += 1u;
    }
    // 前缀累加写回 rect_begin（区间连续、不重叠）。
    var acc = 0u;
    for (var f = 0u; f < FAMILY_COUNT; f++) {
        let count = family_segments[f].rect_count;
        family_segments[f].rect_begin = acc;
        acc += count;
    }
}

// G6：族段 visible 描述与 DrawIndirectArgs（family 粒度，dispatch(FAMILY_COUNT)）。
// visible 本切片占位 = 全部矩形（剔除留 Phase 7 Cull）；indirect args 占位
// 恒 0（Phase 7 Vertex Pulling 才填）。溢出则拒绝提交。
@compute @workgroup_size(1)
fn g6(@builtin(global_invocation_id) id: vec3<u32>) {
    let family = id.x;
    if (family >= FAMILY_COUNT) {
        return;
    }
    let status = build_status[0];
    // 溢出保护：拒绝提交，不写族段/indirect（build 整体由调用方丢弃）。
    if (status.overflow != 0u) {
        return;
    }
    // visible 占位（Phase 7 才做 cull）：可见 = 全部矩形。
    let seg = family_segments[family];
    family_segments[family] = FamilySegment(
        seg.rect_begin,
        seg.rect_count,
        seg.rect_begin,
        seg.rect_count,
    );
    // DrawIndirectArgs 占位（Phase 7 才填）：恒 0，不构成有效间接绘制。
    indirect_args[family] = DrawIndirectArgs(0u, 0u, 0u, 0u);
}

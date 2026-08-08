// ============================================================================
// compact.wgsl —— G5/G6：族段压紧 + 状态/indirect 输出（接口骨架）
//
// PLAN §9.3 G5/G6 契约：
//   G5 输入：build rect buffer
//   G5 输出：family segment（按族、层、行压紧，不能改变规范顺序）
//   G6 输入：family segments、计数
//   G6 输出：active descriptor、indirect args（溢出则拒绝提交，不裁剪几何）
//
// PLAN §13 将 G5/G6 落在同一文件：本模块含两个 compute 入口（naga 支持
// 同模块多入口）。本文件为接口骨架，压紧与 indirect 组装在 mesher 切片落地。
// 数值常量均硬编码并标注对应 gpu::abi 来源。
// ============================================================================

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

// G5：按族/层/行压紧 family_segments（family 粒度，workgroup_size(1)）。
@compute @workgroup_size(1)
fn g5(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x;
    // TODO(G5): 按族、层、行压紧 build_rects → family_segments，
    // 不能改变规范顺序（PLAN §9.3 G5）。本轮骨架只占位冻结入口签名与绑定。
}

// G6：族段 active descriptor 与 DrawIndirectArgs（family 粒度，workgroup_size(1)）。
@compute @workgroup_size(1)
fn g6(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x;
    // TODO(G6): 溢出（build_status.overflow 非 0）则拒绝提交，不裁剪几何
    // （PLAN §9.3 G6）；indirect args 归属 §10.1 Vertex Pulling。
    // 本轮骨架只占位 early return。
}

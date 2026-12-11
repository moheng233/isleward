@vertex
fn vs_bench_depth(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> @builtin(position) vec4f {
    // 与主视图同一份 64-bit 记录、族映射、角点和刚体矩阵；无 FS / 颜色附件。
    return rect_vertex(vi, ii).clip_pos;
}

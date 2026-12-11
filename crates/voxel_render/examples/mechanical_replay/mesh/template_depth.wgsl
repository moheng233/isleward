@vertex
fn vs_bench_depth(@location(0) position: vec3f) -> @builtin(position) vec4f {
    // 同一 indexed template VBO/IBO 的位置；不把斜面近似成外接立方体。
    return frame.view_proj * frame.local_to_world * vec4f(position, 1.0);
}

struct VsOut {
    @builtin(position) @invariant clip: vec4f,
    @location(0) @interpolate(flat) normal: vec3f,
    @location(1) @interpolate(flat) material: u32,
}

struct GBufferOut {
    @location(0) albedo: vec4f,
    @location(1) normal: vec4f,
}

fn vertex_out(clip: vec4f, normal: vec3f, material: u32, local_normal: vec3f, local: vec3i) -> VsOut {
    return VsOut(clip, normal, material);
}

@fragment
fn fs_fill(in: VsOut) -> GBufferOut {
    return GBufferOut(albedo(in.material), vec4f(in.normal, 0.0));
}

fn wire_out(color: vec4f) -> GBufferOut {
    return GBufferOut(color, vec4f(0.0));
}

struct VsOut {
    @builtin(position) @invariant clip: vec4f,
    @location(0) @interpolate(flat) normal: vec3f,
    @location(1) uv: vec2f,
    @location(2) @interpolate(flat) material: u32,
}

struct GBufferOut {
    @location(0) albedo: vec4f,
    @location(1) normal: vec4f,
    @location(2) aux: vec4f,
}

fn vertex_out(clip: vec4f, normal: vec3f, material: u32, local_normal: vec3f, local: vec3i) -> VsOut {
    // Integer page origins must not lose sub-voxel precision on conversion to f32.
    let a = abs(local_normal);
    var uv = vec2f(local.xy);
    if a.x >= a.y && a.x >= a.z {
        uv = vec2f(local.yz);
    } else if a.y >= a.z {
        uv = vec2f(local.xz);
    }
    return VsOut(clip, normal, uv, material);
}

@fragment
fn fs_fill(in: VsOut) -> GBufferOut {
    return GBufferOut(albedo(in.material), vec4f(in.normal, 0.0), vec4f(fract(in.uv), 0.0, 1.0));
}

fn wire_out(color: vec4f) -> GBufferOut {
    return GBufferOut(color, vec4f(0.0), vec4f(0.0));
}

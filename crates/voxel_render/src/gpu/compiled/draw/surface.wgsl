struct VsOut {
    @builtin(position) @invariant clip: vec4f,
    @location(0) @interpolate(flat) normal: vec3f,
    @location(1) @interpolate(flat) material: u32,
    @location(2) uv: vec2f,
    @location(3) eye: vec3f,
}

struct GBufferOut {
    @location(0) albedo: vec4f,
    @location(1) normal: vec4f,
}

fn surface_input(v: VsOut) -> SurfaceInput {
    return SurfaceInput(v.uv, dpdx(v.uv), dpdy(v.uv), normalize(v.eye));
}

fn fill(v: VsOut, color: vec3f, sheen: f32) -> GBufferOut {
    let base = vec4f(color, f32(v.material) / 255.0);
    let checked = select(base, vec4f(1.0, 0.25, 0.0, 1.0), v.material == 256u);
    return GBufferOut(checked, vec4f(v.normal, sheen));
}

@fragment
fn fs_simple(v: VsOut) -> GBufferOut {
    let s = surface_input(v);
    let m = materials[min(v.material, 255u)];
    return fill(v, eval_simple(s, m), surface_sheen(s, m, v.normal));
}

@fragment
fn fs_extended(v: VsOut) -> GBufferOut {
    let s = surface_input(v);
    let m = materials[min(v.material, 255u)];
    return fill(v, eval_extended(s, m), surface_sheen(s, m, v.normal));
}

fn wire_out(color: vec4f) -> GBufferOut {
    return GBufferOut(color, vec4f(0.0));
}

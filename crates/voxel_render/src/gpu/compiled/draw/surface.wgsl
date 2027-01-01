struct VsOut {
    @builtin(position) @invariant clip: vec4f,
    @location(0) @interpolate(flat) normal: vec3f,
    @location(1) @interpolate(flat) material: u32,
    @location(2) uv: vec2f,
    @location(3) eye: vec3f,
    @location(4) frame: vec4f,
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

fn distant_glass(tint: vec3f, reflected: vec3f, facing: f32) -> vec4f {
    let sky = 1.0 - smoothstep(0.0, 0.24, abs(reflected.z - 0.28));
    let light = abs(dot(reflected, vec3f(0.54, 0.78, 0.32)));
    let wide = 1.0 - smoothstep(0.021, 0.039, abs(light - 0.45));
    let thin = 1.0 - smoothstep(0.003, 0.011, abs(light - 0.509));
    let glint = 0.72 * wide + 0.55 * thin;
    let gleam = (1.0 - facing) * (1.0 - facing);
    let color = mix(tint, vec3f(0.91, 0.97, 1.0), saturate(0.33 * sky + 0.35 * gleam + glint));
    return vec4f(color, 0.14 + 0.10 * sky + 0.32 * gleam + 0.20 * glint);
}

@fragment
fn fs_glass(v: VsOut) -> @location(0) vec4f {
    let tint = materials[min(v.material, 255u)].color;
    let view = normalize(v.eye);
    let facing = saturate(dot(view, v.normal));
    let edge = 1.0 - smoothstep(0.03, 0.66, facing);
    let roof = smoothstep(0.12, 0.85, -view.z);
    let light = smoothstep(-0.45, 0.80, v.normal.z);
    let glaze = tint * mix(vec3f(0.05, 0.26, 0.33), vec3f(0.75, 0.90, 0.97), light);
    let color = mix(glaze, vec3f(0.48, 0.88, 0.97), edge * 0.68);
    let f = min(v.frame.xz, v.frame.yw);
    let d = min(f.x, f.y);
    let aa = max(0.008, fwidth(d) * 0.6);
    let band = (1.0 - smoothstep(0.0, 0.32, d)) * (1.0 - smoothstep(0.06, 0.32, aa));
    let rim = 1.0 - smoothstep(0.035, 0.055 + aa, abs(d - 0.13));
    let trim = mix(vec3f(0.025, 0.32, 0.43), vec3f(0.65, 0.96, 1.0), rim);
    let sheet = vec4f(color, 0.16 + 0.18 * roof + 0.18 * edge);
    let pane = mix(sheet, vec4f(trim, 0.68), band);
    // 以窗面到眼睛的距离渐变，避免在驾驶位看到横穿视野的高光。
    let distance_m = length(v.eye) * METERS_PER_VOXEL;
    let sheen = smoothstep(5.0, 10.0, distance_m);
    return mix(pane, distant_glass(tint, reflect(-view, v.normal), facing), sheen);
}

fn wire_out(color: vec4f) -> GBufferOut {
    return GBufferOut(color, vec4f(0.0));
}

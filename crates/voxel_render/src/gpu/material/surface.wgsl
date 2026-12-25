struct Material {
    color: vec3f,
    tint: u32,
    model: u32,
    layer: u32,
    scale: f32,
    sheen: f32,
}

struct SurfaceInput {
    uv: vec2f,
    dx: vec2f,
    dy: vec2f,
    view: vec3f,
}

@group(2) @binding(0) var<uniform> materials: array<Material, 256>;
@group(2) @binding(1) var tiles: texture_2d_array<f32>;
@group(2) @binding(2) var tile_sampler: sampler;

const MATERIAL_WRAP = 4096u;

fn surface_uv(p: vec3f, local_normal: vec3f) -> vec2f {
    if local_normal.z != 0.0 { return p.xy; }
    return select(p.xz, p.yz, local_normal.x != 0.0);
}

fn surface_sheen(s: SurfaceInput, m: Material, normal: vec3f) -> f32 {
    let facing = dot(s.view, normal);
    let grazing = 1.0 - saturate(abs(facing));
    let reflected_z = 2.0 * facing * normal.z - s.view.z;
    let horizon = 1.0 - smoothstep(0.0, 0.32, abs(reflected_z - 0.24));
    return m.sheen * (0.58 * grazing * grazing + 0.42 * horizon);
}

fn eval_solid(s: SurfaceInput, m: Material) -> vec3f {
    return m.color;
}

fn tile_color(m: Material, uv: vec2f, dx: vec2f, dy: vec2f) -> vec3f {
    let texel = textureSampleGrad(tiles, tile_sampler, uv, i32(m.layer), dx, dy).rgb;
    return select(texel, texel * (2.0 * m.color), m.tint != 0u);
}

fn eval_tiled(s: SurfaceInput, m: Material) -> vec3f {
    return tile_color(m, s.uv * m.scale, s.dx * m.scale, s.dy * m.scale);
}

fn patch_hash(key: u32) -> u32 {
    let state = key * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn patch_color(s: SurfaceInput, m: Material, node: vec2u, rotate: bool) -> vec3f {
    // Neighbours must share the same lattice vertex, even across the wrapped origin.
    let span = u32(f32(2u * MATERIAL_WRAP) * m.scale);
    let p = node & vec2u(span - 1u);
    // Two 15-bit offsets (1/64 of a 512px texel) and two orientation bits.
    let bits = patch_hash(19141u + p.x + p.y * span);
    let offset = vec2f(vec2u(bits, bits >> 15u) & vec2u(32767u)) * (1.0 / 32768.0);
    let turn = bits >> 30u;
    let sign_u = select(1.0, -1.0, turn >= 2u);
    let u = select(vec2f(sign_u, 0.0), vec2f(0.0, sign_u), rotate && (turn & 1u) != 0u);
    let v = select(vec2f(0.0, 1.0), vec2f(-u.y, u.x), rotate);
    let basis = mat2x2f(u, v) * m.scale;
    return tile_color(m, basis * s.uv + offset, basis * s.dx, basis * s.dy);
}

fn eval_patches(s: SurfaceInput, m: Material, rotate: bool) -> vec3f {
    let grid = s.uv * (2.0 * m.scale);
    let cell = vec2u(vec2i(floor(grid)));
    let f = fract(grid);
    let upper = f.x + f.y > 1.0;
    let corner = select(vec2u(0), vec2u(1), upper);
    let t = select(f, vec2f(1.0) - f, upper);
    let bary = vec3f(1.0 - t.x - t.y, t);
    // L2 weights preserve texture contrast instead of bleaching the triangle centres.
    let w = normalize(bary * bary);
    let a = patch_color(s, m, cell + corner, rotate);
    let b = patch_color(s, m, cell + (corner ^ vec2u(1, 0)), rotate);
    let c = patch_color(s, m, cell + (corner ^ vec2u(0, 1)), rotate);
    return saturate(m.color + w.x * (a - m.color) + w.y * (b - m.color) + w.z * (c - m.color));
}

fn eval_mirrored(s: SurfaceInput, m: Material) -> vec3f {
    return eval_patches(s, m, false);
}

fn eval_rotated(s: SurfaceInput, m: Material) -> vec3f {
    return eval_patches(s, m, true);
}

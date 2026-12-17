struct Material {
    color: vec4f,
    model: u32,
    layer: u32,
    scale: f32,
    height: f32,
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

fn eval_solid(s: SurfaceInput, m: Material) -> vec3f {
    return m.color.rgb;
}

fn eval_tiled(s: SurfaceInput, m: Material) -> vec3f {
    let texel = textureSampleGrad(tiles, tile_sampler, s.uv * m.scale, i32(m.layer), s.dx * m.scale, s.dy * m.scale);
    return m.color.rgb * (2.0 * texel.rgb);
}

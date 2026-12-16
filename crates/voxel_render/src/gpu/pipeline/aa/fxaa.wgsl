@group(0) @binding(0) var scene: texture_2d<f32>;
@group(0) @binding(1) var bilinear: sampler;

fn luma(rgb: vec3f) -> f32 {
    return sqrt(dot(rgb, vec3f(0.299, 0.587, 0.114)));
}

fn sample_at(uv: vec2f) -> vec3f {
    return textureSampleLevel(scene, bilinear, uv, 0.).rgb;
}

@fragment fn fs_main(@builtin(position) pixel: vec4f) -> @location(0) vec4f {
    let texel = 1. / vec2f(textureDimensions(scene));
    let uv = pixel.xy * texel;
    let c = textureLoad(scene, vec2i(pixel.xy), 0);
    let diag = texel * vec2f(1., -1.);
    let nw = luma(sample_at(uv - texel));
    let ne = luma(sample_at(uv + diag));
    let sw = luma(sample_at(uv - diag));
    let se = luma(sample_at(uv + texel));
    let lo = min(luma(c.rgb), min(min(nw, ne), min(sw, se)));
    let hi = max(luma(c.rgb), max(max(nw, ne), max(sw, se)));
    if hi - lo < max(0.0312, hi * 0.125) { return c; }

    let dir = vec2f((sw + se) - (nw + ne), (nw + sw) - (ne + se));
    let reduce = max((nw + ne + sw + se) / 32., 1. / 128.);
    let span = texel * clamp(dir / (min(abs(dir.x), abs(dir.y)) + reduce), vec2f(-8.), vec2f(8.));
    let narrow = 0.5 * (sample_at(uv - span / 6.) + sample_at(uv + span / 6.));
    let wide = 0.5 * narrow + 0.25 * (sample_at(uv - span * 0.5) + sample_at(uv + span * 0.5));
    let y = luma(wide);
    return vec4f(select(wide, narrow, y < lo || y > hi), c.a);
}

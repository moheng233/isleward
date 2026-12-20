@group(0) @binding(0) var scene: texture_2d<f32>;

fn contrast(c: vec3f, p: vec2i, last: vec2i) -> f32 {
    let d = abs(c - textureLoad(scene, clamp(p, vec2i(0), last), 0).rgb);
    return max(max(d.r, d.g), d.b);
}

@fragment fn fs_main(@builtin(position) pixel: vec4f) -> @location(0) vec2f {
    let p = vec2i(pixel.xy);
    let last = vec2i(textureDimensions(scene)) - 1;
    let c = textureLoad(scene, p, 0).rgb;
    let x = vec2i(1, 0);
    let y = vec2i(0, 1);
    let d = vec2f(contrast(c, p - x, last), contrast(c, p - y, last));
    if max(d.x, d.y) < 0.1 { return vec2f(0.); }

    let opposite = max(contrast(c, p + x, last), contrast(c, p + y, last));
    let outer = max(contrast(c, p - 2*x, last), contrast(c, p - 2*y, last));
    let peak = max(max(d.x, d.y), max(opposite, outer));
    return step(vec2f(max(0.1, peak * 0.5)), d);
}

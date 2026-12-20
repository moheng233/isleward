@group(0) @binding(0) var scene: texture_2d<f32>;
@group(0) @binding(1) var bilinear: sampler;
@group(0) @binding(2) var weights: texture_2d<f32>;

@fragment fn fs_main(@builtin(position) pixel: vec4f) -> @location(0) vec4f {
    let p = vec2i(pixel.xy);
    let size = vec2i(textureDimensions(weights));
    let here = textureLoad(weights, p, 0);
    let right = textureLoad(weights, min(p + vec2i(1, 0), size - 1), 0).a;
    let down = textureLoad(weights, min(p + vec2i(0, 1), size - 1), 0).g;
    let horizontal = max(right, here.b) > max(down, here.r);
    let w = select(vec2f(down, here.r), vec2f(right, here.b), horizontal);
    if w.x + w.y == 0. { return textureLoad(scene, p, 0); }
    let axis = select(vec2f(0., 1.), vec2f(1., 0.), horizontal);
    let a = textureSampleLevel(scene, bilinear, (pixel.xy + w.x * axis) / vec2f(size), 0.);
    let b = textureSampleLevel(scene, bilinear, (pixel.xy - w.y * axis) / vec2f(size), 0.);
    return (w.x * a + w.y * b) / (w.x + w.y);
}

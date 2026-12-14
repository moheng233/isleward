@group(0) @binding(2) var depth: texture_depth_2d;
@group(0) @binding(3) var<uniform> inv_vp: mat4x4f;
@group(0) @binding(4) var half_ao: texture_2d<f32>;

fn ambient(p: vec2i, n: vec3f) -> f32 {
    let z = textureLoad(depth, p, 0);
    let eye = 1. / (inv_vp[2].w * z + inv_vp[3].w);
    let size = vec2i(textureDimensions(half_ao));
    let tolerance = 0.012 + 0.005 * eye;
    var sum = 0.;
    var weights = 0.;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let q = p / 2 + vec2i(x,y);
            if any(q < vec2i(0)) || any(q >= size) { continue; }
            let guide = textureLoad(half_ao, q, 0);
            let d = length(guide.yzw);
            let facing = smoothstep(0.8, 0.99, dot(n, guide.yzw) / max(d, 0.001));
            let offset = vec2f(2 * q - p);
            let w = facing * max(0., 1. - abs(d-eye)/tolerance) / (24. + dot(offset,offset));
            weights += w;
            sum += w * guide.x;
        }
    }
    return 0.42 * (1. - min(0.58, 1.4 * sum / max(0.001, weights)));
}

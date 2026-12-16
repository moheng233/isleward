@group(0) @binding(2) var depth: texture_depth_2d;
@group(0) @binding(3) var<uniform> inv_vp: mat4x4f;
@group(0) @binding(4) var half_ao: texture_2d<f32>;

struct Receiver {
    pixel: vec2i,
    normal: vec3f,
    eye: f32,
    tolerance: f32,
}

fn weighted_ao(r: Receiver, q: vec2i) -> vec2f {
    let guide = textureLoad(half_ao, q, 0);
    let d = length(guide.yzw);
    let facing = smoothstep(0.8, 0.99, dot(r.normal, guide.yzw) / max(d, 0.001));
    let offset = vec2f(2 * q - r.pixel);
    let w = facing * max(0., 1. - abs(d - r.eye) / r.tolerance) / (24. + dot(offset, offset));
    return vec2f(w * guide.x, w);
}

fn accumulate_row(total: vec2f, r: Receiver, q: vec2i, size: vec2i) -> vec2f {
    // Clamp loads, not contributions: never count an edge texel twice.
    let y = clamp(q.y, 0, size.y - 1);
    let left = weighted_ao(r, vec2i(max(q.x - 1, 0), y));
    let center = weighted_ao(r, vec2i(q.x, y));
    let right = weighted_ao(r, vec2i(min(q.x + 1, size.x - 1), y));
    let columns = vec3<bool>(q.x > 0, true, q.x + 1 < size.x);
    let row = select(vec3f(0.), vec3f(1.), columns & vec3<bool>(y == q.y));
    return total + left * row.x + center * row.y + right * row.z;
}

fn visibility(p: vec2i, n: vec3f) -> f32 {
    let z = textureLoad(depth, p, 0);
    let eye = 1. / (inv_vp[2].w * z + inv_vp[3].w);
    let receiver = Receiver(p, n, eye, 0.012 + 0.005 * eye);
    let size = vec2i(textureDimensions(half_ao));
    let q = p / 2;
    var sum = accumulate_row(vec2f(0.), receiver, q - vec2i(0, 1), size);
    sum = accumulate_row(sum, receiver, q, size);
    sum = accumulate_row(sum, receiver, q + vec2i(0, 1), size);
    return 1. - min(0.58, 1.4 * sum.x / max(0.001, sum.y));
}

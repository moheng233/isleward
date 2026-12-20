@group(0) @binding(1) var normals: texture_2d<f32>;
@group(0) @binding(2) var depth: texture_depth_2d;
@group(0) @binding(3) var<uniform> inv_vp: mat4x4f;

// Camera-relative world coordinates, in metres, in the same basis as normals.
fn position(p: vec2i, z: f32, size: vec2i) -> vec4f {
    let uv = (vec2f(p) + 0.5) / vec2f(size);
    let h = inv_vp * vec4f(uv * vec2f(2., -2.) + vec2f(-1., 1.), z, 1.);
    return vec4f(h.xyz, 1.) / h.w;
}

const RADIUS = 0.375;

struct Surface {
    pixel: vec2i,
    size: vec2i,
    origin: vec3f,
    normal: vec3f,
    radius_px: f32,
}

fn tap(s: Surface, offset: vec2f) -> f32 {
    let p = s.pixel + vec2i(round(offset));
    let inside = all(vec2u(p) < vec2u(s.size));
    let q = select(s.pixel, p, inside);
    let z = textureLoad(depth, q, 0);
    let valid = inside & (z > 0.);
    let delta = position(q, select(1., z, valid), s.size).xyz - s.origin;
    let d2 = dot(delta, delta);
    let cosine = dot(s.normal, delta) * inverseSqrt(max(d2, 1e-8));
    let ao = max(0., cosine - 0.04) * max(0., 1. - d2 / (RADIUS * RADIUS));
    return select(0., ao, valid);
}

fn sample_pair(s: Surface, dir: vec2f, jitter: f32, i: i32) -> f32 {
    let r = fract(jitter + f32(i) * 0.618034);
    let near = tap(s, dir * max(1., s.radius_px * (0.03 + 0.22 * r)));
    let far = tap(s, dir * max(2., s.radius_px * (0.25 + 0.54 * r)));
    return max(near, far);
}

fn rotate_45(dir: vec2f) -> vec2f {
    return vec2f(dir.x - dir.y, dir.x + dir.y) * 0.70710678;
}

@fragment fn fs_main(@builtin(position) pixel: vec4f) -> @location(0) vec4f {
    let size = vec2i(textureDimensions(depth));
    let p = vec2i(pixel.xy) * 2;
    let n = textureLoad(normals, p, 0).xyz;
    let z = textureLoad(depth, p, 0);
    if z <= 0. || dot(n,n) < 0.1 { return vec4f(0.); }
    let center = position(p, z, size);
    let radius_px = 0.5 * f32(size.y) * RADIUS / (length(inv_vp[1].xyz) * center.w);
    let normal = normalize(n);
    let surface = Surface(p, size, center.xyz, normal, radius_px);
    // Every 3x3 resolve neighbourhood covers nine different angular strata.
    // Permute the radii separately to avoid diagonal bands along straight walls.
    let cell = vec2u(pixel.xy) % vec2u(3);
    let phase = ((cell.x + cell.y) % 3u) * 3u + cell.x;
    let angle = f32(phase) * (0.785398 / 9.);
    let jitter = f32((phase * 4u) % 9u) / 9.;
    var dir = vec2f(cos(angle), sin(angle));
    var occlusion = 0.;
    // Two directions expose four independent reads without unrolling the full kernel.
    for (var i = 0; i < 8; i += 2) {
        occlusion += sample_pair(surface, dir, jitter, i);
        dir = rotate_45(dir);
        occlusion += sample_pair(surface, dir, jitter, i + 1);
        dir = rotate_45(dir);
    }
    // The length of the guide encodes positive eye depth, direction encodes normal.
    return vec4f(occlusion / 8., normal * center.w);
}

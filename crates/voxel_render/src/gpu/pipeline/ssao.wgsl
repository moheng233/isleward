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
fn tap(p: vec2i, size: vec2i, origin: vec3f, normal: vec3f) -> f32 {
    if any(p < vec2i(0)) || any(p >= size) { return 0.; }
    let z = textureLoad(depth, p, 0);
    if z <= 0. { return 0.; }
    let delta = position(p, z, size).xyz - origin;
    let d2 = dot(delta, delta);
    let cosine = dot(normal, delta) * inverseSqrt(max(d2, 1e-8));
    return max(0., cosine - 0.04) * max(0., 1. - d2 / (RADIUS * RADIUS));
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
    // Every 3x3 resolve neighbourhood covers nine different angular strata.
    // Permute the radii separately to avoid diagonal bands along straight walls.
    let cell = vec2u(pixel.xy) % vec2u(3);
    let phase = ((cell.x + cell.y) % 3u) * 3u + cell.x;
    let angle = f32(phase) * (0.785398 / 9.);
    let jitter = f32((phase * 4u) % 9u) / 9.;
    var dir = vec2f(cos(angle), sin(angle));
    var occlusion = 0.;
    for (var i = 0; i < 8; i++) {
        let r = fract(jitter + f32(i) * 0.618034);
        let a = dir * max(1., radius_px * (0.03 + 0.22 * r));
        let b = dir * max(2., radius_px * (0.25 + 0.54 * r));
        let near = tap(p + vec2i(round(a)), size, center.xyz, normal);
        let far = tap(p + vec2i(round(b)), size, center.xyz, normal);
        occlusion += max(near, far);
        dir = vec2f(dir.x - dir.y, dir.x + dir.y) * 0.70710678;
    }
    // The length of the guide encodes positive eye depth, direction encodes normal.
    return vec4f(occlusion / 8., normal * center.w);
}

fn grass_footprint(d: vec2f, ray: vec2f, inverse_ray: vec2f) -> vec2f {
    let depth = d * inverse_ray;
    let across = d.yx - depth * ray.yx;
    return 16384.0 * across * across + 2304.0 * depth * depth;
}

fn grass_detail(s: SurfaceInput, layer: i32, p: vec2f, scale: f32) -> f32 {
    return textureSampleGrad(tiles, tile_sampler, p * scale, layer, s.dx * scale, s.dy * scale).r - 0.5;
}

fn eval_grass(s: SurfaceInput, m: Material) -> vec3f {
    let size = sqrt(max(dot(s.dx, s.dx), dot(s.dy, s.dy)));
    let span = m.height / max(0.00001, size);
    let tile = i32(m.layer);
    let base = textureSampleGrad(tiles, tile_sampler, s.uv * m.scale, tile, s.dx * m.scale, s.dy * m.scale);
    let shade = base.g - 0.5;
    var tint = m.color.rgb * (vec3f(1.0, 1.0, 0.96) + vec3f(0.94, 0.53, -0.16) * shade);
    if span <= 0.25 { return tint; }

    let bend = base.ba - 0.5;
    let canopy = s.uv + bend * 1.25;
    // The mid-distance clump and the third slice share one of the five texture taps.
    let handoff = 9.0;
    let near_weight = smoothstep(handoff, 14.0, span);
    if span < handoff {
        let amount = smoothstep(0.25, 1.1, span) * (1.0 - smoothstep(2.0, handoff, span));
        tint *= 1.0 + grass_detail(s, tile, canopy, 0.125) * amount;
    }
    let close = smoothstep(1.5, 4.5, span);
    if close == 0.0 { return tint; }

    let offset = -s.view.xy * m.height;
    let ray = offset / max(max(0.00001, s.view.z), (abs(offset.x) + abs(offset.y)) / 0.75);
    let travel = length(ray);
    let relief = smoothstep(0.24, 0.53, travel);
    let nap = grass_detail(s, tile, canopy + ray * 0.13, 0.4375);
    let fiber_color = vec3f(1.80, 1.48, 1.03);
    if relief == 0.0 {
        var value = nap;
        if near_weight > 0.0 {
            let roots = grass_detail(s, tile, canopy + ray * 0.54, 0.625);
            value += 0.55 * (1.0 - smoothstep(0.06, 0.24, travel)) * near_weight * roots;
        }
        return tint * (1.0 + fiber_color * value * close);
    }

    let p = s.uv + bend * 0.45;
    let grid = p * 4.0 + 0.5;
    let forward = ray > vec2f(0.0);
    let step_dir = select(vec2i(-1), vec2i(1), forward);
    var plane = vec2i(floor(grid)) + select(vec2i(0), vec2i(1), forward);
    let inv = 1.0 / max(abs(ray), vec2f(0.00001));
    var next = select(fract(grid), 1.0 - fract(grid), forward) * inv * 0.25;
    next = select(vec2f(2.0), next, abs(ray) > vec2f(0.00001));
    let inv_ray = vec2f(step_dir) * inv;
    let footprint = max(grass_footprint(s.dx, ray, inv_ray), grass_footprint(s.dy, ray, inv_ray));
    let lod = 0.5 * log2(max(footprint, vec2f(1.0)));
    let strength = 1.0 - smoothstep(vec2f(1.5), vec2f(4.25), lod);
    let visibility = relief * max(strength.x, strength.y);
    tint *= 1.0 + fiber_color * nap * close * (1.0 - 0.87 * visibility);
    if visibility == 0.0 { return tint; }

    var leaves = vec3f(0.0);
    var remaining = 1.0;
    let count = select(2u, 3u, near_weight > 0.0);
    for (var k = 0u; k < count; k++) {
        let axis = select(0u, 1u, next.y < next.x);
        let t = next[axis];
        if t >= 1.0 || remaining < 0.01 { break; }
        let id = (u32(plane[axis]) & 63u) + axis * 64u;
        let key = (id * 0x9e3779b9u) ^ (id * 0x85ebca6bu >> 16u);
        let across = p[1u - axis] + t * ray[1u - axis];
        let u = across * 0.5 + f32(key >> 16u) / 65536.0;
        let v = (f32(key & 3u) * 64.0 + 56.0 - 48.0 * t) / 256.0;
        let layer = i32(m.layer + 1u + ((key >> 2u) & 1u));
        let blade = textureSampleLevel(tiles, tile_sampler, vec2f(u, v), layer, min(lod[axis], 3.0));
        let weight = strength[axis] * (1.0 - smoothstep(0.65, 1.0, t)) * select(1.0, near_weight, k == 2u);
        leaves += remaining * weight * 2.0 * blade.rgb;
        remaining *= 1.0 - weight * blade.a;
        next[axis] += inv[axis] * 0.25;
        plane[axis] += step_dir[axis];
    }
    return tint * mix(vec3f(1.0), leaves + vec3f(remaining * (1.0 - 0.15 * visibility)), close * relief);
}

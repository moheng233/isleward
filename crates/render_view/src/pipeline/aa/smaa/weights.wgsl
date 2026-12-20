@group(0) @binding(0) var edges: texture_2d<f32>;
@group(0) @binding(1) var areas: texture_2d<f32>;
@group(0) @binding(2) var search: texture_2d<f32>;
@group(0) @binding(3) var bilinear: sampler;

fn edge(p: vec2f, texel: vec2f) -> vec2f {
    return textureSampleLevel(edges, bilinear, p * texel, 0.).rg;
}

fn area(p: vec2f) -> vec2f {
    return textureSampleLevel(areas, bilinear, (p + 0.5) / vec2f(160., 80.), 0.).rg;
}

// In the search frame r is the crossing edge, g is the edge being followed.
fn axis_edges(p: vec2f, texel: vec2f, axis: vec2f) -> vec2f {
    let e = edge(p, texel);
    return select(e, e.yx, axis.y > 0.);
}

fn endpoint(p: vec2f, texel: vec2f, axis: vec2f, sign: f32) -> f32 {
    let forward = sign > 0.;
    var distance = select(-0.25, 1.25, forward);
    let origin = p - 0.125 * axis.yx;
    var e = vec2f(0.);
    for (var i = 0; i < 16; i++) {
        e = axis_edges(origin + distance * axis, texel, axis);
        distance += 2. * sign;
        if e.g <= 0.8281 || e.r > 0. { break; }
    }
    // SearchTex disambiguates the last two pixels in each bilinear step.
    let bias = vec2f(select(0.5, 33.5, forward), 32.5);
    let uv = (vec2f(32., -32.) * e + bias) / vec2f(64., 16.);
    let extra = textureSampleLevel(search, bilinear, uv, 0.).r * (255. / 127.);
    return round(distance - sign * (3.25 - extra));
}

fn axis_weights(p: vec2f, texel: vec2f, axis: vec2f) -> vec2f {
    let a = endpoint(p, texel, axis, -1.);
    let b = endpoint(p, texel, axis, 1.);
    let left = p + a * axis;
    let right = p + (b + 1.) * axis;
    let across = axis.yx;
    let crossing = vec2f(axis_edges(left - 0.25 * across, texel, axis).r,
                         axis_edges(right - 0.25 * across, texel, axis).r);
    let d = abs(vec2f(a, b));
    let weights = area(16. * round(4. * crossing) + sqrt(d));

    let closer = step(d, d.yx);
    let corner = 0.75 * closer / (closer.x + closer.y);
    let l = vec2f(axis_edges(left + across, texel, axis).r,
                  axis_edges(left - 2. * across, texel, axis).r);
    let r = vec2f(axis_edges(right + across, texel, axis).r,
                  axis_edges(right - 2. * across, texel, axis).r);
    return weights * saturate(1. - corner.x * l - corner.y * r);
}

struct Diagonal {
    distance: f32,
    open: bool,
}

fn diagonal(p: vec2f, texel: vec2f, dir: vec2f, shifted: bool, extend: bool) -> Diagonal {
    var q = p + vec2f(select(0., 0.25, shifted), 0.);
    var result: Diagonal;
    for (var i = 0; i < 8; i++) {
        q += dir;
        let e = edge(q, texel);
        // A quarter-texel shift packs the next west and current north edge.
        let west = select(e.r, e.r * abs(5. * e.r - 3.75), shifted);
        result = Diagonal(f32(i) + select(0., 1., extend && e.g > 0.5),
                          west > 0.5 && e.g > 0.5);
        if !result.open { break; }
    }
    return result;
}

fn diag_area(a: Diagonal, b: Diagonal, crossing: vec2f) -> vec2f {
    let ends = select(crossing, vec2f(0.), vec2(a.open, b.open));
    return area(vec2f(80., 0.) + 20. * round(ends) + vec2f(a.distance, b.distance));
}

fn diag_weights(p: vec2f, texel: vec2f, west: bool) -> vec2f {
    let x = vec2f(1., 0.);
    let y = vec2f(0., 1.);
    var weights = vec2f(0.);
    var a: Diagonal;
    if west { a = diagonal(p, texel, y - x, false, true); }
    let b = diagonal(p, texel, x - y, false, false);
    if a.distance + b.distance > 2. {
        let l = p + (y - x) * a.distance;
        let r = p + (x - y) * b.distance + x;
        let crossing = vec2f(2. * edge(l - x, texel).g + edge(l, texel).r,
                             2. * edge(r, texel).g + edge(r - y, texel).r);
        weights = diag_area(a, b, crossing);
    }
    let c = diagonal(p, texel, -x - y, true, false);
    var d: Diagonal;
    if edge(p + x, texel).r > 0.5 { d = diagonal(p, texel, x + y, true, true); }
    if c.distance + d.distance > 2. {
        let l = p - (x + y) * c.distance;
        let r = edge(p + (x + y) * d.distance + x, texel);
        let crossing = vec2f(2. * edge(l - x, texel).g + edge(l - y, texel).r,
                             2. * r.g + r.r);
        weights += diag_area(c, d, crossing).gr;
    }
    return weights;
}

@fragment fn fs_main(@builtin(position) pixel: vec4f) -> @location(0) vec4f {
    let p = pixel.xy;
    let e = textureLoad(edges, vec2i(p), 0).rg;
    let texel = 1. / vec2f(textureDimensions(edges));
    var horizontal = vec2f(0.);
    var vertical = vec2f(0.);
    if e.g > 0. {
        let diag = diag_weights(p, texel, e.r > 0.);
        if any(diag > vec2f(0.)) { return vec4f(diag, 0., 0.); }
        horizontal = axis_weights(p, texel, vec2f(1., 0.));
    }
    if e.r > 0. { vertical = axis_weights(p, texel, vec2f(0., 1.)); }
    return vec4f(horizontal, vertical);
}

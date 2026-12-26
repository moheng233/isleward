struct Guide {
    @builtin(position) pos: vec4f,
    @location(0) @interpolate(linear) pixel: vec2f,
    @location(1) @interpolate(flat) tint: vec4f,
    @location(2) @interpolate(flat) length_px: f32,
    @location(3) uv: vec2f,
    @location(4) @interpolate(flat) adjacent: vec4f,
}

fn neighbours(bits: f32) -> vec2f {
    return vec2f(f32(u32(bits) & 255u), f32(u32(bits) >> 8u));
}

@vertex fn guide_vs(@builtin(vertex_index) i: u32, @builtin(instance_index) j: u32) -> Guide {
    let obj = items[j];
    let m = items[u32(obj.c.w)];
    let project = mat4x4f(m.a, m.b, m.c, m.d);
    let kind = obj.a.w;
    let uv = quad_uv(i);
    var g: Guide;
    g.tint = vec4f(obj.c.rgb, kind);
    g.pos = vec4f(0., 0., -1., 1.);
    if kind == 8. {
        // The cursor hits a face. The grip is at the centre of the *next* cell.
        let p = project * vec4f(obj.a.xyz + vec3f(0.0625), 1.);
        g.pixel = (uv - 0.5) * 24.;
        g.pos = p + vec4f(g.pixel * 2. / obj.d.xy * p.w, 0., 0.);
        return g;
    }
    if kind == 4. {
        let edge = i / 6u;
        let axis = edge / 4u;
        let u = vec3f(0., f32(edge & 1u), f32((edge >> 1u) & 1u));
        var start = u;
        if axis == 1u { start = u.zxy; }
        if axis == 2u { start = u.yzx; }
        var end = start;
        end[axis] = 1.;
        var a = project * vec4f(obj.a.xyz + start * obj.b.xyz * 0.125, 1.);
        var b = project * vec4f(obj.a.xyz + end * obj.b.xyz * 0.125, 1.);
        // Clip against reverse-Z near before dividing. A frame may straddle the eye.
        let da = a.w - a.z;
        let db = b.w - b.z;
        if max(da, db) <= 0. { return g; }
        if da < 0. { a = mix(a, b, da / (da - db)); }
        if db < 0. { b = mix(b, a, db / (db - da)); }
        let delta = 0.5 * obj.d.xy * (b.xy / b.w - a.xy / a.w);
        let span = length(delta);
        if span < 0.001 { return g; }
        let perp = vec2f(-delta.y, delta.x) / span;
        g.pixel = vec2f(uv.x * span, (uv.y - 0.5) * 7.);
        g.length_px = span;
        let p = mix(a, b, uv.x);
        g.pos = p + vec4f(perp * g.pixel.y * 2. / obj.d.xy * p.w, 0., 0.);
        g.pos.z *= 1.00002;
        return g;
    }
    let face = i / 12u;
    let side = (i / 6u) & 1u;
    let n = (face + 2u) % 3u;
    if neighbours(obj.d[n])[side] != 0. { return g; }
    if kind == 7. && (face != 0u || side == 1u) { return g; }
    g.adjacent = vec4f(neighbours(obj.d[face]), neighbours(obj.d[(face + 1u) % 3u]));
    g.uv = vec2f(select(1. - uv.x, uv.x, side == 1u), uv.y);
    g.pos = project * vec4f(obj.a.xyz + corner(i) * 0.125, 1.);
    g.pos.z *= 1.00004;
    return g;
}

fn guide_color(g: Guide, front: bool, hidden: bool) -> vec4f {
    let px = max(fwidth(g.uv), vec2f(0.0001));
    let kind = g.tint.w;
    let ink = vec3f(0.004, 0.013, 0.021);
    if kind == 8. {
        let d = abs(g.pixel.x) + abs(g.pixel.y);
        let rim = abs(d - 7.);
        let white = 1. - smoothstep(1., 2., rim);
        let shade = select(white, 0.14, hidden && d < 5.);
        if !hidden && d < 3. { return vec4f(0.04, 1., 0.79, 1.); }
        return vec4f(mix(ink, g.tint.rgb, shade), 1. - smoothstep(2.2, 3.7, rim));
    }
    if kind == 4. {
        let tip = min(g.pixel.x, g.length_px - g.pixel.x) < min(13., g.length_px * 0.2);
        if hidden && !tip && fract(g.pixel.x / 10.) > 0.55 { discard; }
        let d = abs(g.pixel.y);
        let r = select(0.72, 1.55, tip);
        let fill = 1. - smoothstep(r - 0.4, r + 0.45, d);
        let alpha = 1. - smoothstep(r + 0.35, r + 1.4, d);
        return vec4f(mix(ink, g.tint.rgb, fill), alpha * select(0.95, 0.48, hidden));
    }
    if !front && kind != 7. { discard; }
    let d = vec4f(g.uv.x, 1.-g.uv.x, g.uv.y, 1.-g.uv.y) / px.xxyy;
    let outer = d + 10. * g.adjacent;
    let edge = min(min(outer.x, outer.y), min(outer.z, outer.w));
    let grid = min(min(d.x, d.y), min(d.z, d.w));
    let hatch = fract((g.pos.x + select(g.pos.y, -g.pos.y, kind == 6.)) / 10.) < 0.32;
    let patterned = hidden || kind != 5.;
    let rim = 1. - smoothstep(0.8, 2., edge);
    var alpha = select(0.61, select(0.23, 0.67, hatch), patterned);
    alpha = mix(alpha, 0.97, rim);
    let color = g.tint.rgb * select(1., 0.67, hidden);
    let fill = color * select(1., 0.7, grid < 0.75);
    return vec4f(mix(fill, color + 0.10, rim), alpha);
}

@fragment fn hidden_fs(g: Guide, @builtin(front_facing) front: bool) -> @location(0) vec4f {
    return guide_color(g, front, true);
}

@fragment fn visible_fs(g: Guide, @builtin(front_facing) front: bool) -> @location(0) vec4f {
    return guide_color(g, front, false);
}

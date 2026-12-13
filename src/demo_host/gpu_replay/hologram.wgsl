struct Preview { clip: mat4x4f, phase: vec4f }
@group(0) @binding(0) var<storage, read> previews: array<Preview>;
struct Vertex {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
    @location(1) height: f32,
    @location(2) @interpolate(flat) phase: vec4f,
}

@vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) instance: u32) -> Vertex {
    let preview = previews[instance];
    let face = i / 6u;
    let side = face & 1u;
    let k = array(0u, 1u, 2u, 2u, 1u, 3u)[i % 6u];
    let uv = vec2f(f32(k & 1u), f32(k >> 1u));
    let q = vec3f(f32(side), select(1.0 - uv.x, uv.x, side == 1u), uv.y);
    var p = q;
    if face / 2u == 1u { p = q.zxy; }
    if face / 2u == 2u { p = q.yzx; }
    var clip = preview.clip * vec4f(p, 1.0);
    // A small reverse-Z bias lets the overlay cover its own coplanar face.
    // Only the overlay is offset; the underlying solid still occludes normally.
    if preview.phase.y > 0.0 || preview.phase.x >= 1.0 { clip.z *= 1.00001; }
    return Vertex(clip, uv, p.z, preview.phase);
}

@fragment fn fs(v: Vertex) -> @location(0) vec4f {
    let d = min(v.uv, vec2f(1.0) - v.uv);
    let edge = 1.0 - smoothstep(0.01, 0.024, min(d.x, d.y));
    let t = v.phase.x;
    // An overdue renderer marks synchronization, never extends construction.
    if t >= 1.0 { return vec4f(1.0, 0.48, 0.03, edge * 0.95); }
    if v.phase.y == 2.0 {
        let pulse = v.phase.z;
        let light = 0.57 + 0.43 * v.height;
        let red = vec3f(light, 0.003, 0.006);
        return vec4f(mix(red, vec3f(1.0, 0.09, 0.025), edge), pulse * 0.99);
    }
    if v.phase.y == 1.0 {
        let above = v.height - (1.0 - t);
        let sweep = 1.0 - smoothstep(0.01, 0.065, abs(above));
        let stripe = smoothstep(0.43, 0.57, fract(9.0 * (v.uv.x + v.uv.y) + 1.5 * t));
        let shade = select(0.08, 0.43 + 0.26 * stripe, above > 0.0);
        let color = mix(vec3f(0.12, 0.035, 0.007), vec3f(1.0, 0.85, 0.18), edge);
        return vec4f(mix(color, vec3f(1.0, 1.0, 0.8), sweep), max(shade, max(edge, sweep)));
    }
    let scan = 1.0 - smoothstep(0.008, 0.065, abs(v.height - t));
    let bands = 0.08 * cos(125.66 * v.height);
    let fill = select(0.14, 0.47, v.height <= t) + bands;
    return vec4f(mix(vec3f(0.03, 0.85, 0.95), vec3f(0.9, 1.0, 1.0), max(edge, scan)),
                 max(fill, max(edge, scan) * 0.97));
}

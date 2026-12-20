struct ScanVaryings {
    @builtin(position) @invariant clip: vec4f,
    @location(0) normal: vec3f,
    @location(1) color: vec3f,
    @location(2) local: vec3f,
    @location(3) @interpolate(flat) scan: vec2f,
}

@vertex
fn vs_scan(v: PartVertex, @location(6) effect: vec4f) -> ScanVaryings {
    let s = project_part(v);
    let height = (s.local.z - effect.z) * effect.w;
    return ScanVaryings(s.clip, s.normal, s.color, vec3f(s.local.xy, height), effect.xy);
}

@fragment
fn fs_scan(v: ScanVaryings) -> @location(0) vec4f {
    let h = clamp(v.local.z, 0.0, 1.0);
    let footprint = max(fwidth(h), 0.001);
    let shade = 0.58 + 0.42 * max(dot(normalize(v.normal), normalize(vec3f(-0.4, -0.6, 1.0))), 0.0);
    // Alpha 1 is reserved for the cursor preview in the shared depth resolve.
    if v.scan.x == 2.0 {
        if v.scan.y == 0.0 { discard; }
        return vec4f(vec3f(1.0, 0.025, 0.009) * shade, 0.94 * v.scan.y);
    }
    let building = v.scan.x == 0.0;
    let color = select(vec3f(1.0, 0.25, 0.025), vec3f(0.02, 0.83, 0.97), building);
    let delta = h - v.scan.y;
    let width = max(0.027, 1.25 * footprint);
    let line = 1.0 - smoothstep(0.0, width, abs(delta));
    let halo = 1.0 - smoothstep(0.0, width + 0.085, abs(delta));
    let passed = smoothstep(-footprint, footprint, select(delta, -delta, building));
    let body = mix(color * 0.72, mix(color, v.color, 0.34), passed) * shade;
    let lit = mix(body, color, halo) + vec3f(0.88) * line;
    let opacity = mix(0.13, 0.63, passed);
    return vec4f(lit, mix(opacity, 0.97, max(line, halo * 0.74)));
}

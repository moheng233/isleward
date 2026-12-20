struct PartSurface {
    clip: vec4f,
    normal: vec3f,
    color: vec3f,
    local: vec3f,
}

struct PartVaryings {
    @builtin(position) @invariant clip: vec4f,
    @location(0) normal: vec3f,
    @location(1) color: vec3f,
}

struct PartGBuffer {
    @location(0) albedo: vec4f,
    @location(1) normal: vec4f,
}

fn part_axis(code: u32) -> vec3f {
    let dim = code & 3u;
    let sign = select(1.0, -1.0, (code & 4u) != 0u);
    return select(vec3f(0.0), vec3f(sign), vec3u(0u, 1u, 2u) == vec3u(dim));
}

@vertex
fn vs_part(v: PartVertex) -> PartVaryings {
    let s = project_part(v);
    return PartVaryings(s.clip, s.normal, s.color);
}

@fragment
fn fs_part(v: PartVaryings) -> PartGBuffer {
    let len_sq = dot(v.normal, v.normal);
    let normal = v.normal * inverseSqrt(max(len_sq, 1e-20));
    return PartGBuffer(vec4f(v.color, 0.0), vec4f(normal, 0.0));
}

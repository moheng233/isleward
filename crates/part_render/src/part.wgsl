struct PartVertex {
    @location(0) position_meters: vec3f,
    @location(1) normal: vec3f,
    @location(2) color: vec3f,
    @location(3) origin: vec3i,
    @location(4) axes: u32,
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
    let basis = mat3x3f(part_axis(v.axes), part_axis(v.axes >> 3u), part_axis(v.axes >> 6u));
    let relative = camera_relative(v.origin) + basis * (v.position_meters * VOXELS_PER_METER);
    let clip = entity.relative_voxel_to_clip * vec4f(relative, 1.0);
    let normal = normalize(entity.local_to_world_normal * (basis * normalize(v.normal)));
    return PartVaryings(clip, normal, v.color);
}

@fragment
fn fs_part(v: PartVaryings) -> PartGBuffer {
    let len_sq = dot(v.normal, v.normal);
    let normal = v.normal * inverseSqrt(max(len_sq, 1e-20));
    return PartGBuffer(vec4f(v.color, 0.0), vec4f(normal, 0.0));
}

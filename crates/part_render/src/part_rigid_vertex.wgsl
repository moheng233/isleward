struct PartVertex {
    @location(0) position_meters: vec3f,
    @location(1) normal: vec3f,
    @location(2) color: vec3f,
    @location(3) origin: vec3i,
    @location(4) axes: u32,
}

fn project_part(v: PartVertex) -> PartSurface {
    let basis = mat3x3f(part_axis(v.axes), part_axis(v.axes >> 3u), part_axis(v.axes >> 6u));
    let relative = camera_relative(v.origin) + basis * (v.position_meters * VOXELS_PER_METER);
    let clip = entity.relative_voxel_to_clip * vec4f(relative, 1.0);
    let normal = normalize(entity.local_to_world_normal * (basis * normalize(v.normal)));
    return PartSurface(clip, normal, v.color, v.position_meters);
}

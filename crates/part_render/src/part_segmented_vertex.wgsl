struct SegmentedPartVertex {
    @location(0) position_meters: vec3f,
    @location(1) normal: vec3f,
    @location(2) color: vec3f,
    @location(3) origin: vec3i,
    @location(4) axes: u32,
    @location(5) piece: u32,
    @builtin(instance_index) instance: u32,
}

fn segmented_vertex(v: SegmentedPartVertex, local_position: vec3f, local_normal_basis: mat3x3f, tint: vec3f) -> PartVaryings {
    let basis = mat3x3f(part_axis(v.axes), part_axis(v.axes >> 3u), part_axis(v.axes >> 6u));
    let relative = camera_relative(v.origin) + basis * (local_position * VOXELS_PER_METER);
    let clip = entity.relative_voxel_to_clip * vec4f(relative, 1.0);
    let normal = normalize(entity.local_to_world_normal * (basis * (local_normal_basis * normalize(v.normal))));
    return PartVaryings(clip, normal, v.color * tint);
}

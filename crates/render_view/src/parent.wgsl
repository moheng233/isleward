struct Entity {
    relative_voxel_to_clip: mat4x4f,
    local_to_world_normal: mat3x3f,
    camera_grid: vec4i,
    camera_residual: vec4f,
}

@group(0) @binding(0) var<uniform> entity: Entity;

fn camera_relative(p: vec3i) -> vec3f {
    let i = entity.camera_grid.xyz;
    // Subtract before converting to f32. Use unsigned modulo for portable
    // overflow semantics, then correct the rare opposite-i32-extreme case in f32.
    let delta = bitcast<vec3i>(bitcast<vec3u>(p) - bitcast<vec3u>(i));
    let overflow = ((p ^ i) & (p ^ delta)) < vec3i(0);
    let sign = (p >> vec3u(31u)) - (i >> vec3u(31u));
    let d = vec3f(delta) + select(vec3f(0.0), vec3f(sign) * 4294967296.0, overflow);
    return d - entity.camera_residual.xyz;
}

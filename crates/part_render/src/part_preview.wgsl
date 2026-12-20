@fragment
fn fs_preview_part(v: PartVaryings) -> @location(0) vec4f {
    let len_sq = dot(v.normal, v.normal);
    let normal = v.normal * inverseSqrt(max(len_sq, 1e-20));
    let light = 0.52 + 0.48 * max(dot(normal, normalize(vec3f(-0.4, -0.6, 1.0))), 0.0);
    let tinted = mix(v.color, vec3f(0.10, 0.68, 0.70), 0.16);
    return vec4f(tinted * light, 1.0);
}

@fragment
fn fs_model(v: VsOut) -> @location(0) vec4f {
    let albedo = eval_extended(surface_input(v), materials[v.material]);
    return shade_model(v.normal, albedo);
}

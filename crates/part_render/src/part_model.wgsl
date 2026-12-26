@fragment
fn fs_model_part(v: PartVaryings) -> @location(0) vec4f {
    return shade_model(v.normal, v.color);
}

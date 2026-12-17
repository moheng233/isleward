fn material_run(at: u32, step: u32, limit: u32, summary: u32) -> u32 {
    for (var i = 0u; i < limit; i++) {
        if material_bits(at + i * step) != summary { return i; }
    }
    return limit;
}

fn quad_material(first: u32, u_step: u32, v_step: u32, w: u32, h: u32) -> u32 {
    return material_bits(first);
}

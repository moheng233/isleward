fn material_run(at: u32, step: u32, limit: u32, summary: u32) -> u32 {
    return limit;
}

fn quad_material(first: u32, u_step: u32, v_step: u32, w: u32, h: u32) -> u32 {
    var summary = material_bits(first);
    for (var j = 0u; j < h && summary != 0u; j++) {
        let start = first + j * v_step;
        for (var i = select(0u, 1u, j == 0u); i < w && summary != 0u; i++) {
            summary = gs_merge_bits(summary, material_bits(start + i * u_step));
        }
    }
    return summary;
}

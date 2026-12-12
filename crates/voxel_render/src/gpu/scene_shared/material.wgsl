// raw 的低 16 位为 Symbol；高位可携带调用方已分桶的渲染类别。
fn gs_summary_bits(raw: u32) -> u32 {
    let shape = raw & GS_SHAPE_MASK;
    if shape == 0u || shape >= GS_SHAPE_COUNT || (raw & GS_RESERVED) != 0u { return 0u; }
    let mat = (raw & GS_MATERIAL_MASK) >> GS_SYMBOL_SHIFT;
    return GS_VALID | (mat << GS_SHIFT);
}

fn gs_merge_bits(a: u32, b: u32) -> u32 { return select(0u, a, a == b); }
fn gs_recolor(word: u32, bits: u32) -> u32 { return (word & GS_GEOMETRY_MASK) | bits; }
fn gs_has_summary(word: u32) -> bool { return (word & GS_VALID) != 0u; }
fn gs_material(word: u32) -> u32 { return (word >> GS_SHIFT) & 255u; }

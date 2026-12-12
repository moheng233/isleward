// R4 keeps the same u32 geometry word and frame address. The upper bits
// travel with the physical slot/block, not the transient frame ordinal.
// The constants are injected by the Rust material_summary ABI.

fn r4_geometry(word: u32) -> u32 { return word & R4_GEOMETRY_MASK; }
fn r4_has_summary(word: u32) -> bool { return (word & R4_VALID) != 0u; }
fn r4_material(word: u32) -> u32 { return (word >> R4_MATERIAL_SHIFT) & 255u; }
fn r4_encode_material(material: u32) -> u32 {
    return R4_VALID | ((material & 255u) << R4_MATERIAL_SHIFT);
}

fn r4_xyz(word: u32) -> vec3<u32> {
    return vec3<u32>(word & 15u, (word >> 4u) & 15u, (word >> 8u) & 15u);
}

// The single-factor B arm calls this *after* B's full D32 + Q46 source cell
// reconstruction; the predicate depends on all three reconstructed axes.
// R3 can call it after decoding UV, without introducing a D32 dependency.
fn r4_use_quad_summary(word: u32, cell: vec3<i32>) -> bool {
    let dir = (word >> 18u) & 7u;
    if !r4_has_summary(word) || dir >= 6u || ((word >> 21u) & 3u) == 3u { return false; }
    let lo = vec3<i32>(r4_xyz(word));
    let a = dir / 2u;
    var hi = lo + vec3<i32>(1);
    hi[(a + 1u) % 3u] += i32((word >> 12u) & 7u);
    hi[(a + 2u) % 3u] += i32((word >> 15u) & 7u);
    return all(cell >= lo) && all(cell < hi);
}

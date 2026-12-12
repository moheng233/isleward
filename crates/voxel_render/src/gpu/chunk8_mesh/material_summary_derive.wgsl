// Compose via material_summary::mesh_shader (supplies the ABI and Symbol
// constants). Reads Chunk8 mesh.wgsl's `input: array<u32>` (GPU Gather in M1).
// halo_base is the admitted Chunk8's 1001-word record, including its origin.
const R4_OCTANT: u32 = 0x888u;
const R4_HALO_STEP: array<u32, 3> = array(1u, 10u, 100u);

fn r4_symbol_material(raw: u32) -> u32 {
    return (raw & R4_SYMBOL_MATERIAL_MASK) >> R4_SYMBOL_MATERIAL_SHIFT;
}

fn r4_eligible_symbol(raw: u32) -> bool {
    // Low 16 bits are the full Symbol; upper bits are the render class.
    let shape = raw & R4_SYMBOL_SHAPE_MASK;
    return (raw & 65535u) != 0u && (raw & R4_SYMBOL_RESERVED) == 0u &&
           shape != 0u && shape < R4_SHAPE_COUNT;
}

// Call once per source voxel with nonempty slope mask, outside its tri loop.
// OR the returned bits into *each* of that voxel's PackedSlopeTri words.
fn r4_slope_summary(raw: u32, expected_shape: u32) -> u32 {
    if !r4_eligible_symbol(raw) || expected_shape < 2u || (raw & R4_SYMBOL_SHAPE_MASK) != expected_shape {
        return 0u;
    }
    return r4_encode_material(r4_symbol_material(raw));
}

fn r4_derive_quad(word: u32, halo_base: u32) -> u32 {
    let geom = r4_geometry(word);
    let dir = (geom >> 18u) & 7u;
    let origin = input[halo_base];
    if dir >= 6u || ((geom >> 21u) & 3u) == 3u ||
       (origin & ~R4_OCTANT) != 0u || (geom & R4_OCTANT) != origin {
        return geom;
    }
    let xy = r4_xyz(geom) & vec3<u32>(7u);
    let a = dir / 2u;
    let u = (a + 1u) % 3u;
    let v = (a + 2u) % 3u;
    let w = ((geom >> 12u) & 7u) + 1u;
    let h = ((geom >> 15u) & 7u) + 1u;
    if xy[u] + w > 8u || xy[v] + h > 8u { return geom; }

    let first = halo_base + 112u + xy.x + 10u * xy.y + 100u * xy.z;
    let raw0 = input[first];
    if !r4_eligible_symbol(raw0) { return geom; }
    let material = r4_symbol_material(raw0);
    // A full axis face of a ramp participates exactly like a full cube face.
    // Shape differences do not imply material differences and do not split
    // the geometry. The producer has already decided which faces are exposed.
    for (var y = 0u; y < h; y++) {
        let row = first + y * R4_HALO_STEP[v];
        for (var x = select(0u, 1u, y == 0u); x < w; x++) {
            let raw = input[row + x * R4_HALO_STEP[u]];
            if !r4_eligible_symbol(raw) || r4_symbol_material(raw) != material {
                return geom;
            }
        }
    }
    return geom | r4_encode_material(material);
}

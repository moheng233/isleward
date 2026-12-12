use super::*;
use crate::gpu::chunk8_mesh::material_summary::{abi_wgsl, mesh_shader};

fn packed_xyz([x, y, z]: [usize; 3]) -> u32 {
    (x + 16 * y + 256 * z) as u32
}

fn quad(dir: u32, lo: [usize; 3], u: u32, v: u32, class: u32) -> u32 {
    packed_xyz(lo) | ((u - 1) << 12) | ((v - 1) << 15) | (dir << 18) | (class << 21)
}

fn slope(lo: [usize; 3], shape: u32, tri: u32) -> u32 {
    packed_xyz(lo) | (shape << 12) | (tri << 17)
}

fn symbol(shape: u32, material: u32, class: u32) -> u32 {
    shape | (material << 5) | (class << 16)
}

fn offset(p: [usize; 3]) -> usize {
    let [x, y, z] = p.map(|i| i % 8 + 1);
    1 + x + 10 * (y + 10 * z)
}

fn seed_halo(chunk: [usize; 3]) -> [u32; HALO_WORDS] {
    // Valid but wrong material outside the intended shape; this catches both
    // halo/Node16 indexing errors and accidentally scanning the opposite face.
    let mut halo = [symbol(1, 29, 0); HALO_WORDS];
    halo[0] = packed_xyz(chunk);
    halo
}

#[test]
fn all_materials_fit_without_changing_geometry_or_class() {
    let q = quad(5, [8, 8, 15], 8, 8, 2);
    let s = slope([15, 15, 15], 25, 15); // ABI maximums, not a template validity test.
    for word in [q, s] {
        for n in u8::MIN..=u8::MAX {
            let packed = with_summary(word, Some(n));
            assert_eq!(summary(packed), Some(n));
            assert_eq!(geometry(packed), word);
            assert_eq!(with_summary(packed, None), word);
            assert_eq!(
                with_summary(packed, Some(n.wrapping_add(1))),
                with_summary(word, Some(n.wrapping_add(1)))
            );
        }
    }
    assert_eq!(with_summary(q, Some(0)), q | VALID);
    assert_ne!(summary(with_summary(q, Some(0))), summary(q));
    assert_eq!((with_summary(q, Some(255)) >> 21) & 3, 2);
    assert_eq!(summary(q | (255 << MATERIAL_SHIFT)), None, "no valid bit");
}

#[test]
fn quad_spans_use_the_correct_chunk_octant_source_layer_and_axes() {
    // The mapping table is intentionally not the implementation's modulo
    // arithmetic. In particular ± directions share source-cell ownership.
    let axes = [(0usize, 1usize, 2usize), (1, 2, 0), (2, 0, 1)];
    for octant in 0..8_u32 {
        let chunk = std::array::from_fn(|a| 8 * ((octant >> a) & 1) as usize);
        for dir in 0..6_u32 {
            let (a, u, v) = axes[dir as usize / 2];
            for (span_u, span_v) in [(8usize, 8usize), (4, 5), (1, 1)] {
                let mut lo = chunk;
                lo[a] += if dir & 1 == 0 { 0 } else { 7 };
                lo[u] += 8 - span_u;
                lo[v] += 8 - span_v;
                let cls = dir % 3;
                let q = quad(dir, lo, span_u as u32, span_v as u32, cls);
                let solid = symbol(1, 255, cls);
                let mut halo = seed_halo(chunk);
                for dv in 0..span_v {
                    for du in 0..span_u {
                        let mut cell = lo;
                        cell[u] += du;
                        cell[v] += dv;
                        halo[offset(cell)] = solid;
                    }
                }
                let result = derive_from_halo(q, Kind::Quad, &halo);
                let area = span_u * span_v;
                assert_eq!(result.word, with_summary(q, Some(255)), "{dir}, {lo:?}");
                assert_eq!(result.source_loads, area as u32);
                assert_eq!(
                    verify_tree_readback(
                        result.word,
                        Kind::Quad,
                        std::iter::repeat_n(solid as u16, area)
                    ),
                    Ok(Some(255))
                );
            }
        }
    }
}

#[test]
fn full_axis_face_can_merge_cube_and_ramp_of_the_same_material() {
    // RampUpXPos has a full -Z face despite emitting sloped triangles.
    let ramp_shape = voxel::Shape::RampUpXPos.as_u8();
    assert_eq!(
        voxel::SHAPE_FACES[usize::from(ramp_shape)].axis_face_area(4),
        1.0
    );
    let q = quad(4, [0, 0, 0], 2, 2, 0);
    let mut halo = seed_halo([0; 3]);
    let full = symbol(1, 0, 0);
    let ramp = symbol(u32::from(ramp_shape), 0, 0);
    let cells = [
        ([0, 0, 0], full),
        ([1, 0, 0], ramp),
        ([0, 1, 0], full),
        ([1, 1, 0], full),
    ];
    for (at, raw) in cells {
        halo[offset(at)] = raw;
    }
    let result = derive_from_halo(q, Kind::Quad, &halo);
    assert_eq!(result.word, q | VALID);
    assert_eq!(result.source_loads, 4);
    assert_eq!(
        verify_tree_readback(
            result.word,
            Kind::Quad,
            cells.into_iter().map(|(_, raw)| raw as u16)
        ),
        Ok(Some(0))
    );
}

#[test]
fn same_class_recolor_and_uniform_mixed_uniform_transitions() {
    let q = quad(4, [0, 0, 0], 8, 8, 1);
    let mut halo = seed_halo([0; 3]);
    let full = |m| symbol(1, m, 1);
    let mut fill = |mat| {
        for y in 0..8 {
            for x in 0..8 {
                halo[offset([x, y, 0])] = full(mat);
            }
        }
        derive_from_halo(q, Kind::Quad, &halo)
    };
    let old = fill(0);
    let fresh = fill(255);
    assert_eq!(old.word, q | VALID);
    assert_eq!(fresh.word, with_summary(q, Some(255)));
    assert_eq!(geometry(old.word), geometry(fresh.word));
    assert_ne!(old.word, fresh.word);
    assert!(matches!(
        verify_tree_readback(
            old.word,
            Kind::Quad,
            std::iter::repeat_n(full(255) as u16, 64)
        ),
        Err(ProofError::PackedMismatch { .. })
    ));

    let last = offset([7, 7, 0]);
    halo[last] = full(0);
    let mixed = derive_from_halo(fresh.word, Kind::Quad, &halo);
    assert_eq!(
        mixed,
        Derived {
            word: q,
            source_loads: 64
        }
    );
    let mut raw = [full(255) as u16; 64];
    raw[63] = full(0) as u16;
    assert_eq!(
        verify_tree_readback(mixed.word, Kind::Quad, raw.into_iter()),
        Ok(None)
    );
    halo[last] = full(255);
    assert_eq!(derive_from_halo(mixed.word, Kind::Quad, &halo), fresh);

    halo[offset([1, 0, 0])] = full(0);
    assert_eq!(
        derive_from_halo(q, Kind::Quad, &halo),
        Derived {
            word: q,
            source_loads: 2
        }
    );
}

#[test]
fn slope_source_needs_a_non_air_matching_template_shape() {
    let mut halo = seed_halo([8, 0, 8]);
    let cell = [15, 1, 8];
    // Triangle index cannot change the source cell or the summary.
    for tri in 0..=15 {
        let word = slope(cell, 2, tri);
        for m in [0, 255] {
            halo[offset(cell)] = symbol(2, m, 2);
            let result = derive_from_halo(word, Kind::Slope, &halo);
            assert_eq!(result.word, with_summary(word, Some(m as u8)));
            assert_eq!(result.source_loads, 1);
            assert_eq!(
                verify_tree_readback(
                    result.word,
                    Kind::Slope,
                    [halo[offset(cell)] as u16].into_iter()
                ),
                Ok(Some(m as u8))
            );
        }
        for raw in [symbol(0, 0, 2), symbol(0, 255, 2), symbol(3, 255, 2)] {
            halo[offset(cell)] = raw;
            assert_eq!(
                derive_from_halo(word | VALID, Kind::Slope, &halo),
                Derived {
                    word,
                    source_loads: 1
                }
            );
        }
    }
}

#[test]
fn bad_spans_and_bad_symbols_never_yield_valid_summaries() {
    let mut halo = seed_halo([0; 3]);
    for q in [
        quad(4, [7, 0, 0], 2, 2, 0), // crosses the source Chunk8
        quad(4, [8, 0, 0], 2, 2, 0), // wrong octant
        quad(6, [0, 0, 0], 1, 1, 0), // invalid direction
        quad(4, [0, 0, 0], 1, 1, 3), // invalid class
    ] {
        assert_eq!(
            derive_from_halo(q | VALID, Kind::Quad, &halo),
            Derived {
                word: q,
                source_loads: 0
            }
        );
    }
    let q = quad(4, [0; 3], 2, 1, 0);
    let reserved = if SHAPE_COUNT < 32 {
        SHAPE_COUNT as u32
    } else {
        0
    };
    for invalid in [
        symbol(0, 0, 2),
        symbol(0, 29, 0),
        symbol(reserved, 29, 0),
        symbol(1, 29, 2) | (1 << 13),
        symbol(1, 29, 2) | (1 << 14),
        symbol(1, 29, 2) | (1 << 15),
    ] {
        halo[offset([1, 0, 0])] = invalid;
        assert_eq!(
            derive_from_halo(q | VALID, Kind::Quad, &halo),
            Derived {
                word: q,
                source_loads: 2
            }
        );
        assert_eq!(
            verify_tree_readback(
                q,
                Kind::Quad,
                [symbol(1, 29, 0) as u16, invalid as u16].into_iter()
            ),
            Err(ProofError::NonRenderableSource {
                index: 1,
                raw: invalid as u16
            })
        );
    }
}

#[test]
fn mesh_shader_injects_authoritative_symbol_limits() {
    let source = mesh_shader("@group(0) @binding(0) var<storage, read> input: array<u32>;");
    assert!(source.contains(&format!(
        "const R4_SHAPE_COUNT: u32 = {}u;",
        voxel::SHAPE_COUNT
    )));
    assert!(source.contains(&format!(
        "const R4_SYMBOL_RESERVED: u32 = {}u;",
        !(Symbol::SHAPE_MASK | Symbol::MATERIAL_MASK)
    )));
    assert_eq!(source.matches("const R4_SHAPE_COUNT:").count(), 1);
    assert!(source.contains("fn r4_derive_quad("));
    let abi = abi_wgsl();
    assert!(abi.contains(&format!(
        "const R4_GEOMETRY_MASK: u32 = {GEOMETRY_MASK:#010x}u;"
    )));
    assert!(abi.contains(&format!("const R4_VALID: u32 = {VALID:#x}u;")));
    assert!(abi.contains(&format!(
        "const R4_MATERIAL_SHIFT: u32 = {MATERIAL_SHIFT}u;"
    )));
}

#[test]
fn shader_helpers_validate_against_real_binding_shapes() {
    fn validate(source: &str) {
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
    }

    let mesh = mesh_shader(include_str!("../../chunk8_mesh/mesh.wgsl"));
    validate(&mesh);
    let resolve = include_str!("../resolve.wgsl");
    validate(&format!("{resolve}\n{}", abi_wgsl()));
}

#[test]
fn resolve_only_uses_summary_inside_the_original_source_rectangle() {
    let q = quad(5, [8, 8, 15], 8, 8, 0);
    let packed = with_summary(q, Some(0));
    assert_eq!(summary_for_quad_cell(packed, [8, 8, 15]), Some(0));
    assert_eq!(summary_for_quad_cell(packed, [15, 15, 15]), Some(0));
    for cell in [
        [8, 8, 16],
        [8, 8, 14],
        [7, 8, 15],
        [16, 8, 15],
        [8, 16, 15],
        [8, i32::MIN, 15],
    ] {
        assert_eq!(summary_for_quad_cell(packed, cell), None, "{cell:?}");
    }
    assert_eq!(summary_for_quad_cell(q, [8, 8, 15]), None);
}

#[test]
fn readback_rejects_wrong_visit_count_bad_template_and_uncanonical_mixed() {
    let q = quad(4, [0; 3], 2, 1, 0);
    assert_eq!(
        verify_tree_readback(q, Kind::Quad, [1].into_iter()),
        Err(ProofError::WrongCellCount {
            expected: 2,
            actual: 1
        })
    );
    let s = slope([8, 0, 0], 2, 0);
    assert_eq!(
        verify_tree_readback(s, Kind::Slope, [3].into_iter()),
        Err(ProofError::WrongTemplateSource {
            expected: 2,
            actual: 3
        })
    );
    let noncanonical = q | (255 << MATERIAL_SHIFT);
    assert_eq!(
        verify_tree_readback(noncanonical, Kind::Quad, [1, 33].into_iter()),
        Err(ProofError::PackedMismatch {
            expected: q,
            actual: noncanonical
        })
    );
}

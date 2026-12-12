use super::*;

const DRAW_B: &str = include_str!("../raster.wgsl");
const RESOLVE_B: &str = include_str!("../resolve.wgsl");

#[test]
fn encoding_endpoints_and_all_cell_bits() {
    assert_eq!(encode_hardware(0, [0, 0]), Some(0));
    assert_eq!(encode_hardware(ORDINAL_MASK, [7, 7]), Some(0x7fff_ffff));
    assert_eq!(ORDINAL_MASK, ORDINAL_CAPACITY - 1);
    assert_eq!(encode_hardware(ORDINAL_CAPACITY, [0, 0]), None);
    assert_eq!(encode_hardware(u32::MAX, [0, 0]), None);
    assert_eq!(encode_hardware(0, [8, 0]), None);
    assert_eq!(encode_hardware(0, [0, 8]), None);
    for ordinal in [0, 1, (1 << 24) + 1234, ORDINAL_MASK] {
        for u in 0..=7 {
            for v in 0..=7 {
                let uv = [u, v];
                let raw = encode_hardware(ordinal, uv).unwrap();
                assert_eq!(raw & FRONTEND_BIT, 0);
                assert_eq!(decode_visibility(raw), Visibility::Hardware { ordinal, uv });
            }
        }
    }
}

#[test]
fn published_capacity_uses_count_not_last_ordinal() {
    assert_eq!(published_capacity(0), Ok(1));
    assert_eq!(published_capacity(1), Ok(1));
    assert_eq!(published_capacity(ORDINAL_MASK as usize), Ok(ORDINAL_MASK));
    assert_eq!(
        published_capacity(ORDINAL_CAPACITY as usize),
        Ok(ORDINAL_CAPACITY)
    );
    for published in [ORDINAL_CAPACITY as usize + 1, usize::MAX] {
        assert_eq!(
            published_capacity(published),
            Err(PublishedCapacityError { published })
        );
    }
}

#[test]
fn sky_precedes_frontend_check_and_neither_queries_the_table() {
    let forbidden = |_| panic!("background or illegal front-end queried a primitive");
    assert_eq!(decode_visibility(SKY_WORD), Visibility::Sky);
    assert_eq!(canonical_visibility(SKY_WORD, forbidden), Ok(SKY_WORD));
    for raw in [FRONTEND_BIT, FRONTEND_BIT | 1, 0xffff_fffe] {
        assert_eq!(decode_visibility(raw), Visibility::ReservedFrontend { raw });
        assert_eq!(
            canonical_visibility(raw, forbidden),
            Err(VisibilityError::ReservedFrontend { raw })
        );
    }
}

#[test]
fn primitive_class_comes_only_from_table_not_bit30() {
    let nth = ORDINAL_MASK;
    for v in 4..=7 {
        let axis_raw = encode_hardware(nth, [6, v]).unwrap();
        assert_ne!(axis_raw & (1 << 30), 0);
        assert_eq!(
            canonical_visibility(axis_raw, |ordinal| {
                assert_eq!(ordinal, nth);
                Some(PrimitiveKind::Axis { extent: [8, 8] })
            }),
            Ok(nth)
        );
    }
    let slope_raw = encode_hardware(nth, [0, 0]).unwrap();
    assert_eq!(slope_raw, nth); // No legacy slope bit in raw R3 V.
    assert_eq!(
        canonical_visibility(slope_raw, |_| Some(PrimitiveKind::Slope)),
        Ok(nth | (1 << 30))
    );
    let legacy_slope_raw = slope_raw | (1 << 30);
    assert_eq!(
        canonical_visibility(legacy_slope_raw, |_| Some(PrimitiveKind::Slope)),
        Err(VisibilityError::OutsideFace {
            ordinal: nth,
            uv: [0, 4],
            kind: PrimitiveKind::Slope
        })
    );
    assert_eq!(
        canonical_visibility(slope_raw, |_| None),
        Err(VisibilityError::MissingPrimitive { ordinal: nth })
    );
}

#[test]
fn malformed_face_extents_and_offsets_are_not_normalized_away() {
    let ordinal = 42;
    let uv = [3, 6];
    let raw = encode_hardware(ordinal, uv).unwrap();
    for extent in [[3, 7], [4, 6]] {
        let kind = PrimitiveKind::Axis { extent };
        assert_eq!(
            canonical_visibility(raw, |_| Some(kind)),
            Err(VisibilityError::OutsideFace { ordinal, uv, kind })
        );
    }
    for extent in [[0, 8], [8, 9]] {
        assert_eq!(
            canonical_visibility(raw, |_| Some(PrimitiveKind::Axis { extent })),
            Err(VisibilityError::InvalidExtent { ordinal, extent })
        );
    }
    assert_eq!(
        canonical_visibility(raw, |_| Some(PrimitiveKind::Axis { extent: [4, 7] })),
        Ok(ordinal)
    );
}

// Mirrors the fragment (no epsilon or Q46 fallback); the independent
// comparator floors f64 planar coordinates before clamping its integers.
fn cell_f32(uv: [f64; 2], extent: [u32; 2]) -> [u32; 2] {
    std::array::from_fn(|i| (uv[i] as f32).clamp(0.0, (extent[i] - 1) as f32) as u32)
}

fn cell_f64(uv: [f64; 2], extent: [u32; 2]) -> [u32; 2] {
    std::array::from_fn(|i| (uv[i].floor() as i64).clamp(0, i64::from(extent[i] - 1)) as u32)
}

#[test]
fn half_open_grid_and_skirt_extrema() {
    for extent in [[1, 1], [8, 8], [8, 1], [1, 8], [2, 7]] {
        let [w, h] = extent.map(f64::from);
        assert_eq!(cell_f32([-0.001, -0.001], extent), [0, 0]);
        assert_eq!(
            cell_f32([w + 0.001, h + 0.001], extent),
            extent.map(|n| n - 1)
        );
        assert_eq!(cell_f32([w, h], extent), extent.map(|n| n - 1));
    }
    let d = 2.0_f64.powi(-20); // enough to lie on either side in f32 as well
    for boundary in 1..=7 {
        let b = f64::from(boundary);
        assert_eq!(cell_f32([b - d, b], [8, 8]), [boundary - 1, boundary]);
        assert_eq!(cell_f32([b, b + d], [8, 8]), [boundary, boundary]);
    }
}

// Perspective projection of a planar local coordinate (u,v). Homogeneous
// W = eye + tilt·(u,v), e.g. a yawed face. The f64 reference intersects
// the pixel ray by independently solving W = eye + W*tilt·screen.
fn perspective_sample(tri: [[f64; 2]; 3], extent: [u32; 2], eye: f64, tilt: [f64; 2]) -> [f64; 2] {
    let screen_weights = [0.417, 0.211, 0.372];
    let inv_w = tri.map(|uv| (eye + uv[0] * tilt[0] + uv[1] * tilt[1]).recip());
    assert!(inv_w.iter().all(|x| *x > 0.0));
    let screen = std::array::from_fn::<_, 2, _>(|axis| {
        (0..3)
            .map(|i| screen_weights[i] * tri[i][axis] * inv_w[i])
            .sum::<f64>()
    });
    let w_ray = eye / (1.0 - tilt[0] * screen[0] - tilt[1] * screen[1]);
    let reference_uv = screen.map(|p| p * w_ray);
    let recip = (0..3)
        .map(|i| screen_weights[i] * inv_w[i])
        .sum::<f64>()
        .recip();
    let uv = screen.map(|p| p * recip);
    for axis in 0..2 {
        assert!((uv[axis] - reference_uv[axis]).abs() < 1e-12);
    }
    assert_eq!(cell_f32(uv, extent), cell_f64(reference_uv, extent));
    uv
}

#[test]
fn base_and_all_skirts_have_original_perspective_cells() {
    let base = [[0.0, 0.0], [8.0, 0.0], [8.0, 8.0]];
    let uv = perspective_sample(base, [8, 8], 0.25, [0.45, 0.14]);
    // This probe would select a different cell with noperspective interpolation.
    assert_ne!(
        cell_f32(uv, [8, 8]),
        cell_f32([8.0 * (0.211 + 0.372), 8.0 * 0.372], [8, 8])
    );
    for extent in [[8, 8], [8, 1], [1, 8]] {
        let [w, h] = extent.map(f64::from);
        let e = 0.001;
        for (axis, hi, rect) in [
            (0, false, [[0.0, 0.0], [-e, 0.0], [-e, h], [0.0, h]]),
            (0, true, [[w, 0.0], [w + e, 0.0], [w + e, h], [w, h]]),
            (1, false, [[0.0, 0.0], [w, 0.0], [w, -e], [0.0, -e]]),
            (1, true, [[0.0, h], [w, h], [w, h + e], [0.0, h + e]]),
        ] {
            for [a, b, c] in [[0, 1, 2], [0, 2, 3]] {
                let tri = [rect[a], rect[b], rect[c]];
                for eye in [0.25, 4096.0] {
                    let uv = perspective_sample(tri, extent, eye, [0.45, 0.14]);
                    let cell = cell_f32(uv, extent);
                    if hi {
                        assert!(uv[axis] > f64::from(extent[axis]));
                        assert_eq!(cell[axis], extent[axis] - 1);
                    } else {
                        assert!(uv[axis] < 0.0);
                        assert_eq!(cell[axis], 0);
                    }
                }
            }
        }
    }
}

#[test]
fn rejects_missing_or_duplicated_splice_anchors() {
    const ANCHOR: &str = "    return VertexOut(clip, ordinal | slope);\n";
    for bad in [DRAW_B.replace(ANCHOR, ""), format!("{DRAW_B}\n{ANCHOR}")] {
        let err = ShaderSources::from_b(&bad, RESOLVE_B).unwrap_err();
        assert_eq!(err.anchor, "raster original clip return");
    }
}

fn validate_wgsl(source: &str) -> (naga::Module, naga::valid::ModuleInfo) {
    let module = naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
    (module, info)
}

fn bindings(module: &naga::Module) -> Vec<(naga::ResourceBinding, naga::AddressSpace)> {
    module
        .global_variables
        .iter()
        .filter_map(|(_, global)| Some((global.binding?, global.space)))
        .collect()
}

#[test]
fn validates_paired_shaders_without_changing_bindings_or_positions() {
    let candidate = ShaderSources::from_b(DRAW_B, RESOLVE_B).unwrap();
    let (raster, _) = validate_wgsl(&candidate.raster);
    let (resolve, resolve_info) = validate_wgsl(&candidate.resolve);
    let (raster_b, _) = validate_wgsl(DRAW_B);
    let (resolve_b, resolve_b_info) = validate_wgsl(RESOLVE_B);
    assert_eq!(bindings(&raster), bindings(&raster_b));
    assert_eq!(bindings(&resolve), bindings(&resolve_b));

    // The original code and order of the two clip transforms are unchanged.
    let projection = |s: &str| -> String {
        let (_, after) = s
            .split_once("    var clip = params.clip_from_rebased")
            .unwrap();
        after
            .split_once("\n    return VertexOut")
            .unwrap()
            .0
            .lines()
            .take(2)
            .collect::<Vec<_>>()
            .join("\n")
    };
    assert_eq!(projection(&candidate.raster), projection(DRAW_B));

    let vertex = raster
        .entry_points
        .iter()
        .find(|e| e.name == "vs_main")
        .unwrap();
    let ty = vertex.function.result.as_ref().unwrap().ty;
    let naga::TypeInner::Struct { members, .. } = &raster.types[ty].inner else {
        panic!("vs_main must return a struct");
    };
    assert!(members.iter().any(|m| matches!(
        m.binding,
        Some(naga::Binding::Location {
            location: 1,
            interpolation: Some(naga::Interpolation::Perspective),
            sampling: Some(naga::Sampling::Center),
            ..
        })
    )));

    for (module, info, must_read) in [
        (&resolve, &resolve_info, false),
        (&resolve_b, &resolve_b_info, true),
    ] {
        let (depth, _) = module
            .global_variables
            .iter()
            .find(|(_, global)| {
                global.binding
                    == Some(naga::ResourceBinding {
                        group: 0,
                        binding: 11,
                    })
            })
            .unwrap();
        for entry in ["resolve", "audit"] {
            let i = module
                .entry_points
                .iter()
                .position(|e| e.name == entry)
                .unwrap();
            assert_eq!(
                !info.get_entry_point(i)[depth].is_empty(),
                must_read,
                "{entry}: D32 read"
            );
        }
    }
    assert!(RESOLVE_B.contains("fn at_or_above("));
    assert!(!candidate.resolve.contains("fn at_or_above("));
    // The tree64 payload offset and frame-table category are separate fields.
    assert!(
        candidate
            .resolve
            .contains("let offset = (address & OFFSET) + rank(bits,v);")
    );
    assert!(
        candidate
            .resolve
            .contains("let slope = (info & SLOPE) != 0u;")
    );
}

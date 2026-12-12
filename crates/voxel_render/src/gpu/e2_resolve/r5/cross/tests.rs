use super::*;

#[test]
fn stable_split_and_grid_include_empty_arms() {
    const L: u32 = 65_535;
    for (ends, want) in [
        ([0, 0], [0, 1, 1, 0]),
        ([0, 1], [1, 1, 1, 0]),
        ([1, 1], [1, 1, 1, 0]),
        ([64, 65], [2, 1, 1, 0]),
        ([0, 65_537], [513, 2, 1, 0]),
    ] {
        assert_eq!(bridge::trailer(ends[0], ends[1], 65_537, L).unwrap(), want);
    }
    assert!(bridge::trailer(2, 1, 65_537, L).is_err());
    assert!(bridge::trailer(0, 65_538, 65_537, L).is_err());
    assert!(bridge::validate_capacity(bridge::R1_TOKEN_CAP + 1, L).is_err());
    assert!(bridge::validate_capacity(65_537, 1023).is_err());
}

#[test]
fn cap_math_matches_r1_backing_not_rounded_status_words() {
    let s = bridge::SparseSizes::new(65, [(65, 40, 5), (0, 0, 0)], 128 << 20, 65_535).unwrap();
    assert_eq!((s.plan, s.triangles, s.args, s.uniform), (268, 460, 44, 16));
    assert_eq!(s.total(), 788);
    assert!(bridge::SparseSizes::new(65, [(65, 66, 0), (0, 0, 0)], 128 << 20, 65_535).is_err());
    assert!(bridge::SparseSizes::new(65, [(65, 40, 5), (0, 0, 0)], 599, 65_535).is_err());
}

#[test]
fn original_r1_and_cross_shader_entries_static_validation() {
    for text in [
        bridge::source(shader::B_CULL, 65_535).unwrap(),
        shader::raster_source(shader::B_RASTER, true).unwrap(),
        shader::resolve_source(shader::B_RESOLVE, true).unwrap(),
        sparse::COMPACT.to_owned(),
    ] {
        let m = naga::front::wgsl::parse_str(&text)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&text)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&m)
        .unwrap();
    }
    let drift = shader::B_CULL.replace("fn emit_word(", "fn ignored(");
    assert!(bridge::source(&drift, 65_535).is_err());
}

#[test]
fn terminal_and_lifetime_sticky_are_independent_gates() {
    let okay = Health {
        cull: 0,
        r5_batch: 0,
        r1_current: 0,
        r1_lifetime: 0,
        live_ordinals: 65,
        live_triangles: 112,
    };
    assert!(okay.check().is_ok());
    assert!(
        Health {
            r1_lifetime: 1,
            ..okay
        }
        .check()
        .is_err()
    );
    assert!(
        Health {
            r5_batch: abi::FAULT_CAPACITY,
            ..okay
        }
        .check()
        .is_err()
    );
    let mut t = Terminal {
        seen: 0,
        words: [1, 2, 0, 4, 9, 5, 6, 12, 0, 0, 17, 11],
        r1_compact: true,
    };
    t.seen = (31 + 34) ^ 4 ^ 9 ^ 5 ^ 6 ^ 12 ^ 17 ^ 11;
    assert!(t.check().is_ok());
    t.words[11] ^= 1;
    assert!(t.check().is_err());
}

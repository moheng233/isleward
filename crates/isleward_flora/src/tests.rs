use super::*;

const BASE: TreeConfig = TreeConfig {
    seed: 73,
    height_mm: 5400,
    crown_width_mm: 4800,
    trunk_diameter_mm: 460,
    yaw_deg: 12,
    foliage: [0; 3],
    bark: [0; 3],
};

#[test]
fn yaw_is_local_periodic_and_does_not_move_the_root() {
    let a = BASE.shape().unwrap();
    let b = TreeConfig {
        yaw_deg: -348,
        ..BASE
    }
    .shape()
    .unwrap();
    let c = TreeConfig {
        yaw_deg: 102,
        ..BASE
    }
    .shape()
    .unwrap();
    assert_eq!(a, b);
    let root = a.stems[0].start;
    assert_eq!(root, c.stems[0].start);
    let quarter_turn = |point: IVec3| {
        let p = point - root;
        IVec3::new(-p.y, p.x, p.z)
    };
    for (p, q) in a.crowns.iter().zip(c.crowns) {
        assert_eq!(q.center - root, quarter_turn(p.center));
        assert_eq!((p.radii, p.tone), (q.radii, q.tone));
        assert_eq!(q.yaw_deg, (p.yaw_deg + 90) % 360);
    }
    for (p, q) in a.stems.iter().zip(c.stems) {
        assert_eq!(q.start - root, quarter_turn(p.start));
        assert_eq!(q.end - root, quarter_turn(p.end));
        assert_eq!(p.radius, q.radius);
    }
}

#[test]
fn spatial_inputs_are_bounded_and_each_fork_reaches_its_own_crown() {
    for (height_mm, crown_width_mm, trunk_diameter_mm) in [
        (1500, 1000, 250),
        (18000, 16000, 2000),
        (1500, 16000, 100),
        (18000, 1000, 100),
    ] {
        for seed in (0..1024).chain([u32::MAX]) {
            let config = TreeConfig {
                height_mm,
                crown_width_mm,
                trunk_diameter_mm,
                seed,
                yaw_deg: if seed == u32::MAX {
                    i32::MIN
                } else {
                    41 * seed as i32
                },
                ..BASE
            };
            let tree = config.shape().unwrap();
            let bound = tree.size_cells * CELL_MM;
            assert_eq!(
                tree.stems[0].start,
                tree.root_cell * CELL_MM + IVec3::new(62, 62, 0)
            );
            for stem in tree.stems {
                assert!(
                    stem.end.z - stem.start.z >= height_mm as i32 / 200,
                    "{config:?} {stem:?}"
                );
                assert!(stem.radius > 0);
                let width = IVec3::new(stem.radius, stem.radius, 0);
                assert!((stem.start.min(stem.end) - width).cmpge(IVec3::ZERO).all());
                assert!((stem.start.max(stem.end) + width).cmple(bound).all());
            }
            for stems in tree.stems[..TRUNK].windows(2) {
                assert_eq!(stems[0].end, stems[1].start);
                assert!(stems[0].radius > stems[1].radius);
            }
            let (limbs, remainder) = tree.stems[TRUNK..].as_chunks::<2>();
            assert!(remainder.is_empty());
            assert_eq!(limbs.len(), LIMBS);
            for (i, limb) in limbs.iter().enumerate() {
                let host = tree.stems[if i < 4 { 1 } else { 2 }];
                let axis = (host.end - host.start).as_vec3().normalize();
                let offset = (limb[0].start - host.start).as_vec3();
                assert!(offset.cross(axis).length() <= 2.);
                assert!(offset.dot(axis) >= 0.);
                assert_eq!(limb[0].end, limb[1].start);
                assert!(limb[0].radius > limb[1].radius);
            }
            for (i, c) in tree.crowns.iter().enumerate() {
                assert!(c.radii.cmpgt(IVec3::ZERO).all());
                let rotated = IVec3::new(c.radii.x, c.radii.x, c.radii.z);
                assert!((c.center - rotated).cmpge(IVec3::ZERO).all());
                assert!(
                    (c.center + rotated)
                        .cmple(IVec3::new(bound.x, bound.y, height_mm as i32))
                        .all()
                );
                let stem = if i == LIMBS {
                    TRUNK - 1
                } else {
                    TRUNK + i * 2 + 1
                };
                assert_eq!(tree.stems[stem].end, c.center);
            }
            let tip = tree.crowns[LIMBS];
            assert_eq!(tip.center.z + tip.radii.z, height_mm as i32);
        }
    }
    for bad in [
        TreeConfig {
            height_mm: u32::MAX,
            ..BASE
        },
        TreeConfig {
            crown_width_mm: 0,
            ..BASE
        },
        TreeConfig {
            trunk_diameter_mm: u32::MAX,
            ..BASE
        },
    ] {
        assert!(bad.shape().is_err());
    }
}

#[test]
fn seeds_change_silhouette_without_moving_the_root_or_changing_extent() {
    let first = BASE.shape().unwrap();
    let mut measures = Vec::new();
    for seed in 0..512 {
        let shape = TreeConfig { seed, ..BASE }.shape().unwrap();
        assert_eq!(
            (shape.root_cell, shape.size_cells),
            (first.root_cell, first.size_cells)
        );
        let lower = shape
            .crowns
            .map(|c| c.center - c.radii)
            .into_iter()
            .reduce(IVec3::min)
            .unwrap();
        let upper = shape
            .crowns
            .map(|c| c.center + c.radii)
            .into_iter()
            .reduce(IVec3::max)
            .unwrap();
        let shank = shape.stems[2].end - shape.stems[0].start;
        let lean = shank.truncate().as_vec2().length() as i32;
        let fork = shape.stems[0].end.z;
        let width = (upper - lower).truncate().max_element();
        let depth = upper.z - lower.z;
        let imbalance = (upper + lower - 2 * shape.stems[0].start)
            .truncate()
            .abs()
            .max_element();
        measures.push([lean, fork, width, depth, imbalance]);
    }
    for (i, minimum) in [470, 690, 600, 700, 600].into_iter().enumerate() {
        let low = measures.iter().map(|sample| sample[i]).min().unwrap();
        let high = measures.iter().map(|sample| sample[i]).max().unwrap();
        assert!(high - low >= minimum, "channel {i}: {low}..{high}");
    }
}

#[test]
fn generator_v2_fixed_shape() {
    assert_eq!(GENERATOR_VERSION, 2);
    let shape = BASE.shape().unwrap();
    assert_eq!(shape.root_cell, IVec3::new(21, 21, 0));
    assert_eq!(shape.size_cells, IVec3::new(43, 43, 44));
    let mut fingerprint = 0x811c9dc5_u32;
    let mut feed = |values: [i32; 3]| {
        for value in values {
            fingerprint = (fingerprint ^ value as u32).wrapping_mul(0x01000193);
        }
    };
    for stem in shape.stems {
        feed(stem.start.to_array());
        feed(stem.end.to_array());
        feed([stem.radius, 0, 0]);
    }
    for crown in shape.crowns {
        feed(crown.center.to_array());
        feed(crown.radii.to_array());
        feed([crown.yaw_deg, i32::from(crown.tone), 0]);
    }
    assert_eq!(fingerprint, 1_330_375_868);
}

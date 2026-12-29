use super::*;

fn rim() -> Vec<Collider> {
    vec![
        brick([-0.75, -0.5, -0.125], [-0.25, 0.5, 0.]),
        brick([0.25, -0.5, -0.125], [0.75, 0.5, 0.]),
        brick([-0.75, -1., -0.125], [0.75, -0.5, 0.]),
        brick([-0.75, 0.5, -0.125], [0.75, 1., 0.]),
    ]
}

fn horizontal_sites(scene: &[Body], s: &Substep, xs: &[f64], y: f64, z: f64) {
    assert_eq!(s.rows.len(), 2 * xs.len(), "{:?}", s.rows);
    let deck = by_id(scene, 1);
    for &x in xs {
        for y in [-y, y] {
            let point = DVec3::new(x, y, z);
            let row = s
                .rows
                .iter()
                .find(|r| r.net.point.distance(point) < EPS)
                .unwrap_or_else(|| panic!("missing {point:?}: {:?}", s.rows));
            let tile = &deck.colliders[row.leaves[side(row, 1)]];
            assert!(
                point.cmpge(tile.min).all() && point.cmple(tile.max).all() && z == tile.max.z,
                "source {tile:?} for {row:?}"
            );
            assert!(normal_from(row, 1).distance(Z) < EPS && row.net.penetration <= PENETRATION_M);
        }
    }
}

#[test]
fn open_hole_passes_a_narrow_insert_but_its_floor_supports_the_same_insert() {
    let half = DVec3::new(0.125, 0.375, 0.125);
    let mut insert = cargo(half, ZERO);
    insert.linear = -12. * Z;
    orders([floor(rim()), insert], |mut scene| {
        let audit = Run::default().step(&mut scene);
        assert!(audit.substeps.iter().all(|s| s.rows.is_empty()));
        let b = by_id(&scene, 2);
        assert!(b.center().z - half.z < -0.125);
        assert!(b.linear.distance((-12. - 9.81 * DT) * Z) < EPS && b.angular == ZERO);
    });
    let mut tiles = rim();
    tiles.push(brick([-0.75, -1., -0.25], [0.75, 1., -0.125]));
    orders([floor(tiles), cargo(half, -0.125 * Z)], |mut scene| {
        let audit = Run::default().step(&mut scene);
        let first = &audit.substeps[0];
        horizontal_sites(&scene, first, &[-0.125, 0.125], 0.375, -0.125);
        assert!(
            first
                .rows
                .iter()
                .any(|r| r.net.normal_impulse > REPORT_IMPULSE_NS)
        );
        assert!(by_id(&scene, 2).center().z.abs() < SKIN);
    });
}

#[test]
fn a_bridge_loads_both_disconnected_pads_without_a_point_in_the_hole() {
    let bridge = cargo(DVec3::new(0.875, 0.375, 0.125), ZERO);
    orders([floor(rim()), bridge], |mut scene| {
        let audit = Run::default().step(&mut scene);
        let first = &audit.substeps[0];
        horizontal_sites(&scene, first, &[-0.75, -0.25, 0.25, 0.75], 0.375, 0.);
        for direction in [-1., 1.] {
            assert!(
                first
                    .rows
                    .iter()
                    .any(|r| direction * r.net.point.x >= 0.25 - EPS
                        && r.net.normal_impulse > REPORT_IMPULSE_NS)
            );
        }
        for row in audit.substeps.iter().flat_map(|s| &s.rows) {
            assert!(row.net.point.x.abs() >= 0.25 - EPS, "{row:?}");
        }
    });
}

#[test]
fn a_real_riser_blocks_the_path_that_a_coplanar_seam_leaves_open() {
    for height in [0., 0.125] {
        let deck = floor([
            brick([-2., -2., -0.25], [2., 0., 0.]),
            brick([-2., 0., -0.5], [2., 2., height]),
        ]);
        let mut load = cargo(DVec3::new(0.375, 0.25, 0.125), -0.375 * Y);
        load.linear = 16. * Y;
        orders([deck, load], |mut scene| {
            let audit = Run::default().step(&mut scene);
            let b = by_id(&scene, 2);
            let mut blocked = false;
            for r in audit.substeps.iter().flat_map(|s| &s.rows) {
                let n = normal_from(r, 1);
                if height == 0. {
                    assert!(n.distance(Z) < EPS, "seam: {r:?}");
                } else if n.y < -0.99 && r.net.normal_impulse > REPORT_IMPULSE_NS {
                    let tile = &by_id(&scene, 1).colliders[r.leaves[side(r, 1)]];
                    assert_eq!(tile.max.z, height);
                    assert!((-SKIN..=height + SKIN).contains(&r.net.point.z), "{r:?}");
                    blocked = true;
                }
            }
            if height == 0. {
                assert!(b.center().y + 0.25 > 0. && b.linear.y > 15., "{b:?}");
            } else {
                assert!(blocked && b.linear.y < 12., "{b:?}");
            }
        });
    }
}

#[test]
fn sloping_edge_keeps_both_local_depths_and_no_buried_seam_vertex() {
    let deck = floor([
        brick([-2., -1., -0.5], [0., 1., 0.]),
        brick([0., -1., -0.75], [2., 1., 0.]),
    ]);
    let half = DVec3::new(0.5, 0.25, 0.125);
    let mut load = cargo(half, ZERO);
    load.pose.rotation = DQuat::from_rotation_y(-5e-9) * DQuat::from_rotation_x(1.6e-4);
    load.pose.translation = DVec3::new(-0.5, -0.25, -2e-9) + load.pose.rotation * half;
    let edge = [-half, -half + DVec3::X].map(|p| load.pose.point(p));
    assert!(edge[0].z < -PENETRATION_M && (0. ..SKIN).contains(&edge[1].z));
    orders([deck, load], |mut scene| {
        let audit = Run::default().step(&mut scene);
        let rows = &audit.substeps[0].rows;
        assert_eq!(rows.len(), 2, "{rows:?}");
        for p in edge {
            let point = p - 0.5 * p.z * Z;
            let row = rows
                .iter()
                .find(|r| r.net.point.distance(point) < EPS)
                .unwrap_or_else(|| panic!("missing {point:?}: {rows:?}"));
            let tile = &by_id(&scene, 1).colliders[row.leaves[side(row, 1)]];
            assert!((tile.min.x..=tile.max.x).contains(&p.x));
            assert!(normal_from(row, 1).distance(Z) < EPS);
            assert!(
                (row.net.penetration - (-p.z).max(0.)).abs() < 1e-14,
                "{p:?}: {row:?}"
            );
        }
    });
}

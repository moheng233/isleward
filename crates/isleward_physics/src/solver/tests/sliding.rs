use super::*;
use crate::{DT, geometry::Geometry, traction::Drive};
use glam::IVec3;
use voxel::{Symbol, VoxelModel};

const START: DVec3 = DVec3::new(1.875, -0.5, 0.);

fn deck(size: i32) -> Body {
    let mut floor = body(1, DVec3::ZERO, 0., DVec3::ZERO);
    let mut tiles = Vec::new();
    for x in (-40..40).step_by(size as usize) {
        for y in (-40..40).step_by(size as usize) {
            let min = DVec3::new(x as f64, y as f64, -0.5);
            tiles.push(Collider::cuboid(
                min,
                min + DVec3::new(size as f64, size as f64, 0.5),
            ));
        }
    }
    floor.colliders = tiles.into();
    floor
}

fn load(yaw: f64, pitch: f64, roll: f64) -> Body {
    // 保留跨四块的底面和偏心配重；单盒在整块平面上无法复现接缝冲量。
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    for z in 0..6 {
        for y in -3..3 {
            for x in -4..4 {
                let dense = match (x, y, z) {
                    (-1 | 0, -3, 2 | 4) => true,
                    (-3 | 2, _, _) => false,
                    _ => x == -4 || x == 3 || z == 0 || z == 5,
                };
                edit.set(
                    IVec3::new(x, y, z),
                    Symbol::cube(if dense { 23 } else { 31 }),
                )
                .unwrap();
            }
        }
    }
    edit.publish();
    let geometry = Geometry::compile(&model.snapshot(), None, |m| {
        if m.0 == 23 { 2700. } else { 1000. }
    });
    let mut load = body(2, START, 1., -9.81 * DVec3::Z);
    load.mass = geometry.mass();
    load.colliders = geometry.colliders().into();
    assert_eq!(load.colliders.len(), 4);
    load.pose.rotation =
        DQuat::from_rotation_z(yaw) * DQuat::from_rotation_y(roll) * DQuat::from_rotation_x(pitch);
    let up = load.pose.rotation.conjugate() * DVec3::Z;
    load.pose.translation.z = up.x.abs() * 0.5 + up.y.abs() * 0.375;
    load
}

fn tile(kind: voxel::ShapeKind, base: voxel::Face) -> Symbol {
    use voxel::{MaterialId, Orientation, Spin, StateId};
    Symbol::new(
        StateId::for_orientation(
            kind,
            Orientation {
                base,
                spin: Spin::Deg0,
            },
        ),
        MaterialId(1),
    )
}

#[test]
fn tiled_hulls_keep_only_supported_corners_in_either_order() {
    use crate::{CELL, geometry::cell_colliders};
    use voxel::{Face, ShapeKind};
    let mut top = body(2, DVec3::ZERO, 1., DVec3::ZERO);
    top.colliders = cell_colliders(IVec3::ZERO, tile(ShapeKind::InnerCorner, Face::NegZ)).into();
    top.pose.rotation = DQuat::from_rotation_z(0.37);
    top.pose.translation = top.pose.rotation * DVec3::new(-0.5, -0.5, 0.) * CELL;
    let corners =
        [DVec3::ZERO, DVec3::X, DVec3::Y, DVec3::X + DVec3::Y].map(|p| top.pose.point(p * CELL));
    for missing in [false, true] {
        let mut support = Vec::new();
        for x in [-1, 0] {
            for y in [-1, 0] {
                if !missing || x != 0 || y != 0 {
                    support.extend(cell_colliders(
                        IVec3::new(x, y, -1),
                        tile(ShapeKind::Ramp, Face::PosZ),
                    ));
                }
            }
        }
        let mut floor = body(1, DVec3::ZERO, 0., DVec3::ZERO);
        floor.colliders = support.into();
        for reverse in [false, true] {
            let mut bodies = [floor.clone(), top.clone()];
            if reverse {
                bodies.reverse();
                for b in &mut bodies {
                    Arc::make_mut(&mut b.colliders).reverse();
                }
            }
            let mut rows = Vec::new();
            collect_contacts(
                &mut BroadPhase::default(),
                &bodies,
                &mut rows,
                ContactPass::Refresh,
            );
            if !missing {
                assert_eq!(rows.len(), 4);
            }
            for p in corners {
                let covered = !missing || p.x < 0. || p.y < 0.;
                assert_eq!(
                    rows.iter().any(|r| r.point.distance(p) < EPS),
                    covered,
                    "corner {p}"
                );
            }
            if missing {
                assert!(rows.iter().all(|r| r.point.x <= EPS || r.point.y <= EPS));
            }
        }
    }
}

#[test]
fn mixed_box_and_hull_share_only_covered_vertices_on_a_tiled_plane() {
    use crate::{CELL, geometry::cell_colliders};
    use voxel::{Face, ShapeKind};
    for missing in [false, true] {
        let mut floor = body(1, DVec3::ZERO, 0., DVec3::ZERO);
        floor.colliders = (-1..=1)
            .flat_map(|x| (0..=1).map(move |y| IVec3::new(x, y, -1)))
            .filter(|p| !missing || p.x != -1 || p.y != 0)
            .flat_map(|p| cell_colliders(p, tile(ShapeKind::InnerCorner, Face::PosZ)))
            .collect();
        for (wing, count) in [(ShapeKind::Ramp, 4), (ShapeKind::InnerCorner, 6)] {
            let mut load = body(2, CELL * DVec3::new(-0.5, 0.25, 0.), 1., -DVec3::Z);
            let mut pieces = vec![Collider::cuboid(DVec3::ZERO, DVec3::splat(CELL))];
            pieces.extend(cell_colliders(IVec3::X, tile(wing, Face::NegZ)));
            load.colliders = pieces.into();
            for reverse in [false, true] {
                let mut bodies = [floor.clone(), load.clone()];
                if reverse {
                    bodies.reverse();
                    for b in &mut bodies {
                        Arc::make_mut(&mut b.colliders).reverse();
                    }
                }
                let mut rows = Vec::new();
                collect_contacts(
                    &mut BroadPhase::default(),
                    &bodies,
                    &mut rows,
                    ContactPass::Refresh,
                );
                for x in [-0.5, 1.5] {
                    for y in [0.25, 1.25] {
                        let p = CELL * DVec3::new(x, y, 0.);
                        assert_eq!(
                            rows.iter().any(|r| r.point.distance(p) < EPS),
                            !missing || x > 0. || y > 1.,
                            "missing={missing} reverse={reverse} p={p:?} rows={:?}",
                            rows.iter().map(|r| (r.pair, r.point)).collect::<Vec<_>>()
                        );
                    }
                }
                if missing {
                    assert!(
                        rows.iter()
                            .all(|r| r.point.x >= -EPS || r.point.y >= CELL - EPS)
                    );
                    for (x, y) in [(0., 0.25), (-0.5, 1.)] {
                        let p = CELL * DVec3::new(x, y, 0.);
                        assert!(rows.iter().any(|r| r.point.distance(p) < EPS), "{p:?}");
                    }
                } else {
                    assert_eq!(rows.len(), count, "{wing:?} reverse={reverse}");
                    for (i, row) in rows.iter().enumerate() {
                        assert!(rows[..i].iter().all(|r| r.point != row.point));
                        let p = row.point / CELL;
                        assert!([-0.5, 0.5, 1.5].contains(&p.x) && [0.25, 1.25].contains(&p.y));
                    }
                }
            }
        }
    }
}

#[test]
fn free_deck_keeps_the_witnesses_of_a_rolling_edge_not_the_tile_seams() {
    use crate::{CELL, geometry::cell_colliders};
    use voxel::{Face, ShapeKind};
    let mut roller = body(2, CELL * DVec3::new(-0.5, 0.25, 0.), 1., -DVec3::Z);
    roller.pose.rotation = DQuat::from_rotation_x(0.27);
    roller.colliders = cell_colliders(IVec3::ZERO, tile(ShapeKind::Ramp, Face::NegZ)).into();
    for complete in [true, false] {
        let mut floor = body(1, DVec3::ZERO, 2., -DVec3::Z);
        floor.colliders = (-1..=if complete { 0 } else { -1 })
            .flat_map(|x| {
                cell_colliders(
                    IVec3::new(x, 0, -1),
                    tile(ShapeKind::InnerCorner, Face::PosZ),
                )
            })
            .collect();
        for reverse in [false, true] {
            let mut bodies = [floor.clone(), roller.clone()];
            if reverse {
                bodies.reverse();
                for b in &mut bodies {
                    Arc::make_mut(&mut b.colliders).reverse();
                }
            }
            let mut rows = Vec::new();
            collect_contacts(
                &mut BroadPhase::default(),
                &bodies,
                &mut rows,
                ContactPass::Refresh,
            );
            let right = if complete { 0.5 } else { 0. };
            for x in [-0.5, right] {
                let p = CELL * DVec3::new(x, 0.25, 0.);
                assert!(rows.iter().any(|r| r.point.distance(p) < EPS), "edge {p}");
            }
            assert!(rows.iter().all(|r| r.point.x <= right * CELL + EPS));
            if complete {
                assert_eq!(rows.len(), 2);
            }
        }
    }
}

#[test]
fn tilted_edge_keeps_its_local_depth_across_a_tiled_plane() {
    use crate::{CELL, geometry::cell_colliders};
    use voxel::{Face, ShapeKind};
    let mut floor = body(1, DVec3::ZERO, 0., DVec3::ZERO);
    floor.colliders = (-1..=0)
        .flat_map(|x| {
            (-2..=0).flat_map(move |y| {
                cell_colliders(IVec3::new(x, y, -1), tile(ShapeKind::Ramp, Face::PosZ))
            })
        })
        .collect();
    let mut top = body(2, DVec3::ZERO, 1., DVec3::ZERO);
    top.colliders = cell_colliders(IVec3::ZERO, tile(ShapeKind::InnerCorner, Face::NegZ)).into();
    top.pose.rotation = DQuat::from_rotation_z(1.)
        * DQuat::from_rotation_x(-1.6e-4)
        * DQuat::from_rotation_y(-4.5e-8);
    top.pose.translation =
        DVec3::new(-0.05, -0.102, -7e-10) - top.pose.rotation * (DVec3::Y * CELL);
    let edge = [DVec3::Y, DVec3::Y + DVec3::X].map(|p| top.pose.point(p * CELL));
    assert!(edge[0].z < -PENETRATION_M && (0. ..SKIN).contains(&edge[1].z));
    for bodies in [[floor.clone(), top.clone()], [top, floor]] {
        let mut rows = Vec::new();
        collect_contacts(
            &mut BroadPhase::default(),
            &bodies,
            &mut rows,
            ContactPass::Refresh,
        );
        assert_eq!(rows.len(), 2);
        for p in edge {
            let midpoint = p - 0.5 * p.z * DVec3::Z;
            assert!(rows.iter().any(|r| r.point.distance(midpoint) < EPS
                && r.normal.cross(DVec3::Z).length() < EPS
                && (r.depth - (-p.z).max(0.)).abs() < 1e-14));
        }
    }
}

#[test]
fn tilted_hull_only_loads_the_edge_within_the_contact_band() {
    use crate::{CELL, geometry::cell_colliders};
    use voxel::{Face, MaterialId, Orientation, ShapeKind, Spin, StateId};
    let mut floor = body(1, DVec3::ZERO, 0., DVec3::ZERO);
    let mut top = body(2, DVec3::new(0.072, -0.143, 1.5e-8), 1., DVec3::ZERO);
    top.colliders = cell_colliders(IVec3::ZERO, tile(ShapeKind::Ramp, Face::NegZ)).into();
    top.pose.rotation = DQuat::from_rotation_x(-6e-8) * DQuat::from_rotation_z(1.14);
    for staggered in [false, true] {
        let mut support = Vec::new();
        for x in -1..=0 {
            for y in -2..=0 {
                let spin = if staggered {
                    Spin::ALL[(x + 2 * y + 12) as usize % 4]
                } else {
                    Spin::Deg0
                };
                let state = StateId::for_orientation(
                    ShapeKind::InnerCorner,
                    Orientation {
                        base: Face::PosZ,
                        spin,
                    },
                );
                support.extend(cell_colliders(
                    IVec3::new(x, y, -1),
                    Symbol::new(state, MaterialId(1)),
                ));
            }
        }
        floor.colliders = support.into();
        if staggered {
            // PVS-TILT-001 第 18 刻的入射状态；判据仅取决于四角在底板坐标系的高度。
            floor.pose.rotation = DQuat::from_rotation_y(-0.18);
            top.pose.translation = DVec3::new(
                0.07058101602731068,
                -0.1427462160759061,
                0.01284360956139291,
            );
            top.pose.rotation = DQuat::from_xyzw(
                -0.048621452038443896,
                -0.07559171917355408,
                0.5387786459830703,
                0.8376391926281324,
            );
            top.linear = DVec3::new(
                -0.028270431851709146,
                -0.19557157065810124,
                -0.021704220923796314,
            );
            top.angular = DVec3::new(
                0.011454769259315925,
                -0.3768210213916032,
                1.2930219205823585,
            );
        }
        let n = floor.pose.rotation * DVec3::Z;
        let edge = [DVec3::X, DVec3::X + DVec3::Y].map(|p| top.pose.point(p * CELL));
        for p in [DVec3::ZERO, DVec3::Y] {
            assert!(top.pose.point(p * CELL).dot(n) > SKIN);
        }
        assert!(edge.iter().all(|p| (0. ..=SKIN).contains(&p.dot(n))));
        for bodies in [[floor.clone(), top.clone()], [top.clone(), floor.clone()]] {
            let mut rows = Vec::new();
            collect_contacts(
                &mut BroadPhase::default(),
                &bodies,
                &mut rows,
                ContactPass::Refresh,
            );
            assert_eq!(rows.len(), 2, "staggered={staggered}");
            for p in edge {
                let midpoint = p - 0.5 * p.dot(n) * n;
                assert!(
                    rows.iter()
                        .any(|c| c.point.distance(midpoint) < EPS
                            && c.normal.cross(n).length() < EPS)
                );
            }
        }
    }
}

#[test]
fn rotating_hull_rechecks_the_opposite_edge_before_the_tick_ends() {
    use voxel::{Face, MaterialId, Orientation, ShapeKind, Spin, StateId};
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    let shape = StateId::for_orientation(
        ShapeKind::OuterCorner,
        Orientation {
            base: Face::NegZ,
            spin: Spin::Deg0,
        },
    );
    edit.set(IVec3::ZERO, Symbol::new(shape, MaterialId(1)))
        .unwrap();
    edit.publish();
    let geometry = Geometry::compile(&model.snapshot(), None, |_| 1000.);
    let floor = deck(80);
    let mut top = body(2, DVec3::ZERO, 1., DVec3::ZERO);
    top.colliders = geometry.colliders().into();
    top.mass = geometry.mass();
    let angle = 0.00025;
    let speed = 0.05;
    let crossing = angle / speed;
    top.pose.rotation = DQuat::from_rotation_y(-angle);
    top.angular = DVec3::Y * speed;
    top.linear = top.angular.cross(top.center());
    let next = |a: &Body, b: &Body| safe_interval(a, &a.colliders[0], b, &b.colliders[0], DT);
    for mut bodies in [[floor.clone(), top.clone()], [top.clone(), floor.clone()]] {
        let t = next(&bodies[0], &bodies[1]);
        assert!((t - crossing).abs() < 1e-12, "{t} vs {crossing}");
        let contacts = step_with_diagnostics(&mut bodies, DT).unwrap();
        assert!(
            contacts.iter().any(|c| (c.time - crossing).abs() < 1e-12
                && c.point.x > 0.99 * crate::CELL
                && c.normal_impulse > 0.),
            "{contacts:?}"
        );
    }
    top.angular = DVec3::Z * speed;
    top.linear = DVec3::ZERO;
    assert_eq!(next(&top, &floor), DT);
}

#[test]
fn near_plane_spin_does_not_subdivide_tangential_motion() {
    let mut box_ = body(2, DVec3::Z * (0.5 + 1.1 * SKIN), 1., DVec3::ZERO);
    box_.linear = DVec3::Y * 16.;
    box_.angular = DVec3::Z * 2.;
    let bodies = [deck(80), box_];
    let mut broad = BroadPhase::default();
    let pairs = broad.pairs(&bodies, DT);
    assert_eq!(pairs.len(), 1);
    let Pair { a, b, ca, cb } = pairs[0];
    assert_eq!(
        safe_interval(
            &bodies[a],
            &bodies[a].colliders[ca],
            &bodies[b],
            &bodies[b].colliders[cb],
            DT
        ),
        DT
    );
}

#[test]
fn flat_launch_matches_unbroken_floor_until_stopped() {
    for (yaw, down, angle) in [(0.56, 1.2, 0_f64), (0.01, 0.25, 0.), (0.17, 0., 0.24)] {
        let mut b = load(yaw, 0., 0.);
        b.linear = DVec3::new(angle.sin(), angle.cos(), -down).normalize() * 16.;
        let mut tiled = [deck(4), b.clone()];
        let mut reference = [deck(80), b];
        let mut broad = BroadPhase::default();
        let mut unbroken = BroadPhase::default();
        for tick in 0..165 {
            let reports = broad.step_with_diagnostics(&mut tiled, DT).unwrap();
            unbroken.step(&mut reference, DT).unwrap();
            assert!(broad.step_stats().sweep_queries < 32, "tick {tick}");
            assert!(
                reports.iter().all(|c| c.normal.z > 1. - EPS),
                "tick {tick}: {reports:?}"
            );
            assert!(
                tiled[1]
                    .pose
                    .translation
                    .abs_diff_eq(reference[1].pose.translation, 1e-7),
                "tick {tick}"
            );
            assert!(
                tiled[1].linear.abs_diff_eq(reference[1].linear, 1e-7),
                "tick {tick}"
            );
            assert!(
                tiled[1].angular.abs_diff_eq(reference[1].angular, 1e-7),
                "tick {tick}"
            );
        }
        assert!(tiled[1].sleeping);
    }
}

fn tractor() -> Drive {
    Drive {
        max_force: 60000.,
        max_torque: 48000.,
        max_speed: 10.,
        max_spin: 4.,
        response: 18.,
    }
}

#[test]
fn towing_and_turning_across_seams_does_not_kick_the_load_up() {
    let drive = tractor();
    let grip = DVec3::new(-0.18, -0.375, 0.375);
    for (yaw, tilt, rate, spin) in [(0., 0., 2., 0.), (0.3, 0.02, 5., 2.5)] {
        let mut bodies = [deck(4), load(yaw, tilt, 0.)];
        let initial = bodies[1].pose.rotation;
        let mut broad = BroadPhase::default();
        let mut crossed = false;
        for tick in 0..300 {
            let t = tick as f64 * DT;
            let offset = (t * rate).sin();
            drive.track(
                &mut bodies[1],
                grip,
                START + DVec3::new(grip.x + 2. * offset, grip.y + 1.2 * offset, grip.z - 0.25),
                DQuat::from_rotation_z(spin * t) * initial,
                DVec3::ZERO,
                DT,
            );
            broad.step(&mut bodies, DT).unwrap();
            assert!(broad.step_stats().sweep_queries < 32, "tick {tick}");
            assert!(
                bodies[1].linear.z.abs() < 0.5,
                "tick {tick}: {:?}",
                bodies[1].linear
            );
            crossed |= bodies[1].pose.translation.y > 0.3;
        }
        assert!(crossed);
    }
}

#[test]
fn tiled_part_floor_matches_solid_floor_while_towing_and_rotating() {
    let mut floor = deck(4);
    let local = Geometry::default().collision_tree(floor.colliders.iter().cloned());
    floor.colliders = local.colliders().clone();
    let mut tiled = BroadPhase::default();
    tiled.set_local(floor.id, Some(local));
    let mut solid = BroadPhase::default();
    let mut a = [floor, load(0.3, 0.02, 0.)];
    let mut b = [deck(80), a[1].clone()];
    let initial = a[1].pose.rotation;
    let grip = DVec3::new(-0.18, -0.375, 0.375);
    let drive = tractor();
    for tick in 0..300 {
        let t = tick as f64 * DT;
        let offset = (t * 5.).sin();
        for load in [&mut a[1], &mut b[1]] {
            drive.track(
                load,
                grip,
                START + grip + DVec3::new(2. * offset, 1.2 * offset, -0.25),
                DQuat::from_rotation_z(2.5 * t) * initial,
                DVec3::ZERO,
                DT,
            );
        }
        let events = tiled.step_with_diagnostics(&mut a, DT).unwrap();
        solid.step(&mut b, DT).unwrap();
        assert!(events.iter().all(|c| c.penetration < 1e-5), "tick {tick}");
        assert!(
            a[1].pose
                .translation
                .abs_diff_eq(b[1].pose.translation, 1e-7),
            "tick {tick}"
        );
        assert!(a[1].linear.abs_diff_eq(b[1].linear, 1e-7), "tick {tick}");
        assert!(a[1].angular.abs_diff_eq(b[1].angular, 1e-7), "tick {tick}");
    }
}

#[test]
fn tilted_landing_does_not_hit_a_buried_tile_edge() {
    let mut b = load(0.01, 0.03, 0.12);
    b.pose.translation.z += 0.3;
    b.linear = DVec3::new(0.5_f64.sin(), 0.5_f64.cos(), -0.3).normalize() * 16.;
    let mut bodies = [deck(4), b];
    let mut broad = BroadPhase::default();
    for tick in 0..23 {
        broad.step(&mut bodies, DT).unwrap();
        assert!(broad.step_stats().sweep_queries < 32, "tick {tick}");
    }
    assert!(bodies[1].linear.z.abs() < 0.1, "{:?}", bodies[1].linear);
    assert!(bodies[1].linear.y > 8.);
}

#[test]
fn nearly_flush_box_keeps_the_far_edge_across_unequal_tiles() {
    let mut floor = body(1, DVec3::ZERO, 0., DVec3::ZERO);
    floor.colliders = Arc::from([
        Collider::cuboid(DVec3::new(-4., -2., -0.5), DVec3::new(0., 2., 0.)),
        Collider::cuboid(DVec3::new(0., -2., -0.75), DVec3::new(4., 2., 0.)),
    ]);
    let mut b = body(2, DVec3::new(0.46, 0., 0.5 + 0.475 * SKIN), 1., DVec3::ZERO);
    b.pose.rotation = DQuat::from_rotation_y(-0.8 * SKIN);
    b.linear = -DVec3::Z;
    for mut bodies in [[floor.clone(), b.clone()], [b, floor]] {
        let events = step_with_diagnostics(&mut bodies, DT).unwrap();
        assert!(
            events.iter().any(|c| c.time == 0. && c.point.x > 0.9),
            "{events:?}"
        );
        assert!(events.iter().all(|c| c.penetration < SKIN));
    }
}

#[test]
fn slanted_footprint_keeps_the_three_corners_in_contact() {
    let mut floor = body(1, DVec3::ZERO, 0., DVec3::ZERO);
    floor.colliders = Arc::from([
        Collider::cuboid(DVec3::new(-4., -4., -0.5), DVec3::new(0., 0., 0.)),
        Collider::cuboid(DVec3::new(0., -4., -0.75), DVec3::new(4., 0., 0.)),
    ]);
    let mut b = load(0., -0.30 * SKIN, -0.76 * SKIN);
    b.pose.translation = DVec3::new(0.04, -1.6, 0.59 * SKIN);
    b.linear = DVec3::new(0.61, 0.37, -0.75);
    for mut bodies in [[floor.clone(), b.clone()], [b, floor]] {
        let events = step_with_diagnostics(&mut bodies, DT).unwrap();
        assert!(
            events.iter().any(|c| c.time == 0. && c.point.x > 0.5),
            "{events:?}"
        );
        assert!(
            !events
                .iter()
                .any(|c| c.time == 0. && c.point.x > 0.53 && c.point.y < -1.97)
        );
        assert!(events.iter().all(|c| c.penetration <= SKIN), "{events:?}");
    }
}

#[test]
fn exposed_step_still_blocks_motion_across_a_shared_face() {
    let mut floor = deck(4);
    let step = Arc::make_mut(&mut floor.colliders)
        .iter_mut()
        .find(|c| c.min.x == 0. && c.min.y == 0.)
        .unwrap();
    step.max.z = 0.125;
    let mut b = load(0., 0., 0.);
    b.linear = DVec3::Y * 16.;
    let mut bodies = [floor, b];
    let contacts = step_with_diagnostics(&mut bodies, DT).unwrap();
    assert!(
        contacts
            .iter()
            .any(|c| c.normal.y < -0.99 && c.normal_impulse > 0.),
        "{contacts:?}"
    );
    assert!(bodies[1].linear.y < 12.);
}

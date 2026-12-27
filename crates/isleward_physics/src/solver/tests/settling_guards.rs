use super::*;
use crate::{DT, Mass};

#[test]
fn tiled_wedges_preserve_underside_outer_wall_and_opening() {
    use crate::{CELL, geometry::cell_colliders};
    use glam::IVec3;
    use voxel::{Shape, Symbol};
    let tile = Symbol::from_geometry(Shape::RampDownXPos as u8, 1);
    let h = CELL / 16.;
    let d = DVec3::splat(h);
    let slope = (DVec3::X - DVec3::Z).normalize();
    for (right, target, normal) in [
        (0, DVec3::new(-0.5, 0.5, -0.5), slope),
        (0, DVec3::new(-1., 0.5, -0.5), -DVec3::X),
        (1, DVec3::new(0.5, 0.5, 0.), DVec3::Z),
    ] {
        let mut deck = body(1, DVec3::ZERO, 0., DVec3::ZERO);
        deck.colliders = [-1, right]
            .into_iter()
            .flat_map(|x| cell_colliders(IVec3::new(x, 0, -1), tile))
            .collect();
        let start = CELL * target + (h + DT * 0.25) * normal;
        let mut load = body(2, start, 1., DVec3::ZERO);
        load.mass = Mass::cuboid(-d, d, 1.);
        load.colliders = [Collider::cuboid(-d, d)].into();
        load.pose.rotation = DQuat::from_rotation_arc(DVec3::Z, normal);
        load.linear = -normal;
        let mut bodies = [deck, load];
        let mut broad = BroadPhase::default();
        if right == 1 {
            for _ in 0..10 {
                assert!(
                    broad
                        .step_with_diagnostics(&mut bodies, DT)
                        .unwrap()
                        .is_empty()
                );
            }
            assert!(bodies[1].center().z + h < -CELL);
            continue;
        }
        let rows = broad.step_with_diagnostics(&mut bodies, DT).unwrap();
        assert!(!rows.is_empty());
        assert!(rows.iter().all(|r| (r.normal - normal).length() < EPS));
        assert!((rows[0].time - DT * 0.25).abs() < DT * 1e-6);
        assert!(bodies[1].linear.length() < 1e-8);
    }
}

#[test]
fn balanced_face_with_a_loaded_low_edge_settles_before_the_next_impact() {
    for linear in [DVec3::ZERO, DVec3::new(1.5, -2., 0.75)] {
        let mut floor = body(1, -0.5 * DVec3::Z, 0., DVec3::ZERO);
        floor.colliders = [Collider::cuboid(-DVec3::splat(4.), DVec3::new(4., 4., 0.5))].into();
        floor.linear = linear;
        let mut load = body(2, DVec3::Z * (0.5 + 4.5e-9), 100., -DVec3::Z * 9.81);
        load.linear = linear;
        load.pose.rotation = DQuat::from_rotation_y(9e-9);
        for lift in [0., 1.] {
            let mut bodies = [floor.clone(), load.clone()];
            bodies[1].linear.z += lift;
            let mut broad = BroadPhase::default();
            broad.step(&mut bodies, DT).unwrap();
            let b = &bodies[1];
            if lift == 0. {
                assert_eq!(b.sleeping, linear != DVec3::ZERO);
                assert_eq!(b.linear, linear);
                assert_eq!(b.angular, DVec3::ZERO);
                for x in [-0.5, 0.5] {
                    let h = b.pose.point(DVec3::new(x, 0., -0.5)).z - linear.z * DT;
                    assert!(h.abs() <= PENETRATION_M, "{h}");
                }
            } else {
                assert!(!b.sleeping);
                assert_eq!(b.pose.rotation, load.pose.rotation);
                assert!(b.center().z - linear.z * DT > 0.51);
            }
        }
    }
}

#[test]
fn balanced_beam_fit_is_limited_by_distance_to_the_turn_axis() {
    let mut deck = body(1, DVec3::ZERO, 0., DVec3::ZERO);
    for (perpendicular, width) in [(true, 0.0625), (false, 0.0625), (false, 1.)] {
        deck.colliders = [Collider::cuboid(
            DVec3::new(-width, -4., -4.),
            DVec3::new(width, 4., 0.),
        )]
        .into();
        let half = if perpendicular {
            DVec3::new(2., 0.0625, 0.0625)
        } else {
            DVec3::new(0.0625, 2., 0.0625)
        };
        let mut beam = body(2, DVec3::Z * (half.z + 4.5e-9), 100., -9.81 * DVec3::Z);
        beam.pose.rotation = DQuat::from_rotation_y(7e-8);
        beam.mass = Mass::cuboid(-half, half, 100.);
        beam.colliders = [Collider::cuboid(-half, half)].into();
        let mut bodies = [deck.clone(), beam.clone()];
        let mut broad = BroadPhase::default();
        broad.step(&mut bodies, DT).unwrap();
        let b = &bodies[1];
        assert!(!b.sleeping);
        assert_eq!((b.linear, b.angular), (DVec3::ZERO, DVec3::ZERO));
        if perpendicular {
            assert_eq!(b.pose, beam.pose);
        } else {
            for x in [-half.x, half.x] {
                let z = b.pose.point(DVec3::new(x, 0., -half.z)).z;
                assert!(z.abs() <= PENETRATION_M, "{width}: {z}");
            }
        }
    }
}

#[test]
fn face_alignment_does_not_depend_on_which_body_supplies_the_normal() {
    let h = 0.0625;
    for sign in [-1., 1.] {
        let mut floor = body(1, DVec3::ZERO, 0., DVec3::ZERO);
        floor.colliders = [Collider::cuboid(
            DVec3::new(-h, -6., -0.125),
            DVec3::new(h, 6., 0.),
        )]
        .into();
        let half = DVec3::new(h, 0.125, h);
        let mut beam = body(2, (h + 4.5e-9) * DVec3::Z, 100., -9.81 * DVec3::Z);
        beam.mass = Mass::cuboid(-half, half, 100.);
        beam.colliders = [Collider::cuboid(-half, half)].into();
        beam.pose.rotation = DQuat::from_rotation_y(sign * 1e-8);
        for mut bodies in [[floor.clone(), beam.clone()], [beam, floor]] {
            BroadPhase::default().step(&mut bodies, DT).unwrap();
            let b = bodies.iter().find(|b| b.id == 2).unwrap();
            assert!(!b.sleeping);
            assert_eq!((b.linear, b.angular), (DVec3::ZERO, DVec3::ZERO));
            for x in [-h, h] {
                let z = b.pose.point(DVec3::new(x, 0., -h)).z;
                assert!(z.abs() <= PENETRATION_M, "{z}");
            }
        }
    }
}

#[test]
fn sticking_edge_follows_its_arc_through_tick_end_on_one_or_two_leaves() {
    for split in [false, true] {
        for u in [DVec3::ZERO, DVec3::new(1.5, -2., 0.75)] {
            let mut deck = body(1, DVec3::ZERO, 0., DVec3::ZERO);
            let pad = |lo, hi| Collider::cuboid(DVec3::new(lo, -2., -0.25), DVec3::new(hi, 2., 0.));
            deck.colliders = if split {
                [pad(-1., 0.), pad(0., 1.)].into()
            } else {
                [pad(-1., 1.)].into()
            };
            deck.linear = u;
            let mut top = body(2, DVec3::ZERO, 100., -9.81 * DVec3::Z);
            top.pose.rotation = DQuat::from_rotation_x(0.27);
            let edge = |x| DVec3::new(x, -0.5, -0.5);
            let arm = top.pose.rotation * edge(0.);
            top.pose.translation = -arm;
            top.angular = DVec3::X;
            top.linear = u - top.angular.cross(arm);
            let mut bodies = [deck, top];
            let audit = BroadPhase::default()
                .step_with_audit(&mut bodies, DT)
                .unwrap();
            let first = &audit.substeps[0];
            assert_eq!(audit.substeps.len(), SmallSteps::default().substeps() + 1);
            for x in [-0.5, 0.5] {
                let p = x * DVec3::X;
                assert!(first.rows.iter().any(|r| {
                    r.net.point.distance(p) < PENETRATION_M && r.net.normal_impulse > 0.
                }));
                let m = first.solved[1];
                let slip = m.linear + m.angular.cross(p - m.center) - u;
                assert!(slip.length() < REST_SLIP_MPS);
                let drift = bodies[1].pose.point(edge(x)) - p - u * DT;
                assert!(
                    drift.length() < RIGID_CONTACT_M,
                    "split={split} slip={slip} drift={drift}"
                );
            }
            assert!(bodies[1].angular.x > 0. && !bodies[1].sleeping);
        }
    }
}

#[test]
fn a_supported_free_plate_bears_the_sticking_edge_without_reimpact() {
    for u in [DVec3::ZERO, DVec3::new(1.5, -2., 0.75)] {
        let mut floor = body(1, -0.75 * DVec3::Z, 0., DVec3::ZERO);
        let mut plate = body(2, -0.125 * DVec3::Z, 500., -9.81 * DVec3::Z);
        let mut top = body(3, DVec3::ZERO, 100., -9.81 * DVec3::Z);
        for (b, h) in [(&mut floor, 0.5), (&mut plate, 0.125)] {
            let extent = DVec3::new(2., 2., h);
            b.colliders = [Collider::cuboid(-extent, extent)].into();
            b.mass = Mass::cuboid(-extent, extent, b.mass.kg);
            b.linear = u;
        }
        let tip = |x| DVec3::new(x, -0.5, -0.5);
        top.pose.rotation = DQuat::from_rotation_x(0.27);
        let arm = top.pose.rotation * tip(0.);
        top.pose.translation = -arm;
        top.angular = DVec3::X;
        top.linear = u - top.angular.cross(arm);
        let mut bodies = [floor, plate, top];
        let s = BroadPhase::default()
            .step_with_audit(&mut bodies, DT)
            .unwrap();
        let first = &s.substeps[0];
        assert!(first.balanced[1]);
        assert_eq!(first.after[1].sleeping, u != DVec3::ZERO);
        let support: f64 = first
            .rows
            .iter()
            .filter(|r| r.net.first == 1)
            .map(|r| r.net.normal_impulse)
            .sum();
        assert!(support > 500. * 9.81 * first.external_dt);
        for x in [-0.5, 0.5] {
            let p = x * DVec3::X;
            assert!(first.rows.iter().any(|r| r.net.second == 3
                && r.net.point.distance(p) < PENETRATION_M
                && r.net.normal_impulse > 0.));
            let m = first.after[2];
            assert!((m.linear + m.angular.cross(p - m.center)).distance(u) < REST_SLIP_MPS);
            let drift = bodies[2].pose.point(tip(x)) - p - u * DT;
            assert!(drift.length() < RIGID_CONTACT_M, "drift={drift}");
        }
    }
}

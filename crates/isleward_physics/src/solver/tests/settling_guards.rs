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
fn equal_width_tilted_beam_retains_the_four_overlap_corners() {
    let h = 0.0625;
    let floor = Collider::cuboid(DVec3::new(-h, -4., -4.), DVec3::new(h, 4., 0.));
    let half = DVec3::new(h, 2., h);
    let beam = Collider::cuboid(-half, half);
    for sign in [-1., 1.] {
        let pose = Pose {
            translation: DVec3::Z * (h + 4.5e-9),
            rotation: DQuat::from_rotation_y(sign * 7e-8),
        };
        let left = pose.point(DVec3::new(-h, 0., -h)).x.max(-h);
        let right = pose.point(DVec3::new(h, 0., -h)).x.min(h);
        let a = Shape::new(Pose::IDENTITY, &floor);
        let b = Shape::new(pose, &beam);
        for (x, y, v) in [(&a, &b, DVec3::Z), (&b, &a, -DVec3::Z)] {
            let plane = contact::contact_plane(x, y, v);
            let patch = manifold(x, y, &plane);
            assert_eq!(patch.len(), 4, "{patch:?}");
            for u in [left, right] {
                for t in [-2., 2.] {
                    let expected = DVec3::new(u, t, 0.);
                    assert!(
                        patch
                            .iter()
                            .any(|c| c.point.with_z(0.).distance(expected) <= PENETRATION_M),
                        "{expected} {patch:?}"
                    );
                }
            }
        }
    }
}

fn leaning_stack() -> (BroadPhase, Vec<Body>, settling::Loads) {
    let mut broad = BroadPhase::default();
    let mut bodies = vec![
        body(1, DVec3::ZERO, 0., DVec3::ZERO),
        body(2, DVec3::Z, 100., -9.81 * DVec3::Z),
        body(3, 2. * DVec3::Z, 100., -9.81 * DVec3::Z),
    ];
    broad.substep_dt = DT;
    let mut loads = settling::Loads::default();
    for b in &mut bodies {
        b.linear = b.linear_after_gravity(DT);
    }
    let mut solver = SmallSteps::default();
    collect_contacts(&mut broad, &bodies, &mut solver.rows);
    solver.solve(&mut bodies, 0., &mut broad, true, &mut Report::Off);
    loads.record(&solver.rows, 0.);
    let load = &mut bodies[2];
    load.pose.rotation = DQuat::from_rotation_y(0.001);
    load.pose.translation.z += 0.0006;
    load.angular = -0.005 * DVec3::Y;
    load.sleeping = false;
    broad.sync(&bodies, 0.);
    (broad, bodies, loads)
}

#[test]
fn fit_requires_real_load_history_and_only_updates_pose() {
    let (broad, mut bodies, loads) = leaning_stack();
    let before = bodies.clone();
    assert!(!settling::Loads::default().fit(&broad, &mut bodies));
    assert!(loads.fit(&broad, &mut bodies));
    assert!((bodies[2].center().z - 2.).abs() < PENETRATION_M);
    for (a, b) in bodies.iter().zip(&before) {
        assert_eq!(a.linear, b.linear);
        assert_eq!(a.angular, b.angular);
        assert_eq!(a.sleeping, b.sleeping);
    }
}

#[test]
fn old_pressure_cannot_pull_a_departing_or_fast_spinning_load_back() {
    for (z, spin) in [(0.01, -0.005), (0., -1.)] {
        let (broad, mut bodies, loads) = leaning_stack();
        bodies[2].linear.z = z;
        bodies[2].angular.y = spin;
        let before = bodies[2].pose;
        assert!(!loads.fit(&broad, &mut bodies));
        assert_eq!(bodies[2].pose, before);
    }
}

#[test]
fn rocking_pivot_requires_zero_separation_speed_at_the_last_load() {
    let mut broad = BroadPhase::default();
    broad.substep_dt = DT;
    let mut deck = body(1, DVec3::ZERO, 0., DVec3::ZERO);
    deck.colliders = [Collider::cuboid(-DVec3::splat(4.), DVec3::new(4., 4., 0.))].into();
    let mut box_ = body(2, DVec3::ZERO, 100., -9.81 * DVec3::Z);
    box_.pose.rotation = DQuat::from_rotation_y(0.0004);
    let arm = box_.pose.rotation * DVec3::new(0.5, 0., -0.5);
    box_.pose.translation.z = -arm.z;
    box_.angular.y = 0.04;
    box_.linear = -box_.angular.cross(arm);
    let pivot = Constraint {
        pair: Pair {
            a: 0,
            b: 1,
            ca: 0,
            cb: 0,
        },
        point: box_.center() + arm,
        normal: DVec3::Z,
        j: 1.,
        depth: 0.,
        friction: DVec3::ZERO,
        steady: false,
    };
    let mut loads = settling::Loads::default();
    let elapsed = DT * 0.5;
    loads.record(std::slice::from_ref(&pivot), 0.);
    loads.record(&[pivot], DT - elapsed);
    for lift in [0., 1e-8] {
        let mut bodies = [deck.clone(), box_.clone()];
        let b = &mut bodies[1];
        b.linear.z += lift;
        b.pose = b.project(b.linear, elapsed);
        let low = b.pose.point(DVec3::new(0.5, 0., -0.5));
        assert!(low.z > RIGID_CONTACT_M && b.velocity_at(low).z > lift);
        let before = b.pose;
        broad.sync(&bodies, 0.);
        assert_eq!(loads.fit(&broad, &mut bodies), lift == 0.);
        if lift > 0. {
            assert_eq!(bodies[1].pose, before);
        }
    }
}

#[test]
fn split_support_needs_a_sticking_pivot_on_the_last_loaded_leaf() {
    let mut broad = BroadPhase::default();
    broad.substep_dt = DT;
    for right in [0, 1] {
        let mut deck = body(1, DVec3::ZERO, 0., DVec3::ZERO);
        let pad = |x: f64| Collider::cuboid(DVec3::new(x, -1., -0.5), DVec3::new(x + 0.5, 1., 0.));
        let mut pads = [pad(0.25), pad(-0.75)];
        pads.swap(0, right);
        deck.colliders = pads.into();
        let contact = |ca, x| Constraint {
            pair: Pair {
                a: 0,
                b: 1,
                ca,
                cb: 0,
            },
            point: DVec3::X * x,
            normal: DVec3::Z,
            depth: 0.,
            j: 1.,
            friction: DVec3::ZERO,
            steady: false,
        };
        let mut loads = settling::Loads::default();
        loads.record(&[contact(1 - right, -0.5)], 0.);
        loads.record(&[contact(right, 0.5)], DT / 2.);
        for lift in [0., 1e-8] {
            let mut b = body(2, DVec3::Z * 0.5, 100., -9.81 * DVec3::Z);
            b.angular = 0.05 * DVec3::Y;
            b.linear = lift * DVec3::Z - b.angular.cross(0.5 * DVec3::X - b.center());
            b.pose = b.project(b.linear, DT / 2.);
            let before = b.pose;
            assert!(b.pose.point(DVec3::new(0.5, 0., -0.5)).z > RIGID_CONTACT_M);
            let mut bodies = [deck.clone(), b];
            broad.sync(&bodies, 0.);
            assert_eq!(loads.fit(&broad, &mut bodies), lift == 0.);
            if lift != 0. {
                assert_eq!(before, bodies[1].pose);
            } else {
                for x in [-0.5, 0.5] {
                    assert!(bodies[1].pose.point(DVec3::new(x, 0., -0.5)).z.abs() <= PENETRATION_M);
                }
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

#[test]
fn rolling_axis_follows_only_two_live_sticking_supports() {
    let dt = DT * 0.5;
    for reverse in [false, true] {
        for speed in [0., 30.] {
            let u = speed * DVec3::X;
            let mut deck = body(1, u * dt, 0., DVec3::ZERO);
            deck.linear = u;
            let pad = |x| Collider::cuboid(DVec3::new(x, -1., -0.25), DVec3::new(x + 0.25, 1., 0.));
            deck.colliders = [pad(-0.625), pad(0.375)].into();
            let tip = |x| DVec3::new(x, -0.5, -0.5);
            let moving = |spin: f64, slip: DVec3| {
                let mut b = body(2, DVec3::Z * 0.5, 100., -9.81 * DVec3::Z);
                b.angular = spin * DVec3::X;
                b.linear = u - b.angular.cross(tip(0.)) + slip;
                b.pose = b.project(b.linear, dt);
                b
            };
            let contact = |leaf, x| Constraint {
                pair: Pair {
                    a: 0,
                    b: 1,
                    ca: if reverse { 0 } else { leaf },
                    cb: if reverse { leaf } else { 0 },
                },
                point: DVec3::new(x, -0.5, 0.),
                normal: if reverse { -DVec3::Z } else { DVec3::Z },
                j: 1.,
                depth: 0.,
                friction: DVec3::ZERO,
                steady: false,
            };
            let i = usize::from(!reverse);
            let run = |b: Body, second: f64, start: Option<f64>, blocker: bool, expected: bool| {
                let mut loads = settling::Loads::default();
                loads.record(&[contact(0, -0.5), contact(1, second)], 0.);
                let mut bodies = vec![deck.clone(), b.clone()];
                if reverse {
                    bodies.reverse();
                }
                if blocker {
                    let mut stop = body(3, u * dt, 0., DVec3::ZERO);
                    stop.colliders = [Collider::cuboid(
                        DVec3::new(-0.1, -0.51, 0.),
                        DVec3::new(0.1, -0.49, 1e-6),
                    )]
                    .into();
                    bodies.push(stop);
                }
                let mut broad = BroadPhase::default();
                broad.sync(&bodies, 0.);
                let mut audit = audit::Substep::default();
                assert_eq!(
                    loads.roll(&broad, &mut bodies, dt, |_| start, Some(&mut audit)),
                    expected
                );
                let end = &bodies[i];
                assert_eq!(bodies[1 - i].pose, deck.pose);
                assert_eq!(
                    (end.linear, end.angular, end.sleeping),
                    (b.linear, b.angular, b.sleeping)
                );
                if !expected {
                    assert_eq!(end.pose, b.pose);
                    return;
                }
                assert_eq!(audit.fit_from[i].pose, b.pose);
                for x in [-0.5, 0.5] {
                    assert!(b.pose.point(tip(x)).z > RIGID_CONTACT_M);
                    assert!(
                        end.pose
                            .point(tip(x))
                            .distance(u * dt + DVec3::new(x, -0.5, 0.))
                            < PENETRATION_M
                    );
                }
            };
            let live = moving(1., DVec3::ZERO);
            run(live.clone(), 0.5, Some(0.), false, true);
            run(live.clone(), 0.5, None, false, false);
            run(live.clone(), 0.5, Some(dt * 0.5), false, false);
            run(live.clone(), -0.5, Some(0.), false, false);
            run(live, 0.5, Some(0.), true, false);
            run(moving(1., 1e-8 * DVec3::Z), 0.5, Some(0.), false, false);
            run(moving(1., 1e-8 * DVec3::X), 0.5, Some(0.), false, false);
            run(moving(6., DVec3::ZERO), 0.5, Some(0.), false, false);
        }
    }
}

#[test]
fn simultaneous_pivots_cannot_close_the_same_clearance_twice() {
    let dt = DT * 0.5;
    let shift = 0.5 * (1. - dt.cos() + dt.sin() - dt);
    let pad = |x| Collider::cuboid(DVec3::new(x, -2., -0.25), DVec3::new(x + 0.25, 2., 0.));
    let mut deck = body(1, DVec3::ZERO, 0., DVec3::ZERO);
    deck.colliders = [pad(-0.625), pad(0.375)].into();
    let check = |sign: f64, clearance: f64| {
        let offset = dt.sin() + clearance;
        let mut loads = settling::Loads::default();
        let mut bodies = vec![deck.clone()];
        for s in [sign, -sign] {
            let i = bodies.len();
            let mut b = body(
                i as u64 + 1,
                DVec3::new(0., s * (offset + 0.5), 0.5),
                100.,
                -9.81 * DVec3::Z,
            );
            b.angular = s * DVec3::X;
            b.linear = -b.angular.cross(DVec3::new(0., -0.5 * s, -0.5));
            b.pose = b.project(b.linear, dt);
            let tip = b.pose.point(DVec3::new(0., -0.5 * s, 0.5));
            assert!((tip.y * s - shift - clearance).abs() < PENETRATION_M);
            bodies.push(b);
            let contact = |ca, x| Constraint {
                pair: Pair {
                    a: 0,
                    b: i,
                    ca,
                    cb: 0,
                },
                point: DVec3::new(x, s * offset, 0.),
                normal: DVec3::Z,
                j: 1.,
                depth: 0.,
                friction: DVec3::ZERO,
                steady: false,
            };
            loads.record(&[contact(0, -0.5), contact(1, 0.5)], 0.);
        }
        let mut broad = BroadPhase::default();
        broad.sync(&bodies, 0.);
        let mut expected = bodies.clone();
        for i in [1, 2] {
            let mut one = bodies.clone();
            assert!(loads.roll(&broad, &mut one, dt, |k| (i == k).then_some(0.), None));
            if clearance > 0. {
                expected[i].pose = one[i].pose;
            }
        }
        assert_eq!(
            loads.roll(&broad, &mut bodies, dt, |_| Some(0.), None),
            clearance > 0.
        );
        assert_eq!(bodies[1].pose, expected[1].pose);
        assert_eq!(bodies[2].pose, expected[2].pose);
    };
    for sign in [-1., 1.] {
        check(sign, -shift / 4.);
        check(sign, shift / 4.);
    }
}

#[test]
fn support_plane_checks_the_arc_not_only_its_endpoints() {
    let deck = body(1, DVec3::ZERO, 0., DVec3::ZERO);
    let angle: f64 = 0.002;
    for (gap, clear) in [(1e-7, false), (1.25e-6, true)] {
        let z = 0.5 + 0.5 * (angle.cos() + angle.sin()) + gap;
        let mut path = body(2, DVec3::Z * z, 100., DVec3::ZERO);
        path.pose.rotation = DQuat::from_rotation_y(angle);
        path.angular = -angle * DVec3::Y;
        path.linear = (1. - z) * DVec3::Z;
        let h = |t| pose_at(&path, t).point(DVec3::new(0.5, 0., -0.5)).z - 0.5;
        assert!(h(0.) > 0. && h(1.).abs() < PENETRATION_M);
        assert_eq!(h(0.5) > 0., clear);
        for (a, b, n) in [(&deck, &path, DVec3::Z), (&path, &deck, -DVec3::Z)] {
            assert_eq!(
                settling::clears_plane(a, &a.colliders[0], b, &b.colliders[0], n),
                clear
            );
        }
    }
}

#[test]
fn new_support_must_stay_clear_until_the_corner_lands() {
    use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_4};

    let deck = body(1, DVec3::ZERO, 0., DVec3::ZERO);
    let half: f64 = 0.001;
    let z = 0.5 + FRAC_1_SQRT_2 * half.cos();
    for (gap, clear) in [(1e-7, false), (1e-5, true)] {
        let mut path = body(2, DVec3::Z * (z + gap), 100., DVec3::ZERO);
        path.pose.rotation = DQuat::from_rotation_y(FRAC_PI_4 - half);
        path.angular = DVec3::Y * (2. * half);
        path.linear = -gap * DVec3::Z;
        let corner = DVec3::new(0.5, 0., -0.5);
        let height = |t| pose_at(&path, t).point(corner).z - 0.5;
        assert!(height(0.) > RIGID_CONTACT_M && height(1.).abs() < PENETRATION_M);
        assert_eq!(height(0.5) > 0., clear);
        for (a, b) in [(&path, &deck), (&deck, &path)] {
            assert_eq!(
                settling::closes_without_crossing(a, &a.colliders[0], b, &b.colliders[0]),
                clear
            );
        }
    }
}

#[test]
fn correction_cannot_cross_another_leaf_or_a_thin_third_body() {
    for separate in [false, true] {
        let (mut broad, mut bodies, loads) = leaning_stack();
        let stop = Collider::cuboid(
            DVec3::new(0.49970, -0.1, 1.51),
            DVec3::new(0.49975, 0.1, 1.54),
        );
        let at = |pose| {
            separation(
                &Shape::new(pose, &bodies[2].colliders[0]),
                &Shape::new(Pose::IDENTITY, &stop),
            )
            .gap
        };
        assert!(at(bodies[2].pose) > RIGID_CONTACT_M);
        assert!(
            at(Pose {
                translation: 2. * DVec3::Z,
                ..Pose::IDENTITY
            }) < 0.
        );
        if separate {
            let mut blocker = body(4, DVec3::ZERO, 0., DVec3::ZERO);
            blocker.colliders = [stop].into();
            bodies.push(blocker);
        } else {
            bodies[0].colliders = [bodies[0].colliders[0].clone(), stop].into();
        }
        broad.sync(&bodies, 0.);
        let before = bodies[2].pose;
        assert!(!loads.fit(&broad, &mut bodies));
        assert_eq!(bodies[2].pose, before);
    }
}

use super::*;
use glam::DQuat;
use std::sync::Arc;

mod activation;
mod precision;
mod settling_guards;
mod sliding;
mod small_steps;

#[test]
fn coincident_edges_preserve_all_corners_under_roundoff() {
    let deck = Collider::cuboid(DVec3::new(-2., -0.5, -0.0625), DVec3::new(2., 0.5, 0.0625));
    let cube = Collider::cuboid(-DVec3::splat(0.5), DVec3::splat(0.5));
    let a = Shape::new(
        Pose {
            translation: DVec3::Z * 0.0625,
            ..Pose::IDENTITY
        },
        &deck,
    );
    for dx in [-1., 1.] {
        for dy in [-1., 1.] {
            let b = Shape::new(
                Pose {
                    translation: DVec3::new(dx * 1.5, 0., 0.625),
                    rotation: DQuat::from_xyzw(
                        dy * 4.114946225554055e-17,
                        -dx * 1.9053546992097476e-18,
                        0.,
                        1.,
                    ),
                },
                &cube,
            );
            for (first, second) in [(&a, &b), (&b, &a)] {
                let plane = contact::contact_plane(first, second, DVec3::ZERO);
                let points = manifold(first, second, &plane);
                assert_eq!(points.len(), 4, "{points:?}");
                for x in [1., 2.] {
                    for y in [-0.5, 0.5] {
                        assert!(
                            points
                                .iter()
                                .any(|p| p.point.abs_diff_eq(DVec3::new(dx * x, y, 0.125), EPS))
                        );
                    }
                }
            }
        }
    }
}

const EPS: f64 = 1e-10;
const SKIN: f64 = 1e-8;

#[test]
fn changing_edges_follow_the_support_normal_not_the_world_frame() {
    let mut deck = body(1, DVec3::ZERO, 1., DVec3::ZERO);
    let angle: f64 = 5e-8;
    let height = (1. + angle.cos() + angle.sin()) * 0.5;
    let mut top = body(2, height * DVec3::Z, 1., DVec3::ZERO);
    top.pose.rotation = DQuat::from_rotation_y(-angle);
    deck.colliders = Arc::from([Collider::cuboid(
        DVec3::new(-2., -1., -0.5),
        DVec3::new(2., 1., 0.5),
    )]);
    deck.angular = DVec3::Y * 0.229;
    let next =
        |a: &Body, b: &Body| safe_interval(a, &a.colliders[0], b, &b.colliders[0], crate::DT);
    top.angular = deck.angular;
    assert_eq!(next(&deck, &top), crate::DT);
    assert_eq!(next(&top, &deck), crate::DT);
    top.angular.y += 0.01;
    for t in [next(&deck, &top), next(&top, &deck)] {
        let crossing = angle / 0.01;
        assert!((crossing * 0.999..=crossing + 1e-14).contains(&t), "t={t}");
    }
}

#[test]
fn a_corner_crossing_the_extension_of_a_finite_deck_does_not_set_the_clock() {
    let deck = body(1, DVec3::ZERO, 0., DVec3::ZERO);
    let mut top = body(2, (1. + 1.05e-8) * DVec3::Z, 100., DVec3::ZERO);
    top.pose.rotation = DQuat::from_rotation_y(-8e-9);
    top.angular = 0.4 * DVec3::Y;
    top.linear = -0.2 * DVec3::Z;
    let sweep = Sweep {
        body: &top,
        leaf: &top.colliders[0],
        start: top.pose.translation,
        linear: top.linear,
    };
    for width in [0., 1.] {
        let leaf = Collider::cuboid(-DVec3::ONE, DVec3::new(width, 1., 0.5));
        let floor = Sweep {
            body: &deck,
            leaf: &leaf,
            start: DVec3::ZERO,
            linear: DVec3::ZERO,
        };
        let t = vertex_transition(&floor, &floor.at(0.), &sweep, DVec3::Z, crate::DT);
        if width == 0. {
            assert_eq!(t, crate::DT);
        } else {
            let tip = pose_at(&top, t).point(DVec3::new(0.5, 0., -0.5));
            assert!(t > 0. && t < crate::DT && (0. ..SKIN).contains(&(tip.z - 0.5)));
        }
    }
}

#[test]
fn a_loaded_rim_does_not_clear_the_opposite_corner_on_two_rotating_boxes() {
    for u in [DVec3::ZERO, DVec3::new(-30., 8., 40.)] {
        let mut base = body(1, DVec3::ZERO, 100., DVec3::ZERO);
        let mut top = body(2, (1. + 1.05e-8) * DVec3::Z, 100., DVec3::ZERO);
        top.pose.rotation = DQuat::from_rotation_y(-8e-9);
        base.angular = -0.1 * DVec3::Y;
        top.angular = 0.4 * DVec3::Y;
        base.linear = u;
        top.linear = u - 0.25 * DVec3::Z;
        let closing = |x| {
            let point = DVec3::new(x, 0., 0.5);
            (base.velocity_at(point) - top.velocity_at(point)).z
        };
        assert!(closing(-0.5).abs() < 1e-13 && (closing(0.5) - 0.5).abs() < 1e-13);
        let clearance = |time| {
            let tip = pose_at(&top, time).point(DVec3::new(0.5, 0., -0.5));
            pose_at(&base, time).local(tip).z - 0.5
        };
        assert!(clearance(0.) > SKIN && clearance(crate::DT) < -0.008);
        for (a, b) in [(&base, &top), (&top, &base)] {
            let t = safe_interval(a, &a.colliders[0], b, &b.colliders[0], crate::DT);
            assert!(t > 0. && t < crate::DT && clearance(t) >= -1e-5, "t={t}");
        }
    }
}

fn body(id: u64, translation: DVec3, mass: f64, gravity: DVec3) -> Body {
    Body {
        id,
        pose: Pose {
            translation,
            rotation: DQuat::IDENTITY,
        },
        linear: DVec3::ZERO,
        angular: DVec3::ZERO,
        mass: crate::Mass {
            kg: mass,
            center: DVec3::ZERO,
            inertia: DMat3::from_diagonal(DVec3::splat(mass.max(1.0))),
        },
        colliders: Arc::from([Collider::cuboid(DVec3::splat(-0.5), DVec3::splat(0.5))]),
        prescribed: mass == 0.0,
        sleeping: false,
        gravity,
    }
}

#[test]
fn separating_row_retracts_its_previous_normal_and_shear_impulses() {
    let mut bodies = [
        body(1, -DVec3::Z, 0., DVec3::ZERO),
        body(2, DVec3::ZERO, 1., DVec3::ZERO),
    ];
    let state = bodies.each_ref().map(SolverBody::of);
    let mut c = Constraint {
        pair: Pair {
            a: 0,
            b: 1,
            ca: 0,
            cb: 0,
        },
        point: -0.5 * DVec3::Z,
        normal: DVec3::Z,
        depth: 0.,
        j: 0.,
        friction: DVec3::ZERO,
        steady: false,
    };
    let row = ContactResponse::new(&c, &bodies, &state);
    bodies[1].linear = DVec3::X - DVec3::Z;
    c.solve(&mut bodies, &state, &row);
    assert!(c.j > 0. && c.friction.x < 0. && bodies[1].angular.y > 0.);
    bodies[1].linear += 2. * DVec3::Z;
    assert!(c.solve(&mut bodies, &state, &row) > 0.);
    assert_eq!((c.j, c.friction), (0., DVec3::ZERO));
    assert_eq!(c.solve(&mut bodies, &state, &row), 0.);
    assert_eq!(bodies[1].linear, DVec3::X + DVec3::Z);
    assert_eq!(bodies[1].angular, DVec3::ZERO);
}

#[test]
fn local_rechecks_match_full_contact_closure_and_keep_leaf_order() {
    let mut deck = body(1, -DVec3::Z, 0., DVec3::ZERO);
    deck.colliders = Arc::from([Collider::cuboid(DVec3::splat(-9.), DVec3::new(9., 9., 0.5))]);
    let mut bridge = body(2, DVec3::ZERO, 2., DVec3::ZERO);
    bridge.colliders = [-1., 1.]
        .map(|x| {
            let p = DVec3::X * x;
            Collider::cuboid(p - DVec3::splat(0.5), p + DVec3::splat(0.5))
        })
        .into();
    let mut bodies = [
        deck,
        bridge,
        body(3, -DVec3::X + DVec3::Z, 1., DVec3::ZERO),
        body(4, DVec3::X + DVec3::Z, 1., DVec3::ZERO),
        body(5, DVec3::ZERO, 1., DVec3::ZERO),
        body(6, 4. * DVec3::X, 1., DVec3::ZERO),
    ];
    bodies[4].colliders = Arc::from([Collider::cuboid(-DVec3::splat(0.25), DVec3::splat(0.25))]);
    let mut broad = BroadPhase::default();
    for free in [false, true] {
        for _ in 0..2 {
            bodies.reverse();
            let mut full = Vec::new();
            collect_contacts(&mut broad, &bodies, &mut full);
            let mut active: Vec<_> = bodies.iter().map(|b| b.id == 3).collect();
            let mut local = Vec::new();
            collect_connected(&mut broad, &bodies, &mut active, &mut local);
            assert_eq!(
                active,
                bodies
                    .each_ref()
                    .map(|b| matches!(b.id, 2..=4) || (free && b.id != 5))
            );
            let expected: Vec<_> = full
                .iter()
                .filter(|c| active[c.pair.a] || active[c.pair.b])
                .collect();
            assert_eq!(local.len(), expected.len());
            for (a, b) in local.iter().zip(expected) {
                assert_eq!(a.pair, b.pair);
                assert_eq!(a.diagnostic(&bodies, 0.), b.diagnostic(&bodies, 0.));
            }
        }
        bodies[0].prescribed = false;
        bodies[0].mass = crate::Mass::cuboid(DVec3::splat(-9.), DVec3::new(9., 9., 0.5), 100.);
    }
}

#[test]
fn one_cell_strut_settles_without_spurious_torque() {
    use crate::{CELL, DT, Mass};
    let mut floor = body(1, DVec3::ZERO, 0., DVec3::ZERO);
    let mut falling = body(2, DVec3::ZERO, 1., -9.81 * DVec3::Z);
    let min = 2. * CELL * DVec3::Z;
    let max = min + DVec3::splat(CELL);
    floor.colliders = Arc::from([Collider::cuboid(DVec3::ZERO, DVec3::splat(CELL))]);
    falling.colliders = Arc::from([Collider::cuboid(min, max)]);
    falling.mass = Mass::cuboid(min, max, 1000. * CELL.powi(3));
    let mut bodies = [floor, falling];
    let mut landed = false;
    let mut broad = BroadPhase::default();
    for _ in 0..80 {
        let contacts = broad.step_with_diagnostics(&mut bodies, DT).unwrap();
        if !contacts.is_empty() {
            if !landed {
                assert!(!bodies[1].sleeping);
            }
            landed = true;
        }
        let b = &bodies[1];
        if landed {
            assert!(
                b.angular.length() < 1e-7 && b.linear == DVec3::ZERO,
                "w={:?} v={:?} {:?} {contacts:?}",
                b.angular,
                b.linear,
                b.pose
            );
        }
    }
    assert!(landed && bodies[1].sleeping);
    assert!((bodies[1].pose.translation.z + CELL).abs() < SKIN);
}

#[test]
fn touching_is_not_overlap() {
    let a = Pose::IDENTITY;
    let b = Pose {
        translation: DVec3::X,
        rotation: DQuat::IDENTITY,
    };
    let c = Collider::cuboid(DVec3::splat(-0.5), DVec3::splat(0.5));
    assert!(!overlaps(a, &c, b, &c));
    assert!(overlaps(
        a,
        &c,
        Pose {
            translation: DVec3::new(0.99, 0.0, 0.0),
            rotation: DQuat::IDENTITY
        },
        &c
    ));
}

#[test]
fn prescribed_body_moves_but_is_not_pushed() {
    let mut bodies = [
        body(1, DVec3::ZERO, 0.0, DVec3::ZERO),
        body(2, DVec3::new(1.0, 0.0, 0.0), 1.0, DVec3::ZERO),
    ];
    bodies[0].linear = DVec3::X;
    bodies[1].linear = -DVec3::X;
    step(&mut bodies, 1.0 / 60.0).unwrap();
    assert!(bodies[0].pose.translation.x > 0.0);
    assert!(bodies[0].linear.x == 1.0);
}

#[test]
fn rotation_keeps_offset_center_fixed() {
    let mut body = body(7, DVec3::new(3.0, 2.0, -1.0), 4.0, DVec3::ZERO);
    body.mass.center = DVec3::new(1.25, -0.5, 0.25);
    body.angular = DVec3::new(0.0, 0.0, 2.0);
    let center = body.center();
    integrate(&mut body, 0.1);
    assert!(body.center().distance(center) < 1.0e-12);
    assert!(body.pose.translation.distance(DVec3::new(3.0, 2.0, -1.0)) > 1.0e-3);
}

#[test]
fn falling_box_lands_without_tunneling() {
    let mut bodies = [
        body(1, DVec3::new(0.0, -1.0, 0.0), 0.0, DVec3::ZERO),
        body(
            2,
            DVec3::new(0.0, 8.0, 0.0),
            1.0,
            DVec3::new(0.0, -9.8, 0.0),
        ),
    ];
    for _ in 0..120 {
        step(&mut bodies, 1.0 / 60.0).unwrap();
    }
    assert!(
        bodies[1].pose.translation.y > -0.1,
        "pose={:?} linear={:?}",
        bodies[1].pose.translation,
        bodies[1].linear
    );
    assert!(bodies[1].linear.y.abs() < 0.2);
}

#[test]
fn two_boxes_share_free_platform_response() {
    let mut platform = body(1, DVec3::ZERO, 100.0, DVec3::ZERO);
    platform.colliders = Arc::from([Collider::cuboid(
        DVec3::new(-3.0, -0.25, -1.0),
        DVec3::new(3.0, 0.25, 1.0),
    )]);
    let mut left = body(2, DVec3::new(-1.0, 0.74, 0.0), 100.0, DVec3::ZERO);
    let mut right = body(3, DVec3::new(1.0, 0.74, 0.0), 100.0, DVec3::ZERO);
    left.linear = DVec3::new(0.0, -3.0, 0.0);
    right.linear = DVec3::new(0.0, -3.0, 0.0);
    let mut bodies = [platform, left, right];
    let diagnostics = step_with_diagnostics(&mut bodies, 1.0 / 60.0).unwrap();
    assert!(diagnostics.iter().any(|c| c.first == 1 && c.second == 2));
    assert!(diagnostics.iter().any(|c| c.first == 1 && c.second == 3));
    assert!(
        (bodies[0].linear.y + 2.0).abs() < 0.05,
        "{:?}",
        bodies[0].linear
    );
    assert!(bodies[0].angular.length() < 0.05, "{:?}", bodies[0].angular);
    assert!((bodies[1].linear.y + 2.0).abs() < 0.05);
    assert!((bodies[2].linear.y + 2.0).abs() < 0.05);
    for id in [2, 3] {
        let impulse: f64 = diagnostics
            .iter()
            .filter(|c| c.second == id)
            .map(|c| c.normal_impulse)
            .sum();
        assert!((impulse - 100.).abs() < 1e-6, "{id}: {impulse}");
    }
    let momentum: DVec3 = bodies.iter().map(|b| b.linear * b.mass.kg).sum();
    let energy: f64 = bodies
        .iter()
        .map(|b| {
            0.5 * (b.linear.length_squared() * b.mass.kg
                + b.angular.dot(b.mass.inertia * b.angular))
        })
        .sum();
    assert!(momentum.abs_diff_eq(-DVec3::Y * 600., 1e-8));
    assert!((energy - 600.).abs() < 1e-6);
    let next = step_with_diagnostics(&mut bodies, crate::DT).unwrap();
    assert!(next.iter().map(|c| c.normal_impulse).sum::<f64>() < 1e-6);
    assert!(
        bodies
            .iter()
            .all(|b| b.linear.abs_diff_eq(-DVec3::Y * 2., 1e-6))
    );
}

#[test]
fn staggered_hits_resolve_the_first_box_again_only_at_the_second_impact() {
    let mut bodies = [
        body(1, DVec3::ZERO, 100., DVec3::ZERO),
        body(2, -DVec3::X * 1.006, 100., DVec3::ZERO),
        body(3, DVec3::X * 1.042, 100., DVec3::ZERO),
    ];
    bodies[1].linear = DVec3::X * 3.;
    bodies[2].linear = -DVec3::X * 3.;
    let events = step_with_diagnostics(&mut bodies, crate::DT).unwrap();
    let mut pulse = [[0.; 2]; 2];
    for event in events {
        let time = if event.time < 0.006 { 0 } else { 1 };
        assert!(
            (event.time - [0.002, 0.010][time]).abs() < 1e-7,
            "{event:?}"
        );
        assert_eq!(event.first, 1);
        pulse[time][event.second as usize - 2] += event.normal_impulse;
    }
    for (actual, expected) in pulse.into_iter().flatten().zip([150., 0., 150., 300.]) {
        assert!((actual - expected).abs() < 1e-6, "{pulse:?}");
    }
    assert!((bodies[0].center().x - 0.012).abs() < 1e-7);
    assert!(
        bodies
            .iter()
            .all(|b| b.linear.length() < 1e-6 && b.angular.length() < 1e-6)
    );
}

#[test]
fn separating_box_is_not_dragged_by_the_faster_impact() {
    let mut deck = body(1, DVec3::ZERO, 100., DVec3::ZERO);
    deck.colliders = Arc::from([Collider::cuboid(
        DVec3::new(-3., -0.25, -1.),
        DVec3::new(3., 0.25, 1.),
    )]);
    let mut fast = body(2, DVec3::Y * 0.75, 100., DVec3::ZERO);
    let mut slow = body(3, DVec3::new(1.5, 0.75, 0.), 100., DVec3::ZERO);
    fast.linear = -DVec3::Y * 3.;
    slow.linear = -DVec3::Y;
    for mut bodies in [
        [deck.clone(), fast.clone(), slow.clone()],
        [deck, slow, fast],
    ] {
        let events = step_with_diagnostics(&mut bodies, crate::DT).unwrap();
        let impulse = |id| {
            events
                .iter()
                .filter(|e| e.second == id)
                .map(|e| e.normal_impulse)
                .sum::<f64>()
        };
        assert!(
            (impulse(2) - 150.).abs() < 1e-6 && impulse(3) < 1e-6,
            "{events:?}"
        );
        for b in bodies {
            let speed = if b.id == 3 { 1. } else { 1.5 };
            assert!(b.linear.abs_diff_eq(-DVec3::Y * speed, 1e-6) && b.angular.length() < 1e-6);
        }
    }
}

#[test]
fn opposing_impulses_cancel_on_ship_but_stop_both_sources() {
    let mut bodies = [
        body(1, DVec3::ZERO, 100., DVec3::ZERO),
        body(2, -DVec3::X * 1.02, 100., DVec3::ZERO),
        body(3, DVec3::X * 1.02, 100., DVec3::ZERO),
    ];
    bodies[1].linear = 3. * DVec3::X;
    bodies[2].linear = -3. * DVec3::X;
    let d = step_with_diagnostics(&mut bodies, crate::DT).unwrap();
    for id in [2, 3] {
        let contacts = d.iter().filter(|c| c.second == id);
        assert!(
            contacts.clone().all(|c| (c.time - 0.02 / 3.).abs() < 1e-7),
            "{:?}",
            contacts
                .clone()
                .map(|c| (c.time, c.normal_impulse))
                .collect::<Vec<_>>()
        );
        let impulse: f64 = contacts.map(|c| c.normal_impulse).sum();
        assert!((impulse - 300.).abs() < 1e-6, "{id}: {impulse}");
    }
    assert!(
        bodies
            .iter()
            .all(|b| b.linear.length() < 1e-6 && b.angular.length() < 1e-6)
    );
}

#[test]
fn off_center_impact_rotates_body() {
    let mut floor = body(1, DVec3::ZERO, 0.0, DVec3::ZERO);
    floor.colliders = Arc::from([Collider::cuboid(
        DVec3::new(-4.0, -0.5, -4.0),
        DVec3::new(4.0, 0.5, 4.0),
    )]);
    let mut falling = body(2, DVec3::new(0.65, 1.2, 0.0), 1.0, DVec3::ZERO);
    falling.mass.center = DVec3::new(-0.3, 0.0, 0.0);
    falling.linear = DVec3::new(0.0, -5.0, 0.0);
    let mut supported = [floor.clone(), falling.clone()];
    let wide = step_with_diagnostics(&mut supported, 0.08).unwrap();
    assert!(!wide.is_empty());
    assert!(supported[1].angular.length() < 1e-6, "{:?}", supported[1]);
    // 质心投影 x=0.35 在整块地面上可配平；让地面只接住 x>=0.9 的悬臂。
    floor.colliders = Arc::from([Collider::cuboid(
        DVec3::new(0.9, -0.5, -4.0),
        DVec3::new(4.0, 0.5, 4.0),
    )]);
    let mut bodies = [floor, falling];
    let contacts = step_with_diagnostics(&mut bodies, 0.08).unwrap();
    assert!(
        bodies[1].angular.length() > 0.1,
        "angular={:?} contacts={:?}",
        bodies[1].angular,
        contacts
    );
}

#[test]
fn independent_stack_keeps_its_rest_certificate_during_a_remote_slide() {
    let mut floor = body(1, -DVec3::Z, 0., DVec3::ZERO);
    let h = DVec3::new(20., 3., 0.5);
    floor.colliders = Arc::from([Collider::cuboid(-h, h)]);
    let gravity = -9.81 * DVec3::Z;
    let mut control = vec![
        floor,
        body(2, DVec3::ZERO, 100., gravity),
        body(3, DVec3::Z, 100., gravity),
    ];
    let mut mixed = control.clone();
    for z in 0..10 {
        let mut b = body(4 + z, DVec3::new(10., 0., z as f64), 100., gravity);
        if z == 0 {
            b.linear = DVec3::X;
        }
        mixed.push(b);
    }
    let mut alone = BroadPhase::default();
    let mut together = BroadPhase::default();
    for _ in 0..31 {
        alone.step(&mut control, crate::DT).unwrap();
        together.step(&mut mixed[..3], crate::DT).unwrap();
    }
    assert!(mixed[1..3].iter().all(|b| b.sleeping));
    let single = alone
        .step_with_diagnostics(&mut control, crate::DT)
        .unwrap();
    let all = together
        .step_with_diagnostics(&mut mixed, crate::DT)
        .unwrap();
    assert!(mixed[3].linear.x < 1. && mixed[4].linear.x > 0.);
    assert!(control[1..].iter().all(|b| b.sleeping));
    assert!(all.iter().filter(|c| c.second <= 3).eq(&single));
    for (a, b) in control[1..].iter().zip(&mixed[1..]) {
        assert_eq!(a.sleeping, b.sleeping, "id={}", a.id);
        assert_eq!((a.pose, a.linear, a.angular), (b.pose, b.linear, b.angular));
    }
}

#[test]
fn sleeping_body_wakes_when_support_is_removed() {
    let support = body(1, DVec3::new(0.0, -1.0, 0.0), 0.0, DVec3::ZERO);
    let mut box_body = body(2, DVec3::ZERO, 1.0, DVec3::new(0.0, -9.8, 0.0));
    box_body.sleeping = true;
    let mut bodies = [support, box_body];
    step(&mut bodies, 1.0 / 60.0).unwrap();
    assert!(bodies[1].sleeping);
    bodies[0].pose.translation.y = -10.0;
    let prior_y = bodies[1].pose.translation.y;
    step(&mut bodies, 1.0 / 60.0).unwrap();
    assert!(bodies[1].pose.translation.y < prior_y);
    assert!(!bodies[1].sleeping || bodies[1].linear.y < 0.0);
}

#[test]
fn rotating_rod_does_not_cross_thin_wall() {
    let rod_collider =
        Collider::cuboid(DVec3::new(-2.0, -0.08, -0.08), DVec3::new(2.0, 0.08, 0.08));
    let wall = Collider::cuboid(DVec3::new(-0.04, -2.0, -2.0), DVec3::new(0.04, 2.0, 2.0));
    let mut rotating = body(1, DVec3::ZERO, 1.0, DVec3::ZERO);
    rotating.colliders = Arc::from([rod_collider]);
    rotating.pose.rotation = DQuat::from_rotation_z(std::f64::consts::FRAC_PI_2);
    rotating.angular = DVec3::Z * -40.0;
    let mut obstacle = body(2, DVec3::new(1.5, 0.0, 0.0), 0.0, DVec3::ZERO);
    obstacle.colliders = Arc::from([wall]);
    let mut bodies = [rotating, obstacle];
    step(&mut bodies, 0.04).unwrap();
    assert!(!overlaps(
        bodies[0].pose,
        &bodies[0].colliders[0],
        bodies[1].pose,
        &bodies[1].colliders[0]
    ));
    assert!(
        bodies[0].angular.length() < 40.0,
        "angular={:?} pose={:?}",
        bodies[0].angular,
        bodies[0].pose
    );
}

#[test]
fn rod_only_touches_wall_between_endpoints_at_300_rpm() {
    let mut rod = body(1, DVec3::ZERO, 100., DVec3::ZERO);
    rod.colliders = Arc::from([Collider::cuboid(
        DVec3::new(-4., -0.01, -0.01),
        DVec3::new(4., 0.01, 0.01),
    )]);
    rod.pose.rotation = DQuat::from_rotation_z(-15.0_f64.to_radians());
    rod.angular = DVec3::Z * (10. * std::f64::consts::PI);
    let mut wall = body(2, DVec3::ZERO, 0., DVec3::ZERO);
    wall.colliders = Arc::from([Collider::cuboid(
        DVec3::new(3.92, -2., -0.2),
        DVec3::new(4.045, 2., 0.2),
    )]);
    let hits = |t| {
        overlaps(
            pose_at(&rod, t),
            &rod.colliders[0],
            wall.pose,
            &wall.colliders[0],
        )
    };
    assert!(!hits(0.) && hits(crate::DT * 0.5) && !hits(crate::DT));
    let mut lo = 0.;
    let mut hi = crate::DT * 0.5;
    for _ in 0..52 {
        let m = (lo + hi) * 0.5;
        if hits(m) {
            hi = m;
        } else {
            lo = m;
        }
    }
    let mut bodies = [rod, wall];
    let events = step_with_diagnostics(&mut bodies, crate::DT).unwrap();
    assert!((events[0].time - hi).abs() < 1e-7, "{hi} {events:?}");
    assert!(events[0].normal_impulse > 0.);
    assert!(!overlaps(
        bodies[0].pose,
        &bodies[0].colliders[0],
        bodies[1].pose,
        &bodies[1].colliders[0]
    ));
}

#[test]
fn fast_translation_is_stopped_by_thin_wall() {
    let mut moving = body(1, DVec3::new(-1.5, 0.0, 0.0), 1.0, DVec3::ZERO);
    moving.colliders = Arc::from([Collider::cuboid(
        DVec3::new(-0.1, -0.1, -0.1),
        DVec3::new(0.1, 0.1, 0.1),
    )]);
    moving.linear = DVec3::X * 100.0;
    let mut wall = body(2, DVec3::ZERO, 0.0, DVec3::ZERO);
    wall.colliders = Arc::from([Collider::cuboid(
        DVec3::new(-0.01, -1.0, -1.0),
        DVec3::new(0.01, 1.0, 1.0),
    )]);
    let mut bodies = [moving, wall];
    let contacts = step_with_diagnostics(&mut bodies, 0.02).unwrap();
    assert!(
        contacts
            .iter()
            .any(|contact| contact.first == 1 && contact.second == 2)
    );
    assert!(bodies[0].pose.translation.x < -0.1);
    assert!(
        bodies[0].linear.x.abs() < 0.05,
        "linear={:?} contacts={:?}",
        bodies[0].linear,
        contacts
    );
    assert!(!overlaps(
        bodies[0].pose,
        &bodies[0].colliders[0],
        bodies[1].pose,
        &bodies[1].colliders[0]
    ));
}

#[test]
fn prescribed_islands_do_not_generate_pair_contacts() {
    let mut islands = [
        body(1, DVec3::ZERO, 0.0, DVec3::ZERO),
        body(2, DVec3::new(0.1, 0.0, 0.0), 0.0, DVec3::ZERO),
        body(3, DVec3::new(0.2, 0.0, 0.0), 0.0, DVec3::ZERO),
    ];
    for island in islands.iter_mut() {
        island.prescribed = true;
    }
    let diagnostics = step_with_diagnostics(&mut islands, 1.0 / 60.0).unwrap();
    assert!(diagnostics.is_empty());
    assert!(islands.iter().all(|island| island.linear == DVec3::ZERO));
}

#[test]
fn chained_impact_rechecks_remaining_motion() {
    let mut rear = body(1, DVec3::new(-1.2, 0.0, 0.0), 1.0, DVec3::ZERO);
    let middle = body(2, DVec3::ZERO, 1.0, DVec3::ZERO);
    let wall = body(3, DVec3::new(1.2, 0.0, 0.0), 0.0, DVec3::ZERO);
    rear.linear = DVec3::X * 8.0;
    let mut bodies = [rear, middle, wall];
    let contacts = step_with_diagnostics(&mut bodies, 0.1).unwrap();
    let first_time = |id| contacts.iter().find(|c| c.first == id).unwrap().time;
    assert!((first_time(1) - 0.025).abs() < 1e-7);
    assert!((first_time(2) - 0.075).abs() < 1e-7);
    assert!(
        contacts
            .iter()
            .any(|contact| contact.first == 1 && contact.second == 2)
    );
    assert!(
        contacts
            .iter()
            .any(|contact| contact.first == 2 && contact.second == 3)
    );
    assert!(
        !overlaps(
            bodies[0].pose,
            &bodies[0].colliders[0],
            bodies[1].pose,
            &bodies[1].colliders[0]
        ),
        "rear={:?} middle={:?} v={:?}/{:?}",
        bodies[0].pose.translation,
        bodies[1].pose.translation,
        bodies[0].linear,
        bodies[1].linear
    );
    assert!(
        !overlaps(
            bodies[1].pose,
            &bodies[1].colliders[0],
            bodies[2].pose,
            &bodies[2].colliders[0]
        ),
        "middle={:?} wall={:?} v={:?}",
        bodies[1].pose.translation,
        bodies[2].pose.translation,
        bodies[1].linear
    );
}

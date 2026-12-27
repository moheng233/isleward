use super::{Body, BroadPhase, Collider, DVec3, body};
use crate::{DT, Mass};

fn free(id: u64, at: DVec3) -> Body {
    body(id, at, 1., DVec3::ZERO)
}

fn first_sleep(mut b: Body, dt: f64, ticks: usize) -> Option<usize> {
    let mut world = BroadPhase::default();
    (1..=ticks).find(|_| {
        world.step(std::slice::from_mut(&mut b), dt).unwrap();
        if b.sleeping {
            assert_eq!((b.linear, b.angular), (DVec3::ZERO, DVec3::ZERO));
        }
        b.sleeping
    })
}

#[test]
fn rapier_initial_pose_time_and_linear_drift() {
    for (hz, tick) in [
        (30., 15),
        (50., 25),
        (60., 30),
        (90., 45),
        (100., 51),
        (120., 61),
        (240., 121),
    ] {
        assert_eq!(
            first_sleep(free(1, DVec3::ZERO), 1. / hz, 130),
            Some(tick),
            "{hz} Hz"
        );
    }
    assert_eq!(first_sleep(free(1, DVec3::X), DT, 60), Some(31));
    for (speed, expected) in [(0.099, Some(30)), (0.101, None)] {
        let mut b = free(1, DVec3::ZERO);
        b.linear.x = speed;
        assert_eq!(first_sleep(b, DT, 120), expected, "v={speed}");
    }
}

#[test]
fn rapier_drift_includes_the_farthest_collider_and_an_angular_guard() {
    for (half, spin, expected) in [
        (20., 0.004, Some(30)),
        (20., 0.006, None),
        (0.01, 1.5, Some(30)),
        (0.01, 1.6, None),
    ] {
        let mut b = free(1, DVec3::ZERO);
        let extent = DVec3::new(half, 0.01, 0.01);
        b.mass = Mass::cuboid(-extent, extent, 1.);
        b.colliders = [Collider::cuboid(-extent, extent)].into();
        b.angular.z = spin;
        assert_eq!(first_sleep(b, DT, 120), expected, "w={spin}");
    }
    let mut compound = free(1, DVec3::ZERO);
    compound.colliders = [-20., 20.]
        .map(|x| {
            let c = x * DVec3::X;
            Collider::cuboid(c - DVec3::splat(0.01), c + DVec3::splat(0.01))
        })
        .into();
    compound.angular.z = 0.006;
    assert_eq!(first_sleep(compound, DT, 60), None);
}

#[test]
fn rapier_prediction_links_the_island_without_applying_impulses() {
    for gap in [0., 0.001, 0.005, 0.019, 0.021] {
        let mut world = BroadPhase::default();
        let mut pair = [free(1, DVec3::ZERO), free(2, DVec3::X * (1. + gap))];
        pair[1].angular.x = 0.2;
        for tick in 1..=82 {
            if tick == 51 {
                pair[1].angular = DVec3::ZERO;
            }
            let impulses = world.step_with_diagnostics(&mut pair, DT).unwrap();
            assert!(impulses.is_empty(), "gap={gap} tick={tick}");
            assert_eq!(
                pair[0].sleeping,
                tick >= if gap < 0.02 { 81 } else { 30 },
                "gap={gap} tick={tick}"
            );
            assert_eq!(pair[1].sleeping, tick >= 81, "gap={gap} tick={tick}");
        }
    }
}

#[test]
fn rapier_predicted_islands_use_the_distance_between_box_features() {
    use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_4};
    for (gap, yaw, linked) in [
        (DVec3::new(1.019, 0., 0.), 0., true),
        (DVec3::new(1.021, 0., 0.), 0., false),
        (DVec3::new(1.01, 1.01, 0.), 0., true),
        (DVec3::new(1.015, 1.015, 0.), 0., false),
        (DVec3::splat(1.015), 0., false),
        (DVec3::new(0.51 + FRAC_1_SQRT_2, 0., 1.01), FRAC_PI_4, true),
        (
            DVec3::new(0.515 + FRAC_1_SQRT_2, 0., 1.015),
            FRAC_PI_4,
            false,
        ),
    ] {
        let mut world = BroadPhase::default();
        let mut pair = [free(1, DVec3::ZERO), free(2, gap)];
        pair[1].pose.rotation = glam::DQuat::from_rotation_z(yaw);
        for tick in 1..=40 {
            world.keep_awake(2);
            assert!(
                world
                    .step_with_diagnostics(&mut pair, DT)
                    .unwrap()
                    .is_empty()
            );
            assert_eq!(
                pair[0].sleeping,
                !linked && tick >= 30,
                "gap={gap} tick={tick}"
            );
            assert!(!pair[1].sleeping);
        }
    }
}

#[test]
fn editing_a_predicted_neighbour_resets_the_clock_even_without_an_impulse() {
    for gap in [0., 0.001, 0.019, 0.021] {
        for edit in [15, 51] {
            let mut world = BroadPhase::default();
            let mut pair = [free(1, DVec3::ZERO), free(2, DVec3::X * (1. + gap))];
            pair[1].angular.x = 2.;
            for tick in 1..=82 {
                if tick == edit {
                    pair[1].pose.translation = DVec3::X * 2.;
                }
                let impulses = world.step_with_diagnostics(&mut pair, DT).unwrap();
                assert!(impulses.is_empty());
                let due = if gap < 0.02 { edit + 29 } else { 30 };
                assert_eq!(
                    pair[0].sleeping,
                    tick >= due,
                    "gap={gap} edit={edit} tick={tick}"
                );
                assert!(!pair[1].sleeping);
            }
        }
    }
}

#[test]
fn rapier_weak_kick_wakes_a_whole_island_not_the_shared_floor() {
    let mut floor = body(1, -DVec3::Z, 0., DVec3::ZERO);
    floor.colliders = [Collider::cuboid(
        DVec3::new(-5., -5., -0.5),
        DVec3::new(5., 5., 0.5),
    )]
    .into();
    let mut bodies = [
        floor,
        free(2, DVec3::ZERO),
        free(3, DVec3::Z),
        free(4, 3. * DVec3::X),
    ];
    for b in &mut bodies[1..] {
        b.gravity = -9.81 * DVec3::Z;
    }
    let mut world = BroadPhase::default();
    for tick in 1..=92 {
        if tick == 61 {
            bodies[2].linear.x += 0.005;
        }
        world.step(&mut bodies, DT).unwrap();
        let sleeping = (31..61).contains(&tick) || tick >= 90;
        assert_eq!(bodies[1].sleeping, sleeping, "bottom tick={tick}");
        assert_eq!(bodies[2].sleeping, sleeping, "top tick={tick}");
        assert_eq!(bodies[3].sleeping, tick >= 31, "remote tick={tick}");
    }
}

#[test]
fn sustained_input_resets_only_its_clock_and_gravity_changes_wake_immediately() {
    let a = 3e-11 * DVec3::X;
    let mut bodies = [body(1, DVec3::ZERO, 1., a), body(2, 3. * DVec3::X, 1., a)];
    let mut world = BroadPhase::default();
    for tick in 1..=90 {
        if tick <= 60 {
            world.keep_awake(2);
        }
        world.step(&mut bodies, DT).unwrap();
        assert_eq!(bodies[0].sleeping, tick >= 30);
        assert_eq!(bodies[1].sleeping, tick == 90);
        if tick < 90 {
            assert!(bodies[1].linear.distance(a * (DT * tick as f64)) < 1e-23);
        }
    }
    bodies[0].gravity = -9.81 * DVec3::Z;
    world.step(&mut bodies, DT).unwrap();
    assert!(!bodies[0].sleeping && bodies[1].sleeping);
    assert!((bodies[0].linear.z + 9.81 * DT).abs() < 1e-12);
}

#[test]
fn removing_a_member_wakes_the_old_island_even_if_it_splits() {
    let mut world = BroadPhase::default();
    let mut chain = vec![free(1, -DVec3::X), free(2, DVec3::ZERO), free(3, DVec3::X)];
    for _ in 0..40 {
        world.step(&mut chain, DT).unwrap();
    }
    assert!(chain.iter().all(|b| b.sleeping));
    chain.remove(1);
    world.step(&mut chain, DT).unwrap();
    assert!(chain.iter().all(|b| !b.sleeping));
    for _ in 0..29 {
        world.step(&mut chain, DT).unwrap();
    }
    assert!(chain.iter().all(|b| b.sleeping));
    world.keep_awake(3);
    world.step(&mut chain, DT).unwrap();
    assert!(chain[0].sleeping && !chain[1].sleeping);
}

#[test]
fn sleeping_load_with_residual_penetration_is_not_an_impact() {
    let mut bodies = [
        body(1, -DVec3::Z, 0., DVec3::ZERO),
        body(2, -11e-6 * DVec3::Z, 100., -9.81 * DVec3::Z),
    ];
    bodies[1].sleeping = true;
    let mut world = BroadPhase::default();
    for _ in 0..3 {
        let frame = world.step_with_contact_debug(&mut bodies, DT).unwrap();
        assert!(bodies[1].sleeping);
        assert!(
            frame.events.is_empty(),
            "{} false impacts",
            frame.events.len()
        );
        let load: f64 = frame.final_contacts.iter().map(|c| c.normal_impulse).sum();
        assert!((load - 100. * 9.81 * DT).abs() < 1e-9);
        assert!(
            frame
                .final_contacts
                .iter()
                .any(|c| c.supporting && c.penetration > 1e-5)
        );
    }
}

#[test]
fn floor_edit_wakes_only_the_unsupported_stack_across_reordering() {
    let mut floor = body(1, -DVec3::Z, 0., DVec3::ZERO);
    let left = Collider::cuboid(DVec3::splat(-0.5), DVec3::splat(0.5));
    let right = Collider::cuboid(DVec3::new(2.5, -0.5, -0.5), DVec3::new(3.5, 0.5, 0.5));
    floor.colliders = [left, right.clone()].into();
    let mut bodies = [
        floor,
        free(2, DVec3::ZERO),
        free(3, DVec3::Z),
        free(4, 3. * DVec3::X),
    ];
    for b in &mut bodies[1..] {
        b.gravity = -9.81 * DVec3::Z;
    }
    let mut world = BroadPhase::default();
    for _ in 0..40 {
        world.step(&mut bodies, DT).unwrap();
    }
    bodies.swap(1, 3);
    world.step(&mut bodies, DT).unwrap();
    assert!(bodies[1..].iter().all(|b| b.sleeping));
    bodies[0].colliders = [right].into();
    let reactions = world.step_with_diagnostics(&mut bodies, DT).unwrap();
    assert!(bodies[1].sleeping && bodies[1].linear == DVec3::ZERO);
    for b in &bodies[2..] {
        assert!(!b.sleeping && (b.linear.z + 9.81 * DT).abs() < 1e-12);
    }
    assert!(reactions.iter().all(|r| (r.first, r.second) == (1, 4)));
}

#[test]
fn removing_support_on_the_sleep_boundary_does_not_suspend_a_free_fall() {
    let mut bodies = vec![
        body(1, -DVec3::Z, 0., DVec3::ZERO),
        body(2, DVec3::ZERO, 1., -9.81 * DVec3::Z),
        body(3, 3. * DVec3::X - DVec3::Z, 0., DVec3::ZERO),
        body(4, 3. * DVec3::X, 1., -9.81 * DVec3::Z),
    ];
    let mut world = BroadPhase::default();
    for _ in 0..29 {
        world.step(&mut bodies, DT).unwrap();
    }
    assert!(!bodies[1].sleeping && !bodies[3].sleeping);
    bodies.remove(0);
    for tick in 1..=2 {
        world.step(&mut bodies, DT).unwrap();
        assert!(!bodies[0].sleeping);
        assert!((bodies[0].linear.z + 9.81 * DT * tick as f64).abs() < 1e-12);
        assert_eq!(bodies[2].sleeping, tick == 2);
    }
}

#[test]
fn reshaping_a_sleeping_member_wakes_it_and_the_island_it_left() {
    let mut world = BroadPhase::default();
    let mut bodies = [free(1, DVec3::ZERO), free(2, DVec3::X)];
    for _ in 0..40 {
        world.step(&mut bodies, DT).unwrap();
    }
    assert!(bodies.iter().all(|b| b.sleeping));
    let half = DVec3::splat(0.25);
    bodies[1].colliders = [Collider::cuboid(-half, half)].into();
    for tick in 1..=30 {
        world.step(&mut bodies, DT).unwrap();
        assert_eq!(
            bodies[0].sleeping,
            tick == 30,
            "unchanged member, tick={tick}"
        );
        assert_eq!(bodies[1].sleeping, tick == 30, "edited member, tick={tick}");
    }
}

#[test]
fn moving_a_sleeping_member_without_changing_its_velocity_wakes_both_halves() {
    let mut world = BroadPhase::default();
    let mut bodies = [free(1, DVec3::ZERO), free(2, DVec3::X)];
    for _ in 0..40 {
        world.step(&mut bodies, DT).unwrap();
    }
    assert!(bodies.iter().all(|b| b.sleeping));
    bodies[1].pose.translation.x += 1.;
    world.step(&mut bodies, DT).unwrap();
    assert!(bodies.iter().all(|b| !b.sleeping));
}

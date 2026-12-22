use super::*;
use crate::{DT, Mass};

#[test]
fn broad_candidate_does_not_load_a_real_gap() {
    let mut bodies = [
        body(1, DVec3::ZERO, 0., DVec3::ZERO),
        body(2, DVec3::Z * (1. + 1.5e-8), 100., DVec3::ZERO),
    ];
    bodies[1].linear = -DVec3::Z * 1e-7;
    let mut broad = BroadPhase::default();
    assert_eq!(broad.pairs(&bodies, DT).len(), 1);
    let events = broad.step_with_diagnostics(&mut bodies, DT).unwrap();
    assert!(events.is_empty());
    assert_eq!(bodies[1].linear, -DVec3::Z * 1e-7);
    assert!(bodies[1].pose.translation.z > 1. + 1e-8);
}

#[test]
fn shallow_penetration_is_corrected_without_velocity_or_load() {
    for (depth, penetrates) in [(5e-11, false), (2e-10, true), (5e-7, true)] {
        let mut bodies = [
            body(1, DVec3::ZERO, 0., DVec3::ZERO),
            body(2, DVec3::Z * (1. - depth), 100., DVec3::ZERO),
        ];
        let [a, b] = &bodies;
        assert_eq!(
            overlaps(a.pose, &a.colliders[0], b.pose, &b.colliders[0]),
            penetrates
        );
        assert!(step_with_diagnostics(&mut bodies, DT).unwrap().is_empty());
        assert_eq!(
            bodies[1].pose.translation.z,
            if penetrates { 1. } else { 1. - depth }
        );
        assert_eq!(bodies[1].linear, DVec3::ZERO);
        assert!(!bodies[1].sleeping);
    }
}

#[test]
fn loaded_rest_tracks_the_moving_base_until_removal() {
    for sign in [-1., 1.] {
        let origin = DVec3::splat(sign * 1e6);
        let motion = DVec3::X * (100. * sign);
        let mut bodies = [
            body(1, origin, 0., DVec3::ZERO),
            body(2, origin + DVec3::Z, 100., -DVec3::Z * 9.81),
        ];
        bodies[0].linear = motion;
        bodies[1].linear = motion;
        let mut broad = BroadPhase::default();
        for _ in 0..60 {
            broad.step(&mut bodies, DT).unwrap();
            assert!(bodies[1].sleeping);
            assert_eq!(bodies[1].linear, motion);
            assert_eq!(bodies[1].angular, DVec3::ZERO);
            assert_eq!(bodies[1].center() - bodies[0].center(), DVec3::Z);
        }
        bodies[0].pose.translation -= DVec3::Z;
        broad.step(&mut bodies, DT).unwrap();
        assert!(!bodies[1].sleeping);
        assert_eq!(bodies[1].linear, motion - DVec3::Z * (9.81 * DT));
    }
}

fn settle(bodies: &mut [Body]) -> Vec<ContactDiagnostic> {
    let mut events = Vec::new();
    solve_contacts(
        &mut BroadPhase::default(),
        bodies,
        0.,
        &mut Report::Contacts(&mut events),
        None,
    );
    events
}

#[test]
fn two_supports_require_a_common_rest_velocity_in_either_order() {
    for (sign, common) in [(-1., false), (1., false), (-1., true), (1., true)] {
        let mut cargo = body(1, DVec3::Z, 100., -DVec3::Z * 9.81);
        cargo.linear = cargo.gravity * DT;
        let support = |id, x| {
            let mut deck = body(id, DVec3::X * x, 0., DVec3::ZERO);
            let h = DVec3::new(0.1875, 0.5, 0.5);
            deck.colliders = Arc::from([Collider::cuboid(-h, h)]);
            deck.linear = DVec3::X * (x * 1e-8);
            deck
        };
        let mut bodies = [support(2, 0.25 * sign), cargo, support(3, -0.25 * sign)];
        if common {
            bodies[2].linear = bodies[0].linear;
        }
        let events = settle(&mut bodies);
        assert!(events.iter().any(|c| c.first == 2));
        assert!(events.iter().any(|c| c.second == 3));
        assert_eq!(bodies[1].sleeping, common, "{:?}", bodies[1]);
        if common {
            assert_eq!(bodies[1].linear, bodies[0].linear);
        }
    }
}

#[test]
fn a_sliding_contact_prevents_rest_on_another_support() {
    let mut bodies = [
        body(1, DVec3::ZERO, 0., DVec3::ZERO),
        body(2, DVec3::Z, 100., -DVec3::Z * 9.81),
        body(3, DVec3::Z * 2., 1., DVec3::ZERO),
    ];
    bodies[1].linear = bodies[1].gravity * DT;
    bodies[2].linear = DVec3::new(0.2, 0., -0.001);
    let events = settle(&mut bodies);
    assert!(events.iter().any(|c| c.first == 1));
    assert!(events.iter().any(|c| c.second == 3));
    assert!(bodies[2].linear.x > 0.1);
    assert!(!bodies[1].sleeping);
}

#[test]
fn a_saturated_row_without_slip_allows_static_rest() {
    let mut bodies = [
        body(1, DVec3::ZERO, 0., DVec3::ZERO),
        body(2, DVec3::Z, 100., -DVec3::Z * 9.81),
    ];
    bodies[1].linear = DVec3::new(0.104, 0., -9.81 * DT);
    let events = settle(&mut bodies);
    assert!(
        events
            .iter()
            .any(|c| c.friction_impulse.length() >= REST_FRICTION_LIMIT * c.normal_impulse),
        "{events:?}"
    );
    assert!(bodies[1].sleeping, "{:?}", bodies[1]);
}

#[test]
fn weak_gravity_does_not_cancel_slow_separation() {
    let mut bodies = [
        body(1, DVec3::ZERO, 0., DVec3::ZERO),
        body(2, DVec3::Z, 100., -DVec3::Z * 1e-8),
    ];
    bodies[1].sleeping = true;
    bodies[1].linear.z = 3e-9;
    assert!(step_with_diagnostics(&mut bodies, DT).unwrap().is_empty());
    assert!(!bodies[1].sleeping);
    assert_eq!(bodies[1].linear.z, 3e-9 - DT * 1e-8);
    assert!(bodies[1].center().z > 1.);
}

#[test]
fn weak_support_preserves_long_arm_tip_speed_and_short_arm_spin() {
    for sign in [-1., 1.] {
        for (arm, spin) in [(512., 5e-9), (0.125, 2e-8)] {
            let mut post = body(1, -DVec3::Z * 0.5, 0., DVec3::ZERO);
            let mut rod = body(2, DVec3::Z * 0.125, 100., -DVec3::Z * 1e-8);
            let h = DVec3::new(arm, 0.125, 0.125);
            let p = DVec3::new(0.0625, 0.0625, 0.5);
            post.colliders = Arc::from([Collider::cuboid(-p, p)]);
            rod.colliders = Arc::from([Collider::cuboid(-h, h)]);
            rod.mass = Mass::cuboid(-h, h, 100.);
            rod.angular.z = spin * sign;
            let mut bodies = [post, rod];
            let events = step_with_diagnostics(&mut bodies, DT).unwrap();
            assert!(!events.is_empty());
            let rod = &bodies[1];
            assert!(!rod.sleeping);
            let tip = rod.velocity_at(rod.center() + arm * DVec3::X);
            assert!(sign * (tip.y - rod.linear.y) > 0.9 * arm * spin, "{rod:?}");
        }
    }
}

#[test]
fn a_continuous_push_above_static_friction_accumulates_below_rest_speed() {
    let acceleration = DVec3::new(1e-7, 0., -1e-7);
    let mut bodies = [
        body(1, DVec3::Z, 100., acceleration),
        body(2, DVec3::ZERO, 0., DVec3::ZERO),
    ];
    for tick in 1..=8 {
        assert!(!step_with_diagnostics(&mut bodies, DT).unwrap().is_empty());
        let cargo = &bodies[0];
        assert!(!cargo.sleeping);
        assert!(cargo.linear.x > tick as f64 * DT * 3e-8, "{cargo:?}");
        assert!(cargo.linear.x < 1e-8);
    }
}

#[test]
fn small_speed_updates_still_transmit_the_full_heavy_stack_impulse() {
    let mut bodies = [
        body(1, DVec3::ZERO, 0., DVec3::ZERO),
        body(2, DVec3::Z, 1e5, DVec3::ZERO),
        body(3, DVec3::Z * 2., 1e5, DVec3::ZERO),
    ];
    bodies[1].linear.z = -5e-8;
    bodies[2].linear.z = -5e-8;
    let events = step_with_diagnostics(&mut bodies, DT).unwrap();
    for (id, expected) in [(2, 0.01), (3, 0.005)] {
        let impulse: f64 = events
            .iter()
            .filter(|c| c.second == id)
            .map(|c| c.normal_impulse)
            .sum();
        assert!((impulse - expected).abs() < 1e-7, "{impulse}");
    }
    for c in events {
        let a = &bodies[c.first as usize - 1];
        let b = &bodies[c.second as usize - 1];
        let normal_speed = (b.velocity_at(c.point) - a.velocity_at(c.point)).dot(c.normal);
        assert!(normal_speed.abs() < 1e-12, "{normal_speed}");
    }
}

#[test]
fn convergence_samples_are_local_to_each_solve_and_do_not_affect_motion() {
    let mut original = [
        body(1, DVec3::ZERO, 0., DVec3::ZERO),
        body(2, DVec3::Z, 100., DVec3::ZERO),
    ];
    original[1].linear = DVec3::Z;
    let mut broad = BroadPhase::default();
    let reports = broad.step_with_convergence(&mut original, DT).unwrap();
    assert_eq!(reports.len(), 1);
    assert_eq!(reports[0].time, 0.);
    assert_eq!(reports[0].max_normal_error_mps, 0.);
    assert_eq!(reports[0].iterations, 1);
    assert!(reports[0].stopped_by_delta);

    original[1].linear = -DVec3::Z * 2.;
    let mut measured = original.clone();
    let reports = broad.step_with_convergence(&mut measured, DT).unwrap();
    let events = step_with_diagnostics(&mut original, DT).unwrap();
    assert!(!events.is_empty());
    assert_eq!(reports.len(), 2);
    assert_eq!(reports[0].time, events[0].time);
    assert!(reports[0].time > 0. && reports[0].time < DT);
    assert_eq!(reports[1].time, DT);
    for s in reports {
        assert_eq!(s.constraints, 4);
        assert!(s.stopped_by_delta && s.last_delta_mps < SOLVER_DELTA_MPS);
        assert!(s.max_normal_error_mps < 1e-12);
    }
    for (a, b) in original.iter().zip(measured) {
        assert_eq!(a.pose, b.pose);
        assert_eq!(a.linear, b.linear);
        assert_eq!(a.angular, b.angular);
        assert_eq!(a.sleeping, b.sleeping);
    }
}

#[test]
fn repeated_small_impulses_accumulate_in_free_flight() {
    let mut b = body(1, DVec3::ZERO, 1e8, DVec3::ZERO);
    let mut broad = BroadPhase::default();
    let ticks = 3600 * crate::HZ;
    let dv = 1000. * DT / b.mass.kg;
    for _ in 0..ticks {
        b.linear.x += dv;
        broad.step(std::slice::from_mut(&mut b), DT).unwrap();
    }
    let speed = dv * ticks as f64;
    assert!((b.linear.x - speed).abs() < 1e-12);
    assert!((b.pose.translation.x - speed * (ticks + 1) as f64 * DT * 0.5).abs() < 1e-8);
    assert!(!b.sleeping);
}

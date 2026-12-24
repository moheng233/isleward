use super::*;
use crate::DT;

fn leaning_stack() -> (BroadPhase, Vec<Body>, settling::Loads) {
    let mut broad = BroadPhase::default();
    let mut bodies = vec![
        body(1, DVec3::ZERO, 0., DVec3::ZERO),
        body(2, DVec3::Z, 100., -9.81 * DVec3::Z),
        body(3, 2. * DVec3::Z, 100., -9.81 * DVec3::Z),
    ];
    broad.supports.begin(DT);
    let mut loads = settling::Loads::default();
    for b in &mut bodies {
        b.linear = b.linear_after_gravity(DT);
    }
    solve_contacts(
        &mut broad,
        &mut bodies,
        0.,
        &mut Report::Off,
        None,
        &mut loads,
    );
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
    broad.supports.begin(DT);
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
    broad.supports.begin(DT);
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

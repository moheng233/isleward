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

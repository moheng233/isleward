use super::*;
use crate::{DT, Mass};
use glam::DQuat;

const GRAVITY: DVec3 = DVec3::new(0., 0., -9.81);
const WALK: Control = Control {
    direction: DVec3::X,
    run: false,
    jump: false,
};
const START: f64 = -WALK_SPEED * DT / 2.;

fn deck(right: f64, angle: f64, prescribed: bool) -> Body {
    Body {
        id: 1,
        pose: Pose {
            rotation: DQuat::from_rotation_y(angle),
            translation: DVec3::ZERO,
        },
        linear: DVec3::Y,
        angular: DVec3::ZERO,
        mass: Mass {
            kg: 240.,
            center: DVec3::new(START, 0., -0.1),
            inertia: DMat3::IDENTITY * 240.,
        },
        prescribed,
        sleeping: false,
        gravity: DVec3::ZERO,
        colliders: [Collider::cuboid(
            DVec3::new(-2., -1., -0.2),
            DVec3::new(right, 1., 0.),
        )]
        .into(),
    }
}

fn grounded(bodies: &mut [Body]) -> Character {
    let base = &bodies[0];
    let n = base.pose.rotation * DVec3::Z;
    let mut actor = Character::new(base.pose.point(DVec3::X * START) + (n - DVec3::Z) * RADIUS);
    actor.velocity = base.linear + base.pose.rotation * DVec3::X * WALK_SPEED - n * 0.1;
    actor.finish(bodies).unwrap();
    assert_eq!(actor.support.unwrap().body, 1);
    assert!(actor.support_load > 0.);
    actor
}

fn stride(actor: &mut Character, bodies: &mut [Body]) -> Option<u64> {
    let mut broad = BroadPhase::default();
    let state = actor
        .workshop_walk(&mut broad, bodies, WALK, false, GRAVITY)
        .unwrap();
    assert!(matches!(state, Walk::Striding { body: 1, .. }));
    assert!(actor.support_load > 0., "{actor:?}");
    broad.step(bodies, DT).unwrap();
    actor.finish_indexed(&mut broad, bodies).unwrap();
    assert!(actor.support.is_none(), "{actor:?}");
    actor.departed_edge(state, &broad, bodies)
}

#[test]
fn walking_off_flat_and_rotated_faces_accounts_only_for_normal_pressure() {
    for angle in [0., -0.4, 0.4] {
        let mut bodies = [deck(0., angle, true)];
        let mut actor = grounded(&mut bodies);
        let n = bodies[0].pose.rotation * DVec3::Z;
        let free = actor.velocity + GRAVITY * DT;
        assert_eq!(
            stride(&mut actor, &mut bodies),
            Some(1),
            "{angle} {actor:?}"
        );
        assert!(
            actor
                .velocity
                .abs_diff_eq(free - n * GRAVITY.dot(n) * DT, 1e-9)
        );
        assert_eq!(bodies[0].linear, DVec3::Y);
    }
}

#[test]
fn finite_platform_shares_the_load_but_cannot_launch_with_grace() {
    for boost in [0., 0.02] {
        let mut bodies = [deck(0., 0., false)];
        let mut actor = grounded(&mut bodies);
        bodies[0].linear.z += boost;
        let before = (actor.velocity, bodies[0].linear);
        let lever = WALK_SPEED * DT / 4.;
        let inverse = actor.mass.recip() + 1. / 240. + lever.powi(2) / 240.;
        let impulse = (boost - GRAVITY.z * DT) / inverse;
        let departed = stride(&mut actor, &mut bodies);
        let j = actor.mass * (actor.velocity.z - before.0.z - GRAVITY.z * DT);
        let recoil = 240. * (before.1.z - bodies[0].linear.z);
        assert!((j - impulse).abs() < 1e-9, "{boost} {j} {impulse}");
        assert!((j - recoil).abs() < 1e-9, "{j} {recoil}");
        assert_eq!(departed, (boost == 0.).then_some(1));
    }
}

#[test]
fn a_head_strike_on_the_same_body_is_not_a_support_impulse() {
    let mut base = deck(0., 0., true);
    let roof = Collider::cuboid(DVec3::new(0.236, -1., 1.72), DVec3::new(1., 1., 2.));
    base.colliders = [base.colliders[0].clone(), roof].into();
    let mut bodies = [base];
    let mut actor = grounded(&mut bodies);
    assert_eq!(stride(&mut actor, &mut bodies), None);
    assert!(actor.velocity.z < -1. && actor.velocity.x < WALK_SPEED);
}

#[test]
fn a_second_contact_across_a_gap_is_not_the_original_footing() {
    for same_body in [false, true] {
        let mut bodies = vec![deck(START + 0.0005, 0., true)];
        let far = Collider::cuboid(DVec3::new(-0.022, -1., -0.2), DVec3::new(0., 1., 0.));
        if same_body {
            bodies[0].colliders = [bodies[0].colliders[0].clone(), far].into();
        } else {
            bodies.push(Body {
                id: 2,
                colliders: [far].into(),
                ..deck(0., 0., true)
            });
        }
        let mut actor = grounded(&mut bodies);
        assert_eq!(
            stride(&mut actor, &mut bodies),
            None,
            "{same_body} {actor:?}"
        );
        assert!(actor.velocity.abs_diff_eq(DVec3::new(4., 1., 0.), 1e-9));
    }
}

#[test]
fn departing_a_coplanar_step_in_thickness_matches_one_deck() {
    for reverse in [false, true] {
        let seam = START + 0.003;
        let mut base = deck(seam, 0., true);
        let other = Collider::cuboid(DVec3::new(seam, -1., -0.4), DVec3::new(0., 1., 0.));
        let mut leaves = [base.colliders[0].clone(), other];
        if reverse {
            leaves.reverse();
        }
        base.colliders = leaves.into();
        let mut bodies = [base];
        let mut actor = grounded(&mut bodies);
        let departed = stride(&mut actor, &mut bodies);
        assert!(
            actor
                .velocity
                .abs_diff_eq(DVec3::new(WALK_SPEED, 1., 0.), 1e-9)
        );
        assert_eq!(departed, Some(1), "{reverse} {actor:?}");
    }
}

#[test]
fn a_single_shared_corner_does_not_join_departure_faces() {
    let seam = START + 0.003;
    let mut base = deck(seam, 0., true);
    base.colliders = [
        Collider::cuboid(DVec3::new(-2., -1., -0.2), DVec3::new(seam, 0., 0.)),
        Collider::cuboid(DVec3::new(seam, 0., -0.4), DVec3::new(0., 1., 0.)),
    ]
    .into();
    let mut bodies = [base];
    let mut actor = grounded(&mut bodies);
    assert_eq!(stride(&mut actor, &mut bodies), None);
    assert!(
        actor
            .velocity
            .abs_diff_eq(DVec3::new(WALK_SPEED, 1., 0.), 1e-9)
    );
}

#[test]
fn two_clear_ends_of_a_buried_segment_do_not_prove_exposure() {
    let mut base = deck(0., 0., true);
    let cap = Collider::cuboid(DVec3::new(-0.026, -1., 0.), DVec3::new(-0.024, 1., 0.00002));
    base.colliders = [base.colliders[0].clone(), cap].into();
    let mut bodies = [base];
    let mut actor = grounded(&mut bodies);
    let departed = stride(&mut actor, &mut bodies);
    assert!(
        actor
            .velocity
            .abs_diff_eq(DVec3::new(WALK_SPEED, 1., 0.), 1e-9)
    );
    assert_eq!(departed, None, "{actor:?}");
}

thread_local! {
    static CHECKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(super) fn check_path() {
    CHECKS.set(CHECKS.get() + 1);
}

#[test]
fn the_segment_is_checked_only_on_possible_departure() {
    let mut bodies = [deck(0., 0., true)];
    let mut actor = grounded(&mut bodies);
    let mut broad = BroadPhase::default();
    CHECKS.set(0);
    let state = actor
        .workshop_walk(&mut broad, &mut bodies, WALK, false, GRAVITY)
        .unwrap();
    assert!(actor.support.is_some());
    assert_eq!(actor.departed_edge(state, &broad, &bodies), None);
    assert_eq!(CHECKS.get(), 0);
    broad.step(&mut bodies, DT).unwrap();
    actor.finish_indexed(&mut broad, &mut bodies).unwrap();
    assert!(actor.support.is_none());
    let mut thrown = actor;
    thrown.velocity.z += 1.;
    assert_eq!(thrown.departed_edge(state, &broad, &bodies), None);
    assert_eq!(CHECKS.get(), 0);
    assert_eq!(actor.departed_edge(state, &broad, &bodies), Some(1));
    assert_eq!(CHECKS.get(), 1);
    eprintln!(
        "Walk={} pressure={} Character={} path_queries=0,0,1",
        size_of::<Walk>(),
        size_of::<StridePressure>(),
        size_of::<Character>()
    );
}

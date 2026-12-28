use super::*;
use crate::world::cuboid;
use isleward_physics::broad_phase::BroadPhase;

const O: DVec3 = DVec3::ZERO;
const X: DVec3 = DVec3::X;
const Y: DVec3 = DVec3::Y;
const Z: DVec3 = DVec3::Z;

fn rotor() -> Body {
    let mut b = cuboid(31, DVec3::new(0.2, 0.5, 0.8), 13.7, O, 2. * X);
    let r = DMat3::from_rotation_y(0.4);
    b.mass.inertia = r * b.mass.inertia * r.transpose();
    b.pose.rotation = DQuat::from_rotation_x(0.7) * DQuat::from_rotation_z(0.3);
    b.angular = DVec3::new(3., -2., 4.);
    b
}

fn first_error(frame: &Frame) -> Option<&'static str> {
    let mut c = Checks::default();
    reconcile(&mut c, frame);
    c.first_rule
}

#[test]
fn free_spin_tiny_force_and_prescribed_motion_are_distinct() {
    let mut tiny = cube(6, 1., 4. * Y, X);
    tiny.gravity = 1e-15 * X;
    let mut prescribed = cube(8, 4., -4. * Y, -2. * X);
    prescribed.gravity = -9.81 * Z;
    prescribed.prescribed = true;
    let mut c = Checks::default();
    let frame = once(&mut c, vec![rotor(), tiny, prescribed]);
    assert!(!c.failed(), "{:?}", c.first_rule);
    assert!(frame.contacts.is_empty());
    for s in &frame.audit.substeps[..SUBSTEPS] {
        let spin = s.free[0];
        assert!(spin.applied && spin.gyroscopic_angular.length() > 1e-4);
        assert_eq!(spin.external_linear, O);
        assert_eq!(s.solved[0], s.before[0]);
        assert!(s.free[1].applied);
        assert_eq!(s.free[1].external_linear, 1e-15 * SUBSTEP_DT * X);
        assert_eq!(s.before[1].linear, s.incoming[1].linear);
        assert!(!s.free[2].applied);
        assert_eq!(s.before[2], s.incoming[2]);
    }
    let end = &frame.audit.substeps[SUBSTEPS];
    assert!(end.free.iter().all(|f| !f.applied));
    assert_eq!(end.incoming, end.before);
}

#[test]
fn reject_forged_free_motion_even_when_contact_response_is_unchanged() {
    let mut b = rotor();
    b.gravity = -9.81 * Z;
    let mut c = Checks::default();
    let mut frame = once(&mut c, vec![b]);
    assert!(!c.failed(), "{:?}", c.first_rule);
    let original = frame.audit.clone();
    for (mutation, expected) in [
        "motion-continuity",
        "free-source",
        "free-flight",
        "applied[Ns]",
        "gyroscopic[Nms]",
        "balance[Nms]",
    ]
    .into_iter()
    .enumerate()
    {
        frame.audit.clone_from(&original);
        let s = &mut frame.audit.substeps[1];
        match mutation {
            0 => s.incoming[0].angular += X,
            1 => s.free[0].applied = false,
            2 => s.free[0].gyroscopic_angular = O,
            3 => {
                s.free[0].external_linear = O;
                s.before[0].linear = s.incoming[0].linear;
                s.solved[0].linear = s.before[0].linear;
            }
            4 => {
                s.free[0].gyroscopic_angular = O;
                s.before[0].angular = s.incoming[0].angular;
                s.solved[0].angular = s.before[0].angular;
            }
            _ => s.solved[0].angular += Y,
        }
        assert_eq!(first_error(&frame), Some(expected));
    }
}

#[test]
fn contact_balance_uses_the_input_tensor() {
    let mut c = Checks::default();
    let mut frame = once(
        &mut c,
        vec![cube(11, 100., O, 3. * X + 0.2 * Y), cube(42, 100., X, O)],
    );
    assert!(!c.failed(), "{:?}", c.first_rule);
    assert!(frame.audit.substeps[0].solved[0].angular.length() > 1e-4);
    frame.before[0].mass.inertia *= 1.02;
    assert_eq!(first_error(&frame), Some("balance[Nms]"));
}

#[test]
fn reject_incomplete_warm_start_observations() {
    let mut deck = cube(11, 1., -Z, O);
    deck.prescribed = true;
    let mut b = cube(12, 1., O, X);
    b.gravity = -9.81 * Z;
    let mut c = Checks::default();
    let mut frame = once(&mut c, vec![deck, b]);
    assert!(!c.failed(), "{:?}", c.first_rule);
    let (step, row) = frame
        .audit
        .substeps
        .iter()
        .enumerate()
        .find_map(|(k, s)| {
            let a = s
                .attempts
                .iter()
                .find(|a| a.accepted && a.kind == AttemptKind::Warm)?;
            let &i = a
                .rows
                .iter()
                .find(|&&i| s.rows[i].seed_friction.length() > 1e-6)?;
            Some((k, i))
        })
        .expect("no measured friction warm start");
    let original = frame.audit.clone();
    let seed = &mut frame.audit.substeps[step].rows[row];
    seed.seed_friction = seed.seed_friction.length() * seed.net.normal;
    assert_eq!(first_error(&frame), Some("warm-tangent[Ns]"));
    frame.audit.clone_from(&original);
    let seed = &mut frame.audit.substeps[step].rows[row];
    seed.seed_normal = 0.;
    seed.seed_friction = O;
    assert_eq!(first_error(&frame), Some("warm-seed"));
    frame.audit.clone_from(&original);
    frame.audit.substeps[step]
        .attempts
        .iter_mut()
        .find(|a| a.accepted && a.kind == AttemptKind::Warm)
        .unwrap()
        .rows
        .push(row);
    assert_eq!(first_error(&frame), Some("warm-row"));
    frame.audit = original;
    frame.solves[0].stop = SolveStop::Unobserved;
    assert_eq!(first_error(&frame), Some("solve-observed"));
}

fn sleep_transition(world: &mut World, c: &mut Checks, b: &mut Body) -> Frame {
    (1..=32)
        .map(|_| world.step(c, std::slice::from_mut(b)))
        .find(|f| f.after[0].sleeping)
        .expect("missing sleep transition")
}

#[test]
fn reject_corrupted_sleep_evidence_at_the_actual_drift_transition() {
    let mut c = Checks::default();
    let mut b = cube(11, 1., O, 0.01 * X);
    b.angular = 0.01 * Z;
    let mut frame = sleep_transition(&mut World::default(), &mut c, &mut b);
    assert!(!c.failed(), "{:?}", c.first_rule);
    let projection = frame.audit.sleep[0];
    assert!(projection.quiet_seconds - SUBSTEP_DT < 0.5);
    assert!(projection.angular.distance(0.01 * Z) <= 1e-12);
    assert_eq!(
        (projection.linear, projection.angular),
        (frame.before[0].linear, frame.before[0].angular)
    );
    frame.audit.sleep[0].quiet_seconds = 0.49;
    assert_eq!(first_error(&frame), Some("sleep-projection"));
    frame.audit.sleep[0] = projection;
    frame.audit.sleep[0].angular = O;
    assert_eq!(first_error(&frame), Some("sleep-projection"));
    frame.audit.sleep[0] = projection;
    frame.audit.substeps[1].path[0].linear = 0.001 * X;
    assert_eq!(first_error(&frame), Some("suspended"));
}

#[test]
fn sleeping_retains_nominal_load_and_waking_applies_it_immediately() {
    let mut world = World::default();
    let mut c = Checks::default();
    let mut b = cube(11, 1., O, 0.01 * X);
    b.gravity = 0.001 * Y;
    b.angular = 0.01 * Z;
    let mut frame = sleep_transition(&mut world, &mut c, &mut b);
    assert!(!c.failed(), "{:?}", c.first_rule);
    assert_eq!(frame.audit.sleep.len(), 1);
    let p = frame.audit.sleep[0];
    assert_eq!(p.time, 0.);
    assert_eq!(p.linear, frame.before[0].linear);
    assert_eq!(p.angular, frame.before[0].angular);
    assert_eq!(
        p.quiet_seconds,
        (0..=(c.tick - 1) * SUBSTEPS).fold(0., |sum, _| sum + SUBSTEP_DT)
    );
    frame.audit.sleep[0].time = SUBSTEP_DT;
    assert_eq!(first_error(&frame), Some("sleep-projection"));
    let asleep = world.step(&mut c, std::slice::from_mut(&mut b));
    assert_eq!(asleep.audit.external, [(11, b.gravity * DT)]);
    assert!(asleep.audit.sleep.is_empty());
    for s in &asleep.audit.substeps {
        assert!(s.before[0].sleeping && !s.free[0].applied);
        assert_eq!(s.free[0].external_linear, O);
    }
    world.keep_awake(b.id);
    let awake = world.step(&mut c, std::slice::from_mut(&mut b));
    let s = &awake.audit.substeps[0];
    assert!(s.incoming[0].sleeping && !s.before[0].sleeping && s.free[0].applied);
    assert_eq!(s.free[0].external_linear, b.gravity * SUBSTEP_DT);
    assert!(!c.failed(), "{:?}", c.first_rule);
}

#[test]
fn midstep_projection_is_recorded_but_still_fails_the_timing_rule() {
    let mut c = Checks::default();
    let mut b = cube(11, 1., X, 0.01 * Y);
    let mut frame = sleep_transition(&mut World::default(), &mut c, &mut b);
    assert_eq!(c.first_rule, Some("no-midstep-sleep"));
    let p = frame.audit.sleep[0];
    assert_eq!(p.time, SUBSTEP_DT);
    assert_eq!(p.linear, frame.audit.substeps[0].after[0].linear);
    let s = &frame.audit.substeps[1];
    assert!(s.before[0].sleeping && !s.free[0].applied);
    assert_eq!(s.before[0].linear, O);
    assert_eq!(s.solved[0].linear, O);
    frame.audit.sleep.clear();
    assert_eq!(first_error(&frame), Some("sleep-projection"));
}

#[test]
fn toggling_audit_and_reordering_bodies_preserves_motion() {
    let mut reference = BroadPhase::default();
    let mut switched = BroadPhase::default();
    let mut a = [rotor(), cube(22, 5., 4. * Y, -X)];
    let mut b = a.clone();
    for t in 0..6 {
        if t == 3 {
            a.reverse();
            b.reverse();
        }
        reference.step(&mut a, DT).unwrap();
        if t % 2 == 0 {
            switched.step(&mut b, DT).unwrap();
        } else {
            let audit = switched.step_with_audit(&mut b, DT).unwrap();
            for (i, free) in audit.substeps[0].free.iter().enumerate() {
                assert_eq!(free.id, b[i].id);
                assert_eq!(free.gyroscopic_angular != O, free.id == 31);
            }
        }
        for (x, y) in a.iter().zip(&b) {
            assert_eq!(
                (x.pose, x.linear, x.angular, x.sleeping),
                (y.pose, y.linear, y.angular, y.sleeping)
            );
        }
    }
}

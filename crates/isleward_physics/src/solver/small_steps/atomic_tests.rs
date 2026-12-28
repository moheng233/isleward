use crate::{
    Body, Collider, DT, Mass, Pose,
    broad_phase::{Aabb, BroadPhase},
    solver::{Report, audit::StepAudit, kernel as r},
};
use glam::DVec3;
use std::sync::Arc;

fn scene() -> [Body; 3] {
    let half = DVec3::splat(0.5);
    let floor = Body {
        id: 11,
        pose: Pose::IDENTITY,
        linear: DVec3::X,
        angular: DVec3::ZERO,
        mass: Mass::cuboid(-half, half, 1.),
        colliders: [Collider::cuboid(-half, half)].into(),
        prescribed: true,
        sleeping: false,
        gravity: -9.81 * DVec3::Z,
    };
    let mut cargo = floor.clone();
    cargo.id = 22;
    cargo.prescribed = false;
    cargo.pose.translation = DVec3::Z;
    cargo.angular = 0.17 * DVec3::Z;
    let mut falling = cargo.clone();
    falling.id = 33;
    falling.pose.translation = 4. * DVec3::Z;
    falling.linear = DVec3::ZERO;
    falling.angular = DVec3::ZERO;
    falling.sleeping = true;
    [floor, cargo, falling]
}

fn same_bodies(actual: &[Body], expected: &[Body]) {
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.iter().zip(expected) {
        assert_eq!(a.id, b.id);
        assert_eq!(
            (a.pose, a.linear, a.angular, a.sleeping),
            (b.pose, b.linear, b.angular, b.sleeping),
            "id={}",
            a.id
        );
        assert_eq!(
            (a.mass, a.gravity, a.prescribed),
            (b.mass, b.gravity, b.prescribed)
        );
        assert!(Arc::ptr_eq(&a.colliders, &b.colliders));
    }
}

fn check_failure(
    bodies: &mut [Body],
    inject: fn(usize, &mut r::State, &mut r::PhysicsPipeline),
    observe: fn(&mut BroadPhase, &mut [Body]) -> Result<(), String>,
    reason: &str,
) {
    let mut world = BroadPhase::default();
    let initial = bodies.to_vec();
    world.step(&mut initial.clone(), DT).unwrap();
    let pairs = world.pairs(bodies, 0.).to_vec();
    assert_eq!(pairs.is_empty(), bodies.len() == 1);
    let trailing_edge = Aabb {
        min: DVec3::new(-0.5, -0.01, -0.01),
        max: DVec3::new(-0.499, 0.01, 0.01),
    };
    assert!(world.any(trailing_edge, |i| i == 0));
    world.solver.as_mut().unwrap().simulation.before_collect = Some(inject);
    let error = observe(&mut world, bodies).unwrap_err();
    assert!(error.starts_with(reason), "{error}");
    same_bodies(bodies, &initial);
    assert!(world.any(trailing_edge, |i| i == 0));
    assert_eq!(world.query_pairs(), pairs);
    assert_eq!(world.step_stats(), Default::default());

    let mut cold = BroadPhase::default();
    let mut reference = initial.clone();
    cold.step(&mut reference, DT).unwrap();
    assert_ne!(reference[0].pose, initial[0].pose);
    if reference.len() > 1 {
        assert_ne!(reference[1].angular, initial[1].angular);
        assert_ne!(reference[2].sleeping, initial[2].sleeping);
        assert_ne!(reference[2].linear, initial[2].linear);
    }
    observe(&mut world, bodies).unwrap();
    same_bodies(bodies, &reference);
    assert!(!world.any(trailing_edge, |i| i == 0));
    assert_eq!(world.query_pairs(), cold.query_pairs());
    assert_eq!(world.step_stats(), cold.step_stats());
}

fn audit(world: &mut BroadPhase, bodies: &mut [Body]) -> Result<(), String> {
    let log = world.step_with_audit(bodies, DT)?;
    if bodies.len() == 1 {
        assert!(log.substeps.is_empty());
    } else {
        assert_eq!(log.substeps.len(), 5);
        let first = &log.substeps[0].rows;
        assert!(!first.is_empty());
        assert!(
            first
                .iter()
                .all(|r| r.seed_normal == 0. && r.seed_friction == DVec3::ZERO)
        );
    }
    Ok(())
}

fn lose_second_sample(i: usize, _: &mut r::State, pipeline: &mut r::PhysicsPipeline) {
    if i == 1 {
        *pipeline = r::PhysicsPipeline::new();
    }
}

#[test]
fn missing_second_contact_seed_is_atomic() {
    check_failure(
        &mut scene(),
        lose_second_sample,
        audit,
        &format!("missing contact seed at {}:", DT / 4.),
    );
}

#[test]
fn missing_second_solve_is_atomic() {
    check_failure(
        &mut scene(),
        lose_second_sample,
        |world, bodies| world.step_with_convergence(bodies, DT).map(|_| ()),
        &format!("unobserved contact solve at {}:", DT / 4.),
    );
}

#[test]
fn missing_second_free_motion_is_atomic() {
    check_failure(
        &mut scene(),
        |i, _, pipeline| {
            if i == 0 {
                pipeline.set_diagnostics(false, false);
            }
        },
        audit,
        &format!("missing free motion at {}: id=22", DT / 4.),
    );
}

fn corrupt_final_velocity(i: usize, world: &mut r::State, _: &mut r::PhysicsPipeline) {
    if i == 3 {
        let handle = world
            .bodies
            .iter()
            .find(|(_, body)| body.id == 11)
            .unwrap()
            .0;
        world.bodies[handle].vels.linvel.x = f64::NAN;
    }
}

#[test]
fn invalid_final_motion_is_atomic() {
    check_failure(
        &mut scene(),
        corrupt_final_velocity,
        audit,
        "invalid rigid body 11",
    );
}

#[test]
fn invalid_prescribed_only_final_motion_is_atomic() {
    check_failure(
        &mut scene()[..1],
        corrupt_final_velocity,
        audit,
        "invalid rigid body 11",
    );
}

#[test]
fn missing_boundary_stale_binding_and_unobserved_sleep_are_errors() {
    let bodies = &scene()[1..2];
    let mut world = r::State::default();
    let handle = world
        .bodies
        .insert(r::RigidBodyBuilder::dynamic().binding(22, 0));
    world.bodies[handle].sleep();
    let pipeline = r::PhysicsPipeline::new();
    let mut log = StepAudit::default();
    let mut report = Report::Audit(&mut log);
    let capture = |report: &mut Report<'_>, world: &r::State, handle| {
        report
            .free_motion(0.25, world, &pipeline, &[handle], bodies)
            .unwrap_err()
    };
    assert_eq!(
        capture(&mut report, &world, handle),
        "missing audit boundary at 0.25"
    );
    report.begin(0., DT, bodies);
    assert_eq!(
        capture(&mut report, &world, handle),
        "missing audit boundary at 0.25"
    );
    report.begin(0.25, DT, bodies);
    assert!(
        capture(&mut report, &world, r::RigidBodyHandle::invalid())
            .starts_with("stale audit handle at 0.25")
    );
    assert_eq!(
        capture(&mut report, &world, handle),
        "missing sleep time at 0.25: id=22"
    );
    world.bodies[handle].slot = 4;
    assert_eq!(
        capture(&mut report, &world, handle),
        "wrong audit slot at 0.25: id=22 slot=4"
    );
    assert!(log.sleep.is_empty());
}

#[test]
fn repeated_and_non_finite_free_motion_are_errors() {
    let bodies = &scene()[1..2];
    let mut world = r::State::default();
    world.integration_parameters.num_solver_iterations = 1;
    let (handle, _) = world.insert(
        r::RigidBodyBuilder::dynamic().binding(22, 0),
        r::ColliderBuilder::ball(0.5),
    );
    let mut pipeline = r::PhysicsPipeline::new();
    pipeline.set_diagnostics(false, true);
    pipeline.step(&mut world, &());
    let mut log = StepAudit::default();
    let mut report = Report::Audit(&mut log);
    let capture =
        |report: &mut Report<'_>| report.free_motion(0., &world, &pipeline, &[handle], bodies);
    report.begin(0., DT, bodies);
    capture(&mut report).unwrap();
    assert_eq!(
        capture(&mut report).unwrap_err(),
        "duplicate free motion at 0: id=22"
    );
    report.begin(0., DT, bodies);
    report.sample().unwrap().incoming[0].angular.x = f64::NAN;
    assert_eq!(
        capture(&mut report).unwrap_err(),
        "non-finite gyroscopic increment at 0: id=22"
    );
}

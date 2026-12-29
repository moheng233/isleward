use super::*;
use crate::{
    Collider as Leaf,
    geometry::contact::BoundGeometry,
    solver::kernel::{ColliderShape, RigidBodyType},
};
use glam::DVec3;
use std::sync::Arc;

fn insert(w: &mut State, slot: usize, mut body: RigidBodyBuilder, half: Vector) -> RigidBodyHandle {
    body.ccd_enabled = body.body_type == RigidBodyType::Dynamic;
    let (h, co) = w.insert(
        body.binding(1 + slot as u64, slot),
        ColliderBuilder::cuboid(half.x, half.y, half.z).density(1.),
    );
    let half = DVec3::from_array(half.to_array());
    w.colliders.index_mut_internal(co).geometry =
        Some(BoundGeometry::One([Leaf::cuboid(-half, half)].into()));
    h
}

fn first_arrival(w: &mut State, order: [RigidBodyHandle; 2], h: f64) -> Option<f64> {
    w.integration_parameters.dt = h;
    w.integration_parameters.num_solver_iterations = 1;
    w.gravity = Vector::ZERO;
    let mut pipeline = PhysicsPipeline::new();
    let mut clock = Clock::default();
    clock.begin(w, &order, 0., h);
    assert!(pipeline.initial_due(w, &(), &mut clock).is_none());
    let mut pass = SolvedPass::new(Phase::Kick, clock.window(h));
    pipeline
        .step_pass(w, &(), &mut clock, &SolveSelection::kick(), &mut pass)
        .unwrap();
    let first = clock.due.hits.first().map(|hit| hit.at);
    while !clock.due.hits.is_empty() {
        pipeline.refresh_history(w, &pass);
        pipeline.wake_due(w, &clock.due);
        let selection = SolveSelection::impact(&clock.due, &w.bodies);
        pass.begin(Phase::Impact, clock.window(0.));
        pipeline
            .step_pass(w, &(), &mut clock, &selection, &mut pass)
            .unwrap();
        assert!(!pass.rows.is_empty());
    }
    assert_eq!(clock.time, h);
    first
}

#[test]
fn both_bullets_and_an_incoming_prescribed_wall_stop_at_the_plate_faces() {
    for prescribed in [false, true] {
        let mut w = State::default();
        let a = RigidBodyBuilder::dynamic().linvel(Vector::X * if prescribed { 0. } else { 40. });
        let b = if prescribed {
            RigidBodyBuilder::new(RigidBodyType::KinematicVelocityBased)
        } else {
            RigidBodyBuilder::dynamic()
        }
        .translation(Vector::X)
        .linvel(Vector::X * if prescribed { -80. } else { -40. });
        let half = Vector::new(0.0625, 0.5, 0.5);
        let a = insert(&mut w, 0, a, half);
        let b = insert(&mut w, 1, b, half);
        let first = first_arrival(&mut w, [a, b], 1. / 60.).unwrap();
        let gap =
            w.bodies[b].position().translation.x - w.bodies[a].position().translation.x - 0.125;
        assert!((first - 0.0109375).abs() < 1e-12, "{prescribed}: {first}");
        assert!(gap.abs() < 1e-10, "{prescribed}: {gap}");
    }
}

#[test]
fn an_eight_metre_rotating_rod_hits_before_the_midpoint() {
    let mut w = State::default();
    let mut rod = RigidBodyBuilder::dynamic().rotation(Vector::Z * (-15_f64).to_radians());
    rod.angvel = Vector::Z * (10. * std::f64::consts::PI);
    let a = insert(&mut w, 0, rod, Vector::new(4., 0.01, 0.01));
    let wall = RigidBodyBuilder::fixed().translation(Vector::X * (3.96 + 0.0625));
    let b = insert(&mut w, 1, wall, Vector::new(0.0625, 2., 0.2));
    let first = first_arrival(&mut w, [a, b], 1. / 60.).unwrap();
    let angle = (-15_f64).to_radians() + first * 10. * std::f64::consts::PI;
    assert!(first > 0. && first < 1. / 120.);
    assert!((4. * angle.cos() - 0.01 * angle.sin() - 3.96).abs() < 1e-12);
}

#[test]
fn a_sliding_box_completes_the_interval_across_two_deck_thicknesses() {
    let mut w = State::default();
    w.integration_parameters.normalized_allowed_linear_error = 0.0005;
    w.integration_parameters.normalized_prediction_distance = 0.015;
    let raw: Arc<[Leaf]> = [
        Leaf::cuboid(DVec3::new(-1., -1., -0.25), DVec3::new(1., 0., 0.)),
        Leaf::cuboid(DVec3::new(-1., 0., -0.5), DVec3::new(1., 1., 0.)),
    ]
    .into();
    let geometry = BoundGeometry::new(&raw);
    let BoundGeometry::Tree(tree) = &geometry else {
        unreachable!()
    };
    let (deck, co) = w.insert(
        RigidBodyBuilder::fixed().binding(1, 0),
        ColliderBuilder::new(ColliderShape::Tree(tree.clone())).density(0.),
    );
    w.colliders.index_mut_internal(co).geometry = Some(geometry);
    let start = Vector::new(0., -0.03125, 0.00390625);
    let body = RigidBodyBuilder::dynamic()
        .translation(start)
        .linvel(Vector::Y * 16.);
    let cargo = insert(&mut w, 1, body, Vector::new(0.03125, 0.0078125, 0.00390625));
    let dt = 1. / 240.;
    assert!(first_arrival(&mut w, [deck, cargo], dt).is_none());
    assert!((w.bodies[cargo].linvel().y - 16.).abs() < 1e-12);
    assert!((w.bodies[cargo].position().translation.y - start.y - 16. * dt).abs() < 1e-12);
}

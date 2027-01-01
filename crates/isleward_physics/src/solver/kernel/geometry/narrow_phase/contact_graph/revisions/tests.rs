use super::super::super::ColliderGraphIndices;
use super::super::ContactGraph;
use super::*;
use crate::solver::kernel::{ColliderBuilder, Pose, RigidBodyBuilder, State, Vector};

impl ContactEdges {
    pub(in crate::solver::kernel::geometry::narrow_phase) fn geometry_epochs(
        &self,
        edge: u32,
    ) -> (u32, u32) {
        let link = &self.links.graph.edges[edge as usize];
        let changed = [link.source(), link.target()]
            .map(|id| self.revisions.nodes[id.index()].geometry_changed);
        (
            changed[0].max(changed[1]),
            self.revisions.verified[edge as usize] & !MOTION_REQUIRED,
        )
    }
}

fn setup() -> (
    State,
    ContactGraph,
    [RigidBodyHandle; 4],
    [ColliderGraphIndex; 4],
) {
    let mut w = State::default();
    let mut g = ContactGraph::new();
    let mut ids = [ColliderGraphIndices::invalid(); 4];
    let bodies = [0, 1, 2, 3].map(|slot| {
        let (rb, co) = w.insert(
            RigidBodyBuilder::dynamic()
                .binding(slot as u64 + 1, slot)
                .translation(Vector::X * slot as f64),
            ColliderBuilder::cuboid(0.5, 0.5, 0.5),
        );
        let half = DVec3::splat(0.5);
        let collider = w.colliders.index_mut_internal(co);
        collider.geometry = Some(BoundGeometry::One(
            [crate::Collider::cuboid(-half, half)].into(),
        ));
        collider.changes = ColliderChanges::empty();
        (rb, co)
    });
    for (i, pair) in bodies.windows(2).enumerate() {
        let (left, right) = ids.split_at_mut(i + 1);
        g.insert(&mut left[i], &mut right[0], pair[0].1, pair[1].1);
    }
    (
        w,
        g,
        bodies.map(|p| p.0),
        ids.map(|id| id.contact_graph_index),
    )
}

fn check<const N: usize>(g: &mut ContactGraph, w: &State, ids: [u32; N]) -> [bool; N] {
    let (_, _, stamps, batch) = g.edges.begin_batch(&ids, &w.colliders, &w.bodies);
    ids.map(|id| {
        let test = batch.check(id as usize, &mut stamps[id as usize]);
        let result = test.previous.is_some();
        test.record(false);
        result
    })
}

#[test]
fn shared_translation_requires_exact_relative_offsets_and_no_rotation() {
    let (mut w, mut g, bodies, _) = setup();
    let all = [0, 1, 2];
    assert_eq!(check(&mut g, &w, all), [false; 3]);
    for (i, h) in bodies.into_iter().enumerate() {
        w.bodies[h].set_position(Pose::from_translation(Vector::X * (i as f64 + 0.5)), true);
    }
    assert_eq!(check(&mut g, &w, all), [true; 3]);
    w.bodies[bodies[1]].set_position(Pose::from_translation(Vector::X * 1.5f64.next_up()), true);
    assert_eq!(check(&mut g, &w, all), [false, false, true]);
    let mut pose = *w.bodies[bodies[2]].position();
    pose.rotation = crate::solver::simulation::rotation(DQuat::from_rotation_y(1e-15));
    w.bodies[bodies[2]].set_position(pose, true);
    assert_eq!(check(&mut g, &w, all), [true, false, false]);
    w.bodies[bodies[1]].set_linvel(Vector::Y * 100., true);
    assert_eq!(check(&mut g, &w, all), [true; 3]);
}

#[test]
fn reparenting_at_the_same_pose_invalidates_even_after_flags_are_consumed() {
    let (mut w, mut g, bodies, nodes) = setup();
    let h = g.edges.links.graph[nodes[1]];
    let replacement = w.bodies.insert(
        RigidBodyBuilder::dynamic()
            .binding(5, 4)
            .translation(Vector::X),
    );
    let all = [0, 1, 2];
    check(&mut g, &w, all);
    for parent in [Some(replacement), None, Some(bodies[1])] {
        w.colliders.set_parent(h, parent, &mut w.bodies);
        w.colliders.index_mut_internal(h).changes = ColliderChanges::empty();
        assert_eq!(check(&mut g, &w, all), [false, false, true]);
    }
    assert_eq!(check(&mut g, &w, all), [true; 3]);
}

#[test]
fn missed_edits_and_motion_invalidate_only_incident_certificates() {
    let (mut w, mut g, bodies, nodes) = setup();
    check(&mut g, &w, [0, 1, 2]);
    let h = g.edges.links.graph[nodes[1]];
    let old = w.colliders[h].geometry.clone();
    w.colliders.index_mut_internal(h).geometry =
        w.colliders[g.edges.links.graph[nodes[3]]].geometry.clone();
    assert_eq!(check(&mut g, &w, [0]), [false]);
    assert_eq!(g.edges.revisions.nodes[nodes[2].index()].sampled, 1);
    w.colliders.index_mut_internal(h).geometry = old;
    assert_eq!(check(&mut g, &w, [0]), [false]);
    assert_eq!(check(&mut g, &w, [0, 1, 2]), [true, false, true]);
    for shift in [1., 2.] {
        for i in 0..4 {
            w.bodies[bodies[i]]
                .set_position(Pose::from_translation(Vector::X * (i as f64 + shift)), true);
        }
        assert_eq!(check(&mut g, &w, [0, 2]), [true; 2]);
    }
    assert_eq!(check(&mut g, &w, [1]), [false]);
    assert_eq!(check(&mut g, &w, [0, 1, 2]), [true; 3]);
}

#[test]
fn swap_retirement_and_epoch_wrap_do_not_alias_verified_edges() {
    let (w, mut g, _, nodes) = setup();
    check(&mut g, &w, [2]);
    let h = g.edges.links.graph[nodes[0]];
    let edge = g.edges.links.incident(nodes[0]).unwrap();
    let removed = g.remove(edge, None);
    g.retire(removed);
    g.release_node(nodes[0]);
    let mut fresh = ColliderGraphIndices::invalid();
    let mut other = ColliderGraphIndices {
        contact_graph_index: nodes[3],
        ..ColliderGraphIndices::invalid()
    };
    g.insert(&mut fresh, &mut other, h, g.edges.links.graph[nodes[3]]);
    assert_eq!(fresh.contact_graph_index, nodes[0]);
    assert_eq!(check(&mut g, &w, [0, 1, 2]), [true, false, false]);
    g.edges.revisions.batch = MOTION_REQUIRED - 1;
    assert_eq!(check(&mut g, &w, [0]), [false]);
    assert_eq!(check(&mut g, &w, [0, 1, 2]), [true, false, false]);
    let (_, _, stamps, batch) = g.edges.begin_batch(&[0], &w.colliders, &w.bodies);
    assert_eq!(batch.check(0, &mut stamps[0]).previous, Some(false));
    assert_eq!(check(&mut g, &w, [0, 1, 2]), [false, true, true]);
}

#[test]
fn shared_floor_revisions_are_local_and_velocity_changes_still_reach_the_solver() {
    use crate::solver::kernel::{PhysicsPipeline, geometry::CONTACT_BATCH};

    const N: usize = 3 * CONTACT_BATCH + 1;
    let run = || {
        let mut w = State::default();
        w.integration_parameters.dt = 1. / 240.;
        w.integration_parameters.num_solver_iterations = 1;
        w.integration_parameters.contact_recycling = false;
        w.integration_parameters.contact_clustering = false;
        let half = DVec3::new(3. * N as f64, 1., 0.5);
        let (_, floor) = w.insert(
            RigidBodyBuilder::fixed().binding(1, 0),
            ColliderBuilder::cuboid(half.x, half.y, half.z),
        );
        let shape = |half: DVec3| BoundGeometry::One([crate::Collider::cuboid(-half, half)].into());
        w.colliders.index_mut_internal(floor).geometry = Some(shape(half));
        let center = |i: usize| Vector::new(3. * i as f64, 0., 1.);
        let cubes = (0..N)
            .map(|i| {
                let (body, co) = w.insert(
                    RigidBodyBuilder::dynamic()
                        .binding(i as u64 + 2, i + 1)
                        .translation(center(i)),
                    ColliderBuilder::cuboid(0.5, 0.5, 0.5).density(1.),
                );
                w.colliders.index_mut_internal(co).geometry = Some(shape(DVec3::splat(0.5)));
                (body, co)
            })
            .collect::<Vec<_>>();
        let mut pipeline = PhysicsPipeline::new();
        let mut impulses = Vec::new();
        for step in 1..=3 {
            for (i, &(body, _)) in cubes.iter().enumerate() {
                let rb = &mut w.bodies[body];
                rb.set_position(Pose::from_translation(center(i)), true);
                rb.set_angvel(Vector::ZERO, true);
                rb.set_linvel(-Vector::Z * step as f64, true);
            }
            if step == 3 {
                let id = cubes[CONTACT_BATCH].1;
                w.colliders.index_mut_internal(id).geometry = Some(shape(DVec3::splat(0.5)));
            }
            pipeline.step(&mut w, &());
            let edges = &w.narrow_phase.contact_graph.edges;
            let revisions = &edges.revisions;
            assert_eq!(edges.pairs.len(), N);
            assert_eq!(revisions.nodes.len(), N + 1);
            assert!(revisions.nodes.iter().all(|n| n.sampled == revisions.batch));
            for (i, &(_, co)) in cubes.iter().enumerate() {
                let edge = w.narrow_phase.contact_edge(floor, co).unwrap() as usize;
                let now = revisions.batch;
                assert_eq!(revisions.verified[edge] & !MOTION_REQUIRED, now);
                let link = &edges.links.graph.edges[edge];
                let [a, b] = [link.source(), link.target()].map(|j| &revisions.nodes[j.index()]);
                assert_eq!(
                    Node::unchanged_since(a, b, now - 1),
                    step > 1 && !(step == 3 && i == CONTACT_BATCH)
                );
                let impulse = edges.pairs[edge].total_impulse_magnitude();
                assert!(
                    (impulse - step as f64).abs() < 0.05,
                    "step {step}: {impulse}"
                );
                impulses.push(impulse.to_bits());
            }
        }
        impulses
    };
    let workers = |count| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(count)
            .build()
            .unwrap()
            .install(run)
    };
    assert_eq!(workers(1), workers(4));
}

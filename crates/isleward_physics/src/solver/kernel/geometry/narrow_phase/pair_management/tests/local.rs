use super::*;
use crate::{
    Collider,
    broad_phase::LocalTree,
    geometry::{
        Geometry,
        boundary::{Generation, GridKey, Revision, SourceKey},
        contact::BoundGeometry,
    },
    solver::kernel::{MassProperties, geometry::BroadPhaseBvh},
};
use glam::DVec3;
use std::sync::Arc;

fn tree(
    version: u64,
    parts: impl IntoIterator<Item = (u64, Collider)>,
    previous: Option<(&LocalTree, &[u64])>,
) -> Arc<LocalTree> {
    Arc::new(Geometry::default().sourced_tree(
        GridKey(97),
        Revision::new(version),
        Generation(41),
        parts.into_iter().map(|(id, shape)| (id, 0, shape)),
        previous,
    ))
}

fn plate(left: f64, right: f64) -> Collider {
    Collider::cuboid(DVec3::new(left, -1., -0.5), DVec3::new(right, 1., 0.5))
}

fn floor(w: &mut State, geometry: Arc<LocalTree>) -> ColliderHandle {
    let mut shape = ColliderBuilder::new(ColliderShape::Tree(geometry.clone())).density(0.);
    shape.active_events = ActiveEvents::all();
    let (_, h) = w.insert(RigidBodyBuilder::fixed().binding(1, 0), shape);
    w.colliders.index_mut_internal(h).geometry = Some(BoundGeometry::Tree(geometry));
    h
}

fn payload(w: &mut State, slot: usize, x: f64, half: f64, sensor: bool) -> Body {
    let mut shape = ColliderBuilder::cuboid(half, half, half).density(0.);
    shape.is_sensor = sensor;
    let z = if sensor { 0.75 } else { 0.5 + half };
    let (rb, co) = w.insert(
        RigidBodyBuilder::dynamic()
            .binding(slot as u64 + 1, slot)
            .translation(Vector::new(x, 0., z)),
        shape,
    );
    w.bodies[rb].set_additional_mass_properties(
        MassProperties::new(Vector::ZERO, 1., Vector::splat(2. * half * half / 3.)),
        true,
    );
    let corner = DVec3::splat(half);
    w.colliders.index_mut_internal(co).geometry = Some(BoundGeometry::One(
        [Collider::cuboid(-corner, corner)].into(),
    ));
    (rb, co)
}

fn settle(w: &mut State, pipeline: &mut PhysicsPipeline, cargo: &[Body]) {
    let events = Events::default();
    pipeline.step_with_events(w, &(), &events);
    for &(rb, _) in cargo {
        w.bodies[rb].sleep();
    }
    pipeline.step(w, &());
    assert_eq!(w.islands.num_active_bodies(), 1);
    assert!(cargo.iter().all(|&(rb, _)| w.bodies[rb].is_sleeping()));
    check_indices(w);
    VISITS.take();
    BroadPhaseBvh::take_local_visits();
}

fn remote_plate(remote: usize) -> Collider {
    plate(-3. * (remote + 1) as f64, -1.5)
}

fn remote_cargo(w: &mut State, remote: usize) -> Vec<Body> {
    (1..=remote)
        .map(|i| payload(w, i + 2, -3. * i as f64, 0.5, false))
        .collect()
}

#[test]
fn two_roots_sensor_transitions() {
    use crate::solver::kernel::geometry::ActiveCollisionTypes;
    let builder = |model: &Arc<LocalTree>, sensor: bool| {
        let mut co = ColliderBuilder::new(ColliderShape::Tree(model.clone())).density(0.);
        co.active_events = ActiveEvents::all();
        co.active_collision_types = ActiveCollisionTypes::FIXED_FIXED;
        co.is_sensor = sensor;
        co
    };
    let parts = |x: f64, tail: f64| [(1, plate(x, x + 1.)), (2, plate(tail, tail + 1.))];
    let mut failures = Vec::new();
    for workers in [1, 3] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        for reverse in [false, true] {
            for (case, offsets) in [
                ("overlap", [20., 22.]),
                ("disjoint", [-20., 22.]),
                ("kept", [20., 20.]),
                ("reuse", [20., 22.]),
            ] {
                let ok = pool.install(|| {
                    let (mut w, mut pipeline) = setup();
                    let mut models = [10., 12.].map(|x| tree(1, parts(0., x), None));
                    let order = if reverse { [1, 0] } else { [0, 1] };
                    let mut ids = order.map(|i| {
                        let co = builder(&models[i], i == 0);
                        let (_, h) = w.insert(RigidBodyBuilder::fixed().binding(i as u64 + 1, i), co);
                        w.colliders.index_mut_internal(h).geometry = Some(BoundGeometry::Tree(models[i].clone()));
                        h
                    });
                    let mut log = Vec::new();
                    let mut expected = Vec::new();
                    let mut edges = Vec::new();
                    for version in 1..=3 {
                        let old_ids = ids;
                        if version > 1 {
                            for (h, i) in ids.iter_mut().zip(order) {
                                let x = if version == 2 { offsets[i] } else { 0. };
                                let next = tree(version, parts(x, [10., 12.][i]), Some((&models[i], &[1])));
                                if case == "reuse" && i == 0 {
                                    let parent = w.colliders[*h].parent().unwrap();
                                    let retired = *h;
                                    w.remove_collider(retired);
                                    *h = w.colliders.insert_with_parent(builder(&next, true), parent, &mut w.bodies);
                                    assert_eq!(h.into_raw_parts().0, retired.into_raw_parts().0);
                                    assert_ne!(*h, retired);
                                    w.colliders.index_mut_internal(*h).geometry = Some(BoundGeometry::Tree(next.clone()));
                                } else {
                                    pipeline.replace_local(&mut w, *h, BoundGeometry::Tree(next.clone())).unwrap();
                                }
                                models[i] = next;
                            }
                        }
                        expected.push(match version {
                            1 => vec![(true, ids[0], ids[1])],
                            _ if case == "kept" => vec![],
                            2 => vec![(false, old_ids[0], old_ids[1])],
                            _ => vec![(true, ids[0], ids[1])],
                        });
                        expected.push(vec![]);
                        for _ in 0..2 {
                            let events = Events::default();
                            pipeline.step_with_events(&mut w, &(), &events);
                            log.push(events.contacts.into_inner().unwrap());
                            assert!(events.forces.into_inner().unwrap().is_empty());
                            assert_eq!(w.islands.num_active_bodies(), 0);
                            edges.push(w.narrow_phase.intersection_edge(ids[1], ids[0]).is_some());
                        }
                        if old_ids != ids {
                            assert!(w.narrow_phase.intersection_edge(old_ids[0], old_ids[1]).is_none());
                        }
                    }
                    eprintln!("two-roots workers={workers} reverse={reverse} case={case} edges={edges:?} log={log:?}");
                    let remains = case != "disjoint";
                    log == expected && edges == [true, true, remains, remains, true, true]
                });
                if !ok {
                    failures.push((workers, reverse, case));
                }
            }
        }
    }
    assert!(failures.is_empty(), "failed: {failures:?}");
}

#[test]
fn replace_local_retracts_and_adds_support_without_waking_reindexed_neighbors() {
    with_workers(|workers| {
        for remote in [0, 64, 1031] {
            let (mut w, mut pipeline) = setup();
            let before = tree(
                1,
                [
                    (1, plate(-1., 1.)),
                    (2, remote_plate(remote)),
                    (3, plate(6., 7.)),
                ],
                None,
            );
            let after = tree(
                2,
                [
                    (2, remote_plate(remote)),
                    (3, plate(6., 7.)),
                    (4, plate(2., 4.)),
                ],
                Some((&before, &[1, 4])),
            );
            let delta = after.snapshot().unwrap().change.unwrap();
            assert_eq!((delta.old.len(), delta.new.len()), (1, 1));
            let source = SourceKey::Part { part: 2, piece: 0 };
            assert_ne!(before.raw_for(source), after.raw_for(source));
            let deck = floor(&mut w, before);
            let a = payload(&mut w, 1, 0., 0.5, false);
            let b = payload(&mut w, 2, 3., 0.5, false);
            let mut cargo = remote_cargo(&mut w, remote);
            cargo.extend([a, b]);
            payload(&mut w, remote + 3, 12., 0.5, false);
            settle(&mut w, &mut pipeline, &cargo);
            let events = Events::default();
            pipeline
                .replace_local(&mut w, deck, BoundGeometry::Tree(after.clone()))
                .unwrap();
            pipeline.step_with_events(&mut w, &(), &events);
            let visits = VISITS.take();
            let broad = BroadPhaseBvh::take_local_visits();
            eprintln!("replace-local workers={workers} remote={remote} {broad:?} {visits:?}");
            assert_eq!((broad.queries, broad.slots, broad.adjacency), (2, 4, 0));
            assert_eq!((visits.wake_checked, visits.full), (2, 0));
            assert!(visits.membership <= 2 && visits.force <= 2);
            assert!(!w.bodies[a.0].is_sleeping() && !w.bodies[b.0].is_sleeping());
            assert!((w.bodies[a.0].linvel().z + 8. / 240.).abs() < 1e-12);
            let mut changes = events.contacts.into_inner().unwrap();
            changes.sort_by_key(|(start, _, _)| *start);
            assert_eq!(changes, [(false, deck, a.1), (true, deck, b.1)]);
            assert_eq!(events.forces.into_inner().unwrap(), [(deck, b.1, true)]);
            let n = &w.narrow_phase;
            for &(rb, h) in &cargo[..remote] {
                assert!(w.bodies[rb].is_sleeping());
                let pair = n.contact_pair_at(n.contact_edge(h, deck).unwrap()).unwrap();
                let views = [deck, h].map(|co| w.colliders[co].geometry.as_ref().unwrap().view());
                assert!(pair.has_any_active_contact());
                let row = pair.current_row(views, 0, 0).unwrap();
                assert_eq!(row.site.source[0], Some(source));
                assert_eq!(Some(row.site.raw[0]), after.raw_for(source));
            }
            check_indices(&w);
        }
    });
}

#[test]
fn local_extension_reaches_a_fast_body_after_an_unobstructed_sweep() {
    use crate::solver::kernel::pipeline::toi::{Clock, Phase, SolveSelection, SolvedPass};

    let (mut w, mut pipeline) = setup();
    w.gravity = Vector::ZERO;
    let before = tree(1, [(1, plate(-4., -3.)), (2, plate(-2., -1.))], None);
    let after = tree(
        2,
        [
            (1, plate(-4., -3.)),
            (2, plate(-2., -1.)),
            (3, plate(2., 4.)),
        ],
        Some((&before, &[3])),
    );
    let deck = floor(&mut w, before);
    let (body, _) = payload(&mut w, 1, 3., 0.125, false);
    let dt = w.integration_parameters.dt;
    let speed = 2. / dt;
    let distance = speed.min(w.integration_parameters.max_linear_velocity()) * dt;
    w.bodies[body].set_position(Pose::from_translation(Vector::new(3., 0., 3.)), true);
    w.bodies[body].set_linvel(-speed * Vector::Z, true);
    let order = [w.colliders[deck].parent().unwrap(), body];
    let mut clock = Clock::default();
    let mut sweep = |pipeline: &mut PhysicsPipeline, w: &mut State| {
        clock.begin(w, &order, 0., dt);
        assert!(pipeline.initial_due(w, &(), &mut clock).is_none());
        let mut pass = SolvedPass::new(Phase::Kick, clock.window(dt));
        pipeline
            .step_pass(w, &(), &mut clock, &SolveSelection::kick(), &mut pass)
            .unwrap();
        clock.due.hits.first().map(|hit| hit.at)
    };
    assert_eq!(sweep(&mut pipeline, &mut w), None);
    assert!((w.bodies[body].translation().z - (3. - distance)).abs() < 1e-12);

    pipeline
        .replace_local(&mut w, deck, BoundGeometry::Tree(after))
        .unwrap();
    let hit = sweep(&mut pipeline, &mut w).unwrap();
    assert!((hit - (3. - distance - 0.625) * dt / distance).abs() < 1e-12);
    let gap = w.bodies[body].translation().z - 0.625;
    assert!(gap.abs() < 1e-10, "{gap}");
}

#[test]
fn replace_local_updates_a_sleeping_sensor_once_per_crossing() {
    with_workers(|workers| {
        let (mut w, mut pipeline) = setup();
        let parts = |left: f64| {
            [
                (1, plate(left, left + 2.)),
                (2, plate(-5., -4.)),
                (3, plate(6., 7.)),
            ]
        };
        let mut old = tree(1, parts(-1.), None);
        let deck = floor(&mut w, old.clone());
        let sensor = payload(&mut w, 1, 0., 0.5, true);
        payload(&mut w, 2, 12., 0.5, false);
        settle(&mut w, &mut pipeline, &[sensor]);
        let edge = w.narrow_phase.intersection_edge(deck, sensor.1).unwrap();
        for version in 2..=5 {
            let enters = version % 2 == 1;
            let next = tree(
                version,
                parts(if enters { -1. } else { 2. }),
                Some((&old, &[1])),
            );
            let events = Events::default();
            pipeline
                .replace_local(&mut w, deck, BoundGeometry::Tree(next.clone()))
                .unwrap();
            pipeline.step_with_events(&mut w, &(), &events);
            let visits = BroadPhaseBvh::take_local_visits();
            eprintln!("replace-sensor workers={workers} v={version} {visits:?}");
            assert_eq!((visits.queries, visits.slots), (2, 3));
            assert!(w.bodies[sensor.0].is_sleeping());
            assert_eq!(w.narrow_phase.intersection_edge(sensor.1, deck), Some(edge));
            pipeline.step_with_events(&mut w, &(), &events);
            assert_eq!(
                events.contacts.into_inner().unwrap(),
                [(enters, deck, sensor.1)]
            );
            assert!(events.forces.into_inner().unwrap().is_empty());
            assert_eq!(BroadPhaseBvh::take_local_visits().queries, 0);
            old = next;
        }
    });
}

#[test]
fn sleeping_edges_revalidate_after_a_shared_floor_changes_and_changes_back() {
    with_workers(|_| {
        let (mut w, mut pipeline) = setup();
        let base = || (1, plate(-30., 0.));
        let old = tree(1, [base()], None);
        let extra = tree(2, [base(), (2, plate(2., 4.))], Some((&old, &[2])));
        let restored = tree(3, [base()], Some((&extra, &[2])));
        let floor = floor(&mut w, old);
        let near = payload(&mut w, 1, 3., 0.5, false);
        payload(&mut w, 2, 12., 0.5, false);
        let mut cargo = remote_cargo(&mut w, 8);
        cargo.push(near);
        settle(&mut w, &mut pipeline, &cargo);

        let epochs = |w: &State, co| {
            let edge = w.narrow_phase.contact_edge(floor, co).unwrap();
            w.narrow_phase.contact_graph.edges.geometry_epochs(edge)
        };
        let (rb, co) = cargo[0];
        let (mut geometry, verified) = epochs(&w, co);
        assert!(verified > 0 && verified >= geometry);
        for next in [extra, restored] {
            pipeline
                .replace_local(&mut w, floor, BoundGeometry::Tree(next))
                .unwrap();
            pipeline.step(&mut w, &());
            let (changed, prior) = epochs(&w, co);
            assert!(changed > geometry);
            assert_eq!(prior, verified);
            assert!(cargo[..8].iter().all(|&(h, _)| w.bodies[h].is_sleeping()));
            geometry = changed;
        }
        w.islands.wake_up(&mut w.bodies, rb, true);
        pipeline.step(&mut w, &());
        let (changed, current) = epochs(&w, co);
        assert_eq!(changed, geometry);
        assert!(current > geometry);
        let edge = w.narrow_phase.contact_edge(floor, co).unwrap();
        let pair = w.narrow_phase.contact_pair_at(edge).unwrap();
        assert!(pair.total_impulse_magnitude() > 0.);
        for &(h, other) in &cargo[1..8] {
            assert!(w.bodies[h].is_sleeping());
            assert_eq!(epochs(&w, other), (geometry, verified));
        }
        check_indices(&w);
    });
}

#[test]
fn replace_local_extends_one_cell_beyond_a_shared_static_root() {
    with_workers(|workers| {
        for remote in [0, 64, 1031] {
            let (mut w, mut pipeline) = setup();
            let base = || plate(-3. * (remote + 1) as f64, 0.);
            let old = tree(1, [(1, base())], None);
            let cell = Collider::cuboid(
                DVec3::new(0., -0.0625, 0.375),
                DVec3::new(0.125, 0.0625, 0.5),
            );
            let next = tree(2, [(1, base()), (2, cell)], Some((&old, &[2])));
            let delta = next.snapshot().unwrap().change.unwrap();
            assert_eq!((delta.old.len(), delta.new.len()), (0, 1));
            let deck = floor(&mut w, old);
            let target = payload(&mut w, 1, 0.11328125, 1. / 128., false);
            payload(&mut w, 2, 12., 0.5, false);
            let mut cargo = remote_cargo(&mut w, remote);
            cargo.push(target);
            settle(&mut w, &mut pipeline, &cargo);
            assert!(w.narrow_phase.contact_edge(deck, target.1).is_none());
            let events = Events::default();
            pipeline
                .replace_local(&mut w, deck, BoundGeometry::Tree(next))
                .unwrap();
            pipeline.step_with_events(&mut w, &(), &events);
            let broad = BroadPhaseBvh::take_local_visits();
            let visits = VISITS.take();
            eprintln!("replace-root workers={workers} remote={remote} {broad:?} {visits:?}");
            assert_eq!((broad.queries, broad.slots), (1, 2));
            assert_eq!(visits.full, 0);
            assert!(!w.bodies[target.0].is_sleeping());
            assert!(
                cargo[..remote]
                    .iter()
                    .all(|&(rb, _)| w.bodies[rb].is_sleeping())
            );
            assert_eq!(
                events.contacts.into_inner().unwrap(),
                [(true, deck, target.1)]
            );
            assert_eq!(
                events.forces.into_inner().unwrap(),
                [(deck, target.1, true)]
            );
            check_indices(&w);
        }
    });
}

#[test]
fn replace_local_steady_root_work() {
    with_workers(|workers| {
        for remote in [0, 64, 1031] {
            for arm in ["static", "idle", "wake", "same", "cross", "fat", "upper"] {
                let (mut w, mut pipeline) = setup();
                let mut parts = vec![(
                    1,
                    plate(
                        -3. * (remote + 1) as f64,
                        if arm == "fat" { -0.125 } else { 0. },
                    ),
                )];
                if arm == "same" {
                    parts.push((3, plate(0.25, 0.375)));
                }
                let mut model = tree(1, parts.clone(), None);
                let deck = floor(&mut w, model.clone());
                let target = payload(&mut w, 1, 0.11328125, 1. / 128., false);
                if arm != "static" {
                    payload(&mut w, 2, 12., 0.5, false);
                }
                let mut cargo = remote_cargo(&mut w, remote);
                if arm == "upper" {
                    w.insert(
                        RigidBodyBuilder::fixed()
                            .binding(remote as u64 + 4, remote + 3)
                            .translation(Vector::new(-2., 0., 5.)),
                        ColliderBuilder::cuboid(1., 1., 0.5),
                    );
                }
                cargo.push(target);
                BroadPhaseBvh::take_local_visits();
                pipeline.step(&mut w, &());
                let initial = BroadPhaseBvh::take_local_visits();
                for &(rb, _) in &cargo {
                    w.bodies[rb].sleep();
                }
                pipeline.step(&mut w, &());
                let sleep = BroadPhaseBvh::take_local_visits();
                pipeline.step(&mut w, &());
                let clear = BroadPhaseBvh::take_local_visits();
                if arm == "idle" {
                    eprintln!(
                        "root-history workers={workers} remote={remote} initial={initial:?} sleep={sleep:?} clear={clear:?}"
                    );
                }
                if arm == "fat" {
                    parts.push((4, plate(-0.125, 0.)));
                    model = tree(2, parts.clone(), Some((&model, &[4])));
                    pipeline
                        .replace_local(&mut w, deck, BoundGeometry::Tree(model.clone()))
                        .unwrap();
                    pipeline.step(&mut w, &());
                    pipeline.step(&mut w, &());
                    BroadPhaseBvh::take_local_visits();
                }
                assert!(cargo.iter().all(|&(rb, _)| w.bodies[rb].is_sleeping()));
                let edit = matches!(arm, "same" | "cross" | "fat" | "upper");
                if edit {
                    let cell = Collider::cuboid(
                        DVec3::new(0., -0.0625, 0.375),
                        DVec3::new(0.125, 0.0625, 0.5),
                    );
                    parts.push((2, cell));
                    let next = tree(
                        if arm == "fat" { 3 } else { 2 },
                        parts,
                        Some((&model, &[2])),
                    );
                    pipeline
                        .replace_local(&mut w, deck, BoundGeometry::Tree(next))
                        .unwrap();
                } else if arm == "wake" {
                    w.islands.wake_up(&mut w.bodies, target.0, true);
                }
                let events = Events::default();
                pipeline.step_with_events(&mut w, &(), &events);
                let work = BroadPhaseBvh::take_local_visits();
                eprintln!("root-steady workers={workers} remote={remote} arm={arm} {work:?}");
                assert_eq!(work.queries, usize::from(edit));
                assert_eq!(work.inserted, 0);
                assert_eq!(work.previous_inputs, 0);
                assert_eq!(work.root_updates, usize::from(edit && arm != "same"));
                if remote >= 64 {
                    assert_eq!((work.full_refits, work.deferred_refits), (0, 0));
                }
                assert_eq!(work.adjacency, 0);
                assert_eq!(w.bodies[target.0].is_sleeping(), !edit && arm != "wake");
                assert!(
                    cargo[..remote]
                        .iter()
                        .all(|&(rb, _)| w.bodies[rb].is_sleeping())
                );
                let contacts = events.contacts.into_inner().unwrap();
                if edit {
                    assert_eq!(contacts, [(true, deck, target.1)]);
                } else {
                    assert!(contacts.is_empty());
                }
                assert_eq!(events.forces.into_inner().unwrap().len(), usize::from(edit));
                check_indices(&w);
            }
        }
    });
}

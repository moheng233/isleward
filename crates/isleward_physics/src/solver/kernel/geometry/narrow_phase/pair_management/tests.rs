use super::super::solver_graph::VISITS;
use crate::solver::kernel::{
    ColliderBuilder, PhysicsPipeline, Pose, RigidBodyBuilder, SharedShape, State, Vector,
    dynamics::{RigidBodyHandle, RigidBodySet, solver::solver_contact_graph::GraphPos},
    geometry::{
        ColliderChanges, ColliderHandle, ColliderSet, ColliderShape, CollisionEvent, ContactPair,
        PairEventStatus,
    },
    pipeline::{ActiveEvents, EventHandler},
};
use std::sync::Mutex;

mod local;

type Body = (RigidBodyHandle, ColliderHandle);

#[derive(Default)]
struct Events {
    contacts: Mutex<Vec<(bool, ColliderHandle, ColliderHandle)>>,
    forces: Mutex<Vec<(ColliderHandle, ColliderHandle, bool)>>,
}

impl EventHandler for Events {
    fn handle_collision_event(
        &self,
        _: &RigidBodySet,
        _: &ColliderSet,
        event: CollisionEvent,
        _: Option<&ContactPair>,
    ) {
        self.contacts.lock().unwrap().push(match event {
            CollisionEvent::Started(a, b, _) => (true, a, b),
            CollisionEvent::Stopped(a, b, _) => (false, a, b),
        });
    }

    fn handle_contact_force_event(
        &self,
        dt: f64,
        _: &RigidBodySet,
        _: &ColliderSet,
        pair: &ContactPair,
        force: f64,
    ) {
        let mut impulse = 0.;
        for m in pair.solver_manifolds() {
            for c in &m.data.solver_contacts {
                impulse += m.points[c.contact_indices()[0] as usize].data.impulse;
            }
        }
        assert!(impulse > 0. && (impulse - force * dt).abs() < 1e-12);
        let first = !pair
            .event_status
            .contains(PairEventStatus::INITIAL_FORCE_THRESHOLD_EVENT_EMITTED);
        self.forces
            .lock()
            .unwrap()
            .push((pair.collider1, pair.collider2, first));
    }
}

fn setup() -> (State, PhysicsPipeline) {
    let mut state = State {
        gravity: -8. * Vector::Z,
        ..State::default()
    };
    let p = &mut state.integration_parameters;
    p.dt = 1. / 240.;
    p.num_solver_iterations = 1;
    p.contact_recycling = false;
    p.contact_clustering = false;
    let mut pipeline = PhysicsPipeline::new();
    pipeline.set_diagnostics(false, true);
    (state, pipeline)
}

fn box_at(w: &mut State, index: usize, fixed: bool, events: ActiveEvents) -> Body {
    let mut shape = ColliderBuilder::cuboid(0.5, 0.5, 0.5).density(1.);
    shape.active_events = events;
    let body = if fixed {
        RigidBodyBuilder::fixed()
    } else {
        RigidBodyBuilder::dynamic()
    };
    let slot = 2 * index + usize::from(!fixed);
    w.insert(
        body.binding(slot as u64 + 1, slot).translation(Vector::new(
            3. * index as f64,
            0.,
            if fixed { 0. } else { 1. },
        )),
        shape,
    )
}

#[test]
fn awake_snapshot_follows_member_changes_even_at_constant_count() {
    let (mut w, mut pipeline) = setup();
    let (old, _) = box_at(&mut w, 0, false, ActiveEvents::empty());
    pipeline.step(&mut w, &());
    w.narrow_phase.update_awake_body_mask(&w.islands);
    assert_eq!(w.narrow_phase.awake_body_mask, [true]);
    let epoch = w.narrow_phase.awake_body_epoch;
    w.remove_body(old);
    let (fixed, _) = box_at(&mut w, 0, true, ActiveEvents::empty());
    let (new, _) = box_at(&mut w, 1, false, ActiveEvents::empty());
    assert_eq!(old.into_raw_parts().0, fixed.into_raw_parts().0);
    pipeline.step(&mut w, &());
    assert_ne!(epoch, w.narrow_phase.awake_body_epoch);
    assert_eq!(w.narrow_phase.awake_body_mask, [false, true]);
    w.remove_body(new);
    w.narrow_phase.update_awake_body_mask(&w.islands);
    assert!(w.narrow_phase.awake_body_mask.is_empty());
}

fn check_slots(w: &State) {
    let n = &w.narrow_phase;
    let mut slots = 0;
    for (bucket, references) in n.contact_graph.solver.buckets() {
        for (local, r) in references.iter().enumerate() {
            let pair = &n.contact_graph.edges.pairs()[r.edge as usize];
            let m = &pair.solver_manifolds()[r.manifold as usize];
            assert_eq!(m.data.graph_pos, GraphPos::new(bucket.into(), local as u32));
            assert_eq!(m.data.solver_color, bucket);
            assert!(!m.data.solver_contacts.is_empty());
            let expected = [m.data.rigid_body1, m.data.rigid_body2].map(|h| {
                let rb = &w.bodies[h.unwrap()];
                if rb.is_fixed() {
                    u32::MAX
                } else {
                    rb.ids.active_set_id
                }
            });
            assert_eq!(m.data.solver_body_ids, expected);
            slots += 1;
        }
    }
    assert_eq!(
        slots,
        n.contact_pairs()
            .flat_map(|p| p.solver_manifolds())
            .filter(|m| m.data.graph_pos.is_some())
            .count()
    );
    for (i, &edge) in n.contact_graph.forces.subscriptions().iter().enumerate() {
        assert_eq!(n.contact_graph.forces.position(edge as usize) as usize, i);
    }
}

#[test]
fn retired_node_releases_color_before_same_slot_rebind() {
    let (mut w, mut pipeline) = setup();
    let (_, floor) = box_at(&mut w, 0, true, ActiveEvents::empty());
    let (cargo, old) = box_at(&mut w, 0, false, ActiveEvents::all());
    let events = Events::default();
    pipeline.step_with_events(&mut w, &(), &events);
    let slot = cargo.into_raw_parts().0 as usize;
    let mask = w.narrow_phase.contact_graph.colors[slot];
    assert_eq!(mask.count_ones(), 1);
    w.remove_body(cargo);
    let (next, new) = box_at(&mut w, 0, false, ActiveEvents::all());
    assert_eq!(next.into_raw_parts().0, cargo.into_raw_parts().0);
    assert_eq!(new.into_raw_parts().0, old.into_raw_parts().0);
    assert_ne!(new, old);
    pipeline.step_with_events(&mut w, &(), &events);
    check_slots(&w);
    assert_eq!(
        events.contacts.into_inner().unwrap(),
        [(true, floor, old), (false, floor, old), (true, floor, new)]
    );
    assert_eq!(
        events.forces.into_inner().unwrap(),
        [(floor, old, true), (floor, new, true)]
    );
    assert!(
        pipeline
            .seeds()
            .all(|(_, _, _, j, t)| j == 0. && t == Vector::ZERO)
    );
    assert_eq!(w.narrow_phase.contact_graph.colors[slot], mask);
}

#[test]
fn subscription_survives_swap_of_last_edge_during_broadphase_deletion() {
    let (mut w, mut pipeline) = setup();
    let mut cargo = Vec::new();
    for i in 0..2 {
        box_at(&mut w, i, true, ActiveEvents::empty());
        cargo.push(box_at(&mut w, i, false, ActiveEvents::empty()));
    }
    let events = Events::default();
    pipeline.step_with_events(&mut w, &(), &events);
    let initial: Vec<_> = w
        .narrow_phase
        .contact_pairs()
        .map(|p| (p.collider1, p.collider2))
        .collect();
    assert_eq!(initial.len(), 2);
    let (floor, moved) = initial[1];
    w.colliders[moved].flags.active_events = ActiveEvents::CONTACT_FORCE_EVENTS;
    let removed = cargo.iter().find(|c| c.1 == initial[0].1).unwrap().0;
    w.bodies[removed].set_position(Pose::from_translation(12. * Vector::Z), true);
    pipeline.step_with_events(&mut w, &(), &events);
    check_slots(&w);
    assert_eq!(w.narrow_phase.contact_pairs().count(), 1);
    assert_eq!(
        w.narrow_phase.contact_pairs().next().unwrap().collider2,
        moved
    );
    assert_eq!(events.forces.into_inner().unwrap(), [(floor, moved, true)]);
}

#[test]
fn local_support_removal_leaves_sleeping_remote_graph_alone() {
    for workers in [1, 3] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| {
                let mut failures = 0;
                for remote in [0, 64, 1031] {
                    let (mut w, mut pipeline) = setup();
                    let mut boxes = Vec::new();
                    for i in 0..remote + 2 {
                        let floor = box_at(&mut w, i, true, ActiveEvents::all());
                        let cargo = box_at(&mut w, i, false, ActiveEvents::empty());
                        boxes.push((floor, cargo));
                    }
                    pipeline.step(&mut w, &());
                    for &(_, (body, _)) in &boxes[1..] {
                        w.bodies[body].sleep();
                    }
                    pipeline.step(&mut w, &());
                    assert_eq!(w.islands.num_active_bodies(), 1);
                    check_slots(&w);
                    VISITS.take();
                    let ((_, floor), (cargo, _)) = boxes[1];
                    w.remove_collider(floor);
                    let events = Events::default();
                    pipeline.step_with_events(&mut w, &(), &events);
                    let visits = VISITS.take();
                    eprintln!("withdraw workers={workers} remote={remote} {visits:?}");
                    assert_eq!(w.islands.num_active_bodies(), 2);
                    assert!(w.bodies[cargo].linvel().z < -0.03);
                    assert!(
                        boxes[2..]
                            .iter()
                            .all(|&(_, (body, _))| w.bodies[body].is_sleeping())
                    );
                    assert_eq!(events.forces.into_inner().unwrap().len(), 1);
                    assert_eq!(events.contacts.into_inner().unwrap().len(), 1);
                    check_slots(&w);
                    failures +=
                        usize::from(visits.full != 0 || visits.force > 2 || visits.membership > 2);
                }
                assert_eq!(failures, 0);
            });
    }
}

fn check_indices(w: &State) {
    let n = &w.narrow_phase;
    let mut masks = vec![0u128; n.contact_graph.colors.len()];
    for (i, pair) in n.contact_pairs().enumerate() {
        let (a, b) = (pair.collider1, pair.collider2);
        let edge = i as u32;
        assert_eq!(n.contact_edge(a, b), Some(edge));
        assert_eq!(n.contact_edge(b, a), Some(edge));
        assert!(std::ptr::eq(n.contact_pair_at(edge).unwrap(), pair));
        let pos = n.contact_graph.forces.position(i);
        if pos != u32::MAX {
            assert_eq!(n.contact_graph.forces.subscriptions()[pos as usize], edge);
        }
        if pair.solver_color() < 128 {
            for h in [a, b] {
                let body = w.colliders[h].parent().unwrap();
                if !w.bodies[body].is_fixed() {
                    let mask = &mut masks[body.into_raw_parts().0 as usize];
                    let bit = 1u128 << pair.solver_color();
                    assert_eq!(*mask & bit, 0);
                    *mask |= bit;
                }
            }
        }
    }
    assert_eq!(n.contact_graph.colors, masks);
    check_slots(w);
}

fn with_workers(run: impl Fn(usize) + Sync) {
    for workers in [1, 3] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| run(workers));
    }
}

#[test]
fn shared_floor_batch_rebind_keeps_only_surviving_seeds_and_first_events() {
    const N: usize = 257;
    with_workers(|workers| {
        for reverse in [false, true] {
            let (mut w, mut pipeline) = setup();
            let floor = |w: &mut State| {
                w.insert(
                    RigidBodyBuilder::fixed().binding(1, 0),
                    ColliderBuilder::cuboid(3. * N as f64, 1., 0.5),
                )
                .1
            };
            let first = (!reverse).then(|| floor(&mut w));
            let mut cargo: Vec<_> = (0..N)
                .map(|i| box_at(&mut w, i, false, ActiveEvents::all()))
                .collect();
            let floor = first.unwrap_or_else(|| floor(&mut w));
            let other = |a, b| {
                if a == floor {
                    b
                } else {
                    assert_eq!(b, floor);
                    a
                }
            };
            pipeline.step(&mut w, &());
            check_indices(&w);
            for phase in 0..4 {
                let mut expected = vec![];
                let mut changed = std::collections::HashSet::new();
                let mut dead = vec![];
                let edited = (phase % 3..N).step_by(3);
                for i in edited.clone() {
                    let (body, co) = cargo[i];
                    w.remove_body(body);
                    dead.push(co);
                    expected.push((false, co.0));
                }
                for i in edited.rev() {
                    let next = box_at(&mut w, i, false, ActiveEvents::all());
                    assert_eq!(next.1.into_raw_parts().0, cargo[i].1.into_raw_parts().0);
                    assert_ne!(next.1, cargo[i].1);
                    cargo[i] = next;
                    changed.insert(next.1);
                    expected.push((true, next.1.0));
                }
                VISITS.take();
                let events = Events::default();
                pipeline.step_with_events(&mut w, &(), &events);
                let visits = VISITS.take();
                assert_eq!(visits.full, 0);
                assert_eq!(visits.removed, dead.len());
                assert_eq!(w.narrow_phase.contact_pairs().count(), N);
                assert!(
                    dead.iter()
                        .all(|&co| w.narrow_phase.contact_edge(co, floor).is_none())
                );
                check_indices(&w);
                let mut actual: Vec<_> = events
                    .contacts
                    .into_inner()
                    .unwrap()
                    .into_iter()
                    .map(|(started, a, b)| (started, other(a, b).0))
                    .collect();
                actual.sort_unstable();
                expected.sort_unstable();
                assert_eq!(actual, expected);
                let mut forces = std::collections::HashSet::new();
                for (a, b, first) in events.forces.into_inner().unwrap() {
                    let co = other(a, b);
                    assert_eq!(first, changed.contains(&co));
                    assert!(forces.insert(co));
                }
                assert_eq!(forces.len(), N);
                let mut seeded = std::collections::HashSet::new();
                for (edge, _, _, normal, tangent) in pipeline.seeds() {
                    let pair = w.narrow_phase.contact_pair_at(edge as u32).unwrap();
                    let co = other(pair.collider1, pair.collider2);
                    if normal != 0. || tangent != Vector::ZERO {
                        assert!(!changed.contains(&co));
                        seeded.insert(co);
                    }
                }
                assert_eq!(seeded.len(), N - changed.len());
                if phase == 0 {
                    eprintln!(
                        "star workers={workers} reverse={reverse} warm={} {visits:?}",
                        seeded.len()
                    );
                }
            }
        }
    });
}

fn supports(count: usize, reverse: bool) -> ColliderShape {
    let mut x = vec![-1., 1.];
    match count {
        0 => {}
        1 => x.push(0.),
        2 => x.extend([-0.27, 0.27]),
        _ => unreachable!(),
    }
    if reverse {
        x.reverse();
    }
    SharedShape::compound(
        x.into_iter()
            .map(|x: f64| {
                (
                    Pose::from_translation(Vector::X * x),
                    SharedShape::cuboid(0.19, 0.5, 0.5),
                )
            })
            .collect(),
    )
    .into()
}

#[test]
fn compound_reorder_shrink_drop_and_recontact_fix_every_bucket_before_solve() {
    const N: usize = 257;
    with_workers(|workers| {
        let (mut w, mut pipeline) = setup();
        let mut pairs = Vec::new();
        for i in 0..N {
            let (_, floor) = box_at(&mut w, i, true, ActiveEvents::all());
            let (body, co) = box_at(&mut w, i, false, ActiveEvents::empty());
            w.colliders[floor].shape = supports(2, false);
            pairs.push((floor, body, co));
        }
        pipeline.step(&mut w, &());
        check_indices(&w);
        assert_eq!(pipeline.seeds().count(), 8 * N);
        let mut previous = vec![2usize; N];
        for (pass, next) in [2, 1, 0, 2].into_iter().enumerate() {
            let mut slots = 0;
            let mut drops = 0;
            let mut changed = std::collections::HashSet::new();
            let mut expected = vec![];
            let mut forces = vec![];
            for (i, &(floor, _, co)) in pairs.iter().enumerate() {
                if i % 3 != 2 {
                    let c = &mut w.colliders[floor];
                    c.shape = supports(next, pass % 2 == 0);
                    c.changes.insert(ColliderChanges::SHAPE);
                    changed.insert(floor);
                    drops += previous[i].saturating_sub(next);
                    if (previous[i] == 0) != (next == 0) {
                        expected.push((next != 0, floor.0, co.0));
                    }
                }
                let count = if changed.contains(&floor) { next } else { 2 };
                if count > 0 {
                    forces.push((floor.0, co.0, previous[i] == 0));
                }
                previous[i] = count;
                slots += count;
            }
            VISITS.take();
            let events = Events::default();
            let before = [0, 2].map(|i| {
                let rb = &w.bodies[pairs[i].1];
                (*rb.position(), rb.linvel(), rb.angvel())
            });
            pipeline.step_with_events(&mut w, &(), &events);
            let visits = VISITS.take();
            eprintln!("compound workers={workers} pass={pass} slots={slots} {visits:?}");
            if slots != w.narrow_phase.contact_graph.solver.len() {
                for (i, motion) in [0, 2].into_iter().zip(before) {
                    let (floor, _, co) = pairs[i];
                    let edge = w.narrow_phase.contact_edge(floor, co).unwrap();
                    let pair = w.narrow_phase.contact_pair_at(edge).unwrap();
                    for m in pair.solver_manifolds() {
                        let gaps: Vec<_> = m
                            .points
                            .iter()
                            .map(|p| {
                                let arm = motion.0.rotation * p.local_p2;
                                let vn = (motion.1 + motion.2.cross(arm)).dot(m.data.normal);
                                (p.dist, vn, p.dist + vn * w.integration_parameters.dt)
                            })
                            .collect();
                        eprintln!(
                            "i={i} input={motion:?} raw={} (gap,vn,end)={gaps:?} selected={} bound={}",
                            m.subshape1,
                            m.data.solver_contacts.len(),
                            m.data.graph_pos.is_some()
                        );
                    }
                }
            }
            assert_eq!(visits.full, 0);
            assert_eq!(visits.retired, drops);
            assert_eq!(visits.removed, 0);
            assert_eq!(w.narrow_phase.contact_pairs().count(), N);
            check_indices(&w);
            assert_eq!(
                w.narrow_phase
                    .contact_graph
                    .solver
                    .buckets()
                    .map(|(_, r)| r.len())
                    .sum::<usize>(),
                slots
            );
            let mut actual: Vec<_> = events
                .contacts
                .into_inner()
                .unwrap()
                .into_iter()
                .map(|(start, a, b)| (start, a.0, b.0))
                .collect();
            actual.sort_unstable();
            expected.sort_unstable();
            assert_eq!(actual, expected);
            let mut emitted: Vec<_> = events
                .forces
                .into_inner()
                .unwrap()
                .into_iter()
                .map(|(a, b, first)| (a.0, b.0, first))
                .collect();
            emitted.sort_unstable();
            forces.sort_unstable();
            assert_eq!(emitted, forces);
            for (edge, _, _, normal, tangent) in pipeline.seeds() {
                let pair = w.narrow_phase.contact_pair_at(edge as u32).unwrap();
                if changed.contains(&pair.collider1) {
                    assert_eq!((normal, tangent), (0., Vector::ZERO));
                }
            }
        }
    });
}

#[test]
fn explicit_edit_wakes_the_loaded_component_and_splits_it_on_separation() {
    with_workers(|workers| {
        for remote in [0, 64, 1031] {
            let (mut w, mut pipeline) = setup();
            let (_, floor) = w.insert(
                RigidBodyBuilder::fixed().binding(1, 0),
                ColliderBuilder::cuboid(3. * (remote + 2) as f64, 1., 0.5),
            );
            let (base, lower) = box_at(&mut w, 0, false, ActiveEvents::all());
            let (top, upper) = w.insert(
                RigidBodyBuilder::dynamic()
                    .binding(3, 2)
                    .translation(2. * Vector::Z),
                ColliderBuilder::cuboid(0.5, 0.5, 0.5),
            );
            box_at(&mut w, 1, false, ActiveEvents::empty());
            let others: Vec<_> = (2..remote + 2)
                .map(|i| box_at(&mut w, i, false, ActiveEvents::all()).0)
                .collect();
            pipeline.step(&mut w, &());
            assert_eq!(w.bodies[base].ids.island_id, w.bodies[top].ids.island_id);
            for body in [base, top].into_iter().chain(others.iter().copied()) {
                w.bodies[body].sleep();
            }
            pipeline.step(&mut w, &());
            assert_eq!(w.islands.num_active_bodies(), 1);
            check_indices(&w);
            VISITS.take();
            let prewake = |w: &mut State, edits: &[(ColliderHandle, ColliderHandle)]| {
                w.narrow_phase.prewake_edit_pairs(
                    &mut w.islands,
                    &mut w.bodies,
                    &w.colliders,
                    edits,
                );
            };
            prewake(&mut w, &[]);
            assert_eq!(w.islands.num_active_bodies(), 1);
            prewake(&mut w, &[(lower, floor)]);
            assert_eq!(w.islands.num_active_bodies(), 3);
            assert!(!w.bodies[base].is_sleeping() && !w.bodies[top].is_sleeping());
            let events = Events::default();
            pipeline.step_with_events(&mut w, &(), &events);
            let visits = VISITS.take();
            eprintln!("prewake workers={workers} remote={remote} {visits:?}");
            assert_eq!(
                (visits.wake_checked, visits.full, visits.rank_edges),
                (1, 0, 3)
            );
            assert!(visits.membership <= 3 && visits.force <= 3);
            assert!(events.contacts.into_inner().unwrap().is_empty());
            let forces = events.forces.into_inner().unwrap();
            assert_eq!(
                forces
                    .iter()
                    .filter(|&&(a, b, _)| (a, b) == (floor, lower))
                    .count(),
                1
            );
            assert!(
                forces
                    .iter()
                    .all(|&(a, b, _)| [(floor, lower), (lower, upper)].contains(&(a, b)))
            );
            assert!(forces.len() <= 2);
            check_indices(&w);
            for (a, b) in [(floor, lower), (lower, upper)] {
                let n = &w.narrow_phase;
                let pair = n.contact_pair_at(n.contact_edge(a, b).unwrap()).unwrap();
                assert!(
                    pair.solver_manifolds()
                        .iter()
                        .any(|m| m.data.graph_pos.is_some())
                );
            }
            w.bodies[top].set_position(Pose::from_translation(4. * Vector::Z), true);
            let events = Events::default();
            pipeline.step_with_events(&mut w, &(), &events);
            let visits = VISITS.take();
            assert_eq!((visits.removed, visits.full), (1, 0));
            assert_ne!(w.bodies[base].ids.island_id, w.bodies[top].ids.island_id);
            assert!(w.narrow_phase.contact_edge(upper, lower).is_none());
            assert_eq!(
                events.contacts.into_inner().unwrap(),
                [(false, lower, upper)]
            );
            assert_eq!(events.forces.into_inner().unwrap(), [(floor, lower, false)]);
            assert!(others.iter().all(|&h| w.bodies[h].is_sleeping()));
            check_indices(&w);
        }
    });
}

#[test]
fn changing_both_sensor_flags_transfers_one_edge_and_clears_its_history() {
    use crate::solver::kernel::geometry::ColliderType;
    with_workers(|_| {
        let (mut w, mut pipeline) = setup();
        let (_, floor) = box_at(&mut w, 0, true, ActiveEvents::all());
        let (body, co) = box_at(&mut w, 0, false, ActiveEvents::all());
        box_at(&mut w, 1, true, ActiveEvents::empty());
        box_at(&mut w, 1, false, ActiveEvents::empty());
        pipeline.step(&mut w, &());
        for sensor in [true, false, true, false] {
            w.bodies[body].set_position(Pose::from_translation(0.999 * Vector::Z), true);
            for h in [co, floor] {
                let c = &mut w.colliders[h];
                c.coll_type = if sensor {
                    ColliderType::Sensor
                } else {
                    ColliderType::Solid
                };
                c.changes.insert(ColliderChanges::TYPE);
            }
            let events = Events::default();
            pipeline.step_with_events(&mut w, &(), &events);
            check_indices(&w);
            let n = &w.narrow_phase;
            assert_eq!(n.intersection_edge(co, floor).is_some(), sensor);
            assert_eq!(
                n.intersection_edge(co, floor),
                n.intersection_edge(floor, co)
            );
            assert_eq!(n.contact_edge(floor, co).is_some(), !sensor);
            assert_eq!(n.intersection_graph.graph.edges.len(), usize::from(sensor));
            assert_eq!(n.contact_pairs().count(), 1 + usize::from(!sensor));
            assert_eq!(
                events.contacts.into_inner().unwrap(),
                [(false, floor, co), (true, floor, co)]
            );
            let forces = events.forces.into_inner().unwrap();
            if sensor {
                assert!(forces.is_empty());
            } else {
                assert_eq!(forces, [(floor, co, true)]);
                let restored = n.contact_edge(floor, co).unwrap() as usize;
                assert!(
                    pipeline
                        .seeds()
                        .filter(|&(edge, ..)| edge == restored)
                        .all(|(_, _, _, j, t)| j == 0. && t == Vector::ZERO)
                );
            }
        }
    });
}

#[test]
fn reparenting_a_loaded_collider_changes_its_solver_rank_even_in_the_same_bucket() {
    with_workers(|workers| {
        let (mut w, mut pipeline) = setup();
        let (_, floor) = box_at(&mut w, 0, true, ActiveEvents::all());
        let (old, cargo) = box_at(&mut w, 0, false, ActiveEvents::empty());
        let new = w.bodies.insert(
            RigidBodyBuilder::dynamic()
                .binding(3, 2)
                .translation(Vector::Z),
        );
        pipeline.step(&mut w, &());
        check_indices(&w);
        assert_eq!(w.islands.num_active_bodies(), 2);
        let edge = w.narrow_phase.contact_edge(cargo, floor).unwrap();
        let original = w.narrow_phase.contact_pair_at(edge).unwrap();
        let color = original.solver_color();
        assert!(original.total_impulse_magnitude() > 0.);
        assert_ne!(
            w.bodies[old].ids.active_set_id,
            w.bodies[new].ids.active_set_id
        );
        w.bodies[new].set_position(Pose::from_translation(Vector::Z), true);
        w.bodies[new].set_linvel(Vector::ZERO, true);
        w.colliders.set_parent(cargo, Some(new), &mut w.bodies);
        VISITS.take();
        let events = Events::default();
        pipeline.step_with_events(&mut w, &(), &events);
        let visits = VISITS.take();
        assert_eq!(w.narrow_phase.contact_edge(floor, cargo), Some(edge));
        let pair = w.narrow_phase.contact_pair_at(edge).unwrap();
        assert_eq!(pair.solver_color(), color);
        let m = &pair.solver_manifolds()[0];
        let actual = m.data.solver_body_ids[1];
        let rank = w.bodies[new].ids.active_set_id;
        let seeds: Vec<_> = pipeline.seeds().collect();
        eprintln!(
            "reparent workers={workers} rank={rank} actual={actual} seeds={seeds:?} new_v={:?} impulse={} {visits:?}",
            w.bodies[new].linvel(),
            pair.total_impulse_magnitude()
        );
        assert_eq!(m.data.rigid_body2, Some(new));
        assert_eq!(actual, rank);
        check_indices(&w);
        assert_eq!(seeds.len(), 4);
        assert!(
            seeds
                .iter()
                .all(|&(_, _, _, j, t)| j == 0. && t == Vector::ZERO)
        );
        assert!(w.bodies[new].linvel().z.abs() < 1e-8);
        assert!(events.contacts.into_inner().unwrap().is_empty());
        assert_eq!(events.forces.into_inner().unwrap().len(), 1);
        assert_eq!(visits.full, 0);
    });
}

#[test]
fn reparenting_redirects_the_impulse_and_preserves_an_unrelated_loaded_pair() {
    with_workers(|_| {
        let (mut w, mut pipeline) = setup();
        let (_, floor) = box_at(&mut w, 0, true, ActiveEvents::all());
        let (old, co) = box_at(&mut w, 0, false, ActiveEvents::empty());
        let (_, pad) = box_at(&mut w, 1, true, ActiveEvents::all());
        let (_, untouched) = box_at(&mut w, 1, false, ActiveEvents::empty());
        let new = w.bodies.insert(
            RigidBodyBuilder::dynamic()
                .binding(5, 4)
                .translation(Vector::Z),
        );
        pipeline.step(&mut w, &());
        let stable = w.narrow_phase.contact_edge(pad, untouched).unwrap();
        let slot = w
            .narrow_phase
            .contact_pair_at(stable)
            .unwrap()
            .solver_manifolds()[0]
            .data
            .graph_pos;
        assert!(slot.is_some());
        let old_velocity = w.bodies[old].linvel();
        w.colliders.set_parent(co, Some(new), &mut w.bodies);
        w.bodies[new].set_position(Pose::from_translation(Vector::Z), true);
        w.bodies[new].set_linvel(-Vector::Z, true);
        let events = Events::default();
        pipeline.step_with_events(&mut w, &(), &events);
        check_indices(&w);
        assert_eq!(w.bodies[old].mass(), 0.);
        assert_eq!(w.bodies[old].linvel(), old_velocity);
        assert_eq!(w.bodies[new].mass(), 1.);
        let rebound = w.narrow_phase.contact_edge(floor, co).unwrap();
        let pair = w.narrow_phase.contact_pair_at(rebound).unwrap();
        let j = pair.total_impulse_magnitude();
        assert!(j > 0.);
        assert!(
            (w.bodies[new].linvel().z + 1. + 8. * w.integration_parameters.dt - j).abs() < 1e-12
        );
        assert_eq!(w.narrow_phase.contact_edge(untouched, pad), Some(stable));
        assert_eq!(
            w.narrow_phase
                .contact_pair_at(stable)
                .unwrap()
                .solver_manifolds()[0]
                .data
                .graph_pos,
            slot
        );
        let mut warm = 0;
        for (edge, _, _, normal, tangent) in pipeline.seeds() {
            if edge == stable as usize {
                warm += usize::from(normal > 0.);
            } else {
                assert_eq!(edge, rebound as usize);
                assert_eq!((normal, tangent), (0., Vector::ZERO));
            }
        }
        assert!(warm > 0);
        assert!(events.contacts.into_inner().unwrap().is_empty());
        let emitted = events.forces.into_inner().unwrap();
        assert_eq!(emitted.len(), 2);
        assert!(
            emitted.contains(&(floor, co, false)) && emitted.contains(&(pad, untouched, false))
        );
    });
}

#[test]
fn impact_reports_only_solved_subscriptions_in_list_order_at_bounded_cost() {
    use crate::solver::kernel::{
        RigidBodyType,
        pipeline::toi::{Clock, Phase, SolvedPass},
    };
    let failed = Mutex::new(Vec::new());
    with_workers(|workers| {
        for remote in [0, 64, 1031] {
            let (mut w, mut pipeline) = setup();
            let mut order = Vec::new();
            let mut floors = Vec::new();
            for i in 0..4 + remote {
                let subscription = if i == 0 {
                    ActiveEvents::empty()
                } else {
                    ActiveEvents::CONTACT_FORCE_EVENTS
                };
                let (base, floor) = box_at(&mut w, i, true, subscription);
                let (cargo, co) = box_at(&mut w, i, false, ActiveEvents::empty());
                order.extend([base, cargo]);
                floors.push((floor, co));
            }
            w.colliders[floors[0].0].shape = supports(2, false);
            pipeline.step(&mut w, &());
            check_indices(&w);
            let status = PairEventStatus::INITIAL_FORCE_THRESHOLD_EVENT_EMITTED;
            let lookup = |n: &super::NarrowPhase, i: usize| {
                n.contact_edge(floors[i].0, floors[i].1).unwrap()
            };
            let old_slots = w.narrow_phase.contact_graph.forces.subscriptions().to_vec();
            let removed = lookup(&w.narrow_phase, 3);
            let pos = w
                .narrow_phase
                .contact_graph
                .forces
                .position(removed as usize) as usize;
            assert_eq!(old_slots[pos], removed);
            for i in 1..floors.len() {
                let e = lookup(&w.narrow_phase, i);
                assert!(
                    w.narrow_phase
                        .contact_pair_at(e)
                        .unwrap()
                        .event_status
                        .contains(status)
                );
            }
            w.colliders[floors[3].0].flags.active_events = ActiveEvents::empty();
            w.colliders[floors[0].0].flags.active_events = ActiveEvents::CONTACT_FORCE_EVENTS;
            for (i, &body) in order.iter().skip(1).step_by(2).enumerate() {
                let rb = &mut w.bodies[body];
                rb.set_position(
                    Pose::from_translation(3. * i as f64 * Vector::X + Vector::Z),
                    true,
                );
                rb.set_angvel(Vector::ZERO, true);
                rb.set_linvel(if i < 4 { -Vector::Z } else { Vector::ZERO }, true);
            }
            let mut ceiling = ColliderBuilder::cuboid(0.5, 0.5, 0.5);
            ceiling.active_events = ActiveEvents::CONTACT_FORCE_EVENTS;
            let slot = order.len();
            let (receding, top) = w.insert(
                RigidBodyBuilder::new(RigidBodyType::KinematicVelocityBased)
                    .binding(slot as u64 + 1, slot)
                    .translation(3. * Vector::X + 2. * Vector::Z)
                    .linvel(8. * Vector::Z),
                ceiling,
            );
            order.push(receding);
            let mut clock = Clock::default();
            clock.begin(&w, &order, 0., w.integration_parameters.dt);
            let initial = pipeline.initial_due(&mut w, &(), &mut clock).unwrap();
            assert_eq!(initial.roots().len(), 4);
            let mut pass = SolvedPass::new(Phase::Impact, clock.window(0.));
            let events = Events::default();
            let before = w.narrow_phase.contact_graph.dirty.capacity();
            VISITS.take();
            pipeline
                .step_pass_with_events(&mut w, &(), &mut clock, &initial, &mut pass, &events)
                .unwrap();
            let visits = VISITS.take();
            check_indices(&w);
            let n = &w.narrow_phase;
            let e = [0, 1, 2, 3].map(|i| lookup(n, i));
            let zero = n.contact_edge(floors[1].1, top).unwrap();
            assert_eq!(pass.affected.len(), 4);
            assert_eq!(pass.rows.len(), 24);
            assert!(pass.solved(e[0] as usize, 0) && pass.solved(e[0] as usize, 1));
            assert!(pass.solved(zero as usize, 0));
            assert_eq!(
                n.contact_pair_at(zero).unwrap().total_impulse_magnitude(),
                0.
            );
            assert!(
                !n.contact_pair_at(zero)
                    .unwrap()
                    .event_status
                    .contains(status)
            );
            assert!(pass.solved(e[3] as usize, 0));
            assert!(n.contact_pair_at(e[3]).unwrap().total_impulse_magnitude() > 0.);
            assert_eq!(n.contact_graph.forces.position(e[3] as usize), u32::MAX);
            assert_eq!(n.contact_graph.forces.subscriptions().len(), remote + 4);
            if pos + 1 < old_slots.len() {
                assert_eq!(
                    n.contact_graph.forces.subscriptions()[pos],
                    old_slots[old_slots.len() - 1]
                );
            }
            let mut expected = Vec::new();
            for &edge in n.contact_graph.forces.subscriptions() {
                if let Some(i) = e[..3].iter().position(|&id| id == edge) {
                    expected.push((floors[i].0, floors[i].1, i == 0));
                }
            }
            let actual = events.forces.into_inner().unwrap();
            assert_eq!(expected.len(), 3);
            assert_eq!(actual, expected);
            for i in 4..floors.len() {
                let id = lookup(n, i);
                assert!(!pass.solved(id as usize, 0));
                assert!(n.contact_pair_at(id).unwrap().event_status.contains(status));
            }
            let order: Vec<_> = actual
                .iter()
                .map(|&(a, b, _)| n.contact_edge(a, b).unwrap())
                .collect();
            eprintln!(
                "impact workers={workers} remote={remote} subscribed={} rows={} events={order:?} capacity={before}->{} {visits:?}",
                n.contact_graph.forces.subscriptions().len(),
                pass.rows.len(),
                n.contact_graph.dirty.capacity()
            );
            if visits.event_probes > 5
                || visits.event_rows > pass.rows.len()
                || visits.event_capacity_growth != 0
            {
                failed.lock().unwrap().push((workers, remote, visits));
            }
        }
    });
    let failures = failed.into_inner().unwrap();
    assert!(failures.is_empty(), "{failures:?}");
}

#[test]
fn reparented_resting_contact_matches_cold_impulse_and_velocity() {
    with_workers(|workers| {
        let solve = |reparent: bool| {
            let (mut w, mut pipeline) = setup();
            let (_, floor) = box_at(&mut w, 0, true, ActiveEvents::all());
            let (old, co) = box_at(&mut w, 0, false, ActiveEvents::empty());
            let body = if reparent {
                let new = w.bodies.insert(
                    RigidBodyBuilder::dynamic()
                        .binding(3, 2)
                        .translation(Vector::Z),
                );
                pipeline.step(&mut w, &());
                w.bodies[new].set_position(Pose::from_translation(Vector::Z), true);
                w.bodies[new].set_linvel(Vector::ZERO, true);
                w.colliders.set_parent(co, Some(new), &mut w.bodies);
                new
            } else {
                old
            };
            let events = Events::default();
            pipeline.step_with_events(&mut w, &(), &events);
            check_indices(&w);
            let edge = w.narrow_phase.contact_edge(co, floor).unwrap();
            let pair = w.narrow_phase.contact_pair_at(edge).unwrap();
            let m = &pair.solver_manifolds()[0];
            let rank = w.bodies[body].ids.active_set_id;
            assert_eq!(m.data.rigid_body2, Some(body));
            assert_eq!(m.data.solver_body_ids[1], rank);
            assert_eq!(m.data.solver_contacts.len(), 4);
            assert_eq!(pipeline.seeds().count(), 4);
            assert!(
                pipeline
                    .seeds()
                    .all(|(_, _, _, j, t)| j == 0. && t == Vector::ZERO)
            );
            let contacts = events.contacts.into_inner().unwrap();
            if reparent {
                assert_ne!(w.bodies[old].ids.active_set_id, rank);
                assert!(contacts.is_empty());
            } else {
                assert_eq!(contacts, [(true, floor, co)]);
            }
            assert_eq!(
                events.forces.into_inner().unwrap(),
                [(floor, co, !reparent)]
            );
            let j = pair.total_impulse_magnitude();
            let v = w.bodies[body].linvel();
            let omega = w.bodies[body].angvel();
            eprintln!(
                "rest workers={workers} reparent={reparent} rank={rank} impulse={j} v={v:?} omega={omega:?}"
            );
            assert!(j > 0. && (v.z - w.gravity.z * w.integration_parameters.dt - j).abs() < 1e-12);
            (j, v, omega)
        };
        let cold = solve(false);
        let moved = solve(true);
        assert!((cold.0 - moved.0).abs() < 1e-12);
        assert!((cold.1 - moved.1).length() < 1e-12);
        assert!((cold.2 - moved.2).length() < 1e-12);
    });
}

#[test]
fn externally_imposed_tangency_isolates_compound_slot_and_event_changes() {
    const N: usize = 257;
    with_workers(|workers| {
        let (mut w, mut pipeline) = setup();
        let mut pairs = Vec::new();
        for i in 0..N {
            let (_, floor) = box_at(&mut w, i, true, ActiveEvents::all());
            let (body, co) = box_at(&mut w, i, false, ActiveEvents::empty());
            w.colliders[floor].shape = supports(2, false);
            pairs.push((floor, body, co));
        }
        pipeline.step(&mut w, &());
        check_indices(&w);
        let mut previous = 2usize;
        for (pass, next) in [2, 1, 0, 2].into_iter().enumerate() {
            let mut contacts = Vec::new();
            let mut forces = Vec::new();
            let mut edited = std::collections::HashSet::new();
            for (i, &(floor, body, co)) in pairs.iter().enumerate() {
                let rb = &mut w.bodies[body];
                rb.set_position(
                    Pose::from_translation(3. * i as f64 * Vector::X + Vector::Z),
                    true,
                );
                rb.set_linvel(Vector::ZERO, true);
                rb.set_angvel(Vector::ZERO, true);
                if i % 3 == 2 {
                    forces.push((floor.0, co.0, false));
                    continue;
                }
                edited.insert(floor);
                let c = &mut w.colliders[floor];
                c.shape = supports(next, pass % 2 == 0);
                c.changes.insert(ColliderChanges::SHAPE);
                if (previous == 0) != (next == 0) {
                    contacts.push((next != 0, floor.0, co.0));
                }
                if next != 0 {
                    forces.push((floor.0, co.0, previous == 0));
                }
            }
            let events = Events::default();
            VISITS.take();
            pipeline.step_with_events(&mut w, &(), &events);
            let visits = VISITS.take();
            check_indices(&w);
            let n = &w.narrow_phase;
            let slots = 2 * (N - edited.len()) + next * edited.len();
            eprintln!(
                "imposed workers={workers} pass={pass} slots={} expected={slots} {visits:?}",
                n.contact_graph.solver.len()
            );
            assert_eq!(visits.full, 0);
            assert_eq!(visits.removed, 0);
            assert_eq!(visits.retired, previous.saturating_sub(next) * edited.len());
            assert_eq!(n.contact_pairs().count(), N);
            assert_eq!(n.contact_graph.solver.len(), slots);
            assert_eq!(pipeline.seeds().count(), 4 * slots);
            for &(floor, _, co) in &pairs {
                let edge = n.contact_edge(co, floor).unwrap();
                let pair = n.contact_pair_at(edge).unwrap();
                let selected = pair
                    .solver_manifolds()
                    .iter()
                    .filter(|m| m.data.graph_pos.is_some())
                    .count();
                assert_eq!(selected, if edited.contains(&floor) { next } else { 2 });
            }
            for (edge, _, _, normal, tangent) in pipeline.seeds() {
                if edited.contains(&n.contact_pair_at(edge as u32).unwrap().collider1) {
                    assert_eq!((normal, tangent), (0., Vector::ZERO));
                }
            }
            let mut got_contacts: Vec<_> = events
                .contacts
                .into_inner()
                .unwrap()
                .into_iter()
                .map(|(start, a, b)| (start, a.0, b.0))
                .collect();
            let mut got_forces: Vec<_> = events
                .forces
                .into_inner()
                .unwrap()
                .into_iter()
                .map(|(a, b, first)| (a.0, b.0, first))
                .collect();
            contacts.sort_unstable();
            forces.sort_unstable();
            got_contacts.sort_unstable();
            got_forces.sort_unstable();
            assert_eq!(got_contacts, contacts);
            assert_eq!(got_forces, forces);
            previous = next;
        }
    });
}

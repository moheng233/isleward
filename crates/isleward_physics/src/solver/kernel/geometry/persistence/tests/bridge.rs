use super::*;
use crate::{
    geometry::contact::BoundGeometry,
    solver::kernel::{
        ColliderBuilder, PhysicsPipeline, RigidBodyBuilder, RigidBodyType, State,
        dynamics::RigidBodySet,
        geometry::{ColliderSet, CollisionEvent, ContactPair, PairEventStatus},
        pipeline::{
            ActiveEvents, EventHandler, PhysicsHooks,
            toi::{Clock, Phase, SolveSelection, SolvedPass},
        },
    },
};
use std::sync::Mutex;

const H: f64 = DT / 4.;

struct Strip(bool);

impl PhysicsHooks for Strip {
    fn exclusion(&self, slots: [usize; 2]) -> Option<Exclusion> {
        let x = if self.0 { 0.04 } else { 0.4 };
        Some(Exclusion {
            parent: usize::from(slots[0] != 0),
            housing: Housing::Raw(Raw(0)),
            head_local: Aabb {
                min: DVec3::new(x - 0.005, -1., -1.),
                max: DVec3::new(x + 0.005, 1., 0.),
            },
        })
    }
}

#[derive(Default)]
struct Events {
    transitions: Mutex<Vec<bool>>,
    forces: Mutex<Vec<(bool, f64)>>,
}

impl EventHandler for Events {
    fn handle_collision_event(
        &self,
        _: &RigidBodySet,
        _: &ColliderSet,
        e: CollisionEvent,
        _: Option<&ContactPair>,
    ) {
        self.transitions
            .lock()
            .unwrap()
            .push(matches!(e, CollisionEvent::Started(..)));
    }

    fn handle_contact_force_event(
        &self,
        dt: f64,
        _: &RigidBodySet,
        _: &ColliderSet,
        pair: &ContactPair,
        force: f64,
    ) {
        let first = !pair
            .event_status
            .contains(PairEventStatus::INITIAL_FORCE_THRESHOLD_EVENT_EMITTED);
        assert_eq!(dt, H);
        assert!((force * dt - pair.total_impulse_magnitude()).abs() < 1e-12);
        self.forces.lock().unwrap().push((first, force));
    }
}

#[test]
fn two_kicks_reject_a_same_leaf_excluded_strip_without_rebilling_events() {
    for reversed in [false, true] {
        for blocked in [false, true] {
            for (force, collisions) in [(true, false), (true, true), (false, false), (false, true)]
            {
                let mut w = State::default();
                let p = &mut w.integration_parameters;
                p.dt = H;
                p.num_solver_iterations = 1;
                p.num_internal_pgs_iterations = 12;
                p.num_internal_stabilization_iterations = 12;
                p.contact_recycling = false;
                p.contact_clustering = false;
                let mut order = Vec::new();
                for i in if reversed { [1, 0] } else { [0, 1] } {
                    let (builder, half) = if i == 0 {
                        (
                            RigidBodyBuilder::new(RigidBodyType::KinematicVelocityBased)
                                .linvel((0.08 / H) * Vector::X),
                            DVec3::new(0.02, 0.3, 0.5),
                        )
                    } else {
                        (
                            RigidBodyBuilder::dynamic().translation(Vector::Z),
                            DVec3::splat(0.5),
                        )
                    };
                    let mut shape = ColliderBuilder::cuboid(half.x, half.y, half.z)
                        .density(1.)
                        .friction(0.);
                    shape.filter_contacts = i == 1;
                    shape
                        .active_events
                        .set(ActiveEvents::CONTACT_FORCE_EVENTS, force);
                    shape
                        .active_events
                        .set(ActiveEvents::COLLISION_EVENTS, collisions);
                    let (rb, co) = w.insert(builder.binding(1 + i as u64, i), shape);
                    w.colliders.index_mut_internal(co).geometry =
                        Some(BoundGeometry::One([Collider::cuboid(-half, half)].into()));
                    order.push(rb);
                }
                if reversed {
                    order.reverse();
                }
                let cargo = order[1];
                w.bodies[cargo].add_force(-9.81 * Vector::Z, true);
                let mut pipeline = PhysicsPipeline::new();
                pipeline.set_diagnostics(false, true);
                let mut clock = Clock::default();
                let events = Events::default();
                let mut total = 0.;
                for i in 0..2 {
                    let time = i as f64 * H;
                    clock.begin(&w, &order, time, time + H);
                    let mut pass = SolvedPass::new(Phase::Kick, clock.window(H));
                    pipeline
                        .step_pass_with_events(
                            &mut w,
                            &Strip(blocked),
                            &mut clock,
                            &SolveSelection::kick(),
                            &mut pass,
                            &events,
                        )
                        .unwrap();
                    assert!(
                        clock.due.hits.is_empty(),
                        "reversed={reversed} blocked={blocked} substep={i} time={} hit={:?}",
                        clock.time,
                        clock.due.hits.first()
                    );
                    assert_eq!(clock.time, time + H);
                    assert!(
                        (w.bodies[order[0]].position().translation.x - 0.08 * (i + 1) as f64).abs()
                            < 1e-12
                    );
                    let pair = w.narrow_phase.contact_pairs().next().unwrap();
                    assert!(pair.contacts.derived.is_some());
                    assert!(!pass.rows.is_empty());
                    let mut carried = 0;
                    let mut j = 0.;
                    for row in &pass.rows {
                        let m = &pair.solver_manifolds()[row.ordinal];
                        assert!(m.data.graph_pos.is_some());
                        let sc = &m.data.solver_contacts[row.row];
                        assert_eq!(sc.contact_indices()[0], u64::from(row.point));
                        let data = m.points[row.point as usize].data;
                        assert_eq!(data.loaded, data.impulse > 0.);
                        carried += usize::from(sc.was_loaded());
                        j += data.impulse;
                    }
                    let warm: f64 = pipeline.seeds().map(|s| s.3).sum();
                    assert_eq!(pipeline.seeds().count(), pass.rows.len());
                    assert_eq!(
                        carried > 0,
                        i == 1 && !blocked,
                        "order={reversed} block={blocked} pass={i} warm={warm}"
                    );
                    assert_eq!(warm > 0., i == 1 && !blocked);
                    assert!(j > 0. && (pair.total_impulse_magnitude() - j).abs() < 1e-12);
                    let callbacks = events.forces.lock().unwrap().len();
                    assert_eq!(callbacks, if force { i + 1 } else { 0 });
                    assert_eq!(
                        pair.event_status
                            .contains(PairEventStatus::INITIAL_FORCE_THRESHOLD_EVENT_EMITTED),
                        force
                    );
                    eprintln!(
                        "bridge reversed={reversed} blocked={blocked} force={force} collisions={collisions} pass={i} J={j:e} W={warm:e} callbacks={callbacks}"
                    );
                    total += j;
                }
                let forces = events.forces.into_inner().unwrap();
                if force {
                    assert_eq!(
                        forces.iter().map(|f| f.0).collect::<Vec<_>>(),
                        [true, false]
                    );
                    assert!((forces.iter().map(|f| f.1 * H).sum::<f64>() - total).abs() < 1e-12);
                } else {
                    assert!(forces.is_empty());
                }
                assert!((w.bodies[cargo].linvel().z + 2. * 9.81 * H - total).abs() < 1e-10);
                assert_eq!(
                    events.transitions.into_inner().unwrap(),
                    if collisions { vec![true] } else { Vec::new() }
                );
            }
        }
    }
}

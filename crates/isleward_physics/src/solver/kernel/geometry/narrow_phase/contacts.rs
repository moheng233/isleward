// Adapted by Isleward from Rapier b0f27467, src/geometry/narrow_phase/contacts.rs (Apache-2.0, see LICENSE-RAPIER).
use super::pair_update::{
    self, OUTCOME_CLEARED_IN_GRAPH, OUTCOME_FULL, OUTCOME_FULL_COMPOSITE,
    OUTCOME_RECYCLED_REQUALIFIED, PairTransition, Retention,
};
use super::solver_graph::GraphEdits;
use super::{
    NarrowPhase, assign_pair_solver_color, clear_pair_solver_color, collect_pairs_to_update,
    pack_color_body_info, strong_wake_sleeping_side, unpack_color_body_info,
};
use crate::solver::kernel::geometry::CONTACT_BATCH;

use crate::solver::kernel::dynamics::{
    ImpulseJointSet, IslandManager, RigidBodyHandle, RigidBodySet,
};
use crate::solver::kernel::geometry::{ColliderChanges, ColliderHandle, ColliderSet, ContactPair};
use crate::solver::kernel::math::Real;

use crate::solver::kernel::pipeline::{
    ActiveEvents, EventHandler, PhysicsHooks, toi::ContactQuery,
};

impl NarrowPhase {
    pub(crate) fn compute_contacts(
        &mut self,
        prediction_distance: Real,
        retention: Real,
        dt: Real,
        contact_arc: Real,
        contact_clustering: bool,
        // Contact-recycling drift threshold; `0.0` disables recycling.
        contact_recycle_distance: Real,
        islands: &mut IslandManager,
        bodies: &mut RigidBodySet,
        colliders: &ColliderSet,
        impulse_joints: &ImpulseJointSet,
        modified_colliders: &[ColliderHandle],
        edited: &[(ColliderHandle, ColliderHandle)],
        hooks: &dyn PhysicsHooks,
        events: &dyn EventHandler,
        timed: Option<ContactQuery<'_>>,
    ) {
        let mut candidates = core::mem::take(&mut self.update_candidates);
        self.solver_graph_dirty.clear();
        let impact = match timed {
            Some(ContactQuery::Impact(selection, due)) => Some((selection, due)),
            _ => None,
        };
        let retention = match impact {
            Some((_, due)) => Retention::impact(
                retention,
                contact_arc,
                bodies,
                due.hits.iter().map(|hit| hit.bodies),
            ),
            None => {
                let mut pressed = std::collections::HashSet::new();
                for h in islands.active_bodies().filter(|&h| bodies[h].driven) {
                    for &co in bodies[h].colliders() {
                        for (_, other) in self.touching_edges_with(co) {
                            if let Some(load) = colliders[other].parent()
                                && bodies[load].is_dynamic()
                            {
                                pressed.insert(load);
                            }
                        }
                    }
                }
                Retention::Step {
                    distance: retention,
                    pressed,
                }
            }
        };
        let mut visited = std::collections::HashSet::new();
        if impact.is_none() {
            collect_pairs_to_update(
                &mut candidates,
                &self.graph_indices,
                &self.contact_graph.graph,
                islands,
                bodies,
                colliders,
                modified_colliders,
                |gid| gid.contact_graph_index,
            );
            if !edited.is_empty() {
                candidates.extend(edited.iter().filter_map(|&(a, b)| self.contact_edge(a, b)));
                candidates.sort_unstable();
                candidates.dedup();
            }
        }
        loop {
            if let Some((selection, due)) = impact {
                let handles = selection.reachable(self, bodies, colliders, impulse_joints);
                debug_assert!(
                    due.hits
                        .iter()
                        .all(|h| h.bodies.iter().any(|id| selection.roots().contains(id)))
                );
                for &h in &handles {
                    if bodies[h].is_sleeping() {
                        islands.wake_up(bodies, h, true);
                    }
                }
                self.incident_edges(&mut candidates, bodies, handles);
                candidates.retain(|edge| visited.insert(*edge));
                if candidates.is_empty() {
                    break;
                }
            }
            let epoch = islands.active_set_epoch;
            self.update_batch(
                prediction_distance,
                &retention,
                timed.is_none().then_some(dt),
                (timed.is_some() && impact.is_none()).then_some((dt, contact_arc)),
                timed,
                contact_clustering,
                contact_recycle_distance,
                islands,
                bodies,
                colliders,
                impulse_joints,
                hooks,
                events,
                &candidates,
            );
            if impact.is_some() {
                continue;
            }
            if islands.active_set_epoch == epoch {
                break;
            }
            let previously_awake = |h: RigidBodyHandle| {
                self.awake_body_mask
                    .get(h.into_raw_parts().0 as usize)
                    .copied()
                    .unwrap_or(false)
            };
            let late = islands.active_bodies().filter(|h| !previously_awake(*h));
            self.incident_edges(&mut candidates, bodies, late);
            // 首批被跳过的双睡边没有消费过种子；交界边只需补资格，不能二次组行。
            candidates.retain(|&e| {
                let pair = &self.contact_graph.graph.edges[e as usize].weight;
                let sides = [pair.collider1, pair.collider2].map(|h| &colliders[h]);
                if sides.iter().any(|c| {
                    c.changes.needs_narrow_phase_update()
                        || c.parent().is_some_and(previously_awake)
                }) {
                    let dynamic = sides.iter().any(|c| {
                        c.parent()
                            .is_some_and(|h| bodies[h].is_dynamic() && !bodies[h].is_sleeping())
                    });
                    let hint = &mut self.pair_solver_hints[e as usize];
                    if dynamic && *hint & super::PAIR_HINT_DYN_BIT == 0 {
                        *hint |= super::PAIR_HINT_DYN_BIT;
                        self.solver_graph_dirty.push(e);
                    }
                    return false;
                }
                true
            });
            if candidates.is_empty() {
                break;
            }
        }
        self.solver_graph_dirty.sort_unstable();
        self.solver_graph_dirty.dedup();
        self.update_candidates = candidates;
    }

    fn incident_edges(
        &self,
        out: &mut Vec<u32>,
        bodies: &RigidBodySet,
        handles: impl IntoIterator<Item = RigidBodyHandle>,
    ) {
        out.clear();
        for h in handles {
            for co in bodies[h].colliders() {
                if let Some(gid) = self.graph_indices.get(co.0) {
                    out.extend(
                        self.contact_graph
                            .graph
                            .edges(gid.contact_graph_index)
                            .map(|e| e.id().index() as u32),
                    );
                }
            }
        }
        out.sort_unstable();
        out.dedup();
    }

    fn update_batch(
        &mut self,
        prediction_distance: Real,
        retention: &Retention,
        horizon: Option<Real>,
        support: Option<(Real, Real)>,
        timed: Option<ContactQuery<'_>>,
        contact_clustering: bool,
        contact_recycle_distance: Real,
        islands: &mut IslandManager,
        bodies: &mut RigidBodySet,
        colliders: &ColliderSet,
        impulse_joints: &ImpulseJointSet,
        hooks: &dyn PhysicsHooks,
        events: &dyn EventHandler,
        update_candidates: &[u32],
    ) {
        self.update_awake_body_mask(islands);
        let awake_body_mask = core::mem::take(&mut self.awake_body_mask);

        // The solver hints follow the contact-graph edge indexing; removals are
        // mirrored eagerly, so this resize only matters for appended pairs (their
        // hint is written by the pair-update below) and after a deserialization.
        self.pair_solver_hints
            .resize(self.contact_graph.graph.edges.len(), 0);
        let hints_ptr = &crate::solver::kernel::utils::SyncPtr(self.pair_solver_hints.as_mut_ptr());

        let query_dispatcher = &*self.query_dispatcher;

        let (snd, rcv) = std::sync::mpsc::channel();

        let process_pair = |edge: &mut crate::solver::kernel::data::graph::Edge<ContactPair>,
                            edge_id: u32,
                            hint: &mut u16,
                            scratch: &mut super::surface::Scratch| {
            let support = support.filter(|_| {
                let pair = &edge.weight;
                pair.solver_manifolds().iter().any(|m| {
                    m.data.solver_contacts.iter().any(|row| {
                        let p = &m.points[row.contact_indices()[0] as usize];
                        p.data.impulse > 0. && p.data.impulse.is_finite()
                    })
                }) && [pair.collider1, pair.collider2].iter().all(|&h| {
                    let co = &colliders[h];
                    !co.flags.filter_contacts
                        && !co.changes.contains(ColliderChanges::SHAPE)
                        && co
                            .geometry
                            .as_ref()
                            .is_some_and(|g| g.single_box().is_some())
                })
            });
            pair_update::process_pair(
                edge,
                edge_id,
                prediction_distance,
                retention,
                horizon,
                support,
                timed,
                contact_clustering,
                contact_recycle_distance,
                bodies,
                colliders,
                impulse_joints,
                hooks,
                query_dispatcher,
                &awake_body_mask,
                hint,
                &snd,
                scratch,
            )
        };

        // The pairs are accessed through an index array in an order the hardware
        // prefetcher can't predict; prefetch a few iterations ahead.
        const PREFETCH_AHEAD: usize = 4;

        {
            let edges_ptr =
                &crate::solver::kernel::utils::SyncPtr(self.contact_graph.graph.edges.as_mut_ptr());
            // Broadcast parallel-for: one broadcast wakes all pool threads at once, then they race
            // a shared cursor for fixed blocks (rayon's split-and-steal ramp-up costs more than the update).
            let process_block = |stats: &mut (Vec<u32>, GraphEdits), chunk: &[u32]| {
                let mut scratch = super::surface::Scratch::default();
                for (i, id) in chunk.iter().enumerate() {
                    if let Some(next_id) = chunk.get(i + PREFETCH_AHEAD) {
                        crate::solver::kernel::utils::prefetch_read::<2, _>(
                            edges_ptr.add(*next_id as usize) as *const _,
                        );
                    }
                    // SAFETY: candidates are deduplicated live edge indices. Edges and
                    // hints have equal length and neither allocation moves during broadcast.
                    let (edge, hint) = unsafe {
                        (
                            &mut *edges_ptr.add(*id as usize),
                            &mut *hints_ptr.add(*id as usize),
                        )
                    };
                    match stats
                        .1
                        .track(edge, |edge| process_pair(edge, *id, hint, &mut scratch))
                    {
                        OUTCOME_RECYCLED_REQUALIFIED
                        | OUTCOME_FULL
                        | OUTCOME_FULL_COMPOSITE
                        | OUTCOME_CLEARED_IN_GRAPH => {
                            stats.0.push(*id);
                        }
                        _ => {}
                    }
                }
            };

            let (dirty, edits) = if update_candidates.len() > CONTACT_BATCH {
                let cursor = core::sync::atomic::AtomicUsize::new(0);
                let candidates = update_candidates;
                let per_thread = rayon::broadcast(|_| {
                    let mut stats = (Vec::new(), GraphEdits::default());
                    loop {
                        let start =
                            cursor.fetch_add(CONTACT_BATCH, core::sync::atomic::Ordering::Relaxed);
                        if start >= candidates.len() {
                            break;
                        }
                        let end = (start + CONTACT_BATCH).min(candidates.len());
                        process_block(&mut stats, &candidates[start..end]);
                    }
                    stats
                });
                per_thread
                    .into_iter()
                    .fold((Vec::new(), GraphEdits::default()), |mut a, mut b| {
                        a.0.append(&mut b.0);
                        a.1.merge(b.1);
                        a
                    })
            } else {
                let mut stats = (Vec::new(), GraphEdits::default());
                process_block(&mut stats, update_candidates);
                stats
            };

            self.solver_graph_dirty.extend(dirty);
            self.retire_slots(edits);
        }

        {
            drop(snd);
            // The channel yields transitions in worker-completion order: collect
            // them so the apply pass can sort (it mutates persistent island and
            // coloring state whose layout must not depend on the schedule).
            let mut transitions: Vec<PairTransition> = rcv.iter().collect();
            self.apply_pair_transitions(&mut transitions, islands, bodies, colliders, events);
        }

        self.awake_body_mask = awake_body_mask;
    }

    fn apply_pair_transitions(
        &mut self,
        transitions: &mut [PairTransition],
        islands: &mut IslandManager,
        bodies: &mut RigidBodySet,
        colliders: &ColliderSet,
        events: &dyn EventHandler,
    ) {
        transitions.sort_unstable_by_key(|&(edge_id, ..)| edge_id);

        let mut color_todo = core::mem::take(&mut self.solver_color_todo);
        color_todo.clear();
        for &(edge_id, parent1, parent2, any_active_contact) in transitions.iter() {
            {
                let pair = &mut self.contact_graph.graph.edges[edge_id as usize].weight;
                let co1 = &colliders[pair.collider1];
                let co2 = &colliders[pair.collider2];
                let active_events = co1.flags.active_events | co2.flags.active_events;
                if active_events.contains(ActiveEvents::COLLISION_EVENTS) {
                    if any_active_contact {
                        pair.emit_start_event(bodies, colliders, events);
                    } else {
                        pair.emit_stop_event(bodies, colliders, events);
                    }
                }
                // Persistent solver-graph color: begin-touch coloring is deferred to
                // the sorted coloring pass (order-insensitive greedy); end-touch frees
                // its color first so that pass sees it.
                if !any_active_contact {
                    clear_pair_solver_color(&mut self.body_solver_color_masks, pair);
                }
            }

            // Wake rule (whole-island sleep): starts wake unconditionally; stops
            // never wake (touching implies same island, so a moving support means the
            // island is already awake — support loss can't strand a sleeping body).
            if any_active_contact {
                strong_wake_sleeping_side(islands, bodies, parent1, parent2);
                let body_info = |h: Option<crate::solver::kernel::dynamics::RigidBodyHandle>| {
                    h.map(|h| {
                        let rb = &bodies[h];
                        (h.into_raw_parts().0, rb.is_fixed())
                    })
                };
                color_todo.push((
                    edge_id,
                    pack_color_body_info(body_info(parent1)),
                    pack_color_body_info(body_info(parent2)),
                ));
            }

            islands.interaction_changed(bodies, parent1, parent2, any_active_contact);
            // Persistent islands: a touching transition links/unlinks the
            // pair's contact edge (link merges the two islands).
            if any_active_contact {
                islands
                    .persistent
                    .link_contact(bodies, edge_id, parent1, parent2);
            } else {
                islands.persistent.unlink_contact(edge_id);
            }
        }
        self.apply_deferred_solver_coloring(&mut color_todo);
        self.solver_color_todo = color_todo;
    }

    fn apply_deferred_solver_coloring(&mut self, color_todo: &mut [(u32, u32, u32)]) {
        let color_id = |i: u32| if i == u32::MAX { u32::MAX } else { i >> 1 };
        color_todo.sort_unstable_by_key(|&(edge, i1, i2)| {
            let (a, b) = (color_id(i1), color_id(i2));
            (((a.min(b) as u64) << 32) | a.max(b) as u64, edge)
        });
        let edges = &mut self.contact_graph.graph.edges;
        let masks = &mut self.body_solver_color_masks;
        for &(edge, i1, i2) in color_todo.iter() {
            assign_pair_solver_color(
                masks,
                &mut edges[edge as usize].weight,
                unpack_color_body_info(i1),
                unpack_color_body_info(i2),
            );
        }
    }
}

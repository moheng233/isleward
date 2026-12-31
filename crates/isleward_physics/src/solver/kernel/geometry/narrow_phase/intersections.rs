// Adapted by Isleward from Rapier b0f27467, src/geometry/narrow_phase/intersections.rs (Apache-2.0, see LICENSE-RAPIER).
use rayon::prelude::*;

use super::{NarrowPhase, collect_pairs_to_update};

use crate::solver::kernel::dynamics::{IslandManager, RigidBodySet, RigidBodyType};
use crate::solver::kernel::geometry::{ColliderHandle, ColliderSet, IntersectionPair};
use crate::solver::kernel::pipeline::{ActiveEvents, EventHandler};

use crate::solver::kernel::utils::SyncPtr;

impl NarrowPhase {
    #[profiling::function]
    pub(crate) fn compute_intersections(
        &mut self,
        islands: &IslandManager,
        bodies: &RigidBodySet,
        colliders: &ColliderSet,
        modified_colliders: &[ColliderHandle],
        edited: &[(ColliderHandle, ColliderHandle)],
        events: &dyn EventHandler,
    ) {
        if self.intersection_graph.graph.edges.is_empty() {
            return;
        }
        self.update_awake_body_mask(islands);
        let awake_body_mask = core::mem::take(&mut self.awake_body_mask);

        // Only iterate on pairs involving at least one changed collider instead of
        // the whole graph, which can be very large when most pairs are asleep.
        let mut update_candidates = core::mem::take(&mut self.update_candidates);
        collect_pairs_to_update(
            &mut update_candidates,
            &self.graph_indices,
            &self.intersection_graph.graph,
            islands,
            bodies,
            colliders,
            modified_colliders,
            |gid| gid.intersection_graph_index,
        );
        let mut changed: Vec<_> = edited
            .iter()
            .filter_map(|&(a, b)| self.intersection_edge(a, b))
            .collect();
        if !changed.is_empty() {
            changed.sort_unstable();
            update_candidates.extend_from_slice(&changed);
            update_candidates.sort_unstable();
            update_candidates.dedup();
        }

        let nodes = &self.intersection_graph.graph.nodes;
        let query_dispatcher = &*self.query_dispatcher;

        let process_pair =
            |edge: &mut crate::solver::kernel::data::graph::Edge<IntersectionPair>,
             edited: bool| {
                let handle1 = nodes[edge.source().index()].weight;
                let handle2 = nodes[edge.target().index()].weight;
                let had_intersection = edge.weight.intersecting;
                let co1 = &colliders[handle1];
                let co2 = &colliders[handle2];
                let rb_handle1 = co1.parent.map(|p| p.handle);
                let rb_handle2 = co2.parent.map(|p| p.handle);

                'emit_events: {
                    let body_awake = |co: &crate::solver::kernel::geometry::Collider| {
                        co.parent.as_ref().is_some_and(|p| {
                            awake_body_mask
                                .get(p.handle.into_raw_parts().0 as usize)
                                .copied()
                                .unwrap_or(false)
                        })
                    };
                    if !edited
                        && !co1.changes.needs_narrow_phase_update()
                        && !co2.changes.needs_narrow_phase_update()
                        && !body_awake(co1)
                        && !body_awake(co2)
                    {
                        // Neither collider was changed by the user nor possibly moved by
                        // the simulation (its parent body is asleep or fixed).
                        return None;
                    }

                    if rb_handle1 == rb_handle2 && co1.parent.is_some() {
                        // Same parents. Ignore collisions.
                        edge.weight.intersecting = false;
                        break 'emit_events;
                    }
                    // TODO: avoid lookup into bodies.
                    let mut rb_type1 = RigidBodyType::Fixed;
                    let mut rb_type2 = RigidBodyType::Fixed;

                    if let Some(co_parent1) = &co1.parent {
                        rb_type1 = bodies[co_parent1.handle].body_type;
                    }

                    if let Some(co_parent2) = &co2.parent {
                        rb_type2 = bodies[co_parent2.handle].body_type;
                    }

                    // Filter based on the rigid-body types.
                    if !co1.flags.active_collision_types.test(rb_type1, rb_type2)
                        && !co2.flags.active_collision_types.test(rb_type1, rb_type2)
                    {
                        edge.weight.intersecting = false;
                        break 'emit_events;
                    }

                    let pos12 = co1.pos.inv_mul(&co2.pos);
                    edge.weight.intersecting =
                        co1.shape.intersects(&co2.shape, &pos12, query_dispatcher);
                }

                let active_events = co1.flags.active_events | co2.flags.active_events;

                // Event emission is deferred so the parallel path emits in candidate
                // order (not scheduling order), identical to the serial path.
                if active_events.contains(ActiveEvents::COLLISION_EVENTS)
                    && had_intersection != edge.weight.intersecting
                {
                    return Some(edge.weight.intersecting);
                }
                None
            };

        let deferred_events: Vec<(u32, bool)> = {
            let edges_ptr = SyncPtr(self.intersection_graph.graph.edges.as_mut_ptr());

            // NOTE: rayon's collect preserves the candidates' order.
            let slots: Vec<Option<(u32, bool)>> = update_candidates
                .par_iter()
                .map(|id| {
                    // SAFETY: `update_candidates` is deduplicated, so each edge is accessed
                    //         by exactly one iteration.
                    let edge = unsafe { &mut *edges_ptr.add(*id as usize) };
                    process_pair(edge, changed.binary_search(id).is_ok())
                        .map(|started| (*id, started))
                })
                .collect();

            slots.into_iter().flatten().collect()
        };

        for (id, started) in deferred_events {
            let edge = &mut self.intersection_graph.graph.edges[id as usize];
            let handle1 = nodes[edge.source().index()].weight;
            let handle2 = nodes[edge.target().index()].weight;
            if started {
                edge.weight
                    .emit_start_event(bodies, colliders, handle1, handle2, events);
            } else {
                edge.weight
                    .emit_stop_event(bodies, colliders, handle1, handle2, events);
            }
        }

        self.update_candidates = update_candidates;
        self.awake_body_mask = awake_body_mask;
    }
}

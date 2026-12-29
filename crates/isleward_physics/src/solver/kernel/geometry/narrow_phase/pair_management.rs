// Adapted by Isleward from Rapier b0f27467, src/geometry/narrow_phase/pair_management.rs (Apache-2.0, see LICENSE-RAPIER).
use super::{
    ColliderGraphIndices, NarrowPhase, PairRemovalMode, assign_pair_solver_color,
    clear_pair_solver_color,
};
use crate::solver::kernel::dynamics::solver::solver_contact_graph::GraphPos;
use crate::solver::kernel::dynamics::{IslandManager, RigidBodySet};
use crate::solver::kernel::geometry::{
    BroadPhasePairEvent, ColliderChanges, ColliderHandle, ColliderPair, ColliderSet,
    CollisionEvent, CollisionEventFlags, ContactPair, IntersectionPair, PairEventStatus,
    TemporaryInteractionIndex,
};
use crate::solver::kernel::pipeline::{ActiveEvents, EventHandler};

#[cfg(test)]
mod tests;

impl NarrowPhase {
    #[cfg(test)]
    pub(crate) fn contact_pair_at(&self, edge: u32) -> Option<&ContactPair> {
        self.contact_graph
            .graph
            .edges
            .get(edge as usize)
            .map(|e| &e.weight)
    }

    pub(crate) fn contact_edge(&self, a: ColliderHandle, b: ColliderHandle) -> Option<u32> {
        let a = self.graph_indices.get(a.0)?.contact_graph_index;
        let b = self.graph_indices.get(b.0)?.contact_graph_index;
        self.contact_graph
            .collider_edge(a, b)
            .map(|e| e.index() as u32)
    }

    pub(crate) fn intersection_edge(&self, a: ColliderHandle, b: ColliderHandle) -> Option<u32> {
        let a = self.graph_indices.get(a.0)?.intersection_graph_index;
        let b = self.graph_indices.get(b.0)?.intersection_graph_index;
        self.intersection_graph
            .collider_edge(a, b)
            .map(|e| e.index() as u32)
    }

    pub(crate) fn prewake_edit_pairs(
        &self,
        islands: &mut IslandManager,
        bodies: &mut RigidBodySet,
        colliders: &ColliderSet,
        pairs: &[(ColliderHandle, ColliderHandle)],
    ) {
        // Old support can disappear from the broad phase before this pass.
        for &(a, b) in pairs {
            #[cfg(test)]
            super::solver_graph::count(|v| v.wake_checked += 1);
            let (Some(left), Some(right)) = (colliders.get(a), colliders.get(b)) else {
                continue;
            };
            if left.is_sensor() || right.is_sensor() || left.parent() == right.parent() {
                continue;
            }
            for handle in [left.parent(), right.parent()].into_iter().flatten() {
                islands.wake_up(bodies, handle, true);
            }
        }
    }

    #[profiling::function]
    pub fn handle_user_changes(
        &mut self,
        mut islands: Option<&mut IslandManager>,
        modified_colliders: &[ColliderHandle],
        removed_colliders: &[ColliderHandle],
        colliders: &mut ColliderSet,
        bodies: &mut RigidBodySet,
        events: &dyn EventHandler,
    ) {
        for collider in removed_colliders {
            let Some(gid) = self
                .graph_indices
                .remove(collider.0, ColliderGraphIndices::invalid())
            else {
                continue;
            };
            while let Some(id) = self.contact_graph.incident(gid.contact_graph_index) {
                let pair = self.unlink_contact(id, islands.as_deref_mut());
                if pair.has_any_active_contact() {
                    Self::wake_contact(islands.as_deref_mut(), bodies, colliders, &pair);
                }
                if pair
                    .event_status
                    .contains(PairEventStatus::START_EVENT_EMITTED)
                {
                    events.handle_collision_event(
                        bodies,
                        colliders,
                        CollisionEvent::Stopped(
                            pair.collider1,
                            pair.collider2,
                            CollisionEventFlags::REMOVED,
                        ),
                        Some(&pair),
                    );
                }
                self.retire_pair(pair);
            }
            self.contact_graph.release_node(gid.contact_graph_index);
            while let Some(id) = self
                .intersection_graph
                .incident(gid.intersection_graph_index)
            {
                let (a, b, pair) = self.intersection_graph.index_interaction(id).unwrap();
                if pair.start_event_emitted {
                    events.handle_collision_event(
                        bodies,
                        colliders,
                        CollisionEvent::Stopped(
                            a,
                            b,
                            CollisionEventFlags::REMOVED | CollisionEventFlags::SENSOR,
                        ),
                        None,
                    );
                }
                self.intersection_graph.remove_pair(id);
            }
            self.intersection_graph
                .release_node(gid.intersection_graph_index);
        }
        self.handle_user_changes_on_colliders(
            islands,
            modified_colliders,
            colliders,
            bodies,
            events,
        );
    }

    fn wake_contact(
        islands: Option<&mut IslandManager>,
        bodies: &mut RigidBodySet,
        colliders: &ColliderSet,
        pair: &ContactPair,
    ) {
        let Some(islands) = islands else { return };
        for handle in [pair.collider1, pair.collider2] {
            if let Some(parent) = colliders.get(handle).and_then(|c| c.parent()) {
                islands.wake_up(bodies, parent, true);
            }
        }
    }

    // Remove solver slots while every ContactRef still resolves against the old edge array.
    // A bucket swap may move a later manifold of this same pair.
    fn unlink_contact(
        &mut self,
        id: TemporaryInteractionIndex,
        islands: Option<&mut IslandManager>,
    ) -> ContactPair {
        let index = id.index();
        let edge = index as u32;
        let edges = &mut self.contact_graph.graph.edges;
        #[cfg(test)]
        super::solver_graph::count(|v| v.removed += 1);
        if self.solver_graph_valid {
            let len = edges[index].weight.solver_manifolds().len();
            for ordinal in 0..len {
                let data = &mut edges[index].weight.solver_manifolds_mut()[ordinal].data;
                if data.graph_pos.is_some() {
                    let pos = core::mem::replace(&mut data.graph_pos, GraphPos::NONE);
                    Self::remove_and_fixup(&mut self.solver_contact_graph, edges, pos);
                }
            }
        }
        if let Some(islands) = islands {
            islands.persistent.unlink_contact(edge);
            islands
                .persistent
                .contact_edge_removed(edge, edges.len() as u32 - 1);
        }
        debug_assert_eq!(self.pair_solver_hints.len(), edges.len());
        debug_assert_eq!(self.force_event_pos.len(), edges.len());
        self.pair_solver_hints.swap_remove(index);
        Self::force_event_remove(&mut self.force_event_pairs, &mut self.force_event_pos, edge);
        self.force_event_pos.swap_remove(index);
        let mut pair = self.contact_graph.remove_pair(id);
        clear_pair_solver_color(&mut self.body_solver_color_masks, &mut pair);
        if let Some(moved) = self.contact_graph.graph.edges.get(index) {
            if self.solver_graph_valid {
                for m in moved.weight.solver_manifolds() {
                    if m.data.graph_pos.is_some() {
                        self.solver_contact_graph
                            .rewrite_edge(m.data.graph_pos, edge);
                    }
                }
            }
            let pos = self.force_event_pos[index];
            if pos != u32::MAX {
                self.force_event_pairs[pos as usize] = edge;
            }
        }
        pair
    }

    fn retire_pair(&mut self, mut pair: ContactPair) {
        if self.retired_pairs.len() < 2048 {
            pair.clear();
            self.retired_pairs.push(pair);
        }
    }

    #[profiling::function]
    pub(crate) fn handle_user_changes_on_colliders(
        &mut self,
        mut islands: Option<&mut IslandManager>,
        modified_colliders: &[ColliderHandle],
        colliders: &ColliderSet,
        bodies: &mut RigidBodySet,
        events: &dyn EventHandler,
    ) {
        let mut transfer = Vec::new();
        for &handle in modified_colliders {
            let Some(co) = colliders.get(handle) else {
                continue;
            };
            let Some(gid) = self.graph_indices.get_mut(handle.0) else {
                continue;
            };
            let subscribed = co.effective_contact_force_event_threshold() < f64::MAX;
            if gid.force_subscribed != subscribed {
                gid.force_subscribed = subscribed;
                // Reconcile now, before a later broad-phase deletion can swap this edge.
                for edge in self.contact_graph.graph.edges(gid.contact_graph_index) {
                    let i = edge.id().index();
                    Self::reconcile_force_event_pair(
                        &mut self.force_event_pairs,
                        &mut self.force_event_pos,
                        colliders,
                        &self.contact_graph.graph.edges,
                        self.pair_solver_hints[i],
                        i as u32,
                    );
                }
            }
            if !co.changes.needs_narrow_phase_update() {
                continue;
            }
            let gid = *gid;
            if let Some(islands) = islands.as_deref_mut() {
                if let Some(parent) = co.parent() {
                    islands.wake_up(bodies, parent, true);
                }
                for (a, b, pair) in self
                    .contact_graph
                    .interactions_with(gid.contact_graph_index)
                {
                    #[cfg(test)]
                    super::solver_graph::count(|v| v.wake_checked += 1);
                    if pair.has_any_active_contact() {
                        let other = if handle == a { b } else { a };
                        if let Some(parent) = colliders.get(other).and_then(|co| co.parent()) {
                            islands.wake_up(bodies, parent, true);
                        }
                    }
                }
            }
            if co
                .changes
                .intersects(ColliderChanges::PARENT | ColliderChanges::PARENT_EFFECTIVE_DOMINANCE)
            {
                self.recolor_colliders(gid, islands.as_deref_mut(), colliders, bodies);
            }
            if !co.changes.intersects(ColliderChanges::TYPE) {
                continue;
            }
            if co.is_sensor() {
                for (a, b, _) in self
                    .contact_graph
                    .interactions_with(gid.contact_graph_index)
                {
                    transfer.push((ColliderPair::new(a, b), PairRemovalMode::FromContactGraph));
                }
            } else {
                for (a, b, _) in self
                    .intersection_graph
                    .interactions_with(gid.intersection_graph_index)
                {
                    if !colliders[a].is_sensor() && !colliders[b].is_sensor() {
                        transfer.push((
                            ColliderPair::new(a, b),
                            PairRemovalMode::FromIntersectionGraph,
                        ));
                    }
                }
            }
        }
        for (pair, mode) in &transfer {
            self.remove_pair(
                islands.as_deref_mut(),
                colliders,
                bodies,
                pair,
                events,
                *mode,
            );
        }
        for (pair, _) in transfer {
            self.add_pair(colliders, &pair);
        }
    }

    fn recolor_colliders(
        &mut self,
        gid: ColliderGraphIndices,
        mut islands: Option<&mut IslandManager>,
        colliders: &ColliderSet,
        bodies: &mut RigidBodySet,
    ) {
        let edges: Vec<_> = self
            .contact_graph
            .graph
            .edges(gid.contact_graph_index)
            .map(|e| e.id().index())
            .collect();
        for edge in edges {
            let pair = &mut self.contact_graph.graph.edges[edge].weight;
            clear_pair_solver_color(&mut self.body_solver_color_masks, pair);
            let touching = pair.has_any_active_contact();
            let endpoints =
                [pair.collider1, pair.collider2].map(|h| colliders.get(h).and_then(|c| c.parent()));
            if pair
                .solver_manifolds()
                .first()
                .is_some_and(|m| [m.data.rigid_body1, m.data.rigid_body2] != endpoints)
            {
                // Same collider and color, different solver bodies. Keep the old
                // touching state and slot until the narrow phase requalifies it.
                self.pair_solver_hints[edge] = 0;
                pair.contacts.discard_pending();
                pair.contacts.recycle_state = None;
                for m in pair.solver_manifolds_mut() {
                    for point in &mut m.points {
                        point.data = Default::default();
                    }
                }
            }
            if touching {
                let [a, b] =
                    endpoints.map(|h| h.map(|h| (h.into_raw_parts().0, bodies[h].is_fixed())));
                assign_pair_solver_color(&mut self.body_solver_color_masks, pair, a, b);
            }
            if let Some(islands) = islands.as_deref_mut() {
                islands.persistent.unlink_contact(edge as u32);
                if touching {
                    islands.persistent.link_contact(
                        bodies,
                        edge as u32,
                        endpoints[0],
                        endpoints[1],
                    );
                }
            }
        }
    }

    #[profiling::function]
    fn remove_pair(
        &mut self,
        mut islands: Option<&mut IslandManager>,
        colliders: &ColliderSet,
        bodies: &mut RigidBodySet,
        pair: &ColliderPair,
        events: &dyn EventHandler,
        mode: PairRemovalMode,
    ) {
        let (a, b) = (pair.collider1, pair.collider2);
        let (Some(co1), Some(co2)) = (colliders.get(a), colliders.get(b)) else {
            return;
        };
        let (Some(ga), Some(gb)) = (self.graph_indices.get(a.0), self.graph_indices.get(b.0))
        else {
            return;
        };
        let emit = (co1.flags.active_events | co2.flags.active_events)
            .contains(ActiveEvents::COLLISION_EVENTS);
        if mode == PairRemovalMode::FromIntersectionGraph
            || (mode == PairRemovalMode::Auto && (co1.is_sensor() || co2.is_sensor()))
        {
            if let Some(id) = self
                .intersection_graph
                .collider_edge(ga.intersection_graph_index, gb.intersection_graph_index)
            {
                let mut interaction = self.intersection_graph.remove_pair(id);
                if interaction.intersecting && emit {
                    interaction.emit_stop_event(bodies, colliders, a, b, events);
                }
            }
            return;
        }
        let Some(id) = self
            .contact_graph
            .collider_edge(ga.contact_graph_index, gb.contact_graph_index)
        else {
            return;
        };
        let mut contact = self.unlink_contact(id, islands.as_deref_mut());
        if contact.has_any_active_contact() {
            Self::wake_contact(islands, bodies, colliders, &contact);
            if emit {
                contact.emit_stop_event(bodies, colliders, events);
            }
        }
        self.retire_pair(contact);
    }

    #[profiling::function]
    fn add_pair(&mut self, colliders: &ColliderSet, pair: &ColliderPair) {
        let (a, b) = (pair.collider1, pair.collider2);
        let (Some(co1), Some(co2)) = (colliders.get(a), colliders.get(b)) else {
            return;
        };
        let (ga, gb) =
            self.graph_indices
                .ensure_pair_exists(a.0, b.0, ColliderGraphIndices::invalid());
        ga.force_subscribed = co1.effective_contact_force_event_threshold() < f64::MAX;
        gb.force_subscribed = co2.effective_contact_force_event_threshold() < f64::MAX;
        if co1.is_sensor() || co2.is_sensor() {
            self.intersection_graph
                .collider_node(&mut ga.intersection_graph_index, a);
            self.intersection_graph
                .collider_node(&mut gb.intersection_graph_index, b);
            self.intersection_graph.insert_pair(
                ga.intersection_graph_index,
                gb.intersection_graph_index,
                IntersectionPair::new,
            );
            return;
        }
        self.contact_graph
            .collider_node(&mut ga.contact_graph_index, a);
        self.contact_graph
            .collider_node(&mut gb.contact_graph_index, b);
        if self
            .contact_graph
            .insert_pair(ga.contact_graph_index, gb.contact_graph_index, || {
                if let Some(mut retired) = self.retired_pairs.pop() {
                    retired.reset_for_reuse(a, b);
                    retired
                } else {
                    ContactPair::new(a, b)
                }
            })
        {
            self.pair_solver_hints.push(0);
            self.force_event_pos.push(u32::MAX);
        }
    }

    pub(crate) fn register_pairs(
        &mut self,
        mut islands: Option<&mut IslandManager>,
        colliders: &ColliderSet,
        bodies: &mut RigidBodySet,
        broad_phase_events: &[BroadPhasePairEvent],
        events: &dyn EventHandler,
    ) {
        for event in broad_phase_events {
            match event {
                BroadPhasePairEvent::AddPair(pair) => self.add_pair(colliders, pair),
                BroadPhasePairEvent::DeletePair(pair) => self.remove_pair(
                    islands.as_deref_mut(),
                    colliders,
                    bodies,
                    pair,
                    events,
                    PairRemovalMode::Auto,
                ),
            }
        }
    }
}

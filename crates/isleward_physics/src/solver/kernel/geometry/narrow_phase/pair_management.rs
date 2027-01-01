// Adapted by Isleward from Rapier b0f27467, src/geometry/narrow_phase/pair_management.rs (Apache-2.0, see LICENSE-RAPIER).
use super::{
    ColliderGraphIndices, NarrowPhase, PairRemovalMode, assign_pair_solver_color,
    clear_pair_solver_color,
};
use crate::solver::kernel::dynamics::{IslandManager, RigidBodySet};
use crate::solver::kernel::geometry::{
    BroadPhasePairEvent, ColliderChanges, ColliderHandle, ColliderPair, ColliderSet,
    CollisionEvent, CollisionEventFlags, ContactPair, IntersectionPair, PairEventStatus,
};
use crate::solver::kernel::pipeline::{ActiveEvents, EventHandler};

#[cfg(test)]
mod tests;

impl NarrowPhase {
    pub(crate) fn contact_pair_at(&self, edge: u32) -> Option<&ContactPair> {
        self.contact_graph.edges.pairs().get(edge as usize)
    }

    pub(crate) fn contact_edge(&self, a: ColliderHandle, b: ColliderHandle) -> Option<u32> {
        let a = self.graph_indices.get(a.0)?.contact_graph_index;
        let b = self.graph_indices.get(b.0)?.contact_graph_index;
        self.contact_graph
            .edges
            .links()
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
            while let Some(id) = self
                .contact_graph
                .edges
                .links()
                .incident(gid.contact_graph_index)
            {
                let pair = self.contact_graph.remove(id, islands.as_deref_mut());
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
                self.contact_graph.retire(pair);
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
                let graph = &mut self.contact_graph;
                for (edge, _) in graph.edges.neighbors(gid.contact_graph_index) {
                    graph.forces.reconcile(colliders, &graph.edges, edge);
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
                for (_, pair) in self.contact_graph.edges.neighbors(gid.contact_graph_index) {
                    let (a, b) = (pair.collider1, pair.collider2);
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
                for (_, pair) in self.contact_graph.edges.neighbors(gid.contact_graph_index) {
                    let (a, b) = (pair.collider1, pair.collider2);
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
        let graph = &mut self.contact_graph;
        graph
            .edges
            .neighbors_mut(gid.contact_graph_index, |edge, pair, hint| {
                clear_pair_solver_color(&mut graph.colors, pair);
                let touching = pair.has_any_active_contact();
                let endpoints = [pair.collider1, pair.collider2]
                    .map(|h| colliders.get(h).and_then(|c| c.parent()));
                if pair
                    .solver_manifolds()
                    .first()
                    .is_some_and(|m| [m.data.rigid_body1, m.data.rigid_body2] != endpoints)
                {
                    // Same collider and color, different solver bodies. Keep the old
                    // touching state and slot until the narrow phase requalifies it.
                    *hint = 0;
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
                    assign_pair_solver_color(&mut graph.colors, pair, a, b);
                }
                if let Some(islands) = islands.as_deref_mut() {
                    islands.persistent.unlink_contact(edge);
                    if touching {
                        islands
                            .persistent
                            .link_contact(bodies, edge, endpoints[0], endpoints[1]);
                    }
                }
            });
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
            .edges
            .links()
            .collider_edge(ga.contact_graph_index, gb.contact_graph_index)
        else {
            return;
        };
        let mut contact = self.contact_graph.remove(id, islands.as_deref_mut());
        if contact.has_any_active_contact() {
            Self::wake_contact(islands, bodies, colliders, &contact);
            if emit {
                contact.emit_stop_event(bodies, colliders, events);
            }
        }
        self.contact_graph.retire(contact);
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
        self.contact_graph.insert(ga, gb, a, b);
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

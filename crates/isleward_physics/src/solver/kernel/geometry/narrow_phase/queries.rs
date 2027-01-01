// Adapted by Isleward from Rapier b0f27467, src/geometry/narrow_phase/queries.rs (Apache-2.0, see LICENSE-RAPIER).
use super::NarrowPhase;
use crate::solver::kernel::geometry::{
    ColliderHandle, ColliderSet, ContactData, ContactManifoldData, ContactPair,
};
use parry3d_f64::query::PersistentQueryDispatcher;

impl NarrowPhase {
    pub fn query_dispatcher(
        &self,
    ) -> &dyn PersistentQueryDispatcher<ContactManifoldData, ContactData> {
        &*self.query_dispatcher
    }

    pub fn contact_pairs(&self) -> impl Iterator<Item = &ContactPair> {
        self.contact_graph.edges.pairs().iter()
    }

    pub(crate) fn touching_pairs_with_ids<'a>(
        &'a self,
        colliders: &'a ColliderSet,
    ) -> impl Iterator<
        Item = (
            u32,
            Option<crate::solver::kernel::dynamics::RigidBodyHandle>,
            Option<crate::solver::kernel::dynamics::RigidBodyHandle>,
        ),
    > + 'a {
        self.contact_graph
            .edges
            .pairs()
            .iter()
            .enumerate()
            .filter_map(move |(edge_id, pair)| {
                if !pair.has_any_active_contact() {
                    return None;
                }
                let parent = |co: crate::solver::kernel::geometry::ColliderHandle| {
                    colliders.get(co).and_then(|c| c.parent.map(|p| p.handle))
                };
                Some((
                    edge_id as u32,
                    parent(pair.collider1),
                    parent(pair.collider2),
                ))
            })
    }

    pub(crate) fn contact_candidates_with(
        &self,
        collider: ColliderHandle,
    ) -> impl Iterator<Item = ColliderHandle> + '_ {
        self.graph_indices
            .get(collider.0)
            .into_iter()
            .flat_map(|id| {
                self.contact_graph
                    .edges
                    .links()
                    .interactions_with(id.contact_graph_index)
            })
            .map(move |(a, b, _)| if a == collider { b } else { a })
    }

    pub(crate) fn touching_edges_with(
        &self,
        collider: ColliderHandle,
    ) -> impl Iterator<Item = (u32, ColliderHandle)> + '_ {
        self.graph_indices
            .get(collider.0)
            .map(|id| id.contact_graph_index)
            .into_iter()
            .flat_map(move |id| self.contact_graph.edges.neighbors(id))
            .filter(|(_, pair)| pair.has_any_active_contact())
            .map(move |(edge, pair)| {
                let other = if pair.collider1 == collider {
                    pair.collider2
                } else {
                    pair.collider1
                };
                (edge, other)
            })
    }
}

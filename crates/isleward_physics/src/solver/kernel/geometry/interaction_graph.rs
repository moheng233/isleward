// Adapted by Isleward from Rapier b0f27467, src/geometry/interaction_graph.rs (Apache-2.0, see LICENSE-RAPIER).
use crate::solver::kernel::data::graph::{Direction, EdgeIndex, Graph, NodeIndex};

pub type ColliderGraphIndex = NodeIndex;
pub type RigidBodyGraphIndex = NodeIndex;
pub type TemporaryInteractionIndex = EdgeIndex;

#[derive(Clone, Debug)]
pub struct InteractionGraph<N, E> {
    pub(crate) graph: Graph<N, E>,
}

impl<N: Copy, E> Default for InteractionGraph<N, E> {
    fn default() -> Self {
        Self::new()
    }
}

impl<N: Copy, E> InteractionGraph<N, E> {
    pub fn new() -> Self {
        InteractionGraph {
            graph: Graph::with_capacity(10, 10),
        }
    }

    pub fn raw_graph(&self) -> &Graph<N, E> {
        &self.graph
    }

    pub(crate) fn invalid_graph_index() -> ColliderGraphIndex {
        ColliderGraphIndex::new(crate::solver::kernel::INVALID_U32)
    }

    pub(crate) fn is_graph_index_valid(index: ColliderGraphIndex) -> bool {
        index.index() != crate::solver::kernel::INVALID_USIZE
    }

    pub(crate) fn add_edge(
        &mut self,
        index1: ColliderGraphIndex,
        index2: ColliderGraphIndex,
        interaction: E,
    ) -> TemporaryInteractionIndex {
        self.graph.add_edge(index1, index2, interaction)
    }

    pub(crate) fn remove_edge(
        &mut self,
        index1: ColliderGraphIndex,
        index2: ColliderGraphIndex,
    ) -> Option<E> {
        let id = self.graph.find_edge(index1, index2)?;
        self.graph.remove_edge(id)
    }

    pub(crate) fn remove_edge_with(
        &mut self,
        index1: ColliderGraphIndex,
        index2: ColliderGraphIndex,
        on_remove: &mut dyn FnMut(TemporaryInteractionIndex),
    ) -> Option<E> {
        let id = self.graph.find_edge(index1, index2)?;
        self.graph.remove_edge_with(id, on_remove)
    }

    #[must_use = "The graph index of the collision object returned by this method has been changed to `id`."]
    pub(crate) fn remove_node(&mut self, id: ColliderGraphIndex) -> Option<N> {
        let _ = self.graph.remove_node(id);
        self.graph.node_weight(id).cloned()
    }

    pub(crate) fn remove_node_with(
        &mut self,
        id: ColliderGraphIndex,
        on_remove: &mut dyn FnMut(TemporaryInteractionIndex),
    ) -> Option<N> {
        let _ = self.graph.remove_node_with(id, on_remove);
        self.graph.node_weight(id).cloned()
    }

    pub fn interactions(&self) -> impl Iterator<Item = &E> {
        self.graph.raw_edges().iter().map(move |edge| &edge.weight)
    }

    #[profiling::function]
    pub fn interaction_pair(
        &self,
        id1: ColliderGraphIndex,
        id2: ColliderGraphIndex,
    ) -> Option<(N, N, &E)> {
        self.graph.find_edge(id1, id2).and_then(|edge| {
            let endpoints = self.graph.edge_endpoints(edge)?;
            let h1 = self.graph.node_weight(endpoints.0)?;
            let h2 = self.graph.node_weight(endpoints.1)?;
            let weight = self.graph.edge_weight(edge)?;
            Some((*h1, *h2, weight))
        })
    }

    pub fn interactions_between(
        &self,
        id1: ColliderGraphIndex,
        id2: ColliderGraphIndex,
    ) -> impl Iterator<Item = (N, N, &E)> {
        self.graph.edges_between(id1, id2).filter_map(move |edge| {
            let endpoints = self.graph.edge_endpoints(edge)?;
            let h1 = self.graph.node_weight(endpoints.0)?;
            let h2 = self.graph.node_weight(endpoints.1)?;
            let weight = self.graph.edge_weight(edge)?;
            Some((*h1, *h2, weight))
        })
    }

    #[profiling::function]
    pub fn interaction_pair_mut(
        &mut self,
        id1: ColliderGraphIndex,
        id2: ColliderGraphIndex,
    ) -> Option<(N, N, &mut E)> {
        let edge = self.graph.find_edge(id1, id2)?;
        let endpoints = self.graph.edge_endpoints(edge)?;
        let h1 = *self.graph.node_weight(endpoints.0)?;
        let h2 = *self.graph.node_weight(endpoints.1)?;
        let weight = self.graph.edge_weight_mut(edge)?;
        Some((h1, h2, weight))
    }

    pub fn interactions_with(&self, id: ColliderGraphIndex) -> impl Iterator<Item = (N, N, &E)> {
        self.graph.edges(id).map(move |e| {
            let endpoints = self.graph.edge_endpoints(e.id()).unwrap();
            (self.graph[endpoints.0], self.graph[endpoints.1], e.weight())
        })
    }

    pub fn index_interaction(&self, id: TemporaryInteractionIndex) -> Option<(N, N, &E)> {
        if let (Some(e), Some(endpoints)) =
            (self.graph.edge_weight(id), self.graph.edge_endpoints(id))
        {
            Some((self.graph[endpoints.0], self.graph[endpoints.1], e))
        } else {
            None
        }
    }

    pub fn for_each_attached_mut(
        &mut self,
        id: RigidBodyGraphIndex,
        mut visit: impl FnMut(N, N, &mut E),
    ) {
        for direction in [Direction::Incoming, Direction::Outgoing] {
            let mut next = self.graph.first_edge(id, direction);
            while let Some(edge) = next {
                next = self.graph.next_edge(edge, direction);
                let (a, b) = self.graph.edge_endpoints(edge).unwrap();
                visit(self.graph[a], self.graph[b], &mut self.graph[edge]);
            }
        }
    }
}

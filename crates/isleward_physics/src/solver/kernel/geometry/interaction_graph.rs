// Adapted by Isleward from Rapier b0f27467, src/geometry/interaction_graph.rs (Apache-2.0, see LICENSE-RAPIER).
use crate::solver::kernel::data::graph::{Direction, EdgeIndex, Graph, NodeIndex};
use crate::solver::kernel::geometry::ColliderHandle;
use parry3d_f64::utils::hashmap::HashMap;

pub type ColliderGraphIndex = NodeIndex;
pub type RigidBodyGraphIndex = NodeIndex;
pub type TemporaryInteractionIndex = EdgeIndex;

#[derive(Clone, Debug)]
pub struct InteractionGraph<N, E> {
    pub(crate) graph: Graph<N, E>,
    collider_pairs: HashMap<[NodeIndex; 2], EdgeIndex>,
    vacant_nodes: Vec<NodeIndex>,
}

// Collider pairs are unique, unlike joints. Keep node slots stable: swapping a
// shared floor into a vacant slot would visit the entire floor adjacency.
impl<E> InteractionGraph<ColliderHandle, E> {
    pub(super) fn collider_node(&mut self, index: &mut NodeIndex, handle: ColliderHandle) {
        if Self::is_graph_index_valid(*index) {
            debug_assert_eq!(self.graph[*index], handle);
            return;
        }
        *index = if let Some(id) = self.vacant_nodes.pop() {
            self.graph[id] = handle;
            id
        } else {
            self.graph.add_node(handle)
        };
    }

    pub(super) fn release_node(&mut self, index: NodeIndex) {
        if Self::is_graph_index_valid(index) {
            debug_assert!(self.incident(index).is_none());
            self.graph[index] = ColliderHandle::invalid();
            self.vacant_nodes.push(index);
        }
    }

    pub(super) fn incident(&self, index: NodeIndex) -> Option<EdgeIndex> {
        self.graph.edges(index).next().map(|edge| edge.id())
    }

    fn key(a: NodeIndex, b: NodeIndex) -> [NodeIndex; 2] {
        [a.min(b), a.max(b)]
    }

    pub(super) fn collider_edge(&self, a: NodeIndex, b: NodeIndex) -> Option<EdgeIndex> {
        self.collider_pairs.get(&Self::key(a, b)).copied()
    }

    pub(super) fn insert_pair(
        &mut self,
        a: NodeIndex,
        b: NodeIndex,
        make: impl FnOnce() -> E,
    ) -> bool {
        let mut added = false;
        self.collider_pairs
            .entry(Self::key(a, b))
            .or_insert_with(|| {
                added = true;
                self.graph.add_edge(a, b, make())
            });
        added
    }

    pub(super) fn remove_pair(&mut self, id: EdgeIndex) -> E {
        let (a, b) = self.graph.edge_endpoints(id).unwrap();
        let old = self.collider_pairs.remove(&Self::key(a, b));
        debug_assert_eq!(old, Some(id));
        let interaction = self.graph.remove_edge(id).unwrap();
        if let Some((a, b)) = self.graph.edge_endpoints(id) {
            *self.collider_pairs.get_mut(&Self::key(a, b)).unwrap() = id;
        }
        interaction
    }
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
            collider_pairs: HashMap::default(),
            vacant_nodes: Vec::new(),
        }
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

    #[must_use = "The graph index of the collision object returned by this method has been changed to `id`."]
    pub(crate) fn remove_node(&mut self, id: ColliderGraphIndex) -> Option<N> {
        let _ = self.graph.remove_node(id);
        self.graph.node_weight(id).cloned()
    }

    pub fn interactions(&self) -> impl Iterator<Item = &E> {
        self.graph.raw_edges().iter().map(move |edge| &edge.weight)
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

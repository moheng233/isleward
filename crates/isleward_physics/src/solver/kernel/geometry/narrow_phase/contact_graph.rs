use super::{ColliderGraphIndices, clear_pair_solver_color};
use crate::solver::kernel::dynamics::solver::solver_contact_graph::{GraphPos, SolverContactGraph};
use crate::solver::kernel::dynamics::{IslandManager, RigidBodyHandle};
use crate::solver::kernel::geometry::{
    ColliderGraphIndex, ColliderHandle, ColliderSet, ContactPair, InteractionGraph,
    TemporaryInteractionIndex,
};

pub(super) mod revisions;
use revisions::Revisions;

#[derive(Clone)]
pub(super) struct ContactGraph {
    pub(super) edges: ContactEdges,
    pub(super) solver: SolverContactGraph,
    pub(super) colors: Vec<u128>,
    pub(super) dirty: Vec<u32>,
    pub(super) active: Vec<RigidBodyHandle>,
    pub(super) ranks: Vec<u64>,
    pub(super) epoch: u32,
    pub(super) valid: bool,
    pub(super) forces: ForceEvents,
    retired: Vec<ContactPair>,
}

// 只有图的增删可以改变列长。密集边号只在下一次删边前稳定。
#[derive(Clone, Default)]
pub(super) struct ContactEdges {
    links: InteractionGraph<ColliderHandle, ()>,
    pairs: Vec<ContactPair>,
    hints: Vec<u16>,
    revisions: Revisions,
}

impl ContactEdges {
    pub(super) fn links(&self) -> &InteractionGraph<ColliderHandle, ()> {
        &self.links
    }

    pub(super) fn pairs(&self) -> &[ContactPair] {
        &self.pairs
    }

    pub(super) fn hints(&self) -> &[u16] {
        &self.hints
    }

    pub(super) fn columns_mut(&mut self) -> (&mut [ContactPair], &mut [u16]) {
        (&mut self.pairs, &mut self.hints)
    }

    pub(super) fn neighbors(
        &self,
        node: ColliderGraphIndex,
    ) -> impl Iterator<Item = (u32, &ContactPair)> {
        self.links.graph.edges(node).map(|e| {
            let index = e.id().index();
            (index as u32, &self.pairs[index])
        })
    }

    pub(super) fn neighbors_mut(
        &mut self,
        node: ColliderGraphIndex,
        mut visit: impl FnMut(u32, &mut ContactPair, &mut u16),
    ) {
        for e in self.links.graph.edges(node) {
            let index = e.id().index();
            visit(index as u32, &mut self.pairs[index], &mut self.hints[index]);
        }
    }
}

impl ContactGraph {
    pub(super) fn new() -> Self {
        Self {
            edges: ContactEdges::default(),
            solver: SolverContactGraph::new(),
            colors: Vec::new(),
            dirty: Vec::new(),
            active: Vec::new(),
            ranks: Vec::new(),
            epoch: 0,
            valid: false,
            forces: ForceEvents::default(),
            retired: Vec::new(),
        }
    }

    pub(super) fn insert(
        &mut self,
        ga: &mut ColliderGraphIndices,
        gb: &mut ColliderGraphIndices,
        a: ColliderHandle,
        b: ColliderHandle,
    ) {
        let edges = &mut self.edges;
        edges.links.collider_node(&mut ga.contact_graph_index, a);
        edges.links.collider_node(&mut gb.contact_graph_index, b);
        if !edges
            .links
            .insert_pair(ga.contact_graph_index, gb.contact_graph_index, || ())
        {
            return;
        }
        let pair = if let Some(mut retired) = self.retired.pop() {
            retired.reset_for_reuse(a, b);
            retired
        } else {
            ContactPair::new(a, b)
        };
        edges.pairs.push(pair);
        edges.hints.push(0);
        edges.revisions.insert(edges.links.graph.nodes.len());
        self.forces.positions.push(u32::MAX);
        self.check_lengths();
    }

    pub(super) fn release_node(&mut self, node: ColliderGraphIndex) {
        self.edges.revisions.release(node);
        self.edges.links.release_node(node);
    }

    pub(super) fn remove(
        &mut self,
        id: TemporaryInteractionIndex,
        islands: Option<&mut IslandManager>,
    ) -> ContactPair {
        let index = id.index();
        let edge = index as u32;
        let ContactEdges {
            links,
            pairs,
            hints,
            revisions,
        } = &mut self.edges;
        #[cfg(test)]
        super::solver_graph::count(|v| v.removed += 1);
        // 撤桶可能交换同一接触对的后续流形，必须先修回指再取下一项。
        if self.valid {
            for ordinal in 0..pairs[index].solver_manifolds().len() {
                let data = &mut pairs[index].solver_manifolds_mut()[ordinal].data;
                if data.graph_pos.is_some() {
                    let pos = core::mem::replace(&mut data.graph_pos, GraphPos::NONE);
                    Self::remove_and_fixup(&mut self.solver, pairs, pos);
                }
            }
        }
        if let Some(islands) = islands {
            islands.persistent.unlink_contact(edge);
            islands
                .persistent
                .contact_edge_removed(edge, pairs.len() as u32 - 1);
        }
        self.forces.remove(edge);
        self.forces.positions.swap_remove(index);
        hints.swap_remove(index);
        revisions.remove(index);
        links.remove_pair(id);
        let mut pair = pairs.swap_remove(index);
        clear_pair_solver_color(&mut self.colors, &mut pair);
        if let Some(moved) = pairs.get(index) {
            if self.valid {
                for m in moved.solver_manifolds() {
                    if m.data.graph_pos.is_some() {
                        self.solver.rewrite_edge(m.data.graph_pos, edge);
                    }
                }
            }
            let pos = self.forces.positions[index];
            if pos != u32::MAX {
                self.forces.subscriptions[pos as usize] = edge;
            }
        }
        self.check_lengths();
        pair
    }

    #[inline]
    pub(super) fn remove_and_fixup(
        graph: &mut SolverContactGraph,
        pairs: &mut [ContactPair],
        pos: GraphPos,
    ) {
        if let Some(moved) = graph.remove(pos) {
            let pair = &mut pairs[moved.edge as usize];
            pair.solver_manifolds_mut()[moved.manifold as usize]
                .data
                .graph_pos = pos;
        }
    }

    pub(super) fn retire(&mut self, mut pair: ContactPair) {
        if self.retired.len() < 2048 {
            pair.clear();
            self.retired.push(pair);
        }
    }

    fn check_lengths(&self) {
        let n = self.edges.links.graph.edges.len();
        debug_assert_eq!(self.edges.pairs.len(), n);
        debug_assert_eq!(self.edges.hints.len(), n);
        self.edges
            .revisions
            .check_lengths(self.edges.links.graph.nodes.len(), n);
        debug_assert_eq!(self.forces.positions.len(), n);
    }
}

#[derive(Clone, Default)]
pub(super) struct ForceEvents {
    subscriptions: Vec<u32>,
    positions: Vec<u32>,
}

impl ForceEvents {
    pub(super) fn reset(&mut self) {
        self.subscriptions.clear();
        self.positions.fill(u32::MAX);
    }

    pub(super) fn subscriptions(&self) -> &[u32] {
        &self.subscriptions
    }

    pub(super) fn position(&self, edge: usize) -> u32 {
        self.positions[edge]
    }

    pub(super) fn remove(&mut self, edge: u32) {
        let pos = core::mem::replace(&mut self.positions[edge as usize], u32::MAX);
        if pos == u32::MAX {
            return;
        }
        self.subscriptions.swap_remove(pos as usize);
        if let Some(&moved) = self.subscriptions.get(pos as usize) {
            self.positions[moved as usize] = pos;
        }
    }

    pub(super) fn reconcile(&mut self, colliders: &ColliderSet, edges: &ContactEdges, edge: u32) {
        #[cfg(test)]
        super::solver_graph::count(|v| v.force += 1);
        let index = edge as usize;
        let hint = edges.hints()[index];
        let selectable =
            hint & super::PAIR_HINT_DYN_BIT != 0 && hint & super::PAIR_HINT_COUNT_MASK != 0;
        let subscribed = selectable && {
            let pair = &edges.pairs()[index];
            [pair.collider1, pair.collider2].into_iter().any(|h| {
                colliders
                    .get(h)
                    .is_some_and(|co| co.effective_contact_force_event_threshold() < f64::MAX)
            })
        };
        if !subscribed {
            self.remove(edge);
        } else if self.positions[index] == u32::MAX {
            self.positions[index] = self.subscriptions.len() as u32;
            self.subscriptions.push(edge);
        }
    }
}

#[cfg(test)]
mod tests;

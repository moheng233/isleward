// Adapted by Isleward from Rapier b0f27467, src/geometry/narrow_phase/solver_graph.rs (Apache-2.0, see LICENSE-RAPIER).
use super::{NarrowPhase, PAIR_HINT_COUNT_MASK, PAIR_HINT_DYN_BIT};

use crate::solver::kernel::dynamics::solver::manifold_store::ManifoldStore;
use crate::solver::kernel::dynamics::solver::solver_contact_graph::{
    ContactRef, GraphPos, SolverContactGraph, bucket_id,
};
use crate::solver::kernel::dynamics::{IslandManager, RigidBodySet};
use crate::solver::kernel::geometry::{
    Collider, ColliderHandle, ColliderSet, ContactManifold, ContactPair, InteractionGraph,
    PairEventStatus, SolverFlags,
};
use crate::solver::kernel::math::Real;

use crate::solver::kernel::pipeline::EventHandler;

impl NarrowPhase {
    pub(crate) fn clear_asleep_pair_solver_hint_counts_of(&mut self, collider: ColliderHandle) {
        if let Some(gid) = self.graph_indices.get(collider.0) {
            if !InteractionGraph::<ColliderHandle, ContactPair>::is_graph_index_valid(
                gid.contact_graph_index,
            ) {
                return;
            }

            // Falling asleep drops these pairs from the selection and shifts the awake
            // set's solver-body indexing — neither goes through a full contact update,
            // so the persistent solver contact graph must be rebuilt next step.
            self.solver_graph_valid = false;

            let hints = &mut self.pair_solver_hints;
            let force_list = &mut self.force_event_pairs;
            let force_pos = &mut self.force_event_pos;
            for edge in self.contact_graph.graph.edges(gid.contact_graph_index) {
                if let Some(hint) = hints.get_mut(edge.id().index()) {
                    *hint &= PAIR_HINT_DYN_BIT;
                }
                // Count-cleared pairs leave the solver selection, so they
                // leave the force-event list too (no full contact update will
                // follow while both sides sleep).
                Self::force_event_remove(force_list, force_pos, edge.id().index() as u32);
            }
        }
    }

    fn rebuild_body_qualify_info(&mut self, islands: &IslandManager, bodies: &RigidBodySet) {
        let max_body_index = islands
            .active_bodies()
            .map(|h| h.into_raw_parts().0 as usize)
            .max()
            .map(|m| m + 1)
            .unwrap_or(0);
        self.body_qualify_info.clear();
        self.body_qualify_info.resize(max_body_index, u64::MAX);

        // Rebuilt on every sleep/wake epoch bump (every step on churn-heavy scenes):
        // the O(active bodies) scatter is worth parallelizing (distinct handles map
        // to distinct slots, so the writes are disjoint).

        {
            use rayon::prelude::*;
            let info_ptr =
                &crate::solver::kernel::utils::SyncPtr(self.body_qualify_info.as_mut_ptr());
            for slice in islands.active_body_slices() {
                slice.par_chunks(1024).for_each(|chunk| {
                    for handle in chunk {
                        if let Some(rb) = bodies.get(*handle) {
                            // SAFETY: active handles are distinct, so the slots are disjoint.
                            unsafe {
                                *info_ptr.add(handle.into_raw_parts().0 as usize) =
                                    ((rb.ids.active_set_id as u64) << 32)
                                        | rb.body_type.is_dynamic() as u64;
                            }
                        }
                    }
                });
            }
        }
    }

    #[inline]
    fn qualify_manifold_bqi(
        body_qualify_info: &[u64],
        manifold: &ContactManifold,
    ) -> Option<[u32; 2]> {
        let lookup = |h: Option<crate::solver::kernel::dynamics::RigidBodyHandle>| -> u64 {
            h.and_then(|h| {
                body_qualify_info
                    .get(h.into_raw_parts().0 as usize)
                    .copied()
            })
            .unwrap_or(u64::MAX)
        };
        let entry1 = lookup(manifold.data.rigid_body1);
        let entry2 = lookup(manifold.data.rigid_body2);
        let (info1, info2) = (entry1 as u32, entry2 as u32);
        let solver_body_ids = [(entry1 >> 32) as u32, (entry2 >> 32) as u32];
        let dynamic_awake1 = info1 != u32::MAX && (info1 & 1) != 0;
        let dynamic_awake2 = info2 != u32::MAX && (info2 & 1) != 0;
        if dynamic_awake1 || dynamic_awake2 {
            Some(solver_body_ids)
        } else {
            None
        }
    }

    pub(crate) fn maintain_solver_contact_graph(
        &mut self,
        islands: &IslandManager,
        bodies: &RigidBodySet,
        colliders: &ColliderSet,
    ) {
        let epoch = islands.active_set_epoch;
        let full_rebuild = !self.solver_graph_valid || epoch != self.solver_graph_epoch;

        // The body qualification table stays exact while the active set is unchanged: every
        // membership change bumps the island epoch or clears `solver_graph_valid` (both folded
        // into `full_rebuild`), so it rebuilds on exactly the solver graph's rebuild condition.
        if full_rebuild || self.body_qualify_info.is_empty() {
            self.rebuild_body_qualify_info(islands, bodies);
        }
        #[cfg(debug_assertions)]
        self.debug_validate_body_qualify_info(islands, bodies);

        let bqi = &self.body_qualify_info;
        let hints = &self.pair_solver_hints;
        let graph = &mut self.solver_contact_graph;
        let edges = &mut self.contact_graph.graph.edges;

        if full_rebuild {
            // Buckets are cleared, so every stored `graph_pos` is stale: reconcile in "fresh" mode
            // (insert the qualified, reset the rest, never trust a prior position). Large parallel scenes
            // rebuild with two rayon passes (count -> prefix-sum -> scatter): a serial walk on every epoch bump would dwarf the collection stage.
            {
                use crate::solver::kernel::dynamics::solver::solver_contact_graph::NUM_SOLVER_COLORS;
                use rayon::prelude::*;

                // Small enough that mid-size scenes (10-20k edges) split across every
                // worker, large enough that the per-chunk bucket-count vectors stay cheap.
                const CHUNK: usize = 1024;
                // Pass 1: per-chunk per-bucket counts (read-only).
                let counts: Vec<Vec<u32>> = edges
                    .par_chunks(CHUNK)
                    .enumerate()
                    .map(|(c, chunk)| {
                        let mut counts = std::vec![0u32; NUM_SOLVER_COLORS];
                        for (offset, entry) in chunk.iter().enumerate() {
                            let edge = c * CHUNK + offset;
                            let hint = hints.get(edge).copied().unwrap_or(0);
                            let pair = &entry.weight;
                            let mut color = pair.solver_color();
                            for manifold in pair.solver_manifolds() {
                                if let Some((selected, _)) =
                                    Self::desired_manifold(bqi, hint, &mut color, manifold)
                                {
                                    counts[bucket_id(selected) as usize] += 1;
                                }
                            }
                        }
                        counts
                    })
                    .collect();

                // Serial prefix sums: per-(chunk, bucket) write bases + final lens.
                let mut lens = std::vec![0u32; NUM_SOLVER_COLORS];
                let mut bases: Vec<Vec<u32>> = Vec::with_capacity(counts.len());
                for c in &counts {
                    let mut base = std::vec![0u32; NUM_SOLVER_COLORS];
                    for ((base, len), count) in base.iter_mut().zip(lens.iter_mut()).zip(c.iter()) {
                        *base = *len;
                        *len += *count;
                    }
                    bases.push(base);
                }

                let bucket_ptrs: Vec<crate::solver::kernel::utils::SyncPtr<ContactRef>> = graph
                    .resize_for_bulk_rebuild(&lens)
                    .into_iter()
                    .map(crate::solver::kernel::utils::SyncPtr)
                    .collect();
                let bucket_ptrs = &bucket_ptrs;

                // Pass 2: scatter the refs at their exact offsets and stamp the manifolds
                // (graph_pos, solver-body ids, color); layout identical to the serial walk's.
                edges
                    .par_chunks_mut(CHUNK)
                    .zip_eq(bases.into_par_iter())
                    .enumerate()
                    .for_each(|(c, (chunk, mut cursors))| {
                        for (offset, entry) in chunk.iter_mut().enumerate() {
                            let edge = c * CHUNK + offset;
                            let hint = hints.get(edge).copied().unwrap_or(0);
                            let pair = &mut entry.weight;
                            let mut next_color = pair.solver_color();
                            for (ordinal, manifold) in
                                pair.solver_manifolds_mut().iter_mut().enumerate()
                            {
                                match Self::desired_manifold(bqi, hint, &mut next_color, manifold) {
                                    Some((color, solver_body_ids)) => {
                                        let bucket = bucket_id(color);
                                        let local = cursors[bucket as usize];
                                        cursors[bucket as usize] += 1;
                                        // SAFETY: the count pass and scatter use identical selection;
                                        // prefix sums give each chunk disjoint slots in every bucket.
                                        unsafe {
                                            *bucket_ptrs[bucket as usize].add(local as usize) =
                                                ContactRef {
                                                    edge: edge as u32,
                                                    manifold: ordinal as u32,
                                                };
                                        }
                                        manifold.data.graph_pos = GraphPos::new(bucket, local);
                                        manifold.data.solver_body_ids = solver_body_ids;
                                        manifold.data.solver_color = color;
                                    }
                                    None => manifold.data.graph_pos = GraphPos::NONE,
                                }
                            }
                        }
                    });
            }

            self.solver_graph_epoch = epoch;
            self.solver_graph_valid = true;
            // `solver_graph_dirty` is intentionally NOT cleared: the force-event reconcile
            // below still needs this step's dirty edges, and the next contact update
            // clears the list at its start anyway.
        } else {
            let dirty = core::mem::take(&mut self.solver_graph_dirty);
            for &edge in &dirty {
                let hint = hints.get(edge as usize).copied().unwrap_or(0);
                Self::reconcile_pair(graph, edges, bqi, hint, edge);
            }
            self.solver_graph_dirty = dirty;
        }

        // Reconcile the persistent force-event pair list. Maintained incrementally through every
        // membership transition (dirty list, inline sleep/removal drops, flagged user changes), so
        // it needs no epoch full rebuilds — only a deserialized/degenerate state triggers the scan.
        {
            let force_list_was_valid = self.force_list_valid;
            self.force_list_valid = true;
            let num_edges = self.contact_graph.graph.edges.len();
            let list = &mut self.force_event_pairs;
            let pos = &mut self.force_event_pos;
            let hints = &self.pair_solver_hints;
            let edges = &self.contact_graph.graph.edges;
            if !force_list_was_valid {
                list.clear();
                pos.clear();
                pos.resize(num_edges, u32::MAX);
                for edge in 0..num_edges as u32 {
                    let hint = hints.get(edge as usize).copied().unwrap_or(0);
                    Self::reconcile_force_event_pair(list, pos, colliders, edges, hint, edge);
                }
            } else {
                if pos.len() < num_edges {
                    pos.resize(num_edges, u32::MAX);
                }
                for &edge in self
                    .solver_graph_dirty
                    .iter()
                    .chain(self.force_event_flagged.iter())
                {
                    let hint = hints.get(edge as usize).copied().unwrap_or(0);
                    Self::reconcile_force_event_pair(list, pos, colliders, edges, hint, edge);
                }
            }
            self.force_event_flagged.clear();
        }

        #[cfg(debug_assertions)]
        self.debug_validate_solver_graph(full_rebuild);
        #[cfg(debug_assertions)]
        self.debug_validate_force_event_pairs(colliders);
    }

    #[cfg(debug_assertions)]
    fn debug_validate_force_event_pairs(&self, colliders: &ColliderSet) {
        let edges = &self.contact_graph.graph.edges;
        debug_assert_eq!(self.force_event_pos.len(), edges.len());
        let mut expected: Vec<u32> = Vec::new();
        for (edge, hint) in self.pair_solver_hints.iter().enumerate() {
            let selectable = hint & PAIR_HINT_DYN_BIT != 0 && hint & PAIR_HINT_COUNT_MASK != 0;
            if !selectable {
                continue;
            }
            let pair = &edges[edge].weight;
            let threshold = |h: ColliderHandle| {
                colliders
                    .get(h)
                    .map(|co| co.effective_contact_force_event_threshold())
                    .unwrap_or(Real::MAX)
            };
            if threshold(pair.collider1).min(threshold(pair.collider2)) < Real::MAX {
                expected.push(edge as u32);
            }
        }
        let mut actual = self.force_event_pairs.clone();
        for (i, &edge) in self.force_event_pairs.iter().enumerate() {
            debug_assert_eq!(
                self.force_event_pos[edge as usize], i as u32,
                "force-event back-ref desync"
            );
        }
        expected.sort_unstable();
        actual.sort_unstable();
        debug_assert_eq!(actual, expected, "force-event pair list diverged");
    }

    fn force_event_remove(list: &mut Vec<u32>, pos: &mut [u32], edge: u32) {
        if let Some(cur) = pos.get(edge as usize).copied()
            && cur != u32::MAX
        {
            list.swap_remove(cur as usize);
            if (cur as usize) < list.len() {
                pos[list[cur as usize] as usize] = cur;
            }
            pos[edge as usize] = u32::MAX;
        }
    }

    fn reconcile_force_event_pair(
        list: &mut Vec<u32>,
        pos: &mut [u32],
        colliders: &ColliderSet,
        edges: &[crate::solver::kernel::data::graph::Edge<ContactPair>],
        hint: u16,
        edge: u32,
    ) {
        // A user-change-flagged edge id can go stale if a pair removal swapped edges after
        // the flagging; reconciling whatever pair lives there now is harmless (idempotent
        // true-up), and out-of-range ids are skipped.
        let Some(edge_ref) = edges.get(edge as usize) else {
            return;
        };
        let selectable = hint & PAIR_HINT_DYN_BIT != 0 && hint & PAIR_HINT_COUNT_MASK != 0;
        let want = selectable && {
            let pair = &edge_ref.weight;
            let threshold = |h: ColliderHandle| {
                colliders
                    .get(h)
                    .map(|co| co.effective_contact_force_event_threshold())
                    .unwrap_or(Real::MAX)
            };
            threshold(pair.collider1).min(threshold(pair.collider2)) < Real::MAX
        };
        let cur = pos[edge as usize];
        if want && cur == u32::MAX {
            pos[edge as usize] = list.len() as u32;
            list.push(edge);
        } else if !want && cur != u32::MAX {
            list.swap_remove(cur as usize);
            if (cur as usize) < list.len() {
                pos[list[cur as usize] as usize] = cur;
            }
            pos[edge as usize] = u32::MAX;
        }
    }

    pub(crate) fn emit_contact_force_events(
        &mut self,
        dt: Real,
        bodies: &RigidBodySet,
        colliders: &ColliderSet,
        events: &dyn EventHandler,
    ) {
        let inv_dt = crate::solver::kernel::utils::inv(dt);
        for i in 0..self.force_event_pairs.len() {
            let edge = self.force_event_pairs[i] as usize;
            let pair = &mut self.contact_graph.graph.edges[edge].weight;
            let threshold = |h| {
                colliders
                    .get(h)
                    .map(|co: &Collider| co.effective_contact_force_event_threshold())
                    .unwrap_or(Real::MAX)
            };
            let threshold = threshold(pair.collider1).min(threshold(pair.collider2));

            if threshold < Real::MAX {
                let total_magnitude = pair.total_impulse_magnitude() * inv_dt;

                // NOTE: the strict inequality is important here, so we don’t
                //       trigger an event if the force is 0.0 and the threshold is 0.0.
                if total_magnitude > threshold {
                    // The handler runs before the status update, so the event can read
                    // the previous step's status to derive `started`.
                    events.handle_contact_force_event(dt, bodies, colliders, pair, total_magnitude);
                    pair.event_status
                        .insert(PairEventStatus::INITIAL_FORCE_THRESHOLD_EVENT_EMITTED);
                } else {
                    pair.event_status
                        .remove(PairEventStatus::INITIAL_FORCE_THRESHOLD_EVENT_EMITTED);
                }
            }
        }
    }

    pub(crate) fn solver_data(&mut self) -> (&SolverContactGraph, ManifoldStore<'_>, &[u128]) {
        (
            &self.solver_contact_graph,
            ManifoldStore::new(&mut self.contact_graph.graph.edges),
            &self.body_solver_color_masks,
        )
    }

    #[inline]
    fn desired_manifold(
        bqi: &[u64],
        hint: u16,
        next_color: &mut u8,
        manifold: &ContactManifold,
    ) -> Option<(u8, [u32; 2])> {
        use crate::solver::kernel::geometry::contact_pair::{
            SOLVER_COLOR_OVERFLOW, SOLVER_COLOR_UNCOLORED,
        };

        // Honor the hint: it lags the raw awake state by design across sleep/wake transitions.
        if hint & PAIR_HINT_DYN_BIT == 0
            || hint & PAIR_HINT_COUNT_MASK == 0
            || !manifold
                .data
                .solver_flags
                .contains(SolverFlags::COMPUTE_RIGID_IMPULSES)
            || manifold.data.num_active_contacts() == 0
        {
            return None;
        }
        let ids = Self::qualify_manifold_bqi(bqi, manifold)?;
        // Only the first qualified manifold may use the pair's parallel color.
        let color = core::mem::replace(next_color, SOLVER_COLOR_OVERFLOW);
        Some((
            if color == SOLVER_COLOR_UNCOLORED {
                SOLVER_COLOR_OVERFLOW
            } else {
                color
            },
            ids,
        ))
    }

    fn reconcile_pair(
        graph: &mut SolverContactGraph,
        edges: &mut [crate::solver::kernel::data::graph::Edge<ContactPair>],
        bqi: &[u64],
        hint: u16,
        edge: u32,
    ) {
        let index = edge as usize;
        let pair = &edges[index].weight;
        let mut next_color = pair.solver_color();
        let num = pair.solver_manifolds().len();
        for ordinal in 0..num {
            // A swap-removal can move another manifold of this very pair. End the
            // borrow before fixup and read each position at its turn.
            let manifold = &mut edges[index].weight.solver_manifolds_mut()[ordinal];
            let desired = Self::desired_manifold(bqi, hint, &mut next_color, manifold);
            let current = manifold.data.graph_pos;
            let contact = ContactRef {
                edge,
                manifold: ordinal as u32,
            };
            match desired {
                Some((color, solver_body_ids)) => {
                    manifold.data.solver_body_ids = solver_body_ids;
                    manifold.data.solver_color = color;
                    if !current.is_some() || current.bucket() != bucket_id(color) {
                        if current.is_some() {
                            Self::remove_and_fixup(graph, edges, current);
                        }
                        let pos = graph.insert(color, contact);
                        edges[index].weight.solver_manifolds_mut()[ordinal]
                            .data
                            .graph_pos = pos;
                    }
                    // Same bucket: the position is still valid, nothing to do.
                }
                None => {
                    if current.is_some() {
                        manifold.data.graph_pos = GraphPos::NONE;
                        Self::remove_and_fixup(graph, edges, current);
                    }
                }
            }
        }
    }

    #[inline]
    pub(super) fn remove_and_fixup(
        graph: &mut SolverContactGraph,
        edges: &mut [crate::solver::kernel::data::graph::Edge<ContactPair>],
        pos: GraphPos,
    ) {
        if let Some(moved) = graph.remove(pos) {
            let pair = &mut edges[moved.edge as usize].weight;
            pair.solver_manifolds_mut()[moved.manifold as usize]
                .data
                .graph_pos = pos;
        }
    }

    #[cfg(debug_assertions)]
    fn debug_validate_body_qualify_info(&mut self, islands: &IslandManager, bodies: &RigidBodySet) {
        let cached = self.body_qualify_info.clone();
        self.rebuild_body_qualify_info(islands, bodies);
        debug_assert!(
            cached == self.body_qualify_info,
            "stale cached body qualification table"
        );
    }

    #[cfg(debug_assertions)]
    fn debug_validate_solver_graph(&self, full_rebuild: bool) {
        use crate::solver::kernel::geometry::contact_pair::{
            SOLVER_COLOR_OVERFLOW, SOLVER_COLOR_UNCOLORED,
        };

        let bqi = &self.body_qualify_info;
        let edges = &self.contact_graph.graph.edges;

        // Expected: what a from-scratch selection would emit, as
        // (edge << 32 | ordinal, color).
        let mut expected: Vec<(u64, u8)> = Vec::new();
        for (pair_id, hint) in self.pair_solver_hints.iter().enumerate() {
            let effective = if hint & PAIR_HINT_DYN_BIT != 0 {
                (hint & PAIR_HINT_COUNT_MASK) as usize
            } else {
                0
            };
            if effective == 0 {
                continue;
            }
            let pair = &edges[pair_id].weight;
            let pair_color = pair.solver_color();
            let mut first_of_pair = true;
            for (ordinal, manifold) in pair.solver_manifolds().iter().enumerate() {
                if !manifold
                    .data
                    .solver_flags
                    .contains(SolverFlags::COMPUTE_RIGID_IMPULSES)
                    || manifold.data.num_active_contacts() == 0
                {
                    continue;
                }
                if Self::qualify_manifold_bqi(bqi, manifold).is_none() {
                    continue;
                }
                let mut color = pair_color;
                if !first_of_pair || color == SOLVER_COLOR_UNCOLORED {
                    color = SOLVER_COLOR_OVERFLOW;
                }
                first_of_pair = false;
                expected.push((((pair_id as u64) << 32) | ordinal as u64, color));
            }
        }

        // Actual: what the persistent graph currently holds.
        let mut actual: Vec<(u64, u8)> = Vec::new();
        for (color, refs) in self.solver_contact_graph.buckets() {
            for c in refs {
                actual.push((((c.edge as u64) << 32) | c.manifold as u64, color));
            }
        }

        // A full rebuild must lay every bucket out in ascending (edge, manifold) order.
        // Prefix sums follow ascending chunks. The membership comparison below sorts
        // both sides, so it cannot detect a change to solve order. Incremental buckets
        // intentionally follow insertion and swap-removal history instead.
        if full_rebuild {
            let ordered = |refs: &[ContactRef]| {
                refs.windows(2)
                    .all(|w| (w[0].edge, w[0].manifold) < (w[1].edge, w[1].manifold))
            };
            for (color, refs) in self.solver_contact_graph.buckets() {
                debug_assert!(
                    ordered(refs),
                    "solver contact graph bucket {color} is not in ascending (edge, manifold) order after a full rebuild"
                );
            }
        }

        expected.sort_unstable();
        actual.sort_unstable();
        debug_assert_eq!(
            actual.len(),
            expected.len(),
            "solver contact graph size {} != selection size {} (full_rebuild={full_rebuild})",
            actual.len(),
            expected.len()
        );
        debug_assert!(
            actual == expected,
            "solver contact graph diverged from the from-scratch selection (full_rebuild={full_rebuild})"
        );
    }
}

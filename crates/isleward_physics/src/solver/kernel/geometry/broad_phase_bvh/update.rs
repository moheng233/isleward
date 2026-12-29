// Adapted by Isleward from Rapier b0f27467, src/geometry/broad_phase_bvh/update.rs (Apache-2.0, see LICENSE-RAPIER).
use super::{BroadPhaseBvh, EditedRoot};

use crate::solver::kernel::dynamics::{IntegrationParameters, RigidBodySet, RigidBodyType};
use crate::solver::kernel::geometry::Collider;
use crate::solver::kernel::geometry::{
    Aabb, BroadPhasePairEvent, ColliderChanges, ColliderHandle, ColliderPair, ColliderSet,
};
use crate::solver::kernel::math::Real;
use parry3d_f64::bounding_volume::BoundingVolume;
use parry3d_f64::partitioning::{Bvh, BvhLeafUpdateStatus, BvhNode, TraversalAction};

pub(super) fn visit_difference(
    tree: &Bvh,
    edit: &EditedRoot,
    after: bool,
    mut visit: impl FnMut(u32),
) {
    let (source, exclude) = if after {
        (edit.after, edit.before)
    } else {
        (edit.before, edit.after)
    };
    if exclude.contains(&source) {
        return;
    }
    let root = BvhNode::leaf(source, 0);
    #[cfg(test)]
    let mut counts = [0; 3];
    tree.traverse(|node| {
        #[cfg(test)]
        {
            counts[0] += 1;
            counts[1] += usize::from(node.is_leaf());
        }
        if !node.intersects(&root) {
            return TraversalAction::Prune;
        }
        // 两根同时改动时，交集仅部分落在差界内也要检查；不能只问另一根是否相交。
        let overlap = Aabb::new(node.mins().max(source.mins), node.maxs().min(source.maxs));
        if exclude.contains(&overlap) {
            return TraversalAction::Prune;
        }
        if let Some(slot) = node.leaf_data()
            && slot != edit.handle.into_raw_parts().0
        {
            #[cfg(test)]
            {
                counts[2] += 1;
            }
            if !after || node.is_changed() || !exclude.intersects(&node.aabb()) {
                visit(slot);
            }
        }
        TraversalAction::Continue
    });
    #[cfg(test)]
    super::LOCAL_VISITS.with(|cell| {
        let mut work = cell.get();
        let side = usize::from(after);
        work.difference_nodes[side] += counts[0];
        work.difference_leaves[side] += counts[1];
        work.difference_hits[side] += counts[2];
        cell.set(work);
    });
}

impl BroadPhaseBvh {
    pub(crate) fn set_edited_aabbs(
        &mut self,
        params: &IntegrationParameters,
        bodies: &RigidBodySet,
        colliders: &ColliderSet,
        roots: &[ColliderHandle],
    ) {
        if roots.is_empty() {
            return;
        }
        self.edited_roots.clear();
        let mut local = self.pending_set_aabb.is_empty() && !self.deferred_optimize_pending;
        for &handle in roots {
            let Some(co) = colliders.get(handle).filter(|co| co.is_enabled()) else {
                local = false;
                break;
            };
            let Some(node) = self.tree.leaf_node(handle.into_raw_parts().0) else {
                local = false;
                break;
            };
            let input = co.compute_broad_phase_aabb(params, bodies);
            let skin = self.change_detection_skin(params, &input);
            if !local
                || !co
                    .parent()
                    .and_then(|p| bodies.get(p))
                    .is_some_and(|rb| rb.is_fixed())
                || !input.mins.is_finite()
                || !input.maxs.is_finite()
                || skin <= 0.
            {
                local = false;
                break;
            }
            if !node.contains_aabb(&input) {
                self.edited_roots.push(EditedRoot {
                    handle,
                    input,
                    before: node.aabb(),
                    after: input.loosened(skin),
                });
            }
        }
        if !local {
            self.edited_roots.clear();
            for &handle in roots {
                if let Some(co) = colliders.get(handle).filter(|co| co.is_enabled()) {
                    self.set_aabb(params, handle, co.compute_broad_phase_aabb(params, bodies));
                }
            }
            return;
        }

        self.stale_pairs.clear();
        for edit in &self.edited_roots {
            visit_difference(&self.tree, edit, false, |slot| {
                if let Some((_, other)) = colliders.get_unknown_gen(slot) {
                    self.stale_pairs.push((edit.handle, other, true));
                }
            });
        }
        for index in 0..self.edited_roots.len() {
            let edit = &self.edited_roots[index];
            self.set_aabb(params, edit.handle, edit.input);
        }
    }

    fn edited_candidates(&self) -> Option<Vec<(u32, u32)>> {
        let mut candidate = None;
        let mut multiple = false;
        for edit in &self.edited_roots {
            let slot = edit.handle.into_raw_parts().0;
            visit_difference(&self.tree, edit, true, |other| {
                let key = (slot.min(other), slot.max(other));
                multiple |= candidate.replace(key).is_some_and(|old| old != key);
            });
            if multiple {
                // AddPair 顺序影响窄相边号；多个新增仍由原 BVTT 确定顺序。
                #[cfg(test)]
                super::LOCAL_VISITS.with(|cell| {
                    let mut work = cell.get();
                    work.ordered_fallbacks += 1;
                    cell.set(work);
                });
                return None;
            }
        }
        Some(candidate.into_iter().collect())
    }

    pub fn update(
        &mut self,
        params: &IntegrationParameters,
        colliders: &ColliderSet,
        bodies: &RigidBodySet,
        modified_colliders: &[ColliderHandle],
        removed_colliders: &[ColliderHandle],
        events: &mut Vec<BroadPhasePairEvent>,
    ) {
        self.frame_index = self.frame_index.overflowing_add(1).0;

        // If the previous update requested a deferred optimization but nothing ran it
        // (e.g. the broad-phase is driven without the physics pipeline), run it now.
        if self.deferred_optimize_pending {
            self.deferred_optimize_pending = false;
            super::run_bvh_optimize(&mut self.tree, &mut self.workspace);
        }

        let edited = !self.edited_roots.is_empty()
            && removed_colliders.is_empty()
            && modified_colliders.is_empty()
            && self.pending_set_aabb.len() == self.edited_roots.len()
            && self
                .pending_set_aabb
                .iter()
                .zip(&self.edited_roots)
                .all(|(&id, edit)| {
                    id == edit.handle
                        && colliders.contains(id)
                        && self
                            .tree
                            .leaf_node(id.into_raw_parts().0)
                            .is_some_and(|leaf| leaf.aabb() == edit.after)
                });
        if !edited {
            self.stale_pairs.clear();
        }
        // 同槽新代写入邻接前摘下旧表。窄相自行处理删体，旧边不发删除事件。
        for handle in removed_colliders {
            self.tree.remove(handle.into_raw_parts().0);
            if let Some(others) = self.pair_adjacency.remove(handle.0, Vec::new()) {
                self.stale_pairs
                    .extend(others.into_iter().map(|other| (*handle, other, false)));
            }
        }

        let first_pass = self.tree.is_empty();

        #[cfg(test)]
        let mut inserted = 0;

        self.updated_colliders.clear();
        self.curr_updated_leaves.clear();

        // Colliders updated through `set_aabb` since the last update already have an
        // up-to-date tree leaf, but must still be taken into account for change-flag
        // resolution and stale-pair detection.
        for handle in self.pending_set_aabb.drain(..) {
            if colliders.contains(handle) {
                self.updated_colliders.push(handle);
                self.curr_updated_leaves.push(handle.into_raw_parts().0);
            }
        }

        // Colliders whose pair-filter inputs may have flipped (re-parent, parent type,
        // collision groups) get their leaf removed and re-inserted as brand-new, so the
        // traversal re-reports every pair the filter suppressed before. Skipped for leaves
        // not in the tree yet.
        let mut forced_reinsertion = false;
        for handle in modified_colliders {
            if let Some(co) = colliders.get(*handle) {
                let leaf_index = handle.into_raw_parts().0;
                if co.is_enabled()
                    && co.changes.intersects(
                        ColliderChanges::PARENT
                            | ColliderChanges::PARENT_EFFECTIVE_DOMINANCE
                            | ColliderChanges::GROUPS,
                    )
                    && self.tree.leaf_node(leaf_index).is_some()
                {
                    self.tree.remove(leaf_index);
                    forced_reinsertion = true;
                }
            }
        }

        // The AABB (and margin) computation is the expensive part of the leaf-update
        // loop; precompute it in parallel and keep only the tree writes sequential.
        let mut update_workspace = core::mem::take(&mut self.update_workspace);
        update_workspace.clear();

        let compute_update = |modified: &ColliderHandle| -> Option<(ColliderHandle, Aabb, Real)> {
            let collider = colliders.get(*modified)?;
            // `PARENT_EFFECTIVE_DOMINANCE` and `GROUPS` are NF-only in general, but the
            // forced leaf-removal pre-pass above targets exactly these colliders: they
            // MUST be re-inserted here or their leaf would be lost.
            if !collider.is_enabled()
                || !(collider.changes.needs_broad_phase_update()
                    || collider.changes.intersects(
                        ColliderChanges::PARENT_EFFECTIVE_DOMINANCE | ColliderChanges::GROUPS,
                    ))
            {
                return None;
            }

            let aabb = collider.compute_broad_phase_aabb(params, bodies);
            // A non-finite AABB would corrupt the tree (NaN breaks the partitioning
            // invariants); skip it and let the pipeline's end-of-step quarantine handle it.
            if !(aabb.mins.is_finite() && aabb.maxs.is_finite()) {
                return None;
            }
            let change_detection_skin = self.change_detection_skin(params, &aabb);

            Some((*modified, aabb, change_detection_skin))
        };

        {
            // TODO(PERF): avoid the systematic Vec<Vec<_>> allocation?
            use rayon::prelude::*;
            let precomputed: Vec<Vec<_>> = modified_colliders
                .par_chunks(1024)
                .map(|chunk| chunk.iter().filter_map(compute_update).collect())
                .collect();
            update_workspace.extend(precomputed.into_iter().flatten());
        }

        // Small change volumes relocate moved leaves via SAH re-insertion (O(log n) per leaf):
        // tree quality maintains itself and the periodic O(tree) optimizer never runs — what keeps
        // huge mostly-static scenes free of multi-ms spikes. Bulk volumes keep O(1) in-place updates.
        let leaf_count = self.tree.leaf_count() as usize;
        let use_reinsert =
            self.reinsert_leaf_updates && update_workspace.len() * 16 < leaf_count && !first_pass;

        // In-place leaf updates apply in parallel; the change-flag bookkeeping
        // below stays sequential (it's a cheap push per *changed* leaf).

        let parallel_leaf_updates = !use_reinsert;

        if parallel_leaf_updates {
            self.update_batch_workspace.clear();
            self.update_batch_workspace.extend(
                update_workspace
                    .iter()
                    .map(|(handle, aabb, skin)| (*aabb, handle.into_raw_parts().0, *skin)),
            );
            self.tree.insert_or_update_batch_partially_parallel(
                &self.update_batch_workspace,
                &mut self.update_batch_statuses,
            );

            for ((modified, _, _), status) in update_workspace
                .iter()
                .zip(self.update_batch_statuses.iter())
            {
                let leaf_index = modified.into_raw_parts().0;
                match status {
                    BvhLeafUpdateStatus::Unchanged => {}
                    BvhLeafUpdateStatus::UpdatedInPlace | BvhLeafUpdateStatus::Inserted => {
                        #[cfg(test)]
                        {
                            inserted += usize::from(*status == BvhLeafUpdateStatus::Inserted);
                        }
                        if *status == BvhLeafUpdateStatus::UpdatedInPlace {
                            self.changes_since_optimize =
                                self.changes_since_optimize.saturating_add(1);
                        }
                        self.updated_colliders.push(*modified);
                        self.curr_updated_leaves.push(leaf_index);
                    }
                }
            }
        }

        let sequential_leaf_updates = !parallel_leaf_updates;

        #[allow(clippy::collapsible_if)]
        if sequential_leaf_updates {
            // Two passes, mirroring `insert_or_update_batch_partially_parallel`: every
            // existing leaf is updated before any structural insertion, so an insertion's
            // SAH descent (and the rotations it applies) sees all of this step's AABBs
            // rather than a half-updated tree. The batch path cannot interleave the two
            // (its updates run concurrently), so this one must not either — a step that
            // mixes moved colliders with newly added ones would otherwise build a
            // different tree here than it does there.
            let mut deferred_inserts: Vec<usize> = Vec::new();
            for (i, (modified, aabb, change_detection_skin)) in update_workspace.iter().enumerate()
            {
                let leaf_index = modified.into_raw_parts().0;
                // `..._if_present` reports a missing leaf through the lookup it already
                // performs, so deferring insertions costs no extra probe.
                let status = if use_reinsert {
                    self.tree.reinsert_or_update_if_present(
                        *aabb,
                        leaf_index,
                        *change_detection_skin,
                    )
                } else {
                    self.tree
                        .update_partially_if_present(*aabb, leaf_index, *change_detection_skin)
                };
                let Some(status) = status else {
                    deferred_inserts.push(i);
                    continue;
                };
                match status {
                    // New AABB still inside the leaf's fattened AABB: tree untouched. No
                    // refit needed, no new pairs possible (traversal only visits changed
                    // leaves), no pair invalidation (deletion requires a changed leaf).
                    BvhLeafUpdateStatus::Unchanged => {}
                    BvhLeafUpdateStatus::UpdatedInPlace | BvhLeafUpdateStatus::Inserted => {
                        // Only in-place updates degrade the tree quality
                        // (re-insertions self-optimize, fresh insertions pick their
                        // spot by SAH descent).
                        if !use_reinsert && status == BvhLeafUpdateStatus::UpdatedInPlace {
                            self.changes_since_optimize =
                                self.changes_since_optimize.saturating_add(1);
                        }
                        self.updated_colliders.push(*modified);
                        self.curr_updated_leaves.push(leaf_index);
                    }
                }
            }

            // Pass 2: the structural insertions, in `update_workspace` order. Fresh
            // insertions pick their spot by SAH descent, so they never count toward the
            // optimizer's debt, and their status is always `Inserted`.
            for i in deferred_inserts {
                let (modified, aabb, change_detection_skin) = &update_workspace[i];
                let leaf_index = modified.into_raw_parts().0;
                let status =
                    self.tree
                        .insert_or_update_partially(*aabb, leaf_index, *change_detection_skin);
                debug_assert_eq!(status, BvhLeafUpdateStatus::Inserted);
                #[cfg(test)]
                {
                    inserted += 1;
                }
                self.updated_colliders.push(*modified);
                self.curr_updated_leaves.push(leaf_index);
            }
        }

        self.update_workspace = update_workspace;

        // The incremental optimizer (and its O(tree) full refit) only runs when enough quality-degrading
        // changes accumulated: every frame under bulk volumes, every 8th for moderate, never for small
        // ones (SAH re-insertion accrues no debt — mostly-static scenes stay O(moving set)).
        let num_updated = self.updated_colliders.len();
        // Hysteresis for the re-insertion regime: `set_aabb` calls arriving before
        // the next `update` need the decision upfront, so it is based on this
        // step's change volume.
        self.reinsert_leaf_updates = num_updated * 16 < self.tree.leaf_count() as usize;
        self.changes_since_optimize = self
            .changes_since_optimize
            .saturating_add(removed_colliders.len() as u32);
        let run_optimizer = self.changes_since_optimize > 0
            && (num_updated * 16 >= leaf_count
                || (self.frame_index % 8 == 0
                    && self.changes_since_optimize as usize * 64 >= leaf_count));

        // The optimizer is quality-only: defer it (plus its flag-preserving refit) to overlap the narrow
        // phase and solver; inline only when a full refit is needed anyway. Insertions need
        // NO full refit (`Bvh` maintains ancestor AABBs/counts; `refit_partial` resolves their flags — vital for huge mostly-static scenes); removals do (flag raw-merge into ancestors + orphaned wide nodes).
        let must_full_refit = first_pass || !removed_colliders.is_empty() || forced_reinsertion;
        let defer_optimize = run_optimizer && !must_full_refit;

        if run_optimizer {
            // The deferred pass is scheduled to run before the next update, so both
            // cases leave the tree freshly optimized.
            self.changes_since_optimize = 0;
        }

        if run_optimizer && !defer_optimize {
            self.tree.optimize_incremental(&mut self.workspace);
        }

        // NOTE: refit runs after optimization (skips internal-node updates there; allows the depth-first
        // cache-friendly reorder). Full refit is O(node count); with only leaf updates/insertions/relocations,
        // a partial refit visits just the ancestors of BOTH frames' changed leaves (flag clearing) — serial, so full is cheaper when most leaves changed.
        let partial_refit_too_expensive =
            (num_updated + self.prev_updated_leaves.len()) * 16 >= self.tree.leaf_count() as usize;
        let full_refit =
            must_full_refit || (run_optimizer && !defer_optimize) || partial_refit_too_expensive;
        #[cfg(test)]
        let refit_inputs = if full_refit {
            self.tree.leaf_count() as usize
        } else {
            self.prev_updated_leaves.len() + self.curr_updated_leaves.len()
        };
        if full_refit {
            self.tree.refit_parallel(&mut self.workspace);
        } else {
            self.tree
                .refit_partial(&self.prev_updated_leaves, &self.curr_updated_leaves);
        }
        core::mem::swap(&mut self.prev_updated_leaves, &mut self.curr_updated_leaves);

        self.deferred_optimize_pending |= defer_optimize;

        // The tree walk dominates the pair traversal, so walk it in parallel when there are
        // threads for it — parry pins the parallel walk to the sequential walk's exact pair
        // order — then pre-filter the reported pairs with read-only map probes so the
        // sequential tail only pays for genuinely new pairs.
        //
        // The probe is read-only in every build. The alternative (a sequential collector
        // updating each visited pair's timestamp, so stale-pair detection could skip it
        // with an integer compare) cannot run concurrently, and its map writes are part of
        // the serialized broad-phase state: keeping it would make the two builds' snapshots
        // differ even on an identical simulation.

        let candidates = if edited {
            self.stale_pairs.retain(|(a, b, _)| {
                let left = self.tree.leaf_node(a.into_raw_parts().0).unwrap();
                let right = self.tree.leaf_node(b.into_raw_parts().0).unwrap();
                !left.intersects(right)
            });
            self.edited_candidates()
        } else {
            None
        }
        .unwrap_or_else(|| {
            self.tree
                .traverse_bvtt_single_tree_parallel::<{ Self::CHANGE_DETECTION_ENABLED }>()
        });
        self.edited_roots.clear();

        {
            let filter_new =
                |&(co1, co2): &(u32, u32)| -> Option<(ColliderHandle, ColliderHandle)> {
                    debug_assert_ne!(co1, co2);
                    let (mut collider1, mut handle1) = colliders.get_unknown_gen(co1)?;
                    let (mut collider2, mut handle2) = colliders.get_unknown_gen(co2)?;

                    if co1 > co2 {
                        core::mem::swap(&mut handle1, &mut handle2);
                        core::mem::swap(&mut collider1, &mut collider2);
                    }

                    // Same-parent colliders never collide; keeping their pairs out of the
                    // pair map and contact graph keeps bodies with many mutually-overlapping
                    // colliders from flooding the narrow phase (issue #970). Reparenting
                    // re-discovers via the forced re-insertion pre-pass (`PARENT` above),
                    // and the narrow phase's own per-update same-parent check handles pairs
                    // whose colliders become same-parent after creation.
                    if let (Some(p1), Some(p2)) = (&collider1.parent, &collider2.parent)
                        && p1.handle == p2.handle
                    {
                        return None;
                    }

                    if self.pairs.contains_key(&(handle1, handle2)) {
                        return None;
                    }

                    let rb_type = |co: &Collider| {
                        co.parent
                            .and_then(|p| bodies.get(p.handle))
                            .map(|rb| rb.body_type)
                            .unwrap_or(RigidBodyType::Fixed)
                    };
                    let rb_type1 = rb_type(collider1);
                    let rb_type2 = rb_type(collider2);

                    if !collider1
                        .flags
                        .active_collision_types
                        .test(rb_type1, rb_type2)
                        && !collider2
                            .flags
                            .active_collision_types
                            .test(rb_type1, rb_type2)
                    {
                        return None;
                    }

                    Some((handle1, handle2))
                };

            // rayon's ordered collect keeps the new pairs in traversal order, so the pair
            // set, adjacency lists and emitted events stay deterministic — and identical to
            // the sequential filter below.
            // TODO(perf): avoid systematic `Vec` allocation.

            let new_pairs: Vec<(ColliderHandle, ColliderHandle)> = {
                use rayon::prelude::*;
                candidates
                    .par_chunks(512)
                    .flat_map_iter(|chunk| chunk.iter().filter_map(filter_new))
                    .collect()
            };

            for (handle1, handle2) in new_pairs {
                let (left, right) =
                    self.pair_adjacency
                        .ensure_pair_exists(handle1.0, handle2.0, Vec::new());
                let positions = [left.len(), right.len()]
                    .map(|len| u32::try_from(len).expect("宽相邻接位置溢出"));
                let prev = self.pairs.insert((handle1, handle2), positions);
                debug_assert!(prev.is_none());
                left.push(handle2);
                right.push(handle1);
                events.push(BroadPhasePairEvent::AddPair(ColliderPair::new(
                    handle1, handle2,
                )));
            }
        }

        /*
         *
         * Stale pairs handling (+ pairs removed events).
         *
         */
        // TODO(refactor): looks more complex than it could be.

        // Find outdated entries. A pair can only stop overlapping if one of its colliders
        // changed in the tree, so only pairs adjacent to updated/removed colliders are
        // checked. (A linear scan of the whole pair map used to be the fallback when most
        // colliders moved, but it was only worth it thanks to a per-pair timestamp
        // updated by the sequential pair collector: a map write the parallel collector
        // cannot do, and part of the serialized broad-phase state. One scan for every
        // build is both simpler and what the parallel build already did.)
        // Adjacency scan: pure read-only lookups, stale candidates flattened in `updated_colliders`
        // order (deterministic). No map probe: adjacency membership implies map membership, and the
        // sequential application tolerates duplicates via `pairs.remove`. No timestamp fast-path —
        // the tree's geometry is the only input, which is what lets it run concurrently.
        // Each pair sits in both its colliders' adjacency lists, so a pair whose two
        // sides both moved would be examined twice — the common case in a dense scene,
        // and the work the old timestamp fast-path used to hide. Visit those from the
        // lower-index side only. Pairs with one static side keep being visited from their
        // moving side. (Duplicates were harmless — the application loop dedups through
        // `pairs.remove` — so dropping them changes no result.)
        let scan_roots = if edited {
            &[][..]
        } else {
            self.updated_colliders.as_slice()
        };
        self.updated_mask.clear();
        self.updated_mask.resize(
            scan_roots
                .iter()
                .map(|h| h.into_raw_parts().0 as usize + 1)
                .max()
                .unwrap_or(0),
            false,
        );
        for handle in scan_roots {
            self.updated_mask[handle.into_raw_parts().0 as usize] = true;
        }

        #[cfg(test)]
        let adjacency = std::sync::atomic::AtomicUsize::new(0);
        {
            let tree = &self.tree;
            let pair_adjacency = &self.pair_adjacency;
            let updated_mask = &self.updated_mask;
            let scan =
                |handle: &ColliderHandle, out: &mut Vec<(ColliderHandle, ColliderHandle, bool)>| {
                    let Some(others) = pair_adjacency.get(handle.0) else {
                        return;
                    };
                    #[cfg(test)]
                    adjacency.fetch_add(others.len(), std::sync::atomic::Ordering::Relaxed);

                    // Fetched once for the whole adjacency list: the per-pair lookups
                    // are random accesses into the node array, and half of them are this
                    // same leaf. Both tests below are symmetric, so pulling one side out
                    // does not change the outcome.
                    let node_self = tree.leaf_node(handle.into_raw_parts().0);

                    let self_index = handle.into_raw_parts().0;

                    for other in others {
                        let other_index = other.into_raw_parts().0;
                        if self_index > other_index
                            && updated_mask
                                .get(other_index as usize)
                                .copied()
                                .unwrap_or(false)
                        {
                            // Both sides moved: this pair is visited from `other`.
                            continue;
                        }

                        let (h0, h1) = if self_index > other_index {
                            (*other, *handle)
                        } else {
                            (*handle, *other)
                        };

                        let Some(node0) = node_self else {
                            out.push((h0, h1, false));
                            continue;
                        };
                        let Some(node1) = tree.leaf_node(other_index) else {
                            out.push((h0, h1, false));
                            continue;
                        };

                        if (!Self::CHANGE_DETECTION_ENABLED
                            || node0.is_changed()
                            || node1.is_changed())
                            && !node0.intersects(node1)
                        {
                            out.push((h0, h1, true));
                        }
                    }
                };

            // rayon's ordered `par_extend` appends the chunks in order, so the flattened
            // result matches the sequential scan below element for element.

            {
                use rayon::prelude::*;
                let mut stale_pairs = core::mem::take(&mut self.stale_pairs);
                stale_pairs.par_extend(scan_roots.par_chunks(256).flat_map_iter(|chunk| {
                    // TODO(perf): avoid these Vec allocations?
                    let mut out = Vec::new();
                    for handle in chunk {
                        scan(handle, &mut out);
                    }
                    out
                }));
                self.stale_pairs = stale_pairs;
            }
        }
        #[cfg(test)]
        super::LOCAL_VISITS.with(|cell| {
            let mut work = cell.get();
            work.full_refits += usize::from(full_refit);
            work.partial_refits += usize::from(!full_refit);
            work.refit_inputs += refit_inputs;
            work.previous_inputs += self.curr_updated_leaves.len();
            work.deferred_refits += usize::from(defer_optimize);
            work.inserted += inserted;
            work.edit_batches += usize::from(edited);
            work.root_updates += num_updated;
            work.root_candidates += candidates.len();
            work.adjacency += adjacency.into_inner();
            cell.set(work);
        });

        // Canonical order: which detection variant ran (and its iteration order —
        // hash-map order for the full scan) must not leak into the `DeletePair`
        // sequence, which decides contact-graph edge-id reuse.
        self.stale_pairs
            .sort_unstable_by_key(|&(h0, h1, emit_event)| {
                let a = h0.into_raw_parts().0;
                let b = h1.into_raw_parts().0;
                (a.min(b), a.max(b), emit_event)
            });

        for i in 0..self.stale_pairs.len() {
            let (h0, h1, emit_event) = self.stale_pairs[i];
            let (h0, h1) = if h0.into_raw_parts().0 > h1.into_raw_parts().0 {
                (h1, h0)
            } else {
                (h0, h1)
            };

            // The `remove` check also deduplicates: the same pair can be pushed twice
            // if both its colliders changed this frame.
            let Some([left, right]) =
                crate::solver::kernel::utils::hashmap_remove(&mut self.pairs, &(h0, h1))
            else {
                continue;
            };
            self.unlink_endpoint(h0, h1, left);
            self.unlink_endpoint(h1, h0, right);
            if emit_event {
                events.push(BroadPhasePairEvent::DeletePair(ColliderPair::new(h0, h1)));
            }
        }
    }

    fn unlink_endpoint(&mut self, owner: ColliderHandle, other: ColliderHandle, position: u32) {
        let Some(neighbors) = self.pair_adjacency.get_mut(owner.0) else {
            return;
        };
        let index = usize::try_from(position).expect("宽相邻接位置超出地址范围");
        #[cfg(test)]
        {
            self.adjacency_probes += 1;
        }
        let removed = neighbors.swap_remove(index);
        debug_assert_eq!(removed, other);
        let Some(&moved) = neighbors.get(index) else {
            return;
        };
        let (key, side) = if owner.0 < moved.0 {
            ((owner, moved), 0)
        } else {
            ((moved, owner), 1)
        };
        #[cfg(test)]
        {
            self.adjacency_probes += 1;
            self.backfill_probes += 1;
        }
        self.pairs.get_mut(&key).expect("换入邻接缺少宽相对")[side] = position;
    }
}

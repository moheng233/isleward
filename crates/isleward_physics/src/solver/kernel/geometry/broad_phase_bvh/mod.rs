// Adapted by Isleward from Rapier b0f27467, src/geometry/broad_phase_bvh/mod.rs (Apache-2.0, see LICENSE-RAPIER).
use crate::solver::kernel::data::Coarena;
use crate::solver::kernel::dynamics::IntegrationParameters;
use crate::solver::kernel::geometry::{Aabb, ColliderHandle};
use crate::solver::kernel::math::Real;
use parry3d_f64::partitioning::{Bvh, BvhLeafUpdateStatus, BvhWorkspace};
use parry3d_f64::utils::hashmap::HashMap;

mod update;

#[cfg(test)]
mod tests;

#[derive(Default, Clone)]
pub struct BroadPhaseBvh {
    pub(crate) tree: Bvh,

    workspace: BvhWorkspace,

    pairs: HashMap<(ColliderHandle, ColliderHandle), [u32; 2]>,
    pair_adjacency: Coarena<Vec<ColliderHandle>>,
    #[cfg(test)]
    adjacency_probes: usize,
    #[cfg(test)]
    backfill_probes: usize,

    updated_colliders: Vec<ColliderHandle>,

    updated_mask: Vec<bool>,

    stale_pairs: Vec<(ColliderHandle, ColliderHandle, bool)>,
    prev_updated_leaves: Vec<u32>,

    curr_updated_leaves: Vec<u32>,
    pending_set_aabb: Vec<ColliderHandle>,
    changes_since_optimize: u32,
    reinsert_leaf_updates: bool,

    update_workspace: Vec<(ColliderHandle, Aabb, Real)>,

    update_batch_workspace: Vec<(Aabb, u32, Real)>,

    update_batch_statuses: Vec<BvhLeafUpdateStatus>,
    frame_index: u32,

    pub adaptive_change_detection_margin: bool,

    deferred_optimize_pending: bool,
}

pub(crate) fn run_bvh_optimize(tree: &mut Bvh, workspace: &mut BvhWorkspace) {
    tree.optimize_incremental(workspace);
    // Flag-preserving refit: the change-detection flags were already resolved by
    // the partial refit that ran before this step's pair traversal, and the next
    // step's traversal must see them untouched.

    tree.refit_without_resolve_parallel(workspace);
}

pub(crate) struct DeferredBvhOptimize {
    tree: Bvh,
    workspace: BvhWorkspace,
}

impl DeferredBvhOptimize {
    pub(crate) fn run(&mut self) {
        run_bvh_optimize(&mut self.tree, &mut self.workspace);
    }
}

impl BroadPhaseBvh {
    const CHANGE_DETECTION_ENABLED: bool = true;
    // Fraction of the length unit each tree leaf is fattened by (movement within the skin
    // leaves tree and pairs untouched; pairs appear up to `2 * factor` early). 0.04 keeps
    // broad-phase cost low without a measurable narrow-phase hit.
    const CHANGE_DETECTION_FACTOR: Real = 4.0e-2;
    const ADAPTIVE_CHANGE_DETECTION_CAP: Real = 0.25;

    fn change_detection_skin(&self, params: &IntegrationParameters, aabb: &Aabb) -> Real {
        if !Self::CHANGE_DETECTION_ENABLED {
            0.0
        } else if self.adaptive_change_detection_margin {
            let min_extent = aabb.extents().min_element();
            (min_extent * 0.125).clamp(
                Self::CHANGE_DETECTION_FACTOR * params.length_unit,
                Self::ADAPTIVE_CHANGE_DETECTION_CAP * params.length_unit,
            )
        } else {
            Self::CHANGE_DETECTION_FACTOR * params.length_unit
        }
    }

    pub(crate) fn take_deferred_optimize(&mut self) -> Option<DeferredBvhOptimize> {
        self.deferred_optimize_pending.then(|| {
            self.deferred_optimize_pending = false;
            DeferredBvhOptimize {
                tree: core::mem::replace(&mut self.tree, Bvh::new()),
                workspace: core::mem::take(&mut self.workspace),
            }
        })
    }

    pub(crate) fn finish_deferred_optimize(&mut self, task: DeferredBvhOptimize) {
        self.tree = task.tree;
        self.workspace = task.workspace;
    }

    pub fn set_aabb(&mut self, params: &IntegrationParameters, handle: ColliderHandle, aabb: Aabb) {
        let change_detection_skin = self.change_detection_skin(params, &aabb);
        let leaf_index = handle.into_raw_parts().0;
        // Same regime split as the `update` loop: small change volumes relocate
        // moved leaves through self-optimizing SAH re-insertion, bulk volumes use
        // in-place updates (and count toward the periodic optimizer).
        let status = if self.reinsert_leaf_updates {
            self.tree.reinsert_or_update_with_change_detection(
                aabb,
                leaf_index,
                change_detection_skin,
            )
        } else {
            self.tree
                .insert_with_change_detection(aabb, leaf_index, change_detection_skin)
        };
        match status {
            // The new AABB stayed within the leaf's fattened AABB: the tree was left
            // untouched, so the next `update` has nothing to refit or re-check for
            // this collider.
            BvhLeafUpdateStatus::Unchanged => {}
            BvhLeafUpdateStatus::UpdatedInPlace | BvhLeafUpdateStatus::Inserted => {
                if !self.reinsert_leaf_updates && status == BvhLeafUpdateStatus::UpdatedInPlace {
                    self.changes_since_optimize = self.changes_since_optimize.saturating_add(1);
                }
                self.pending_set_aabb.push(handle);
            }
        }
    }
}

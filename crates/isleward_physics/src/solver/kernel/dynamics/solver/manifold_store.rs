// Adapted by Isleward from Rapier b0f27467, src/dynamics/solver/manifold_store.rs (Apache-2.0, see LICENSE-RAPIER).
use crate::solver::kernel::data::graph::Edge;
use crate::solver::kernel::dynamics::solver::solver_contact_graph::ContactRef;
use crate::solver::kernel::geometry::{ContactManifold, ContactPair};
use crate::solver::kernel::utils::prefetch_read;

pub(crate) struct ManifoldStore<'a> {
    edges: &'a [Edge<ContactPair>],
}

impl<'a> ManifoldStore<'a> {
    pub(crate) fn new(edges: &'a mut [Edge<ContactPair>]) -> Self {
        Self { edges }
    }

    #[inline]
    fn slot(&self, r: ContactRef) -> *mut ContactManifold {
        self.edges[r.edge as usize]
            .weight
            .contacts
            .solver_slot(r.manifold)
    }

    #[inline]
    pub(crate) fn get(&self, r: ContactRef) -> &ContactManifold {
        // SAFETY: the mutable edge borrow pins the buffers. Writeback starts
        // after all read phases have finished.
        unsafe { &*self.slot(r) }
    }

    #[inline]
    pub(crate) fn prefetch_pair(&self, r: ContactRef) {
        if !r.is_padding() {
            prefetch_read::<0, _>(&self.edges[r.edge as usize].weight);
        }
    }

    #[inline]
    pub(crate) fn prefetch_manifold(&self, r: ContactRef) {
        if !r.is_padding() {
            prefetch_read::<4, _>(self.slot(r));
        }
    }

    // SAFETY: the caller exclusively owns this (edge, ordinal) until the borrow ends.
    #[inline]
    #[allow(clippy::mut_from_ref)]
    pub(crate) unsafe fn get_mut(&self, r: ContactRef) -> &mut ContactManifold {
        unsafe { &mut *self.slot(r) }
    }
}

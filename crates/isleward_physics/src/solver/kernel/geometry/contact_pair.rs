// Adapted by Isleward from Rapier b0f27467, src/geometry/contact_pair.rs (Apache-2.0, see LICENSE-RAPIER).
use super::{
    CollisionEvent,
    persistence::{Publication, Seed, SolvedSite, plain_key},
};
use crate::geometry::{
    boundary::View,
    contact::{Exclusion, RowKey},
};

use crate::solver::kernel::dynamics::{RigidBodyHandle, RigidBodySet};
use crate::solver::kernel::geometry::CollisionEventFlags;
use crate::solver::kernel::geometry::{ColliderHandle, ColliderSet, Contact, ContactManifold};
use crate::solver::kernel::math::{Pose, Real, TangentImpulse, Vector};
use crate::solver::kernel::pipeline::EventHandler;
use crate::solver::kernel::utils::ScalarType;
use crate::solver::kernel::utils::SolverBlock;
use core::cell::UnsafeCell;
use parry3d_f64::math::{SIMD_WIDTH, SimdReal};
use parry3d_f64::query::ContactManifoldsWorkspace;

bitflags::bitflags! {

    #[derive(Copy, Clone, PartialEq, Eq, Debug)]
    pub struct SolverFlags: u32 {
        const COMPUTE_RIGID_IMPULSES = 0b001;
        const PREDICTED_SUPPORT = 0b010;
        const DRIVEN_CONTACT = 0b100;
        const STICKING = 0b1000;
    }
}

impl Default for SolverFlags {
    fn default() -> Self {
        SolverFlags::COMPUTE_RIGID_IMPULSES
    }
}

bitflags::bitflags! {

    #[derive(Copy, Clone, PartialEq, Eq, Debug, Default)]
    pub(crate) struct PairEventStatus: u8 {
        const START_EVENT_EMITTED = 0b01;
        const INITIAL_FORCE_THRESHOLD_EVENT_EMITTED = 0b10;
    }
}

#[cfg(feature = "avbd")]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct ContactMemory {
    pub penalty: Vector,
}

#[derive(Copy, Clone, Debug)]
pub struct ContactData {
    #[cfg(feature = "avbd")]
    pub(crate) memory: ContactMemory,
    pub loaded: bool,
    pub impulse: Real,
    pub tangent_impulse: TangentImpulse<Real>,
    pub warmstart_impulse: Real,
    pub warmstart_tangent_impulse: TangentImpulse<Real>,

    pub warmstart_tangent_world: Vector,

    pub solver_dp1: Vector,

    pub solver_dp2: Vector,
    pub stick_offset: Vector,
}

impl Default for ContactData {
    fn default() -> Self {
        Self {
            #[cfg(feature = "avbd")]
            memory: ContactMemory::default(),
            loaded: false,
            impulse: 0.0,
            tangent_impulse: nalgebra::zero(),
            warmstart_impulse: 0.0,
            warmstart_tangent_impulse: nalgebra::zero(),

            warmstart_tangent_world: Vector::ZERO,
            solver_dp1: Vector::ZERO,
            solver_dp2: Vector::ZERO,
            stick_offset: Vector::ZERO,
        }
    }
}

impl ContactData {
    pub(crate) fn refresh_history(&mut self) -> bool {
        let seed = Seed::from_solved(self);
        self.install(seed);
        seed.loaded
    }

    pub(super) fn install(&mut self, seed: Seed) {
        *self = Self {
            solver_dp1: self.solver_dp1,
            solver_dp2: self.solver_dp2,
            ..seed.contact_data()
        };
    }
}

#[derive(Copy, Clone, Debug)]
pub struct IntersectionPair {
    pub intersecting: bool,
    pub(crate) start_event_emitted: bool,
}

impl IntersectionPair {
    pub(crate) fn new() -> Self {
        Self {
            intersecting: false,
            start_event_emitted: false,
        }
    }

    pub(crate) fn emit_start_event(
        &mut self,
        bodies: &RigidBodySet,
        colliders: &ColliderSet,
        collider1: ColliderHandle,
        collider2: ColliderHandle,
        events: &dyn EventHandler,
    ) {
        self.start_event_emitted = true;
        events.handle_collision_event(
            bodies,
            colliders,
            CollisionEvent::Started(collider1, collider2, CollisionEventFlags::SENSOR),
            None,
        );
    }

    pub(crate) fn emit_stop_event(
        &mut self,
        bodies: &RigidBodySet,
        colliders: &ColliderSet,
        collider1: ColliderHandle,
        collider2: ColliderHandle,
        events: &dyn EventHandler,
    ) {
        self.start_event_emitted = false;
        events.handle_collision_event(
            bodies,
            colliders,
            CollisionEvent::Stopped(collider1, collider2, CollisionEventFlags::SENSOR),
            None,
        );
    }
}

pub(crate) const SOLVER_COLOR_UNCOLORED: u8 = u8::MAX;
pub(crate) const SOLVER_COLOR_OVERFLOW: u8 = 128;
pub(crate) const SOLVER_DYNAMIC_COLOR_COUNT: u32 = 120;

#[derive(Clone)]
pub struct ContactPair {
    pub collider1: ColliderHandle,
    pub collider2: ColliderHandle,
    pub(crate) event_status: PairEventStatus,
    pub contacts: RigidPairContacts,
}

#[derive(Default)]
pub(crate) struct Manifolds(Vec<UnsafeCell<ContactManifold>>);

// SAFETY: shared access outside writeback is read-only. During writeback only
// ManifoldStore may dereference a slot, under the solver's unique lane claim.
unsafe impl Sync for Manifolds {}

impl Clone for Manifolds {
    fn clone(&self) -> Self {
        Self(
            self.as_slice()
                .iter()
                .cloned()
                .map(UnsafeCell::new)
                .collect(),
        )
    }
}

impl Manifolds {
    pub(super) fn edit(&mut self, edit: impl FnOnce(&mut Vec<ContactManifold>)) {
        // Parry requires a growable Vec. UnsafeCell is transparent, so ownership
        // can cross this boundary without copying or relying on Vec's layout.
        let (ptr, len, cap) = core::mem::take(&mut self.0).into_raw_parts();
        let mut vec = unsafe { Vec::from_raw_parts(ptr.cast(), len, cap) };
        edit(&mut vec);
        let (ptr, len, cap) = vec.into_raw_parts();
        self.0 = unsafe { Vec::from_raw_parts(ptr.cast(), len, cap) };
    }

    pub(super) fn as_slice(&self) -> &[ContactManifold] {
        // SAFETY: no writeback while an ordinary slice borrow exists.
        unsafe { core::slice::from_raw_parts(self.0.as_ptr().cast(), self.0.len()) }
    }

    pub(super) fn as_mut_slice(&mut self) -> &mut [ContactManifold] {
        // SAFETY: the exclusive borrow covers every slot.
        unsafe { core::slice::from_raw_parts_mut(self.0.as_mut_ptr().cast(), self.0.len()) }
    }

    pub(super) fn clear(&mut self) {
        self.0.clear();
    }
}

#[derive(Clone, Default)]
pub(super) struct DerivedRows {
    pub keys: Vec<RowKey>,
    pub starts: Vec<usize>,
    pub mask: Option<Exclusion>,
}

#[derive(Clone)]
pub(super) struct FrictionAnchor {
    pub pose12: Pose,
    pub local_normal: Vector,
    #[cfg(feature = "avbd")]
    pub footprint: [(Vector, Real); 3],
}

#[derive(Clone)]
pub struct RigidPairContacts {
    pub(super) friction_anchor: Option<Box<FrictionAnchor>>,
    pub(super) manifolds: Manifolds,
    pub(super) solver_clusters: Manifolds,
    pub(super) solver_clusters_prev: Manifolds,
    pub(super) derived: Option<Box<DerivedRows>>,
    pub(super) pending: Option<Box<[SolvedSite]>>,
    pub(super) publication: Option<Box<Publication>>,
    #[cfg(test)]
    pub(in crate::solver) revision_updates: usize,

    pub(crate) solver_color: u8,

    pub(crate) solver_color_bodies: [u32; 2],
    pub(crate) workspace: Option<ContactManifoldsWorkspace>,
    pub(super) recycle_state: Option<Box<ContactRecycleState>>,
}

impl RigidPairContacts {
    fn new() -> Self {
        Self {
            friction_anchor: None,
            manifolds: Manifolds::default(),
            solver_clusters: Manifolds::default(),
            solver_clusters_prev: Manifolds::default(),
            derived: None,
            pending: None,
            publication: None,
            #[cfg(test)]
            revision_updates: 0,
            solver_color: SOLVER_COLOR_UNCOLORED,
            solver_color_bodies: [u32::MAX; 2],
            workspace: None,
            recycle_state: None,
        }
    }

    fn active(&self) -> &Manifolds {
        if self.derived.is_none() && self.solver_clusters.0.is_empty() {
            &self.manifolds
        } else {
            &self.solver_clusters
        }
    }

    pub fn solver_manifolds(&self) -> &[ContactManifold] {
        self.active().as_slice()
    }

    pub(crate) fn solver_slot(&self, ordinal: u32) -> *mut ContactManifold {
        self.active().0[ordinal as usize].get()
    }

    pub(crate) fn solver_manifolds_mut(&mut self) -> &mut [ContactManifold] {
        if self.derived.is_none() && self.solver_clusters.0.is_empty() {
            self.manifolds.as_mut_slice()
        } else {
            self.solver_clusters.as_mut_slice()
        }
    }

    fn clear(&mut self) {
        self.friction_anchor = None;
        self.manifolds.clear();
        self.solver_clusters.clear();
        self.solver_clusters_prev.clear();
        self.derived = None;
        self.discard_pending();
        self.publication = None;
        #[cfg(test)]
        {
            self.revision_updates = 0;
        }
        self.workspace = None;
        self.recycle_state = None;
    }

    pub(super) fn discard_pending(&mut self) {
        self.pending = None;
    }

    pub(super) fn remember_configuration(&mut self, state: ContactRecycleState) {
        match self.recycle_state.as_deref_mut() {
            Some(current) => *current = state,
            None => self.recycle_state = Some(Box::new(state)),
        }
    }

    pub(super) fn invalidate_unbound(&mut self) {
        if self.derived.is_some() {
            return;
        }
        for m in self.manifolds.as_mut_slice() {
            if !m.data.graph_pos.is_some() {
                for p in &mut m.points {
                    p.data = ContactData::default();
                }
            }
        }
    }

    fn row_key(&self, sides: [View<'_>; 2], ordinal: usize, point: usize) -> RowKey {
        match self.derived.as_deref() {
            Some(table) => table.keys[table.starts[ordinal] + point],
            None => plain_key(sides, &self.solver_manifolds()[ordinal], point),
        }
    }

    pub(in crate::solver) fn capture(&self, sides: [View<'_>; 2], out: &mut Vec<SolvedSite>) {
        out.clear();
        if self.pending.is_some() {
            return;
        }
        for (i, m) in self.solver_manifolds().iter().enumerate() {
            if !m.data.graph_pos.is_some() {
                continue;
            }
            for row in &m.data.solver_contacts {
                let point = row.contact_indices()[0] as usize;
                out.push(SolvedSite {
                    key: self.row_key(sides, i, point),
                    seed: Seed::from_solved(&m.points[point].data),
                });
            }
        }
    }

    pub(in crate::solver) fn stage(&mut self, history: Vec<SolvedSite>) {
        self.friction_anchor = None;
        self.pending = Some(history.into_boxed_slice());
        self.recycle_state = None;
    }

    pub fn has_any_active_contact(&self) -> bool {
        self.solver_manifolds()
            .iter()
            .any(|m| !m.data.solver_contacts.is_empty())
    }
}

#[derive(Copy, Clone, Debug)]
pub(crate) struct ContactRecycleState {
    pub pos12: Pose,
    pub rot1: crate::solver::kernel::math::Rotation,
    pub rot2: crate::solver::kernel::math::Rotation,
    pub max_extent: Real,
    pub max_drift: Real,
}

#[inline]
pub(crate) fn relative_rot_cos(
    base: &crate::solver::kernel::math::Rotation,
    cur: &crate::solver::kernel::math::Rotation,
) -> Real {
    {
        let c = base.dot(*cur);
        2.0 * c * c - 1.0
    }
}

#[inline]
pub(crate) fn relative_pose_drift(base: &Pose, cur: &Pose, max_extent: Real) -> Real {
    let trans = (cur.translation - base.translation).length();
    let delta_rot = cur.rotation * base.rotation.inverse();

    let rot_chord = {
        // A unit quaternion's vector part is already `sin(Δθ/2)` about its axis.
        2.0 * Vector::new(delta_rot.x, delta_rot.y, delta_rot.z).length() * max_extent
    };
    trans + rot_chord
}

impl Default for ContactPair {
    fn default() -> Self {
        Self::new(ColliderHandle::invalid(), ColliderHandle::invalid())
    }
}

impl ContactPair {
    pub(crate) fn new(collider1: ColliderHandle, collider2: ColliderHandle) -> Self {
        Self {
            collider1,
            collider2,
            event_status: PairEventStatus::empty(),
            contacts: RigidPairContacts::new(),
        }
    }

    pub(crate) fn reset_for_reuse(&mut self, collider1: ColliderHandle, collider2: ColliderHandle) {
        self.collider1 = collider1;
        self.collider2 = collider2;
        self.event_status = PairEventStatus::empty();
        self.contacts.clear();
        self.contacts.solver_color = SOLVER_COLOR_UNCOLORED;
        self.contacts.solver_color_bodies = [u32::MAX; 2];
    }
    pub fn solver_manifolds(&self) -> &[ContactManifold] {
        self.contacts.solver_manifolds()
    }

    pub(in crate::solver) fn has_retained_load(
        &self,
        collider: ColliderHandle,
        center: Vector,
        accept: impl Fn(Vector, Vector) -> bool,
    ) -> bool {
        let first = self.collider1 == collider;
        for manifold in self.solver_manifolds() {
            let data = &manifold.data;
            let flags = data.solver_flags;
            if !flags.contains(SolverFlags::COMPUTE_RIGID_IMPULSES)
                || flags.contains(SolverFlags::PREDICTED_SUPPORT)
            {
                continue;
            }
            let normal = if first { -data.normal } else { data.normal };
            // 只认上次实际承重且仍相接的行，热启动缓存本身不代表支撑。
            for row in &data.solver_contacts {
                if !row.was_loaded() || row.dist > crate::precision::RIGID_CONTACT_M {
                    continue;
                }
                let p = &manifold.points[row.contact_indices()[0] as usize].data;
                let arm = if first { p.solver_dp1 } else { p.solver_dp2 };
                if accept(center + arm, normal) {
                    return true;
                }
            }
        }
        false
    }

    pub(crate) fn candidates(&self) -> &[ContactManifold] {
        self.contacts.manifolds.as_slice()
    }

    pub(crate) fn raw_leaves(&self, ordinal: usize, point: usize) -> [usize; 2] {
        if let Some(rows) = &self.contacts.derived {
            return rows.keys[rows.starts[ordinal] + point]
                .site
                .raw
                .map(|raw| raw.0);
        }
        let m = &self.solver_manifolds()[ordinal];
        [m.subshape1 as usize, m.subshape2 as usize]
    }

    pub(in crate::solver) fn current_row(
        &self,
        sides: [View<'_>; 2],
        ordinal: usize,
        point: usize,
    ) -> Option<RowKey> {
        let contacts = &self.contacts;
        let Some(prior) = contacts
            .publication
            .as_deref()
            .filter(|p| !p.current(sides))
        else {
            return Some(contacts.row_key(sides, ordinal, point));
        };
        let (mask, key) = match contacts.derived.as_deref() {
            Some(rows) => (rows.mask.as_ref(), rows.keys[rows.starts[ordinal] + point]),
            None => (
                None,
                prior.prior_plain(sides, &self.solver_manifolds()[ordinal], point)?,
            ),
        };
        prior.remap(sides, mask, key)
    }

    // Single-threaded solver path.
    pub(crate) fn solver_manifolds_mut(&mut self) -> &mut [ContactManifold] {
        self.contacts.solver_manifolds_mut()
    }

    pub(crate) fn solver_color(&self) -> u8 {
        self.contacts.solver_color
    }

    pub fn has_any_active_contact(&self) -> bool {
        self.contacts.has_any_active_contact()
    }

    pub fn clear(&mut self) {
        self.contacts.clear();
    }

    // NOTE: while recycled, a pair's world-space solver data (normal, frozen lever arms — see
    // `ContactData::solver_dp1`) keeps its last-full-update values (anchor freezing): the solver
    // rebuilds world points/separations from body-local anchors + current poses, so no per-step update; user data stays stale within the recycle drift bound.

    pub fn total_impulse(&self) -> Vector {
        self.solver_manifolds()
            .iter()
            .map(|m| m.total_impulse() * m.data.normal)
            .sum()
    }

    pub fn total_impulse_magnitude(&self) -> Real {
        self.solver_manifolds()
            .iter()
            .fold(0.0, |a, m| a + m.total_impulse())
    }

    pub fn max_impulse(&self) -> (Real, Vector) {
        let mut result = (0.0, Vector::ZERO);

        for m in self.solver_manifolds() {
            let impulse = m.total_impulse();

            if impulse > result.0 {
                result = (impulse, m.data.normal);
            }
        }

        result
    }

    #[profiling::function]
    pub fn find_deepest_contact(&self) -> Option<(&ContactManifold, &Contact)> {
        self.solver_manifolds()
            .iter()
            .flat_map(|m| {
                m.data
                    .solver_contacts
                    .iter()
                    .map(move |row| (m, &m.points[row.contact_indices()[0] as usize]))
            })
            .min_by(|a, b| a.1.dist.total_cmp(&b.1.dist))
    }

    pub(crate) fn emit_start_event(
        &mut self,
        bodies: &RigidBodySet,
        colliders: &ColliderSet,
        events: &dyn EventHandler,
    ) {
        self.event_status
            .insert(PairEventStatus::START_EVENT_EMITTED);

        events.handle_collision_event(
            bodies,
            colliders,
            CollisionEvent::Started(self.collider1, self.collider2, CollisionEventFlags::empty()),
            Some(self),
        );
    }

    pub(crate) fn emit_stop_event(
        &mut self,
        bodies: &RigidBodySet,
        colliders: &ColliderSet,
        events: &dyn EventHandler,
    ) {
        // Not touching anymore: the force-event threshold status resets with it.
        self.event_status = PairEventStatus::empty();

        events.handle_collision_event(
            bodies,
            colliders,
            CollisionEvent::Stopped(self.collider1, self.collider2, CollisionEventFlags::empty()),
            Some(self),
        );
    }
}

#[derive(Clone, Debug)]
pub struct ContactManifoldData {
    // The following are set by the narrow-phase.
    pub rigid_body1: Option<RigidBodyHandle>,
    pub rigid_body2: Option<RigidBodyHandle>,
    // We put the following fields here to avoids reading the colliders inside of the
    // contact preparation method.
    pub solver_flags: SolverFlags,

    pub(crate) continued_rows: u8,
    pub(crate) solver_color: u8,
    pub(crate) solver_body_ids: [u32; 2],
    // Single-threaded solver path.
    pub(crate) graph_pos: crate::solver::kernel::dynamics::solver::solver_contact_graph::GraphPos,
    // NOTE: read the comment of `solver_contacts` regarding serialization. It applies
    // to this field as well.
    pub normal: Vector,
    // NOTE: unfortunately, we can't ignore this field when serialize
    // the contact manifold data. The reason is that the solver contacts
    // won't be updated for sleeping bodies. So it means that for one
    // frame, we won't have any solver contacts when waking up an island
    // after a deserialization. Not only does this break post-snapshot
    // determinism, but it will also skip constraint resolution for these
    // contacts during one frame.
    //
    // An alternative would be to skip the serialization of `solver_contacts` and
    // find a way to recompute them right after the deserialization process completes.
    // However, this would be an expensive operation. And doing this efficiently as part
    // of the narrow-phase update or the contact manifold collect will likely lead to tricky
    // bugs too.
    //
    // So right now it is best to just serialize this field and keep it that way until it
    // is proven to be actually problematic in real applications (in terms of snapshot size for example).
    pub solver_contacts: SolverContacts,
    pub relative_dominance: i16,

    pub friction: Real,

    pub restitution: Real,
}

pub type SolverContact = SolverContactGeneric<Real, 1>;

pub type SolverContacts = Vec<SolverContact>;
pub type SimdSolverContact = SolverContactGeneric<SimdReal, SIMD_WIDTH>;

#[derive(Copy, Clone, Debug)]
#[repr(C)]
#[repr(align(16))]
pub struct SolverContactGeneric<N: ScalarType, const LANES: usize> {
    // IMPORTANT: don't change the fields unless `SimdSolverContactRepr` is also changed.
    // TOTAL: 8/8 lanes in 2D (two 16B SIMD rows), 11/12 in 3D. Friction/restitution live
    // on `ContactManifoldData`, is-new in bit 31 of `contact_id`, warm-starts on the manifold points.
    pub anchor1: N::Vector,             // 2/3
    pub anchor2: N::Vector,             // 2/3
    pub dist: N,                        // 1/1
    pub tangent_velocity: N::Vector,    // 2/3
    pub contact_id: [ContactId; LANES], // 1/1

    pub(crate) padding: [N; 1],
}

pub type ContactId = u64;

pub const NEW_CONTACT_BIT: ContactId = 1 << 31;

impl SolverContact {
    pub(crate) fn was_loaded(&self) -> bool {
        self.contact_id[0] & NEW_CONTACT_BIT == 0
    }
}

// One scalar `SolverContact` reinterpreted as fixed 128-bit blocks for the
// AoS↔SoA gather. The blocks are always 4-wide (`SolverBlock`), independent of
// `SIMD_WIDTH`, so this holds at both 4 and 8 lanes.
#[repr(C)]
#[repr(align(16))]
pub struct SimdSolverContactRepr {
    data0: SolverBlock,
    data1: SolverBlock,

    data2: SolverBlock,
}

// NOTE: if these assertion fail with a weird "0 - 1 would overflow" error, it means the equality doesn’t hold.
static_assertions::const_assert_eq!(
    align_of::<SimdSolverContactRepr>(),
    align_of::<SolverContact>()
);
static_assertions::assert_eq_size!(SimdSolverContactRepr, SolverContact);
// The SoA gather result is at least as aligned as the AoS lane array (equal at 4
// lanes; at 8 lanes `SimdReal` is 32-byte-aligned while the scalar array is 16).
static_assertions::const_assert_eq!(
    align_of::<SimdSolverContact>() % align_of::<[SolverContact; SIMD_WIDTH]>(),
    0
);
static_assertions::assert_eq_size!(SimdSolverContact, [SolverContact; SIMD_WIDTH]);

impl SimdSolverContact {
    // Gathers one solver contact per lane, at a per-lane index (the lanes of a
    // constraint chunk may have different active-contact counts, so callers
    // clamp each lane's index to its own count).
    //
    // # Safety
    //
    // Every `ks[k]` must be a valid index into `contacts[k]` — the gather reads each
    // lane's slice unchecked.
    pub unsafe fn gather_unchecked(
        contacts: &[&[SolverContact]; SIMD_WIDTH],
        ks: [usize; SIMD_WIDTH],
    ) -> Self {
        // TODO PERF: double-check that the compiler is using simd loads and
        //       isn’t generating useless copies.

        let data_repr: &[&[SimdSolverContactRepr]; SIMD_WIDTH] =
            unsafe { core::mem::transmute(contacts) };
        use crate::solver::kernel::utils::transpose_wide;

        // One 128-bit block per lane, gathered at each lane's own `ks` index.
        let aos0: [_; SIMD_WIDTH] =
            core::array::from_fn(|k| unsafe { data_repr[k].get_unchecked(ks[k]).data0.0 });
        let aos1: [_; SIMD_WIDTH] =
            core::array::from_fn(|k| unsafe { data_repr[k].get_unchecked(ks[k]).data1.0 });
        let soa0 = transpose_wide(aos0);
        let soa1 = transpose_wide(aos1);

        {
            let aos2: [_; SIMD_WIDTH] =
                core::array::from_fn(|k| unsafe { data_repr[k].get_unchecked(ks[k]).data2.0 });
            let soa2 = transpose_wide(aos2);

            unsafe {
                core::mem::transmute::<[[SimdReal; 4]; 3], SimdSolverContact>([soa0, soa1, soa2])
            }
        }
    }
}

impl<N: ScalarType, const LANES: usize> SolverContactGeneric<N, LANES> {
    #[inline]
    pub fn contact_indices(&self) -> [ContactId; LANES] {
        self.contact_id.map(|id| id & !NEW_CONTACT_BIT)
    }
}

pub fn is_bouncy_simd(restitution: SimdReal, is_new: SimdReal) -> SimdReal {
    use nalgebra::{SimdPartialOrd, SimdValue};

    let one = SimdReal::splat(1.0);
    let zero = SimdReal::splat(0.0);

    // Treat new collisions as bouncing at first, unless we have zero restitution.
    let if_new = one.select(restitution.simd_gt(zero), zero);

    // If the contact is still here one step later, it is now a resting contact.
    // The exception is very high restitutions, which can never rest
    let if_not_new = one.select(restitution.simd_ge(one), zero);

    if_new.select(is_new.simd_ne(zero), if_not_new)
}

impl Default for ContactManifoldData {
    fn default() -> Self {
        Self::new(None, None, SolverFlags::empty())
    }
}

impl ContactManifoldData {
    pub(crate) fn new(
        rigid_body1: Option<RigidBodyHandle>,
        rigid_body2: Option<RigidBodyHandle>,
        solver_flags: SolverFlags,
    ) -> ContactManifoldData {
        Self {
            rigid_body1,
            rigid_body2,
            solver_flags,
            continued_rows: 0,
            solver_color: SOLVER_COLOR_UNCOLORED,
            solver_body_ids: [u32::MAX; 2],
            graph_pos:
                crate::solver::kernel::dynamics::solver::solver_contact_graph::GraphPos::NONE,
            normal: Vector::ZERO,
            solver_contacts: SolverContacts::new(),
            relative_dominance: 0,

            friction: 0.0,
            restitution: 0.0,
        }
    }

    #[inline]
    pub fn num_active_contacts(&self) -> usize {
        self.solver_contacts.len()
    }
}

pub trait ContactManifoldExt {
    fn total_impulse(&self) -> Real;
}

impl ContactManifoldExt for ContactManifold {
    fn total_impulse(&self) -> Real {
        if !self.data.graph_pos.is_some() {
            return 0.;
        }
        self.data
            .solver_contacts
            .iter()
            .map(|row| self.points[row.contact_indices()[0] as usize].data.impulse)
            .sum()
    }
}

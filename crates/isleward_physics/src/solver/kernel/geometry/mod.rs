// Adapted by Isleward from Rapier b0f27467, src/geometry/mod.rs (Apache-2.0, see LICENSE-RAPIER).
pub(crate) use self::broad_phase_bvh::DeferredBvhOptimize;

pub use self::broad_phase_bvh::BroadPhaseBvh;
pub use self::broad_phase_pair_event::{BroadPhasePairEvent, ColliderPair};

pub use self::collider::{Collider, ColliderBuilder};

pub use self::collider_components::*;
pub use self::collider_handle::ColliderHandle;

pub use self::collider_set::{ColliderSet, ModifiedColliders};

pub(crate) use self::contact_pair::ContactRecycleState;

pub(crate) use self::contact_pair::PairEventStatus;

pub(crate) use self::contact_pair::SOLVER_DYNAMIC_COLOR_COUNT;

pub(crate) use self::contact_pair::relative_pose_drift;

pub use self::contact_pair::{
    ContactData, ContactManifoldData, ContactPair, IntersectionPair, SimdSolverContact,
    SolverContact, SolverFlags, is_bouncy_simd,
};

pub use self::interaction_graph::{
    ColliderGraphIndex, InteractionGraph, RigidBodyGraphIndex, TemporaryInteractionIndex,
};

pub use self::narrow_phase::NarrowPhase;

pub(crate) const CONTACT_BATCH: usize = 64;

pub use parry3d_f64::bounding_volume::BoundingVolume;

pub type Contact = parry3d_f64::query::TrackedContact<ContactData>;

pub type ContactManifold = parry3d_f64::query::ContactManifold<ContactManifoldData, ContactData>;

pub type Aabb = parry3d_f64::bounding_volume::Aabb;

bitflags::bitflags! {

    #[derive(Copy, Clone, PartialEq, Eq, Debug, Hash)]
    pub struct CollisionEventFlags: u32 {
        const SENSOR = 0b0001;
        const REMOVED = 0b0010;
    }
}

#[derive(Copy, Clone, Hash, Debug)]
pub enum CollisionEvent {
    Started(ColliderHandle, ColliderHandle, CollisionEventFlags),
    Stopped(ColliderHandle, ColliderHandle, CollisionEventFlags),
}

pub(crate) use self::narrow_phase::ContactManifoldIndex;

pub use parry3d_f64::shape::*;

mod collider_components;
mod collider_handle;

pub(crate) mod contact_pair;
pub(crate) mod persistence;

mod interaction_graph;

mod narrow_phase;

mod broad_phase_bvh;
mod broad_phase_pair_event;

mod collider;

mod collider_set;

mod manifold_reduction;

mod contact_clustering;

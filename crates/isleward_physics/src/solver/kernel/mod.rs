// Adapted by Isleward from Rapier b0f27467, src/lib.rs (Apache-2.0, see LICENSE-RAPIER).
#![allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::module_inception
)]
macro_rules! gather(
    ($callback: expr) => { array!($callback) }
);

macro_rules! array(
    ($callback: expr) => {
        {
            #[inline(always)]
            fn create_arr<T>(callback: impl FnMut(usize) -> T) -> [T; SIMD_WIDTH] {
                // Width-agnostic: `N` is inferred from `[T; SIMD_WIDTH]`, covering the
                // 1-, 4-, and 8-lane builds alike.
                core::array::from_fn(callback)
            }

            create_arr($callback)
        }
    }
);

pub(crate) const INVALID_U32: u32 = u32::MAX;
pub(crate) const INVALID_USIZE: usize = INVALID_U32 as usize;
mod data;
pub(super) mod dynamics;
mod geometry;
mod math;
pub(super) mod pipeline;
mod state;
mod utils;
pub(super) use dynamics::{
    GenericJoint, ImpulseJointHandle, JointAxesMask, JointAxis, MassProperties, RigidBody,
    RigidBodyBuilder, RigidBodyHandle, RigidBodyType,
};
#[cfg(test)]
pub(super) use geometry::ColliderHandle;
pub(super) use geometry::{
    CONTACT_BATCH, ColliderBuilder, ColliderChanges, ColliderShape, SharedShape, SolverFlags,
    persistence::SolvedSite,
};
pub(super) use math::{Matrix, Pose, Rotation, Vector};
pub(super) use pipeline::{PhysicsHooks, PhysicsPipeline};
pub(super) use state::State;
pub(super) use utils::OrthonormalBasis;

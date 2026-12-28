// Adapted by Isleward from Rapier b0f27467, src/pipeline/physics_world.rs (Apache-2.0, see LICENSE-RAPIER).
use super::{
    dynamics::{
        CCDSolver, ImpulseJointSet, IntegrationParameters, IslandManager, RigidBodyHandle,
        RigidBodySet,
    },
    geometry::{BroadPhaseBvh, ColliderHandle, ColliderSet, NarrowPhase},
    math::Vector,
};

#[derive(Default)]
pub(in crate::solver) struct State {
    pub(in crate::solver) integration_parameters: IntegrationParameters,
    pub(in crate::solver) bodies: RigidBodySet,
    pub(in crate::solver) colliders: ColliderSet,
    pub(in crate::solver) impulse_joints: ImpulseJointSet,
    pub(in crate::solver) islands: IslandManager,
    pub(in crate::solver) narrow_phase: NarrowPhase,
    pub(in crate::solver) gravity: Vector,
    pub(super) broad_phase: BroadPhaseBvh,
    pub(super) ccd_solver: CCDSolver,
}

impl State {
    pub(in crate::solver) fn remove_body(&mut self, handle: RigidBodyHandle) {
        self.bodies.remove(
            handle,
            &mut self.islands,
            &mut self.colliders,
            &mut self.impulse_joints,
            true,
        );
    }

    pub(in crate::solver) fn remove_collider(&mut self, handle: ColliderHandle) {
        self.colliders
            .remove(handle, &mut self.islands, &mut self.bodies, true);
    }

    #[cfg(test)]
    pub(in crate::solver) fn insert(
        &mut self,
        body: super::RigidBodyBuilder,
        collider: super::ColliderBuilder,
    ) -> (RigidBodyHandle, ColliderHandle) {
        let handle = self.bodies.insert(body);
        let shape = self
            .colliders
            .insert_with_parent(collider, handle, &mut self.bodies);
        (handle, shape)
    }
}

// Adapted by Isleward from Rapier b0f27467, src/pipeline/physics_pipeline/quarantine.rs (Apache-2.0, see LICENSE-RAPIER).
use crate::solver::kernel::dynamics::{
    RigidBody, RigidBodyHandle, RigidBodySet, RigidBodyVelocity,
};
use crate::solver::kernel::geometry::{ColliderHandle, ColliderSet};
use crate::solver::kernel::math::{Pose, Vector};
use crate::solver::kernel::pipeline::PhysicsPipeline;

#[derive(Default)]
pub struct Quarantine {
    bodies: Vec<RigidBodyHandle>,
    colliders: Vec<ColliderHandle>,
    pub(super) body_workspace: Vec<(RigidBodyHandle, Pose)>,
    pub(super) collider_workspace: Vec<ColliderHandle>,
}

impl Quarantine {
    pub fn bodies(&self) -> &[RigidBodyHandle] {
        &self.bodies
    }

    pub fn colliders(&self) -> &[ColliderHandle] {
        &self.colliders
    }

    pub fn is_empty(&self) -> bool {
        self.bodies.is_empty() && self.colliders.is_empty()
    }

    pub(super) fn clear(&mut self) {
        self.bodies.clear();
        self.colliders.clear();
    }

    fn sanitize_body_dynamics(rb: &mut RigidBody) {
        rb.vels = RigidBodyVelocity::zero();
        rb.ccd_vels = RigidBodyVelocity::zero();
        rb.forces.force = Vector::ZERO;
        rb.forces.torque = Default::default();
        rb.forces.user_force = Vector::ZERO;
        rb.forces.user_torque = Default::default();
    }

    pub(super) fn detect_user_changes(
        &mut self,
        bodies: &mut RigidBodySet,
        colliders: &mut ColliderSet,
    ) {
        for i in 0..bodies.modified_bodies.len() {
            let handle = bodies.modified_bodies[i];
            let Some(rb) = bodies.get_mut_internal(handle) else {
                continue;
            };
            if !rb.is_enabled() {
                continue;
            }

            let position_ok = rb.pos.position.is_finite();
            let next_position_ok = rb.pos.next_position.is_finite();
            if position_ok && next_position_ok && rb.vels.is_finite() {
                continue;
            }

            // Repair the pose from its surviving finite half, if any (e.g. only the kinematic
            // target was invalid).
            if position_ok && !next_position_ok {
                rb.pos.next_position = rb.pos.position;
            } else if !position_ok && next_position_ok {
                rb.pos.position = rb.pos.next_position;
            }
            Self::sanitize_body_dynamics(rb);
            rb.set_enabled(false);
            self.bodies.push(handle);
        }

        for i in 0..colliders.modified_colliders.len() {
            let handle = colliders.modified_colliders[i];
            let Some(co) = colliders.get_mut_internal(handle) else {
                continue;
            };
            if !co.is_enabled() {
                continue;
            }

            let local_aabb = co.shape.compute_local_aabb();
            if co.pos.0.is_finite()
                && local_aabb.mins.is_finite()
                && local_aabb.maxs.is_finite()
                && co
                    .parent
                    .as_ref()
                    .is_none_or(|p| p.pos_wrt_parent.is_finite())
            {
                continue;
            }

            co.set_enabled(false);
            self.colliders.push(handle);
        }
    }

    pub(super) fn apply_end_step(
        &mut self,
        bodies: &mut RigidBodySet,
        colliders: &mut ColliderSet,
    ) {
        if self.body_workspace.is_empty() && self.collider_workspace.is_empty() {
            return;
        }

        let mut body_workspace = core::mem::take(&mut self.body_workspace);
        for (handle, prev_pose) in body_workspace.drain(..) {
            let Some(rb) = bodies.get_mut_internal_with_modification_tracking(handle) else {
                continue;
            };

            if prev_pose.is_finite() {
                rb.pos.position = prev_pose;
                rb.pos.next_position = prev_pose;
            } else if rb.pos.position.is_finite() {
                rb.pos.next_position = rb.pos.position;
            }
            Self::sanitize_body_dynamics(rb);

            // Later CCD substeps can re-detect the same body; only the first detection reports.
            if rb.is_enabled() {
                rb.set_enabled(false);
                self.bodies.push(handle);
            }
        }
        self.body_workspace = body_workspace;

        let mut collider_workspace = core::mem::take(&mut self.collider_workspace);
        for handle in collider_workspace.drain(..) {
            let Some(co) = colliders.get_mut_internal_with_modification_tracking(handle) else {
                continue;
            };
            if co.is_enabled() {
                co.set_enabled(false);
                self.colliders.push(handle);
            }
        }
        self.collider_workspace = collider_workspace;
    }
}

impl PhysicsPipeline {
    pub fn quarantine(&self) -> &Quarantine {
        &self.quarantine
    }
}

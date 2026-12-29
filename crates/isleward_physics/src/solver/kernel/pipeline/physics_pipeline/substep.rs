// Adapted by Isleward from Rapier b0f27467, src/pipeline/physics_pipeline/substep.rs (Apache-2.0, see LICENSE-RAPIER).
use crate::solver::kernel::dynamics::{
    IntegrationParameters, IslandManager, RigidBodyChanges, RigidBodySet, RigidBodyType,
};

use crate::solver::kernel::State;
use crate::solver::kernel::dynamics::ModifiedRigidBodies;
use crate::solver::kernel::geometry::ColliderHandle;
use crate::solver::kernel::geometry::{
    BroadPhaseBvh, ColliderChanges, ColliderSet, ModifiedColliders,
};
use crate::solver::kernel::pipeline::{EventHandler, PhysicsHooks};

use super::PhysicsPipeline;

impl PhysicsPipeline {
    fn clear_modified_colliders(
        &mut self,
        colliders: &mut ColliderSet,
        modified_colliders: &mut ModifiedColliders,
    ) {
        // Every collider with a non-empty change flag is in the modified set (flags are
        // only set by the user-modification paths; internal motion doesn't use flags), so
        // clearing the listed colliders is exhaustive — O(modified), not an O(total) sweep.
        for handle in modified_colliders.iter() {
            if let Some(co) = colliders.get_mut_internal(*handle) {
                co.changes = ColliderChanges::empty();
            }
        }

        modified_colliders.clear();
    }

    fn clear_modified_bodies(
        &mut self,
        bodies: &mut RigidBodySet,
        modified_bodies: &mut ModifiedRigidBodies,
    ) {
        for handle in modified_bodies.iter() {
            if let Some(rb) = bodies.get_mut_internal(*handle) {
                rb.changes = RigidBodyChanges::empty();
            }
        }

        modified_bodies.clear();
    }

    fn advance_to_final_positions(
        &mut self,
        integration_parameters: &IntegrationParameters,
        islands: &IslandManager,
        bodies: &mut RigidBodySet,
        colliders: &mut ColliderSet,
    ) {
        // Set bodies to their final position, propagate to colliders, update world mass-properties
        // (user code between steps applies forces w.r.t. the fresh CoM). NOTE: internal motion skips the
        // user-modification tracking: moved colliders are harvested here for the broad-phase update and narrow-phase walk (no flags).
        use parry3d_f64::bounding_volume::BoundingVolume;

        self.end_step_collider_aabbs.clear();
        let prediction = integration_parameters.prediction_distance();
        let dt = integration_parameters.dt;

        // Broad-phase AABB of a just-moved collider, with its parent body in hand
        // (same semantics as `Collider::compute_broad_phase_aabb`, minus its
        // per-collider body-arena lookup for the soft-CCD check).
        let collider_aabb = |co: &crate::solver::kernel::geometry::Collider,
                             rb: &crate::solver::kernel::dynamics::RigidBody|
         -> crate::solver::kernel::geometry::Aabb {
            let mut aabb = co.compute_collision_aabb(prediction / 2.0);
            if rb.soft_ccd_prediction() > 0.0 {
                let next_pose = rb.predict_position_using_velocity_and_forces_with_max_dist(
                    dt,
                    rb.soft_ccd_prediction(),
                ) * co.parent.as_ref().unwrap().pos_wrt_parent;
                let next_aabb = co
                    .shape
                    .compute_aabb(&next_pose)
                    .loosened(co.contact_skin() + prediction / 2.0);
                aabb.merge(&next_aabb);
            }
            aabb
        };

        {
            use rayon::prelude::*;

            self.active_body_handles.clear();
            self.active_body_handles.extend(islands.active_bodies());
            let body_slots = bodies.bodies.slots();
            let collider_slots = colliders.colliders.slots();

            type ChunkResult = (
                Vec<(ColliderHandle, crate::solver::kernel::geometry::Aabb)>,
                Vec<(
                    crate::solver::kernel::dynamics::RigidBodyHandle,
                    crate::solver::kernel::math::Pose,
                )>,
                Vec<ColliderHandle>,
            );
            let moved: Vec<ChunkResult> = self
                .active_body_handles
                .par_chunks(256)
                .map(|chunk| {
                    let mut moved = Vec::new();
                    let mut quarantined_bodies = Vec::new();
                    let mut quarantined_colliders = Vec::new();

                    for handle in chunk {
                        // SAFETY: each active body belongs to one chunk.
                        let rb = unsafe { body_slots.claim(handle.0) };
                        if !rb.pos.next_position.is_finite() {
                            quarantined_bodies.push((*handle, rb.pos.position));
                            continue;
                        }
                        rb.pos.position = rb.pos.next_position;

                        for co_handle in rb.colliders.0.iter() {
                            // SAFETY: a collider has exactly one parent.
                            let co = unsafe { collider_slots.claim(co_handle.0) };
                            let new_pos =
                                rb.pos.position * co.parent.as_ref().unwrap().pos_wrt_parent;
                            co.pos = crate::solver::kernel::geometry::ColliderPosition(new_pos);
                            if co.is_enabled() {
                                let aabb = collider_aabb(co, rb);
                                if aabb.mins.is_finite() && aabb.maxs.is_finite() {
                                    moved.push((*co_handle, aabb));
                                } else {
                                    quarantined_colliders.push(*co_handle);
                                }
                            }
                        }

                        rb.mprops
                            .update_world_mass_properties(rb.body_type, &rb.pos.position);
                    }

                    (moved, quarantined_bodies, quarantined_colliders)
                })
                .collect();

            // Chunks are collected in order, so the harvested lists are deterministic.
            for (chunk, quarantined_bodies, quarantined_colliders) in &moved {
                self.end_step_collider_aabbs.extend_from_slice(chunk);
                self.quarantine
                    .body_workspace
                    .extend_from_slice(quarantined_bodies);
                self.quarantine
                    .collider_workspace
                    .extend_from_slice(quarantined_colliders);
            }
        }
    }

    fn update_moved_collider_aabbs(
        &mut self,
        integration_parameters: &IntegrationParameters,
        broad_phase: &mut BroadPhaseBvh,
    ) {
        // Join the concurrent tree-optimization pass right before the tree writes.
        self.join_deferred_bvh_optimize(broad_phase);

        for (handle, aabb) in &self.end_step_collider_aabbs {
            broad_phase.set_aabb(integration_parameters, *handle, *aabb);
        }
    }

    fn interpolate_kinematic_velocities(
        &mut self,
        integration_parameters: &IntegrationParameters,
        islands: &IslandManager,
        bodies: &mut RigidBodySet,
    ) {
        for handle in islands.active_bodies() {
            let rb = bodies.index_mut_internal(handle);

            if rb.body_type == RigidBodyType::KinematicPositionBased {
                rb.vels = rb.pos.interpolate_velocity(
                    integration_parameters.inv_dt(),
                    rb.mprops.local_mprops.local_com,
                );
            }
        }
    }

    pub(crate) fn step(
        &mut self,
        state: &mut crate::solver::kernel::State,
        hooks: &dyn PhysicsHooks,
    ) -> bool {
        self.step_with_events(state, hooks, &())
    }

    pub(in crate::solver) fn refresh(
        &mut self,
        state: &mut State,
        hooks: &dyn PhysicsHooks,
        events: &dyn EventHandler,
    ) {
        let State {
            integration_parameters,
            islands,
            broad_phase,
            narrow_phase,
            bodies,
            colliders,
            impulse_joints,
            ccd_solver,
            ..
        } = state;
        debug_assert!(integration_parameters.dt > 0.0);
        self.quarantine.clear();

        for handle in impulse_joints.to_wake_up.drain() {
            islands.wake_up(bodies, handle, true);
        }
        // Quarantine user-introduced non-finite state before it reaches the broad-phase.
        self.quarantine.detect_user_changes(bodies, colliders);

        let mut modified_colliders = colliders.take_modified();
        let mut removed_colliders = colliders.take_removed();

        crate::solver::kernel::pipeline::user_changes::handle_user_changes_to_colliders(
            bodies,
            colliders,
            &modified_colliders[..],
        );

        let mut modified_bodies = bodies.take_modified();
        crate::solver::kernel::pipeline::user_changes::handle_user_changes_to_rigid_bodies(
            islands,
            bodies,
            colliders,
            impulse_joints,
            &modified_bodies,
            &mut modified_colliders,
        );

        // Disabled colliders are treated as if they were removed.
        // NOTE: this must be called here, after handle_user_changes_to_rigid_bodies to take into
        //       account colliders disabled because of their parent rigid-body.
        removed_colliders.extend(
            modified_colliders
                .iter()
                .copied()
                .filter(|h| colliders.get(*h).map(|c| !c.is_enabled()).unwrap_or(false)),
        );

        // If a user change could have added, removed, or moved a FIXED
        // collider this step, invalidate the cache.
        // (internal motion never touches fixed colliders nor these lists).
        if !modified_colliders.is_empty()
            || !removed_colliders.is_empty()
            || !modified_bodies.is_empty()
        {
            ccd_solver.invalidate_fixed_targets_cache();
        }

        for (handle1, handle2) in impulse_joints.to_join.drain() {
            islands.interaction_changed(bodies, Some(handle1), Some(handle2), false);
        }
        impulse_joints.flush_modified_joints();
        for event in impulse_joints.island_events.drain(..) {
            islands.apply_impulse_joint_island_event(bodies, event);
        }
        self.detect_collisions(
            integration_parameters,
            islands,
            broad_phase,
            narrow_phase,
            bodies,
            colliders,
            impulse_joints,
            &modified_colliders,
            &removed_colliders,
            hooks,
            events,
        );

        self.clear_modified_colliders(colliders, &mut modified_colliders);
        self.clear_modified_bodies(bodies, &mut modified_bodies);
        colliders.set_modified(modified_colliders);
        self.interpolate_kinematic_velocities(integration_parameters, islands, bodies);
    }

    pub(crate) fn step_with_events(
        &mut self,
        state: &mut State,
        hooks: &dyn PhysicsHooks,
        events: &dyn EventHandler,
    ) -> bool {
        self.refresh(state, hooks, events);
        let State {
            gravity,
            integration_parameters,
            islands,
            broad_phase,
            narrow_phase,
            bodies,
            colliders,
            impulse_joints,
            ccd_solver,
        } = state;
        self.build_islands_and_solve_velocity_constraints(
            *gravity,
            integration_parameters,
            islands,
            narrow_phase,
            bodies,
            colliders,
            impulse_joints,
            events,
        );

        // 每个外层子步只回写一次冲量。CCD 只截断本次位移，保留解出的速度。
        let swept = self.staged_solver.post_solve_ccd_active;
        if swept {
            self.join_deferred_bvh_optimize(broad_phase);
            ccd_solver.solve_continuous(
                integration_parameters,
                islands,
                bodies,
                colliders,
                broad_phase,
                narrow_phase,
                hooks,
                events,
            );
        }
        self.advance_to_final_positions(integration_parameters, islands, bodies, colliders);
        self.quarantine.apply_end_step(bodies, colliders);
        self.update_moved_collider_aabbs(integration_parameters, broad_phase);
        swept
    }
}

// Adapted by Isleward from Rapier b0f27467, src/pipeline/physics_pipeline/substep.rs (Apache-2.0, see LICENSE-RAPIER).
use crate::solver::kernel::dynamics::{
    IntegrationParameters, IslandManager, RigidBodyChanges, RigidBodySet, RigidBodyType,
};

use crate::solver::kernel::State;
use crate::solver::kernel::dynamics::ModifiedRigidBodies;
use crate::solver::kernel::dynamics::ccd::ccd_solver::SweepBatch;
use crate::solver::kernel::dynamics::solver::solver_contact_graph::ContactRef;
use crate::solver::kernel::geometry::ColliderHandle;
use crate::solver::kernel::geometry::{
    BroadPhaseBvh, ColliderChanges, ColliderSet, ModifiedColliders,
};
use crate::solver::kernel::geometry::{
    CollisionEvent, CollisionEventFlags, contact_pair::NEW_CONTACT_BIT,
};
use crate::solver::kernel::pipeline::{ActiveEvents, EventHandler, PhysicsHooks};

use super::{
    PhysicsPipeline,
    toi::{Clock, ContactQuery, Phase, SolveSelection, SolvedPass},
};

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

    #[cfg(test)]
    pub(crate) fn step(
        &mut self,
        state: &mut crate::solver::kernel::State,
        hooks: &dyn PhysicsHooks,
    ) -> bool {
        self.step_with_events(state, hooks, &())
    }

    #[cfg(test)]
    pub(crate) fn step_with_events(
        &mut self,
        state: &mut crate::solver::kernel::State,
        hooks: &dyn PhysicsHooks,
        events: &dyn crate::solver::kernel::pipeline::EventHandler,
    ) -> bool {
        self.refresh(state, hooks, events, None);
        #[cfg(not(feature = "avbd"))]
        let swept = {
            self.build_islands_and_solve_velocity_constraints(state, None);
            Self::publish_forces(state, events, None);
            self.staged_solver.post_solve_ccd_active
        };
        #[cfg(feature = "avbd")]
        let swept = self.solve_test_kick(state, events);
        if swept {
            self.join_deferred_bvh_optimize(&mut state.broad_phase);
            state.ccd_solver.solve_continuous(
                &state.integration_parameters,
                &state.islands,
                &mut state.bodies,
                &state.colliders,
                &mut state.broad_phase,
                &state.narrow_phase,
                events,
            );
        }
        self.commit_drift(state);
        swept
    }

    #[cfg(all(test, feature = "avbd"))]
    fn solve_test_kick(&mut self, state: &mut State, events: &dyn EventHandler) -> bool {
        use crate::solver::kernel::dynamics::ccd::ccd_solver::{Drift, Window};

        let dt = state.integration_parameters.dt;
        let window = Window {
            time: 0.,
            external_dt: dt,
            drift_dt: dt,
        };
        let mut pass = SolvedPass::new(Phase::Kick, window);
        self.solve_pass(state, &SolveSelection::kick(), &mut pass);
        Self::publish_forces(state, events, Some(&pass));

        // 内核测试允许稀疏槽位，不能用生产时钟的连续槽号索引轨迹。
        let mut swept = false;
        for body in state.islands.active_bodies() {
            let rb = state.bodies.index_mut_internal(body);
            if rb.body_type == RigidBodyType::KinematicPositionBased {
                continue;
            }
            let velocity = if rb.is_dynamic() {
                rb.ccd_vels
            } else {
                rb.vels
            };
            let path = Drift {
                body,
                time: window.time,
                pose: rb.pos.position,
                local_com: rb.local_center_of_mass(),
                linear: velocity.linvel,
                angular: velocity.angvel,
            };
            rb.pos.next_position = path.at(dt);
            rb.ccd.ccd_active = rb.is_dynamic()
                && rb.ccd.is_moving_fast_with_next_position(
                    dt,
                    &velocity,
                    &rb.pos,
                    path.local_com,
                    rb.mprops.max_extent(),
                );
            swept |= rb.ccd.ccd_active;
        }
        swept
    }

    pub(crate) fn wake_due(&mut self, state: &mut State, due: &SweepBatch) {
        for h in due.body_pairs().flatten() {
            let body = &state.bodies[h];
            if body.is_dynamic() && body.is_sleeping() {
                state.islands.wake_up(&mut state.bodies, h, true);
            }
        }
    }

    pub(crate) fn initial_due(
        &mut self,
        state: &mut State,
        hooks: &dyn PhysicsHooks,
        clock: &mut Clock,
    ) -> Option<SolveSelection> {
        debug_assert_eq!(clock.time, 0.);
        self.refresh(state, hooks, &(), Some(ContactQuery::Initial));
        clock.prepared = true;
        SolveSelection::initial(state)
    }

    pub(crate) fn resume_substep(
        &mut self,
        state: &mut State,
        clock: &Clock,
        pass: &SolvedPass,
        selection: &mut SolveSelection,
    ) -> bool {
        // 刻首冲量先交给采集器，再把同一行图交给尚未施加的片首外力。
        if clock.prepared {
            self.refresh_history(state, pass);
        }
        clock.select_next(selection, &state.bodies)
    }

    pub(crate) fn refresh_history(&mut self, state: &mut State, pass: &SolvedPass) {
        debug_assert_eq!(pass.phase, Phase::Impact);
        debug_assert_eq!(pass.window.drift_dt, 0.);
        let (_, store, _) = state.narrow_phase.solver_data();
        for row in &pass.rows {
            let id = ContactRef {
                edge: row.edge as u32,
                manifold: row.ordinal as u32,
            };
            // SAFETY: no worker or event reader survives collection of the preceding pass.
            let manifold = unsafe { store.get_mut(id) };
            let sc = &mut manifold.data.solver_contacts[row.row];
            assert_eq!(sc.contact_indices()[0], u64::from(row.point));
            let loaded = manifold.points[row.point as usize].data.refresh_history();
            sc.contact_id[0] = u64::from(row.point) | if loaded { 0 } else { NEW_CONTACT_BIT };
        }
    }

    pub(crate) fn step_pass(
        &mut self,
        state: &mut State,
        hooks: &dyn PhysicsHooks,
        clock: &mut Clock,
        selection: &SolveSelection,
        pass: &mut SolvedPass,
    ) -> Result<(), String> {
        self.step_pass_with_events(state, hooks, clock, selection, pass, &())
    }

    pub(in crate::solver) fn step_pass_with_events(
        &mut self,
        state: &mut State,
        hooks: &dyn PhysicsHooks,
        clock: &mut Clock,
        selection: &SolveSelection,
        pass: &mut SolvedPass,
        events: &dyn EventHandler,
    ) -> Result<(), String> {
        debug_assert_eq!(clock.time, pass.window.time);
        self.prepare_pass(state, hooks, clock, selection, events);
        std::mem::swap(&mut pass.projection, &mut clock.pending);
        pass.projection.bind(state);
        self.solve_pass(state, selection, pass);
        let drift = if clock.prepared && selection.phase == Phase::Impact {
            pass.window.drift_dt = 0.;
            None
        } else {
            Some(clock.validate_drift(state, hooks, pass)?)
        };
        Self::publish_forces(state, events, Some(pass));
        let Some(drift) = drift else { return Ok(()) };
        clock.commit(state, pass, drift);
        if pass.window.drift_dt > 0. {
            Self::emit_sensor_crossings(state, &clock.due, events);
            self.commit_drift(state);
        }
        Ok(())
    }

    fn prepare_pass(
        &mut self,
        state: &mut State,
        hooks: &dyn PhysicsHooks,
        clock: &Clock,
        selection: &SolveSelection,
        events: &dyn EventHandler,
    ) {
        if !clock.prepared {
            let query = match selection.phase {
                Phase::Kick => ContactQuery::Kick,
                Phase::Impact => ContactQuery::Impact(selection, &clock.due),
            };
            self.refresh(state, hooks, events, Some(query));
        }
    }

    fn solve_pass(&mut self, state: &mut State, selection: &SolveSelection, pass: &mut SolvedPass) {
        #[cfg(test)]
        if std::env::var_os("ISLEWARD_TOI_DETAIL").is_some() {
            Self::trace_contacts(state, pass, "before");
        }
        #[cfg(feature = "bench-narrow")]
        let started = std::time::Instant::now();
        self.build_islands_and_solve_velocity_constraints(state, Some((selection, pass)));
        #[cfg(feature = "bench-narrow")]
        {
            pass.solve_time = started.elapsed();
        }
        #[cfg(test)]
        if std::env::var_os("ISLEWARD_TOI_DETAIL").is_some() {
            Self::trace_contacts(state, pass, "after");
        }
    }

    fn publish_forces(state: &mut State, events: &dyn EventHandler, pass: Option<&SolvedPass>) {
        state.narrow_phase.emit_contact_force_events(
            state.integration_parameters.dt,
            &state.bodies,
            &state.colliders,
            events,
            pass,
        );
    }

    #[cfg(test)]
    fn trace_contacts(state: &State, pass: &SolvedPass, when: &str) {
        for (edge, pair) in state.narrow_phase.contact_pairs().enumerate() {
            let [Some(a), Some(b)] = [pair.collider1, pair.collider2]
                .map(|h| state.colliders[h].parent().map(|h| &state.bodies[h]))
            else {
                continue;
            };
            for (ordinal, m) in pair.solver_manifolds().iter().enumerate() {
                let rows = m
                    .data
                    .solver_contacts
                    .iter()
                    .map(|s| {
                        let id = s.contact_indices()[0] as usize;
                        let p = &m.points[id];
                        let d = p.data;
                        let arm = if m.data.relative_dominance <= 0 {
                            a.center_of_mass() + d.solver_dp1
                        } else {
                            d.solver_dp1
                        };
                        let vn = (b.velocity_at_point(arm) - a.velocity_at_point(arm))
                            .dot(m.data.normal);
                        (
                            id,
                            p.fid1,
                            p.fid2,
                            p.dist,
                            vn,
                            d.impulse,
                            d.loaded,
                            s.was_loaded(),
                            d.warmstart_impulse,
                        )
                    })
                    .collect::<Vec<_>>();
                eprintln!(
                    "TOI detail {:.17e} {:?} {when} body={:?} e={edge}/{ordinal} graph={} solved={} n={:?} (id,f1,f2,dist,vn,J,loaded,was,W)={rows:?}",
                    pass.window.time,
                    pass.phase,
                    [a.id, b.id],
                    m.data.graph_pos.is_some(),
                    pass.solved(edge, ordinal),
                    m.local_n1
                );
            }
        }
    }

    fn emit_sensor_crossings(state: &State, due: &SweepBatch, events: &dyn EventHandler) {
        for hit in &due.sensors {
            let [a, b] = hit.colliders;
            let [first, second] = hit.colliders.map(|h| &state.colliders[h]);
            if !(first.flags.active_events | second.flags.active_events)
                .contains(ActiveEvents::COLLISION_EVENTS)
            {
                continue;
            }
            let next = [first, second].map(|co| {
                co.parent.map_or(co.pos.0, |parent| {
                    state.bodies[parent.handle].pos.next_position * parent.pos_wrt_parent
                })
            });
            let dispatcher = state.narrow_phase.query_dispatcher();
            let outside = [first.pos.inv_mul(&second.pos), next[0].inv_mul(&next[1])]
                .iter()
                .all(|relative| !first.shape.intersects(&second.shape, relative, dispatcher));
            if !outside {
                continue;
            }
            for event in [
                CollisionEvent::Started(a, b, CollisionEventFlags::SENSOR),
                CollisionEvent::Stopped(a, b, CollisionEventFlags::SENSOR),
            ] {
                events.handle_collision_event(&state.bodies, &state.colliders, event, None);
            }
        }
    }

    fn refresh(
        &mut self,
        state: &mut State,
        hooks: &dyn PhysicsHooks,
        events: &dyn EventHandler,
        timed: Option<ContactQuery<'_>>,
    ) {
        debug_assert!(state.integration_parameters.dt > 0.0);
        self.quarantine.clear();
        let changes = (!matches!(timed, Some(ContactQuery::Impact(..))))
            .then(|| self.apply_user_changes(state));
        let (modified, removed): (&[_], &[_]) = match &changes {
            Some((colliders, removed, _)) => (colliders, removed),
            None => (&[], &[]),
        };
        self.detect_collisions(state, modified, removed, hooks, events, timed);
        if let Some((mut colliders, _, mut bodies)) = changes {
            self.clear_modified_colliders(&mut state.colliders, &mut colliders);
            self.clear_modified_bodies(&mut state.bodies, &mut bodies);
            state.colliders.set_modified(colliders);
            self.interpolate_kinematic_velocities(
                &state.integration_parameters,
                &state.islands,
                &mut state.bodies,
            );
        }
    }

    fn apply_user_changes(
        &mut self,
        state: &mut State,
    ) -> (ModifiedColliders, Vec<ColliderHandle>, ModifiedRigidBodies) {
        let State {
            islands,
            bodies,
            colliders,
            impulse_joints,
            #[cfg(test)]
            ccd_solver,
            ..
        } = state;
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

        let modified_bodies = bodies.take_modified();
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
        #[cfg(test)]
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
        (modified_colliders, removed_colliders, modified_bodies)
    }

    fn commit_drift(&mut self, state: &mut State) {
        let State {
            integration_parameters,
            islands,
            broad_phase,
            bodies,
            colliders,
            ..
        } = state;
        self.advance_to_final_positions(integration_parameters, islands, bodies, colliders);
        self.quarantine.apply_end_step(bodies, colliders);
        self.update_moved_collider_aabbs(integration_parameters, broad_phase);
    }
}

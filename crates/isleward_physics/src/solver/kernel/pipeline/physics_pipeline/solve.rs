// Adapted by Isleward from Rapier b0f27467, src/pipeline/physics_pipeline/solve.rs (Apache-2.0, see LICENSE-RAPIER).
use crate::solver::kernel::State;
use crate::solver::kernel::dynamics::{
    ImpulseJointSet, IntegrationParameters, IslandManager, RigidBodySet,
};
use crate::solver::kernel::geometry::{BroadPhaseBvh, ColliderHandle, ColliderSet, NarrowPhase};
use crate::solver::kernel::math::{Real, Vector};
use crate::solver::kernel::pipeline::{EventHandler, PhysicsHooks};

use super::{
    PhysicsPipeline,
    toi::{ContactQuery, Phase, SolveSelection, SolvedPass},
};

type BodyUpdateChunkResult = (bool, Option<(Real, u32)>, Vec<(u32, bool)>);

impl PhysicsPipeline {
    pub(super) fn detect_collisions(
        &mut self,
        integration_parameters: &IntegrationParameters,
        islands: &mut IslandManager,
        broad_phase: &mut BroadPhaseBvh,
        narrow_phase: &mut NarrowPhase,
        bodies: &mut RigidBodySet,
        colliders: &mut ColliderSet,
        impulse_joints: &ImpulseJointSet,
        modified_colliders: &[ColliderHandle],
        removed_colliders: &[ColliderHandle],
        hooks: &dyn PhysicsHooks,
        events: &dyn EventHandler,
        timed: Option<ContactQuery<'_>>,
    ) {
        // A tree-optimization pass from a previous call may still be pending.
        self.join_deferred_bvh_optimize(broad_phase);

        // Update broad-phase.
        self.broad_phase_events.clear();
        self.edits.update_roots(
            integration_parameters,
            broad_phase,
            narrow_phase,
            bodies,
            colliders,
        );
        broad_phase.update(
            integration_parameters,
            colliders,
            bodies,
            modified_colliders,
            removed_colliders,
            &mut self.broad_phase_events,
        );
        self.edits
            .finish(integration_parameters, broad_phase, bodies, colliders);

        // Run the update's deferred (quality-only) tree optimization on another thread
        // while the narrow phase and solver don't need the tree;
        // joined by `join_deferred_bvh_optimize` before next use.
        if let Some(task) = broad_phase.take_deferred_optimize() {
            // Deferring is unconditional — the tree this step's pair traversal already
            // walked must stay un-optimized until the join, in every build — but the
            // *execution* needs a spare worker. `step` itself runs inside the pool (see
            // `PhysicsPipeline::step`), so on a single-worker pool a detached task would
            // queue behind the join waiting for it: deadlock. Hand those to the join
            // point instead, which runs them inline. With multiple workers, the joining
            // thread can also take over if the Rayon job is still queued.

            if rayon::current_num_threads() > 1 {
                *self.deferred_bvh.get_mut().unwrap() = Some(super::DeferredBvhOptimizeJob::spawn(
                    task,
                    crate::solver::kernel::geometry::DeferredBvhOptimize::run,
                ));
            } else {
                self.deferred_bvh_inline = Some(task);
            }
        }

        narrow_phase.handle_user_changes(
            Some(islands),
            modified_colliders,
            removed_colliders,
            colliders,
            bodies,
            events,
        );
        narrow_phase.register_pairs(
            Some(islands),
            colliders,
            bodies,
            &self.broad_phase_events,
            events,
        );
        narrow_phase.prewake_edit_pairs(islands, bodies, colliders, &self.edits.pairs);
        narrow_phase.compute_contacts(
            integration_parameters.prediction_distance(),
            integration_parameters.normalized_contact_retention
                * integration_parameters.length_unit,
            integration_parameters.dt,
            integration_parameters.allowed_linear_error(),
            integration_parameters.contact_clustering,
            if integration_parameters.contact_recycling {
                integration_parameters.contact_recycle_distance()
            } else {
                0.0
            },
            islands,
            bodies,
            colliders,
            impulse_joints,
            modified_colliders,
            &self.edits.pairs,
            hooks,
            events,
            timed,
        );
        narrow_phase.compute_intersections(
            islands,
            bodies,
            colliders,
            modified_colliders,
            &self.edits.pairs,
            events,
        );
    }

    fn update_sleep_and_forces(
        &mut self,
        gravity: Vector,
        integration_parameters: &IntegrationParameters,
        islands: &mut IslandManager,
        narrow_phase: &mut NarrowPhase,
        bodies: &mut RigidBodySet,
        colliders: &mut ColliderSet,
        impulse_joints: &mut ImpulseJointSet,
    ) {
        // Persistent islands, two tiers: a bounded local dual search settles each removal (proves
        // connectivity — common case, island never marked dirty — or peels the detached side at its cost);
        // the rest falls to the deferred union-find split (one island/step), run before the fused traversal so split bids see the post-split state.
        islands.persistent.resolve_removals(
            bodies,
            colliders,
            narrow_phase,
            impulse_joints,
            integration_parameters.length_unit,
        );
        islands.persistent.run_pending_split(bodies);

        // Single fused traversal of the active bodies: sleep-energy/candidacy update (must
        // run after the narrow-phase wake-ups, before the sleep traversals below) +
        // effective external forces. Pass cost is dominated by body cache lines, not math.
        // OR-reduction over the active bodies: does any awake body request
        // extra substeps? Gates the substep-group partition below.
        let mut any_extra_iterations = false;
        // Persistent-island split-candidate bid: the sleepiest body whose island has
        // pending removals nominates it for next step's (single) split.
        // `(sleepiness, island id)`, ties toward the larger id.
        let mut split_bid: Option<(Real, u32)> = None;
        // Deterministic bid reduction: max score wins; ties break toward the larger
        // island id.
        fn better_bid(best: &mut Option<(Real, u32)>, score: Real, island_id: u32) {
            match *best {
                Some((s, id)) if score < s || (score == s && island_id <= id) => {}
                _ => *best = Some((score, island_id)),
            }
        }
        // Sleep observation for the whole-island decision, run-length
        // compressed: consecutive bodies of the same island fold into one
        // `(island id, all eligible so far)` entry.
        let observe = |rb: &crate::solver::kernel::dynamics::RigidBody,
                       out: &mut Vec<(u32, bool)>| {
            let island_id = rb.ids.island_id;
            if island_id == crate::solver::kernel::dynamics::INVALID_ISLAND {
                return;
            }
            let eligible = rb.activation.is_eligible_for_sleep();
            match out.last_mut() {
                Some((last_id, last_eligible)) if *last_id == island_id => {
                    *last_eligible &= eligible;
                }
                _ => out.push((island_id, eligible)),
            }
        };
        let bid = |rb: &crate::solver::kernel::dynamics::RigidBody,
                   persistent: &crate::solver::kernel::dynamics::PersistentIslands,
                   best: &mut Option<(Real, u32)>| {
            if rb.activation.is_eligible_for_sleep() {
                let island_id = rb.ids.island_id;
                if island_id != crate::solver::kernel::dynamics::INVALID_ISLAND
                    && persistent.split_allowed(island_id)
                {
                    let score = rb.activation.time_since_can_sleep;
                    better_bid(best, score, island_id);
                }
            }
        };
        self.sleep_observations.clear();

        {
            use rayon::prelude::*;
            let dt = integration_parameters.dt;
            let length_unit = integration_parameters.length_unit;
            self.active_body_handles.clear();
            self.active_body_handles.extend(islands.active_bodies());
            let slots = bodies.bodies.slots();
            let persistent = &islands.persistent;
            let chunk_results: Vec<BodyUpdateChunkResult> = self
                .active_body_handles
                .par_chunks(256)
                .map(|chunk| {
                    let mut any_extra = false;
                    let mut chunk_bid = None;
                    let mut observations = Vec::new();
                    for handle in chunk {
                        // SAFETY: each active body belongs to one chunk.
                        let rb = unsafe { slots.claim(handle.0) };
                        IslandManager::update_body_energy(rb, dt, length_unit);
                        let effective_mass = rb.mprops.effective_mass();
                        rb.forces
                            .compute_effective_force_and_torque(gravity, effective_mass);
                        any_extra |= rb.additional_solver_iterations() > 0
                            || rb.additional_pgs_iterations() > 0;
                        bid(rb, persistent, &mut chunk_bid);
                        observe(rb, &mut observations);
                    }
                    (any_extra, chunk_bid, observations)
                })
                .collect();
            // Chunks are collected in order, so the reduction stays deterministic.
            for (any_extra, chunk_bid, observations) in &chunk_results {
                any_extra_iterations |= any_extra;
                if let Some((score, island_id)) = *chunk_bid {
                    better_bid(&mut split_bid, score, island_id);
                }
                self.sleep_observations.extend_from_slice(observations);
            }
        }
        // Promote the winning bid to next step's pending split.
        if let Some((_, island_id)) = split_bid {
            islands.persistent.schedule_split(island_id);
        }
        self.sleep_candidates.clear();
        if self.staged_solver.diagnostics.audit {
            // sleep() 会把累积时间改写为阈值，必须在分岛决定休眠前取样。
            self.sleep_candidates
                .extend(self.active_body_handles.iter().filter_map(|&handle| {
                    let activation = &bodies[handle].activation;
                    activation
                        .is_eligible_for_sleep()
                        .then_some((handle, activation.time_since_can_sleep))
                }));
        }
        // NOTE: islands update must be done after the narrow-phase.
        islands.update_islands(
            bodies,
            colliders,
            narrow_phase,
            impulse_joints,
            &self.sleep_observations,
        );

        // Substep solve-groups: partition the awake body list by effective
        // `additional_solver_iterations`. Must run after `update_islands` (last mutator of the
        // awake list) and before the maintenance below (consumes the body order). No elevated body => one branch.
        islands.update_substep_groups(
            any_extra_iterations,
            bodies,
            narrow_phase,
            colliders,
            impulse_joints,
        );
    }

    pub(super) fn build_islands_and_solve_velocity_constraints(
        &mut self,
        state: &mut State,
        events: &dyn EventHandler,
        mut timed: Option<(&SolveSelection, &mut SolvedPass)>,
    ) {
        let State {
            gravity,
            integration_parameters,
            islands,
            narrow_phase,
            bodies,
            colliders,
            impulse_joints,
            ..
        } = state;
        if timed
            .as_ref()
            .is_some_and(|(s, _)| s.phase == Phase::Impact)
        {
            self.sleep_candidates.clear();
        } else {
            self.update_sleep_and_forces(
                *gravity,
                integration_parameters,
                islands,
                narrow_phase,
                bodies,
                colliders,
                impulse_joints,
            );
        }
        // Incrementally reconcile the persistent per-color solver contact graph with this
        // step's changed contacts. The assemblies consume the buckets directly — nothing
        // is collected, selected or sorted per step.
        narrow_phase.maintain_solver_contact_graph(islands, bodies, colliders);
        if !self.joint_selection_primed {
            impulse_joints.invalidate_selection_memo();
            self.joint_selection_primed = true;
        }
        impulse_joints.select_active_interactions(
            islands,
            bodies,
            &mut self.joint_constraint_indices,
        );
        // Solve the single awake island. The staged solver is the only solver: a parallel
        // build fans the colored constraints across `num_threads` workers; otherwise
        // `num_threads` = 1 and it runs inline, skipping all cross-worker coordination.
        self.staged_solver.diagnostics.clear();
        if let Some(island_id) = islands.awake_island {
            let num_threads = rayon::current_num_threads();
            let (graph, manifold_store, contact_color_masks) = narrow_phase.solver_data();

            let joint_assembly_epoch = impulse_joints.assembly_epoch;
            match &mut timed {
                Some((selection, pass)) => self.staged_solver.init_and_solve_pass(
                    num_threads,
                    island_id,
                    integration_parameters,
                    islands,
                    bodies,
                    graph,
                    &manifold_store,
                    impulse_joints.joints_mut(),
                    &self.joint_constraint_indices,
                    joint_assembly_epoch,
                    contact_color_masks,
                    selection,
                    pass,
                ),
                None => self.staged_solver.init_and_solve(
                    num_threads,
                    island_id,
                    integration_parameters,
                    islands,
                    bodies,
                    graph,
                    &manifold_store,
                    impulse_joints.joints_mut(),
                    &self.joint_constraint_indices,
                    joint_assembly_epoch,
                    contact_color_masks,
                ),
            }
        }
        // Generate contact force events if needed, and update each pair's
        // above-threshold status (the source of `ContactForceEvent::started`).
        narrow_phase.emit_contact_force_events(
            integration_parameters.dt,
            bodies,
            colliders,
            events,
            timed.map(|(_, pass)| &*pass),
        );
    }
}

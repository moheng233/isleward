// Adapted by Isleward from Rapier b0f27467, src/dynamics/solver/staged_island_solver/worker.rs (Apache-2.0, see LICENSE-RAPIER).
use core::sync::atomic::Ordering;

use crate::solver::kernel::dynamics::ccd::ccd_solver::Drift;
use crate::solver::kernel::dynamics::rigid_body::gyroscopic_corrected_angvel;
use crate::solver::kernel::dynamics::solver::contact_constraint::ContactWithCoulombFrictionBuilder;

use crate::solver::kernel::dynamics::solver::solver_body::SOLVER_BODY_ALLOW_FAST_ROTATION;
use crate::solver::kernel::dynamics::solver::solver_contact_graph::ContactRef;
use crate::solver::kernel::dynamics::{
    IntegrationParameters, RigidBody, RigidBodyType, RigidBodyVelocity,
};
use crate::solver::kernel::geometry::ContactManifold;
use crate::solver::kernel::math::Real;
use crate::solver::kernel::pipeline::toi::Phase;
use parry3d_f64::math::SIMD_WIDTH;

use super::delta::{INTERVAL, omitted};
use super::diagnostics::{Rounds, warm_rows};
use super::solve::{SweepMode, solve_pass};
use super::{BODY_BATCH, SharedCtx, chunk_at, claimed, stage_batch};

const MAX_ROTATION: Real = core::f64::consts::FRAC_PI_4;

fn bounded(
    mut velocity: RigidBodyVelocity<Real>,
    params: &IntegrationParameters,
    drift_dt: Real,
    flags: u8,
) -> RigidBodyVelocity<Real> {
    let max_lin = params.max_linear_velocity();
    if max_lin != Real::MAX {
        let n = velocity.linvel.length();
        if n > max_lin {
            velocity.linvel *= max_lin / n;
        }
    }
    if drift_dt > 0. && flags & SOLVER_BODY_ALLOW_FAST_ROTATION == 0 {
        let max_ang = MAX_ROTATION * drift_dt.recip();
        let n = velocity.angvel.length();
        if n > max_ang {
            velocity.angvel *= max_ang / n;
        }
    }
    velocity
}

fn supported_drift(
    rb: &RigidBody,
    solved: RigidBodyVelocity<Real>,
    params: &IntegrationParameters,
    remaining: Real,
    flags: u8,
) -> Option<RigidBodyVelocity<Real>> {
    if !rb.drift_supported
        || rb.drift_excluded
        || remaining <= 0.
        || remaining >= params.dt
        || rb.ccd_vels == rb.vels
        || bounded(rb.vels, params, params.dt, flags) != rb.vels
        || bounded(solved, params, remaining, flags) != solved
    {
        return None;
    }
    let small = |v: RigidBodyVelocity<Real>| {
        (v.linvel.length() + v.angvel.length() * rb.mprops.max_extent()) * params.dt
            <= params.allowed_linear_error()
    };
    let change = solved - rb.vels;
    if !small(rb.ccd_vels - rb.vels) || !small(change) {
        return None;
    }
    if change == RigidBodyVelocity::zero() {
        return Some(rb.ccd_vels);
    }
    // 片首已确定有偏积分轨迹，余程只追加本次实解的速度变化。
    let drift = rb.ccd_vels + change;
    (bounded(drift, params, remaining, flags) == drift).then_some(drift)
}

#[cfg(test)]
#[test]
fn rotation_guard_keeps_the_physical_velocity_and_only_limits_the_path() {
    let p = IntegrationParameters::default();
    let velocity = RigidBodyVelocity {
        linvel: crate::solver::kernel::math::Vector::Y * (2. * p.max_linear_velocity()),
        angvel: crate::solver::kernel::math::Vector::X * (2. * MAX_ROTATION * p.inv_dt()),
    };
    for dt in [0., p.dt - p.dt.next_down(), p.dt / 2., p.dt] {
        let limited = bounded(velocity, &p, dt, 0);
        let unrestricted = bounded(velocity, &p, dt, SOLVER_BODY_ALLOW_FAST_ROTATION);
        assert_eq!(limited.linvel.y, p.max_linear_velocity());
        assert_eq!(unrestricted.linvel, limited.linvel);
        assert_eq!(unrestricted.angvel, velocity.angvel);
        if dt == p.dt {
            assert_eq!(limited.angvel.x, MAX_ROTATION * p.inv_dt());
        } else {
            assert_eq!(limited.angvel, velocity.angvel);
        }
    }
}

pub(super) unsafe fn run_worker(ctx: &SharedCtx, worker_id: usize) -> usize {
    let sync = ctx.sync;
    let impact = ctx.phase == Some(Phase::Impact);
    let solver_bodies = &ctx.solver_bodies;
    let mut warm_count = 0;
    let num_chunks = ctx.num_chunks;
    #[cfg(test)]
    let trace = ctx.sync.num_workers == 1 && std::env::var_os("ISLEWARD_TOI_DETAIL").is_some();
    let all_chunks = 0..num_chunks;
    let all_island_bodies = 0..ctx.island_bodies.len();
    // The caller's stage ordinal; every worker passes the same sequence of
    // stage sites, so ordinals agree by construction. See `StageSync`.
    let mut stage = 0;

    /*
     * Stage: initialize solver bodies and their velocity increments (parallel over
     * claimed body slots; each writes solver-body slot i for island body i).
     */
    {
        let all_fill_slots = 0..ctx.island_bodies.len();
        let stage_work = all_fill_slots.end;
        let mut done = 0;
        while let Some(claimed) = sync.claim(stage, &all_fill_slots, BODY_BATCH, worker_id) {
            let claimed_len = claimed.len();
            for i in claimed {
                let handle = ctx.island_bodies[i];
                // SAFETY: the island assigns each body a unique slot.
                let rb = unsafe { ctx.bodies.claim(handle.0) };
                debug_assert_eq!(rb.ids.active_set_id, i as u32);
                solver_bodies.copy_from(i, rb);
                if impact {
                    continue;
                }

                // The per-substep external-force increment, baked with the
                // slot's group substep dt (groups are few; the scan is cheap).
                let slot_dt = ctx
                    .groups
                    .iter()
                    .find(|g| g.bodies.contains(&i))
                    .map(|g| g.dt)
                    .unwrap_or(ctx.groups[0].dt);
                let incr = unsafe { &mut *ctx.increments[i].as_ptr() };
                incr.angular = rb.mprops.effective_world_inv_inertia * rb.forces.torque * slot_dt;
                incr.linear = rb.forces.force * rb.mprops.effective_inv_mass * slot_dt;

                // Gyroscopic forces (3D) are applied per-substep by the increment
                // stage; record the body's diagonal local inertia here.

                {
                    let gyro = unsafe { &mut *ctx.gyro[i].as_ptr() };
                    // Only dynamic bodies: a kinematic body's velocity is
                    // user-prescribed and must not be altered by the solver.
                    if rb.forces.gyroscopic_forces_enabled && rb.is_dynamic() && !rb.is_sleeping() {
                        gyro.principal_inertia = rb.mprops.local_mprops.principal_inertia();
                        gyro.inv_principal_inertia = rb.mprops.local_mprops.inv_principal_inertia;
                        gyro.principal_frame = rb.mprops.local_mprops.principal_inertia_local_frame;
                        gyro.enabled = true;
                        // SAFETY: shared atomic; claimed slots make the writes disjoint.
                        ctx.any_gyroscopic.store(true, Ordering::Relaxed);
                    } else {
                        gyro.enabled = false;
                    }
                }
            }
            done += claimed_len;
        }
        // One completion flush per worker per stage: per-batch RMWs on the
        // shared counter measurably throttle scalar builds (4x the chunks).
        sync.complete(stage, done, stage_work);
        stage = sync.sync(stage, stage_work);
    }

    /*
     * Stage: generate SIMD contact constraints (parallel over claimed chunk slots).
     */
    {
        let mut done = 0;
        let mut local_bouncy = false;
        while let Some(claimed) = sync.claim(
            stage,
            &all_chunks,
            stage_batch(all_chunks.end, sync.num_workers),
            worker_id,
        ) {
            let claimed_len = claimed.len();
            let claim_end = claimed.end;
            for chunk_id in claimed {
                // Software prefetch: `store.get` walks a dependent edge → pair → manifold chain
                // per lane and the random-order misses otherwise serialize. Pair headers at
                // distance 2, manifolds at distance 1 (their address needs the header in cache).
                if chunk_id + 2 < claim_end {
                    for r in chunk_at(ctx.chunk_segments, chunk_id + 2) {
                        ctx.store.prefetch_pair(r);
                    }
                }
                if chunk_id + 1 < claim_end {
                    for r in chunk_at(ctx.chunk_segments, chunk_id + 1) {
                        ctx.store.prefetch_manifold(r);
                    }
                }
                // The chunk lanes are the (edge, ordinal) addresses the
                // constraint stores per lane (PADDING for unused lanes, whose
                // manifold gather replicates lane 0).
                let cref_ids = chunk_at(ctx.chunk_segments, chunk_id);
                let manifold_refs: [&ContactManifold; SIMD_WIDTH] = core::array::from_fn(|ii| {
                    let r = if cref_ids[ii].is_padding() {
                        cref_ids[0]
                    } else {
                        cref_ids[ii]
                    };
                    ctx.store.get(r)
                });
                // SAFETY: reads solver bodies (no other writer during this stage),
                //         writes the claimed constraint slot only.

                let builder = unsafe { &mut *ctx.coulomb_builders[chunk_id].as_ptr() };
                let constraint = unsafe { &mut *ctx.coulomb_constraints[chunk_id].as_ptr() };
                ContactWithCoulombFrictionBuilder::generate(
                    cref_ids,
                    manifold_refs,
                    solver_bodies,
                    builder,
                    constraint,
                );
                local_bouncy |= builder.has_bouncy_seed(constraint.num_contacts);
            }
            done += claimed_len;
        }
        // Publish this worker's restitution-seed sightings BEFORE the completion flush so
        // every worker reads a settled value after the stage barrier.
        if local_bouncy {
            ctx.any_bouncy.store(true, Ordering::Relaxed);
        }
        // One completion flush per worker per stage: per-batch RMWs on the
        // shared counter measurably throttle scalar builds (4x the chunks).
        sync.complete(stage, done, num_chunks);
        stage = sync.sync(stage, num_chunks);
    }

    /*
     * Group ring: each substep solve-group runs its whole substep loop in turn on its own
     * slots/chunks/colors/builders. Groups are ordered by decreasing substep count, so
     * lower-cadence groups see higher-cadence bodies at end-of-step poses; every worker walks
     * the identical group/substep/stage sequence, keeping the `StageSync` ordinals in lockstep.
     */
    // Whether any island body has gyroscopic forces enabled. Set by the body-copy
    // stage above and published by its barrier, so every worker reads the same
    // value; gyro-free islands (the common case) skip the per-substep pass.

    let has_gyroscopic = ctx.any_gyroscopic.load(Ordering::Relaxed);
    // Whether any contact constraint captured a restitution seed, published by the
    // constraint-generation barrier so every worker agrees. Bounce-free steps (the common
    // case) skip the end-of-step restitution stages entirely.
    let has_bouncy = ctx.any_bouncy.load(Ordering::Relaxed);

    for (group_index, group) in ctx.groups.iter().enumerate() {
        let mut supports = super::support::Supports::default();
        // This group's substep parameters: identical to `base_params` except
        // for the substep dt. Everything dt-derived downstream (soft erp/cfm,
        // rhs, speculative terms, integration) recomputes from this copy.
        let mut gparams = *ctx.base_params;
        gparams.dt = group.dt;
        let params = &gparams;
        let erp = if impact {
            [0.; 2]
        } else {
            params.contact_erp_inv_dt()
        };
        let num_substeps = group.num_substeps;
        // This group's claim domains; single-group they span everything, except `group_bodies`
        // (island slots only — the omitted padding tail slots hold zero velocities and
        // increments, so skipping them is behavior-preserving).
        let group_slots = group.bodies.clone();
        let num_group_bodies = group_slots.len();
        let num_joint_chunks = group.joint_chunks.len();
        let joint_builders = group.joint_builders.clone();
        // Update-stage virtual claim domain: this group's contact chunks,
        // then its SIMD joint chunks, then its scalar joint builders.
        let group_chunks_len = group.chunks.len();
        let all_updates = 0..group_chunks_len + num_joint_chunks + joint_builders.len();
        let observe = !ctx.observations.rounds.is_empty() && group_chunks_len != 0;
        let mut biased = 0;
        let mut stabilization = 0_usize;

        for substep_id in 0..num_substeps {
            let solved_dt = substep_id as Real * params.dt;

            /*
             * Stage: apply velocity increments (parallel over claimed body slots).
             */
            if !impact {
                let stage_work = num_group_bodies;
                let mut done = 0;
                while let Some(claimed) = sync.claim(stage, &group_slots, BODY_BATCH, worker_id) {
                    let claimed_len = claimed.len();
                    for i in claimed.clone() {
                        let incr = ctx.increments[i].get();
                        let mut vels = solver_bodies.vels[i].get();
                        vels.linear += incr.linear;
                        vels.angular += incr.angular;

                        // Per-substep gyroscopic correction (applied every substep
                        // to keep long, skinny bodies stable), using the
                        // orientation integrated by the previous substep.

                        if has_gyroscopic {
                            let gyro = ctx.gyro[i].get();
                            if gyro.enabled {
                                // World-space principal axes = body rotation ∘ principal frame.
                                let principal_axes =
                                    solver_bodies.poses[i].get().rotation * gyro.principal_frame;
                                let angular = vels.angular;
                                vels.angular = gyroscopic_corrected_angvel(
                                    angular,
                                    principal_axes,
                                    gyro.principal_inertia,
                                    gyro.inv_principal_inertia,
                                    params.dt,
                                );
                            }
                        }
                        ctx.observations.free_motion(
                            i,
                            (ctx.island_bodies[i], incr.linear, vels.linear, vels.angular),
                        );
                        solver_bodies.vels[i].set(vels);
                    }
                    if num_substeps == 1 && !ctx.joint_samples.slots.is_empty() {
                        ctx.joint_samples.record(claimed, solver_bodies.vels);
                    }
                    done += claimed_len;
                }
                // One completion flush per worker per stage: per-batch RMWs on the
                // shared counter measurably throttle scalar builds (4x the chunks).
                sync.complete(stage, done, stage_work);
                stage = sync.sync(stage, stage_work);
            }

            /*
             * Stage: update constraints from builders (parallel; contact chunks first, then
             * scalar joint builders — each writes only its own constraint slot/rows).
             */
            {
                // NOTE: when warm-starting is enabled (the common case), the contact
                //       constraint updates are fused into the warmstart stage below so
                //       each constraint is only swept once per substep.
                let fused_contact_update = params.warmstart_coefficient != 0.0;
                let update_domain = if fused_contact_update {
                    group_chunks_len..all_updates.end
                } else {
                    all_updates.clone()
                };
                let stage_work = update_domain.len();
                let mut done = 0;
                while let Some(claimed) = sync.claim(
                    stage,
                    &update_domain,
                    stage_batch(update_domain.end - update_domain.start, sync.num_workers),
                    worker_id,
                ) {
                    let claimed_len = claimed.len();
                    for idx in claimed {
                        if idx >= group_chunks_len + num_joint_chunks {
                            // SAFETY: each builder is claimed by exactly one worker per
                            // stage and only writes itself (substep-0 GS recording) and
                            // its own constraint rows.
                            let id =
                                joint_builders.start + (idx - group_chunks_len - num_joint_chunks);
                            let builder = unsafe { &mut *ctx.joint_builders[id].as_ptr() };
                            let rows = ctx.joint_rows[id].clone();
                            let warmstart_joints = params
                                .warmstart_joints
                                .then_some(params.warmstart_coefficient);
                            builder.update(
                                params,
                                substep_id,
                                warmstart_joints,
                                solver_bodies,
                                unsafe { super::claimed(&ctx.joint_constraints[rows]) },
                            );
                            continue;
                        }
                        if idx >= group_chunks_len {
                            // SIMD joint chunk of this group.
                            // SAFETY: same as the scalar builders.
                            let id = group.joint_chunks.start + (idx - group_chunks_len);
                            let builder = unsafe { &mut *ctx.simd_builders[id].as_ptr() };
                            let rows = ctx.joint_chunk_rows[id].clone();
                            let warmstart_joints = params
                                .warmstart_joints
                                .then_some(params.warmstart_coefficient);
                            builder.update(
                                params,
                                substep_id,
                                warmstart_joints,
                                solver_bodies,
                                unsafe { super::claimed(&ctx.simd_constraints[rows]) },
                            );
                            continue;
                        }

                        let chunk_id = group.chunks.start + idx;

                        let builder = unsafe { &*ctx.coulomb_builders[chunk_id].as_ptr() };
                        let constraint =
                            unsafe { &mut *ctx.coulomb_constraints[chunk_id].as_ptr() };
                        builder.update(params, erp, solved_dt, solver_bodies, constraint);
                        ctx.observations.observe_seeds(chunk_id, constraint);
                    }
                    done += claimed_len;
                }
                // One completion flush per worker per stage: per-batch RMWs on the
                // shared counter measurably throttle scalar builds (4x the chunks).
                sync.complete(stage, done, stage_work);
                stage = sync.sync(stage, stage_work);
            }

            /*
             * Stages: warmstart, color by color (parallel within a color: constraints of a
             * same color write disjoint solver bodies).
             */
            if params.warmstart_coefficient != 0.0 {
                let mut warmstart = |chunk_id: usize| {
                    // SAFETY: 同色按块独占；溢出只有 worker 0 执行。
                    let builder = unsafe { &*ctx.coulomb_builders[chunk_id].as_ptr() };
                    let constraint = unsafe { &mut *ctx.coulomb_constraints[chunk_id].as_ptr() };
                    builder.update(params, erp, solved_dt, solver_bodies, constraint);
                    if substep_id == 0 {
                        warm_count += warm_rows(constraint);
                        ctx.observations.observe_seeds(chunk_id, constraint);
                    }
                    constraint.warmstart(solver_bodies);
                };
                for (_, color) in &ctx.color_ranges[group.colors.clone()] {
                    let mut done = 0;
                    while let Some(claimed) = sync.claim(
                        stage,
                        color,
                        stage_batch(color.end - color.start, sync.num_workers),
                        worker_id,
                    ) {
                        let claimed_len = claimed.len();
                        for chunk_id in claimed {
                            warmstart(chunk_id);
                        }
                        done += claimed_len;
                    }
                    // One completion flush per worker per stage: per-batch RMWs on the
                    // shared counter measurably throttle scalar builds (4x the chunks).
                    sync.complete(stage, done, color.len());
                    stage = sync.sync(stage, color.len());
                }

                // Overflow contacts, exclusively on worker 0
                // (fused update + warmstart, like the colored chunks above).
                if worker_id == 0 {
                    for chunk_id in group.overflow.clone() {
                        warmstart(chunk_id);
                    }
                    sync.complete(stage, 1, 1);
                }
                stage = sync.sync(stage, 1);
            }

            /*
             * Stages: solve with bias. The group's count includes the extra iterations its bodies
             * request (`RigidBody::additional_pgs_iterations`), so
             * the substep's constraints converge against each other at the same positions.
             */
            for pgs_iter in 0..group.num_pgs_iterations {
                // Joint warm-starting is fused into the first biased pass: each claimed joint
                // applies its warm impulse right before being solved.
                let warmstart_joints = params.warmstart_joints && pgs_iter == 0;
                let sample = observe
                    && substep_id + 1 == num_substeps
                    && params.num_internal_stabilization_iterations == 0
                    && pgs_iter + 1 == group.num_pgs_iterations;
                if sample {
                    stage = ctx.sample_sweep(stage, worker_id, group);
                }
                stage = unsafe {
                    solve_pass(
                        ctx,
                        group_index,
                        worker_id,
                        stage,
                        SweepMode::Biased { warmstart_joints },
                        params,
                        &mut supports,
                    )
                };
                biased += 1;
                if sample {
                    stage = ctx.sample_sweep(stage, worker_id, group);
                }
            }

            /*
             * Stage: integrate positions (parallel over claimed body slots).
             */
            if !impact {
                let mut done = 0;
                while let Some(claimed) = sync.claim(stage, &group_slots, BODY_BATCH, worker_id) {
                    let claimed_len = claimed.len();
                    for i in claimed {
                        let vels = solver_bodies.vels[i].get();
                        let pose = unsafe { &mut *solver_bodies.poses[i].as_ptr() };
                        let new_vels = RigidBodyVelocity {
                            linvel: vels.linear,
                            angvel: vels.angular,
                        };
                        let limited = bounded(
                            new_vels,
                            ctx.base_params,
                            ctx.drift_dt,
                            solver_bodies.flags[i].get(),
                        );
                        if ctx.phase == Some(Phase::Kick) {
                            let body = ctx.island_bodies[i];
                            // SAFETY: body slots are owned by the corresponding group claims.
                            let rb = unsafe { ctx.bodies.claim(body.0) };
                            rb.ccd_vels = if rb.is_dynamic() { limited } else { rb.vels };
                            rb.drift_supported = false;
                            rb.drift_excluded =
                                limited != new_vels || rb.damping != Default::default();
                            let path = Drift {
                                body,
                                time: 0.,
                                pose: rb.pos.position,
                                local_com: rb.local_center_of_mass(),
                                linear: rb.ccd_vels.linvel,
                                angular: rb.ccd_vels.angvel,
                            };
                            let at_end = path.at(params.dt);
                            pose.translation = at_end * path.local_com;
                            pose.rotation = at_end.rotation;
                        } else {
                            let vel = unsafe { &mut *solver_bodies.vels[i].as_ptr() };
                            vel.linear = limited.linvel;
                            vel.angular = limited.angvel;
                            limited.integrate_linearized(
                                params.dt,
                                &mut pose.translation,
                                &mut pose.rotation,
                            );
                        }
                    }
                    done += claimed_len;
                }
                // One completion flush per worker per stage: per-batch RMWs on the
                // shared counter measurably throttle scalar builds (4x the chunks).
                sync.complete(stage, done, num_group_bodies);
                stage = sync.sync(stage, num_group_bodies);
            }

            /*
             * Stages: solve without bias.
             */
            let budget = params.num_internal_stabilization_iterations;
            let mut iteration = 0;
            while iteration < budget {
                // 无偏迭代只改速度和冲量，姿态到下一子步才会再变。
                let mode = if iteration == 0 {
                    SweepMode::RemoveBias {
                        solved_dt: if impact { 0. } else { solved_dt + params.dt },
                    }
                } else if impact
                    && group_chunks_len != 0
                    && iteration + 2 >= INTERVAL
                    && iteration + 1 < budget
                {
                    SweepMode::Incremental {
                        round: iteration + 1,
                    }
                } else {
                    SweepMode::Unbiased
                };
                let sample = observe
                    && substep_id + 1 == num_substeps
                    && iteration + 1 == params.num_internal_stabilization_iterations;
                if sample {
                    stage = ctx.sample_sweep(stage, worker_id, group);
                }
                stage = unsafe {
                    solve_pass(
                        ctx,
                        group_index,
                        worker_id,
                        stage,
                        mode,
                        params,
                        &mut supports,
                    )
                };
                stabilization += 1;
                #[cfg(test)]
                if trace
                    && (stabilization.is_power_of_two()
                        || iteration + 1 == params.num_internal_stabilization_iterations)
                {
                    let velocities: Vec<_> = ctx
                        .island_bodies
                        .iter()
                        .enumerate()
                        .take(8)
                        .map(|(i, &h)| {
                            let v = solver_bodies.vels[i].get();
                            (h, v.linear, v.angular)
                        })
                        .collect();
                    eprintln!(
                        "TOI solve phase={:?} iteration={stabilization} {velocities:?}",
                        ctx.phase
                    );
                }
                if sample {
                    stage = ctx.sample_sweep(stage, worker_id, group);
                }
                iteration += 1;
                if impact
                    && (iteration + 1).is_multiple_of(INTERVAL)
                    && ctx.repeat_at.load(Ordering::Relaxed) == iteration
                {
                    iteration += omitted(iteration, budget);
                }
            }
        }
        if observe && worker_id == 0 {
            ctx.observations.rounds[group_index].set(Rounds::Observed(biased, stabilization));
        }

        /*
         * Stages: end-of-step restitution, color by color (box2d-style). Applied ONCE after
         * all substeps, gated on the point having applied an impulse: inside the substep rhs
         * the speculative `dist * inv_dt` slack would truncate the bounce.
         */
        if has_bouncy {
            for (_, color) in &ctx.color_ranges[group.colors.clone()] {
                let mut done = 0;
                while let Some(claimed) = sync.claim(
                    stage,
                    color,
                    stage_batch(color.end - color.start, sync.num_workers),
                    worker_id,
                ) {
                    let claimed_len = claimed.len();
                    for chunk_id in claimed {
                        // SAFETY: constraints of a same color touch pairwise-disjoint bodies.

                        let builder = unsafe { &*ctx.coulomb_builders[chunk_id].as_ptr() };
                        builder.apply_restitution(
                            unsafe { &mut *ctx.coulomb_constraints[chunk_id].as_ptr() },
                            solver_bodies,
                        );
                    }
                    done += claimed_len;
                }
                // One completion flush per worker per stage (see the warmstart stages).
                sync.complete(stage, done, color.len());
                stage = sync.sync(stage, color.len());
            }

            // Overflow contacts, exclusively on worker 0.
            if worker_id == 0 {
                for chunk_id in group.overflow.clone() {
                    let builder = unsafe { &*ctx.coulomb_builders[chunk_id].as_ptr() };
                    builder.apply_restitution(
                        unsafe { &mut *ctx.coulomb_constraints[chunk_id].as_ptr() },
                        solver_bodies,
                    );
                }
                sync.complete(stage, 1, 1);
            }
            stage = sync.sync(stage, 1);
        }
    }

    /*
     * Stage: write impulses back to the manifolds (parallel; each chunk writes only its own
     * manifolds, padding lanes skipped). Worker 0 writes the disjoint joint impulses.
     */
    {
        let mut done = 0;
        while let Some(claimed) = sync.claim(
            stage,
            &all_chunks,
            stage_batch(all_chunks.end, sync.num_workers),
            worker_id,
        ) {
            let claimed_len = claimed.len();
            let claim_end = claimed.end;
            // Same two-distance software prefetch as the constraint-generation
            // stage: the impulse writeback walks the same dependent
            // edge → pair → manifold chain per lane.
            let manifold_ids_of = |chunk_id: usize| -> [ContactRef; SIMD_WIDTH] {
                unsafe { (*ctx.coulomb_constraints[chunk_id].as_ptr()).manifold_id }
            };
            for chunk_id in claimed {
                if chunk_id + 2 < claim_end {
                    for r in manifold_ids_of(chunk_id + 2) {
                        ctx.store.prefetch_pair(r);
                    }
                }
                if chunk_id + 1 < claim_end {
                    for r in manifold_ids_of(chunk_id + 1) {
                        ctx.store.prefetch_manifold(r);
                    }
                }

                unsafe {
                    (*ctx.coulomb_constraints[chunk_id].as_ptr())
                        .writeback_impulses(ctx.store, !impact)
                };
            }
            done += claimed_len;
        }
        // One completion flush per worker per stage: per-batch RMWs on the
        // shared counter measurably throttle scalar builds (4x the chunks).
        sync.complete(stage, done, num_chunks + 1);

        if worker_id == 0 {
            // SAFETY: only worker 0 touches joint rows and edges during writeback.
            let joints = unsafe { claimed(ctx.joints) };
            for c in unsafe { claimed(ctx.joint_constraints) } {
                c.writeback_impulses(joints);
            }
            for c in unsafe { claimed(ctx.simd_constraints) } {
                c.writeback_impulses(joints);
            }
            sync.complete(stage, 1, num_chunks + 1);
        }
        stage = sync.sync(stage, num_chunks + 1);
    }

    /*
     * Stage: write velocities and poses back to the rigid-bodies (parallel over
     * claimed island bodies; each writes its own rigid-body).
     */
    {
        let base_params = ctx.base_params;
        let mut done = 0;
        while let Some(claimed) = sync.claim(stage, &all_island_bodies, BODY_BATCH, worker_id) {
            let claimed_len = claimed.len();
            for i in claimed {
                if impact && !ctx.selected[i] {
                    continue;
                }
                let handle = ctx.island_bodies[i];
                // SAFETY: the same unique slots as in the initialization stage.
                let rb = unsafe { ctx.bodies.claim(handle.0) };
                debug_assert_eq!(rb.ids.active_set_id, i as u32);
                let solver_vels = solver_bodies.vels[i].get();
                let solver_poses = solver_bodies.poses[i].get();

                let mut new_vels = RigidBodyVelocity {
                    linvel: solver_vels.linear,
                    angvel: solver_vels.angular,
                };
                if impact {
                    let flags = solver_bodies.flags[i].get();
                    let drift = supported_drift(rb, new_vels, base_params, ctx.drift_dt, flags);
                    rb.drift_supported = drift.is_some();
                    rb.vels = new_vels;
                    rb.ccd_vels = drift
                        .unwrap_or_else(|| bounded(new_vels, base_params, ctx.drift_dt, flags));
                    continue;
                }
                if ctx.phase == Some(Phase::Kick) && !rb.is_dynamic() {
                    continue;
                }
                new_vels = new_vels.apply_damping(base_params.dt, &rb.damping);
                rb.vels = new_vels;
                if ctx.phase == Some(Phase::Kick) {
                    continue;
                }

                // NOTE: if it's a position-based kinematic body, don't writeback as we want
                //       to preserve exactly the value given by the user (it might not be
                //       exactly equal to the integrated position because of rounding errors).
                if rb.body_type != RigidBodyType::KinematicPositionBased {
                    let local_com = -rb.mprops.local_mprops.local_com;
                    rb.pos.next_position = solver_poses.pose().prepend_translation(local_com);
                }

                // Capture the post-solve velocity used by the CCD sweep — for *every* dynamic
                // body (fast bodies get CCD vs fixed colliders by default).
                if rb.is_dynamic() {
                    rb.ccd_vels = rb
                        .pos
                        .interpolate_velocity(base_params.inv_dt(), rb.local_center_of_mass());

                    // Fused post-solve CCD activation (fast-body criterion on the
                    // solved motion): replaces the pipeline's serial post-solve
                    // walk over every active body.
                    let moving_fast = rb.ccd.is_moving_fast_with_next_position(
                        base_params.dt,
                        &rb.ccd_vels,
                        &rb.pos,
                        rb.mprops.local_mprops.local_com,
                        rb.mprops.max_extent(),
                    );
                    rb.ccd.ccd_active = moving_fast;
                    if moving_fast {
                        // SAFETY: shared atomic; claimed slots make the flag
                        // writes disjoint.
                        ctx.any_ccd_active.store(true, Ordering::Relaxed);
                    }
                } else {
                    rb.ccd_vels = RigidBodyVelocity::zero();
                }
            }
            done += claimed_len;
        }
        // One completion flush per worker per stage: per-batch RMWs on the
        // shared counter measurably throttle scalar builds (4x the chunks).
        sync.complete(stage, done, all_island_bodies.end);
        sync.sync(stage, all_island_bodies.end);
    }
    warm_count
}

// Adapted by Isleward from Rapier b0f27467, src/dynamics/solver/staged_island_solver/solve.rs (Apache-2.0, see LICENSE-RAPIER).
use crate::solver::kernel::dynamics::IntegrationParameters;
use crate::solver::kernel::math::Real;

use super::{SharedCtx, claimed, delta::INTERVAL, stage_batch};

#[derive(Clone, Copy)]
pub(super) enum SweepMode {
    Biased { warmstart_joints: bool },
    RemoveBias { solved_dt: Real },
    Unbiased,
    Incremental { round: usize },
}

pub(super) unsafe fn solve_pass(
    ctx: &SharedCtx,
    group_index: usize,
    worker_id: usize,
    mut stage: usize,
    mode: SweepMode,
    params: &IntegrationParameters,
    supports: &mut super::support::Supports,
) -> usize {
    let group = &ctx.groups[group_index];
    let sync = ctx.sync;
    let warmstart_joints = matches!(
        mode,
        SweepMode::Biased {
            warmstart_joints: true
        }
    );

    // Optionally, friction can be solved only in the unbiased pass
    // ("no friction when applying bias"), unless there is no unbiased pass.
    let solve_friction = !matches!(mode, SweepMode::Biased { .. })
        || ctx.base_params.friction_in_bias_pass
        || ctx.base_params.num_internal_stabilization_iterations == 0;

    // Helpers solving one scalar joint (all its rows), one SIMD joint chunk, or
    // one contact chunk.
    let solve_joint = |joint_id: usize| {
        // SAFETY: constraints of a same color (or claimed by worker 0's exclusive
        // overflow stage) touch bodies no other concurrent constraint touches.
        let rows = ctx.joint_rows[joint_id].clone();
        for c in unsafe { claimed(&ctx.joint_constraints[rows]) } {
            if matches!(mode, SweepMode::RemoveBias { .. }) {
                c.remove_bias_from_rhs();
            }
            if warmstart_joints {
                c.warmstart(&ctx.solver_bodies);
            }
            c.solve(&ctx.solver_bodies);
        }
    };
    let solve_joint_chunk = |chunk_id: usize| {
        // SAFETY: same argument as `solve_joint`; the lanes of a chunk share a color, so are
        // pairwise body-disjoint (padding lanes replicate lane 0 and recompute its exact
        // values, so their duplicated scatter is value-identical).
        let rows = ctx.joint_chunk_rows[chunk_id].clone();
        for c in unsafe { claimed(&ctx.simd_constraints[rows]) } {
            if matches!(mode, SweepMode::RemoveBias { .. }) {
                c.remove_bias_from_rhs();
            }
            if warmstart_joints {
                c.warmstart(&ctx.solver_bodies);
            }
            c.solve(&ctx.solver_bodies);
        }
    };
    let solve_chunk = |chunk_id: usize| {
        // SAFETY: same argument as `solve_joint`.
        let solver_bodies = &ctx.solver_bodies;

        let c = unsafe { &mut *ctx.coulomb_constraints[chunk_id].as_ptr() };
        if let SweepMode::RemoveBias { solved_dt } = mode {
            let builder = unsafe { &*ctx.coulomb_builders[chunk_id].as_ptr() };
            builder.update_rhs_wo_bias(params, solved_dt, solver_bodies, c);
        }
        if let SweepMode::Incremental { round } = mode
            && round >= INTERVAL
            && group.chunks.len() > 1
        {
            // 与约束块共用同一独占声明，检查点由末尾的串行阶段发布。
            let delta = unsafe { &mut *ctx.deltas[chunk_id].as_ptr() };
            delta.project(c, solver_bodies, round.is_multiple_of(INTERVAL));
        } else {
            c.solve(solver_bodies, true, solve_friction);
        }
    };

    // ALL joints (colored and overflow) solve BEFORE any contact in every pass: the last
    // constraint solved on a body wins its velocity residual and contacts must win, else a joint
    // re-imposed after a heavier body's contacts lets it push through (heavy cube on a spring-hung
    // ball).

    // Joint color stages (ascending color id; parallel within a color:
    // constraints of a color touch pairwise-disjoint bodies). Only this group's
    // slices of the layout tables participate.
    for (_, joint_range) in &ctx.joint_color_ranges[group.joint_colors.clone()] {
        let virt = 0..joint_range.end - joint_range.start;
        let mut done = 0;
        while let Some(claimed) = sync.claim(
            stage,
            &virt,
            stage_batch(virt.end, sync.num_workers),
            worker_id,
        ) {
            let claimed_len = claimed.len();
            for idx in claimed {
                solve_joint_chunk(joint_range.start + idx);
                // Without SIMD, the joint color ranges hold scalar builders.
            }
            done += claimed_len;
        }
        // One completion flush per worker per stage: per-batch RMWs on the
        // shared counter measurably throttle scalar builds (4x the chunks).
        sync.complete(stage, done, virt.end);
        stage = sync.sync(stage, virt.end);
    }

    // Overflow joints are solved exclusively by
    // worker 0 (they write body velocities, so no other worker may access solver bodies
    // concurrently: they wait at the barrier). Skipped entirely when empty (the jointless case).
    if !group.joint_overflow.is_empty() {
        if worker_id == 0 {
            for joint_id in group.joint_overflow.clone() {
                solve_joint(joint_id);
            }
            sync.complete(stage, 1, 1);
        }
        stage = sync.sync(stage, 1);
    }

    // Contact color stages (ascending color id).
    for (_, chunk_range) in &ctx.color_ranges[group.colors.clone()] {
        let virt = 0..chunk_range.end - chunk_range.start;
        let mut done = 0;
        while let Some(claimed) = sync.claim(
            stage,
            &virt,
            stage_batch(virt.end, sync.num_workers),
            worker_id,
        ) {
            let claimed_len = claimed.len();
            for idx in claimed {
                solve_chunk(chunk_range.start + idx);
            }
            done += claimed_len;
        }
        // One completion flush per worker per stage (see the joint stages above).
        sync.complete(stage, done, virt.end);
        stage = sync.sync(stage, virt.end);
    }

    // Overflow contacts are solved exclusively by worker 0. Unlike the
    // joint overflow stage this one is unconditional: it doubles as the pass'
    // trailing barrier so every worker leaves solve_pass in lockstep.
    if worker_id == 0 {
        for chunk_id in group.overflow.clone() {
            solve_chunk(chunk_id);
        }
        let checkpoint = match mode {
            SweepMode::Incremental { round }
                if (round + 1).is_multiple_of(INTERVAL)
                    && round + INTERVAL < params.num_internal_stabilization_iterations =>
            {
                Some(round)
            }
            _ => None,
        };
        if group.chunks.len() > 1 || checkpoint.is_some() {
            // 各色和溢出行已完成，只有本线程可以同时访问轻体两侧的冲量槽。
            let chunks = unsafe { claimed(&ctx.coulomb_constraints[group.chunks.clone()]) };
            if group.chunks.len() > 1 {
                supports.solve(chunks, &ctx.solver_bodies);
            }
            if let Some(round) = checkpoint {
                unsafe { ctx.checkpoint(chunks, round) };
            }
        }
        sync.complete(stage, 1, 1);
    }
    sync.sync(stage, 1)
}

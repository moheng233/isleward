// Adapted by Isleward from Rapier b0f27467, src/dynamics/solver/staged_island_solver/mod.rs (Apache-2.0, see LICENSE-RAPIER).
#[cfg(any(test, feature = "avbd"))]
mod avbd;
mod delta;
mod diagnostics;
mod helpers;
mod init;
mod joints;
mod layout;
#[cfg(feature = "adaptive-merge")]
mod merging;
mod prediction;
mod solve;
mod support;
mod sync;
mod worker;

use core::cell::Cell;
use core::ops::Range;
use core::sync::atomic::{AtomicBool, AtomicUsize};

use super::joint_constraint::{
    JointConstraint, JointConstraintBuilder, JointConstraintBuilderSimd,
};
use super::solver_body::{SolverBodies, SolverVel};
use super::velocity_solver::GyroParams;
use crate::solver::kernel::data::Claims;
use crate::solver::kernel::dynamics::ccd::ccd_solver::Window;
use crate::solver::kernel::dynamics::solver::contact_constraint::ContactConstraintsSet;
use crate::solver::kernel::dynamics::solver::interaction_groups::ParallelInteractionGroups;
use crate::solver::kernel::dynamics::solver::manifold_store::ManifoldStore;
use crate::solver::kernel::dynamics::solver::solver_contact_graph::ContactRef;
use crate::solver::kernel::dynamics::solver::{JointConstraintsSet, VelocitySolver};
use crate::solver::kernel::dynamics::{
    IntegrationParameters, JointGraphEdge, JointIndex, RigidBody, RigidBodyHandle,
};
use crate::solver::kernel::math::Real;
use crate::solver::kernel::pipeline::toi::JointFreeVelocity;
use parry3d_f64::math::SIMD_WIDTH;

use crate::solver::kernel::dynamics::solver::contact_constraint::{
    ContactWithCoulombFriction, ContactWithCoulombFrictionBuilder,
};

use parry3d_f64::math::SimdReal;

pub(crate) use self::prediction::SweepProjection;
use self::sync::StageSync;

const BODY_BATCH: usize = 256;
const CHUNK_BATCH: usize = 8;
const JOINT_BATCH: usize = 16;

const LAYOUT_REF_WORKERS: usize = 8;

fn stage_batch(domain_len: usize, num_workers: usize) -> usize {
    (domain_len / (num_workers * 8)).clamp(CHUNK_BATCH, 64)
}

#[derive(Copy, Clone, Debug)]
struct ChunkSegment {
    first_chunk: u32,
    // SAFETY: graph buckets and pre-reserved grouped/overflow refs stay stable
    // and immutable from worker launch through the scope join.
    refs: *const ContactRef,
    len: u32,
}

// SAFETY: read-only view over storage that is not mutated during the solver
// scope (same contract as `ManifoldStore`).
unsafe impl Send for ChunkSegment {}
unsafe impl Sync for ChunkSegment {}

impl ChunkSegment {
    #[cfg(debug_assertions)]
    #[inline]
    fn num_chunks(&self) -> usize {
        (self.len as usize).div_ceil(SIMD_WIDTH)
    }

    #[inline]
    fn chunk(&self, local: usize) -> [ContactRef; SIMD_WIDTH] {
        let start = local * SIMD_WIDTH;
        let end = ((local + 1) * SIMD_WIDTH).min(self.len as usize);
        debug_assert!(start < end);
        let mut ids = [ContactRef::PADDING; SIMD_WIDTH];
        for (k, i) in (start..end).enumerate() {
            // SAFETY: `i < self.len`; see the struct-level contract.
            ids[k] = unsafe { *self.refs.add(i) };
        }
        ids
    }
}

#[inline]
fn chunk_at(segments: &[ChunkSegment], chunk_id: usize) -> [ContactRef; SIMD_WIDTH] {
    let seg_i = segments.partition_point(|s| s.first_chunk as usize <= chunk_id) - 1;
    let seg = &segments[seg_i];
    seg.chunk(chunk_id - seg.first_chunk as usize)
}

#[derive(Clone, Debug)]
struct GroupLayout {
    bodies: Range<usize>,
    chunks: Range<usize>,
    colors: Range<usize>,
    overflow: Range<usize>,
    joint_colors: Range<usize>,
    joint_chunks: Range<usize>,
    joint_builders: Range<usize>,
    joint_overflow: Range<usize>,
    num_substeps: usize,
    num_pgs_iterations: usize,
    dt: Real,
}

#[derive(Clone, Default)]
struct GroupJointRanges {
    colors: Range<usize>,
    chunks: Range<usize>,
    builders: Range<usize>,
    overflow: Range<usize>,
}

fn slots<T>(values: &mut [T]) -> &[Cell<T>] {
    Cell::from_mut(values).as_slice_of_cells()
}

// SAFETY: the worker owns these rows exclusively until completing this stage.
#[allow(clippy::mut_from_ref)]
unsafe fn claimed<T>(rows: &[Cell<T>]) -> &mut [T] {
    // Cell<T> is transparent. Slice before converting so other claims stay disjoint.
    unsafe { core::slice::from_raw_parts_mut(rows.as_ptr().cast_mut().cast(), rows.len()) }
}

#[derive(Default)]
struct JointSamples<'a> {
    slots: &'a [u32],
    values: &'a [Cell<Option<JointFreeVelocity>>],
}

impl JointSamples<'_> {
    fn record(&self, batch: Range<usize>, vels: &[Cell<SolverVel<Real>>]) {
        let first = self
            .slots
            .partition_point(|&slot| (slot as usize) < batch.start);
        for (i, &slot) in self.slots.iter().enumerate().skip(first) {
            if slot as usize >= batch.end {
                break;
            }
            // 去重后的键只读，写槽与本阶段独占的刚体批次一一对应。
            let v = vels[slot as usize].get();
            self.values[i].set(Some((v.linear, v.angular)));
        }
    }
}

struct SharedCtx<'a> {
    sync: &'a StageSync,
    timed: bool,
    sweeps: delta::Sweeps,
    drift_dt: Real,
    joint_samples: JointSamples<'a>,
    update: Option<&'a crate::solver::kernel::pipeline::toi::ConstraintUpdate>,
    chunk_segments: &'a [ChunkSegment],
    num_chunks: usize,
    groups: &'a [GroupLayout],
    color_ranges: &'a [(u8, Range<usize>)],
    joint_color_ranges: &'a [(u8, Range<usize>)],
    joint_rows: &'a [Range<usize>],
    joint_chunk_rows: &'a [Range<usize>],
    island_bodies: &'a [RigidBodyHandle],
    base_params: &'a IntegrationParameters,
    store: &'a ManifoldStore<'a>,
    joints: &'a [Cell<JointGraphEdge>],
    joint_builders: &'a [Cell<JointConstraintBuilder>],
    simd_builders: &'a [Cell<JointConstraintBuilderSimd>],
    joint_constraints: &'a [Cell<JointConstraint<Real, 1>>],
    simd_constraints: &'a [Cell<JointConstraint<SimdReal, SIMD_WIDTH>>],
    solver_bodies: SolverBodies<'a>,
    increments: &'a [Cell<SolverVel<Real>>],
    gyro: &'a [Cell<GyroParams>],
    coulomb_builders: &'a [Cell<ContactWithCoulombFrictionBuilder>],
    coulomb_constraints: &'a [Cell<ContactWithCoulombFriction<SimdReal>>],
    deltas: &'a [Cell<delta::ContactDelta>],
    joint_deltas: &'a [Cell<delta::JointDelta>],
    repeat_at: AtomicUsize,
    observations: diagnostics::ObservationSlots<'a>,
    bodies: Claims<'a, RigidBody>,
    any_gyroscopic: &'a AtomicBool,
    any_ccd_active: &'a AtomicBool,
    any_bouncy: &'a AtomicBool,
}

// SAFETY: storage stays fixed until the scope joins. Workers claim distinct slots;
// same-color chunks write disjoint bodies, and only worker 0 solves overflow
// and writes joint impulses. Stage completion publishes writes before reuse.
unsafe impl Sync for SharedCtx<'_> {}

pub(crate) struct StagedIslandSolver {
    #[cfg(feature = "adaptive-merge")]
    assembly: merging::Assembly,
    #[cfg(feature = "avbd")]
    avbd: avbd::Session,
    pub contact_constraints: ContactConstraintsSet,
    pub joint_constraints: JointConstraintsSet,
    pub diagnostics: diagnostics::Diagnostics,

    pub velocity_solver: VelocitySolver,
    deltas: Vec<delta::ContactDelta>,
    joint_deltas: Vec<delta::JointDelta>,
    chunk_segments: Vec<ChunkSegment>,
    overflow_chunk_refs: Vec<ContactRef>,
    color_ranges: Vec<(u8, Range<usize>)>,
    groups: Vec<GroupLayout>,
    grouped_chunk_refs: Vec<ContactRef>,
    joint_colors: ParallelInteractionGroups,
    joint_color_ranges: Vec<(u8, Range<usize>)>,
    joint_chunk_lanes: Vec<[JointIndex; SIMD_WIDTH]>,
    joint_chunk_rows: Vec<Range<usize>>,
    joint_sig_workspace: Vec<(u32, JointIndex)>,
    joint_overflow_workspace: Vec<JointIndex>,
    joint_overflow_range: Range<usize>,
    overflow_workspace: Vec<ContactRef>,
    joint_rows: Vec<Range<usize>>,
    // Staged joint-assembly persistence: coloring/chunk layout/builders reused while the joint
    // list, island layout, assembly inputs AND every parallel-joint-chunk body's
    // contact color mask are unchanged (a color-`c` joint chunk must still avoid contact-color-`c` bodies).
    staged_joints_valid: bool,
    prev_staged_active_set_epoch: u32,
    prev_staged_assembly_epoch: u32,
    prev_staged_joint_indices: Vec<JointIndex>,
    prev_staged_group_bodies: Vec<Range<usize>>,
    staged_group_joint_layout: Vec<GroupJointRanges>,

    any_gyroscopic: AtomicBool,
    any_ccd_active: AtomicBool,
    any_bouncy: AtomicBool,
    pub post_solve_ccd_active: bool,
    sync: StageSync,
}

impl StagedIslandSolver {
    pub fn new() -> Self {
        Self {
            #[cfg(feature = "adaptive-merge")]
            assembly: merging::Assembly::default(),
            #[cfg(feature = "avbd")]
            avbd: avbd::Session::default(),
            contact_constraints: ContactConstraintsSet::new(),
            joint_constraints: JointConstraintsSet::new(),
            diagnostics: diagnostics::Diagnostics::default(),

            velocity_solver: VelocitySolver::new(),
            deltas: Vec::new(),
            joint_deltas: Vec::new(),
            chunk_segments: Vec::new(),
            overflow_chunk_refs: Vec::new(),
            color_ranges: Vec::new(),
            groups: Vec::new(),
            grouped_chunk_refs: Vec::new(),
            overflow_workspace: Vec::new(),
            joint_colors: ParallelInteractionGroups::new(),
            joint_color_ranges: Vec::new(),
            joint_chunk_lanes: Vec::new(),
            joint_chunk_rows: Vec::new(),
            joint_sig_workspace: Vec::new(),
            joint_overflow_workspace: Vec::new(),
            joint_overflow_range: 0..0,
            joint_rows: Vec::new(),
            staged_joints_valid: false,
            prev_staged_active_set_epoch: 0,
            prev_staged_assembly_epoch: 0,
            prev_staged_joint_indices: Vec::new(),
            prev_staged_group_bodies: Vec::new(),
            staged_group_joint_layout: Vec::new(),

            any_gyroscopic: AtomicBool::new(false),
            any_ccd_active: AtomicBool::new(false),
            any_bouncy: AtomicBool::new(false),
            post_solve_ccd_active: false,
            sync: StageSync::new(1),
        }
    }
}

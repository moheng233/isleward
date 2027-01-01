// Adapted by Isleward from Rapier b0f27467, src/dynamics/solver/staged_island_solver/init.rs (Apache-2.0, see LICENSE-RAPIER).
use core::sync::atomic::Ordering;

use crate::solver::kernel::dynamics::solver::manifold_store::ManifoldStore;
use crate::solver::kernel::dynamics::solver::reset_buffer;
use crate::solver::kernel::dynamics::solver::solver_contact_graph::{
    ContactRef, NUM_SOLVER_COLORS as NUM_COLORS, SolverContactGraph,
};
use crate::solver::kernel::dynamics::{
    IntegrationParameters, IslandManager, JointGraphEdge, JointIndex, RigidBodySet,
};
use crate::solver::kernel::math::Real;
use crate::solver::kernel::pipeline::toi::{ConstraintUpdate, SolvedPass};
use parry3d_f64::math::SIMD_WIDTH;

use super::sync::StageSync;
use super::worker::run_worker;
use super::{
    CHUNK_BATCH, ChunkSegment, GroupLayout, JointSamples, LAYOUT_REF_WORKERS, SharedCtx,
    StagedIslandSolver,
};
use super::{SolverBodies, slots};

impl StagedIslandSolver {
    #[profiling::function]
    #[allow(clippy::too_many_arguments)]
    pub fn init_and_solve(
        &mut self,
        num_workers: usize,
        island_id: usize,
        base_params: &IntegrationParameters,
        islands: &IslandManager,
        bodies: &mut RigidBodySet,
        // Persistent narrow-phase buckets are consumed directly without per-step sorting.
        graph: &SolverContactGraph,
        store: &ManifoldStore,
        impulse_joints: &mut [JointGraphEdge],
        joint_indices: &[JointIndex],
        joint_assembly_epoch: u32,
        // The narrow-phase's per-body masks of persistent contact solver colors,
        // used to color the joints in the same color space as the contacts.
        contact_color_masks: &[u128],
        update: Option<&ConstraintUpdate>,
        mut pass: Option<&mut SolvedPass>,
    ) {
        let active = islands.island(island_id).bodies();
        let window = pass.as_ref().map(|p| p.window);
        let mut joint_samples = JointSamples::default();
        #[cfg(feature = "avbd")]
        assert!(pass.is_some(), "AVBD requires timed input");
        if let Some(p) = pass.as_deref_mut() {
            p.affected.clear();
            p.freeze(graph, store, impulse_joints, joint_indices);
            if let Some(set) = update {
                p.affected
                    .extend(set.outputs().iter().map(|&i| active[i as usize]));
            }
        }
        #[cfg(feature = "adaptive-merge")]
        let mut remaining = if update.is_none()
            && joint_indices.is_empty()
            && active.len() >= 2
            && base_params.num_solver_iterations == 1
            && islands.solve_groups.iter().all(|g| g.extra_iters == 0)
            && let Some(p) = pass.as_deref_mut()
            && p.window.external_dt > 0.
            && !p.rows.is_empty()
            && self.assembly.prepare(active, bodies, store, p, base_params)
        {
            if self.assembly.complete() {
                self.diagnostics
                    .balanced_free(active, bodies, p.window.external_dt);
                self.assembly
                    .commit(active, bodies, store, p, &mut self.diagnostics);
                return;
            }
            Some(self.assembly.separate(store, graph, p))
        } else {
            None
        };
        #[cfg(feature = "adaptive-merge")]
        let graph = remaining.as_ref().unwrap_or(graph);
        #[cfg(feature = "avbd")]
        if let Some(p) = pass.as_deref_mut() {
            p.projection.clear();
            if let Some(layout) = p.layout.as_deref_mut() {
                layout.backend = crate::solver::layout::SolverBackend::Avbd;
            }
            self.avbd.solve(
                active,
                bodies,
                store,
                islands,
                impulse_joints,
                joint_indices,
                base_params,
                update,
                p,
                &mut self.diagnostics,
            );
            #[cfg(feature = "adaptive-merge")]
            if let Some(g) = remaining.take() {
                self.assembly.restore(g, p);
                self.assembly
                    .commit(active, bodies, store, p, &mut self.diagnostics);
            }
            return;
        }
        let mut layout = None;
        if let Some(p) = pass.as_deref_mut() {
            if update.is_some() {
                if joint_indices.is_empty()
                    && super::SweepProjection::commit(p, bodies, store, &mut self.diagnostics)
                {
                    return;
                }
                p.projection.clear();
            } else {
                layout = p.layout.take();
                let (keys, values) = p.prepare_joint_free(active, bodies);
                joint_samples = JointSamples {
                    slots: keys,
                    values: slots(values),
                };
            }
        }
        let skipped = self.run_groups(
            num_workers,
            island_id,
            base_params,
            islands,
            bodies,
            graph,
            store,
            impulse_joints,
            joint_indices,
            joint_assembly_epoch,
            contact_color_masks,
            window,
            update,
            joint_samples,
            layout.as_deref_mut(),
        );
        if let Some(pass) = pass {
            pass.layout = layout;
            pass.skipped_iterations = skipped;
            pass.reused_contact_chunks = self.deltas.iter().map(|d| d.reused).sum();
            #[cfg(feature = "adaptive-merge")]
            if let Some(g) = remaining.take() {
                self.assembly.restore(g, pass);
                self.assembly
                    .commit(active, bodies, store, pass, &mut self.diagnostics);
            }
        }
    }

    fn run_groups(
        &mut self,
        num_workers: usize,
        island_id: usize,
        base_params: &IntegrationParameters,
        islands: &IslandManager,
        bodies: &mut RigidBodySet,
        graph: &SolverContactGraph,
        store: &ManifoldStore,
        impulse_joints: &mut [JointGraphEdge],
        joint_indices: &[JointIndex],
        joint_assembly_epoch: u32,
        contact_color_masks: &[u128],
        window: Option<super::Window>,
        update: Option<&ConstraintUpdate>,
        joint_samples: JointSamples<'_>,
        layout: Option<&mut crate::solver::layout::SolverLayout<u64>>,
    ) -> usize {
        // Substep solve-groups: each group (contiguous constraint-closed awake-body range, keyed
        // by max `additional_solver_iterations`) runs `base + extra` substeps at smaller dt —
        // real substeps buy convergence on high mass ratios, unlike the flat PGS sweeps they
        // replaced.
        let island_bodies = islands.island(island_id).bodies();
        let advance = update.is_none();
        let multi_group = advance && islands.solve_groups.len() >= 2;
        let max_extra = islands
            .solve_groups
            .first()
            .map(|g| g.extra_iters as usize)
            .unwrap_or(0);
        let max_extra_pgs = islands
            .solve_groups
            .iter()
            .map(|g| g.extra_pgs as usize)
            .max()
            .unwrap_or(0);
        self.groups.clear();
        if multi_group {
            for group in &islands.solve_groups {
                let num_substeps = base_params.num_solver_iterations + group.extra_iters as usize;
                let num_pgs_iterations =
                    base_params.num_internal_pgs_iterations + group.extra_pgs as usize;
                self.groups.push(GroupLayout {
                    bodies: group.body_range.clone(),
                    chunks: 0..0,
                    colors: 0..0,
                    overflow: 0..0,
                    joint_colors: 0..0,
                    joint_chunks: 0..0,
                    joint_builders: 0..0,
                    joint_overflow: 0..0,
                    num_substeps,
                    num_pgs_iterations,
                    dt: base_params.dt / num_substeps as Real,
                });
            }
        } else {
            let num_substeps = if advance {
                base_params.num_solver_iterations + max_extra
            } else {
                1
            };
            let num_pgs_iterations = if advance {
                base_params.num_internal_pgs_iterations + max_extra_pgs
            } else {
                0
            };
            self.groups.push(GroupLayout {
                bodies: 0..island_bodies.len(),
                chunks: 0..0,
                colors: 0..0,
                overflow: 0..0,
                joint_colors: 0..0,
                joint_chunks: 0..0,
                joint_builders: 0..0,
                joint_overflow: 0..0,
                num_substeps,
                num_pgs_iterations,
                dt: base_params.dt / num_substeps as Real,
            });
        }

        self.velocity_solver
            .init_solver_buffers(island_bodies.len(), advance);

        let num_two_body = graph.len();
        let approx_chunks = num_two_body / SIMD_WIDTH + joint_indices.len() / 4;
        let num_workers = num_workers.clamp(1, (approx_chunks / 16).max(1));

        // 无关节的局部更新不能使常规装配失效，也不能写回它的旧行。
        let mut empty = super::JointConstraintsSet::new();
        let js = if !advance && joint_indices.is_empty() {
            &mut empty
        } else {
            self.init_joints(
                islands.active_set_epoch,
                joint_assembly_epoch,
                advance,
                advance && base_params.warmstart_joints,
                island_bodies,
                bodies,
                impulse_joints,
                joint_indices,
                contact_color_masks,
            );
            debug_assert_eq!(self.groups.len(), self.staged_group_joint_layout.len());
            for (g, l) in self.groups.iter_mut().zip(&self.staged_group_joint_layout) {
                g.joint_colors = l.colors.clone();
                g.joint_chunks = l.chunks.clone();
                g.joint_builders = l.builders.clone();
                g.joint_overflow = l.overflow.clone();
            }
            &mut self.joint_constraints
        };

        let set = &mut self.contact_constraints;

        // Build the SIMD chunk layout, group-major then color by color, straight from the
        // persistent buckets. Colors too small to distribute across workers merge into a
        // per-group serial "overflow" tail. The threshold is calibrated for
        // [`LAYOUT_REF_WORKERS`], NOT the pool size (see that constant's docs).
        let min_color_chunks = CHUNK_BATCH * LAYOUT_REF_WORKERS / 2;
        self.chunk_segments.clear();
        self.overflow_chunk_refs.clear();
        self.grouped_chunk_refs.clear();
        self.color_ranges.clear();
        let mut next_chunk = 0usize;

        // NOTE: the SIMD builders handle per-lane active-contact counts, so a color's whole
        //       bucket slices straight into chunks (no count grouping). Buckets arrive colors
        //       ascending, overflow last.
        let push_segment =
            |segments: &mut Vec<ChunkSegment>, next_chunk: &mut usize, refs: &[ContactRef]| {
                if refs.is_empty() {
                    return;
                }
                segments.push(ChunkSegment {
                    first_chunk: *next_chunk as u32,
                    refs: refs.as_ptr(),
                    len: refs.len() as u32,
                });
                *next_chunk += refs.len().div_ceil(SIMD_WIDTH);
            };

        if self.groups.len() == 1 {
            // Single group (the common case): the historical zero-copy layout,
            // slicing the persistent buckets directly.
            for (color, refs) in graph.buckets() {
                if (color as usize) < NUM_COLORS - 1
                    && refs.len().div_ceil(SIMD_WIDTH) >= min_color_chunks
                {
                    let range_start = next_chunk;
                    push_segment(&mut self.chunk_segments, &mut next_chunk, refs);
                    self.color_ranges.push((color, range_start..next_chunk));
                }
            }

            let overflow_start = next_chunk;
            // The overflow grouper's output lands in `overflow_chunk_refs`; its segments are
            // created only once the vec stops growing (they hold raw pointers into it). The
            // overflow color sorts last, so deferring them preserves the global chunk order.
            let mut overflow_grouped_len = 0usize;
            for (color, refs) in graph.buckets() {
                let is_overflow_color = (color as usize) == NUM_COLORS - 1;
                if is_overflow_color {
                    // Overflow color: uncolorable pairs / 2nd+ manifolds of a pair CAN share both
                    // bodies; linear chunking would alias a dynamic body across SIMD lanes and the
                    // last-writer-wins scatter would drop an impulse. Body-mask grouping keeps each
                    // chunk's lanes disjoint (ungroupable => 1-lane chunks); worker 0 solves serially.
                    self.overflow_workspace.clear();
                    self.overflow_workspace.extend_from_slice(refs);
                    set.interaction_groups.clear_groups();
                    set.interaction_groups.group_manifold_refs(
                        island_bodies.len(),
                        store,
                        &self.overflow_workspace,
                    );
                    self.overflow_chunk_refs
                        .extend_from_slice(&set.interaction_groups.simd_ref_interactions);
                    overflow_grouped_len = self.overflow_chunk_refs.len();
                    self.overflow_chunk_refs
                        .extend_from_slice(&set.interaction_groups.nongrouped_ref_interactions);
                } else if refs.len().div_ceil(SIMD_WIDTH) < min_color_chunks {
                    // A real color too small to parallelize: body-disjoint already.
                    push_segment(&mut self.chunk_segments, &mut next_chunk, refs);
                }
            }
            // The overflow segments: the grouped prefix is a multiple of SIMD_WIDTH
            // (whole body-disjoint chunks); each ungroupable ref is its own 1-lane
            // chunk, so it gets its own single-ref segment.
            debug_assert_eq!(overflow_grouped_len % SIMD_WIDTH, 0);
            push_segment(
                &mut self.chunk_segments,
                &mut next_chunk,
                &self.overflow_chunk_refs[..overflow_grouped_len],
            );
            for i in overflow_grouped_len..self.overflow_chunk_refs.len() {
                push_segment(
                    &mut self.chunk_segments,
                    &mut next_chunk,
                    &self.overflow_chunk_refs[i..i + 1],
                );
            }
            let g = &mut self.groups[0];
            g.chunks = 0..next_chunk;
            g.colors = 0..self.color_ranges.len();
            g.overflow = overflow_start..next_chunk;
        } else {
            // Multi-group: classify every bucket ref by group (a per-ref pass, only on this
            // gated path), then emit the layout group-major so each group's chunks are
            // contiguous in global chunk-id space. Reserve exact upper bounds up front:
            // segments hold raw pointers into these vecs, which must never reallocate below.
            self.grouped_chunk_refs.reserve(num_two_body);
            self.overflow_chunk_refs.reserve(num_two_body);
            let grouped_cap = self.grouped_chunk_refs.capacity();
            let overflow_cap = self.overflow_chunk_refs.capacity();

            // Slot -> group-index table (groups cover the island slots
            // exactly; fixed ids fall outside and are skipped).
            let num_groups = self.groups.len();
            let mut slot_group = std::vec![u16::MAX; island_bodies.len()];
            for (gi, g) in self.groups.iter().enumerate() {
                slot_group[g.bodies.clone()].fill(gi as u16);
            }
            // A manifold's group: max group index over its in-island solver bodies. Both sides
            // agree for dynamic-dynamic pairs (constraints never span groups by construction);
            // for kinematic-dynamic the max picks the dynamic side.
            let group_of = |r: &ContactRef| -> usize {
                let mut gi = 0u16;
                let mut found = false;
                for id in store.get(*r).data.solver_body_ids {
                    if let Some(&g) = slot_group.get(id as usize)
                        && g != u16::MAX
                    {
                        gi = gi.max(g);
                        found = true;
                    }
                }
                debug_assert!(found, "solver-active pair without an in-island body");
                gi as usize
            };

            // Pass A: copy each color's refs into per-(group, color)
            // contiguous runs of `grouped_chunk_refs` (overflow color kept
            // aside per group for the body-mask grouper).
            let mut runs: Vec<Vec<(u8, u32, u32)>> = std::vec![Vec::new(); num_groups];
            let mut overflow_by_group: Vec<Vec<ContactRef>> = std::vec![Vec::new(); num_groups];
            let mut split: Vec<Vec<ContactRef>> = std::vec![Vec::new(); num_groups];
            for (color, refs) in graph.buckets() {
                let is_overflow_color = (color as usize) == NUM_COLORS - 1;
                for workspace in &mut split {
                    workspace.clear();
                }
                for r in refs {
                    split[group_of(r)].push(*r);
                }
                for (gi, workspace) in split.iter().enumerate() {
                    if workspace.is_empty() {
                        continue;
                    }
                    if is_overflow_color {
                        overflow_by_group[gi].extend_from_slice(workspace);
                    } else {
                        let start = self.grouped_chunk_refs.len() as u32;
                        self.grouped_chunk_refs.extend_from_slice(workspace);
                        runs[gi].push((color, start, workspace.len() as u32));
                    }
                }
            }

            // Pass B: emit the layout group-major. Within a group: parallel
            // colors first (each a `color_ranges` entry), then the serial
            // tail (small colors + the group's grouped/ungroupable overflow).
            for gi in 0..num_groups {
                let chunks_start = next_chunk;
                let colors_start = self.color_ranges.len();
                for (color, start, len) in &runs[gi] {
                    let refs = &self.grouped_chunk_refs[*start as usize..(*start + *len) as usize];
                    if refs.len().div_ceil(SIMD_WIDTH) >= min_color_chunks {
                        let range_start = next_chunk;
                        push_segment(&mut self.chunk_segments, &mut next_chunk, refs);
                        self.color_ranges.push((*color, range_start..next_chunk));
                    }
                }
                let overflow_start = next_chunk;
                for (color, start, len) in &runs[gi] {
                    let _ = color;
                    let refs = &self.grouped_chunk_refs[*start as usize..(*start + *len) as usize];
                    if refs.len().div_ceil(SIMD_WIDTH) < min_color_chunks {
                        push_segment(&mut self.chunk_segments, &mut next_chunk, refs);
                    }
                }
                set.interaction_groups.clear_groups();
                set.interaction_groups.group_manifold_refs(
                    island_bodies.len(),
                    store,
                    &overflow_by_group[gi],
                );
                let grouped_start = self.overflow_chunk_refs.len();
                self.overflow_chunk_refs
                    .extend_from_slice(&set.interaction_groups.simd_ref_interactions);
                let grouped_end = self.overflow_chunk_refs.len();
                self.overflow_chunk_refs
                    .extend_from_slice(&set.interaction_groups.nongrouped_ref_interactions);
                debug_assert_eq!((grouped_end - grouped_start) % SIMD_WIDTH, 0);
                push_segment(
                    &mut self.chunk_segments,
                    &mut next_chunk,
                    &self.overflow_chunk_refs[grouped_start..grouped_end],
                );
                for i in grouped_end..self.overflow_chunk_refs.len() {
                    push_segment(
                        &mut self.chunk_segments,
                        &mut next_chunk,
                        &self.overflow_chunk_refs[i..i + 1],
                    );
                }

                let g = &mut self.groups[gi];
                g.chunks = chunks_start..next_chunk;
                g.colors = colors_start..self.color_ranges.len();
                g.overflow = overflow_start..next_chunk;
            }
            // The reserves above must have covered all growth (pointer
            // stability of the segment refs).
            debug_assert_eq!(self.grouped_chunk_refs.capacity(), grouped_cap);
            debug_assert_eq!(self.overflow_chunk_refs.capacity(), overflow_cap);
        }

        // Every SIMD chunk (parallel colors AND the serial overflow tail) needs lane-disjoint
        // solver bodies: the wide gather/scatter is last-writer-wins, so an aliased slot drops an
        // impulse. Fixed sides (`u32::MAX`, scatter-skipped) may repeat; sleeping sides hold a real
        // appended slot and must not — the coloring keeps pairs sharing any non-fixed body apart.
        #[cfg(debug_assertions)]
        for chunk in self
            .chunk_segments
            .iter()
            .flat_map(|seg| (0..seg.num_chunks()).map(|local| seg.chunk(local)))
        {
            let mut seen = [u32::MAX; SIMD_WIDTH * 2];
            let mut n = 0;
            for &id in &chunk {
                if id.is_padding() {
                    continue;
                }
                for bid in store.get(id).data.solver_body_ids {
                    if bid == u32::MAX {
                        continue;
                    }
                    // A non-dynamic body still holding an active slot (its type
                    // changed to fixed this step: kinematic-like for one step) may
                    // be shared across lanes: zero inverse mass, so every lane
                    // scatters the same unchanged velocity back.
                    if island_bodies
                        .get(bid as usize)
                        .is_some_and(|h| !bodies[*h].is_dynamic())
                    {
                        continue;
                    }
                    debug_assert!(
                        !seen[..n].contains(&bid),
                        "dynamic solver body {bid} shared by two lanes of one SIMD contact chunk"
                    );
                    seen[n] = bid;
                    n += 1;
                }
            }
        }

        let num_chunks = next_chunk;

        if let Some(layout) = layout {
            layout.backend = crate::solver::layout::SolverBackend::Pgs {
                workers: num_workers,
            };
            layout.record_joints(
                bodies,
                impulse_joints,
                &self.joint_colors,
                &self.joint_chunk_lanes,
            );
            layout.record_contacts(bodies, store, &self.groups, &self.chunk_segments);
        }

        // SAFETY: both buffers contain only scalars, SIMD vectors and indices.
        unsafe {
            reset_buffer(
                &mut set.simd_velocity_coulomb_constraints_builder,
                num_chunks,
            );
            reset_buffer(&mut set.simd_velocity_coulomb_constraints, num_chunks);
        }

        self.any_gyroscopic.store(false, Ordering::Relaxed);
        self.any_ccd_active.store(false, Ordering::Relaxed);
        self.any_bouncy.store(false, Ordering::Relaxed);

        /*
         * Parallel phase.
         */
        self.sync = StageSync::new(num_workers);

        let vs = &mut self.velocity_solver;
        let sweeps = super::delta::Sweeps::new(
            base_params.num_internal_stabilization_iterations,
            advance,
            self.groups.len() == 1 && self.groups[0].num_substeps == 1,
            num_chunks + js.velocity_constraints.len() + js.simd_velocity_constraints.len(),
        );
        if sweeps.track {
            self.deltas.resize_with(num_chunks, Default::default);
            self.joint_deltas.resize_with(
                js.velocity_constraints.len() + SIMD_WIDTH * js.simd_velocity_constraints.len(),
                Default::default,
            );
        } else {
            self.deltas.clear();
        }
        let (observations, warm_rows) = self.diagnostics.prepare(
            num_workers,
            island_bodies.len(),
            num_chunks,
            &self.groups,
            advance,
        );
        let ctx = SharedCtx {
            sync: &self.sync,
            timed: window.is_some(),
            drift_dt: window.map_or(base_params.dt, |w| w.drift_dt),
            sweeps,
            joint_samples,
            update,
            chunk_segments: &self.chunk_segments,
            num_chunks,
            groups: &self.groups,
            color_ranges: &self.color_ranges,
            joint_color_ranges: &self.joint_color_ranges,
            joint_rows: &self.joint_rows,
            joint_chunk_rows: &self.joint_chunk_rows,
            island_bodies,
            base_params,
            store,
            joints: slots(impulse_joints),
            joint_builders: slots(&mut js.velocity_constraints_builder),
            simd_builders: slots(&mut js.simd_velocity_constraints_builder),
            joint_constraints: slots(&mut js.velocity_constraints),
            simd_constraints: slots(&mut js.simd_velocity_constraints),
            solver_bodies: SolverBodies {
                vels: slots(&mut vs.vels),
                poses: slots(&mut vs.poses),
                flags: slots(&mut vs.flags),
            },
            increments: slots(&mut vs.solver_vels_increment),
            gyro: slots(&mut vs.solver_gyro),
            coulomb_builders: slots(&mut set.simd_velocity_coulomb_constraints_builder),
            coulomb_constraints: slots(&mut set.simd_velocity_coulomb_constraints),
            deltas: slots(&mut self.deltas),
            joint_deltas: slots(&mut self.joint_deltas),
            repeat_at: Default::default(),
            observations,
            bodies: bodies.bodies.slots(),
            any_gyroscopic: &self.any_gyroscopic,
            any_ccd_active: &self.any_ccd_active,
            any_bouncy: &self.any_bouncy,
        };

        let ctx_ref = &ctx;

        // Parallel build: spawn workers `1..num_workers` into a rayon scope, run worker 0
        // inline. Non-parallel/wasm build: `num_workers == 1`, worker 0 runs inline and
        // `StageSync` advances every stage immediately (no spawning/stealing/spinning).

        let (leader, workers) = warm_rows.split_first_mut().unwrap();
        if workers.is_empty() {
            // SAFETY: 单工人独占整个执行上下文。
            *leader = unsafe { run_worker(ctx_ref, 0) };
        } else {
            rayon::in_place_scope(|scope| {
                for (index, rows) in workers.iter_mut().enumerate() {
                    scope.spawn(move |_| {
                        // SAFETY: see `SharedCtx` and the per-stage comments in `run_worker`.
                        *rows = unsafe { run_worker(ctx_ref, index + 1) };
                    });
                }

                // SAFETY: see `SharedCtx` and the per-stage comments in `run_worker`.
                *leader = unsafe { run_worker(ctx_ref, 0) };
            });
        }

        let repeat_at = ctx.repeat_at.into_inner();
        self.diagnostics.finish();
        self.post_solve_ccd_active = self.any_ccd_active.load(Ordering::Relaxed);
        super::delta::omitted(repeat_at, sweeps.limit)
    }
}

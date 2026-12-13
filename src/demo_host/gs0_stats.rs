//! Run-end summaries for the fleet replay. All analysis is off the measured path.

use std::{collections::HashMap, fmt, io};

use voxel::Symbol;
use voxel_render::{
    gpu::scene::ResidencyStats,
    scene::{CellCoord, FACE_OFFSETS},
};

use crate::demo::gs0::{EDIT_TICKS, edited_cells, edited_voxels_at};

use super::gs0_evidence::FrameSample;

#[derive(Clone, Copy)]
struct AppliedEdit {
    tick: u64,
    logic_done_ns: u128,
    revision: u64,
}

/// A successful script step can precede a failed submission. Retain it even if
/// there is no FrameSample for its tick, without retaining a model snapshot.
pub(super) struct EditLog(Vec<AppliedEdit>);

impl Default for EditLog {
    fn default() -> Self {
        Self(Vec::with_capacity(EDIT_TICKS.len()))
    }
}

impl EditLog {
    pub fn record(&mut self, tick: u64, logic_done_offset_ns: u128, revision: u64) {
        self.0.push(AppliedEdit {
            tick,
            logic_done_ns: logic_done_offset_ns,
            revision,
        });
    }
}

pub(super) struct StatsSummary {
    frames: [FrameStats; 3],
    edits: Vec<EditStats>,
    last: Option<ObservationTimes>,
}

pub(super) fn summarize(frames: &[FrameSample], edits: &EditLog) -> StatsSummary {
    let first_edit_tick = EDIT_TICKS[0].0;
    let (motion, edit_and_settle) =
        frames.split_at(frames.partition_point(|f| f.tick < first_edit_tick));
    StatsSummary {
        frames: [
            FrameStats::collect(frames),
            FrameStats::collect(motion),
            FrameStats::collect(edit_and_settle),
        ],
        edits: trace_edits(frames, edits),
        last: frames.last().map(ObservationTimes::from),
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Distribution {
    n: usize,
    p50: Option<u128>,
    p95: Option<u128>,
    p99: Option<u128>,
    max: Option<u128>,
}

impl Distribution {
    fn collect(values: impl IntoIterator<Item = u128>) -> Self {
        let mut values: Vec<_> = values.into_iter().collect();
        values.sort_unstable();
        let n = values.len();
        let rank = |percent: u128| {
            (n != 0).then(|| values[((n as u128 * percent).div_ceil(100) as usize) - 1])
        };
        Self {
            n,
            p50: rank(50),
            p95: rank(95),
            p99: rank(99),
            max: values.last().copied(),
        }
    }
}

struct JsonOption<T>(Option<T>);

impl<T: fmt::Display> fmt::Display for JsonOption<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.0 {
            Some(value) => value.fmt(f),
            None => f.write_str("null"),
        }
    }
}

impl fmt::Display for Distribution {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{{\"n\":{},\"p50\":{},\"p95\":{},\"p99\":{},\"max\":{}}}",
            self.n,
            JsonOption(self.p50),
            JsonOption(self.p95),
            JsonOption(self.p99),
            JsonOption(self.max),
        )
    }
}

struct FrameStats {
    frame_n: usize,
    encode_ns: Distribution,
    submit_ns: Distribution,
    encode_through_submit_ns: Distribution,
    interval_ns: Distribution,
    gpu_joint_ns: Distribution,
    resources: Resources,
}

impl FrameStats {
    fn collect(frames: &[FrameSample]) -> Self {
        Self {
            frame_n: frames.len(),
            encode_ns: Distribution::collect(frames.iter().map(|f| f.encode_ns)),
            submit_ns: Distribution::collect(frames.iter().map(|f| f.submit_ns)),
            encode_through_submit_ns: Distribution::collect(
                frames.iter().map(|f| f.encode_ns + f.submit_ns),
            ),
            // A subgroup owns only intervals with both endpoints in that subgroup.
            interval_ns: Distribution::collect(
                frames.iter().skip(1).filter_map(|f| f.frame_interval_ns),
            ),
            gpu_joint_ns: Distribution::collect(
                frames.iter().filter_map(|f| f.gpu_ns.map(u128::from)),
            ),
            resources: Resources::collect(frames),
        }
    }

    fn write_json(&self, out: &mut dyn io::Write) -> io::Result<()> {
        write!(
            out,
            "{{\"frame_n\":{},\"cpu_encode_ns\":{},\"cpu_submit_ns\":{},\
             \"cpu_encode_through_submit_ns\":{},\"frame_interval_ns\":{},\
             \"gpu_joint_ns\":{},\"gpu_joint_missing_n\":{},\"resources\":",
            self.frame_n,
            self.encode_ns,
            self.submit_ns,
            self.encode_through_submit_ns,
            self.interval_ns,
            JsonOption((self.gpu_joint_ns.n != 0).then_some(self.gpu_joint_ns)),
            self.frame_n - self.gpu_joint_ns.n,
        )?;
        self.resources.write_json(out)?;
        write!(out, "}}")
    }
}

fn occupied_geometry(gpu: &ResidencyStats) -> u128 {
    u128::from(gpu.active_bytes) + u128::from(gpu.building_bytes) + u128::from(gpu.retired_bytes)
}

struct Resources {
    // The three components at the peak of their *same-frame sum*.
    occupied_peak: Option<(u64, ResidencyStats)>,
    active_peak_bytes: Option<u64>,
    building_peak_bytes: Option<u64>,
    retired_peak_bytes: Option<u64>,
    arena_capacity_peak_bytes: Option<u64>,
    arena_peak_pages: Option<usize>,
    resident_uniform_peak_bytes: Option<u64>,
    geometry_transfer: Transfer,
    uniform_transfer: Transfer,
    pending_peak_entities: Option<usize>,
    blocked_peak_entities: Option<usize>,
    frames_pending: usize,
    frames_blocked: usize,
    frames_building: usize,
    frames_retired: usize,
    last: Option<(u64, ResidencyStats)>,
}

impl Resources {
    fn collect(frames: &[FrameSample]) -> Self {
        let gpu = || frames.iter().map(|f| &f.gpu);
        Self {
            occupied_peak: frames
                .iter()
                .max_by_key(|f| occupied_geometry(&f.gpu))
                .map(|f| (f.tick, f.gpu)),
            active_peak_bytes: gpu().map(|s| s.active_bytes).max(),
            building_peak_bytes: gpu().map(|s| s.building_bytes).max(),
            retired_peak_bytes: gpu().map(|s| s.retired_bytes).max(),
            arena_capacity_peak_bytes: gpu().map(|s| s.arena_bytes).max(),
            arena_peak_pages: gpu().map(|s| s.arena_pages).max(),
            resident_uniform_peak_bytes: gpu().map(|s| s.resident_uniform_bytes).max(),
            geometry_transfer: Transfer::collect(gpu().map(|s| s.uploaded_bytes_this_frame)),
            uniform_transfer: Transfer::collect(gpu().map(|s| s.uniform_bytes_this_frame)),
            pending_peak_entities: gpu().map(|s| s.pending_entities).max(),
            blocked_peak_entities: gpu().map(|s| s.blocked_entities).max(),
            frames_pending: gpu().filter(|s| s.pending_entities != 0).count(),
            frames_blocked: gpu().filter(|s| s.blocked_entities != 0).count(),
            frames_building: gpu().filter(|s| s.building_bytes != 0).count(),
            frames_retired: gpu().filter(|s| s.retired_bytes != 0).count(),
            last: frames.last().map(|f| (f.tick, f.gpu)),
        }
    }

    fn write_json(&self, out: &mut dyn io::Write) -> io::Result<()> {
        write!(out, "{{\"occupied_geometry_peak\":")?;
        if let Some((tick, s)) = self.occupied_peak {
            write!(
                out,
                "{{\"tick\":{tick},\"bytes\":{},\"active_bytes\":{},\"building_bytes\":{},\"retired_bytes\":{}}}",
                occupied_geometry(&s),
                s.active_bytes,
                s.building_bytes,
                s.retired_bytes,
            )?;
        } else {
            write!(out, "null")?;
        }
        write!(
            out,
            ",\"active_peak_bytes\":{},\"building_peak_bytes\":{},\"retired_peak_bytes\":{},\
             \"arena_capacity_peak_bytes\":{},\"arena_peak_pages\":{},\"resident_uniform_peak_bytes\":{},\
             \"geometry_upload_enqueued\":{},\"uniform_upload_enqueued\":{},\
             \"pending_peak_entities\":{},\"blocked_peak_entities\":{},\
             \"frames_pending\":{},\"frames_blocked\":{},\"frames_building\":{},\"frames_retired\":{},\"last_frame\":",
            JsonOption(self.active_peak_bytes),
            JsonOption(self.building_peak_bytes),
            JsonOption(self.retired_peak_bytes),
            JsonOption(self.arena_capacity_peak_bytes),
            JsonOption(self.arena_peak_pages),
            JsonOption(self.resident_uniform_peak_bytes),
            self.geometry_transfer,
            self.uniform_transfer,
            JsonOption(self.pending_peak_entities),
            JsonOption(self.blocked_peak_entities),
            self.frames_pending,
            self.frames_blocked,
            self.frames_building,
            self.frames_retired,
        )?;
        if let Some((tick, s)) = self.last {
            write!(
                out,
                "{{\"tick\":{tick},\"pending_entities\":{},\"blocked_entities\":{},\
                 \"building_bytes\":{},\"retired_bytes\":{}}}",
                s.pending_entities, s.blocked_entities, s.building_bytes, s.retired_bytes,
            )?;
        } else {
            write!(out, "null")?;
        }
        write!(out, "}}")
    }
}

struct Transfer {
    total_bytes: u128,
    nonzero_frame_n: usize,
    bytes_per_frame: Distribution,
}

impl Transfer {
    fn collect(bytes: impl Iterator<Item = u64> + Clone) -> Self {
        Self {
            total_bytes: bytes.clone().map(u128::from).sum(),
            nonzero_frame_n: bytes.clone().filter(|&bytes| bytes != 0).count(),
            bytes_per_frame: Distribution::collect(bytes.map(u128::from)),
        }
    }
}

impl fmt::Display for Transfer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{{\"total_bytes\":{},\"nonzero_frame_n\":{},\"bytes_per_frame\":{}}}",
            self.total_bytes, self.nonzero_frame_n, self.bytes_per_frame,
        )
    }
}

type Coord = [i32; 3];

struct State {
    // Actual publication coordinate vector is not known until FrameSample. This
    // is the minimum valid source revision at each monitored coordinate.
    required: Vec<u64>,
    covers: Vec<bool>,
}

struct EditFootprint {
    changes: Vec<(Coord, Symbol)>,
    // Tracked coordinates, in the same order as the publication vector.
    affected: Vec<usize>,
}

fn replay_states(cells: &[Coord], edits: &EditLog) -> (Vec<State>, Vec<Option<EditFootprint>>) {
    let mut required = vec![1; cells.len()];
    let mut states = vec![State {
        required: required.clone(),
        covers: Vec::new(),
    }];
    let mut footprints = Vec::with_capacity(edits.0.len());
    let mut content = HashMap::new();
    for (index, edit) in edits.0.iter().enumerate() {
        let footprint = (|| {
            // If there is a gap or an unrecognised revision, do not infer any
            // subsequent state from an incomplete edit history.
            if states.len() != index + 1
                || EDIT_TICKS.get(index)?.0 != edit.tick
                || edit.revision != index as u64 + 2
            {
                return None;
            }
            let mut affected = Vec::new();
            let mut changes = Vec::new();
            // Script and analysis use the same delta iterator; a successful
            // step validated every previous Symbol before writing the targets.
            for (voxel, target) in edited_voxels_at(edit.tick) {
                let own = CellCoord::containing(voxel).0.to_array();
                affected.push(cells.iter().position(|&c| c == own)?);
                // Meshing uses the six face halos. An unchanged Cell can be
                // affected by its neighbour's boundary voxel.
                for offset in FACE_OFFSETS {
                    let neighbour = CellCoord::containing(voxel + offset).0.to_array();
                    if neighbour != own {
                        affected.push(cells.iter().position(|&c| c == neighbour)?);
                    }
                }
                changes.push((voxel.to_array(), target));
            }
            if changes.is_empty() {
                return None;
            }
            affected.sort_unstable();
            affected.dedup();
            Some(EditFootprint { changes, affected })
        })();
        if let Some(footprint) = &footprint {
            for &cell in &footprint.affected {
                required[cell] = edit.revision;
            }
            content.extend(footprint.changes.iter().copied());
            // This is a per-voxel effect check, not a comparison of revisions
            // or of whole Cells. An expansion can preserve the earlier hole
            // but a repair cannot, even when it has a greater revision number.
            let retains = |edit: &EditFootprint| {
                edit.changes
                    .iter()
                    .all(|(position, target)| content.get(position) == Some(target))
            };
            let mut covers: Vec<_> = footprints
                .iter()
                .map(|earlier: &Option<EditFootprint>| earlier.as_ref().is_some_and(retains))
                .collect();
            covers.push(true);
            states.push(State {
                required: required.clone(),
                covers,
            });
        }
        footprints.push(footprint);
    }
    (states, footprints)
}

#[derive(Clone, Copy)]
enum Stage {
    Cpu,
    Active,
    Draw,
}

const STAGES: [(Stage, &str); 3] = [
    (Stage::Cpu, "cpu_publication"),
    (Stage::Active, "gpu_active"),
    (Stage::Draw, "gpu_draw_list"),
];

#[derive(Clone, Copy)]
struct ObservationTimes {
    tick: u64,
    mesh_done_ns: u128,
    prepare_done_ns: u128,
    endpoint_ns: u128,
}

impl From<&FrameSample> for ObservationTimes {
    fn from(f: &FrameSample) -> Self {
        let mesh_done_ns = f.logic_done_offset_ns + f.mesh_update_ns;
        Self {
            tick: f.tick,
            mesh_done_ns,
            prepare_done_ns: mesh_done_ns + f.prepare_ns,
            endpoint_ns: f.endpoint_offset_ns,
        }
    }
}

impl ObservationTimes {
    fn observed_at(self, stage: Stage) -> u128 {
        match stage {
            Stage::Cpu => self.mesh_done_ns,
            Stage::Active | Stage::Draw => self.prepare_done_ns,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Hit {
    revision: u64,
    tick: u64,
    elapsed_frames: u64,
    observation_ns: u128,
    elapsed_ns: u128,
    endpoint_ns: u128,
    endpoint_elapsed_ns: u128,
}

impl Hit {
    fn new(
        edit: AppliedEdit,
        revision: u64,
        times: ObservationTimes,
        stage: Stage,
    ) -> Option<Self> {
        let observation_ns = times.observed_at(stage);
        Some(Self {
            revision,
            tick: times.tick,
            elapsed_frames: times.tick.checked_sub(edit.tick)?,
            observation_ns,
            elapsed_ns: observation_ns.checked_sub(edit.logic_done_ns)?,
            endpoint_ns: times.endpoint_ns,
            endpoint_elapsed_ns: times.endpoint_ns.checked_sub(edit.logic_done_ns)?,
        })
    }
}

impl fmt::Display for Hit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{{\"revision\":{},\"tick\":{},\"elapsed_frames\":{},\"observation_offset_ns\":{},\
             \"elapsed_ns\":{},\"frame_endpoint_offset_ns\":{},\"frame_endpoint_elapsed_ns\":{}}}",
            self.revision,
            self.tick,
            self.elapsed_frames,
            self.observation_ns,
            self.elapsed_ns,
            self.endpoint_ns,
            self.endpoint_elapsed_ns,
        )
    }
}

#[derive(Default)]
struct Milestones {
    exact: Option<Hit>,
    successor: Option<Hit>,
    first_newer: Option<u64>,
}

impl Milestones {
    fn observe(
        &mut self,
        edit: AppliedEdit,
        revision: u64,
        times: ObservationTimes,
        stage: Stage,
        covers: bool,
    ) {
        if revision < edit.revision {
            return;
        }
        let Some(hit) = Hit::new(edit, revision, times, stage) else {
            return;
        };
        if revision == edit.revision {
            self.exact.get_or_insert(hit);
        } else {
            self.first_newer.get_or_insert(revision);
            if covers {
                self.successor.get_or_insert(hit);
            }
        }
    }

    fn first_covering(&self) -> Option<Hit> {
        match (self.exact, self.successor) {
            (Some(exact), Some(successor)) => Some(if exact.tick <= successor.tick {
                exact
            } else {
                successor
            }),
            (a, b) => a.or(b),
        }
    }
}

struct EditStats {
    edit: AppliedEdit,
    changed_voxel_n: Option<usize>,
    affected_cells: Vec<Coord>,
    milestones: [Milestones; 3],
}

impl EditStats {
    fn milestones(&self, stage: Stage) -> &Milestones {
        &self.milestones[stage as usize]
    }

    fn statuses(&self, stage: Stage) -> (&'static str, &'static str) {
        if self.changed_voxel_n.is_none() {
            return ("invalid_edit_evidence", "invalid_edit_evidence");
        }
        let observed = self.milestones(stage);
        let active = matches!(stage, Stage::Draw).then(|| self.milestones(Stage::Active));
        let newer = observed.first_newer.or(active.and_then(|m| m.first_newer));
        let exact = if observed.exact.is_some() {
            "exact"
        } else if active.is_some_and(|m| m.exact.is_some()) {
            "not_in_draw_list"
        } else if observed.successor.is_some() || active.is_some_and(|m| m.successor.is_some()) {
            "coalesced"
        } else if newer.is_some() {
            "superseded_without_coverage"
        } else {
            "incomplete"
        };
        let coverage = if let Some(hit) = observed.first_covering() {
            if hit.revision == self.edit.revision {
                "exact"
            } else {
                "covered_by_successor"
            }
        } else if active.is_some_and(|m| m.first_covering().is_some()) {
            "not_in_draw_list"
        } else if newer.is_some() {
            "superseded_without_coverage"
        } else {
            "incomplete"
        };
        (exact, coverage)
    }
}

fn trace_edits(frames: &[FrameSample], edits: &EditLog) -> Vec<EditStats> {
    let cells: Vec<_> = edited_cells().iter().map(|c| c.0.to_array()).collect();
    let (states, footprints) = replay_states(&cells, edits);
    let mut results: Vec<_> = edits
        .0
        .iter()
        .zip(&footprints)
        .map(|(&edit, footprint)| EditStats {
            edit,
            changed_voxel_n: footprint.as_ref().map(|p| p.changes.len()),
            affected_cells: footprint
                .iter()
                .flat_map(|p| p.affected.iter().map(|&i| cells[i]))
                .collect(),
            milestones: std::array::from_fn(|_| Milestones::default()),
        })
        .collect();
    let mut publications = HashMap::<Vec<u64>, usize>::new();
    for f in frames {
        if f.cells.len() != cells.len() {
            continue;
        }
        let Some(samples) = cells
            .iter()
            .map(|coord| f.cells.iter().find(|c| &c.coord == coord))
            .collect::<Option<Vec<_>>>()
        else {
            continue;
        };
        let cpu: Option<Vec<_>> = samples.iter().map(|c| c.cpu_revision).collect();
        let times = ObservationTimes::from(f);
        if let Some(revision) = f
            .render_geometry_revision
            .filter(|&r| r != 0 && r <= f.logical_revision)
            && let Ok(state_index) = usize::try_from(revision - 1)
            && let Some(state) = states.get(state_index)
            && (state_index == 0 || edits.0[state_index - 1].tick <= f.tick)
            && let Some(vector) = cpu
            && vector
                .iter()
                .zip(&state.required)
                .all(|(&v, &min)| (min..=revision).contains(&v))
        {
            // Each non-initial revision changes at least one monitored Cell,
            // which must have that revision in its vector. Distinct validated
            // revisions therefore cannot share a vector.
            publications.insert(vector, state_index);
            observe_edits(
                &mut results,
                &footprints,
                state,
                revision,
                times,
                Stage::Cpu,
                |_| true,
            );
        }
        if let Some(vector) = samples
            .iter()
            .map(|c| c.gpu_revision)
            .collect::<Option<Vec<_>>>()
            && let Some(&state_index) = publications.get(&vector)
        {
            let state = &states[state_index];
            let revision = state_index as u64 + 1;
            observe_edits(
                &mut results,
                &footprints,
                state,
                revision,
                times,
                Stage::Active,
                |_| true,
            );
            observe_edits(
                &mut results,
                &footprints,
                state,
                revision,
                times,
                Stage::Draw,
                |p| p.affected.iter().all(|&i| samples[i].in_gpu_draw_list),
            );
        }
    }
    results
}

fn observe_edits(
    results: &mut [EditStats],
    footprints: &[Option<EditFootprint>],
    state: &State,
    revision: u64,
    times: ObservationTimes,
    stage: Stage,
    admitted: impl Fn(&EditFootprint) -> bool,
) {
    for (i, (result, footprint)) in results.iter_mut().zip(footprints).enumerate() {
        if footprint.as_ref().is_some_and(&admitted) {
            let covers = state.covers.get(i).copied().unwrap_or(false);
            result.milestones[stage as usize].observe(result.edit, revision, times, stage, covers);
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Delay {
    ns: u128,
    endpoint_ns: u128,
    frames: u128,
}

impl From<Hit> for Delay {
    fn from(hit: Hit) -> Self {
        Self {
            ns: hit.elapsed_ns,
            endpoint_ns: hit.endpoint_elapsed_ns,
            frames: hit.elapsed_frames.into(),
        }
    }
}

fn unobserved_through(
    edit: &EditStats,
    stage: Stage,
    last: Option<ObservationTimes>,
) -> Option<(u64, Delay)> {
    let last = last.filter(|f| edit.changed_voxel_n.is_some() && f.tick >= edit.edit.tick)?;
    Some((
        last.tick,
        Delay {
            ns: last
                .observed_at(stage)
                .checked_sub(edit.edit.logic_done_ns)?,
            endpoint_ns: last.endpoint_ns.checked_sub(edit.edit.logic_done_ns)?,
            frames: u128::from(last.tick - edit.edit.tick),
        },
    ))
}

fn write_delays(
    out: &mut dyn io::Write,
    delays: impl Iterator<Item = Delay> + Clone,
) -> io::Result<()> {
    write!(
        out,
        "{{\"elapsed_ns\":{},\"frame_endpoint_elapsed_ns\":{},\"elapsed_frames\":{}}}",
        Distribution::collect(delays.clone().map(|d| d.ns)),
        Distribution::collect(delays.clone().map(|d| d.endpoint_ns)),
        Distribution::collect(delays.map(|d| d.frames)),
    )
}

impl StatsSummary {
    pub fn write_json(&self, out: &mut dyn io::Write) -> io::Result<()> {
        write!(
            out,
            "{{\"schema\":1,\"quantiles\":\"nearest_rank\",\
             \"sample_note\":\"small samples: p95=max for 1..19, p99=max for 1..99; do not pool runs or groups\",\
             \"frame_group_scope\":\"measured_submitted_frames_only; pre_edit_motion_ends_before_first_script_edit\",\
             \"interval_scope\":\"both_endpoints_in_group\",\
             \"gpu_joint_scope\":\"calibrated_draw_through_resolve_and_optional_window_blit; null_if_unobserved\",\
             \"resource_scope\":\"renderer_prepare_snapshot; occupied_geometry_components_same_frame; arena_capacity_includes_ranges; uniform_bytes_separate; not_physical_vram; pending_is_unactivated_cpu_publication_not_queue_depth\",\
             \"edit_proof_scope\":\"cpu_geometry_revision_and_complete_tracked_nonempty_cell_vector; gpu_active_matches_recorded_cpu_vector; draw_requires_all_affected_cells_same_frame; successor_preserves_edited_voxel_targets\",\
             \"edit_time_scope\":\"logical_edit_step_done_to_mesh_update_done_or_prepare_done_observation_upper_bound_and_same_frame_endpoint; frame_delta_is_observed_tick_minus_edit_tick; draw_list_is_not_pixel_visibility; endpoint_is_not_scanout\",\
             \"edit_quantile_scope\":\"exact_and_covered_observed_only; all_attempts_lower_bound_uses_unobserved_through_last_sample_or_zero_if_no_post_edit_sample; not_a_completion_estimate\",\
             \"frames\":{{",
        )?;
        for (i, (name, group)) in ["all", "pre_edit_motion", "edit_and_settle"]
            .into_iter()
            .zip(&self.frames)
            .enumerate()
        {
            write!(out, "{}\"{name}\":", if i == 0 { "" } else { "," })?;
            group.write_json(out)?;
        }
        write!(
            out,
            "}},\"edit_latency\":{{\"scheduled_n\":{},\"applied_n\":{}",
            EDIT_TICKS.len(),
            self.edits.len()
        )?;
        for (stage, name) in STAGES {
            let milestones = self.edits.iter().map(|edit| edit.milestones(stage));
            let observed = milestones.clone().filter_map(Milestones::first_covering);
            write!(out, ",\"{name}\":{{\"exact\":")?;
            write_delays(out, milestones.filter_map(|m| m.exact.map(Delay::from)))?;
            write!(out, ",\"first_covering_observed\":")?;
            write_delays(out, observed.clone().map(Delay::from))?;
            let unresolved_n = self.edits.len() - observed.count();
            write!(
                out,
                ",\"first_covering_unobserved_n\":{unresolved_n},\"first_covering_all_attempts_lower_bound\":"
            )?;
            write_delays(
                out,
                self.edits.iter().map(|edit| {
                    edit.milestones(stage)
                        .first_covering()
                        .map(Delay::from)
                        .or_else(|| {
                            unobserved_through(edit, stage, self.last).map(|(_, delay)| delay)
                        })
                        .unwrap_or_default()
                }),
            )?;
            write!(out, "}}")?;
        }
        write!(out, ",\"edits\":[")?;
        for (i, edit) in self.edits.iter().enumerate() {
            write!(
                out,
                "{}{{\"tick\":{},\"revision\":{},\"logic_done_offset_ns\":{},\"changed_voxel_n\":{},\"affected_cells\":{:?}",
                if i == 0 { "" } else { "," },
                edit.edit.tick,
                edit.edit.revision,
                edit.edit.logic_done_ns,
                JsonOption(edit.changed_voxel_n),
                edit.affected_cells,
            )?;
            for (stage, name) in STAGES {
                let observed = edit.milestones(stage);
                let (exact_status, coverage_status) = edit.statuses(stage);
                write!(
                    out,
                    ",\"{name}\":{{\"exact_status\":\"{exact_status}\",\"coverage_status\":\"{coverage_status}\",\
                     \"exact\":{},\"first_covering_successor\":{},\"first_newer_observed_revision\":{},\"unobserved_through\":",
                    JsonOption(observed.exact),
                    JsonOption(observed.successor),
                    JsonOption(observed.first_newer),
                )?;
                if observed.first_covering().is_none()
                    && let Some((tick, delay)) = unobserved_through(edit, stage, self.last)
                {
                    write!(
                        out,
                        "{{\"tick\":{tick},\"elapsed_ns\":{},\"frame_endpoint_elapsed_ns\":{},\"elapsed_frames\":{}}}",
                        delay.ns, delay.endpoint_ns, delay.frames,
                    )?;
                } else {
                    write!(out, "null")?;
                }
                write!(out, "}}")?;
            }
            write!(out, "}}")?;
        }
        write!(out, "]}}}}")
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use glam::{DVec3, IVec3};

    use crate::demo::gs0::{Replay, SHIP_INDEX};

    use super::{super::gs0_evidence::CellSample, *};

    fn edits(n: usize) -> EditLog {
        let mut log = EditLog::default();
        for (index, &(tick, _)) in EDIT_TICKS[..n].iter().enumerate() {
            log.record(tick, logic_ns(tick), index as u64 + 2);
        }
        log
    }

    fn logic_ns(tick: u64) -> u128 {
        u128::from(tick) * 1_000 + 10
    }

    fn frame(
        tick: u64,
        logical_revision: u64,
        cpu_geometry_revision: u64,
        cpu: [u64; 4],
        gpu: [u64; 4],
        drawn: [bool; 4],
    ) -> FrameSample {
        FrameSample {
            tick,
            logical_revision,
            render_geometry_revision: Some(cpu_geometry_revision),
            cells: edited_cells()
                .iter()
                .enumerate()
                .map(|(i, c)| CellSample {
                    coord: c.0.to_array(),
                    cpu_revision: Some(cpu[i]),
                    gpu_revision: Some(gpu[i]),
                    in_gpu_draw_list: drawn[i],
                })
                .collect(),
            logic_ns: 10,
            logic_done_offset_ns: logic_ns(tick),
            mesh_update_ns: 50,
            prepare_ns: 20,
            encode_ns: 30,
            submit_ns: 40,
            after_submit_ns: 3,
            frame_interval_ns: (tick != 0).then_some(1_000),
            endpoint_offset_ns: logic_ns(tick) + 150,
            ..FrameSample::default()
        }
    }

    #[test]
    fn nearest_rank_uses_exact_values_and_keeps_the_small_sample_tail() {
        assert_eq!(Distribution::collect([]), Distribution::default());
        assert_eq!(Distribution::collect([0, 2]).p50, Some(0));
        assert_eq!(Distribution::collect([0, 2]).p99, Some(2));
        assert_eq!(
            Distribution::collect((1..=100).rev()),
            Distribution {
                n: 100,
                p50: Some(50),
                p95: Some(95),
                p99: Some(99),
                max: Some(100),
            }
        );
        let edits = Distribution::collect(1..=18);
        assert_eq!(
            (edits.p50, edits.p95, edits.p99, edits.max),
            (Some(9), Some(18), Some(18), Some(18))
        );
    }

    #[test]
    fn measures_phase_intervals_gpu_missing_and_same_frame_resource_peak() {
        let mut frames = [
            frame(118, 1, 1, [1; 4], [1; 4], [true; 4]),
            frame(119, 1, 1, [1; 4], [1; 4], [true; 4]),
            frame(120, 2, 1, [1; 4], [1; 4], [true; 4]),
            frame(121, 2, 1, [1; 4], [1; 4], [true; 4]),
        ];
        frames[0].gpu.active_bytes = 70;
        frames[1].gpu.active_bytes = 100;
        frames[1].gpu.uniform_bytes_this_frame = 7;
        frames[2].frame_interval_ns = Some(8_000);
        frames[2].gpu_ns = Some(57);
        frames[2].gpu = ResidencyStats {
            active_bytes: 85,
            building_bytes: 30,
            retired_bytes: 2,
            arena_bytes: 200,
            arena_pages: 2,
            resident_uniform_bytes: 27,
            pending_entities: 2,
            blocked_entities: 1,
            uploaded_bytes_this_frame: 11,
            uniform_bytes_this_frame: 9,
            ..ResidencyStats::default()
        };
        frames[3].gpu.active_bytes = 49;
        frames[3].gpu.retired_bytes = 45;
        let summary = summarize(&frames, &edits(1));
        let [all, motion, changed] = &summary.frames;
        assert_eq!((all.frame_n, motion.frame_n, changed.frame_n), (4, 2, 2));
        assert_eq!(
            (
                all.interval_ns.n,
                motion.interval_ns.n,
                changed.interval_ns.n
            ),
            (3, 1, 1)
        );
        assert_eq!(
            (all.interval_ns.max, changed.interval_ns.max),
            (Some(8_000), Some(1_000))
        );
        assert_eq!(
            (
                all.gpu_joint_ns.n,
                motion.gpu_joint_ns.n,
                changed.gpu_joint_ns.max
            ),
            (1, 0, Some(57))
        );
        assert_eq!(all.encode_through_submit_ns.p99, Some(70));
        let res = &all.resources;
        assert_eq!(
            (
                res.active_peak_bytes,
                res.building_peak_bytes,
                res.retired_peak_bytes
            ),
            (Some(100), Some(30), Some(45))
        );
        assert_eq!(
            res.occupied_peak
                .map(|(tick, gpu)| (tick, occupied_geometry(&gpu))),
            Some((120, 117))
        );
        assert_eq!(
            (
                res.arena_capacity_peak_bytes,
                res.arena_peak_pages,
                res.resident_uniform_peak_bytes
            ),
            (Some(200), Some(2), Some(27))
        );
        assert_eq!(
            (
                res.frames_pending,
                res.frames_blocked,
                res.frames_building,
                res.frames_retired
            ),
            (1, 1, 1, 2)
        );
        assert_eq!(
            (
                all.resources.geometry_transfer.total_bytes,
                motion.resources.geometry_transfer.total_bytes,
                changed.resources.geometry_transfer.total_bytes
            ),
            (11, 0, 11)
        );
        assert_eq!(all.resources.uniform_transfer.total_bytes, 16);
        let mut json = Vec::new();
        summary.write_json(&mut json).unwrap();
        let json = String::from_utf8(json).unwrap();
        assert!(json.contains("\"gpu_joint_ns\":null,\"gpu_joint_missing_n\":2"));
        assert!(json.contains("\"gpu_joint_ns\":{\"n\":1,\"p50\":57"));
        assert!(json.contains("\"occupied_geometry_peak\":{\"tick\":120,\"bytes\":117"));
    }

    #[test]
    fn rejects_partial_and_unknown_vectors_but_accepts_reused_cells_and_actual_draws() {
        let frames = [
            frame(119, 1, 1, [1; 4], [1; 4], [true; 4]),
            frame(120, 2, 2, [2, 1, 2, 2], [2, 1, 2, 2], [true; 4]),
            frame(121, 2, 1, [2; 4], [2; 4], [true; 4]),
            frame(122, 2, 2, [2; 4], [2, 1, 2, 2], [true; 4]),
            frame(123, 2, 2, [2; 4], [2; 4], [true, false, true, true]),
            frame(150, 3, 3, [2, 2, 3, 2], [2, 2, 3, 2], [true; 4]),
            frame(151, 3, 3, [2, 2, 3, 3], [3; 4], [true; 4]),
            frame(
                152,
                3,
                3,
                [2, 2, 3, 3],
                [2, 2, 3, 3],
                [false, false, true, true],
            ),
            frame(153, 3, 3, [2, 2, 3, 3], [2, 2, 3, 3], [true; 4]),
        ];
        let log = edits(2);
        let results = trace_edits(&frames[..frames.len() - 1], &log);
        let first = &results[0];
        assert_eq!(first.milestones(Stage::Cpu).exact.unwrap().tick, 122);
        assert_eq!(first.milestones(Stage::Active).exact.unwrap().tick, 123);
        assert_eq!(
            first.statuses(Stage::Draw),
            ("not_in_draw_list", "not_in_draw_list")
        );
        let second = &results[1];
        assert_eq!(second.affected_cells, [[0, 0, 0], [1, 0, 0]]);
        assert_eq!(second.milestones(Stage::Cpu).exact.unwrap().tick, 151);
        assert_eq!(second.milestones(Stage::Active).exact.unwrap().tick, 152);
        let hit = second.milestones(Stage::Draw).exact.unwrap();
        assert_eq!(
            (
                hit.tick,
                hit.elapsed_frames,
                hit.elapsed_ns,
                hit.endpoint_elapsed_ns
            ),
            (152, 2, 2_070, 2_150)
        );
        let results = trace_edits(&frames, &log);
        assert_eq!(
            results[0].statuses(Stage::Draw),
            ("not_in_draw_list", "covered_by_successor")
        );
        assert_eq!(
            results[0].milestones(Stage::Draw).successor.unwrap().tick,
            153
        );
    }

    #[test]
    fn recognizes_late_gpu_activation_of_a_previously_published_cpu_vector() {
        let mut duplicate = frame(120, 2, 2, [2; 4], [2; 4], [true; 4]);
        duplicate.cells[0].coord = duplicate.cells[1].coord;
        let mut absent = frame(121, 2, 2, [2; 4], [2; 4], [true; 4]);
        absent.cells[0].cpu_revision = None;
        let mut complete = frame(122, 2, 2, [2; 4], [1; 4], [true; 4]);
        // Vectors are matched by coordinate, not their source list order.
        complete.cells.reverse();
        let results = trace_edits(
            &[
                duplicate,
                absent,
                complete,
                frame(150, 3, 3, [2, 2, 3, 3], [2; 4], [true; 4]),
            ],
            &edits(2),
        );
        assert_eq!(results[0].milestones(Stage::Cpu).exact.unwrap().tick, 122);
        assert_eq!(results[0].milestones(Stage::Draw).exact.unwrap().tick, 150);
        assert_eq!(
            results[1].statuses(Stage::Draw),
            ("incomplete", "incomplete")
        );
    }

    #[test]
    fn coalesced_carve_counts_but_restoring_the_wall_does_not_cover_an_unseen_edit() {
        let frames = [
            frame(119, 1, 1, [1; 4], [1; 4], [true; 4]),
            frame(157, 10, 4, [4, 4, 3, 3], [4, 4, 1, 1], [true; 4]),
            frame(158, 11, 4, [4, 4, 3, 3], [4, 4, 3, 3], [true; 4]),
            frame(210, 19, 19, [19; 4], [1; 4], [true; 4]),
            frame(211, 19, 19, [19; 4], [19; 4], [true; 4]),
        ];
        let summary = summarize(&frames, &edits(18));
        let mut observed = Vec::new();
        let mut all_bounds = Vec::new();
        for edit in &summary.edits {
            if let Some(hit) = edit.milestones(Stage::Draw).first_covering() {
                observed.push(hit.elapsed_frames.into());
                all_bounds.push(hit.elapsed_frames.into());
            } else {
                all_bounds.push(
                    unobserved_through(edit, Stage::Draw, summary.last)
                        .unwrap()
                        .1
                        .frames,
                );
            }
        }
        assert_eq!(observed, [38, 8, 7, 1]);
        assert_eq!(all_bounds.len(), 18);
        assert!(Distribution::collect(all_bounds).p95 > Distribution::collect(observed).p95);
        assert_eq!(
            summary.edits[0].statuses(Stage::Cpu),
            ("coalesced", "covered_by_successor")
        );
        assert_eq!(
            summary.edits[0]
                .milestones(Stage::Cpu)
                .successor
                .unwrap()
                .tick,
            157
        );
        assert_eq!(
            summary.edits[0]
                .milestones(Stage::Draw)
                .successor
                .unwrap()
                .tick,
            158
        );
        for skipped in &summary.edits[3..17] {
            for (stage, _) in STAGES {
                assert_eq!(
                    skipped.statuses(stage),
                    ("superseded_without_coverage", "superseded_without_coverage")
                );
                assert!(skipped.milestones(stage).first_covering().is_none());
            }
        }
        assert_eq!(
            summary.edits[17].milestones(Stage::Cpu).exact.unwrap().tick,
            210
        );
        assert_eq!(
            summary.edits[17]
                .milestones(Stage::Active)
                .exact
                .unwrap()
                .tick,
            211
        );
        assert_eq!(
            summary.edits[17]
                .milestones(Stage::Draw)
                .exact
                .unwrap()
                .tick,
            211
        );
    }

    #[test]
    fn a_successful_logical_edit_in_a_failed_frame_is_not_silently_dropped() {
        let prefix = [frame(119, 1, 1, [1; 4], [1; 4], [true; 4])];
        let summary = summarize(&prefix, &edits(1));
        let edit = &summary.edits[0];
        assert_eq!(edit.edit.tick, 120);
        for (stage, _) in STAGES {
            assert_eq!(edit.statuses(stage), ("incomplete", "incomplete"));
            assert!(unobserved_through(edit, stage, summary.last).is_none());
        }
        assert_eq!(summary.frames[2].encode_ns.n, 0);

        let mut gap = EditLog::default();
        gap.record(150, logic_ns(150), 3);
        let results = trace_edits(&[frame(150, 3, 3, [3; 4], [3; 4], [true; 4])], &gap);
        assert_eq!(
            results[0].statuses(Stage::Cpu),
            ("invalid_edit_evidence", "invalid_edit_evidence")
        );
        assert_eq!(
            results[0].statuses(Stage::Draw),
            ("invalid_edit_evidence", "invalid_edit_evidence")
        );
    }

    #[test]
    fn replay_delta_equals_actual_symbol_changes_and_repair_restores_the_wall() {
        let (mut replay, mut demo, mut camera) = Replay::new(DVec3::ZERO).unwrap();
        let patch: Vec<_> = edited_voxels_at(210)
            .map(|(position, _)| position)
            .collect();
        assert_eq!(patch.len(), 512);
        let initial = demo.logic.entities[SHIP_INDEX].model.snapshot();
        let mut last = initial.clone();
        for tick in 0..=210 {
            replay.step(&mut demo, &mut camera, tick).unwrap();
            let actual = demo.logic.entities[SHIP_INDEX].model.snapshot();
            let planned: HashMap<IVec3, Symbol> = edited_voxels_at(tick).collect();
            if planned.is_empty() {
                assert_eq!(actual.version(), last.version());
                continue;
            }
            assert_eq!(actual.version(), last.version() + 1);
            let actual_changes: HashMap<_, _> = patch
                .iter()
                .filter_map(|&pos| {
                    let after = actual.symbol_at(pos);
                    (after != last.symbol_at(pos)).then_some((pos, after))
                })
                .collect();
            assert_eq!(actual_changes, planned, "tick {tick}");
            last = actual;
        }
        assert_eq!(last.version(), 19);
        assert!(
            patch
                .iter()
                .all(|&q| last.symbol_at(q) == initial.symbol_at(q))
        );
    }
}

use std::time::{Duration, Instant};
use voxel_render::scene::{CellBuildPlan, CellCoord, MeshArtifact};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ForegroundStrategy {
    Serial,
    Candidate,
}

impl ForegroundStrategy {
    pub const fn is_available(self) -> bool {
        match self {
            Self::Serial | Self::Candidate => true,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ForegroundResultCounts {
    pub artifacts: usize,
    pub empty_artifacts: usize,
    pub rectangles: usize,
    pub triangle_vertices: usize,
    pub triangle_indices: usize,
    pub payload_bytes: usize,
    pub owned_capacity_bytes: usize,
}

impl ForegroundResultCounts {
    pub(super) fn from_artifact(artifact: &MeshArtifact) -> Self {
        let memory = artifact.memory();
        Self {
            artifacts: 1,
            empty_artifacts: usize::from(artifact.is_empty()),
            rectangles: artifact.rects.len(),
            triangle_vertices: artifact.template.vertices.len(),
            triangle_indices: artifact.template.indices.len(),
            payload_bytes: memory.payload_bytes,
            owned_capacity_bytes: memory.owned_capacity_bytes,
        }
    }

    fn accumulate(&mut self, rhs: Self) {
        self.artifacts += rhs.artifacts;
        self.empty_artifacts += rhs.empty_artifacts;
        self.rectangles += rhs.rectangles;
        self.triangle_vertices += rhs.triangle_vertices;
        self.triangle_indices += rhs.triangle_indices;
        self.payload_bytes += rhs.payload_bytes;
        self.owned_capacity_bytes += rhs.owned_capacity_bytes;
    }
}

#[derive(Debug)]
pub struct ForegroundCellTrace {
    pub cell: CellCoord,
    pub wave: usize,
    pub lane: usize,
    /// Zero for individually unqueued Cells within the serial task.
    pub enqueue_to_start: Duration,
    pub worker_wall: Duration,
    pub into_local: Duration,
    pub plan: Duration,
    pub mesher_init: Duration,
    pub build_bounded: Duration,
    pub scratch_bytes_estimated: usize,
    pub result_bytes_estimated: usize,
    pub result: ForegroundResultCounts,
}

impl ForegroundCellTrace {
    pub(super) fn new(cell: CellCoord, into_local: Duration) -> Self {
        Self {
            cell,
            wave: 0,
            lane: 0,
            enqueue_to_start: Duration::ZERO,
            worker_wall: Duration::ZERO,
            into_local,
            plan: Duration::ZERO,
            mesher_init: Duration::ZERO,
            build_bounded: Duration::ZERO,
            scratch_bytes_estimated: 0,
            result_bytes_estimated: 0,
            result: ForegroundResultCounts::default(),
        }
    }

    pub(super) fn record_plan(&mut self, plan: &CellBuildPlan, elapsed: Duration) {
        self.plan = elapsed;
        self.scratch_bytes_estimated = plan.scratch_bytes;
        self.result_bytes_estimated = plan.result_bytes;
    }
}

#[derive(Debug)]
pub struct ForegroundWaveTrace {
    pub cells: usize,
    /// Number of submitted lanes; does not assert that threads ran simultaneously.
    pub lanes: usize,
    pub peak_scratch_bytes_estimated: usize,
    pub result_bytes_estimated: usize,
    pub enqueue_to_start: Duration,
    pub worker_wall: Duration,
    pub join_wait: Duration,
}

/// All elapsed values are wall-clock measurements; overlapping spans are not
/// additive. In particular `join_wait` can overlap both `enqueue_to_start` and
/// `worker_wall`. Here `worker_wall` spans the first worker start to the last
/// worker finish, including inter-wave gaps; it is not a sum of worker times.
/// `join_wait` sums the nonoverlapping host waits. `total` is measured directly
/// on the calling thread.
#[derive(Debug)]
pub struct ForegroundEditTrace {
    pub strategy: ForegroundStrategy,
    pub total: Duration,
    pub cell_edit_input: Duration,
    pub into_local: Duration,
    pub plan: Duration,
    pub enqueue_to_start: Duration,
    pub worker_wall: Duration,
    pub build_bounded_sum: Duration,
    pub join_wait: Duration,
    pub from_frozen: Duration,
    pub publish: Duration,
    pub post_publish: Duration,
    /// `None` for an empty request or an edit staged in an unpublished epoch.
    pub published_at: Option<Instant>,
    pub snapshot_bytes_estimated: usize,
    /// Peak scratch reservation across waves (one active build for serial).
    pub peak_scratch_bytes_estimated: usize,
    pub result_bytes_estimated: usize,
    pub result: ForegroundResultCounts,
    pub cells: Vec<ForegroundCellTrace>,
    pub lanes: usize,
    pub waves: Vec<ForegroundWaveTrace>,
}

impl ForegroundEditTrace {
    pub(super) fn new(strategy: ForegroundStrategy) -> Self {
        Self {
            strategy,
            total: Duration::ZERO,
            cell_edit_input: Duration::ZERO,
            into_local: Duration::ZERO,
            plan: Duration::ZERO,
            enqueue_to_start: Duration::ZERO,
            worker_wall: Duration::ZERO,
            build_bounded_sum: Duration::ZERO,
            join_wait: Duration::ZERO,
            from_frozen: Duration::ZERO,
            publish: Duration::ZERO,
            post_publish: Duration::ZERO,
            published_at: None,
            snapshot_bytes_estimated: 0,
            peak_scratch_bytes_estimated: 0,
            result_bytes_estimated: 0,
            result: ForegroundResultCounts::default(),
            cells: Vec::new(),
            lanes: 0,
            waves: Vec::new(),
        }
    }

    pub(super) fn summarize_build(&mut self) {
        for cell in &self.cells {
            self.build_bounded_sum += cell.build_bounded;
            self.result.accumulate(cell.result);
        }
        for wave in &self.waves {
            self.lanes = self.lanes.max(wave.lanes);
            self.peak_scratch_bytes_estimated = self
                .peak_scratch_bytes_estimated
                .max(wave.peak_scratch_bytes_estimated);
            self.join_wait += wave.join_wait;
        }
    }

    /// Print integer nanoseconds and counts after the measured workload.
    pub fn print_record(&self, run: &str, edit_index: usize) {
        println!(
            "foreground_edit run={run} edit={edit_index} strategy={:?} cells={} lanes={} waves={} total_ns={} cell_edit_input_ns={} into_local_ns={} plan_ns={} enqueue_to_start_ns={} worker_wall_ns={} build_bounded_sum_ns={} join_wait_ns={} from_frozen_ns={} publish_ns={} post_publish_ns={} published={} snapshot_bytes_estimated={} peak_scratch_bytes_estimated={} result_bytes_estimated={} artifacts={} empty_artifacts={} rectangles={} triangle_vertices={} triangle_indices={} result_payload_bytes={} result_owned_capacity_bytes={}",
            self.strategy,
            self.cells.len(),
            self.lanes,
            self.waves.len(),
            self.total.as_nanos(),
            self.cell_edit_input.as_nanos(),
            self.into_local.as_nanos(),
            self.plan.as_nanos(),
            self.enqueue_to_start.as_nanos(),
            self.worker_wall.as_nanos(),
            self.build_bounded_sum.as_nanos(),
            self.join_wait.as_nanos(),
            self.from_frozen.as_nanos(),
            self.publish.as_nanos(),
            self.post_publish.as_nanos(),
            self.published_at.is_some(),
            self.snapshot_bytes_estimated,
            self.peak_scratch_bytes_estimated,
            self.result_bytes_estimated,
            self.result.artifacts,
            self.result.empty_artifacts,
            self.result.rectangles,
            self.result.triangle_vertices,
            self.result.triangle_indices,
            self.result.payload_bytes,
            self.result.owned_capacity_bytes,
        );
        for (index, wave) in self.waves.iter().enumerate() {
            println!(
                "foreground_wave run={run} edit={edit_index} index={index} cells={} lanes={} peak_scratch_bytes_estimated={} result_bytes_estimated={} enqueue_to_start_ns={} worker_wall_ns={} join_wait_ns={}",
                wave.cells,
                wave.lanes,
                wave.peak_scratch_bytes_estimated,
                wave.result_bytes_estimated,
                wave.enqueue_to_start.as_nanos(),
                wave.worker_wall.as_nanos(),
                wave.join_wait.as_nanos(),
            );
        }
        for (index, cell) in self.cells.iter().enumerate() {
            let coord = cell.cell.0;
            println!(
                "foreground_cell run={run} edit={edit_index} index={index} cell={},{},{} wave={} lane={} enqueue_to_start_ns={} worker_wall_ns={} into_local_ns={} plan_ns={} mesher_init_ns={} build_bounded_ns={} scratch_bytes_estimated={} result_bytes_estimated={} empty={} rectangles={} triangle_vertices={} triangle_indices={} result_payload_bytes={} result_owned_capacity_bytes={}",
                coord.x,
                coord.y,
                coord.z,
                cell.wave,
                cell.lane,
                cell.enqueue_to_start.as_nanos(),
                cell.worker_wall.as_nanos(),
                cell.into_local.as_nanos(),
                cell.plan.as_nanos(),
                cell.mesher_init.as_nanos(),
                cell.build_bounded.as_nanos(),
                cell.scratch_bytes_estimated,
                cell.result_bytes_estimated,
                cell.result.empty_artifacts != 0,
                cell.result.rectangles,
                cell.result.triangle_vertices,
                cell.result.triangle_indices,
                cell.result.payload_bytes,
                cell.result.owned_capacity_bytes,
            );
        }
    }
}

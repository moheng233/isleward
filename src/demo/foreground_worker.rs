use std::{sync::Arc, time::Instant};

use bootstarp_tasks::{Cancellation, TaskClass, TaskExecutor};
use voxel_render::scene::{
    BudgetBlocked, BudgetKind, BuildCancellation, CellBuildInput, CellBuildPlan, CellMesher,
    MeshArtifact, VoxelSceneError,
};

use super::{
    ForegroundCellTrace, ForegroundEditTrace, ForegroundResultCounts, ForegroundStrategy,
    ForegroundWaveTrace,
};

type Artifacts = Vec<Arc<MeshArtifact>>;

pub(super) struct WorkerTrace {
    enqueue_to_start: std::time::Duration,
    worker_wall: std::time::Duration,
    cells: Vec<ForegroundCellTrace>,
}

fn build_cell(
    input: &CellBuildInput,
    plan: &CellBuildPlan,
    cancellation: &BuildCancellation,
    trace: Option<&mut ForegroundCellTrace>,
) -> Result<Arc<MeshArtifact>, VoxelSceneError> {
    let init_started = trace.is_some().then(Instant::now);
    let mut mesher = CellMesher::default();
    let build_started = trace.is_some().then(Instant::now);
    let artifact = mesher.build_bounded(input, plan, cancellation)?;
    if let (Some(trace), Some(init_started), Some(build_started)) =
        (trace, init_started, build_started)
    {
        trace.build_bounded = build_started.elapsed();
        trace.mesher_init = build_started.duration_since(init_started);
        trace.result = ForegroundResultCounts::from_artifact(&artifact);
        let result = Arc::new(artifact);
        drop(mesher);
        trace.worker_wall = init_started.elapsed();
        return Ok(result);
    }
    Ok(Arc::new(artifact))
}

pub(super) fn build_serial(
    inputs: &[CellBuildInput],
    plans: Vec<CellBuildPlan>,
    cancel: Cancellation,
    mut cell_traces: Option<Vec<ForegroundCellTrace>>,
    enqueued: Option<Instant>,
) -> Result<(Artifacts, Option<WorkerTrace>), VoxelSceneError> {
    let started = enqueued.map(|_| Instant::now());
    let cancellation = BuildCancellation::default();
    let artifacts = inputs
        .iter()
        .zip(plans)
        .enumerate()
        .map(|(index, (input, plan))| {
            if cancel.is_cancelled() {
                return Err(VoxelSceneError::Cancelled);
            }
            build_cell(
                input,
                &plan,
                &cancellation,
                cell_traces.as_mut().map(|cells| &mut cells[index]),
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let timing = match (cell_traces, enqueued, started) {
        (Some(cells), Some(enqueued), Some(started)) => Some(WorkerTrace {
            enqueue_to_start: started.duration_since(enqueued),
            worker_wall: started.elapsed(),
            cells,
        }),
        _ => None,
    };
    Ok((artifacts, timing))
}

pub(super) fn build_artifacts(
    executor: &TaskExecutor,
    inputs: &[CellBuildInput],
    plans: Vec<CellBuildPlan>,
    strategy: ForegroundStrategy,
    scratch_limit: usize,
    cell_traces: Option<Vec<ForegroundCellTrace>>,
    trace: Option<&mut ForegroundEditTrace>,
) -> Result<Artifacts, VoxelSceneError> {
    if strategy == ForegroundStrategy::Candidate
        && inputs.len() > 1
        && executor.limits().workers > 1
    {
        return build_waves(executor, inputs, plans, scratch_limit, cell_traces, trace);
    }
    let profiling = trace.is_some();
    let task_inputs = inputs.to_vec();
    let mut group = executor.group(TaskClass::Render);
    let enqueued = profiling.then(Instant::now);
    group
        .submit(move |cancel| build_serial(&task_inputs, plans, cancel, cell_traces, enqueued))
        .map_err(VoxelSceneError::TaskFailed)?;
    let wait_started = profiling.then(Instant::now);
    let mut waited = group.wait().map_err(VoxelSceneError::TaskFailed)?;
    let join_wait = wait_started.map(|started| started.elapsed());
    let (artifacts, worker) = waited.pop().ok_or(VoxelSceneError::InvalidArtifact)??;
    if let (Some(trace), Some(worker), Some(join_wait)) = (trace, worker, join_wait) {
        trace.enqueue_to_start = worker.enqueue_to_start;
        trace.worker_wall = worker.worker_wall;
        trace.cells = worker.cells;
        trace.waves.push(ForegroundWaveTrace {
            cells: trace.cells.len(),
            lanes: 1,
            peak_scratch_bytes_estimated: trace
                .cells
                .iter()
                .map(|cell| cell.scratch_bytes_estimated)
                .max()
                .unwrap_or(0),
            result_bytes_estimated: trace.result_bytes_estimated,
            enqueue_to_start: worker.enqueue_to_start,
            worker_wall: worker.worker_wall,
            join_wait,
        });
        trace.summarize_build();
    }
    Ok(artifacts)
}

/// Maximal contiguous prefix under the same per-edit scratch limit. Plan
/// order is preserved and both concurrent scratch and retained output are
/// admitted before submission (output is checked by the caller over all plans).
fn wave_prefix(plans: &[CellBuildPlan], max_width: usize, scratch_limit: usize) -> (usize, usize) {
    let mut width = 0;
    let mut scratch = 0usize;
    for plan in plans.iter().take(max_width) {
        let Some(next) = scratch.checked_add(plan.scratch_bytes) else {
            break;
        };
        if next > scratch_limit {
            break;
        }
        scratch = next;
        width += 1;
    }
    (width, scratch)
}

fn build_waves(
    executor: &TaskExecutor,
    inputs: &[CellBuildInput],
    plans: Vec<CellBuildPlan>,
    scratch_limit: usize,
    cell_traces: Option<Vec<ForegroundCellTrace>>,
    mut trace: Option<&mut ForegroundEditTrace>,
) -> Result<Artifacts, VoxelSceneError> {
    let max_width = executor.limits().workers;
    let profiling = trace.is_some();
    let mut plans = plans.into_iter();
    let mut cell_traces = cell_traces.map(Vec::into_iter);
    let mut artifacts = Vec::with_capacity(inputs.len());
    let mut edit_first_start: Option<Instant> = None;
    let mut edit_last_finish: Option<Instant> = None;
    let mut wave_index = 0;
    while let Some(next) = plans.as_slice().first() {
        let (width, peak_scratch) = wave_prefix(plans.as_slice(), max_width, scratch_limit);
        if width == 0 {
            return Err(VoxelSceneError::BudgetBlocked(BudgetBlocked {
                kind: BudgetKind::Scratch,
                required: next.scratch_bytes,
                limit: scratch_limit,
            }));
        }
        let first_output = artifacts.len();
        let mut group = executor.group(TaskClass::Render);
        let mut wave_enqueued = None;
        for lane in 0..width {
            let input = inputs[first_output + lane].clone();
            let plan = plans
                .next()
                .expect("width was derived from remaining plans");
            let row = cell_traces.as_mut().and_then(Iterator::next);
            let enqueued = profiling.then(Instant::now);
            if lane == 0 {
                wave_enqueued = enqueued;
            }
            if let Err(error) = group.submit(move |cancel| {
                let started = enqueued.map(|_| Instant::now());
                let cancellation = BuildCancellation::default().with_runtime(cancel);
                let mut row = row;
                let artifact = build_cell(&input, &plan, &cancellation, row.as_mut())?;
                let timing = match (row, enqueued, started) {
                    (Some(mut row), Some(enqueued), Some(started)) => {
                        let finished = Instant::now();
                        row.wave = wave_index;
                        row.lane = lane;
                        row.enqueue_to_start = started.duration_since(enqueued);
                        row.worker_wall = finished.duration_since(started);
                        Some((row, started, finished))
                    }
                    _ => None,
                };
                Ok::<_, VoxelSceneError>((artifact, timing))
            }) {
                // Dropping a TaskGroup cancels but does not wait. Drain here
                // so no worker retains this batch's scratch after failure.
                group.cancel();
                let _ = group.wait();
                return Err(VoxelSceneError::TaskFailed(error));
            }
        }
        let wait_started = profiling.then(Instant::now);
        let worked = group.wait().map_err(VoxelSceneError::TaskFailed)?;
        let join_wait = wait_started.map(|started| started.elapsed());
        let mut wave_first_start: Option<Instant> = None;
        let mut wave_last_finish: Option<Instant> = None;
        let mut wave_result_bytes = 0;
        // TaskGroup yields submission order, not completion order. The whole
        // wave is already joined, including when a Cell returns an error.
        for value in worked {
            let (artifact, timing) = value?;
            if let (Some(trace), Some((row, started, finished))) = (trace.as_deref_mut(), timing) {
                wave_first_start =
                    Some(wave_first_start.map_or(started, |other| other.min(started)));
                wave_last_finish =
                    Some(wave_last_finish.map_or(finished, |other| other.max(finished)));
                wave_result_bytes += row.result_bytes_estimated;
                trace.cells.push(row);
            }
            artifacts.push(artifact);
        }
        if let (Some(trace), Some(enqueued), Some(started), Some(finished), Some(join_wait)) = (
            trace.as_deref_mut(),
            wave_enqueued,
            wave_first_start,
            wave_last_finish,
            join_wait,
        ) {
            let enqueue_to_start = started.duration_since(enqueued);
            if edit_first_start.is_none() {
                edit_first_start = Some(started);
                trace.enqueue_to_start = enqueue_to_start;
            }
            edit_last_finish = Some(finished);
            trace.waves.push(ForegroundWaveTrace {
                cells: width,
                lanes: width,
                peak_scratch_bytes_estimated: peak_scratch,
                result_bytes_estimated: wave_result_bytes,
                enqueue_to_start,
                worker_wall: finished.duration_since(started),
                join_wait,
            });
        }
        wave_index += 1;
    }
    if let (Some(trace), Some(started), Some(finished)) =
        (trace, edit_first_start, edit_last_finish)
    {
        trace.worker_wall = finished.duration_since(started);
        trace.summarize_build();
    }
    Ok(artifacts)
}

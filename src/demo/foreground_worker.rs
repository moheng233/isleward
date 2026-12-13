use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use bootstarp_tasks::{Cancellation, TaskClass, TaskExecutor, TaskHandle};
use voxel_render::scene::{
    BudgetKind, BuildCancellation, CellBuildInput, CellBuildPlan, CellMesher, MeshArtifact,
    VoxelSceneError,
};

use super::{ForegroundLimits, check_foreground_budget, checked_foreground_result_bytes};

pub(super) fn plan_inputs(
    inputs: &[CellBuildInput],
    limits: ForegroundLimits,
    cancellation: Option<&BuildCancellation>,
) -> Result<Vec<CellBuildPlan>, VoxelSceneError> {
    let plans = inputs
        .iter()
        .map(|input| CellBuildPlan::for_input_controlled(input, cancellation))
        .collect::<Result<Vec<_>, VoxelSceneError>>()?;
    let mut result_bytes = 0usize;
    for plan in &plans {
        check_foreground_budget(
            BudgetKind::Scratch,
            plan.scratch_bytes,
            limits.scratch_bytes,
        )?;
        result_bytes = checked_foreground_result_bytes(result_bytes, plan.result_bytes)?;
    }
    check_foreground_budget(BudgetKind::ResultBytes, result_bytes, limits.result_bytes)?;
    Ok(plans)
}

pub(super) fn build_serial(
    inputs: &[CellBuildInput],
    plans: Vec<CellBuildPlan>,
    cancel: Cancellation,
) -> Result<Vec<Arc<MeshArtifact>>, VoxelSceneError> {
    let cancellation = BuildCancellation::default().with_runtime(cancel);
    inputs
        .iter()
        .zip(plans)
        .map(|(input, plan)| {
            cancellation.check()?;
            CellMesher::default()
                .build_bounded(input, &plan, &cancellation)
                .map(Arc::new)
        })
        .collect()
}

pub(super) fn build_artifacts(
    executor: &TaskExecutor,
    inputs: &[CellBuildInput],
    plans: Vec<CellBuildPlan>,
) -> Result<Vec<Arc<MeshArtifact>>, VoxelSceneError> {
    // One Render task builds the entire batch, using one cell's scratch at a time.
    let inputs = inputs.to_vec();
    executor
        .submit(TaskClass::Render, move |cancel| {
            build_serial(&inputs, plans, cancel)
        })
        .map_err(VoxelSceneError::TaskFailed)?
        .wait()
        .map_err(VoxelSceneError::TaskFailed)?
}

pub(super) struct EditBuild {
    pub artifacts: Result<Vec<Arc<MeshArtifact>>, VoxelSceneError>,
    pub queue_wall: Duration,
    pub localize_wall: Duration,
    pub plan_wall: Option<Duration>,
    pub build_wall: Option<Duration>,
}

pub(super) fn submit_edit(
    executor: &TaskExecutor,
    inputs: Vec<CellBuildInput>,
    limits: ForegroundLimits,
    #[cfg(test)] test_gate: Option<Box<dyn FnOnce() + Send>>,
) -> Result<TaskHandle<EditBuild>, VoxelSceneError> {
    let submitted = Instant::now();
    executor
        .submit(TaskClass::Render, move |cancel| {
            let queue_wall = submitted.elapsed();
            #[cfg(test)]
            if let Some(gate) = test_gate {
                gate();
            }
            let start = Instant::now();
            let inputs = inputs
                .into_iter()
                .map(|input| {
                    input
                        .into_local_cancellable(|| cancel.is_cancelled())
                        .ok_or(VoxelSceneError::Cancelled)
                })
                .collect::<Result<Vec<_>, VoxelSceneError>>();
            let localize_wall = start.elapsed();
            let (mut plan_wall, mut build_wall) = (None, None);
            let artifacts = inputs.and_then(|inputs| {
                let cancellation = BuildCancellation::default().with_runtime(cancel.clone());
                let start = Instant::now();
                let plans = plan_inputs(&inputs, limits, Some(&cancellation));
                plan_wall = Some(start.elapsed());
                let plans = plans?;
                let start = Instant::now();
                let result = build_serial(&inputs, plans, cancel);
                build_wall = Some(start.elapsed());
                result
            });
            EditBuild {
                artifacts,
                queue_wall,
                localize_wall,
                plan_wall,
                build_wall,
            }
        })
        .map_err(VoxelSceneError::TaskFailed)
}

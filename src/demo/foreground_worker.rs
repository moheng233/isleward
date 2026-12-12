use std::sync::Arc;

use bootstarp_tasks::{Cancellation, TaskClass, TaskExecutor};
use voxel_render::scene::{
    BuildCancellation, CellBuildInput, CellBuildPlan, CellMesher, MeshArtifact, VoxelSceneError,
};

pub(super) fn build_serial(
    inputs: &[CellBuildInput],
    plans: Vec<CellBuildPlan>,
    cancel: Cancellation,
) -> Result<Vec<Arc<MeshArtifact>>, VoxelSceneError> {
    let cancellation = BuildCancellation::default();
    inputs
        .iter()
        .zip(plans)
        .map(|(input, plan)| {
            if cancel.is_cancelled() {
                return Err(VoxelSceneError::Cancelled);
            }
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

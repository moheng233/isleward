//! Public-API, CPU-only regression tests for publication integrity.
//! Compatible visual lag keeps complete output at its original revision; it is
//! neither current-model geometry nor authoritative collision/gameplay state.
//! Frozen batch completion is also tested independently.

use std::sync::Arc;

use bootstarp_render::scene::{LogicalEntityId, RenderHandle, RigidPose, SceneError};
use glam::IVec3;
use voxel::{Shape, Symbol, VoxelModel};
use voxel_render::scene::{
    BoundarySamples, BuildConfig, CellBatchTarget, CellBuildInput, CellCommitGroup, CellCoord,
    CellInputBatch, CommitGroupId, LoadingMode, MeshArtifact, VoxelScene, VoxelSceneError,
    build_mesh_artifact,
};

const CENTER: CellCoord = CellCoord(IVec3::ZERO);

fn setup() -> (VoxelScene, RenderHandle) {
    let mut scene = VoxelScene::default();
    scene.loading_mode = LoadingMode::ClosedGroups;
    let entity = scene
        .register(LogicalEntityId(701), RigidPose::default())
        .unwrap();
    (scene, entity)
}

fn write(model: &mut VoxelModel, changes: &[(IVec3, Symbol)]) {
    let mut edit = model.begin_edit();
    for &(position, symbol) in changes {
        edit.set(position, symbol).unwrap();
    }
    edit.publish();
}

fn artifacts(batch: &CellInputBatch) -> Vec<Arc<MeshArtifact>> {
    batch
        .inputs()
        .map(|input| Arc::new(build_mesh_artifact(&input).unwrap()))
        .collect()
}

fn group(batch: &CellInputBatch, artifacts: Vec<Arc<MeshArtifact>>) -> CellCommitGroup {
    CellCommitGroup::new(
        CommitGroupId {
            entity: batch.entity(),
            sequence: 1,
        },
        CellBatchTarget::from(batch),
        artifacts,
    )
    .unwrap()
}

fn initial_single(
    scene: &mut VoxelScene,
    entity: RenderHandle,
    model: &mut VoxelModel,
) -> (CellInputBatch, Vec<Arc<MeshArtifact>>) {
    write(model, &[(IVec3::new(1, 1, 1), Symbol::new(1, 1))]);
    let batch = scene.cell_input_batch(entity, model).unwrap();
    assert_eq!(batch.cells(), &[CENTER]);
    let built = artifacts(&batch);
    assert!(!built[0].is_empty());
    (batch, built)
}

// DESIGN permits complete, boundary-compatible visual lag on the ordinary
// non-frozen path. Acceptance must not relabel its source or permit rollback.
fn assert_nonfrozen_lag_and_monotonic_publication(
    scene: &mut VoxelScene,
    batch: &CellInputBatch,
    built: Vec<Arc<MeshArtifact>>,
    model: &VoxelModel,
) {
    let original = Arc::clone(&built[0]);
    let identity = original.identity().clone();
    let source = batch.inputs().next().unwrap();
    assert_eq!(original.dependencies(), source.dependencies());
    assert_eq!(identity.revision, batch.revision());
    assert!(identity.revision < model.version());
    assert!(
        original.boundary().same_output(
            &BoundarySamples::capture_snapshot(CENTER, &model.snapshot()),
            batch.config().materials,
        ),
        "old visual output must remain boundary-compatible"
    );

    let ready = group(batch, built.clone());
    assert_eq!(ready.revision(), batch.revision());
    assert!(Arc::ptr_eq(&ready.artifacts()[0], &original));
    // Even with identical cells/config, a newer target cannot bless old output.
    let forged_target = CellBatchTarget {
        revision: model.version(),
        ..CellBatchTarget::from(batch)
    };
    assert!(matches!(
        CellCommitGroup::new(ready.id(), forged_target, built.clone()),
        Err(VoxelSceneError::InvalidArtifact)
    ));
    scene
        .validate_cell_result(source.dependencies(), &original, model)
        .unwrap();
    scene.accept_commit_group(&ready, model).unwrap();
    let lag_handle = scene.publish_commit_group(ready, model).unwrap();
    assert_eq!(
        scene.instances.get(batch.entity()).unwrap().geometry,
        Some(lag_handle)
    );
    let active = scene.active_cell(batch.entity(), CENTER).unwrap();
    assert!(
        Arc::ptr_eq(active, &original),
        "keep the complete output object"
    );
    assert_eq!(active.identity(), &identity);
    assert_eq!(active.dependencies(), source.dependencies());
    assert_ne!(active.identity().revision, model.version());
    scene
        .finish_cell_epoch(&CellBatchTarget::from(batch))
        .unwrap();

    // Editing has stopped: publish the complete latest batch, including any
    // distant cells in the HistoryMissing fixture, then forbid resurrection.
    let latest = scene.cell_input_batch(batch.entity(), model).unwrap();
    assert_eq!(latest.revision(), model.version());
    let fresh = artifacts(&latest);
    let fresh_center = Arc::clone(fresh.iter().find(|a| a.cell == CENTER).unwrap());
    let current_handle = scene
        .publish_commit_group(group(&latest, fresh), model)
        .unwrap();
    assert!(!Arc::ptr_eq(&fresh_center, &original));
    scene
        .finish_cell_epoch(&CellBatchTarget::from(&latest))
        .unwrap();
    assert_eq!(fresh_center.identity().revision, model.version());
    assert!(Arc::ptr_eq(
        scene.active_cell(batch.entity(), CENTER).unwrap(),
        &fresh_center
    ));
    assert!(matches!(
        scene.validate_cell_result(source.dependencies(), &original, model),
        Err(VoxelSceneError::Scene(SceneError::RevisionRegression))
    ));
    assert!(matches!(
        scene.accept_commit_group(&group(batch, built.clone()), model),
        Err(VoxelSceneError::Scene(SceneError::RevisionRegression))
    ));
    assert!(matches!(
        scene.publish_commit_group(group(batch, built), model),
        Err(VoxelSceneError::Scene(SceneError::RevisionRegression))
    ));
    assert_eq!(
        scene.instances.get(batch.entity()).unwrap().geometry,
        Some(current_handle)
    );
    assert!(Arc::ptr_eq(
        scene.active_cell(batch.entity(), CENTER).unwrap(),
        &fresh_center
    ));
    assert_eq!(original.identity(), &identity);
    assert_eq!(original.dependencies(), source.dependencies());
}

#[test]
fn nonfrozen_center_move_preserves_compatible_lag_and_monotonicity() {
    let (mut scene, entity) = setup();
    let mut model = VoxelModel::empty();
    let (batch, built) = initial_single(&mut scene, entity, &mut model);
    write(
        &mut model,
        &[
            (IVec3::new(1, 1, 1), Symbol::AIR),
            (IVec3::new(2, 1, 1), Symbol::new(1, 1)),
        ],
    );
    // Observe r2 without publishing: compatibility must allow lag before any
    // newer active/watermark exists; rollback is checked after fresh publication.
    scene.cell_input_batch(entity, &model).unwrap();
    assert!(scene.instances.get(entity).unwrap().geometry.is_none());
    let current = BoundarySamples::capture_snapshot(CENTER, &model.snapshot());
    assert!(
        built[0].boundary() == &current,
        "fixture changes only center interior"
    );
    let fresh = build_mesh_artifact(
        &CellBuildInput::capture_local(entity, &model, CENTER, batch.config()).unwrap(),
    )
    .unwrap();
    assert_ne!(
        built[0].bounds(),
        fresh.bounds(),
        "fixture must actually move geometry"
    );
    assert_nonfrozen_lag_and_monotonic_publication(&mut scene, &batch, built, &model);
}

#[test]
fn nonfrozen_center_material_change_preserves_compatible_lag_and_monotonicity() {
    let (mut scene, entity) = setup();
    let mut model = VoxelModel::empty();
    let (batch, built) = initial_single(&mut scene, entity, &mut model);
    write(&mut model, &[(IVec3::new(1, 1, 1), Symbol::new(1, 2))]);
    scene.cell_input_batch(entity, &model).unwrap();
    let fresh = build_mesh_artifact(
        &CellBuildInput::capture_local(entity, &model, CENTER, batch.config()).unwrap(),
    )
    .unwrap();
    assert_ne!(
        built[0].material_groups()[0].key,
        fresh.material_groups()[0].key
    );
    assert!(built[0].boundary() == fresh.boundary());
    assert_nonfrozen_lag_and_monotonic_publication(&mut scene, &batch, built, &model);
}

#[test]
fn nonfrozen_center_shape_change_preserves_compatible_lag_and_monotonicity() {
    let (mut scene, entity) = setup();
    let mut model = VoxelModel::empty();
    let (batch, built) = initial_single(&mut scene, entity, &mut model);
    write(
        &mut model,
        &[(IVec3::new(1, 1, 1), Symbol::new(Shape::RampUpXPos as u8, 1))],
    );
    scene.cell_input_batch(entity, &model).unwrap();
    let fresh = build_mesh_artifact(
        &CellBuildInput::capture_local(entity, &model, CENTER, batch.config()).unwrap(),
    )
    .unwrap();
    assert!(
        !fresh.template.indices.is_empty(),
        "shape change must produce actual template geometry"
    );
    assert!(built[0].template.indices.is_empty());
    assert!(built[0].boundary() == fresh.boundary());
    assert_nonfrozen_lag_and_monotonic_publication(&mut scene, &batch, built, &model);
}

#[test]
fn missing_history_preserves_compatible_lag_and_monotonicity() {
    let (mut scene, entity) = setup();
    let mut model = VoxelModel::with_history_capacity(1);
    let (batch, built) = initial_single(&mut scene, entity, &mut model);
    write(
        &mut model,
        &[
            (IVec3::new(1, 1, 1), Symbol::AIR),
            (IVec3::new(2, 1, 1), Symbol::new(1, 1)),
        ],
    );
    write(&mut model, &[(IVec3::new(97, 1, 1), Symbol::new(1, 1))]);
    write(&mut model, &[(IVec3::new(98, 1, 1), Symbol::new(1, 1))]);
    assert_eq!(
        model.any_dirty_between(batch.revision(), &model.snapshot(), |_| false),
        None,
        "fixture must actually evict the center edit history"
    );
    scene.cell_input_batch(entity, &model).unwrap();
    assert_nonfrozen_lag_and_monotonic_publication(&mut scene, &batch, built, &model);
}

#[test]
fn nonfrozen_nonempty_lag_is_rejected_when_current_center_is_all_air() {
    let (mut scene, entity) = setup();
    let mut model = VoxelModel::empty();
    let (batch, built) = initial_single(&mut scene, entity, &mut model);
    write(&mut model, &[(IVec3::new(1, 1, 1), Symbol::AIR)]);
    scene.cell_input_batch(entity, &model).unwrap();
    let current = CellBuildInput::capture_local(entity, &model, CENTER, batch.config()).unwrap();
    assert!(build_mesh_artifact(&current).unwrap().is_empty());
    assert!(built[0].boundary() == &BoundarySamples::capture(&current));
    assert!(matches!(
        scene.validate_cell_result(built[0].dependencies(), &built[0], &model),
        Err(VoxelSceneError::IncompatibleContent)
    ));
    assert!(matches!(
        scene.accept_commit_group(&group(&batch, built.clone()), &model),
        Err(VoxelSceneError::IncompatibleContent)
    ));
    assert!(matches!(
        scene.publish_commit_group(group(&batch, built), &model),
        Err(VoxelSceneError::IncompatibleContent)
    ));
    assert!(scene.instances.get(entity).unwrap().geometry.is_none());
    assert!(scene.active_cell(entity, CENTER).is_none());
}

#[test]
fn halo_only_change_with_compatible_output_remains_acceptable() {
    let (mut scene, entity) = setup();
    let mut model = VoxelModel::empty();
    let (batch, built) = initial_single(&mut scene, entity, &mut model);
    // Touch the sampled halo plane, not just an unsampled neighbor interior.
    write(&mut model, &[(IVec3::new(32, 1, 1), Symbol::new(1, 1))]);
    scene.cell_input_batch(entity, &model).unwrap();
    let current = BoundarySamples::capture_snapshot(CENTER, &model.snapshot());
    assert!(built[0].boundary() != &current);
    assert!(
        built[0]
            .boundary()
            .same_output(&current, batch.config().materials)
    );
    scene
        .validate_cell_result(built[0].dependencies(), &built[0], &model)
        .unwrap();
    scene
        .accept_commit_group(&group(&batch, built), &model)
        .unwrap();
}

#[test]
fn explicitly_frozen_old_batch_can_finish_after_center_changes() {
    let (mut scene, entity) = setup();
    let mut model = VoxelModel::empty();
    let (batch, _) = initial_single(&mut scene, entity, &mut model);
    let frozen: Vec<_> = batch.inputs().map(CellBuildInput::into_local).collect();
    let built: Vec<_> = frozen
        .iter()
        .map(|input| Arc::new(build_mesh_artifact(input).unwrap()))
        .collect();
    let ready = CellCommitGroup::from_frozen(
        CommitGroupId {
            entity,
            sequence: 2,
        },
        CellBatchTarget::from(&batch),
        built.clone(),
        frozen.iter(),
    )
    .unwrap();
    write(
        &mut model,
        &[
            (IVec3::new(1, 1, 1), Symbol::AIR),
            (IVec3::new(2, 1, 1), Symbol::new(1, 1)),
        ],
    );
    scene.cell_input_batch(entity, &model).unwrap();
    scene
        .validate_frozen_result(&frozen[0], &built[0], &model)
        .unwrap();
    scene.accept_commit_group(&ready, &model).unwrap();
    scene.publish_commit_group(ready, &model).unwrap();
    assert!(Arc::ptr_eq(
        scene.active_cell(entity, CENTER).unwrap(),
        &built[0]
    ));
    assert_eq!(built[0].identity().revision, batch.revision());
    assert!(batch.revision() < model.version());
}

fn config(revision: u64) -> BuildConfig {
    BuildConfig {
        revision,
        ..Default::default()
    }
}

#[test]
fn staging_preserves_occluded_nonair_cell_and_budget_failures_are_atomic() {
    let (mut scene, entity) = setup();
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    for x in -1..=1 {
        for y in -1..=1 {
            for z in -1..=1 {
                edit.set_block_uniform(IVec3::new(x, y, z), Symbol::new(1, 1))
                    .unwrap();
            }
        }
    }
    edit.publish();
    let initial = scene.cell_input_batch(entity, &model).unwrap();
    let built = artifacts(&initial);
    let expected_empty = Arc::clone(
        built
            .iter()
            .find(|artifact| artifact.cell == CENTER)
            .unwrap(),
    );
    assert!(expected_empty.is_empty());
    for face in 0..6 {
        assert!(!expected_empty.boundary().halo_is_air(face));
        assert!(!expected_empty.boundary().output_matches_neighbor(
            None,
            face,
            initial.config().materials
        ));
    }
    let old = scene
        .publish_commit_group(group(&initial, built), &model)
        .unwrap();
    scene
        .finish_cell_epoch(&CellBatchTarget::from(&initial))
        .unwrap();
    let old_bounds = scene.geometry(old).unwrap().bounds;
    let old_version = scene.geometry(old).unwrap().revision;
    let old_empty = Arc::clone(scene.active_cell(entity, CENTER).unwrap());
    assert!(Arc::ptr_eq(&old_empty, &expected_empty));

    scene.set_build_config(config(1)).unwrap();
    let epoch = scene.begin_staging_epoch(entity, &model).unwrap();
    let page = scene.staging_input_page(epoch, &model, 27).unwrap();
    assert_eq!(page.cells().len(), 27);
    let staged = artifacts(&page);
    let new_empty = Arc::clone(
        staged
            .iter()
            .find(|artifact| artifact.cell == CENTER)
            .unwrap(),
    );
    let assert_old = |scene: &VoxelScene| {
        assert_eq!(scene.instances.get(entity).unwrap().geometry, Some(old));
        assert_eq!(scene.geometry(old).unwrap().bounds, old_bounds);
        assert_eq!(scene.geometry(old).unwrap().revision, old_version);
        assert_eq!(scene.geometry(old).unwrap().config, config(0));
        assert!(Arc::ptr_eq(
            scene.active_cell(entity, CENTER).unwrap(),
            &old_empty
        ));
    };
    let status = scene.staging_status(epoch).unwrap();
    let bytes = scene.cpu_owned_bytes();
    scene.cpu_budget_bytes = bytes;
    assert!(matches!(
        scene.begin_staging_epoch(entity, &model),
        Err(VoxelSceneError::BudgetBlocked(_))
    ));
    assert_eq!(
        scene.staging_status(epoch).unwrap(),
        status,
        "failed rebegin must preserve token"
    );
    assert_eq!(scene.cpu_owned_bytes(), bytes);
    assert_old(&scene);
    assert!(matches!(
        scene.stage_commit_group(epoch, group(&page, staged.clone()), &model),
        Err(VoxelSceneError::BudgetBlocked(_))
    ));
    assert_eq!(scene.staging_status(epoch).unwrap(), status);
    assert_eq!(scene.cpu_owned_bytes(), bytes);
    assert_old(&scene);

    scene.cpu_budget_bytes = usize::MAX;
    scene
        .stage_commit_group(epoch, group(&page, staged), &model)
        .unwrap();
    let status = scene.staging_status(epoch).unwrap();
    assert_eq!(status.staged_cells, 27);
    let bytes = scene.cpu_owned_bytes();
    scene.cpu_budget_bytes = bytes;
    assert!(matches!(
        scene.finish_staging_epoch(epoch, &model),
        Err(VoxelSceneError::BudgetBlocked(_))
    ));
    assert_eq!(scene.staging_status(epoch).unwrap(), status);
    assert_eq!(scene.cpu_owned_bytes(), bytes);
    assert_old(&scene);

    scene.cpu_budget_bytes = usize::MAX;
    let current = scene.finish_staging_epoch(epoch, &model).unwrap();
    assert_ne!(current, old);
    assert!(scene.geometry(old).is_none());
    assert_eq!(scene.geometry(current).unwrap().cells.len(), 26);
    assert_eq!(scene.geometry(current).unwrap().revision, model.version());
    assert_eq!(scene.geometry(current).unwrap().config, config(1));
    let active = scene
        .active_cell(entity, CENTER)
        .expect("empty mesh is not absent/Air");
    assert!(Arc::ptr_eq(active, &new_empty));
    assert!(
        active.boundary() == expected_empty.boundary(),
        "all exact center and halo planes must survive"
    );
    assert!(matches!(
        scene.staging_status(epoch),
        Err(VoxelSceneError::StaleStagingEpoch)
    ));

    let neighbor = CellCoord(IVec3::X);
    let neighbor_boundary = scene
        .active_cell(entity, neighbor)
        .unwrap()
        .boundary()
        .clone();
    write(&mut model, &[(IVec3::new(33, 1, 1), Symbol::AIR)]);
    let observed = scene.cell_input_batch(entity, &model).unwrap();
    // Uniform -> Chunk may conservatively dirty the whole block in the journal.
    // Isolate publication compatibility, not discovery's permitted over-invalidation:
    // this one-cell target MUST be legal without rebuilding the occluded center.
    let input = CellBuildInput::capture_local(entity, &model, neighbor, config(1)).unwrap();
    let changed = Arc::new(build_mesh_artifact(&input).unwrap());
    assert!(!changed.is_empty());
    assert!(
        changed.boundary() == &neighbor_boundary,
        "neighbor edit is strictly internal"
    );
    assert!(changed.boundary().output_matches_neighbor(
        Some(new_empty.boundary()),
        1, // neighbor's -X face contacts the occluded, non-Air center
        config(1).materials,
    ));
    assert!(
        !changed
            .boundary()
            .output_matches_neighbor(None, 1, config(1).materials),
        "treating the mesh-empty center as absent/Air must fail compatibility"
    );
    let ready = CellCommitGroup::new(
        CommitGroupId {
            entity,
            sequence: 3,
        },
        CellBatchTarget {
            cells: vec![neighbor],
            ..CellBatchTarget::from(&observed)
        },
        vec![changed],
    )
    .unwrap();
    scene.accept_commit_group(&ready, &model).unwrap();
    scene.publish_commit_group(ready, &model).unwrap();
    assert!(Arc::ptr_eq(
        scene.active_cell(entity, CENTER).unwrap(),
        &new_empty
    ));
}

#[test]
fn staging_a_to_b_to_a_does_not_resurrect_old_epoch() {
    let (mut scene, entity) = setup();
    let mut model = VoxelModel::empty();
    let (initial, built) = initial_single(&mut scene, entity, &mut model);
    let old = scene
        .publish_commit_group(group(&initial, built), &model)
        .unwrap();
    scene
        .finish_cell_epoch(&CellBatchTarget::from(&initial))
        .unwrap();
    let first_a = scene.begin_staging_epoch(entity, &model).unwrap();
    let old_page = scene.staging_input_page(first_a, &model, 1).unwrap();
    let old_group = group(&old_page, artifacts(&old_page));
    scene.set_build_config(config(1)).unwrap();
    let b = scene.begin_staging_epoch(entity, &model).unwrap();
    scene.set_build_config(config(0)).unwrap();
    let new_a = scene.begin_staging_epoch(entity, &model).unwrap();
    assert_ne!(first_a, new_a);
    assert!(matches!(
        scene.stage_commit_group(first_a, old_group, &model),
        Err(VoxelSceneError::StaleStagingEpoch)
    ));
    for stale in [first_a, b] {
        assert!(matches!(
            scene.finish_staging_epoch(stale, &model),
            Err(VoxelSceneError::StaleStagingEpoch)
        ));
    }
    assert_eq!(scene.instances.get(entity).unwrap().geometry, Some(old));
    assert_eq!(scene.staging_status(new_a).unwrap().staged_cells, 0);
    let page = scene.staging_input_page(new_a, &model, 1).unwrap();
    scene
        .stage_commit_group(new_a, group(&page, artifacts(&page)), &model)
        .unwrap();
    scene.finish_staging_epoch(new_a, &model).unwrap();
}

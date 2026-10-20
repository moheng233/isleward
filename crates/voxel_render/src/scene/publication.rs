//! CPU publication protocol. A commit retains its identity across a future GPU
//! upload; upload completion must call publish_commit_group, which revalidates.

use std::sync::Arc;

use bootstarp_render::scene::{GeometryHandle, RenderHandle, SceneError};
use glam::IVec3;
use voxel::{ModelVersion, VoxelModel};

use super::{
    BoundarySamples, CELL_EDGE, CellArtifactBatch, CellBatchTarget, CellCoord, CellDependencies,
    EntityGeometry, MeshArtifact, VoxelScene, VoxelSceneError,
};

pub const FACE_OFFSETS: [IVec3; 6] = [
    IVec3::X,
    IVec3::NEG_X,
    IVec3::Y,
    IVec3::NEG_Y,
    IVec3::Z,
    IVec3::NEG_Z,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CommitGroupId {
    pub entity: RenderHandle,
    pub sequence: u64,
}

pub struct CellCommitGroup {
    id: CommitGroupId,
    batch: CellArtifactBatch,
    created_tick: u64,
    created: std::time::Instant,
    frozen: bool,
}

impl CellCommitGroup {
    pub fn new(
        id: CommitGroupId,
        target: CellBatchTarget,
        artifacts: Vec<Arc<MeshArtifact>>,
    ) -> Result<Self, VoxelSceneError> {
        if id.entity != target.entity {
            return Err(VoxelSceneError::InvalidArtifact);
        }
        Ok(Self {
            id,
            batch: CellArtifactBatch::from_target(target, artifacts)?,
            created_tick: 0,
            created: std::time::Instant::now(),
            frozen: false,
        })
    }

    pub fn from_frozen(
        id: CommitGroupId,
        target: CellBatchTarget,
        artifacts: Vec<Arc<MeshArtifact>>,
        inputs: impl Iterator<Item = impl std::borrow::Borrow<super::CellBuildInput>>,
    ) -> Result<Self, VoxelSceneError> {
        let mut group = Self::new(id, target, artifacts)?;
        let mut count = 0;
        for (index, input) in inputs.enumerate() {
            let input = input.borrow();
            let artifact = group
                .artifacts()
                .get(index)
                .ok_or(VoxelSceneError::InvalidArtifact)?;
            if !input.is_local()
                || input.dependencies() != artifact.dependencies()
                || &BoundarySamples::capture(input) != artifact.boundary()
            {
                return Err(VoxelSceneError::InvalidArtifact);
            }
            count += 1;
        }
        if count != group.artifacts().len() {
            return Err(VoxelSceneError::InvalidArtifact);
        }
        group.frozen = true;
        Ok(group)
    }

    pub fn with_origin(mut self, created_tick: u64, created: std::time::Instant) -> Self {
        self.created_tick = created_tick;
        self.created = created;
        self
    }

    pub fn created_tick(&self) -> u64 {
        self.created_tick
    }
    pub fn elapsed(&self) -> std::time::Duration {
        self.created.elapsed()
    }

    pub fn id(&self) -> CommitGroupId {
        self.id
    }
    pub fn artifacts(&self) -> &[Arc<MeshArtifact>] {
        self.batch.artifacts()
    }
    pub fn cells(&self) -> &[CellCoord] {
        self.batch.cells()
    }
    pub fn revision(&self) -> u64 {
        self.batch.revision()
    }
}

impl VoxelScene {
    pub fn active_cell(&self, entity: RenderHandle, cell: CellCoord) -> Option<&Arc<MeshArtifact>> {
        self.committed_cells.get(&(entity, cell)).or_else(|| self.loaded_empty_cells.get(&(entity, cell))).or_else(|| {
            self.instances
                .get(entity)
                .ok()?
                .geometry
                .and_then(|handle| self.geometry(handle))?
                .cells
                .iter()
                .find(|artifact| artifact.identity().cell == cell)
        })
    }

    fn validate_cell_stamp(
        &self,
        expected: &CellDependencies,
        artifact: &MeshArtifact,
        model: &VoxelModel,
    ) -> Result<(), VoxelSceneError> {
        let instance = self.instances.get(expected.entity)?;
        if expected.config != self.build_config {
            return Err(VoxelSceneError::ConfigurationMismatch);
        }
        if self
            .page_watermarks
            .get(&(expected.entity, expected.center.cell))
            .is_some_and(|stamp| {
                stamp.config == expected.config && stamp.revision > expected.center.revision
            })
        {
            return Err(SceneError::RevisionRegression.into());
        }
        if artifact.dependencies() != expected {
            return Err(VoxelSceneError::InvalidArtifact);
        }
        if expected.center.revision > model.version() || instance.revision != model.version() {
            return Err(SceneError::RevisionRegression.into());
        }
        if instance
            .geometry
            .and_then(|handle| self.geometry(handle))
            .is_some_and(|geometry| {
                geometry.config == expected.config && expected.center.revision < geometry.revision
            })
        {
            return Err(SceneError::RevisionRegression.into());
        }
        if self
            .active_cell(expected.entity, expected.center.cell)
            .is_some_and(|active| {
                active.identity().config == expected.config
                    && active.identity().revision > expected.center.revision
            })
        {
            return Err(SceneError::RevisionRegression.into());
        }
        Ok(())
    }

    pub fn validate_frozen_result(
        &self,
        input: &super::CellBuildInput,
        artifact: &MeshArtifact,
        model: &VoxelModel,
    ) -> Result<(), VoxelSceneError> {
        self.validate_cell_stamp(input.dependencies(), artifact, model)?;
        if !input.is_local() || &BoundarySamples::capture(input) != artifact.boundary() {
            return Err(VoxelSceneError::InvalidArtifact);
        }
        Ok(())
    }

    pub fn validate_cell_result(
        &self,
        expected: &CellDependencies,
        artifact: &MeshArtifact,
        model: &VoxelModel,
    ) -> Result<(), VoxelSceneError> {
        self.validate_cell_stamp(expected, artifact, model)?;
        let snapshot = model.snapshot();
        if model.any_dirty_between(expected.center.revision, &snapshot, |cell| {
            cell == expected.center.cell.0 || expected.halo.iter().any(|halo| halo.cell.0 == cell)
        }) == Some(false)
        {
            return Ok(());
        }
        let current = BoundarySamples::capture_snapshot(expected.center.cell, &snapshot);
        if !artifact
            .boundary()
            .same_output(&current, expected.config.materials)
        {
            return Err(VoxelSceneError::IncompatibleBoundary);
        }
        if !artifact.is_empty() && !center_has_content(&snapshot, expected.center.cell) {
            return Err(VoxelSceneError::IncompatibleContent);
        }
        Ok(())
    }

    pub fn accept_commit_group(
        &self,
        group: &CellCommitGroup,
        model: &VoxelModel,
    ) -> Result<(), VoxelSceneError> {
        for artifact in group.artifacts() {
            if group.frozen {
                self.validate_cell_stamp(artifact.dependencies(), artifact, model)?;
            } else {
                self.validate_cell_result(artifact.dependencies(), artifact, model)?;
            }
            for (face, offset) in FACE_OFFSETS.iter().enumerate() {
                let neighbor_cell = CellCoord(artifact.cell.0 + *offset);
                let neighbor = group
                    .artifacts()
                    .iter()
                    .find(|candidate| candidate.cell == neighbor_cell)
                    .or_else(|| self.active_cell(group.id.entity, neighbor_cell));
                if self.progressive_loading && neighbor.is_none() {
                    continue;
                }
                if neighbor.is_some_and(|neighbor| {
                    neighbor.identity().config != artifact.identity().config
                }) || !artifact.boundary().output_matches_neighbor(
                    neighbor.map(|neighbor| neighbor.boundary()),
                    face,
                    artifact.identity().config.materials,
                ) {
                    return Err(VoxelSceneError::IncompatibleBoundary);
                }
            }
        }
        Ok(())
    }

    pub fn publish_commit_group(
        &mut self,
        group: CellCommitGroup,
        model: &VoxelModel,
    ) -> Result<GeometryHandle, VoxelSceneError> {
        self.accept_commit_group(&group, model)?;
        let entity = group.id.entity;
        let previous = self
            .instances
            .get(entity)?
            .geometry
            .and_then(|handle| self.geometry(handle));
        let retained = previous.map_or(0, |geometry| {
            geometry
                .cells
                .iter()
                .filter(|artifact| !group.cells().contains(&artifact.cell))
                .count()
        });
        let required_cells = retained
            + group
                .artifacts()
                .iter()
                .filter(|artifact| !artifact.is_empty())
                .count();
        let required_tombstones = self
            .committed_cells
            .keys()
            .filter(|&&(owner, cell)| owner != entity || !group.cells().contains(&cell))
            .count()
            + group
                .artifacts()
                .iter()
                .filter(|artifact| artifact.is_empty())
                .count();
        let cell_limit = self.metadata_limits.cells_per_entity;
        if required_cells > cell_limit || required_tombstones > 512 {
            return Err(VoxelSceneError::BudgetBlocked(super::BudgetBlocked {
                kind: super::BudgetKind::Metadata,
                required: if required_cells > cell_limit {
                    required_cells
                } else {
                    required_tombstones
                },
                limit: if required_cells > cell_limit { cell_limit } else { 512 },
            }));
        }
        let revision = previous.map_or(0, |geometry| geometry.revision);
        let mut cells = Vec::with_capacity(required_cells);
        if let Some(previous) = previous {
            cells.extend(
                previous
                    .cells
                    .iter()
                    .filter(|artifact| !group.cells().contains(&artifact.cell))
                    .cloned(),
            );
        }
        cells.extend(
            group
                .artifacts()
                .iter()
                .filter(|artifact| !artifact.is_empty())
                .cloned(),
        );
        cells.sort_by_key(|artifact| artifact.cell.0.to_array());
        let mut bounds = None;
        for artifact in &cells {
            let local = artifact.bounds().ok_or(VoxelSceneError::InvalidArtifact)?;
            let origin = artifact.cell.origin_meters();
            let cell_bounds =
                bootstarp_render::scene::Bounds::new(local.min + origin, local.max + origin)?;
            bounds = Some(
                bounds.map_or(cell_bounds, |existing: bootstarp_render::scene::Bounds| {
                    existing.union(cell_bounds)
                }),
            );
        }
        let config = previous.map_or(group.batch.config(), |geometry| geometry.config);
        let handle = self.install_geometry(EntityGeometry {
            entity,
            revision,
            config,
            cells,
            bounds,
        })?;
        for artifact in group.batch.artifacts {
            self.loaded_empty_cells.remove(&(entity, artifact.cell));
            if artifact.is_empty() {
                self.committed_cells
                    .insert((entity, artifact.cell), artifact);
            } else {
                self.committed_cells.remove(&(entity, artifact.cell));
            }
        }
        Ok(handle)
    }

    pub fn finish_input_page(
        &mut self,
        target: &CellBatchTarget,
        cursor: &super::CellInvalidationCursor,
    ) -> Result<(), VoxelSceneError> {
        if cursor.revision() != target.revision {
            return Err(VoxelSceneError::InvalidArtifact);
        }
        if target.cells.iter().any(|&cell| {
            self.active_cell(target.entity, cell)
                .is_none_or(|artifact| {
                    artifact.identity().revision < target.revision
                        || artifact.identity().config != target.config
                })
        }) {
            return Err(VoxelSceneError::InvalidArtifact);
        }
        let additional = target
            .cells
            .iter()
            .filter(|&&cell| !self.page_watermarks.contains_key(&(target.entity, cell)))
            .count();
        if self.page_watermarks.len() + additional > self.metadata_limits.page_watermarks {
            return Err(VoxelSceneError::BudgetBlocked(super::BudgetBlocked {
                kind: super::BudgetKind::Metadata,
                required: self.page_watermarks.len() + additional,
                limit: self.metadata_limits.page_watermarks,
            }));
        }
        for &cell in &target.cells {
            self.page_watermarks.insert(
                (target.entity, cell),
                super::ContentBaseline {
                    entity: target.entity,
                    revision: target.revision,
                    config: target.config,
                },
            );
            if let Some(artifact) = self.committed_cells.remove(&(target.entity, cell))
                && self.progressive_loading
            {
                self.loaded_empty_cells.insert((target.entity, cell), artifact);
            }
        }
        if cursor.is_done() {
            let mut completed = target.clone();
            completed.cells.clear();
            completed.revision = cursor.epoch_revision();
            self.finish_cell_epoch(&completed)?;
            self.page_watermarks.retain(|(owner, _), stamp| {
                *owner != target.entity || stamp.revision > cursor.epoch_revision()
            });
        }
        Ok(())
    }

    pub fn finish_cell_epoch(&mut self, target: &CellBatchTarget) -> Result<(), VoxelSceneError> {
        let entity = target.entity;
        let revision = target.revision;
        let instance = self.instances.get(entity)?;
        if revision > instance.revision || target.config != self.build_config {
            return Err(SceneError::RevisionRegression.into());
        }
        if target.cells.iter().any(|&cell| {
            self.active_cell(entity, cell).is_none_or(|artifact| {
                artifact.identity().revision < revision
                    || artifact.identity().config != target.config
            })
        }) {
            return Err(VoxelSceneError::InvalidArtifact);
        }
        if instance.geometry.is_none() && target.cells.is_empty() {
            self.install_geometry(EntityGeometry {
                entity,
                revision,
                config: target.config,
                cells: Vec::new(),
                bounds: None,
            })?;
            return Ok(());
        }
        let geometry = instance.geometry.ok_or(VoxelSceneError::InvalidArtifact)?;
        let geometry = self
            .geometries
            .get_mut(&geometry)
            .ok_or(VoxelSceneError::InvalidArtifact)?;
        if revision < geometry.revision {
            return Err(SceneError::RevisionRegression.into());
        }
        geometry.revision = revision;
        geometry.config = target.config;
        self.committed_cells.retain(|(owner, _), artifact| {
            *owner != entity || artifact.identity().revision > revision
        });
        Ok(())
    }
}

fn center_has_content(snapshot: &ModelVersion, cell: CellCoord) -> bool {
    let origin = cell.0 * CELL_EDGE;
    for depth in 0..CELL_EDGE {
        for row in 0..CELL_EDGE {
            for column in 0..CELL_EDGE {
                if snapshot.symbol_at(origin + IVec3::new(column, row, depth)) != voxel::Symbol::AIR
                {
                    return true;
                }
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::super::{CellInputBatch, build_mesh_artifact};
    use super::*;
    use bootstarp_render::scene::{LogicalEntityId, RigidPose};

    fn pose() -> RigidPose {
        RigidPose::new(glam::DVec3::ZERO, glam::DQuat::IDENTITY).unwrap()
    }

    fn write(model: &mut VoxelModel, position: IVec3, symbol: voxel::Symbol) {
        let mut edit = model.begin_edit();
        edit.set(position, symbol).unwrap();
        edit.publish();
    }

    fn group(input: &CellInputBatch, sequence: u64) -> CellCommitGroup {
        CellCommitGroup::new(
            CommitGroupId {
                entity: input.entity(),
                sequence,
            },
            CellBatchTarget::from(input),
            input
                .inputs()
                .map(|input| Arc::new(build_mesh_artifact(&input).unwrap()))
                .collect(),
        )
        .unwrap()
    }

    #[test]
    fn frozen_upload_keeps_authority_and_origin_but_rechecks_config_generation_and_watermark() {
        let mut scene = VoxelScene::default();
        let entity = scene.register(LogicalEntityId(8), pose()).unwrap();
        let mut model = VoxelModel::empty();
        write(&mut model, IVec3::new(31, 5, 5), voxel::Symbol::new(1, 1));
        write(&mut model, IVec3::new(32, 5, 5), voxel::Symbol::new(1, 1));
        let input = scene.cell_input_batch(entity, &model).unwrap();
        let frozen: Vec<_> = input
            .inputs()
            .map(super::super::CellBuildInput::into_local)
            .collect();
        let artifacts: Vec<_> = frozen
            .iter()
            .map(|input| Arc::new(build_mesh_artifact(input).unwrap()))
            .collect();
        let id = CommitGroupId {
            entity,
            sequence: 19,
        };
        let origin = std::time::Instant::now();
        let make = || {
            CellCommitGroup::from_frozen(
                id,
                CellBatchTarget::from(&input),
                artifacts.clone(),
                frozen.iter(),
            )
            .unwrap()
            .with_origin(77, origin)
        };
        let ready = make();
        assert_eq!(ready.id(), id);
        assert_eq!(ready.created_tick(), 77);
        assert!(
            ready.elapsed()
                >= origin
                    .elapsed()
                    .saturating_sub(std::time::Duration::from_millis(1))
        );
        scene.accept_commit_group(&ready, &model).unwrap();
        write(&mut model, IVec3::new(31, 5, 5), voxel::Symbol::AIR);
        scene.cell_input_batch(entity, &model).unwrap();
        scene.accept_commit_group(&ready, &model).unwrap();
        assert!(ready.revision() < model.version());
        scene
            .set_build_config(super::super::BuildConfig {
                revision: 1,
                ..Default::default()
            })
            .unwrap();
        assert!(matches!(
            scene.publish_commit_group(ready, &model),
            Err(VoxelSceneError::ConfigurationMismatch)
        ));
        scene.set_build_config(Default::default()).unwrap();
        scene.publish_commit_group(make(), &model).unwrap();
        scene
            .finish_cell_epoch(&CellBatchTarget::from(&input))
            .unwrap();
        let current = scene.cell_input_batch(entity, &model).unwrap();
        scene
            .publish_commit_group(group(&current, 20), &model)
            .unwrap();
        scene
            .finish_cell_epoch(&CellBatchTarget::from(&current))
            .unwrap();
        assert!(matches!(
            scene.publish_commit_group(make(), &model),
            Err(VoxelSceneError::Scene(SceneError::RevisionRegression))
        ));
        scene.remove(entity).unwrap();
        let replacement = scene.register(LogicalEntityId(8), pose()).unwrap();
        assert_eq!(replacement.slot, entity.slot);
        assert_ne!(replacement.generation, entity.generation);
        assert!(scene.publish_commit_group(make(), &model).is_err());
    }

    #[test]
    fn compatible_lag_keeps_original_dependencies_and_revalidates_after_upload() {
        let mut scene = VoxelScene::default();
        let entity = scene.register(LogicalEntityId(1), pose()).unwrap();
        let mut model = VoxelModel::empty();
        write(&mut model, IVec3::splat(5), voxel::Symbol::new(1, 1));
        let input = scene.cell_input_batch(entity, &model).unwrap();
        let ready = group(&input, 1);
        write(&mut model, IVec3::splat(6), voxel::Symbol::new(1, 1));
        scene.cell_input_batch(entity, &model).unwrap();
        scene.accept_commit_group(&ready, &model).unwrap();
        assert_eq!(ready.revision(), input.revision());
        assert_eq!(
            ready.artifacts()[0].dependencies(),
            input.inputs().next().unwrap().dependencies()
        );
        scene.publish_commit_group(ready, &model).unwrap();
        scene
            .finish_cell_epoch(&CellBatchTarget::from(&input))
            .unwrap();
        assert_eq!(
            scene
                .active_cell(entity, CellCoord(IVec3::ZERO))
                .unwrap()
                .identity()
                .revision,
            input.revision()
        );
        let input = scene.cell_input_batch(entity, &model).unwrap();
        let ready = group(&input, 2);
        scene.accept_commit_group(&ready, &model).unwrap();
        let old_handle = scene.instances.get(entity).unwrap().geometry;
        write(&mut model, IVec3::new(31, 5, 5), voxel::Symbol::new(1, 1));
        scene.cell_input_batch(entity, &model).unwrap();
        assert!(matches!(
            scene.publish_commit_group(ready, &model),
            Err(VoxelSceneError::IncompatibleBoundary)
        ));
        assert_eq!(scene.instances.get(entity).unwrap().geometry, old_handle);
    }

    #[test]
    fn changed_shared_boundary_requires_both_members_and_rejects_deleted_lifecycle() {
        let mut scene = VoxelScene::default();
        let entity = scene.register(LogicalEntityId(2), pose()).unwrap();
        let mut model = VoxelModel::empty();
        write(&mut model, IVec3::new(31, 5, 5), voxel::Symbol::new(1, 1));
        write(&mut model, IVec3::new(32, 5, 5), voxel::Symbol::new(1, 1));
        let input = scene.cell_input_batch(entity, &model).unwrap();
        let full = group(&input, 1);
        let mut target = CellBatchTarget::from(&input);
        target.cells.truncate(1);
        let partial =
            CellCommitGroup::new(full.id(), target, vec![Arc::clone(&full.artifacts()[0])])
                .unwrap();
        assert!(matches!(
            scene.accept_commit_group(&partial, &model),
            Err(VoxelSceneError::IncompatibleBoundary)
        ));
        scene.accept_commit_group(&full, &model).unwrap();
        scene.publish_commit_group(full, &model).unwrap();
        scene
            .finish_cell_epoch(&CellBatchTarget::from(&input))
            .unwrap();
        let stale = group(&input, 2);
        scene.remove(entity).unwrap();
        let replacement = scene.register(LogicalEntityId(2), pose()).unwrap();
        assert_eq!(replacement.slot, entity.slot);
        assert_ne!(replacement.generation, entity.generation);
        assert!(scene.accept_commit_group(&stale, &model).is_err());
    }

    #[test]
    fn empty_epoch_watermark_prevents_resurrection_and_config_change_rejects_upload() {
        let mut scene = VoxelScene::default();
        let entity = scene.register(LogicalEntityId(4), pose()).unwrap();
        let mut model = VoxelModel::empty();
        write(&mut model, IVec3::splat(5), voxel::Symbol::new(1, 1));
        let old_input = scene.cell_input_batch(entity, &model).unwrap();
        scene
            .publish_commit_group(group(&old_input, 1), &model)
            .unwrap();
        scene
            .finish_cell_epoch(&CellBatchTarget::from(&old_input))
            .unwrap();
        write(&mut model, IVec3::splat(5), voxel::Symbol::AIR);
        let empty = scene.cell_input_batch(entity, &model).unwrap();
        scene
            .publish_commit_group(group(&empty, 2), &model)
            .unwrap();
        scene
            .finish_cell_epoch(&CellBatchTarget::from(&empty))
            .unwrap();
        assert!(scene.committed_cells.is_empty());
        write(&mut model, IVec3::splat(6), voxel::Symbol::new(1, 1));
        let current = scene.cell_input_batch(entity, &model).unwrap();
        assert!(matches!(
            scene.accept_commit_group(&group(&old_input, 3), &model),
            Err(VoxelSceneError::Scene(SceneError::RevisionRegression))
        ));
        let ready = group(&current, 4);
        scene.accept_commit_group(&ready, &model).unwrap();
        scene
            .set_build_config(super::super::BuildConfig {
                revision: 1,
                ..Default::default()
            })
            .unwrap();
        assert!(matches!(
            scene.publish_commit_group(ready, &model),
            Err(VoxelSceneError::ConfigurationMismatch)
        ));
    }

    #[test]
    fn deletion_to_air_rejects_old_nonempty_even_when_boundaries_are_air() {
        let mut scene = VoxelScene::default();
        let entity = scene.register(LogicalEntityId(3), pose()).unwrap();
        let mut model = VoxelModel::empty();
        write(&mut model, IVec3::splat(5), voxel::Symbol::new(1, 1));
        let input = scene.cell_input_batch(entity, &model).unwrap();
        let stale = group(&input, 1);
        write(&mut model, IVec3::splat(5), voxel::Symbol::AIR);
        scene.cell_input_batch(entity, &model).unwrap();
        assert!(matches!(
            scene.accept_commit_group(&stale, &model),
            Err(VoxelSceneError::IncompatibleContent)
        ));
    }
}

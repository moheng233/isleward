mod store;
pub use store::CellStore;
mod staging;
pub(super) use staging::StagingEpoch;
pub use staging::{
    PreparedEpochCommit, PreparedStagingDiscovery, StagingDiscoveryWork, StagingEpochId,
    StagingPrepareWork, StagingRetirementWork, StagingStatus,
};
pub(crate) use store::EntityCellMap;

// CPU publication protocol. Upload completion must revalidate.

use std::sync::{Arc, Weak, atomic::AtomicUsize};

use bootstarp_render::scene::{GeometryHandle, RenderHandle, SceneError};
use glam::IVec3;
use voxel::{ModelVersion, VoxelModel};

use super::{
    BoundarySamples, CELL_EDGE, CellArtifactBatch, CellBatchTarget, CellBuildInput, CellCoord,
    CellDependencies, ContentBaseline, EntityGeometry, MeshArtifact, VoxelScene, VoxelSceneError,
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

    /// Verifies artifacts against clones of the exact captured inputs, whether
    /// still Frozen or converted to Local by a worker. Recapturing equal samples
    /// is deliberately not equivalent: use `new` for the conservative legacy
    /// model/boundary-validation path. The private token certifies input origin,
    /// not geometry coverage, which remains the kernel's responsibility.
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
            if !artifact.matches_input(input) {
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

/// Complete, boundary-closed delta of a single model transaction, witnessed by
/// the scene. Unlike a caller-constructed group/target, it certifies closure
/// coverage. It pins only each Cell's seven slots, not the model snapshot.
pub struct FrozenCellEdit {
    target: CellBatchTarget,
    inputs: Vec<CellBuildInput>,
    baseline_geometry: GeometryHandle,
    scene: Weak<AtomicUsize>,
    version: Weak<ModelVersion>,
    config_epoch: u64,
    progressive: bool,
}

impl FrozenCellEdit {
    pub fn inputs(&self) -> &[CellBuildInput] {
        &self.inputs
    }

    pub fn matches_configuration(&self, scene: &VoxelScene) -> bool {
        self.target.config == scene.build_config()
            && self.config_epoch == scene.render_config_epoch()
            && self.progressive == scene.is_progressive_loading()
    }
}

impl VoxelScene {
    fn exact_edit_geometry(
        &self,
        baseline: ContentBaseline,
    ) -> Result<GeometryHandle, VoxelSceneError> {
        self.instances
            .get(baseline.entity)?
            .geometry
            .filter(|&handle| {
                self.geometry(handle).is_some_and(|geometry| {
                    geometry.entity == baseline.entity
                        && geometry.revision == baseline.revision
                        && geometry.config == baseline.config
                })
            })
            .ok_or(VoxelSceneError::BaselineMismatch)
    }

    /// Captures the same bounded closure as the synchronous edit adapter. The
    /// coordinator must give it exclusive publication ownership for this entity
    /// until it is published or discarded, just like a frozen Deferred page.
    pub fn capture_frozen_cell_edit(
        &mut self,
        entity: RenderHandle,
        model: &VoxelModel,
        source_revision: u64,
        limit: usize,
        snapshot_limit: usize,
    ) -> Result<FrozenCellEdit, VoxelSceneError> {
        let snapshot = model.snapshot();
        if source_revision.checked_add(1) != Some(snapshot.version())
            || snapshot.journal().source_revision != source_revision
        {
            return Err(VoxelSceneError::EditHistoryMissing);
        }
        let baseline_geometry = self.exact_edit_geometry(ContentBaseline {
            entity,
            revision: source_revision,
            config: self.build_config(),
        })?;
        let request = self.cell_edit_input(entity, model, source_revision, limit)?;
        // The ticket still holds the frozen slots while the worker retains all
        // localized Cells. Admit their combined upper bound before freezing.
        let snapshot_bytes = request.cells().len().saturating_mul(
            CellBuildInput::frozen_retained_bytes_upper_bound()
                .saturating_add(CellBuildInput::local_retained_bytes()),
        );
        if snapshot_bytes > snapshot_limit {
            return Err(VoxelSceneError::BudgetBlocked(super::BudgetBlocked {
                kind: super::BudgetKind::Snapshot,
                required: snapshot_bytes,
                limit: snapshot_limit,
            }));
        }
        Ok(FrozenCellEdit {
            target: CellBatchTarget::from(&request),
            inputs: request.frozen_inputs().collect(),
            baseline_geometry,
            scene: Arc::downgrade(&self.input_ledger),
            version: Arc::downgrade(&snapshot),
            config_epoch: self.render_config_epoch(),
            progressive: self.is_progressive_loading(),
        })
    }

    /// Publishes the entire witnessed delta and its completed CPU watermark in
    /// one mutation. `model` is the current model of the same entity lineage;
    /// replacing a lineage requires a new render handle. Its observed revision
    /// may lead this frozen group, but is never rolled back or used to stamp it.
    pub fn publish_frozen_cell_edit(
        &mut self,
        edit: FrozenCellEdit,
        sequence: u64,
        artifacts: Vec<Arc<MeshArtifact>>,
        model: &VoxelModel,
    ) -> Result<GeometryHandle, VoxelSceneError> {
        if !edit.matches_configuration(self) {
            return Err(VoxelSceneError::ConfigurationMismatch);
        }
        if !Weak::ptr_eq(&edit.scene, &Arc::downgrade(&self.input_ledger)) {
            return Err(VoxelSceneError::BaselineMismatch);
        }
        let target = edit.target;
        let baseline = target.baseline.ok_or(VoxelSceneError::BaselineMismatch)?;
        if self.exact_edit_geometry(baseline)? != edit.baseline_geometry {
            return Err(VoxelSceneError::BaselineMismatch);
        }
        let (entity, revision, config) = (target.entity, target.revision, target.config);
        if baseline.revision.checked_add(1) != Some(revision)
            || revision > model.version()
            || (revision == model.version()
                && !Weak::ptr_eq(&edit.version, &Arc::downgrade(&model.snapshot())))
        {
            return Err(VoxelSceneError::SnapshotRevision);
        }
        if target.cells.is_empty() {
            return Err(VoxelSceneError::InvalidArtifact);
        }
        let group = CellCommitGroup::from_frozen(
            CommitGroupId { entity, sequence },
            target,
            artifacts,
            edit.inputs.iter(),
        )?;
        self.instances.update_content(entity, model.version())?;
        self.accept_commit_group(&group, model)?;
        // Do not split this into publish_commit_group + finish_cell_epoch:
        // empty-cell promotion could then fail after an otherwise valid delta.
        self.apply_cell_delta(entity, revision, config, group.batch.artifacts)
    }

    pub fn active_cell(&self, entity: RenderHandle, cell: CellCoord) -> Option<&Arc<MeshArtifact>> {
        self.committed_cells
            .get(&(entity, cell))
            .or_else(|| self.loaded_empty_cells.get(&(entity, cell)))
            .or_else(|| {
                self.instances
                    .get(entity)
                    .ok()?
                    .geometry
                    .and_then(|handle| self.geometry(handle))?
                    .cells
                    .lookup(cell)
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
        if !artifact.matches_input(input) {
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
        let members: std::collections::BTreeMap<_, _> = group
            .artifacts()
            .iter()
            .map(|artifact| (artifact.cell.0.to_array(), artifact))
            .collect();
        for artifact in group.artifacts() {
            if group.frozen {
                self.validate_cell_stamp(artifact.dependencies(), artifact, model)?;
            } else {
                self.validate_cell_result(artifact.dependencies(), artifact, model)?;
            }
            for (face, offset) in FACE_OFFSETS.iter().enumerate() {
                let neighbor_cell = CellCoord(artifact.cell.0 + *offset);
                let neighbor = members
                    .get(&neighbor_cell.0.to_array())
                    .copied()
                    .or_else(|| self.active_cell(group.id.entity, neighbor_cell));
                if self.is_progressive_loading() && neighbor.is_none() {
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
        let revision = previous.map_or(0, |geometry| geometry.revision);
        // No mixed-config active geometry. Configuration changes use staging epochs.
        if previous.is_some_and(|geometry| geometry.config != group.batch.config()) {
            return Err(VoxelSceneError::ConfigurationMismatch);
        }
        self.apply_cell_delta(
            entity,
            revision,
            group.batch.config(),
            group.batch.artifacts,
        )
    }

    pub fn is_progressive_loading(&self) -> bool {
        self.progressive_loading || self.loading_mode == super::LoadingMode::Progressive
    }

    // HashMap capacity is retained on deletion. Charge a conservative per-slot
    // allowance (payload + control/alignment), including spare buckets.
    fn empty_slot_bytes() -> usize {
        2 * (std::mem::size_of::<((RenderHandle, CellCoord), Arc<MeshArtifact>)>() + 16)
    }
    fn watermark_slot_bytes() -> usize {
        2 * (std::mem::size_of::<((RenderHandle, CellCoord), super::ContentBaseline)>() + 16)
    }
    pub(super) fn hash_growth_bytes(capacity: usize, needed: usize, slot_bytes: usize) -> usize {
        if needed <= capacity {
            0
        } else {
            // Rust's table grows by powers of two; 4x needed also covers the
            // minimum allocation and load factor. This is an admission upper bound.
            needed
                .saturating_mul(4)
                .saturating_sub(capacity)
                .saturating_mul(slot_bytes)
        }
    }
    pub fn cpu_owned_bytes(&self) -> usize {
        self.active_cpu_bytes
            + self.empty_cpu_bytes
            + (self.committed_cells.capacity() + self.loaded_empty_cells.capacity())
                * Self::empty_slot_bytes()
            + self.page_watermarks.capacity() * Self::watermark_slot_bytes()
            + self.staging.capacity()
                * 2
                * (std::mem::size_of::<(RenderHandle, StagingEpoch)>() + 16)
            + self.staging_inflight_cpu_bytes()
            + self.input_ledger.load(std::sync::atomic::Ordering::Acquire)
            + self.input_roots.capacity() * Self::input_slot_bytes()
            // Shared empty-root counter and global prepaid counter Arcs
            // (requested layouts, including conservative padding).
            + 8 * std::mem::size_of::<usize>()
    }

    pub(super) fn check_cpu_budget(&self, required: usize) -> Result<(), VoxelSceneError> {
        if required > self.cpu_budget_bytes {
            return Err(VoxelSceneError::BudgetBlocked(super::BudgetBlocked {
                kind: super::BudgetKind::ResultBytes,
                required,
                limit: self.cpu_budget_bytes,
            }));
        }
        Ok(())
    }

    pub(super) fn apply_cell_delta(
        &mut self,
        entity: RenderHandle,
        revision: u64,
        config: super::BuildConfig,
        artifacts: Vec<Arc<MeshArtifact>>,
    ) -> Result<GeometryHandle, VoxelSceneError> {
        let instance = self.instances.get(entity)?;
        let instance_revision = instance.revision;
        let handle = instance.geometry;
        let previous = handle.and_then(|handle| self.geometry(handle));
        if previous.is_some_and(|geometry| geometry.config != config) {
            return Err(VoxelSceneError::ConfigurationMismatch);
        }
        let mut count = previous.map_or(0, |geometry| geometry.cells.len());
        let mut required = self.cpu_owned_bytes();
        let mut tombstones = self.committed_cells.len() + self.loaded_empty_cells.len();
        let mut new_committed = 0usize;
        for artifact in &artifacts {
            if artifact.identity().entity != entity || artifact.identity().config != config {
                return Err(VoxelSceneError::InvalidArtifact);
            }
            if let Some(previous) = previous.and_then(|g| g.cells.lookup(artifact.cell)) {
                count -= 1;
                required = required.saturating_sub(previous.memory().owned_capacity_bytes);
            }
            if let Some(old) = self.committed_cells.get(&(entity, artifact.cell)) {
                tombstones -= 1;
                required = required.saturating_sub(old.memory().owned_capacity_bytes);
            }
            if let Some(old) = self.loaded_empty_cells.get(&(entity, artifact.cell)) {
                tombstones -= 1;
                required = required.saturating_sub(old.memory().owned_capacity_bytes);
            }
            if artifact.is_empty() {
                tombstones += 1;
                new_committed +=
                    usize::from(!self.committed_cells.contains_key(&(entity, artifact.cell)));
            } else {
                count += 1;
                let local = artifact.bounds().ok_or(VoxelSceneError::InvalidArtifact)?;
                bootstarp_render::scene::Bounds::new(
                    local.min + artifact.cell.origin_meters(),
                    local.max + artifact.cell.origin_meters(),
                )?;
            }
            required = required.saturating_add(artifact.memory().owned_capacity_bytes);
        }
        let old_count = previous.map_or(0, |g| g.cells.len());
        required = required
            .saturating_sub(previous.map_or(0, |_| CellStore::metadata_bytes_for(old_count)))
            .saturating_add(CellStore::metadata_bytes_for(count))
            .saturating_add(self.committed_cells.growth_bytes(
                entity,
                new_committed,
                Self::empty_slot_bytes(),
            ));
        if handle.is_none() {
            required += std::mem::size_of::<CellStore>();
        }
        if count > self.metadata_limits.cells_per_entity
            || tombstones > self.metadata_limits.empty_cells
        {
            return Err(VoxelSceneError::BudgetBlocked(super::BudgetBlocked {
                kind: super::BudgetKind::Metadata,
                required: if count > self.metadata_limits.cells_per_entity {
                    count
                } else {
                    tombstones
                },
                limit: if count > self.metadata_limits.cells_per_entity {
                    self.metadata_limits.cells_per_entity
                } else {
                    self.metadata_limits.empty_cells
                },
            }));
        }
        self.check_cpu_budget(required)?;
        let before_root = self.cpu_owned_bytes();
        let input_root = self.input_delta_root(entity, &artifacts)?;
        self.check_cpu_budget(
            required
                .saturating_add(self.cpu_owned_bytes().saturating_sub(before_root))
                .saturating_add(self.input_outer_growth(entity)),
        )?;
        // All fallible validation/budget checks precede mutation.
        let handle = if let Some(handle) = handle {
            handle
        } else {
            self.install_geometry(EntityGeometry {
                entity,
                revision,
                config,
                cells: CellStore::default(),
                bounds: None,
            })?
        };
        let geometry = self
            .geometries
            .get_mut(&handle)
            .expect("validated geometry");
        let old_bytes = geometry.cells.owned_capacity_bytes();
        for artifact in &artifacts {
            geometry.cells.insert(Arc::clone(artifact));
        }
        geometry.bounds = geometry.cells.bounds();
        geometry.revision = revision;
        geometry.config = config;
        self.active_cpu_bytes =
            self.active_cpu_bytes - old_bytes + geometry.cells.owned_capacity_bytes();
        self.instances
            .publish_geometry(entity, instance_revision, Some(handle), geometry.bounds)
            .expect("prevalidated instance");
        for artifact in artifacts {
            for old in [
                self.loaded_empty_cells.remove(&(entity, artifact.cell)),
                self.committed_cells.remove(&(entity, artifact.cell)),
            ]
            .into_iter()
            .flatten()
            {
                self.empty_cpu_bytes -= old.memory().owned_capacity_bytes;
            }
            if artifact.is_empty() {
                self.empty_cpu_bytes += artifact.memory().owned_capacity_bytes;
                self.committed_cells
                    .insert((entity, artifact.cell), artifact);
            }
        }
        self.input_roots.insert(entity, input_root);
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
        let moved_empty = target
            .cells
            .iter()
            .filter(|&&cell| self.committed_cells.contains_key(&(target.entity, cell)))
            .count();
        let input_root =
            self.input_page_root(target, cursor.is_done().then_some(cursor.epoch_revision()))?;
        let moved_empty = if cursor.is_done() {
            let instance = self.instances.get(target.entity)?;
            if cursor.epoch_revision() > instance.revision
                || target.config != self.build_config
                || instance
                    .geometry
                    .and_then(|h| self.geometry(h))
                    .is_some_and(|g| g.revision > cursor.epoch_revision())
            {
                return Err(SceneError::RevisionRegression.into());
            }
            self.committed_cells.entity_len(target.entity)
        } else {
            moved_empty
        };
        self.check_cpu_budget(
            self.cpu_owned_bytes()
                .saturating_add(self.input_outer_growth(target.entity))
                .saturating_add(self.page_watermarks.growth_bytes(
                    target.entity,
                    additional,
                    Self::watermark_slot_bytes(),
                ))
                .saturating_add(self.loaded_empty_cells.growth_bytes(
                    target.entity,
                    moved_empty,
                    Self::empty_slot_bytes(),
                )),
        )?;
        for &cell in &target.cells {
            self.page_watermarks.insert(
                (target.entity, cell),
                super::ContentBaseline {
                    entity: target.entity,
                    revision: target.revision,
                    config: target.config,
                },
            );
            if let Some(artifact) = self.committed_cells.remove(&(target.entity, cell)) {
                self.loaded_empty_cells
                    .insert((target.entity, cell), artifact);
            }
        }
        if cursor.is_done() {
            let mut completed = target.clone();
            completed.cells.clear();
            completed.revision = cursor.epoch_revision();
            self.finish_cell_epoch(&completed)?;
            self.page_watermarks
                .retain_entity(target.entity, |_, stamp| {
                    stamp.revision > cursor.epoch_revision()
                });
        }
        self.input_roots.insert(target.entity, input_root);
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
                cells: CellStore::default(),
                bounds: None,
            })?;
            return Ok(());
        }
        let geometry = instance.geometry.ok_or(VoxelSceneError::InvalidArtifact)?;
        let completed: Vec<_> = self
            .committed_cells
            .entity_iter(entity)
            .filter_map(|(&(_, cell), artifact)| {
                (artifact.identity().revision <= revision).then_some(cell)
            })
            .collect();
        self.check_cpu_budget(
            self.cpu_owned_bytes()
                .saturating_add(self.loaded_empty_cells.growth_bytes(
                    entity,
                    completed.len(),
                    Self::empty_slot_bytes(),
                )),
        )?;
        let geometry = self
            .geometries
            .get_mut(&geometry)
            .ok_or(VoxelSceneError::InvalidArtifact)?;
        if revision < geometry.revision {
            return Err(SceneError::RevisionRegression.into());
        }
        geometry.revision = revision;
        geometry.config = target.config;
        // Empty output can be an occluded solid Cell, never substitute AIR.
        for cell in completed {
            let artifact = self
                .committed_cells
                .remove(&(entity, cell))
                .expect("selected entry");
            self.loaded_empty_cells.insert((entity, cell), artifact);
        }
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

    const FROZEN_EDIT_POINT: IVec3 = IVec3::new(31, 5, 5);
    const FROZEN_EDIT_CELLS: [CellCoord; 2] = [CellCoord(IVec3::ZERO), CellCoord(IVec3::X)];

    fn frozen_edit_baseline() -> (VoxelScene, VoxelModel, RenderHandle, GeometryHandle) {
        let mut scene = VoxelScene::default();
        let entity = scene.register(LogicalEntityId(119), pose()).unwrap();
        let mut model = VoxelModel::empty();
        let solid = voxel::Symbol::new(1, 1);
        write(&mut model, FROZEN_EDIT_POINT, solid);
        write(&mut model, FROZEN_EDIT_POINT + IVec3::X, solid);
        let input = scene.cell_input_batch(entity, &model).unwrap();
        let geometry = scene
            .publish_commit_group(group(&input, 1), &model)
            .unwrap();
        scene
            .finish_cell_epoch(&CellBatchTarget::from(&input))
            .unwrap();
        (scene, model, entity, geometry)
    }

    fn frozen_edit_artifacts(edit: &FrozenCellEdit) -> Vec<Arc<MeshArtifact>> {
        assert_eq!(edit.inputs().len(), FROZEN_EDIT_CELLS.len());
        edit.inputs()
            .iter()
            .cloned()
            .map(|input| {
                assert!(input.is_frozen());
                Arc::new(build_mesh_artifact(&input.into_local()).unwrap())
            })
            .collect()
    }

    fn frozen_edit_published_cells(
        scene: &VoxelScene,
        entity: RenderHandle,
    ) -> [Arc<MeshArtifact>; 2] {
        FROZEN_EDIT_CELLS.map(|cell| Arc::clone(scene.active_cell(entity, cell).unwrap()))
    }

    #[test]
    fn exact_frozen_edit_cannot_cross_scene_or_same_revision_snapshot() {
        let (mut scene, mut model, entity, geometry) = frozen_edit_baseline();
        let (mut other, _, other_entity, other_geometry) = frozen_edit_baseline();
        assert_eq!((other_entity, other_geometry), (entity, geometry));
        let capture_revision = model.version();
        let before = frozen_edit_published_cells(&scene, entity);
        let other_before = frozen_edit_published_cells(&other, entity);
        let mut same_number = model.clone();
        write(&mut model, FROZEN_EDIT_POINT, voxel::Symbol::AIR);
        write(
            &mut same_number,
            FROZEN_EDIT_POINT,
            voxel::Symbol::new(1, 2),
        );
        assert_eq!(same_number.version(), model.version());

        let edit = scene
            .capture_frozen_cell_edit(entity, &model, capture_revision, 4, usize::MAX)
            .unwrap();
        let artifacts = frozen_edit_artifacts(&edit);
        assert!(matches!(
            other.publish_frozen_cell_edit(edit, 2, artifacts, &model),
            Err(VoxelSceneError::BaselineMismatch)
        ));
        assert_eq!(other.geometry(geometry).unwrap().revision, capture_revision);
        assert!(
            other_before
                .iter()
                .zip(frozen_edit_published_cells(&other, entity))
                .all(|(before, after)| Arc::ptr_eq(before, &after))
        );

        let edit = scene
            .capture_frozen_cell_edit(entity, &model, capture_revision, 4, usize::MAX)
            .unwrap();
        let artifacts = frozen_edit_artifacts(&edit);
        assert!(matches!(
            scene.publish_frozen_cell_edit(edit, 2, artifacts, &same_number),
            Err(VoxelSceneError::SnapshotRevision)
        ));
        assert_eq!(scene.geometry(geometry).unwrap().revision, capture_revision);
        assert!(
            before
                .iter()
                .zip(frozen_edit_published_cells(&scene, entity))
                .all(|(before, after)| Arc::ptr_eq(before, &after))
        );
    }

    #[test]
    fn exact_frozen_edit_requires_all_witnessed_members_and_current_config_epoch() {
        let (mut scene, mut model, entity, geometry) = frozen_edit_baseline();
        let source = model.version();
        let before = frozen_edit_published_cells(&scene, entity);
        write(&mut model, FROZEN_EDIT_POINT, voxel::Symbol::AIR);
        let required = FROZEN_EDIT_CELLS.len()
            * (CellBuildInput::frozen_retained_bytes_upper_bound()
                + CellBuildInput::local_retained_bytes());
        assert!(matches!(
            scene.capture_frozen_cell_edit(entity, &model, source, 4, required - 1),
            Err(VoxelSceneError::BudgetBlocked(super::super::BudgetBlocked {
                kind: super::super::BudgetKind::Snapshot,
                required: bytes,
                limit,
            })) if bytes == required && limit == required - 1
        ));
        let capture = |scene: &mut VoxelScene| {
            scene
                .capture_frozen_cell_edit(entity, &model, source, 4, required)
                .unwrap()
        };

        let edit = capture(&mut scene);
        let mut missing = frozen_edit_artifacts(&edit);
        missing.pop();
        assert!(matches!(
            scene.publish_frozen_cell_edit(edit, 2, missing, &model),
            Err(VoxelSceneError::InvalidArtifact)
        ));

        let edit = capture(&mut scene);
        let other_origin = capture(&mut scene);
        let wrong = frozen_edit_artifacts(&other_origin);
        assert!(matches!(
            scene.publish_frozen_cell_edit(edit, 2, wrong, &model),
            Err(VoxelSceneError::InvalidArtifact)
        ));

        let edit = capture(&mut scene);
        let artifacts = frozen_edit_artifacts(&edit);
        let config = scene.build_config();
        scene
            .set_build_config(super::super::BuildConfig {
                revision: config.revision + 1,
                ..config
            })
            .unwrap();
        scene.set_build_config(config).unwrap();
        assert!(matches!(
            scene.publish_frozen_cell_edit(edit, 2, artifacts, &model),
            Err(VoxelSceneError::ConfigurationMismatch)
        ));
        assert_eq!(scene.geometry(geometry).unwrap().revision, source);
        assert!(
            before
                .iter()
                .zip(frozen_edit_published_cells(&scene, entity))
                .all(|(before, after)| Arc::ptr_eq(before, &after))
        );
    }

    #[test]
    fn exact_frozen_edit_can_advance_a_complete_older_cpu_watermark() {
        let (mut scene, mut model, entity, geometry) = frozen_edit_baseline();
        let source = model.version();
        write(&mut model, FROZEN_EDIT_POINT, voxel::Symbol::AIR);
        let target = model.version();
        let version = Arc::downgrade(&model.snapshot());
        let edit = scene
            .capture_frozen_cell_edit(entity, &model, source, 4, usize::MAX)
            .unwrap();
        let artifacts = frozen_edit_artifacts(&edit);
        write(&mut model, FROZEN_EDIT_POINT, voxel::Symbol::new(1, 1));
        assert!(
            version.upgrade().is_none(),
            "witness must not pin a model version"
        );
        let logical = model.version();
        scene.instances.update_content(entity, logical).unwrap();

        let strict =
            CellArtifactBatch::from_target(edit.target.clone(), artifacts.clone()).unwrap();
        assert!(matches!(
            scene.publish_cells(strict),
            Err(VoxelSceneError::Scene(SceneError::RevisionRegression))
        ));
        assert_eq!(scene.geometry(geometry).unwrap().revision, source);

        let still = scene
            .publish_frozen_cell_edit(edit, 2, artifacts, &model)
            .unwrap();
        assert_eq!(still, geometry);
        assert_eq!(scene.geometry(geometry).unwrap().revision, target);
        assert_eq!(scene.instances.get(entity).unwrap().revision, logical);
        let [left, right] = frozen_edit_published_cells(&scene, entity);
        assert_eq!(
            (left.identity().revision, right.identity().revision),
            (target, target)
        );
        assert!(left.is_empty());
        assert!(!right.is_empty());
    }

    #[test]
    fn delta_keeps_handle_unmodified_arcs_and_shrinks_bounds_atomically() {
        let mut scene = VoxelScene::default();
        let entity = scene.register(LogicalEntityId(90), pose()).unwrap();
        let mut model = VoxelModel::empty();
        write(&mut model, IVec3::splat(5), voxel::Symbol::new(1, 1));
        write(&mut model, IVec3::new(69, 5, 5), voxel::Symbol::new(1, 1));
        let input = scene.cell_input_batch(entity, &model).unwrap();
        let handle = scene
            .publish_commit_group(group(&input, 1), &model)
            .unwrap();
        scene
            .finish_cell_epoch(&CellBatchTarget::from(&input))
            .unwrap();
        let kept = Arc::clone(
            scene
                .active_cell(entity, CellCoord(IVec3::new(2, 0, 0)))
                .unwrap(),
        );
        let old_bounds = scene.geometry(handle).unwrap().bounds;
        let old_bytes = scene.cpu_owned_bytes();
        write(&mut model, IVec3::splat(5), voxel::Symbol::AIR);
        let input = scene.cell_input_batch(entity, &model).unwrap();
        scene.cpu_budget_bytes = 0;
        assert!(matches!(
            scene.publish_commit_group(group(&input, 2), &model),
            Err(VoxelSceneError::BudgetBlocked(_))
        ));
        assert_eq!(scene.geometry(handle).unwrap().bounds, old_bounds);
        assert_eq!(scene.geometry(handle).unwrap().cells.len(), 2);
        assert_eq!(scene.cpu_owned_bytes(), old_bytes);
        scene.cpu_budget_bytes = usize::MAX;
        let same = scene
            .publish_commit_group(group(&input, 2), &model)
            .unwrap();
        assert_eq!(same, handle);
        assert_eq!(scene.geometry(handle).unwrap().cells.len(), 1);
        assert!(Arc::ptr_eq(
            &kept,
            scene
                .geometry(handle)
                .unwrap()
                .cells
                .lookup(kept.cell)
                .unwrap()
        ));
        assert_eq!(
            scene.geometry(handle).unwrap().bounds,
            Some(
                bootstarp_render::scene::Bounds::new(
                    kept.local_bounds.min + kept.cell.origin_meters(),
                    kept.local_bounds.max + kept.cell.origin_meters()
                )
                .unwrap()
            )
        );
        assert!(scene.geometry(handle).unwrap().bounds.unwrap().min.x > old_bounds.unwrap().min.x);
    }

    #[test]
    fn occluded_solid_empty_artifact_keeps_exact_boundary_after_epoch_finish() {
        let mut scene = VoxelScene::default();
        let entity = scene.register(LogicalEntityId(91), pose()).unwrap();
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        edit.fill(IVec3::splat(-1), IVec3::splat(32), voxel::Symbol::new(1, 1))
            .unwrap();
        edit.publish();
        scene
            .instances
            .update_content(entity, model.version())
            .unwrap();
        let cell = CellCoord(IVec3::ZERO);
        let input = CellInputBatch::from_snapshot(
            entity,
            model.snapshot(),
            &[cell],
            Default::default(),
            super::super::CellInvalidation::Cells(vec![cell]),
        );
        let ready = group(&input, 1);
        assert!(ready.artifacts()[0].is_empty());
        assert!(!ready.artifacts()[0].boundary().halo_is_air(0));
        scene.publish_commit_group(ready, &model).unwrap();
        scene
            .finish_cell_epoch(&CellBatchTarget::from(&input))
            .unwrap();
        let active = scene.active_cell(entity, cell).unwrap();
        assert!(active.is_empty());
        assert!(!active.boundary().halo_is_air(0));
        assert!(
            !active
                .boundary()
                .output_matches_neighbor(None, 0, Default::default())
        );
        assert_eq!(scene.empty_cpu_bytes, active.memory().owned_capacity_bytes);
    }

    #[test]
    fn frozen_origin_accepts_local_worker_but_not_recapture_or_wrong_stamps() {
        let mut scene = VoxelScene::default();
        let entity = scene.register(LogicalEntityId(118), pose()).unwrap();
        let mut model = VoxelModel::empty();
        write(&mut model, IVec3::splat(5), voxel::Symbol::new(1, 1));
        let epoch = scene.begin_staging_epoch(entity, &model).unwrap();
        let batch = scene.staging_input_page(epoch, &model, 1).unwrap();
        let frozen: Vec<_> = batch.inputs().map(|input| input.into_frozen()).collect();
        assert!(frozen[0].is_frozen());
        let local = frozen[0].clone().into_local();
        let artifact = Arc::new(build_mesh_artifact(&local).unwrap());
        scene
            .validate_frozen_result(&frozen[0], &artifact, &model)
            .unwrap();
        scene
            .validate_frozen_result(&local, &artifact, &model)
            .unwrap();
        let id = CommitGroupId {
            entity,
            sequence: 118,
        };
        let make = |target, inputs: Vec<super::super::CellBuildInput>| {
            CellCommitGroup::from_frozen(id, target, vec![Arc::clone(&artifact)], inputs.iter())
        };
        let recaptured: Vec<_> = batch.inputs().map(|input| input.into_frozen()).collect();
        assert!(matches!(
            scene.validate_frozen_result(&recaptured[0], &artifact, &model),
            Err(VoxelSceneError::InvalidArtifact)
        ));
        assert!(make(CellBatchTarget::from(&batch), recaptured).is_err());
        let mut wrong_cell = CellBatchTarget::from(&batch);
        wrong_cell.cells[0] = CellCoord(IVec3::X);
        assert!(make(wrong_cell, frozen.clone()).is_err());
        let mut wrong_config = CellBatchTarget::from(&batch);
        wrong_config.config.revision += 1;
        assert!(make(wrong_config, frozen.clone()).is_err());
        let mut wrong_revision = CellBatchTarget::from(&batch);
        wrong_revision.revision += 1;
        assert!(make(wrong_revision, frozen.clone()).is_err());
        let ready = make(CellBatchTarget::from(&batch), frozen.clone()).unwrap();
        scene.stage_commit_group(epoch, ready, &model).unwrap();
        let handle = scene.finish_staging_epoch(epoch, &model).unwrap();
        assert!(Arc::ptr_eq(
            &scene.geometry(handle).unwrap().cells[0],
            &artifact
        ));
        // The same verified origin still cannot cross a model/epoch revision.
        let epoch = scene.begin_staging_epoch(entity, &model).unwrap();
        let ready = make(CellBatchTarget::from(&batch), frozen).unwrap();
        write(&mut model, IVec3::splat(6), voxel::Symbol::new(1, 2));
        assert!(matches!(
            scene.stage_commit_group(epoch, ready, &model),
            Err(VoxelSceneError::SnapshotRevision)
        ));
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
        let mut scene = VoxelScene {
            loading_mode: super::super::LoadingMode::ClosedGroups,
            ..VoxelScene::default()
        };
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

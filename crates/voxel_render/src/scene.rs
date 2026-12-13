use std::{collections::HashMap, sync::Arc};

use bootstarp_render::scene::{
    Bounds, Frustum, GeometryHandle, LogicalEntityId, RenderHandle, RigidPose, Scene, SceneError,
};
use glam::{DMat4, DVec3, IVec3};
use voxel::ModelVersion;
use voxel::surface_ir::codec::{KeyTable, RecordWords};

use crate::cpu::CpuTemplateMesh;

mod artifact;
mod input;
mod input_view;
mod view_index;
pub use input_view::CellInputView;
mod kernel;
mod publication;
mod scheduler;
pub use artifact::{
    ArtifactIdentity, ArtifactMemory, BoundarySamples, GeometryCluster, MaterialGroup,
    MeshArtifact, build_mesh_artifact,
};
pub use input::{
    BuildConfig, CellBuildInput, CellContentDependency, CellDependencies, CellInputBatch,
    CellInvalidation, CellInvalidationCursor, CellPriority, ContentBaseline,
    DEFAULT_DISCOVERY_METADATA_BYTES, FullInvalidationReason, InterfaceRule, MaterialBuildRules,
    SnapshotRetention, invalidated_cells,
};
pub use kernel::{BuildCancellation, CellBuildPlan, CellMesher, KernelStats, ScratchMemory};
pub use publication::{
    CellCommitGroup, CellStore, CommitGroupId, FACE_OFFSETS, FrozenCellEdit, PreparedEpochCommit,
    PreparedStagingDiscovery, StagingDiscoveryWork, StagingEpochId, StagingPrepareWork,
    StagingRetirementWork, StagingStatus,
};
pub use scheduler::{
    BudgetBlocked, BudgetKind, BuildPriority, CellDemand, CellTaskKey, CompletedCell,
    MeshScheduler, SchedulerLimits, SchedulerStats, TaskBuildMetrics, WorkerFailure,
};

pub const METERS_PER_VOXEL: f64 = 0.125;
pub const CELL_EDGE: i32 = voxel::BLOCK_SIZE as i32;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GridVertex(pub DVec3);

impl GridVertex {
    pub fn meters(self) -> DVec3 {
        self.0 * METERS_PER_VOXEL
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CellCoord(pub IVec3);

impl CellCoord {
    pub fn origin_meters(self) -> DVec3 {
        self.0.as_dvec3() * (CELL_EDGE as f64 * METERS_PER_VOXEL)
    }
    pub fn containing(voxel: IVec3) -> Self {
        Self(voxel.div_euclid(IVec3::splat(CELL_EDGE)))
    }
}

#[derive(Clone)]
/// D1 synchronous whole-entity adapter; `cells` includes all current/previous Cells.
/// `inputs.cells()` is the independently projected D2 invalidation subset.
pub struct ContentRequest {
    pub entity: RenderHandle,
    pub revision: u64,
    pub cells: Vec<CellCoord>,
    pub inputs: CellInputBatch,
}

pub struct CellMesh {
    pub cell: CellCoord,
    pub rects: Vec<RecordWords>,
    pub template: CpuTemplateMesh,
    pub keys: KeyTable,
    /// Cell-local meters, excluding the Cell origin and entity pose.
    pub local_bounds: Bounds,
}

pub struct EntityGeometry {
    pub entity: RenderHandle,
    pub revision: u64,
    pub config: BuildConfig,
    pub cells: CellStore,
    pub bounds: Option<Bounds>,
}

/// Complete ordered results for exactly the invalidated Cells, including empties.
/// Metadata retains the extraction baseline, but not the model snapshot.
#[derive(Clone)]
pub struct CellBatchTarget {
    pub entity: RenderHandle,
    pub revision: u64,
    pub config: BuildConfig,
    pub baseline: Option<ContentBaseline>,
    pub cells: Vec<CellCoord>,
}

impl From<&CellInputBatch> for CellBatchTarget {
    fn from(inputs: &CellInputBatch) -> Self {
        Self {
            entity: inputs.entity(),
            revision: inputs.revision(),
            config: inputs.config(),
            baseline: inputs.baseline(),
            cells: inputs.cells().to_vec(),
        }
    }
}

pub struct CellArtifactBatch {
    entity: RenderHandle,
    revision: u64,
    config: BuildConfig,
    baseline: Option<ContentBaseline>,
    cells: Vec<CellCoord>,
    artifacts: Vec<Arc<MeshArtifact>>,
}

impl CellArtifactBatch {
    pub fn entity(&self) -> RenderHandle {
        self.entity
    }
    pub fn revision(&self) -> u64 {
        self.revision
    }
    pub fn config(&self) -> BuildConfig {
        self.config
    }
    pub fn cells(&self) -> &[CellCoord] {
        &self.cells
    }
    pub fn artifacts(&self) -> &[Arc<MeshArtifact>] {
        &self.artifacts
    }
    pub fn owned_metadata_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.cells.capacity() * std::mem::size_of::<CellCoord>()
            + self.artifacts.capacity() * std::mem::size_of::<Arc<MeshArtifact>>()
    }

    pub fn from_artifacts(
        inputs: CellInputBatch,
        artifacts: Vec<Arc<MeshArtifact>>,
    ) -> Result<Self, VoxelSceneError> {
        if artifacts.len() != inputs.cells().len()
            || artifacts
                .iter()
                .zip(inputs.inputs())
                .any(|(artifact, input)| artifact.dependencies() != input.dependencies())
        {
            return Err(VoxelSceneError::InvalidArtifact);
        }
        Ok(Self {
            entity: inputs.entity(),
            revision: inputs.revision(),
            config: inputs.config(),
            baseline: inputs.baseline(),
            cells: inputs.cells().to_vec(),
            artifacts,
        })
    }

    pub fn from_target(
        target: CellBatchTarget,
        artifacts: Vec<Arc<MeshArtifact>>,
    ) -> Result<Self, VoxelSceneError> {
        target.config.validate()?;
        if target
            .cells
            .windows(2)
            .any(|pair| pair[0].0.to_array() >= pair[1].0.to_array())
            || artifacts.len() != target.cells.len()
            || artifacts
                .iter()
                .zip(&target.cells)
                .any(|(artifact, &cell)| {
                    let dependency = |cell| CellContentDependency {
                        cell,
                        revision: target.revision,
                    };
                    artifact.dependencies()
                        != &CellDependencies {
                            entity: target.entity,
                            center: dependency(cell),
                            halo: [
                                IVec3::X,
                                -IVec3::X,
                                IVec3::Y,
                                -IVec3::Y,
                                IVec3::Z,
                                -IVec3::Z,
                            ]
                            .map(|offset| dependency(CellCoord(cell.0 + offset))),
                            config: target.config,
                        }
                })
        {
            return Err(VoxelSceneError::InvalidArtifact);
        }
        Ok(Self {
            entity: target.entity,
            revision: target.revision,
            config: target.config,
            baseline: target.baseline,
            cells: target.cells,
            artifacts,
        })
    }
}

pub fn build_cell_artifacts(inputs: &CellInputBatch) -> Result<CellArtifactBatch, VoxelSceneError> {
    let mut mesher = CellMesher::default();
    let artifacts = inputs
        .inputs()
        .map(|input| mesher.build(&input).map(Arc::new))
        .collect::<Result<_, _>>()?;
    CellArtifactBatch::from_artifacts(inputs.clone(), artifacts)
}

#[derive(Debug)]
pub enum VoxelSceneError {
    Scene(SceneError),
    Build(crate::cpu::oracle::OracleError),
    SnapshotRevision,
    EditHistoryMissing,
    UnsupportedConfiguration,
    ConfigurationMismatch,
    GeometryCapacity,
    Cancelled,
    AllocationFailed,
    BudgetBlocked(BudgetBlocked),
    WorkerFailed(WorkerFailure),
    TaskFailed(bootstarp_tasks::TaskError),
    BuildTimeout,
    Encoding(String),
    InvalidArtifact,
    IncompatibleBoundary,
    IncompatibleContent,
    UnsupportedMaterialInterface,
    BaselineMismatch,
    StaleStagingEpoch,
    IncompleteStagingEpoch,
    GpuPollFailed(wgpu::PollError),
}

impl From<SceneError> for VoxelSceneError {
    fn from(value: SceneError) -> Self {
        Self::Scene(value)
    }
}

pub fn build_content(request: &ContentRequest) -> Result<EntityGeometry, VoxelSceneError> {
    if request.revision != request.inputs.revision() || request.entity != request.inputs.entity() {
        return Err(VoxelSceneError::SnapshotRevision);
    }
    request.inputs.config().validate()?;
    let mut cells = Vec::new();
    let mut bounds: Option<Bounds> = None;
    for &cell in &request.cells {
        let input = request.inputs.input(cell);
        let artifact = Arc::new(build_mesh_artifact(&input)?);
        if artifact.is_empty() {
            continue;
        }
        let local = artifact.bounds().ok_or(VoxelSceneError::InvalidArtifact)?;
        let entity_bounds = Bounds::new(
            local.min + cell.origin_meters(),
            local.max + cell.origin_meters(),
        )?;
        bounds = Some(bounds.map_or(entity_bounds, |existing| existing.union(entity_bounds)));
        cells.push(artifact);
    }
    Ok(EntityGeometry {
        entity: request.entity,
        revision: request.revision,
        config: request.inputs.config(),
        cells: cells.into_iter().collect(),
        bounds,
    })
}

pub struct SceneMetadataLimits {
    pub cells_per_entity: usize,
    pub page_watermarks: usize,
    pub empty_cells: usize,
}

impl Default for SceneMetadataLimits {
    fn default() -> Self {
        Self {
            cells_per_entity: 4096,
            page_watermarks: 4096,
            empty_cells: 4096,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LoadingMode {
    /// Unknown neighbors do not force an unbounded initial closure.
    #[default]
    Progressive,
    /// Publish only contact-compatible closed groups; hosts must handle blocking.
    ClosedGroups,
}

pub struct VoxelScene {
    pub instances: Scene,
    /// Legacy override: true selects Progressive. Prefer loading_mode.
    pub progressive_loading: bool,
    pub loading_mode: LoadingMode,
    /// Requested owned CPU capacity, not allocator RSS; never silently raised.
    pub cpu_budget_bytes: usize,
    active_cpu_bytes: usize,
    empty_cpu_bytes: usize,
    pub metadata_limits: SceneMetadataLimits,
    geometries: HashMap<GeometryHandle, EntityGeometry>,
    next_geometry: u64,
    build_config: BuildConfig,
    committed_cells: publication::EntityCellMap<Arc<MeshArtifact>>,
    loaded_empty_cells: publication::EntityCellMap<Arc<MeshArtifact>>,
    page_watermarks: publication::EntityCellMap<ContentBaseline>,
    input_roots: HashMap<RenderHandle, input_view::InputRoot>,
    empty_input_root: input_view::InputRoot,
    input_ledger: Arc<std::sync::atomic::AtomicUsize>,
    staging_ledger: Arc<std::sync::atomic::AtomicUsize>,
    staging_lifecycle: u64,
    staging: HashMap<RenderHandle, publication::StagingEpoch>,
    next_staging_epoch: u64,
}

impl Default for VoxelScene {
    fn default() -> Self {
        Self {
            instances: Scene::default(),
            progressive_loading: false,
            loading_mode: LoadingMode::default(),
            cpu_budget_bytes: 512 * 1024 * 1024,
            active_cpu_bytes: 0,
            empty_cpu_bytes: 0,
            metadata_limits: SceneMetadataLimits::default(),
            geometries: HashMap::new(),
            next_geometry: 0,
            build_config: BuildConfig::default(),
            committed_cells: publication::EntityCellMap::new(),
            loaded_empty_cells: publication::EntityCellMap::new(),
            page_watermarks: publication::EntityCellMap::new(),
            input_roots: HashMap::new(),
            empty_input_root: input_view::InputRoot::default(),
            input_ledger: Arc::default(),
            staging_ledger: Arc::default(),
            staging_lifecycle: 0,
            staging: HashMap::new(),
            next_staging_epoch: 0,
        }
    }
}

impl VoxelScene {
    pub fn build_cells(
        &mut self,
        inputs: &CellInputBatch,
    ) -> Result<CellArtifactBatch, VoxelSceneError> {
        self.validate_cell_target(
            inputs.entity(),
            inputs.revision(),
            inputs.config(),
            inputs.baseline(),
        )?;
        self.instances.record_build(inputs.entity())?;
        build_cell_artifacts(inputs)
    }

    fn validate_cell_target(
        &self,
        entity: RenderHandle,
        revision: u64,
        config: BuildConfig,
        expected_baseline: Option<ContentBaseline>,
    ) -> Result<(), VoxelSceneError> {
        let instance = self.instances.get(entity)?;
        if config != self.build_config {
            return Err(VoxelSceneError::ConfigurationMismatch);
        }
        if instance.revision != revision {
            return Err(SceneError::RevisionRegression.into());
        }
        let active = instance
            .geometry
            .and_then(|handle| self.geometries.get(&handle));
        let baseline = active.map(|geometry| ContentBaseline {
            entity: geometry.entity,
            revision: geometry.revision,
            config: geometry.config,
        });
        if baseline != expected_baseline {
            return Err(VoxelSceneError::BaselineMismatch);
        }
        Ok(())
    }

    /// Strict synchronous adapter validation, not D2.5 compatibility coordination.
    pub fn accept_cells(&self, batch: &CellArtifactBatch) -> Result<(), VoxelSceneError> {
        self.validate_cell_target(batch.entity, batch.revision, batch.config, batch.baseline)?;
        Ok(())
    }

    pub fn publish_cells(
        &mut self,
        batch: CellArtifactBatch,
    ) -> Result<GeometryHandle, VoxelSceneError> {
        self.accept_cells(&batch)?;
        self.apply_cell_delta(batch.entity, batch.revision, batch.config, batch.artifacts)
    }

    pub fn build(&mut self, request: &ContentRequest) -> Result<EntityGeometry, VoxelSceneError> {
        let instance = self.instances.get(request.entity)?;
        if request.inputs.config() != self.build_config {
            return Err(VoxelSceneError::ConfigurationMismatch);
        }
        if instance.revision != request.revision {
            return Err(SceneError::RevisionRegression.into());
        }
        self.instances.record_build(request.entity)?;
        build_content(request)
    }

    pub fn register(
        &mut self,
        identity: LogicalEntityId,
        pose: RigidPose,
    ) -> Result<RenderHandle, VoxelSceneError> {
        Ok(self.instances.register(identity, pose)?)
    }
    pub fn content_request(
        &mut self,
        entity: RenderHandle,
        snapshot: Arc<ModelVersion>,
    ) -> Result<Option<ContentRequest>, VoxelSceneError> {
        let revision = snapshot.version();
        self.instances.update_content(entity, revision)?;
        let active = self
            .instances
            .get(entity)?
            .geometry
            .and_then(|handle| self.geometries.get(&handle));
        if active.is_some_and(|geometry| {
            geometry.revision == revision && geometry.config == self.build_config
        }) {
            return Ok(None);
        }
        let mut cells = active.map_or_else(Vec::new, |geometry| {
            geometry.cells.iter().map(|cell| cell.cell).collect()
        });
        let reason = match active {
            None => FullInvalidationReason::Initial,
            Some(geometry) if geometry.config != self.build_config => {
                FullInvalidationReason::ConfigurationChanged
            }
            Some(_) => FullInvalidationReason::HistoryMissing,
        };
        snapshot.for_each_block(|coordinate, _| cells.push(CellCoord(coordinate)));
        cells.sort_by_key(|coordinate| coordinate.0.to_array());
        cells.dedup();
        Ok(Some(ContentRequest {
            entity,
            revision,
            inputs: CellInputBatch::from_snapshot(
                entity,
                snapshot,
                &cells,
                self.build_config,
                CellInvalidation::Full(reason),
            ),
            cells,
        }))
    }
    pub fn build_config(&self) -> BuildConfig {
        self.build_config
    }

    pub(crate) fn render_config_epoch(&self) -> u64 {
        self.staging_lifecycle
    }

    pub fn set_build_config(&mut self, config: BuildConfig) -> Result<(), VoxelSceneError> {
        config.validate()?;
        if self.build_config != config {
            self.staging_lifecycle = self
                .staging_lifecycle
                .checked_add(1)
                .ok_or(VoxelSceneError::GeometryCapacity)?;
        }
        self.build_config = config;
        Ok(())
    }

    pub fn cell_input_batch(
        &mut self,
        entity: RenderHandle,
        model: &voxel::VoxelModel,
    ) -> Result<CellInputBatch, VoxelSceneError> {
        self.cell_input_batch_bounded(entity, model, 512)
    }

    pub fn cell_input_batch_bounded(
        &mut self,
        entity: RenderHandle,
        model: &voxel::VoxelModel,
        limit: usize,
    ) -> Result<CellInputBatch, VoxelSceneError> {
        self.instances.update_content(entity, model.version())?;
        let active = self
            .instances
            .get(entity)?
            .geometry
            .and_then(|handle| self.geometries.get(&handle));
        let baseline = active.map(|geometry| ContentBaseline {
            entity,
            revision: geometry.revision,
            config: geometry.config,
        });
        CellInputBatch::capture_bounded(
            entity,
            model,
            baseline,
            active
                .into_iter()
                .flat_map(|geometry| geometry.cells.iter().map(|cell| cell.cell))
                .chain(
                    self.committed_cells
                        .entity_iter(entity)
                        .map(|(&(_, cell), _)| cell),
                ),
            self.build_config,
            limit,
        )
    }

    pub fn cell_edit_input(
        &mut self,
        entity: RenderHandle,
        model: &voxel::VoxelModel,
        source_revision: u64,
        limit: usize,
    ) -> Result<CellInputBatch, VoxelSceneError> {
        self.instances.update_content(entity, model.version())?;
        CellInputBatch::capture_edit(
            entity,
            model,
            source_revision,
            self.build_config,
            limit,
            |cell| {
                self.active_cell(entity, cell)
                    .map(|artifact| (artifact.boundary().clone(), artifact.identity().config))
            },
            self.is_progressive_loading(),
        )
    }

    pub fn cell_input_page(
        &mut self,
        entity: RenderHandle,
        model: &voxel::VoxelModel,
        cursor: Option<CellInvalidationCursor>,
        limit: usize,
    ) -> Result<CellInputBatch, VoxelSceneError> {
        self.instances.update_content(entity, model.version())?;
        let active = self
            .instances
            .get(entity)?
            .geometry
            .and_then(|handle| self.geometry(handle));
        let baseline = active.map(|geometry| ContentBaseline {
            entity,
            revision: geometry.revision,
            config: geometry.config,
        });
        let mut cursor = cursor
            .filter(|cursor| cursor.matches(entity, model.version(), self.build_config))
            .unwrap_or_else(|| {
                CellInvalidationCursor::new(entity, model, baseline, self.build_config)
            });
        cursor.refresh(model);
        CellInputBatch::capture_page(
            model,
            cursor,
            active
                .into_iter()
                .flat_map(|geometry| geometry.cells.iter().map(|cell| cell.cell))
                .chain(
                    self.committed_cells
                        .entity_iter(entity)
                        .map(|(&(_, cell), _)| cell),
                )
                .chain(
                    self.page_watermarks
                        .entity_iter(entity)
                        .map(|(&(_, cell), _)| cell),
                ),
            limit,
            |cell| {
                self.active_cell(entity, cell)
                    .map(|artifact| (artifact.boundary().clone(), artifact.identity().config))
            },
            |cell| {
                self.page_watermarks
                    .get(&(entity, cell))
                    .is_some_and(|stamp| {
                        stamp.revision >= model.version() && stamp.config == self.build_config
                    })
            },
            self.is_progressive_loading(),
        )
    }

    /// D1 whole-entity adapter. D2 consumers should use `cell_input_batch` directly.
    pub fn content_request_from_model(
        &mut self,
        entity: RenderHandle,
        model: &voxel::VoxelModel,
    ) -> Result<Option<ContentRequest>, VoxelSceneError> {
        let mut request = self.content_request(entity, model.snapshot())?;
        if let Some(request) = &mut request {
            request.inputs = self.cell_input_batch(entity, model)?;
        }
        Ok(request)
    }

    /// D1 full-entity adapter; every Cell must be from this exact revision/config.
    /// Incremental callers must use `publish_cells` to preserve unaffected Cells.
    pub fn publish(&mut self, geometry: EntityGeometry) -> Result<GeometryHandle, VoxelSceneError> {
        let mut cells = std::collections::HashSet::new();
        let mut bounds: Option<Bounds> = None;
        for artifact in &geometry.cells {
            let identity = artifact.identity();
            if identity.entity != geometry.entity
                || identity.revision != geometry.revision
                || identity.config != geometry.config
                || !cells.insert(identity.cell)
            {
                return Err(VoxelSceneError::InvalidArtifact);
            }
            let local = artifact.bounds().ok_or(VoxelSceneError::InvalidArtifact)?;
            let origin = identity.cell.origin_meters();
            let entity_bounds = Bounds::new(local.min + origin, local.max + origin)?;
            bounds = Some(bounds.map_or(entity_bounds, |existing| existing.union(entity_bounds)));
        }
        if bounds != geometry.bounds {
            return Err(VoxelSceneError::InvalidArtifact);
        }
        self.publish_geometry(geometry)
    }

    fn publish_geometry(
        &mut self,
        geometry: EntityGeometry,
    ) -> Result<GeometryHandle, VoxelSceneError> {
        let instance = self.instances.get(geometry.entity)?;
        if geometry.config != self.build_config {
            return Err(VoxelSceneError::ConfigurationMismatch);
        }
        if instance.revision != geometry.revision {
            return Err(SceneError::RevisionRegression.into());
        }
        self.install_geometry(geometry)
    }

    fn install_geometry(
        &mut self,
        geometry: EntityGeometry,
    ) -> Result<GeometryHandle, VoxelSceneError> {
        let instance = self.instances.get(geometry.entity)?;
        let old = instance.geometry;
        let old_bytes = old
            .and_then(|handle| self.geometry(handle))
            .map_or(0, |g| g.cells.owned_capacity_bytes());
        let required = self
            .cpu_owned_bytes()
            .saturating_sub(old_bytes)
            .saturating_add(geometry.cells.owned_capacity_bytes());
        self.check_cpu_budget(required)?;
        let input_root = self.input_geometry_root(&geometry)?;
        // The root lease is already charged; admit geometry plus that lease.
        self.check_cpu_budget(
            self.cpu_owned_bytes()
                .saturating_sub(old_bytes)
                .saturating_add(geometry.cells.owned_capacity_bytes())
                .saturating_add(self.input_outer_growth(geometry.entity)),
        )?;
        let generation = self
            .next_geometry
            .checked_add(1)
            .ok_or(VoxelSceneError::GeometryCapacity)?;
        let handle = GeometryHandle {
            slot: geometry.entity.slot,
            generation,
        };
        self.instances.publish_geometry(
            geometry.entity,
            instance.revision,
            Some(handle),
            geometry.bounds,
        )?;
        self.next_geometry = generation;
        self.active_cpu_bytes =
            self.active_cpu_bytes - old_bytes + geometry.cells.owned_capacity_bytes();
        self.input_roots.insert(geometry.entity, input_root);
        self.geometries.insert(handle, geometry);
        if let Some(old) = old {
            self.geometries.remove(&old);
        }
        Ok(handle)
    }
    pub fn geometry(&self, handle: GeometryHandle) -> Option<&EntityGeometry> {
        self.geometries.get(&handle)
    }
    /// Explicitly BLOCKING removal adapter. Interactive hosts should detach
    /// with `remove_work` and execute its retirement on their worker runtime.
    pub fn remove(&mut self, entity: RenderHandle) -> Result<(), VoxelSceneError> {
        self.remove_work(entity)?.run();
        Ok(())
    }
    pub fn visible_cells(
        &self,
        entity: RenderHandle,
        camera: DVec3,
        view_projection: DMat4,
    ) -> Result<Vec<usize>, VoxelSceneError> {
        let instance = self.instances.get(entity)?;
        let Some(handle) = instance.geometry else {
            return Ok(Vec::new());
        };
        let geometry = &self.geometries[&handle];
        let relative_pose = RigidPose::new(
            instance.pose.translation() - camera,
            instance.pose.rotation(),
        )?;
        let frustum = Frustum::from_view_projection(view_projection);
        if !geometry
            .bounds
            .is_some_and(|bounds| frustum.intersects(bounds.transformed(relative_pose)))
        {
            return Ok(Vec::new());
        }
        Ok(geometry
            .cells
            .iter()
            .enumerate()
            .filter_map(|(index, cell)| {
                let cell_pose = RigidPose::new(
                    relative_pose.transform_point(cell.cell.origin_meters()),
                    relative_pose.rotation(),
                )
                .expect("finite Cell pose");
                frustum
                    .intersects(cell.local_bounds.transformed(cell_pose))
                    .then_some(index)
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DQuat;
    use voxel::{Symbol, VoxelModel};

    #[test]
    fn configuration_and_generation_changes_reject_frozen_old_results() {
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        edit.set(IVec3::splat(5), Symbol::new(1, 1)).unwrap();
        edit.publish();
        let mut scene = VoxelScene::default();
        let entity = scene
            .register(LogicalEntityId(1), RigidPose::default())
            .unwrap();
        let initial = scene
            .content_request_from_model(entity, &model)
            .unwrap()
            .unwrap();
        let initial_revision = initial.revision;
        let geometry = scene.build(&initial).unwrap();
        scene.publish(geometry).unwrap();
        let stale = scene.build(&initial).unwrap();
        let config = BuildConfig {
            shape_revision: 1,
            ..BuildConfig::default()
        };
        scene.set_build_config(config).unwrap();
        assert!(matches!(
            scene.build(&initial),
            Err(VoxelSceneError::ConfigurationMismatch)
        ));
        assert!(matches!(
            scene.publish(stale),
            Err(VoxelSceneError::ConfigurationMismatch)
        ));
        let changed = scene
            .content_request_from_model(entity, &model)
            .unwrap()
            .unwrap();
        assert_eq!(changed.revision, initial_revision);
        assert_eq!(
            changed.inputs.invalidation(),
            &CellInvalidation::Full(FullInvalidationReason::ConfigurationChanged)
        );
        let geometry = scene.build(&changed).unwrap();
        scene.publish(geometry).unwrap();
        assert!(
            scene
                .content_request_from_model(entity, &model)
                .unwrap()
                .is_none()
        );
        scene.remove(entity).unwrap();
        let replacement = scene
            .register(LogicalEntityId(1), RigidPose::default())
            .unwrap();
        assert_eq!(replacement.slot, entity.slot);
        assert_ne!(replacement.generation, entity.generation);
        assert!(scene.build(&changed).is_err());
        assert!(scene.publish(build_content(&changed).unwrap()).is_err());
        let batch = scene.cell_input_batch(replacement, &model).unwrap();
        assert_eq!(
            batch.inputs().next().unwrap().dependencies().entity,
            replacement
        );
    }

    #[test]
    fn scale_negative_cells_and_motion_preserve_geometry() {
        assert_eq!(
            CellCoord::containing(IVec3::new(-1, -32, -33)).0,
            IVec3::new(-1, -1, -2)
        );
        assert_eq!(CellCoord(IVec3::ONE).origin_meters(), DVec3::splat(4.0));
        assert_eq!(GridVertex(DVec3::splat(0.5)).meters(), DVec3::splat(0.0625));
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        edit.set(IVec3::new(-1, 0, 0), Symbol::new(1, 2)).unwrap();
        edit.set(IVec3::new(0, 0, 0), Symbol::new(1, 2)).unwrap();
        edit.publish();
        let mut scene = VoxelScene::default();
        let entity = scene
            .register(LogicalEntityId(1), RigidPose::default())
            .unwrap();
        let request = scene
            .content_request(entity, model.snapshot())
            .unwrap()
            .unwrap();
        let geometry = scene.build(&request).unwrap();
        assert_eq!(geometry.cells.len(), 2);
        assert!(
            geometry
                .cells
                .iter()
                .all(|cell| cell.local_bounds.min.cmpge(DVec3::ZERO).all()
                    && cell.local_bounds.max.cmple(DVec3::splat(4.0)).all())
        );
        let bounds = geometry.bounds.unwrap();
        assert_eq!(bounds.min, DVec3::new(-0.125, 0.0, 0.0));
        assert_eq!(bounds.max, DVec3::new(0.125, 0.125, 0.125));
        let handle = scene.publish(geometry).unwrap();
        let original: Vec<_> = scene
            .geometry(handle)
            .unwrap()
            .cells
            .iter()
            .map(|cell| cell.rects.clone())
            .collect();
        for step in 0..120 {
            scene
                .instances
                .update_pose(
                    entity,
                    RigidPose::new(
                        DVec3::splat(1e9) + DVec3::X * step as f64,
                        DQuat::from_rotation_z(step as f64 * 0.01),
                    )
                    .unwrap(),
                )
                .unwrap();
            assert!(
                scene
                    .content_request(entity, model.snapshot())
                    .unwrap()
                    .is_none()
            );
        }
        assert_eq!(scene.instances.get(entity).unwrap().metrics.builds, 1);
        assert_eq!(
            scene
                .geometry(handle)
                .unwrap()
                .cells
                .iter()
                .map(|cell| cell.rects.clone())
                .collect::<Vec<_>>(),
            original
        );
        scene.remove(entity).unwrap();
        assert!(scene.geometry(handle).is_none());
        let replacement = scene
            .register(LogicalEntityId(1), RigidPose::default())
            .unwrap();
        assert_ne!(entity, replacement);
        assert!(scene.publish(build_content(&request).unwrap()).is_err());
    }

    #[test]
    fn overlapping_entities_keep_surfaces_and_empty_content_removes_bounds() {
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        edit.set(IVec3::ZERO, Symbol::new(1, 1)).unwrap();
        edit.publish();
        let mut scene = VoxelScene::default();
        for identity in 0..3 {
            let pose = RigidPose::new(
                if identity == 2 {
                    DVec3::X * METERS_PER_VOXEL
                } else {
                    DVec3::ZERO
                },
                DQuat::IDENTITY,
            )
            .unwrap();
            let entity = scene.register(LogicalEntityId(identity), pose).unwrap();
            let request = scene
                .content_request(entity, model.snapshot())
                .unwrap()
                .unwrap();
            let geometry = scene.build(&request).unwrap();
            assert_eq!(geometry.cells[0].rects.len(), 6);
            scene.publish(geometry).unwrap();
            assert_eq!(
                scene
                    .visible_cells(entity, DVec3::ZERO, DMat4::IDENTITY)
                    .unwrap(),
                vec![0]
            );
        }
        let entity = scene.instances.handle(LogicalEntityId(0)).unwrap();
        let mut edit = model.begin_edit();
        edit.set(IVec3::ZERO, Symbol::AIR).unwrap();
        edit.publish();
        let request = scene
            .content_request(entity, model.snapshot())
            .unwrap()
            .unwrap();
        let retry = scene
            .content_request(entity, model.snapshot())
            .unwrap()
            .unwrap();
        assert_eq!(retry.revision, request.revision);
        assert_eq!(retry.cells, request.cells);
        let geometry = scene.build(&request).unwrap();
        assert!(geometry.bounds.is_none());
        assert!(geometry.cells.is_empty());
        scene.publish(geometry).unwrap();
        assert!(scene.instances.get(entity).unwrap().world_bounds.is_none());
        assert!(
            scene
                .visible_cells(entity, DVec3::ZERO, DMat4::IDENTITY)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn content_replacement_keeps_identity_and_rejects_late_revision() {
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        edit.set(IVec3::ZERO, Symbol::new(1, 1)).unwrap();
        edit.publish();
        let mut scene = VoxelScene::default();
        let entity = scene
            .register(LogicalEntityId(1), RigidPose::default())
            .unwrap();
        let initial = scene
            .content_request(entity, model.snapshot())
            .unwrap()
            .unwrap();
        let geometry = scene.build(&initial).unwrap();
        let original_handle = scene.publish(geometry).unwrap();
        let late_result = scene.build(&initial).unwrap();
        let mut edit = model.begin_edit();
        edit.set(IVec3::new(32, 0, 0), Symbol::new(1, 2)).unwrap();
        edit.publish();
        let current = scene
            .content_request(entity, model.snapshot())
            .unwrap()
            .unwrap();
        assert_eq!(
            current.cells,
            vec![CellCoord(IVec3::ZERO), CellCoord(IVec3::X)]
        );
        assert!(scene.publish(late_result).is_err());
        assert_eq!(
            scene.instances.get(entity).unwrap().geometry,
            Some(original_handle)
        );
        assert!(scene.geometry(original_handle).is_some());
        assert!(
            scene
                .content_request(entity, model.snapshot())
                .unwrap()
                .is_some()
        );
        let geometry = scene.build(&current).unwrap();
        let replacement = scene.publish(geometry).unwrap();
        assert_ne!(replacement, original_handle);
        assert!(scene.geometry(original_handle).is_none());
        assert_eq!(scene.instances.handle(LogicalEntityId(1)), Some(entity));
        assert_eq!(scene.instances.get(entity).unwrap().metrics.builds, 3);
        assert!(
            scene
                .content_request(entity, model.snapshot())
                .unwrap()
                .is_none()
        );
    }
}

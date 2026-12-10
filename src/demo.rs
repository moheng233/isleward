use bootstarp_render::scene::{LogicalEntityId, RenderHandle, RigidPose};
use glam::{DMat4, DQuat, DVec3, IVec3};
use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
    time::{Duration, Instant},
};
use voxel::{Shape, Symbol, VoxelModel};
use voxel_render::scene::{
    BudgetBlocked, BudgetKind, BuildPriority, CellBatchTarget, CellBuildInput, CellCommitGroup,
    CellDemand, CellInputBatch, CellInvalidationCursor, CellTaskKey, CommitGroupId, FACE_OFFSETS,
    MeshArtifact, MeshScheduler, SchedulerLimits, VoxelScene, VoxelSceneError,
};

pub const DEFAULT_SEED: u32 = 0x5eed;
pub const TICK_SECONDS: f64 = 1.0 / 60.0;
pub const FOV_Y: f64 = 70.0 * std::f64::consts::PI / 180.0;
pub const NEAR_METERS: f64 = 0.025;
pub const FAR_METERS: f64 = 2048.0;
pub const CAMERA_SPEED_MPS: f64 = 4.0;

mod coordinator;
mod epoch;
mod foreground_trace;
mod foreground_worker;
pub mod island;
mod normal;

pub use foreground_trace::{
    ForegroundCellTrace, ForegroundEditTrace, ForegroundResultCounts, ForegroundStrategy,
    ForegroundWaveTrace,
};

fn checked_foreground_result_bytes(
    current: usize,
    additional: usize,
) -> Result<usize, VoxelSceneError> {
    current
        .checked_add(additional)
        .ok_or(VoxelSceneError::AllocationFailed)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuildDeadline {
    ThisFrame,
    Deferred,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadingPolicy {
    /// Publish compatible resident cells while the rest of the initial epoch loads.
    ProgressiveResident,
    /// Keep the entire exact boundary-connected initial group atomic. If it cannot
    /// fit the hard source/result/metadata budget, report BudgetBlocked.
    StrictAtomic,
}

#[derive(Clone, Copy, Debug)]
pub struct ForegroundLimits {
    pub cells: usize,
    pub snapshot_bytes: usize,
    pub scratch_bytes: usize,
    pub result_bytes: usize,
}

impl Default for ForegroundLimits {
    fn default() -> Self {
        Self {
            cells: 512,
            snapshot_bytes: 64 * 1024 * 1024,
            scratch_bytes: 4 * 1024 * 1024,
            result_bytes: 64 * 1024 * 1024,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct FrameBuildBudget {
    pub dispatches: usize,
    pub commit_groups: usize,
}

impl Default for FrameBuildBudget {
    fn default() -> Self {
        Self {
            dispatches: usize::MAX,
            commit_groups: usize::MAX,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct EntitySpec {
    pub size: IVec3,
    pub density_per_mille: u32,
    pub material: u8,
    pub shape: Shape,
    pub position_meters: DVec3,
    pub translation_amplitude: DVec3,
    pub angular_speed: f64,
}

pub fn scene_specs() -> Vec<EntitySpec> {
    vec![
        EntitySpec {
            size: IVec3::splat(8),
            density_per_mille: 1000,
            material: 1,
            shape: Shape::Full,
            position_meters: DVec3::new(-2.0, 0.0, 0.5),
            translation_amplitude: DVec3::new(0.5, 0.0, 0.0),
            angular_speed: 0.35,
        },
        EntitySpec {
            size: IVec3::new(40, 12, 8),
            density_per_mille: 1000,
            material: 2,
            shape: Shape::Full,
            position_meters: DVec3::new(1.0, 2.0, 1.0),
            translation_amplitude: DVec3::new(0.0, 0.0, 0.3),
            angular_speed: -0.2,
        },
        EntitySpec {
            size: IVec3::new(40, 12, 8),
            density_per_mille: 150,
            material: 5,
            shape: Shape::Full,
            position_meters: DVec3::new(1.0, -2.0, 1.0),
            translation_amplitude: DVec3::new(0.0, 0.4, 0.0),
            angular_speed: 0.3,
        },
        EntitySpec {
            size: IVec3::ONE,
            density_per_mille: 1000,
            material: 8,
            shape: Shape::RampUpYPos,
            position_meters: DVec3::new(-0.5, 0.0, 1.8),
            translation_amplitude: DVec3::new(0.0, 0.0, 0.15),
            angular_speed: 0.5,
        },
        EntitySpec {
            size: IVec3::splat(8),
            density_per_mille: 1000,
            material: 7,
            shape: Shape::Full,
            position_meters: DVec3::new(-1.0, 0.0, 0.5),
            translation_amplitude: DVec3::new(-0.5, 0.0, 0.0),
            angular_speed: -0.35,
        },
    ]
}

pub struct LogicEntity {
    pub identity: LogicalEntityId,
    pub model: VoxelModel,
    pub spec: EntitySpec,
    pub pose: RigidPose,
}

pub struct DemoWorld {
    pub entities: Vec<LogicEntity>,
    pub origin: DVec3,
    pub simulation_time: f64,
}

impl DemoWorld {
    pub fn new(seed: u32, origin: DVec3) -> Self {
        let mut random = seed;
        let entities = scene_specs()
            .into_iter()
            .enumerate()
            .map(|(index, spec)| {
                let mut model = VoxelModel::empty();
                let mut edit = model.begin_edit();
                let min = -(spec.size / 2);
                for z_coord in 0..spec.size.z {
                    for y_coord in 0..spec.size.y {
                        for x_coord in 0..spec.size.x {
                            random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                            if random % 1000 < spec.density_per_mille {
                                edit.set(
                                    min + IVec3::new(x_coord, y_coord, z_coord),
                                    Symbol::new(spec.shape as u8, spec.material),
                                )
                                .expect("fixed scene symbol palette fits");
                            }
                        }
                    }
                }
                edit.publish();
                LogicEntity {
                    identity: LogicalEntityId(index as u64 + 1),
                    model,
                    spec,
                    pose: RigidPose::new(origin + spec.position_meters, DQuat::IDENTITY)
                        .expect("finite scene pose"),
                }
            })
            .collect();
        Self {
            entities,
            origin,
            simulation_time: 0.0,
        }
    }

    pub fn evaluate(&mut self, simulation_time: f64) {
        assert!(simulation_time.is_finite() && simulation_time >= 0.0);
        self.simulation_time = simulation_time;
        for entity in &mut self.entities {
            let spec = entity.spec;
            entity.pose = RigidPose::new(
                self.origin
                    + spec.position_meters
                    + spec.translation_amplitude * simulation_time.sin(),
                DQuat::from_rotation_z(simulation_time * spec.angular_speed)
                    * DQuat::from_rotation_x((simulation_time * 0.4).sin() * 0.25),
            )
            .expect("finite scripted pose");
        }
    }
}

pub struct Demo {
    pub logic: DemoWorld,
    pub render: VoxelScene,
    pub handles: Vec<RenderHandle>,
    pub scheduler: MeshScheduler,
    pub tasks: bootstarp_tasks::TaskScheduler,
    pub foreground_limits: ForegroundLimits,
    pub frame_budget: FrameBuildBudget,
    pub budget_blocked: Option<BudgetBlocked>,
    /// Main-thread soft phase budgets; hard scheduler budgets are independent.
    pub phase_budget: PhaseBudget,
    pub metadata_limit: usize,
    extract_cursor: usize,
    pub host_stats: HostStats,
    extraction_blocked: Option<BudgetBlocked>,
    pending: HashMap<RenderHandle, PendingBuild>,
    staging: HashMap<RenderHandle, voxel_render::scene::StagingEpochId>,
    prefetch: HashMap<RenderHandle, PendingBuild>,
    retiring: Vec<PendingBuild>,
    epochs: HashMap<RenderHandle, epoch::Epoch>,
    epoch_retiring: Vec<epoch::Retirement>,
    epoch_lease_limit: usize,
    normal: Vec<normal::Discovery>,
    normal_cancelling: Vec<normal::Discovery>,
    normal_retiring: Vec<normal::NormalRetirement>,
    normal_lease_limit: usize,
    normal_wait: HashMap<RenderHandle, normal::Waiting>,
    #[cfg(test)]
    normal_trace: Arc<std::sync::Mutex<Vec<(&'static str, std::thread::ThreadId)>>>,
    building_bytes: usize,
    building_limit: usize,
    frozen_bytes: usize,
    frozen_limit: usize,
    next_group: u64,
    clock: u64,
    pub publication: PublicationStats,
}

/// The soft budget applies between independently resumable primitives. A first
/// primitive may overrun a nonzero phase budget; overruns are reported explicitly.
#[derive(Clone, Copy, Debug)]
pub struct PhaseBudget {
    pub extraction: Duration,
    pub reception: Duration,
    pub publication: Duration,
}
impl Default for PhaseBudget {
    fn default() -> Self {
        Self {
            extraction: Duration::from_millis(2),
            reception: Duration::from_millis(2),
            publication: Duration::from_millis(2),
        }
    }
}
#[derive(Clone, Copy, Debug, Default)]
pub struct HostStats {
    pub captures: u64,
    pub stable_skips: u64,
    pub pending_skips: u64,
    pub extraction_nanoseconds: u128,
    pub reception_nanoseconds: u128,
    pub publication_nanoseconds: u128,
    pub indivisible_overruns: u64,
}
/// Requested allocation/count limits; unmeasured model leases are NOT RSS bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostBudgetLimits {
    pub frozen_bytes: usize,
    pub building_bytes: usize,
    pub metadata_bytes: usize,
    pub discovery_metadata_bytes: usize,
    pub discovery_model_leases: Option<usize>,
    pub epoch_model_leases: usize,
    pub model_lease_bytes: Option<usize>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct DemoDiagnostics {
    pub pending_builds: usize,
    pub waiting_groups: usize,
    pub missing_members: usize,
    pub building_bytes: usize,
    pub frozen_bytes: usize,
    pub extraction_blocked: Option<BudgetBlocked>,
    pub preparing_pages: usize,
    pub dependency_groups: usize,
    pub ready_publication_groups: usize,
    pub oldest_batch_ticks: u64,
    pub oldest_waiting_ticks: u64,
    pub oldest_discovering_ticks: u64,
    pub oldest_retiring_ticks: u64,
    /// Total demand age, including queue/discovery/preparation/retirement.
    pub oldest_demand_wait: Duration,
    pub queued_cells: usize,
    pub prepared_cells: usize,
    pub in_flight_cells: usize,
    pub scheduler_result_slots: usize,
    pub prefetched_pages: usize,
    pub retiring_pages: usize,
    pub blocked_groups: usize,
    pub blocked: Option<BudgetBlocked>,
    pub epoch_leases: usize,
    pub epoch_discovering: usize,
    pub epoch_preparing: usize,
    pub epoch_ready: usize,
    pub epoch_retiring: usize,
    pub epoch_queued_work: usize,
    pub epoch_runtime_tasks: usize,
    pub staging_inflight_bytes: usize,
    pub source_lease_bytes: Option<usize>,
    pub discovery_leases: usize,
    pub discovery_waiting: usize,
    pub discovery_retiring: usize,
    pub discovery_reserved_bytes: usize,
    pub discovery_queued_work: usize,
    pub discovery_runtime_tasks: usize,
}

struct PendingBuild {
    target: CellBatchTarget,
    inputs: Vec<CellBuildInput>,
    artifacts: Vec<Option<Arc<MeshArtifact>>>,
    blocked: Vec<Option<BudgetBlocked>>,
    continuation: Option<CellInvalidationCursor>,
    groups: Vec<PendingGroup>,
    member_group: Vec<usize>,
    preparation: Option<coordinator::Preparation>,
    preparing: Option<
        bootstarp_tasks::TaskHandle<
            Result<Option<Vec<coordinator::PreparedGroup>>, VoxelSceneError>,
        >,
    >,
    frozen_bytes: usize,
    created_tick: u64,
    created: Instant,
    next: bool,
    started: bool,
}

struct PendingGroup {
    id: CommitGroupId,
    members: Vec<usize>,
    wait_for: Vec<usize>,
    created_tick: u64,
    created: Instant,
    timed_out: bool,
    published: bool,
    verifying: Option<bootstarp_tasks::TaskHandle<Result<CellCommitGroup, VoxelSceneError>>>,
    verified: Option<CellCommitGroup>,
    verification_bytes: usize,
    required_result_bytes: usize,
}

#[derive(Default)]
pub struct PublicationStats {
    pub committed_groups: u64,
    pub rejected_results: u64,
    pub rejected_groups: u64,
    pub timeout_promotions: u64,
    pub max_wait_ticks: u64,
    pub rejected_boundary: u64,
    pub rejected_content: u64,
    pub rejected_configuration: u64,
    pub rejected_revision: u64,
    pub rejected_lifecycle: u64,
}

impl PublicationStats {
    fn reject(&mut self, error: &VoxelSceneError) {
        match error {
            VoxelSceneError::IncompatibleBoundary => self.rejected_boundary += 1,
            VoxelSceneError::IncompatibleContent => self.rejected_content += 1,
            VoxelSceneError::ConfigurationMismatch => self.rejected_configuration += 1,
            VoxelSceneError::Scene(bootstarp_render::scene::SceneError::RevisionRegression) => {
                self.rejected_revision += 1
            }
            _ => self.rejected_lifecycle += 1,
        }
    }
}

impl PendingBuild {
    fn published(&self, index: usize) -> bool {
        self.member_group
            .get(index)
            .is_some_and(|&group| self.groups[group].published)
    }
}

impl Demo {
    pub fn new(seed: u32, origin: DVec3) -> Result<Self, VoxelSceneError> {
        Self::from_world(DemoWorld::new(seed, origin))
    }

    pub fn new_island(seed: u32, origin: DVec3) -> Result<Self, VoxelSceneError> {
        Self::from_island_world(island::world(seed, origin))
    }

    pub fn from_island_world(world: DemoWorld) -> Result<Self, VoxelSceneError> {
        let mut demo = Self::from_world(world)?;
        demo.render.progressive_loading = true;
        demo.render.metadata_limits = voxel_render::scene::SceneMetadataLimits {
            cells_per_entity: 65_536,
            page_watermarks: 65_536,
            empty_cells: 65_536,
        };
        Ok(demo)
    }

    fn from_world(logic: DemoWorld) -> Result<Self, VoxelSceneError> {
        let mut render = VoxelScene::default();
        render.progressive_loading = true;
        let tasks = bootstarp_tasks::TaskScheduler::new(Default::default())
            .map_err(VoxelSceneError::Encoding)?;
        let handles = logic
            .entities
            .iter()
            .map(|entity| render.register(entity.identity, entity.pose))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            logic,
            render,
            handles,
            scheduler: MeshScheduler::new(SchedulerLimits::default(), tasks.executor()),
            tasks,
            foreground_limits: ForegroundLimits::default(),
            frame_budget: FrameBuildBudget::default(),
            budget_blocked: None,
            phase_budget: PhaseBudget::default(),
            metadata_limit: 8 * 1024 * 1024,
            extract_cursor: 0,
            host_stats: HostStats::default(),
            extraction_blocked: None,
            pending: HashMap::new(),
            staging: HashMap::new(),
            prefetch: HashMap::new(),
            retiring: Vec::new(),
            epochs: HashMap::new(),
            epoch_retiring: Vec::new(),
            epoch_lease_limit: 8,
            normal: Vec::new(),
            normal_cancelling: Vec::new(),
            normal_retiring: Vec::new(),
            normal_lease_limit: 1,
            normal_wait: HashMap::new(),
            #[cfg(test)]
            normal_trace: Arc::default(),
            building_bytes: 0,
            building_limit: 64 * 1024 * 1024,
            frozen_bytes: 0,
            frozen_limit: 64 * 1024 * 1024,
            next_group: 0,
            clock: 0,
            publication: PublicationStats::default(),
        })
    }

    pub fn set_loading_policy(&mut self, policy: LoadingPolicy) {
        self.render.progressive_loading = policy == LoadingPolicy::ProgressiveResident;
        self.render.loading_mode = if policy == LoadingPolicy::ProgressiveResident {
            voxel_render::scene::LoadingMode::Progressive
        } else {
            voxel_render::scene::LoadingMode::ClosedGroups
        };
    }

    fn page_limit(&self) -> usize {
        if self.render.is_progressive_loading() {
            self.foreground_limits.cells.min(32)
        } else {
            self.foreground_limits.cells
        }
    }

    pub fn loading_policy(&self) -> LoadingPolicy {
        if self.render.is_progressive_loading() {
            LoadingPolicy::ProgressiveResident
        } else {
            LoadingPolicy::StrictAtomic
        }
    }

    /// Explicit blocking compatibility capture; normal GUI uses extract_with_camera.
    pub fn extract(&mut self) -> Result<Vec<CellInputBatch>, VoxelSceneError> {
        self.extract_blocking_with_camera(None)
    }

    /// Observe and submit only: discovery, closure, sorting and freezing run on Background.
    pub fn extract_with_camera(
        &mut self,
        camera: Option<&Camera>,
    ) -> Result<Vec<CellInputBatch>, VoxelSceneError> {
        let started = Instant::now();
        self.extraction_blocked = None;
        self.pump_epochs()?;
        self.pump_normal(false)?;
        for index in 0..self.handles.len().min(self.logic.entities.len()) {
            let handle = self.handles[index];
            let pose = self.logic.entities[index].pose;
            let revision = self.logic.entities[index].model.version();
            if self.render.instances.get(handle).is_err() {
                continue;
            }
            self.render.instances.update_pose(handle, pose)?;
            self.render.instances.update_content(handle, revision)?;
            if self
                .pending
                .get(&handle)
                .is_some_and(|p| p.target.config != self.render.build_config())
            {
                self.withdraw(handle);
            }
            if let Some(pending) = self.pending.get_mut(&handle) {
                pending.next |=
                    pending.target.revision != self.logic.entities[index].model.version();
                self.host_stats.pending_skips += 1;
                continue;
            }
            if self.normal.iter().any(|d| d.entity == handle) {
                self.host_stats.pending_skips += 1;
                continue;
            }
            let geometry = self
                .render
                .instances
                .get(handle)?
                .geometry
                .and_then(|id| self.render.geometry(id));
            if geometry
                .is_some_and(|g| g.revision == revision && g.config == self.render.build_config())
            {
                self.normal_wait.remove(&handle);
                self.host_stats.stable_skips += 1;
                continue;
            }
            if geometry.is_some_and(|g| g.config != self.render.build_config()) {
                if !self.staging.contains_key(&handle) {
                    self.begin_host_epoch(handle, index)?;
                }
                continue;
            }
            if !self.staging.contains_key(&handle) {
                let (cursor, prefetch) = self
                    .normal_wait
                    .get(&handle)
                    .map(|w| (w.cursor.clone(), w.prefetch))
                    .unwrap_or((None, false));
                self.start_normal(index, cursor, camera, prefetch)?;
            }
        }
        let elapsed = started.elapsed();
        self.host_stats.extraction_nanoseconds += elapsed.as_nanos();
        if elapsed > self.phase_budget.extraction {
            self.host_stats.indivisible_overruns += 1;
        }
        Ok(Vec::new())
    }

    fn extract_blocking_with_camera(
        &mut self,
        camera: Option<&Camera>,
    ) -> Result<Vec<CellInputBatch>, VoxelSceneError> {
        self.pump_normal(true)?;
        let started = Instant::now();
        self.extraction_blocked = None;
        self.budget_blocked = None;
        self.pump_epochs()?;
        let entity_bytes = self
            .handles
            .len()
            .saturating_mul(size_of::<RenderHandle>() + size_of::<usize>());
        if entity_bytes > self.metadata_limit {
            let blocked = BudgetBlocked {
                kind: BudgetKind::Metadata,
                required: entity_bytes,
                limit: self.metadata_limit,
            };
            self.extraction_blocked = Some(blocked);
            return Err(VoxelSceneError::BudgetBlocked(blocked));
        }
        let mut requests = Vec::new();
        let count = self.handles.len().min(self.logic.entities.len());
        if count == 0 {
            return Ok(requests);
        }
        let mut extracted_cells = 0usize;
        // Pose/content observations are cheap and never suppressed by a pending page.
        for (entity, &handle) in self.logic.entities.iter().zip(&self.handles) {
            if self.render.instances.get(handle).is_err() {
                continue;
            }
            self.render.instances.update_pose(handle, entity.pose)?;
            self.render
                .instances
                .update_content(handle, entity.model.version())?;
        }
        let round_start = self.extract_cursor;
        for offset in 0..count {
            let index = (round_start + offset) % count;
            let handle = self.handles[index];
            let entity = &self.logic.entities[index];
            let Ok(instance) = self.render.instances.get(handle) else {
                continue;
            };
            if let Some(pending) = self.pending.get_mut(&handle)
                && pending.target.config == self.render.build_config()
            {
                pending.next |= pending.target.revision != entity.model.version();
                self.host_stats.pending_skips += 1;
                continue;
            }
            if instance
                .geometry
                .and_then(|id| self.render.geometry(id))
                .is_some_and(|geometry| {
                    geometry.revision == entity.model.version()
                        && geometry.config == self.render.build_config()
                })
            {
                self.host_stats.stable_skips += 1;
                continue;
            }
            if extracted_cells != 0 && started.elapsed() >= self.phase_budget.extraction {
                break;
            }
            if extracted_cells >= self.foreground_limits.cells {
                break;
            }
            let incompatible = instance
                .geometry
                .and_then(|id| self.render.geometry(id))
                .is_some_and(|geometry| geometry.config != self.render.build_config());
            if incompatible {
                if self
                    .pending
                    .get(&handle)
                    .is_some_and(|pending| pending.target.config != self.render.build_config())
                {
                    self.withdraw(handle);
                    if let Some(id) = self.staging.remove(&handle) {
                        let _ = id;
                        self.cancel_host_epoch(handle);
                    }
                }
                if !self.staging.contains_key(&handle) {
                    match self.begin_host_epoch(handle, index) {
                        Ok(()) => {}
                        Err(VoxelSceneError::BudgetBlocked(blocked)) => {
                            self.extraction_blocked = Some(blocked);
                            self.budget_blocked = Some(blocked);
                            continue;
                        }
                        Err(error) => return Err(error),
                    }
                }
            }
            let page = if let Some(&id) = self.staging.get(&handle) {
                let epoch = &self.epochs[&handle];
                if !epoch.ready {
                    continue;
                }
                self.render.staging_input_page(
                    id,
                    &epoch.model,
                    self.foreground_limits
                        .cells
                        .saturating_sub(extracted_cells)
                        .clamp(1, 32),
                )
            } else {
                let baseline = self
                    .render
                    .instances
                    .get(handle)?
                    .geometry
                    .and_then(|id| self.render.geometry(id))
                    .map(|geometry| voxel_render::scene::ContentBaseline {
                        entity: handle,
                        revision: geometry.revision,
                        config: geometry.config,
                    });
                let mut cursor = CellInvalidationCursor::new(
                    handle,
                    &self.logic.entities[index].model,
                    baseline,
                    self.render.build_config(),
                );
                cursor
                    .reprioritize(Self::cell_priority(camera, self.logic.entities[index].pose))?;
                self.render.cell_input_page(
                    handle,
                    &self.logic.entities[index].model,
                    Some(cursor),
                    self.page_limit()
                        .min(self.foreground_limits.cells - extracted_cells),
                )
            };
            let request = match page {
                Ok(request) => request,
                Err(VoxelSceneError::BudgetBlocked(blocked)) => {
                    self.budget_blocked = Some(blocked);
                    self.extraction_blocked = Some(blocked);
                    continue;
                }
                Err(error) => return Err(error),
            };
            self.host_stats.captures += 1;
            extracted_cells += request.cells().len();
            requests.push(request);
            self.extract_cursor = (index + 1) % count;
        }
        let elapsed = started.elapsed();
        self.host_stats.extraction_nanoseconds += elapsed.as_nanos();
        if elapsed > self.phase_budget.extraction {
            self.host_stats.indivisible_overruns += 1;
        }
        Ok(requests)
    }

    fn cell_priority(
        camera: Option<&Camera>,
        pose: RigidPose,
    ) -> Option<voxel_render::scene::CellPriority> {
        camera.map(|camera| {
            let local_meters = pose.rotation().conjugate() * (camera.position - pose.translation());
            let frustum = camera.view_projection().map(|vp| {
                let local_to_relative = DMat4::from_rotation_translation(
                    pose.rotation(),
                    pose.translation() - camera.position,
                );
                let rows = (vp * local_to_relative).transpose();
                [
                    rows.w_axis + rows.x_axis,
                    rows.w_axis - rows.x_axis,
                    rows.w_axis + rows.y_axis,
                    rows.w_axis - rows.y_axis,
                    rows.z_axis,
                    rows.w_axis - rows.z_axis,
                ]
                .map(|plane| plane.as_vec4())
            });
            voxel_render::scene::CellPriority {
                position: local_meters.as_vec3(),
                frustum,
            }
        })
    }

    pub fn host_budget_limits(&self) -> HostBudgetLimits {
        HostBudgetLimits {
            frozen_bytes: self.frozen_limit,
            building_bytes: self.building_limit,
            metadata_bytes: self.metadata_limit,
            discovery_metadata_bytes: 8 * 1024 * 1024,
            discovery_model_leases: Some(self.normal_lease_limit),
            epoch_model_leases: self.epoch_lease_limit,
            model_lease_bytes: None,
        }
    }

    pub fn diagnostics(&self) -> DemoDiagnostics {
        let stats = self.scheduler.stats();
        let mut diagnostics = DemoDiagnostics {
            pending_builds: self.pending.len() + self.prefetch.len(),
            building_bytes: self.building_bytes,
            frozen_bytes: self.frozen_bytes,
            extraction_blocked: self.extraction_blocked,
            queued_cells: stats.queued,
            prepared_cells: stats.prepared,
            in_flight_cells: stats.in_flight,
            scheduler_result_slots: stats.result_slots,
            prefetched_pages: self.prefetch.len(),
            retiring_pages: self.retiring.len(),
            blocked: self.budget_blocked,
            epoch_leases: self.epoch_lease_count(),
            epoch_discovering: self
                .epochs
                .values()
                .filter(|e| e.discovery.is_some() || e.discovered.is_some())
                .count(),
            epoch_preparing: self
                .epochs
                .values()
                .filter(|e| e.preparing.is_some())
                .count(),
            epoch_ready: self
                .epochs
                .values()
                .filter(|e| e.prepared.is_some())
                .count(),
            epoch_retiring: self.epoch_retiring.len(),
            epoch_queued_work: self
                .epoch_retiring
                .iter()
                .filter(|job| job.queued())
                .count()
                + self
                    .epochs
                    .values()
                    .map(|epoch| {
                        usize::from(epoch.discovery.as_ref().is_some_and(|job| job.queued()))
                            + usize::from(epoch.preparing.as_ref().is_some_and(|job| job.queued()))
                    })
                    .sum::<usize>(),
            epoch_runtime_tasks: self
                .epoch_retiring
                .iter()
                .filter(|job| job.submitted())
                .count()
                + self
                    .epochs
                    .values()
                    .map(|epoch| {
                        usize::from(epoch.discovery.as_ref().is_some_and(|job| job.submitted()))
                            + usize::from(
                                epoch.preparing.as_ref().is_some_and(|job| job.submitted()),
                            )
                    })
                    .sum::<usize>(),
            staging_inflight_bytes: self.render.staging_inflight_cpu_bytes(),
            source_lease_bytes: None,
            discovery_leases: self.normal.len()
                + self.normal_cancelling.len()
                + self.normal_retiring.len(),
            discovery_waiting: self.normal_wait.len(),
            discovery_queued_work: self
                .normal
                .iter()
                .chain(&self.normal_cancelling)
                .filter(|d| d.job.queued())
                .count()
                + self
                    .normal_retiring
                    .iter()
                    .filter(|d| d.job.queued())
                    .count(),
            discovery_runtime_tasks: self
                .normal
                .iter()
                .chain(&self.normal_cancelling)
                .filter(|d| d.job.submitted())
                .count()
                + self
                    .normal_retiring
                    .iter()
                    .filter(|d| d.job.submitted())
                    .count(),
            discovery_retiring: self.normal_cancelling.len() + self.normal_retiring.len(),
            discovery_reserved_bytes: self
                .normal
                .iter()
                .chain(&self.normal_cancelling)
                .map(|d| d.reserve)
                .sum::<usize>()
                + self
                    .normal_retiring
                    .iter()
                    .map(|d| d.reserve)
                    .sum::<usize>(),
            ..Default::default()
        };
        for waiting in self.normal_wait.values() {
            diagnostics.oldest_waiting_ticks = diagnostics
                .oldest_waiting_ticks
                .max(self.clock.saturating_sub(waiting.origin.0));
            diagnostics.oldest_demand_wait = diagnostics
                .oldest_demand_wait
                .max(waiting.origin.1.elapsed());
        }
        for origin in self
            .normal
            .iter()
            .map(|d| d.origin)
            .chain(self.epochs.values().map(|e| e.origin))
        {
            diagnostics.oldest_discovering_ticks = diagnostics
                .oldest_discovering_ticks
                .max(self.clock.saturating_sub(origin.0));
            diagnostics.oldest_demand_wait = diagnostics.oldest_demand_wait.max(origin.1.elapsed());
        }
        for origin in self
            .normal_cancelling
            .iter()
            .map(|d| d.origin)
            .chain(self.normal_retiring.iter().map(|d| d.origin))
            .chain(self.epoch_retiring.iter().map(|r| r.origin))
            .chain(self.retiring.iter().map(|p| (p.created_tick, p.created)))
        {
            diagnostics.oldest_retiring_ticks = diagnostics
                .oldest_retiring_ticks
                .max(self.clock.saturating_sub(origin.0));
            diagnostics.oldest_demand_wait = diagnostics.oldest_demand_wait.max(origin.1.elapsed());
        }
        for pending in self.pending.values().chain(self.prefetch.values()) {
            diagnostics.oldest_demand_wait = diagnostics
                .oldest_demand_wait
                .max(pending.created.elapsed());
            diagnostics.oldest_batch_ticks = diagnostics
                .oldest_batch_ticks
                .max(self.clock.saturating_sub(pending.created_tick));
            diagnostics.preparing_pages +=
                usize::from(pending.preparing.is_some() || pending.preparation.is_some());
            for group in pending.groups.iter().filter(|group| !group.published) {
                diagnostics.waiting_groups += 1;
                diagnostics.preparing_pages += usize::from(group.verifying.is_some());
                if !group.wait_for.is_empty() {
                    diagnostics.dependency_groups += 1;
                }
                diagnostics.blocked_groups +=
                    usize::from(group.required_result_bytes > self.building_limit);
                let missing = group
                    .members
                    .iter()
                    .filter(|&&i| pending.artifacts[i].is_none())
                    .count();
                diagnostics.missing_members += missing;
                if missing == 0 {
                    diagnostics.ready_publication_groups += 1;
                }
                diagnostics.oldest_batch_ticks = diagnostics
                    .oldest_batch_ticks
                    .max(self.clock.saturating_sub(group.created_tick));
            }
        }
        diagnostics
    }

    /// CPU content convergence, not completion of GPU upload/submission.
    pub fn is_converged(&self) -> bool {
        let stats = self.scheduler.stats();
        self.pending.is_empty()
            && self.prefetch.is_empty()
            && self.retiring.is_empty()
            && self.staging.is_empty()
            && self.epochs.is_empty()
            && self.epoch_retiring.is_empty()
            && self.normal.is_empty()
            && self.normal_cancelling.is_empty()
            && self.normal_retiring.is_empty()
            && self.normal_wait.is_empty()
            && self.frozen_bytes == 0
            && self.building_bytes == 0
            && self.render.staging_inflight_cpu_bytes() == 0
            && self.budget_blocked.is_none()
            && self.extraction_blocked.is_none()
            && stats.desired_cells == 0
            && stats.prepared == 0
            && stats.prepared_bytes == 0
            && stats.source_bytes == 0
            && stats.snapshot_bytes == 0
            && stats.scratch_bytes == 0
            && stats.dirty == 0
            && stats.queued == 0
            && stats.in_flight == 0
            && stats.result_slots == 0
            && stats.result_bytes == 0
            && self
                .handles
                .iter()
                .zip(&self.logic.entities)
                .all(|(&handle, entity)| {
                    self.render
                        .instances
                        .get(handle)
                        .ok()
                        .and_then(|instance| instance.geometry)
                        .and_then(|id| self.render.geometry(id))
                        .is_some_and(|geometry| {
                            geometry.revision == entity.model.version()
                                && geometry.config == self.render.build_config()
                        })
                })
    }

    pub fn build(&mut self, requests: &[CellInputBatch]) -> Result<(), VoxelSceneError> {
        self.schedule(requests)?;
        let mut deadline = Instant::now() + Duration::from_secs(60);
        let mut completed = self.scheduler.stats().completed;
        loop {
            self.pump_retiring();
            self.pump_normal(true)?;
            if self.pending.is_empty() {
                let remaining = self.extract()?;
                if remaining.is_empty() {
                    if self.retiring.is_empty()
                        && self.epochs.is_empty()
                        && self.epoch_retiring.is_empty()
                        && self.normal.is_empty()
                        && self.normal_cancelling.is_empty()
                        && self.normal_retiring.is_empty()
                    {
                        break;
                    } else {
                        if let Some(blocked) = self.budget_blocked {
                            return Err(VoxelSceneError::BudgetBlocked(blocked));
                        }
                        if Instant::now() > deadline {
                            return Err(VoxelSceneError::BuildTimeout);
                        }
                        std::thread::yield_now();
                        continue;
                    }
                }
                self.schedule(&remaining)?;
            }
            let phase_budget = self.phase_budget;
            self.phase_budget = PhaseBudget {
                extraction: Duration::MAX,
                reception: Duration::MAX,
                publication: Duration::MAX,
            };
            let tick_result = self.tick_builds_with_budget(
                None,
                FrameBuildBudget {
                    dispatches: usize::MAX,
                    commit_groups: usize::MAX,
                },
            );
            self.phase_budget = phase_budget;
            tick_result?;
            if let Some(blocked) = self.budget_blocked {
                return Err(VoxelSceneError::BudgetBlocked(blocked));
            }
            for pending in self.pending.values() {
                for (index, &cell) in pending.target.cells.iter().enumerate() {
                    let key = CellTaskKey {
                        entity: pending.target.entity,
                        cell,
                        lod: pending.target.config.lod,
                    };
                    if let Some(blocked) =
                        pending.blocked[index].or_else(|| self.scheduler.blocked(key))
                    {
                        let limits = self.scheduler.limits();
                        let absolute_limit = match blocked.kind {
                            BudgetKind::Metadata => limits.desired_cells,
                            BudgetKind::Snapshot => limits.snapshot_bytes,
                            BudgetKind::Scratch => limits.scratch_bytes,
                            BudgetKind::ResultBytes => limits.result_bytes,
                            BudgetKind::ResultSlots => limits.result_slots,
                            BudgetKind::Queue => limits.queued,
                            BudgetKind::GlobalTasks => blocked.limit,
                            BudgetKind::InFlight => limits.in_flight,
                        };
                        let oversized = matches!(
                            blocked.kind,
                            BudgetKind::Snapshot | BudgetKind::Scratch | BudgetKind::ResultBytes
                        ) && blocked.required > absolute_limit;
                        if oversized || absolute_limit == 0 {
                            return Err(VoxelSceneError::BudgetBlocked(blocked));
                        }
                    }
                    if let Some(failure) = self.scheduler.failure(key) {
                        return Err(VoxelSceneError::WorkerFailed(failure));
                    }
                }
            }
            let current_completed = self.scheduler.stats().completed;
            if current_completed != completed {
                completed = current_completed;
                deadline = Instant::now() + Duration::from_secs(60);
            }
            if Instant::now() > deadline {
                return Err(VoxelSceneError::BuildTimeout);
            }
            std::thread::yield_now();
        }
        if let Some(blocked) = self.extraction_blocked {
            return Err(VoxelSceneError::BudgetBlocked(blocked));
        }
        Ok(())
    }

    pub fn update_builds(
        &mut self,
        requests: &[CellInputBatch],
        camera: Option<&Camera>,
        deadline: BuildDeadline,
    ) -> Result<(), VoxelSceneError> {
        match deadline {
            BuildDeadline::ThisFrame => {
                self.pump_normal(true)?;
                if requests.is_empty() && self.epochs.is_empty() {
                    self.normal_foreground(camera)?;
                    let entities: Vec<_> = self.epochs.keys().copied().collect();
                    for entity in entities {
                        self.build_epoch_foreground(entity)?;
                    }
                    return Ok(());
                }
                if !self.epochs.is_empty() {
                    let entities: Vec<_> = self.epochs.keys().copied().collect();
                    for &entity in &entities {
                        self.build_epoch_foreground(entity)?;
                    }
                    for request in requests {
                        if !entities.contains(&request.entity()) {
                            self.build_foreground(std::slice::from_ref(request))?;
                        }
                    }
                    return Ok(());
                }
                if requests.is_empty() && !self.is_converged() {
                    let discovered = self.extract_with_camera(camera)?;
                    if !self.epochs.is_empty() {
                        let entities: Vec<_> = self.epochs.keys().copied().collect();
                        for entity in entities {
                            self.build_epoch_foreground(entity)?;
                        }
                    }
                    return self.build_foreground(&discovered);
                }
                if requests
                    .iter()
                    .any(|request| self.staging.contains_key(&request.entity()))
                {
                    self.build(requests)
                } else {
                    self.build_foreground(requests)
                }
            }
            BuildDeadline::Deferred => {
                let mut blocked = self.budget_blocked.take();
                match self.schedule(requests) {
                    Ok(()) => {}
                    Err(VoxelSceneError::BudgetBlocked(reason)) => blocked = Some(reason),
                    Err(error) => return Err(error),
                }
                match self.tick_builds(camera) {
                    Err(VoxelSceneError::BudgetBlocked(reason)) => {
                        self.budget_blocked = Some(reason);
                        Ok(())
                    }
                    Ok(()) => {
                        self.budget_blocked = self.budget_blocked.or(blocked);
                        Ok(())
                    }
                    Err(error) => Err(error),
                }
            }
        }
    }

    pub fn apply_edit(
        &mut self,
        entity: RenderHandle,
        source_revision: u64,
    ) -> Result<CellBatchTarget, VoxelSceneError> {
        self.apply_edit_with_strategy(entity, source_revision, ForegroundStrategy::Serial)
    }

    pub fn apply_edit_with_strategy(
        &mut self,
        entity: RenderHandle,
        source_revision: u64,
        strategy: ForegroundStrategy,
    ) -> Result<CellBatchTarget, VoxelSceneError> {
        self.apply_edit_inner(entity, source_revision, strategy, None)
    }

    pub fn apply_edit_profiled(
        &mut self,
        entity: RenderHandle,
        source_revision: u64,
        strategy: ForegroundStrategy,
    ) -> Result<(CellBatchTarget, ForegroundEditTrace), VoxelSceneError> {
        let started = Instant::now();
        let mut trace = ForegroundEditTrace::new(strategy);
        let target = self.apply_edit_inner(entity, source_revision, strategy, Some(&mut trace))?;
        trace.total = started.elapsed();
        Ok((target, trace))
    }

    fn apply_edit_inner(
        &mut self,
        entity: RenderHandle,
        source_revision: u64,
        strategy: ForegroundStrategy,
        mut trace: Option<&mut ForegroundEditTrace>,
    ) -> Result<CellBatchTarget, VoxelSceneError> {
        let index = self
            .handles
            .iter()
            .position(|&handle| handle == entity)
            .ok_or(VoxelSceneError::InvalidArtifact)?;
        let started = trace.is_some().then(Instant::now);
        let request = self.render.cell_edit_input(
            entity,
            &self.logic.entities[index].model,
            source_revision,
            self.foreground_limits.cells,
        )?;
        if let (Some(trace), Some(started)) = (trace.as_deref_mut(), started) {
            trace.cell_edit_input = started.elapsed();
        }
        let completed = CellBatchTarget::from(&request);
        self.build_foreground_request(&request, strategy, trace)?;
        Ok(completed)
    }

    fn build_foreground(&mut self, requests: &[CellInputBatch]) -> Result<(), VoxelSceneError> {
        for request in requests {
            self.build_foreground_request(request, ForegroundStrategy::Serial, None)?;
        }
        Ok(())
    }

    fn build_foreground_request(
        &mut self,
        request: &CellInputBatch,
        strategy: ForegroundStrategy,
        mut trace: Option<&mut ForegroundEditTrace>,
    ) -> Result<(), VoxelSceneError> {
        use voxel_render::scene::CellBuildPlan;

        if request.cells().is_empty() {
            return Ok(());
        }
        let check = |kind, required, limit| {
            if required > limit {
                Err(VoxelSceneError::BudgetBlocked(BudgetBlocked {
                    kind,
                    required,
                    limit,
                }))
            } else {
                Ok(())
            }
        };
        check(
            BudgetKind::Metadata,
            request.cells().len(),
            self.page_limit(),
        )?;
        let snapshot_bytes = request
            .cells()
            .len()
            .saturating_mul(CellBuildInput::local_retained_bytes());
        check(
            BudgetKind::Snapshot,
            snapshot_bytes,
            self.foreground_limits.snapshot_bytes,
        )?;
        let model_index = self
            .handles
            .iter()
            .position(|&handle| handle == request.entity())
            .ok_or(VoxelSceneError::InvalidArtifact)?;
        let source = self
            .epochs
            .get(&request.entity())
            .map_or(&self.logic.entities[model_index].model, |epoch| {
                &epoch.model
            });
        if request.revision() != source.version() {
            return Err(VoxelSceneError::SnapshotRevision);
        }
        self.render
            .instances
            .update_content(request.entity(), request.revision())?;
        let profiling = trace.is_some();
        let mut cell_traces = profiling.then(|| Vec::with_capacity(request.cells().len()));
        let started = profiling.then(Instant::now);
        let inputs: Vec<_> = request
            .inputs()
            .map(|input| {
                let started = profiling.then(Instant::now);
                let local = input.into_local();
                if let (Some(cells), Some(started)) = (&mut cell_traces, started) {
                    cells.push(ForegroundCellTrace::new(
                        local.dependencies().center.cell,
                        started.elapsed(),
                    ));
                }
                local
            })
            .collect();
        if let (Some(trace), Some(started)) = (trace.as_deref_mut(), started) {
            trace.snapshot_bytes_estimated = snapshot_bytes;
            trace.into_local = started.elapsed();
        }
        let started = profiling.then(Instant::now);
        let plans = inputs
            .iter()
            .enumerate()
            .map(|(index, input)| {
                let started = profiling.then(Instant::now);
                let plan = CellBuildPlan::for_input(input)?;
                if let (Some(cells), Some(started)) = (&mut cell_traces, started) {
                    cells[index].record_plan(&plan, started.elapsed());
                }
                Ok(plan)
            })
            .collect::<Result<Vec<_>, VoxelSceneError>>()?;
        if let (Some(trace), Some(started)) = (trace.as_deref_mut(), started) {
            trace.plan = started.elapsed();
        }
        let mut result_bytes = 0usize;
        for plan in &plans {
            check(
                BudgetKind::Scratch,
                plan.scratch_bytes,
                self.foreground_limits.scratch_bytes,
            )?;
            result_bytes = checked_foreground_result_bytes(result_bytes, plan.result_bytes)?;
        }
        check(
            BudgetKind::ResultBytes,
            result_bytes,
            self.foreground_limits.result_bytes,
        )?;
        if let Some(trace) = &mut trace {
            trace.result_bytes_estimated = result_bytes;
        }
        let artifacts = foreground_worker::build_artifacts(
            &self.tasks.executor(),
            &inputs,
            plans,
            strategy,
            self.foreground_limits.scratch_bytes,
            cell_traces,
            trace.as_deref_mut(),
        )?;
        self.next_group = self
            .next_group
            .checked_add(1)
            .ok_or(VoxelSceneError::GeometryCapacity)?;
        let target = CellBatchTarget::from(request);
        let started = profiling.then(Instant::now);
        let group = CellCommitGroup::from_frozen(
            CommitGroupId {
                entity: request.entity(),
                sequence: self.next_group,
            },
            target.clone(),
            artifacts,
            inputs.iter(),
        )?;
        if let (Some(trace), Some(started)) = (trace.as_deref_mut(), started) {
            trace.from_frozen = started.elapsed();
        }
        let publish_started = profiling.then(Instant::now);
        if let Some(epoch) = self.epochs.get(&request.entity()) {
            self.render
                .stage_commit_group(epoch.id, group, &epoch.model)?;
            let post_started = profiling.then(Instant::now);
            self.render.instances.record_build(request.entity())?;
            self.publication.committed_groups += 1;
            if let (Some(trace), Some(started), Some(post_started)) =
                (trace, publish_started, post_started)
            {
                trace.publish = post_started.duration_since(started);
                trace.post_publish = post_started.elapsed();
            }
            return Ok(());
        }
        self.render
            .publish_commit_group(group, &self.logic.entities[model_index].model)?;
        let post_started = profiling.then(Instant::now);
        self.render.instances.record_build(request.entity())?;
        self.publication.committed_groups += 1;
        let completes_pending = self.pending.get(&request.entity()).is_some_and(|pending| {
            pending.target.revision == request.revision()
                && pending.target.config == request.config()
                && pending
                    .target
                    .cells
                    .iter()
                    .all(|cell| request.cells().contains(cell))
                && pending
                    .continuation
                    .as_ref()
                    .is_none_or(|cursor| cursor.is_done())
        });
        if completes_pending {
            self.withdraw(request.entity());
        }
        if !self.pending.contains_key(&request.entity()) {
            if let Some(cursor) = request.continuation() {
                self.render.finish_input_page(&target, cursor)?;
                if !cursor.is_done() {
                    let next = self.render.cell_input_page(
                        request.entity(),
                        &self.logic.entities[model_index].model,
                        Some(cursor.clone()),
                        512,
                    )?;
                    self.schedule(&[next])?;
                }
            } else if request.baseline().is_some_and(|baseline| {
                self.render
                    .instances
                    .get(request.entity())
                    .ok()
                    .and_then(|instance| instance.geometry)
                    .and_then(|handle| self.render.geometry(handle))
                    .is_some_and(|geometry| geometry.revision == baseline.revision)
            }) {
                self.render.finish_cell_epoch(&target)?;
            }
        } else if let Some(pending) = self.pending.get_mut(&request.entity()) {
            pending.next |= pending.target.revision != request.revision();
        }
        if let (Some(trace), Some(started), Some(post_started)) =
            (trace, publish_started, post_started)
        {
            trace.published_at = Some(post_started);
            trace.publish = post_started.duration_since(started);
            trace.post_publish = post_started.elapsed();
        }
        Ok(())
    }

    pub fn schedule(&mut self, requests: &[CellInputBatch]) -> Result<(), VoxelSceneError> {
        for request in requests {
            if let Some(pending) = self.pending.get_mut(&request.entity())
                && pending.target.config == request.config()
            {
                pending.next |= pending.target.revision != request.revision();
                continue;
            }
            self.withdraw(request.entity());
            let pending = self.freeze_page(request)?;
            self.pending.insert(request.entity(), pending);
        }
        self.pump_preparation()?;
        Ok(())
    }

    fn freeze_page(&mut self, request: &CellInputBatch) -> Result<PendingBuild, VoxelSceneError> {
        // Freeze seven block leases per cell, never a dense page on the host.
        let mut inputs = Vec::new();
        let mut frozen_bytes = 0usize;
        for input in request.inputs() {
            let reserve = self
                .frozen_bytes
                .saturating_add(frozen_bytes)
                .saturating_add(CellBuildInput::frozen_retained_bytes_upper_bound());
            if reserve > self.frozen_limit {
                return Err(VoxelSceneError::BudgetBlocked(BudgetBlocked {
                    kind: BudgetKind::Snapshot,
                    required: reserve,
                    limit: self.frozen_limit,
                }));
            }
            let input = input.into_frozen();
            frozen_bytes += input.frozen_retained_bytes().unwrap_or(0);
            inputs.push(input);
        }
        let required = self.frozen_bytes.saturating_add(frozen_bytes);
        let total_cells = self
            .pending
            .values()
            .chain(self.prefetch.values())
            .chain(self.retiring.iter())
            .map(|pending| pending.inputs.len())
            .sum::<usize>()
            + inputs.len();
        // Explicit metadata bytes are separate from the whole discovery index.
        // Includes graph edges, stacks, groups, artifacts, inputs and active leases.
        let per_cell = size_of::<CellBuildInput>()
            + 6 * size_of::<usize>() * 4
            + size_of::<Option<Arc<MeshArtifact>>>()
            + 6 * size_of::<
                Option<(
                    voxel_render::scene::BoundarySamples,
                    voxel_render::scene::BuildConfig,
                )>,
            >()
            + 256;
        let metadata_required = total_cells.saturating_mul(per_cell);
        if metadata_required > self.metadata_limit || required > self.frozen_limit {
            return Err(VoxelSceneError::BudgetBlocked(BudgetBlocked {
                kind: if metadata_required > self.metadata_limit {
                    BudgetKind::Metadata
                } else {
                    BudgetKind::Snapshot
                },
                required: if metadata_required > self.metadata_limit {
                    metadata_required
                } else {
                    required
                },
                limit: if metadata_required > self.metadata_limit {
                    self.metadata_limit
                } else {
                    self.frozen_limit
                },
            }));
        }
        let target = CellBatchTarget::from(request);
        let boundary_bytes = target
            .cells
            .iter()
            .map(|cell| {
                FACE_OFFSETS
                    .iter()
                    .filter_map(|offset| {
                        self.render.active_cell(
                            target.entity,
                            voxel_render::scene::CellCoord(cell.0 + *offset),
                        )
                    })
                    .map(|artifact| artifact.boundary().owned_heap_bytes())
                    .sum::<usize>()
            })
            .sum::<usize>();
        let preparation_scratch = voxel_render::scene::BoundarySamples::MAX_BACKING_BYTES;
        let source_required = required
            .saturating_add(boundary_bytes)
            .saturating_add(preparation_scratch);
        if source_required > self.frozen_limit {
            return Err(VoxelSceneError::BudgetBlocked(BudgetBlocked {
                kind: BudgetKind::Snapshot,
                required: source_required,
                limit: self.frozen_limit,
            }));
        }
        frozen_bytes += boundary_bytes + preparation_scratch;
        let required = source_required;
        let active = target
            .cells
            .iter()
            .map(|cell| {
                std::array::from_fn(|face| {
                    self.render
                        .active_cell(
                            target.entity,
                            voxel_render::scene::CellCoord(cell.0 + FACE_OFFSETS[face]),
                        )
                        .map(|artifact| (artifact.boundary().clone(), artifact.identity().config))
                })
            })
            .collect();
        let preparation = coordinator::Preparation {
            inputs: inputs.clone(),
            active,
            progressive: self.render.is_progressive_loading(),
            independent: self.staging.contains_key(&target.entity),
        };
        self.frozen_bytes = required;
        let origin = self
            .epochs
            .get(&target.entity)
            .map(|e| e.origin)
            .unwrap_or((self.clock, Instant::now()));
        Ok(PendingBuild {
            artifacts: vec![None; target.cells.len()],
            blocked: vec![None; target.cells.len()],
            continuation: request.continuation().cloned(),
            target,
            inputs,
            groups: Vec::new(),
            member_group: Vec::new(),
            preparation: Some(preparation),
            preparing: None,
            frozen_bytes,
            created_tick: origin.0,
            created: origin.1,
            next: false,
            started: false,
        })
    }

    fn prefetch_pages(&mut self, camera: Option<&Camera>) -> Result<(), VoxelSceneError> {
        // Reserve at least half the source budget for current-page completion.
        // One next page per active entity, and the same explicit metadata budget.
        let started = Instant::now();
        let candidates: Vec<_> = self
            .pending
            .iter()
            .filter_map(|(&entity, pending)| {
                (!self.prefetch.contains_key(&entity) && !self.staging.contains_key(&entity))
                    .then(|| {
                        pending
                            .continuation
                            .as_ref()
                            .filter(|cursor| !cursor.is_done())
                            .cloned()
                            .map(|cursor| (entity, cursor))
                    })
                    .flatten()
            })
            .collect();
        for (entity, cursor) in candidates {
            if self.frozen_bytes >= self.frozen_limit / 2
                || started.elapsed() >= self.phase_budget.extraction
            {
                break;
            }
            if self.normal.iter().any(|d| d.entity == entity) {
                continue;
            }
            let Some(index) = self.handles.iter().position(|&h| h == entity) else {
                continue;
            };
            self.start_normal(index, Some(cursor), camera, true)?;
        }
        let elapsed = started.elapsed();
        self.host_stats.extraction_nanoseconds += elapsed.as_nanos();
        if elapsed > self.phase_budget.extraction {
            self.host_stats.indivisible_overruns += 1;
        }
        Ok(())
    }

    fn pump_preparation(&mut self) -> Result<(), VoxelSceneError> {
        self.pump_retiring();
        for pending in self.pending.values_mut().chain(self.prefetch.values_mut()) {
            if let Some(preparing) = &pending.preparing
                && let Some(groups) = preparing.try_take().map_err(VoxelSceneError::TaskFailed)?
            {
                pending.preparing = None;
                if let Some(groups) = groups? {
                    for group in groups {
                        self.next_group = self
                            .next_group
                            .checked_add(1)
                            .ok_or(VoxelSceneError::GeometryCapacity)?;
                        pending.groups.push(PendingGroup {
                            id: CommitGroupId {
                                entity: pending.target.entity,
                                sequence: self.next_group,
                            },
                            members: group.members,
                            wait_for: group.wait_for,
                            created_tick: pending.created_tick,
                            created: pending.created,
                            timed_out: false,
                            published: false,
                            verifying: None,
                            verified: None,
                            verification_bytes: 0,
                            required_result_bytes: group.required_result_bytes,
                        });
                    }
                    pending.member_group = vec![0; pending.inputs.len()];
                    for (group_index, group) in pending.groups.iter().enumerate() {
                        for &member in &group.members {
                            pending.member_group[member] = group_index;
                        }
                    }
                }
            }
            if pending.preparing.is_none() && pending.preparation.is_some() {
                // A bounded page is the unit of background admission. Failed
                // submission leaves the source available for a later capacity tick.
                let preparation = pending.preparation.as_ref().unwrap();
                let job = coordinator::Preparation {
                    inputs: preparation.inputs.clone(),
                    active: preparation.active.clone(),
                    progressive: preparation.progressive,
                    independent: preparation.independent,
                };
                match self
                    .tasks
                    .executor()
                    .submit(bootstarp_tasks::TaskClass::Background, move |cancel| {
                        job.run(|| cancel.is_cancelled())
                    }) {
                    Ok(task) => {
                        pending.preparing = Some(task);
                        pending.preparation = None;
                    }
                    Err(bootstarp_tasks::TaskError::Capacity { .. }) => {}
                    Err(error) => return Err(VoxelSceneError::TaskFailed(error)),
                }
            }
        }
        Ok(())
    }

    fn release_page(&mut self, pending: PendingBuild) {
        self.frozen_bytes -= pending.frozen_bytes
            + pending
                .groups
                .iter()
                .map(|group| group.verification_bytes)
                .sum::<usize>();
        self.building_bytes -= pending
            .artifacts
            .iter()
            .flatten()
            .map(|artifact| artifact.memory().owned_capacity_bytes + 2 * size_of::<usize>())
            .sum::<usize>();
    }

    fn pump_retiring(&mut self) {
        let mut index = 0;
        while index < self.retiring.len() {
            let pending = &mut self.retiring[index];
            if pending
                .preparing
                .as_ref()
                .is_some_and(|task| !matches!(task.try_take(), Ok(None)))
            {
                pending.preparing = None;
            }
            for group in &mut pending.groups {
                if group
                    .verifying
                    .as_ref()
                    .is_some_and(|task| !matches!(task.try_take(), Ok(None)))
                {
                    group.verifying = None;
                }
            }
            if pending.preparing.is_none()
                && pending.groups.iter().all(|group| group.verifying.is_none())
            {
                let pending = self.retiring.swap_remove(index);
                self.release_page(pending);
            } else {
                index += 1;
            }
        }
    }

    fn withdraw(&mut self, entity: RenderHandle) {
        self.cancel_normal(entity);
        self.withdraw_pages(entity);
    }

    fn withdraw_pages(&mut self, entity: RenderHandle) {
        for pending in [self.prefetch.remove(&entity), self.pending.remove(&entity)]
            .into_iter()
            .flatten()
        {
            if let Some(task) = &pending.preparing {
                task.cancel();
            }
            for group in &pending.groups {
                if let Some(task) = &group.verifying {
                    task.cancel();
                }
            }
            self.retiring.push(pending);
        }
        self.scheduler.remove_entity(entity);
        self.pump_retiring();
    }

    pub fn tick_builds(&mut self, camera: Option<&Camera>) -> Result<(), VoxelSceneError> {
        self.tick_builds_with_budget(camera, self.frame_budget)
    }

    fn tick_builds_with_budget(
        &mut self,
        camera: Option<&Camera>,
        budget: FrameBuildBudget,
    ) -> Result<(), VoxelSceneError> {
        self.budget_blocked = None;
        self.clock = self.clock.saturating_add(1);
        self.pump_epochs()?;
        self.pump_normal(false)?;
        self.prefetch_pages(camera)?;
        self.pump_preparation()?;
        let removed: Vec<_> = self
            .pending
            .keys()
            .copied()
            .filter(|&entity| self.render.instances.get(entity).is_err())
            .collect();
        for entity in removed {
            self.withdraw(entity);
            if let Some(id) = self.staging.remove(&entity) {
                let _ = id;
                self.cancel_host_epoch(entity);
            }
        }
        for pending in self.pending.values_mut().chain(self.prefetch.values_mut()) {
            if pending.preparing.is_some() || pending.preparation.is_some() {
                continue;
            }
            let published: HashSet<_> = pending
                .groups
                .iter()
                .filter(|group| group.published)
                .flat_map(|group| group.members.iter().copied())
                .collect();
            let needed: HashSet<_> = pending
                .groups
                .iter()
                .filter(|group| {
                    !group.published
                        && group
                            .members
                            .iter()
                            .all(|&i| pending.artifacts[i].is_some())
                })
                .flat_map(|group| group.wait_for.iter().copied())
                .filter(|index| !published.contains(index))
                .collect();
            for group in &mut pending.groups {
                let effective_frontier = group.members.iter().any(|index| needed.contains(index))
                    || (group
                        .members
                        .iter()
                        .any(|&i| pending.artifacts[i].is_some())
                        && group
                            .members
                            .iter()
                            .any(|&i| pending.artifacts[i].is_none()));
                if !group.published
                    && effective_frontier
                    && !group.timed_out
                    && group.created.elapsed() >= Duration::from_secs(2)
                    && group.wait_for.iter().all(|index| published.contains(index))
                {
                    group.timed_out = true;
                    self.publication.timeout_promotions += 1;
                }
            }
            for (index, &cell) in pending.target.cells.iter().enumerate() {
                let group = &pending.groups[pending.member_group[index]];
                if group.required_result_bytes > self.building_limit {
                    self.budget_blocked = Some(BudgetBlocked {
                        kind: BudgetKind::ResultBytes,
                        required: group.required_result_bytes,
                        limit: self.building_limit,
                    });
                    continue;
                }
                if pending.artifacts[index].is_none() && !pending.published(index) {
                    let key = CellTaskKey {
                        entity: pending.target.entity,
                        cell,
                        lod: pending.target.config.lod,
                    };
                    if let Some(blocked) = self.scheduler.park_oversized(key) {
                        pending.blocked[index] = Some(blocked);
                    }
                    if let Some(blocked) = pending.blocked[index] {
                        let limits = self.scheduler.limits();
                        let limit = match blocked.kind {
                            BudgetKind::Snapshot => limits.snapshot_bytes,
                            BudgetKind::Scratch => limits.scratch_bytes,
                            BudgetKind::ResultBytes => limits.result_bytes,
                            _ => usize::MAX,
                        };
                        if blocked.required > limit {
                            self.budget_blocked = Some(BudgetBlocked { limit, ..blocked });
                            continue;
                        }
                        pending.blocked[index] = None;
                    }
                    if !self.scheduler.desire(CellDemand {
                        key,
                        revision: pending.target.revision,
                        config: pending.target.config,
                        priority: BuildPriority {
                            visible: false,
                            urgency: if pending.groups[pending.member_group[index]].timed_out {
                                31
                            } else {
                                0
                            },
                        },
                    }) {
                        continue;
                    }
                }
            }
        }
        if let Some(camera) = camera {
            let frustum = camera
                .view_projection()
                .map(bootstarp_render::scene::Frustum::from_view_projection);
            for pending in self.pending.values().chain(self.prefetch.values()) {
                let instance = self.render.instances.get(pending.target.entity)?;
                let pose = RigidPose::new(
                    instance.pose.translation() - camera.position,
                    instance.pose.rotation(),
                )?;
                for (index, &cell) in pending.target.cells.iter().enumerate() {
                    let bounds = bootstarp_render::scene::Bounds::new(
                        cell.origin_meters(),
                        cell.origin_meters() + DVec3::splat(4.0),
                    )?;
                    let visible = frustum
                        .as_ref()
                        .is_some_and(|frustum| frustum.intersects(bounds.transformed(pose)));
                    self.scheduler.update_priority(
                        CellTaskKey {
                            entity: pending.target.entity,
                            cell,
                            lod: pending.target.config.lod,
                        },
                        BuildPriority {
                            visible,
                            urgency: if pending
                                .member_group
                                .get(index)
                                .is_some_and(|&g| pending.groups[g].timed_out)
                            {
                                31
                            } else {
                                u8::from(instance.geometry.is_none())
                            },
                        },
                    );
                }
            }
        }
        let pending_inputs = &self.pending;
        let prefetch_inputs = &self.prefetch;
        self.scheduler
            .admit_budgeted(budget.dispatches, self.phase_budget.extraction, |demand| {
                let pending = pending_inputs
                    .get(&demand.key.entity)
                    .filter(|page| page.target.cells.contains(&demand.key.cell))
                    .or_else(|| {
                        prefetch_inputs
                            .get(&demand.key.entity)
                            .filter(|page| page.target.cells.contains(&demand.key.cell))
                    })
                    .ok_or(VoxelSceneError::InvalidArtifact)?;
                let index = pending
                    .target
                    .cells
                    .iter()
                    .position(|&cell| cell == demand.key.cell)
                    .ok_or(VoxelSceneError::InvalidArtifact)?;
                Ok(pending.inputs[index].clone())
            });
        for (&entity, pending) in self.pending.iter_mut().chain(self.prefetch.iter_mut()) {
            if !pending.started
                && (self.scheduler.in_flight_for(entity) || pending.target.cells.is_empty())
            {
                self.render.instances.record_build(entity)?;
                pending.started = true;
            }
        }
        let reception_started = Instant::now();
        let mut received = 0usize;
        let mut retry = Vec::new();
        while (received == 0 || reception_started.elapsed() < self.phase_budget.reception)
            && !self.phase_budget.reception.is_zero()
        {
            let Some(result) = self.scheduler.take_ready() else {
                break;
            };
            received += 1;
            let pending = if self
                .pending
                .get(&result.key.entity)
                .is_some_and(|page| page.target.cells.contains(&result.key.cell))
            {
                self.pending.get_mut(&result.key.entity)
            } else {
                self.prefetch.get_mut(&result.key.entity)
            };
            let Some(pending) = pending else {
                continue;
            };
            if result.artifact().identity().revision != pending.target.revision
                || result.artifact().identity().config != pending.target.config
            {
                continue;
            }
            let Some(index) = pending
                .target
                .cells
                .iter()
                .position(|&cell| cell == result.key.cell)
            else {
                continue;
            };
            if pending.inputs[index].dependencies() != result.artifact().dependencies() {
                self.publication.rejected_results += 1;
                retry.push(result.key.entity);
                continue;
            }
            let bytes = result.artifact().memory().owned_capacity_bytes + 2 * size_of::<usize>();
            if self.building_bytes + bytes > self.building_limit {
                self.budget_blocked = Some(BudgetBlocked {
                    kind: BudgetKind::ResultBytes,
                    required: self.building_bytes + bytes,
                    limit: self.building_limit,
                });
                continue;
            }
            if !self.scheduler.acknowledge(&result) {
                continue;
            }
            self.building_bytes += bytes;
            self.scheduler.remove_cell(result.key);
            pending.artifacts[index] = Some(result.transfer());
        }
        self.host_stats.reception_nanoseconds += reception_started.elapsed().as_nanos();
        if received == 1 && reception_started.elapsed() > self.phase_budget.reception {
            self.host_stats.indivisible_overruns += 1;
        }
        let publication_started = Instant::now();
        let mut finished = Vec::new();
        let mut committed = 0;
        let mut publication_steps = 0;
        for (is_prefetch, &entity, pending) in self
            .pending
            .iter_mut()
            .map(|(entity, page)| (false, entity, page))
            .chain(
                self.prefetch
                    .iter_mut()
                    .map(|(entity, page)| (true, entity, page)),
            )
        {
            let model_index = self
                .handles
                .iter()
                .position(|&handle| handle == entity)
                .ok_or(VoxelSceneError::InvalidArtifact)?;
            if pending.preparing.is_some() || pending.preparation.is_some() {
                continue;
            }
            let mut published_members = HashSet::new();
            for group in &pending.groups {
                if group.published {
                    for &member in &group.members {
                        published_members.insert(member);
                    }
                }
            }
            for group in &mut pending.groups {
                if committed >= budget.commit_groups
                    || self.phase_budget.publication.is_zero()
                    || (publication_steps > 0
                        && publication_started.elapsed() >= self.phase_budget.publication)
                {
                    break;
                }
                if group.published
                    || !group
                        .members
                        .iter()
                        .all(|&index| pending.artifacts[index].is_some())
                {
                    continue;
                }
                if group
                    .wait_for
                    .iter()
                    .any(|required| !published_members.contains(required))
                {
                    continue;
                }
                publication_steps += 1;
                if group.verified.is_none() {
                    let artifacts = group
                        .members
                        .iter()
                        .map(|&index| Arc::clone(pending.artifacts[index].as_ref().unwrap()))
                        .collect();
                    let mut target = pending.target.clone();
                    target.cells = group
                        .members
                        .iter()
                        .map(|&index| pending.target.cells[index])
                        .collect();
                    // The scheduler and this group clone the SAME frozen token.
                    // from_frozen validates provenance and complete dependencies in
                    // O(members), without sampling, planning or localizing again.
                    group.verified = Some(
                        CellCommitGroup::from_frozen(
                            group.id,
                            target,
                            artifacts,
                            group.members.iter().map(|&index| &pending.inputs[index]),
                        )?
                        .with_origin(group.created_tick, group.created),
                    );
                }
                let ready = group.verified.take().unwrap();
                let publish_result = if let Some(&epoch) = self.staging.get(&entity) {
                    self.render
                        .stage_commit_group(epoch, ready, &self.epochs[&entity].model)
                        .map(|_| ())
                } else {
                    self.render
                        .publish_commit_group(ready, &self.logic.entities[model_index].model)
                        .map(|_| ())
                };
                match publish_result {
                    Ok(()) => {}
                    Err(VoxelSceneError::BudgetBlocked(blocked)) => {
                        self.budget_blocked = Some(blocked);
                        continue;
                    }
                    Err(error) => {
                        self.publication.rejected_groups += 1;
                        self.publication.reject(&error);
                        retry.push(entity);
                        break;
                    }
                }
                group.published = true;
                for &member in &group.members {
                    published_members.insert(member);
                }
                self.publication.committed_groups += 1;
                committed += 1;
                self.publication.max_wait_ticks = self
                    .publication
                    .max_wait_ticks
                    .max(self.clock.saturating_sub(group.created_tick));
                for &index in &group.members {
                    let artifact = pending.artifacts[index].take().unwrap();
                    self.building_bytes -=
                        artifact.memory().owned_capacity_bytes + 2 * size_of::<usize>();
                }
            }
            // Prefetch may publish disjoint cells now, but cannot advance the
            // epoch watermark past a blocked current page. Promotion preserves
            // these published groups and finishes its page on a later tick.
            if !is_prefetch && pending.groups.iter().all(|group| group.published) {
                if self.staging.contains_key(&entity) {
                    // Staged pages do not mutate the active content baseline.
                } else if let Some(cursor) = &pending.continuation {
                    self.render.finish_input_page(&pending.target, cursor)?;
                } else {
                    self.render.finish_cell_epoch(&pending.target)?;
                }
                finished.push((entity, pending.next, pending.continuation.clone()));
            }
        }
        self.host_stats.publication_nanoseconds += publication_started.elapsed().as_nanos();
        if publication_steps == 1 && publication_started.elapsed() > self.phase_budget.publication {
            self.host_stats.indivisible_overruns += 1;
        }
        for (entity, next, continuation) in finished {
            let prefetched = self.prefetch.remove(&entity);
            self.withdraw_pages(entity);
            if let Some(mut pending) = prefetched {
                pending.next |=
                    next || self.logic.entities.iter().zip(&self.handles).any(
                        |(logic, &handle)| {
                            handle == entity && logic.model.version() != pending.target.revision
                        },
                    );
                self.pending.insert(entity, pending);
                continue;
            }
            if let Some(&epoch) = self.staging.get(&entity) {
                let status = self.render.staging_status(epoch)?;
                if status.staged_cells == status.expected_cells {
                    self.prepare_host_epoch(entity)?;
                } else {
                    let request =
                        self.render
                            .staging_input_page(epoch, &self.epochs[&entity].model, 32)?;
                    self.schedule(&[request])?;
                }
                continue;
            }
            if continuation
                .as_ref()
                .is_some_and(|cursor| !cursor.is_done())
            {
                let model_index = self
                    .handles
                    .iter()
                    .position(|&handle| handle == entity)
                    .ok_or(VoxelSceneError::InvalidArtifact)?;
                if let Some(discovery) = self.normal.iter_mut().find(|d| d.entity == entity) {
                    discovery.prefetch = false;
                } else {
                    self.start_normal(model_index, continuation, camera, false)?;
                }
            } else if next {
                retry.push(entity);
            }
        }
        retry.sort_by_key(|entity| (entity.slot, entity.generation));
        retry.dedup();
        for entity in retry {
            self.withdraw(entity);
            if let Some(epoch) = self.staging.remove(&entity) {
                let _ = epoch;
                self.cancel_host_epoch(entity);
            }
            let model_index = self
                .handles
                .iter()
                .position(|&handle| handle == entity)
                .ok_or(VoxelSceneError::InvalidArtifact)?;
            self.start_normal(model_index, None, camera, false)?;
        }
        Ok(())
    }

    pub fn report(&self) -> String {
        let mut output = format!(
            "simulation_seconds={:.6} entities={} voxel_meters=0.125 fov_y_degrees=70 near_meters={} far_meters={}\n",
            self.logic.simulation_time,
            self.handles.len(),
            NEAR_METERS,
            FAR_METERS
        );
        let stats = self.scheduler.stats();
        output.push_str(&format!(
            "frame_budget dispatches={} commit_groups={} blocked={:?}\n",
            self.frame_budget.dispatches, self.frame_budget.commit_groups, self.budget_blocked
        ));
        output.push_str(&format!("scheduler dispatched={} completed={} dirty={} queued={} inflight={} snapshot_bytes={} scratch_bytes={} result_bytes={} result_slots={} building_bytes={}\n", stats.dispatched, stats.completed, stats.dirty, stats.queued, stats.in_flight, stats.snapshot_bytes, stats.scratch_bytes, stats.result_bytes, stats.result_slots, self.building_bytes));
        output.push_str(&format!("normal discovery_lease_limit={} leases={} waiting={} retiring={} reserved_bytes={} whole_model_bytes=unknown\n", self.normal_lease_limit, self.normal.len() + self.normal_cancelling.len() + self.normal_retiring.len(), self.normal_wait.len(), self.normal_cancelling.len() + self.normal_retiring.len(), self.normal.iter().chain(&self.normal_cancelling).map(|d| d.reserve).sum::<usize>() + self.normal_retiring.iter().map(|d| d.reserve).sum::<usize>()));
        let demand = self.diagnostics();
        output.push_str(&format!("demand_age waiting_ticks={} discovering_ticks={} retiring_ticks={} oldest_total_wait_ns={}\n", demand.oldest_waiting_ticks, demand.oldest_discovering_ticks, demand.oldest_retiring_ticks, demand.oldest_demand_wait.as_nanos()));
        output.push_str(&format!("host captures={} stable_skips={} pending_skips={} extraction_ns={} reception_ns={} publication_ns={} indivisible_overruns={} cpu_converged={}\n", self.host_stats.captures, self.host_stats.stable_skips, self.host_stats.pending_skips, self.host_stats.extraction_nanoseconds, self.host_stats.reception_nanoseconds, self.host_stats.publication_nanoseconds, self.host_stats.indivisible_overruns, self.is_converged()));
        let tasks = self.tasks.executor().stats();
        output.push_str(&format!("tasks worker_threads={} worker_stack_bytes={} queued={} running={} background_running={} outstanding={} background_outstanding={}\n", tasks.workers, tasks.workers * bootstarp_tasks::WORKER_STACK_BYTES, tasks.queued, tasks.running, tasks.background_running, tasks.outstanding, tasks.background_outstanding));
        let waiting_groups = self
            .pending
            .values()
            .flat_map(|pending| &pending.groups)
            .filter(|group| !group.published)
            .count();
        let missing_members = self
            .pending
            .values()
            .map(|pending| {
                pending
                    .groups
                    .iter()
                    .filter(|group| !group.published)
                    .map(|group| {
                        group
                            .members
                            .iter()
                            .filter(|&&index| pending.artifacts[index].is_none())
                            .count()
                    })
                    .sum::<usize>()
            })
            .sum::<usize>();
        output.push_str(&format!("publication committed_groups={} waiting_groups={} missing_members={} timeout_promotions={} max_wait_ticks={} frozen_bytes={} desired_cells={} rejected_metadata={} rejected_results={} rejected_groups={} rejected_boundary={} rejected_content={} rejected_configuration={} rejected_revision={} rejected_lifecycle={} gpu_active=not_tracked\n", self.publication.committed_groups, waiting_groups, missing_members, self.publication.timeout_promotions, self.publication.max_wait_ticks, self.frozen_bytes, stats.desired_cells, stats.rejected_metadata, self.publication.rejected_results, self.publication.rejected_groups, self.publication.rejected_boundary, self.publication.rejected_content, self.publication.rejected_configuration, self.publication.rejected_revision, self.publication.rejected_lifecycle));
        for (&handle, entity) in self.handles.iter().zip(&self.logic.entities) {
            let instance = self.render.instances.get(handle).expect("live demo handle");
            let cells = instance
                .geometry
                .and_then(|geometry| self.render.geometry(geometry))
                .map_or(0, |geometry| geometry.cells.len());
            output.push_str(&format!("entity={} slot={} generation={} size={:?} density_per_mille={} revision={} builds={} pose_updates={} content_updates={} cells={}\n",
                entity.identity.0, handle.slot, handle.generation, entity.spec.size.to_array(), entity.spec.density_per_mille,
                instance.revision, instance.metrics.builds, instance.metrics.pose_updates, instance.metrics.content_updates, cells));
        }
        output
    }
}

impl Drop for Demo {
    fn drop(&mut self) {
        self.detach_normal();
        self.detach_epochs();
        // Never wait on a worker from the GUI thread. Cooperative cancellation
        // bounds shutdown work and releases its immutable leases on termination.
        for pending in self
            .pending
            .values()
            .chain(self.prefetch.values())
            .chain(self.retiring.iter())
        {
            if let Some(task) = &pending.preparing {
                task.cancel();
            }
            for group in &pending.groups {
                if let Some(task) = &group.verifying {
                    task.cancel();
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct Camera {
    pub position: DVec3,
    pub yaw: f64,
    pub pitch: f64,
    pub width: u32,
    pub height: u32,
}

impl Camera {
    pub fn new(origin: DVec3) -> Self {
        let mut camera = Self {
            position: origin + DVec3::new(8.0, -10.0, 7.0),
            yaw: 0.0,
            pitch: 0.0,
            width: 1024,
            height: 768,
        };
        camera.look_at(origin + DVec3::Z);
        camera
    }
    pub fn forward(&self) -> DVec3 {
        DVec3::new(
            self.yaw.cos() * self.pitch.cos(),
            self.yaw.sin() * self.pitch.cos(),
            self.pitch.sin(),
        )
    }
    pub fn look_at(&mut self, target: DVec3) {
        let direction = (target - self.position).normalize();
        self.yaw = direction.y.atan2(direction.x);
        self.pitch = direction.z.asin();
    }
    pub fn replay(&mut self, origin: DVec3, simulation_time: f64) {
        let angle = -0.9 + simulation_time * 0.12;
        self.position = origin
            + DVec3::new(
                angle.cos() * 12.0,
                angle.sin() * 12.0,
                6.0 + (simulation_time * 0.2).sin(),
            );
        self.look_at(origin + DVec3::Z);
    }
    pub fn resize(&mut self, width: u32, height: u32) {
        self.width = width;
        self.height = height;
    }
    pub fn view_projection(&self) -> Option<DMat4> {
        if self.width == 0 || self.height == 0 {
            return None;
        }
        let focal = 1.0 / (FOV_Y * 0.5).tan();
        let projection = DMat4::from_cols_array(&[
            focal * self.height as f64 / self.width as f64,
            0.0,
            0.0,
            0.0,
            0.0,
            focal,
            0.0,
            0.0,
            0.0,
            0.0,
            NEAR_METERS / (FAR_METERS - NEAR_METERS),
            -1.0,
            0.0,
            0.0,
            NEAR_METERS * FAR_METERS / (FAR_METERS - NEAR_METERS),
            0.0,
        ]);
        let view = glam::dcamera::rh::view::look_at_mat4(DVec3::ZERO, self.forward(), DVec3::Z);
        Some(projection * view)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn single_demo() -> Demo {
        let mut demo = Demo::new(DEFAULT_SEED, DVec3::ZERO).unwrap();
        demo.set_loading_policy(LoadingPolicy::StrictAtomic);
        for &handle in &demo.handles[1..] {
            demo.render.remove(handle).unwrap();
        }
        demo.handles.truncate(1);
        demo.logic.entities.truncate(1);
        demo.logic.entities[0].model = VoxelModel::empty();
        let mut edit = demo.logic.entities[0].model.begin_edit();
        edit.set(IVec3::splat(5), Symbol::new(1, 1)).unwrap();
        edit.publish();
        demo
    }

    fn wait_prepared(demo: &mut Demo) {
        let deadline = Instant::now() + Duration::from_secs(30);
        while demo
            .pending
            .values()
            .any(|pending| pending.preparing.is_some() || pending.preparation.is_some())
        {
            demo.pump_preparation().unwrap();
            assert!(Instant::now() < deadline, "page preparation stalled");
            std::thread::yield_now();
        }
    }

    fn active_revision(demo: &Demo) -> u64 {
        let instance = demo.render.instances.get(demo.handles[0]).unwrap();
        instance
            .geometry
            .map_or(0, |handle| demo.render.geometry(handle).unwrap().revision)
    }

    fn shared_plane_area(demo: &Demo, plane: f64) -> f64 {
        let instance = demo.render.instances.get(demo.handles[0]).unwrap();
        let geometry = demo.render.geometry(instance.geometry.unwrap()).unwrap();
        let mut area = 0.0;
        for artifact in &geometry.cells {
            let origin = artifact.cell.0.as_dvec3() * 32.0;
            for words in &artifact.rects {
                let record = voxel::surface_ir::codec::SurfaceRecord::decode(
                    *words,
                    voxel::MergeProfile::Profile32,
                )
                .unwrap();
                if record.family as usize / 2 == 0 && origin.x + f64::from(record.layer) == plane {
                    area += f64::from(record.width) * f64::from(record.height);
                }
            }
            for triangle in artifact.template.indices.as_chunks::<3>().0 {
                let points = triangle.map(|index| {
                    DVec3::from_array(
                        artifact.template.vertices[index as usize]
                            .position
                            .map(f64::from),
                    ) + origin
                });
                if points.iter().all(|point| point.x == plane) {
                    area += (points[1] - points[0])
                        .cross(points[2] - points[0])
                        .length()
                        * 0.5;
                }
            }
        }
        area
    }

    fn drive_normal_async(demo: &mut Demo, camera: Option<&Camera>) {
        let deadline = Instant::now() + Duration::from_secs(30);
        while !demo.is_converged() {
            let requests = demo.extract_with_camera(camera).unwrap();
            assert!(requests.is_empty());
            demo.update_builds(&requests, camera, BuildDeadline::Deferred)
                .unwrap();
            assert!(
                Instant::now() < deadline,
                "normal async did not converge: {:?}",
                demo.diagnostics()
            );
            std::thread::yield_now();
        }
    }

    #[test]
    fn normal_async_worker_threads_stable_thousand_ticks_and_pending_dedup() {
        let mut demo = single_demo();
        let host = std::thread::current().id();
        demo.scheduler.set_limits(SchedulerLimits {
            in_flight: 0,
            ..Default::default()
        });
        assert!(demo.extract_with_camera(None).unwrap().is_empty());
        let deadline = Instant::now() + Duration::from_secs(30);
        while demo.pending.is_empty() {
            demo.pump_normal(false).unwrap();
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        let trace = demo.normal_trace.lock().unwrap().clone();
        assert_eq!(trace.len(), 4);
        assert!(trace.iter().all(|(_, id)| *id != host));
        for _ in 0..1000 {
            assert!(demo.extract_with_camera(None).unwrap().is_empty());
        }
        assert_eq!(*demo.normal_trace.lock().unwrap(), trace);
        assert_eq!(demo.host_stats.captures, 1);
        demo.scheduler.set_limits(SchedulerLimits::default());
        drive_normal_async(&mut demo, None);
        let captures = demo.host_stats.captures;
        let trace = demo.normal_trace.lock().unwrap().clone();
        for _ in 0..1000 {
            let requests = demo.extract_with_camera(None).unwrap();
            demo.update_builds(&requests, None, BuildDeadline::Deferred)
                .unwrap();
        }
        assert_eq!(demo.host_stats.captures, captures);
        assert_eq!(*demo.normal_trace.lock().unwrap(), trace);
        assert_eq!(demo.host_budget_limits().discovery_model_leases, Some(1));
        assert!(demo.is_converged());
    }

    #[test]
    fn normal_async_cancel_failure_and_zero_limits_release_terminal() {
        let mut demo = single_demo();
        let requests = demo.extract().unwrap();
        demo.build(&requests).unwrap();
        let geometry = demo.render.instances.get(demo.handles[0]).unwrap().geometry;
        let mut edit = demo.logic.entities[0].model.begin_edit();
        edit.set(IVec3::splat(5), Symbol::new(1, 3)).unwrap();
        edit.publish();
        demo.normal_lease_limit = 0;
        assert!(matches!(
            demo.extract_with_camera(None),
            Err(VoxelSceneError::BudgetBlocked(_))
        ));
        assert_eq!(demo.frozen_bytes, 0);
        demo.normal_lease_limit = 1;
        demo.frozen_limit = 0;
        assert!(matches!(
            demo.extract_with_camera(None),
            Err(VoxelSceneError::BudgetBlocked(_))
        ));
        assert_eq!(demo.frozen_bytes, 0);
        demo.frozen_limit = 64 * 1024 * 1024;
        demo.extract_with_camera(None).unwrap();
        assert_eq!(demo.normal.len(), 1);
        demo.withdraw(demo.handles[0]);
        assert_eq!(demo.normal_cancelling.len(), 1);
        assert!(demo.frozen_bytes > 0);
        let deadline = Instant::now() + Duration::from_secs(30);
        while !demo.normal_cancelling.is_empty() || !demo.normal_retiring.is_empty() {
            demo.pump_normal(false).unwrap();
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        assert_eq!(demo.frozen_bytes, 0);
        demo.metadata_limit = 1;
        demo.extract_with_camera(None).unwrap();
        loop {
            match demo.pump_normal(false) {
                Err(VoxelSceneError::BudgetBlocked(_)) => break,
                Ok(()) => {}
                Err(error) => panic!("unexpected failure: {error:?}"),
            }
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        assert!(demo.normal.is_empty());
        assert_eq!(demo.frozen_bytes, 0);
        assert_eq!(
            demo.render.instances.get(demo.handles[0]).unwrap().geometry,
            geometry
        );
    }

    #[test]
    fn normal_async_empty_this_frame_steals_owned_job_without_bg_gate() {
        let mut demo = single_demo();
        let mut background = Vec::new();
        for _ in 0..demo.tasks.executor().limits().background_workers {
            let (started, running) = std::sync::mpsc::channel();
            let (release, gate) = std::sync::mpsc::channel();
            let task = demo
                .tasks
                .executor()
                .submit(bootstarp_tasks::TaskClass::Background, move |_| {
                    started.send(()).unwrap();
                    let _ = gate.recv_timeout(Duration::from_secs(20));
                })
                .unwrap();
            running.recv_timeout(Duration::from_secs(20)).unwrap();
            background.push((release, task));
        }
        let executor = demo.tasks.executor();
        let mut filler = Vec::new();
        for _ in background.len()..executor.limits().background_outstanding {
            filler.push(
                executor
                    .submit(bootstarp_tasks::TaskClass::Background, |_| ())
                    .unwrap(),
            );
        }
        let requests = demo.extract_with_camera(None).unwrap();
        assert!(requests.is_empty());
        let reserved = demo.frozen_bytes;
        demo.pump_normal(false).unwrap();
        assert!(demo.normal[0].job.queued());
        assert!(!demo.normal[0].job.submitted());
        assert_eq!(demo.frozen_bytes, reserved);
        assert!(demo.normal_trace.lock().unwrap().is_empty());
        for task in filler {
            task.cancel();
        }
        demo.pump_normal(false).unwrap();
        assert!(demo.normal[0].job.submitted());
        demo.scheduler.set_limits(SchedulerLimits {
            in_flight: 0,
            ..Default::default()
        });
        demo.update_builds(&requests, None, BuildDeadline::ThisFrame)
            .unwrap();
        assert_eq!(
            active_revision(&demo),
            demo.logic.entities[0].model.version()
        );
        assert_eq!(demo.scheduler.limits().in_flight, 0);
        assert_eq!(
            demo.tasks.executor().stats().background_running,
            background.len()
        );
        for (release, task) in background {
            release.send(()).unwrap();
            task.wait().unwrap();
        }
        assert!(demo.is_converged());
    }

    #[test]
    fn normal_async_uniform_source_uses_actual_slots_not_chunk_worst_case() {
        let mut demo = single_demo();
        demo.set_loading_policy(LoadingPolicy::ProgressiveResident);
        let mut edit = demo.logic.entities[0].model.begin_edit();
        edit.fill(IVec3::ZERO, IVec3::splat(31), Symbol::new(1, 1))
            .unwrap();
        edit.publish();
        demo.frozen_limit = 3 * voxel_render::scene::BoundarySamples::MAX_BACKING_BYTES + 4096;
        assert!(demo.frozen_limit < CellBuildInput::frozen_retained_bytes_upper_bound());
        drive_normal_async(&mut demo, None);
        assert_eq!(demo.frozen_bytes, 0);
        assert_eq!(demo.host_stats.captures, 1);
    }

    #[test]
    fn normal_async_drop_reclaims_queued_payload_on_shared_worker() {
        struct Probe(std::sync::mpsc::Sender<std::thread::ThreadId>);
        impl Drop for Probe {
            fn drop(&mut self) {
                let _ = self.0.send(std::thread::current().id());
            }
        }
        let mut demo = single_demo();
        let (dropped, received) = std::sync::mpsc::channel();
        let probe = Probe(dropped);
        demo.normal.push(normal::Discovery {
            entity: demo.handles[0],
            config: demo.render.build_config(),
            reserve: 1,
            metadata: 0,
            metadata_identity: None,
            origin: (demo.clock, Instant::now()),
            prefetch: false,
            retry_cursor: None,
            job: epoch::Background::new(move |_| {
                drop(probe);
                Err(VoxelSceneError::Cancelled)
            }),
        });
        let host = std::thread::current().id();
        drop(demo);
        assert_ne!(
            received.recv_timeout(Duration::from_secs(10)).unwrap(),
            host
        );
    }

    #[test]
    fn normal_async_prepared_index_reused_across_pages_and_moving_rotated_camera() {
        let mut demo = single_demo();
        demo.set_loading_policy(LoadingPolicy::ProgressiveResident);
        let mut edit = demo.logic.entities[0].model.begin_edit();
        for x in 0..65 {
            edit.set(IVec3::new(x * 64 + 5, 5, 5), Symbol::new(1, 1))
                .unwrap();
        }
        edit.publish();
        let origin = DVec3::new(1e9, -1e9, 1e9);
        let rotation = DQuat::from_rotation_z(0.73);
        demo.logic.entities[0].pose = RigidPose::new(origin, rotation).unwrap();
        let mut camera = Camera::new(origin);
        camera.position = origin
            + rotation
                * DVec3::new(
                    64.0 * 64.0 * voxel_render::scene::METERS_PER_VOXEL,
                    0.0,
                    0.0,
                );
        demo.extract_with_camera(Some(&camera)).unwrap();
        let deadline = Instant::now() + Duration::from_secs(30);
        while demo.pending.is_empty() {
            demo.pump_normal(false).unwrap();
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        assert!(
            demo.pending[&demo.handles[0]]
                .target
                .cells
                .contains(&voxel_render::scene::CellCoord(IVec3::new(128, 0, 0)))
        );
        camera.position = origin;
        drive_normal_async(&mut demo, Some(&camera));
        assert_eq!(
            demo.normal_trace
                .lock()
                .unwrap()
                .iter()
                .filter(|(phase, _)| *phase == "discovery")
                .count(),
            1
        );
        assert!(
            demo.host_stats.captures >= 3,
            "captures={} page_limit={} cells={} trace={:?}",
            demo.host_stats.captures,
            demo.page_limit(),
            demo.render
                .geometry(
                    demo.render
                        .instances
                        .get(demo.handles[0])
                        .unwrap()
                        .geometry
                        .unwrap()
                )
                .unwrap()
                .cells
                .len(),
            demo.normal_trace.lock().unwrap()
        );
    }

    #[test]
    fn normal_global_metadata_reorder_peak_preserves_two_entity_progress() {
        let mut demo = Demo::new(DEFAULT_SEED, DVec3::ZERO).unwrap();
        for &entity in &demo.handles[2..] {
            demo.render.remove(entity).unwrap();
        }
        demo.handles.truncate(2);
        demo.logic.entities.truncate(2);
        demo.foreground_limits.cells = 1;
        for entity in &mut demo.logic.entities {
            entity.model = VoxelModel::empty();
            let mut edit = entity.model.begin_edit();
            for x in 0..257 {
                edit.set(IVec3::new(x * 64 + 5, 5, 5), Symbol::new(1, 1))
                    .unwrap();
            }
            edit.publish();
        }
        // Freeze one real page of both entities, but dispatch no mesh work.
        for index in 0..2 {
            demo.start_normal(index, None, None, false).unwrap();
            demo.pump_normal(true).unwrap();
        }
        assert_eq!(demo.scheduler.stats().in_flight, 0);
        let a = demo.handles[0];
        let b = demo.handles[1];
        let cursor = demo.pending[&a].continuation.clone().unwrap();
        let old_a = cursor.owned_metadata_bytes();
        let old_b = demo.pending[&b]
            .continuation
            .as_ref()
            .unwrap()
            .owned_metadata_bytes();
        let replacement = cursor.remaining_candidates()
            * size_of::<voxel_render::scene::CellCoord>()
            + size_of::<Vec<voxel_render::scene::CellCoord>>()
            + 2 * size_of::<usize>();
        let identity = cursor.index_identity();
        let remaining = cursor.remaining_candidates();
        // H comes from actual Vec capacity through owned_metadata_bytes, not a
        // platform-specific guessed byte constant.
        let h = old_a + old_b + replacement - 1;
        demo.metadata_limit = h;
        let mut camera = Camera::new(DVec3::ZERO);
        camera.position = DVec3::new(1000.0, 0.0, 0.0);
        for _ in 0..2 {
            assert!(matches!(
                demo.start_normal(0, Some(cursor.clone()), Some(&camera), true),
                Err(VoxelSceneError::BudgetBlocked(BudgetBlocked {
                    kind: BudgetKind::Metadata,
                    ..
                }))
            ));
            let waiting = demo.normal_wait[&a].cursor.as_ref().unwrap();
            assert_eq!(waiting.index_identity(), identity);
            assert_eq!(waiting.remaining_candidates(), remaining);
            assert!(demo.normal.is_empty());
        }
        assert_eq!(demo.normal_metadata_available(Some(&cursor)), h - old_b);
        // Resident indexes stay charged after withdrawal until actual retirement.
        demo.retiring.push(demo.pending.remove(&b).unwrap());
        assert_eq!(demo.normal_metadata_available(Some(&cursor)), h - old_b);
        assert!(
            demo.start_normal(0, Some(cursor.clone()), Some(&camera), true)
                .is_err()
        );
        // Explicit budget increase, not an automatic relaxation, admits progress.
        demo.metadata_limit = h + 1;
        demo.start_normal(0, Some(cursor.clone()), Some(&camera), true)
            .unwrap();
        assert_eq!(
            demo.normal_metadata_available(None),
            0,
            "running promise is not reusable"
        );
        demo.cancel_normal(a);
        assert_eq!(
            demo.normal_metadata_available(None),
            0,
            "cancelling promise stays reserved"
        );
        let deadline = Instant::now() + Duration::from_secs(10);
        while !demo.normal_cancelling.is_empty() || !demo.normal_retiring.is_empty() {
            demo.pump_normal(false).unwrap();
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        demo.start_normal(0, Some(cursor.clone()), Some(&camera), true)
            .unwrap();
        demo.pump_normal(true).unwrap();
        assert_ne!(
            demo.prefetch[&a]
                .continuation
                .as_ref()
                .unwrap()
                .index_identity(),
            identity
        );
        assert_eq!(cursor.index_identity(), identity);
        assert_eq!(cursor.remaining_candidates(), remaining);
    }

    #[test]
    fn normal_wait_origin_survives_admission_capture_and_group_preparation() {
        let mut demo = single_demo();
        let entity = demo.handles[0];
        let created = Instant::now() - Duration::from_secs(3);
        demo.clock = 80;
        demo.normal_wait.insert(
            entity,
            normal::Waiting {
                cursor: None,
                prefetch: false,
                origin: (7, created),
                config: demo.render.build_config(),
            },
        );
        assert_eq!(demo.diagnostics().oldest_waiting_ticks, 73);
        assert!(demo.diagnostics().oldest_demand_wait >= Duration::from_secs(3));
        demo.start_normal(0, None, None, false).unwrap();
        assert_eq!(demo.normal[0].origin, (7, created));
        let mut source = std::mem::replace(
            &mut demo.normal[0].job,
            epoch::Background::new(|_| Err(VoxelSceneError::Cancelled)),
        );
        let (entered, observed) = std::sync::mpsc::channel();
        let (release, gate) = std::sync::mpsc::channel();
        demo.normal[0].job = epoch::Background::new(move |_| {
            entered.send(()).unwrap();
            gate.recv().unwrap();
            source.run_foreground()
        });
        demo.pump_normal(false).unwrap();
        observed.recv_timeout(Duration::from_secs(10)).unwrap();
        let age = demo.diagnostics();
        release.send(()).unwrap();
        assert_eq!(age.oldest_discovering_ticks, 73);
        assert!(age.oldest_demand_wait >= Duration::from_secs(3));
        demo.pump_normal(true).unwrap();
        assert_eq!(demo.pending[&entity].created, created);
        assert_eq!(demo.pending[&entity].created_tick, 7);
        wait_prepared(&mut demo);
        assert!(
            demo.pending[&entity]
                .groups
                .iter()
                .all(|g| g.created == created && g.created_tick == 7)
        );
        demo.tick_builds_with_budget(
            None,
            FrameBuildBudget {
                dispatches: 0,
                commit_groups: 0,
            },
        )
        .unwrap();
        // One unstarted singleton is not an effective frontier under the
        // existing policy; age diagnostics must not force a synchronous drain.
        assert_eq!(demo.publication.timeout_promotions, 0);
        // Retiring phases still report the original total demand age.
        let pending = demo.pending.remove(&entity).unwrap();
        demo.retiring.push(pending);
        assert!(demo.diagnostics().oldest_retiring_ticks >= 73);
        assert!(demo.diagnostics().oldest_demand_wait >= Duration::from_secs(3));
    }

    #[test]
    fn camera_priority_uses_local_meters_under_rotation_and_far_origin() {
        let rotation = DQuat::from_rotation_z(0.73) * DQuat::from_rotation_x(-0.31);
        let local_camera = DVec3::new(123.0, -47.0, 19.0);
        let mut reference: Option<[glam::Vec4; 6]> = None;
        for origin in [DVec3::ZERO, DVec3::new(1e9, -1e9, 1e9)] {
            let pose = RigidPose::new(origin, rotation).unwrap();
            let mut camera = Camera::new(origin);
            camera.position = origin + rotation * local_camera;
            let priority = Demo::cell_priority(Some(&camera), pose).unwrap();
            assert!((priority.position.as_dvec3() - local_camera).length() < 1e-4);
            let planes = priority.frustum.unwrap();
            if let Some(previous) = reference {
                for (actual, expected) in planes.iter().zip(previous) {
                    for delta in (*actual - expected).to_array() {
                        assert!(delta.abs() < 1e-4);
                    }
                }
            }
            // Local point evaluations must match the world-relative projection,
            // without an extra meters-per-voxel scale in the local transform.
            let local = DVec3::new(40.0, 12.0, -3.0);
            let clip = camera.view_projection().unwrap()
                * (rotation * local - rotation * local_camera).extend(1.0);
            let expected = [
                clip.w + clip.x,
                clip.w - clip.x,
                clip.w + clip.y,
                clip.w - clip.y,
                clip.z,
                clip.w - clip.z,
            ];
            for (plane, expected) in planes.iter().zip(expected) {
                let actual = plane.dot(local.as_vec3().extend(1.0));
                assert!((f64::from(actual) - expected).abs() < 1e-3);
            }
            reference = Some(planes);
        }
    }

    #[test]
    fn config_epoch_publishes_frozen_revision_before_chasing_continuous_edits() {
        let mut demo = single_demo();
        let requests = demo.extract().unwrap();
        demo.build(&requests).unwrap();
        let entity = demo.handles[0];
        let old_geometry = demo.render.instances.get(entity).unwrap().geometry;
        let frozen_revision = demo.logic.entities[0].model.version();
        let config = voxel_render::scene::BuildConfig {
            revision: 17,
            ..Default::default()
        };
        demo.render.set_build_config(config).unwrap();
        let requests = demo.extract().unwrap();
        assert!(requests.is_empty(), "discovery must really be asynchronous");
        assert_eq!(demo.epochs[&entity].model.version(), frozen_revision);
        demo.schedule(&requests).unwrap();
        let deadline = Instant::now() + Duration::from_secs(30);
        let mut edits = 0;
        while demo.render.instances.get(entity).unwrap().geometry == old_geometry {
            edits += 1;
            let mut edit = demo.logic.entities[0].model.begin_edit();
            edit.set(IVec3::splat(6), Symbol::new(1, 1 + (edits % 2) as u8))
                .unwrap();
            edit.publish();
            let requests = demo.extract().unwrap();
            demo.update_builds(&requests, None, BuildDeadline::Deferred)
                .unwrap();
            assert!(
                Instant::now() < deadline,
                "config edits restarted the frozen epoch"
            );
            std::thread::yield_now();
        }
        assert_eq!(active_revision(&demo), frozen_revision);
        let geometry = demo.render.instances.get(entity).unwrap().geometry.unwrap();
        assert_eq!(demo.render.geometry(geometry).unwrap().config, config);
        assert!(demo.logic.entities[0].model.version() > frozen_revision);
        let requests = demo.extract().unwrap();
        demo.build(&requests).unwrap();
        assert!(demo.is_converged());
        assert_eq!(demo.diagnostics().epoch_leases, 0);
        assert_eq!(demo.render.staging_inflight_cpu_bytes(), 0);
    }

    #[test]
    fn epoch_cancel_keeps_running_snapshot_lease_until_terminal() {
        let mut demo = single_demo();
        let entity = demo.handles[0];
        demo.begin_host_epoch(entity, 0).unwrap();
        let mut source = demo
            .epochs
            .get_mut(&entity)
            .unwrap()
            .discovery
            .take()
            .unwrap();
        let snapshot = demo.logic.entities[0].model.snapshot();
        let (entered, observed) = std::sync::mpsc::channel();
        let (release, latch) = std::sync::mpsc::channel();
        demo.epochs.get_mut(&entity).unwrap().discovery = Some(epoch::Background::new(move |_| {
            entered.send(()).unwrap();
            latch.recv().unwrap();
            let _held = snapshot;
            source.run_foreground()
        }));
        demo.pump_epochs().unwrap();
        observed.recv_timeout(Duration::from_secs(10)).unwrap();
        demo.cancel_host_epoch(entity);
        // Give other workers a deterministic chance to finish every retirement
        // task admitted so far, without releasing the original discovery.
        for _ in 0..32 {
            demo.pump_epochs().unwrap();
            demo.tasks
                .executor()
                .submit(bootstarp_tasks::TaskClass::Background, |_| ())
                .unwrap()
                .wait()
                .unwrap();
        }
        let leases_while_running = demo.epoch_lease_count();
        let converged_while_running = demo.is_converged();
        release.send(()).unwrap();
        assert_eq!(
            leases_while_running, 1,
            "running snapshot must retain its lease"
        );
        assert!(!converged_while_running);
        let deadline = Instant::now() + Duration::from_secs(10);
        while demo.epoch_lease_count() != 0 {
            demo.pump_epochs().unwrap();
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        assert_eq!(demo.render.staging_inflight_cpu_bytes(), 0);
    }

    fn epoch_to_preparing(demo: &mut Demo, entity: RenderHandle) {
        let epoch = demo.epochs.get_mut(&entity).unwrap();
        let mut discovery = epoch.discovery.take().unwrap();
        epoch.discovered = Some(discovery.run_foreground().unwrap());
        demo.render
            .complete_staging_discovery(&mut epoch.discovered)
            .unwrap();
        let id = epoch.id;
        let model = epoch.model.clone();
        let request = demo.render.staging_input_page(id, &model, 32).unwrap();
        let frozen = demo.freeze_page(&request).unwrap();
        assert_eq!(
            (frozen.created_tick, frozen.created),
            demo.epochs[&entity].origin
        );
        demo.release_page(frozen);
        demo.build_foreground(&[request]).unwrap();
        demo.prepare_host_epoch(entity).unwrap();
    }

    #[test]
    fn epoch_preparing_cancel_keeps_lease_and_prepared_until_worker_drop() {
        let mut demo = single_demo();
        let entity = demo.handles[0];
        demo.begin_host_epoch(entity, 0).unwrap();
        demo.epochs.get_mut(&entity).unwrap().origin = (3, Instant::now() - Duration::from_secs(3));
        epoch_to_preparing(&mut demo, entity);
        let mut source = demo
            .epochs
            .get_mut(&entity)
            .unwrap()
            .preparing
            .take()
            .unwrap();
        let snapshot = demo.logic.entities[0].model.snapshot();
        let (entered, observed) = std::sync::mpsc::channel();
        let (release, latch) = std::sync::mpsc::channel();
        demo.epochs.get_mut(&entity).unwrap().preparing = Some(epoch::Background::new(move |_| {
            entered.send(()).unwrap();
            latch.recv().unwrap();
            let _held = snapshot;
            source.run_foreground()
        }));
        demo.pump_epochs().unwrap();
        observed.recv_timeout(Duration::from_secs(10)).unwrap();
        demo.cancel_host_epoch(entity);
        for _ in 0..8 {
            demo.pump_epochs().unwrap();
            demo.tasks
                .executor()
                .submit(bootstarp_tasks::TaskClass::Background, |_| ())
                .unwrap()
                .wait()
                .unwrap();
        }
        let count = demo.epoch_lease_count();
        let converged = demo.is_converged();
        release.send(()).unwrap();
        assert_eq!(count, 1);
        assert!(!converged);
        assert!(demo.diagnostics().oldest_demand_wait >= Duration::from_secs(3));
        let deadline = Instant::now() + Duration::from_secs(10);
        while demo.epoch_lease_count() != 0 {
            demo.pump_epochs().unwrap();
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        assert_eq!(demo.render.staging_inflight_cpu_bytes(), 0);
    }

    #[test]
    fn epoch_queued_cancel_capacity_two_configs_and_remove_keep_all_leases() {
        let mut demo = single_demo();
        demo.tasks = bootstarp_tasks::TaskScheduler::new(bootstarp_tasks::TaskLimits {
            workers: 2,
            background_workers: 1,
            outstanding: 5,
            background_outstanding: 4,
        })
        .unwrap();
        let executor = demo.tasks.executor();
        let (entered, observed) = std::sync::mpsc::channel();
        let (release, gate) = std::sync::mpsc::channel();
        let running = executor
            .submit(bootstarp_tasks::TaskClass::Background, move |_| {
                entered.send(()).unwrap();
                gate.recv().unwrap();
            })
            .unwrap();
        observed.recv_timeout(Duration::from_secs(10)).unwrap();
        let filler: Vec<_> = (0..2)
            .map(|_| {
                executor
                    .submit(bootstarp_tasks::TaskClass::Background, |_| ())
                    .unwrap()
            })
            .collect();
        let entity = demo.handles[0];
        let (dropped, reclaimed) = std::sync::mpsc::channel();
        demo.begin_host_epoch(entity, 0).unwrap();
        demo.epochs.get_mut(&entity).unwrap().drop_probe = Some(epoch::DropProbe(dropped.clone()));
        demo.pump_epochs().unwrap();
        assert!(demo.epochs[&entity].discovery.as_ref().unwrap().submitted());
        let before = executor.stats().queued;
        demo.cancel_host_epoch(entity);
        assert_eq!(
            executor.stats().queued + 1,
            before,
            "queued runtime entry is removed immediately"
        );
        demo.pump_epochs().unwrap();
        assert_eq!(demo.epoch_lease_count(), 1);
        for revision in 1..=2 {
            let mut config = demo.render.build_config();
            config.revision = revision;
            demo.render.set_build_config(config).unwrap();
            demo.begin_host_epoch(entity, 0).unwrap();
            demo.epochs.get_mut(&entity).unwrap().drop_probe =
                Some(epoch::DropProbe(dropped.clone()));
            demo.pump_epochs().unwrap();
            assert!(
                demo.epochs[&entity].discovery.as_ref().unwrap().queued(),
                "Capacity retains failed-submit holder"
            );
            if revision == 2 {
                demo.render.remove(entity).unwrap();
                demo.pump_epochs().unwrap();
            } else {
                demo.cancel_host_epoch(entity);
            }
        }
        let leases = demo.epoch_lease_count();
        let reclaimed_early = reclaimed.try_recv().ok();
        let converged = demo.is_converged();
        release.send(()).unwrap();
        running.wait().unwrap();
        for task in filler {
            task.wait().unwrap();
        }
        assert_eq!(leases, 3);
        assert!(reclaimed_early.is_none());
        assert!(!converged);
        let deadline = Instant::now() + Duration::from_secs(10);
        while demo.epoch_lease_count() != 0 {
            demo.pump_epochs().unwrap();
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        for _ in 0..3 {
            assert_ne!(
                reclaimed.recv_timeout(Duration::from_secs(10)).unwrap(),
                std::thread::current().id()
            );
        }
        assert_eq!(demo.render.staging_inflight_cpu_bytes(), 0);
    }

    #[test]
    fn epoch_drop_hands_queued_ready_and_retiring_holders_to_shared_workers() {
        for phase in 0..3 {
            let mut demo = single_demo();
            let entity = demo.handles[0];
            demo.begin_host_epoch(entity, 0).unwrap();
            if phase != 0 {
                epoch_to_preparing(&mut demo, entity);
                let epoch = demo.epochs.get_mut(&entity).unwrap();
                epoch.prepared = Some(epoch.preparing.take().unwrap().run_foreground().unwrap());
            }
            let (dropped, observed) = std::sync::mpsc::channel();
            demo.epochs.get_mut(&entity).unwrap().drop_probe = Some(epoch::DropProbe(dropped));
            if phase == 2 {
                demo.cancel_host_epoch(entity);
            }
            let host = std::thread::current().id();
            drop(demo);
            assert_ne!(
                observed.recv_timeout(Duration::from_secs(10)).unwrap(),
                host,
                "phase={phase}"
            );
        }
    }

    #[test]
    fn configuration_epoch_budget_failure_preserves_old_and_cancel_releases_lease() {
        let mut demo = single_demo();
        let requests = demo.extract().unwrap();
        demo.build(&requests).unwrap();
        let entity = demo.handles[0];
        let old = demo.render.instances.get(entity).unwrap().geometry;
        demo.render
            .set_build_config(voxel_render::scene::BuildConfig {
                revision: 23,
                ..Default::default()
            })
            .unwrap();
        demo.epoch_lease_limit = 0;
        assert!(demo.extract().unwrap().is_empty());
        assert!(demo.extraction_blocked.is_some());
        assert_eq!(demo.render.instances.get(entity).unwrap().geometry, old);
        assert_eq!(demo.epoch_lease_count(), 0);
        demo.epoch_lease_limit = 1;
        demo.extract().unwrap();
        assert_eq!(demo.epoch_lease_count(), 1);
        assert_eq!(demo.host_budget_limits().model_lease_bytes, None);
        assert!(demo.render.staging_inflight_cpu_bytes() > 0);
        let mut discovery = demo
            .epochs
            .get_mut(&entity)
            .unwrap()
            .discovery
            .take()
            .unwrap();
        let prepared = discovery.run_foreground().unwrap();
        demo.epochs.get_mut(&entity).unwrap().discovered = Some(prepared);
        let cpu_limit = demo.render.cpu_budget_bytes;
        demo.render.cpu_budget_bytes = 0;
        assert!(matches!(
            demo.build(&[]),
            Err(VoxelSceneError::BudgetBlocked(_))
        ));
        assert!(demo.epochs[&entity].discovered.is_some());
        assert_eq!(demo.epoch_lease_count(), 1);
        assert_eq!(demo.render.instances.get(entity).unwrap().geometry, old);
        demo.render.cpu_budget_bytes = cpu_limit;
        demo.cancel_host_epoch(entity);
        assert_eq!(
            demo.epoch_lease_count(),
            1,
            "retiring owns the lease until terminal"
        );
        assert!(!demo.is_converged());
        let deadline = Instant::now() + Duration::from_secs(30);
        while !demo.epoch_retiring.is_empty() {
            demo.pump_epochs().unwrap();
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        assert_eq!(demo.epoch_lease_count(), 0);
        assert_eq!(demo.render.staging_inflight_cpu_bytes(), 0);
        assert_eq!(demo.render.instances.get(entity).unwrap().geometry, old);
        demo.render.cpu_budget_bytes = 0;
        assert!(demo.extract().unwrap().is_empty());
        assert!(demo.extraction_blocked.is_some());
        assert_eq!(demo.epoch_lease_count(), 0);
        assert_eq!(demo.render.instances.get(entity).unwrap().geometry, old);
    }

    #[test]
    fn stable_thousand_frames_do_not_capture_or_plan() {
        let mut demo = single_demo();
        let requests = demo.extract().unwrap();
        demo.build(&requests).unwrap();
        let captures = demo.host_stats.captures;
        let prepared = demo.scheduler.stats().preparation_nanoseconds;
        assert!(demo.is_converged());
        for frame in 0..1000 {
            demo.logic.evaluate(frame as f64 * TICK_SECONDS);
            assert!(demo.extract().unwrap().is_empty());
            demo.tick_builds(None).unwrap();
        }
        assert_eq!(demo.host_stats.captures, captures);
        assert_eq!(demo.scheduler.stats().preparation_nanoseconds, prepared);
        assert!(demo.is_converged());
    }

    #[test]
    fn six_entities_use_metadata_budget_and_fair_extraction() {
        let mut world = DemoWorld::new(DEFAULT_SEED, DVec3::ZERO);
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        edit.set(IVec3::splat(5), Symbol::new(1, 1)).unwrap();
        edit.publish();
        let spec = world.entities[0].spec;
        world.entities.push(LogicEntity {
            identity: LogicalEntityId(6),
            model,
            spec,
            pose: RigidPose::new(DVec3::ZERO, DQuat::IDENTITY).unwrap(),
        });
        let mut demo = Demo::from_world(world).unwrap();
        let requests = demo.extract().unwrap();
        demo.build(&requests).unwrap();
        assert_eq!(demo.handles.len(), 6);
        assert!(demo.is_converged());
    }

    #[test]
    fn converged_includes_pending_and_empty_cell_deletion() {
        let mut demo = single_demo();
        assert!(!demo.is_converged());
        let requests = demo.extract().unwrap();
        demo.schedule(&requests).unwrap();
        assert!(!demo.is_converged());
        demo.build(&[]).unwrap();
        assert!(demo.is_converged());
        let mut edit = demo.logic.entities[0].model.begin_edit();
        edit.set(IVec3::splat(5), Symbol::AIR).unwrap();
        edit.publish();
        assert!(!demo.is_converged());
        let requests = demo.extract().unwrap();
        demo.build(&requests).unwrap();
        assert!(demo.is_converged());
        assert!(
            demo.render
                .active_cell(demo.handles[0], voxel_render::scene::CellCoord(IVec3::ZERO))
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn cancel_preparation_releases_host_leases() {
        let mut demo = single_demo();
        let requests = demo.extract().unwrap();
        demo.schedule(&requests).unwrap();
        assert!(demo.frozen_bytes > 0);
        demo.withdraw(demo.handles[0]);
        let deadline = Instant::now() + Duration::from_secs(30);
        while !demo.retiring.is_empty() {
            demo.pump_retiring();
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        assert_eq!(demo.frozen_bytes, 0);
        assert_eq!(demo.building_bytes, 0);
        assert!(demo.pending.is_empty());
    }

    #[test]
    fn next_page_prepares_while_current_page_is_blocked() {
        let mut demo = single_demo();
        demo.set_loading_policy(LoadingPolicy::ProgressiveResident);
        let mut edit = demo.logic.entities[0].model.begin_edit();
        for x in 0..65 {
            edit.set(IVec3::new(x * 64 + 5, 5, 5), Symbol::new(1, 1))
                .unwrap();
        }
        edit.publish();
        demo.scheduler.set_limits(SchedulerLimits {
            in_flight: 0,
            ..Default::default()
        });
        let requests = demo.extract().unwrap();
        demo.schedule(&requests).unwrap();
        let current = demo.pending[&demo.handles[0]].target.cells.clone();
        demo.tick_builds(None).unwrap();
        let deadline = Instant::now() + Duration::from_secs(30);
        while !demo.prefetch.contains_key(&demo.handles[0]) {
            demo.pump_normal(false).unwrap();
            demo.pump_preparation().unwrap();
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        assert!(demo.prefetch.contains_key(&demo.handles[0]));
        assert_eq!(demo.pending[&demo.handles[0]].target.cells, current);
        assert!(
            demo.prefetch[&demo.handles[0]]
                .target
                .cells
                .iter()
                .any(|cell| !current.contains(cell))
        );
        let deadline = Instant::now() + Duration::from_secs(30);
        while demo.prefetch[&demo.handles[0]].preparing.is_some() {
            demo.pump_preparation().unwrap();
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        assert!(!demo.prefetch[&demo.handles[0]].groups.is_empty());
        demo.withdraw(demo.handles[0]);
        let deadline = Instant::now() + Duration::from_secs(30);
        while !demo.retiring.is_empty() {
            demo.pump_retiring();
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        assert_eq!(demo.frozen_bytes, 0);
    }

    #[test]
    fn independent_later_page_publishes_while_current_groups_are_budget_blocked() {
        let mut demo = single_demo();
        demo.set_loading_policy(LoadingPolicy::ProgressiveResident);
        let mut edit = demo.logic.entities[0].model.begin_edit();
        for x in 0..65 {
            edit.set(IVec3::new(x * 64 + 5, 5, 5), Symbol::new(1, 1))
                .unwrap();
        }
        edit.publish();
        demo.scheduler.set_limits(SchedulerLimits {
            in_flight: 0,
            ..Default::default()
        });
        let entity = demo.handles[0];
        let requests = demo.extract().unwrap();
        demo.schedule(&requests).unwrap();
        wait_prepared(&mut demo);
        demo.tick_builds(None).unwrap();
        let deadline = Instant::now() + Duration::from_secs(30);
        while !demo.prefetch.contains_key(&entity)
            || demo.prefetch[&entity].preparing.is_some()
            || demo.prefetch[&entity].preparation.is_some()
        {
            demo.pump_normal(false).unwrap();
            demo.pump_preparation().unwrap();
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        let current = demo.pending[&entity].target.cells.clone();
        let later = demo.prefetch[&entity].target.cells.clone();
        assert!(later.iter().all(|cell| !current.contains(cell)));
        let original: Vec<_> = demo.pending[&entity]
            .groups
            .iter()
            .map(|group| group.required_result_bytes)
            .collect();
        for group in &mut demo.pending.get_mut(&entity).unwrap().groups {
            group.required_result_bytes = demo.building_limit + 1;
        }
        for &cell in &current {
            demo.scheduler.remove_cell(CellTaskKey {
                entity,
                cell,
                lod: requests[0].config().lod,
            });
        }
        demo.scheduler.set_limits(SchedulerLimits {
            in_flight: 2,
            ..Default::default()
        });
        while !later
            .iter()
            .all(|&cell| demo.render.active_cell(entity, cell).is_some())
        {
            demo.tick_builds(None).unwrap();
            assert!(
                Instant::now() < deadline,
                "later mesh/publication waited behind blocked current"
            );
            std::thread::yield_now();
        }
        assert!(
            current
                .iter()
                .all(|&cell| demo.render.active_cell(entity, cell).is_none())
        );
        assert_eq!(
            active_revision(&demo),
            0,
            "epoch watermark must wait for BOTH pages"
        );
        for (group, required) in demo
            .pending
            .get_mut(&entity)
            .unwrap()
            .groups
            .iter_mut()
            .zip(original)
        {
            group.required_result_bytes = required;
        }
        demo.build(&[]).unwrap();
        assert!(demo.is_converged());
    }

    #[test]
    fn camera_prioritizes_last_coordinate_in_first_page() {
        let mut demo = single_demo();
        demo.set_loading_policy(LoadingPolicy::ProgressiveResident);
        let mut edit = demo.logic.entities[0].model.begin_edit();
        for x in 0..513 {
            edit.set(IVec3::new(x * 64 + 5, 5, 5), Symbol::new(1, 1))
                .unwrap();
        }
        edit.publish();
        let mut camera = Camera::new(DVec3::ZERO);
        camera.position = demo.logic.entities[0].pose.translation()
            + DVec3::new(
                (512.0 * 64.0 + 5.0) * voxel_render::scene::METERS_PER_VOXEL,
                0.0,
                0.0,
            );
        let requests = demo.extract_with_camera(Some(&camera)).unwrap();
        assert!(requests.is_empty());
        let deadline = Instant::now() + Duration::from_secs(10);
        while demo.pending.is_empty() {
            demo.pump_normal(false).unwrap();
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        assert!(
            demo.pending[&demo.handles[0]]
                .target
                .cells
                .contains(&voxel_render::scene::CellCoord(IVec3::new(1024, 0, 0)))
        );
    }

    #[test]
    fn configuration_chain_larger_than_page_switches_only_when_complete() {
        let mut demo = single_demo();
        demo.render.progressive_loading = true;
        demo.render.metadata_limits.cells_per_entity = 4096;
        let mut edit = demo.logic.entities[0].model.begin_edit();
        edit.fill(
            IVec3::ZERO,
            IVec3::new(513 * 32 - 1, 0, 0),
            Symbol::new(1, 1),
        )
        .unwrap();
        edit.publish();
        let requests = demo.extract().unwrap();
        demo.build(&requests).unwrap();
        let old = demo.render.instances.get(demo.handles[0]).unwrap().geometry;
        let config = voxel_render::scene::BuildConfig {
            revision: 1,
            ..Default::default()
        };
        demo.render.set_build_config(config).unwrap();
        let requests = demo.extract().unwrap();
        demo.schedule(&requests).unwrap();
        let deadline = Instant::now() + Duration::from_secs(60);
        while !demo.staging.is_empty() {
            assert_eq!(
                demo.render.instances.get(demo.handles[0]).unwrap().geometry,
                old
            );
            demo.tick_builds(None).unwrap();
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        while !demo.epoch_retiring.is_empty() {
            demo.tick_builds(None).unwrap();
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        assert!(demo.is_converged());
        let geometry = demo
            .render
            .instances
            .get(demo.handles[0])
            .unwrap()
            .geometry
            .unwrap();
        assert_eq!(demo.render.geometry(geometry).unwrap().config, config);
        assert_eq!(demo.render.geometry(geometry).unwrap().cells.len(), 513);
    }

    #[test]
    fn foreground_edit_does_not_wait_for_background_loading() {
        let mut demo = single_demo();
        let requests = demo.extract().unwrap();
        demo.build(&requests).unwrap();
        let entity = demo.handles[0];
        let mut edit = demo.logic.entities[0].model.begin_edit();
        for index in 1..65 {
            edit.set(IVec3::new(index * 64 + 5, 5, 5), Symbol::new(1, 1))
                .unwrap();
        }
        edit.publish();
        let requests = demo.extract().unwrap();
        demo.schedule(&requests).unwrap();
        wait_prepared(&mut demo);
        let background_revision = demo.logic.entities[0].model.version();
        let background_cells = demo.pending[&entity].target.cells.clone();
        demo.scheduler.set_limits(SchedulerLimits {
            in_flight: 0,
            ..demo.scheduler.limits()
        });
        let mut edit = demo.logic.entities[0].model.begin_edit();
        edit.set(IVec3::splat(5), Symbol::new(1, 3)).unwrap();
        edit.publish();
        let completed = demo.apply_edit(entity, background_revision).unwrap();
        assert_eq!(completed.cells.len(), 1);
        let active = demo
            .render
            .active_cell(entity, voxel_render::scene::CellCoord(IVec3::ZERO))
            .unwrap();
        assert_eq!(
            active.identity().revision,
            demo.logic.entities[0].model.version()
        );
        assert_eq!(demo.pending[&entity].target.cells, background_cells);
        assert_eq!(demo.pending[&entity].target.revision, background_revision);
        assert_eq!(demo.scheduler.stats().in_flight, 0);
        demo.scheduler.set_limits(SchedulerLimits::default());
        demo.build(&[]).unwrap();
        let active = demo
            .render
            .active_cell(entity, voxel_render::scene::CellCoord(IVec3::ZERO))
            .unwrap();
        assert_eq!(
            active.identity().revision,
            demo.logic.entities[0].model.version()
        );
        assert!(demo.extract().unwrap().is_empty());
    }

    #[test]
    fn this_frame_config_steals_queued_discovery_without_background_gate() {
        let mut demo = single_demo();
        let requests = demo.extract().unwrap();
        demo.build(&requests).unwrap();
        let mut background = Vec::new();
        for _ in 0..demo.tasks.executor().limits().background_workers {
            let (started, running) = std::sync::mpsc::channel();
            let (release, gate) = std::sync::mpsc::channel();
            let task = demo
                .tasks
                .executor()
                .submit(bootstarp_tasks::TaskClass::Background, move |_| {
                    started.send(()).unwrap();
                    let _ = gate.recv_timeout(Duration::from_secs(20));
                })
                .unwrap();
            running.recv_timeout(Duration::from_secs(20)).unwrap();
            background.push((release, task));
        }
        let config = voxel_render::scene::BuildConfig {
            revision: 31,
            ..Default::default()
        };
        demo.render.set_build_config(config).unwrap();
        let requests = demo.extract().unwrap();
        assert!(requests.is_empty());
        let limits = demo.scheduler.limits();
        demo.scheduler.set_limits(SchedulerLimits {
            in_flight: 0,
            ..limits
        });
        demo.tick_builds(None).unwrap();
        assert!(
            demo.epochs[&demo.handles[0]]
                .discovery
                .as_ref()
                .unwrap()
                .task
                .is_some()
        );
        demo.update_builds(&[], None, BuildDeadline::ThisFrame)
            .unwrap();
        let geometry = demo
            .render
            .instances
            .get(demo.handles[0])
            .unwrap()
            .geometry
            .unwrap();
        assert_eq!(demo.render.geometry(geometry).unwrap().config, config);
        assert_eq!(
            active_revision(&demo),
            demo.logic.entities[0].model.version()
        );
        assert_eq!(demo.scheduler.limits().in_flight, 0);
        assert_eq!(
            demo.tasks.executor().stats().background_running,
            background.len()
        );
        for (release, task) in background {
            release.send(()).unwrap();
            task.wait().unwrap();
        }
        let deadline = Instant::now() + Duration::from_secs(30);
        while !demo.epoch_retiring.is_empty() {
            demo.pump_epochs().unwrap();
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        assert!(demo.is_converged());
    }

    #[test]
    fn foreground_edit_ignores_unrelated_background_capacity() {
        let mut demo = single_demo();
        let requests = demo.extract().unwrap();
        demo.build(&requests).unwrap();
        let mut background = Vec::new();
        for _ in 0..demo.tasks.executor().limits().background_workers {
            let (started, running) = std::sync::mpsc::channel();
            let (release, gate) = std::sync::mpsc::channel();
            let task = demo
                .tasks
                .executor()
                .submit(bootstarp_tasks::TaskClass::Background, move |_| {
                    started.send(()).unwrap();
                    let _ = gate.recv_timeout(Duration::from_secs(20));
                })
                .unwrap();
            running.recv_timeout(Duration::from_secs(20)).unwrap();
            background.push((release, task));
        }
        let mut other = single_demo().logic.entities.remove(0);
        other.identity = LogicalEntityId(2);
        let other_handle = demo.render.register(other.identity, other.pose).unwrap();
        demo.handles.push(other_handle);
        demo.logic.entities.push(other);
        let requests = demo.extract().unwrap();
        demo.schedule(&requests).unwrap();
        // Background workers are intentionally occupied: foreground must not wait.
        demo.scheduler.set_limits(SchedulerLimits {
            desired_cells: 0,
            queued: 0,
            in_flight: 0,
            snapshot_bytes: 0,
            scratch_bytes: 0,
            result_bytes: 0,
            result_slots: 0,
        });
        let source = demo.logic.entities[0].model.version();
        let mut edit = demo.logic.entities[0].model.begin_edit();
        edit.set(IVec3::splat(5), Symbol::AIR).unwrap();
        edit.publish();
        let completed = demo.apply_edit(demo.handles[0], source).unwrap();
        assert_eq!(completed.cells.len(), 1);
        assert_eq!(
            active_revision(&demo),
            demo.logic.entities[0].model.version()
        );
        assert!(
            demo.render
                .instances
                .get(demo.handles[0])
                .unwrap()
                .world_bounds
                .is_none()
        );
        assert!(demo.pending.contains_key(&other_handle));
        assert!(
            demo.render
                .instances
                .get(other_handle)
                .unwrap()
                .geometry
                .is_none()
        );
        assert_eq!(demo.scheduler.limits().in_flight, 0);
        assert_eq!(demo.scheduler.limits().result_bytes, 0);
        assert_eq!(
            demo.tasks.executor().stats().background_running,
            background.len()
        );
        for (release, task) in background {
            release.send(()).unwrap();
            task.wait().unwrap();
        }
    }

    #[test]
    fn foreground_boundary_edit_is_atomic_and_rejects_older_results() {
        let mut demo = single_demo();
        demo.logic.entities[0].model = VoxelModel::empty();
        let mut edit = demo.logic.entities[0].model.begin_edit();
        edit.set(IVec3::new(31, 5, 5), Symbol::new(1, 1)).unwrap();
        edit.set(IVec3::new(32, 5, 5), Symbol::new(1, 1)).unwrap();
        edit.publish();
        let requests = demo.extract().unwrap();
        let stale_inputs: Vec<_> = requests[0]
            .inputs()
            .map(CellBuildInput::into_local)
            .collect();
        let stale_artifacts = stale_inputs
            .iter()
            .map(|input| voxel_render::scene::build_mesh_artifact(input).map(Arc::new))
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        let stale = CellCommitGroup::from_frozen(
            CommitGroupId {
                entity: demo.handles[0],
                sequence: 0,
            },
            CellBatchTarget::from(&requests[0]),
            stale_artifacts,
            stale_inputs.iter(),
        )
        .unwrap();
        demo.build(&requests).unwrap();
        assert_eq!(shared_plane_area(&demo, 32.0), 0.0);
        let source = demo.logic.entities[0].model.version();
        let mut edit = demo.logic.entities[0].model.begin_edit();
        edit.set(IVec3::new(31, 5, 5), Symbol::AIR).unwrap();
        edit.publish();
        let completed = demo.apply_edit(demo.handles[0], source).unwrap();
        assert_eq!(completed.cells.len(), 2);
        assert_eq!(shared_plane_area(&demo, 32.0), 1.0);
        assert!(
            demo.render
                .publish_commit_group(stale, &demo.logic.entities[0].model)
                .is_err()
        );
        assert_eq!(shared_plane_area(&demo, 32.0), 1.0);
    }

    #[test]
    fn foreground_missing_history_never_falls_back_to_whole_entity() {
        let mut demo = single_demo();
        demo.logic.entities[0].model = VoxelModel::with_history_capacity(1);
        let mut edit = demo.logic.entities[0].model.begin_edit();
        edit.set(IVec3::splat(5), Symbol::new(1, 1)).unwrap();
        edit.publish();
        let requests = demo.extract().unwrap();
        demo.build(&requests).unwrap();
        let source = demo.logic.entities[0].model.version();
        for material in 2..=3 {
            let mut edit = demo.logic.entities[0].model.begin_edit();
            edit.set(IVec3::splat(5), Symbol::new(1, material)).unwrap();
            edit.publish();
        }
        assert!(matches!(
            demo.apply_edit(demo.handles[0], source),
            Err(VoxelSceneError::EditHistoryMissing)
        ));
        assert_eq!(active_revision(&demo), source);
        assert!(demo.pending.is_empty());
    }

    fn foreground_profile_fixture() -> (Demo, u64) {
        let mut demo = single_demo();
        demo.logic.entities[0].model = VoxelModel::empty();
        let mut edit = demo.logic.entities[0].model.begin_edit();
        edit.set(IVec3::new(31, 5, 5), Symbol::new(1, 1)).unwrap();
        edit.set(IVec3::new(32, 5, 5), Symbol::new(1, 1)).unwrap();
        edit.publish();
        let initial = demo.extract().unwrap();
        demo.build(&initial).unwrap();
        let source = demo.logic.entities[0].model.version();
        let mut edit = demo.logic.entities[0].model.begin_edit();
        edit.set(IVec3::new(31, 5, 5), Symbol::AIR).unwrap();
        edit.publish();
        (demo, source)
    }

    #[test]
    fn foreground_profile_preserves_cell_order_and_results() {
        let (mut plain, source) = foreground_profile_fixture();
        let (mut measured, other_source) = foreground_profile_fixture();
        let plain_target = plain.apply_edit(plain.handles[0], source).unwrap();
        let (measured_target, trace) = measured
            .apply_edit_profiled(
                measured.handles[0],
                other_source,
                ForegroundStrategy::Serial,
            )
            .unwrap();
        assert_eq!(plain_target.revision, measured_target.revision);
        assert_eq!(plain_target.config, measured_target.config);
        assert_eq!(plain_target.baseline, measured_target.baseline);
        assert_eq!(plain_target.cells, measured_target.cells);
        assert_eq!(
            measured_target.cells,
            [
                voxel_render::scene::CellCoord(IVec3::ZERO),
                voxel_render::scene::CellCoord(IVec3::X)
            ]
        );
        assert_eq!(
            trace.cells.iter().map(|row| row.cell).collect::<Vec<_>>(),
            measured_target.cells
        );
        assert_eq!(trace.result.artifacts, measured_target.cells.len());
        assert_eq!(trace.result.empty_artifacts, 1);
        assert_eq!(trace.result.rectangles, 6);
        assert_eq!(trace.result.triangle_indices, 0);
        assert!(trace.build_bounded_sum <= trace.worker_wall);
        assert!(trace.published_at.is_some());
        assert_eq!(active_revision(&plain), active_revision(&measured));
        let cell = measured_target.cells[1];
        let plain_artifact = plain.render.active_cell(plain.handles[0], cell).unwrap();
        let measured_artifact = measured
            .render
            .active_cell(measured.handles[0], cell)
            .unwrap();
        assert_eq!(plain_artifact.rects, measured_artifact.rects);
        assert_eq!(plain_artifact.template, measured_artifact.template);
        assert_eq!(plain_artifact.keys, measured_artifact.keys);
        assert_eq!(
            plain_artifact.material_groups(),
            measured_artifact.material_groups()
        );
        assert_eq!(plain_artifact.clusters(), measured_artifact.clusters());
        assert_eq!(plain_artifact.bounds(), measured_artifact.bounds());
        assert!(plain_artifact.boundary() == measured_artifact.boundary());
    }

    #[test]
    fn foreground_profile_rejects_exceeded_limits_and_keeps_old_geometry() {
        let (mut measured, source) = foreground_profile_fixture();
        let entity = measured.handles[0];
        let request = measured
            .render
            .cell_edit_input(
                entity,
                &measured.logic.entities[0].model,
                source,
                measured.foreground_limits.cells,
            )
            .unwrap();
        let plans: Vec<_> = request
            .inputs()
            .map(CellBuildInput::into_local)
            .map(|input| voxel_render::scene::CellBuildPlan::for_input(&input).unwrap())
            .collect();
        let exact = ForegroundLimits {
            cells: request.cells().len(),
            snapshot_bytes: request.cells().len() * CellBuildInput::local_retained_bytes(),
            scratch_bytes: plans.iter().map(|plan| plan.scratch_bytes).max().unwrap(),
            result_bytes: plans.iter().map(|plan| plan.result_bytes).sum(),
        };
        let old_handle = measured.render.instances.get(entity).unwrap().geometry;
        for (kind, required, too_small) in [
            (
                BudgetKind::Metadata,
                exact.cells,
                ForegroundLimits {
                    cells: exact.cells - 1,
                    ..exact
                },
            ),
            (
                BudgetKind::Snapshot,
                exact.snapshot_bytes,
                ForegroundLimits {
                    snapshot_bytes: exact.snapshot_bytes - 1,
                    ..exact
                },
            ),
            (
                BudgetKind::Scratch,
                exact.scratch_bytes,
                ForegroundLimits {
                    scratch_bytes: exact.scratch_bytes - 1,
                    ..exact
                },
            ),
            (
                BudgetKind::ResultBytes,
                exact.result_bytes,
                ForegroundLimits {
                    result_bytes: exact.result_bytes - 1,
                    ..exact
                },
            ),
        ] {
            measured.foreground_limits = too_small;
            assert!(matches!(
                measured.apply_edit_profiled(entity, source, ForegroundStrategy::Serial),
                Err(VoxelSceneError::BudgetBlocked(reason))
                    if reason.kind == kind && reason.required == required && reason.limit == required - 1
            ));
            assert_eq!(
                measured.render.instances.get(entity).unwrap().geometry,
                old_handle
            );
            assert_eq!(active_revision(&measured), source);
            assert_eq!(shared_plane_area(&measured, 32.0), 0.0);
        }
        measured.foreground_limits = exact;
        let (completed, trace) = measured
            .apply_edit_profiled(entity, source, ForegroundStrategy::Serial)
            .unwrap();
        assert_eq!(completed.cells.len(), exact.cells);
        assert_eq!(trace.snapshot_bytes_estimated, exact.snapshot_bytes);
        assert_eq!(trace.peak_scratch_bytes_estimated, exact.scratch_bytes);
        assert_eq!(trace.result_bytes_estimated, exact.result_bytes);
        assert_eq!(active_revision(&measured), completed.revision);
        assert_eq!(shared_plane_area(&measured, 32.0), 1.0);
        assert_eq!(
            checked_foreground_result_bytes(usize::MAX - 1, 1).unwrap(),
            usize::MAX
        );
        assert!(matches!(
            checked_foreground_result_bytes(usize::MAX, 1),
            Err(VoxelSceneError::AllocationFailed)
        ));
    }

    #[test]
    fn foreground_serial_worker_returns_no_artifacts_when_cancelled() {
        let (mut measured, source) = foreground_profile_fixture();
        let entity = measured.handles[0];
        let request = measured
            .render
            .cell_edit_input(
                entity,
                &measured.logic.entities[0].model,
                source,
                measured.foreground_limits.cells,
            )
            .unwrap();
        let inputs: Vec<_> = request.inputs().map(CellBuildInput::into_local).collect();
        let plans = inputs
            .iter()
            .map(voxel_render::scene::CellBuildPlan::for_input)
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        let cancel = bootstarp_tasks::Cancellation::default();
        cancel.cancel();
        assert!(matches!(
            foreground_worker::build_serial(&inputs, plans, cancel, None, None),
            Err(VoxelSceneError::Cancelled)
        ));
        assert_eq!(active_revision(&measured), source);
    }

    fn foreground_fixture_tasks(
        workers: usize,
        outstanding: usize,
    ) -> bootstarp_tasks::TaskScheduler {
        bootstarp_tasks::TaskScheduler::new(bootstarp_tasks::TaskLimits {
            workers,
            background_workers: 0,
            outstanding,
            background_outstanding: 0,
        })
        .unwrap()
    }

    fn foreground_candidate_fixture(workers: usize, outstanding: usize) -> (Demo, u64) {
        let (mut demo, source) = foreground_profile_fixture();
        demo.tasks = foreground_fixture_tasks(workers, outstanding);
        // Keep both outputs nonempty, with a triangle stream in addition to rects.
        let mut edit = demo.logic.entities[0].model.begin_edit();
        edit.set(IVec3::new(10, 5, 5), Symbol::new(1, 2)).unwrap();
        edit.set(
            IVec3::new(38, 5, 5),
            Symbol::new(Shape::RampUpYPos as u8, 3),
        )
        .unwrap();
        edit.publish();
        (demo, source)
    }

    fn assert_foreground_geometry_equal(serial: &Demo, candidate: &Demo) {
        let instance = serial.render.instances.get(serial.handles[0]).unwrap();
        let other = candidate
            .render
            .instances
            .get(candidate.handles[0])
            .unwrap();
        assert_eq!(instance.revision, other.revision);
        assert_eq!(instance.local_bounds, other.local_bounds);
        assert_eq!(instance.world_bounds, other.world_bounds);
        let geometry = serial.render.geometry(instance.geometry.unwrap()).unwrap();
        let other = candidate.render.geometry(other.geometry.unwrap()).unwrap();
        assert_eq!(geometry.revision, other.revision);
        assert_eq!(geometry.config, other.config);
        assert_eq!(geometry.bounds, other.bounds);
        assert_eq!(geometry.cells.len(), other.cells.len());
        for (cell, other) in geometry.cells.iter().zip(other.cells.iter()) {
            assert_eq!(cell.identity(), other.identity());
            assert_eq!(cell.dependencies(), other.dependencies());
            assert_eq!(cell.rects, other.rects);
            assert_eq!(cell.template.indices, other.template.indices);
            assert_eq!(cell.template.vertices.len(), other.template.vertices.len());
            for (a, b) in cell.template.vertices.iter().zip(&other.template.vertices) {
                assert_eq!(a.position.map(f32::to_bits), b.position.map(f32::to_bits));
                assert_eq!(a.normal.map(f32::to_bits), b.normal.map(f32::to_bits));
                assert_eq!(a.uv.map(f32::to_bits), b.uv.map(f32::to_bits));
                assert_eq!(a.material, b.material);
            }
            assert_eq!(cell.keys, other.keys);
            assert_eq!(cell.material_groups(), other.material_groups());
            assert_eq!(cell.clusters(), other.clusters());
            assert_eq!(cell.bounds(), other.bounds());
            assert!(cell.boundary() == other.boundary());
        }
    }

    fn foreground_candidate_expected_cells() -> [voxel_render::scene::CellCoord; 12] {
        // Two revisions after the geometry baseline, so dirty-history projection
        // must include both blocks and all their face neighbors. The shared face
        // is internal to this set; its exterior is all air on both sides.
        [
            [-1, 0, 0],
            [0, -1, 0],
            [0, 0, -1],
            [0, 0, 0],
            [0, 0, 1],
            [0, 1, 0],
            [1, -1, 0],
            [1, 0, -1],
            [1, 0, 0],
            [1, 0, 1],
            [1, 1, 0],
            [2, 0, 0],
        ]
        .map(|cell| voxel_render::scene::CellCoord(IVec3::from_array(cell)))
    }

    #[test]
    fn foreground_candidate_budgeted_waves_match_serial_geometry_and_order() {
        let (mut serial, source) = foreground_candidate_fixture(2, 16);
        let (expected, serial_trace) = serial
            .apply_edit_profiled(serial.handles[0], source, ForegroundStrategy::Serial)
            .unwrap();
        assert_eq!(expected.cells, foreground_candidate_expected_cells());
        assert_eq!(serial_trace.result.artifacts, 12);
        assert_eq!(serial_trace.result.empty_artifacts, 10);
        assert!(serial_trace.result.triangle_indices > 0);
        let parallel_scratch: usize = serial_trace
            .cells
            .iter()
            .map(|cell| cell.scratch_bytes_estimated)
            .sum();
        assert!(parallel_scratch > serial_trace.peak_scratch_bytes_estimated);

        for (workers, scratch, expected_cells_per_wave) in [
            (12, parallel_scratch, &[12][..]),
            (12, parallel_scratch - 1, &[11, 1][..]),
            (4, parallel_scratch, &[4, 4, 4][..]),
            (1, parallel_scratch, &[12][..]),
        ] {
            let (mut candidate, source) = foreground_candidate_fixture(workers, 16);
            let entity = candidate.handles[0];
            let before = candidate.publication.committed_groups;
            let exact = ForegroundLimits {
                cells: expected.cells.len(),
                snapshot_bytes: serial_trace.snapshot_bytes_estimated,
                scratch_bytes: scratch,
                result_bytes: serial_trace.result_bytes_estimated,
            };
            if workers == 12 && scratch == parallel_scratch {
                let old_geometry = candidate.render.instances.get(entity).unwrap().geometry;
                for (kind, required, limits) in [
                    (
                        BudgetKind::Scratch,
                        serial_trace.peak_scratch_bytes_estimated,
                        ForegroundLimits {
                            scratch_bytes: serial_trace.peak_scratch_bytes_estimated - 1,
                            ..exact
                        },
                    ),
                    (
                        BudgetKind::ResultBytes,
                        exact.result_bytes,
                        ForegroundLimits {
                            result_bytes: exact.result_bytes - 1,
                            ..exact
                        },
                    ),
                ] {
                    candidate.foreground_limits = limits;
                    assert!(matches!(
                        candidate.apply_edit_profiled(entity, source, ForegroundStrategy::Candidate),
                        Err(VoxelSceneError::BudgetBlocked(reason))
                            if reason.kind == kind && reason.required == required && reason.limit == required - 1
                    ));
                    assert_eq!(
                        candidate.render.instances.get(entity).unwrap().geometry,
                        old_geometry
                    );
                    assert_eq!(active_revision(&candidate), source);
                }
            }
            candidate.foreground_limits = exact;
            let (target, trace) = candidate
                .apply_edit_profiled(entity, source, ForegroundStrategy::Candidate)
                .unwrap();
            assert_eq!(target.cells, expected.cells);
            assert_eq!(target.revision, expected.revision);
            assert_eq!(target.baseline, expected.baseline);
            assert_eq!(trace.result, serial_trace.result);
            assert_eq!(
                trace.cells.iter().map(|cell| cell.cell).collect::<Vec<_>>(),
                expected.cells
            );
            assert_eq!(
                trace
                    .waves
                    .iter()
                    .map(|wave| wave.cells)
                    .collect::<Vec<_>>(),
                expected_cells_per_wave
            );
            let expected_lanes = if workers == 1 {
                1
            } else {
                *expected_cells_per_wave.iter().max().unwrap()
            };
            assert_eq!(trace.lanes, expected_lanes);
            let mut first = 0;
            let mut peak = 0;
            for (index, wave) in trace.waves.iter().enumerate() {
                let width = expected_cells_per_wave[index];
                let lanes = if workers == 1 { 1 } else { width };
                assert_eq!(wave.lanes, lanes);
                let serial_members = &serial_trace.cells[first..first + width];
                let wave_peak = if workers == 1 {
                    serial_trace.peak_scratch_bytes_estimated
                } else {
                    serial_members
                        .iter()
                        .map(|cell| cell.scratch_bytes_estimated)
                        .sum()
                };
                peak = peak.max(wave_peak);
                assert_eq!(wave.peak_scratch_bytes_estimated, wave_peak);
                assert_eq!(
                    wave.result_bytes_estimated,
                    serial_members
                        .iter()
                        .map(|cell| cell.result_bytes_estimated)
                        .sum::<usize>()
                );
                for (lane, cell) in trace.cells[first..first + width].iter().enumerate() {
                    assert_eq!(cell.wave, index);
                    assert_eq!(cell.lane, if workers == 1 { 0 } else { lane });
                }
                first += width;
            }
            assert_eq!(first, expected.cells.len());
            assert_eq!(trace.peak_scratch_bytes_estimated, peak);
            assert!(peak <= scratch);
            assert_eq!(candidate.publication.committed_groups, before + 1);
            assert_foreground_geometry_equal(&serial, &candidate);
        }
    }

    #[test]
    fn foreground_candidate_single_cell_reuses_serial_worker_without_profile() {
        let mut demo = single_demo();
        let initial = demo.extract().unwrap();
        demo.build(&initial).unwrap();
        demo.tasks = foreground_fixture_tasks(2, 1);
        let entity = demo.handles[0];
        let source = demo.logic.entities[0].model.version();
        let mut edit = demo.logic.entities[0].model.begin_edit();
        edit.set(IVec3::splat(5), Symbol::AIR).unwrap();
        edit.publish();
        let completed = demo
            .apply_edit_with_strategy(entity, source, ForegroundStrategy::Candidate)
            .unwrap();
        assert_eq!(completed.cells.len(), 1);
        assert_eq!(active_revision(&demo), completed.revision);
    }

    #[test]
    fn foreground_candidate_partial_submit_failure_drains_and_never_publishes() {
        // This executor can hold only one handle so the second submission
        // fails even if the first has already returned its artifact.
        let (mut demo, source) = foreground_candidate_fixture(2, 1);
        let entity = demo.handles[0];
        let old_geometry = demo.render.instances.get(entity).unwrap().geometry;
        let old_group_sequence = demo.next_group;
        let old_group_count = demo.publication.committed_groups;
        assert!(matches!(
            demo.apply_edit_with_strategy(entity, source, ForegroundStrategy::Candidate),
            Err(VoxelSceneError::TaskFailed(
                bootstarp_tasks::TaskError::Capacity {
                    required: 2,
                    limit: 1
                }
            ))
        ));
        assert_eq!(
            demo.render.instances.get(entity).unwrap().geometry,
            old_geometry
        );
        assert_eq!(active_revision(&demo), source);
        assert_eq!(demo.tasks.executor().stats().queued, 0);
        assert_eq!(demo.next_group, old_group_sequence);
        assert_eq!(demo.publication.committed_groups, old_group_count);
        // Retry the exact same source and logic edit; no lost members/credits.
        demo.tasks = foreground_fixture_tasks(2, 16);
        let completed = demo
            .apply_edit_with_strategy(entity, source, ForegroundStrategy::Candidate)
            .unwrap();
        assert_eq!(completed.cells, foreground_candidate_expected_cells());
        assert_eq!(active_revision(&demo), completed.revision);
        assert_eq!(demo.publication.committed_groups, old_group_count + 1);
    }

    #[test]
    fn region_loading_publishes_before_connected_entity_is_complete() {
        let mut demo = single_demo();
        demo.render.progressive_loading = true;
        demo.logic.entities[0].model = VoxelModel::empty();
        let mut edit = demo.logic.entities[0].model.begin_edit();
        edit.fill(
            IVec3::ZERO,
            IVec3::new(32 * 513 - 1, 0, 0),
            Symbol::new(1, 1),
        )
        .unwrap();
        edit.publish();
        let requests = demo.extract().unwrap();
        assert!(requests[0].cells().len() <= 32);
        demo.schedule(&requests).unwrap();
        wait_prepared(&mut demo);
        let deadline = Instant::now() + Duration::from_secs(30);
        while demo
            .render
            .instances
            .get(demo.handles[0])
            .unwrap()
            .geometry
            .is_none()
        {
            demo.tick_builds(None).unwrap();
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        let handle = demo
            .render
            .instances
            .get(demo.handles[0])
            .unwrap()
            .geometry
            .unwrap();
        assert!(demo.render.geometry(handle).unwrap().cells.len() < 513);
        assert_eq!(active_revision(&demo), 0);
        demo.build(&[]).unwrap();
        let handle = demo
            .render
            .instances
            .get(demo.handles[0])
            .unwrap()
            .geometry
            .unwrap();
        assert_eq!(demo.render.geometry(handle).unwrap().cells.len(), 513);
        assert_eq!(
            active_revision(&demo),
            demo.logic.entities[0].model.version()
        );
        assert_eq!(demo.frozen_bytes, 0);
        let mut edit = demo.logic.entities[0].model.begin_edit();
        edit.fill(IVec3::ZERO, IVec3::new(31, 0, 0), Symbol::AIR)
            .unwrap();
        edit.publish();
        let requests = demo.extract().unwrap();
        demo.update_builds(&requests, None, BuildDeadline::ThisFrame)
            .unwrap();
        let cell = demo
            .render
            .active_cell(demo.handles[0], voxel_render::scene::CellCoord(IVec3::ZERO))
            .unwrap();
        assert!(cell.is_empty());
        assert_eq!(
            active_revision(&demo),
            demo.logic.entities[0].model.version()
        );
        demo.render.remove(demo.handles[0]).unwrap();
        assert!(
            demo.render
                .active_cell(demo.handles[0], voxel_render::scene::CellCoord(IVec3::ZERO))
                .is_none()
        );
    }

    #[test]
    fn partially_published_configuration_keeps_old_epoch_baseline() {
        let mut demo = single_demo();
        demo.logic.entities[0].model = VoxelModel::empty();
        let mut edit = demo.logic.entities[0].model.begin_edit();
        for index in 0..33 {
            edit.set(IVec3::new(index * 64 + 5, 5, 5), Symbol::new(1, 1))
                .unwrap();
        }
        edit.publish();
        let requests = demo.extract().unwrap();
        demo.build(&requests).unwrap();
        let config = voxel_render::scene::BuildConfig {
            revision: 1,
            ..Default::default()
        };
        demo.render.set_build_config(config).unwrap();
        let requests = demo.extract().unwrap();
        demo.schedule(&requests).unwrap();
        wait_prepared(&mut demo);
        let committed = demo.publication.committed_groups;
        demo.frame_budget = FrameBuildBudget {
            dispatches: 2,
            commit_groups: 1,
        };
        let deadline = Instant::now() + Duration::from_secs(30);
        while demo.publication.committed_groups == committed {
            demo.tick_builds(None).unwrap();
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        let requests = demo.extract().unwrap();
        assert!(
            requests.is_empty(),
            "pending config epoch must not be captured twice"
        );
        assert!(!demo.is_converged());
        demo.build(&requests).unwrap();
        let geometry = demo
            .render
            .instances
            .get(demo.handles[0])
            .unwrap()
            .geometry
            .unwrap();
        assert!(
            demo.render
                .geometry(geometry)
                .unwrap()
                .cells
                .iter()
                .all(|cell| cell.identity().config == config)
        );
        assert!(demo.extract().unwrap().is_empty());
    }

    #[test]
    fn page_boundary_keeps_contact_chain_atomic_and_config_changes_rebuild_it() {
        let mut demo = single_demo();
        demo.logic.entities[0].model = VoxelModel::empty();
        let mut edit = demo.logic.entities[0].model.begin_edit();
        edit.fill(
            IVec3::new(0, 5, 5),
            IVec3::new(34 * 32 - 1, 5, 5),
            Symbol::new(1, 1),
        )
        .unwrap();
        edit.publish();
        let requests = demo.extract().unwrap();
        assert_eq!(requests[0].cells().len(), 34);
        demo.schedule(&requests).unwrap();
        wait_prepared(&mut demo);
        assert_eq!(demo.pending[&demo.handles[0]].groups.len(), 1);
        assert_eq!(demo.pending[&demo.handles[0]].groups[0].members.len(), 34);
        demo.frame_budget = FrameBuildBudget {
            dispatches: 1,
            commit_groups: 1,
        };
        let deadline = Instant::now() + Duration::from_secs(30);
        while !demo.pending.is_empty() {
            let before = demo.scheduler.stats().admitted;
            let committed = demo.publication.committed_groups;
            demo.tick_builds(None).unwrap();
            assert!(demo.scheduler.stats().admitted - before <= 1);
            assert!(demo.publication.committed_groups - committed <= 1);
            if demo.publication.committed_groups == 0 {
                assert!(
                    demo.render
                        .instances
                        .get(demo.handles[0])
                        .unwrap()
                        .geometry
                        .is_none()
                );
            }
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        assert_eq!(shared_plane_area(&demo, 32.0 * 32.0), 0.0);
        demo.render
            .set_build_config(voxel_render::scene::BuildConfig {
                revision: 1,
                ..Default::default()
            })
            .unwrap();
        let old_geometry = demo.render.instances.get(demo.handles[0]).unwrap().geometry;
        let requests = demo.extract().unwrap();
        assert!(
            requests.is_empty(),
            "config discovery is owned by Background"
        );
        let deadline = Instant::now() + Duration::from_secs(30);
        while !demo.pending.contains_key(&demo.handles[0]) {
            demo.tick_builds(None).unwrap();
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        assert!(demo.pending[&demo.handles[0]].target.cells.len() <= 32);
        assert_eq!(
            demo.render
                .staging_status(demo.staging[&demo.handles[0]])
                .unwrap()
                .expected_cells,
            34
        );
        assert_eq!(
            demo.render.instances.get(demo.handles[0]).unwrap().geometry,
            old_geometry
        );
        demo.build(&requests).unwrap();
        assert_eq!(demo.publication.rejected_groups, 0);
        assert_eq!(
            active_revision(&demo),
            demo.logic.entities[0].model.version()
        );
    }

    #[test]
    fn edits_during_paging_do_not_restart_scan_and_eventually_converge() {
        let mut demo = single_demo();
        demo.logic.entities[0].model = VoxelModel::with_history_capacity(1);
        let mut edit = demo.logic.entities[0].model.begin_edit();
        for index in 0..65 {
            edit.set(IVec3::new(index * 64 + 5, 5, 5), Symbol::new(1, 1))
                .unwrap();
        }
        edit.publish();
        let requests = demo.extract().unwrap();
        demo.schedule(&requests).unwrap();
        wait_prepared(&mut demo);
        let deadline = Instant::now() + Duration::from_secs(30);
        let last = voxel_render::scene::CellCoord(IVec3::new(128, 0, 0));
        let mut edits = 0;
        while demo.render.active_cell(demo.handles[0], last).is_none() {
            edits += 1;
            let mut edit = demo.logic.entities[0].model.begin_edit();
            edit.set(IVec3::splat(5), Symbol::new(1, 1 + (edits % 2) as u8))
                .unwrap();
            edit.publish();
            let requests = demo.extract().unwrap();
            demo.update_builds(&requests, None, BuildDeadline::Deferred)
                .unwrap();
            assert!(Instant::now() < deadline, "later pages starved under edits");
            std::thread::yield_now();
        }
        let requests = demo.extract().unwrap();
        demo.update_builds(&requests, None, BuildDeadline::ThisFrame)
            .unwrap();
        demo.build(&[]).unwrap();
        assert_eq!(
            active_revision(&demo),
            demo.logic.entities[0].model.version()
        );
        assert_eq!(demo.frozen_bytes, 0);
        assert_eq!(demo.building_bytes, 0);
        assert!(demo.extract().unwrap().is_empty());
    }

    #[test]
    fn deadlines_defer_zero_soft_budget_but_this_frame_waits_without_raising_hard_limits() {
        let mut demo = single_demo();
        demo.frame_budget = FrameBuildBudget {
            dispatches: 0,
            commit_groups: 0,
        };
        let limits = demo.scheduler.limits();
        let requests = demo.extract().unwrap();
        demo.update_builds(&requests, None, BuildDeadline::Deferred)
            .unwrap();
        assert_eq!(demo.scheduler.stats().dispatched, 0);
        assert_eq!(active_revision(&demo), 0);
        assert!(!demo.pending.is_empty());
        demo.update_builds(&requests, None, BuildDeadline::ThisFrame)
            .unwrap();
        assert!(demo.pending.is_empty());
        assert_eq!(
            active_revision(&demo),
            demo.logic.entities[0].model.version()
        );
        assert_eq!(demo.scheduler.limits().scratch_bytes, limits.scratch_bytes);
        assert_eq!(demo.scheduler.limits().result_bytes, limits.result_bytes);
        assert_eq!(demo.frame_budget.dispatches, 0);

        let mut edit = demo.logic.entities[0].model.begin_edit();
        edit.set(IVec3::splat(6), Symbol::new(1, 2)).unwrap();
        edit.publish();
        let requests = demo.extract().unwrap();
        demo.scheduler.set_limits(SchedulerLimits {
            scratch_bytes: 1,
            ..limits
        });
        let foreground_limits = demo.foreground_limits;
        demo.foreground_limits.scratch_bytes = 1;
        assert!(matches!(
            demo.update_builds(&requests, None, BuildDeadline::ThisFrame),
            Err(VoxelSceneError::BudgetBlocked(_))
        ));
        assert!(!demo.extract().unwrap().is_empty());
        assert!(active_revision(&demo) < demo.logic.entities[0].model.version());
        demo.update_builds(&requests, None, BuildDeadline::Deferred)
            .unwrap();
        assert!(!demo.pending.is_empty());
        assert_eq!(demo.scheduler.limits().scratch_bytes, 1);
        assert_eq!(demo.foreground_limits.scratch_bytes, 1);
        demo.scheduler.set_limits(limits);
        demo.foreground_limits = foreground_limits;
        demo.update_builds(&requests, None, BuildDeadline::ThisFrame)
            .unwrap();
        assert_eq!(
            active_revision(&demo),
            demo.logic.entities[0].model.version()
        );
    }

    #[test]
    fn directed_boundary_dependency_orders_singletons_instead_of_merging() {
        let mut demo = single_demo();
        let mut edit = demo.logic.entities[0].model.begin_edit();
        edit.set(IVec3::new(31, 5, 5), Symbol::new(1, 1)).unwrap();
        edit.publish();
        let requests = demo.extract().unwrap();
        demo.build(&requests).unwrap();
        let mut edit = demo.logic.entities[0].model.begin_edit();
        edit.set(IVec3::new(31, 5, 5), Symbol::AIR).unwrap();
        edit.set(IVec3::new(32, 5, 5), Symbol::new(1, 2)).unwrap();
        edit.publish();
        let requests = demo.extract().unwrap();
        demo.schedule(&requests).unwrap();
        wait_prepared(&mut demo);
        let groups = &demo.pending[&demo.handles[0]].groups;
        assert_eq!(groups.len(), 2);
        assert!(groups.iter().all(|group| group.members.len() == 1));
        assert!(groups[0].wait_for.is_empty());
        assert_eq!(groups[1].wait_for, vec![0]);
        demo.scheduler.set_limits(SchedulerLimits {
            desired_cells: 2,
            queued: 2,
            in_flight: 0,
            result_slots: 2,
            ..Default::default()
        });
        demo.tick_builds(None).unwrap();
        demo.scheduler.update_priority(
            CellTaskKey {
                entity: demo.handles[0],
                cell: voxel_render::scene::CellCoord(IVec3::X),
                lod: 0,
            },
            BuildPriority {
                visible: true,
                urgency: 31,
            },
        );
        demo.scheduler.set_limits(SchedulerLimits {
            desired_cells: 2,
            queued: 2,
            in_flight: 1,
            result_slots: 2,
            ..Default::default()
        });
        let rejected = demo.publication.rejected_groups;
        demo.build(&requests).unwrap();
        assert_eq!(demo.publication.rejected_groups, rejected);
        assert_eq!(shared_plane_area(&demo, 32.0), 1.0);
        assert_eq!(
            active_revision(&demo),
            demo.logic.entities[0].model.version()
        );
    }

    #[test]
    fn oversized_cell_does_not_starve_admissible_cell() {
        let mut demo = single_demo();
        demo.logic.entities[0].model = VoxelModel::empty();
        let mut edit = demo.logic.entities[0].model.begin_edit();
        edit.fill(IVec3::ZERO, IVec3::splat(31), Symbol::new(1, 1))
            .unwrap();
        edit.set(IVec3::new(69, 5, 5), Symbol::new(1, 1)).unwrap();
        edit.publish();
        demo.scheduler.set_limits(SchedulerLimits {
            desired_cells: 1,
            queued: 1,
            in_flight: 1,
            scratch_bytes: 300_000,
            ..Default::default()
        });
        let requests = demo.extract().unwrap();
        demo.schedule(&requests).unwrap();
        wait_prepared(&mut demo);
        let deadline = Instant::now() + Duration::from_secs(5);
        while demo
            .render
            .active_cell(
                demo.handles[0],
                voxel_render::scene::CellCoord(IVec3::new(2, 0, 0)),
            )
            .is_none()
        {
            demo.tick_builds(None).unwrap();
            assert!(
                Instant::now() < deadline,
                "admissible Cell starved behind oversized Cell"
            );
            std::thread::yield_now();
        }
        assert!(!demo.pending.is_empty());
        assert_eq!(active_revision(&demo), 0);
        demo.scheduler.set_limits(SchedulerLimits {
            desired_cells: 1,
            queued: 1,
            in_flight: 1,
            ..Default::default()
        });
        demo.build(&requests).unwrap();
        assert_eq!(
            active_revision(&demo),
            demo.logic.entities[0].model.version()
        );
    }

    #[test]
    fn oversized_extraction_pages_converge_and_delete_without_advancing_early() {
        let mut demo = single_demo();
        demo.set_loading_policy(LoadingPolicy::ProgressiveResident);
        let mut edit = demo.logic.entities[0].model.begin_edit();
        for index in 0..513 {
            edit.set(IVec3::new(index * 64 + 5, 5, 5), Symbol::new(1, 1))
                .unwrap();
        }
        edit.publish();
        demo.scheduler.set_limits(SchedulerLimits {
            desired_cells: 1,
            queued: 1,
            in_flight: 1,
            result_slots: 1,
            ..Default::default()
        });
        let requests = demo.extract().unwrap();
        assert!(requests[0].cells().len() <= 32);
        demo.schedule(&requests).unwrap();
        wait_prepared(&mut demo);
        demo.tick_builds(None).unwrap();
        assert_eq!(active_revision(&demo), 0);
        demo.build(&requests).unwrap();
        let geometry = demo
            .render
            .instances
            .get(demo.handles[0])
            .unwrap()
            .geometry
            .unwrap();
        assert_eq!(demo.render.geometry(geometry).unwrap().cells.len(), 513);
        assert_eq!(
            active_revision(&demo),
            demo.logic.entities[0].model.version()
        );
        assert!(demo.extract().unwrap().is_empty());
        let mut edit = demo.logic.entities[0].model.begin_edit();
        for index in 0..513 {
            edit.set(IVec3::new(index * 64 + 5, 5, 5), Symbol::AIR)
                .unwrap();
        }
        edit.publish();
        let requests = demo.extract().unwrap();
        demo.build(&requests).unwrap();
        let geometry = demo
            .render
            .instances
            .get(demo.handles[0])
            .unwrap()
            .geometry
            .unwrap();
        assert!(demo.render.geometry(geometry).unwrap().cells.is_empty());
        assert_eq!(demo.frozen_bytes, 0);
        assert_eq!(demo.building_bytes, 0);
        assert_eq!(
            active_revision(&demo),
            demo.logic.entities[0].model.version()
        );
    }

    #[test]
    fn occluded_material_changes_are_independent_minimal_groups() {
        let mut demo = single_demo();
        let mut edit = demo.logic.entities[0].model.begin_edit();
        edit.set(IVec3::new(31, 5, 5), Symbol::new(1, 1)).unwrap();
        edit.set(IVec3::new(32, 5, 5), Symbol::new(1, 1)).unwrap();
        edit.publish();
        let requests = demo.extract().unwrap();
        demo.build(&requests).unwrap();
        let mut edit = demo.logic.entities[0].model.begin_edit();
        edit.set(IVec3::new(31, 5, 5), Symbol::new(1, 2)).unwrap();
        edit.set(IVec3::new(32, 5, 5), Symbol::new(1, 3)).unwrap();
        edit.publish();
        let requests = demo.extract().unwrap();
        demo.schedule(&requests).unwrap();
        wait_prepared(&mut demo);
        let groups = &demo.pending[&demo.handles[0]].groups;
        assert_eq!(groups.len(), 2);
        assert!(groups.iter().all(|group| group.members.len() == 1));
        demo.scheduler.set_limits(SchedulerLimits {
            desired_cells: 1,
            queued: 1,
            in_flight: 1,
            result_slots: 1,
            ..Default::default()
        });
        let committed = demo.publication.committed_groups;
        let mut saw_partial = false;
        let deadline = Instant::now() + Duration::from_secs(30);
        while !demo.pending.is_empty() {
            demo.tick_builds(None).unwrap();
            assert_eq!(shared_plane_area(&demo, 32.0), 0.0);
            saw_partial |= demo.publication.committed_groups == committed + 1;
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        assert!(saw_partial, "compatible cells should publish independently");
        assert_eq!(
            active_revision(&demo),
            demo.logic.entities[0].model.version()
        );
    }

    #[test]
    fn material_ownership_transfer_requires_atomic_group_and_exact_shared_surface() {
        let mut demo = single_demo();
        let mut config = voxel_render::scene::BuildConfig::default();
        config.materials.interface = voxel_render::scene::InterfaceRule::MaterialBoundaries;
        demo.render.set_build_config(config).unwrap();
        let mut edit = demo.logic.entities[0].model.begin_edit();
        edit.set(IVec3::new(31, 5, 5), Symbol::new(1, 1)).unwrap();
        edit.set(IVec3::new(32, 5, 5), Symbol::new(1, 2)).unwrap();
        edit.publish();
        let requests = demo.extract().unwrap();
        demo.build(&requests).unwrap();
        assert_eq!(shared_plane_area(&demo, 32.0), 1.0);
        let mut edit = demo.logic.entities[0].model.begin_edit();
        edit.set(IVec3::new(31, 5, 5), Symbol::new(1, 3)).unwrap();
        edit.publish();
        let requests = demo.extract().unwrap();
        demo.schedule(&requests).unwrap();
        wait_prepared(&mut demo);
        assert_eq!(demo.pending[&demo.handles[0]].groups.len(), 1);
        assert_eq!(demo.pending[&demo.handles[0]].groups[0].members.len(), 2);
        demo.build(&requests).unwrap();
        assert_eq!(shared_plane_area(&demo, 32.0), 1.0);
        let instance = demo.render.instances.get(demo.handles[0]).unwrap();
        let geometry = demo.render.geometry(instance.geometry.unwrap()).unwrap();
        let mut owners = Vec::new();
        for artifact in &geometry.cells {
            for words in &artifact.rects {
                let record = voxel::surface_ir::codec::SurfaceRecord::decode(
                    *words,
                    voxel::MergeProfile::Profile32,
                )
                .unwrap();
                if record.family as usize / 2 == 0
                    && artifact.cell.0.x * 32 + i32::from(record.layer) == 32
                {
                    owners.push((
                        artifact.cell.0.x,
                        record.family as usize,
                        artifact.stable_key(record.key.0).unwrap().material,
                    ));
                }
            }
        }
        assert_eq!(
            owners,
            vec![(1, voxel::surface_ir::SurfaceFamily::NegX as usize, 2)]
        );
    }

    #[test]
    fn one_byte_building_limit_blocks_without_losing_dirty_or_wait_origin() {
        let mut demo = single_demo();
        demo.building_limit = 1;
        let requests = demo.extract().unwrap();
        let error = demo.build(&requests).unwrap_err();
        assert!(matches!(
            error,
            VoxelSceneError::BudgetBlocked(BudgetBlocked {
                kind: BudgetKind::ResultBytes,
                limit: 1,
                ..
            })
        ));
        let created = demo.pending[&demo.handles[0]].groups[0].created_tick;
        assert_eq!(demo.building_bytes, 0);
        assert_eq!(demo.scheduler.stats().result_bytes, 0);
        assert_eq!(demo.scheduler.stats().dirty, 1);
        demo.building_limit = 64 * 1024 * 1024;
        demo.schedule(&requests).unwrap();
        wait_prepared(&mut demo);
        assert_eq!(
            demo.pending[&demo.handles[0]].groups[0].created_tick,
            created
        );
        demo.build(&requests).unwrap();
        assert_eq!(demo.frozen_bytes, 0);
        assert_eq!(demo.building_bytes, 0);
        assert_eq!(
            active_revision(&demo),
            demo.logic.entities[0].model.version()
        );
    }

    #[test]
    fn continuous_boundary_edits_publish_frozen_epochs_then_converge() {
        let mut demo = single_demo();
        let mut edit = demo.logic.entities[0].model.begin_edit();
        edit.set(IVec3::new(31, 5, 5), Symbol::new(1, 1)).unwrap();
        edit.set(IVec3::new(32, 5, 5), Symbol::new(1, 1)).unwrap();
        edit.publish();
        let requests = demo.extract().unwrap();
        demo.build(&requests).unwrap();
        demo.scheduler.set_limits(SchedulerLimits {
            desired_cells: 1,
            queued: 1,
            in_flight: 1,
            result_slots: 1,
            ..Default::default()
        });
        let mut observed = active_revision(&demo);
        let mut advances = 0;
        let mut saw_lag = false;
        let mut edits = 0;
        let deadline = Instant::now() + Duration::from_secs(30);
        while advances < 3 {
            edits += 1;
            let mut edit = demo.logic.entities[0].model.begin_edit();
            edit.set(
                IVec3::new(31, 5, 5),
                if edits % 2 == 0 {
                    Symbol::AIR
                } else {
                    Symbol::new(1, 1)
                },
            )
            .unwrap();
            edit.publish();
            let requests = demo.extract().unwrap();
            demo.schedule(&requests).unwrap();
            wait_prepared(&mut demo);
            demo.tick_builds(None).unwrap();
            let active = active_revision(&demo);
            assert!(active >= observed);
            assert!(matches!(shared_plane_area(&demo, 32.0), 0.0 | 1.0));
            if active > observed {
                advances += 1;
                observed = active;
                saw_lag |= active < demo.logic.entities[0].model.version();
            }
            assert!(
                Instant::now() < deadline,
                "boundary editing starved frozen epochs"
            );
            std::thread::yield_now();
        }
        assert!(saw_lag);
        let requests = demo.extract().unwrap();
        demo.build(&requests).unwrap();
        assert_eq!(
            active_revision(&demo),
            demo.logic.entities[0].model.version()
        );
        assert_eq!(demo.publication.rejected_groups, 0);
        assert_eq!(demo.building_bytes, 0);
        assert_eq!(demo.frozen_bytes, 0);
    }

    #[test]
    fn continuous_interior_edits_publish_lagged_monotonically_then_converge() {
        let mut demo = single_demo();
        demo.scheduler.set_limits(SchedulerLimits {
            desired_cells: 1,
            queued: 1,
            in_flight: 1,
            result_slots: 1,
            ..Default::default()
        });
        let requests = demo.extract().unwrap();
        demo.build(&requests).unwrap();
        let start = active_revision(&demo);
        let deadline = Instant::now() + Duration::from_secs(30);
        let mut observed = start;
        let mut advances = 0;
        let mut edits = 0;
        let mut observed_lag = false;
        while advances < 3 {
            edits += 1;
            let mut edit = demo.logic.entities[0].model.begin_edit();
            edit.set(IVec3::splat(6), Symbol::new(1, 1 + (edits % 2) as u8))
                .unwrap();
            edit.publish();
            let requests = demo.extract().unwrap();
            demo.schedule(&requests).unwrap();
            wait_prepared(&mut demo);
            demo.tick_builds(None).unwrap();
            let active = active_revision(&demo);
            assert!(active >= observed);
            if active > observed {
                advances += 1;
                observed = active;
                observed_lag |= active < demo.logic.entities[0].model.version();
            }
            assert!(
                Instant::now() < deadline,
                "continuous editing did not advance CPU-visible content"
            );
            std::thread::yield_now();
        }
        assert!(observed > start);
        assert!(
            observed_lag,
            "expected a genuinely lagged CPU-visible version"
        );
        let requests = demo.extract().unwrap();
        demo.build(&requests).unwrap();
        assert_eq!(
            active_revision(&demo),
            demo.logic.entities[0].model.version()
        );
        assert_eq!(demo.frozen_bytes, 0);
        assert_eq!(demo.building_bytes, 0);
        assert_eq!(demo.scheduler.stats().desired_cells, 0);
    }

    #[test]
    fn frozen_cross_boundary_group_waits_through_timeout_without_splitting() {
        let mut demo = single_demo();
        let mut edit = demo.logic.entities[0].model.begin_edit();
        edit.set(IVec3::new(31, 5, 5), Symbol::new(1, 1)).unwrap();
        edit.set(IVec3::new(32, 5, 5), Symbol::new(1, 1)).unwrap();
        edit.publish();
        let requests = demo.extract().unwrap();
        demo.build(&requests).unwrap();
        let old = demo.render.instances.get(demo.handles[0]).unwrap().geometry;
        assert_eq!(shared_plane_area(&demo, 32.0), 0.0);
        demo.scheduler.set_limits(SchedulerLimits {
            desired_cells: 1,
            queued: 1,
            in_flight: 0,
            result_slots: 1,
            ..Default::default()
        });
        let mut edit = demo.logic.entities[0].model.begin_edit();
        edit.set(IVec3::new(31, 5, 5), Symbol::AIR).unwrap();
        edit.publish();
        let requests = demo.extract().unwrap();
        demo.schedule(&requests).unwrap();
        wait_prepared(&mut demo);
        let pending = &demo.pending[&demo.handles[0]];
        assert_eq!(pending.groups.len(), 1);
        assert_eq!(pending.groups[0].members.len(), 2);
        let id = pending.groups[0].id;
        let created_tick = pending.groups[0].created_tick;
        for _ in 0..4 {
            demo.tick_builds(None).unwrap();
        }
        let pending = &demo.pending[&demo.handles[0]];
        assert_eq!(pending.groups[0].id, id);
        assert_eq!(pending.groups[0].created_tick, created_tick);
        assert!(
            !pending.groups[0].timed_out,
            "normal queue wait must not promote the batch"
        );
        assert_eq!(
            demo.render.instances.get(demo.handles[0]).unwrap().geometry,
            old
        );
        assert_eq!(demo.scheduler.stats().in_flight, 0);
        demo.scheduler.set_limits(SchedulerLimits {
            desired_cells: 1,
            queued: 1,
            in_flight: 1,
            result_slots: 1,
            ..Default::default()
        });
        let deadline = Instant::now() + Duration::from_secs(30);
        while demo.pending[&demo.handles[0]]
            .artifacts
            .iter()
            .all(Option::is_none)
        {
            demo.tick_builds(None).unwrap();
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        assert_eq!(
            demo.render.instances.get(demo.handles[0]).unwrap().geometry,
            old
        );
        assert_eq!(shared_plane_area(&demo, 32.0), 0.0);
        demo.pending.get_mut(&demo.handles[0]).unwrap().groups[0].created =
            Instant::now() - Duration::from_secs(3);
        demo.tick_builds(None).unwrap();
        demo.build(&requests).unwrap();
        assert_eq!(
            active_revision(&demo),
            demo.logic.entities[0].model.version()
        );
        assert!(demo.publication.timeout_promotions > 0);
        assert_eq!(shared_plane_area(&demo, 32.0), 1.0);
    }

    #[test]
    fn deletion_before_initial_publication_withdraws_obsolete_demand() {
        let mut demo = Demo::new(DEFAULT_SEED, DVec3::ZERO).unwrap();
        let requests = demo.extract().unwrap();
        demo.schedule(&requests).unwrap();
        wait_prepared(&mut demo);
        drop(requests);
        let mut edit = demo.logic.entities[3].model.begin_edit();
        edit.set(IVec3::ZERO, Symbol::AIR).unwrap();
        edit.publish();
        let requests = demo.extract().unwrap();
        demo.build(&requests).unwrap();
        assert_eq!(demo.scheduler.stats().dirty, 0);
        assert!(demo.extract().unwrap().is_empty());
    }

    #[test]
    fn manual_host_ticks_with_one_result_slot_converge() {
        let mut demo = Demo::new(DEFAULT_SEED, DVec3::ZERO).unwrap();
        demo.scheduler.set_limits(SchedulerLimits {
            desired_cells: 1,
            queued: 1,
            in_flight: 1,
            result_slots: 1,
            ..Default::default()
        });
        let requests = demo.extract().unwrap();
        demo.schedule(&requests).unwrap();
        wait_prepared(&mut demo);
        drop(requests);
        let deadline = Instant::now() + Duration::from_secs(30);
        while !demo.pending.is_empty() {
            demo.tick_builds(Some(&Camera::new(DVec3::ZERO))).unwrap();
            assert!(demo.scheduler.stats().result_slots <= 1);
            assert!(demo.scheduler.stats().desired_cells <= 1);
            assert!(demo.scheduler.stats().queued <= 1);
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        assert_eq!(demo.scheduler.stats().dirty, 0);
        assert_eq!(demo.scheduler.stats().completed, 33);
        assert_eq!(demo.building_bytes, 0);
        assert!(demo.extract().unwrap().is_empty());
        let handle = demo.handles[3];
        let mut edit = demo.logic.entities[3].model.begin_edit();
        edit.set(IVec3::ZERO, Symbol::AIR).unwrap();
        edit.publish();
        let requests = demo.extract().unwrap();
        demo.build(&requests).unwrap();
        assert!(
            demo.render
                .geometry(demo.render.instances.get(handle).unwrap().geometry.unwrap())
                .unwrap()
                .cells
                .is_empty()
        );
    }

    #[test]
    fn fixed_route_moves_without_rebuilding_and_edit_updates_content() {
        let mut demo = Demo::new(DEFAULT_SEED, DVec3::ZERO).unwrap();
        let requests = demo.extract().unwrap();
        assert_eq!(requests.len(), scene_specs().len());
        demo.build(&requests).unwrap();
        let original: Vec<_> = demo
            .handles
            .iter()
            .map(|&handle| {
                let instance = demo.render.instances.get(handle).unwrap();
                (
                    instance.geometry,
                    instance.revision,
                    instance.metrics.builds,
                )
            })
            .collect();
        let mut camera = Camera::new(DVec3::ZERO);
        let initial_camera = camera.position;
        let mut visibility_samples = 0;
        for tick in 1..=600 {
            let time = tick as f64 * TICK_SECONDS;
            demo.logic.evaluate(time);
            assert!(demo.extract().unwrap().is_empty());
            camera.replay(DVec3::ZERO, time);
            for (&handle, &expected) in demo.handles.iter().zip(&original) {
                let instance = demo.render.instances.get(handle).unwrap();
                assert_eq!(
                    (
                        instance.geometry,
                        instance.revision,
                        instance.metrics.builds
                    ),
                    expected
                );
                visibility_samples += demo
                    .render
                    .visible_cells(handle, camera.position, camera.view_projection().unwrap())
                    .unwrap()
                    .len();
            }
        }
        assert_ne!(initial_camera, camera.position);
        assert!(visibility_samples > 0);
        assert!(demo.handles.iter().all(|&handle| {
            demo.render
                .instances
                .get(handle)
                .unwrap()
                .metrics
                .pose_updates
                == 600
        }));
        let mut edit = demo.logic.entities[0].model.begin_edit();
        edit.set(IVec3::ZERO, Symbol::AIR).unwrap();
        edit.publish();
        let requests = demo.extract().unwrap();
        assert_eq!(requests.len(), 1);
        demo.build(&requests).unwrap();
        assert_eq!(
            demo.render
                .instances
                .get(demo.handles[0])
                .unwrap()
                .metrics
                .builds,
            2
        );
    }

    #[test]
    fn replay_is_sample_rate_independent_and_resize_recovers() {
        let origin = DVec3::new(1e9, -1e9, 1e9);
        let mut first = DemoWorld::new(DEFAULT_SEED, origin);
        let mut second = DemoWorld::new(DEFAULT_SEED, origin);
        for tick in 0..600 {
            first.evaluate(tick as f64 * TICK_SECONDS);
        }
        second.evaluate(599.0 * TICK_SECONDS);
        for (first, second) in first.entities.iter().zip(&second.entities) {
            assert_eq!(first.pose, second.pose);
            let first = first.model.snapshot();
            let second = second.model.snapshot();
            first.for_each_block(|coordinate, _| {
                for index in 0..32768 {
                    let position =
                        coordinate * 32 + IVec3::new(index & 31, (index >> 5) & 31, index >> 10);
                    assert_eq!(first.symbol_at(position), second.symbol_at(position));
                }
            });
        }
        let mut camera = Camera::new(origin);
        let first = camera.view_projection().unwrap();
        camera.resize(0, 0);
        assert!(camera.view_projection().is_none());
        camera.resize(1024, 768);
        assert_eq!(camera.view_projection().unwrap(), first);
        camera.resize(768, 1024);
        assert_ne!(camera.view_projection().unwrap(), first);
        camera.replay(origin, 10.0);
        let mut local = Camera::new(DVec3::ZERO);
        local.replay(DVec3::ZERO, 10.0);
        assert!((camera.position - origin - local.position).length() < 2e-7);
    }
}

use bootstarp_render::scene::{LogicalEntityId, RenderHandle, RigidPose};
use glam::{DMat4, DQuat, DVec3, IVec3};
use std::{
    collections::HashMap,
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

pub mod island;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuildDeadline {
    ThisFrame,
    Deferred,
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
            dispatches: 2,
            commit_groups: 2,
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
    extraction_blocked: Option<BudgetBlocked>,
    pending: HashMap<RenderHandle, PendingBuild>,
    building_bytes: usize,
    building_limit: usize,
    frozen_bytes: usize,
    frozen_limit: usize,
    next_group: u64,
    clock: u64,
    pub publication: PublicationStats,
}

struct PendingBuild {
    target: CellBatchTarget,
    inputs: Vec<CellBuildInput>,
    artifacts: Vec<Option<Arc<MeshArtifact>>>,
    blocked: Vec<Option<BudgetBlocked>>,
    continuation: Option<CellInvalidationCursor>,
    groups: Vec<PendingGroup>,
    next: bool,
    started: bool,
}

struct PendingGroup {
    id: CommitGroupId,
    members: Vec<usize>,
    wait_for: [u64; 8],
    created_tick: u64,
    created: Instant,
    timed_out: bool,
    published: bool,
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
        self.groups
            .iter()
            .any(|group| group.published && group.members.contains(&index))
    }
}

impl Demo {
    pub fn new(seed: u32, origin: DVec3) -> Result<Self, VoxelSceneError> {
        Self::from_world(DemoWorld::new(seed, origin))
    }

    pub fn new_island(seed: u32, origin: DVec3) -> Result<Self, VoxelSceneError> {
        let mut demo = Self::from_world(island::world(seed, origin))?;
        demo.render.progressive_loading = true;
        demo.render.metadata_limits = voxel_render::scene::SceneMetadataLimits {
            cells_per_entity: 65_536,
            page_watermarks: 65_536,
        };
        Ok(demo)
    }

    fn from_world(logic: DemoWorld) -> Result<Self, VoxelSceneError> {
        let mut render = VoxelScene::default();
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
            extraction_blocked: None,
            pending: HashMap::new(),
            building_bytes: 0,
            building_limit: 64 * 1024 * 1024,
            frozen_bytes: 0,
            frozen_limit: 64 * 1024 * 1024,
            next_group: 0,
            clock: 0,
            publication: PublicationStats::default(),
        })
    }

    pub fn extract(&mut self) -> Result<Vec<CellInputBatch>, VoxelSceneError> {
        self.extraction_blocked = None;
        self.budget_blocked = None;
        if self.handles.len() > 5 {
            return Err(VoxelSceneError::BudgetBlocked(BudgetBlocked {
                kind: BudgetKind::Metadata,
                required: self.handles.len(),
                limit: 5,
            }));
        }
        let mut requests = Vec::new();
        let mut extracted_cells = 0;
        for (entity, &handle) in self.logic.entities.iter().zip(&self.handles) {
            self.render.instances.update_pose(handle, entity.pose)?;
            let request = match self.render.cell_input_page(
                handle,
                &entity.model,
                None,
                512 - extracted_cells,
            ) {
                Ok(request) => request,
                Err(VoxelSceneError::BudgetBlocked(blocked)) => {
                    self.budget_blocked = Some(blocked);
                    self.extraction_blocked = Some(blocked);
                    continue;
                }
                Err(error) => return Err(error),
            };
            if request.baseline().is_none_or(|baseline| {
                baseline.revision != request.revision() || baseline.config != request.config()
            }) {
                extracted_cells += request.cells().len();
                requests.push(request);
            }
        }
        Ok(requests)
    }

    pub fn build(&mut self, requests: &[CellInputBatch]) -> Result<(), VoxelSceneError> {
        self.schedule(requests)?;
        let mut deadline = Instant::now() + Duration::from_secs(60);
        let mut completed = self.scheduler.stats().completed;
        while !self.pending.is_empty() {
            self.tick_builds_with_budget(
                None,
                FrameBuildBudget {
                    dispatches: usize::MAX,
                    commit_groups: usize::MAX,
                },
            )?;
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
            BuildDeadline::ThisFrame => self.build_foreground(requests),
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
        let index = self.handles.iter().position(|&handle| handle == entity)
            .ok_or(VoxelSceneError::InvalidArtifact)?;
        let request = self.render.cell_edit_input(
            entity, &self.logic.entities[index].model, source_revision, self.foreground_limits.cells,
        )?;
        let completed = CellBatchTarget::from(&request);
        self.build_foreground(&[request])?;
        Ok(completed)
    }

    fn build_foreground(&mut self, requests: &[CellInputBatch]) -> Result<(), VoxelSceneError> {
        use voxel_render::scene::{BuildCancellation, CellBuildPlan, CellMesher};

        for request in requests {
            if request.cells().is_empty() {
                continue;
            }
            let check = |kind, required, limit| {
                if required > limit {
                    Err(VoxelSceneError::BudgetBlocked(BudgetBlocked { kind, required, limit }))
                } else {
                    Ok(())
                }
            };
            check(BudgetKind::Metadata, request.cells().len(), self.foreground_limits.cells)?;
            check(
                BudgetKind::Snapshot,
                request.cells().len().saturating_mul(CellBuildInput::local_retained_bytes()),
                self.foreground_limits.snapshot_bytes,
            )?;
            let model_index = self.handles.iter().position(|&handle| handle == request.entity())
                .ok_or(VoxelSceneError::InvalidArtifact)?;
            if request.revision() != self.logic.entities[model_index].model.version() {
                return Err(VoxelSceneError::SnapshotRevision);
            }
            self.render.instances.update_content(request.entity(), request.revision())?;
            let inputs: Vec<_> = request.inputs().map(CellBuildInput::into_local).collect();
            let plans = inputs.iter().map(CellBuildPlan::for_input)
                .collect::<Result<Vec<_>, _>>()?;
            let mut result_bytes = 0usize;
            for plan in &plans {
                check(BudgetKind::Scratch, plan.scratch_bytes, self.foreground_limits.scratch_bytes)?;
                result_bytes = result_bytes.checked_add(plan.result_bytes)
                    .ok_or(VoxelSceneError::AllocationFailed)?;
            }
            check(BudgetKind::ResultBytes, result_bytes, self.foreground_limits.result_bytes)?;
            let task_inputs = inputs.clone();
            let mut group = self.tasks.executor().group(bootstarp_tasks::TaskClass::Render);
            group.submit(move |cancel| {
                let cancellation = BuildCancellation::default();
                task_inputs.iter().zip(plans).map(|(input, plan)| {
                    if cancel.is_cancelled() {
                        return Err(VoxelSceneError::Cancelled);
                    }
                    CellMesher::default().build_bounded(input, plan, &cancellation).map(Arc::new)
                }).collect::<Result<Vec<_>, _>>()
            }).map_err(VoxelSceneError::TaskFailed)?;
            let artifacts = group.wait().map_err(VoxelSceneError::TaskFailed)?
                .pop().ok_or(VoxelSceneError::InvalidArtifact)??;
            self.next_group = self.next_group.checked_add(1)
                .ok_or(VoxelSceneError::GeometryCapacity)?;
            let target = CellBatchTarget::from(request);
            let group = CellCommitGroup::from_frozen(
                CommitGroupId { entity: request.entity(), sequence: self.next_group },
                target.clone(), artifacts, inputs.iter(),
            )?;
            self.render.publish_commit_group(group, &self.logic.entities[model_index].model)?;
            self.render.instances.record_build(request.entity())?;
            self.publication.committed_groups += 1;
            let completes_pending = self.pending.get(&request.entity()).is_some_and(|pending| {
                pending.target.revision == request.revision()
                    && pending.target.config == request.config()
                    && pending.target.cells.iter().all(|cell| request.cells().contains(cell))
                    && pending.continuation.as_ref().is_none_or(|cursor| cursor.is_done())
            });
            if completes_pending {
                self.withdraw(request.entity());
            }
            if !self.pending.contains_key(&request.entity()) {
                if let Some(cursor) = request.continuation() {
                    self.render.finish_input_page(&target, cursor)?;
                    if !cursor.is_done() {
                        let next = self.render.cell_input_page(
                            request.entity(), &self.logic.entities[model_index].model,
                            Some(cursor.clone()), 512,
                        )?;
                        self.schedule(&[next])?;
                    }
                } else if request.baseline().is_some_and(|baseline| {
                    self.render.instances.get(request.entity()).ok()
                        .and_then(|instance| instance.geometry)
                        .and_then(|handle| self.render.geometry(handle))
                        .is_some_and(|geometry| geometry.revision == baseline.revision)
                }) {
                    self.render.finish_cell_epoch(&target)?;
                }
            } else if let Some(pending) = self.pending.get_mut(&request.entity()) {
                pending.next |= pending.target.revision != request.revision();
            }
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
            let required = request
                .cells()
                .len()
                .checked_mul(CellBuildInput::local_retained_bytes())
                .and_then(|bytes| self.frozen_bytes.checked_add(bytes))
                .ok_or(VoxelSceneError::AllocationFailed)?;
            let total_cells = self
                .pending
                .values()
                .map(|pending| pending.inputs.len())
                .sum::<usize>()
                + request.cells().len();
            if total_cells > 512 || required > self.frozen_limit {
                return Err(VoxelSceneError::BudgetBlocked(BudgetBlocked {
                    kind: if total_cells > 512 {
                        BudgetKind::Metadata
                    } else {
                        BudgetKind::Snapshot
                    },
                    required: if total_cells > 512 {
                        total_cells
                    } else {
                        required
                    },
                    limit: if total_cells > 512 {
                        512
                    } else {
                        self.frozen_limit
                    },
                }));
            }
            let inputs: Vec<_> = request.inputs().map(CellBuildInput::into_local).collect();
            let target = CellBatchTarget::from(request);
            let boundaries: Vec<_> = inputs
                .iter()
                .map(voxel_render::scene::BoundarySamples::capture)
                .collect();
            let mut requirements = vec![[0_u64; 8]; inputs.len()];
            for (index, &cell) in target.cells.iter().enumerate() {
                for (face, offset) in FACE_OFFSETS.iter().enumerate() {
                    let neighbor_cell = voxel_render::scene::CellCoord(cell.0 + *offset);
                    let Some(neighbor) = target
                        .cells
                        .iter()
                        .position(|&candidate| candidate == neighbor_cell)
                    else {
                        continue;
                    };
                    let active = self.render.active_cell(target.entity, neighbor_cell);
                    if self.render.progressive_loading && active.is_none() {
                        continue;
                    }
                    if active.is_some_and(|active| active.identity().config != target.config)
                        || !boundaries[index].output_matches_neighbor(
                            active.map(|active| active.boundary()),
                            face,
                            target.config.materials,
                        )
                    {
                        requirements[index][neighbor / 64] |= 1 << (neighbor % 64);
                    }
                }
            }
            for via in 0..inputs.len() {
                for index in 0..inputs.len() {
                    if requirements[index][via / 64] & (1 << (via % 64)) != 0 {
                        for word in 0..8 {
                            requirements[index][word] |= requirements[via][word];
                        }
                    }
                }
            }
            let components: Vec<usize> = (0..inputs.len())
                .map(|index| {
                    (0..index)
                        .find(|&other| {
                            requirements[index][other / 64] & (1 << (other % 64)) != 0
                                && requirements[other][index / 64] & (1 << (index % 64)) != 0
                        })
                        .unwrap_or(index)
                })
                .collect();
            let mut groups: Vec<PendingGroup> = Vec::new();
            for index in 0..inputs.len() {
                if let Some(group) = groups
                    .iter_mut()
                    .find(|group| components[group.members[0]] == components[index])
                {
                    group.members.push(index);
                } else {
                    self.next_group = self
                        .next_group
                        .checked_add(1)
                        .ok_or(VoxelSceneError::GeometryCapacity)?;
                    groups.push(PendingGroup {
                        id: CommitGroupId {
                            entity: target.entity,
                            sequence: self.next_group,
                        },
                        members: vec![index],
                        wait_for: [0; 8],
                        created_tick: self.clock,
                        created: Instant::now(),
                        timed_out: false,
                        published: false,
                    });
                }
            }
            groups.sort_by_key(|group| {
                requirements[group.members[0]]
                    .iter()
                    .map(|word| word.count_ones())
                    .sum::<u32>()
            });
            for group in &mut groups {
                group.wait_for = requirements[group.members[0]];
                for &member in &group.members {
                    group.wait_for[member / 64] &= !(1 << (member % 64));
                }
            }
            self.frozen_bytes = required;
            self.pending.insert(
                target.entity,
                PendingBuild {
                    artifacts: vec![None; target.cells.len()],
                    blocked: vec![None; target.cells.len()],
                    continuation: request.continuation().cloned(),
                    target,
                    inputs,
                    groups,
                    next: false,
                    started: false,
                },
            );
        }
        Ok(())
    }

    fn withdraw(&mut self, entity: RenderHandle) {
        if let Some(pending) = self.pending.remove(&entity) {
            self.frozen_bytes -= pending.inputs.len() * CellBuildInput::local_retained_bytes();
            self.building_bytes -= pending
                .artifacts
                .iter()
                .flatten()
                .map(|artifact| artifact.memory().owned_capacity_bytes + 2 * size_of::<usize>())
                .sum::<usize>();
        }
        self.scheduler.remove_entity(entity);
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
        let removed: Vec<_> = self
            .pending
            .keys()
            .copied()
            .filter(|&entity| self.render.instances.get(entity).is_err())
            .collect();
        for entity in removed {
            self.withdraw(entity);
        }
        for pending in self.pending.values_mut() {
            for group in &mut pending.groups {
                if !group.published
                    && !group.timed_out
                    && (self.clock.saturating_sub(group.created_tick) >= 2
                        || group.created.elapsed() >= Duration::from_millis(50))
                {
                    group.timed_out = true;
                    self.publication.timeout_promotions += 1;
                }
            }
            for (index, &cell) in pending.target.cells.iter().enumerate() {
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
                            urgency: if pending
                                .groups
                                .iter()
                                .any(|group| group.timed_out && group.members.contains(&index))
                            {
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
            for pending in self.pending.values() {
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
                                .groups
                                .iter()
                                .any(|group| group.timed_out && group.members.contains(&index))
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
        self.scheduler.tick_budgeted(budget.dispatches, |demand| {
            let pending = pending_inputs
                .get(&demand.key.entity)
                .ok_or(VoxelSceneError::InvalidArtifact)?;
            let index = pending
                .target
                .cells
                .iter()
                .position(|&cell| cell == demand.key.cell)
                .ok_or(VoxelSceneError::InvalidArtifact)?;
            Ok(pending.inputs[index].clone())
        });
        for (&entity, pending) in &mut self.pending {
            if !pending.started
                && (self.scheduler.in_flight_for(entity) || pending.target.cells.is_empty())
            {
                self.render.instances.record_build(entity)?;
                pending.started = true;
            }
        }
        let mut retry = Vec::new();
        while let Some(result) = self.scheduler.take_ready() {
            let Some(pending) = self.pending.get_mut(&result.key.entity) else {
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
            let model_index = self
                .handles
                .iter()
                .position(|&handle| handle == result.key.entity)
                .ok_or(VoxelSceneError::InvalidArtifact)?;
            if let Err(error) = self.render.validate_frozen_result(
                &pending.inputs[index],
                result.artifact(),
                &self.logic.entities[model_index].model,
            ) {
                self.publication.rejected_results += 1;
                self.publication.reject(&error);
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
        let mut finished = Vec::new();
        let mut committed = 0;
        for (&entity, pending) in &mut self.pending {
            let model_index = self
                .handles
                .iter()
                .position(|&handle| handle == entity)
                .ok_or(VoxelSceneError::InvalidArtifact)?;
            let mut published_members = [0_u64; 8];
            for group in &pending.groups {
                if group.published {
                    for &member in &group.members {
                        published_members[member / 64] |= 1 << (member % 64);
                    }
                }
            }
            for group in &mut pending.groups {
                if committed >= budget.commit_groups {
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
                    .zip(published_members)
                    .any(|(required, published)| required & !published != 0)
                {
                    continue;
                }
                let artifacts: Vec<_> = group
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
                let ready = CellCommitGroup::from_frozen(
                    group.id,
                    target,
                    artifacts,
                    group.members.iter().map(|&index| &pending.inputs[index]),
                )?
                .with_origin(group.created_tick, group.created);
                if let Err(error) = self
                    .render
                    .accept_commit_group(&ready, &self.logic.entities[model_index].model)
                {
                    self.publication.rejected_groups += 1;
                    self.publication.reject(&error);
                    retry.push(entity);
                    break;
                }
                match self.render.publish_commit_group(ready, &self.logic.entities[model_index].model) {
                    Ok(_) => {},
                    Err(VoxelSceneError::BudgetBlocked(blocked)) => {
                        self.budget_blocked = Some(blocked);
                        continue;
                    },
                    Err(error) => return Err(error),
                }
                group.published = true;
                for &member in &group.members {
                    published_members[member / 64] |= 1 << (member % 64);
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
            if pending.groups.iter().all(|group| group.published) {
                if let Some(cursor) = &pending.continuation {
                    self.render.finish_input_page(&pending.target, cursor)?;
                } else {
                    self.render.finish_cell_epoch(&pending.target)?;
                }
                finished.push((entity, pending.next, pending.continuation.clone()));
            }
        }
        for (entity, next, continuation) in finished {
            self.withdraw(entity);
            if continuation
                .as_ref()
                .is_some_and(|cursor| !cursor.is_done())
            {
                let model_index = self
                    .handles
                    .iter()
                    .position(|&handle| handle == entity)
                    .ok_or(VoxelSceneError::InvalidArtifact)?;
                let request = self.render.cell_input_page(
                    entity,
                    &self.logic.entities[model_index].model,
                    continuation,
                    512,
                )?;
                self.schedule(&[request])?;
                self.pending.get_mut(&entity).unwrap().next |= next;
            } else if next {
                retry.push(entity);
            }
        }
        retry.sort_by_key(|entity| (entity.slot, entity.generation));
        retry.dedup();
        for entity in retry {
            self.withdraw(entity);
            let model_index = self
                .handles
                .iter()
                .position(|&handle| handle == entity)
                .ok_or(VoxelSceneError::InvalidArtifact)?;
            let request = self.render.cell_input_page(
                entity,
                &self.logic.entities[model_index].model,
                None,
                512,
            )?;
            self.schedule(&[request])?;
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
        let active = demo.render.active_cell(entity, voxel_render::scene::CellCoord(IVec3::ZERO)).unwrap();
        assert_eq!(active.identity().revision, demo.logic.entities[0].model.version());
        assert_eq!(demo.pending[&entity].target.cells, background_cells);
        assert_eq!(demo.pending[&entity].target.revision, background_revision);
        assert_eq!(demo.scheduler.stats().in_flight, 0);
        demo.scheduler.set_limits(SchedulerLimits::default());
        demo.build(&[]).unwrap();
        let active = demo.render.active_cell(entity, voxel_render::scene::CellCoord(IVec3::ZERO)).unwrap();
        assert_eq!(active.identity().revision, demo.logic.entities[0].model.version());
        assert!(demo.extract().unwrap().is_empty());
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
            let task = demo.tasks.executor().submit(bootstarp_tasks::TaskClass::Background, move |_| {
                started.send(()).unwrap();
                let _ = gate.recv_timeout(Duration::from_secs(20));
            }).unwrap();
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
        assert_eq!(active_revision(&demo), demo.logic.entities[0].model.version());
        assert!(demo.render.instances.get(demo.handles[0]).unwrap().world_bounds.is_none());
        assert!(demo.pending.contains_key(&other_handle));
        assert!(demo.render.instances.get(other_handle).unwrap().geometry.is_none());
        assert_eq!(demo.scheduler.limits().in_flight, 0);
        assert_eq!(demo.scheduler.limits().result_bytes, 0);
        assert_eq!(demo.tasks.executor().stats().background_running, background.len());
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
        let stale_inputs: Vec<_> = requests[0].inputs().map(CellBuildInput::into_local).collect();
        let stale_artifacts = stale_inputs.iter().map(|input| {
            voxel_render::scene::build_mesh_artifact(input).map(Arc::new)
        }).collect::<Result<Vec<_>, _>>().unwrap();
        let stale = CellCommitGroup::from_frozen(
            CommitGroupId { entity: demo.handles[0], sequence: 0 },
            CellBatchTarget::from(&requests[0]), stale_artifacts, stale_inputs.iter(),
        ).unwrap();
        demo.build(&requests).unwrap();
        assert_eq!(shared_plane_area(&demo, 32.0), 0.0);
        let source = demo.logic.entities[0].model.version();
        let mut edit = demo.logic.entities[0].model.begin_edit();
        edit.set(IVec3::new(31, 5, 5), Symbol::AIR).unwrap();
        edit.publish();
        let completed = demo.apply_edit(demo.handles[0], source).unwrap();
        assert_eq!(completed.cells.len(), 2);
        assert_eq!(shared_plane_area(&demo, 32.0), 1.0);
        assert!(demo.render.publish_commit_group(stale, &demo.logic.entities[0].model).is_err());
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
        assert!(matches!(demo.apply_edit(demo.handles[0], source), Err(VoxelSceneError::EditHistoryMissing)));
        assert_eq!(active_revision(&demo), source);
        assert!(demo.pending.is_empty());
    }

    #[test]
    fn region_loading_publishes_before_connected_entity_is_complete() {
        let mut demo = single_demo();
        demo.render.progressive_loading = true;
        demo.logic.entities[0].model = VoxelModel::empty();
        let mut edit = demo.logic.entities[0].model.begin_edit();
        edit.fill(IVec3::ZERO, IVec3::new(32 * 513 - 1, 0, 0), Symbol::new(1, 1)).unwrap();
        edit.publish();
        let requests = demo.extract().unwrap();
        assert!(requests[0].cells().len() <= 32);
        demo.schedule(&requests).unwrap();
        let deadline = Instant::now() + Duration::from_secs(30);
        while demo.render.instances.get(demo.handles[0]).unwrap().geometry.is_none() {
            demo.tick_builds(None).unwrap();
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        let handle = demo.render.instances.get(demo.handles[0]).unwrap().geometry.unwrap();
        assert!(demo.render.geometry(handle).unwrap().cells.len() < 513);
        assert_eq!(active_revision(&demo), 0);
        demo.build(&[]).unwrap();
        let handle = demo.render.instances.get(demo.handles[0]).unwrap().geometry.unwrap();
        assert_eq!(demo.render.geometry(handle).unwrap().cells.len(), 513);
        assert_eq!(active_revision(&demo), demo.logic.entities[0].model.version());
        assert_eq!(demo.frozen_bytes, 0);
        let mut edit = demo.logic.entities[0].model.begin_edit();
        edit.fill(IVec3::ZERO, IVec3::new(31, 0, 0), Symbol::AIR).unwrap();
        edit.publish();
        let requests = demo.extract().unwrap();
        demo.update_builds(&requests, None, BuildDeadline::ThisFrame).unwrap();
        let cell = demo.render.active_cell(demo.handles[0], voxel_render::scene::CellCoord(IVec3::ZERO)).unwrap();
        assert!(cell.is_empty());
        assert_eq!(active_revision(&demo), demo.logic.entities[0].model.version());
        demo.render.remove(demo.handles[0]).unwrap();
        assert!(demo.render.active_cell(demo.handles[0], voxel_render::scene::CellCoord(IVec3::ZERO)).is_none());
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
            !requests.is_empty(),
            "partial config migration must stay dirty"
        );
        assert_ne!(requests[0].baseline().unwrap().config, config);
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
        assert_eq!(demo.pending[&demo.handles[0]].groups.len(), 1);
        assert_eq!(demo.pending[&demo.handles[0]].groups[0].members.len(), 34);
        demo.frame_budget = FrameBuildBudget {
            dispatches: 1,
            commit_groups: 1,
        };
        let deadline = Instant::now() + Duration::from_secs(30);
        while !demo.pending.is_empty() {
            let before = demo.scheduler.stats().dispatched;
            let committed = demo.publication.committed_groups;
            demo.tick_builds(None).unwrap();
            assert!(demo.scheduler.stats().dispatched - before <= 1);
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
        let requests = demo.extract().unwrap();
        assert_eq!(requests[0].cells().len(), 34);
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
        let groups = &demo.pending[&demo.handles[0]].groups;
        assert_eq!(groups.len(), 2);
        assert!(groups.iter().all(|group| group.members.len() == 1));
        assert_eq!(groups[0].wait_for, [0; 8]);
        assert_eq!(groups[1].wait_for[0], 1);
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
        assert!(pending.groups[0].timed_out);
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

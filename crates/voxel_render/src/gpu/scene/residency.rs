use std::{
    collections::{HashMap, VecDeque},
    sync::{
        Arc, Weak,
        atomic::{AtomicBool, Ordering},
    },
};

use bootstarp_render::scene::{Bounds, GeometryHandle, RenderHandle, RigidPose};

use crate::{
    gpu::{
        RectDrawPipeline, TemplateDrawPipeline,
        arena::{ArenaError, GeometryAllocation, GeometryArena, GeometryStream},
    },
    scene::{CellCoord, EntityGeometry, MeshArtifact, VoxelSceneError},
};

use super::{
    ResidencyBlock, ResidencyBlockReason, ResidencyLimits,
    batch_uniforms::{CellUniform, UNIFORM_BYTES, UniformPages},
    upload,
};

type Completion = Arc<AtomicBool>;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Publication {
    handle: GeometryHandle,
    stamp: u64,
}

pub(super) struct FrameEntity<'a> {
    pub handle: RenderHandle,
    pub pose: RigidPose,
    pub geometry: &'a EntityGeometry,
    pub publication: Publication,
}

impl<'a> FrameEntity<'a> {
    pub fn new(
        handle: RenderHandle,
        pose: RigidPose,
        geometry_handle: GeometryHandle,
        geometry: &'a EntityGeometry,
    ) -> Self {
        Self {
            handle,
            pose,
            geometry,
            publication: Publication {
                handle: geometry_handle,
                stamp: geometry.cells.publication_stamp(),
            },
        }
    }
}

pub(super) fn entity_key(entity: RenderHandle) -> (u32, u64) {
    (entity.slot, entity.generation)
}

pub(super) struct GpuCell {
    // Weak keeps the address identity stable without retaining CPU mesh buffers
    // for the whole active island (CPU may already have replaced those buffers).
    source: Weak<MeshArtifact>,
    pub revision: u64,
    pub local_bounds: Bounds,
    pub allocation: GeometryAllocation,
    pub uniform: CellUniform,
    pub uniform_generation: u64,
    pub rect_bind: Option<wgpu::BindGroup>,
    pub template_bind: Option<wgpu::BindGroup>,
    pub rect_count: u32,
    pub index_count: u32,
}

impl GpuCell {
    fn new(
        device: &wgpu::Device,
        arena: &GeometryArena,
        rect: &RectDrawPipeline,
        template: &TemplateDrawPipeline,
        entry: BuildingCell,
        uniform_pages: &mut Option<UniformPages>,
    ) -> Self {
        let BuildingCell {
            source, allocation, ..
        } = entry;
        let uniform = CellUniform::new(device, uniform_pages);
        let bind_uniform = || uniform.binding(uniform_pages.as_ref());
        let keys = || {
            arena
                .binding(&allocation, GeometryStream::Keys)
                .expect("nonempty cell keys")
        };
        let rect_bind = arena
            .binding(&allocation, GeometryStream::Rects)
            .map(|rects| {
                rect.create_direct_range_bind_group(device, bind_uniform(), rects, keys())
            });
        let index_count = source.template.indices.len() as u32;
        let template_bind = (index_count != 0)
            .then(|| template.create_range_bind_group(device, bind_uniform(), keys()));
        Self {
            source: Arc::downgrade(&source),
            revision: source.identity().revision,
            local_bounds: source.local_bounds,
            allocation,
            uniform,
            uniform_generation: 0,
            rect_bind,
            template_bind,
            rect_count: source.rects.len() as u32,
            index_count,
        }
    }
}

pub(super) struct Active {
    publication: Publication,
    pub bounds: Option<Bounds>,
    pub cells: HashMap<CellCoord, GpuCell>,
    uniform_inputs: Option<(u64, RigidPose)>,
    uniform_generation: u64,
}

impl Active {
    pub fn observe_uniform_inputs(&mut self, view_generation: u64, pose: RigidPose) -> u64 {
        let inputs = (view_generation, pose);
        if self.uniform_inputs != Some(inputs) {
            self.uniform_inputs = Some(inputs);
            self.uniform_generation = self
                .uniform_generation
                .checked_add(1)
                .expect("uniform generation exhausted");
        }
        self.uniform_generation
    }
}

struct BuildingCell {
    source: Arc<MeshArtifact>,
    allocation: GeometryAllocation,
    written: u64,
}

/// The delta *from the unchanged active snapshot*, not a copy of the entity.
/// The active map is untouched until every changed cell is GPU complete.
struct Building {
    entity: RenderHandle,
    publication: Publication,
    config_epoch: u64,
    bounds: Option<Bounds>,
    changed: Vec<BuildingCell>,
    removed: Vec<CellCoord>,
    next_cell: usize,
    completion: Option<Completion>,
}

impl Building {
    fn ready(&self) -> bool {
        self.changed.is_empty()
            || self
                .completion
                .as_ref()
                .is_some_and(|done| done.load(Ordering::Acquire))
    }

    fn needs_fence(&self) -> bool {
        !self.changed.is_empty()
            && self.next_cell == self.changed.len()
            && self.completion.is_none()
    }

    fn upload(
        &mut self,
        arena: &GeometryArena,
        queue: &wgpu::Queue,
        budget: u64,
        scratch: &mut Vec<u8>,
    ) -> u64 {
        let mut bytes = 0;
        while let Some(cell) = self.changed.get_mut(self.next_cell) {
            let written = upload::upload(
                arena,
                queue,
                &cell.allocation,
                &cell.source,
                cell.written,
                budget - bytes,
                scratch,
            );
            bytes += written;
            cell.written += written;
            if cell.written != cell.allocation.upload_bytes() {
                break;
            }
            self.next_cell += 1;
        }
        bytes
    }
}

/// Keep active bindings and uniform buffer ownership until the corresponding
/// arena allocation may be reused. A canceled upload has no draw resources.
enum Retired {
    Cell(GpuCell),
    Upload(GeometryAllocation),
}

impl Retired {
    fn allocation(&self) -> &GeometryAllocation {
        match self {
            Self::Cell(cell) => &cell.allocation,
            Self::Upload(allocation) => allocation,
        }
    }

    fn into_resources(self) -> (GeometryAllocation, Option<CellUniform>) {
        match self {
            Self::Cell(cell) => (cell.allocation, Some(cell.uniform)),
            Self::Upload(allocation) => (allocation, None),
        }
    }
}

struct RetiredBatch {
    completion: Completion,
    cells: Vec<Retired>,
}

#[derive(Clone, Copy)]
struct Blocked {
    publication: Publication,
    config_epoch: u64,
    capacity_epoch: u64,
    detail: ResidencyBlock,
}

pub(super) struct Residency {
    pub arena: GeometryArena,
    pub active: HashMap<RenderHandle, Active>,
    pub uniform_pages: Option<UniformPages>,
    building: Option<Building>,
    blocked: HashMap<RenderHandle, Blocked>,
    retiring: Vec<Retired>,
    retired: VecDeque<RetiredBatch>,
    capacity_epoch: u64,
    last_admission: Option<RenderHandle>,
    scratch: Vec<u8>,
}

impl Residency {
    pub fn new(device: &wgpu::Device, limits: ResidencyLimits, batch_uniforms: bool) -> Self {
        Self {
            arena: GeometryArena::new(device, limits.max_arena_pages, limits.max_arena_bytes),
            active: HashMap::new(),
            uniform_pages: batch_uniforms.then(|| UniformPages::new(device)),
            building: None,
            blocked: HashMap::new(),
            retiring: Vec::new(),
            retired: VecDeque::new(),
            capacity_epoch: 0,
            last_admission: None,
            scratch: Vec::new(),
        }
    }

    pub fn after_submit(&mut self, queue: &wgpu::Queue) {
        let building = self
            .building
            .as_mut()
            .filter(|building| building.needs_fence());
        if building.is_none() && self.retiring.is_empty() {
            return;
        }
        let completion = Arc::new(AtomicBool::new(false));
        if let Some(building) = building {
            building.completion = Some(Arc::clone(&completion));
        }
        if !self.retiring.is_empty() {
            self.retired.push_back(RetiredBatch {
                completion: Arc::clone(&completion),
                cells: std::mem::take(&mut self.retiring),
            });
        }
        queue.on_submitted_work_done(move || completion.store(true, Ordering::Release));
    }

    fn poll(&mut self, device: &wgpu::Device) -> Result<(), VoxelSceneError> {
        if !self.retired.is_empty()
            || self
                .building
                .as_ref()
                .is_some_and(|build| build.completion.is_some())
        {
            // The callback, not the return status, is the completion proof. No wait in production.
            device
                .poll(wgpu::PollType::Poll)
                .map_err(VoxelSceneError::GpuPollFailed)?;
        }
        while self
            .retired
            .front()
            .is_some_and(|batch| batch.completion.load(Ordering::Acquire))
        {
            let batch = self.retired.pop_front().expect("front was checked");
            for cell in batch.cells {
                let (allocation, uniform) = cell.into_resources();
                if let (Some(pages), Some(uniform)) = (&mut self.uniform_pages, uniform) {
                    pages.release(uniform);
                }
                self.arena.release(allocation);
            }
            self.capacity_epoch += 1;
        }
        Ok(())
    }

    fn teardown(&mut self, frames: &[FrameEntity<'_>], config_epoch: u64) {
        let live = |handle| {
            frames
                .binary_search_by_key(&entity_key(handle), |frame| entity_key(frame.handle))
                .is_ok()
        };
        self.active.retain(|&handle, active| {
            if live(handle) {
                true
            } else {
                self.retiring
                    .extend(active.cells.drain().map(|(_, cell)| Retired::Cell(cell)));
                false
            }
        });
        self.blocked.retain(|&handle, _| live(handle));
        if self
            .building
            .as_ref()
            .is_some_and(|build| build.config_epoch != config_epoch || !live(build.entity))
        {
            let build = self.building.take().expect("checked above");
            for cell in build.changed {
                if cell.written == 0 {
                    self.arena.release(cell.allocation);
                    self.capacity_epoch += 1;
                } else {
                    self.retiring.push(Retired::Upload(cell.allocation));
                }
            }
        }
    }

    fn activate(
        &mut self,
        device: &wgpu::Device,
        rect: &RectDrawPipeline,
        template: &TemplateDrawPipeline,
    ) -> (u64, u64) {
        if !self.building.as_ref().is_some_and(Building::ready) {
            return (0, 0);
        }
        let build = self.building.take().expect("checked above");
        let active = self.active.entry(build.entity).or_insert_with(|| Active {
            publication: build.publication,
            bounds: None,
            cells: HashMap::new(),
            uniform_inputs: None,
            uniform_generation: 0,
        });
        let uploaded = build.changed.len() as u64;
        for coord in build.removed {
            if let Some(cell) = active.cells.remove(&coord) {
                self.retiring.push(Retired::Cell(cell));
            }
        }
        for cell in build.changed {
            let coord = cell.source.cell;
            let gpu = GpuCell::new(
                device,
                &self.arena,
                rect,
                template,
                cell,
                &mut self.uniform_pages,
            );
            if let Some(previous) = active.cells.insert(coord, gpu) {
                self.retiring.push(Retired::Cell(previous));
            }
        }
        active.bounds = build.bounds;
        active.publication = build.publication;
        (uploaded, u64::from(uploaded != 0))
    }

    pub fn last_block(&self, entity: RenderHandle) -> Option<ResidencyBlock> {
        Some(self.blocked.get(&entity)?.detail)
    }

    fn is_blocked(&self, frame: &FrameEntity<'_>, config_epoch: u64) -> bool {
        self.blocked.get(&frame.handle).is_some_and(|blocked| {
            blocked.publication == frame.publication
                && blocked.config_epoch == config_epoch
                && (blocked.capacity_epoch == self.capacity_epoch
                    || !matches!(
                        blocked.detail.reason,
                        ResidencyBlockReason::Capacity | ResidencyBlockReason::DeviceAllocation
                    ))
        })
    }

    fn matches_active(&self, frame: &FrameEntity<'_>) -> bool {
        self.active
            .get(&frame.handle)
            .is_some_and(|active| active.publication == frame.publication)
    }

    fn admit(
        &mut self,
        device: &wgpu::Device,
        frame: &FrameEntity<'_>,
        config_epoch: u64,
        budget: u64,
    ) -> Result<(), VoxelSceneError> {
        let active = self.active.get(&frame.handle);
        let mut changed = Vec::new();
        let mut resident_found = 0;
        for source in &frame.geometry.cells {
            let resident = active.and_then(|active| active.cells.get(&source.cell));
            resident_found += usize::from(resident.is_some());
            if resident.is_some_and(|cell| cell.source.as_ptr() == Arc::as_ptr(source)) {
                continue;
            }
            if source.material_groups().iter().any(|group| {
                group.key.render_class != voxel::surface_ir::codec::RenderClass::Opaque
            }) {
                return Err(VoxelSceneError::UnsupportedMaterialInterface);
            }
            changed.push(Arc::clone(source));
        }
        let mut reserved = Vec::<BuildingCell>::with_capacity(changed.len());
        for source in changed {
            let allocation = if budget < wgpu::COPY_BUFFER_ALIGNMENT {
                Err(ResidencyBlockReason::UploadBudgetTooSmall)
            } else {
                self.arena
                    .reserve_sizes(device, upload::sizes(&source))
                    .map_err(|err| match err {
                        ArenaError::Capacity => ResidencyBlockReason::Capacity,
                        ArenaError::TooLarge => ResidencyBlockReason::TooLarge,
                        ArenaError::DeviceAllocation => ResidencyBlockReason::DeviceAllocation,
                        ArenaError::InvalidSizes => ResidencyBlockReason::InvalidSizes,
                    })
            };
            let allocation = match allocation {
                Ok(allocation) => allocation,
                Err(reason) => {
                    // Reserve the complete delta before the first byte is written.
                    // Failure cannot pin a partially uploaded, impossible snapshot.
                    for cell in reserved {
                        self.arena.release(cell.allocation);
                    }
                    let detail = ResidencyBlock {
                        cell: source.cell,
                        reason,
                    };
                    self.blocked.insert(
                        frame.handle,
                        Blocked {
                            publication: frame.publication,
                            config_epoch,
                            capacity_epoch: self.capacity_epoch,
                            detail,
                        },
                    );
                    return Ok(());
                }
            };
            reserved.push(BuildingCell {
                source,
                allocation,
                written: 0,
            });
        }
        let removed = active
            .filter(|active| resident_found != active.cells.len())
            .into_iter()
            .flat_map(|active| active.cells.keys().copied())
            .filter(|&coord| frame.geometry.cells.lookup(coord).is_none())
            .collect();
        self.blocked.remove(&frame.handle);
        self.last_admission = Some(frame.handle);
        self.building = Some(Building {
            entity: frame.handle,
            publication: frame.publication,
            config_epoch,
            bounds: frame.geometry.bounds,
            changed: reserved,
            removed,
            next_cell: 0,
            completion: None,
        });
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        rect: &RectDrawPipeline,
        template: &TemplateDrawPipeline,
        frames: &[FrameEntity<'_>],
        config_epoch: u64,
        config: crate::scene::BuildConfig,
        budget: u64,
    ) -> Result<(u64, u64, u64), VoxelSceneError> {
        self.poll(device)?;
        self.teardown(frames, config_epoch);
        let (mut activated_cells, mut activated_batches) = self.activate(device, rect, template);
        if self.building.is_none() {
            // One frozen transaction at a time avoids deadlocks from partial
            // admissions. Round-robin preserves progress for a quiet entity in
            // the presence of independently changing hot entities.
            let first = self.last_admission.map_or(0, |last| {
                frames.partition_point(|frame| entity_key(frame.handle) <= entity_key(last))
            });
            for frame in frames[first..].iter().chain(&frames[..first]) {
                if frame.geometry.config != config
                    || self.matches_active(frame)
                    || self.is_blocked(frame, config_epoch)
                {
                    continue;
                }
                self.admit(device, frame, config_epoch, budget)?;
                if self.building.is_some() {
                    let (cells, batches) = self.activate(device, rect, template);
                    activated_cells += cells;
                    activated_batches += batches;
                    if self.building.is_some() {
                        break;
                    }
                }
            }
        }
        let bytes = self.building.as_mut().map_or(0, |building| {
            building.upload(&self.arena, queue, budget, &mut self.scratch)
        });
        Ok((bytes, activated_cells, activated_batches))
    }

    pub fn counts(&self, frames: &[FrameEntity<'_>], config_epoch: u64) -> (usize, usize) {
        let pending = frames
            .iter()
            .filter(|frame| !self.matches_active(frame))
            .count();
        let blocked = frames
            .iter()
            .filter(|frame| self.is_blocked(frame, config_epoch))
            .count();
        (pending, blocked)
    }

    pub fn bytes(&self) -> (u64, u64, u64, u64) {
        let building = self.building.as_ref().map_or(0, |building| {
            building
                .changed
                .iter()
                .map(|cell| cell.allocation.charged_bytes())
                .sum()
        });
        let retired = self
            .retiring
            .iter()
            .chain(self.retired.iter().flat_map(|batch| &batch.cells));
        let (retired_bytes, retired_uniforms) = retired.fold((0, 0), |(bytes, uniforms), cell| {
            (
                bytes + cell.allocation().charged_bytes(),
                uniforms
                    + if matches!(cell, Retired::Cell(_)) {
                        UNIFORM_BYTES
                    } else {
                        0
                    },
            )
        });
        (
            self.arena.charged_bytes() - building - retired_bytes,
            building,
            retired_bytes,
            retired_uniforms,
        )
    }
}

use crate::{
    Camera, Material, MeshLod, PartPageSize, SceneStats, Vertex,
    parts::{Assets, MeshSource, Page, Pages, PartStats, Patch, Projection, Scans, StageError},
};
use bootstarp_render::scene::{LogicalEntityId, RigidPose};
use glam::{DMat4, DVec3};
use isleward_logic::{
    logic::{SpatialId, SpatialSnapshot, WorldId},
    part::{PartType, PartVersion},
};
use part_render::PartPipeline;
use render_view::{GBuffer, GeometryPass};
use std::{
    collections::{BTreeMap, VecDeque},
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
};
use voxel::ModelVersion;
use voxel_render::gpu::compiled::{GpuScene, SceneEntity, StreamPlan};

mod model;
mod view;
pub use view::{OverlayFrame, RenderView};

#[derive(Debug, PartialEq, Eq)]
pub enum Publication {
    Current,
    WaitingForVoxels(SpatialId),
    WaitingForMesh(String),
}

#[derive(Clone)]
struct Content {
    family: SpatialId,
    revision: u64,
    rotor_head: bool,
    voxels: Arc<ModelVersion>,
    parts: Arc<PartVersion>,
}

impl Content {
    fn matches(&self, state: &SpatialSnapshot) -> bool {
        Arc::ptr_eq(&self.voxels, &state.voxels) && Arc::ptr_eq(&self.parts, &state.parts)
    }

    fn validate(&self, state: &SpatialSnapshot) -> Result<(), String> {
        let valid_model = |old, new, same| new > old || (new == old && same);
        if state.family != self.family
            || state.structure_revision < self.revision
            || (state.structure_revision == self.revision) != self.matches(state)
            || !valid_model(
                self.voxels.version(),
                state.voxels.version(),
                Arc::ptr_eq(&self.voxels, &state.voxels),
            )
            || !valid_model(
                self.parts.version(),
                state.parts.version(),
                Arc::ptr_eq(&self.parts, &state.parts),
            )
        {
            return Err(format!("stale or divergent structure {:?}", state.id));
        }
        Ok(())
    }
}

struct Extract<'a> {
    state: &'a SpatialSnapshot,
    family: SpatialId,
    pose: RigidPose,
}

type Frame<'a> = BTreeMap<SpatialId, Extract<'a>>;

struct Resident {
    family: SpatialId,
    content: Content,
    pages: Pages,
    pose: RigidPose,
    dial_visible: bool,
}

struct Stream {
    id: SpatialId,
    target: Arc<ModelVersion>,
    plan: StreamPlan,
}

struct Retired {
    after: u64,
    complete: Arc<AtomicBool>,
    pages: Vec<Page>,
}

pub struct RenderScene {
    device: wgpu::Device,
    queue: wgpu::Queue,
    voxels: GpuScene,
    pipeline: Option<PartPipeline>,
    voxel_models: OnceLock<voxel_render::VoxelModelPipeline>,
    part_models: OnceLock<Arc<PartPipeline>>,
    assets: Assets,
    scans: Scans,
    active: BTreeMap<SpatialId, Resident>,
    requested: BTreeMap<SpatialId, Content>,
    world: Option<WorldId>,
    tick: u64,
    stream: Option<Stream>,
    staged: BTreeMap<SpatialId, Patch>,
    retired: VecDeque<Retired>,
    frame: u64,
    budget: u64,
    cull_parts: bool,
    part_lod: bool,
    stats: PartStats,
}

impl RenderScene {
    pub fn with_materials(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        materials: &[Material],
    ) -> Result<Self, String> {
        Self::with_part_page_size(device, queue, materials, PartPageSize::M16)
    }

    pub fn with_part_page_size(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        materials: &[Material],
        size: PartPageSize,
    ) -> Result<Self, String> {
        let voxels =
            GpuScene::with_materials(device, queue, materials).map_err(|e| e.to_string())?;
        Ok(Self {
            device: device.clone(),
            queue: queue.clone(),
            voxels,
            pipeline: None,
            voxel_models: OnceLock::new(),
            part_models: OnceLock::new(),
            assets: Assets::new(size),
            scans: Scans::default(),
            active: BTreeMap::new(),
            requested: BTreeMap::new(),
            world: None,
            tick: 0,
            stream: None,
            staged: BTreeMap::new(),
            retired: VecDeque::new(),
            frame: 0,
            budget: 256 << 20,
            cull_parts: true,
            part_lod: true,
            stats: PartStats::default(),
        })
    }

    pub fn set_budgets(&mut self, voxel_bytes: u64, part_bytes: u64) {
        self.voxels.set_geometry_budget(voxel_bytes);
        self.budget = part_bytes;
        self.staged.clear();
        self.stats.candidate_bytes = 0;
        self.voxels.retry_failed();
    }

    pub fn set_part_culling(&mut self, enabled: bool) {
        self.cull_parts = enabled;
    }

    pub fn set_part_lod(&mut self, enabled: bool) {
        self.part_lod = enabled;
    }

    pub fn register_mesh(
        &mut self,
        definition: &PartType,
        vertices: &[Vertex],
        indices: &[u32],
    ) -> Result<(), String> {
        self.register_mesh_lods(definition, vertices, indices, &[])
    }

    pub fn register_mesh_lods(
        &mut self,
        definition: &PartType,
        vertices: &[Vertex],
        indices: &[u32],
        coarser: &[MeshLod<'_>],
    ) -> Result<(), String> {
        self.register_asset(definition, MeshSource::Rigid(vertices, indices, coarser))
    }

    pub fn register_tree(&mut self, definition: &PartType) -> Result<(), String> {
        self.register_tree_with_encoding(definition, crate::PieceEncoding::Compact)
    }

    pub fn register_rotor(
        &mut self,
        definition: &PartType,
        seat: (&[Vertex], &[u32]),
        assembled: (&[Vertex], &[u32]),
        dial: (&[Vertex], &[u32]),
    ) -> Result<(), String> {
        self.register_asset(
            definition,
            MeshSource::Rotor {
                seat,
                assembled,
                dial,
            },
        )
    }

    pub fn register_tree_with_encoding(
        &mut self,
        definition: &PartType,
        encoding: crate::PieceEncoding,
    ) -> Result<(), String> {
        self.register_asset(definition, MeshSource::tree(encoding))
    }

    fn register_asset(
        &mut self,
        definition: &PartType,
        source: MeshSource<'_>,
    ) -> Result<(), String> {
        if source.bytes() > self.budget.saturating_sub(self.stats.resident_bytes()) {
            self.drop_previews();
        }
        let remaining = self.budget.saturating_sub(self.stats.resident_bytes());
        let (bytes, levels) = self
            .assets
            .register(&self.device, definition, source, remaining)?;
        self.pipeline
            .get_or_insert_with(|| PartPipeline::new(&self.device, self.voxels.parent_layout()));
        self.stats.mesh_bytes += bytes;
        self.stats.meshes += 1;
        self.stats.mesh_levels += levels;
        self.stats.peak_bytes = self.stats.peak_bytes.max(self.stats.resident_bytes());
        Ok(())
    }

    fn extract<'a>(
        &mut self,
        tick: u64,
        states: &[&'a SpatialSnapshot],
    ) -> Result<Frame<'a>, String> {
        if tick < self.tick {
            return Err("out-of-order scene extract".into());
        }
        // The GPU scene uses world-local IDs, including during an empty subscription.
        let mut world = self.world;
        let mut frame = Frame::new();
        let mut families = BTreeMap::<SpatialId, usize>::new();
        for &state in states {
            if *world.get_or_insert(state.id.world()) != state.id.world() {
                return Err("foreign simulation world".into());
            }
            if state.tick != tick {
                return Err("mixed simulation ticks".into());
            }
            if let Some(previous) = self.requested.get(&state.id) {
                previous.validate(state)?;
            } else if let Some(old) = self.active.get(&state.id) {
                old.content.validate(state)?;
            }
            if state.family.world() != state.id.world() {
                return Err("foreign structure family".into());
            }
            *families.entry(state.family).or_default() += 1;
            let pose = RigidPose::new(state.pose.translation, state.pose.rotation)
                .map_err(|_| "invalid spatial pose")?;
            if frame
                .insert(
                    state.id,
                    Extract {
                        state,
                        family: state.family,
                        pose,
                    },
                )
                .is_some()
            {
                return Err("duplicate spatial identity".into());
            }
        }
        if states
            .iter()
            .any(|s| families[&s.family] != s.family_size())
        {
            return Err("incomplete structure family".into());
        }
        self.world = world;
        self.tick = tick;
        self.requested.retain(|id, _| frame.contains_key(id));
        for (&id, e) in &frame {
            let state = e.state;
            if self.requested.get(&id).is_none_or(|c| !c.matches(state)) {
                self.requested.insert(
                    id,
                    Content {
                        family: state.family,
                        revision: state.structure_revision,
                        rotor_head: state.rotor_head().is_some(),
                        voxels: state.voxels.clone(),
                        parts: state.parts.clone(),
                    },
                );
            }
        }
        Ok(frame)
    }

    fn drop_previews(&mut self) -> bool {
        let before = self.stats.candidate_bytes;
        self.staged.retain(|id, patch| {
            let confirmed = self
                .requested
                .get(id)
                .is_some_and(|c| Arc::ptr_eq(&c.parts, &patch.target));
            if !confirmed {
                self.stats.candidate_bytes -= patch.bytes;
            }
            confirmed
        });
        before != self.stats.candidate_bytes
    }

    fn stage_parts(&mut self, frame: &Frame<'_>) -> Result<(), StageError> {
        self.staged.retain(|id, patch| {
            let keep = frame.get(id).is_some_and(|e| {
                let current = &e.state.parts;
                Arc::ptr_eq(&patch.target, current)
                    || e.state.part_candidate.as_ref().is_some_and(|p| {
                        Arc::ptr_eq(p, &patch.target)
                            && self
                                .active
                                .get(id)
                                .is_some_and(|a| Arc::ptr_eq(&a.content.parts, current))
                    })
            });
            if !keep {
                self.stats.candidate_bytes -= patch.bytes;
            }
            keep
        });
        for (&id, e) in frame {
            if self.staged.contains_key(&id)
                || self
                    .active
                    .get(&id)
                    .is_some_and(|a| Arc::ptr_eq(&a.content.parts, &e.state.parts))
            {
                continue;
            }
            match self.stage(id, &e.state.parts) {
                Err(StageError::Budget) if self.drop_previews() => {
                    self.stage(id, &e.state.parts)?
                }
                result => result?,
            }
        }
        for (&id, e) in frame {
            if let Some(future) = &e.state.part_candidate
                && !self.staged.contains_key(&id)
                && future.changes_since(&e.state.parts).is_some()
            {
                // Previews are expendable; only a confirmed request may block publication.
                let _ = self.stage(id, future);
            }
        }
        Ok(())
    }

    fn stage(&mut self, id: SpatialId, target: &Arc<PartVersion>) -> Result<(), StageError> {
        let old = self.active.get(&id).map(|a| (&a.content.parts, &a.pages));
        let patch = Patch::build(
            &self.device,
            self.pipeline.as_ref(),
            &self.assets,
            old,
            target,
            self.budget.saturating_sub(self.stats.resident_bytes()),
            &mut self.stats,
        )?;
        self.stats.candidate_bytes += patch.bytes;
        self.staged.insert(id, patch);
        Ok(())
    }

    fn select_stream(&mut self, frame: &Frame<'_>) -> Result<(), String> {
        // The voxel compiler can commit foreground work before a stream fails. Never
        // give it an unrelated foreground change and a pending release together.
        if frame.len() != self.active.len() || frame.keys().ne(self.active.keys()) {
            self.stream = None;
            return Ok(());
        }
        let mut changes = frame
            .iter()
            .filter(|(id, e)| !Arc::ptr_eq(&self.active[id].content.voxels, &e.state.voxels));
        let next = if let Some((&id, e)) = changes.next() {
            let old = &self.active[&id].content;
            let authorized = self
                .stream
                .as_ref()
                .is_some_and(|p| p.id == id && Arc::ptr_eq(&p.target, &e.state.voxels));
            if changes.next().is_none()
                && (authorized
                    || (!Arc::ptr_eq(&old.parts, &e.state.parts)
                        && e.state.voxels.follows(&old.voxels)))
            {
                Some((id, &e.state.voxels))
            } else {
                None
            }
        } else {
            frame
                .iter()
                .find_map(|(&id, e)| e.state.candidate.as_ref().map(|v| (id, v)))
        };
        let Some((id, target)) = next else {
            self.stream = None;
            return Ok(());
        };
        if self
            .stream
            .as_ref()
            .is_none_or(|s| s.id != id || !Arc::ptr_eq(&s.target, target))
        {
            let plan = StreamPlan::for_successor(
                LogicalEntityId(id.get()),
                &self.active[&id].content.voxels,
                target,
            )
            .ok_or("invalid projected voxel predecessor")?;
            self.stream = Some(Stream {
                id,
                target: target.clone(),
                plan,
            });
        }
        Ok(())
    }

    fn retain_active(
        &mut self,
        frame: &Frame<'_>,
        camera: &Camera,
        projection: DMat4,
    ) -> Result<(), String> {
        self.stream = None;
        let entities: Vec<_> = self
            .active
            .iter()
            .map(|(&id, a)| SceneEntity {
                id: LogicalEntityId(id.get()),
                model: &a.content.voxels,
                pose: frame.get(&id).map_or(a.pose, |e| e.pose),
            })
            .collect();
        self.voxels
            .prepare(
                &self.device,
                &self.queue,
                &entities,
                camera.position,
                projection,
            )
            .map_err(|e| e.to_string())?;
        for (id, resident) in &mut self.active {
            if let Some(e) = frame.get(id) {
                resident.pose = e.pose;
            }
        }
        self.select_parts(camera, projection);
        Ok(())
    }

    pub fn prepare(
        &mut self,
        tick: u64,
        states: &[&SpatialSnapshot],
        camera: &Camera,
    ) -> Result<Publication, String> {
        let projection = camera.view_projection().ok_or("empty viewport")?;
        let frame = self.extract(tick, states)?;
        self.scans.clear();
        self.reap();
        if let Err(error) = self.stage_parts(&frame) {
            self.retain_active(&frame, camera, projection)?;
            return match error {
                StageError::Missing(name) => Ok(Publication::WaitingForMesh(name)),
                StageError::Budget => Err("part instance budget exceeded".into()),
                StageError::Invalid(error) => Err(error),
            };
        }
        self.select_stream(&frame)?;
        let entities: Vec<_> = frame
            .iter()
            .map(|(&id, e)| SceneEntity {
                id: LogicalEntityId(id.get()),
                model: &e.state.voxels,
                pose: e.pose,
            })
            .collect();
        let mut pending = None;
        if let Some(s) = &self.stream {
            let authorized = Arc::ptr_eq(&s.target, &frame[&s.id].state.voxels);
            let ready = self
                .voxels
                .prepare_streaming(
                    &self.device,
                    &self.queue,
                    &entities,
                    camera.position,
                    projection,
                    (LogicalEntityId(s.id.get()), &s.plan),
                )
                .map_err(|e| e.to_string())?;
            if ready {
                self.stream = None;
            } else if authorized {
                pending = Some(s.id);
            }
        } else if let Err(error) = self.voxels.prepare(
            &self.device,
            &self.queue,
            &entities,
            camera.position,
            projection,
        ) {
            self.retain_active(&frame, camera, projection)?;
            return Err(error.to_string());
        }
        let pending_family = pending.map(|id| frame[&id].family);
        self.publish(frame, pending_family);
        self.select_parts(camera, projection);
        for state in states {
            if state.active().len() != 0
                && let Some(parent) = self.active.get(&state.id)
            {
                self.scans.collect(state, &self.assets, &parent.pages);
            }
        }
        Ok(pending.map_or(Publication::Current, Publication::WaitingForVoxels))
    }

    fn select_parts(&mut self, camera: &Camera, projection: DMat4) {
        self.stats.visible_pages = 0;
        self.stats.visible_instances = 0;
        self.stats.lod_instances.fill(0);
        self.stats.lod_pages.fill(0);
        self.stats.triangles = 0;
        for (id, resident) in &mut self.active {
            if resident.pages.len() == 0 && !resident.content.rotor_head {
                continue;
            }
            let test = self
                .voxels
                .parent_bounds_test(LogicalEntityId(id.get()))
                .expect("published parent");
            if resident.content.rotor_head
                && let Some(dial) = &self.assets.dial
            {
                resident.dial_visible = !self.cull_parts || test(dial.min, dial.max);
                if resident.dial_visible {
                    self.stats.triangles += dial.triangles;
                }
            }
            let lod = self
                .part_lod
                .then(|| Projection::new(camera, projection, resident.pose));
            resident.pages.select(
                &self.assets,
                lod,
                |lo, hi| !self.cull_parts || test(lo, hi),
                &mut self.stats,
            );
        }
    }

    fn publish(&mut self, frame: Frame<'_>, pending_family: Option<SpatialId>) {
        let mut retired = Vec::new();
        for (_, old) in self.active.extract_if(.., |id, old| {
            !frame.contains_key(id) && pending_family != Some(old.family)
        }) {
            self.stats.instances -= old.content.parts.len();
            self.stats.pages -= old.pages.len();
            old.pages.retire(&mut retired);
        }
        for (id, e) in frame {
            if pending_family == Some(e.family) {
                if let Some(old) = self.active.get_mut(&id) {
                    old.pose = e.pose;
                }
                continue;
            }
            if let Some(old) = self.active.get_mut(&id) {
                old.pose = e.pose;
                if old.content.matches(e.state) {
                    continue;
                }
            }
            let content = self.requested[&id].clone();
            let mut pages = Pages::default();
            if let Some(old) = self.active.remove(&id) {
                self.stats.instances -= old.content.parts.len();
                self.stats.pages -= old.pages.len();
                pages = old.pages;
            }
            if self
                .staged
                .get(&id)
                .is_some_and(|patch| Arc::ptr_eq(&patch.target, &content.parts))
            {
                let patch = self.staged.remove(&id).unwrap();
                self.stats.candidate_bytes -= patch.bytes;
                self.stats.active_bytes += patch.bytes;
                patch.apply(&mut pages, &mut retired);
            }
            self.stats.instances += content.parts.len();
            self.stats.pages += pages.len();
            self.active.insert(
                id,
                Resident {
                    family: e.family,
                    content,
                    pages,
                    pose: e.pose,
                    dial_visible: false,
                },
            );
        }
        if retired.is_empty() {
            return;
        }
        let bytes: u64 = retired.iter().map(Page::bytes).sum();
        self.stats.active_bytes -= bytes;
        self.stats.retired_bytes += bytes;
        let complete = Arc::new(AtomicBool::new(false));
        let signal = complete.clone();
        self.queue
            .on_submitted_work_done(move || signal.store(true, Ordering::Release));
        self.retired.push_back(Retired {
            after: self.frame + 2,
            complete,
            pages: retired,
        });
    }

    fn reap(&mut self) {
        self.frame += 1;
        while self
            .retired
            .front()
            .is_some_and(|r| r.after <= self.frame && r.complete.load(Ordering::Acquire))
        {
            let retired = self.retired.pop_front().unwrap();
            self.stats.retired_bytes -= retired.pages.iter().map(Page::bytes).sum::<u64>();
        }
    }

    pub fn stats(&self) -> SceneStats {
        self.voxels.stats()
    }
    pub fn part_stats(&self) -> PartStats {
        self.stats
    }
    fn preview_parent_binding(&self, id: SpatialId) -> Option<&wgpu::BindGroup> {
        self.active.get(&id)?;
        self.voxels.parent_binding(LogicalEntityId(id.get()))
    }
    pub fn part_bounds(&self, id: SpatialId) -> Option<(DVec3, DVec3)> {
        self.active.get(&id)?.pages.bounds()
    }
    pub fn published_structure(&self, id: SpatialId) -> Option<u64> {
        Some(self.active.get(&id)?.content.revision)
    }
    pub fn published_revision(&self, id: SpatialId) -> Option<u64> {
        self.active.get(&id)?;
        self.voxels.published_revision(LogicalEntityId(id.get()))
    }
    pub fn awaiting_commit(&self, id: SpatialId) -> bool {
        self.world == Some(id.world()) && self.voxels.awaiting_commit(LogicalEntityId(id.get()))
    }
    pub fn planned_revision(&self) -> Option<u64> {
        Some(self.stream.as_ref()?.target.version())
    }
    pub fn set_wireframe(&mut self, enabled: bool) {
        self.voxels.set_wireframe(enabled);
    }
    pub fn finish_profile(&self) {
        self.voxels.finish_profile(&self.queue);
    }
    pub fn retry_failed(&mut self) {
        self.voxels.retry_failed();
    }
}

impl GeometryPass for RenderScene {
    fn draw_geometry(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &GBuffer,
        timestamps: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        self.voxels.draw_with(encoder, target, timestamps, |pass| {
            let Some(pipeline) = &self.pipeline else {
                return;
            };
            for (&id, resident) in &self.active {
                let parent = self
                    .voxels
                    .parent_binding(LogicalEntityId(id.get()))
                    .expect("published parent");
                resident.pages.draw(pipeline, pass, parent, &self.assets);
                if resident.dial_visible
                    && let Some(dial) = &self.assets.dial
                {
                    pipeline.draw(pass, parent, &dial.mesh, &dial.instances);
                }
            }
        });
    }

    fn has_transparency(&self) -> bool {
        self.voxels.has_transparency()
    }

    fn draw_transparency(&self, pass: &mut wgpu::RenderPass<'_>, format: wgpu::TextureFormat) {
        self.voxels.draw_transparency(pass, format);
    }
}

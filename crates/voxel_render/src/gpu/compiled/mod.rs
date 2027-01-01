//! 直接消费模型快照的 GPU 表面编译路径。主机只组织稀疏输入、读取每批末尾的
//! 计数/故障，并在整组页面有效后交换驻留目录；不读取 halo 或几何。

mod build;
mod draw;
mod gather;
mod input;
mod packed;

use std::{
    collections::BTreeMap,
    fmt,
    sync::{Arc, Weak},
};

use bootstarp_render::scene::{LogicalEntityId, RigidPose};
use glam::{DMat4, DVec3};
use voxel::{VoxelModel, model::ModelVersion};

use super::{GBuffer, material::Material, scene_shared::mesh::MeshCompiler};
pub use build::StreamPlan;
use build::{BuildContext, DrawPageKey, PendingPage, ResidentPage, Workspace};
pub use draw::PreviewParent;
pub(crate) use draw::model;
use draw::{Draw, EntityDraw, FrameTransform};

const GEOMETRY_BUDGET: u64 = 256 << 20;

pub trait SceneSource: Send + Sync {
    fn snapshot(&self) -> Arc<ModelVersion>;
}

impl SceneSource for VoxelModel {
    fn snapshot(&self) -> Arc<ModelVersion> {
        VoxelModel::snapshot(self)
    }
}

impl SceneSource for Arc<ModelVersion> {
    fn snapshot(&self) -> Arc<ModelVersion> {
        self.clone()
    }
}

/// 同一身份的前向版本必须属于同一模型谱系；独立模型替换必须取得新身份。
/// 姿态不属于几何版本。
pub struct SceneEntity<'a> {
    pub id: LogicalEntityId,
    pub model: &'a dyn SceneSource,
    pub pose: RigidPose,
}

/// 通过整波批尾及容量检查的累计输出；不是当前驻留量，也不保证事务最终发布。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OutputStats {
    pub batches: u64,
    pub empty_batches: u64,
    pub quads: u64,
    pub slopes: u64,
    /// 两路输出缓冲累计分配量，含空流最小绑定，不含 scratch、目录和持久记录。
    pub reserved_bytes: u64,
}

/// 已发布几何、累计编译工作量及主机调度诊断。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SceneStats {
    /// 成功发布的场景几何事务数（不含姿态和线框变更）。
    pub revision: u64,
    pub entities: usize,
    /// 已发布的非空源宏页，包括完全遮挡而不占图元缓冲的宏页。
    pub pages: usize,
    /// 已发布宏页里的非空源 Chunk8 数，不是模型底层的 32³ 存储槽数。
    pub chunks: usize,
    pub quads: u64,
    pub slopes: u64,
    /// 已驻留的扩展着色桶图元，包含混合块中的普通材质。
    pub extended_records: u64,
    /// 当前图元缓冲实际分配字节（不含驱动内部对齐）。
    pub geometry_bytes: u64,
    /// 已发布及构建中图元缓冲的峰值。
    pub peak_geometry_bytes: u64,
    /// 编译临时缓冲预留的累计峰值上界，含仍在途的紧凑化输入；不是物理显存。
    pub peak_work_bytes: u64,
    /// 已提交的 compute dispatch 次数，含 Gather、编译和 GPU 紧凑化。
    pub dispatches: u64,
    /// 已提交的 GPU halo 装配 dispatch 次数。
    pub gather_dispatches: u64,
    /// 已提交的编译波次数；每波只读取一次打包后的批尾元数据。
    pub compile_waves: u64,
    /// 其中由跨帧候选提交的波次数。
    pub stream_waves: u64,
    /// 后台实际提交的 Chunk8 数。
    pub stream_chunks: u64,
    /// 尚未发布的跨帧候选图元缓冲字节，不含临时工作区。
    pub stream_geometry_bytes: u64,
    pub compile_batches: u64,
    pub compiled_chunks: u64,
    pub output: OutputStats,
    /// 已提交的打包字和块原点字节，不含 GPU 内部生成的 halo。
    pub input_bytes: u64,
    /// 已提交的混合 Brick4 载荷字节，不含目录、头、256 项渲染分类表或块原点。
    pub packed_payload_bytes: u64,
    /// 实际校验或构建失败次数；同一已缓存错误不会逐帧重编或重复计数。
    pub faults: u64,
    /// 最近一次 GPU 批故障位（未遇到为 0）。
    pub last_gpu_faults: u32,

    /// 主机阻塞等待编译回执或临时资源的次数。
    pub compile_waits: u64,
    /// 成功提交的紧凑化波次数，不计入 `compile_waves`。
    pub compact_waves: u64,
    /// 已提交但未被主机按序消费的编译票据累计高水，不表示 GPU 同时执行波次。
    pub peak_compile_waves_in_flight: u64,
    /// 最近一次进入编译路径时的在途票据高水；纯运动、缓存故障不改此快照。
    pub last_compile_peak_waves_in_flight: u64,
    /// 最近一次进入编译路径时的工作预留字节高水；纯运动、缓存故障不改此快照。
    pub last_compile_peak_work_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledSceneError(String);

impl CompiledSceneError {
    fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl fmt::Display for CompiledSceneError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "GPU voxel scene: {}", self.0)
    }
}

impl std::error::Error for CompiledSceneError {}

struct ResidentEntity {
    source: Arc<ModelVersion>,
    pages: BTreeMap<DrawPageKey, ResidentPage>,
    draw: EntityDraw,
}

impl ResidentEntity {
    fn pack_draws(&mut self) {
        draw::pack(self.pages.values_mut().flat_map(|page| &mut page.batches));
    }

    fn matches(&self, source: &Arc<ModelVersion>) -> bool {
        Arc::ptr_eq(&self.source, source)
    }
}

struct FrameEntity {
    source: Arc<ModelVersion>,
    transform: FrameTransform,
}

#[derive(Clone, Copy)]
struct StreamTarget<'a> {
    id: u64,
    plan: &'a StreamPlan,
    authorized: bool,
}

struct Change {
    source: Arc<ModelVersion>,
    replace: bool,
    pages: BTreeMap<DrawPageKey, PendingPage>,
}

struct FailedRequest {
    skip: Option<u64>,
    sources: BTreeMap<u64, Weak<ModelVersion>>,
    error: CompiledSceneError,
}

impl FailedRequest {
    fn matches(&self, frame: &BTreeMap<u64, FrameEntity>) -> bool {
        self.sources.len() == frame.len()
            && self
                .sources
                .iter()
                .zip(frame)
                .all(|((id, old), (candidate, new))| {
                    id == candidate && old.as_ptr() == Arc::as_ptr(&new.source)
                })
    }
}

/// GPU 构建与 GBuffer 绘制场景。`prepare` 与随后的 `draw` 应使用同一设备/队列，
/// 每帧绘制命令应在下一次准备前提交。
pub struct GpuScene {
    device: wgpu::Device,
    compiler: MeshCompiler,
    draw: Draw,
    workspace: Workspace,
    entities: BTreeMap<u64, ResidentEntity>,
    glass_pages: Vec<(u64, DrawPageKey)>,
    stats: SceneStats,
    failed: Option<FailedRequest>,
    stream_failed: Option<(u64, Weak<ModelVersion>, CompiledSceneError)>,
    geometry_budget: u64,
}

impl GpuScene {
    pub fn material_bind_group(&self) -> &wgpu::BindGroup {
        &self.draw.materials.bind
    }

    pub fn new(device: &wgpu::Device) -> Result<Self, CompiledSceneError> {
        Self::create(device, None)
    }

    pub fn with_materials(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        materials: &[Material],
    ) -> Result<Self, CompiledSceneError> {
        Self::create(device, Some((queue, materials)))
    }

    fn create(
        device: &wgpu::Device,
        content: Option<(&wgpu::Queue, &[Material])>,
    ) -> Result<Self, CompiledSceneError> {
        let draw = Draw::with_materials(device, content)
            .map_err(|error| CompiledSceneError::new(error.to_string()))?;
        let rules = draw.materials.complexity.build_rules();
        let compiler = MeshCompiler::with_glass(
            device,
            rules
                .classes
                .contains(&voxel::surface_ir::codec::RenderClass::Blend),
        )
        .map_err(|error| CompiledSceneError::new(error.to_string()))?;
        let workspace = Workspace::new(device, rules)?;
        Ok(Self {
            device: device.clone(),
            compiler,
            draw,
            workspace,
            entities: BTreeMap::new(),
            glass_pages: Vec::new(),
            stats: SceneStats::default(),
            failed: None,
            stream_failed: None,
            geometry_budget: GEOMETRY_BUDGET,
        })
    }

    /// 输入针对此帧完整的实体集合。`view_projection` 仅含视图旋转及反向深度投影，
    /// 不得再次包含 `camera` 平移。运动帧只更新实体 uniform，无 GPU 等待。
    ///
    /// 首次构建和几何修改以有界 FIFO 消费各编译波次尾项元数据；`Ok` 后全部实体版本
    /// 均已发布，紧凑化提交在随后的绘制之前。失败保留旧目录和旧变换，且不会
    /// 对未变化的失败快照隐式重试；恢复资源后可显式调用 [`Self::retry_failed`]。
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        entities: &[SceneEntity<'_>],
        camera: DVec3,
        view_projection: DMat4,
    ) -> Result<(), CompiledSceneError> {
        self.prepare_frame(device, queue, entities, (camera, view_projection), None)
            .map(|_| ())
    }

    /// 完整集合中的一个实体跨帧构建，其余实体仍即时发布。返回 true 表示
    /// 指定快照已可绘制。后台每次至多派发一波，不主动等待；旧代跟随当前姿态。
    /// `StreamPlan::for_precise_edit` 允许输入仍为基版，此时即使已就绪也不发布。
    /// 切换目标或调用 prepare 将取消候选。后台失败不回滚已成功的前台事务。
    pub fn prepare_streaming(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        entities: &[SceneEntity<'_>],
        camera: DVec3,
        view_projection: DMat4,
        target: (LogicalEntityId, &StreamPlan),
    ) -> Result<bool, CompiledSceneError> {
        self.prepare_frame(
            device,
            queue,
            entities,
            (camera, view_projection),
            Some(target),
        )
    }

    fn prepare_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        entities: &[SceneEntity<'_>],
        (camera, view_projection): (DVec3, DMat4),
        target: Option<(LogicalEntityId, &StreamPlan)>,
    ) -> Result<bool, CompiledSceneError> {
        let frame = match self.frame(device, entities, camera, view_projection) {
            Ok(frame) => frame,
            Err(error) => {
                self.stats.faults += 1;
                return Err(error);
            }
        };
        let target = target
            .map(|(id, plan)| self.stream_target(&frame, id.0, plan))
            .transpose()?
            .flatten();
        let skip = target.map(|t| t.id);
        self.workspace.reap_patch_sources();
        self.workspace.retain_stream(target);
        let changed = self.entities.keys().any(|id| !frame.contains_key(id))
            || frame.iter().any(|(&id, request)| {
                skip != Some(id)
                    && !self
                        .entities
                        .get(&id)
                        .is_some_and(|active| active.matches(&request.source))
            });
        if changed {
            self.prepare_foreground(queue, &frame, skip)?;
        }
        // A stream failure still leaves the foreground and old residents drawable at today's poses.
        let result = target.map_or(Ok(true), |target| {
            self.advance_stream(queue, target, changed)
        });
        self.draw.upload_transforms(
            queue,
            self.entities
                .iter_mut()
                .map(|(id, entity)| (&mut entity.draw, &frame[id].transform)),
        );
        result
    }

    fn stream_target<'a>(
        &mut self,
        frame: &BTreeMap<u64, FrameEntity>,
        id: u64,
        plan: &'a StreamPlan,
    ) -> Result<Option<StreamTarget<'a>>, CompiledSceneError> {
        let Some(request) = frame.get(&id) else {
            self.stats.faults += 1;
            return Err(CompiledSceneError::new(format!(
                "entity {id} missing from stream frame"
            )));
        };
        let authorized = Arc::ptr_eq(&request.source, &plan.source);
        let source_matches = match &plan.predecessor {
            None => authorized,
            Some((owner, base)) => {
                *owner == id && (authorized || Arc::ptr_eq(&request.source, base))
            }
        };
        if !source_matches {
            self.stats.faults += 1;
            return Err(CompiledSceneError::new(format!(
                "entity {id} stream plan source mismatch"
            )));
        }
        let active = self.entities.get(&id);
        if authorized && active.is_some_and(|old| old.matches(&plan.source)) {
            return Ok(None);
        }
        if let Some((_, base)) = &plan.predecessor
            && !active.is_some_and(|old| old.matches(base))
        {
            self.stats.faults += 1;
            return Err(CompiledSceneError::new(
                "staged edit requires its resident predecessor",
            ));
        }
        Ok(Some(StreamTarget {
            id,
            plan,
            authorized,
        }))
    }

    fn advance_stream(
        &mut self,
        queue: &wgpu::Queue,
        target: StreamTarget<'_>,
        changed: bool,
    ) -> Result<bool, CompiledSceneError> {
        let StreamTarget { id, plan, .. } = target;
        if let Some((failed_id, source, error)) = &self.stream_failed
            && *failed_id == id
            && source.as_ptr() == Arc::as_ptr(&plan.source)
        {
            return Err(error.clone());
        }
        let before = self.stats.compile_waves;
        let chunks = self.stats.compiled_chunks;
        if !changed {
            self.stats.last_compile_peak_waves_in_flight = 0;
            self.stats.last_compile_peak_work_bytes = 0;
        }
        let result = self.workspace.advance(
            BuildContext {
                device: &self.device,
                queue,
                compiler: &self.compiler,
                draw: &self.draw,
                stats: &mut self.stats,
                geometry_budget: self.geometry_budget,
            },
            target,
            &self.entities,
            changed,
        );
        self.stats.stream_waves += self.stats.compile_waves - before;
        self.stats.stream_chunks += self.stats.compiled_chunks - chunks;
        let completed = result.inspect_err(|error| {
            self.stats.faults += 1;
            self.stream_failed = Some((id, Arc::downgrade(&plan.source), error.clone()));
        })?;
        let Some(mut pages) = completed else {
            return Ok(false);
        };
        for page in pages.values_mut() {
            page.partition(&plan.source, &self.draw.materials.complexity);
        }
        if plan.predecessor.is_some() {
            let resident = self.entities.get_mut(&id).expect("validated predecessor");
            for key in &plan.removed {
                resident.pages.remove(key);
            }
            resident.pages.extend(pages);
            resident.source = plan.source.clone();
        } else {
            self.entities.insert(
                id,
                ResidentEntity {
                    source: plan.source.clone(),
                    pages,
                    draw: EntityDraw::default(),
                },
            );
        }
        self.entities.get_mut(&id).unwrap().pack_draws();
        self.refresh_stats();
        self.stream_failed = None;
        Ok(true)
    }

    fn prepare_foreground(
        &mut self,
        queue: &wgpu::Queue,
        frame: &BTreeMap<u64, FrameEntity>,
        skip: Option<u64>,
    ) -> Result<(), CompiledSceneError> {
        if let Some(failed) = &self.failed
            && failed.skip == skip
            && failed.matches(frame)
        {
            return Err(failed.error.clone());
        }
        let changes = self.build_changes(queue, frame, skip);
        match changes {
            Ok(changes) => {
                self.entities.retain(|id, _| frame.contains_key(id));
                self.publish(changes);
                self.failed = None;
                Ok(())
            }
            Err(error) => {
                self.stats.faults += 1;
                self.failed = Some(FailedRequest {
                    skip,
                    sources: frame
                        .iter()
                        .map(|(&id, request)| (id, Arc::downgrade(&request.source)))
                        .collect(),
                    error: error.clone(),
                });
                Err(error)
            }
        }
    }

    fn frame(
        &self,
        device: &wgpu::Device,
        entities: &[SceneEntity<'_>],
        camera: DVec3,
        view_projection: DMat4,
    ) -> Result<BTreeMap<u64, FrameEntity>, CompiledSceneError> {
        if device != &self.device {
            return Err(CompiledSceneError::new("prepare uses a different device"));
        }
        if !camera.is_finite() || !view_projection.as_mat4().is_finite() {
            return Err(CompiledSceneError::new("invalid camera or view projection"));
        }
        let mut frame = BTreeMap::new();
        for entity in entities {
            let id = entity.id.0;
            let source = entity.model.snapshot();
            if let Some(old) = self.entities.get(&id)
                && source.version() < old.source.version()
            {
                return Err(CompiledSceneError::new(format!(
                    "entity {id} source revision regressed from {} to {}",
                    old.source.version(),
                    source.version(),
                )));
            }
            let transform = FrameTransform::new(entity.pose, camera, view_projection)
                .map_err(|error| CompiledSceneError::new(error.to_string()))?;
            if frame
                .insert(id, FrameEntity { source, transform })
                .is_some()
            {
                return Err(CompiledSceneError::new(format!("duplicate entity {id}")));
            }
        }
        Ok(frame)
    }

    fn build_changes(
        &mut self,
        queue: &wgpu::Queue,
        frame: &BTreeMap<u64, FrameEntity>,
        skip: Option<u64>,
    ) -> Result<BTreeMap<u64, Change>, CompiledSceneError> {
        let mut changes: BTreeMap<_, _> = frame
            .iter()
            .filter_map(|(&id, request)| {
                let active = self.entities.get(&id);
                if skip == Some(id) || active.is_some_and(|old| old.matches(&request.source)) {
                    return None;
                }
                let base = active
                    .map(|e| &e.source)
                    .filter(|base| request.source.follows(base));
                let pages = base.map_or_else(
                    || build::plan(&request.source, None),
                    |base| build::patch_plan(base, &request.source),
                );
                Some((
                    id,
                    Change {
                        source: request.source.clone(),
                        replace: base.is_none(),
                        pages,
                    },
                ))
            })
            .collect();
        self.stats.last_compile_peak_waves_in_flight = 0;
        self.stats.last_compile_peak_work_bytes = 0;
        let mut built = self.workspace.compile(
            BuildContext {
                device: &self.device,
                queue,
                compiler: &self.compiler,
                draw: &self.draw,
                stats: &mut self.stats,
                geometry_budget: self.geometry_budget,
            },
            &changes,
            &self.entities,
        )?;
        for (&id, change) in &mut changes {
            for (&key, page) in &mut change.pages {
                if let Some(layout) = page.layout.take() {
                    page.chunks = layout;
                }
                if !page.chunks.is_empty() {
                    page.resident = built
                        .remove(&(id, key))
                        .filter(|candidate| candidate.chunks == page.chunks.len())
                        .ok_or_else(|| {
                            CompiledSceneError::new(format!(
                                "entity {id} page {key:?}: missing compiled chunks"
                            ))
                        })?;
                }
            }
        }
        if !built.is_empty() {
            return Err(CompiledSceneError::new("unexpected compiled pages"));
        }
        Ok(changes)
    }

    fn publish(&mut self, changes: BTreeMap<u64, Change>) {
        for (id, change) in changes {
            let resident = self.entities.entry(id).or_insert_with(|| ResidentEntity {
                source: change.source.clone(),
                pages: BTreeMap::new(),
                draw: EntityDraw::default(),
            });
            if change.replace {
                resident.pages.clear();
            }
            for (key, mut page) in change.pages {
                if page.chunks.is_empty() {
                    resident.pages.remove(&key);
                } else {
                    page.resident
                        .partition(&change.source, &self.draw.materials.complexity);
                    resident.pages.insert(key, page.resident);
                }
            }
            resident.source = change.source;
            resident.pack_draws();
        }
        self.refresh_stats();
    }

    fn refresh_stats(&mut self) {
        let stats = &mut self.stats;
        stats.revision += 1;
        stats.entities = self.entities.len();
        stats.pages = 0;
        stats.chunks = 0;
        stats.quads = 0;
        stats.slopes = 0;
        stats.extended_records = 0;
        stats.geometry_bytes = 0;
        self.glass_pages.clear();
        for (&id, entity) in &self.entities {
            stats.pages += entity.pages.len();
            for (&key, page) in &entity.pages {
                if page.batches.iter().any(|b| b.has_glass) {
                    self.glass_pages.push((id, key));
                }
                stats.chunks += page.chunks;
                stats.quads += page.quads;
                stats.slopes += page.slopes;
                stats.extended_records += page
                    .batches
                    .iter()
                    .map(draw::BatchDraw::extended_records)
                    .sum::<u64>();
                stats.geometry_bytes += page.bytes;
            }
        }
    }

    /// Flush the last timestamp batches only at host shutdown, never during a frame.
    pub fn finish_profile(&self, queue: &wgpu::Queue) {
        self.workspace.profile.finish(&self.device, queue);
    }

    #[cfg(test)]
    fn draw(&self, encoder: &mut wgpu::CommandEncoder, gbuffer: &GBuffer) {
        self.draw_with(encoder, gbuffer, None, |_| {});
    }

    pub fn parent_layout(&self) -> &wgpu::BindGroupLayout {
        self.draw.parent_layout()
    }

    pub fn preview_parent(&self) -> PreviewParent {
        self.preview_cameras()()
    }

    pub fn preview_cameras(&self) -> impl Fn() -> PreviewParent + use<> {
        self.draw.preview_cameras()
    }

    pub fn parent_binding(&self, id: LogicalEntityId) -> Option<&wgpu::BindGroup> {
        let entity = self.entities.get(&id.0)?;
        Some(self.draw.parent_binding(&entity.draw))
    }

    pub fn parent_bounds_test(
        &self,
        id: LogicalEntityId,
    ) -> Option<impl Fn(DVec3, DVec3) -> bool + use<>> {
        Some(self.entities.get(&id.0)?.draw.bounds_test())
    }

    pub fn draw_with(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        gbuffer: &GBuffer,
        timestamps: Option<wgpu::RenderPassTimestampWrites<'_>>,
        append: impl FnOnce(&mut wgpu::RenderPass<'_>),
    ) {
        self.workspace.profile.collect(encoder);
        let mut batches = Vec::with_capacity(self.stats.pages.min(2048));
        {
            bootstarp_render::profile_zone!("Scene.VisibleBatches");
            for entity in self.entities.values() {
                let visible = entity.draw.page_test();
                for (key, page) in &entity.pages {
                    if page.batches.is_empty() || !visible(*key) {
                        continue;
                    }
                    batches.extend(page.batches.iter().map(|b| (&entity.draw, b)));
                }
            }
        }
        bootstarp_render::profile_plot!("Draw direct batches", batches.len());
        bootstarp_render::profile_plot!(
            "Draw direct quads",
            batches
                .iter()
                .map(|(_, b)| u64::from(b.counts()[0]))
                .sum::<u64>()
        );
        bootstarp_render::profile_plot!(
            "Draw direct templates",
            batches
                .iter()
                .map(|(_, b)| u64::from(b.counts()[1]))
                .sum::<u64>()
        );
        self.draw.render_with(
            encoder,
            gbuffer,
            batches.iter().copied(),
            timestamps,
            append,
        );
    }

    fn visible_glass(&self) -> impl Clone + Iterator<Item = (&EntityDraw, &draw::BatchDraw)> {
        self.glass_pages
            .iter()
            .filter_map(|(id, key)| {
                let entity = &self.entities[id];
                entity.draw.page_test()(*key).then(|| (&entity.draw, &entity.pages[key]))
            })
            .flat_map(|(entity, page)| {
                page.batches
                    .iter()
                    .filter(|b| b.has_glass)
                    .map(move |batch| (entity, batch))
            })
    }

    pub fn set_wireframe(&mut self, enabled: bool) {
        self.draw.set_wireframe(enabled);
    }

    pub fn stats(&self) -> SceneStats {
        SceneStats {
            stream_geometry_bytes: self.workspace.stream_bytes(),
            ..self.stats
        }
    }

    pub fn set_geometry_budget(&mut self, bytes: u64) {
        self.geometry_budget = bytes;
    }

    pub fn awaiting_commit(&self, id: LogicalEntityId) -> bool {
        self.workspace.stream_ready(id.0)
    }

    /// 已经通过回执校验并发布的源版本。
    pub fn published_revision(&self, id: LogicalEntityId) -> Option<u64> {
        self.entities
            .get(&id.0)
            .map(|entity| entity.source.version())
    }

    /// 显式重试上一次失败的同一请求，不进行等待、不修改当前绘制目录。
    pub fn retry_failed(&mut self) {
        self.failed = None;
        self.stream_failed = None;
    }
}

impl render_view::GeometryPass for GpuScene {
    fn draw_geometry(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &GBuffer,
        timestamps: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        self.draw_with(encoder, target, timestamps, |_| {});
    }

    fn has_transparency(&self) -> bool {
        self.visible_glass().next().is_some()
    }

    fn draw_transparency(&self, pass: &mut wgpu::RenderPass<'_>, format: wgpu::TextureFormat) {
        self.draw.render_glass(pass, format, self.visible_glass());
    }
}

#[cfg(test)]
mod tests;

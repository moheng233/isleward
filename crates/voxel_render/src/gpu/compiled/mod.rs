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

use super::{GBuffer, scene_shared::mesh::MeshCompiler};
pub use build::StreamPlan;
use build::{BuildContext, DrawPageKey, PendingPage, ResidentPage, Workspace};
use draw::{Draw, EntityDraw, FrameTransform};

const GEOMETRY_BUDGET: u64 = 256 << 20;
/// 按槽预留下允许重叠两波；工作区额度不足时仍须先回收。
pub const DEFAULT_WAVE_DEPTH: usize = 2;

/// 同一身份的前向版本必须属于同一模型谱系；独立模型替换必须取得新身份。
/// 姿态不属于几何版本。
pub struct SceneEntity<'a> {
    pub id: LogicalEntityId,
    pub model: &'a VoxelModel,
    pub pose: RigidPose,
}

/// 两种主机输入格式复用同一 GPU 表面编译和紧凑化路径，不会自动切换。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputMode {
    /// 上传共享 Brick4；由 GPU 组装每个 Chunk8 的 halo。
    Packed,
    /// 由主机组装并上传逐 Chunk8 的 halo，用于独立基线对照。
    Raw,
}

/// 仅改变编译输出预留及由此决定的波次分组，不改变源块、编译器或发布门槛。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WorkspaceMode {
    /// 用同一快照内的槽位符号和计数约束图元数。
    #[default]
    Bounded,
    /// 按每个 Chunk8 的两条输出流理论最大值预留，用于对照。
    WorstCase,
}

/// 通过整波批尾及容量检查的累计输出；不是当前驻留量，也不保证事务最终发布。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OutputStats {
    pub batches: u64,
    pub empty_batches: u64,
    /// 每批按 (矩形 + 模板三角) / Chunk8 数分桶：0、(0,1]、(1,8]、(8,64]、>64。
    pub density_bins: [u64; 5],
    pub quads: u64,
    pub slopes: u64,
    /// 两路输出缓冲累计分配量，含空流最小绑定，不含 scratch、目录和持久记录。
    pub reserved_bytes: u64,
    pub max_batch_primitives: u32,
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
    /// 当前图元缓冲实际分配字节（不含驱动内部对齐）。
    pub geometry_bytes: u64,
    /// 已发布及构建中图元缓冲的峰值。
    pub peak_geometry_bytes: u64,
    /// 编译临时缓冲预留的累计峰值上界，含仍在途的紧凑化输入；不是物理显存。
    pub peak_work_bytes: u64,
    /// 已提交的 compute dispatch 次数，含 Gather、编译和 GPU 紧凑化。
    pub dispatches: u64,
    /// 已提交的 GPU halo 装配 dispatch 次数；Raw 模式为 0。
    pub gather_dispatches: u64,
    /// 已提交的编译波次数；每波只读取一次打包后的批尾元数据。
    pub compile_waves: u64,
    /// 其中由跨帧候选提交的波次数。
    pub stream_waves: u64,
    /// 尚未发布的跨帧候选图元缓冲字节，不含临时工作区。
    pub stream_geometry_bytes: u64,
    /// 前台设备选择已提交、已确认、以及未能采用单波路径而同步编译的增量事务。
    pub gate_submitted: u64,
    pub gate_confirmed: u64,
    pub gate_fallbacks: u64,
    pub gate_geometry_bytes: u64,
    pub trim_geometry_bytes: u64,
    pub compile_batches: u64,
    pub compiled_chunks: u64,
    pub output: OutputStats,
    /// 已提交的打包字或 raw halo 加块原点字节，不含 GPU 内部生成的 halo。
    pub input_bytes: u64,
    /// 已提交的混合 Brick4 载荷字节，不含目录、头、256 项渲染分类表或块原点。
    pub packed_payload_bytes: u64,
    /// 实际校验或构建失败次数；同一已缓存错误不会逐帧重编或重复计数。
    pub faults: u64,
    /// 最近一次 GPU 批故障位（未遇到为 0）。
    pub last_gpu_faults: u32,

    // 按阶段累计的主机墙钟时间（ns），不是设备计时；调用数包含已开始后失败的尝试。
    /// Packed 打包或 Raw halo 组装。
    pub cpu_pack_ns: u64,
    pub cpu_pack_calls: u64,
    /// 编译波次的主机上传与命令编码。
    pub cpu_upload_encode_ns: u64,
    pub cpu_upload_encode_calls: u64,
    /// 编译及紧凑化提交与注册完成票据，不含命令编码。
    pub cpu_submit_ns: u64,
    pub cpu_submit_calls: u64,
    /// 非阻塞轮询。
    pub cpu_poll_ns: u64,
    pub compile_polls: u64,
    /// 显式阻塞等待调用内的主机耗时，不含非阻塞轮询或绘制等待。
    pub cpu_wait_ns: u64,
    pub compile_waits: u64,
    /// 消费 FIFO 尾项、校验与紧凑化准备，不重复计入提交耗时。
    pub cpu_consume_compact_ns: u64,
    pub cpu_consume_compact_calls: u64,
    /// 成功提交的紧凑化波次数，不计入 `compile_waves`。
    pub compact_waves: u64,
    /// 深度 2 有后继波待准入，但必须先消费一个已占满的 FIFO 槽位；不含最终收口。
    pub wave_capacity_backoffs: u64,
    /// 临时缓冲预留不足导致本次准入先检查或回收资源的次数。
    pub work_budget_backoffs: u64,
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
    source: Weak<ModelVersion>,
    revision: u64,
    pages: BTreeMap<DrawPageKey, ResidentPage>,
    draw: EntityDraw,
}

impl ResidentEntity {
    fn matches(&self, source: &Arc<ModelVersion>) -> bool {
        self.revision == source.version() && self.source.as_ptr() == Arc::as_ptr(source)
    }
}

struct FrameEntity<'a> {
    model: &'a VoxelModel,
    source: Arc<ModelVersion>,
    transform: FrameTransform,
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
    fn matches(&self, frame: &BTreeMap<u64, FrameEntity<'_>>) -> bool {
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
    gate: Option<build::Gate>,
    entities: BTreeMap<u64, ResidentEntity>,
    stats: SceneStats,
    failed: Option<FailedRequest>,
    stream_failed: Option<(u64, Weak<ModelVersion>, CompiledSceneError)>,
    geometry_budget: u64,
}

impl GpuScene {
    /// 默认使用 Packed 输入、按槽预留与双波上限。
    pub fn new(device: &wgpu::Device) -> Result<Self, CompiledSceneError> {
        Self::with_input_mode(device, InputMode::Packed)
    }

    pub fn with_input_mode(
        device: &wgpu::Device,
        mode: InputMode,
    ) -> Result<Self, CompiledSceneError> {
        Self::with_input_mode_and_wave_depth(device, mode, DEFAULT_WAVE_DEPTH)
    }

    /// 选择输入格式及波次在途上限；只支持深度 1 或 2。
    pub fn with_input_mode_and_wave_depth(
        device: &wgpu::Device,
        mode: InputMode,
        wave_depth: usize,
    ) -> Result<Self, CompiledSceneError> {
        Self::with_workspace(device, mode, wave_depth, WorkspaceMode::default())
    }

    pub fn with_workspace(
        device: &wgpu::Device,
        mode: InputMode,
        wave_depth: usize,
        workspace_mode: WorkspaceMode,
    ) -> Result<Self, CompiledSceneError> {
        if !matches!(wave_depth, 1 | 2) {
            return Err(CompiledSceneError::new(format!(
                "unsupported compile wave depth {wave_depth}; expected 1 or 2"
            )));
        }
        let workspace = Workspace::new(device, mode, wave_depth, workspace_mode)?;
        let compiler = MeshCompiler::new_material_split(device)
            .map_err(|error| CompiledSceneError::new(error.to_string()))?;
        let draw = Draw::new(device).map_err(|error| CompiledSceneError::new(error.to_string()))?;
        Ok(Self {
            device: device.clone(),
            compiler,
            draw,
            workspace,
            gate: None,
            entities: BTreeMap::new(),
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
        self.prepare_frame(
            device,
            queue,
            entities,
            (camera, view_projection),
            None,
            false,
        )
        .map(|_| ())
    }

    /// 完整集合中的一个实体以整快照跨帧构建，其余实体仍即时发布。返回 true 表示
    /// 指定快照已可绘制。后台每次至多派发一波，不主动等待；旧代跟随当前姿态。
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
            Some((target.0.0, target.1)),
            false,
        )
    }

    /// Incremental edits may draw through a device-selected transaction. `true`
    /// concerns only the optional stream target. Check `draw_revision` for this
    /// frame; confirmation or failure is reported by subsequent prepares or
    /// `finish_edits`. A new conflicting edit can backpressure on the prior one.
    pub fn prepare_gated(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        entities: &[SceneEntity<'_>],
        camera: DVec3,
        view_projection: DMat4,
        target: Option<(LogicalEntityId, &StreamPlan)>,
    ) -> Result<bool, CompiledSceneError> {
        self.prepare_frame(
            device,
            queue,
            entities,
            (camera, view_projection),
            target.map(|(id, p)| (id.0, p)),
            true,
        )
    }

    fn prepare_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        entities: &[SceneEntity<'_>],
        (camera, view_projection): (DVec3, DMat4),
        target: Option<(u64, &StreamPlan)>,
        gated: bool,
    ) -> Result<bool, CompiledSceneError> {
        let frame = match self.frame(device, entities, camera, view_projection) {
            Ok(frame) => frame,
            Err(error) => {
                self.stats.faults += 1;
                return Err(error);
            }
        };
        if let Some((id, plan)) = target
            && !frame
                .get(&id)
                .is_some_and(|r| Arc::ptr_eq(&r.source, &plan.source))
        {
            self.stats.faults += 1;
            return Err(CompiledSceneError::new(format!(
                "entity {id} missing or stream plan source mismatch"
            )));
        }
        let skip = target.map(|(id, _)| id);
        let same = gated
            && self.gate.as_ref().is_some_and(|gate| {
                self.entities.keys().all(|id| frame.contains_key(id))
                    && frame.iter().all(|(&id, r)| {
                        if let Some(c) = gate.changes.get(&id) {
                            return skip != Some(id) && Arc::ptr_eq(&c.source, &r.source);
                        }
                        skip == Some(id)
                            || self
                                .entities
                                .get(&id)
                                .is_some_and(|old| old.matches(&r.source))
                    })
            });
        self.confirm_edit(queue, !same)?;
        self.workspace.reap_trims();
        self.workspace.retain_stream(target);
        let changed = self.entities.keys().any(|id| !frame.contains_key(id))
            || frame.iter().any(|(id, request)| {
                Some(*id) != skip
                    && !self
                        .entities
                        .get(id)
                        .is_some_and(|active| active.matches(&request.source))
            });
        if changed && self.gate.is_none() {
            for (&id, r) in &frame {
                if self
                    .published_revision(LogicalEntityId(id))
                    .is_some_and(|v| v > r.source.version())
                {
                    return Err(CompiledSceneError::new(
                        "revision regressed after gate confirmation",
                    ));
                }
            }
            if let Some((id, plan)) = target
                && let Err(error) = self.workspace.yield_slot(BuildContext {
                    device,
                    queue,
                    compiler: &self.compiler,
                    draw: &self.draw,
                    stats: &mut self.stats,
                    geometry_budget: self.geometry_budget - self.workspace.trim_bytes(),
                })
            {
                // 后台故障经下方缓存分支报告，不能阻止本帧前台事务。
                self.stats.faults += 1;
                self.stream_failed = Some((id, Arc::downgrade(&plan.source), error));
            }
            self.prepare_foreground(queue, &frame, skip, gated)?;
        } else {
            for (id, request) in &frame {
                if let Some(entity) = self.entities.get(id) {
                    entity.draw.update(queue, &request.transform);
                }
            }
        }
        let Some((id, plan)) = target else {
            return Ok(true);
        };
        if self
            .entities
            .get(&id)
            .is_some_and(|active| active.matches(&plan.source))
        {
            return Ok(true);
        }
        if let Some((old, source, error)) = &self.stream_failed
            && *old == id
            && source.as_ptr() == Arc::as_ptr(&plan.source)
        {
            return Err(error.clone());
        }
        let before = self.stats.compile_waves;
        if !changed {
            self.stats.last_compile_peak_waves_in_flight = 0;
            self.stats.last_compile_peak_work_bytes = 0;
        }
        let result = self.workspace.advance(
            BuildContext {
                device,
                queue,
                compiler: &self.compiler,
                draw: &self.draw,
                stats: &mut self.stats,
                geometry_budget: self.geometry_budget
                    - self.workspace.trim_bytes()
                    - self.gate.as_ref().map_or(0, |g| g.bytes * 2),
            },
            id,
            plan,
        );
        self.stats.stream_waves += self.stats.compile_waves - before;
        match result {
            Ok(None) => Ok(false),
            Ok(Some(pages)) => {
                let draw = self.draw.create_entity();
                draw.update(queue, &frame[&id].transform);
                self.entities.insert(
                    id,
                    ResidentEntity {
                        source: Arc::downgrade(&plan.source),
                        revision: plan.source.version(),
                        pages,
                        draw,
                    },
                );
                self.refresh_stats();
                self.stream_failed = None;
                Ok(true)
            }
            Err(error) => {
                self.stats.faults += 1;
                self.stream_failed = Some((id, Arc::downgrade(&plan.source), error.clone()));
                Err(error)
            }
        }
    }

    fn prepare_foreground(
        &mut self,
        queue: &wgpu::Queue,
        frame: &BTreeMap<u64, FrameEntity<'_>>,
        skip: Option<u64>,
        gated: bool,
    ) -> Result<(), CompiledSceneError> {
        if let Some(failed) = &self.failed
            && failed.skip == skip
            && failed.matches(frame)
        {
            return Err(failed.error.clone());
        }
        let changes = self.build_changes(queue, frame, skip, gated);
        match changes {
            Ok(changes) => {
                if self.gate.is_none() {
                    self.entities.retain(|id, _| frame.contains_key(id));
                    self.publish(changes);
                }
                for (id, entity) in &self.entities {
                    entity.draw.update(queue, &frame[id].transform);
                }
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

    fn frame<'a>(
        &self,
        device: &wgpu::Device,
        entities: &[SceneEntity<'a>],
        camera: DVec3,
        view_projection: DMat4,
    ) -> Result<BTreeMap<u64, FrameEntity<'a>>, CompiledSceneError> {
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
                && source.version() < old.revision
            {
                return Err(CompiledSceneError::new(format!(
                    "entity {id} source revision regressed from {} to {}",
                    old.revision,
                    source.version(),
                )));
            }
            let transform = FrameTransform::new(entity.pose, camera, view_projection)
                .map_err(|error| CompiledSceneError::new(error.to_string()))?;
            if frame
                .insert(
                    id,
                    FrameEntity {
                        model: entity.model,
                        source,
                        transform,
                    },
                )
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
        frame: &BTreeMap<u64, FrameEntity<'_>>,
        skip: Option<u64>,
        gated: bool,
    ) -> Result<BTreeMap<u64, Change>, CompiledSceneError> {
        let mut changes: BTreeMap<_, _> = frame
            .iter()
            .filter_map(|(&id, request)| {
                let active = self.entities.get(&id);
                if skip == Some(id) || active.is_some_and(|old| old.matches(&request.source)) {
                    return None;
                }
                let dirty = active.and_then(|old| {
                    // 独立快照可能碰巧同号；只有严格前向版本能消费历史。
                    (old.revision < request.source.version())
                        .then(|| input::dirty_pages(request.model, &request.source, old.revision))
                        .flatten()
                });
                let replace = dirty.is_none();
                let pages = build::plan(&request.source, dirty);
                Some((
                    id,
                    Change {
                        source: request.source.clone(),
                        replace,
                        pages,
                    },
                ))
            })
            .collect();
        self.stats.last_compile_peak_waves_in_flight = 0;
        self.stats.last_compile_peak_work_bytes = 0;
        if gated
            && !changes.is_empty()
            && self.entities.keys().all(|id| frame.contains_key(id))
            && changes.values().all(|c| !c.replace)
        {
            let ctx = BuildContext {
                device: &self.device,
                queue,
                compiler: &self.compiler,
                draw: &self.draw,
                stats: &mut self.stats,
                geometry_budget: self.geometry_budget,
            };
            self.gate = self.workspace.begin_gate(
                ctx,
                &mut changes,
                &self.entities,
                skip.map(|id| (id, Arc::downgrade(&frame[&id].source))),
            )?;
            if self.gate.is_some() {
                return Ok(changes);
            }
            self.stats.gate_fallbacks += 1;
        }
        let mut built = self.workspace.compile(
            BuildContext {
                device: &self.device,
                queue,
                compiler: &self.compiler,
                draw: &self.draw,
                stats: &mut self.stats,
                geometry_budget: self.geometry_budget - self.workspace.trim_bytes(),
            },
            &changes,
        )?;
        for (&id, change) in &mut changes {
            for (&key, page) in &mut change.pages {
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
                source: Arc::downgrade(&change.source),
                revision: change.source.version(),
                pages: BTreeMap::new(),
                draw: self.draw.create_entity(),
            });
            if change.replace {
                resident.pages.clear();
            }
            for (key, page) in change.pages {
                if page.chunks.is_empty() {
                    resident.pages.remove(&key);
                } else {
                    resident.pages.insert(key, page.resident);
                }
            }
            resident.source = Arc::downgrade(&change.source);
            resident.revision = change.source.version();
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
        stats.geometry_bytes = 0;
        for entity in self.entities.values() {
            stats.pages += entity.pages.len();
            for page in entity.pages.values() {
                stats.chunks += page.chunks;
                stats.quads += page.quads;
                stats.slopes += page.slopes;
                stats.geometry_bytes += page.bytes;
            }
        }
    }

    pub fn draw(&self, encoder: &mut wgpu::CommandEncoder, gbuffer: &GBuffer) {
        self.draw_with_timestamps(encoder, gbuffer, None);
    }

    pub fn draw_with_timestamps(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        gbuffer: &GBuffer,
        timestamps: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        let gate = self.gate.as_ref();
        let batches = self
            .entities
            .iter()
            .flat_map(|(id, entity)| {
                let change = gate.and_then(|g| g.changes.get(id));
                entity
                    .pages
                    .iter()
                    .filter(move |(key, _)| !change.is_some_and(|c| c.pages.contains_key(*key)))
                    .flat_map(|(_, page)| page.batches.iter().map(|batch| (&entity.draw, batch)))
            })
            .chain(
                gate.into_iter()
                    .flat_map(|g| g.draws.iter().map(|(id, b)| (&self.entities[id].draw, b))),
            );
        self.draw.render(encoder, gbuffer, batches, timestamps);
    }

    pub fn set_wireframe(&mut self, enabled: bool) {
        self.draw.set_wireframe(enabled);
    }

    pub fn stats(&self) -> SceneStats {
        SceneStats {
            stream_geometry_bytes: self.workspace.stream_bytes(),
            trim_geometry_bytes: self.workspace.trim_bytes(),
            ..self.stats
        }
    }

    /// 已由主机确认的源版本，不包含仍待回执的设备选择。
    pub fn published_revision(&self, id: LogicalEntityId) -> Option<u64> {
        self.entities.get(&id.0).map(|entity| entity.revision)
    }

    /// 交给本帧绘制的目标版本。仅在后续回执成功后可作为实际绘制证据。
    pub fn draw_revision(&self, id: LogicalEntityId) -> Option<u64> {
        self.gate
            .as_ref()
            .and_then(|g| g.changes.get(&id.0))
            .map(|c| c.source.version())
            .or_else(|| self.published_revision(id))
    }

    /// Drain the final receipt before treating gated draws as verified.
    pub fn finish_edits(&mut self, queue: &wgpu::Queue) -> Result<(), CompiledSceneError> {
        self.confirm_edit(queue, true)
    }

    fn confirm_edit(&mut self, queue: &wgpu::Queue, wait: bool) -> Result<(), CompiledSceneError> {
        let Some(mut gate) = self.gate.take() else {
            return Ok(());
        };
        let ctx = BuildContext {
            device: &self.device,
            queue,
            compiler: &self.compiler,
            draw: &self.draw,
            stats: &mut self.stats,
            geometry_budget: self.geometry_budget,
        };
        let result = self.workspace.settle_gate(ctx, &mut gate, wait);
        if !matches!(result, Ok(false)) {
            self.stats.gate_geometry_bytes = 0;
        }
        match result {
            Ok(false) => self.gate = Some(gate),
            Ok(true) => self.publish(gate.changes),
            Err(error) => {
                self.stats.faults += 1;
                self.failed = Some(FailedRequest {
                    // The stream may be unpublished or have changed since submission.
                    // Reconstruct the original complete request, not today's directory.
                    skip: gate.target.as_ref().map(|(id, _)| *id),
                    sources: self
                        .entities
                        .iter()
                        .map(|(&id, old)| {
                            (
                                id,
                                gate.changes.get(&id).map_or_else(
                                    || old.source.clone(),
                                    |c| Arc::downgrade(&c.source),
                                ),
                            )
                        })
                        .chain(gate.target.iter().cloned())
                        .collect(),
                    error: error.clone(),
                });
                self.workspace.abandon_gate(gate);
                return Err(error);
            }
        }
        Ok(())
    }

    /// 显式重试上一次失败的同一请求，不进行等待、不修改当前绘制目录。
    pub fn retry_failed(&mut self) {
        self.failed = None;
        self.stream_failed = None;
    }
}

#[cfg(test)]
mod tests;

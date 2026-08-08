//! GPU 平面重建 mesher：G0-G6 compute 编排（PLAN §9.3、Phase 4 切片三）。
//!
//! 本模块落地 Phase 4 切片三的**执行层**：
//!
//! - 消费 [`SourceHeap`] 的 4 个持久 buffer + [`SourceUpload::plane_tasks`]；
//! - 每批次 `queue.write_buffer` 上传 `plane_tasks` 与 `task_count`；
//! - 单 `CommandEncoder` 顺序编码 G0→G1→G2→G3→G4→G5→G6：每个 G 阶段
//!   各自独立 compute pass（pass 边界保证跨 dispatch 的 storage buffer
//!   写读可见性，规避同一 pass 内相邻 dispatch 写后读在 AMD/Vulkan 驱动
//!   上不保证可见的竞态）；bind group layout 每阶段独立（binding 布局各
//!   不相同，不能共用），同一 BindGroup 对象可跨 pass 复用；
//! - 拥有 build 输出 buffer（build_rects / family_segments / indirect_args），
//!   容量不足只设 `overflow` 并拒绝提交，不裁剪几何、不写越界；
//! - 提供 headless 读回辅助（`readback_for_test`）供集成测试逐字节比对
//!   CPU oracle。
//!
//! ## G3 前缀和（PLAN 无独立 WGSL 文件）
//!
//! 前缀和对 `plane_rect_counts` 求 `prefix_offsets`：任务排序稳定、输出
//! 区间不重叠。按 PLAN 说明实现为 **mesher 内嵌单 invocation 串行前缀和**
//! 独立小 pass（[`G3_PREFIX_WGSL`]），不新建 WGSL 文件；同时把总矩形数写
//! 入 `build_status[0].rect_count`，并在超过 [`MesherConfig::build_rect_capacity`]
//! 时置 `build_status[0].overflow = 1`（G4/G5/G6 据此拒绝提交）。
//!
//! ## 确定性铁律（PLAN §16.4 #6）
//!
//! 矩形顺序 = 任务排序（SourceHeap 的 `(family, layer)` 规范序）+ 固定锚点
//! 扫描 + 前缀和决定，与调度/物理地址无关。G2/G4 为同一逐行扫描算法（两遍
//! 一致），**不使用**竞争式原子追加决定矩形/记录顺序；原子仅用于
//! `conflict_count` 等计数/累加（G0）。
//!
//! ## Pipeline 说明
//!
//! 本模块物理持有 **8 条** `ComputePipeline`：`expand.wgsl` 双入口
//! （g0_clear / g0_expand）与 `compact.wgsl` 双入口（g5 / g6）各需独立
//! pipeline（entry_point 在 pipeline 创建时固定），对应 5 个 WGSL module
//! + 1 个内嵌 G3 module。bind group layout 6 个（每 pass 一组 binding）。

use std::borrow::Cow;

use voxel::surface_ir::RecordWords;

use crate::gpu::abi::{
    COVERAGE_WORDS, DrawIndirectArgs, GpuBuildStatus, GpuFamilySegment, GpuPlaneStats,
    GpuTaskCount, MAX_PLANE_TASKS,
};
use crate::gpu::source_heap::{SourceHeap, SourceUpload};
use crate::gpu::workspace::Workspace;

/// G3 前缀和 WGSL（mesher 内嵌小 pass，PLAN 无独立文件）。
///
/// 单 invocation 串行前缀和（稳定、输出区间不重叠）：`prefix_offsets[i]` =
/// `sum(counts[0..i])`，`prefix_offsets[task_count]` = 总矩形数。总矩形数写
/// 入 `build_status[0].rect_count`；超过 build_rects 容量时置
/// `build_status[0].overflow = 1`（保留 conflict_count / build_epoch）。
/// binding 布局为 G3 独立设计（不与任何骨架共用）。
pub const G3_PREFIX_WGSL: &str = r#"
// G3：稳定前缀和（PLAN §9.3；mesher 内嵌单 invocation 串行实现）。
// 数值常量对应 gpu::abi 概念；本文件不冻结为骨架，随 mesher 演进。

// 构建状态/溢出诊断（对应 gpu::abi::GpuBuildStatus，4 字段顺序一致）
struct BuildStatus {
    rect_count: u32,
    overflow: u32,
    conflict_count: u32,
    build_epoch: u32,
};

// 任务数量 uniform（对应 gpu::abi::GpuTaskCount）
struct TaskCount {
    value: u32,
};

// build_rects 容量 uniform（元素数；对应 MesherConfig::build_rect_capacity）
struct BuildRectCapacity {
    value: u32,
};

@group(0) @binding(0) var<storage, read> plane_rect_counts: array<u32>;
@group(0) @binding(1) var<storage, read_write> prefix_offsets: array<u32>;
@group(0) @binding(2) var<storage, read_write> build_status: array<BuildStatus>;
@group(0) @binding(3) var<uniform> task_count: TaskCount;
@group(0) @binding(4) var<uniform> build_rect_capacity: BuildRectCapacity;

@compute @workgroup_size(1)
fn g3(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x != 0u) {
        return;
    }
    var acc = 0u;
    for (var i = 0u; i < task_count.value; i++) {
        prefix_offsets[i] = acc;
        acc += plane_rect_counts[i];
    }
    prefix_offsets[task_count.value] = acc;
    var overflow = 0u;
    if (acc > build_rect_capacity.value) {
        overflow = 1u;
    }
    // 保留 G0 累计的 conflict_count 与 build_epoch。
    let status = build_status[0];
    build_status[0] = BuildStatus(acc, overflow, status.conflict_count, status.build_epoch);
}
"#;

/// 每 plane 默认矩形容量（[`MesherConfig::default`]：`max_plane_tasks × 4096`）。
///
/// 这是**固定默认值**：实际矩形数超过容量时只设 overflow 并拒绝提交，
/// 不自动扩容、不裁剪几何（PLAN §16.1）。单平面最坏 case（棋盘格）可达
/// ~32768 段，真实负载远低；需要更大容量的调用方显式配置
/// [`MesherConfig::build_rect_capacity`]。
pub const DEFAULT_RECTS_PER_PLANE: u32 = 4096;

/// Mesher 配置（固定容量，不自动扩容）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MesherConfig {
    /// 最大平面任务数（plane_tasks buffer 容量；与 [`Workspace`] 一致）。
    pub max_plane_tasks: u32,
    /// build_rects 元素容量（矩形数；超出置 overflow，拒绝提交）。
    pub build_rect_capacity: u32,
    /// 族段/间接参数条数（记录 family 位段 4 位全空间 = 16）。
    pub family_count: u32,
}

impl Default for MesherConfig {
    /// 默认：`max_plane_tasks = MAX_PLANE_TASKS`（256），
    /// `build_rect_capacity = max_plane_tasks × DEFAULT_RECTS_PER_PLANE`，
    /// `family_count = 16`。
    fn default() -> Self {
        Self {
            max_plane_tasks: MAX_PLANE_TASKS,
            build_rect_capacity: MAX_PLANE_TASKS * DEFAULT_RECTS_PER_PLANE,
            family_count: 16,
        }
    }
}

/// Mesher 配置错误（结构化；不 panic、不截断）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MesherError {
    /// 最大平面任务数为 0。
    EmptyPlaneCapacity { max_plane_tasks: u32 },
    /// build_rects 容量为 0（无矩形可发）。
    EmptyRectCapacity { capacity: u32 },
    /// 族段数为 0。
    EmptyFamilyCount { family_count: u32 },
    /// 单缓冲字节超过 `max_storage_buffer_binding_size`。
    BufferTooLarge {
        resource: &'static str,
        bytes: u64,
        limit: u64,
    },
}

/// 校验配置并计算 mesher 输出缓冲字节尺寸。
pub fn validate_config(
    config: &MesherConfig,
    limits: &wgpu::Limits,
) -> Result<MesherSizes, MesherError> {
    if config.max_plane_tasks == 0 {
        return Err(MesherError::EmptyPlaneCapacity {
            max_plane_tasks: config.max_plane_tasks,
        });
    }
    if config.build_rect_capacity == 0 {
        return Err(MesherError::EmptyRectCapacity {
            capacity: config.build_rect_capacity,
        });
    }
    if config.family_count == 0 {
        return Err(MesherError::EmptyFamilyCount {
            family_count: config.family_count,
        });
    }
    let sizes = MesherSizes {
        plane_tasks_bytes: u64::from(config.max_plane_tasks) * 32,
        task_count_bytes: 4,
        capacity_bytes: 4,
        build_rects_bytes: u64::from(config.build_rect_capacity) * 8,
        family_segments_bytes: u64::from(config.family_count) * 16,
        indirect_args_bytes: u64::from(config.family_count) * 16,
    };
    let max_binding = limits.max_storage_buffer_binding_size;
    let max_uniform = limits.max_uniform_buffer_binding_size;
    for (resource, bytes, limit) in [
        ("plane_tasks", sizes.plane_tasks_bytes, max_binding),
        ("build_rects", sizes.build_rects_bytes, max_binding),
        ("family_segments", sizes.family_segments_bytes, max_binding),
        ("indirect_args", sizes.indirect_args_bytes, max_binding),
        ("task_count", sizes.task_count_bytes, max_uniform),
        ("build_rect_capacity", sizes.capacity_bytes, max_uniform),
    ] {
        if bytes > limit {
            return Err(MesherError::BufferTooLarge {
                resource,
                bytes,
                limit,
            });
        }
    }
    Ok(sizes)
}

/// mesher 输出缓冲字节尺寸（[`validate_config`] 的结果）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MesherSizes {
    /// plane_tasks buffer 字节数。
    pub plane_tasks_bytes: u64,
    /// task_count uniform 字节数（4B）。
    pub task_count_bytes: u64,
    /// build_rect_capacity uniform 字节数（4B）。
    pub capacity_bytes: u64,
    /// build_rects buffer 字节数。
    pub build_rects_bytes: u64,
    /// family_segments buffer 字节数。
    pub family_segments_bytes: u64,
    /// indirect_args buffer 字节数。
    pub indirect_args_bytes: u64,
}

/// GPU mesher：G0-G6 编排 + 每批次上传 + build 输出缓冲。
pub struct Mesher {
    /// 配置（固定容量）。
    config: MesherConfig,
    /// 缓冲尺寸（校验结果）。
    sizes: MesherSizes,

    // ---- 每批次上传 ----
    /// 平面任务 buffer（`STORAGE | COPY_DST`）。
    plane_tasks: wgpu::Buffer,
    /// 任务计数 uniform（4B）。
    task_count: wgpu::Buffer,
    /// build_rects 容量 uniform（4B）。
    build_rect_capacity: wgpu::Buffer,

    // ---- build 输出 ----
    /// 最终矩形 buffer（`STORAGE | COPY_SRC`）。
    build_rects: wgpu::Buffer,
    /// 族段描述 buffer（`STORAGE | COPY_SRC`）。
    family_segments: wgpu::Buffer,
    /// DrawIndirect 参数 buffer（`STORAGE | COPY_SRC`）。
    indirect_args: wgpu::Buffer,

    // ---- pipelines / bind groups ----
    // bind group layout 不单独持有：wgpu 的 pipeline layout 与 bind group 均
    // 引用计数持有 layout，mesher 无需再保存（构造期一次性使用）。
    pipeline_g0_clear: wgpu::ComputePipeline,
    pipeline_g0_expand: wgpu::ComputePipeline,
    pipeline_g1: wgpu::ComputePipeline,
    pipeline_g2: wgpu::ComputePipeline,
    pipeline_g3: wgpu::ComputePipeline,
    pipeline_g4: wgpu::ComputePipeline,
    pipeline_g5: wgpu::ComputePipeline,
    pipeline_g6: wgpu::ComputePipeline,
    bind_g0: wgpu::BindGroup,
    bind_g1: wgpu::BindGroup,
    bind_g2: wgpu::BindGroup,
    bind_g3: wgpu::BindGroup,
    bind_g4: wgpu::BindGroup,
    bind_g5g6: wgpu::BindGroup,
}

impl Mesher {
    /// 创建 mesher（校验容量与设备 limits；失败返回结构化错误）。
    pub fn new(
        device: &wgpu::Device,
        heap: &SourceHeap,
        workspace: &Workspace,
        config: &MesherConfig,
    ) -> Result<Self, MesherError> {
        let sizes = validate_config(config, &device.limits())?;
        let storage_cs = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
        let upload = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let uniform = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;

        let plane_tasks = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voxel_render.mesher.plane_tasks"),
            size: sizes.plane_tasks_bytes,
            usage: upload,
            mapped_at_creation: false,
        });
        let task_count = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voxel_render.mesher.task_count"),
            size: sizes.task_count_bytes,
            usage: uniform,
            mapped_at_creation: false,
        });
        let build_rect_capacity = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voxel_render.mesher.build_rect_capacity"),
            size: sizes.capacity_bytes,
            usage: uniform,
            mapped_at_creation: false,
        });
        let build_rects = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voxel_render.mesher.build_rects"),
            size: sizes.build_rects_bytes,
            usage: storage_cs,
            mapped_at_creation: false,
        });
        let family_segments = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voxel_render.mesher.family_segments"),
            size: sizes.family_segments_bytes,
            usage: storage_cs,
            mapped_at_creation: false,
        });
        let indirect_args = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voxel_render.mesher.indirect_args"),
            size: sizes.indirect_args_bytes,
            usage: storage_cs,
            mapped_at_creation: false,
        });

        // ---- bind group layouts（每 pass 独立，binding 布局各不相同）----
        let storage_rw = || wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let storage_ro = || wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let uniform_ty = || wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let buffer = |binding: u32, ty: wgpu::BindingType| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        };

        let layout_g0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("voxel_render.mesher.layout_g0"),
            entries: &[
                buffer(0, storage_ro()), // plane_tasks
                buffer(1, storage_ro()), // source_segments
                buffer(2, storage_ro()), // source_records
                buffer(3, storage_rw()), // plane_keys
                buffer(4, storage_rw()), // coverage_words
                buffer(5, storage_rw()), // build_status
            ],
        });
        let layout_g1 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("voxel_render.mesher.layout_g1"),
            entries: &[
                buffer(0, storage_ro()), // plane_keys
                buffer(1, storage_rw()), // plane_stats
                buffer(2, storage_rw()), // build_status
                buffer(3, uniform_ty()), // task_count
            ],
        });
        let layout_g2 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("voxel_render.mesher.layout_g2"),
            entries: &[
                buffer(0, storage_ro()), // plane_tasks
                buffer(1, storage_ro()), // plane_keys
                buffer(2, storage_ro()), // plane_stats
                buffer(3, storage_rw()), // plane_rect_counts
                buffer(4, uniform_ty()), // task_count
            ],
        });
        let layout_g3 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("voxel_render.mesher.layout_g3"),
            entries: &[
                buffer(0, storage_ro()), // plane_rect_counts
                buffer(1, storage_rw()), // prefix_offsets
                buffer(2, storage_rw()), // build_status
                buffer(3, uniform_ty()), // task_count
                buffer(4, uniform_ty()), // build_rect_capacity
            ],
        });
        let layout_g4 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("voxel_render.mesher.layout_g4"),
            entries: &[
                buffer(0, storage_ro()), // plane_tasks
                buffer(1, storage_ro()), // plane_keys
                buffer(2, storage_ro()), // plane_stats
                buffer(3, storage_ro()), // prefix_offsets
                buffer(4, storage_rw()), // build_rects
                buffer(5, storage_rw()), // build_status
                buffer(6, uniform_ty()), // task_count
            ],
        });
        let layout_g5g6 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("voxel_render.mesher.layout_g5g6"),
            entries: &[
                buffer(0, storage_ro()), // build_rects
                buffer(1, storage_rw()), // family_segments
                buffer(2, storage_rw()), // build_status
                buffer(3, storage_rw()), // indirect_args
            ],
        });

        // ---- shader modules ----
        let expand = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("voxel_render.mesher.expand"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!("../shaders/expand.wgsl"))),
        });
        let stats = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("voxel_render.mesher.stats"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!("../shaders/stats.wgsl"))),
        });
        let merge_count = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("voxel_render.mesher.merge_count"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(
                include_str!("../shaders/merge_count.wgsl"),
            )),
        });
        let g3 = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("voxel_render.mesher.g3_prefix"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(G3_PREFIX_WGSL)),
        });
        let merge_emit = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("voxel_render.mesher.merge_emit"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(
                include_str!("../shaders/merge_emit.wgsl"),
            )),
        });
        let compact = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("voxel_render.mesher.compact"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!("../shaders/compact.wgsl"))),
        });

        // ---- compute pipelines ----
        let pipeline = |label: &'static str,
                            layout: &wgpu::BindGroupLayout,
                            module: &wgpu::ShaderModule,
                            entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some(label),
                    // wgpu 30：bind group layout 列表项为 `Option`（None = 空 layout）；
                    // `push_constant_ranges` 已移除，由 `immediate_size`（0 = 不用 immediate data）取代。
                    bind_group_layouts: &[Some(layout)],
                    immediate_size: 0,
                })),
                module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let pipeline_g0_clear = pipeline(
            "voxel_render.mesher.g0_clear",
            &layout_g0,
            &expand,
            "g0_clear",
        );
        let pipeline_g0_expand = pipeline(
            "voxel_render.mesher.g0_expand",
            &layout_g0,
            &expand,
            "g0_expand",
        );
        let pipeline_g1 = pipeline("voxel_render.mesher.g1", &layout_g1, &stats, "g1");
        let pipeline_g2 = pipeline(
            "voxel_render.mesher.g2",
            &layout_g2,
            &merge_count,
            "g2",
        );
        let pipeline_g3 = pipeline("voxel_render.mesher.g3", &layout_g3, &g3, "g3");
        let pipeline_g4 = pipeline(
            "voxel_render.mesher.g4",
            &layout_g4,
            &merge_emit,
            "g4",
        );
        let pipeline_g5 = pipeline("voxel_render.mesher.g5", &layout_g5g6, &compact, "g5");
        let pipeline_g6 = pipeline("voxel_render.mesher.g6", &layout_g5g6, &compact, "g6");

        // ---- bind groups ----
        let bind_g0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("voxel_render.mesher.bind_g0"),
            layout: &layout_g0,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(plane_tasks.as_entire_buffer_binding()),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(heap.source_segments().as_entire_buffer_binding()),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Buffer(heap.stripe_records().as_entire_buffer_binding()),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Buffer(workspace.plane_keys().as_entire_buffer_binding()),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Buffer(workspace.coverage_words().as_entire_buffer_binding()),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::Buffer(workspace.build_status().as_entire_buffer_binding()),
                },
            ],
        });
        let bind_g1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("voxel_render.mesher.bind_g1"),
            layout: &layout_g1,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(workspace.plane_keys().as_entire_buffer_binding()),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(workspace.plane_stats().as_entire_buffer_binding()),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Buffer(workspace.build_status().as_entire_buffer_binding()),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Buffer(task_count.as_entire_buffer_binding()),
                },
            ],
        });
        let bind_g2 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("voxel_render.mesher.bind_g2"),
            layout: &layout_g2,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(plane_tasks.as_entire_buffer_binding()),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(workspace.plane_keys().as_entire_buffer_binding()),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Buffer(workspace.plane_stats().as_entire_buffer_binding()),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Buffer(workspace.plane_rect_counts().as_entire_buffer_binding()),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Buffer(task_count.as_entire_buffer_binding()),
                },
            ],
        });
        let bind_g3 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("voxel_render.mesher.bind_g3"),
            layout: &layout_g3,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(workspace.plane_rect_counts().as_entire_buffer_binding()),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(workspace.prefix_offsets().as_entire_buffer_binding()),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Buffer(workspace.build_status().as_entire_buffer_binding()),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Buffer(task_count.as_entire_buffer_binding()),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Buffer(build_rect_capacity.as_entire_buffer_binding()),
                },
            ],
        });
        let bind_g4 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("voxel_render.mesher.bind_g4"),
            layout: &layout_g4,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(plane_tasks.as_entire_buffer_binding()),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(workspace.plane_keys().as_entire_buffer_binding()),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Buffer(workspace.plane_stats().as_entire_buffer_binding()),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Buffer(workspace.prefix_offsets().as_entire_buffer_binding()),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Buffer(build_rects.as_entire_buffer_binding()),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::Buffer(workspace.build_status().as_entire_buffer_binding()),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::Buffer(task_count.as_entire_buffer_binding()),
                },
            ],
        });
        let bind_g5g6 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("voxel_render.mesher.bind_g5g6"),
            layout: &layout_g5g6,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(build_rects.as_entire_buffer_binding()),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(family_segments.as_entire_buffer_binding()),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Buffer(workspace.build_status().as_entire_buffer_binding()),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Buffer(indirect_args.as_entire_buffer_binding()),
                },
            ],
        });

        Ok(Self {
            config: *config,
            sizes,
            plane_tasks,
            task_count,
            build_rect_capacity,
            build_rects,
            family_segments,
            indirect_args,
            pipeline_g0_clear,
            pipeline_g0_expand,
            pipeline_g1,
            pipeline_g2,
            pipeline_g3,
            pipeline_g4,
            pipeline_g5,
            pipeline_g6,
            bind_g0,
            bind_g1,
            bind_g2,
            bind_g3,
            bind_g4,
            bind_g5g6,
        })
    }

    /// 配置引用。
    pub fn config(&self) -> &MesherConfig {
        &self.config
    }

    /// 缓冲尺寸。
    pub fn sizes(&self) -> &MesherSizes {
        &self.sizes
    }

    /// build 输出：最终矩形 buffer（读回测试用）。
    pub fn build_rects(&self) -> &wgpu::Buffer {
        &self.build_rects
    }

    /// build 输出：族段描述 buffer（读回测试用）。
    pub fn family_segments(&self) -> &wgpu::Buffer {
        &self.family_segments
    }

    /// build 输出：indirect args buffer（读回测试用）。
    pub fn indirect_args(&self) -> &wgpu::Buffer {
        &self.indirect_args
    }

    /// 编码 G0→G1→G2→G3→G4→G5→G6（单 CommandEncoder 内逐阶段独立
    /// compute pass 顺序提交；pass 边界提供跨 dispatch 的 storage 可见性）。
    ///
    /// 每批次上传 `upload.plane_tasks` 与 `task_count`；任务数为 0 时跳过
    /// 全部 compute（空输入不产生任何 GPU 副作用）。
    /// 参数 `_heap` / `_workspace`：**生命周期契约参数**，非漏绑定。G0-G6 的
    /// 全部资源绑定（heap 的 `source_segments`/`stripe_records` 与 workspace
    /// 的 6 个 scratch buffer）都在 [`Mesher::new`] 构造期固化进预建的 bind
    /// group（`bind_g0..bind_g5g6`），编码阶段只 dispatch；此处持有引用仅
    /// 为显式声明“调用方必须让 heap/workspace 存活期 ≥ mesher”的依赖关系。
    #[allow(clippy::too_many_arguments)]
    pub fn encode_g0_to_g6(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        _heap: &SourceHeap,
        _workspace: &Workspace,
        upload: &SourceUpload,
    ) {
        let plane_count = upload.plane_tasks.len() as u32;
        if plane_count == 0 {
            return;
        }
        // 每批次上传任务与计数（容量固定；超过容量由调用方约束任务数）。
        queue.write_buffer(
            &self.plane_tasks,
            0,
            bytemuck::cast_slice(&upload.plane_tasks),
        );
        queue.write_buffer(
            &self.task_count,
            0,
            bytemuck::cast_slice(&[GpuTaskCount { value: plane_count }]),
        );
        queue.write_buffer(
            &self.build_rect_capacity,
            0,
            bytemuck::cast_slice(&[GpuTaskCount {
                value: self.config.build_rect_capacity,
            }]),
        );

        // 每个 G 阶段独立 compute pass：pass 边界保证上一阶段对 storage
        // buffer 的写入对下一阶段可见（同一 pass 内相邻 dispatch 的写后读
        // 在 AMD/Vulkan 上不保证可见，曾导致 g0_clear 抹掉 g0_expand 的
        // 写入）。同一 bind group 对象可跨 pass 复用。

        // G0 清空：每字唯一单写者（固定容量清空，无任务计数依赖）。
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("voxel_render.mesher.g0_clear"),
                ..Default::default()
            });
            pass.set_pipeline(&self.pipeline_g0_clear);
            pass.set_bind_group(0, &self.bind_g0, &[]);
            pass.dispatch_workgroups(COVERAGE_WORDS.div_ceil(64), 1, 1);
        }

        // G0 展开：一个 workgroup 一个 plane。
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("voxel_render.mesher.g0_expand"),
                ..Default::default()
            });
            pass.set_pipeline(&self.pipeline_g0_expand);
            pass.set_bind_group(0, &self.bind_g0, &[]);
            pass.dispatch_workgroups(plane_count, 1, 1);
        }

        // G1 统计 + mode 选择（首版恒 RunMerge）。
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("voxel_render.mesher.g1"),
                ..Default::default()
            });
            pass.set_pipeline(&self.pipeline_g1);
            pass.set_bind_group(0, &self.bind_g1, &[]);
            pass.dispatch_workgroups(plane_count, 1, 1);
        }

        // G2 RunMerge 计数。
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("voxel_render.mesher.g2"),
                ..Default::default()
            });
            pass.set_pipeline(&self.pipeline_g2);
            pass.set_bind_group(0, &self.bind_g2, &[]);
            pass.dispatch_workgroups(plane_count, 1, 1);
        }

        // G3 前缀和（单 invocation 串行；写 rect_count + overflow）。
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("voxel_render.mesher.g3"),
                ..Default::default()
            });
            pass.set_pipeline(&self.pipeline_g3);
            pass.set_bind_group(0, &self.bind_g3, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }

        // G4 发射（重放 G2 逻辑，写确定地址；overflow 则拒绝提交）。
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("voxel_render.mesher.g4"),
                ..Default::default()
            });
            pass.set_pipeline(&self.pipeline_g4);
            pass.set_bind_group(0, &self.bind_g4, &[]);
            pass.dispatch_workgroups(plane_count, 1, 1);
        }

        // G5 族段压紧（单 invocation 顺序扫描）。
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("voxel_render.mesher.g5"),
                ..Default::default()
            });
            pass.set_pipeline(&self.pipeline_g5);
            pass.set_bind_group(0, &self.bind_g5g6, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }

        // G6 族段 visible 描述 + indirect args 占位（family 粒度；读写
        // G5 写入的 family_segments，须独立 pass 保证可见性）。
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("voxel_render.mesher.g6"),
                ..Default::default()
            });
            pass.set_pipeline(&self.pipeline_g6);
            pass.set_bind_group(0, &self.bind_g5g6, &[]);
            pass.dispatch_workgroups(self.config.family_count, 1, 1);
        }
    }

    /// Headless 读回辅助（集成测试用）：拷贝全部 GPU buffer 到 staging 并
    /// 阻塞读取。**正常帧路径禁止同步回读**（PLAN §12 预算纪律）。
    pub fn readback_for_test(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        workspace: &Workspace,
    ) -> GpuReadback {
        let plane_keys = readback_vec::<u32>(device, queue, workspace.plane_keys());
        let coverage_words = readback_vec::<u32>(device, queue, workspace.coverage_words());
        let plane_stats = readback_vec::<GpuPlaneStats>(device, queue, workspace.plane_stats());
        let plane_rect_counts = readback_vec::<u32>(device, queue, workspace.plane_rect_counts());
        let prefix_offsets = readback_vec::<u32>(device, queue, workspace.prefix_offsets());
        let build_rects = readback_vec::<RecordWords>(device, queue, &self.build_rects);
        let family_segments =
            readback_vec::<GpuFamilySegment>(device, queue, &self.family_segments);
        let indirect_args = readback_vec::<DrawIndirectArgs>(device, queue, &self.indirect_args);
        let build_status: Vec<GpuBuildStatus> =
            readback_vec(device, queue, workspace.build_status());
        let build_status = build_status[0];
        GpuReadback {
            plane_keys,
            coverage_words,
            plane_stats,
            plane_rect_counts,
            prefix_offsets,
            build_rects,
            family_segments,
            indirect_args,
            build_status,
        }
    }
}

/// GPU 读回快照（集成测试断言用）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuReadback {
    /// 面键网格（全部平面网格，`[p*65536 + cell]`）。
    pub plane_keys: Vec<u32>,
    /// 覆盖位图（全部平面，`[p*2048 + word]`，LSB-first）。
    pub coverage_words: Vec<u32>,
    /// 每 plane 统计（G1）。
    pub plane_stats: Vec<GpuPlaneStats>,
    /// 每 plane 矩形计数（G2）。
    pub plane_rect_counts: Vec<u32>,
    /// 前缀偏移（G3；`[task_count]` = 总矩形数）。
    pub prefix_offsets: Vec<u32>,
    /// 最终矩形（G4；有效前缀 = 前 `build_status.rect_count` 项）。
    pub build_rects: Vec<RecordWords>,
    /// 族段描述（G5/G6）。
    pub family_segments: Vec<GpuFamilySegment>,
    /// indirect args（G6 占位）。
    pub indirect_args: Vec<DrawIndirectArgs>,
    /// 全局构建状态（G0/G3）。
    pub build_status: GpuBuildStatus,
}

/// 把 GPU buffer 整块拷贝到 staging 并阻塞读回为 `Vec<T>`（测试辅助）。
fn readback_vec<T: bytemuck::Pod>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    source: &wgpu::Buffer,
) -> Vec<T> {
    let size = source.size();
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("voxel_render.mesher.readback_staging"),
        size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("voxel_render.mesher.readback_encoder"),
    });
    encoder.copy_buffer_to_buffer(source, 0, &staging, 0, size);
    queue.submit([encoder.finish()]);
    staging.map_async(wgpu::MapMode::Read, .., |_| {});
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("读回 poll 失败（GPU 工作未完成）");
    let view = staging
        .get_mapped_range(..)
        .expect("staging 必须已映射");
    let bytes: Vec<u8> = view[..].to_vec();
    drop(view);
    staging.unmap();
    assert_eq!(
        bytes.len() % std::mem::size_of::<T>(),
        0,
        "读回字节数必须为元素大小的整数倍"
    );
    bytemuck::cast_slice(&bytes).to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// G3 前缀和 WGSL 必须通过 naga 完整校验（语法 + 语义 + 能力集）。
    #[test]
    fn g3_prefix_wgsl_validates() {
        let module = naga::front::wgsl::parse_str(G3_PREFIX_WGSL).expect("G3 WGSL 语法错误");
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator
            .validate(&module)
            .expect("G3 WGSL 语义校验失败");
    }

    #[test]
    fn default_config_derives_rect_capacity_from_plane_count() {
        let config = MesherConfig::default();
        assert_eq!(
            config.build_rect_capacity,
            config.max_plane_tasks * DEFAULT_RECTS_PER_PLANE
        );
        assert_eq!(config.max_plane_tasks, MAX_PLANE_TASKS);
        assert_eq!(config.family_count, 16);
    }

    #[test]
    fn zero_capacities_are_rejected() {
        let limits = wgpu::Limits::default();
        assert!(matches!(
            validate_config(
                &MesherConfig {
                    max_plane_tasks: 0,
                    ..Default::default()
                },
                &limits
            ),
            Err(MesherError::EmptyPlaneCapacity { .. })
        ));
        assert!(matches!(
            validate_config(
                &MesherConfig {
                    build_rect_capacity: 0,
                    ..Default::default()
                },
                &limits
            ),
            Err(MesherError::EmptyRectCapacity { .. })
        ));
        assert!(matches!(
            validate_config(
                &MesherConfig {
                    family_count: 0,
                    ..Default::default()
                },
                &limits
            ),
            Err(MesherError::EmptyFamilyCount { .. })
        ));
    }

    #[test]
    fn default_config_fits_default_limits() {
        let sizes = validate_config(&MesherConfig::default(), &wgpu::Limits::default())
            .expect("默认配置必须适配默认 limits");
        // build_rects = 256 × 4096 × 8B = 8 MiB；plane_tasks = 256 × 32B = 8 KiB。
        assert_eq!(
            sizes.build_rects_bytes,
            u64::from(MAX_PLANE_TASKS * DEFAULT_RECTS_PER_PLANE) * 8
        );
        assert_eq!(sizes.plane_tasks_bytes, u64::from(MAX_PLANE_TASKS) * 32);
    }
}

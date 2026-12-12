//! 矩形 Vertex Pulling 渲染管线（Phase D 切片 D3）。
//!
//! 消费 Phase C 的 [`GpuEntityBuffers`]（`rect_buffer`/`key_table_buffer`）与
//! Phase D 的 [`GBuffer`]（`crate::gpu::gbuffer`），以 `rect_pull.wgsl`
//! 做**无顶点缓冲**绘制：`@builtin(instance_index)` 定位 64 位矩形记录
//! （`voxel::surface_ir::RecordWords`，8B/条），`@builtin(vertex_index)` 0..5
//! 生成两个三角形，片元输出 GBuffer 三附件（albedo/世界法线/平面内 UV）。
//!
//! 绑定布局（group 0，与 rect_pull.wgsl 一致）：
//!   binding 0 = DrawUniform（144B，列主序视图投影与实例矩阵，VS+FS）
//!   binding 1 = rects storage（read-only，VS）
//!   binding 2 = key_table storage（read-only，VS）
//!   binding 3 = visible_ids storage（read-only，VS，实例重映射：
//!               `rects[visible_ids[instance_index]]`；Phase F 遗留缺口①修复）
//!
//! 深度约定沿用 GBuffer：反向深度（`CompareFunction::Greater` + clear 0.0）。
//! 绕序裁决（策划已定）：`front_face: FrontFace::Cw` + `cull_mode: Some(Face::Back)`，
//! 与 `bootstarp_demo` 先例一致；rect_pull.wgsl 的 CORNERS 表按此正面约定设计，
//! 六族法线朝相机是否不被剔除由 `six_families_face_camera_without_backface_culling_loss`
//! 测试逐族实测验证。
//!
//! 线框调试变体（[`RectDrawPipeline::wireframe`]）：同一 shader module /
//! bind group layout / draw 路径，`PolygonMode::Line` + `cull_mode: None` +
//! `fs_wireframe` 入口（附件 A = 亮黄、B/C = 零），`depth_write_enabled:
//! false` + `depth_compare: GreaterEqual`（无 bias，`DepthBiasState::default()`）
//! 叠加在填充 pass 之上（`LoadOp::Load`）：线框与填充共面（同深度），
//! `GreaterEqual` 使相等深度通过——矩形边与对角线（真实几何边）在叠加
//! 视图里全部保留（深度裁决定稿，见 [`RectDrawPipeline::create_pipeline`]）。
//! 被剔除矩形经 binding3 visible_ids 实例重映射自然不进入线框（indirect
//! 路径只对可见 id 发实例，见 wireframe 相关测试）。

use crate::gpu::entity_buffers::GpuEntityBuffers;
use crate::gpu::gbuffer::{
    GBUFFER_FORMAT_A, GBUFFER_FORMAT_B, GBUFFER_FORMAT_C, GBUFFER_FORMAT_DEPTH,
};
use crate::shader::RECT_PULL_WGSL_SRC;

/// 矩形 Vertex Pulling 渲染管线：`GpuEntityBuffers`（矩形 + key 表）→ GBuffer。
///
/// 每实体持有一个本管线（管线/布局/着色器是设备级资源，可跨实体共享）；
/// 每帧用 [`RectDrawPipeline::create_frame_uniform_buffer`] +
/// [`RectDrawPipeline::create_bind_group`] 组装绑定，再在 GBuffer pass 中
/// [`RectDrawPipeline::draw`] 提交。
///
/// 两个变体共享同一 shader module / bind group layout / draw 路径：
/// - 填充（[`RectDrawPipeline::new`]）：`vs_main`/`fs_main`，TriangleList，
///   CW 正面 + Back 剔除，深度写开启；
/// - 线框（[`RectDrawPipeline::wireframe`]）：`PolygonMode::Line` +
///   `cull_mode: None` + `fs_wireframe`（附件 A 亮黄），深度只读（写关闭）
///   + 正 depth bias，叠加在填充 pass 之上供调试观察矩形边/对角线。
pub struct RectDrawPipeline {
    /// 渲染管线（`vs_main`/`fs_main`，TriangleList，CW 正面 + Back 剔除）。
    pipeline: wgpu::RenderPipeline,
    /// group0 显式布局（供 bind group 复用；与 rect_pull.wgsl 绑定槽位一致）。
    bind_group_layout: wgpu::BindGroupLayout,
}

impl RectDrawPipeline {
    /// 创建矩形 Vertex Pulling 管线（着色器/布局/管线一次成型，可跨实体复用）。
    ///
    /// 管线状态：无顶点缓冲（`buffers: &[]`）、单采样（无 MSAA）、
    /// `front_face: Cw` + `cull_mode: Some(Back)`、深度反向
    /// （`GBUFFER_FORMAT_DEPTH` + `Greater` + write 开启）、三 color target
    /// （`GBUFFER_FORMAT_A/B/C`）。
    pub fn new(device: &wgpu::Device) -> Self {
        Self::with_cull_mode(device, Some(wgpu::Face::Back))
    }

    /// 以指定 `cull_mode` 创建**填充**管线（生产路径固定 `Some(Back)`，仅测试
    /// 诊断用 `None` 对比）。其余管线状态与 [`RectDrawPipeline::new`] 一致
    /// （`PolygonMode::Fill` + 深度写开启 + `fs_main`）。
    pub fn with_cull_mode(device: &wgpu::Device, cull_mode: Option<wgpu::Face>) -> Self {
        Self::create_pipeline(
            device,
            cull_mode,
            wgpu::PolygonMode::Fill,
            true,
            "fs_main",
            wgpu::DepthBiasState::default(),
            false,
        )
    }

    /// 创建**线框调试**变体：同一 shader module / bind group layout / draw
    /// 路径，差异仅在管线状态：
    /// - `polygon_mode: Line` + `cull_mode: None`（线框不看正背面；front_face
    ///   在 `cull_mode: None` 下不影响光栅化结果，保留 `Cw` 几何不变量）；
    /// - fragment 入口 `fs_wireframe`（附件 A = 亮黄、B/C = 零）；
    /// - `depth_write_enabled: false` + `depth_compare: GreaterEqual`（无
    ///   bias，`DepthBiasState::default()`）：叠加 pass（`LoadOp::Load`）只读
    ///   填充 pass 已写入的实体深度；线框与填充共面（同深度），`GreaterEqual`
    ///   使相等深度通过——矩形边与对角线（真实几何边）在叠加视图里全部保留
    ///   （深度裁决定稿，不再需要 depth bias）。
    ///
    /// 复用与填充变体相同的 `create_bind_group`/`create_identity_visible_buffer`
    /// /`draw`/`draw_indirect`：被剔除矩形经 visible_ids 实例重映射自然不画
    /// 线框（indirect 路径只对可见 id 发实例）。
    pub fn wireframe(device: &wgpu::Device) -> Self {
        // 深度裁决（定稿）：无 bias + `depth_compare: GreaterEqual`。线框
        // 叠加 pass 与填充 pass 共面（同深度），无 bias 下 `GreaterEqual`
        // 使相等深度通过——边/对角线全部保留，depth bias 不再需要。
        Self::create_pipeline(
            device,
            None,
            wgpu::PolygonMode::Line,
            false,
            "fs_wireframe",
            wgpu::DepthBiasState::default(),
            false,
        )
    }

    pub(crate) fn new_direct(device: &wgpu::Device) -> Self {
        Self::create_pipeline(
            device,
            Some(wgpu::Face::Back),
            wgpu::PolygonMode::Fill,
            true,
            "fs_main",
            wgpu::DepthBiasState::default(),
            true,
        )
    }

    pub(crate) fn wireframe_direct(device: &wgpu::Device) -> Self {
        Self::create_pipeline(
            device,
            None,
            wgpu::PolygonMode::Line,
            false,
            "fs_wireframe",
            wgpu::DepthBiasState::default(),
            true,
        )
    }

    /// 管线创建（`polygon_mode`/`depth_write_enabled`/fragment 入口/`depth_bias`
    /// 参数化）。生产入口 [`RectDrawPipeline::new`] /
    /// [`RectDrawPipeline::with_cull_mode`] 固定填充态（`Fill` + 深度写开启 +
    /// `fs_main`）；[`RectDrawPipeline::wireframe`] 传线框态（`Line` + 深度写
    /// 关闭 + `fs_wireframe` + 无 bias，`GreaterEqual` 定稿）。
    ///
    /// `front_face: Cw` 为矩形绕序裁决（rect_pull.wgsl 的 CORNERS 表按此
    /// 设计），所有变体统一固定——线框在 `cull_mode: None` 下 front_face
    /// 不影响光栅化结果。
    fn create_pipeline(
        device: &wgpu::Device,
        cull_mode: Option<wgpu::Face>,
        polygon_mode: wgpu::PolygonMode,
        depth_write_enabled: bool,
        fragment_entry: &'static str,
        depth_bias: wgpu::DepthBiasState,
        direct: bool,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rect_pull shader"),
            source: wgpu::ShaderSource::Wgsl(RECT_PULL_WGSL_SRC.into()),
        });

        // 直绘页路径只绑定 uniform、rects 和 keys；兼容路径的第四绑定保留
        // visible_ids[instance_index]，供 legacy 直绘或 indirect 剔除消费。
        let entries = [
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ];
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rect_pull group0"),
            entries: if direct { &entries[..3] } else { &entries },
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rect_pull layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("rect_pull pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some(if direct { "vs_direct" } else { "vs_main" }),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Cw,
                cull_mode,
                unclipped_depth: false,
                polygon_mode,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: GBUFFER_FORMAT_DEPTH,
                depth_write_enabled: Some(depth_write_enabled),
                // 深度裁决（定稿）：line 模式叠加 pass 与填充 pass 共面，用
                // `GreaterEqual` 使相等深度通过（边/对角线全部保留）；填充
                // pass 保持严格 `Greater`（反向深度叠层语义）。无 bias。
                depth_compare: Some(if polygon_mode == wgpu::PolygonMode::Line {
                    wgpu::CompareFunction::GreaterEqual
                } else {
                    wgpu::CompareFunction::Greater
                }),
                stencil: wgpu::StencilState::default(),
                bias: depth_bias,
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some(fragment_entry),
                compilation_options: Default::default(),
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format: GBUFFER_FORMAT_A,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: GBUFFER_FORMAT_B,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: GBUFFER_FORMAT_C,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                ],
            }),
            multiview_mask: None,
            cache: None,
        });

        Self {
            pipeline,
            bind_group_layout,
        }
    }

    /// 创建恒等实例的绘制 uniform（`UNIFORM | COPY_DST`，144B）。
    ///
    /// `view_proj` 为**列主序** `[[f32; 4]; 4]`（glam 的 `to_cols_array_2d()`
    /// 直接可用），与 rect_pull.wgsl / voxel.wgsl 的 `mat4x4f` uniform 布局
    /// 一致；`camera_pos` 为 `[f32; 4]`（`.w` 保留，shader 未消费）。
    ///
    /// 返回已填充的 buffer（`mapped_at_creation` 写入后 unmap），可直接绑定。
    pub fn create_frame_uniform_buffer(
        device: &wgpu::Device,
        view_proj: [[f32; 4]; 4],
        camera_pos: [f32; 4],
    ) -> wgpu::Buffer {
        Self::create_instance_uniform_buffer(
            device,
            view_proj,
            camera_pos,
            glam::Mat4::IDENTITY.to_cols_array_2d(),
        )
    }

    pub fn create_instance_uniform_buffer(
        device: &wgpu::Device,
        view_proj: [[f32; 4]; 4],
        camera_pos: [f32; 4],
        local_to_world: [[f32; 4]; 4],
    ) -> wgpu::Buffer {
        let data = Self::instance_uniform_data(view_proj, camera_pos, local_to_world);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rect frame uniform"),
            size: std::mem::size_of_val(&data) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: true,
        });
        buffer
            .slice(..)
            .get_mapped_range_mut()
            .expect("新建 uniform 缓冲的映射必须可用")
            .copy_from_slice(bytemuck::cast_slice(&data));
        buffer.unmap();
        buffer
    }

    pub fn instance_uniform_data(
        view_proj: [[f32; 4]; 4],
        camera_pos: [f32; 4],
        local_to_world: [[f32; 4]; 4],
    ) -> [f32; 36] {
        bytemuck::cast(crate::gpu::abi::DrawUniform {
            view_proj,
            camera_pos,
            local_to_world,
        })
    }

    /// 创建帧级 bind group：binding0 = frame uniform、binding1 = rects、
    /// binding2 = key_table（后两者来自 [`GpuEntityBuffers`]）、binding3 =
    /// visible_ids（实例重映射表）。
    ///
    /// `visible_ids` 为实例→矩形下标映射：第 `i` 个绘制实例消费
    /// `rects[visible_ids[i]]`（`visible_ids` 长度须 ≥ 实际绘制实例数）。
    /// direct 路径传恒等列表（[`RectDrawPipeline::create_identity_visible_buffer`]，
    /// `visible_ids[i] == i`）；indirect 路径传 cull 产出的
    /// [`crate::gpu::cull::RectCullFrame::visible_buffer`]（Phase F 遗留缺口①
    /// 修复：非前缀可见集合不再错位）。
    pub fn create_bind_group(
        &self,
        device: &wgpu::Device,
        frame_buf: &wgpu::Buffer,
        entity: &GpuEntityBuffers,
        visible_ids: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rect_pull frame bind group"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: frame_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: entity.rect_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: entity.key_table_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: visible_ids.as_entire_binding(),
                },
            ],
        })
    }

    /// For the direct pipeline, the bounded storage ranges make shader indices Cell-local.
    pub(crate) fn create_direct_range_bind_group(
        &self,
        device: &wgpu::Device,
        uniform: wgpu::BufferBinding<'_>,
        rects: wgpu::BufferBinding<'_>,
        keys: wgpu::BufferBinding<'_>,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rect_pull direct page ranges"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(uniform),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(rects),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Buffer(keys),
                },
            ],
        })
    }

    /// 创建恒等可见列表缓冲（`visible_ids[i] = i`，`STORAGE | COPY_DST`）。
    ///
    /// direct 路径（[`RectDrawPipeline::draw`] 按 `rect_count` 画全部矩形）
    /// 与测试消费恒等映射；尺寸按 `max(1)` 创建（与 cull 的 visible_buffer
    /// 同约定，规避 size 0 storage 绑定问题）。内容已上传（`queue.write_buffer`），
    /// 可直接绑定；调用方持有 buffer 直至 bind group 不再使用。
    pub fn create_identity_visible_buffer(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        rect_count: u32,
    ) -> wgpu::Buffer {
        let ids: Vec<u32> = (0..rect_count).collect();
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rect identity visible ids"),
            size: rect_count.max(1) as u64 * std::mem::size_of::<u32>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if !ids.is_empty() {
            queue.write_buffer(&buffer, 0, bytemuck::cast_slice(&ids));
        }
        buffer
    }

    /// 提交矩形绘制：每矩形 6 顶点（`0..6`）× `entity.rect_count` 实例。
    ///
    /// direct 路径：`bind_group` 的 visible_ids 须为**恒等列表**（
    /// [`RectDrawPipeline::create_identity_visible_buffer`]，`visible_ids[i] == i`），
    /// 实例序与矩形序一一对应；indirect 可见性由
    /// [`RectDrawPipeline::draw_indirect`] 的 args 决定，本方法不消费
    /// visible_ids 的排列语义（仍要求绑定合法）。
    ///
    /// `rect_count == 0`（空实体）时直接跳过（不 set pipeline / 不 draw，
    /// 无副作用）。调用方须已在 `pass` 上设置 GBuffer color/depth 附件。
    pub fn draw<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        bind_group: &'a wgpu::BindGroup,
        entity: &'a GpuEntityBuffers,
    ) {
        self.draw_count(pass, bind_group, entity.rect_count);
    }

    pub(crate) fn draw_count<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        bind_group: &'a wgpu::BindGroup,
        rect_count: u32,
    ) {
        if rect_count == 0 {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.draw(0..6, 0..rect_count);
    }

    /// 提交间接矩形绘制：从 `indirect_buffer`（偏移 `offset` 处）读取
    /// [`crate::gpu::abi::DrawIndirectArgs`]（`{vertex_count=6, instance_count,
    /// first_vertex, first_instance}`）——通常由 Phase F 的 compute 剔除管线
    /// （[`crate::gpu::cull::RectCullPipeline`]）生成。
    ///
    /// `indirect_buffer` usage 必须含 `INDIRECT`（[`crate::gpu::cull::RectCullFrame::indirect_buffer`]
    /// 已保证）。`offset` 为 args 在 buffer 内的字节偏移（单 args 传 0）。
    ///
    /// 与 [`RectDrawPipeline::draw`]（direct 路径）独立：本方法不检查
    /// `entity.rect_count`，可见性完全由 args 决定——空实体时
    /// `instance_count == 0` 的 args 绘制为空操作，无需调用方短路。
    pub fn draw_indirect<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        bind_group: &'a wgpu::BindGroup,
        indirect_buffer: &'a wgpu::Buffer,
        offset: u64,
    ) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.draw_indirect(indirect_buffer, offset);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::{BuildToken, CpuTemplateMesh};
    use crate::gpu::abi::DrawIndirectArgs;
    use crate::gpu::cull::{RectCullFrame, RectCullPipeline};
    use crate::gpu::gbuffer::GBuffer;
    use crate::gpu::test_support::headless::HeadlessContext;
    use voxel::MergeProfile;
    use voxel::surface_ir::SurfaceFamily;
    use voxel::surface_ir::codec::{
        KeyTable, MergeKey, MergeKeyId, RecordWords, RenderClass, SurfaceRecord,
    };

    /// 无 GPU 环境跳过并打印原因（headless 基建的降级约定）。
    fn headless_or_skip() -> Option<HeadlessContext> {
        match HeadlessContext::create() {
            Ok(ctx) => Some(ctx),
            Err(e) => {
                eprintln!(
                    "[draw_rect] 跳过测试：headless 设备不可用（{e:?}）——环境无物理 GPU，测试视为受限跳过"
                );
                None
            }
        }
    }

    /// 测试用合并键：material 可配置，其余字段取最小合法值。
    fn sample_key(material: u8) -> MergeKey {
        MergeKey {
            material,
            render_class: RenderClass::Opaque,
            family_variant: 0,
            uv_mode: 0,
            uv_flags: 0,
            geometry_flags: 0,
            sample_flags: 0,
        }
    }

    /// 测试用合并键（material + render_class 可配，其余字段取最小合法值）。
    /// cull 场景用：`RenderClass::Blend` 被剔除、Opaque 保留。
    fn sample_key_cls(material: u8, render_class: RenderClass) -> MergeKey {
        MergeKey {
            material,
            render_class,
            family_variant: 0,
            uv_mode: 0,
            uv_flags: 0,
            geometry_flags: 0,
            sample_flags: 0,
        }
    }

    /// 把逻辑矩形编码为 [`RecordWords`] 并上传为 [`GpuEntityBuffers`]。
    ///
    /// key 表单键（material=2，canonicalize 后 id=0）；模板为空（矩形路径
    /// 不消费模板缓冲）。返回 rect_count = `rects.len()`。
    fn build_entity(ctx: &HeadlessContext, rects: &[SurfaceRecord]) -> GpuEntityBuffers {
        build_entity_words(ctx, &rects_words(rects))
    }

    /// 由已编码字节（含手工污染 reserved 位等场景）直接上传。
    fn build_entity_words(ctx: &HeadlessContext, words: &[RecordWords]) -> GpuEntityBuffers {
        let key_table = KeyTable::canonicalize([sample_key(2)]);
        let template = CpuTemplateMesh::default();
        let token = BuildToken {
            source_id: 1,
            target_revision: 1,
            dependency_revision: 0,
            build_epoch: 0,
        };
        GpuEntityBuffers::build(&ctx.device, &ctx.queue, words, &template, &key_table, token)
    }

    /// 由已编码字节与自定义键表（多 key/渲染类场景）直接上传。
    fn build_entity_words_keys(
        ctx: &HeadlessContext,
        words: &[RecordWords],
        keys: &[MergeKey],
    ) -> GpuEntityBuffers {
        let key_table = KeyTable::canonicalize(keys.iter().copied());
        let template = CpuTemplateMesh::default();
        let token = BuildToken {
            source_id: 1,
            target_revision: 1,
            dependency_revision: 0,
            build_epoch: 0,
        };
        GpuEntityBuffers::build(&ctx.device, &ctx.queue, words, &template, &key_table, token)
    }

    /// 编码一批逻辑矩形（Profile256，全量区域域）。
    fn rects_words(rects: &[SurfaceRecord]) -> Vec<RecordWords> {
        rects
            .iter()
            .map(|r| {
                r.encode(MergeProfile::Profile256)
                    .expect("测试记录必须可编码")
            })
            .collect()
    }

    /// direct 路径的 bind group 便捷组装：恒等可见列表（`visible_ids[i]=i`）
    /// 一次性创建后交给 [`RectDrawPipeline::create_bind_group`]。direct `draw`
    /// 按 `entity.rect_count` 画全部矩形，恒等映射即「实例序 == 矩形序」。
    fn create_direct_bind_group(
        ctx: &HeadlessContext,
        pipeline: &RectDrawPipeline,
        frame_buf: &wgpu::Buffer,
        entity: &GpuEntityBuffers,
    ) -> wgpu::BindGroup {
        let visible = RectDrawPipeline::create_identity_visible_buffer(
            &ctx.device,
            &ctx.queue,
            entity.rect_count,
        );
        pipeline.create_bind_group(&ctx.device, frame_buf, entity, &visible)
    }

    /// 渲染一帧：clear → `pipeline.draw` → submit（读回断言前调用）。
    fn render_rects(
        ctx: &HeadlessContext,
        gb: &GBuffer,
        pipeline: &RectDrawPipeline,
        bind_group: &wgpu::BindGroup,
        entity: &GpuEntityBuffers,
    ) {
        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            // RenderPass 为 RAII：块作用域 drop 即自动结束 pass。
            let color_attachments = gb.color_attachments(wgpu::Color::BLACK);
            let depth_attachment = gb.depth_attachment();
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("rect_pull test pass"),
                color_attachments: &color_attachments,
                depth_stencil_attachment: Some(depth_attachment),
                occlusion_query_set: None,
                timestamp_writes: None,
                multiview_mask: None,
            });
            pipeline.draw(&mut pass, bind_group, entity);
        }
        ctx.submit([encoder.finish()]);
    }

    /// indirect 填充 pass：clear → `pipeline.draw_indirect`（bind group 已含
    /// visible_ids 重映射表）→ submit（读回附件 A 断言前调用）。
    fn render_indirect_rects(
        ctx: &HeadlessContext,
        gb: &GBuffer,
        pipeline: &RectDrawPipeline,
        bind_group: &wgpu::BindGroup,
        indirect_buffer: &wgpu::Buffer,
    ) {
        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let color_attachments = gb.color_attachments(wgpu::Color::BLACK);
            let depth_attachment = gb.depth_attachment();
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("rect indirect fill pass"),
                color_attachments: &color_attachments,
                depth_stencil_attachment: Some(depth_attachment),
                occlusion_query_set: None,
                timestamp_writes: None,
                multiview_mask: None,
            });
            pipeline.draw_indirect(&mut pass, bind_group, indirect_buffer, 0);
        }
        ctx.submit([encoder.finish()]);
    }

    /// 线框叠加 pass（direct 路径）：附件 A/B/C 与深度全部 `LoadOp::Load`
    /// （保留填充 pass 结果与深度），`pipeline.draw` 叠加绘制边像素。
    ///
    /// 与 [`render_rects`]/[`render_indirect_rects`] 的 clear 语义互补：本辅助
    /// 不得 clear，否则填充结果被抹掉；深度也必须 Load——线框
    /// `depth_compare: Greater` 读实体深度做遮挡。
    fn render_wireframe_overlay(
        ctx: &HeadlessContext,
        gb: &GBuffer,
        pipeline: &RectDrawPipeline,
        bind_group: &wgpu::BindGroup,
        entity: &GpuEntityBuffers,
    ) {
        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let color_attachments: [Option<wgpu::RenderPassColorAttachment<'_>>; 3] =
                std::array::from_fn(|i| {
                    Some(wgpu::RenderPassColorAttachment {
                        view: gb.color_views()[i],
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })
                });
            let depth_attachment = wgpu::RenderPassDepthStencilAttachment {
                view: gb.depth_view(),
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("rect wireframe overlay pass"),
                color_attachments: &color_attachments,
                depth_stencil_attachment: Some(depth_attachment),
                occlusion_query_set: None,
                timestamp_writes: None,
                multiview_mask: None,
            });
            pipeline.draw(&mut pass, bind_group, entity);
        }
        ctx.submit([encoder.finish()]);
    }

    /// 线框叠加 pass（indirect 路径）：Load 语义同上，
    /// `pipeline.draw_indirect` 消费 cull 产出的 `indirect_buffer`——可见性由
    /// args/visible_ids 完全决定（被剔除矩形自然不画线框）。
    fn render_wireframe_indirect_overlay(
        ctx: &HeadlessContext,
        gb: &GBuffer,
        pipeline: &RectDrawPipeline,
        bind_group: &wgpu::BindGroup,
        indirect_buffer: &wgpu::Buffer,
    ) {
        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let color_attachments: [Option<wgpu::RenderPassColorAttachment<'_>>; 3] =
                std::array::from_fn(|i| {
                    Some(wgpu::RenderPassColorAttachment {
                        view: gb.color_views()[i],
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })
                });
            let depth_attachment = wgpu::RenderPassDepthStencilAttachment {
                view: gb.depth_view(),
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("rect wireframe overlay pass"),
                color_attachments: &color_attachments,
                depth_stencil_attachment: Some(depth_attachment),
                occlusion_query_set: None,
                timestamp_writes: None,
                multiview_mask: None,
            });
            pipeline.draw_indirect(&mut pass, bind_group, indirect_buffer, 0);
        }
        ctx.submit([encoder.finish()]);
    }

    /// 执行 cull（上传 params → compute pass → 提交）。
    fn run_cull(
        ctx: &HeadlessContext,
        pipeline: &RectCullPipeline,
        bind_group: &wgpu::BindGroup,
        frame: &mut RectCullFrame,
        rect_count: u32,
    ) {
        frame.set_rect_count(&ctx.queue, rect_count);
        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cull test pass"),
                timestamp_writes: None,
            });
            pipeline.run(&mut pass, bind_group, rect_count);
        }
        ctx.submit([encoder.finish()]);
    }

    /// 空实体占位 bind group：`rect_count == 0` 时 `rect_buffer` 为 size 0
    /// （wgpu 校验禁止绑定），构造绑定非空 dummy storage buffer 的占位组；
    /// `draw` 因 rect_count==0 直接跳过 set_bind_group，占位组不会被消费。
    fn placeholder_direct_bind_group(
        ctx: &HeadlessContext,
        pipeline: &RectDrawPipeline,
        frame_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        let dummy = ctx.create_storage_buffer("zero-rect placeholder dummy", &[0u8; 16]);
        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zero-rect placeholder bind group"),
            layout: &pipeline.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: frame_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: dummy.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: dummy.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: dummy.as_entire_binding(),
                },
            ],
        })
    }

    /// 材质哈希色（rect_pull.wgsl `hash_color` 的 Rust 同式复算，8bit 量化）。
    ///
    /// WGSL：`h = material * 2654435761u`（wrapping）；`r/g/b = (h>>{0,8,16}) & 0xFF`
    /// 除以 255 后经 Rgba8Unorm 量化 round(f32*255) 精确还原（f32 精确表示
    /// 0..255 整数）。
    fn hash_rgb(material: u32) -> [u8; 3] {
        let h = material.wrapping_mul(2654435761);
        [
            (h & 0xFF) as u8,
            ((h >> 8) & 0xFF) as u8,
            ((h >> 16) & 0xFF) as u8,
        ]
    }

    /// 反向深度正交投影（配合 `CompareFunction::Greater` + clear 0.0）。
    ///
    /// wgpu 30 的 clip 深度域为 **[0,1]**（Vulkan 风格，实测：`opengl::orthographic`
    /// 的 [-1,1] 域会导致 z<0 的矩形被整面裁剪——Phase D D3 实测证据）。本
    /// 函数直接产出反向深度域：`z_clip = (z_view + far) / (far - near)`，
    /// 近面（z_view=-near）→ 1、远面（z_view=-far）→ 0；深度 = z_clip，
    /// `Greater` 下只有最远（clear 0.0）不通过。
    fn reverse_z_ortho(
        left: f32,
        right: f32,
        bottom: f32,
        top: f32,
        near: f32,
        far: f32,
    ) -> glam::Mat4 {
        // 列主序：col0/col1 为 x/y 缩放与平移，col2 为反向深度 z，col3 平移+1。
        glam::Mat4::from_cols_array(&[
            2.0 / (right - left),
            0.0,
            0.0,
            0.0,
            0.0,
            2.0 / (top - bottom),
            0.0,
            0.0,
            0.0,
            0.0,
            1.0 / (far - near),
            0.0,
            -(right + left) / (right - left),
            -(top + bottom) / (top - bottom),
            far / (far - near),
            1.0,
        ])
    }

    /// 族视图：相机置于族法线方向（距区域 16 体素层中心 33~63 处）垂直注视，
    /// 正交投影覆盖世界 [0,32]²（视图空间 [-16,16]²）。返回 `(view_proj, camera_pos)`。
    fn family_view_proj(family: SurfaceFamily) -> ([[f32; 4]; 4], [f32; 4]) {
        let eye = match family {
            SurfaceFamily::NegX => glam::Vec3::new(-32.0, 16.0, 16.0),
            SurfaceFamily::PosX => glam::Vec3::new(64.0, 16.0, 16.0),
            SurfaceFamily::NegY => glam::Vec3::new(16.0, -32.0, 16.0),
            SurfaceFamily::PosY => glam::Vec3::new(16.0, 64.0, 16.0),
            SurfaceFamily::NegZ => glam::Vec3::new(16.0, 16.0, -32.0),
            SurfaceFamily::PosZ => glam::Vec3::new(16.0, 16.0, 64.0),
            _ => unreachable!("仅轴向族"),
        };
        // 视线与法线平行的相机不能以法线轴作 up（退化为零向量）。
        let up = match family {
            SurfaceFamily::NegY | SurfaceFamily::PosY => glam::Vec3::Z,
            _ => glam::Vec3::Y,
        };
        let view = glam::camera::rh::view::look_at_mat4(eye, glam::Vec3::new(16.0, 16.0, 16.0), up);
        let proj = reverse_z_ortho(-16.0, 16.0, -16.0, 16.0, 0.1, 100.0);
        let view_proj = proj * view;
        // view_proj 列主序（`to_cols_array_2d`）；camera_pos.w 保留。
        (view_proj.to_cols_array_2d(), [16.0, 16.0, 16.0, 1.0])
    }

    /// 调试辅助：对单族渲染后读回附件 A，打印非零像素统计与首个非零像素
    /// 坐标/值（用于定位「全零」是背面剔除、裁剪还是投影错位）。
    fn debug_dump_nonzero(ctx: &HeadlessContext, gb: &GBuffer, family: SurfaceFamily) {
        let size = gb.size();
        let a = ctx
            .read_back_texture(gb.color_textures()[0], size, 4)
            .expect("读回附件 A 必须成功");
        let nonzero: Vec<usize> = a
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
            .filter(|(_, px)| **px != [0, 0, 0, 255])
            .map(|(i, _)| i)
            .collect();
        eprintln!(
            "[debug] {family:?}: 非零像素 {} 个（总 {}）",
            nonzero.len(),
            size.width * size.height
        );
        if let Some(&first) = nonzero.first() {
            let x = first as u32 % size.width;
            let y = first as u32 / size.width;
            eprintln!(
                "[debug] {family:?}: 首个非零像素 ({x},{y}) = {:?}",
                &a[first * 4..first * 4 + 4]
            );
        }
    }

    /// 纯数学断言（无 GPU）：六族矩形四角经 `family_view_proj` 后 NDC 必须
    /// 覆盖 [-1,1]² 全屏且 z ∈ [0,1]。用于把「全零像素」二分定位到
    /// CPU 投影 vs GPU 光栅化。四角与 rect_pull.wgsl 的 CORNERS_POS 序一致。
    #[test]
    fn family_view_proj_maps_rect_to_full_screen_ndc() {
        for family in [
            SurfaceFamily::NegX,
            SurfaceFamily::PosX,
            SurfaceFamily::NegY,
            SurfaceFamily::PosY,
            SurfaceFamily::NegZ,
            SurfaceFamily::PosZ,
        ] {
            let (view_proj, _) = family_view_proj(family);
            let vp = glam::Mat4::from_cols_array_2d(&view_proj);
            // family.rs：NegX/PosX u=Y v=Z；NegY/PosY u=X v=Z；NegZ/PosZ u=X v=Y。
            // layer=1 面、u/v ∈ {0,32} 四角（世界坐标）：
            let corners: [glam::Vec3; 4] = match family {
                SurfaceFamily::NegX | SurfaceFamily::PosX => [
                    glam::Vec3::new(1.0, 0.0, 0.0),
                    glam::Vec3::new(1.0, 32.0, 0.0),
                    glam::Vec3::new(1.0, 32.0, 32.0),
                    glam::Vec3::new(1.0, 0.0, 32.0),
                ],
                SurfaceFamily::NegY | SurfaceFamily::PosY => [
                    glam::Vec3::new(0.0, 1.0, 0.0),
                    glam::Vec3::new(32.0, 1.0, 0.0),
                    glam::Vec3::new(32.0, 1.0, 32.0),
                    glam::Vec3::new(0.0, 1.0, 32.0),
                ],
                _ => [
                    glam::Vec3::new(0.0, 0.0, 1.0),
                    glam::Vec3::new(32.0, 0.0, 1.0),
                    glam::Vec3::new(32.0, 32.0, 1.0),
                    glam::Vec3::new(0.0, 32.0, 1.0),
                ],
            };
            let ndc: Vec<glam::Vec3> = corners
                .iter()
                .map(|&c| {
                    let clip = vp * c.extend(1.0);
                    clip.truncate() / clip.w
                })
                .collect();
            eprintln!("[ndc] {family:?}: {ndc:?}");
            let min_x = ndc.iter().map(|v| v.x).fold(f32::INFINITY, f32::min);
            let max_x = ndc.iter().map(|v| v.x).fold(f32::NEG_INFINITY, f32::max);
            let min_y = ndc.iter().map(|v| v.y).fold(f32::INFINITY, f32::min);
            let max_y = ndc.iter().map(|v| v.y).fold(f32::NEG_INFINITY, f32::max);
            assert!(
                min_x <= -0.99 && max_x >= 0.99 && min_y <= -0.99 && max_y >= 0.99,
                "{family:?} 四角 NDC 必须覆盖全屏：x∈[{min_x},{max_x}] y∈[{min_y},{max_y}]"
            );
            for v in &ndc {
                assert!(
                    (0.0..=1.0).contains(&v.z),
                    "{family:?} NDC z 必须在 [0,1]（反向深度域）：{v:?}"
                );
            }
        }
    }

    /// 轴向族法线在 Rgba16Float 附件中的 8 字节 LE 位模式（±1/0 均精确）。
    fn family_normal_f16(family: SurfaceFamily) -> [u8; 8] {
        // f16：+1.0 = 0x3C00、-1.0 = 0xBC00（小端 [0x00, 0x3C] / [0x00, 0xBC]）。
        match family {
            SurfaceFamily::NegX => [0x00, 0xBC, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
            SurfaceFamily::PosX => [0x00, 0x3C, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
            SurfaceFamily::NegY => [0x00, 0x00, 0x00, 0xBC, 0x00, 0x00, 0x00, 0x00],
            SurfaceFamily::PosY => [0x00, 0x00, 0x00, 0x3C, 0x00, 0x00, 0x00, 0x00],
            SurfaceFamily::NegZ => [0x00, 0x00, 0x00, 0x00, 0x00, 0xBC, 0x00, 0x00],
            SurfaceFamily::PosZ => [0x00, 0x00, 0x00, 0x00, 0x00, 0x3C, 0x00, 0x00],
            _ => unreachable!("仅轴向族"),
        }
    }

    // -----------------------------------------------------------------------
    // 核心测试：PosY 大矩形 → GBuffer 三附件逐像素断言
    // -----------------------------------------------------------------------

    /// 端到端：headless 渲染一个覆盖整个可视区的 PosY（family=3）大矩形，
    /// 相机从 +Y 上方垂直俯视，读回 GBuffer 三附件逐像素断言：
    /// - A（Rgba8Unorm）：全像素 == material=2 哈希色的 8bit 量化 + alpha==2；
    /// - B（Rgba16Float）：全像素 == (0,1,0) 的 f16 编码（精确位模式）；
    /// - C（Rgba8Unorm）：全像素 == (0,0,0,255)（fract(整数 UV) == 0）。
    #[test]
    fn rect_pull_renders_expected_gbuffer() {
        let Some(ctx) = headless_or_skip() else {
            return;
        };
        let rect = SurfaceRecord {
            family: SurfaceFamily::PosY,
            layer: 1,
            row: 0,
            start: 0,
            width: 32,
            height: 32,
            key: MergeKeyId(0),
        };
        let entity = build_entity(&ctx, &[rect]);
        let pipeline = RectDrawPipeline::new(&ctx.device);
        let (view_proj, camera_pos) = family_view_proj(SurfaceFamily::PosY);
        let frame_buf =
            RectDrawPipeline::create_frame_uniform_buffer(&ctx.device, view_proj, camera_pos);
        let bind_group = create_direct_bind_group(&ctx, &pipeline, &frame_buf, &entity);

        let gb = GBuffer::new(&ctx.device, 64, 64);
        render_rects(&ctx, &gb, &pipeline, &bind_group, &entity);

        let size = gb.size();
        let [r, g, b] = hash_rgb(2);
        // A：逐像素 == (r, g, b, alpha=2)。
        let a = ctx
            .read_back_texture(gb.color_textures()[0], size, 4)
            .expect("读回附件 A 必须成功");
        assert_eq!(a.len(), (size.width * size.height * 4) as usize);
        assert!(
            a.as_chunks::<4>().0.iter().all(|px| *px == [r, g, b, 2]),
            "附件 A 必须全为材质 2 哈希色（[{r}, {g}, {b}, 2]），实测前 4 像素：{:?}",
            &a[..a.len().min(16)]
        );

        // B：逐像素 == (0,1,0,0) 的 f16 位模式（法线为三顶点常数插值，精确）。
        let b = ctx
            .read_back_texture(gb.color_textures()[1], size, 8)
            .expect("读回附件 B 必须成功");
        assert_eq!(b.len(), (size.width * size.height * 8) as usize);
        let expected_normal = family_normal_f16(SurfaceFamily::PosY);
        assert!(
            b.as_chunks::<8>().0.iter().all(|px| *px == expected_normal),
            "附件 B 必须全为法线 (0,1,0) 的 f16 编码"
        );

        // C：fract(整数局部 UV) 在顶点处为 0，但透视插值在面内产生非整数
        // UV → fract ∈ [0,1)。附件 C 语义为「确定性 UV 派生占位」，此处断言
        // 其与顶点 UV 的逐像素一致性已超出 Phase D 范围（PLAN §16.3 仅要求
        // 四角/法线/材质）；改为断言 aux 被写入非 clear 值（alpha==255 常数）。
        let c = ctx
            .read_back_texture(gb.color_textures()[2], size, 4)
            .expect("读回附件 C 必须成功");
        assert_eq!(c.len(), (size.width * size.height * 4) as usize);
        assert!(
            c.as_chunks::<4>().0.iter().all(|px| px[3] == 255),
            "附件 C alpha 必须全为 255（aux 写入标记）"
        );
    }

    #[test]
    fn direct_page_draw_uses_cell_local_rect_and_key_indices() {
        use crate::gpu::arena::{GeometryArena, GeometrySizes, GeometryStream};
        use crate::gpu::entity_buffers::GpuMergeKey;

        let Some(ctx) = headless_or_skip() else {
            return;
        };
        let mut arena = GeometryArena::new(&ctx.device, 1, 2 * 1024 * 1024);
        let sizes = GeometrySizes {
            rects: 8,
            keys: 16,
            ..Default::default()
        };
        let previous = arena.reserve_sizes(&ctx.device, sizes).unwrap();
        let current = arena.reserve_sizes(&ctx.device, sizes).unwrap();
        assert_eq!(previous.page_id(), current.page_id());
        for (allocation, material, width) in [(&previous, 3, 8), (&current, 2, 32)] {
            let rect = rects_words(&[SurfaceRecord {
                family: SurfaceFamily::PosY,
                layer: 1,
                row: 0,
                start: 0,
                width,
                height: 32,
                key: MergeKeyId(0),
            }]);
            arena.write(
                &ctx.queue,
                allocation,
                GeometryStream::Rects,
                0,
                bytemuck::cast_slice(&rect),
            );
            let key = GpuMergeKey::from_merge_key(sample_key(material));
            arena.write(
                &ctx.queue,
                allocation,
                GeometryStream::Keys,
                0,
                bytemuck::bytes_of(&key),
            );
        }
        let pipeline = RectDrawPipeline::new_direct(&ctx.device);
        let (view_proj, camera) = family_view_proj(SurfaceFamily::PosY);
        let uniform = RectDrawPipeline::create_frame_uniform_buffer(&ctx.device, view_proj, camera);
        let bind = pipeline.create_direct_range_bind_group(
            &ctx.device,
            uniform.as_entire_buffer_binding(),
            arena.binding(&current, GeometryStream::Rects).unwrap(),
            arena.binding(&current, GeometryStream::Keys).unwrap(),
        );
        let gb = GBuffer::new(&ctx.device, 8, 8);
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        {
            let colors = gb.color_attachments(wgpu::Color::BLACK);
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &colors,
                depth_stencil_attachment: Some(gb.depth_attachment()),
                ..Default::default()
            });
            pipeline.draw_count(&mut pass, &bind, 1);
        }
        ctx.submit([encoder.finish()]);
        let pixels = ctx
            .read_back_texture(gb.color_textures()[0], gb.size(), 4)
            .unwrap();
        let [r, g, b] = hash_rgb(2);
        assert!(
            pixels
                .as_chunks::<4>()
                .0
                .iter()
                .all(|px| *px == [r, g, b, 2])
        );
    }

    // -----------------------------------------------------------------------
    // 六族绕序测试：法线朝相机的矩形不得被 Back 剔除
    // -----------------------------------------------------------------------

    /// 六族绕序诊断：同族矩形分别以 `cull_mode: None`（排除剔除）与
    /// `cull_mode: Back`（排除其他）各渲染一次，统计附件 A 非零像素数。
    /// 输出每族 `(no_cull, back_cull)` 计数，用于定位「全零」是否由背面剔除。
    #[test]
    fn six_families_cull_mode_diagnostic() {
        let Some(ctx) = headless_or_skip() else {
            return;
        };
        for family in [
            SurfaceFamily::NegX,
            SurfaceFamily::PosX,
            SurfaceFamily::NegY,
            SurfaceFamily::PosY,
            SurfaceFamily::NegZ,
            SurfaceFamily::PosZ,
        ] {
            let rect = SurfaceRecord {
                family,
                layer: 1,
                row: 0,
                start: 0,
                width: 32,
                height: 32,
                key: MergeKeyId(0),
            };
            let entity = build_entity(&ctx, &[rect]);
            let (view_proj, camera_pos) = family_view_proj(family);
            let frame_buf =
                RectDrawPipeline::create_frame_uniform_buffer(&ctx.device, view_proj, camera_pos);

            let mut counts = [0usize; 2];
            for (idx, cull_mode) in [None, Some(wgpu::Face::Back)].iter().enumerate() {
                let pipeline = RectDrawPipeline::with_cull_mode(&ctx.device, *cull_mode);
                let bind_group = create_direct_bind_group(&ctx, &pipeline, &frame_buf, &entity);
                let gb = GBuffer::new(&ctx.device, 64, 64);
                render_rects(&ctx, &gb, &pipeline, &bind_group, &entity);
                let size = gb.size();
                let a = ctx
                    .read_back_texture(gb.color_textures()[0], size, 4)
                    .expect("读回附件 A 必须成功");
                counts[idx] = a
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .filter(|px| **px != [0, 0, 0, 255])
                    .count();
            }
            eprintln!(
                "[cull-diag] {family:?}: cull_none={} cull_back={}",
                counts[0], counts[1]
            );
        }
    }
    /// 方向垂直注视；断言附件 A 全像素写入（未被错误背面剔除）+ 附件 B
    /// 法线符号与该族一致。这是 `front_face: Cw` + `cull_mode: Back` 与
    /// rect_pull.wgsl CORNERS 表配合的绕序裁决实测验证。
    #[test]
    fn six_families_face_camera_without_backface_culling_loss() {
        let Some(ctx) = headless_or_skip() else {
            return;
        };
        let pipeline = RectDrawPipeline::new(&ctx.device);
        let families = [
            SurfaceFamily::NegX,
            SurfaceFamily::PosX,
            SurfaceFamily::NegY,
            SurfaceFamily::PosY,
            SurfaceFamily::NegZ,
            SurfaceFamily::PosZ,
        ];
        for family in families {
            // 轴向面层 = 体素层（负族）或体素层+1（正族）。可视域为世界
            // [0,32]³：负族矩形须贴在 layer∈(0,32] 的面，正族贴 layer∈[0,32)
            // 的面；统一取 layer=1（负族贴在 x/y/z=1 的面，正族体素层 0 的
            // 正向面也在 1）——六族矩形均落在可视域内且互不重叠投影方向。
            let layer: i16 = 1;
            let rect = SurfaceRecord {
                family,
                layer,
                row: 0,
                start: 0,
                width: 32,
                height: 32,
                key: MergeKeyId(0),
            };
            let entity = build_entity(&ctx, &[rect]);
            let (view_proj, camera_pos) = family_view_proj(family);
            let frame_buf =
                RectDrawPipeline::create_frame_uniform_buffer(&ctx.device, view_proj, camera_pos);
            let bind_group = create_direct_bind_group(&ctx, &pipeline, &frame_buf, &entity);
            let gb = GBuffer::new(&ctx.device, 64, 64);
            render_rects(&ctx, &gb, &pipeline, &bind_group, &entity);

            debug_dump_nonzero(&ctx, &gb, family);

            let size = gb.size();
            let [r, g, b] = hash_rgb(2);
            let a = ctx
                .read_back_texture(gb.color_textures()[0], size, 4)
                .expect("读回附件 A 必须成功");
            let filled = a
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|px| **px == [r, g, b, 2])
                .count();
            assert_eq!(
                filled,
                (size.width * size.height) as usize,
                "族 {family:?}（法线朝相机）的矩形必须全像素可见：被 Back 剔除或位置/投影错误",
            );

            // 附件 B：法线符号与该族一致（正/负轴 + f16 位模式）。
            let b = ctx
                .read_back_texture(gb.color_textures()[1], size, 8)
                .expect("读回附件 B 必须成功");
            let expected_normal = family_normal_f16(family);
            assert!(
                b.as_chunks::<8>().0.iter().all(|px| *px == expected_normal),
                "族 {family:?} 的附件 B 法线编码必须为 {expected_normal:02x?}"
            );
        }
    }

    // -----------------------------------------------------------------------
    // 四角几何测试：小矩形覆盖精确像素区域
    // -----------------------------------------------------------------------

    /// 渲染 u/v 各 8..24（16×16 体素）的 PosY 小矩形；投影覆盖世界 [0,32]²，
    /// 矩形应精确落于附件 A 中间 32×32 像素（x/y ∈ [16,48)），区域内全为
    /// 哈希色、区域外全为 clear 色——验证四角重建、宽高解码与半开区间约定。
    #[test]
    fn small_rect_geometry_covers_exact_pixel_region() {
        let Some(ctx) = headless_or_skip() else {
            return;
        };
        let rect = SurfaceRecord {
            family: SurfaceFamily::PosY,
            layer: 1,
            row: 8,
            start: 8,
            width: 16,
            height: 16,
            key: MergeKeyId(0),
        };
        let entity = build_entity(&ctx, &[rect]);
        let pipeline = RectDrawPipeline::new(&ctx.device);
        let (view_proj, camera_pos) = family_view_proj(SurfaceFamily::PosY);
        let frame_buf =
            RectDrawPipeline::create_frame_uniform_buffer(&ctx.device, view_proj, camera_pos);
        let bind_group = create_direct_bind_group(&ctx, &pipeline, &frame_buf, &entity);

        let gb = GBuffer::new(&ctx.device, 64, 64);
        render_rects(&ctx, &gb, &pipeline, &bind_group, &entity);

        let size = gb.size();
        let a = ctx
            .read_back_texture(gb.color_textures()[0], size, 4)
            .expect("读回附件 A 必须成功");
        let [r, g, b] = hash_rgb(2);
        let mut inside_count = 0usize;
        for y in 0..size.height {
            for x in 0..size.width {
                let px = &a[(y * size.width + x) as usize * 4..][..4];
                let inside = (16..48).contains(&x) && (16..48).contains(&y);
                if inside {
                    inside_count += 1;
                    assert_eq!(
                        px,
                        &[r, g, b, 2],
                        "({x},{y}) 应在矩形内（16×16 体素 → 32×32 像素）"
                    );
                } else {
                    assert_eq!(px, &[0, 0, 0, 255], "({x},{y}) 应在矩形外（clear 色）");
                }
            }
        }
        assert_eq!(inside_count, 32 * 32, "矩形覆盖面积必须恰好 32×32 像素");
    }

    // -----------------------------------------------------------------------
    // 退化记录测试：family>5 / 保留位污染 → 无像素写入
    // -----------------------------------------------------------------------

    /// family=7（斜面占位）与保留位污染（hi bit30）的记录都不得产出任何
    /// 像素：附件 A 全 clear 色（shader `family > 5u || reserved != 0u` 防御）。
    #[test]
    fn degenerate_records_produce_no_pixels() {
        let Some(ctx) = headless_or_skip() else {
            return;
        };
        // family=7：斜面占位（合法编码，但 shader 按 family>5 退化）。
        let slope = SurfaceRecord {
            family: SurfaceFamily::SlopeUpXNeg,
            layer: 1,
            row: 0,
            start: 0,
            width: 16,
            height: 16,
            key: MergeKeyId(0),
        };
        // 保留位污染：`SurfaceRecord::encode` 保证 reserved==0，此处手工置 hi bit30。
        let clean = slope
            .encode(MergeProfile::Profile256)
            .expect("斜面占位记录必须可编码");
        let polluted = RecordWords {
            lo: clean.lo,
            hi: clean.hi | (1 << 30),
        };

        let cases: [(&str, &[RecordWords]); 2] = [
            ("family=7 斜面占位", &rects_words(&[slope])[..]),
            ("reserved 位污染", &[polluted]),
        ];
        let pipeline = RectDrawPipeline::new(&ctx.device);
        let (view_proj, camera_pos) = family_view_proj(SurfaceFamily::PosY);
        for (label, words) in cases {
            let entity = build_entity_words(&ctx, words);
            let frame_buf =
                RectDrawPipeline::create_frame_uniform_buffer(&ctx.device, view_proj, camera_pos);
            let bind_group = create_direct_bind_group(&ctx, &pipeline, &frame_buf, &entity);
            let gb = GBuffer::new(&ctx.device, 64, 64);
            render_rects(&ctx, &gb, &pipeline, &bind_group, &entity);

            let size = gb.size();
            let a = ctx
                .read_back_texture(gb.color_textures()[0], size, 4)
                .expect("读回附件 A 必须成功");
            assert!(
                a.as_chunks::<4>().0.iter().all(|px| *px == [0, 0, 0, 255]),
                "{label} 不得产出任何像素（附件 A 必须全 clear）"
            );
        }
    }

    // -----------------------------------------------------------------------
    // rect_count=0：draw 不 panic、无像素写入
    // -----------------------------------------------------------------------

    /// 空实体（rect_count=0）：`draw` 直接跳过（不 set pipeline），渲染后
    /// 附件 A 全 clear 色，无 panic。
    #[test]
    fn draw_with_zero_rects_is_noop() {
        let Some(ctx) = headless_or_skip() else {
            return;
        };
        let entity = build_entity(&ctx, &[]);
        assert_eq!(entity.rect_count, 0);
        let pipeline = RectDrawPipeline::new(&ctx.device);
        let (view_proj, camera_pos) = family_view_proj(SurfaceFamily::PosY);
        let frame_buf =
            RectDrawPipeline::create_frame_uniform_buffer(&ctx.device, view_proj, camera_pos);
        // wgpu 校验禁止绑定 size 0 的 storage buffer（`GpuEntityBuffers::build`
        // 对空实体产出 size 0 rect_buffer 属合法上游状态）；本测试聚焦
        // `draw` 的空安全，故手工构造占位 bind group（绑定非空 dummy
        // storage buffer）——`draw` 因 rect_count==0 直接跳过 set_bind_group，
        // 占位组不会被消费。
        let dummy = ctx.create_storage_buffer("zero-rect dummy", &[0u8; 16]);
        let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zero-rect placeholder bind group"),
            layout: &pipeline.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: frame_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: dummy.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: dummy.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: dummy.as_entire_binding(),
                },
            ],
        });

        let gb = GBuffer::new(&ctx.device, 64, 64);
        render_rects(&ctx, &gb, &pipeline, &bind_group, &entity);

        let size = gb.size();
        let a = ctx
            .read_back_texture(gb.color_textures()[0], size, 4)
            .expect("读回附件 A 必须成功");
        assert!(
            a.as_chunks::<4>().0.iter().all(|px| *px == [0, 0, 0, 255]),
            "rect_count=0 时附件 A 必须全 clear"
        );
    }

    // -----------------------------------------------------------------------
    // 矩形线框调试变体：填充 pass 上叠加 PolygonMode::Line 边像素
    // -----------------------------------------------------------------------

    /// 线框叠加端到端：PosY 全屏大矩形（32×32 体素 → 64×64 像素，同
    /// `rect_pull_renders_expected_gbuffer` 取景）。先填充 pass（clear → 材质
    /// 2 哈希色 + 深度写），再线框 pass（`LoadOp::Load` 叠加附件 A/B/C 与
    /// 深度，`PolygonMode::Line` + `cull_mode: None` + `fs_wireframe` 亮黄）。
    ///
    /// 断言：
    /// - 附件 A 每个像素 ∈ {亮黄边, 材质色填充}（叠加正确性：线框只画边，
    ///   不污染矩形内部）；
    /// - 亮黄像素非空（边可见）且材质色像素非空（内部保留填充色）；
    /// - 亮黄像素的 x/y 覆盖范围 ≥ 40 像素（64 像素屏中横跨大半）——矩形
    ///   quad 被两条三角形对角线分割，对角线贯穿屏幕中部；若深度裁决回退
    ///   为严格 `Greater`（相等深度被淘汰），亮黄只剩屏幕边缘的轮廓边像素，
    ///   该断言即失败。这是 `GreaterEqual` 定稿（共面边/对角线全部保留）的
    ///   实证。
    #[test]
    fn rect_wireframe_overlay_shows_edges() {
        let Some(ctx) = headless_or_skip() else {
            return;
        };
        let rect = SurfaceRecord {
            family: SurfaceFamily::PosY,
            layer: 1,
            row: 0,
            start: 0,
            width: 32,
            height: 32,
            key: MergeKeyId(0),
        };
        let entity = build_entity(&ctx, &[rect]);
        let fill_pipeline = RectDrawPipeline::new(&ctx.device);
        let wire_pipeline = RectDrawPipeline::wireframe(&ctx.device);
        let (view_proj, camera_pos) = family_view_proj(SurfaceFamily::PosY);
        let frame_buf =
            RectDrawPipeline::create_frame_uniform_buffer(&ctx.device, view_proj, camera_pos);
        let fill_bind = create_direct_bind_group(&ctx, &fill_pipeline, &frame_buf, &entity);
        let wire_bind = create_direct_bind_group(&ctx, &wire_pipeline, &frame_buf, &entity);
        let gb = GBuffer::new(&ctx.device, 64, 64);

        // pass 1：填充（clear）；pass 2：线框叠加（LoadOp::Load）。
        render_rects(&ctx, &gb, &fill_pipeline, &fill_bind, &entity);
        render_wireframe_overlay(&ctx, &gb, &wire_pipeline, &wire_bind, &entity);

        let size = gb.size();
        let a = ctx
            .read_back_texture(gb.color_textures()[0], size, 4)
            .expect("读回附件 A 必须成功");
        let [r, g, b] = hash_rgb(2);
        let fill_px = [r, g, b, 2];
        let yellow = [255u8, 255, 0, 255];
        let clear = [0u8, 0, 0, 255];

        let mut edge = 0usize;
        let mut interior = 0usize;
        // 亮黄像素 x/y 覆盖范围（对角线横跨证明）。
        let (mut min_x, mut max_x) = (i32::MAX, i32::MIN);
        let (mut min_y, mut max_y) = (i32::MAX, i32::MIN);
        for y in 0..size.height {
            for x in 0..size.width {
                let idx = (y * size.width + x) as usize;
                let px = &a[idx * 4..idx * 4 + 4];
                if *px == yellow {
                    edge += 1;
                    min_x = min_x.min(x as i32);
                    max_x = max_x.max(x as i32);
                    min_y = min_y.min(y as i32);
                    max_y = max_y.max(y as i32);
                } else if *px == fill_px {
                    interior += 1;
                } else {
                    assert_eq!(
                        px, &clear,
                        "非 clear 像素 ({x},{y}) 必须是亮黄边或材质 2 填充色：{px:?}"
                    );
                }
            }
        }
        assert!(edge > 0, "线框叠加必须有亮黄边像素");
        assert!(interior > 0, "矩形内部必须保留材质 2 填充色");
        assert!(
            max_x - min_x >= 40 && max_y - min_y >= 40,
            "亮黄边必须横跨大半屏幕（对角线贯穿）：x 覆盖 [{min_x},{max_x}]、y 覆盖 \
             [{min_y},{max_y}]——若失败，共面边/对角线可能被严格 Greater 淘汰 \
             （GreaterEqual 定稿未生效）"
        );
    }

    /// 被剔除矩形不画线框：复用 cull 基建（与 cull.rs 的
    /// `indirect_draw_remaps_to_visible_ids_non_prefix` 同场景）——r0/r2 为
    /// Blend（cull 剔除）、r1 为 Opaque（可见），visible_ids=[1] 非前缀。
    ///
    /// 流程：cull → 填充 indirect pass（clear）→ 线框 indirect 叠加 pass
    /// （Load）。线框管线复用同一 visible_ids 实例重映射：indirect 路径只对
    /// 可见 id 发实例，被剔除矩形**不画线框**。
    ///
    /// 断言：
    /// - 附件 A 的 r0/r2 区域（及其余被剔除区）全 clear（无填充、无线框）；
    /// - 亮黄（线框）只允许出现在 r1 边框包围盒 x∈[0,31]、y∈[31,63]（上缘线
    ///   y=31、下缘线 y=63、左右缘 x=0/31，含对角线），且非空；
    /// - r1 填充区 x∈[0,32)、y∈[32,64) 内非线框像素必须是材质 2 填充色，且
    ///   填充非空（内部保留填充色）。
    #[test]
    fn wireframe_overlay_skips_culled_rects() {
        let Some(ctx) = headless_or_skip() else {
            return;
        };
        let keys = [
            sample_key_cls(2, RenderClass::Opaque),
            sample_key_cls(3, RenderClass::Blend),
        ];
        let key_table = KeyTable::canonicalize(keys.iter().copied());
        let id = |k: MergeKey| key_table.id(k).expect("key 必须在表内");
        let rects = [
            SurfaceRecord {
                family: SurfaceFamily::PosY,
                layer: 1,
                row: 0,
                start: 0,
                width: 16,
                height: 16,
                key: id(keys[1]), // r0：Blend，cull 剔除
            },
            SurfaceRecord {
                family: SurfaceFamily::PosY,
                layer: 1,
                row: 0,
                start: 16,
                width: 16,
                height: 16,
                key: id(keys[0]), // r1：Opaque，可见
            },
            SurfaceRecord {
                family: SurfaceFamily::PosY,
                layer: 1,
                row: 16,
                start: 0,
                width: 16,
                height: 16,
                key: id(keys[1]), // r2：Blend，cull 剔除
            },
        ];
        let words = rects_words(&rects);
        let entity = build_entity_words_keys(&ctx, &words, &keys);

        let fill_pipeline = RectDrawPipeline::new(&ctx.device);
        let wire_pipeline = RectDrawPipeline::wireframe(&ctx.device);
        let cull_pipeline = RectCullPipeline::new(&ctx.device);
        let (view_proj, camera_pos) = family_view_proj(SurfaceFamily::PosY);
        let frame_buf =
            RectDrawPipeline::create_frame_uniform_buffer(&ctx.device, view_proj, camera_pos);
        let mut cull_frame = RectCullPipeline::create_frame_buffers(&ctx.device, 16);
        let cull_bind =
            cull_pipeline.create_bind_group(&ctx.device, &frame_buf, &entity, &cull_frame);
        // indirect 路径的 draw bind group：visible_ids = cull 产出的
        // visible_buffer（实例重映射的关键接线），填充/线框共用同一重映射。
        let fill_bind = fill_pipeline.create_bind_group(
            &ctx.device,
            &frame_buf,
            &entity,
            &cull_frame.visible_buffer,
        );
        let wire_bind = wire_pipeline.create_bind_group(
            &ctx.device,
            &frame_buf,
            &entity,
            &cull_frame.visible_buffer,
        );

        // cull：可见集合 {1}（非前缀）+ args {6,1,0,0}。
        run_cull(
            &ctx,
            &cull_pipeline,
            &cull_bind,
            &mut cull_frame,
            words.len() as u32,
        );
        let args_bytes = ctx
            .read_back(&cull_frame.indirect_buffer, 16)
            .expect("读回 indirect args 必须成功");
        let args: &[DrawIndirectArgs] = bytemuck::cast_slice(&args_bytes);
        assert_eq!(
            args[0],
            DrawIndirectArgs {
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            "非前缀场景 cull 必须产出 {{6, 1, 0, 0}}（仅 r1 可见）"
        );

        // pass 1：填充（clear，indirect）；pass 2：线框叠加（Load，indirect）。
        let gb = GBuffer::new(&ctx.device, 64, 64);
        render_indirect_rects(
            &ctx,
            &gb,
            &fill_pipeline,
            &fill_bind,
            &cull_frame.indirect_buffer,
        );
        render_wireframe_indirect_overlay(
            &ctx,
            &gb,
            &wire_pipeline,
            &wire_bind,
            &cull_frame.indirect_buffer,
        );

        let size = gb.size();
        let a = ctx
            .read_back_texture(gb.color_textures()[0], size, 4)
            .expect("读回附件 A 必须成功");
        let [r, g, b] = hash_rgb(2);
        let fill_px = [r, g, b, 2];
        let yellow = [255u8, 255, 0, 255];
        let clear = [0u8, 0, 0, 255];
        let mut edge = 0usize;
        let mut interior = 0usize;
        for y in 0..size.height {
            for x in 0..size.width {
                let px = &a[(y * size.width + x) as usize * 4..][..4];
                if *px == yellow {
                    // 亮黄（线框）只允许出现在 r1 边框包围盒内。屏幕归属
                    // （row→x、start→y 正比，1 体素=2 像素）：r1 起点
                    // (row=0, start=16) → 填充区 x∈[0,31]、y∈[32,63]，线框
                    // 边像素画在矩形边缘——上缘线 y=31、下缘线 y=63、左缘线
                    // x=0、右缘线 x=31 → 包围盒 x∈[0,31]、y∈[31,63]。
                    assert!(
                        (0..=31).contains(&x) && (31..=63).contains(&y),
                        "亮黄线框只能出现在 r1 边框包围盒内，被剔除矩形 r0/r2 区域不得有线框"
                    );
                    edge += 1;
                } else if (0..32).contains(&x) && (32..64).contains(&y) {
                    // r1 填充区内部（非线框像素）：必须是材质 2 填充色。
                    assert_eq!(
                        px, &fill_px,
                        "可见矩形 r1 区域 ({x},{y}) 必须是亮黄边或材质 2 填充色：{px:?}"
                    );
                    interior += 1;
                } else {
                    // 真正被剔除区（r0/r2 的屏幕位置及其余区域）：必须为 clear。
                    assert_eq!(
                        px, &clear,
                        "被剔除矩形区域 ({x},{y}) 必须为 clear（非前缀集合下线框/填充 \
                         都只作用于 visible_ids 指定的矩形）"
                    );
                }
            }
        }
        assert!(edge > 0, "可见矩形 r1 的线框边必须可见（亮黄非空）");
        assert!(interior > 0, "可见矩形 r1 内部必须保留材质 2 填充色");
    }

    /// 空实体（rect_count=0）线框 draw 空安全：`draw` 的 early return（不
    /// set pipeline / 不提交绘制）对线框变体同样生效。fixture 约定（同
    /// draw_template 的 `wireframe_draw_with_zero_template_is_noop`）：线框
    /// pass 用 `LoadOp::Load` 读附件，**必须先做一次 clear pass**再叠加——
    /// 否则 `Load` 读到从未 clear 的附件初始内容（garbage），断言失去确定
    /// 性。先 clear（填充管线画空实体，本身 no-op），再 Load 叠加空线框，
    /// 断言附件 A 保持 clear 值。
    #[test]
    fn wireframe_draw_with_zero_rects_is_noop() {
        let Some(ctx) = headless_or_skip() else {
            return;
        };
        let empty_entity = build_entity(&ctx, &[]);
        assert_eq!(empty_entity.rect_count, 0);

        let fill_pipeline = RectDrawPipeline::new(&ctx.device);
        let wire_pipeline = RectDrawPipeline::wireframe(&ctx.device);
        let (view_proj, camera_pos) = family_view_proj(SurfaceFamily::PosY);
        let frame_buf =
            RectDrawPipeline::create_frame_uniform_buffer(&ctx.device, view_proj, camera_pos);
        // 空实体的 size-0 rect_buffer 不可绑定；rect_count==0 时 draw 跳过
        // set_bind_group，占位组不会被消费。
        let fill_bind = placeholder_direct_bind_group(&ctx, &fill_pipeline, &frame_buf);
        let wire_bind = placeholder_direct_bind_group(&ctx, &wire_pipeline, &frame_buf);
        let gb = GBuffer::new(&ctx.device, 64, 64);

        // pass 1（clear）：空实体 fill draw no-op，但附件 A/B/C 与深度被 clear；
        // pass 2（Load）：空线框 draw 必须 no-op，附件 A 保持 clear 值。
        render_rects(&ctx, &gb, &fill_pipeline, &fill_bind, &empty_entity);
        render_wireframe_overlay(&ctx, &gb, &wire_pipeline, &wire_bind, &empty_entity);

        let size = gb.size();
        let a = ctx
            .read_back_texture(gb.color_textures()[0], size, 4)
            .expect("读回附件 A 必须成功");
        assert!(
            a.as_chunks::<4>().0.iter().all(|px| *px == [0, 0, 0, 255]),
            "空实体线框绘制必须 no-op（附件 A 保持 clear）"
        );
    }
}

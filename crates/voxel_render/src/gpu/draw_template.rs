//! 模板三角形渲染管线（Phase E，与 Phase D 的 [`crate::gpu::draw_rect`] 同构）。
//!
//! 消费 Phase C 的 [`GpuEntityBuffers`]（`template_vbo`/`template_ibo`/
//! `key_table_buffer`）与 Phase D 的 [`GBuffer`]（`crate::gpu::gbuffer`），
//! 以 `template_mesh.wgsl` 做**顶点缓冲 + 索引缓冲**绘制：CPU 预展开的模板
//! 网格（[`GpuTemplateVertex`] 36B/顶点 + u32 索引）直接经固定管线装配，
//! 片元输出 GBuffer 三附件（albedo/世界法线/切向投影 UV），与 rect 路径
//! 同一份 GBuffer、同一着色语义。
//!
//! 绑定布局（group 0，与 template_mesh.wgsl 一致）：
//!   binding 0 = DrawUniform（144B，列主序视图投影与实例矩阵，VS+FS）
//!   binding 1 = key_table storage（read-only，VERTEX 阶段）
//!
//! 深度约定沿用 GBuffer：反向深度（`CompareFunction::Greater` + clear 0.0）。
//!
//! 绕序裁决：`front_face: FrontFace::Ccw` + `cull_mode: Some(Face::Back)`。
//! 模板三角形顶点序由 `voxel::shape::SHAPE_TEMPLATES` 锁定（右手定则、外向
//! 法线、闭流形），经逐方向/全 shape NDC 推导裁决：外向法线在「法线侧取
//! 景 + 反向深度正交」下 NDC 2D 叉积恒 > 0（CCW 正面）。
//!
//! 这与 rect 路径的 `Cw` 不矛盾：两条是独立 RenderPipeline，rect 顶点序为
//! 匹配 Cw 而手工设计（FAMILY_PARAMS flip 表），模板顶点序是右手定则外向
//! 几何不变量（Ccw 即承认该纪律）。**不得**在渲染侧翻转顶点序适配剔除——
//! 若某 shape 在 Back 下正面被误剔除，由
//! [`six_template_shapes_cull_diagnostic`] 实测定位并停下报告。
//!
//! 线框调试变体（[`TemplateDrawPipeline::wireframe`]）：同一 shader module /
//! bind group layout / 顶点布局，`PolygonMode::Line` + `cull_mode: None` +
//! `fs_wireframe` 入口（附件 A = 亮品红、B/C = 零），`depth_write_enabled:
//! false` + `depth_compare: GreaterEqual`（无 bias，深度裁决定稿与矩形线框
//! 统一，见 [`TemplateDrawPipeline::create_pipeline`]）叠加在填充 pass 之上
//! （`LoadOp::Load`）：线框与填充共面（同深度），`GreaterEqual` 使相等深度
//! 通过——三角形对角线（真实几何边）在叠加视图里全部保留。

use crate::gpu::entity_buffers::GpuEntityBuffers;
use crate::gpu::gbuffer::{
    GBUFFER_FORMAT_A, GBUFFER_FORMAT_B, GBUFFER_FORMAT_C, GBUFFER_FORMAT_DEPTH,
};
use crate::shader::TEMPLATE_MESH_WGSL_SRC;

/// 模板三角形渲染管线：`GpuEntityBuffers`（模板 VBO/IBO + key 表）→ GBuffer。
///
/// 每实体持有一个本管线（管线/布局/着色器是设备级资源，可跨实体共享）；
/// 每帧用 [`TemplateDrawPipeline::create_frame_uniform_buffer`] +
/// [`TemplateDrawPipeline::create_bind_group`] 组装绑定，再在 GBuffer pass
/// 中 [`TemplateDrawPipeline::draw`] 提交。
///
/// 两个变体共享同一 shader module / bind group layout / 顶点布局 / draw
/// 路径：
/// - 填充（[`TemplateDrawPipeline::new`]）：`vs_main`/`fs_main`，TriangleList，
///   CCW 正面 + Back 剔除，深度写开启；
/// - 线框（[`TemplateDrawPipeline::wireframe`]）：`PolygonMode::Line` +
///   `cull_mode: None` + `fs_wireframe`（附件 A 亮品红），深度只读（写关闭）
///   + 无 bias（`GreaterEqual` 定稿），叠加在填充 pass 之上供调试观察
///     三角形网格。
pub struct TemplateDrawPipeline {
    /// 渲染管线（`vs_main`/`fs_main`，TriangleList，CW 正面 + Back 剔除）。
    pipeline: wgpu::RenderPipeline,
    /// group0 显式布局（供 bind group 复用；与 template_mesh.wgsl 绑定槽位一致）。
    bind_group_layout: wgpu::BindGroupLayout,
}

impl TemplateDrawPipeline {
    /// 创建模板三角形管线（着色器/布局/管线一次成型，可跨实体复用）。
    ///
    /// 管线状态：1 个顶点缓冲（[`GpuTemplateVertex`] 布局，stride 36）+ 1 个
    /// 索引缓冲（u32）、单采样（无 MSAA）、`front_face: Ccw` +
    /// `cull_mode: Some(Back)`、深度反向（`GBUFFER_FORMAT_DEPTH` + `Greater` +
    /// write 开启）、三 color target（`GBUFFER_FORMAT_A/B/C`）、填充光栅化
    /// （`PolygonMode::Fill` + `fs_main`）。线框调试用
    /// [`TemplateDrawPipeline::wireframe`]。
    pub fn new(device: &wgpu::Device) -> Self {
        Self::with_cull_mode(device, Some(wgpu::Face::Back))
    }

    /// 以指定 `cull_mode` 创建**填充**管线（生产路径固定 `Some(Back)`，仅测试
    /// 诊断用 `None` 对比）。其余管线状态与 [`TemplateDrawPipeline::new`] 一致
    /// （`PolygonMode::Fill` + 深度写开启 + `fs_main`）。
    pub fn with_cull_mode(device: &wgpu::Device, cull_mode: Option<wgpu::Face>) -> Self {
        Self::create_pipeline(
            device,
            cull_mode,
            wgpu::FrontFace::Ccw,
            wgpu::PolygonMode::Fill,
            true,
            "fs_main",
            wgpu::DepthBiasState::default(),
        )
    }

    /// 创建**线框调试**变体：同一 shader module / bind group layout / 顶点
    /// 布局 / draw 路径，差异仅在管线状态：
    /// - `polygon_mode: Line` + `cull_mode: None`（线框不看正背面；front_face
    ///   在 `cull_mode: None` 下不影响光栅化结果，保留 `Ccw` 几何不变量）；
    /// - fragment 入口 `fs_wireframe`（附件 A = 亮品红、B/C = 零）；
    /// - `depth_write_enabled: false` + `depth_compare: GreaterEqual`（无
    ///   bias，`DepthBiasState::default()`）：叠加 pass（`LoadOp::Load`）只读
    ///   填充 pass 已写入的实体深度；线框与填充共面（同深度），`GreaterEqual`
    ///   使相等深度通过——三角形对角线（真实几何边）在叠加视图里全部保留
    ///   （深度裁决定稿，与矩形线框统一，见 `create_pipeline` 的 line 分支）。
    pub fn wireframe(device: &wgpu::Device) -> Self {
        // 深度裁决（定稿）：无 bias + `depth_compare: GreaterEqual`（与矩形
        // 线框统一）。线框叠加 pass 与填充 pass 共面（同深度），无 bias 下
        // `GreaterEqual` 使相等深度通过——边/对角线全部保留，depth bias
        // 不再需要。
        Self::create_pipeline(
            device,
            None,
            wgpu::FrontFace::Ccw,
            wgpu::PolygonMode::Line,
            false,
            "fs_wireframe",
            wgpu::DepthBiasState::default(),
        )
    }

    /// 管线创建（`front_face`/`polygon_mode`/`depth_write_enabled`/fragment
    /// 入口/`depth_bias` 参数化）。生产入口 [`TemplateDrawPipeline::new`] /
    /// [`TemplateDrawPipeline::with_cull_mode`] 固定填充态（`Ccw` + `Fill` +
    /// 深度写开启 + `fs_main`）；[`TemplateDrawPipeline::wireframe`] 传线框态
    /// （`Ccw` + `Line` + 深度写关闭 + `fs_wireframe` + 无 bias，`GreaterEqual`
    /// 定稿）。
    ///
    /// `front_face`：模板右手定则外向在 NDC 恒为 CCW，见模块头绕序裁决；
    /// 诊断测试可传 `Cw` 对比。
    #[allow(clippy::too_many_arguments)]
    fn create_pipeline(
        device: &wgpu::Device,
        cull_mode: Option<wgpu::Face>,
        front_face: wgpu::FrontFace,
        polygon_mode: wgpu::PolygonMode,
        depth_write_enabled: bool,
        fragment_entry: &'static str,
        depth_bias: wgpu::DepthBiasState,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("template_mesh shader"),
            source: wgpu::ShaderSource::Wgsl(TEMPLATE_MESH_WGSL_SRC.into()),
        });

        // group0 固定布局：binding0 = frame uniform（VS+FS）、binding1 =
        // key_table storage（read-only，VERTEX 阶段）。显式声明（而非
        // `pipeline.get_bind_group_layout(0)`）以便帧级 bind group 复用同一
        // 布局对象（同 draw_rect）。
        let bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("template_mesh group0"),
                entries: &[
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
                ],
            });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("template_mesh layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("template_mesh pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                // 顶点布局 = GpuTemplateVertex（36B：position[3]f32@0 /
                // normal[3]f32@12 / uv[2]f32@24 / material u32@32），与
                // gpu/abi.rs 的编译期布局断言一一对应。
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: 36,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x3,
                            offset: 0,
                            shader_location: 0,
                        },
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x3,
                            offset: 12,
                            shader_location: 1,
                        },
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x2,
                            offset: 24,
                            shader_location: 2,
                        },
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Uint32,
                            offset: 32,
                            shader_location: 3,
                        },
                    ],
                })],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face,
                cull_mode,
                unclipped_depth: false,
                polygon_mode,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: GBUFFER_FORMAT_DEPTH,
                depth_write_enabled: Some(depth_write_enabled),
                // 深度裁决（定稿，与矩形线框统一）：line 模式叠加 pass 与
                // 填充 pass 共面（同深度），用 `GreaterEqual` 使相等深度通过
                // （边/对角线全部保留）；填充 pass 保持严格 `Greater`（反向
                // 深度叠层语义）。无 bias。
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
    /// 与 [`crate::gpu::draw_rect::RectDrawPipeline::create_frame_uniform_buffer`]
    /// 同实现：`view_proj` 为**列主序** `[[f32; 4]; 4]`（glam 的
    /// `to_cols_array_2d()` 直接可用），与 template_mesh.wgsl 的 `mat4x4f`
    /// uniform 布局一致；`camera_pos` 为 `[f32; 4]`（`.w` 保留，shader 未消费）。
    ///
    /// 返回已填充的 buffer（`mapped_at_creation` 写入后 unmap），可直接绑定。
    pub fn create_frame_uniform_buffer(
        device: &wgpu::Device,
        view_proj: [[f32; 4]; 4],
        camera_pos: [f32; 4],
    ) -> wgpu::Buffer {
        crate::gpu::RectDrawPipeline::create_frame_uniform_buffer(device, view_proj, camera_pos)
    }

    /// 创建帧级 bind group：binding0 = frame uniform、binding1 = key_table
    /// （后者来自 [`GpuEntityBuffers`]）。
    pub fn create_bind_group(
        &self,
        device: &wgpu::Device,
        frame_buf: &wgpu::Buffer,
        entity: &GpuEntityBuffers,
    ) -> wgpu::BindGroup {
        self.create_range_bind_group(
            device,
            frame_buf.as_entire_buffer_binding(),
            entity.key_table_buffer.as_entire_buffer_binding(),
        )
    }

    pub(crate) fn create_range_bind_group(
        &self,
        device: &wgpu::Device,
        uniform: wgpu::BufferBinding<'_>,
        keys: wgpu::BufferBinding<'_>,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("template_mesh frame bind group"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(uniform),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(keys),
                },
            ],
        })
    }

    /// 提交模板绘制：索引绘制 `0..template_index_count`，单实例。
    ///
    /// `template_index_count == 0`（空模板）时直接返回（不 set pipeline /
    /// 不 set 缓冲）——规避 size-0 VBO/IBO 的 wgpu 校验 panic，同时与
    /// draw_rect 的空实体跳过语义一致。调用方须已在 `pass` 上设置 GBuffer
    /// color/depth 附件（本方法不接收 GBuffer）。
    pub fn draw<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        bind_group: &'a wgpu::BindGroup,
        entity: &'a GpuEntityBuffers,
    ) {
        if entity.template_index_count == 0 {
            return;
        }
        self.draw_ranges(
            pass,
            bind_group,
            entity.template_vbo.slice(..),
            entity.template_ibo.slice(..),
            entity.template_index_count,
        );
    }

    pub(crate) fn draw_ranges<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        bind_group: &'a wgpu::BindGroup,
        vbo: wgpu::BufferSlice<'a>,
        ibo: wgpu::BufferSlice<'a>,
        index_count: u32,
    ) {
        if index_count == 0 {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        // Slices start at the Cell's own vertex/index zero; its indices need no rebasing.
        pass.set_vertex_buffer(0, vbo);
        pass.set_index_buffer(ibo, wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..index_count, 0, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::template_mesh::build_template_mesh;
    use crate::cpu::BuildToken;
    use crate::gpu::gbuffer::GBuffer;
    use crate::gpu::test_support::headless::HeadlessContext;
    use voxel::shape::{Shape, SHAPE_FACES};
    use voxel::surface_ir::codec::{KeyTable, MergeKey, MergeKeyId, RenderClass};
    use voxel::surface_ir::{SurfaceFamily, TemplateInstance};

    /// 无 GPU 环境跳过并打印原因（headless 基建的降级约定，同 draw_rect）。
    fn headless_or_skip() -> Option<HeadlessContext> {
        match HeadlessContext::create() {
            Ok(ctx) => Some(ctx),
            Err(e) => {
                eprintln!(
                    "[draw_template] 跳过测试：headless 设备不可用（{e:?}）——环境无物理 GPU，测试视为受限跳过"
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

    /// 材质哈希色（template_mesh.wgsl `hash_color` 的 Rust 同式复算，8bit 量化）。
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
    /// 与 draw_rect 的 `reverse_z_ortho` 同实现：wgpu 30 的 clip 深度域为
    /// [0,1]，本函数直接产出反向深度域（近面 z_view=-near → 1、远面 → 0），
    /// `Greater` 下只有最远（clear 0.0）不通过。
    fn reverse_z_ortho(
        left: f32,
        right: f32,
        bottom: f32,
        top: f32,
        near: f32,
        far: f32,
    ) -> glam::Mat4 {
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
    ///
    /// 与 draw_rect 的 `family_view_proj` 同实现（模板与 rect 共享同一
    /// 观察约定，测试可比对）。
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
        let view =
            glam::camera::rh::view::look_at_mat4(eye, glam::Vec3::new(16.0, 16.0, 16.0), up);
        let proj = reverse_z_ortho(-16.0, 16.0, -16.0, 16.0, 0.1, 100.0);
        let view_proj = proj * view;
        (view_proj.to_cols_array_2d(), [16.0, 16.0, 16.0, 1.0])
    }

    /// f32 → IEEE 754 半精度位模式（round-to-nearest-even；斜坡法线的
    /// Rgba16Float 附件位模式断言用，避免硬编码 1/√2 的 f16 编码）。
    fn f32_to_f16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let mant = bits & 0x7F_FFFF;
        // NaN/inf：指数全 1 + 尾数高位（sign 保留）。
        if exp == 0xFF {
            return sign | 0x7C00 | ((mant >> 13) as u16);
        }
        // f32 零与次正规（|v| < 2^-126）在 f16 中必为零。
        if exp == 0 {
            return sign;
        }
        let new_exp = exp - 127 + 15;
        if new_exp >= 31 {
            return sign | 0x7C00; // 上溢 → inf
        }
        if new_exp <= 0 {
            // f16 次正规：尾数右移并四舍五入（halfway 向上取偶）。
            if new_exp < -10 {
                return sign; // 下溢 → 零
            }
            let mant = mant | 0x80_0000;
            let shift = 14 - new_exp;
            let half = mant >> shift;
            let rem = mant & ((1 << shift) - 1);
            let halfway = 1 << (shift - 1);
            let rounded = if rem > halfway || (rem == halfway && (half & 1) == 1) {
                half + 1
            } else {
                half
            };
            return sign | rounded as u16;
        }
        // 正规 f16：尾数截 13 位 + 余数四舍五入（halfway 向上取偶）。
        let half = (mant >> 13) as u16;
        let rem = mant & 0x1FFF;
        let mut out = sign | ((new_exp as u16) << 10) | half;
        if rem > 0x1000 || (rem == 0x1000 && (half & 1) == 1) {
            out = out.wrapping_add(1);
        }
        out
    }

    /// 法线 `[x, y, z]` 在 Rgba16Float 附件中的 8 字节 LE 位模式（alpha=0.0）。
    fn normal_f16_bytes(normal: [f32; 3]) -> [u8; 8] {
        let mut out = [0u8; 8];
        for (i, c) in normal.iter().enumerate() {
            out[i * 2..i * 2 + 2].copy_from_slice(&f32_to_f16_bits(*c).to_le_bytes());
        }
        out // alpha 通道保持 0x0000（0.0）
    }

    /// 模板实例（测试构造：shape/mask/position/key，flags 取 0）。
    fn template_instance(shape: u8, mask: u16, position: [u16; 3], key: u16) -> TemplateInstance {
        TemplateInstance {
            template_id: shape as u16,
            shape,
            visible_face_mask: mask,
            position,
            key: MergeKeyId(key),
            flags: 0,
        }
    }

    /// 构建模板实体：`build_template_mesh` 展开 + `KeyTable::canonicalize`
    /// （material=key_material，id=0）+ `GpuEntityBuffers::build`（rects 空）。
    ///
    /// 顶点 material = 完整实例 key（此处恒为 0）→ shader 经 key_table[0]
    /// 查回真实材质号 `key_material`（Phase B 固定键空间契约）。
    fn build_template_entity(
        ctx: &HeadlessContext,
        instances: &[TemplateInstance],
        key_material: u8,
    ) -> GpuEntityBuffers {
        let mesh = build_template_mesh(instances);
        let key_table = KeyTable::canonicalize([sample_key(key_material)]);
        let token = BuildToken {
            source_id: 1,
            target_revision: 1,
            dependency_revision: 0,
            build_epoch: 0,
        };
        GpuEntityBuffers::build(&ctx.device, &ctx.queue, &[], &mesh, &key_table, token)
    }

    /// 渲染一帧：clear → `pipeline.draw` → submit（读回断言前调用，同
    /// draw_rect 的 render_rects 模式，RAII pass 块）。
    fn render_templates(
        ctx: &HeadlessContext,
        gb: &GBuffer,
        pipeline: &TemplateDrawPipeline,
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
                label: Some("template_mesh test pass"),
                color_attachments: &color_attachments,
                depth_stencil_attachment: Some(depth_attachment),
                occlusion_query_set: None,
                timestamp_writes: None,
                multiview_mask: None,
            });
            pipeline.draw(&mut pass, bind_group, entity);
        }
        ctx.queue.submit([encoder.finish()]);
    }

    /// 线框叠加 pass：附件 A/B/C 与深度全部 `LoadOp::Load`（保留填充 pass
    /// 结果与深度），线框管线（深度只读 + 无 bias，`GreaterEqual`）叠加绘制
    /// 边像素。
    ///
    /// 与 [`render_templates`] 的 clear 语义互补：本辅助不得 clear，否则填充
    /// 结果被抹掉；深度也必须 Load——线框 `depth_compare: GreaterEqual` 读
    /// 实体深度做遮挡。
    fn render_wireframe_overlay(
        ctx: &HeadlessContext,
        gb: &GBuffer,
        pipeline: &TemplateDrawPipeline,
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
                label: Some("template_mesh wireframe overlay pass"),
                color_attachments: &color_attachments,
                depth_stencil_attachment: Some(depth_attachment),
                occlusion_query_set: None,
                timestamp_writes: None,
                multiview_mask: None,
            });
            pipeline.draw(&mut pass, bind_group, entity);
        }
        ctx.queue.submit([encoder.finish()]);
    }

    /// 读回附件 A，返回非 clear 像素的 `(x, y)` 坐标列表（clear 值 =
    /// `wgpu::Color::BLACK` → Rgba8Unorm `[0,0,0,255]`，与 draw_rect 判定一致）。
    fn nonzero_pixels(
        ctx: &HeadlessContext,
        gb: &GBuffer,
    ) -> (Vec<(u32, u32)>, Vec<u8>) {
        let size = gb.size();
        let a = ctx
            .read_back_texture(gb.color_textures()[0], size, 4)
            .expect("读回附件 A 必须成功");
        let px: Vec<(u32, u32)> = a
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
            .filter(|(_, p)| **p != [0, 0, 0, 255])
            .map(|(i, _)| (i as u32 % size.width, i as u32 / size.width))
            .collect();
        (px, a)
    }

    /// f16 转换自检：参考值位模式（±1/0.5/零精确、1/√2 为 0x39A8、f16 上溢
    /// → inf、负零符号保留）。转换函数是附件 B 逐像素断言的前置依赖，先锁
    /// 死其正确性，避免把转换 bug 误报成法线渲染 bug。
    #[test]
    fn f32_to_f16_bits_matches_reference_values() {
        let cases: [(f32, u16); 9] = [
            (0.0, 0x0000),
            (-0.0, 0x8000),
            (1.0, 0x3C00),
            (-1.0, 0xBC00),
            (0.5, 0x3800),
            (std::f32::consts::FRAC_1_SQRT_2, 0x39A8), // 1/√2 最近偶舍入
            (65504.0, 0x7BFF),                        // f16 最大正规数
            (1e10, 0x7C00),                           // 上溢 → +inf
            (1e-10, 0x0000),                          // 下溢 → 零
        ];
        for (v, want) in cases {
            assert_eq!(f32_to_f16_bits(v), want, "f32 {v} 的 f16 位模式");
        }
    }

    // -----------------------------------------------------------------------
    // 核心端到端：RampUpYPos 斜坡 → GBuffer 三附件逐像素断言
    // -----------------------------------------------------------------------

    /// 端到端：headless 渲染一个 RampUpYPos（shape=4）单实例（position=[8,8,8]、
    /// 全发射掩码 0xFFFF），相机从 +Y 上方俯视（family_view_proj(PosY)），
    /// 读回 GBuffer 三附件在**非 clear 像素**处断言：
    /// - A：== material=2 哈希色 8bit 量化 + alpha==2（顶点 material=0 →
    ///   key_table[0] 查回材质 2）；
    /// - B：== RampUpYPos 斜面单位法线 (0,1,1)/√2 的 f16 位模式（非轴法线，
    ///   权威值取 SHAPE_TEMPLATES 三角形 `normal()`——测试先证明它是斜法线
    ///   而非轴法线，再逐像素比对）；
    /// - C：alpha==255（aux 写入标记）。
    ///
    /// 从 +Y 俯视，RampUpYPos 可见面 = 斜坡顶面（2 三角形，同法线）；底面
    /// 投影成线（零面积）、侧壁投影成线、y=0 面被 Back 剔除——全部非 clear
    /// 像素必然属于斜坡，法线为常数插值（三顶点同法线）。
    #[test]
    fn template_ramp_renders_expected_gbuffer() {
        let Some(ctx) = headless_or_skip() else {
            return;
        };
        let instances = [template_instance(Shape::RampUpYPos as u8, u16::MAX, [8, 8, 8], 0)];
        let entity = build_template_entity(&ctx, &instances, 2);
        assert!(entity.template_index_count > 0, "RampUpYPos 全掩码必须发射三角形");

        // 权威法线：RampUpYPos 的斜坡簇（SHAPE_FACES 的非轴面簇）。单簇假设
        // 先验断言（与 RampUpXPos 的 `ramp_up_x_pos_has_half_side_walls` 同
        // 构）；多簇时本测试取景需重裁，禁止盲取 [0] 掩盖簇序漂移。
        let ramp_faces = &SHAPE_FACES[Shape::RampUpYPos as usize];
        assert_eq!(ramp_faces.non_axis.len(), 1, "RampUpYPos 必须为单斜面簇");
        let n = ramp_faces.non_axis[0].normal;
        // 斜法线特征：x 分量 ≈ 0，y/z 分量 ≈ ±1/√2（非 ±1 轴法线），且
        // y 分量朝上（+Y 俯视可见的是法线 y>0 的斜坡面；y<0 的簇是底面/背
        // 面，不得误取）。
        assert!(
            n.x.abs() < 1e-6 && n.y > 0.6 && n.z.abs() > 0.6,
            "RampUpYPos 斜坡法线应为朝上的斜法线 (0,±,±)/√2：{n:?}"
        );
        let expected_normal = normal_f16_bytes([n.x, n.y, n.z]);

        let pipeline = TemplateDrawPipeline::new(&ctx.device);
        let (view_proj, camera_pos) = family_view_proj(SurfaceFamily::PosY);
        let frame_buf =
            TemplateDrawPipeline::create_frame_uniform_buffer(&ctx.device, view_proj, camera_pos);
        let bind_group = pipeline.create_bind_group(&ctx.device, &frame_buf, &entity);
        let gb = GBuffer::new(&ctx.device, 64, 64);
        render_templates(&ctx, &gb, &pipeline, &bind_group, &entity);

        let (nonzero, a) = nonzero_pixels(&ctx, &gb);
        assert!(
            !nonzero.is_empty(),
            "附件 A 必须有非 clear 像素（RampUpYPos 顶面应可见）"
        );
        eprintln!(
            "[template-ramp] 非零像素 {} 个（总 {}）",
            nonzero.len(),
            gb.size().width * gb.size().height
        );

        let size = gb.size();
        let [r, g, b] = hash_rgb(2);
        let b_tex = ctx
            .read_back_texture(gb.color_textures()[1], size, 8)
            .expect("读回附件 B 必须成功");
        let c_tex = ctx
            .read_back_texture(gb.color_textures()[2], size, 4)
            .expect("读回附件 C 必须成功");
        for &(x, y) in &nonzero {
            let idx = (y * size.width + x) as usize;
            assert_eq!(
                &a[idx * 4..idx * 4 + 4],
                &[r, g, b, 2],
                "附件 A 像素 ({x},{y}) 必须是材质 2 哈希色 + alpha 2"
            );
            assert_eq!(
                &b_tex[idx * 8..idx * 8 + 8],
                &expected_normal,
                "附件 B 像素 ({x},{y}) 必须是斜坡单位法线 f16"
            );
            assert_eq!(
                c_tex[idx * 4 + 3], 255,
                "附件 C 像素 ({x},{y}) alpha 必须为 255（aux 写入标记）"
            );
        }
    }

    // -----------------------------------------------------------------------
    // 绕序 + mask 过滤：Full 顶面全屏覆盖 / 零掩码空实体
    // -----------------------------------------------------------------------

    /// 绕序 + mask 过滤锁定：`Shape::Full`（shape=1）`visible_face_mask` 只开
    /// PosY 轴位（bit3 = 1<<3）→ 仅发射 y=1 面 2 个三角形（6 索引）；相机在
    /// 顶面正上方近距俯视（正交投影覆盖 1×1，顶面恰好全屏 64×64）。
    ///
    /// 断言一：Back 剔除下附件 A 全屏 == 材质 2 哈希色 + alpha 2（外向法线
    /// +Y 面朝相机，绕序不得被 `FrontFace::Ccw` 误杀）。
    /// 断言二：`visible_face_mask=0` 的实体（不发射任何三角形，
    /// index_count==0）渲染后附件 A 全 clear——锁定 mask 过滤语义
    /// （`build_template_mesh` 逐三角形过滤）+ draw 空安全。
    #[test]
    fn template_full_block_face_mask_filters_triangles() {
        let Some(ctx) = headless_or_skip() else {
            return;
        };
        // 近距相机：eye 在顶面（y=9）正上方 31 体素，视线垂直向下，ortho
        // 覆盖视图空间 [-0.5, 0.5]²（顶面 1×1 → 全屏）。
        let eye = glam::Vec3::new(8.5, 40.0, 8.5);
        let view = glam::camera::rh::view::look_at_mat4(
            eye,
            glam::Vec3::new(8.5, 9.0, 8.5),
            glam::Vec3::Z,
        );
        let proj = reverse_z_ortho(-0.5, 0.5, -0.5, 0.5, 0.1, 100.0);
        let view_proj = (proj * view).to_cols_array_2d();
        let camera_pos = [8.5, 9.0, 8.5, 1.0];

        // mask 只开 PosY 位：Full 的 y=1 面恰好 2 个三角形。
        let instances = [template_instance(Shape::Full as u8, 1 << 3, [8, 8, 8], 0)];
        let mesh = build_template_mesh(&instances);
        assert_eq!(mesh.indices.len(), 6, "PosY 位应恰好发射 2 个三角形 = 6 索引");
        let entity = build_template_entity(&ctx, &instances, 2);

        let pipeline = TemplateDrawPipeline::new(&ctx.device);
        let frame_buf =
            TemplateDrawPipeline::create_frame_uniform_buffer(&ctx.device, view_proj, camera_pos);
        let bind_group = pipeline.create_bind_group(&ctx.device, &frame_buf, &entity);
        let gb = GBuffer::new(&ctx.device, 64, 64);
        render_templates(&ctx, &gb, &pipeline, &bind_group, &entity);

        let size = gb.size();
        let [r, g, b] = hash_rgb(2);
        let a = ctx
            .read_back_texture(gb.color_textures()[0], size, 4)
            .expect("读回附件 A 必须成功");
        assert!(
            a.as_chunks::<4>()
                .0
                .iter()
                .all(|px| *px == [r, g, b, 2]),
            "附件 A 必须全屏为材质 2 哈希色（顶面完整覆盖、未被 Back 剔除），前 16 字节：{:?}",
            &a[..a.len().min(16)]
        );

        // mask=0 对比：index_count==0，draw 直接 return（不 set size-0 VBO/IBO）。
        let empty_instances = [template_instance(Shape::Full as u8, 0, [8, 8, 8], 0)];
        let empty_entity = build_template_entity(&ctx, &empty_instances, 2);
        assert_eq!(
            empty_entity.template_index_count, 0,
            "零掩码实体必须无模板索引"
        );
        let bind_group_empty = pipeline.create_bind_group(&ctx.device, &frame_buf, &empty_entity);
        let gb_empty = GBuffer::new(&ctx.device, 64, 64);
        render_templates(&ctx, &gb_empty, &pipeline, &bind_group_empty, &empty_entity);
        let a_empty = ctx
            .read_back_texture(gb_empty.color_textures()[0], gb_empty.size(), 4)
            .expect("读回附件 A 必须成功");
        assert!(
            a_empty
                .as_chunks::<4>()
                .0
                .iter()
                .all(|px| *px == [0, 0, 0, 255]),
            "零掩码实体渲染后附件 A 必须全为 clear 值"
        );
    }

    // -----------------------------------------------------------------------
    // 绕序诊断：Back 剔除不得误杀朝相机的外向面
    // -----------------------------------------------------------------------

    /// 绕序裁决：对候选 shape（Full=1、RampUpYPos=4、RampUpXPos=2）分别以
    /// `cull_mode: None`（排除剔除）与 `Back`（启用剔除）渲染，eprintln
    /// 附件 A 非零像素计数对比；断言 Back 计数 == None 计数且 > 0——朝相机
    /// 的外向法线面不被误剔除（模板三角形顶点序 = SHAPE_TEMPLATES 右手定则
    /// 原序，渲染侧不做任何翻转适配）。
    ///
    /// 若某 shape 在 Back 下正面被剔除（Back 计数 < None 计数或为 0），
    /// **停下报告**，不得改 `front_face`/翻转顶点序掩盖。
    #[test]
    fn six_template_shapes_cull_diagnostic() {
        let Some(ctx) = headless_or_skip() else {
            return;
        };
        // 候选 shape + 观察方向：相机置于外向法线侧（Full/RampUpYPos 俯视
        // +Y、RampUpXPos 侧视 +X；这些方向下可见面全为外向）。
        let cases: [(Shape, SurfaceFamily); 3] = [
            (Shape::Full, SurfaceFamily::PosY),
            (Shape::RampUpYPos, SurfaceFamily::PosY),
            (Shape::RampUpXPos, SurfaceFamily::PosX),
        ];
        for (shape, family) in cases {
            let instances = [template_instance(shape as u8, u16::MAX, [8, 8, 8], 0)];
            let entity = build_template_entity(&ctx, &instances, 2);
            let (view_proj, camera_pos) = family_view_proj(family);
            let frame_buf =
                TemplateDrawPipeline::create_frame_uniform_buffer(&ctx.device, view_proj, camera_pos);

            let mut counts = [0usize; 2];
            for (idx, cull_mode) in [None, Some(wgpu::Face::Back)].iter().enumerate() {
                let pipeline = TemplateDrawPipeline::with_cull_mode(&ctx.device, *cull_mode);
                let bind_group = pipeline.create_bind_group(&ctx.device, &frame_buf, &entity);
                let gb = GBuffer::new(&ctx.device, 64, 64);
                render_templates(&ctx, &gb, &pipeline, &bind_group, &entity);
                counts[idx] = nonzero_pixels(&ctx, &gb).0.len();
            }
            eprintln!(
                "[cull-diag] {:?}: cull_none={} cull_back={}",
                shape, counts[0], counts[1]
            );
            assert!(counts[0] > 0, "{shape:?} None 下必须有可见像素");
            assert_eq!(
                counts[0], counts[1],
                "{shape:?} Back 剔除不得误杀朝相机的外向法线面"
            );
        }
    }

    // -----------------------------------------------------------------------
    // 空模板 no-op 与多实例共享 key 表
    // -----------------------------------------------------------------------

    /// 空 CpuTemplateMesh（index_count==0）渲染必须 no-op：无 panic（draw 不
    /// set size-0 VBO/IBO）、附件 A 全 clear。
    #[test]
    fn draw_with_zero_template_is_noop() {
        let Some(ctx) = headless_or_skip() else {
            return;
        };
        let entity = build_template_entity(&ctx, &[], 2);
        assert_eq!(entity.template_index_count, 0, "空输入必须产生空模板");

        let pipeline = TemplateDrawPipeline::new(&ctx.device);
        let (view_proj, camera_pos) = family_view_proj(SurfaceFamily::PosY);
        let frame_buf =
            TemplateDrawPipeline::create_frame_uniform_buffer(&ctx.device, view_proj, camera_pos);
        let bind_group = pipeline.create_bind_group(&ctx.device, &frame_buf, &entity);
        let gb = GBuffer::new(&ctx.device, 64, 64);
        render_templates(&ctx, &gb, &pipeline, &bind_group, &entity);

        let a = ctx
            .read_back_texture(gb.color_textures()[0], gb.size(), 4)
            .expect("读回附件 A 必须成功");
        assert!(
            a.as_chunks::<4>()
                .0
                .iter()
                .all(|px| *px == [0, 0, 0, 255]),
            "空模板绘制必须 no-op（附件 A 保持 clear）"
        );
    }

    /// 多实例共享 key 表：两个 RampUpYPos 实例（position=[4,4,4] 与 [20,20,20]）
    /// 同 key_id=0（同一 key 表项），从 +Y 俯视各投影一块像素区；断言全部
    /// 非 clear 像素 == 材质 2 哈希色 + alpha 2（两实例经同一 key_table[0]
    /// 查回同一材质），且非 clear 像素分布在两处互异区域（x 坐标至少 3 个
    /// 取值——两实例屏幕位置相距 32 像素，不可能重叠）。
    #[test]
    fn template_multiple_instances_share_key_table() {
        let Some(ctx) = headless_or_skip() else {
            return;
        };
        let instances = [
            template_instance(Shape::RampUpYPos as u8, u16::MAX, [4, 4, 4], 0),
            template_instance(Shape::RampUpYPos as u8, u16::MAX, [20, 20, 20], 0),
        ];
        let entity = build_template_entity(&ctx, &instances, 2);

        let pipeline = TemplateDrawPipeline::new(&ctx.device);
        let (view_proj, camera_pos) = family_view_proj(SurfaceFamily::PosY);
        let frame_buf =
            TemplateDrawPipeline::create_frame_uniform_buffer(&ctx.device, view_proj, camera_pos);
        let bind_group = pipeline.create_bind_group(&ctx.device, &frame_buf, &entity);
        let gb = GBuffer::new(&ctx.device, 64, 64);
        render_templates(&ctx, &gb, &pipeline, &bind_group, &entity);

        let (nonzero, a) = nonzero_pixels(&ctx, &gb);
        // 每实例斜坡顶面 1×1 → 整数对齐下各 4 像素；保守取 >= 8 证明两实例
        // 都渲染了（单实例最多 6 像素，见下方 x 集合断言的冗余度）。
        assert!(nonzero.len() >= 8, "两实例各至少 4 像素，实测 {}", nonzero.len());
        eprintln!("[multi-instance] 非零像素 {} 个：{nonzero:?}", nonzero.len());

        let size = gb.size();
        let [r, g, b] = hash_rgb(2);
        let mut xs = std::collections::BTreeSet::new();
        for &(x, y) in &nonzero {
            let idx = (y * size.width + x) as usize;
            assert_eq!(
                &a[idx * 4..idx * 4 + 4],
                &[r, g, b, 2],
                "附件 A 像素 ({x},{y}) 必须是材质 2 哈希色（两实例共享 key 表 id=0）"
            );
            xs.insert(x);
        }
        assert!(
            xs.len() >= 3,
            "两实例应产生 x 坐标互异的两处像素区（实例相距 16 体素 = 32 像素）：{xs:?}"
        );
    }

    // -----------------------------------------------------------------------
    // 线框调试变体：填充 pass 上叠加 PolygonMode::Line 边像素
    // -----------------------------------------------------------------------

    /// 线框叠加端到端：RampUpYPos（shape=4）单实例从 +Y 正上方近距俯视，
    /// 斜坡顶面（1×1，世界 x,z ∈ [8,9]²）投影恰好全屏 64×64。先填充 pass
    /// （clear → 材质 2 哈希色 + 深度写），再线框 pass（`LoadOp::Load` 叠加
    /// 附件 A/B/C 与深度，`PolygonMode::Line` + `cull_mode: None` +
    /// `fs_wireframe` 亮品红）。
    ///
    /// 断言：
    /// - 附件 A 每个非 clear 像素 ∈ {品红边, 材质色填充}（叠加正确性：线框
    ///   只画边，不污染三角形内部）；
    /// - 品红像素非空（边可见）且材质色像素非空（内部保留填充色）；
    /// - 品红像素的 x/y 覆盖范围 ≥ 40 像素（64 像素屏中横跨大半）——顶面
    ///   quad 被两条三角形对角线分割，对角线贯穿屏幕中部；若 `GreaterEqual`
    ///   深度裁决失效（同一几何的边被严格比较淘汰），品红只剩屏幕边缘的
    ///   轮廓边像素，该断言即失败。这是"对角线全部保留"的实证。
    #[test]
    fn template_wireframe_overlay_shows_edges() {
        let Some(ctx) = headless_or_skip() else {
            return;
        };
        // 近距相机：视线垂直向下（-Y），ortho 覆盖世界 ±0.5 绕 (8.5, 9, 8.5)
        // ——斜坡顶面投影恰为全屏 64×64（同 full_block 测试的取景约定）。
        let eye = glam::Vec3::new(8.5, 40.0, 8.5);
        let view = glam::camera::rh::view::look_at_mat4(
            eye,
            glam::Vec3::new(8.5, 9.0, 8.5),
            glam::Vec3::Z,
        );
        let proj = reverse_z_ortho(-0.5, 0.5, -0.5, 0.5, 0.1, 100.0);
        let view_proj = (proj * view).to_cols_array_2d();
        let camera_pos = [8.5, 9.0, 8.5, 1.0];

        let instances = [template_instance(Shape::RampUpYPos as u8, u16::MAX, [8, 8, 8], 0)];
        let entity = build_template_entity(&ctx, &instances, 2);
        assert!(entity.template_index_count > 0, "RampUpYPos 全掩码必须发射三角形");

        let fill_pipeline = TemplateDrawPipeline::new(&ctx.device);
        let wire_pipeline = TemplateDrawPipeline::wireframe(&ctx.device);
        let frame_buf =
            TemplateDrawPipeline::create_frame_uniform_buffer(&ctx.device, view_proj, camera_pos);
        let fill_bind = fill_pipeline.create_bind_group(&ctx.device, &frame_buf, &entity);
        let wire_bind = wire_pipeline.create_bind_group(&ctx.device, &frame_buf, &entity);
        let gb = GBuffer::new(&ctx.device, 64, 64);

        // pass 1：填充（clear）；pass 2：线框叠加（LoadOp::Load）。
        render_templates(&ctx, &gb, &fill_pipeline, &fill_bind, &entity);
        render_wireframe_overlay(&ctx, &gb, &wire_pipeline, &wire_bind, &entity);

        let size = gb.size();
        let a = ctx
            .read_back_texture(gb.color_textures()[0], size, 4)
            .expect("读回附件 A 必须成功");
        let [r, g, b] = hash_rgb(2);
        let fill_px = [r, g, b, 2];
        let magenta = [255u8, 0, 255, 255];
        let clear = [0u8, 0, 0, 255];

        let mut edge = 0usize;
        let mut interior = 0usize;
        // 品红像素 x/y 覆盖范围（对角线横跨证明）。
        let (mut min_x, mut max_x) = (i32::MAX, i32::MIN);
        let (mut min_y, mut max_y) = (i32::MAX, i32::MIN);
        for y in 0..size.height {
            for x in 0..size.width {
                let idx = (y * size.width + x) as usize;
                let px = &a[idx * 4..idx * 4 + 4];
                if *px == magenta {
                    edge += 1;
                    min_x = min_x.min(x as i32);
                    max_x = max_x.max(x as i32);
                    min_y = min_y.min(y as i32);
                    max_y = max_y.max(y as i32);
                } else if *px == fill_px {
                    interior += 1;
                } else {
                    assert_eq!(
                        px,
                        &clear,
                        "非 clear 像素 ({x},{y}) 必须是品红边或材质 2 填充色：{px:?}"
                    );
                }
            }
        }
        eprintln!(
            "[template-wireframe] 品红边 {} 像素（x 覆盖 [{min_x},{max_x}]、y 覆盖 \
             [{min_y},{max_y}]），填充内部 {} 像素",
            edge, interior
        );
        assert!(edge > 0, "线框叠加必须有品红边像素");
        assert!(interior > 0, "三角形内部必须保留材质 2 填充色");
        assert!(
            max_x - min_x >= 40 && max_y - min_y >= 40,
            "品红边必须横跨大半屏幕（对角线贯穿）：x 覆盖 [{min_x},{max_x}]、y 覆盖 \
             [{min_y},{max_y}]——若失败，GreaterEqual 深度裁决可能未生效（同几何边 \
             被严格比较淘汰）"
        );
    }

    /// 空模板线框 draw 空安全：`template_index_count == 0` 时线框管线复用
    /// [`TemplateDrawPipeline::draw`] 的 early return（不 set size-0 VBO/IBO、
    /// 不提交绘制），叠加在已填充的附件上 no-op——品红边与填充内部都不变。
    ///
    /// fixture 约定（同 [`draw_with_zero_template_is_noop`]）：线框 pass 用
    /// `LoadOp::Load` 读附件，**必须先做一次 clear pass**（`render_templates`
    /// 的 clear 语义 + 空模板 fill 本身就是 no-op）再叠加——否则 `Load` 读
    /// 到从未 clear 的附件初始内容（garbage），断言失去确定性。
    #[test]
    fn wireframe_draw_with_zero_template_is_noop() {
        let Some(ctx) = headless_or_skip() else {
            return;
        };
        let empty_entity = build_template_entity(&ctx, &[], 2);
        assert_eq!(empty_entity.template_index_count, 0, "空输入必须产生空模板");

        let fill_pipeline = TemplateDrawPipeline::new(&ctx.device);
        let wire_pipeline = TemplateDrawPipeline::wireframe(&ctx.device);
        let (view_proj, camera_pos) = family_view_proj(SurfaceFamily::PosY);
        let frame_buf =
            TemplateDrawPipeline::create_frame_uniform_buffer(&ctx.device, view_proj, camera_pos);
        let fill_bind = fill_pipeline.create_bind_group(&ctx.device, &frame_buf, &empty_entity);
        let wire_bind = wire_pipeline.create_bind_group(&ctx.device, &frame_buf, &empty_entity);
        let gb = GBuffer::new(&ctx.device, 64, 64);

        // pass 1（clear）：空模板 fill draw no-op，但附件 A/B/C 与深度被 clear；
        // pass 2（Load）：空线框 draw 必须 no-op，附件 A 保持 clear 值。
        render_templates(&ctx, &gb, &fill_pipeline, &fill_bind, &empty_entity);
        render_wireframe_overlay(&ctx, &gb, &wire_pipeline, &wire_bind, &empty_entity);
        let a = ctx
            .read_back_texture(gb.color_textures()[0], gb.size(), 4)
            .expect("读回附件 A 必须成功");
        assert!(
            a.as_chunks::<4>()
                .0
                .iter()
                .all(|px| *px == [0, 0, 0, 255]),
            "空模板线框绘制必须 no-op（附件 A 保持 clear）"
        );
    }
}

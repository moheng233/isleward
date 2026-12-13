//! GBuffer：延迟渲染的 G-Buffer 附件集合（Phase D，PLAN §9.3）。
//!
//! 三张 color 附件 + 一张深度附件：
//!
//! | 附件 | 格式 | 内容 |
//! |---|---|---|
//! | A | [`GBUFFER_FORMAT_A`]（`Rgba8Unorm`） | albedo.rgb + material.a |
//! | B | [`GBUFFER_FORMAT_B`]（`Rgba16Float`） | 世界法线.xyz + 占位 |
//! | C | [`GBUFFER_FORMAT_C`]（`Rgba8Unorm`） | 占位 |
//! | 深度 | [`GBUFFER_FORMAT_DEPTH`]（`Depth32Float`） | 反向深度（`CompareFunction::Greater` 约定，与 bootstarp_demo 一致） |
//!
//! 附件 usage：
//! - color 纹理：`RENDER_ATTACHMENT | COPY_SRC | TEXTURE_BINDING`——
//!   `RENDER_ATTACHMENT` 供 Rect/Template GBuffer pass 绑定、`COPY_SRC` 供
//!   headless 读回断言（[`crate::gpu::test_support::headless::read_back_texture`]，
//!   PLAN §9.3 测试）、`TEXTURE_BINDING` 供 resolve pass 采样（Phase D
//!   切片 D4 追加：全屏三角形 resolve 从 GBuffer A 采样输出到 surface）。
//! - 深度纹理：`RENDER_ATTACHMENT | COPY_SRC`，屏幕空间效果可另申请 `TEXTURE_BINDING`。
//!
//! 格式常量以 `pub const` 暴露，供 `draw_rect` 管线创建时引用。
//!
//! **骨架最小化**（PLAN Phase D）：无 MSAA（`sample_count = 1`）、无
//! array 分层/`depth_slice`。

/// GBuffer 附件 A 格式：albedo.rgb + material.a。
pub const GBUFFER_FORMAT_A: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
/// GBuffer 附件 B 格式：世界法线.xyz + 占位。
pub const GBUFFER_FORMAT_B: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// GBuffer 附件 C 格式：占位。
pub const GBUFFER_FORMAT_C: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
/// GBuffer 深度附件格式（反向深度，`CompareFunction::Greater`）。
pub const GBUFFER_FORMAT_DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// 一组 GBuffer 纹理与其缓存视图。
///
/// `color_textures`/`depth_texture` 在生产路径中**仅被持有**（drop 时释放
/// GPU 资源），只有 `#[cfg(test)]` 读回断言会读取它们；字段加
/// `#[cfg_attr(not(test), allow(dead_code))]` 表明持有即用途。
struct Attachments {
    #[cfg_attr(not(test), allow(dead_code))]
    color_textures: [wgpu::Texture; 3],
    color_views: [wgpu::TextureView; 3],
    #[cfg_attr(not(test), allow(dead_code))]
    depth_texture: wgpu::Texture,
    depth_view: wgpu::TextureView,
}

/// G-Buffer 附件集合：3 张 color 纹理 + 1 张深度纹理，各带缓存视图。
///
/// 尺寸由 [`GBuffer::new`] 决定，运行期用 [`GBuffer::resize`] 重建
/// （尺寸不变时 no-op，避免无谓重建）。
pub struct GBuffer {
    attachments: Attachments,
    size: wgpu::Extent3d,
    sampled_depth: bool,
}

/// 把宽高 clamp 到 `>= 1` 并组装 `Extent3d`（GPU 纹理不允许 0 尺寸）。
fn make_size(width: u32, height: u32) -> wgpu::Extent3d {
    wgpu::Extent3d {
        width: width.max(1),
        height: height.max(1),
        depth_or_array_layers: 1,
    }
}

/// 创建单张 color 附件纹理（`RENDER_ATTACHMENT | COPY_SRC | TEXTURE_BINDING`，
/// 单采样）。`TEXTURE_BINDING` 供 resolve pass 采样（Phase D 切片 D4）。
fn create_color_texture(
    device: &wgpu::Device,
    label: &str,
    size: wgpu::Extent3d,
    format: wgpu::TextureFormat,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::TEXTURE_BINDING,
        texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2),
        view_formats: &[],
    })
}

fn create_depth_texture(
    device: &wgpu::Device,
    size: wgpu::Extent3d,
    view_usage: wgpu::TextureUsages,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("gbuffer depth"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: GBUFFER_FORMAT_DEPTH,
        usage: view_usage | wgpu::TextureUsages::COPY_SRC,
        texture_binding_view_dimension: None,
        view_formats: &[],
    })
}

/// 为纹理创建指定 usage 的默认全尺寸视图。
///
/// wgpu 25+ 的 `TextureViewDescriptor.usage` 过滤视图可用用途且必须是纹理
/// usage 的子集。color 附件视图须同时可作渲染附件与采样源（resolve pass），
/// 取 `RENDER_ATTACHMENT | TEXTURE_BINDING`。
fn create_view_with_usage(
    texture: &wgpu::Texture,
    label: &str,
    usage: wgpu::TextureUsages,
) -> wgpu::TextureView {
    texture.create_view(&wgpu::TextureViewDescriptor {
        label: Some(label),
        format: None,
        dimension: None,
        aspect: wgpu::TextureAspect::All,
        base_mip_level: 0,
        mip_level_count: None,
        base_array_layer: 0,
        array_layer_count: None,
        usage: Some(usage),
        swizzle: Default::default(),
    })
}

/// 创建全部附件纹理与视图。
fn create_attachments(
    device: &wgpu::Device,
    size: wgpu::Extent3d,
    sampled_depth: bool,
) -> Attachments {
    let color_textures = [
        create_color_texture(device, "gbuffer A", size, GBUFFER_FORMAT_A),
        create_color_texture(device, "gbuffer B", size, GBUFFER_FORMAT_B),
        create_color_texture(device, "gbuffer C", size, GBUFFER_FORMAT_C),
    ];
    // color 视图 usage = 渲染附件 + 采样源（resolve pass 读 GBuffer A）。
    let color_view_usage =
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
    let color_views = [
        create_view_with_usage(&color_textures[0], "gbuffer A view", color_view_usage),
        create_view_with_usage(&color_textures[1], "gbuffer B view", color_view_usage),
        create_view_with_usage(&color_textures[2], "gbuffer C view", color_view_usage),
    ];
    let usage = if sampled_depth {
        color_view_usage
    } else {
        wgpu::TextureUsages::RENDER_ATTACHMENT
    };
    let depth_texture = create_depth_texture(device, size, usage);
    let depth_view = create_view_with_usage(&depth_texture, "gbuffer depth view", usage);
    Attachments {
        color_textures,
        color_views,
        depth_texture,
        depth_view,
    }
}

impl GBuffer {
    /// 以 `width × height` 创建 GBuffer（0 尺寸 clamp 到 1）。
    pub fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        Self::allocate(device, width, height, false)
    }

    /// 额外允许后续 pass 采样反向深度，resize 保留此属性。
    pub fn with_sampled_depth(device: &wgpu::Device, width: u32, height: u32) -> Self {
        Self::allocate(device, width, height, true)
    }

    fn allocate(device: &wgpu::Device, width: u32, height: u32, sampled_depth: bool) -> Self {
        let size = make_size(width, height);
        let attachments = create_attachments(device, size, sampled_depth);
        Self {
            attachments,
            size,
            sampled_depth,
        }
    }

    /// 调整 GBuffer 尺寸；与当前尺寸相同则 no-op（避免无谓重建）。
    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let size = make_size(width, height);
        if size == self.size {
            return;
        }
        self.size = size;
        self.attachments = create_attachments(device, size, self.sampled_depth);
    }

    /// 当前尺寸。
    pub fn size(&self) -> wgpu::Extent3d {
        self.size
    }

    /// 三张 color 附件视图（A/B/C）。
    pub fn color_views(&self) -> [&wgpu::TextureView; 3] {
        [
            &self.attachments.color_views[0],
            &self.attachments.color_views[1],
            &self.attachments.color_views[2],
        ]
    }

    /// 三张 color 附件纹理（A/B/C），供 `read_back_texture` 读回断言。
    pub fn color_textures(&self) -> [&wgpu::Texture; 3] {
        [
            &self.attachments.color_textures[0],
            &self.attachments.color_textures[1],
            &self.attachments.color_textures[2],
        ]
    }

    /// 深度附件视图。
    pub fn depth_view(&self) -> &wgpu::TextureView {
        &self.attachments.depth_view
    }

    /// 构造三张 color 附件（`LoadOp::Clear(clear)` + `StoreOp::Store`），
    /// 供 `begin_render_pass` 使用。返回 owned 数组（wgpu 30 的
    /// `RenderPassDescriptor.color_attachments` 为 `&[Option<RenderPassColorAttachment>]`，
    /// 本辅助把三个附件都包成 `Some`，view 为借用）。
    pub fn color_attachments(
        &self,
        clear: wgpu::Color,
    ) -> [Option<wgpu::RenderPassColorAttachment<'_>>; 3] {
        std::array::from_fn(|i| {
            Some(wgpu::RenderPassColorAttachment {
                view: &self.attachments.color_views[i],
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(clear),
                    store: wgpu::StoreOp::Store,
                },
            })
        })
    }

    /// 构造深度附件（clear 0.0，配合反向深度 `CompareFunction::Greater`）。
    pub fn depth_attachment(&self) -> wgpu::RenderPassDepthStencilAttachment<'_> {
        wgpu::RenderPassDepthStencilAttachment {
            view: &self.attachments.depth_view,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(0.0),
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::test_support::headless::HeadlessContext;

    /// 无 GPU 环境跳过并打印原因（headless 基建的降级约定：不静默通过、
    /// 不 panic 整个套件）。
    fn headless_or_skip() -> Option<HeadlessContext> {
        match HeadlessContext::create() {
            Ok(ctx) => Some(ctx),
            Err(e) => {
                eprintln!(
                    "[gbuffer] 跳过测试：headless 设备不可用（{e:?}）——环境无物理 GPU，测试视为受限跳过"
                );
                None
            }
        }
    }

    /// 格式常量与策划决策一致（与 `create_reports_size_texture_props_and_clamps_zero`
    /// 互补：本测试不需要 device，纯常量断言）。
    #[test]
    fn format_constants_match_design() {
        assert_eq!(GBUFFER_FORMAT_A, wgpu::TextureFormat::Rgba8Unorm);
        assert_eq!(GBUFFER_FORMAT_B, wgpu::TextureFormat::Rgba16Float);
        assert_eq!(GBUFFER_FORMAT_C, wgpu::TextureFormat::Rgba8Unorm);
        assert_eq!(GBUFFER_FORMAT_DEPTH, wgpu::TextureFormat::Depth32Float);
    }

    #[test]
    fn sampled_depth_survives_resize() {
        let Some(ctx) = headless_or_skip() else {
            return;
        };
        let mut gb = GBuffer::with_sampled_depth(&ctx.device, 64, 48);
        for (w, h) in [(64, 48), (117, 65)] {
            gb.resize(&ctx.device, w, h);
            let depth = gb.depth_view().texture();
            assert_eq!((depth.width(), depth.height()), (w, h));
            assert!(depth.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING));
        }
    }

    /// 创建后尺寸/格式/usage 断言 + 0 尺寸 clamp。
    #[test]
    fn create_reports_size_texture_props_and_clamps_zero() {
        let Some(ctx) = headless_or_skip() else {
            return;
        };
        let gb = GBuffer::new(&ctx.device, 64, 48);
        assert_eq!(
            gb.size(),
            wgpu::Extent3d {
                width: 64,
                height: 48,
                depth_or_array_layers: 1,
            }
        );
        // 格式
        assert_eq!(gb.attachments.color_textures[0].format(), GBUFFER_FORMAT_A);
        assert_eq!(gb.attachments.color_textures[1].format(), GBUFFER_FORMAT_B);
        assert_eq!(gb.attachments.color_textures[2].format(), GBUFFER_FORMAT_C);
        assert_eq!(gb.attachments.depth_texture.format(), GBUFFER_FORMAT_DEPTH);
        // 尺寸
        assert_eq!(gb.attachments.color_textures[0].width(), 64);
        assert_eq!(gb.attachments.color_textures[0].height(), 48);
        // usage：color/深度均含 RENDER_ATTACHMENT | COPY_SRC（读回断言用）
        let color_usage = gb.attachments.color_textures[0].usage();
        assert!(color_usage.contains(wgpu::TextureUsages::RENDER_ATTACHMENT));
        assert!(color_usage.contains(wgpu::TextureUsages::COPY_SRC));
        assert_eq!(
            gb.attachments.depth_texture.usage(),
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC
        );
        // 视图访问器可用（wgpu 30 的 `TextureView` 无 `dimension()`，经
        // `texture()` 回到底层 `Texture` 查询）
        assert_eq!(gb.color_views().len(), 3);
        assert_eq!(
            gb.depth_view().texture().dimension(),
            wgpu::TextureDimension::D2
        );

        let tiny = GBuffer::new(&ctx.device, 0, 0);
        assert_eq!(
            tiny.size(),
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            }
        );
    }

    /// resize 重建纹理与视图；同尺寸 resize 为 no-op。
    ///
    /// wgpu 30 移除了 `Resource::global_id`，改用 `Texture`/`TextureView` 的
    /// `PartialEq`（derive 于底层资源身份；`Clone` 共享同一资源）作身份断言：
    /// resize 后与旧 clone 比较应 `!=`，同尺寸 no-op 后与当前 clone 比较应 `==`。
    #[test]
    fn resize_rebuilds_textures_and_views() {
        let Some(ctx) = headless_or_skip() else {
            return;
        };
        let mut gb = GBuffer::new(&ctx.device, 64, 48);
        let old_tex = gb.attachments.color_textures[0].clone();
        let old_view = gb.color_views()[0].clone();

        gb.resize(&ctx.device, 32, 24);
        assert_eq!(
            gb.size(),
            wgpu::Extent3d {
                width: 32,
                height: 24,
                depth_or_array_layers: 1,
            }
        );
        assert_eq!(gb.attachments.color_textures[0].width(), 32);
        assert_eq!(gb.attachments.color_textures[0].height(), 24);
        assert_ne!(
            gb.attachments.color_textures[0], old_tex,
            "resize 必须重建纹理"
        );
        assert_ne!(*gb.color_views()[0], old_view, "resize 必须重建视图");

        // 同尺寸 resize 是 no-op：纹理与视图保持原样。
        let same_tex = gb.attachments.color_textures[0].clone();
        let same_view = gb.color_views()[0].clone();
        gb.resize(&ctx.device, 32, 24);
        assert_eq!(
            gb.attachments.color_textures[0], same_tex,
            "同尺寸 resize 不得重建纹理"
        );
        assert_eq!(
            *gb.color_views()[0],
            same_view,
            "同尺寸 resize 不得重建视图"
        );
    }

    /// 端到端：真实 headless device 渲染纯色全屏三角形到 GBuffer（A/B/C +
    /// 深度），`read_back_texture` 逐像素断言三张附件颜色正确。
    ///
    /// 尺寸取 63×47（63×4 = 252 → 按 256 对齐），强制读回走逐行去 padding
    /// 路径，同时覆盖 8 字节/像素的 Rgba16Float（63×8 = 504 → 768）。
    #[test]
    fn fullscreen_triangle_renders_to_gbuffer_and_reads_back() {
        let Some(ctx) = headless_or_skip() else {
            return;
        };
        let gb = GBuffer::new(&ctx.device, 63, 47);
        let pipeline = create_fullscreen_triangle_pipeline(&ctx.device);

        let vertices: [[f32; 3]; 3] = [[-1.0, -1.0, 0.5], [3.0, -1.0, 0.5], [-1.0, 3.0, 0.5]];
        let vb = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gbuffer test triangle"),
            size: (vertices.len() * std::mem::size_of::<[f32; 3]>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        ctx.queue
            .write_buffer(&vb, 0, bytemuck::bytes_of(&vertices));

        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let color_attachments = gb.color_attachments(wgpu::Color::BLACK);
            let depth_attachment = gb.depth_attachment();
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("gbuffer test pass"),
                color_attachments: &color_attachments,
                depth_stencil_attachment: Some(depth_attachment),
                occlusion_query_set: None,
                timestamp_writes: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_vertex_buffer(0, vb.slice(..));
            pass.draw(0..3, 0..1);
        }
        ctx.submit([encoder.finish()]);

        let size = gb.size();
        // A：Rgba8Unorm，0.2/0.4/0.6 × 255 均为精确整数。
        let a = ctx
            .read_back_texture(&gb.attachments.color_textures[0], size, 4)
            .expect("读回 GBuffer A 必须成功");
        assert_eq!(a.len(), (size.width * size.height * 4) as usize);
        // 长度断言已保证是 4 的倍数，`as_chunks` 无 remainder（忽略 `.1`）。
        assert!(
            a.as_chunks::<4>()
                .0
                .iter()
                .all(|px| *px == [51, 102, 153, 255]),
            "GBuffer A 每个像素必须是 (0.2, 0.4, 0.6, 1.0) 的 8bit 量化"
        );

        // B：Rgba16Float，0.5/1.0 在 f16 中精确可表示（0x3800/0x3C00，LE）。
        let b = ctx
            .read_back_texture(&gb.attachments.color_textures[1], size, 8)
            .expect("读回 GBuffer B 必须成功");
        assert_eq!(b.len(), (size.width * size.height * 8) as usize);
        // 长度断言已保证是 8 的倍数，`as_chunks` 无 remainder（忽略 `.1`）。
        assert!(
            b.as_chunks::<8>()
                .0
                .iter()
                .all(|px| *px == [0x00, 0x38, 0x00, 0x38, 0x00, 0x38, 0x00, 0x3C]),
            "GBuffer B 每个像素必须是 (0.5, 0.5, 0.5, 1.0) 的 f16 编码"
        );

        // C：Rgba8Unorm，0.12/0.28/0.44 × 255 均为远离 0.5 舍入边界的值。
        let c = ctx
            .read_back_texture(&gb.attachments.color_textures[2], size, 4)
            .expect("读回 GBuffer C 必须成功");
        assert_eq!(c.len(), (size.width * size.height * 4) as usize);
        // 长度断言已保证是 4 的倍数，`as_chunks` 无 remainder（忽略 `.1`）。
        assert!(
            c.as_chunks::<4>()
                .0
                .iter()
                .all(|px| *px == [31, 71, 112, 255]),
            "GBuffer C 每个像素必须是 (0.12, 0.28, 0.44, 1.0) 的 8bit 量化"
        );
    }

    /// 全屏三角形 WGSL：位置直通（z=0.5，反向深度 Greater 下必然通过），
    /// fragment 输出三路纯色到 GBuffer A/B/C。
    const WGSL_FULLSCREEN_TRIANGLE: &str = r#"
struct VsOut {
    @builtin(position) position: vec4<f32>,
};

@vertex
fn vs_main(@location(0) pos: vec3<f32>) -> VsOut {
    var out: VsOut;
    out.position = vec4<f32>(pos, 1.0);
    return out;
}

struct FsOut {
    @location(0) a: vec4<f32>,
    @location(1) b: vec4<f32>,
    @location(2) c: vec4<f32>,
};

@fragment
fn fs_main(in: VsOut) -> FsOut {
    var out: FsOut;
    out.a = vec4<f32>(0.2, 0.4, 0.6, 1.0);
    out.b = vec4<f32>(0.5, 0.5, 0.5, 1.0);
    out.c = vec4<f32>(0.12, 0.28, 0.44, 1.0);
    return out;
}
"#;

    /// 创建输出到 GBuffer 三附件 + 深度的全屏三角形管线。
    fn create_fullscreen_triangle_pipeline(device: &wgpu::Device) -> wgpu::RenderPipeline {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gbuffer test shader"),
            source: wgpu::ShaderSource::Wgsl(WGSL_FULLSCREEN_TRIANGLE.into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gbuffer test layout"),
            bind_group_layouts: &[],
            immediate_size: 0,
        });
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("gbuffer test pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: 12,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x3,
                        offset: 0,
                        shader_location: 0,
                    }],
                })],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Cw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: GBUFFER_FORMAT_DEPTH,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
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
        })
    }
}

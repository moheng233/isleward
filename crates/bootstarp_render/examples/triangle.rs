//! 最小渲染验证：一个彩色三角形，确认 bootstarp 表面渲染管线工作。
//!
//! 运行：`cargo run -p bootstarp_render --example triangle`

use bootstarp_render::event::{self, EventHandler};
use bootstarp_render::{BootError, Context, ContextBuilder, GameResult, WindowMode};

struct Tri {
    pipeline: wgpu::RenderPipeline,
    msaa_color: wgpu::Texture,
    title_fps: u32,
}

const MSAA: u32 = 4;
const TITLE: &str = "bootstarp triangle";

impl Tri {
    fn new(ctx: &mut Context) -> Self {
        let device = &ctx.gfx.device;
        let fmt = ctx.gfx.surface_format;
        let (w, h) = ctx.gfx.drawable_size();
        let (w, h) = (w.max(1.0) as u32, h.max(1.0) as u32);
        println!("surface_format = {fmt:?}, size = {w}x{h}");
        let msaa_color = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("msaa"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: MSAA,
            dimension: wgpu::TextureDimension::D2,
            format: fmt,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tri"),
            source: wgpu::ShaderSource::Wgsl(
                r#"
struct VsOut { @builtin(position) pos: vec4f, @location(0) col: vec4f };

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VsOut {
    var out: VsOut;
    let xy = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u));
    out.pos = vec4f(xy * 2.0 - 1.0, 0.0, 1.0);
    out.col = vec4f(xy, 1.0 - xy.x, 1.0);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4f {
    return in.col;
}
"#
                .into(),
            ),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tri"),
            bind_group_layouts: &[],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("tri"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState {
                count: MSAA,
                ..Default::default()
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: fmt,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        Self {
            pipeline,
            msaa_color,
            title_fps: 0,
        }
    }
}

impl EventHandler for Tri {
    fn update(&mut self, ctx: &mut Context) -> GameResult {
        let fps = ctx.time.fps().round() as u32;
        if fps != self.title_fps {
            self.title_fps = fps;
            ctx.gfx.window.set_title(&format!("{TITLE} | {fps} FPS"));
        }
        Ok(())
    }

    fn draw(&mut self, ctx: &mut Context) -> GameResult {
        let frame = ctx.gfx.acquire_frame()?;
        let msaa_view = self
            .msaa_color
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut enc = ctx
            .gfx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("tri"),
            });
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("tri"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &msaa_view,
                    depth_slice: None,
                    resolve_target: Some(frame.view()),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Discard,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.draw(0..3, 0..1);
        }
        let submission = ctx.gfx.queue.submit([enc.finish()]);
        // 浏览器 WebGPU 在成功提交时也不返回可等待的索引。
        if submission.is_none() && ctx.gfx.adapter_info.backend != wgpu::Backend::BrowserWebGpu {
            return Err(BootError::Generic(
                "wgpu rejected triangle draw submission".into(),
            ));
        }
        frame.present();
        Ok(())
    }
}

fn main() -> GameResult {
    let (conf, event_loop) = ContextBuilder::new("bootstarp_triangle", "isleward")
        .window_mode(WindowMode::default().dimensions(640.0, 480.0).title(TITLE))
        .build()?;
    event::run(conf, event_loop, |ctx| Tri::new(ctx))
}

//! Shared, read-only depth overlay for workshop edits and moving GS0 transactions.
use crate::demo::gs0::placement::Action;
use bootstarp_render::profile::{GpuBatch, Pass};
use voxel_render::gpu::GBuffer;

pub(super) type Item = [[f32; 4]; 4];
pub(super) struct Instances {
    pub data: Vec<Item>,
    pub first: u32,
    pub split: u32,
}

// xyz: action, scan/pulse, scan axis for a moving box. -1 marks overdue sync.
pub(super) fn effect(action: Action, progress: f32, flash: f32) -> [f32; 4] {
    match action {
        Action::Place => [0., progress, 0., 0.],
        Action::Dismantle => [1., 1. - progress, 0., 0.],
        Action::Destroy => [2., flash, 0., 0.],
    }
}

pub(super) struct Overlay {
    world: wgpu::RenderPipeline,
    hud: Option<wgpu::RenderPipeline>,
    first: u32,
    split: u32,
    end: u32,
    buffer: wgpu::Buffer,
    bind: wgpu::BindGroup,
    layout: wgpu::BindGroupLayout,
}
impl Overlay {
    fn storage(
        d: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        size: u64,
    ) -> (wgpu::Buffer, wgpu::BindGroup) {
        let label = Some("Voxel overlay instances");
        let buffer = d.create_buffer(&wgpu::BufferDescriptor {
            label,
            size,
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label,
            layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            }],
        });
        (buffer, bind)
    }
    pub fn new(d: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        Self::build(d, format, "world_vs", 256 * 1024)
    }
    pub fn moving(d: &wgpu::Device, format: wgpu::TextureFormat, capacity: usize) -> Self {
        Self::build(d, format, "box_vs", capacity as u64 * 80)
    }
    fn build(
        d: &wgpu::Device,
        format: wgpu::TextureFormat,
        vertex: &'static str,
        size: u64,
    ) -> Self {
        let label = Some("Voxel overlay");
        let shader = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label,
            source: wgpu::ShaderSource::Wgsl(include_str!("overlay.wgsl").into()),
        });
        let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label,
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label,
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = |vs, fs, world: bool| {
            d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label,
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(vs),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                primitive: wgpu::PrimitiveState {
                    cull_mode: world.then_some(wgpu::Face::Back),
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(if world {
                        wgpu::CompareFunction::GreaterEqual
                    } else {
                        wgpu::CompareFunction::Always
                    }),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let (buffer, bind) = Self::storage(d, &layout, size);
        Self {
            world: pipeline(vertex, "world_fs", true),
            hud: (vertex == "world_vs").then(|| pipeline("hud_vs", "hud_fs", false)),
            first: 0,
            split: 0,
            end: 0,
            layout,
            buffer,
            bind,
        }
    }
    pub fn upload(&mut self, d: &wgpu::Device, q: &wgpu::Queue, instances: Instances) {
        debug_assert!(self.hud.is_some());
        self.first = instances.first;
        self.split = instances.split;
        self.end = instances.data.len() as u32;
        let data = instances.data;
        let bytes: Vec<_> = data
            .iter()
            .flatten()
            .flatten()
            .flat_map(|f| f.to_ne_bytes())
            .collect();
        if self.buffer.size() < bytes.len() as u64 {
            (self.buffer, self.bind) =
                Self::storage(d, &self.layout, bytes.len().next_power_of_two() as u64);
        }
        q.write_buffer(&self.buffer, 0, &bytes);
    }
    pub fn upload_boxes(&mut self, q: &wgpu::Queue, bytes: &[u8]) {
        debug_assert!(self.hud.is_none());
        assert!(bytes.len().is_multiple_of(80) && bytes.len() as u64 <= self.buffer.size());
        self.end = (bytes.len() / 80) as u32;
        self.split = self.end;
        if !bytes.is_empty() {
            q.write_buffer(&self.buffer, 0, bytes);
        }
    }
    pub fn draw(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        g: &GBuffer,
        gpu: &mut GpuBatch,
    ) {
        if self.end == self.first {
            return;
        }
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Voxel overlays"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: g.depth_view(),
                depth_ops: None,
                stencil_ops: None,
            }),
            occlusion_query_set: None,
            timestamp_writes: gpu.render(Pass::Overlay),
            multiview_mask: None,
        });
        pass.set_pipeline(&self.world);
        pass.set_bind_group(0, &self.bind, &[]);
        if self.split > self.first {
            pass.draw(0..36, self.first..self.split);
        }
        if let Some(hud) = &self.hud {
            pass.set_pipeline(hud);
            pass.draw(0..6, self.split..self.end);
        }
    }
}

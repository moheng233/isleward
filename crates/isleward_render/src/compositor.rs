use crate::{OverlayFrame, hud::MaskCursor};
use bootstarp_render::{
    GameResult,
    profile::{GpuBatch, Pass},
};
use glam::{DMat4, DVec3};
use render_view::GBuffer;
use std::{fmt::Write, sync::OnceLock};
use voxel::{SHAPE_COUNT, Shape, ShapeKind, geometry_frame, geometry_kind};

pub(crate) type Item = [[f32; 4]; 4];

fn shader_source() -> &'static str {
    static SOURCE: OnceLock<String> = OnceLock::new();
    SOURCE.get_or_init(|| {
        // Metal rejects global constructors for arrays of structs containing matrices.
        let mut source = format!(
            "const CUBE = {}.;\nconst RAMP = {}.;\nconst OUTER = {}.;\nconst PLANES = array<vec4f,{}>(\n",
            ShapeKind::Cube as u8, ShapeKind::Ramp as u8, ShapeKind::OuterCorner as u8, 2 * SHAPE_COUNT
        );
        for shape in std::iter::once(Shape::Air).chain(Shape::solids()) {
            let kind = geometry_kind(shape) as u8;
            let [x, y, z] = geometry_frame(shape).axes();
            for axis in [x, y] {
                let [a, b, c] = std::array::from_fn(|i| axis[i] + z[i]);
                writeln!(source, "  vec4f({a},{b},{c},{kind}),").unwrap();
            }
        }
        source.push_str(");\n");
        source.push_str(include_str!("overlay.wgsl"));
        source
    })
}

pub(crate) struct Overlay {
    world: wgpu::RenderPipeline,
    hud: wgpu::RenderPipeline,
    masks: Storage,
    cursor: MaskCursor,
    data: Vec<Item>,
    first: u32,
    split: u32,
    instances: Storage,
    layout: wgpu::BindGroupLayout,
}
struct Storage {
    buffer: wgpu::Buffer,
    bind: wgpu::BindGroup,
}
impl Storage {
    fn new(d: &wgpu::Device, layout: &wgpu::BindGroupLayout, size: u64) -> Self {
        let label = Some("Voxel overlay storage");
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
        Self { buffer, bind }
    }
    fn write(
        &mut self,
        d: &wgpu::Device,
        q: &wgpu::Queue,
        layout: &wgpu::BindGroupLayout,
        bytes: &[u8],
        mut start: usize,
    ) {
        if self.buffer.size() < bytes.len() as u64 {
            *self = Self::new(d, layout, bytes.len().next_power_of_two() as u64);
            start = 0;
        }
        if start < bytes.len() {
            q.write_buffer(&self.buffer, start as u64, &bytes[start..]);
        }
    }
}
impl Overlay {
    pub fn new(d: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let label = Some("Voxel overlay");
        let shader = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label,
            source: wgpu::ShaderSource::Wgsl(shader_source().into()),
        });
        let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label,
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let pipeline = |vs, fs, world: bool| {
            let groups = [Some(&layout), Some(&layout)];
            let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label,
                bind_group_layouts: if world { &groups[..1] } else { &groups },
                immediate_size: 0,
            });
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
        Self {
            world: pipeline("world_vs", "world_fs", true),
            hud: pipeline("hud_vs", "hud_fs", false),
            masks: Storage::new(d, &layout, 64 * 1024),
            cursor: MaskCursor::default(),
            data: Vec::new(),
            first: 0,
            split: 0,
            instances: Storage::new(d, &layout, 256 * 1024),
            layout,
        }
    }
    pub fn upload(
        &mut self,
        d: &wgpu::Device,
        q: &wgpu::Queue,
        eye: DVec3,
        projection: DMat4,
        overlays: OverlayFrame<'_>,
    ) -> GameResult {
        self.data.clear();
        self.first = overlays
            .preview
            .map_or(0, |preview| preview.encode(eye, projection, &mut self.data));
        self.split = self.data.len() as u32;
        if let Some(hud) = overlays.hud {
            hud.encode(&mut self.data)?;
            if let Some(text) = hud.text {
                let (masks, dirty_from) = self.cursor.advance(text);
                self.masks.write(d, q, &self.layout, masks, dirty_from);
            }
        }
        let bytes: Vec<_> = self
            .data
            .iter()
            .flatten()
            .flatten()
            .flat_map(|f| f.to_ne_bytes())
            .collect();
        self.instances.write(d, q, &self.layout, &bytes, 0);
        Ok(())
    }
    pub fn draw(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        g: &GBuffer,
        gpu: &mut GpuBatch,
    ) {
        let end = self.data.len() as u32;
        if end == self.first {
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
        pass.set_bind_group(0, &self.instances.bind, &[]);
        if self.split > self.first {
            pass.draw(0..36, self.first..self.split);
        }
        if end > self.split {
            pass.set_pipeline(&self.hud);
            pass.set_bind_group(1, &self.masks.bind, &[]);
            pass.draw(0..6, self.split..end);
        }
    }
}

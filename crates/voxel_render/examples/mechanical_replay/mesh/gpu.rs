//! 原生矩形/模板 GPU ABI。FrameUniforms 仍为 144B，只将 binding 0 变为动态偏移。

use std::{mem::size_of, num::NonZeroU64};

use bootstarp_render::{OffscreenDevice, scene::Bounds};
use glam::DVec3;
use voxel_render::{
    cpu::BuildToken,
    gpu::{
        GpuEntityBuffers,
        abi::{DrawUniform, GpuTemplateVertex},
    },
    scene::MeshArtifact,
};

use crate::Result;

const RECT: &str = concat!(
    include_str!("../../../src/shaders/rect_pull.wgsl"),
    "\n",
    include_str!("../material.wgsl"),
    "\n",
    include_str!("output.wgsl"),
    "\n",
    include_str!("rect_depth.wgsl")
);
const TEMPLATE: &str = concat!(
    include_str!("../../../src/shaders/template_mesh.wgsl"),
    "\n",
    include_str!("../material.wgsl"),
    "\n",
    include_str!("output.wgsl"),
    "\n",
    include_str!("template_depth.wgsl")
);
const UNIFORM: usize = size_of::<DrawUniform>();
const ATTR: [wgpu::VertexAttribute; 4] =
    wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2, 3 => Uint32];

#[derive(Clone, Copy)]
pub(super) enum Stream {
    Rect,
    Template,
}

struct Pair {
    bindings: wgpu::BindGroupLayout,
    main: wgpu::RenderPipeline,
    shadow: wgpu::RenderPipeline,
}

impl Pair {
    fn new(device: &wgpu::Device, stream: Stream) -> Self {
        let (label, code, vs, face) = match stream {
            Stream::Rect => (
                "MeshCell rectangles",
                RECT,
                "vs_direct",
                wgpu::FrontFace::Cw,
            ),
            Stream::Template => (
                "MeshCell templates",
                TEMPLATE,
                "vs_main",
                wgpu::FrontFace::Ccw,
            ),
        };
        let storage = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let entries = [
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: NonZeroU64::new(UNIFORM as u64),
                },
                count: None,
            },
            storage(1),
            storage(2),
        ];
        let rect = matches!(stream, Stream::Rect);
        let bindings = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: if rect { &entries } else { &entries[..2] },
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: &[Some(&bindings)],
            immediate_size: 0,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(code.into()),
        });
        let vertex_layout = [Some(wgpu::VertexBufferLayout {
            array_stride: size_of::<GpuTemplateVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &ATTR,
        })];
        let targets = [
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureFormat::Rgba16Float,
        ]
        .map(|format| {
            Some(wgpu::ColorTargetState {
                format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })
        });
        let make = |shadow| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some(if shadow { "vs_bench_depth" } else { vs }),
                    compilation_options: Default::default(),
                    buffers: if rect { &[] } else { &vertex_layout },
                },
                primitive: wgpu::PrimitiveState {
                    front_face: face,
                    cull_mode: Some(wgpu::Face::Back),
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Greater),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                fragment: (!shadow).then_some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs_bench"),
                    compilation_options: Default::default(),
                    targets: &targets,
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        Self {
            bindings,
            main: make(false),
            shadow: make(true),
        }
    }
}

pub(super) struct Pipelines {
    rect: Pair,
    template: Pair,
}

impl Pipelines {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        Self {
            rect: Pair::new(device, Stream::Rect),
            template: Pair::new(device, Stream::Template),
        }
    }

    pub(super) fn set<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>, stream: Stream, shadow: bool) {
        let p = match stream {
            Stream::Rect => &self.rect,
            Stream::Template => &self.template,
        };
        pass.set_pipeline(if shadow { &p.shadow } else { &p.main });
    }
}

/// 单 buffer 两帧分区。每个可见 (Cell, view) 独占一个对齐的 DrawUniform，四个 pass 之间零覆盖。
/// 高水位由同时驻留 Cell 数决定，不随编辑次数增长；扩容只重绑旧几何，不重传它们。
pub(super) struct Frames {
    buffer: Option<wgpu::Buffer>,
    staging: Vec<u8>, // 一帧的容量；同时也是一个 bank 的长度。
    stride: usize,
    bank: usize,
    used: usize,
}

impl Frames {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        let alignment = device.limits().min_uniform_buffer_offset_alignment as usize;
        Self {
            buffer: None,
            staging: Vec::new(),
            stride: UNIFORM.next_multiple_of(alignment),
            bank: 0,
            used: 0,
        }
    }

    pub(super) fn reserve(&mut self, device: &wgpu::Device, cells: usize) -> Result<bool> {
        let capacity = cells
            .max(1)
            .checked_next_power_of_two()
            .and_then(|n| n.checked_mul(4))
            .and_then(|n| n.checked_mul(self.stride))
            .ok_or("MeshCell uniform capacity overflow")?;
        if capacity <= self.staging.len() {
            return Ok(false);
        }
        let total = (capacity as u64)
            .checked_mul(2)
            .ok_or("MeshCell uniform ring size overflow")?;
        if total > device.limits().max_buffer_size || total > u64::from(u32::MAX) {
            return Err("MeshCell uniform ring exceeds dynamic offset/device limit".into());
        }
        self.buffer = Some(device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("MeshCell two in-flight frame uniforms"),
            size: total,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
        self.staging.resize(capacity, 0);
        Ok(true)
    }

    pub(super) fn begin(&mut self) {
        self.bank ^= 1;
        self.used = 0;
    }

    pub(super) fn push(&mut self, uniform: &DrawUniform) -> u32 {
        let off = self.used;
        self.staging[off..off + UNIFORM].copy_from_slice(bytemuck::bytes_of(uniform));
        self.used += self.stride;
        (self.bank * self.staging.len() + off) as u32 // reserve 已校验动态偏移上界。
    }

    pub(super) fn flush(&self, queue: &wgpu::Queue) {
        if self.used != 0 {
            let end = self.used - self.stride + UNIFORM;
            queue.write_buffer(
                self.buffer.as_ref().expect("reserved uniforms"),
                (self.bank * self.staging.len()) as u64,
                &self.staging[..end],
            );
        }
    }

    fn binding(&self) -> wgpu::BindGroupEntry<'_> {
        wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: self.buffer.as_ref().expect("reserved uniforms"),
                offset: 0,
                size: NonZeroU64::new(UNIFORM as u64),
            }),
        }
    }
}

struct Bindings {
    rect: Option<wgpu::BindGroup>,
    template: Option<wgpu::BindGroup>,
}

pub(super) struct Cell {
    geometry: GpuEntityBuffers,
    bindings: Option<Bindings>,
    pub(super) bounds: Bounds, // 实体局部米，包含 Cell 原点。
    pub(super) origin: DVec3,
    pub(super) offsets: [Option<u32>; 4],
}

impl Cell {
    pub(super) fn upload(
        g: &OffscreenDevice,
        a: &MeshArtifact,
        local: Bounds,
        token: BuildToken,
    ) -> (Self, u64) {
        let geometry =
            GpuEntityBuffers::build(&g.device, &g.queue, &a.rects, &a.template, &a.keys, token);
        // build 对这四个 buffer 精确按载荷长度创建并写入非空流；不计 allocator 对齐/UBO。
        let bytes = geometry.rect_buffer.size()
            + geometry.key_table_buffer.size()
            + geometry.template_vbo.size()
            + geometry.template_ibo.size();
        let origin = a.cell.origin_meters();
        let bounds = Bounds {
            min: origin + local.min,
            max: origin + local.max,
        };
        (
            Self {
                geometry,
                bindings: None,
                bounds,
                origin,
                offsets: [None; 4],
            },
            bytes,
        )
    }

    pub(super) fn rect_count(&self) -> u32 {
        self.geometry.rect_count
    }
    pub(super) fn template_index_count(&self) -> u32 {
        self.geometry.template_index_count
    }

    pub(super) fn ensure_bindings(
        &mut self,
        device: &wgpu::Device,
        pipelines: &Pipelines,
        frames: &Frames,
        rebind: bool,
    ) {
        if !rebind && self.bindings.is_some() {
            return;
        }
        let g = &self.geometry;
        let rect = (g.rect_count != 0).then(|| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("MeshCell rect direct group"),
                layout: &pipelines.rect.bindings,
                entries: &[
                    frames.binding(),
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: g.rect_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: g.key_table_buffer.as_entire_binding(),
                    },
                ],
            })
        });
        let template = (g.template_index_count != 0).then(|| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("MeshCell template group"),
                layout: &pipelines.template.bindings,
                entries: &[
                    frames.binding(),
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: g.key_table_buffer.as_entire_binding(),
                    },
                ],
            })
        });
        self.bindings = Some(Bindings { rect, template });
    }

    pub(super) fn draw<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        stream: Stream,
        v: usize,
    ) -> u32 {
        let Some(off) = self.offsets[v] else {
            return 0;
        };
        let groups = self.bindings.as_ref().expect("MeshCell bindings ready");
        match stream {
            Stream::Rect => {
                let Some(group) = &groups.rect else {
                    return 0;
                };
                pass.set_bind_group(0, group, &[off]);
                pass.draw(0..6, 0..self.geometry.rect_count);
            }
            Stream::Template => {
                let Some(group) = &groups.template else {
                    return 0;
                };
                pass.set_bind_group(0, group, &[off]);
                pass.set_vertex_buffer(0, self.geometry.template_vbo.slice(..));
                pass.set_index_buffer(
                    self.geometry.template_ibo.slice(..),
                    wgpu::IndexFormat::Uint32,
                );
                pass.draw_indexed(0..self.geometry.template_index_count, 0, 0..1);
            }
        }
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_vertex_modules_with_bench_passes_validate() {
        for code in [RECT, TEMPLATE] {
            let module = naga::front::wgsl::parse_str(code).unwrap();
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::default(),
            )
            .validate(&module)
            .unwrap();
        }
    }
}

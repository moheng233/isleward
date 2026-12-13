//! Temporary, depth-tested overlay. No real geometry page or depth write.
use super::{Camera, RigidPose, placement};
use glam::{DMat4, DVec3};
use voxel_render::gpu::GBuffer;

const CAPACITY: usize = placement::fleet::COUNT;

pub(super) struct Hologram {
    pipeline: wgpu::RenderPipeline,
    instances: wgpu::Buffer,
    bytes: Vec<u8>,
    bind: wgpu::BindGroup,
}

impl Hologram {
    pub fn new(device: &wgpu::Device) -> Self {
        let label = Some("GS0 placement preview");
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label,
            source: wgpu::ShaderSource::Wgsl(include_str!("hologram.wgsl").into()),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label,
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: super::super::capture::FORMAT,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let instances = device.create_buffer(&wgpu::BufferDescriptor {
            label,
            size: CAPACITY as u64 * 80,
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: instances.as_entire_binding(),
            }],
        });
        Self {
            pipeline,
            instances,
            bytes: Vec::with_capacity(CAPACITY * 80),
            bind,
        }
    }

    pub fn update<'a>(
        &mut self,
        queue: &wgpu::Queue,
        camera: &Camera,
        tick: u64,
        patches: impl IntoIterator<Item = (RigidPose, placement::Patch, Option<&'a placement::Order>)>,
    ) {
        self.bytes.clear();
        let vp = camera.view_projection().unwrap();
        for (pose, patch, order) in patches {
            let animation = order.and_then(|o| o.animation(tick));
            let (min, size) = if let Some(a) = &animation {
                (a.min, (a.max - a.min).as_dvec3() + DVec3::ONE)
            } else {
                // Only an overdue synchronization marker has no live transaction.
                (
                    patch.min,
                    DVec3::new(patch.side as f64, patch.side as f64, 1.),
                )
            };
            let local = min.as_dvec3() / 8.0 - pose.inverse_point(camera.position);
            let clip = vp
                * DMat4::from_quat(pose.rotation())
                * DMat4::from_translation(local)
                * DMat4::from_scale(size / 8.0);
            let phase = animation.map_or([1.0, 0.0, 0.0, 0.0], |a| {
                let mode = match a.action {
                    placement::Action::Place => 0.0,
                    placement::Action::Dismantle => 1.0,
                    placement::Action::Destroy => 2.0,
                };
                [a.progress, mode, a.flash, 0.0]
            });
            for f in clip.as_mat4().to_cols_array().into_iter().chain(phase) {
                self.bytes.extend_from_slice(&f.to_ne_bytes());
            }
        }
        if !self.bytes.is_empty() {
            assert!(self.len() <= CAPACITY);
            queue.write_buffer(&self.instances, 0, &self.bytes);
        }
    }

    pub fn len(&self) -> usize {
        self.bytes.len() / 80
    }

    pub fn draw(&self, encoder: &mut wgpu::CommandEncoder, g: &GBuffer, view: &wgpu::TextureView) {
        if self.bytes.is_empty() {
            return;
        }
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("placement: read-only scene depth"),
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
            timestamp_writes: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind, &[]);
        pass.draw(0..36, 0..self.len() as u32);
    }
}

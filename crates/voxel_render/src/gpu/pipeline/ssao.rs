//! Half-resolution, frame-local ambient occlusion. No history or geometry inputs.
use super::*;

#[cfg(all(test, not(target_family = "wasm")))]
mod tests;

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

pub(super) struct Ssao {
    half: wgpu::TextureView,
    estimate: Resolve,
}

impl Ssao {
    pub fn new(d: &wgpu::Device, target: &GBuffer, camera: &wgpu::Buffer) -> Self {
        let pipeline = Resolve::fullscreen(d, FORMAT, "SSAO", include_str!("ssao.wgsl"));
        let (half, bind) = attachments(d, target, camera, &pipeline);
        Self {
            half,
            estimate: Resolve { pipeline, bind },
        }
    }

    pub fn resize(&mut self, d: &wgpu::Device, target: &GBuffer, camera: &wgpu::Buffer) {
        (self.half, self.estimate.bind) = attachments(d, target, camera, &self.estimate.pipeline);
    }

    /// R = occlusion, GBA = world normal scaled by positive eye depth.
    pub fn output(&self) -> &wgpu::TextureView {
        &self.half
    }

    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder, gpu: &mut GpuBatch) {
        self.estimate
            .draw_with_timestamp_writes(encoder, &self.half, gpu.render(Pass::Ssao));
    }
}

fn attachments(
    d: &wgpu::Device,
    target: &GBuffer,
    camera: &wgpu::Buffer,
    estimate: &wgpu::RenderPipeline,
) -> (wgpu::TextureView, wgpu::BindGroup) {
    let size = target.size();
    let half = d
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("SSAO + bilateral guide"),
            size: wgpu::Extent3d {
                width: size.width.div_ceil(2),
                height: size.height.div_ceil(2),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            texture_binding_view_dimension: None,
            view_formats: &[],
        })
        .create_view(&Default::default());
    let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("SSAO inputs"),
        layout: &estimate.get_bind_group_layout(0),
        entries: &[
            texture(1, &target.color_views()[1]),
            texture(2, target.depth_view()),
            wgpu::BindGroupEntry {
                binding: 3,
                resource: camera.as_entire_binding(),
            },
        ],
    });
    (half, bind)
}

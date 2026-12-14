//! Half-resolution, frame-local ambient occlusion. No history or geometry inputs.
use super::*;

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

pub(super) struct Ssao {
    camera: wgpu::Buffer,
    half: wgpu::TextureView,
    estimate: Resolve,
    lighting: Resolve,
}

impl Ssao {
    pub fn new(d: &wgpu::Device, format: wgpu::TextureFormat, target: &GBuffer) -> Self {
        let camera = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("SSAO inverse projection-view"),
            size: 64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let estimate = Resolve::fullscreen(d, FORMAT, "SSAO", include_str!("ssao.wgsl"));
        let lighting = Resolve::lighting(d, format, include_str!("ambient.wgsl"));
        let (half, a, b) = attachments(d, target, &camera, &estimate, &lighting);
        Self {
            camera,
            half,
            estimate: Resolve {
                pipeline: estimate,
                bind: a,
            },
            lighting: Resolve {
                pipeline: lighting,
                bind: b,
            },
        }
    }

    pub fn resize(&mut self, d: &wgpu::Device, target: &GBuffer) {
        (self.half, self.estimate.bind, self.lighting.bind) = attachments(
            d,
            target,
            &self.camera,
            &self.estimate.pipeline,
            &self.lighting.pipeline,
        );
    }

    pub fn draw(
        &self,
        q: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        output: &wgpu::TextureView,
        projection: glam::DMat4,
        end: Option<wgpu::RenderPassTimestampWrites<'_>>,
        gpu: &mut bootstarp_render::profile::GpuBatch,
    ) {
        use bootstarp_render::profile::Pass;
        let inverse = projection.inverse().as_mat4();
        let bytes = inverse.to_cols_array().map(f32::to_ne_bytes);
        q.write_buffer(&self.camera, 0, bytes.as_flattened());
        self.estimate
            .draw_with_timestamp_writes(encoder, &self.half, gpu.render(Pass::Ssao));
        self.lighting.draw_with_timestamp_writes(
            encoder,
            output,
            end.or_else(|| gpu.render(Pass::Lighting)),
        );
    }
}

fn attachments(
    d: &wgpu::Device,
    target: &GBuffer,
    camera: &wgpu::Buffer,
    estimate: &wgpu::RenderPipeline,
    lighting: &wgpu::RenderPipeline,
) -> (wgpu::TextureView, wgpu::BindGroup, wgpu::BindGroup) {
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
    let [color, normal, _] = target.color_views();
    let view = |binding, v| wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::TextureView(v),
    };
    let uniform = || wgpu::BindGroupEntry {
        binding: 3,
        resource: camera.as_entire_binding(),
    };
    let a = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("SSAO inputs"),
        layout: &estimate.get_bind_group_layout(0),
        entries: &[view(1, normal), view(2, target.depth_view()), uniform()],
    });
    let b = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Bilateral resolve"),
        layout: &lighting.get_bind_group_layout(0),
        entries: &[
            view(0, color),
            view(1, normal),
            view(2, target.depth_view()),
            uniform(),
            view(4, &half),
        ],
    });
    (half, a, b)
}

//! The workshop view: reverse-Z geometry, optional half-resolution AO, then lighting.
//! Allocate one per output extent/format; overlays run afterwards with the same depth.
use super::{GBuffer, compiled::GpuScene};
use bootstarp_render::profile::{GpuBatch, Pass};
mod ssao;

pub struct VoxelView {
    target: GBuffer,
    resolve: Resolve,
    ao: ssao::Ssao,
    pub ao_enabled: bool,
}

/// Calibrated telemetry may own the first and last pass instead of Tracy.
#[derive(Default)]
pub struct ViewTiming<'a> {
    pub begin: Option<wgpu::RenderPassTimestampWrites<'a>>,
    pub end: Option<wgpu::RenderPassTimestampWrites<'a>>,
}

impl VoxelView {
    pub const DEFAULT_SSAO: bool = true;

    pub fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> Self {
        let target = GBuffer::with_sampled_depth(device, width, height);
        Self {
            resolve: Resolve::new(device, format, &target),
            ao: ssao::Ssao::new(device, format, &target),
            target,
            ao_enabled: Self::DEFAULT_SSAO,
        }
    }
    pub fn gbuffer(&self) -> &GBuffer {
        &self.target
    }
    pub fn resize(&mut self, d: &wgpu::Device, width: u32, height: u32) {
        let old = self.target.size();
        if old.width == width && old.height == height {
            return;
        }
        self.target.resize(d, width, height);
        self.ao.resize(d, &self.target);
        self.resolve.bind = Resolve::bind(d, &self.resolve.pipeline, &self.target);
    }
    /// Pass exactly the camera-relative matrix used for scene preparation.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &self,
        scene: &GpuScene,
        projection: glam::DMat4,
        q: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        output: &wgpu::TextureView,
        gpu: &mut GpuBatch,
        timing: ViewTiming<'_>,
    ) {
        bootstarp_render::profile_plot!("SSAO enabled", u8::from(self.ao_enabled));
        scene.draw_with_timestamps(
            encoder,
            &self.target,
            timing.begin.or_else(|| gpu.render(Pass::GBuffer)),
        );
        if self.ao_enabled {
            self.ao
                .draw(q, encoder, output, projection, timing.end, gpu);
        } else {
            self.resolve.draw_with_timestamp_writes(
                encoder,
                output,
                timing.end.or_else(|| gpu.render(Pass::Resolve)),
            );
        }
    }
}

#[cfg(test)]
mod tests;

struct Resolve {
    pipeline: wgpu::RenderPipeline,
    bind: wgpu::BindGroup,
}

impl Resolve {
    fn new(device: &wgpu::Device, format: wgpu::TextureFormat, target: &GBuffer) -> Self {
        let pipeline = Self::lighting(
            device,
            format,
            "fn ambient(p: vec2i, n: vec3f) -> f32 { return 0.42; }",
        );
        let bind = Self::bind(device, &pipeline, target);
        Self { pipeline, bind }
    }

    fn lighting(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        ambient: &str,
    ) -> wgpu::RenderPipeline {
        let lighting = r#"
@group(0) @binding(0) var albedo: texture_2d<f32>;
@group(0) @binding(1) var normals: texture_2d<f32>;
fn palette(material: u32, fallback: vec3f) -> vec3f {
    switch material {
        case 20u: { return vec3f(0.19, 0.43, 0.13); }
        case 21u: { return vec3f(0.31, 0.36, 0.40); }
        case 22u: { return vec3f(0.27, 0.16, 0.08); }
        case 23u: { return vec3f(0.17, 0.22, 0.26); }
        case 24u: { return vec3f(0.85, 0.17, 0.09); }
        case 25u: { return vec3f(0.06, 0.41, 0.61); }
        case 26u: { return vec3f(0.90, 0.65, 0.07); }
        case 27u: { return vec3f(0.67, 0.75, 0.77); }
        case 28u: { return vec3f(0.96, 0.85, 0.30); }
        case 29u: { return vec3f(0.07, 0.28, 0.11); }
        case 30u: { return vec3f(0.08, 0.60, 0.73); }
        case 31u: { return vec3f(1.0, 0.45, 0.08); }
        case 32u: { return vec3f(0.52, 0.62, 0.67); }
        default: { return fallback; }
    }
}
@fragment fn fs_main(@builtin(position) pixel: vec4f) -> @location(0) vec4f {
    let coordinate = vec2i(pixel.xy);
    let sample = textureLoad(albedo, coordinate, 0);
    let normal = textureLoad(normals, coordinate, 0).xyz;
    if dot(normal, normal) < 0.1 {
        if any(sample.rgb != vec3f(0.0)) {
            return vec4f(sample.rgb, 1.0);
        }
        let height = pixel.y / f32(textureDimensions(albedo).y);
        return vec4f(mix(vec3f(0.22, 0.48, 0.67), vec3f(0.75, 0.86, 0.87), height), 1.0);
    }
    let material = u32(round(sample.a * 255.0));
    let color = palette(material, sample.rgb);
    let n = normalize(normal);
    let light = ambient(coordinate, n) + 0.58 * max(dot(n, normalize(vec3f(-0.4, -0.6, 1.0))), 0.0);
    return vec4f(color * light, 1.0);
}
"#;
        Self::fullscreen(
            device,
            format,
            "Voxel lighting",
            &[lighting, ambient].concat(),
        )
    }

    fn fullscreen(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        label: &str,
        fragment: &str,
    ) -> wgpu::RenderPipeline {
        let vertex = r#"
@vertex fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    let corner = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
    return vec4f(corner * 2.0 - 1.0, 0.0, 1.0);
}
"#;
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl([vertex, fragment].concat().into()),
        });
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        })
    }
    fn bind(
        device: &wgpu::Device,
        pipeline: &wgpu::RenderPipeline,
        target: &GBuffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Voxel lighting"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(target.color_views()[0]),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(target.color_views()[1]),
                },
            ],
        })
    }
    fn draw_with_timestamp_writes(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        output: &wgpu::TextureView,
        timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Fullscreen pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: output,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            occlusion_query_set: None,
            timestamp_writes,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind, &[]);
        pass.draw(0..3, 0..1);
    }
}

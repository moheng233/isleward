//! Reverse-Z geometry, optional half-resolution AO, lighting and AA.
//! Allocate one per output extent/format; overlays run afterwards with the same depth.
use crate::{GBuffer, GeometryPass};
use bootstarp_render::profile::{GpuBatch, Pass};
mod aa;
mod ssao;
pub use aa::AntiAliasing;

pub struct SceneView {
    target: GBuffer,
    inverse_view_projection: wgpu::Buffer,
    resolve: Resolve,
    lighting: Resolve,
    ao: ssao::Ssao,
    format: wgpu::TextureFormat,
    aa: Option<aa::Filter>,
    pub ao_enabled: bool,
}

/// Calibrated telemetry may own the first and last pass instead of Tracy.
#[derive(Default)]
pub struct ViewTiming<'a> {
    pub begin: Option<wgpu::RenderPassTimestampWrites<'a>>,
    pub end: Option<wgpu::RenderPassTimestampWrites<'a>>,
}

impl SceneView {
    pub const DEFAULT_SSAO: bool = true;

    pub fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> Self {
        Self::new_with_aa(device, format, width, height, AntiAliasing::default())
    }

    pub fn new_with_aa(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        mode: AntiAliasing,
    ) -> Self {
        let target = GBuffer::with_sampled_depth(device, width, height);
        let inverse_view_projection = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("View inverse projection-view"),
            size: 64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let ao = ssao::Ssao::new(device, &target, &inverse_view_projection);
        let pipeline = Resolve::lighting(device, format, include_str!("pipeline/ambient.wgsl"));
        let bind = Resolve::bind_lighting(
            device,
            &pipeline,
            &target,
            &inverse_view_projection,
            ao.output(),
        );
        Self {
            resolve: Resolve::new(device, format, &target),
            lighting: Resolve { pipeline, bind },
            inverse_view_projection,
            ao,
            format,
            aa: aa::Filter::new(device, format, target.size(), mode),
            target,
            ao_enabled: Self::DEFAULT_SSAO,
        }
    }
    pub fn gbuffer(&self) -> &GBuffer {
        &self.target
    }

    pub fn anti_aliasing(&self) -> AntiAliasing {
        self.aa.as_ref().map_or(AntiAliasing::Off, aa::Filter::mode)
    }

    pub fn set_anti_aliasing(&mut self, d: &wgpu::Device, mode: AntiAliasing) {
        if mode != self.anti_aliasing() {
            self.aa = aa::Filter::new(d, self.format, self.target.size(), mode);
        }
    }

    pub fn resize(&mut self, d: &wgpu::Device, width: u32, height: u32) {
        let old = self.target.size();
        if old.width == width && old.height == height {
            return;
        }
        self.target.resize(d, width, height);
        self.ao
            .resize(d, &self.target, &self.inverse_view_projection);
        self.lighting.bind = Resolve::bind_lighting(
            d,
            &self.lighting.pipeline,
            &self.target,
            &self.inverse_view_projection,
            self.ao.output(),
        );
        self.resolve.bind = Resolve::bind(d, &self.resolve.pipeline, &self.target);
        if let Some(aa) = &mut self.aa {
            aa.resize(d, self.target.size());
        }
    }
    /// Pass exactly the camera-relative matrix used for scene preparation.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &self,
        scene: &impl GeometryPass,
        projection: glam::DMat4,
        q: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        output: &wgpu::TextureView,
        gpu: &mut GpuBatch,
        timing: ViewTiming<'_>,
    ) {
        bootstarp_render::profile_plot!("SSAO enabled", u8::from(self.ao_enabled));
        scene.draw_geometry(
            encoder,
            &self.target,
            timing.begin.or_else(|| gpu.render(Pass::GBuffer)),
        );
        let (lighting, pass) = if self.ao_enabled {
            let inverse = projection.inverse().as_mat4();
            let bytes = inverse.to_cols_array().map(f32::to_ne_bytes);
            q.write_buffer(&self.inverse_view_projection, 0, bytes.as_flattened());
            self.ao.encode(encoder, gpu);
            (&self.lighting, Pass::Lighting)
        } else {
            (&self.resolve, Pass::Resolve)
        };
        let lit = self.aa.as_ref().map_or(output, |aa| &aa.scene);
        let mut end = timing.end;
        let transparent = scene.has_transparency();
        let timestamps = if transparent || self.aa.is_some() {
            gpu.render(pass)
        } else {
            end.take().or_else(|| gpu.render(pass))
        };
        lighting.draw_with_timestamp_writes(encoder, lit, timestamps);
        if transparent {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Transparent surfaces"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: lit,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: self.target.depth_view(),
                    depth_ops: None,
                    stencil_ops: None,
                }),
                timestamp_writes: if self.aa.is_none() { end.take() } else { None },
                ..Default::default()
            });
            scene.draw_transparency(&mut pass, self.format);
        }
        if let Some(aa) = &self.aa {
            aa.encode(encoder, output, gpu, end);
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
            "fn visibility(p: vec2i, n: vec3f) -> f32 { return 1.; }",
        );
        let bind = Self::bind(device, &pipeline, target);
        Self { pipeline, bind }
    }

    fn lighting(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        visibility: &str,
    ) -> wgpu::RenderPipeline {
        let lighting = r#"
@group(0) @binding(0) var albedo: texture_2d<f32>;
@group(0) @binding(1) var normals: texture_2d<f32>;
@fragment fn fs_main(@builtin(position) pixel: vec4f) -> @location(0) vec4f {
    let coordinate = vec2i(pixel.xy);
    let sample = textureLoad(albedo, coordinate, 0);
    let surface = textureLoad(normals, coordinate, 0);
    let normal = surface.xyz;
    if dot(normal, normal) < 0.1 {
        if any(sample.rgb != vec3f(0.0)) {
            return vec4f(sample.rgb, 1.0);
        }
        let height = pixel.y / f32(textureDimensions(albedo).y);
        return vec4f(mix(vec3f(0.14, 0.50, 0.81), vec3f(0.83, 0.94, 0.96), height), 1.0);
    }
    let n = normalize(normal);
    // Off-axis sky fill separates adjacent faces even on the unlit side.
    let ambient = vec3f(0.36, 0.40, 0.46) + dot(n, vec3f(0.04, -0.04, 0.105));
    let sun = max(dot(n, normalize(vec3f(-0.32, -0.65, 1.0))), 0.0);
    let sky = visibility(coordinate, n);
    let light = ambient * sky * sky + vec3f(0.65, 0.61, 0.53) * sun;
    return vec4f(mix(sample.rgb, vec3f(1.0), surface.w) * light, 1.0);
}
"#;
        Self::fullscreen(
            device,
            format,
            "Voxel lighting",
            &[lighting, visibility].concat(),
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
    fn bind_lighting(
        device: &wgpu::Device,
        pipeline: &wgpu::RenderPipeline,
        target: &GBuffer,
        camera: &wgpu::Buffer,
        ao: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        let colors = target.color_views();
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Voxel lighting with AO"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                texture(0, &colors[0]),
                texture(1, &colors[1]),
                texture(2, target.depth_view()),
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: camera.as_entire_binding(),
                },
                texture(4, ao),
            ],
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
                texture(0, &target.color_views()[0]),
                texture(1, &target.color_views()[1]),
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

fn texture(binding: u32, view: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::TextureView(view),
    }
}

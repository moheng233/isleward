use super::capture::{CaptureTarget, HEIGHT, WIDTH};

const BLIT_WGSL: &str = r#"
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var linear_sampler: sampler;

struct VertexOut {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
}

@vertex fn vs_main(@builtin(vertex_index) index: u32) -> VertexOut {
    let uv = vec2f(f32(index & 1u), f32(index >> 1u));
    return VertexOut(vec4f(uv * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), 0.0, 1.0), uv);
}

@fragment fn fs_srgb_view(input: VertexOut) -> @location(0) vec4f {
    return vec4f(textureSample(source, linear_sampler, input.uv).rgb, 1.0);
}

@fragment fn fs_unorm_view(input: VertexOut) -> @location(0) vec4f {
    let rgb = textureSample(source, linear_sampler, input.uv).rgb;
    let high = 1.055 * pow(rgb, vec3f(1.0 / 2.4)) - vec3f(0.055);
    let encoded = select(12.92 * rgb, high, rgb > vec3f(0.0031308));
    return vec4f(encoded, 1.0);
}
"#;

pub(super) struct SurfaceBlit {
    pipeline: wgpu::RenderPipeline,
    bind: wgpu::BindGroup,
}

impl SurfaceBlit {
    /// 对接 GraphicsContext 的 `SurfaceColorSpace::Auto` SDR 输出。
    pub(super) fn new(
        device: &wgpu::Device,
        target: &CaptureTarget,
        surface_format: wgpu::TextureFormat,
    ) -> Result<Self, String> {
        // Auto 在 FP16 surface 上可能选择线性 scRGB，而不是 sRGB；仅凭格式无法判定。
        if surface_format == wgpu::TextureFormat::Rgba16Float {
            return Err(
                "GS0.1 SDR blit does not assume a transfer function for an Auto FP16 surface"
                    .into(),
            );
        }
        // 源 sRGB view 在过滤前解码；sRGB attachment 写入时编码，其他 SDR view 手动编码。
        let entry_point = if surface_format.has_srgb_suffix() {
            "fs_srgb_view"
        } else {
            "fs_unorm_view"
        };
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("GS0.1 SDR letterbox blit"),
            source: wgpu::ShaderSource::Wgsl(BLIT_WGSL.into()),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("GS0.1 SDR letterbox blit"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("GS0.1 linear blit sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("GS0.1 fixed blit source"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(target.view()),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });
        Ok(Self { pipeline, bind })
    }

    pub(super) fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        surface_view: &wgpu::TextureView,
        width: u32,
        height: u32,
        timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        let Some([x, y, w, h]) = fitted_viewport(width, height) else {
            return;
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("GS0.1 SDR letterbox blit"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: surface_view,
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
        pass.set_viewport(x, y, w, h, 0.0, 1.0);
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind, &[]);
        pass.draw(0..4, 0..1);
    }
}

fn fitted_viewport(width: u32, height: u32) -> Option<[f32; 4]> {
    if width == 0 || height == 0 {
        return None;
    }
    let (width, height) = (f64::from(width), f64::from(height));
    let aspect = f64::from(WIDTH) / f64::from(HEIGHT);
    let w = width.min(height * aspect);
    let h = height.min(width / aspect);
    Some([
        ((width - w) * 0.5) as f32,
        ((height - h) * 0.5) as f32,
        w as f32,
        h as f32,
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn viewport_centers_without_stretching_in_both_axes() {
        assert_eq!(fitted_viewport(1280, 720), Some([0.0, 0.0, 1280.0, 720.0]));
        assert_eq!(fitted_viewport(1280, 800), Some([0.0, 40.0, 1280.0, 720.0]));
        assert_eq!(
            fitted_viewport(1920, 900),
            Some([160.0, 0.0, 1600.0, 900.0])
        );
        assert_eq!(fitted_viewport(0, 800), None);
        assert_eq!(fitted_viewport(1280, 0), None);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn blit_shader_validates_without_a_gpu() {
        use wgpu::naga;

        let shader = naga::front::wgsl::parse_str(BLIT_WGSL)
            .unwrap_or_else(|error| panic!("{}", error.emit_to_string(BLIT_WGSL)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&shader)
        .unwrap();
        let entries: Vec<_> = shader
            .entry_points
            .iter()
            .map(|entry| entry.name.as_str())
            .collect();
        assert_eq!(entries, ["vs_main", "fs_srgb_view", "fs_unorm_view"]);
    }
}

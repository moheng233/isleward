//! 诊断先验：单独的全屏 pass，把 CPU 提供的 D32 位平面写到调用方指定的深度附件。
//! 三种先验走相同管线；不采样源纹理，不绑定颜色或候选输出。Prime 不在候选 draw 的
//! GPU timestamp 区间；宿主另标出的 `diagnostic_prime_plus_draw` wall window 则包含逐帧 prime。

use wgpu::util::DeviceExt;

// 固定闸架的逐行、左上原点、无 padding 协议；宿主独立回读 target 比较所有位。
const WIDTH: u32 = 1152;
const HEIGHT: u32 = 768;
const ONE: u32 = 1.0_f32.to_bits();
const NEGATIVE_ZERO: u32 = (-0.0_f32).to_bits();

fn valid_depth(bits: u32) -> bool {
    bits <= ONE || bits == NEGATIVE_ZERO
}

/// Reverse-Z：零保持原位；其余合法深度向远处移动一个 f32，允许最小次正规数变成 +0。
pub fn predecessor_bits(bits: u32) -> u32 {
    assert!(valid_depth(bits), "depth outside [0,1]: {bits:08x}");
    if bits == 0 || bits == NEGATIVE_ZERO {
        bits
    } else {
        bits - 1
    }
}

const SHADER: &str = r#"
override row_width: u32;
@group(0) @binding(0) var<storage, read> plane: array<u32>;

@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    let corners = array<vec2f,3>(vec2f(-1.,-1.), vec2f(3.,-1.), vec2f(-1.,3.));
    return vec4f(corners[i], 0., 1.);
}
@fragment fn fs(@builtin(position) p: vec4f) -> @builtin(frag_depth) f32 {
    return bitcast<f32>(plane[u32(p.y)*row_width + u32(p.x)]);
}
"#;

pub struct Prime {
    pipeline: wgpu::RenderPipeline,
    group: wgpu::BindGroup,
}

impl Prime {
    pub fn new(device: &wgpu::Device, bits: &[u32]) -> Self {
        assert_eq!(bits.len(), (WIDTH * HEIGHT) as usize, "D32 plane size");
        assert!(bits.iter().copied().all(valid_depth), "invalid D32 plane");
        let plane = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("diagnostic prime: immutable D32 bits"),
            contents: bytemuck::cast_slice(bits),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("diagnostic prime: fullscreen bit copy"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("diagnostic prime: depth only, Always + Store"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                targets: &[],
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &[("row_width", f64::from(WIDTH))],
                    ..Default::default()
                },
            }),
            multiview_mask: None,
            cache: None,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("diagnostic prime: source bits only"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: plane.as_entire_binding(),
            }],
        });
        Self { pipeline, group }
    }

    pub fn encode(&self, enc: &mut wgpu::CommandEncoder, target: &wgpu::TextureView) {
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("diagnostic prime: outside measurement"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: target,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reverse_z_predecessor() {
        assert_eq!(predecessor_bits(0), 0);
        assert_eq!(predecessor_bits(NEGATIVE_ZERO), NEGATIVE_ZERO);
        for bits in [1, 2, f32::MIN_POSITIVE.to_bits(), 0.5_f32.to_bits(), ONE] {
            assert_eq!(predecessor_bits(bits), bits - 1);
        }
        for bits in [
            ONE + 1,
            (-1.0_f32).to_bits(),
            f32::INFINITY.to_bits(),
            f32::NAN.to_bits(),
        ] {
            assert!(!valid_depth(bits));
        }
    }

    #[test]
    fn prime_shader_validates_without_device() {
        let module = naga::front::wgsl::parse_str(SHADER)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(SHADER)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap();
    }
}

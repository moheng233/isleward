use super::{DebugDraw, Depth, Item, Shape, Stroke};
use crate::Camera;
use glam::{DMat4, DVec3, DVec4};

const STRIDE: usize = 5 * 16;

pub(crate) struct GpuRenderer {
    pipelines: [wgpu::RenderPipeline; 3],
    instances: wgpu::Buffer,
    bytes: Vec<u8>,
}

struct Projection {
    matrix: DMat4,
    origin: DVec3,
    pixel: [f32; 2],
}

impl Projection {
    fn clip(&self, p: DVec3) -> DVec4 {
        self.matrix * (p - self.origin).extend(1.)
    }

    fn encode(&self, item: &Item, bytes: &mut Vec<u8>) {
        let [dx, dy] = self.pixel;
        let (a, b, c, kind) = match item.shape {
            Shape::Triangle(a, b, c) => (self.clip(a), self.clip(b), self.clip(c), 0),
            Shape::Marker(p, kind) => {
                let p = self.clip(p);
                let margin = item.size + 1.;
                if p.w <= 0.
                    || p.z < 0.
                    || p.z > p.w
                    || p.x.abs() > p.w * (1. + (margin * dx) as f64)
                    || p.y.abs() > p.w * (1. + (margin * dy) as f64)
                {
                    return;
                }
                (p, p, p, kind as u8)
            }
            Shape::Stroke(a, b, style) => {
                let Some((a, b, cut)) =
                    clip_segment(self.clip(a), self.clip(b), self.pixel, item.size)
                else {
                    return;
                };
                let style = if cut && matches!(style, Stroke::Arrow) {
                    Stroke::Line
                } else {
                    style
                };
                (a, b, b, style as u8)
            }
        };
        for v in [
            a.as_vec4().to_array(),
            b.as_vec4().to_array(),
            c.as_vec4().to_array(),
            item.color,
            [kind as f32, item.size, dx, dy],
        ] {
            for f in v {
                bytes.extend_from_slice(&f.to_ne_bytes());
            }
        }
    }
}

// Homogeneous clipping must precede the perspective divide for constant-width strokes.
fn clip_segment(a: DVec4, b: DVec4, pixel: [f32; 2], width: f32) -> Option<(DVec4, DVec4, bool)> {
    let distances = |p: DVec4| {
        let x = p.w * (1. + (pixel[0] * (width * 3. + 2.)) as f64);
        let y = p.w * (1. + (pixel[1] * (width * 3. + 2.)) as f64);
        [p.z, p.w - p.z, x + p.x, x - p.x, y + p.y, y - p.y]
    };
    let (mut lo, mut hi) = (0_f64, 1_f64);
    for (start, end) in distances(a).into_iter().zip(distances(b)) {
        if start < 0. && end < 0. {
            return None;
        }
        if start < 0. {
            lo = lo.max(start / (start - end));
        }
        if end < 0. {
            hi = hi.min(start / (start - end));
        }
        if hi <= lo {
            return None;
        }
    }
    Some((a.lerp(b, lo), a.lerp(b, hi), hi < 1.))
}

impl GpuRenderer {
    pub(crate) fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let label = Some("World diagnostics");
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label,
            source: wgpu::ShaderSource::Wgsl(include_str!("draw.wgsl").into()),
        });
        let pipeline = |compare, entry| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label,
            layout: None,
            vertex: wgpu::VertexState {
                module: &module, entry_point: Some("vs"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: STRIDE as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x4,1 => Float32x4,2 => Float32x4,3 => Float32x4,4 => Float32x4],
                })],compilation_options: Default::default(),
            }, primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,depth_write_enabled: Some(false),depth_compare: Some(compare),stencil:Default::default(),bias:Default::default(),
            }), multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {module:&module,entry_point:Some(entry),compilation_options:Default::default(),targets:&[Some(wgpu::ColorTargetState {format,blend:Some(wgpu::BlendState::ALPHA_BLENDING),write_mask:wgpu::ColorWrites::ALL})]}),
            multiview_mask:None,cache:None,
        })
        };
        use wgpu::CompareFunction::{Always, GreaterEqual, Less};
        Self {
            pipelines: [
                pipeline(Less, "hidden"),
                pipeline(GreaterEqual, "visible"),
                pipeline(Always, "visible"),
            ],
            instances: device.create_buffer(&wgpu::BufferDescriptor {
                label,
                size: (DebugDraw::BUDGET * STRIDE) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            bytes: Vec::new(),
        }
    }

    pub(crate) fn draw(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        output: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        camera: &Camera,
        debug: &DebugDraw,
    ) {
        let Some(matrix) = camera.view_projection() else {
            return;
        };
        let projection = Projection {
            matrix,
            origin: camera.position,
            pixel: [2. / camera.width as f32, 2. / camera.height as f32],
        };
        self.bytes.clear();
        let mut end = [0; 3];
        for (count, mode) in end
            .iter_mut()
            .zip([Depth::XRay, Depth::Visible, Depth::Always])
        {
            for item in debug.items.iter().filter(|i| i.depth == mode) {
                projection.encode(item, &mut self.bytes);
            }
            *count = (self.bytes.len() / STRIDE) as u32;
        }
        if self.bytes.is_empty() {
            return;
        }
        queue.write_buffer(&self.instances, 0, &self.bytes);
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("World diagnostics"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: output,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth,
                depth_ops: None,
                stencil_ops: None,
            }),
            occlusion_query_set: None,
            timestamp_writes: None,
            multiview_mask: None,
        });
        pass.set_vertex_buffer(0, self.instances.slice(..));
        for (pipeline, range) in self
            .pipelines
            .iter()
            .zip([0..end[0], 0..end[1], end[1]..end[2]])
        {
            if !range.is_empty() {
                pass.set_pipeline(pipeline);
                pass.draw(0..6, range);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn clips_near_plane_before_expansion_and_rejects_invisible_strokes() {
        let mut camera = Camera::new(DVec3::ZERO);
        camera.position = DVec3::splat(1e9);
        camera.look_at(camera.position + DVec3::X);
        let project = |x, y| camera.view_projection().unwrap() * DVec4::new(x, y, 0., 1.);
        let clip = |a, b| clip_segment(a, b, [0.002, 0.002], 1.);
        let (a, b, cut) = clip(project(-1., 0.), project(1., 0.)).unwrap();
        assert!(a.w > 0. && (a.w - a.z).abs() < 1e-12 && b.w > a.w && !cut);
        assert!(clip(project(-2., 0.), project(-1., 0.)).is_none());
        assert!(clip(project(1., 3.), project(2., 8.)).is_none());
        assert!(clip(project(1., 0.), project(1., 4.)).unwrap().2);
    }
}

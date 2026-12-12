use crate::{Frontend, View, cli::Options, view::to_sun};
use bootstarp_render::OffscreenDevice;
use wgpu::TextureFormat as F;

pub struct Attachment {
    pub tex: wgpu::Texture,
    pub view: wgpu::TextureView,
}
impl Attachment {
    fn new(d: &wgpu::Device, w: u32, h: u32, fmt: F, layers: u32, label: &str) -> Self {
        let tex = d.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: layers,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: fmt,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = tex.create_view(&Default::default());
        Self { tex, view }
    }
}
pub struct Targets {
    pub a: Attachment,
    pub n: Attachment,
    pub z: Attachment,
    pub shadows: Attachment,
    pub lit: Attachment,
    levels: [wgpu::TextureView; 3],
    uniform: wgpu::Buffer,
    group: wgpu::BindGroup,
    blit: Option<wgpu::BindGroup>,
}
pub struct Lighting {
    pipe: wgpu::RenderPipeline,
    present: Option<wgpu::RenderPipeline>,
}
fn fullscreen(d: &wgpu::Device, src: &str, format: F, label: &str) -> wgpu::RenderPipeline {
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: None,
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &[Some(format.into())],
        }),
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    })
}
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    inv: [[f32; 4]; 4],
    lights: [[[f32; 4]; 4]; 3],
    eye: [f32; 4],
    forward: [f32; 4],
    sun: [f32; 4],
    splits: [f32; 4],
}

impl Lighting {
    pub fn new(d: &wgpu::Device, present: Option<F>) -> Self {
        Self {
            pipe: fullscreen(
                d,
                include_str!("lighting.wgsl"),
                F::Rgba8Unorm,
                "three-cascade lighting resolve",
            ),
            present: present.map(|f| {
                fullscreen(
                    d,
                    include_str!("present.wgsl"),
                    f,
                    "presentation only, not physical scanout",
                )
            }),
        }
    }
}
impl Targets {
    pub fn new(d: &wgpu::Device, o: &Options, l: &Lighting) -> Self {
        let a = Attachment::new(d, o.w, o.h, F::Rgba8Unorm, 1, "albedo + material");
        let n = Attachment::new(d, o.w, o.h, F::Rgba16Float, 1, "world normal + object");
        let z = Attachment::new(d, o.w, o.h, F::Depth32Float, 1, "opaque Reverse-Z");
        let shadows = Attachment::new(d, o.shadow, o.shadow, F::Depth32Float, 3, "CSM D32 array");
        let levels = std::array::from_fn(|i| {
            shadows.tex.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_array_layer: i as _,
                array_layer_count: Some(1),
                ..Default::default()
            })
        });
        let lit = Attachment::new(
            d,
            o.w,
            o.h,
            F::Rgba8Unorm,
            1,
            "linear shaded RGB, cascade/PCF witness in alpha",
        );
        let uniform = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("CSM transforms"),
            size: size_of::<Params>() as _,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: uniform.as_entire_binding(),
        }];
        for (i, v) in [&a.view, &n.view, &z.view, &shadows.view]
            .into_iter()
            .enumerate()
        {
            entries.push(wgpu::BindGroupEntry {
                binding: 1 + i as u32,
                resource: wgpu::BindingResource::TextureView(v),
            });
        }
        let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("current G-buffer and all current cascades"),
            layout: &l.pipe.get_bind_group_layout(0),
            entries: &entries,
        });
        let blit = l.present.as_ref().map(|pipe| {
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("same-frame lit source"),
                layout: &pipe.get_bind_group_layout(0),
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&lit.view),
                }],
            })
        });
        Self {
            a,
            n,
            z,
            shadows,
            lit,
            levels,
            uniform,
            group,
            blit,
        }
    }
    pub fn write(&self, g: &OffscreenDevice, v: &[View; 4], splits: [f32; 3]) {
        let p = Params {
            inv: v[0].vp.inverse().as_mat4().to_cols_array_2d(),
            lights: std::array::from_fn(|i| v[i + 1].vp.as_mat4().to_cols_array_2d()),
            eye: v[0].eye.as_vec3().extend(0.).to_array(),
            forward: v[0].forward.as_vec3().extend(0.).to_array(),
            sun: to_sun().as_vec3().extend(0.).to_array(),
            splits: [splits[0], splits[1], splits[2], 0.],
        };
        g.queue
            .write_buffer(&self.uniform, 0, bytemuck::bytes_of(&p));
    }
    pub fn geometry(&self, e: &mut wgpu::CommandEncoder, f: &dyn Frontend, v: usize) -> u32 {
        let z = if v == 0 {
            &self.z.view
        } else {
            &self.levels[v - 1]
        };
        let colors = [color(&self.a.view), color(&self.n.view)];
        let mut p = e.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(["primary G-buffer", "CSM near", "CSM mid", "CSM far"][v]),
            color_attachments: if v == 0 { &colors } else { &[] },
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: z,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        f.draw(&mut p, v)
    }
    pub fn resolve(&self, e: &mut wgpu::CommandEncoder, l: &Lighting) {
        pass(e, &self.lit.view, &l.pipe, &self.group);
    }
    pub fn blit(&self, e: &mut wgpu::CommandEncoder, l: &Lighting, out: &wgpu::TextureView) {
        pass(
            e,
            out,
            l.present.as_ref().unwrap(),
            self.blit.as_ref().unwrap(),
        );
    }
}
fn color(v: &wgpu::TextureView) -> Option<wgpu::RenderPassColorAttachment<'_>> {
    Some(wgpu::RenderPassColorAttachment {
        view: v,
        depth_slice: None,
        resolve_target: None,
        ops: wgpu::Operations {
            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
            store: wgpu::StoreOp::Store,
        },
    })
}
fn pass(
    e: &mut wgpu::CommandEncoder,
    v: &wgpu::TextureView,
    pipe: &wgpu::RenderPipeline,
    group: &wgpu::BindGroup,
) {
    let mut p = e.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("full screen"),
        color_attachments: &[color(v)],
        ..Default::default()
    });
    p.set_pipeline(pipe);
    p.set_bind_group(0, group, &[]);
    p.draw(0..3, 0..1);
}

#[cfg(test)]
mod tests {
    #[test]
    fn shader_validation() {
        for s in [include_str!("lighting.wgsl"), include_str!("present.wgsl")] {
            let m = naga::front::wgsl::parse_str(s)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(s)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&m)
            .unwrap();
        }
    }
}

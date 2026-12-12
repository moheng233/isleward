//! 所有实验均用原生 28B/px 附件，保留真实 tight-mask 轨迹。只有 fixed 组改 D32 语义。
use super::{
    Result, WGSL,
    check::{self, Pixels},
    fixture, gate_verify,
    geometry::Geometry,
    mask, shader, tight, timer,
};
use bootstarp_render::OffscreenDevice;
use voxel::ModelVersion;
use voxel_render::{gpu::tree64 as product, scene::BuildConfig};
use wgpu::util::DeviceExt;
pub type Target = product::DiagnosticTarget;
pub fn target(g: &OffscreenDevice) -> Result<Target> {
    Target::new(&g.device, fixture::W, fixture::H).map_err(|e| format!("target: {e:?}").into())
}
pub fn native(g: &OffscreenDevice, source: &ModelVersion, open: bool) -> Result<Pixels> {
    let image = product::TreeImage::compile(source, &BuildConfig::default(), fixture::CAP)
        .map_err(|e| format!("native compile: {e:?}"))?;
    assert_eq!(image.stats().revision, source.version());
    let mut arena = product::TreeArena::new(&g.device, fixture::CAP)
        .map_err(|e| format!("native arena: {e:?}"))?;
    let resident = arena
        .upload(&g.queue, &image)
        .map_err(|e| format!("native upload: {e:?}"))?;
    let sub = g
        .queue
        .submit([])
        .ok_or("native upload submission failed")?;
    timer::wait(g, sub)?;
    let t = target(g)?;
    let mut e = g.device.create_command_encoder(&Default::default());
    product::TreeDraw::new(&g.device)
        .encode(&g.device, &mut e, &resident, &fixture::tree_view(), &t)
        .map_err(|e| format!("native TreeDraw: {e:?}"))?;
    let sub = g
        .queue
        .submit([e.finish()])
        .ok_or("early-Z reference submission failed")?;
    timer::wait(g, sub)?;
    let [id, _, z] = t.textures();
    gate_verify::check(g, id, z, false, open)?;
    check::pixels(g, &t)
}

pub fn code(mode: &str, early: bool) -> String {
    let original = tight::shader(&mask::shader(WGSL));
    let text = shader::build(mode, &original);
    if mode == "base" {
        assert_eq!(text, original);
    }
    const FORCE: &str = "@early_depth_test(force)";
    if mode.starts_with("fixed-") {
        assert_eq!(text.matches(FORCE).count(), 1);
        if !early {
            return text.replacen(FORCE, "", 1);
        }
    } else {
        assert!(!text.contains(FORCE));
    }
    text
}

pub struct Scene<'a> {
    g: &'a Geometry,
    p: wgpu::RenderPipeline,
    mask: wgpu::Buffer,
    pub audit: Option<wgpu::Buffer>,
    load: bool,
    fixed: bool,
}
impl<'a> Scene<'a> {
    pub fn new(
        gpu: &OffscreenDevice,
        geo: &'a Geometry,
        mode: &str,
        truth: &Pixels,
    ) -> Result<Self> {
        let early = gpu
            .device
            .features()
            .contains(wgpu::Features::SHADER_EARLY_DEPTH_TEST);
        if mode.ends_with("-less") && !early {
            return Err("cannot create DepthLess pipeline without device feature".into());
        }
        let d = &gpu.device;
        let fixed = mode.starts_with("fixed-");
        let audited = mode.starts_with("audit-");
        let aux = geo.aux(mode, truth)?;
        let mask = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("frozen face mask with only necessary oracle tails"),
            usage: wgpu::BufferUsages::STORAGE,
            contents: bytemuck::cast_slice(&aux),
        });
        let audit = audited.then(|| {
            d.create_buffer(&wgpu::BufferDescriptor {
                label: Some("early depth unannotated audit counters"),
                size: (shader::WORDS * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        });
        println!(
            "bindings mode={mode} order={} face_and_tail_bytes={} counter_bytes={} oracle_storage_only={} tail_source=native_frame",
            geo.order.name(),
            aux.len() * 4,
            audit.as_ref().map_or(0, |b| b.size()),
            mode.starts_with("sw-") || fixed || audited
        );
        let p = pipeline(d, &code(mode, early), audited, fixed, mode);
        Ok(Self {
            g: geo,
            p,
            mask,
            audit,
            load: mode.starts_with("load-"),
            fixed,
        })
    }
    pub fn encode(
        &self,
        g: &OffscreenDevice,
        e: &mut wgpu::CommandEncoder,
        t: &Target,
    ) -> Result<()> {
        let bg = self.g.bind(g, &self.p, &self.mask, self.audit.as_ref())?;
        let [id, n, z] = t.textures().map(|v| v.create_view(&Default::default()));
        let colors = [&id, &n].map(|view| {
            Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })
        });
        // depth_ops=None 是 wgpu 的只读 depth aspect；零/真值/1 由前一独立 prime pass 写入。
        let depth_ops = (!self.fixed).then_some(wgpu::Operations {
            load: if self.load {
                wgpu::LoadOp::Load
            } else {
                wgpu::LoadOp::Clear(0.)
            },
            store: wgpu::StoreOp::Store,
        });
        let mut pass = e.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("early-Z tight-mask producer"),
            color_attachments: &colors,
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &z,
                depth_ops,
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.p);
        pass.set_bind_group(0, &bg, &[]);
        pass.draw(0..36, 0..self.g.count);
        Ok(())
    }
}

fn pipeline(
    d: &wgpu::Device,
    text: &str,
    audit: bool,
    fixed: bool,
    mode: &str,
) -> wgpu::RenderPipeline {
    use wgpu::{ShaderStages as S, TextureFormat as F};
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(mode),
        source: wgpu::ShaderSource::Wgsl(text.into()),
    });
    let bindings: [_; 6] = std::array::from_fn(|i| wgpu::BindGroupLayoutEntry {
        binding: i as u32,
        visibility: match i {
            0 | 1 => S::VERTEX_FRAGMENT,
            3 => S::VERTEX,
            _ => S::FRAGMENT,
        },
        ty: wgpu::BindingType::Buffer {
            ty: if i == 0 {
                wgpu::BufferBindingType::Uniform
            } else {
                wgpu::BufferBindingType::Storage { read_only: i != 5 }
            },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    });
    let bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("tight-mask and optional audit"),
        entries: &bindings[..if audit { 6 } else { 5 }],
    });
    let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("early-Z explicit layout"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let targets = [F::Rgba32Sint, F::Rgba16Float].map(|format| {
        Some(wgpu::ColorTargetState {
            format,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        })
    });
    d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(mode),
        layout: Some(&pl),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState {
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: F::Depth32Float,
            depth_write_enabled: Some(!fixed),
            depth_compare: Some(if fixed {
                wgpu::CompareFunction::GreaterEqual
            } else {
                wgpu::CompareFunction::Greater
            }),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &targets,
        }),
        multiview_mask: None,
        cache: None,
    })
}

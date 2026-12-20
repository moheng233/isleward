use super::{Assets, Layout, instance, tree};
use isleward_logic::part::{ResolvedPlacement, TreeConfig};
use part_render::{Instance, Instances, Mesh, PieceEncoding, PreviewPipeline};
use render_view::GBuffer;

pub(crate) struct GhostSource<'a> {
    mesh: &'a Mesh,
    encoding: Option<PieceEncoding>,
    key: InstanceKey,
}

impl Assets {
    pub fn ghost_source(&self, placement: &ResolvedPlacement) -> Option<GhostSource<'_>> {
        let kind = placement.kind();
        let asset = &self.meshes[*self.names.get(kind.name())?];
        if !asset.definition.same_definition(kind) {
            return None;
        }
        let encoding = match asset.layout {
            Layout::Rigid { .. } => None,
            Layout::Tree(encoding) => Some(encoding),
        };
        Some(GhostSource {
            mesh: &asset.levels.first()?.mesh,
            encoding,
            key: InstanceKey {
                data: instance(placement.origin_vertex(), placement.orientation()),
                tree: placement.tree_config(),
            },
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct InstanceKey {
    pub data: Instance,
    pub tree: Option<TreeConfig>,
}

struct Model {
    pipeline: PreviewPipeline,
    encoding: Option<PieceEncoding>,
    cached: Option<(InstanceKey, Option<Instances>)>,
}

impl Model {
    fn prepare(
        &mut self,
        device: &wgpu::Device,
        key: InstanceKey,
    ) -> Option<(&PreviewPipeline, &Instances)> {
        if self.cached.as_ref().is_none_or(|(old, _)| *old != key) {
            let instances = self.upload(device, &key);
            self.cached = Some((key, instances));
        }
        Some((&self.pipeline, self.cached.as_ref()?.1.as_ref()?))
    }

    fn upload(&self, device: &wgpu::Device, key: &InstanceKey) -> Option<Instances> {
        let mut pieces = Vec::new();
        let palette = if let Some(config) = key.tree {
            tree::append(config, &mut pieces).ok()?;
            Some((tree::PIECES as u32, pieces.as_slice()))
        } else {
            None
        };
        self.pipeline.instances(device, &key.data, palette).ok()
    }
}

struct Targets {
    color: wgpu::TextureView,
    depth: wgpu::TextureView,
    scene_depth: wgpu::TextureView,
    composite: wgpu::BindGroup,
}

impl Targets {
    fn new(device: &wgpu::Device, gbuffer: &GBuffer, pipeline: &wgpu::RenderPipeline) -> Self {
        let size = gbuffer.size();
        let make_target = |label, format| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                })
                .create_view(&Default::default())
        };
        let color = make_target("Part preview color", PreviewPipeline::COLOR_FORMAT);
        let depth = make_target("Part preview depth", PreviewPipeline::DEPTH_FORMAT);
        let scene_depth = gbuffer.depth_view().clone();
        let composite = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Part preview composite inputs"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                texture(0, &color),
                texture(1, &depth),
                texture(2, &scene_depth),
            ],
        });
        Self {
            color,
            depth,
            scene_depth,
            composite,
        }
    }
}

pub(crate) struct GhostView {
    composite: wgpu::RenderPipeline,
    parent_layout: wgpu::BindGroupLayout,
    models: Vec<Model>,
    targets: Option<Targets>,
}

impl GhostView {
    pub fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        parent_layout: &wgpu::BindGroupLayout,
    ) -> Self {
        Self {
            composite: composite_pipeline(device, format),
            parent_layout: parent_layout.clone(),
            models: Vec::new(),
            targets: None,
        }
    }

    pub fn release_targets(&mut self) {
        self.targets = None;
    }

    fn prepare_model(
        &mut self,
        device: &wgpu::Device,
        source: &GhostSource<'_>,
    ) -> Option<(&PreviewPipeline, &Instances)> {
        let slot = self
            .models
            .iter()
            .position(|m| m.encoding == source.encoding);
        let model = if let Some(i) = slot {
            &mut self.models[i]
        } else {
            let pipeline = PreviewPipeline::new(device, &self.parent_layout, source.encoding)?;
            self.models.push(Model {
                pipeline,
                encoding: source.encoding,
                cached: None,
            });
            self.models.last_mut().unwrap()
        };
        model.prepare(device, source.key)
    }

    pub fn encode_geometry(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        gbuffer: &GBuffer,
        cursor: Option<(&wgpu::BindGroup, GhostSource<'_>)>,
        draw_scans: impl FnOnce(&mut wgpu::RenderPass<'_>),
    ) {
        if self
            .targets
            .as_ref()
            .is_none_or(|t| &t.scene_depth != gbuffer.depth_view())
        {
            self.targets = Some(Targets::new(device, gbuffer, &self.composite));
        }
        let targets = self.targets.as_ref().unwrap();
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Part preview geometry"),
                color_attachments: &[Some(color_attachment(
                    &targets.color,
                    wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                ))],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            draw_scans(&mut pass);
            if let Some((parent, source)) = cursor
                && let Some((pipeline, instances)) = self.prepare_model(device, &source)
            {
                pipeline.draw(&mut pass, parent, source.mesh, instances);
            }
        }
    }

    pub fn composite(&self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_pipeline(&self.composite);
        pass.set_bind_group(0, &self.targets.as_ref().unwrap().composite, &[]);
        pass.draw(0..3, 0..1);
    }
}

fn color_attachment(
    view: &wgpu::TextureView,
    load: wgpu::LoadOp<wgpu::Color>,
) -> wgpu::RenderPassColorAttachment<'_> {
    wgpu::RenderPassColorAttachment {
        view,
        depth_slice: None,
        resolve_target: None,
        ops: wgpu::Operations {
            load,
            store: wgpu::StoreOp::Store,
        },
    }
}

fn texture(binding: u32, view: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::TextureView(view),
    }
}

fn composite_pipeline(device: &wgpu::Device, format: wgpu::TextureFormat) -> wgpu::RenderPipeline {
    let label = Some("Part preview compositor");
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label,
        source: wgpu::ShaderSource::Wgsl(
            r#"
@group(0) @binding(0) var ghost_color: texture_2d<f32>;
@group(0) @binding(1) var ghost_depth: texture_depth_2d;
@group(0) @binding(2) var scene_depth: texture_depth_2d;

@vertex fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    let corner = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
    return vec4f(corner * 2.0 - 1.0, 0.0, 1.0);
}

@fragment fn fs_main(@builtin(position) pixel: vec4f) -> @location(0) vec4f {
    let p = vec2i(pixel.xy);
    let color = textureLoad(ghost_color, p, 0);
    if color.a == 0.0 {
        discard;
    }
    let visible_depth = textureLoad(ghost_depth, p, 0);
    let opaque_depth = textureLoad(scene_depth, p, 0);
    let occluded = visible_depth < opaque_depth * (1.0 - 4e-7);
    if color.a < 1.0 {
        if occluded { discard; }
        return color;
    }
    if occluded {
        return vec4f(color.rgb, 0.07);
    }
    let last = vec2i(textureDimensions(ghost_color)) - 1;
    let ex = vec2i(1, 0);
    let ey = vec2i(0, 1);
    let coverage = textureLoad(ghost_color, max(p-ex, vec2i(0)), 0).a
                 + textureLoad(ghost_color, min(p+ex, last), 0).a
                 + textureLoad(ghost_color, max(p-ey, vec2i(0)), 0).a
                 + textureLoad(ghost_color, min(p+ey, last), 0).a;
    if coverage < 4.0 {
        return vec4f(mix(color.rgb, vec3f(0.25, 1., 0.88), 0.83), 0.83);
    }
    return vec4f(color.rgb, 0.4);
}
"#
            .into(),
        ),
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label,
        layout: None,
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: Default::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

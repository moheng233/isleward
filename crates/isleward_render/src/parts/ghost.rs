use super::{Asset, Assets, instance, tree};
use crate::preview::{PartIntent, PartPreview};
use isleward_logic::{
    logic::SpatialId,
    part::{ResolvedPlacement, TreeConfig},
};
use part_render::{Instance, Instances, PieceEncoding, PreviewPipeline};
use render_view::GBuffer;
use std::collections::BTreeMap;

struct Source<'a> {
    parent: &'a wgpu::BindGroup,
    asset: &'a Asset,
    keys: Vec<InstanceKey>,
}

#[derive(Default)]
pub(crate) struct Ghosts<'a> {
    groups: BTreeMap<(SpatialId, usize), Source<'a>>,
    blocked: bool,
}

impl Ghosts<'_> {
    pub fn is_empty(&self) -> bool {
        self.groups.is_empty()
    }
}

impl Assets {
    pub fn ghosts<'a>(
        &'a self,
        preview: &PartPreview<'_>,
        binding: impl Fn(SpatialId) -> Option<&'a wgpu::BindGroup>,
    ) -> Ghosts<'a> {
        let mut ghosts = Ghosts {
            blocked: preview.intent == PartIntent::Blocked
                && preview
                    .instances
                    .is_some_and(|(_, parts)| !parts.is_empty()),
            ..Default::default()
        };
        let mut push = |id, parent: &'a wgpu::BindGroup, placement: &ResolvedPlacement| {
            let Some(index) = self.mesh_index(placement.kind()) else {
                return;
            };
            let source = ghosts.groups.entry((id, index)).or_insert_with(|| Source {
                parent,
                asset: &self.meshes[index],
                keys: Vec::new(),
            });
            source.keys.push(InstanceKey {
                data: instance(placement.origin_vertex(), placement.orientation()),
                tree: placement.tree_config(),
            });
        };
        if let Some(model) = &preview.model
            && let Some(parent) = binding(model.parent)
        {
            push(model.parent, parent, model.placement);
        }
        if let Some((id, instances)) = preview.instances
            && let Some(parent) = binding(id)
        {
            for part in instances {
                push(id, parent, part.resolved());
            }
        }
        ghosts
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct InstanceKey {
    pub data: Instance,
    pub tree: Option<TreeConfig>,
}

struct Batch {
    pipeline: usize,
    keys: Vec<InstanceKey>,
    instances: Instances,
}

impl Batch {
    fn new(
        device: &wgpu::Device,
        renderer: &PreviewPipeline,
        pipeline: usize,
        keys: &[InstanceKey],
    ) -> Result<Self, String> {
        let data: Vec<_> = keys.iter().map(|key| key.data).collect();
        let mut pieces = Vec::new();
        let palette = if keys[0].tree.is_some() {
            pieces.reserve(keys.len() * tree::PIECES);
            for key in keys {
                tree::append(key.tree.ok_or("missing preview tree config")?, &mut pieces)?;
            }
            Some((tree::PIECES as u32, pieces.as_slice()))
        } else {
            None
        };
        Ok(Self {
            pipeline,
            keys: keys.to_vec(),
            instances: renderer.upload(device, &data, palette)?,
        })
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
    pipelines: Vec<(Option<PieceEncoding>, PreviewPipeline)>,
    batches: Vec<Batch>,
    blocked: bool,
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
            pipelines: Vec::new(),
            batches: Vec::new(),
            blocked: false,
            targets: None,
        }
    }

    pub fn release_targets(&mut self) {
        self.targets = None;
        self.batches.clear();
    }

    pub fn prepare_pipeline(
        &mut self,
        device: &wgpu::Device,
        encoding: Option<PieceEncoding>,
    ) -> Option<usize> {
        if let Some(slot) = self.pipelines.iter().position(|p| p.0 == encoding) {
            return Some(slot);
        }
        self.pipelines.push((
            encoding,
            PreviewPipeline::new(device, &self.parent_layout, encoding)?,
        ));
        Some(self.pipelines.len() - 1)
    }

    pub fn encode_geometry(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        gbuffer: &GBuffer,
        ghosts: Ghosts<'_>,
        draw_scans: impl FnOnce(&mut wgpu::RenderPass<'_>),
    ) -> Result<(), String> {
        self.blocked = ghosts.blocked;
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
            self.draw_models(device, &mut pass, ghosts)
        }
    }

    fn draw_models(
        &mut self,
        device: &wgpu::Device,
        pass: &mut wgpu::RenderPass<'_>,
        ghosts: Ghosts<'_>,
    ) -> Result<(), String> {
        let mut slot = 0;
        for source in ghosts.groups.values() {
            let pipeline = self
                .prepare_pipeline(device, source.asset.layout.encoding())
                .ok_or("device limits do not support part previews")?;
            let renderer = &self.pipelines[pipeline].1;
            for keys in source.keys.chunks(1024) {
                match self.batches.get_mut(slot) {
                    Some(b) if b.pipeline == pipeline && b.keys == keys => (),
                    Some(b) => *b = Batch::new(device, renderer, pipeline, keys)?,
                    None => self
                        .batches
                        .push(Batch::new(device, renderer, pipeline, keys)?),
                }
                renderer.draw(
                    pass,
                    source.parent,
                    &source.asset.levels[0].mesh,
                    &self.batches[slot].instances,
                );
                slot += 1;
            }
        }
        self.batches.truncate(slot);
        Ok(())
    }

    pub fn composite(&self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_pipeline(&self.composite);
        pass.set_bind_group(0, &self.targets.as_ref().unwrap().composite, &[]);
        let intent = u32::from(self.blocked);
        pass.draw(0..3, intent..intent + 1);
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

struct Vertex {
    @builtin(position) position: vec4f,
    @location(0) @interpolate(flat) blocked: u32,
}

@vertex fn vs_main(@builtin(vertex_index) index: u32, @builtin(instance_index) blocked: u32) -> Vertex {
    let corner = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
    return Vertex(vec4f(corner * 2.0 - 1.0, 0.0, 1.0), blocked);
}

@fragment fn fs_main(v: Vertex) -> @location(0) vec4f {
    let p = vec2i(v.position.xy);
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
    let warning = vec3f(1., 0.018, 0.036);
    let tint = select(color.rgb, mix(color.rgb, warning, 0.78), v.blocked != 0u);
    if occluded {
        return vec4f(tint, 0.07);
    }
    let last = vec2i(textureDimensions(ghost_color)) - 1;
    let ex = vec2i(1, 0);
    let ey = vec2i(0, 1);
    let coverage = textureLoad(ghost_color, max(p-ex, vec2i(0)), 0).a
                 + textureLoad(ghost_color, min(p+ex, last), 0).a
                 + textureLoad(ghost_color, max(p-ey, vec2i(0)), 0).a
                 + textureLoad(ghost_color, min(p+ey, last), 0).a;
    if coverage < 4.0 {
        let rim = select(vec3f(0.25, 1., 0.88), warning, v.blocked != 0u);
        return vec4f(mix(tint, rim, 0.83), 0.83);
    }
    return vec4f(tint, 0.4);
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

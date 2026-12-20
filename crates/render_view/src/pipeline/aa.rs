use super::{GpuBatch, Pass, Resolve, texture};
use wgpu::util::{DeviceExt, TextureDataOrder};
use wgpu::{Device, Extent3d, RenderPipeline, Sampler, TextureFormat, TextureUsages, TextureView};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AntiAliasing {
    Off,
    Fxaa,
    #[default]
    Smaa,
}

impl AntiAliasing {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Fxaa => "fxaa",
            Self::Smaa => "smaa",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::Off => Self::Fxaa,
            Self::Fxaa => Self::Smaa,
            Self::Smaa => Self::Off,
        }
    }
}

impl std::str::FromStr for AntiAliasing {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "off" => Ok(Self::Off),
            "fxaa" => Ok(Self::Fxaa),
            "smaa" => Ok(Self::Smaa),
            _ => Err(format!("invalid AA mode {s:?}: expected off, fxaa or smaa")),
        }
    }
}

pub(super) struct Filter {
    pub(super) scene: TextureView,
    sampler: Sampler,
    blend: Resolve,
    smaa: Option<Box<Smaa>>,
}

struct Smaa {
    edges: Resolve,
    edge_map: TextureView,
    weights: Resolve,
    weight_map: TextureView,
    area: TextureView,
    search: TextureView,
}

fn attachment(d: &Device, size: Extent3d, format: TextureFormat, label: &str) -> TextureView {
    let raw = [format.remove_srgb_suffix()];
    d.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
        texture_binding_view_dimension: None,
        view_formats: if format.has_srgb_suffix() { &raw } else { &[] },
    })
    .create_view(&Default::default())
}

fn lookup(d: &Device, size: [u32; 2], format: TextureFormat, data: &[u8]) -> TextureView {
    d.create_texture_with_data(
        &d.queue(),
        &wgpu::TextureDescriptor {
            label: Some("SMAA 1x LUT"),
            size: Extent3d {
                width: size[0],
                height: size[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: TextureUsages::TEXTURE_BINDING,
            texture_binding_view_dimension: None,
            view_formats: &[],
        },
        TextureDataOrder::LayerMajor,
        data,
    )
    .create_view(&Default::default())
}

fn bind(
    d: &Device,
    pipeline: &RenderPipeline,
    entries: &[wgpu::BindGroupEntry<'_>],
) -> wgpu::BindGroup {
    d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("AA inputs"),
        layout: &pipeline.get_bind_group_layout(0),
        entries,
    })
}

fn linear(binding: u32, sampler: &Sampler) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::Sampler(sampler),
    }
}

impl Filter {
    pub(super) fn new(
        d: &Device,
        format: TextureFormat,
        size: Extent3d,
        mode: AntiAliasing,
    ) -> Option<Self> {
        let (label, shader) = match mode {
            AntiAliasing::Off => return None,
            AntiAliasing::Fxaa => ("FXAA", include_str!("aa/fxaa.wgsl")),
            AntiAliasing::Smaa => ("SMAA blend", include_str!("aa/smaa/blend.wgsl")),
        };
        let sampler = d.create_sampler(&wgpu::SamplerDescriptor {
            min_filter: wgpu::FilterMode::Linear,
            mag_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let scene = attachment(d, size, format, "Scene before AA");
        let smaa = (mode == AntiAliasing::Smaa).then(|| Box::new(Smaa::new(d, &scene, &sampler)));
        let pipeline = Resolve::fullscreen(d, format, label, shader);
        let bind = Self::bind_blend(d, &pipeline, &scene, &sampler, smaa.as_deref());
        Some(Self {
            scene,
            sampler,
            blend: Resolve { pipeline, bind },
            smaa,
        })
    }

    fn bind_blend(
        d: &Device,
        pipeline: &RenderPipeline,
        scene: &TextureView,
        sampler: &Sampler,
        smaa: Option<&Smaa>,
    ) -> wgpu::BindGroup {
        let color = texture(0, scene);
        let filter = linear(1, sampler);
        match smaa {
            Some(s) => bind(d, pipeline, &[color, filter, texture(2, &s.weight_map)]),
            None => bind(d, pipeline, &[color, filter]),
        }
    }

    pub(super) fn mode(&self) -> AntiAliasing {
        if self.smaa.is_some() {
            AntiAliasing::Smaa
        } else {
            AntiAliasing::Fxaa
        }
    }

    pub(super) fn resize(&mut self, d: &Device, size: Extent3d) {
        self.scene = attachment(d, size, self.scene.texture().format(), "Scene before AA");
        if let Some(s) = &mut self.smaa {
            s.resize(d, &self.scene, &self.sampler);
        }
        self.blend.bind = Self::bind_blend(
            d,
            &self.blend.pipeline,
            &self.scene,
            &self.sampler,
            self.smaa.as_deref(),
        );
    }

    pub(super) fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        output: &TextureView,
        gpu: &mut GpuBatch,
        end: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        let last = if let Some(s) = &self.smaa {
            s.edges
                .draw_with_timestamp_writes(encoder, &s.edge_map, gpu.render(Pass::SmaaEdges));
            s.weights.draw_with_timestamp_writes(
                encoder,
                &s.weight_map,
                gpu.render(Pass::SmaaWeights),
            );
            Pass::SmaaBlend
        } else {
            Pass::Fxaa
        };
        self.blend
            .draw_with_timestamp_writes(encoder, output, end.or_else(|| gpu.render(last)));
    }
}

impl Smaa {
    const EDGES: TextureFormat = TextureFormat::Rg8Unorm;
    const WEIGHTS: TextureFormat = TextureFormat::Rgba8Unorm;

    fn new(d: &Device, scene: &TextureView, sampler: &Sampler) -> Self {
        // iryoku/smaa@71c806a (aa/smaa/LICENSE.txt). 1x uses only the first of seven area slabs.
        let area = lookup(
            d,
            [160, 80],
            TextureFormat::Rg8Unorm,
            include_bytes!("aa/smaa/AreaTex.bin"),
        );
        let search = lookup(
            d,
            [64, 16],
            TextureFormat::R8Unorm,
            include_bytes!("aa/smaa/SearchTex.bin"),
        );
        let edges = Resolve::fullscreen(
            d,
            Self::EDGES,
            "SMAA edges",
            include_str!("aa/smaa/edges.wgsl"),
        );
        let weights = Resolve::fullscreen(
            d,
            Self::WEIGHTS,
            "SMAA weights",
            include_str!("aa/smaa/weights.wgsl"),
        );
        let edge_map = attachment(d, scene.texture().size(), Self::EDGES, "SMAA edges");
        let weight_map = attachment(d, scene.texture().size(), Self::WEIGHTS, "SMAA weights");
        let edge_bind = Self::bind_edges(d, &edges, scene);
        let weight_bind = Self::bind_weights(d, &weights, &edge_map, &area, &search, sampler);
        Self {
            edges: Resolve {
                pipeline: edges,
                bind: edge_bind,
            },
            weights: Resolve {
                pipeline: weights,
                bind: weight_bind,
            },
            edge_map,
            weight_map,
            area,
            search,
        }
    }

    fn bind_edges(d: &Device, pipeline: &RenderPipeline, scene: &TextureView) -> wgpu::BindGroup {
        // Detect contrast in display values, but sample in linear light for blending.
        let raw = scene.texture().create_view(&wgpu::TextureViewDescriptor {
            format: Some(scene.texture().format().remove_srgb_suffix()),
            ..Default::default()
        });
        bind(d, pipeline, &[texture(0, &raw)])
    }

    fn bind_weights(
        d: &Device,
        pipeline: &RenderPipeline,
        edges: &TextureView,
        area: &TextureView,
        search: &TextureView,
        sampler: &Sampler,
    ) -> wgpu::BindGroup {
        bind(
            d,
            pipeline,
            &[
                texture(0, edges),
                texture(1, area),
                texture(2, search),
                linear(3, sampler),
            ],
        )
    }

    fn resize(&mut self, d: &Device, scene: &TextureView, sampler: &Sampler) {
        let size = scene.texture().size();
        self.edge_map = attachment(d, size, Self::EDGES, "SMAA edges");
        self.weight_map = attachment(d, size, Self::WEIGHTS, "SMAA weights");
        self.edges.bind = Self::bind_edges(d, &self.edges.pipeline, scene);
        self.weights.bind = Self::bind_weights(
            d,
            &self.weights.pipeline,
            &self.edge_map,
            &self.area,
            &self.search,
            sampler,
        );
    }
}

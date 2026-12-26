use std::collections::HashMap;

use bootstarp_render::wgpu;
use iced::Rectangle;
use iced::widget::shader;
use iced_wgpu::core::mouse;

pub fn texture<Message>(
    view: &wgpu::TextureView,
) -> shader::Shader<Message, impl shader::Program<Message> + use<Message>> {
    shader::Shader::new(Preview(view.clone()))
}

#[derive(Clone, Debug)]
struct Preview(wgpu::TextureView);

impl<Message> shader::Program<Message> for Preview {
    type State = ();
    type Primitive = Self;

    fn draw(&self, _: &(), _: mouse::Cursor, _: Rectangle) -> Self {
        self.clone()
    }
}

pub(super) struct Blitter {
    render: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
}

impl Blitter {
    pub(super) fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        blend: wgpu::BlendState,
    ) -> Self {
        let module = device.create_shader_module(wgpu::include_wgsl!("texture.wgsl"));
        let render = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("bootstarp_ui.texture"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: None,
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: None,
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(blend),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            min_filter: wgpu::FilterMode::Linear,
            mag_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Self {
            layout: render.get_bind_group_layout(0),
            render,
            sampler,
        }
    }

    pub(super) fn bind(&self, device: &wgpu::Device, view: &wgpu::TextureView) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bootstarp_ui.texture"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        })
    }

    pub(super) fn draw(&self, pass: &mut wgpu::RenderPass<'_>, group: &wgpu::BindGroup) {
        pass.set_pipeline(&self.render);
        pass.set_bind_group(0, group, &[]);
        pass.draw(0..3, 0..1);
    }
}

struct Pipeline {
    blitter: Blitter,
    bindings: HashMap<wgpu::TextureView, (wgpu::BindGroup, bool)>,
}

impl shader::Pipeline for Pipeline {
    fn new(device: &wgpu::Device, _: &wgpu::Queue, format: wgpu::TextureFormat) -> Self {
        Self {
            blitter: Blitter::new(device, format, wgpu::BlendState::ALPHA_BLENDING),
            bindings: HashMap::new(),
        }
    }

    fn trim(&mut self) {
        self.bindings.retain(|_, (_, used)| std::mem::take(used));
    }
}

impl shader::Primitive for Preview {
    type Pipeline = Pipeline;

    fn prepare(
        &self,
        pipeline: &mut Pipeline,
        device: &wgpu::Device,
        _: &wgpu::Queue,
        _: &Rectangle,
        _: &shader::Viewport,
    ) {
        let (_, used) = pipeline
            .bindings
            .entry(self.0.clone())
            .or_insert_with(|| (pipeline.blitter.bind(device, &self.0), false));
        *used = true;
    }

    fn draw(&self, pipeline: &Pipeline, pass: &mut wgpu::RenderPass<'_>) -> bool {
        pipeline.blitter.draw(pass, &pipeline.bindings[&self.0].0);
        true
    }
}

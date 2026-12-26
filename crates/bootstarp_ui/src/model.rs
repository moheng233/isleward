use crate::{Element, Model, Orbit, texture::Blitter};
use bootstarp_render::wgpu;
use iced::{Length, Point, Rectangle, mouse, widget::shader, window};
use iced_wgpu::core::widget::Id;
use std::collections::HashMap;

pub fn model_preview(model: &Model) -> ModelPreview {
    ModelPreview {
        model: model.clone(),
        width: Length::Fixed(128.),
        height: Length::Fixed(128.),
        orbit: Orbit::default(),
        interactive: false,
    }
}

#[must_use]
pub struct ModelPreview {
    model: Model,
    width: Length,
    height: Length,
    orbit: Orbit,
    interactive: bool,
}

impl ModelPreview {
    pub fn width(mut self, width: impl Into<Length>) -> Self {
        self.width = width.into();
        self
    }

    pub fn height(mut self, height: impl Into<Length>) -> Self {
        self.height = height.into();
        self
    }

    pub fn size(self, size: f32) -> Self {
        self.width(size).height(size)
    }

    pub fn orbit(mut self, orbit: Orbit) -> Self {
        self.orbit = orbit;
        self
    }

    pub fn interactive(mut self, interactive: bool) -> Self {
        self.interactive = interactive;
        self
    }
}

impl<'a, M: 'a> From<ModelPreview> for Element<'a, M> {
    fn from(preview: ModelPreview) -> Self {
        let (width, height) = (preview.width, preview.height);
        shader::Shader::new(Program(preview))
            .width(width)
            .height(height)
            .into()
    }
}

struct Program(ModelPreview);

struct State {
    id: Id,
    rotation: Option<Rotation>,
}

struct Rotation {
    model: Model,
    initial: Orbit,
    orbit: Orbit,
    drag: Option<Point>,
}

impl Default for State {
    fn default() -> Self {
        Self {
            id: Id::unique(),
            rotation: None,
        }
    }
}

impl Rotation {
    fn applies(&self, preview: &ModelPreview) -> bool {
        preview.interactive
            && self.model.same_source(&preview.model)
            && self.initial == preview.orbit
    }
}

impl<M> shader::Program<M> for Program {
    type State = State;
    type Primitive = Picture;

    fn update(
        &self,
        state: &mut State,
        event: &iced::Event,
        bounds: Rectangle,
        cursor: mouse::Cursor,
    ) -> Option<shader::Action<M>> {
        if state.rotation.as_ref().is_some_and(|r| !r.applies(&self.0)) {
            state.rotation = None;
        }
        if !self.0.interactive {
            return None;
        }
        use mouse::{Button, Event};
        match event {
            iced::Event::Mouse(Event::ButtonPressed(Button::Left)) if cursor.is_over(bounds) => {
                let r = state.rotation.get_or_insert_with(|| Rotation {
                    model: self.0.model.clone(),
                    initial: self.0.orbit,
                    orbit: self.0.orbit,
                    drag: None,
                });
                r.drag = cursor.position();
            }
            iced::Event::Mouse(Event::CursorMoved { position }) => {
                let r = state.rotation.as_mut()?;
                let delta = *position - r.drag?;
                r.drag = Some(*position);
                let radians =
                    std::f64::consts::PI / f64::from(bounds.width.min(bounds.height).max(1.));
                r.orbit.azimuth -= f64::from(delta.x) * radians;
                let limit = 89_f64.to_radians();
                r.orbit.elevation =
                    (r.orbit.elevation + f64::from(delta.y) * radians).clamp(-limit, limit);
            }
            iced::Event::Mouse(Event::ButtonReleased(Button::Left)) => {
                state.rotation.as_mut()?.drag.take()?;
            }
            iced::Event::Mouse(Event::ButtonPressed(Button::Right)) if cursor.is_over(bounds) => {
                state.rotation = None;
            }
            iced::Event::Window(window::Event::Unfocused) => {
                state.rotation.as_mut()?.drag = None;
                return None;
            }
            _ => return None,
        }
        Some(shader::Action::request_redraw().and_capture())
    }

    fn mouse_interaction(
        &self,
        state: &State,
        bounds: Rectangle,
        cursor: mouse::Cursor,
    ) -> mouse::Interaction {
        if state
            .rotation
            .as_ref()
            .is_some_and(|r| r.applies(&self.0) && r.drag.is_some())
        {
            mouse::Interaction::Grabbing
        } else if self.0.interactive && cursor.is_over(bounds) {
            mouse::Interaction::Grab
        } else {
            mouse::Interaction::None
        }
    }

    fn draw(&self, state: &State, _: mouse::Cursor, _: Rectangle) -> Picture {
        let orbit = state
            .rotation
            .as_ref()
            .filter(|r| r.applies(&self.0))
            .map_or(self.0.orbit, |r| r.orbit);
        Picture {
            id: state.id.clone(),
            model: self.0.model.clone(),
            orbit,
        }
    }
}

#[derive(Debug)]
struct Picture {
    id: Id,
    model: Model,
    orbit: Orbit,
}

struct Pipeline {
    blitter: Blitter,
    pictures: HashMap<Id, Target>,
}

impl shader::Pipeline for Pipeline {
    fn new(device: &wgpu::Device, _: &wgpu::Queue, format: wgpu::TextureFormat) -> Self {
        Self {
            blitter: Blitter::new(
                device,
                format,
                wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
            ),
            pictures: HashMap::new(),
        }
    }

    fn trim(&mut self) {
        self.pictures
            .retain(|_, target| std::mem::take(&mut target.used));
    }
}

struct Target {
    size: wgpu::Extent3d,
    color: wgpu::TextureView,
    depth: wgpu::TextureView,
    binding: wgpu::BindGroup,
    content: Option<(Model, Orbit)>,
    used: bool,
}

impl Target {
    fn new(device: &wgpu::Device, blitter: &Blitter, size: wgpu::Extent3d) -> Self {
        let attachment = |format, usage| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("bootstarp_ui.model"),
                    size,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | usage,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                })
                .create_view(&Default::default())
        };
        let color = attachment(Model::COLOR, wgpu::TextureUsages::TEXTURE_BINDING);
        Self {
            binding: blitter.bind(device, &color),
            color,
            size,
            depth: attachment(Model::DEPTH, wgpu::TextureUsages::empty()),
            content: None,
            used: false,
        }
    }

    fn update(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, picture: &Picture) {
        self.used = true;
        if let Some((model, orbit)) = &self.content
            && model.same_source(&picture.model)
            && *orbit == picture.orbit
        {
            return;
        }
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("bootstarp_ui.model"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.color,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            let aspect = f64::from(self.size.width) / f64::from(self.size.height);
            picture.model.draw(queue, &mut pass, picture.orbit, aspect);
        }
        // 浏览器 WebGPU 即使提交成功也不返回可等待的索引。
        let submitted = queue.submit([encoder.finish()]).is_some()
            || device.adapter_info().backend == wgpu::Backend::BrowserWebGpu;
        self.content = submitted.then(|| (picture.model.clone(), picture.orbit));
    }
}

impl shader::Primitive for Picture {
    type Pipeline = Pipeline;

    fn prepare(
        &self,
        pipeline: &mut Pipeline,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bounds: &Rectangle,
        viewport: &shader::Viewport,
    ) {
        let px = *bounds * viewport.scale_factor();
        if px.width <= 0. || px.height <= 0. {
            return;
        }
        let longest = px.width.max(px.height);
        let samples = if longest <= 512. { 2. } else { 1. };
        let scale = f32::min(
            samples,
            device.limits().max_texture_dimension_2d as f32 / longest,
        );
        let size = wgpu::Extent3d {
            width: (px.width * scale).round().max(1.) as u32,
            height: (px.height * scale).round().max(1.) as u32,
            depth_or_array_layers: 1,
        };
        let allocate = || Target::new(device, &pipeline.blitter, size);
        let target = pipeline
            .pictures
            .entry(self.id.clone())
            .or_insert_with(allocate);
        if target.size != size {
            *target = allocate();
        }
        target.update(device, queue, self);
    }

    fn draw(&self, pipeline: &Pipeline, pass: &mut wgpu::RenderPass<'_>) -> bool {
        if let Some(target) = pipeline.pictures.get(&self.id)
            && target.content.is_some()
        {
            pipeline.blitter.draw(pass, &target.binding);
        }
        true
    }
}

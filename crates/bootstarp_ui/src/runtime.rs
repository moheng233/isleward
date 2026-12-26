use std::borrow::Cow;
use std::mem;

use bootstarp_render::{Frame, GraphicsContext, OffscreenDevice, wgpu, winit};
use iced::{Event, Font, Pixels, Task, Theme, keyboard, window};
use iced_wgpu::core::{self, InputMethod, event, mouse, renderer, widget};
use iced_wgpu::graphics::{self, Viewport};
use iced_wgpu::{Engine, Renderer};
use iced_winit::runtime::{Action, UserInterface, user_interface};
use winit::dpi::{PhysicalPosition, PhysicalSize};
use winit::event::WindowEvent;

use crate::platform::Platform;
use crate::tasks::Tasks;
use crate::{Element, InputLayer, InputMode, InputStatus};

pub trait Program {
    type Message: 'static;

    fn view(&self) -> Element<'_, Self::Message>;
    fn update(&mut self, message: Self::Message) -> Task<Self::Message>;
}

pub struct Settings {
    pub mode: InputMode,
    pub theme: Theme,
    pub default_font: Font,
    pub default_text_size: Pixels,
    pub fonts: Vec<Cow<'static, [u8]>>,
    pub scale_factor: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            mode: InputMode::Overlay,
            theme: Theme::Dark,
            default_font: Font::default(),
            default_text_size: Pixels(16.0),
            fonts: Vec::new(),
            scale_factor: 1.0,
        }
    }
}

pub struct Ui<P: Program> {
    pub program: P,
    pub theme: Theme,
    mode: InputMode,
    format: wgpu::TextureFormat,
    renderer: Renderer,
    cache: user_interface::Cache,
    platform: Platform,
    keyboard_focus: bool,
    tasks: Tasks<P::Message>,
}

impl<P: Program> Ui<P> {
    pub fn new(gfx: &GraphicsContext, program: P, settings: Settings) -> Self {
        let platform = Platform::new(
            Some(gfx.window.clone()),
            gfx.window.inner_size(),
            gfx.window.scale_factor(),
            settings.scale_factor,
        );
        Self::create(
            &gfx.device,
            &gfx.queue,
            gfx.surface_format,
            platform,
            program,
            settings,
        )
    }

    pub fn offscreen(
        gpu: &OffscreenDevice,
        format: wgpu::TextureFormat,
        size: PhysicalSize<u32>,
        dpi: f64,
        program: P,
        settings: Settings,
    ) -> Self {
        Self::from_device(
            &gpu.device,
            &gpu.queue,
            format,
            size,
            dpi,
            program,
            settings,
        )
    }

    pub fn from_device(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        size: PhysicalSize<u32>,
        dpi: f64,
        program: P,
        settings: Settings,
    ) -> Self {
        let platform = Platform::new(None, size, dpi, settings.scale_factor);
        Self::create(device, queue, format, platform, program, settings)
    }

    pub fn resize(&mut self, size: PhysicalSize<u32>, dpi: f64) {
        if self.platform.set_viewport(size, dpi) && self.platform.viewport.is_none() {
            self.cancel_input();
        }
    }

    fn create(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        platform: Platform,
        program: P,
        settings: Settings,
    ) -> Self {
        for font in settings.fonts {
            Self::load_font(font);
        }
        let engine = Engine::from_device(
            device.clone(),
            queue.clone(),
            format,
            None,
            platform.shell(),
        );
        Self {
            program,
            theme: settings.theme,
            mode: settings.mode,
            format,
            renderer: Renderer::new(engine, settings.default_font, settings.default_text_size),
            cache: user_interface::Cache::new(),
            keyboard_focus: false,
            tasks: Tasks::new(platform.waker()),
            platform,
        }
    }

    fn load_font(bytes: Cow<'static, [u8]>) {
        graphics::text::font_system()
            .write()
            .expect("iced font system")
            .load_font(bytes);
    }

    pub fn warm_up(
        &mut self,
        device: &wgpu::Device,
        logical_size: core::Size<u32>,
        content: Element<'_, P::Message>,
    ) -> Option<wgpu::SubmissionIndex> {
        let scale = self.viewport().map_or(1., Viewport::scale_factor);
        let limit = device.limits().max_texture_dimension_2d;
        let pixels = |n: u32| ((n as f32 * scale).ceil() as u32).clamp(1, limit);
        let size = core::Size::new(pixels(logical_size.width), pixels(logical_size.height));
        let viewport = Viewport::with_physical_size(size, scale);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("bootstarp_ui.warm_up"),
            size: wgpu::Extent3d {
                width: size.width,
                height: size.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let mut ui = UserInterface::build(
            content,
            viewport.logical_size(),
            user_interface::Cache::new(),
            &mut self.renderer,
        );
        ui.draw(
            &mut self.renderer,
            &self.theme,
            &renderer::Style::default(),
            mouse::Cursor::Unavailable,
        );
        self.renderer.present(
            Some(core::Color::TRANSPARENT),
            self.format,
            &texture.create_view(&Default::default()),
            &viewport,
        )
    }

    pub fn set_mode(&mut self, mode: InputMode) {
        if self.mode == mode {
            return;
        }
        self.cancel_input();
        self.mode = mode;
        if mode == InputMode::Game {
            self.platform.pointer = None;
        }
        self.platform.request_redraw();
    }

    pub fn viewport(&self) -> Option<&Viewport> {
        self.platform.viewport.as_ref()
    }

    pub fn container_bounds(&mut self, id: impl Into<widget::Id>) -> Option<core::Rectangle> {
        struct Bounds(widget::Id, Option<core::Rectangle>);
        impl widget::Operation for Bounds {
            fn traverse(&mut self, visit: &mut dyn FnMut(&mut dyn widget::Operation)) {
                if self.1.is_none() {
                    visit(self);
                }
            }

            fn container(&mut self, id: Option<&widget::Id>, bounds: core::Rectangle) {
                if id == Some(&self.0) {
                    self.1 = Some(bounds);
                }
            }
        }
        let size = self.viewport()?.logical_size();
        let mut ui = UserInterface::build(
            self.program.view(),
            size,
            mem::take(&mut self.cache),
            &mut self.renderer,
        );
        let mut bounds = Bounds(id.into(), None);
        ui.operate(&self.renderer, &mut bounds);
        self.cache = ui.into_cache();
        bounds.1
    }

    pub fn input_method(&self) -> &InputMethod {
        &self.platform.input_method
    }

    pub fn set_scale_factor(&mut self, scale_factor: f32) {
        self.platform.set_scale_factor(scale_factor);
    }

    pub fn dispatch(&mut self, message: P::Message) {
        let task = self.program.update(message);
        self.run(task);
    }

    pub fn run(&mut self, task: Task<P::Message>) {
        self.tasks.push(task);
        self.poll_tasks();
        self.platform.request_redraw();
    }

    pub fn take_host_actions(&mut self) -> Vec<Action<P::Message>> {
        mem::take(&mut self.tasks.host_actions)
    }

    fn cancel_input(&mut self) {
        // 节点拖拽和按钮按压没有通用的取消事件，伪造抬起会提交操作。
        if self.platform.dragging() {
            self.cache = user_interface::Cache::new();
        } else {
            if !self.platform.modifiers.is_empty() {
                self.process(
                    Event::Keyboard(keyboard::Event::ModifiersChanged(
                        keyboard::Modifiers::empty(),
                    )),
                    false,
                );
            }
            if self.keyboard_focus {
                self.process(Event::InputMethod(core::input_method::Event::Closed), false);
                self.operate(Box::new(widget::operation::focusable::unfocus()));
            }
        }
        self.keyboard_focus = false;
        self.platform.reset();
    }

    fn operate(&mut self, mut operation: Box<dyn widget::Operation>) {
        let Some(viewport) = &self.platform.viewport else {
            return;
        };
        let mut ui = UserInterface::build(
            self.program.view(),
            viewport.logical_size(),
            mem::take(&mut self.cache),
            &mut self.renderer,
        );
        loop {
            ui.operate(&self.renderer, operation.as_mut());
            let widget::operation::Outcome::Chain(next) = operation.finish() else {
                break;
            };
            operation = next;
        }
        self.keyboard_focus = focused(&mut ui, &self.renderer);
        self.cache = ui.into_cache();
    }

    fn poll_tasks(&mut self) {
        use iced_wgpu::core::Renderer as _;
        use iced_winit::runtime::{clipboard, image};
        let interactive = self.mode != InputMode::Game && self.platform.active();
        // 持续就绪的消息流不能独占游戏线程。
        for _ in 0..256 {
            let Some(action) = self.tasks.next_ready(interactive) else {
                return;
            };
            match action {
                Action::Output(message) => self.tasks.push(self.program.update(message)),
                Action::Widget(operation) if !interactive => {
                    self.tasks.widgets.push_back(operation)
                }
                Action::Widget(operation) => self.operate(operation),
                Action::Clipboard(clipboard::Action::Read { target, channel }) => {
                    let _ = channel.send(self.platform.clipboard.read(target));
                }
                Action::Clipboard(clipboard::Action::Write { target, contents }) => {
                    self.platform.clipboard.write(target, contents);
                }
                Action::LoadFont { bytes, channel } => {
                    Self::load_font(bytes);
                    let _ = channel.send(Ok(()));
                }
                Action::Image(image::Action::Allocate(handle, channel)) => {
                    self.renderer.allocate_image(&handle, move |result| {
                        let _ = channel.send(result);
                    });
                }
                Action::Reload => {
                    self.cache = user_interface::Cache::new();
                    self.keyboard_focus = false;
                    self.platform.reset();
                }
                action @ (Action::Window(_) | Action::System(_) | Action::Exit) => {
                    self.tasks.host_actions.push(action)
                }
            }
        }
        self.platform.request_redraw();
    }

    fn process(&mut self, event: Event, draw: bool) -> InputStatus {
        let Some(viewport) = &self.platform.viewport else {
            return InputStatus::Ignored;
        };
        let cursor = self.platform.cursor();
        let mut messages = Vec::new();
        let mut ui = UserInterface::build(
            self.program.view(),
            viewport.logical_size(),
            mem::take(&mut self.cache),
            &mut self.renderer,
        );
        let (state, statuses) = ui.update(
            std::slice::from_ref(&event),
            cursor,
            &mut self.renderer,
            &mut self.platform.clipboard,
            &mut messages,
        );
        if !matches!(
            event,
            Event::Mouse(mouse::Event::CursorMoved { .. } | mouse::Event::WheelScrolled { .. })
        ) {
            self.keyboard_focus = focused(&mut ui, &self.renderer);
        }
        if draw {
            let style = renderer::Style {
                text_color: self.theme.palette().text,
            };
            ui.draw(&mut self.renderer, &self.theme, &style, cursor);
        }
        self.cache = ui.into_cache();
        self.platform.apply(state, draw, self.mode);
        for message in messages {
            self.tasks.push(self.program.update(message));
        }
        if statuses.first() == Some(&event::Status::Captured) {
            InputStatus::Captured
        } else {
            InputStatus::Ignored
        }
    }

    pub fn draw(&mut self, frame: &Frame<'_>) -> Option<wgpu::SubmissionIndex> {
        self.draw_to(frame.view())
    }

    pub fn draw_to(&mut self, target: &wgpu::TextureView) -> Option<wgpu::SubmissionIndex> {
        self.poll_tasks();
        if self.platform.occluded || self.platform.viewport.is_none() {
            return None;
        }
        self.process(
            Event::Window(window::Event::RedrawRequested(iced::time::Instant::now())),
            true,
        );
        self.platform.draw_preedit(&mut self.renderer, &self.theme);
        let viewport = self.platform.viewport.as_ref()?;
        let submission = self.renderer.present(None, self.format, target, viewport);
        self.poll_tasks();
        submission
    }
}

impl<P: Program> InputLayer for Ui<P> {
    fn mode(&self) -> InputMode {
        self.mode
    }

    fn has_keyboard_focus(&self) -> bool {
        self.mode != InputMode::Game && self.keyboard_focus
    }

    fn sync_pointer_position(&mut self, position: PhysicalPosition<f64>) {
        self.platform.pointer = Some(position);
    }

    fn window_event(&mut self, event: &WindowEvent) -> InputStatus {
        if matches!(event, WindowEvent::RedrawRequested) {
            self.poll_tasks();
            return InputStatus::Ignored;
        }
        if matches!(
            event,
            WindowEvent::Focused(false) | WindowEvent::Occluded(true)
        ) || matches!(event, WindowEvent::Resized(size) if size.width == 0 || size.height == 0)
        {
            self.cancel_input();
        }
        let mut status = InputStatus::Ignored;
        if let Some(converted) = self.platform.convert(event)
            && (matches!(converted, Event::Window(_))
                || (self.mode != InputMode::Game && self.platform.active()))
        {
            status = self.process(converted, false);
            self.platform.record(event, status, self.mode);
        }
        self.poll_tasks();
        status
    }
}

fn focused<Message>(
    ui: &mut UserInterface<'_, Message, Theme, Renderer>,
    renderer: &Renderer,
) -> bool {
    #[derive(Default)]
    struct Focus(bool);
    impl widget::Operation for Focus {
        fn traverse(&mut self, visit: &mut dyn FnMut(&mut dyn widget::Operation)) {
            if !self.0 {
                visit(self)
            }
        }
        fn focusable(
            &mut self,
            _: Option<&widget::Id>,
            _: core::Rectangle,
            state: &mut dyn widget::operation::Focusable,
        ) {
            self.0 |= state.is_focused();
        }
    }
    let mut focus = Focus::default();
    ui.operate(renderer, &mut focus);
    focus.0
}

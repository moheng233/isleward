use std::collections::HashSet;
use std::sync::{Arc, Weak};
use std::task::{Wake, Waker};

use bootstarp_render::winit::{
    dpi::{PhysicalPosition, PhysicalSize},
    event::{ElementState, MouseButton, TouchPhase, WindowEvent},
    keyboard::ModifiersState,
    window::Window,
};
use iced::{Event, Size, window};
use iced_wgpu::core::{InputMethod, mouse};
use iced_wgpu::graphics::{Shell, Viewport, shell::Notifier};
use iced_winit::{Clipboard, conversion, runtime::user_interface};

use crate::{InputMode, InputStatus};

mod preedit;

struct Redraw(Weak<Window>);

impl Notifier for Redraw {
    fn request_redraw(&self) {
        if let Some(window) = self.0.upgrade() {
            window.request_redraw();
        }
    }

    fn invalidate_layout(&self) {
        self.request_redraw();
    }
}

impl Wake for Redraw {
    fn wake(self: Arc<Self>) {
        self.request_redraw();
    }
}

pub(crate) struct Platform {
    window: Option<Arc<Window>>,
    size: PhysicalSize<u32>,
    dpi: f32,
    scale: f32,
    focused: bool,
    pub modifiers: ModifiersState,
    pub pointer: Option<PhysicalPosition<f64>>,
    buttons: HashSet<MouseButton>,
    fingers: HashSet<u64>,
    interaction: mouse::Interaction,
    preedit: preedit::Preedit,
    pub occluded: bool,
    pub clipboard: Clipboard,
    pub viewport: Option<Viewport>,
    pub input_method: InputMethod,
}

impl Platform {
    pub fn new(window: Option<Arc<Window>>, size: PhysicalSize<u32>, dpi: f64, scale: f32) -> Self {
        let mut platform = Self {
            clipboard: window
                .clone()
                .map_or_else(Clipboard::unconnected, Clipboard::connect),
            window,
            size,
            dpi: dpi as f32,
            scale,
            focused: true,
            occluded: false,
            modifiers: ModifiersState::empty(),
            pointer: None,
            buttons: HashSet::new(),
            fingers: HashSet::new(),
            interaction: mouse::Interaction::None,
            viewport: None,
            input_method: InputMethod::Disabled,
            preedit: preedit::Preedit::default(),
        };
        platform.resize();
        platform
    }

    fn notifier(&self) -> Redraw {
        Redraw(self.window.as_ref().map(Arc::downgrade).unwrap_or_default())
    }

    pub fn shell(&self) -> Shell {
        Shell::new(self.notifier())
    }

    pub fn waker(&self) -> Waker {
        Waker::from(Arc::new(self.notifier()))
    }

    pub fn request_redraw(&self) {
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }

    pub fn active(&self) -> bool {
        self.focused && !self.occluded && self.viewport.is_some()
    }

    pub fn dragging(&self) -> bool {
        !self.buttons.is_empty() || !self.fingers.is_empty()
    }

    pub fn reset(&mut self) {
        self.buttons.clear();
        self.fingers.clear();
        self.modifiers = ModifiersState::empty();
        self.set_ime(InputMethod::Disabled);
        self.set_cursor(mouse::Interaction::None);
    }

    pub fn set_viewport(&mut self, size: PhysicalSize<u32>, dpi: f64) -> bool {
        if self.size == size && self.dpi == dpi as f32 {
            return false;
        }
        self.size = size;
        self.dpi = dpi as f32;
        self.resize();
        true
    }

    fn resize(&mut self) {
        let scale = self.dpi * self.scale;
        assert!(scale.is_finite() && scale > 0.0, "无效的 UI 缩放比例");
        self.viewport = (self.size.width > 0 && self.size.height > 0).then(|| {
            Viewport::with_physical_size(Size::new(self.size.width, self.size.height), scale)
        });
        self.update_ime_area();
    }

    pub fn set_scale_factor(&mut self, scale: f32) {
        self.scale = scale;
        self.resize();
        self.request_redraw();
    }

    pub fn cursor(&self) -> mouse::Cursor {
        match self.pointer {
            Some(position) => mouse::Cursor::Available(conversion::cursor_position(
                position,
                self.dpi * self.scale,
            )),
            None => mouse::Cursor::Unavailable,
        }
    }

    pub fn convert(&mut self, event: &WindowEvent) -> Option<Event> {
        match event {
            WindowEvent::Resized(size) => {
                self.size = *size;
                self.resize();
            }
            WindowEvent::ScaleFactorChanged { scale_factor, .. } => {
                self.dpi = *scale_factor as f32;
                self.resize();
                return Some(Event::Window(window::Event::Rescaled(
                    self.scale * self.dpi,
                )));
            }
            WindowEvent::Focused(focused) => self.focused = *focused,
            WindowEvent::Occluded(occluded) => self.occluded = *occluded,
            WindowEvent::CursorMoved { position, .. } => self.pointer = Some(*position),
            WindowEvent::CursorLeft { .. } => self.pointer = None,
            WindowEvent::ModifiersChanged(modifiers) => self.modifiers = modifiers.state(),
            _ => {}
        }
        if !self.active() {
            self.pointer = None;
        }
        let scale = self.scale * self.dpi;
        let mut event = conversion::window_event(event.clone(), scale, self.modifiers)?;
        if let Event::Mouse(mouse::Event::WheelScrolled {
            delta: mouse::ScrollDelta::Pixels { x, y },
        }) = &mut event
        {
            *x /= scale;
            *y /= scale;
        }
        Some(event)
    }

    pub fn record(&mut self, event: &WindowEvent, status: InputStatus, mode: InputMode) {
        let captured = mode == InputMode::Editor || status == InputStatus::Captured;
        match event {
            WindowEvent::MouseInput { state, button, .. } => {
                if *state == ElementState::Released {
                    self.buttons.remove(button);
                } else if captured || !self.buttons.is_empty() {
                    self.buttons.insert(*button);
                }
            }
            WindowEvent::Touch(touch) => match touch.phase {
                TouchPhase::Started if captured => {
                    self.fingers.insert(touch.id);
                }
                TouchPhase::Ended | TouchPhase::Cancelled => {
                    self.fingers.remove(&touch.id);
                }
                _ => {}
            },
            _ => {}
        }
    }

    pub fn apply(&mut self, state: user_interface::State, draw: bool, mode: InputMode) {
        let user_interface::State::Updated {
            mouse_interaction,
            redraw_request,
            input_method,
            ..
        } = state
        else {
            self.request_redraw();
            return;
        };
        if redraw_request == window::RedrawRequest::NextFrame {
            self.request_redraw();
        }
        if self.active() && mode != InputMode::Game {
            self.set_cursor(mouse_interaction);
            if draw {
                self.set_ime(input_method);
            }
        }
    }

    fn set_cursor(&mut self, interaction: mouse::Interaction) {
        if self.interaction == interaction {
            return;
        }
        if let Some(window) = &self.window {
            if let Some(icon) = conversion::mouse_interaction(interaction) {
                window.set_cursor(icon);
                if self.interaction == mouse::Interaction::Hidden {
                    window.set_cursor_visible(true);
                }
            } else {
                window.set_cursor_visible(false);
            }
        }
        self.interaction = interaction;
    }

    fn set_ime(&mut self, input_method: InputMethod) {
        if self.input_method == input_method {
            return;
        }
        if let Some(window) = &self.window {
            let enabled = input_method != InputMethod::Disabled;
            if enabled != (self.input_method != InputMethod::Disabled) {
                window.set_ime_allowed(enabled);
            }
        }
        self.input_method = input_method;
        self.update_ime_area();
    }

    fn update_ime_area(&self) {
        let (
            Some(window),
            InputMethod::Enabled {
                cursor, purpose, ..
            },
        ) = (&self.window, &self.input_method)
        else {
            return;
        };
        let scale = self.scale * self.dpi;
        window.set_ime_cursor_area(
            PhysicalPosition::new(cursor.x * scale, cursor.y * scale),
            PhysicalSize::new(cursor.width * scale, cursor.height * scale),
        );
        window.set_ime_purpose(conversion::ime_purpose(*purpose));
    }

    pub fn draw_preedit(&mut self, renderer: &mut iced_wgpu::Renderer, theme: &iced::Theme) {
        if let Some(viewport) = &self.viewport {
            self.preedit
                .draw(&self.input_method, renderer, theme, viewport.logical_size());
        }
    }
}

impl Drop for Platform {
    fn drop(&mut self) {
        self.reset();
    }
}

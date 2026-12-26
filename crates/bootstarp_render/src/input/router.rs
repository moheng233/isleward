use std::collections::HashMap;

use winit::dpi::PhysicalPosition;
use winit::event::{ElementState, MouseButton, TouchPhase, WindowEvent};
use winit::keyboard::PhysicalKey;
use winit::window::{CursorGrabMode, Window};

use super::{KeyboardContext, MouseContext};
use crate::GameResult;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputMode {
    Game,
    Overlay,
    Editor,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputStatus {
    Ignored,
    Captured,
}

pub trait InputLayer {
    fn mode(&self) -> InputMode;
    fn window_event(&mut self, event: &WindowEvent) -> InputStatus;

    fn sync_pointer_position(&mut self, _position: PhysicalPosition<f64>) {}

    fn has_keyboard_focus(&self) -> bool {
        false
    }

    fn overlay_trigger(&self) -> Option<PhysicalKey> {
        None
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Control {
    Key(PhysicalKey),
    Button(MouseButton),
    Touch(u64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Owner {
    Game,
    Layer,
}

#[derive(Debug, Default)]
pub struct InputRouter {
    mode: Option<InputMode>,
    held: HashMap<Control, Owner>,
    unfocused: bool,
    occluded: bool,
    minimized: bool,
    grabbed: Option<bool>,
}

impl InputRouter {
    pub fn drawable(&self) -> bool {
        !self.occluded && !self.minimized
    }

    pub fn accepts_raw_motion(&self) -> bool {
        self.drawable() && !self.unfocused && matches!(self.mode, None | Some(InputMode::Game))
    }

    pub(crate) fn sync_cursor(&mut self, window: &Window) -> GameResult {
        let grab = self.mode.map(|_| self.accepts_raw_motion());
        if self.grabbed == grab {
            return Ok(());
        }
        if grab == Some(true) {
            window
                .set_cursor_grab(CursorGrabMode::Locked)
                .or_else(|_| window.set_cursor_grab(CursorGrabMode::Confined))?;
        } else {
            window.set_cursor_grab(CursorGrabMode::None)?;
        }
        window.set_cursor_visible(grab != Some(true));
        if grab != Some(false) || self.unfocused || !self.drawable() {
            window.set_ime_allowed(false);
        }
        self.grabbed = grab;
        Ok(())
    }

    fn cancel(&mut self, keyboard: &mut KeyboardContext, mouse: &mut MouseContext) {
        self.held.clear();
        *keyboard = KeyboardContext::default();
        *mouse = MouseContext::default();
    }

    pub(crate) fn sync(
        &mut self,
        layer: Option<&dyn InputLayer>,
        keyboard: &mut KeyboardContext,
        mouse: &mut MouseContext,
    ) {
        let mode = layer.map(InputLayer::mode);
        if self.mode != mode {
            let preserve_pointer =
                matches!(self.mode, Some(InputMode::Overlay | InputMode::Editor))
                    && matches!(mode, Some(InputMode::Overlay | InputMode::Editor));
            let last_position = mouse.last_position;
            let cursor_in_window = mouse.cursor_in_window;
            // 按住打开的浮层只继承触发键的释放，不继承移动和拖拽。
            let trigger = layer
                .filter(|_| self.mode == Some(InputMode::Game) && mode == Some(InputMode::Overlay))
                .and_then(InputLayer::overlay_trigger)
                .map(Control::Key)
                .filter(|key| self.held.get(key) == Some(&Owner::Game));
            self.cancel(keyboard, mouse);
            if let Some(key) = trigger {
                self.held.insert(key, Owner::Game);
            }
            if preserve_pointer {
                mouse.last_position = last_position;
                mouse.cursor_in_window = cursor_in_window;
            }
            self.mode = mode;
        }
        if mode == Some(InputMode::Overlay) && layer.is_some_and(InputLayer::has_keyboard_focus) {
            self.held.retain(|control, owner| {
                !matches!(control, Control::Key(_)) || *owner == Owner::Layer
            });
            keyboard.pressed.clear();
            keyboard.set_modifiers(Default::default());
            keyboard.end_frame();
        }
    }

    pub fn route(
        &mut self,
        mut layer: Option<&mut dyn InputLayer>,
        event: &WindowEvent,
        keyboard: &mut KeyboardContext,
        mouse: &mut MouseContext,
    ) -> InputStatus {
        use WindowEvent as W;
        self.sync(layer.as_deref(), keyboard, mouse);
        let mode = self.mode;
        match event {
            W::Focused(focused) => self.unfocused = !focused,
            W::Occluded(occluded) => self.occluded = *occluded,
            W::Resized(size) => self.minimized = size.width == 0 || size.height == 0,
            W::KeyboardInput {
                is_synthetic: true, ..
            } => return InputStatus::Captured,
            _ => {}
        }
        let input = matches!(
            event,
            W::KeyboardInput { .. }
                | W::ModifiersChanged(_)
                | W::Ime(_)
                | W::MouseInput { .. }
                | W::CursorMoved { .. }
                | W::CursorEntered { .. }
                | W::CursorLeft { .. }
                | W::MouseWheel { .. }
                | W::Touch(_)
        );
        if !input {
            if self.unfocused || !self.drawable() {
                self.cancel(keyboard, mouse);
            }
            if let Some(ui) = layer.as_deref_mut() {
                ui.window_event(event);
            }
            self.sync(layer.as_deref(), keyboard, mouse);
            return InputStatus::Ignored;
        }
        if self.unfocused || !self.drawable() {
            return InputStatus::Captured;
        }

        let owner = self.owner(&mut layer, event);
        self.sync(layer.as_deref(), keyboard, mouse);
        match event {
            W::CursorEntered { .. } => mouse.cursor_in_window = true,
            W::CursorLeft { .. } => {
                mouse.cursor_in_window = false;
                mouse.last_position = None;
            }
            _ => {}
        }
        if owner == Owner::Layer || self.mode != mode {
            match event {
                W::CursorMoved { position, .. } => {
                    mouse.last_position = Some((position.x as f32, position.y as f32));
                }
                W::ModifiersChanged(modifiers) => keyboard.modifiers &= modifiers.state(),
                _ => {}
            }
            return InputStatus::Captured;
        }
        match event {
            W::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(key) = event.physical_key {
                    keyboard.set_key(key, event.state);
                }
            }
            W::ModifiersChanged(modifiers) => keyboard.set_modifiers(modifiers.state()),
            W::MouseInput { button, state, .. } => {
                if let Some(position) = mouse.last_position {
                    mouse.position = position;
                }
                mouse.set_button(*button, *state);
            }
            W::CursorMoved { position, .. } => mouse.move_to(position.x as f32, position.y as f32),
            W::MouseWheel { delta, .. } => {
                mouse.add_wheel(*delta);
            }
            _ => {}
        }
        InputStatus::Ignored
    }

    fn owner(&mut self, layer: &mut Option<&mut dyn InputLayer>, event: &WindowEvent) -> Owner {
        use WindowEvent as W;
        let mut new_press = None;
        match event {
            W::KeyboardInput { event: input, .. } => {
                let key = Control::Key(input.physical_key);
                if input.state == ElementState::Released || input.repeat {
                    return self.continue_input(
                        layer,
                        input.state == ElementState::Released,
                        key,
                        event,
                    );
                }
                new_press = Some(key);
            }
            W::MouseInput { button, state, .. } => {
                let control = Control::Button(*button);
                if *state == ElementState::Released {
                    return self.continue_input(layer, true, control, event);
                }
                if let Some(owner) = self.drag_owner() {
                    self.held.insert(control, owner);
                    return Self::deliver(owner, layer, event);
                }
                new_press = Some(control);
            }
            W::Touch(touch) => {
                let control = Control::Touch(touch.id);
                if touch.phase != TouchPhase::Started {
                    return self.continue_input(
                        layer,
                        touch.phase != TouchPhase::Moved,
                        control,
                        event,
                    );
                }
                new_press = Some(control);
            }
            W::CursorMoved { position, .. } => {
                if let Some(owner) = self.drag_owner() {
                    if owner == Owner::Game
                        && self.mode == Some(InputMode::Overlay)
                        && let Some(ui) = layer.as_deref_mut()
                    {
                        ui.sync_pointer_position(*position);
                    }
                    return Self::deliver(owner, layer, event);
                }
            }
            _ => {}
        }
        let owner = match (self.mode, layer.as_deref_mut()) {
            (Some(InputMode::Overlay | InputMode::Editor), Some(ui)) => {
                let keyboard = matches!(
                    event,
                    W::KeyboardInput { .. } | W::ModifiersChanged(_) | W::Ime(_)
                );
                let focused = keyboard && ui.has_keyboard_focus();
                let status = ui.window_event(event);
                if self.mode == Some(InputMode::Editor)
                    || status == InputStatus::Captured
                    || focused
                    || (keyboard && ui.has_keyboard_focus())
                {
                    Owner::Layer
                } else {
                    Owner::Game
                }
            }
            _ => Owner::Game,
        };
        if let Some(control) = new_press {
            self.held.insert(control, owner);
        }
        owner
    }

    fn drag_owner(&self) -> Option<Owner> {
        self.held
            .iter()
            .find_map(|(key, owner)| matches!(key, Control::Button(_)).then_some(*owner))
    }

    fn continue_input(
        &mut self,
        layer: &mut Option<&mut dyn InputLayer>,
        release: bool,
        control: Control,
        event: &WindowEvent,
    ) -> Owner {
        let owner = if release {
            self.held.remove(&control)
        } else {
            self.held.get(&control).copied()
        };
        // 切换模式或失焦后，旧交互的释放不能投递给新界面。
        owner.map_or(Owner::Layer, |owner| Self::deliver(owner, layer, event))
    }

    fn deliver(
        owner: Owner,
        layer: &mut Option<&mut dyn InputLayer>,
        event: &WindowEvent,
    ) -> Owner {
        if owner == Owner::Layer
            && let Some(ui) = layer
        {
            ui.window_event(event);
        }
        owner
    }
}

#[cfg(test)]
mod tests;

use super::*;
use winit::dpi::{PhysicalPosition, PhysicalSize};
use winit::event::{DeviceId, Ime, MouseScrollDelta, Touch};
use winit::keyboard::{KeyCode, ModifiersState};

struct Layer {
    mode: InputMode,
    capture: InputStatus,
    focus: bool,
    calls: usize,
}

impl InputLayer for Layer {
    fn mode(&self) -> InputMode {
        self.mode
    }
    fn window_event(&mut self, _: &WindowEvent) -> InputStatus {
        self.calls += 1;
        self.capture
    }
    fn has_keyboard_focus(&self) -> bool {
        self.focus
    }
    fn overlay_trigger(&self) -> Option<PhysicalKey> {
        Some(PhysicalKey::Code(KeyCode::Tab))
    }
}

struct Host {
    router: InputRouter,
    layer: Layer,
    keys: KeyboardContext,
    mouse: MouseContext,
}

impl Host {
    fn overlay() -> Self {
        Self {
            router: InputRouter::default(),
            layer: Layer {
                mode: InputMode::Overlay,
                capture: InputStatus::Captured,
                focus: false,
                calls: 0,
            },
            keys: KeyboardContext::default(),
            mouse: MouseContext::default(),
        }
    }

    fn route(&mut self, event: WindowEvent) -> InputStatus {
        self.router.route(
            Some(&mut self.layer),
            &event,
            &mut self.keys,
            &mut self.mouse,
        )
    }
}

fn click(state: ElementState) -> WindowEvent {
    WindowEvent::MouseInput {
        device_id: DeviceId::dummy(),
        state,
        button: MouseButton::Left,
    }
}

fn moved(x: f64) -> WindowEvent {
    WindowEvent::CursorMoved {
        device_id: DeviceId::dummy(),
        position: PhysicalPosition::new(x, 2.0),
    }
}

#[test]
fn hold_to_open_only_returns_the_trigger_release_to_the_game() {
    let mut h = Host::overlay();
    let tab = Control::Key(PhysicalKey::Code(KeyCode::Tab));
    for next in [InputMode::Overlay, InputMode::Editor] {
        h.layer.mode = InputMode::Game;
        h.route(moved(1.));
        h.route(click(ElementState::Pressed));
        h.router.held.insert(tab, Owner::Game);
        h.router
            .held
            .insert(Control::Key(PhysicalKey::Code(KeyCode::KeyW)), Owner::Game);
        h.keys.pressed.insert(KeyCode::KeyW);
        h.layer.mode = next;
        h.route(moved(2.));
        assert!(h.keys.pressed.is_empty());
        assert_eq!(h.router.held.len(), usize::from(next == InputMode::Overlay));
        assert_eq!(
            h.router.held.get(&tab),
            (next == InputMode::Overlay).then_some(&Owner::Game)
        );
        h.route(WindowEvent::Focused(false));
        assert!(h.router.held.is_empty());
        h.route(WindowEvent::Focused(true));
    }
}

#[test]
fn drag_keeps_its_owner_even_outside_the_widget() {
    use InputStatus::*;
    let mut host = Host::overlay();
    assert_eq!(host.route(click(ElementState::Pressed)), Captured);
    host.layer.capture = Ignored;
    assert_eq!(host.route(moved(30.)), Captured);
    assert_eq!(host.route(click(ElementState::Released)), Captured);
    assert_eq!(host.layer.calls, 3);
    assert!(host.mouse.pressed.is_empty() && host.mouse.just_released.is_empty());
    assert_eq!(host.mouse.position, (0., 0.));
    assert_eq!(host.route(moved(32.)), Ignored);
    assert_eq!(host.mouse.delta, (2., 0.));
    assert_eq!(host.route(click(ElementState::Pressed)), Ignored);
    host.layer.capture = Captured;
    assert_eq!(host.route(moved(40.)), Ignored);
    assert_eq!(host.route(click(ElementState::Released)), Ignored);
    assert_eq!(host.layer.calls, 5);
    assert!(host.mouse.is_button_released(MouseButton::Left));
}

#[test]
fn switching_free_cursor_modes_preserves_position_without_replaying_input() {
    let mut host = Host::overlay();
    host.layer.mode = InputMode::Editor;
    host.route(WindowEvent::CursorEntered {
        device_id: DeviceId::dummy(),
    });
    host.route(moved(67.));
    host.route(click(ElementState::Pressed));
    host.layer.mode = InputMode::Overlay;
    host.layer.capture = InputStatus::Ignored;
    assert_eq!(
        host.route(click(ElementState::Released)),
        InputStatus::Captured
    );
    assert_eq!(
        host.route(click(ElementState::Pressed)),
        InputStatus::Ignored
    );
    assert_eq!(host.mouse.position, (67., 2.));
    assert!(host.mouse.cursor_in_window);
    assert_eq!(host.mouse.delta, (0., 0.));
    assert!(!host.mouse.is_button_released(MouseButton::Left));
    host.layer.mode = InputMode::Editor;
    host.route(WindowEvent::CursorLeft {
        device_id: DeviceId::dummy(),
    });
    host.layer.mode = InputMode::Overlay;
    host.route(moved(120.));
    assert_eq!(host.mouse.delta, (0., 0.));
}

#[test]
fn no_polling_leaks_on_capture_focus_or_mode_changes() {
    use InputStatus::*;
    let mut host = Host::overlay();
    let wheel = WindowEvent::MouseWheel {
        device_id: DeviceId::dummy(),
        phase: TouchPhase::Moved,
        delta: MouseScrollDelta::LineDelta(0., 1.),
    };
    assert_eq!(host.route(wheel.clone()), Captured);
    assert!(host.mouse.last_wheel_delta.is_none());
    host.layer.capture = Ignored;
    assert_eq!(host.route(wheel.clone()), Ignored);
    assert_eq!(host.mouse.wheel, (0., 1.));
    host.keys.set_key(KeyCode::KeyW, ElementState::Pressed);
    let key = Control::Key(PhysicalKey::Code(KeyCode::KeyW));
    host.router.held.insert(key, Owner::Game);
    host.layer.focus = true;
    assert_eq!(
        host.route(WindowEvent::ModifiersChanged(ModifiersState::SHIFT.into())),
        Captured
    );
    assert!(!host.keys.shift() && !host.keys.is_key_down(KeyCode::KeyW));
    assert!(!host.router.held.contains_key(&key));
    assert_eq!(
        host.route(WindowEvent::Ime(Ime::Commit("海岛".into()))),
        Captured
    );
    host.layer.focus = false;
    assert_eq!(host.route(click(ElementState::Pressed)), Ignored);
    host.layer.mode = InputMode::Editor;
    assert_eq!(host.route(wheel), Captured);
    assert!(host.mouse.pressed.is_empty());
    assert_eq!(host.mouse.wheel, (0., 0.));
    assert!(!host.router.accepts_raw_motion());
    host.layer.mode = InputMode::Game;
    assert_eq!(host.route(click(ElementState::Released)), Captured);
    assert!(host.router.accepts_raw_motion());
    assert_eq!(host.route(click(ElementState::Pressed)), Ignored);
    assert!(host.mouse.is_button_down(MouseButton::Left));
}

#[test]
fn captured_modifier_changes_only_release_game_modifiers() {
    let mut host = Host::overlay();
    host.layer.capture = InputStatus::Ignored;
    host.route(WindowEvent::ModifiersChanged(ModifiersState::SHIFT.into()));
    assert!(host.keys.shift());
    host.layer.capture = InputStatus::Captured;
    host.route(WindowEvent::ModifiersChanged(
        ModifiersState::CONTROL.into(),
    ));
    assert!(!host.keys.shift() && !host.keys.ctrl());
}

#[test]
fn lifecycle_is_never_swallowed_and_invalidates_held_inputs() {
    use InputStatus::*;
    let mut host = Host::overlay();
    host.layer.mode = InputMode::Game;
    host.route(click(ElementState::Pressed));
    assert_eq!(host.route(WindowEvent::Focused(false)), Ignored);
    assert!(!host.router.accepts_raw_motion());
    assert!(host.mouse.pressed.is_empty());
    assert_eq!(host.route(click(ElementState::Pressed)), Captured);
    assert_eq!(host.route(WindowEvent::Focused(true)), Ignored);
    assert_eq!(host.route(click(ElementState::Released)), Captured);
    assert_eq!(
        host.route(WindowEvent::Resized(PhysicalSize::new(0, 100))),
        Ignored
    );
    host.route(WindowEvent::Occluded(true));
    host.route(WindowEvent::Resized(PhysicalSize::new(100, 100)));
    assert!(!host.router.drawable());
    host.route(WindowEvent::Occluded(false));
    assert!(host.router.drawable());
    host.layer.mode = InputMode::Editor;
    assert_eq!(host.route(WindowEvent::CloseRequested), Ignored);
    assert_eq!(host.route(WindowEvent::RedrawRequested), Ignored);
}

#[test]
fn fingers_keep_independent_owners() {
    let touch = |id, phase| {
        WindowEvent::Touch(Touch {
            device_id: DeviceId::dummy(),
            id,
            phase,
            location: PhysicalPosition::new(1., 2.),
            force: None,
        })
    };
    let mut host = Host::overlay();
    host.route(touch(1, TouchPhase::Started));
    host.layer.capture = InputStatus::Ignored;
    host.route(touch(2, TouchPhase::Started));
    assert_eq!(
        host.route(touch(1, TouchPhase::Moved)),
        InputStatus::Captured
    );
    assert_eq!(
        host.route(touch(1, TouchPhase::Cancelled)),
        InputStatus::Captured
    );
    host.layer.capture = InputStatus::Captured;
    assert_eq!(
        host.route(touch(2, TouchPhase::Ended)),
        InputStatus::Ignored
    );
    assert!(host.router.held.is_empty());
}

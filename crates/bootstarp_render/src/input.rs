use std::collections::HashSet;
use winit::event::{ElementState, MouseButton, MouseScrollDelta};
use winit::keyboard::{KeyCode, ModifiersState};

/// 键盘输入上下文。
///
/// 追踪每帧的按键状态：持续按住、刚按下、刚释放。
#[derive(Debug, Clone)]
pub struct KeyboardContext {
    /// 当前帧按住的键
    pub pressed: HashSet<KeyCode>,
    /// 本帧刚按下的键
    pub just_pressed: HashSet<KeyCode>,
    /// 本帧刚释放的键
    pub just_released: HashSet<KeyCode>,
    /// 当前修饰键状态
    pub modifiers: ModifiersState,
    /// 上一帧按住的键（内部用）
    prev_pressed: HashSet<KeyCode>,
}

impl KeyboardContext {
    pub(crate) fn new() -> Self {
        Self {
            pressed: HashSet::new(),
            just_pressed: HashSet::new(),
            just_released: HashSet::new(),
            modifiers: ModifiersState::empty(),
            prev_pressed: HashSet::new(),
        }
    }

    /// 检查某个键是否在本帧按下。
    pub fn is_key_pressed(&self, key: KeyCode) -> bool {
        self.just_pressed.contains(&key)
    }

    /// 检查某个键是否在本帧释放。
    pub fn is_key_released(&self, key: KeyCode) -> bool {
        self.just_released.contains(&key)
    }

    /// 检查某个键是否正在按住。
    pub fn is_key_down(&self, key: KeyCode) -> bool {
        self.pressed.contains(&key)
    }

    /// 是否按下 Ctrl 键。
    pub fn ctrl(&self) -> bool {
        self.modifiers.control_key()
    }

    /// 是否按下 Shift 键。
    pub fn shift(&self) -> bool {
        self.modifiers.shift_key()
    }

    /// 是否按下 Alt 键。
    pub fn alt(&self) -> bool {
        self.modifiers.alt_key()
    }

    pub(crate) fn set_key(&mut self, key: KeyCode, state: ElementState) {
        match state {
            ElementState::Pressed => {
                if self.pressed.insert(key) {
                    self.just_pressed.insert(key);
                }
            }
            ElementState::Released => {
                self.pressed.remove(&key);
                self.just_released.insert(key);
            }
        }
    }

    pub(crate) fn set_modifiers(&mut self, mods: ModifiersState) {
        self.modifiers = mods;
    }

    pub(crate) fn end_frame(&mut self) {
        // 刚按下 = 本帧按下 - 上帧已按下
        self.just_pressed.retain(|k| !self.prev_pressed.contains(k));
        // 更新「上帧」
        self.prev_pressed = self.pressed.clone();
        self.just_released.clear();
    }
}

impl Default for KeyboardContext {
    fn default() -> Self {
        Self::new()
    }
}

/// 鼠标输入上下文。
///
/// 追踪鼠标位置、移动增量、滚轮、按钮状态。
#[derive(Debug, Clone)]
pub struct MouseContext {
    /// 当前鼠标位置（逻辑像素）
    pub position: (f32, f32),
    /// 本帧移动增量
    pub delta: (f32, f32),
    /// 本帧滚轮增量
    pub wheel: (f32, f32),
    pub last_wheel_delta: Option<MouseScrollDelta>,
    /// 当前帧按住的按钮
    pub pressed: HashSet<MouseButton>,
    /// 本帧刚按下的按钮
    pub just_pressed: HashSet<MouseButton>,
    /// 本帧刚释放的按钮
    pub just_released: HashSet<MouseButton>,
    /// 鼠标是否在窗口内
    pub cursor_in_window: bool,
    prev_pressed: HashSet<MouseButton>,
}

impl MouseContext {
    pub(crate) fn new() -> Self {
        Self {
            position: (0.0, 0.0),
            delta: (0.0, 0.0),
            wheel: (0.0, 0.0),
            last_wheel_delta: None,
            pressed: HashSet::new(),
            just_pressed: HashSet::new(),
            just_released: HashSet::new(),
            cursor_in_window: false,
            prev_pressed: HashSet::new(),
        }
    }

    /// 检查按钮是否在本帧按下。
    pub fn is_button_pressed(&self, button: MouseButton) -> bool {
        self.just_pressed.contains(&button)
    }

    /// 检查按钮是否在本帧释放。
    pub fn is_button_released(&self, button: MouseButton) -> bool {
        self.just_released.contains(&button)
    }

    /// 检查按钮是否正在按住。
    pub fn is_button_down(&self, button: MouseButton) -> bool {
        self.pressed.contains(&button)
    }

    pub(crate) fn set_position(&mut self, x: f32, y: f32) {
        self.position = (x, y);
    }

    pub(crate) fn add_delta(&mut self, dx: f32, dy: f32) {
        self.delta.0 += dx;
        self.delta.1 += dy;
    }

    pub(crate) fn add_wheel(&mut self, delta: MouseScrollDelta) -> (f32, f32) {
        let (dx, dy) = match delta {
            MouseScrollDelta::LineDelta(x, y) => (x, y),
            MouseScrollDelta::PixelDelta(pos) => (pos.x as f32, pos.y as f32),
        };
        self.last_wheel_delta = Some(delta);
        self.wheel.0 += dx;
        self.wheel.1 += dy;
        (dx, dy)
    }

    pub(crate) fn set_button(&mut self, button: MouseButton, state: ElementState) {
        match state {
            ElementState::Pressed => {
                if self.pressed.insert(button) {
                    self.just_pressed.insert(button);
                }
            }
            ElementState::Released => {
                self.pressed.remove(&button);
                self.just_released.insert(button);
            }
        }
    }

    pub(crate) fn end_frame(&mut self) {
        self.delta = (0.0, 0.0);
        self.wheel = (0.0, 0.0);
        self.last_wheel_delta = None;
        self.just_pressed.retain(|k| !self.prev_pressed.contains(k));
        self.prev_pressed = self.pressed.clone();
        self.just_released.clear();
    }
}

impl Default for MouseContext {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use winit::dpi::PhysicalPosition;

    #[test]
    fn wheel_preserves_event_units_and_frame_totals() {
        let mut mouse = MouseContext::default();
        let lines = MouseScrollDelta::LineDelta(0., 1.);
        let pixels = MouseScrollDelta::PixelDelta(PhysicalPosition::new(2., -8.5));
        assert_eq!(mouse.add_wheel(lines), (0., 1.));
        assert_eq!(mouse.last_wheel_delta, Some(lines));
        assert_eq!(mouse.add_wheel(pixels), (2., -8.5));
        assert_eq!(mouse.last_wheel_delta, Some(pixels));
        assert_eq!(mouse.wheel, (2., -7.5));
        mouse.end_frame();
        assert_eq!(mouse.last_wheel_delta, None);
        assert_eq!(mouse.wheel, (0., 0.));
    }
}

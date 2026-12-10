use std::sync::Arc;

use winit::application::ApplicationHandler;
use winit::event::{
    DeviceEvent, ElementState, KeyEvent, MouseButton, MouseScrollDelta, WindowEvent,
};
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::PhysicalKey;

use crate::audio::AudioContext;
use crate::conf::Conf;
use crate::context::{self, Context};
use crate::error::BootError;
use crate::graphics::GraphicsContext;
use crate::input::{KeyboardContext, MouseContext};
use crate::time::TimeContext;

/// 游戏事件处理器 trait。
///
/// 实现此 trait 来定义游戏的核心逻辑。所有方法都有默认空实现。
///
/// # 类型参数
///
/// * `E` - 错误类型，默认为 [`BootError`](crate::error::BootError)。
pub trait EventHandler<E = BootError> {
    /// 每帧的逻辑更新。
    fn update(&mut self, _ctx: &mut Context) -> Result<(), E> {
        Ok(())
    }

    /// 每帧的渲染。
    fn draw(&mut self, _ctx: &mut Context) -> Result<(), E> {
        Ok(())
    }

    /// 键盘按下事件。
    fn key_down_event(
        &mut self,
        _ctx: &mut Context,
        _input: KeyEvent,
        _repeat: bool,
    ) -> Result<(), E> {
        Ok(())
    }

    /// 键盘释放事件。
    fn key_up_event(&mut self, _ctx: &mut Context, _input: KeyEvent) -> Result<(), E> {
        Ok(())
    }

    /// 文本输入事件（IME 组合输入等）。
    fn text_input_event(&mut self, _ctx: &mut Context, _ch: char) -> Result<(), E> {
        Ok(())
    }

    /// 鼠标按钮按下事件。
    fn mouse_button_down_event(
        &mut self,
        _ctx: &mut Context,
        _button: MouseButton,
        _x: f32,
        _y: f32,
    ) -> Result<(), E> {
        Ok(())
    }

    /// 鼠标按钮释放事件。
    fn mouse_button_up_event(
        &mut self,
        _ctx: &mut Context,
        _button: MouseButton,
        _x: f32,
        _y: f32,
    ) -> Result<(), E> {
        Ok(())
    }

    /// 鼠标移动事件。
    fn mouse_motion_event(
        &mut self,
        _ctx: &mut Context,
        _x: f32,
        _y: f32,
        _dx: f32,
        _dy: f32,
    ) -> Result<(), E> {
        Ok(())
    }

    /// 原始鼠标移动事件（设备原始位移，不受光标边界限制）。
    fn raw_mouse_motion_event(
        &mut self,
        _ctx: &mut Context,
        _dx: f64,
        _dy: f64,
    ) -> Result<(), E> {
        Ok(())
    }

    /// 鼠标滚轮事件。
    fn mouse_wheel_event(
        &mut self,
        _ctx: &mut Context,
        _x: f32,
        _y: f32,
    ) -> Result<(), E> {
        Ok(())
    }

    /// 鼠标进入/离开窗口事件。
    fn mouse_enter_or_leave(&mut self, _ctx: &mut Context, _entered: bool) -> Result<(), E> {
        Ok(())
    }

    /// 触摸事件。
    fn touch_event(
        &mut self,
        _ctx: &mut Context,
        _phase: winit::event::TouchPhase,
        _x: f64,
        _y: f64,
    ) -> Result<(), E> {
        Ok(())
    }

    /// 窗口大小变化事件。
    fn resize_event(
        &mut self,
        _ctx: &mut Context,
        _width: f32,
        _height: f32,
    ) -> Result<(), E> {
        Ok(())
    }

    /// 窗口焦点获取/失去事件。
    fn focus_event(&mut self, _ctx: &mut Context, _gained: bool) -> Result<(), E> {
        Ok(())
    }

    /// 退出事件。
    ///
    /// 返回 `Ok(true)` 取消退出。
    fn quit_event(&mut self, _ctx: &mut Context) -> Result<bool, E> {
        Ok(false)
    }

    /// 当某个事件处理器返回错误时调用。
    ///
    /// 返回 `true` 将使错误致命并退出事件循环。
    fn on_error(&mut self, _ctx: &mut Context, _origin: ErrorOrigin, _e: E) -> bool {
        true
    }
}

/// 错误来源，标识哪个事件处理器出错。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorOrigin {
    Update,
    Draw,
    KeyDown,
    KeyUp,
    TextInput,
    MouseButtonDown,
    MouseButtonUp,
    MouseMotion,
    RawMouseMotion,
    MouseWheel,
    MouseEnterOrLeave,
    Touch,
    Resize,
    Focus,
    Quit,
}

impl std::fmt::Display for ErrorOrigin {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ErrorOrigin::Update => write!(f, "update"),
            ErrorOrigin::Draw => write!(f, "draw"),
            ErrorOrigin::KeyDown => write!(f, "key_down_event"),
            ErrorOrigin::KeyUp => write!(f, "key_up_event"),
            ErrorOrigin::TextInput => write!(f, "text_input_event"),
            ErrorOrigin::MouseButtonDown => write!(f, "mouse_button_down_event"),
            ErrorOrigin::MouseButtonUp => write!(f, "mouse_button_up_event"),
            ErrorOrigin::MouseMotion => write!(f, "mouse_motion_event"),
            ErrorOrigin::RawMouseMotion => write!(f, "raw_mouse_motion_event"),
            ErrorOrigin::MouseWheel => write!(f, "mouse_wheel_event"),
            ErrorOrigin::MouseEnterOrLeave => write!(f, "mouse_enter_or_leave"),
            ErrorOrigin::Touch => write!(f, "touch_event"),
            ErrorOrigin::Resize => write!(f, "resize_event"),
            ErrorOrigin::Focus => write!(f, "focus_event"),
            ErrorOrigin::Quit => write!(f, "quit_event"),
        }
    }
}

// ── 内部 ApplicationHandler 实现 ──

/// winit 0.30 `ApplicationHandler` 的适配层，桥接到 `EventHandler` trait。
///
/// `state_builder` 在 `resumed` 中 `Context` 创建完成后被调用一次，
/// 以允许用户在创建 `Context`（窗口/图形/音频已就绪）后初始化游戏状态。
struct App<S: EventHandler, F: FnOnce(&mut Context) -> S> {
    ctx: Option<Context>,
    state: Option<S>,
    state_builder: Option<F>,
    conf: Conf,
    // Exiting the winit loop is not evidence that device setup or a frame succeeded.
    fatal: Option<BootError>,
}

/// 内部宏：调用事件方法并处理错误。
macro_rules! call_event {
    ($fatal:expr, $state:expr, $ctx:expr, $expr:expr, $origin:ident) => {
        if let Err(e) = $expr {
            let origin = ErrorOrigin::$origin;
            let message = e.to_string();
            if $state.on_error($ctx, origin, e) {
                $ctx.continuing = false;
                $fatal.get_or_insert_with(|| BootError::Generic(format!("{origin}: {message}")));
            }
        }
    };
}

/// 尝试处理退出逻辑。
fn try_quit<S: EventHandler>(
    state: &mut S,
    ctx: &mut Context,
    event_loop: &ActiveEventLoop,
    fatal: &mut Option<BootError>,
) {
    match state.quit_event(ctx) {
        Ok(true) => {
            ctx.quit_requested = false;
        }
        Ok(false) => {
            ctx.continuing = false;
            event_loop.exit();
        }
        Err(e) => {
            let message = e.to_string();
            if state.on_error(ctx, ErrorOrigin::Quit, e) {
                fatal.get_or_insert_with(|| BootError::Generic(format!("Quit: {message}")));
                ctx.continuing = false;
                event_loop.exit();
            }
        }
    }
}

impl<S: EventHandler, F: FnOnce(&mut Context) -> S> ApplicationHandler for App<S, F> {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        // 仅首次创建（移动端可能多次调用）
        if self.ctx.is_some() {
            return;
        }

        let attrs = context::build_window_attributes(&self.conf);
        let window = match event_loop.create_window(attrs) {
            Ok(w) => Arc::new(w),
            Err(e) => {
                log::error!("Failed to create window: {e}");
                self.fatal = Some(BootError::Generic(format!("Failed to create window: {e}")));
                event_loop.exit();
                return;
            }
        };

        if self.conf.window_mode.fullscreen {
            window.set_fullscreen(Some(winit::window::Fullscreen::Borderless(None)));
        }

        let gfx = match pollster::block_on(GraphicsContext::new(Arc::clone(&window), &self.conf)) {
            Ok(g) => g,
            Err(e) => {
                log::error!("Failed to create graphics context: {e}");
                self.fatal = Some(e);
                event_loop.exit();
                return;
            }
        };

        let audio = match AudioContext::new() {
            Ok(a) => a,
            Err(e) => {
                log::error!("Failed to create audio context: {e}");
                self.fatal = Some(e);
                event_loop.exit();
                return;
            }
        };

        // egui 集成在窗口/图形就绪后创建（与 Context 同生命周期）。
        #[cfg(feature = "egui")]
        let egui = Some(crate::egui_ui::EguiState::new(&gfx));

        let mut ctx = Context {
            gfx,
            audio,
            time: TimeContext::new(),
            keyboard: KeyboardContext::new(),
            mouse: MouseContext::new(),
            conf: self.conf.clone(),
            #[cfg(feature = "egui")]
            egui,
            continuing: true,
            quit_requested: false,
        };

        // 调用 state builder：允许用户拿到已就绪的 ctx 初始化游戏状态。
        let builder = self
            .state_builder
            .take()
            .expect("state builder called exactly once");
        let state = builder(&mut ctx);
        self.ctx = Some(ctx);
        self.state = Some(state);
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: winit::window::WindowId,
        event: WindowEvent,
    ) {
        // 解构以同时借用 ctx 和 state
        let App {
            ctx, state, fatal, ..
        } = self;
        let (ctx, state) = match (ctx.as_mut(), state.as_mut()) {
            (Some(c), Some(s)) => (c, s),
            _ => return,
        };

        if !ctx.continuing {
            event_loop.exit();
            return;
        }

        // 转发给 egui（若启用）：egui-winit 收集输入、更新光标、处理 IME 等。
        // 若 egui 消费了该事件（如点击 UI 面板、输入框聚焦），则不再分发给游戏，
        // 避免"点 UI 同时开枪"之类的冲突。窗口事件仍由本循环处理（Resized 等）。
        #[cfg(feature = "egui")]
        {
            if let Some(egui_state) = ctx.egui.as_mut() {
                let consumed = egui_state.on_window_event(&ctx.gfx, &event);
                if consumed {
                    return;
                }
            }
        }

        match event {
            WindowEvent::CloseRequested => {
                try_quit(state, ctx, event_loop, fatal);
            }

            WindowEvent::Resized(new_size) => {
                ctx.gfx.resize(new_size);
                #[cfg(feature = "egui")]
                if let Some(egui_state) = ctx.egui.as_mut() {
                    egui_state.on_resize(new_size.width, new_size.height);
                }
                ctx.keyboard
                    .set_modifiers(winit::keyboard::ModifiersState::empty());
                call_event!(
                    fatal,
                    state,
                    ctx,
                    state.resize_event(ctx, new_size.width as f32, new_size.height as f32),
                    Resize
                );
            }

            WindowEvent::Focused(gained) => {
                call_event!(fatal, state, ctx, state.focus_event(ctx, gained), Focus);
            }

            WindowEvent::KeyboardInput {
                event: key_event,
                is_synthetic: false,
                ..
            } => {
                if let PhysicalKey::Code(keycode) = key_event.physical_key {
                    ctx.keyboard.set_key(keycode, key_event.state);
                }
                match key_event.state {
                    ElementState::Pressed => {
                        call_event!(
                            fatal,
                            state,
                            ctx,
                            state.key_down_event(ctx, key_event.clone(), key_event.repeat),
                            KeyDown
                        );
                    }
                    ElementState::Released => {
                        call_event!(
                            fatal,
                            state,
                            ctx,
                            state.key_up_event(ctx, key_event.clone()),
                            KeyUp
                        );
                    }
                }
            }

            WindowEvent::ModifiersChanged(mods) => {
                ctx.keyboard.set_modifiers(mods.state());
            }

            WindowEvent::MouseInput {
                state: btn_state,
                button,
                ..
            } => {
                ctx.mouse.set_button(button, btn_state);
                let (x, y) = ctx.mouse.position;
                match btn_state {
                    ElementState::Pressed => {
                        call_event!(
                            fatal,
                            state,
                            ctx,
                            state.mouse_button_down_event(ctx, button, x, y),
                            MouseButtonDown
                        );
                    }
                    ElementState::Released => {
                        call_event!(
                            fatal,
                            state,
                            ctx,
                            state.mouse_button_up_event(ctx, button, x, y),
                            MouseButtonUp
                        );
                    }
                }
            }

            WindowEvent::CursorMoved { position, .. } => {
                let x = position.x as f32;
                let y = position.y as f32;
                let dx = x - ctx.mouse.position.0;
                let dy = y - ctx.mouse.position.1;
                ctx.mouse.set_position(x, y);
                ctx.mouse.add_delta(dx, dy);
                call_event!(
                    fatal,
                    state,
                    ctx,
                    state.mouse_motion_event(ctx, x, y, dx, dy),
                    MouseMotion
                );
            }

            WindowEvent::CursorEntered { .. } => {
                ctx.mouse.cursor_in_window = true;
                call_event!(
                    fatal,
                    state,
                    ctx,
                    state.mouse_enter_or_leave(ctx, true),
                    MouseEnterOrLeave
                );
            }

            WindowEvent::CursorLeft { .. } => {
                ctx.mouse.cursor_in_window = false;
                call_event!(
                    fatal,
                    state,
                    ctx,
                    state.mouse_enter_or_leave(ctx, false),
                    MouseEnterOrLeave
                );
            }

            WindowEvent::MouseWheel { delta, .. } => {
                let (dx, dy) = match delta {
                    MouseScrollDelta::LineDelta(x, y) => (x, y),
                    MouseScrollDelta::PixelDelta(pos) => (pos.x as f32, pos.y as f32),
                };
                ctx.mouse.add_wheel(dx, dy);
                call_event!(
                    fatal,
                    state,
                    ctx,
                    state.mouse_wheel_event(ctx, dx, dy),
                    MouseWheel
                );
            }

            WindowEvent::Touch(touch) => {
                call_event!(
                    fatal,
                    state,
                    ctx,
                    state.touch_event(ctx, touch.phase, touch.location.x, touch.location.y),
                    Touch
                );
            }

            WindowEvent::RedrawRequested => {
                // 处理退出请求
                if ctx.quit_requested {
                    try_quit(state, ctx, event_loop, fatal);
                    if !ctx.continuing {
                        return;
                    }
                }

                if !ctx.continuing {
                    event_loop.exit();
                    return;
                }

                // 每帧更新
                ctx.time.tick();
                call_event!(fatal, state, ctx, state.update(ctx), Update);
                if ctx.continuing {
                    call_event!(fatal, state, ctx, state.draw(ctx), Draw);
                }

                // 帧结束重置状态
                ctx.keyboard.end_frame();
                ctx.mouse.end_frame();
            }

            _ => {}
        }
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: winit::event::DeviceId,
        event: DeviceEvent,
    ) {
        let App {
            ctx, state, fatal, ..
        } = self;
        let (ctx, state) = match (ctx.as_mut(), state.as_mut()) {
            (Some(c), Some(s)) => (c, s),
            _ => return,
        };

        if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event {
            call_event!(
                fatal,
                state,
                ctx,
                state.raw_mouse_motion_event(ctx, dx, dy),
                RawMouseMotion
            );
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        // 持续请求重绘以保持游戏循环运行
        if let Some(ctx) = &self.ctx {
            ctx.gfx.window.request_redraw();
        }
    }
}

/// 启动游戏事件循环。
///
/// 使用 winit 0.30 的 `ApplicationHandler` + `EventLoop::run_app` 架构。
/// 窗口与 `Context`（图形/音频/输入子系统）在事件循环的 `resumed` 阶段创建，
/// 之后立即调用 `state_builder` 初始化游戏状态。
///
/// # 参数
///
/// * `conf` - 通过 [`ContextBuilder`](crate::ContextBuilder) 构建的配置
/// * `event_loop` - winit 事件循环
/// * `state_builder` - 接收已就绪的 `&mut Context`，返回实现 [`EventHandler`] 的游戏状态
pub fn run<S, F>(
    conf: Conf,
    event_loop: winit::event_loop::EventLoop<()>,
    state_builder: F,
) -> Result<(), BootError>
where
    S: EventHandler + 'static,
    F: FnOnce(&mut Context) -> S + 'static,
{
    let mut app = App {
        ctx: None,
        state: None,
        state_builder: Some(state_builder),
        conf,
        fatal: None,
    };
    event_loop.run_app(&mut app)?;
    app.fatal.map_or(Ok(()), Err)
}

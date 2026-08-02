use crate::conf::{Conf, WindowMode};
use crate::error::BootError;
use crate::graphics::GraphicsContext;
use crate::input::{KeyboardContext, MouseContext};
use crate::time::TimeContext;

/// 游戏上下文，聚合所有子系统。
///
/// 这是框架的核心枢纽，包含图形、音频、输入、时间等子系统。
/// 用户通过 `EventHandler` trait 方法的 `ctx` 参数获取访问权。
pub struct Context {
    /// 图形子系统
    pub gfx: GraphicsContext,
    /// 音频子系统
    pub audio: crate::audio::AudioContext,
    /// 时间子系统
    pub time: TimeContext,
    /// 键盘输入
    pub keyboard: KeyboardContext,
    /// 鼠标输入
    pub mouse: MouseContext,
    /// 当前配置
    pub conf: Conf,
    /// egui 集成（feature = "egui" 时存在；事件循环自动转发事件，
    /// 用户可在 update/draw 中通过 `ctx.egui` 构建与渲染 UI）。
    #[cfg(feature = "egui")]
    pub egui: Option<crate::egui_ui::EguiState>,
    pub(crate) continuing: bool,
    pub(crate) quit_requested: bool,
}

impl Context {
    /// 请求退出游戏循环。
    ///
    /// 在下一个帧开始时触发 `quit_event`，默认情况下将退出循环。
    pub fn request_quit(&mut self) {
        self.quit_requested = true;
    }

    /// 游戏循环是否应继续运行。
    pub fn is_continuing(&self) -> bool {
        self.continuing && !self.quit_requested
    }
}

impl std::fmt::Debug for Context {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Context")
            .field("conf", &self.conf)
            .field("continuing", &self.continuing)
            .finish_non_exhaustive()
    }
}

/// 上下文构建器，用于配置并创建事件循环。
///
/// 窗口在事件循环启动后由 `ApplicationHandler::can_create_surfaces` 内部创建。
///
/// # 示例
///
/// ```no_run
/// use bootstarp_render::{ContextBuilder, WindowMode};
///
/// let (conf, event_loop) = ContextBuilder::new("my_game", "author")
///     .window_mode(WindowMode::default().dimensions(1024.0, 768.0))
///     .build()
///     .unwrap();
/// ```
pub struct ContextBuilder {
    conf: Conf,
    #[allow(dead_code)]
    game_id: String,
    #[allow(dead_code)]
    author: String,
}

impl ContextBuilder {
    /// 创建新的构建器。
    pub fn new(game_id: &str, author: &str) -> Self {
        Self {
            conf: Conf::default(),
            game_id: game_id.into(),
            author: author.into(),
        }
    }

    /// 设置窗口模式。
    pub fn window_mode(mut self, mode: WindowMode) -> Self {
        // 同步标题
        self.conf.window_setup.title = mode.title.clone();
        self.conf.window_mode = mode;
        self
    }

    /// 设置窗口高级选项。
    pub fn window_setup(mut self, setup: crate::conf::WindowSetup) -> Self {
        self.conf.window_setup = setup;
        self
    }

    /// 直接设置完整配置。
    pub fn conf(mut self, conf: Conf) -> Self {
        self.conf = conf;
        self
    }

    /// 构建配置和 winit 事件循环。
    ///
    /// 窗口创建延迟到事件循环内部（`ApplicationHandler::can_create_surfaces`），
    /// 符合 winit 0.30 的新架构。
    pub fn build(self) -> Result<(Conf, winit::event_loop::EventLoop<()>), BootError> {
        let event_loop = winit::event_loop::EventLoop::new()?;
        Ok((self.conf, event_loop))
    }
}

/// 根据 `Conf` 创建 winit `WindowAttributes`。
pub(crate) fn build_window_attributes(conf: &Conf) -> winit::window::WindowAttributes {
    let wm = &conf.window_mode;
    let ws = &conf.window_setup;
    let mut attrs = winit::window::WindowAttributes::default()
        .with_title(&ws.title)
        .with_inner_size(winit::dpi::LogicalSize::new(wm.width, wm.height))
        .with_resizable(wm.resizable)
        .with_decorations(ws.decorations)
        .with_transparent(ws.transparent);

    if ws.always_on_top {
        attrs = attrs.with_window_level(winit::window::WindowLevel::AlwaysOnTop);
    }

    if wm.min_width > 0.0 && wm.min_height > 0.0 {
        attrs = attrs
            .with_min_inner_size(winit::dpi::LogicalSize::new(wm.min_width, wm.min_height));
    }
    if wm.max_width > 0.0 && wm.max_height > 0.0 {
        attrs = attrs
            .with_max_inner_size(winit::dpi::LogicalSize::new(wm.max_width, wm.max_height));
    }

    attrs
}

impl WindowMode {
    /// 设置窗口尺寸。
    pub fn dimensions(mut self, width: f32, height: f32) -> Self {
        self.width = width;
        self.height = height;
        self
    }

    /// 设置窗口标题（同步到 `WindowSetup.title`）。
    pub fn title(mut self, title: &str) -> Self {
        self.title = title.into();
        self
    }
}

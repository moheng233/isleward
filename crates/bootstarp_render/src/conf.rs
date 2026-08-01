use std::time::Duration;

/// 窗口模式配置。
#[derive(Debug, Clone)]
pub struct WindowMode {
    /// 窗口标题
    pub title: String,
    /// 窗口宽度（逻辑像素）
    pub width: f32,
    /// 窗口高度（逻辑像素）
    pub height: f32,
    /// 是否全屏
    pub fullscreen: bool,
    /// 是否可调整大小
    pub resizable: bool,
    /// 最小窗口尺寸
    pub min_width: f32,
    pub min_height: f32,
    /// 最大窗口尺寸 (0 = 无限制)
    pub max_width: f32,
    pub max_height: f32,
    /// VSync
    pub vsync: bool,
}

impl Default for WindowMode {
    fn default() -> Self {
        Self {
            title: "bootstarp game".into(),
            width: 800.0,
            height: 600.0,
            fullscreen: false,
            resizable: true,
            min_width: 320.0,
            min_height: 240.0,
            max_width: 0.0,
            max_height: 0.0,
            vsync: true,
        }
    }
}

/// 窗口高级设置。
#[derive(Debug, Clone)]
pub struct WindowSetup {
    /// 窗口标题
    pub title: String,
    /// 是否启用透明窗口
    pub transparent: bool,
    /// 是否无边框
    pub decorations: bool,
    /// 是否总在最前
    pub always_on_top: bool,
    /// 图标路径（预留）
    pub icon: Option<String>,
}

impl Default for WindowSetup {
    fn default() -> Self {
        Self {
            title: "bootstarp game".into(),
            transparent: false,
            decorations: true,
            always_on_top: false,
            icon: None,
        }
    }
}

/// 帧率控制配置。
#[derive(Debug, Clone)]
pub struct FpsConfig {
    /// 目标 FPS (0 = 无限制)
    pub target_fps: u32,
    /// 最大帧时间 (秒)，超过则跳过渲染
    pub max_frame_time: Duration,
}

impl Default for FpsConfig {
    fn default() -> Self {
        Self {
            target_fps: 0,
            max_frame_time: Duration::from_millis(100),
        }
    }
}

/// 总体配置。
#[derive(Debug, Clone, Default)]
pub struct Conf {
    /// 窗口模式
    pub window_mode: WindowMode,
    /// 窗口高级设置
    pub window_setup: WindowSetup,
    /// 帧率控制
    pub fps: FpsConfig,
}

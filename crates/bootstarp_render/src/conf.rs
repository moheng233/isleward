use std::time::Duration;

/// 图形后端选择策略。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum GraphicsBackend {
    /// 使用 wgpu 的默认后端选择策略。
    #[default]
    Auto,
    /// 只接受 Vulkan 的离散或集成 GPU，不回退至其他后端或软件适配器。
    StrictVulkan,
}

/// GPU pass 时间戳查询策略。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TimestampQueries {
    #[default]
    Disabled,
    /// 适配器支持时启用，否则保留该适配器。
    IfSupported,
    /// 设备必须支持 `TIMESTAMP_QUERY`，否则初始化失败。
    Required,
}

/// 窗口与离屏渲染共用的图形设备选项。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GraphicsOptions {
    pub backend: GraphicsBackend,
    pub timestamp_queries: TimestampQueries,
}

impl GraphicsOptions {
    /// 只接受实际 Vulkan GPU，不默认要求 timestamp query。
    pub const fn strict_vulkan() -> Self {
        Self {
            backend: GraphicsBackend::StrictVulkan,
            timestamp_queries: TimestampQueries::Disabled,
        }
    }

    /// 将 render/compute pass 时间戳查询设为硬要求或关闭。
    pub const fn with_timestamp_queries(mut self, enabled: bool) -> Self {
        self.timestamp_queries = if enabled {
            TimestampQueries::Required
        } else {
            TimestampQueries::Disabled
        };
        self
    }

    /// 适配器支持时启用时间戳查询；调用方可通过 `device.features()` 检查。
    pub const fn with_optional_timestamp_queries(mut self) -> Self {
        self.timestamp_queries = TimestampQueries::IfSupported;
        self
    }
}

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
    /// 图形设备选项（也可用 `BOOTSTARP_GPU_BACKEND=vulkan` 和
    /// `BOOTSTARP_GPU_TIMESTAMPS=1` 增加要求）。
    pub graphics: GraphicsOptions,
}

impl WindowMode {
    /// 设置图形设备选项。
    pub fn graphics(mut self, options: GraphicsOptions) -> Self {
        self.graphics = options;
        self
    }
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
            graphics: GraphicsOptions::default(),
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

use std::io;

use thiserror::Error;

/// 框架错误类型。
///
/// 各变体直接承载上游库的原始错误类型，`Display` 经 `#[error]` 桥接到
/// 原始错误的 `Display`，`#[from]` 自动生成转换，保留完整错误链。
#[derive(Debug, Error)]
pub enum BootError {
    /// winit 事件循环错误
    #[error("Event loop error: {0}")]
    EventLoop(#[from] winit::error::EventLoopError),
    /// wgpu 相关错误
    #[error("WGPU error: {0}")]
    Wgpu(#[from] WgpuError),
    /// 窗口状态操作错误（`set_cursor_grab`/`set_cursor_visible` 等返回
    /// `winit::error::ExternalError`，内部包裹 `OsError`，保留完整错误链）。
    #[error("Window error: {0}")]
    Window(#[from] winit::error::ExternalError),
    /// 音频错误
    #[error("Audio error: {0}")]
    Audio(#[from] AudioError),
    /// IO 错误
    #[error("IO error: {0}")]
    Io(#[from] io::Error),
    /// 配置错误
    #[error("Config error: {0}")]
    Config(String),
    /// 通用错误
    #[error("{0}")]
    Generic(String),
}

/// wgpu 相关的具体错误来源。
#[derive(Debug, Error)]
pub enum WgpuError {
    /// 创建表面失败
    #[error("{0}")]
    CreateSurface(#[from] wgpu::CreateSurfaceError),
    /// 请求适配器失败
    #[error("{0}")]
    RequestAdapter(#[from] wgpu::RequestAdapterError),
    /// 请求设备失败
    #[error("{0}")]
    RequestDevice(#[from] wgpu::RequestDeviceError),
    /// 适配器不支持所需 wgpu 特性（如线框调试显示的 `POLYGON_MODE_LINE`）。
    ///
    /// 携带缺失特性名与适配器描述（名称/驱动/后端），供上层直接展示
    /// （特性不可满足时明确失败，不静默降级退回无 feature 设备）。
    #[error("adapter does not support required feature `{feature}`: {adapter_info}")]
    UnsupportedFeature {
        /// 缺失的 wgpu 特性名（如 `POLYGON_MODE_LINE`）。
        feature: &'static str,
        /// 适配器描述（`name (backend: .., device_type: ..)`）。
        adapter_info: String,
    },
    /// 获取当前表面纹理超时
    #[error("surface acquire timed out")]
    SurfaceTimeout,
    /// 表面被遮挡（如窗口最小化）
    #[error("surface occluded")]
    SurfaceOccluded,
    /// 表面过时，需要重新 configure
    #[error("surface outdated, needs reconfigure")]
    SurfaceOutdated,
    /// 表面丢失，需要重建
    #[error("surface lost, needs recreate")]
    SurfaceLost,
    /// 表面校验错误
    #[error("surface validation error")]
    SurfaceValidation,
    /// 其他未预期的表面状态
    #[error("unexpected surface state: {0}")]
    SurfaceOther(String),
}

/// 音频相关的具体错误来源。
#[derive(Debug, Error)]
pub enum AudioError {
    /// 打开默认音频输出设备失败
    #[error("{0}")]
    OpenSink(#[from] rodio::stream::DeviceSinkError),
    /// 音频解码失败
    #[error("{0}")]
    Decode(#[from] rodio::decoder::DecoderError),
}

/// 简化的 GameResult 类型别名，使用 BootError 作为错误类型。
pub type GameResult<T = ()> = Result<T, BootError>;

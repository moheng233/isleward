use std::sync::Arc;

use winit::window::Window;

use crate::conf::Conf;
use crate::error::{BootError, WgpuError};

/// 图形上下文，管理 wgpu 设备、表面和渲染目标。
///
/// 所有 GPU 资源的中央管理器。
pub struct GraphicsContext {
    pub adapter_info: wgpu::AdapterInfo,
    /// 窗口句柄（Arc 共享）
    pub window: Arc<Window>,
    /// wgpu 设备
    pub device: wgpu::Device,
    /// wgpu 命令队列
    pub queue: wgpu::Queue,
    /// wgpu 表面（Arc 共享：可克隆出 'static 句柄供渲染世界调度上下文持有）
    pub surface: Arc<wgpu::Surface<'static>>,
    /// 表面配置
    pub config: wgpu::SurfaceConfiguration,
    /// 窗口物理尺寸
    pub size: winit::dpi::PhysicalSize<u32>,
    /// 表面纹理格式
    pub surface_format: wgpu::TextureFormat,
}

impl GraphicsContext {
    /// 创建图形上下文。
    pub(crate) async fn new(window: Arc<Window>, _conf: &Conf) -> Result<Self, BootError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let surface = instance
            .create_surface(Arc::clone(&window))
            .map_err(WgpuError::from)?;

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                compatible_surface: Some(&surface),
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await
            .map_err(WgpuError::from)?;

        // 线框调试显示依赖 `Features::POLYGON_MODE_LINE`（wgpu 30 native-only
        // feature）。先探测再条件请求：支持则把该 feature 加入 required_features；
        // 不支持则明确失败（不静默退回无 feature 设备，否则线框 pass 会在运行时
        // 触发 validation error，更难排查）。探测基于 `adapter.features()` 支持
        // 列表，不改 `Conf`、不加运行时开关。
        let supported_features = adapter.features();
        let required_features =
            if supported_features.contains(wgpu::Features::POLYGON_MODE_LINE) {
                wgpu::Features::default() | wgpu::Features::POLYGON_MODE_LINE
            } else {
                let info = adapter.get_info();
                return Err(WgpuError::UnsupportedFeature {
                    feature: "POLYGON_MODE_LINE",
                    adapter_info: format!(
                        "{} (backend: {:?}, device_type: {:?})",
                        info.name, info.backend, info.device_type
                    ),
                }
                .into());
            };

        // wgpu 30: request_device 只接受 DeviceDescriptor，不再有第二个 trace 参数
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_features,
                required_limits: wgpu::Limits::default(),
                label: None,
                memory_hints: Default::default(),
                experimental_features: wgpu::ExperimentalFeatures::default(),
                trace: Default::default(),
            })
            .await
            .map_err(WgpuError::from)?;

        let mut size = window.inner_size();
        // Windows 上 `create_window` 返回后窗口可能尚未完成首次布局/DPI 适配，
        // `inner_size()` 会短暂返回 0；wgpu 不允许 0 尺寸 surface。用配置的逻辑
        // 尺寸 × scale_factor 兜底（与 `WindowAttributes::with_inner_size` 一致）。
        if size.width == 0 || size.height == 0 {
            let scale = window.scale_factor().max(1.0);
            size = winit::dpi::PhysicalSize::new(
                (_conf.window_mode.width * scale as f32).max(1.0) as u32,
                (_conf.window_mode.height * scale as f32).max(1.0) as u32,
            );
            log::warn!(
                "窗口初始尺寸为 0，用配置尺寸兜底：{size:?}（scale={scale}）"
            );
        }
        let caps = surface.get_capabilities(&adapter);
        let surface_format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            width: size.width,
            height: size.height,
            present_mode: if _conf.window_mode.vsync {
                wgpu::PresentMode::Fifo
            } else {
                wgpu::PresentMode::Immediate
            },
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
            color_space: wgpu::SurfaceColorSpace::Auto,
        };

        surface.configure(&device, &config);

        Ok(Self {
            adapter_info: adapter.get_info(),
            window,
            device,
            queue,
            surface: Arc::new(surface),
            config,
            size,
            surface_format,
        })
    }

    /// 开始新一帧，获取表面纹理及其视图。
    ///
    /// 返回一个 [`Frame`]，通过 [`Frame::present`] 提交到屏幕。
    /// `present` 内部调用 `queue.present()`（wgpu 30 新 API）。
    pub fn acquire_frame(&self) -> Result<Frame<'_>, BootError> {
        let surface_tex = self.surface.get_current_texture();
        let surface_tex = extract_surface_texture(surface_tex)?;
        let view = surface_tex
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        Ok(Frame {
            surface_tex,
            view,
            queue: &self.queue,
        })
    }

    /// 处理窗口大小变化。
    pub fn resize(&mut self, new_size: winit::dpi::PhysicalSize<u32>) {
        if new_size.width > 0 && new_size.height > 0 {
            self.size = new_size;
            self.config.width = new_size.width;
            self.config.height = new_size.height;
            self.surface.configure(&self.device, &self.config);
        }
    }

    /// 获取窗口的宽高比。
    pub fn aspect_ratio(&self) -> f32 {
        self.size.width as f32 / self.size.height as f32
    }

    /// 获取绘制表面的大小（物理像素）。
    pub fn drawable_size(&self) -> (f32, f32) {
        (self.size.width as f32, self.size.height as f32)
    }
}

impl std::fmt::Debug for GraphicsContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GraphicsContext")
            .field("size", &self.size)
            .field("surface_format", &self.surface_format)
            .finish_non_exhaustive()
    }
}

/// 从 `CurrentSurfaceTexture` 中提取 `SurfaceTexture`。
fn extract_surface_texture(
    cst: wgpu::CurrentSurfaceTexture,
) -> Result<wgpu::SurfaceTexture, BootError> {
    // wgpu 30: CurrentSurfaceTexture 枚举
    // Success/Suboptimal → 成功获取 SurfaceTexture
    #[allow(unreachable_patterns)]
    match cst {
        wgpu::CurrentSurfaceTexture::Success(tex) => Ok(tex),
        wgpu::CurrentSurfaceTexture::Suboptimal(tex) => {
            // 建议重新 configure，但仍可用
            Ok(tex)
        }
        wgpu::CurrentSurfaceTexture::Timeout => {
            Err(BootError::Wgpu(WgpuError::SurfaceTimeout))
        }
        wgpu::CurrentSurfaceTexture::Occluded => {
            Err(BootError::Wgpu(WgpuError::SurfaceOccluded))
        }
        wgpu::CurrentSurfaceTexture::Outdated => {
            Err(BootError::Wgpu(WgpuError::SurfaceOutdated))
        }
        wgpu::CurrentSurfaceTexture::Lost => {
            Err(BootError::Wgpu(WgpuError::SurfaceLost))
        }
        wgpu::CurrentSurfaceTexture::Validation => {
            Err(BootError::Wgpu(WgpuError::SurfaceValidation))
        }
        other => Err(BootError::Wgpu(WgpuError::SurfaceOther(format!(
            "{other:?}"
        )))),
    }
}

/// 一帧渲染目标。
///
/// 持有当前帧的 `SurfaceTexture` 和视图引用。
/// 调用 [`Frame::present`] 通过 `Queue::present()` 提交（wgpu 30 新 API）。
pub struct Frame<'a> {
    surface_tex: wgpu::SurfaceTexture,
    view: wgpu::TextureView,
    queue: &'a wgpu::Queue,
}

impl Frame<'_> {
    /// 获取帧的纹理视图，用于创建渲染通道。
    pub fn view(&self) -> &wgpu::TextureView {
        &self.view
    }

    /// 提交帧到屏幕。
    ///
    /// wgpu 30: 调用 `Queue::present(surface_texture)`（替代 v29 的 `SurfaceTexture::present()`）。
    pub fn present(self) {
        self.queue.present(self.surface_tex);
    }
}

impl std::fmt::Debug for Frame<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Frame").finish_non_exhaustive()
    }
}


use std::sync::Arc;

use winit::window::Window;

use crate::conf::{Conf, GraphicsBackend, GraphicsOptions, TimestampQueries};
use crate::error::{BootError, WgpuError};

/// 使用与窗口相同的后端及设备特性检查创建的离屏设备。
pub struct OffscreenDevice {
    pub adapter_info: wgpu::AdapterInfo,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
}

impl OffscreenDevice {
    pub async fn new(options: GraphicsOptions) -> Result<Self, BootError> {
        let options = resolve_graphics_options(options)?;
        let instance = create_instance(options.backend)?;
        let (_, gpu) = request_gpu(&instance, None, options).await?;
        Ok(gpu)
    }

    pub fn new_blocking(options: GraphicsOptions) -> Result<Self, BootError> {
        pollster::block_on(Self::new(options))
    }
}

fn resolve_graphics_options(mut options: GraphicsOptions) -> Result<GraphicsOptions, BootError> {
    // 环境变量可以追加要求，但不能取消调用方显式选择的严格模式或时间戳。
    fn opt_in(key: &str, expected: &str) -> Result<bool, BootError> {
        match std::env::var(key) {
            Ok(value) if value == expected => Ok(true),
            Err(std::env::VarError::NotPresent) => Ok(false),
            _ => Err(BootError::Config(format!(
                "{key} must be unset or set to `{expected}`"
            ))),
        }
    }
    if opt_in("BOOTSTARP_GPU_BACKEND", "vulkan")? {
        options.backend = GraphicsBackend::StrictVulkan;
    }
    if opt_in("BOOTSTARP_GPU_TIMESTAMPS", "1")? {
        options.timestamp_queries = TimestampQueries::Required;
    }
    Ok(options)
}

fn create_instance(backend: GraphicsBackend) -> Result<wgpu::Instance, BootError> {
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    match backend {
        GraphicsBackend::Auto => {
            // 保持 macOS 默认路径不变；只有显式请求才创建 Vulkan instance。
            #[cfg(target_os = "macos")]
            descriptor.backends.remove(wgpu::Backends::VULKAN);
        }
        GraphicsBackend::StrictVulkan => {
            if !wgpu::Instance::enabled_backend_features().contains(wgpu::Backends::VULKAN) {
                return Err(BootError::Config(
                    "strict Vulkan requested, but wgpu was built without the Vulkan backend".into(),
                ));
            }
            descriptor.backends = wgpu::Backends::VULKAN;
        }
    }
    Ok(wgpu::Instance::new(descriptor))
}

fn is_hardware_vulkan(info: &wgpu::AdapterInfo) -> bool {
    info.backend == wgpu::Backend::Vulkan
        && matches!(
            info.device_type,
            wgpu::DeviceType::IntegratedGpu | wgpu::DeviceType::DiscreteGpu
        )
}

fn describe_adapter(info: &wgpu::AdapterInfo) -> String {
    format!(
        "{} (backend: {:?}, device_type: {:?}, driver: {} {}, vendor: {:#06x}, device: {:#06x})",
        info.name,
        info.backend,
        info.device_type,
        info.driver,
        info.driver_info,
        info.vendor,
        info.device,
    )
}

fn required_gpu_features(options: GraphicsOptions) -> [(wgpu::Features, &'static str); 2] {
    [
        // 线框 pass 固定依赖该 native feature，不支持时在初始化阶段明确失败。
        (wgpu::Features::POLYGON_MODE_LINE, "POLYGON_MODE_LINE"),
        (
            if options.timestamp_queries == TimestampQueries::Required {
                wgpu::Features::TIMESTAMP_QUERY
            } else {
                wgpu::Features::empty()
            },
            "TIMESTAMP_QUERY",
        ),
    ]
}

const VULKAN_RUNTIME_HINT: &str = if cfg!(target_os = "macos") {
    "check the Vulkan loader (libvulkan.1.dylib on DYLD_LIBRARY_PATH) and a compatible ICD \
     (e.g. MoltenVK; set VK_DRIVER_FILES to its ICD JSON); VK_LOADER_DEBUG=all can diagnose discovery"
} else {
    "check the Vulkan loader and hardware ICD (VK_DRIVER_FILES, VK_LOADER_DEBUG=all)"
};

async fn request_gpu(
    instance: &wgpu::Instance,
    surface: Option<&wgpu::Surface<'_>>,
    options: GraphicsOptions,
) -> Result<(wgpu::Adapter, OffscreenDevice), BootError> {
    let requirements = required_gpu_features(options);
    let adapter = match options.backend {
        GraphicsBackend::Auto => instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                compatible_surface: surface,
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await
            .map_err(WgpuError::from)?,
        GraphicsBackend::StrictVulkan => {
            let mut candidates = instance.enumerate_adapters(wgpu::Backends::VULKAN).await;
            if candidates.is_empty() {
                return Err(BootError::Generic(format!(
                    "strict Vulkan found no wgpu-compatible Vulkan adapter; {VULKAN_RUNTIME_HINT}"
                )));
            }
            // Prefer a discrete GPU, but inspect every candidate before failing (e.g. a
            // discrete GPU might not present to this surface or expose timestamp queries).
            candidates.sort_by_key(|adapter| {
                adapter.get_info().device_type != wgpu::DeviceType::DiscreteGpu
            });
            let mut rejected = Vec::new();
            candidates
                .into_iter()
                .find(|adapter| {
                    let info = adapter.get_info();
                    let supported = adapter.features();
                    let reason = if !is_hardware_vulkan(&info) {
                        Some("not a physical integrated/discrete Vulkan GPU".into())
                    } else if surface.is_some_and(|surface| !adapter.is_surface_supported(surface))
                    {
                        Some("cannot present to this window surface".into())
                    } else {
                        requirements.iter().find_map(|(feature, name)| {
                            (!supported.contains(*feature))
                                .then(|| format!("missing required feature `{name}`"))
                        })
                    };
                    if let Some(reason) = reason {
                        rejected.push(format!("{}: {reason}", describe_adapter(&info)));
                        false
                    } else {
                        true
                    }
                })
                .ok_or_else(|| {
                    BootError::Generic(format!(
                        "strict Vulkan rejected all adapters (no fallback): {}",
                        rejected.join("; ")
                    ))
                })?
        }
    };
    let adapter_info = adapter.get_info();
    let supported = adapter.features();
    let mut required_features = wgpu::Features::default();
    for (feature, name) in requirements {
        if !supported.contains(feature) {
            return Err(WgpuError::UnsupportedFeature {
                feature: name,
                adapter_info: describe_adapter(&adapter_info),
            }
            .into());
        }
        required_features |= feature;
    }
    if options.timestamp_queries == TimestampQueries::IfSupported {
        let timestamp_feature = wgpu::Features::TIMESTAMP_QUERY;
        required_features |= supported & timestamp_feature;
        if !supported.contains(timestamp_feature) {
            log::info!(
                "GPU timestamps unavailable on {}",
                describe_adapter(&adapter_info)
            );
        }
    }

    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            required_features,
            required_limits: wgpu::Limits::default(),
            default_queue: Default::default(),
            label: None,
            memory_hints: Default::default(),
            experimental_features: wgpu::ExperimentalFeatures::default(),
            trace: Default::default(),
        })
        .await
        .map_err(|err| {
            if options.backend == GraphicsBackend::StrictVulkan {
                BootError::Generic(format!(
                    "strict Vulkan could not create device on {} with {required_features:?}: {err}",
                    describe_adapter(&adapter_info)
                ))
            } else {
                WgpuError::from(err).into()
            }
        })?;
    log::info!(
        "GPU initialized: {}, requested features: {:?}",
        describe_adapter(&adapter_info),
        required_features,
    );
    Ok((
        adapter,
        OffscreenDevice {
            adapter_info,
            device,
            queue,
        },
    ))
}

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
    pub(crate) async fn new(window: Arc<Window>, conf: &Conf) -> Result<Self, BootError> {
        let options = resolve_graphics_options(conf.window_mode.graphics)?;
        let instance = create_instance(options.backend)?;
        let surface = instance
            .create_surface(Arc::clone(&window))
            .map_err(|err| {
                if options.backend == GraphicsBackend::StrictVulkan {
                    BootError::Generic(format!(
                        "strict Vulkan failed to create the window surface: {err}; {VULKAN_RUNTIME_HINT}"
                    ))
                } else {
                    WgpuError::from(err).into()
                }
            })?;
        let (
            adapter,
            OffscreenDevice {
                adapter_info,
                device,
                queue,
            },
        ) = request_gpu(&instance, Some(&surface), options).await?;

        let mut size = window.inner_size();
        // Windows 上 `create_window` 返回后窗口可能尚未完成首次布局/DPI 适配，
        // `inner_size()` 会短暂返回 0；wgpu 不允许 0 尺寸 surface。用配置的逻辑
        // 尺寸 × scale_factor 兜底（与 `WindowAttributes::with_inner_size` 一致）。
        if size.width == 0 || size.height == 0 {
            let scale = window.scale_factor().max(1.0);
            size = winit::dpi::PhysicalSize::new(
                (conf.window_mode.width * scale as f32).max(1.0) as u32,
                (conf.window_mode.height * scale as f32).max(1.0) as u32,
            );
            log::warn!("窗口初始尺寸为 0，用配置尺寸兜底：{size:?}（scale={scale}）");
        }
        let caps = surface.get_capabilities(&adapter);
        let surface_format = caps
            .formats
            .iter()
            .copied()
            .find(wgpu::TextureFormat::has_srgb_suffix)
            .or_else(|| caps.formats.first().copied())
            .ok_or_else(|| {
                WgpuError::SurfaceOther(format!(
                    "no surface texture formats on {}",
                    describe_adapter(&adapter_info)
                ))
            })?;
        let alpha_mode = caps.alpha_modes.first().copied().ok_or_else(|| {
            WgpuError::SurfaceOther(format!(
                "no surface alpha modes on {}",
                describe_adapter(&adapter_info)
            ))
        })?;
        let present_mode = if conf.window_mode.vsync {
            wgpu::PresentMode::Fifo
        } else {
            wgpu::PresentMode::Immediate
        };
        if !caps.present_modes.contains(&present_mode) {
            return Err(WgpuError::SurfaceOther(format!(
                "present mode {present_mode:?} unsupported on {}; supported modes: {:?}",
                describe_adapter(&adapter_info),
                caps.present_modes,
            ))
            .into());
        }

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            width: size.width,
            height: size.height,
            present_mode,
            alpha_mode,
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
            color_space: wgpu::SurfaceColorSpace::Auto,
        };

        surface.configure(&device, &config);

        Ok(Self {
            adapter_info,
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


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strict_backend_requires_integrated_or_discrete_vulkan_gpu() {
        use wgpu::{Backend, DeviceType};

        for hardware in [DeviceType::IntegratedGpu, DeviceType::DiscreteGpu] {
            assert!(is_hardware_vulkan(&wgpu::AdapterInfo::new(
                hardware,
                Backend::Vulkan
            )));
            assert!(!is_hardware_vulkan(&wgpu::AdapterInfo::new(
                hardware,
                Backend::Metal
            )));
        }
        for unverified in [DeviceType::Cpu, DeviceType::VirtualGpu, DeviceType::Other] {
            assert!(!is_hardware_vulkan(&wgpu::AdapterInfo::new(
                unverified,
                Backend::Vulkan
            )));
        }
    }

    #[test]
    fn timestamps_are_required_only_when_requested() {
        let strict = GraphicsOptions::strict_vulkan();
        assert!(required_gpu_features(strict)[1].0.is_empty());
        assert!(required_gpu_features(strict.with_optional_timestamp_queries())[1].0.is_empty());
        assert_eq!(
            required_gpu_features(strict.with_timestamp_queries(true))[1].0,
            wgpu::Features::TIMESTAMP_QUERY,
        );
    }
}

//! egui 集成（feature = "egui"）。
//!
//! 封装 egui-winit（输入/平台集成：IME、剪贴板、光标）+ egui-wgpu（wgpu 30 渲染），
//! 提供与 bootstarp 事件循环无缝对接的 [`EguiState`]。
//!
//! # 架构决策：用 egui-winit 而非自建桥接
//!
//! - egui-winit 负责把 winit 事件翻译成 `egui::RawInput`，并处理平台输出
//!   （光标图标、IME、剪贴板、打开链接、窗口命令等）。这些是容易出错的
//!   "平台胶水"，自建桥接会丢失且难以维护。
//! - 版本兼容性已验证：egui main 分支（0.35.0）依赖 `wgpu 30.0` + `winit 0.30.13`，
//!   与 bootstarp 完全一致。注意 crates.io 已发布的 0.35.0 锁定 wgpu 29，
//!   因此 `Cargo.toml` 必须用 git 依赖（见注释）。
//!
//! # 使用方式
//!
//! ```no_run
//! # #[cfg(feature = "egui")]
//! # {
//! use bootstarp_render::egui_ui::{egui, EguiState};
//! use bootstarp_render::event::EventHandler;
//! use bootstarp_render::{Context, GameResult};
//!
//! struct MyGame {
//!     egui: EguiState,
//!     counter: u32,
//! }
//!
//! impl EventHandler for MyGame {
//!     fn update(&mut self, ctx: &mut Context) -> GameResult {
//!         // 每帧：构建 UI（框架自动完成输入收集 + FullOutput 缓存 + 渲染）
//!         let raw = self.egui.take_egui_input(&ctx.gfx);
//!         self.egui.run(raw, |ui| {
//!             egui::CentralPanel::default().show_inside(ui, |ui| {
//!                 ui.heading("Hello from bootstarp + egui!");
//!                 if ui.button("Click me").clicked() {
//!                     self.counter += 1;
//!                 }
//!                 ui.label(format!("counter = {}", self.counter));
//!             });
//!         });
//!         Ok(())
//!     }
//!
//!     fn draw(&mut self, ctx: &mut Context) -> GameResult {
//!         let frame = ctx.gfx.acquire_frame()?;
//!         // ... 3D 渲染到 frame.view() ...
//!         self.egui.render(&ctx.gfx, &frame)?; // 叠加 egui（LoadOp::Load 保留 3D）
//!         frame.present();
//!         Ok(())
//!     }
//! }
//! # }
//! ```

use winit::raw_window_handle::HasDisplayHandle;

use crate::error::BootError;
use crate::graphics::{Frame, GraphicsContext};

/// 重导出 egui（与 egui-winit/wgpu 同版本）。
pub use egui;

/// egui 平台状态：输入桥接（egui-winit）+ 渲染器（egui-wgpu）。
pub struct EguiState {
    /// egui 上下文（构建 UI 的入口）。
    context: egui::Context,
    /// egui-winit 输入桥接（窗口事件 → egui RawInput，平台输出 → winit 命令）。
    winit_state: egui_winit::State,
    /// egui-wgpu 渲染器。
    renderer: egui_wgpu::Renderer,
    /// 上一次 [`Self::run`] 的完整输出（渲染阶段取用）。
    pending: Option<egui::FullOutput>,
}

impl std::fmt::Debug for EguiState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EguiState")
            .field("has_pending", &self.pending.is_some())
            .finish_non_exhaustive()
    }
}

impl EguiState {
    /// 创建 egui 状态。
    ///
    /// `gfx` 提供 device、surface format、window（显示目标与缩放因子）。
    /// 注意：egui-wgpu `Renderer::new` 与 winit `State::new` 均为 infallible
    /// （wgpu 对象创建失败时 panic，与 wgpu 惯例一致）。
    pub fn new(gfx: &GraphicsContext) -> Self {
        let context = egui::Context::default();
        let winit_state = egui_winit::State::new(
            context.clone(),
            egui::ViewportId::ROOT,
            gfx.window.as_ref() as &dyn HasDisplayHandle,
            Some(gfx.window.scale_factor() as f32),
            gfx.window.theme(),
            None,
        );
        let renderer = egui_wgpu::Renderer::new(
            &gfx.device,
            gfx.surface_format,
            egui_wgpu::RendererOptions {
                msaa_samples: 1, // egui 自带 feather 抗锯齿，无需 MSAA
                depth_stencil_format: None,
                dithering: true,
                ..Default::default()
            },
        );
        Self {
            context,
            winit_state,
            renderer,
            pending: None,
        }
    }

    /// 获取 egui 上下文（构建 UI 时用容器如 `CentralPanel` 挂载）。
    pub fn ctx(&self) -> &egui::Context {
        &self.context
    }

    /// 收集本帧的 egui 原始输入（时间、屏幕尺寸、光标位置、事件等）。
    ///
    /// 应在每帧 `update` 中调用一次，结果传给 [`Self::run`]。
    pub fn take_egui_input(&mut self, gfx: &GraphicsContext) -> egui::RawInput {
        self.winit_state.take_egui_input(&gfx.window)
    }

    /// 转发 winit 窗口事件给 egui（由事件循环自动调用）。
    ///
    /// 返回 `true` 表示 egui 消费了该事件（如点击 UI 面板、焦点在输入框），
    /// 事件循环将不再把事件分发给游戏逻辑。
    pub fn on_window_event(
        &mut self,
        gfx: &GraphicsContext,
        event: &winit::event::WindowEvent,
    ) -> bool {
        self.winit_state
            .on_window_event(&gfx.window, event)
            .consumed
    }

    /// 运行 egui：输入 → 构建 UI（`ui` 闭包，操作根 `Ui`）→ 缓存 [`egui::FullOutput`]。
    ///
    /// 在 `take_egui_input` 之后、`render` 之前调用。`ui` 闭包直接操作根 `Ui`
    /// （egui 0.35 官方模式：`ctx.run_ui(raw_input, |ui| ...)`）：
    ///
    /// ```no_run
    /// # #[cfg(feature = "egui")]
    /// # {
    /// use bootstarp_render::egui_ui::{egui, EguiState};
    /// # let mut egui_state: EguiState = unimplemented!();
    /// # let raw = egui::RawInput::default();
    /// egui_state.run(raw, |ui| {
    ///     egui::CentralPanel::default().show_inside(ui, |ui| {
    ///         ui.heading("Hello");
    ///     });
    /// });
    /// # }
    /// ```
    ///
    /// 需要 `&egui::Context` 的场景（自定义 `Window` 定位等）可用 `ui.ctx()` 获取。
    pub fn run(&mut self, raw_input: egui::RawInput, ui: impl FnMut(&mut egui::Ui)) {
        let full = self.context.run_ui(raw_input, ui);
        self.pending = Some(full);
    }

    /// 渲染 egui 到当前帧之上（`LoadOp::Load` 保留 3D 内容）。
    ///
    /// 在 `frame.present()` 之前调用；同时处理平台输出（光标、剪贴板、IME 等）。
    pub fn render(
        &mut self,
        gfx: &GraphicsContext,
        frame: &Frame,
    ) -> Result<(), BootError> {
        let Some(full) = self.pending.take() else {
            // 允许用户跳过 egui 渲染（如纯 3D 帧），不做任何事
            return Ok(());
        };
        // 解构以移出 `textures_delta`（epaint 要求必须被消费，否则 drop 时 panic：
        // "Dropped TexturesDelta with N unapplied deltas"——默认字体纹理每首帧必含 1 个 delta）。
        let egui::FullOutput {
            platform_output,
            shapes,
            mut textures_delta,
            pixels_per_point,
            ..
        } = full;

        let pixels_per_point = if pixels_per_point > 0.0 {
            pixels_per_point
        } else {
            gfx.window.scale_factor() as f32
        };
        let size_in_pixels = [gfx.size.width.max(1), gfx.size.height.max(1)];

        // 处理平台输出：光标图标、IME、剪贴板、打开链接、窗口命令等。
        self.winit_state
            .handle_platform_output(&gfx.window, platform_output);

        // 应用纹理增量（新/变更纹理，如默认字体纹理）：必须在绘制前上传 GPU。
        // 注意 `set` 为 HashMap<TextureId, SmallVec<[ImageDelta; 1]>>：同一纹理可含多个 delta。
        for (id, deltas) in &textures_delta.set {
            for delta in deltas {
                self.renderer.update_texture(&gfx.device, &gfx.queue, *id, delta);
            }
        }

        // 网格化 egui 图形（文本/形状 → GPU 顶点）。
        let paint_jobs = self.context.tessellate(shapes, pixels_per_point);

        let screen_descriptor = egui_wgpu::ScreenDescriptor {
            size_in_pixels,
            pixels_per_point,
        };

        let mut encoder = gfx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("egui encoder"),
            });
        // 上传 vertex/index 数据并更新 uniform。
        let _ = self.renderer.update_buffers(
            &gfx.device,
            &gfx.queue,
            &mut encoder,
            &paint_jobs,
            &screen_descriptor,
        );
        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("egui pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: frame.view(),
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load, // 保留 3D 内容
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
                multiview_mask: None,
            });
            // egui-wgpu 要求 RenderPass<'static>（callback 回调可能引用外部资源）。
            // forget_lifetime 是官方推荐做法：pass 内部持有引用的资源，
            // 唯一的代价是编码器上的错误由运行时而非编译期捕获。
            let mut pass = pass.forget_lifetime();
            self.renderer.render(&mut pass, &paint_jobs, &screen_descriptor);
        }
        gfx.queue.submit([encoder.finish()]);
        // 绘制完成后释放废弃纹理（egui 语义：set 在绘制前应用，free 在绘制后回收）。
        for id in &textures_delta.free {
            self.renderer.free_texture(id);
        }
        // 消费完成必须清空：`TexturesDelta::drop` 断言 `is_empty()`（epaint 强制
        // 集成方处理全部 delta；`update_texture`/`free_texture` 仅借用，条目仍留存）。
        textures_delta.clear();
        Ok(())
    }

    /// 窗口 resize 通知（若渲染器需要重建资源）。
    pub fn on_resize(&mut self, _width: u32, _height: u32) {
        // 当前 egui-wgpu 按每帧 ScreenDescriptor 渲染，无需缓存尺寸；
        // 保留此钩子供未来版本需要（如固定尺寸纹理）。
    }

    /// 是否有待渲染的 egui 输出（上次 `run` 后未渲染）。
    pub fn has_pending(&self) -> bool {
        self.pending.is_some()
    }
}

//! ECS ↔ Render 融合桥接层：主线程驱动 RenderWorld，Extract 同步窗口。
//!
//! 把 [`bootstarp_render`] 的回调式 [`EventHandler`] 转接到 ECS 驱动：内部持有
//! [`ClientApp`]，在 **主线程** winit 帧循环里驱动 ClientSystem / RenderSystem，
//! 并在二者之间打开 **Extract 同步窗口**（ClientWorld → RenderWorld 纯数据拷贝，§4.1）。
//!
//! ## 线程模型（DESIGN.md §6）
//!
//! - **RenderWorld 跑主线程**（winit/wgpu 帧循环，部分平台强制渲染在主线程）。
//!   `draw()` 在主线程构造 [`RenderFrame`]（帧渲染句柄），驱动 RenderSystem。
//! - **ClientWorld**：本模块默认与主线程同跑（`update()` 驱动）；若需独立客户端模拟线程，
//!   游戏可自行 spawn 线程持有 ClientApp 的客户端半侧并 `run_client_loop`，经通道与主线程交互。
//!
//! ## 每帧时序（主线程）
//!
//! ```text
//! update():  注入 InputSnapshot → ClientApp.tick_client() → 移除 InputSnapshot
//! draw():    构造 RenderFrame → extract(client→render) → ClientApp.frame_render(&mut frame)
//!            （各 RenderSystem 用 frame 自主 acquire/present）
//! ```
//!
//! ## 调度上下文 vs 资源
//!
//! - [`RenderFrame`]：渲染世界的**调度上下文**（组件之外），draw 帧内构造、帧末析构，
//!   以 `&mut RenderFrame` 传给各 RenderSystem。它持有 `Arc` 共享的 GPU 句柄（'static），
//!   故能作为 `RenderWorld::Ctx`。
//! - [`InputSnapshot`]：输入走 **Resource** 注入 ClientWorld（'static、跨帧语义），不用 ctx。

use std::sync::Arc;

use bootstarp_ecs::World;
use bootstarp_ecs::prelude::WorldResourceExt;
use bootstarp_render::wgpu;
use bootstarp_render::winit;
use bootstarp_render::{Context, EventHandler, GameResult, KeyboardContext, MouseContext};

use crate::app::ClientApp;

// ===========================================================================
// RenderFrame：RenderWorld 的调度上下文（主线程帧渲染句柄）
// ===========================================================================

/// RenderWorld 调度上下文：主线程在帧内构造的渲染句柄。
///
/// 持有 `Arc` 共享的 GPU 资源（'static、Send + Sync），故能作为 `RenderWorld::Ctx`
/// 跨帧以 `&mut RenderFrame` 传给各 RenderSystem。RenderSystem 用它自主完成
/// acquire_frame → 录制命令 → present 的完整渲染帧。
///
/// 字段均为廉价克隆的句柄（`Device`/`Queue`/`Arc<Surface>` 内部共享），不构成所有权负担。
#[derive(Clone)]
pub struct RenderFrame {
    /// wgpu 设备（内部 Arc，廉价克隆）。
    pub device: wgpu::Device,
    /// wgpu 命令队列（内部 Arc，廉价克隆）。
    pub queue: wgpu::Queue,
    /// wgpu 表面（Arc 共享）。RenderSystem 用它 `get_current_texture()` 取帧。
    pub surface: Arc<wgpu::Surface<'static>>,
    /// 表面纹理格式（创建渲染管线/pass 用）。
    pub surface_format: wgpu::TextureFormat,
    /// 当前绘制表面尺寸（物理像素）。
    pub size: (u32, u32),
}

impl RenderFrame {
    /// 从 GraphicsContext 捕获帧渲染句柄（主线程，帧内有效语义）。
    pub fn capture(gfx: &bootstarp_render::GraphicsContext) -> Self {
        RenderFrame {
            device: gfx.device.clone(),
            queue: gfx.queue.clone(),
            surface: Arc::clone(&gfx.surface),
            surface_format: gfx.surface_format,
            size: (gfx.size.width, gfx.size.height),
        }
    }

    /// 获取当前帧表面纹理（acquire）。
    ///
    /// 返回 `None` 当表面超时/被遮挡/丢失等（系统可选择跳过本帧）。
    pub fn acquire(&self) -> Option<wgpu::SurfaceTexture> {
        use wgpu::CurrentSurfaceTexture as Cst;
        match self.surface.get_current_texture() {
            Cst::Success(t) | Cst::Suboptimal(t) => Some(t),
            other => {
                log::warn!("surface acquire failed: {other:?}");
                None
            }
        }
    }

    /// present 一个已渲染的表面纹理（wgpu 30：`Queue::present`）。
    pub fn present(&self, tex: wgpu::SurfaceTexture) {
        self.queue.present(tex);
    }

    /// 宽高比。
    pub fn aspect_ratio(&self) -> f32 {
        let (w, h) = self.size;
        if h == 0 { 1.0 } else { w as f32 / h as f32 }
    }
}

// ===========================================================================
// InputSnapshot：输入快照 Resource（注入 ClientWorld）
// ===========================================================================

/// 输入快照：一帧的键盘 + 鼠标状态（作为 Resource 注入 ClientWorld）。
///
/// ClientSystem 用 `world.resource::<InputSnapshot>()` 查询输入。
/// 直接复用渲染框架的 [`KeyboardContext`]/[`MouseContext`]（均已 `Clone`）。
#[derive(Debug, Clone)]
pub struct InputSnapshot {
    /// 键盘输入快照。
    pub keyboard: KeyboardContext,
    /// 鼠标输入快照。
    pub mouse: MouseContext,
}

impl InputSnapshot {
    /// 从 Context 抓取当前输入快照。
    fn capture(ctx: &Context) -> Self {
        InputSnapshot {
            keyboard: ctx.keyboard.clone(),
            mouse: ctx.mouse.clone(),
        }
    }
}

// ===========================================================================
// Extract 回调
// ===========================================================================

/// Extract 同步窗口回调：在 draw 阶段、渲染系统运行前执行。
///
/// 接收 ClientWorld（读）与 RenderWorld（写）的可变引用 + 帧渲染句柄，
/// 从 ClientWorld 拷贝渲染所需的最小数据集到 RenderWorld（§4.1：唯一同步窗口，纯数据拷贝）。
///
/// 返回 `GameResult` 以便 Extract 失败时走 `on_error`。
pub type ExtractFn =
    Box<dyn FnMut(&mut World, &mut World, &RenderFrame) -> GameResult + Send>;

/// 默认 Extract：不做任何拷贝（RenderWorld 自含渲染数据时使用）。
fn noop_extract(_c: &mut World, _r: &mut World, _f: &RenderFrame) -> GameResult {
    Ok(())
}

// ===========================================================================
// EcsHandler：EventHandler 适配器，主线程驱动 ClientApp
// ===========================================================================

/// ECS 驱动的 [`EventHandler`]：把主线程 winit 帧循环转接到 [`ClientApp`] 的系统调度。
///
/// 游戏不直接实现 `EventHandler`，而是构建 `ClientApp`（注册 Client/Render 系统），
/// 由本适配器在主线程帧循环里驱动。
///
/// # 类型参数
///
/// * `G` - 游戏自定义状态（可选）。需要跨系统共享的任意游戏数据（如 GPU 渲染管线）；
///   不需要时用 `()`。存于 [`EcsHandler::game`]，经事件钩子/Extract 访问。
///
/// 帧更新钩子：在 `tick_client` 之前执行，接收 ClientApp、游戏状态与 Context。
///
/// 游戏在此驱动「服务器模拟 + S2C 同步」等每帧逻辑（如 `server.tick()` → 通道下发 →
/// 写入 ClientWorld），随后框架注入输入快照并驱动 ClientSystem。
pub type UpdateFn<G> =
    Box<dyn FnMut(&mut ClientApp, &mut G, &mut Context) -> GameResult + Send>;

pub struct EcsHandler<G = ()> {
    app: ClientApp,
    extract: ExtractFn,
    on_update: Option<UpdateFn<G>>,
    /// 游戏自定义状态，随 handler 存活。
    pub game: G,
}

impl<G> EcsHandler<G> {
    /// 用已构建的 [`ClientApp`] 与游戏状态创建适配器（默认空 Extract）。
    pub fn new(app: ClientApp, game: G) -> Self {
        EcsHandler {
            app,
            extract: Box::new(noop_extract),
            on_update: None,
            game,
        }
    }

    /// 设置 Extract 同步窗口回调。
    pub fn with_extract(
        mut self,
        extract: impl FnMut(&mut World, &mut World, &RenderFrame) -> GameResult + Send + 'static,
    ) -> Self {
        self.extract = Box::new(extract);
        self
    }

    /// 设置帧更新钩子（在 tick_client 前驱动 server/sync 等）。
    pub fn with_update(
        mut self,
        f: impl FnMut(&mut ClientApp, &mut G, &mut Context) -> GameResult + Send + 'static,
    ) -> Self {
        self.on_update = Some(Box::new(f));
        self
    }

    /// 访问内部 ClientApp（如手动驱动 / 访问世界）。
    pub fn app(&mut self) -> &mut ClientApp {
        &mut self.app
    }
}

impl<G: Send + 'static> EventHandler for EcsHandler<G> {
    fn update(&mut self, ctx: &mut Context) -> GameResult {
        // 游戏钩子：驱动 server 模拟 + S2C 同步（写入 ClientWorld）
        if let Some(mut f) = self.on_update.take() {
            let r = f(&mut self.app, &mut self.game, ctx);
            self.on_update = Some(f);
            r?;
        }

        // 注入输入快照 → 驱动 ClientSystem → 移除
        let snapshot = InputSnapshot::capture(ctx);
        self.app.client_world().insert_resource(snapshot);
        self.app.tick_client();
        self.app.client_world().remove_resource::<InputSnapshot>();
        Ok(())
    }

    fn draw(&mut self, ctx: &mut Context) -> GameResult {
        // 主线程构造帧渲染句柄（RenderWorld 调度上下文）
        let mut frame = RenderFrame::capture(&ctx.gfx);

        // Extract 同步窗口：ClientWorld → RenderWorld 纯数据拷贝
        let (client_world, render_world) = self.app.worlds_mut();
        (self.extract)(client_world, render_world, &frame)?;

        // 驱动 RenderSystem（各系统用 frame 自主 acquire/present）
        self.app.frame_render(&mut frame);
        Ok(())
    }
}

// ===========================================================================
// 入口函数
// ===========================================================================

/// 便捷入口：构建并启动 ECS 驱动的游戏循环（无自定义游戏状态）。
///
/// `build_app` 接收已就绪的 `&mut Context`（窗口/GPU 已初始化）与构建器，
/// 注册好系统；本函数负责 `build()` 并在主线程启动帧循环。
pub fn run<F>(
    conf: bootstarp_render::Conf,
    event_loop: winit::event_loop::EventLoop<()>,
    build_app: F,
) -> Result<(), bootstarp_render::BootError>
where
    F: FnOnce(&mut Context, &mut crate::app::ClientAppBuilder) + 'static,
{
    run_with(conf, event_loop, build_app, |_| (), |h| h)
}

/// 完整入口：构建并启动 ECS 驱动的游戏循环，携带游戏状态 `G`，并可配置钩子。
///
/// - `build_app`：注册系统到 `ClientAppBuilder`。
/// - `make_game`：用已就绪的 `&mut Context` 构造游戏状态 `G`（如服务器 App、GPU 管线）。
/// - `configure`：对 [`EcsHandler`] 挂 Extract（[`EcsHandler::with_extract`]）与
///   帧更新钩子（[`EcsHandler::with_update`]）；用 `|h| h` 表示不挂钩子。
pub fn run_with<G, F, M, Cfg>(
    conf: bootstarp_render::Conf,
    event_loop: winit::event_loop::EventLoop<()>,
    build_app: F,
    make_game: M,
    configure: Cfg,
) -> Result<(), bootstarp_render::BootError>
where
    G: Send + 'static,
    F: FnOnce(&mut Context, &mut crate::app::ClientAppBuilder) + 'static,
    M: FnOnce(&mut Context) -> G + 'static,
    Cfg: FnOnce(EcsHandler<G>) -> EcsHandler<G> + 'static,
{
    let mut build_app = Some(build_app);
    let mut make_game = Some(make_game);
    let mut configure = Some(configure);

    bootstarp_render::event::run(conf, event_loop, move |ctx| {
        let mut builder = ClientApp::builder();
        (build_app.take().unwrap())(ctx, &mut builder);
        let app = builder
            .build()
            .expect("ClientApp schedule build failed (cycle or missing dependency)");
        let game = (make_game.take().unwrap())(ctx);
        let handler = EcsHandler::new(app, game);
        (configure.take().unwrap())(handler)
    })
}

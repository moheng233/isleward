//! 可选真实 FIFO 窗口。严格核对物理交换链大小；关窗/丢失不能算作完整回放。
use crate::{Result, bench::Bench, cli::Options};
use bootstarp_render::{
    BootError, Context, ContextBuilder, EventHandler, GraphicsOptions, OffscreenDevice, WindowMode,
    event, winit::dpi::PhysicalSize,
};
use std::{
    cell::Cell,
    rc::Rc,
    time::{Duration, Instant},
};
struct App {
    bench: std::result::Result<Bench, String>,
    size: PhysicalSize<u32>,
    success: Rc<Cell<bool>>,
    started: bool,
    wait: Instant,
}
impl EventHandler for App {
    fn draw(&mut self, ctx: &mut Context) -> std::result::Result<(), BootError> {
        let start = Instant::now();
        let b = self
            .bench
            .as_mut()
            .map_err(|e| BootError::Generic(e.clone()))?;
        let actual = ctx.gfx.window.inner_size();
        if actual != self.size
            || ctx.gfx.config.width != self.size.width
            || ctx.gfx.config.height != self.size.height
        {
            if self.started || self.wait.elapsed() > Duration::from_secs(4) {
                return Err(BootError::Generic(format!(
                    "窗口非请求物理尺寸 {:?}, actual={actual:?}, configured={}x{}",
                    self.size, ctx.gfx.config.width, ctx.gfx.config.height
                )));
            }
            return Ok(());
        }
        let surface = ctx.gfx.acquire_frame()?;
        let size = surface.view().texture().size();
        if (size.width, size.height) != (self.size.width, self.size.height) {
            return Err(BootError::Generic("获取的交换链尺寸不一致".into()));
        }
        self.started = true;
        b.frame(start, Some(surface.view()))
            .map_err(|e| BootError::Generic(e.to_string()))?;
        let call = Instant::now();
        surface.present();
        b.presented(call, Instant::now());
        if b.done() {
            b.finish().map_err(|e| BootError::Generic(e.to_string()))?;
            self.success.set(true);
            ctx.request_quit();
        }
        Ok(())
    }
    fn quit_event(&mut self, _: &mut Context) -> std::result::Result<bool, BootError> {
        if self.success.get() {
            Ok(false)
        } else {
            Err(BootError::Generic("窗口在回放完成前关闭".into()))
        }
    }
}
pub fn run(o: Options) -> Result<()> {
    let (w, h) = o.present;
    let size = PhysicalSize::new(w, h);
    let success = Rc::new(Cell::new(false));
    let signal = success.clone();
    let win = WindowMode {
        resizable: false,
        vsync: true,
        ..Default::default()
    }
    .dimensions(w as f32, h as f32)
    .title("Isleward | Mechanical replay")
    .graphics(GraphicsOptions::strict_vulkan());
    let (conf, ev) = ContextBuilder::new("mechanical_replay", "isleward")
        .window_mode(win)
        .build()?;
    event::run(conf, ev, move |ctx| {
        ctx.gfx.window.set_min_inner_size(Some(size));
        ctx.gfx.window.set_max_inner_size(Some(size));
        if ctx.gfx.size != size
            && let Some(actual) = ctx.gfx.window.request_inner_size(size)
        {
            ctx.gfx.resize(actual);
        }
        let gpu = OffscreenDevice {
            adapter_info: ctx.gfx.adapter_info.clone(),
            device: ctx.gfx.device.clone(),
            queue: ctx.gfx.queue.clone(),
        };
        let bench = Bench::new(gpu, o, Some(ctx.gfx.surface_format)).map_err(|e| e.to_string());
        App {
            bench,
            size,
            started: false,
            success: signal,
            wait: Instant::now(),
        }
    })?;
    if !success.get() {
        return Err("窗口没有成功完成".into());
    }
    Ok(())
}

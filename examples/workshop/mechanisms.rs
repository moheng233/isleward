use super::{
    AntiAliasing, BootError, Camera, Context, ContextBuilder, DVec3, EventHandler, GameResult,
    InputLayer, KeyCode, KeyEvent, OverlayFrame, Path, PhysicalKey, Publication, RenderScene,
    RenderView, ViewTiming, WgpuError, WindowMode,
    capture::{CaptureTarget, FORMAT, FrameReadbacks, HEIGHT, WIDTH},
    event, scene_materials,
};
use crate::logic::mechanisms::{Bench, Cargo, Coupling, Input, MAX_RPM, PIVOT, STEP_SECONDS};
use bootstarp_render::{GraphicsOptions, OffscreenDevice, winit::dpi::PhysicalSize};
use bootstarp_ui::{Ui, iced_winit::runtime::Action};
use isleward_render::debug::DebugDraw;
use std::f64::consts::TAU;

mod check;
mod display;
#[cfg(test)]
mod tests;

pub(super) fn run(directory: Option<&Path>, aa: AntiAliasing) -> GameResult {
    let console = Console::new().map_err(BootError::Generic)?;
    if let Some(dir) = directory {
        return Station::capture(console, aa, dir);
    }
    let (config, events) = ContextBuilder::new("workshop", "isleward")
        .window_mode(
            WindowMode::default()
                .dimensions(1280., 800.)
                .title("体素工坊 · 转台试验台"),
        )
        .build()?;
    event::run(config, events, move |ctx| {
        Station::new(Ui::new(&ctx.gfx, console, display::settings()), aa)
    })
}

struct Console {
    bench: Bench,
    input: Input,
    paused: bool,
    elapsed: f64,
    error: Option<String>,
    camera: Camera,
    distance: f64,
    fresh_world: bool,
}

impl Console {
    fn new() -> Result<Self, String> {
        let mut bench = Bench::new()?;
        let input = bench.input();
        bench.step(input)?;
        Ok(Self {
            bench,
            input,
            paused: false,
            elapsed: 0.,
            error: None,
            camera: Camera {
                position: PIVOT,
                yaw: 0.98,
                pitch: -0.61,
                up: DVec3::Z,
                fov_y: isleward_render::FOV_Y,
                width: 0,
                height: 0,
            },
            distance: 6.2,
            fresh_world: true,
        })
    }

    fn tick(&mut self) {
        match self.bench.step(self.input) {
            Ok(_) => self.error = None,
            Err(e) => {
                self.error = Some(e);
                self.paused = true;
                self.input = self.bench.input();
                self.elapsed = 0.;
            }
        }
    }

    fn advance(&mut self, seconds: f64) {
        if self.paused {
            return;
        }
        self.elapsed += seconds;
        while self.elapsed >= STEP_SECONDS {
            self.elapsed -= STEP_SECONDS;
            self.tick();
        }
    }

    fn zoom(&mut self, steps: f64) {
        self.distance = (self.distance * 0.91_f64.powf(steps)).clamp(2.5, 12.);
    }

    fn press(&mut self, code: KeyCode, repeat: bool) {
        use KeyCode::*;
        match code {
            KeyA => self.camera.yaw -= 0.1,
            KeyD => self.camera.yaw += 0.1,
            KeyW => self.camera.pitch = (self.camera.pitch - 0.1).max(-1.55),
            KeyS => self.camera.pitch = (self.camera.pitch + 0.1).min(-0.06),
            Equal => self.zoom(1.),
            Minus => self.zoom(-1.),
            ArrowLeft => self.input.rpm = (self.input.rpm - 1).max(-MAX_RPM),
            ArrowRight => self.input.rpm = (self.input.rpm + 1).min(MAX_RPM),
            _ if repeat => (),
            Space => {
                self.paused = !self.paused;
                self.elapsed = 0.;
            }
            Period => {
                self.paused = true;
                self.elapsed = 0.;
                self.tick();
            }
            KeyR => match Self::new() {
                Ok(new) => *self = new,
                Err(e) => {
                    self.error = Some(e);
                    self.paused = true;
                }
            },
            Digit1 | Digit2 => {
                self.input.powered = false;
                self.input.coupling = if code == Digit1 {
                    Coupling::Free
                } else {
                    Coupling::Bearing
                };
            }
            Digit3 => self.input.coupling = Coupling::Motor,
            KeyE if self.input.coupling == Coupling::Motor => self.input.powered ^= true,
            KeyQ => self.input.rpm = -self.input.rpm,
            Digit0 => self.input.rpm = 0,
            KeyT => self.input.cargo = Some(Cargo::Timber),
            KeyG => self.input.cargo = Some(Cargo::Steel),
            KeyC => self.input.cargo = None,
            _ => (),
        }
    }

    fn frame(&mut self, size: PhysicalSize<u32>) {
        let cam = &mut self.camera;
        cam.resize(size.width, size.height);
        let forward = cam.forward();
        let right = forward.cross(DVec3::Z).normalize();
        let offset = display::PANEL * display::scale(size) / f64::from(size.height);
        let distance = self.distance / (size.width as f64 / size.height as f64 - offset).min(1.);
        let center = PIVOT - 0.85 * DVec3::Z;
        cam.position = center + distance * (0.70 * offset * right - forward);
    }

    fn dial(&self, rotation: glam::DQuat) -> DebugDraw {
        let mut draw = DebugDraw::default();
        let center = PIVOT - 0.74 * DVec3::Z;
        let color = if self.bench.input().powered {
            [0.02, 1., 0.77, 1.]
        } else {
            [0.98, 0.75, 0.36, 1.]
        };
        let w = display::scale(PhysicalSize::new(self.camera.width, self.camera.height)) as f32;
        for i in 0..60 {
            let (s, c) = (TAU * i as f64 / 60.).sin_cos();
            let d = DVec3::new(c, s, 0.);
            let major = i % 5 == 0;
            let start = if major { 1.54 } else { 1.62 };
            draw.line(
                center + start * d,
                center + 1.68 * d,
                [0.96, 0.95, 0.84, 0.9],
                if major { 2.4 * w } else { w },
            );
        }
        let d = rotation * DVec3::X;
        let p = PIVOT + rotation * (0.255 * DVec3::Z) + d * 0.85;
        let side = rotation * DVec3::Y * 0.11;
        draw.polygon(
            &[p + d * 0.12, p - d * 0.14 + side, p - d * 0.14 - side],
            color,
        );
        draw
    }
}

struct Station {
    ui: Ui<Console>,
    aa: AntiAliasing,
    graphics: Option<(RenderScene, RenderView)>,
}

impl Station {
    fn new(ui: Ui<Console>, aa: AntiAliasing) -> Self {
        Self {
            ui,
            aa,
            graphics: None,
        }
    }

    fn render(
        &mut self,
        d: &wgpu::Device,
        q: &wgpu::Queue,
        output: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        size: PhysicalSize<u32>,
    ) -> GameResult {
        self.ui.resize(size, display::scale(size));
        let console = &mut self.ui.program;
        if self.graphics.is_none() || console.fresh_world {
            let scene = RenderScene::with_materials(d, q, &scene_materials())
                .map_err(BootError::Generic)?;
            let view = RenderView::new(d, format, size.width, size.height, self.aa);
            self.graphics = Some((scene, view));
            console.fresh_world = false;
        }
        let (scene, view) = self.graphics.as_mut().unwrap();
        if (console.camera.width, console.camera.height) != (size.width, size.height) {
            view.view.resize(d, size.width, size.height);
        }
        console.frame(size);
        let states = console.bench.snapshots();
        let publication = scene
            .prepare(
                console.bench.meter().tick,
                &states.iter().collect::<Vec<_>>(),
                &console.camera,
            )
            .map_err(BootError::Generic)?;
        if publication != Publication::Current {
            return Err(BootError::Generic(format!(
                "试验台几何未就绪 {publication:?}"
            )));
        }
        let draw = console.dial(states[1].pose.rotation);
        view.submit_debug(
            scene,
            &console.camera,
            output,
            ViewTiming::default(),
            OverlayFrame::default(),
            &draw,
        )?;
        self.ui.draw_to(output);
        Ok(())
    }

    fn capture(console: Console, aa: AntiAliasing, dir: &Path) -> GameResult {
        use KeyCode::*;
        let gpu = OffscreenDevice::new_blocking(GraphicsOptions::default())?;
        let target = CaptureTarget::new(&gpu.device);
        let size = PhysicalSize::new(WIDTH, HEIGHT);
        let ui = Ui::offscreen(
            &gpu,
            FORMAT,
            size,
            display::scale(size),
            console,
            display::settings(),
        );
        let mut station = Self::new(ui, aa);
        check::controls(&mut station.ui).map_err(BootError::Generic)?;
        let mut reads = FrameReadbacks::default();
        std::fs::create_dir(dir).map_err(|e| BootError::Generic(e.to_string()))?;
        for (name, keys, ticks) in [
            ("initial", &[][..], 0),
            ("driven", &[KeyE, KeyT], 95),
            ("reverse", &[KeyQ, KeyG], 180),
            ("released", &[Digit1], 40),
        ] {
            let console = &mut station.ui.program;
            for &key in keys {
                console.press(key, false);
            }
            for _ in 0..ticks {
                console.tick();
                if let Some(e) = console.error.take() {
                    return Err(BootError::Generic(e));
                }
            }
            let meter = console.bench.meter();
            println!("{name} {meter:?}");
            station.render(&gpu.device, &gpu.queue, target.view(), FORMAT, size)?;
            reads
                .enqueue(
                    &gpu.device,
                    &gpu.queue,
                    &target,
                    dir.join(format!("{name}-{}.ppm", meter.tick)),
                )
                .map_err(|e| BootError::Generic(e.to_string()))?;
        }
        reads
            .finish_sync(&gpu.device)
            .map_err(|e| BootError::Generic(e.to_string()))
    }
}

impl EventHandler for Station {
    fn input_layer(&mut self) -> Option<&mut dyn InputLayer> {
        Some(&mut self.ui)
    }

    fn update(&mut self, ctx: &mut Context) -> GameResult {
        for action in self.ui.take_host_actions() {
            if matches!(action, Action::Exit) {
                ctx.request_quit();
            }
        }
        self.ui.program.advance(ctx.time.delta.as_secs_f64());
        Ok(())
    }

    fn key_down_event(&mut self, ctx: &mut Context, key: KeyEvent, repeat: bool) -> GameResult {
        match key.physical_key {
            PhysicalKey::Code(KeyCode::Escape) => ctx.request_quit(),
            PhysicalKey::Code(code) => self.ui.program.press(code, repeat),
            _ => (),
        }
        Ok(())
    }

    fn focus_event(&mut self, _: &mut Context, gained: bool) -> GameResult {
        if !gained {
            self.ui.program.paused = true;
            self.ui.program.elapsed = 0.;
        }
        Ok(())
    }

    fn mouse_wheel_event(&mut self, _: &mut Context, _: f32, y: f32) -> GameResult {
        self.ui.program.zoom(y as f64);
        Ok(())
    }

    fn draw(&mut self, ctx: &mut Context) -> GameResult {
        let g = &ctx.gfx;
        let size = g.window.inner_size();
        if size.width == 0 || size.height == 0 {
            return Ok(());
        }
        let frame = match g.acquire_frame() {
            Ok(frame) => frame,
            Err(BootError::Wgpu(WgpuError::SurfaceTimeout | WgpuError::SurfaceOccluded)) => {
                return Ok(());
            }
            Err(BootError::Wgpu(WgpuError::SurfaceOutdated | WgpuError::SurfaceLost)) => {
                g.surface.configure(&g.device, &g.config);
                return Ok(());
            }
            Err(e) => return Err(e),
        };
        self.render(&g.device, &g.queue, frame.view(), g.surface_format, size)?;
        frame.present();
        Ok(())
    }
}

use crate::workshop::capture::{CaptureTarget, FORMAT, FrameReadbacks, HEIGHT, WIDTH};
use bootstarp_render::{
    BootError, Context, ContextBuilder, EventHandler, GameResult, GraphicsOptions, OffscreenDevice,
    WindowMode,
    error::WgpuError,
    event,
    winit::{
        dpi::PhysicalSize,
        event::KeyEvent,
        keyboard::{KeyCode, PhysicalKey},
    },
};
use bootstarp_ui::{InputLayer, Ui, iced_winit::runtime::Action};
use glam::DVec3;
use isleward::scenes::scene_materials;
use isleward_physics_test::{Replay, ReplayFrame, replay};
use isleward_render::{
    AntiAliasing, Camera, OverlayFrame, RenderScene, RenderView, ViewTiming,
    debug::{DebugDraw, Depth, Marker},
};
use std::{ffi::OsString, path::Path};

mod display;

pub fn run(args: Vec<OsString>) -> GameResult {
    let (file, capture) = match &args[..] {
        [file] => (file, None),
        [file, flag, dir] if flag == "--capture-dir" => (file, Some(Path::new(dir))),
        _ => {
            return Err(BootError::Config(
                "workshop --pvs-replay FILE.pvs [--capture-dir NEW_DIRECTORY]".into(),
            ));
        }
    };
    let replay = replay(Path::new(file)).map_err(BootError::Config)?;
    if let Some((_, reason)) = &replay.failure {
        eprintln!("{reason}");
    }
    let player = Player::new(replay);
    if let Some(dir) = capture {
        return Viewer::capture(player, dir);
    }
    let (config, events) = ContextBuilder::new("workshop", "isleward")
        .window_mode(
            WindowMode::default()
                .dimensions(1280., 800.)
                .title("体素工坊 · 物理回放"),
        )
        .build()?;
    event::run(config, events, move |ctx| {
        Viewer::new(Ui::new(&ctx.gfx, player, display::settings()))
    })
}

struct Player {
    data: Replay,
    focus: usize,
    tick: usize,
    playing: bool,
    elapsed: f64,
    center: DVec3,
    distance: f64,
    camera: Camera,
}

impl Player {
    fn new(data: Replay) -> Self {
        let frames = &data.frames;
        let focus = data
            .failure
            .as_ref()
            .map(|f| f.0)
            .or_else(|| frames.iter().position(|f| !f.contacts.is_empty()))
            .unwrap_or(0);
        let mut min = DVec3::splat(f64::INFINITY);
        let mut max = -min;
        for b in frames[0].bodies.iter().filter(|b| !b.prescribed) {
            for leaf in &*b.colliders {
                let p = b.pose.point((leaf.min + leaf.max) * 0.5);
                let r = DVec3::splat(leaf.min.distance(leaf.max) * 0.5);
                min = min.min(p - r);
                max = max.max(p + r);
            }
        }
        let center = (min + max) * 0.5;
        Self {
            data,
            focus,
            tick: focus,
            playing: false,
            elapsed: 0.,
            center,
            distance: (max - min).max_element().max(0.75) * 1.5,
            camera: Camera {
                position: center,
                yaw: 0.96,
                pitch: -0.46,
                up: DVec3::Z,
                fov_y: isleward_render::FOV_Y,
                width: 0,
                height: 0,
            },
        }
    }

    fn seek(&mut self, tick: usize) {
        self.tick = tick.min(self.data.frames.len() - 1);
        self.playing = false;
        self.elapsed = 0.;
    }

    fn press(&mut self, key: KeyCode, repeat: bool) {
        use KeyCode::*;
        match key {
            ArrowLeft => self.seek(self.tick.saturating_sub(1)),
            ArrowRight => self.seek(self.tick + 1),
            Home => self.seek(0),
            End => self.seek(self.data.frames.len() - 1),
            KeyF => self.seek(self.focus),
            Space if !repeat => {
                if self.tick + 1 == self.data.frames.len() {
                    self.seek(0);
                }
                self.playing = !self.playing;
            }
            KeyA => self.camera.yaw -= 0.1,
            KeyD => self.camera.yaw += 0.1,
            KeyW => self.camera.pitch = (self.camera.pitch - 0.1).max(-1.55),
            KeyS => self.camera.pitch = (self.camera.pitch + 0.1).min(1.55),
            Equal => self.distance = (self.distance * 0.9).max(0.1),
            Minus => self.distance = (self.distance / 0.9).min(100.),
            _ => (),
        }
    }
}

struct Viewer {
    ui: Ui<Player>,
    graphics: Option<(RenderScene, RenderView)>,
}

impl Viewer {
    fn new(ui: Ui<Player>) -> Self {
        Self { ui, graphics: None }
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
        let player = &mut self.ui.program;
        let cam = &mut player.camera;
        if self.graphics.is_none() {
            let scene = RenderScene::with_materials(d, q, &scene_materials())
                .map_err(BootError::Generic)?;
            let view = RenderView::new(d, format, size.width, size.height, AntiAliasing::default());
            self.graphics = Some((scene, view));
        }
        let (scene, view) = self.graphics.as_mut().unwrap();
        if (cam.width, cam.height) != (size.width, size.height) {
            cam.resize(size.width, size.height);
            view.view.resize(d, size.width, size.height);
        }
        cam.position = player.center - player.distance * cam.forward();
        scene.prepare(0, &[], cam).map_err(BootError::Generic)?;
        let frame = &player.data.frames[player.tick];
        let draw = geometry(frame);
        if draw.is_full() {
            return Err(BootError::Generic("回放绘图超限".into()));
        }
        view.submit_debug(
            scene,
            cam,
            output,
            ViewTiming::default(),
            OverlayFrame::default(),
            &draw,
        )?;
        self.ui.draw_to(output);
        Ok(())
    }

    fn capture(player: Player, dir: &Path) -> GameResult {
        let gpu = OffscreenDevice::new_blocking(GraphicsOptions::default())?;
        let target = CaptureTarget::new(&gpu.device);
        let size = PhysicalSize::new(WIDTH, HEIGHT);
        let mut viewer = Self::new(Ui::offscreen(
            &gpu,
            FORMAT,
            size,
            display::scale(size),
            player,
            display::settings(),
        ));
        let mut reads = FrameReadbacks::default();
        std::fs::create_dir(dir).map_err(|e| BootError::Generic(e.to_string()))?;
        for (name, i) in [
            ("initial", 0),
            ("contact", viewer.ui.program.focus),
            ("final", viewer.ui.program.data.frames.len() - 1),
        ] {
            viewer.ui.program.seek(i);
            viewer.render(&gpu.device, &gpu.queue, target.view(), FORMAT, size)?;
            reads
                .enqueue(
                    &gpu.device,
                    &gpu.queue,
                    &target,
                    dir.join(format!("{name}-{i}.ppm")),
                )
                .map_err(|e| BootError::Generic(e.to_string()))?;
        }
        reads
            .finish_sync(&gpu.device)
            .map_err(|e| BootError::Generic(e.to_string()))
    }
}

fn geometry(frame: &ReplayFrame) -> DebugDraw {
    let mut draw = DebugDraw::default();
    draw.set_depth(Depth::Always);
    for b in &frame.bodies {
        let (ink, w) = if b.prescribed {
            ([0.015, 0.075, 0.16, 0.65], 1.3)
        } else if b.sleeping {
            ([0.01, 0.36, 0.28, 1.], 2.6)
        } else {
            ([0.64, 0.026, 0.16, 1.], 2.6)
        };
        for leaf in &*b.colliders {
            if let Some(hull) = &leaf.hull {
                for &(i, j) in &hull.edges {
                    draw.line(
                        b.pose.point(hull.vertices[i]),
                        b.pose.point(hull.vertices[j]),
                        ink,
                        w,
                    );
                }
            } else {
                draw.box_edges(
                    leaf.min,
                    leaf.max,
                    b.pose.translation,
                    b.pose.rotation,
                    ink,
                    w,
                );
            }
        }
        if !b.prescribed {
            draw.marker(b.center(), Marker::Center, ink, 14.);
        }
    }
    let peak = frame
        .contacts
        .iter()
        .map(|r| r.normal_impulse)
        .fold(0_f64, f64::max);
    for r in &frame.contacts {
        let j = r.normal * r.normal_impulse + r.friction_impulse;
        let ink = [1., 0.25, 0.01, 1.];
        draw.marker(r.point, Marker::Dot, ink, 8.);
        if peak > 0. {
            draw.arrow(r.point, r.point + j * (0.16 / peak), ink, 3.);
        }
    }
    draw
}

impl EventHandler for Viewer {
    fn input_layer(&mut self) -> Option<&mut dyn InputLayer> {
        Some(&mut self.ui)
    }

    fn update(&mut self, ctx: &mut Context) -> GameResult {
        for action in self.ui.take_host_actions() {
            if matches!(action, Action::Exit) {
                ctx.request_quit();
            }
        }
        let player = &mut self.ui.program;
        if player.playing {
            player.elapsed += ctx.time.delta.as_secs_f64() * 60.;
            player.tick = (player.tick + player.elapsed as usize).min(player.data.frames.len() - 1);
            player.elapsed = player.elapsed.fract();
            player.playing = player.tick + 1 < player.data.frames.len();
        }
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

#[test]
fn seeks_reuse_recorded_frames_and_keep_contact_focus() {
    use crate::logic::{SmallStepConfig, mechanisms::STEP_SECONDS};
    use KeyCode::*;
    use bootstarp_ui::Program;
    use display::Message;

    let input = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("crates/isleward_physics_test/tests/fixtures/overhang.pvs");
    let mut player = Player::new(replay(&input).unwrap());
    assert_eq!(player.data.failure, None);
    assert_eq!(player.tick, 1);
    let contacts = &player.data.frames[player.tick].contacts;
    let substeps = SmallStepConfig::default().substeps;
    assert_eq!(contacts.len(), substeps);
    let h = STEP_SECONDS / substeps as f64;
    for (i, contact) in contacts.iter().enumerate() {
        assert_eq!((contact.first, contact.second), (2, 1));
        assert!((i as f64 * h..(i + 1) as f64 * h).contains(&contact.time));
        assert!(contact.normal_impulse > 0.);
    }
    player.press(End, false);
    player.press(ArrowRight, false);
    assert_eq!(player.tick, 4200);
    player.press(Space, false);
    player.press(Space, true);
    assert!(player.playing && player.tick == 0);
    player.press(ArrowLeft, false);
    assert!(!player.playing && player.tick == 0);
    player.press(KeyF, false);
    assert_eq!(player.tick, 1);
    assert!(!geometry(&player.data.frames[player.tick]).is_empty());

    let _ = player.update(Message::Press(End));
    assert_eq!(player.tick, 4200);
    let _ = player.update(Message::Press(Space));
    assert!(player.playing && player.tick == 0);
    let _ = player.update(Message::Seek(1234));
    assert!(!player.playing && player.tick == 1234);
    let _ = player.update(Message::Press(KeyF));
    assert_eq!(player.tick, player.focus);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn transport_handles_clicks_and_scrubbing_across_viewports() {
    use bootstarp_render::winit::{
        dpi::PhysicalPosition,
        event::{DeviceId, ElementState, MouseButton, WindowEvent},
    };
    use bootstarp_ui::InputStatus;

    let input = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("crates/isleward_physics_test/tests/fixtures/overhang.pvs");
    let player = Player::new(replay(&input).unwrap());
    let gpu = OffscreenDevice::new_blocking(GraphicsOptions::default()).unwrap();
    let size = PhysicalSize::new(800, 600);
    let mut ui = Ui::offscreen(
        &gpu,
        FORMAT,
        size,
        display::scale(size),
        player,
        display::settings(),
    );
    let device_id = DeviceId::dummy();
    let left = |state| WindowEvent::MouseInput {
        device_id,
        state,
        button: MouseButton::Left,
    };
    for (w, h) in [(800, 600), (1024, 768), (2560, 1440)] {
        let size = PhysicalSize::new(w, h);
        let scale = display::scale(size);
        ui.program.camera.resize(w, h);
        ui.resize(size, scale);
        let click = |ui: &mut Ui<Player>, id: &'static str, drag: bool| {
            let bounds = ui.container_bounds(id).unwrap();
            assert!(bounds.x >= 0. && bounds.y >= 0. && bounds.height >= 28.);
            assert!(f64::from(bounds.x + bounds.width) * scale <= f64::from(w));
            assert!(f64::from(bounds.y + bounds.height) * scale <= f64::from(h));
            let cursor = |fraction: f32| WindowEvent::CursorMoved {
                device_id,
                position: PhysicalPosition::new(
                    f64::from(bounds.x + bounds.width * fraction) * scale,
                    f64::from(bounds.center_y()) * scale,
                ),
            };
            ui.window_event(&cursor(if drag { 0.2 } else { 0.5 }));
            assert_eq!(
                ui.window_event(&left(ElementState::Pressed)),
                InputStatus::Captured
            );
            if drag {
                ui.window_event(&cursor(0.5));
            }
            ui.window_event(&left(ElementState::Released));
        };
        for (key, tick) in [("End", 4200), ("Home", 0), ("→", 1), ("←", 0), ("F", 1)] {
            click(&mut ui, key, false);
            assert_eq!(ui.program.tick, tick);
        }
        click(&mut ui, "空格", false);
        assert!(ui.program.playing);
        click(&mut ui, "timeline", true);
        assert!(!ui.program.playing);
        assert_eq!(ui.program.tick, 2100);
    }
}

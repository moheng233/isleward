use crate::workshop::capture::{CaptureTarget, FORMAT, FrameReadbacks, HEIGHT, WIDTH};
use bootstarp_render::{
    BootError, Context, ContextBuilder, EventHandler, GameResult, GraphicsOptions, OffscreenDevice,
    WindowMode,
    error::WgpuError,
    event,
    winit::{
        event::KeyEvent,
        keyboard::{KeyCode, PhysicalKey},
    },
};
use glam::DVec3;
use isleward::scenes::{
    hud::{self, Canvas, INK, MUTED, TEAL, Viewport, WHITE},
    scene_materials,
};
use isleward_physics_test::{Replay, ReplayFrame, replay};
use isleward_render::{
    AntiAliasing, Camera, OverlayFrame, RenderScene, RenderView, ViewTiming,
    debug::{DebugDraw, Depth, Marker},
    hud::{Hud, Text},
};
use std::{ffi::OsString, path::Path};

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
        return player.capture(dir);
    }
    let (config, events) = ContextBuilder::new("workshop", "isleward")
        .window_mode(
            WindowMode::default()
                .dimensions(1280., 800.)
                .title("体素工坊 · 物理回放"),
        )
        .build()?;
    event::run(config, events, move |_| player)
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
    text: Text,
    graphics: Option<(RenderScene, RenderView)>,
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
                width: 0,
                height: 0,
            },
            text: hud::text(),
            graphics: None,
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

    fn render(
        &mut self,
        d: &wgpu::Device,
        q: &wgpu::Queue,
        output: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        size: [u32; 2],
    ) -> GameResult {
        let cam = &mut self.camera;
        if self.graphics.is_none() {
            let scene = RenderScene::with_materials(d, q, &scene_materials())
                .map_err(BootError::Generic)?;
            let view = RenderView::new(d, format, size[0], size[1], AntiAliasing::default());
            self.graphics = Some((scene, view));
        }
        let (scene, view) = self.graphics.as_mut().unwrap();
        if [cam.width, cam.height] != size {
            cam.resize(size[0], size[1]);
            view.view.resize(d, size[0], size[1]);
        }
        cam.position = self.center - self.distance * cam.forward();
        scene.prepare(0, &[], cam).map_err(BootError::Generic)?;
        let frame = &self.data.frames[self.tick];
        let draw = geometry(frame);
        if draw.is_full() {
            return Err(BootError::Generic("回放绘图超限".into()));
        }
        let v = Viewport::new(cam);
        self.text.set_scale(v.scale);
        let mut layers = [Vec::new()];
        let mut c = Canvas::new(v, &mut layers[0], &mut self.text);
        c.rect([16., 16., 512., 136.], INK, 9.);
        c.text(
            32.,
            38.,
            18.,
            TEAL,
            &format!(
                "{}    {} / {} 刻    {}",
                self.data.id,
                self.tick,
                self.data.frames.len() - 1,
                if self.playing {
                    "回放中"
                } else {
                    "已暂停"
                }
            ),
        );
        c.text(32., 64., 15., WHITE, &self.data.params);
        let impulse: f64 = frame.contacts.iter().map(|r| r.normal_impulse).sum();
        c.text(
            32.,
            88.,
            15.,
            WHITE,
            &format!(
                "{} 个刚体    冲量记录 {}    法向总冲量 {impulse:.6} N·s",
                frame.bodies.len(),
                frame.contacts.len()
            ),
        );
        if let Some(r) = frame
            .contacts
            .iter()
            .max_by(|a, b| a.normal_impulse.total_cmp(&b.normal_impulse))
        {
            c.text(
                32.,
                112.,
                15.,
                WHITE,
                &format!(
                    "法向峰值 {:.6} N·s    A #{}    B #{}    t + {:.4} ms",
                    r.normal_impulse,
                    r.first,
                    r.second,
                    1000. * r.time
                ),
            );
        } else {
            c.text(32., 112., 15., MUTED, "无接触冲量");
        }
        let status = if self.data.failure.is_some() {
            "未达标"
        } else {
            "达标"
        };
        c.text(
            32.,
            136.,
            13.,
            MUTED,
            &format!(
                "{status}    F 跳至 {} 刻    橙色为接触对中 B 体的冲量",
                self.focus
            ),
        );
        c.banner(v.h - 32., 800., 15., WHITE, "空格  回放 / 暂停     左右键  单步     Home / End  开始 / 结束     WASD  旋转     + / -  距离     Esc  退出");
        let hud = Hud {
            size: [v.w, v.h],
            layers: &layers,
            text: Some(&self.text),
        };
        view.submit_debug(
            scene,
            cam,
            output,
            ViewTiming::default(),
            OverlayFrame {
                hud: Some(hud),
                ..Default::default()
            },
            &draw,
        )?;
        Ok(())
    }

    fn capture(mut self, dir: &Path) -> GameResult {
        let gpu = OffscreenDevice::new_blocking(GraphicsOptions::default())?;
        let target = CaptureTarget::new(&gpu.device);
        let mut reads = FrameReadbacks::default();
        std::fs::create_dir(dir).map_err(|e| BootError::Generic(e.to_string()))?;
        for (name, i) in [
            ("initial", 0),
            ("contact", self.focus),
            ("final", self.data.frames.len() - 1),
        ] {
            self.seek(i);
            self.render(
                &gpu.device,
                &gpu.queue,
                target.view(),
                FORMAT,
                [WIDTH, HEIGHT],
            )?;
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

impl EventHandler for Player {
    fn update(&mut self, ctx: &mut Context) -> GameResult {
        if self.playing {
            self.elapsed += ctx.time.delta.as_secs_f64() * 60.;
            self.tick = (self.tick + self.elapsed as usize).min(self.data.frames.len() - 1);
            self.elapsed = self.elapsed.fract();
            self.playing = self.tick + 1 < self.data.frames.len();
        }
        Ok(())
    }

    fn key_down_event(&mut self, ctx: &mut Context, key: KeyEvent, repeat: bool) -> GameResult {
        match key.physical_key {
            PhysicalKey::Code(KeyCode::Escape) => ctx.request_quit(),
            PhysicalKey::Code(code) => self.press(code, repeat),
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
        self.render(
            &g.device,
            &g.queue,
            frame.view(),
            g.surface_format,
            [size.width, size.height],
        )?;
        frame.present();
        Ok(())
    }
}

#[test]
fn seeks_reuse_recorded_frames_and_keep_contact_focus() {
    use KeyCode::*;
    let input = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("crates/isleward_physics_test/tests/fixtures/overhang.pvs");
    let mut player = Player::new(replay(&input).unwrap());
    assert_eq!(player.data.failure, None);
    assert_eq!(player.tick, 1);
    assert_eq!(player.data.frames[player.tick].contacts.len(), 1);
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
    for ch in "未达标回放中已暂停法向总冲量刚体记录无接触对峰值橙色为的跳至刻空格左右键单步开始结束旋转距离退出".chars() {
        assert_ne!(player.text.line(16., &ch.to_string()).glyphs[0].id, 0, "{ch}");
    }
}

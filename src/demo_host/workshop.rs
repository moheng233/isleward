//! Free-flight construction sandbox. No replay clock or collision controller.
use super::*;
use crate::demo::gs0::placement::{Action, agenda::Agenda};
use bootstarp_render::scene::{LogicalEntityId, RigidPose};
use brush::{Brush, Plane, Region, Tool};
use glam::IVec3;
use std::sync::Arc;
use voxel::{ModelVersion, Symbol, VoxelModel};
use voxel_render::gpu::compiled::StreamPlan;
mod audit;
mod brush;
mod overlay;
mod panel;
mod yard;

const ID: LogicalEntityId = LogicalEntityId(1);
// Linear RGB matches the resolve pass. The deck's secondary tile is also editable.
const MATERIALS: [(u8, &str, [f32; 3]); 13] = [
    (31, "AMBER", [1., 0.45, 0.08]),
    (25, "OCEAN", [0.06, 0.41, 0.61]),
    (24, "EMBER", [0.85, 0.17, 0.09]),
    (27, "ICE", [0.67, 0.75, 0.77]),
    (26, "GOLD", [0.90, 0.65, 0.07]),
    (30, "CYAN", [0.08, 0.60, 0.73]),
    (20, "MOSS", [0.19, 0.43, 0.13]),
    (21, "STEEL", [0.31, 0.36, 0.40]),
    (22, "OAK", [0.27, 0.16, 0.08]),
    (23, "SLATE", [0.17, 0.22, 0.26]),
    (28, "LEMON", [0.96, 0.85, 0.30]),
    (29, "PINE", [0.07, 0.28, 0.11]),
    (32, "MIST", [0.52, 0.62, 0.67]),
];

pub fn run() -> GameResult {
    bootstarp_render::profile::start();
    let mut args = std::env::args_os().skip(1);
    let mut window_check = false;
    if let Some(flag) = args.next() {
        let capture = match flag.to_str() {
            Some("--capture-dir") => Some(audit::Capture::Brush),
            Some("--capture-transactions") => Some(audit::Capture::Transactions),
            Some("--capture-ao") => Some(audit::Capture::Occlusion),
            _ => None,
        };
        if let Some(mode) = capture
            && let Some(path) = args.next()
            && args.next().is_none()
        {
            return audit::run(Path::new(&path), mode);
        }
        if flag == "--window-check" && args.next().is_none() {
            window_check = true;
        } else {
            return Err(BootError::Generic(
                "usage: workshop [--capture-dir NEW_DIRECTORY | --capture-transactions NEW_DIRECTORY | --capture-ao NEW_DIRECTORY | --window-check]".into(),
            ));
        }
    }
    let (config, events) = ContextBuilder::new("workshop", "isleward")
        .window_mode(
            WindowMode::default()
                .dimensions(1280., 800.)
                .title("ISLEWARD   /   Voxel Workshop"),
        )
        .build()?;
    event::run(config, events, move |ctx| {
        let g = &ctx.gfx;
        let s = g.window.inner_size();
        let mut host = Workshop::new(&g.device, g.surface_format, s.width.max(1), s.height.max(1));
        host.check = window_check.then_some(0);
        host
    })
}

struct Workshop {
    check: Option<u64>,
    agenda: Agenda,
    brush: Brush,
    camera: Camera,
    tick: u64,
    elapsed: Duration,
    captured: bool,
    menu: bool,
    wireframe: bool,
    gpu_track: bootstarp_render::profile::GpuTrack,
    mouse: [f32; 2],
    scroll: Option<(Instant, i32)>,
    notice: Option<(u64, &'static str)>,
    target: VoxelView,
    overlay: super::overlay::Overlay,
    renderer: Option<GpuScene>,
    plan: Option<(Arc<ModelVersion>, StreamPlan)>,
}

impl Workshop {
    fn new(device: &wgpu::Device, format: wgpu::TextureFormat, w: u32, h: u32) -> Self {
        let mut camera = Camera::new(DVec3::ZERO);
        camera.resize(w, h);
        let target = VoxelView::new(device, format, w, h);
        let mut host = Self {
            check: None,
            agenda: Agenda::new(yard::yard()),
            brush: Brush::default(),
            camera,
            tick: 0,
            elapsed: Duration::ZERO,
            captured: false,
            menu: false,
            wireframe: false,
            gpu_track: Default::default(),
            mouse: [-1.; 2],
            scroll: None,
            notice: None,
            target,
            overlay: super::overlay::Overlay::new(device, format),
            renderer: None,
            plan: None,
        };
        host.home();
        host
    }
    fn home(&mut self) {
        self.brush.cancel();
        self.camera.position = DVec3::new(0.3, -3.75, 1.62);
        self.camera.look_at(DVec3::new(0.03, 0.3, 0.));
    }
    fn grab(&mut self, ctx: &Context, lock: bool) -> GameResult {
        self.brush.cancel();
        self.scroll = None;
        let win = &ctx.gfx.window;
        if lock {
            win.set_cursor_grab(CursorGrabMode::Locked)
                .or_else(|_| win.set_cursor_grab(CursorGrabMode::Confined))?;
        } else if self.captured {
            win.set_cursor_grab(CursorGrabMode::None)?;
        }
        win.set_cursor_visible(!lock);
        self.captured = lock;
        Ok(())
    }
    fn advance(&mut self, tick: u64) -> GameResult {
        bootstarp_render::profile_zone!("Workshop.Authority");
        let rejected = self.agenda.rejected;
        self.tick = tick;
        self.agenda.advance(tick).map_err(BootError::Generic)?;
        if self.agenda.rejected != rejected {
            self.notice = Some((tick + 160, "BLOCK PALETTE FULL"));
        }
        Ok(())
    }
    fn finish_profile(&self, d: &wgpu::Device, q: &wgpu::Queue) {
        self.gpu_track.finish(d, q);
        if let Some(scene) = &self.renderer {
            scene.finish_profile(q);
        }
    }
    fn release(&mut self) -> GameResult {
        bootstarp_render::profile_zone!("Workshop.EditRequest");
        let n = self
            .brush
            .release(&self.camera, &mut self.agenda, self.tick)
            .map_err(BootError::Generic)?;
        bootstarp_render::profile_plot!("Workshop accepted cells", n);
        self.notice = (n == 0).then_some((self.tick + 65, "NO EDITABLE CELLS"));
        self.advance(self.tick)
    }
    fn prepare(&mut self, d: &wgpu::Device, q: &wgpu::Queue) -> GameResult {
        bootstarp_render::profile_zone!("Workshop.Prepare");
        if self.renderer.is_none() {
            let mut scene = GpuScene::new(d).map_err(gpu_error)?;
            scene.enable_precise_edits().map_err(gpu_error)?;
            self.renderer = Some(scene);
        }
        let scene = self.renderer.as_mut().unwrap();
        scene.set_wireframe(self.wireframe);
        let cam = &self.camera;
        let model = &self.agenda.model;
        let entities = [SceneEntity {
            id: ID,
            model,
            pose: RigidPose::default(),
        }];
        let vp = cam.view_projection().unwrap();
        let current = model.snapshot();
        // Finish the authorised successor before scheduling a later cohort. A
        // cancelled same-revision branch is not the successor (Arc identity).
        let installing = self
            .plan
            .as_ref()
            .is_some_and(|(v, _)| Arc::ptr_eq(v, &current));
        if !installing {
            if let Some((_, edit)) = self
                .agenda
                .pending()
                .filter(|_| scene.published_revision(ID) == Some(model.version()))
            {
                if !self
                    .plan
                    .as_ref()
                    .is_some_and(|(v, _)| Arc::ptr_eq(v, edit.candidate()))
                {
                    bootstarp_render::profile_zone!("Workshop.PlanEdit");
                    self.plan = Some((
                        edit.candidate().clone(),
                        StreamPlan::for_precise_edit(ID, edit),
                    ));
                }
            } else {
                self.plan = None;
            }
        }
        if let Some((_, plan)) = &self.plan {
            if scene
                .prepare_streaming(d, q, &entities, cam.position, vp, (ID, plan))
                .map_err(gpu_error)?
            {
                self.plan = None;
            }
        } else {
            // First frame or skipped several cohorts while suspended.
            scene
                .prepare(d, q, &entities, cam.position, vp)
                .map_err(gpu_error)?;
        }
        Ok(())
    }
    fn render(
        &mut self,
        d: &wgpu::Device,
        q: &wgpu::Queue,
        view: &wgpu::TextureView,
    ) -> GameResult<wgpu::SubmissionIndex> {
        bootstarp_render::profile_zone!("Workshop.Render");
        self.prepare(d, q)?;
        let mut gpu = self.gpu_track.begin(d, q, "Workshop");
        bootstarp_render::profile_plot!("Workshop authority revision", self.agenda.model.version());
        bootstarp_render::profile_plot!(
            "Workshop published revision",
            self.renderer
                .as_ref()
                .unwrap()
                .published_revision(ID)
                .unwrap_or(0)
        );
        bootstarp_render::profile_plot!(
            "Scene geometry bytes",
            self.renderer.as_ref().unwrap().stats().geometry_bytes
        );
        let mut encoder = d.create_command_encoder(&Default::default());
        {
            bootstarp_render::profile_zone!("Workshop.EncodeScene");
            self.target.encode(
                self.renderer.as_ref().unwrap(),
                self.camera.view_projection().expect("nonzero viewport"),
                q,
                &mut encoder,
                view,
                &mut gpu,
                Default::default(),
            );
        }
        {
            bootstarp_render::profile_zone!("Workshop.SelectionHUD");
            let preview = if self.captured {
                self.brush
                    .preview(&self.camera, &self.agenda.model, self.tick)
            } else {
                None
            };
            let hud = panel::layout(self, preview);
            self.overlay
                .upload(d, q, overlay::instances(self, preview, hud));
            self.overlay
                .draw(&mut encoder, view, self.target.gbuffer(), &mut gpu);
        }
        self.gpu_track.collect(&mut encoder);
        gpu.seal(&mut encoder);
        bootstarp_render::profile_zone!("Workshop.Submit");
        q.submit([encoder.finish()])
            .ok_or_else(|| BootError::Generic("workshop submit failed".into()))
    }
}

fn flight_velocity(yaw: f64, down: impl Fn(KeyCode) -> bool) -> DVec3 {
    use KeyCode::*;
    // Pitch is for aiming only, including when looking straight up or down.
    let (sin, cos) = yaw.sin_cos();
    let forward = DVec3::new(cos, sin, 0.);
    let right = DVec3::new(sin, -cos, 0.);
    let axis = |positive, negative| f64::from(positive) - f64::from(negative);
    let direction = forward * axis(down(KeyW), down(KeyS))
        + right * axis(down(KeyD), down(KeyA))
        + DVec3::Z * axis(down(Space), down(ControlLeft) || down(ControlRight));
    let speed = if down(ShiftLeft) || down(ShiftRight) {
        10.
    } else {
        3.5
    };
    direction.normalize_or_zero() * speed
}

impl EventHandler for Workshop {
    fn quit_event(&mut self, ctx: &mut Context) -> GameResult<bool> {
        self.finish_profile(&ctx.gfx.device, &ctx.gfx.queue);
        Ok(false)
    }
    fn update(&mut self, ctx: &mut Context) -> GameResult {
        if let Some(frame) = self.check {
            return audit::step(self, ctx, frame);
        }
        let dt = ctx.time.delta;
        self.elapsed += dt;
        self.advance((self.elapsed.as_nanos() * 60 / 1_000_000_000) as u64)?;
        if self.captured {
            let velocity = flight_velocity(self.camera.yaw, |key| ctx.keyboard.is_key_down(key));
            self.camera.position += velocity * dt.as_secs_f64().min(0.1);
        }
        Ok(())
    }
    fn draw(&mut self, ctx: &mut Context) -> GameResult {
        if self.camera.view_projection().is_none() {
            return Ok(());
        }
        let g = &ctx.gfx;
        let frame = match g.acquire_frame() {
            Ok(f) => f,
            Err(BootError::Wgpu(WgpuError::SurfaceTimeout | WgpuError::SurfaceOccluded)) => {
                return Ok(());
            }
            Err(BootError::Wgpu(WgpuError::SurfaceOutdated | WgpuError::SurfaceLost)) => {
                g.surface.configure(&g.device, &g.config);
                return Ok(());
            }
            Err(e) => return Err(e),
        };
        self.render(&g.device, &g.queue, frame.view())?;
        frame.present();
        if let Some(n) = &mut self.check {
            *n += 1;
        }
        Ok(())
    }
    fn resize_event(&mut self, ctx: &mut Context, w: f32, h: f32) -> GameResult {
        self.camera.resize(w as u32, h as u32);
        if w > 0. && h > 0. {
            self.target.resize(&ctx.gfx.device, w as u32, h as u32);
        }
        Ok(())
    }
    fn focus_event(&mut self, ctx: &mut Context, gained: bool) -> GameResult {
        if !gained {
            ctx.keyboard = Default::default();
            ctx.mouse = Default::default();
            self.menu = false;
            self.grab(ctx, false)?;
        }
        Ok(())
    }
    fn key_down_event(&mut self, ctx: &mut Context, input: KeyEvent, repeat: bool) -> GameResult {
        if repeat {
            return Ok(());
        }
        if let PhysicalKey::Code(key) = input.physical_key {
            match key {
                KeyCode::Escape => {
                    self.menu = false;
                    self.grab(ctx, false)?;
                }
                KeyCode::Tab if self.captured && self.brush.tool == Tool::Place => {
                    self.grab(ctx, false)?;
                    self.menu = true;
                }
                KeyCode::KeyV if self.captured => self.brush.cycle_plane(),
                KeyCode::KeyL => self.wireframe = !self.wireframe,
                KeyCode::KeyO => self.target.ao_enabled = !self.target.ao_enabled,
                KeyCode::KeyR if self.captured => self.home(),
                _ => {}
            }
        }
        Ok(())
    }
    fn key_up_event(&mut self, ctx: &mut Context, input: KeyEvent) -> GameResult {
        if self.menu && input.physical_key == PhysicalKey::Code(KeyCode::Tab) {
            self.menu = false;
            self.grab(ctx, true)?;
        }
        Ok(())
    }
    fn mouse_button_down_event(
        &mut self,
        ctx: &mut Context,
        button: MouseButton,
        x: f32,
        y: f32,
    ) -> GameResult {
        if self.menu {
            if button == MouseButton::Left {
                self.mouse = [x, y];
                panel::click(self);
            }
        } else if button == MouseButton::Left {
            self.grab(ctx, true)?;
        } else if self.captured && button == MouseButton::Right {
            self.brush
                .press(&self.camera, &self.agenda.model, self.tick);
        }
        Ok(())
    }
    fn mouse_button_up_event(
        &mut self,
        _: &mut Context,
        button: MouseButton,
        _: f32,
        _: f32,
    ) -> GameResult {
        if self.captured && button == MouseButton::Right && self.brush.dragging() {
            self.release()?;
        }
        Ok(())
    }
    fn raw_mouse_motion_event(&mut self, _: &mut Context, dx: f64, dy: f64) -> GameResult {
        if self.captured {
            self.camera.yaw -= dx * 0.002;
            self.camera.pitch = (self.camera.pitch - dy * 0.002).clamp(-1.56, 1.56);
        }
        Ok(())
    }
    fn mouse_motion_event(
        &mut self,
        _: &mut Context,
        x: f32,
        y: f32,
        _: f32,
        _: f32,
    ) -> GameResult {
        self.mouse = [x, y];
        Ok(())
    }
    fn mouse_wheel_event(&mut self, _: &mut Context, _: f32, y: f32) -> GameResult {
        if self.captured && y != 0. {
            let step = y.signum() as i32;
            // Coalesce trackpad pixel bursts; keep opposite steps responsive.
            if self
                .scroll
                .is_some_and(|(t, s)| s == step && t.elapsed() < Duration::from_millis(55))
            {
                return Ok(());
            }
            self.scroll = Some((Instant::now(), step));
            self.brush.wheel(step);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use KeyCode::*;

    #[test]
    fn horizontal_flight_follows_heading_and_limits_diagonal_speed() {
        let velocity =
            |keys: &[KeyCode]| flight_velocity(std::f64::consts::FRAC_PI_2, |k| keys.contains(&k));
        for (key, dir) in [
            (KeyW, DVec3::Y),
            (KeyS, -DVec3::Y),
            (KeyD, DVec3::X),
            (KeyA, -DVec3::X),
        ] {
            assert!((velocity(&[key]) - dir * 3.5).length() < 1e-10);
        }
        let diagonal = velocity(&[KeyW, KeyD, ShiftLeft]);
        assert_eq!(diagonal.z, 0.);
        assert!((diagonal.length() - 10.).abs() < 1e-10);
    }

    #[test]
    fn vertical_keys_cancel_and_shift_only_boosts() {
        let velocity = |keys: &[KeyCode]| flight_velocity(0., |k| keys.contains(&k));
        assert_eq!(velocity(&[Space]), DVec3::Z * 3.5);
        assert_eq!(velocity(&[ControlLeft]), -DVec3::Z * 3.5);
        assert_eq!(velocity(&[ControlRight, ShiftRight]), -DVec3::Z * 10.);
        assert_eq!(velocity(&[ShiftLeft]), DVec3::ZERO);
        assert_eq!(
            velocity(&[Space, ControlLeft, ControlRight, KeyW, KeyS]),
            DVec3::ZERO
        );
    }
}

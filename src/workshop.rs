use crate::{
    logic::{EditCommand, LogicWorld, Pose, SpatialSnapshot, realtime::Realtime},
    placement::Action,
};
use bootstarp_render::{
    BootError, Context, ContextBuilder, EventHandler, GameResult, WindowMode,
    error::WgpuError,
    event,
    scene::{LogicalEntityId, RigidPose},
    winit::{
        event::{KeyEvent, MouseButton, MouseScrollDelta},
        keyboard::{KeyCode, PhysicalKey},
        window::CursorGrabMode,
    },
};
use brush::{Brush, Form, Plane, Preview, Region, Tool};
use glam::{DVec3, IVec3};
use std::{
    ffi::OsString,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};
use voxel::{
    Face, MaterialId, ModelVersion, Orientation, Shape, ShapeKind, Spin, StateId, Symbol,
    VoxelModel,
};
use voxel_render::{
    camera::Camera,
    gpu::{
        AntiAliasing, ViewTiming, VoxelView,
        compiled::{GpuScene, SceneEntity, SceneStats, StreamPlan},
        material::Material,
    },
};
mod audit;
mod brush;
mod capture;
mod compositor;
mod overlay;
mod panel;
mod performance;
mod yard;

const MATERIALS: [(Material, &str); 13] = [
    (Material::solid(31, [1., 0.45, 0.08]), "琥珀橙"),
    (Material::solid(25, [0.06, 0.41, 0.61]), "海蓝"),
    (Material::solid(24, [0.85, 0.17, 0.09]), "余烬红"),
    (Material::solid(27, [0.67, 0.75, 0.77]), "冰蓝"),
    (Material::solid(26, [0.90, 0.65, 0.07]), "金黄"),
    (Material::solid(30, [0.08, 0.60, 0.73]), "青蓝"),
    (Material::solid(20, [0.19, 0.43, 0.13]), "苔绿"),
    (Material::solid(21, [0.31, 0.36, 0.40]), "钢灰"),
    (Material::solid(22, [0.27, 0.16, 0.08]), "橡木棕"),
    (Material::solid(23, [0.17, 0.22, 0.26]), "板岩灰"),
    (Material::solid(28, [0.96, 0.85, 0.30]), "柠檬黄"),
    (Material::solid(29, [0.07, 0.28, 0.11]), "松绿"),
    (Material::solid(32, [0.52, 0.62, 0.67]), "雾灰"),
];

const USAGE: &str = "usage: workshop [--aa off|fxaa|smaa] [--capture-dir NEW_DIRECTORY | --capture-transactions NEW_DIRECTORY | --capture-ao NEW_DIRECTORY | --capture-materials NEW_DIRECTORY | --window-check]; F6 cycles AA";

enum Mode {
    WindowCheck,
    Capture(audit::Capture, PathBuf),
}

fn parse_args(
    mut args: impl Iterator<Item = OsString>,
) -> GameResult<(Option<Mode>, AntiAliasing)> {
    let usage = || BootError::Config(USAGE.into());
    let mut mode = None;
    let mut aa = None;
    while let Some(flag) = args.next() {
        let name = flag.to_str().ok_or_else(usage)?;
        if name == "--aa" {
            if aa.is_some() {
                return Err(BootError::Config("duplicate --aa".into()));
            }
            let value = args
                .next()
                .ok_or_else(|| BootError::Config("--aa requires a value".into()))?;
            let value = value
                .to_str()
                .ok_or_else(|| BootError::Config("--aa expects off|fxaa|smaa".into()))?;
            aa = Some(value.parse().map_err(BootError::Config)?);
            continue;
        }
        if mode.is_some() {
            return Err(usage());
        }
        if name == "--window-check" {
            mode = Some(Mode::WindowCheck);
            continue;
        }
        let capture = match name {
            "--capture-dir" => audit::Capture::Brush,
            "--capture-transactions" => audit::Capture::Transactions,
            "--capture-ao" => audit::Capture::Occlusion,
            "--capture-materials" => audit::Capture::Materials,
            _ => return Err(usage()),
        };
        let dir = args.next().ok_or_else(usage)?;
        if dir.to_string_lossy().starts_with("--") {
            return Err(usage());
        }
        mode = Some(Mode::Capture(capture, dir.into()));
    }
    Ok((mode, aa.unwrap_or_default()))
}

fn window_title(aa: AntiAliasing) -> String {
    format!("Isleward   /   体素工坊   /   AA: {} (F6)", aa.as_str())
}

fn gpu_error(error: impl std::fmt::Debug) -> BootError {
    BootError::Generic(format!("Workshop GPU scene: {error:?}"))
}

pub fn run() -> GameResult {
    bootstarp_render::profile::start();
    let (mode, aa) = parse_args(std::env::args_os().skip(1))?;
    let window_check = match mode {
        Some(Mode::Capture(capture, dir)) => return audit::run(&dir, capture, aa),
        Some(Mode::WindowCheck) => true,
        None => false,
    };
    let (config, events) = ContextBuilder::new("workshop", "isleward")
        .window_mode(
            WindowMode::default()
                .dimensions(1280., 800.)
                .title(&window_title(aa)),
        )
        .build()?;
    event::run(config, events, move |ctx| {
        let g = &ctx.gfx;
        let s = g.window.inner_size();
        let mut host = Workshop::with_clock(
            &g.device,
            g.surface_format,
            s.width.max(1),
            s.height.max(1),
            aa,
            !window_check,
        );
        host.meter = Some(performance::Meter::default());
        host.check = window_check.then_some(0);
        host
    })
}

#[derive(Default)]
struct PixelScroll {
    last: Option<Instant>,
    editing: bool,
    remainder: f64,
}

impl PixelScroll {
    fn steps(&mut self, now: Instant, dy: f64, editing: bool) -> i32 {
        let pause = self
            .last
            .replace(now)
            .is_none_or(|last| now.duration_since(last) >= Duration::from_millis(150));
        if pause {
            self.editing = editing;
            self.remainder = 0.;
        }
        // Momentum after releasing a selection must not switch tools.
        if self.editing != editing {
            return 0;
        }
        if self.remainder * dy < 0. {
            self.remainder = 0.;
        }
        let stride = if editing { 24. } else { 48. };
        self.remainder += dy;
        let steps = (self.remainder / stride).trunc() as i32;
        self.remainder %= stride;
        steps
    }
}

enum Driver {
    Replay(LogicWorld),
    Live(Realtime),
}

pub struct Workshop {
    check: Option<u64>,
    driver: Driver,
    state: SpatialSnapshot,
    brush: Brush,
    camera: Camera,
    tick: u64,
    captured: bool,
    menu: bool,
    wireframe: bool,
    gpu_track: bootstarp_render::profile::GpuTrack,
    meter: Option<performance::Meter>,
    mouse: [f32; 2],
    scroll: PixelScroll,
    notice: Option<(u64, &'static str)>,
    target: VoxelView,
    panel: panel::Panel,
    overlay: compositor::Overlay,
    renderer: Option<GpuScene>,
    plan: Option<(Arc<ModelVersion>, StreamPlan)>,
}

impl Workshop {
    pub fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        w: u32,
        h: u32,
        aa: AntiAliasing,
    ) -> Self {
        Self::with_clock(device, format, w, h, aa, false)
    }

    fn with_clock(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        w: u32,
        h: u32,
        aa: AntiAliasing,
        live: bool,
    ) -> Self {
        let mut camera = Camera::new(DVec3::ZERO);
        camera.resize(w, h);
        let target = VoxelView::new_with_aa(device, format, w, h, aa);
        let mut world = LogicWorld::default();
        let id = world
            .spawn(yard::yard(), Pose::IDENTITY)
            .expect("valid yard");
        let state = world.snapshot(id).unwrap();
        let driver = if live {
            Driver::Live(Realtime::start(world, id))
        } else {
            Driver::Replay(world)
        };
        let mut host = Self {
            check: None,
            driver,
            state,
            brush: Brush::default(),
            camera,
            tick: 0,
            captured: false,
            menu: false,
            wireframe: false,
            gpu_track: Default::default(),
            meter: None,
            mouse: [-1.; 2],
            scroll: PixelScroll::default(),
            notice: None,
            target,
            panel: panel::Panel::new(),
            overlay: compositor::Overlay::new(device, format),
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
    fn press_key(&mut self, ctx: &Context, key: KeyCode, repeat: bool) -> GameResult {
        if repeat {
            return Ok(());
        }
        if self.brush.orientation_key(
            key,
            self.captured || self.menu,
            &self.camera,
            &self.state.voxels,
        ) {
            return Ok(());
        }
        match key {
            KeyCode::Escape => {
                self.menu = false;
                self.grab(ctx, false)?;
            }
            KeyCode::Tab if self.captured && self.brush.tool == Tool::Place => {
                self.grab(ctx, false)?;
                self.menu = true;
            }
            KeyCode::KeyV if self.captured && self.brush.tool != Tool::Hand => {
                self.brush.cycle_plane()
            }
            KeyCode::F3 => self.meter = self.meter.is_none().then(performance::Meter::default),
            KeyCode::F6 => {
                let aa = self.target.anti_aliasing().next();
                self.target.set_anti_aliasing(&ctx.gfx.device, aa);
                ctx.gfx.window.set_title(&window_title(aa));
                println!("workshop aa={}", aa.as_str());
                self.reset_meter();
            }
            KeyCode::KeyL => self.wireframe = !self.wireframe,
            KeyCode::KeyO => self.target.ao_enabled = !self.target.ao_enabled,
            KeyCode::KeyR if self.captured => self.home(),
            _ => {}
        }
        Ok(())
    }
    fn reset_meter(&mut self) {
        if let Some(meter) = &mut self.meter {
            *meter = performance::Meter::default();
        }
    }
    fn grab(&mut self, ctx: &Context, lock: bool) -> GameResult {
        self.brush.cancel();
        self.scroll = PixelScroll::default();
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
    pub fn set_view(&mut self, position: DVec3, target: DVec3) {
        self.camera.position = position;
        self.camera.look_at(target);
    }

    pub fn set_ssao(&mut self, enabled: bool) {
        self.target.ao_enabled = enabled;
    }

    pub fn request(
        &mut self,
        tick: u64,
        action: Action,
        material: Symbol,
        cells: impl IntoIterator<Item = IVec3>,
    ) -> GameResult<usize> {
        let command = EditCommand {
            target: self.state.id,
            action,
            material,
            cells: cells.into_iter().collect(),
        };
        self.replay_tick(tick, Some(command))
    }

    pub fn model(&self) -> &ModelVersion {
        &self.state.voxels
    }

    fn render_id(&self) -> LogicalEntityId {
        LogicalEntityId(self.state.id.get())
    }

    pub fn published_revision(&self) -> Option<u64> {
        self.renderer.as_ref()?.published_revision(self.render_id())
    }

    pub fn scene_stats(&self) -> Option<SceneStats> {
        self.renderer.as_ref().map(GpuScene::stats)
    }

    pub fn advance(&mut self, tick: u64) -> GameResult {
        self.replay_tick(tick, None).map(|_| ())
    }

    fn install(&mut self, state: SpatialSnapshot) {
        self.tick = state.tick;
        if state.rejected != self.state.rejected {
            self.notice = Some((self.tick + 160, "体素状态无效，操作已取消"));
        }
        self.state = state;
    }

    // Selection previews may be drawn at S before the button is released at S.
    fn begin_input(&mut self, tick: u64) -> GameResult {
        let Driver::Replay(world) = &mut self.driver else {
            return Err(BootError::Generic("cannot seek a live world".into()));
        };
        world.advance_before(tick).map_err(BootError::Generic)?;
        let state = world.snapshot(self.state.id).unwrap();
        self.install(state);
        self.tick = tick;
        Ok(())
    }

    fn replay_tick(&mut self, tick: u64, command: Option<EditCommand>) -> GameResult<usize> {
        bootstarp_render::profile_zone!("Workshop.Authority");
        let Driver::Replay(world) = &mut self.driver else {
            return Err(BootError::Generic("cannot step a live world".into()));
        };
        if command.is_none() && world.next_tick().checked_sub(1) == Some(tick) {
            return Ok(0);
        }
        world.advance_before(tick).map_err(BootError::Generic)?;
        let mut report = world.step(command).map_err(BootError::Generic)?;
        let state = world.snapshot(self.state.id).unwrap();
        self.install(state);
        report
            .accepted
            .pop()
            .unwrap_or(Ok(0))
            .map_err(BootError::Generic)
    }
    pub fn finish_profile(&self, d: &wgpu::Device, q: &wgpu::Queue) {
        self.gpu_track.finish(d, q);
        if let Some(scene) = &self.renderer {
            scene.finish_profile(q);
        }
    }
    fn preview(&self) -> Preview {
        let mut preview = self
            .brush
            .preview(&self.camera, &self.state.voxels, self.tick);
        if !self.captured {
            preview.area = None;
        }
        preview
    }
    fn release(&mut self) -> GameResult {
        bootstarp_render::profile_zone!("Workshop.EditRequest");
        let Some(command) = self.brush.release(&self.camera, &self.state, self.tick) else {
            self.accepted(0);
            return Ok(());
        };
        if let Driver::Live(live) = &mut self.driver {
            if !live.submit(command).map_err(BootError::Generic)? {
                self.notice = Some((self.tick + 65, "编辑队列已满，请重试"));
            }
        } else {
            let n = self.replay_tick(self.tick, Some(command))?;
            self.accepted(n);
        }
        Ok(())
    }
    fn accepted(&mut self, n: usize) {
        bootstarp_render::profile_plot!("Workshop accepted cells", n);
        self.notice = (n == 0).then_some((self.tick + 65, "没有可编辑的体素"));
    }
    fn prepare(&mut self, d: &wgpu::Device, q: &wgpu::Queue) -> GameResult {
        bootstarp_render::profile_zone!("Workshop.Prepare");
        if self.renderer.is_none() {
            let materials = MATERIALS.map(|(material, _)| material);
            self.renderer = Some(GpuScene::with_materials(d, q, &materials).map_err(gpu_error)?);
        }
        let id = self.render_id();
        let scene = self.renderer.as_mut().unwrap();
        scene.set_wireframe(self.wireframe);
        let cam = &self.camera;
        let current = &self.state.voxels;
        let pose = self.state.pose;
        let entities = [SceneEntity {
            id,
            model: current,
            pose: RigidPose::new(pose.translation, pose.rotation).map_err(gpu_error)?,
        }];
        let vp = cam.view_projection().unwrap();
        // Finish the authorised successor before scheduling a later cohort. A
        // cancelled same-revision branch is not the successor (Arc identity).
        let installing = self
            .plan
            .as_ref()
            .is_some_and(|(v, _)| Arc::ptr_eq(v, current));
        if !installing {
            if let Some(candidate) = self
                .state
                .candidate
                .as_ref()
                .filter(|_| scene.published_revision(id) == Some(current.version()))
            {
                if !self
                    .plan
                    .as_ref()
                    .is_some_and(|(v, _)| Arc::ptr_eq(v, candidate))
                {
                    bootstarp_render::profile_zone!("Workshop.PlanEdit");
                    self.plan = Some((
                        candidate.clone(),
                        StreamPlan::for_successor(id, current, candidate)
                            .ok_or_else(|| gpu_error("invalid projected predecessor"))?,
                    ));
                }
            } else {
                self.plan = None;
            }
        }
        if let Some((_, plan)) = &self.plan {
            if scene
                .prepare_streaming(d, q, &entities, cam.position, vp, (id, plan))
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
    pub fn render(
        &mut self,
        d: &wgpu::Device,
        q: &wgpu::Queue,
        view: &wgpu::TextureView,
        timing: ViewTiming<'_>,
    ) -> GameResult<wgpu::SubmissionIndex> {
        bootstarp_render::profile_zone!("Workshop.Render");
        self.prepare(d, q)?;
        let mut gpu = if timing.begin.is_some() || timing.end.is_some() {
            Default::default()
        } else {
            self.gpu_track.begin(d, q, "Workshop")
        };
        bootstarp_render::profile_plot!("Workshop authority revision", self.model().version());
        bootstarp_render::profile_plot!(
            "Workshop published revision",
            self.published_revision().unwrap_or(0)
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
                timing,
            );
        }
        {
            bootstarp_render::profile_zone!("Workshop.SelectionHUD");
            let preview = self.preview();
            let (mut instances, editable) = overlay::instances(self, preview);
            let state = panel::State::new(self, preview, editable);
            let reading = self.meter.as_ref().map(|m| m.reading);
            let dirty_from = self.panel.append(state, reading, &mut instances.data);
            self.overlay
                .upload(d, q, instances, self.panel.masks(), dirty_from);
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
        if let Driver::Live(live) = &mut self.driver
            && let Some(publication) = live.poll().map_err(BootError::Generic)?
        {
            self.install(publication.snapshot);
            for receipt in publication.receipts {
                self.accepted(receipt.accepted.map_err(BootError::Generic)?);
            }
        }
        let dt = ctx.time.delta;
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
            Err(BootError::Wgpu(WgpuError::SurfaceTimeout)) => return Ok(()),
            Err(BootError::Wgpu(WgpuError::SurfaceOccluded)) => {
                self.reset_meter();
                return Ok(());
            }
            Err(BootError::Wgpu(WgpuError::SurfaceOutdated | WgpuError::SurfaceLost)) => {
                self.reset_meter();
                g.surface.configure(&g.device, &g.config);
                return Ok(());
            }
            Err(e) => return Err(e),
        };
        let start = self.meter.as_ref().map(|_| Instant::now());
        self.render(&g.device, &g.queue, frame.view(), ViewTiming::default())?;
        let render = start.map(|t| t.elapsed());
        frame.present();
        if let (Some(meter), Some(render)) = (&mut self.meter, render) {
            meter.presented(Instant::now(), render, || {
                self.renderer.as_ref().unwrap().stats()
            });
        }
        if let Some(n) = &mut self.check {
            *n += 1;
        }
        Ok(())
    }
    fn resize_event(&mut self, ctx: &mut Context, w: f32, h: f32) -> GameResult {
        self.reset_meter();
        self.camera.resize(w as u32, h as u32);
        if w > 0. && h > 0. {
            self.target.resize(&ctx.gfx.device, w as u32, h as u32);
        }
        Ok(())
    }
    fn focus_event(&mut self, ctx: &mut Context, gained: bool) -> GameResult {
        self.reset_meter();
        if !gained {
            ctx.keyboard = Default::default();
            ctx.mouse = Default::default();
            self.menu = false;
            self.grab(ctx, false)?;
        }
        Ok(())
    }
    fn key_down_event(&mut self, ctx: &mut Context, input: KeyEvent, repeat: bool) -> GameResult {
        if let PhysicalKey::Code(key) = input.physical_key {
            self.press_key(ctx, key, repeat)?;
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
        } else if button == MouseButton::Left && self.brush.dragging() {
            self.brush.cancel();
            self.notice = Some((self.tick + 45, "已取消选区"));
        } else if button == MouseButton::Left && !self.captured {
            self.grab(ctx, true)?;
        } else if self.captured && button == MouseButton::Right {
            self.scroll = PixelScroll::default();
            self.notice = None;
            self.brush
                .press(&self.camera, &self.state.voxels, self.tick);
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
    fn mouse_wheel_event(&mut self, ctx: &mut Context, _: f32, y: f32) -> GameResult {
        if !self.captured || !y.is_finite() || y == 0. {
            return Ok(());
        }
        let editing = self.brush.dragging();
        let pressed = ctx.mouse.is_button_down(MouseButton::Right);
        let steps = match ctx.mouse.last_wheel_delta {
            Some(MouseScrollDelta::PixelDelta(p)) => {
                let dy = p.y / ctx.gfx.window.scale_factor();
                self.scroll.steps(Instant::now(), dy, editing || pressed)
            }
            _ => (y.signum() * y.abs().round().max(1.)) as i32,
        };
        if steps != 0 && (editing || !pressed) {
            self.brush
                .wheel(if editing { steps } else { steps.signum() });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use KeyCode::*;

    #[test]
    fn aa_preserves_workshop_window_and_capture_modes() {
        let parse = |args: &[&str]| parse_args(args.iter().copied().map(OsString::from));
        let (mode, aa) = parse(&[]).unwrap();
        assert!(mode.is_none());
        assert_eq!(aa, AntiAliasing::default());

        let (mode, aa) = parse(&["--aa", "off", "--window-check"]).unwrap();
        assert!(matches!(mode, Some(Mode::WindowCheck)));
        assert_eq!(aa, AntiAliasing::Off);

        for flag in [
            "--capture-dir",
            "--capture-transactions",
            "--capture-ao",
            "--capture-materials",
        ] {
            let (mode, aa) = parse(&[flag, "out dir", "--aa", "smaa"]).unwrap();
            assert_eq!(aa, AntiAliasing::Smaa);
            let Some(Mode::Capture(capture, path)) = mode else {
                panic!("expected capture for {flag}");
            };
            assert_eq!(path, Path::new("out dir"));
            assert!(matches!(
                (flag, capture),
                ("--capture-dir", audit::Capture::Brush)
                    | ("--capture-transactions", audit::Capture::Transactions)
                    | ("--capture-ao", audit::Capture::Occlusion)
                    | ("--capture-materials", audit::Capture::Materials)
            ));
        }

        for args in [
            &["--capture-dir"][..],
            &["--capture-dir", "--aa"],
            &["--capture-dir", "out", "--window-check"],
            &["--aa"],
            &["--aa", "bad"],
            &["--aa", "smaa", "--aa", "fxaa"],
        ] {
            assert!(parse(args).is_err(), "{args:?}");
        }
    }

    #[test]
    fn pixel_wheel_accumulates_motion_without_spilling_into_tool_selection() {
        let mut scroll = PixelScroll::default();
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        assert_eq!(scroll.steps(at(0), 15., true), 0);
        assert_eq!(scroll.steps(at(8), 10., true), 1);
        assert_eq!(scroll.steps(at(16), 47., true), 2);
        assert_eq!(scroll.steps(at(24), 20., true), 0);
        assert_eq!(scroll.steps(at(32), -24., true), -1);
        assert_eq!(scroll.steps(at(48), -70., false), 0);
        assert_eq!(scroll.steps(at(160), -65., false), 0);
        assert_eq!(scroll.steps(at(350), 48., false), 1);
    }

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

use crate::{
    logic::{
        EditCommand, LogicWorld, Pose, SpatialId, SpatialSnapshot, StructureCommand,
        pick::{self, Hit, HitTarget},
        realtime::Realtime,
    },
    placement::Action,
};
use bootstarp_render::{
    BootError, Context, ContextBuilder, EventHandler, GameResult, WindowMode,
    error::WgpuError,
    event,
    winit::{
        event::{KeyEvent, MouseButton, MouseScrollDelta},
        keyboard::{KeyCode, PhysicalKey},
        window::CursorGrabMode,
    },
};
use brush::{Brush, Form, Plane, Preview, Region, Tool};
use glam::{DVec3, IVec3};
use isleward_render::{
    AntiAliasing, Camera, Material, OverlayFrame, Publication, RenderScene, RenderView, SceneStats,
    ViewTiming,
};
use std::{
    ffi::OsString,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};
use voxel::{
    Face, MaterialId, ModelVersion, Orientation, Shape, ShapeKind, Spin, StateId, Symbol,
    VoxelModel,
};
mod audit;
mod brush;
mod capture;
mod fittings;
pub mod forest;
mod overlay;
mod panel;
mod performance;
mod tree;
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

const USAGE: &str = "usage: workshop [--aa off|fxaa|smaa] [--tree | --capture-tree NEW_DIRECTORY | --capture-forest NEW_DIRECTORY | --capture-dir NEW_DIRECTORY | --capture-transactions NEW_DIRECTORY | --capture-ao NEW_DIRECTORY | --capture-materials NEW_DIRECTORY | --window-check]; tree modes accept --set name=value; F6 cycles AA";

enum Mode {
    WindowCheck,
    Capture(audit::Capture, PathBuf),
    Tree(Option<PathBuf>, Vec<String>),
}

fn parse_args(
    mut args: impl Iterator<Item = OsString>,
) -> GameResult<(Option<Mode>, AntiAliasing)> {
    let usage = || BootError::Config(USAGE.into());
    let mut mode = None;
    let mut aa = None;
    let mut overrides = Vec::new();
    while let Some(flag) = args.next() {
        let name = flag.to_str().ok_or_else(usage)?;
        if name == "--set" {
            let pair = args
                .next()
                .and_then(|s| s.into_string().ok())
                .ok_or_else(usage)?;
            if !pair.contains('=') {
                return Err(usage());
            }
            overrides.push(pair);
            continue;
        }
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
        if name == "--tree" {
            mode = Some(Mode::Tree(None, Vec::new()));
            continue;
        }
        let dir = args.next().ok_or_else(usage)?;
        if dir.to_string_lossy().starts_with("--") {
            return Err(usage());
        }
        if name == "--capture-tree" {
            mode = Some(Mode::Tree(Some(dir.into()), Vec::new()));
            continue;
        }
        let capture = match name {
            "--capture-forest" => audit::Capture::Forest,
            "--capture-dir" => audit::Capture::Brush,
            "--capture-transactions" => audit::Capture::Transactions,
            "--capture-ao" => audit::Capture::Occlusion,
            "--capture-materials" => audit::Capture::Materials,
            _ => return Err(usage()),
        };
        mode = Some(Mode::Capture(capture, dir.into()));
    }
    if let Some(Mode::Tree(_, params)) = &mut mode {
        *params = overrides;
    } else if !overrides.is_empty() {
        return Err(usage());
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
    let window_check = matches!(mode, Some(Mode::WindowCheck));
    let planted = match mode {
        Some(Mode::Capture(capture, dir)) => return audit::run(&dir, capture, aa),
        Some(Mode::Tree(dir, overrides)) => {
            let planted = tree::Planted::load(tree::Planting::CloseUp(&overrides))
                .map_err(BootError::Config)?;
            if let Some(dir) = dir {
                return audit::run(&dir, audit::Capture::Tree(Box::new(planted)), aa);
            }
            planted
        }
        None | Some(Mode::WindowCheck) => {
            tree::Planted::load(tree::Planting::Islands).map_err(BootError::Config)?
        }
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
            Some(planted),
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
    Live(Realtime<Vec<SpatialSnapshot>>),
}

pub struct Workshop {
    check: Option<u64>,
    trees: Option<tree::Oaks>,
    catalog: Option<fittings::Catalog>,
    parts: fittings::PartTool,
    guides: Option<overlay::Cache>,
    driver: Driver,
    deck_id: SpatialId,
    states: Vec<SpatialSnapshot>,
    brush: Brush,
    camera: Camera,
    tick: u64,
    captured: bool,
    menu: bool,
    wireframe: bool,
    meter: Option<performance::Meter>,
    mouse: [f32; 2],
    scroll: PixelScroll,
    notice: Option<(u64, &'static str)>,
    target: RenderView,
    panel: panel::Panel,
    renderer: Option<RenderScene>,
}

impl Workshop {
    pub fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        w: u32,
        h: u32,
        aa: AntiAliasing,
    ) -> Self {
        Self::with_clock(device, format, w, h, aa, false, None)
    }

    fn with_clock(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        w: u32,
        h: u32,
        aa: AntiAliasing,
        live: bool,
        planted: Option<tree::Planted>,
    ) -> Self {
        let mut camera = Camera::new(DVec3::ZERO);
        camera.resize(w, h);
        let target = RenderView::new(device, format, w, h, aa);
        let (mut world, id, trees) = if let Some(planted) = planted {
            (planted.world, planted.id, Some(planted.trees))
        } else {
            let mut world = LogicWorld::default();
            let id = world
                .spawn(yard::yard(), Pose::IDENTITY)
                .expect("valid yard");
            (world, id, None)
        };
        let catalog = trees.as_ref().map(|oaks| {
            fittings::Catalog::register(&mut world, &oaks.kind).expect("valid workshop fittings")
        });
        let states = world.snapshots();
        let tick = states[0].tick;
        let driver = if live {
            Driver::Live(Realtime::start_scene(world))
        } else {
            Driver::Replay(world)
        };
        let mut host = Self {
            check: None,
            trees,
            catalog,
            parts: fittings::PartTool::default(),
            guides: None,
            driver,
            deck_id: id,
            states,
            brush: Brush::default(),
            camera,
            tick,
            captured: false,
            menu: false,
            wireframe: false,
            meter: None,
            mouse: [-1.; 2],
            scroll: PixelScroll::default(),
            notice: None,
            target,
            panel: panel::Panel::new(),
            renderer: None,
        };
        host.home();
        host
    }
    fn home(&mut self) {
        self.brush.cancel();
        if let Some(config) = self.trees.as_ref().and_then(|trees| trees.close_up) {
            tree::Oaks::frame(config, &mut self.camera);
            return;
        }
        self.camera.position = DVec3::new(0.3, -3.75, 1.62);
        self.camera.look_at(DVec3::new(0.03, 0.3, 0.));
    }
    fn press_key(&mut self, ctx: &Context, key: KeyCode, repeat: bool) -> GameResult {
        if repeat {
            return Ok(());
        }
        if self.brush.tool == Tool::Place
            && self.brush.orientation_key(
                key,
                self.captured || self.menu,
                &self.camera,
                &self.states[self.target_index()],
            )
        {
            return Ok(());
        }
        match key {
            KeyCode::Escape => {
                self.menu = false;
                self.grab(ctx, false)?;
            }
            KeyCode::Tab
                if self.captured && matches!(self.brush.tool, Tool::Place | Tool::Part) =>
            {
                self.grab(ctx, false)?;
                self.menu = true;
            }
            KeyCode::KeyB if self.captured && self.catalog.is_some() => {
                self.brush.cancel();
                self.brush.tool = Tool::Part;
                self.parts.removing = false;
                self.notice = None;
            }
            KeyCode::KeyX if self.captured && self.brush.tool == Tool::Part => {
                self.parts.removing = !self.parts.removing;
                self.notice = None;
            }
            KeyCode::KeyR if self.captured && self.brush.tool == Tool::Part => {
                if !self.parts.removing {
                    self.parts.spin = Orientation {
                        spin: self.parts.spin,
                        ..Orientation::default()
                    }
                    .rotate()
                    .spin;
                }
            }
            KeyCode::KeyV
                if self.captured && matches!(self.brush.tool, Tool::Place | Tool::Remove) =>
            {
                self.brush.cycle_plane()
            }
            KeyCode::F3 => self.meter = self.meter.is_none().then(performance::Meter::default),
            KeyCode::F6 => {
                let aa = self.target.view.anti_aliasing().next();
                self.target.view.set_anti_aliasing(&ctx.gfx.device, aa);
                ctx.gfx.window.set_title(&window_title(aa));
                println!("workshop aa={}", aa.as_str());
                self.reset_meter();
            }
            KeyCode::KeyL => self.wireframe = !self.wireframe,
            KeyCode::KeyO => self.target.view.ao_enabled = !self.target.view.ao_enabled,
            KeyCode::KeyR if self.captured => self.home(),
            KeyCode::KeyH
                if self.trees.as_ref().is_some_and(|o| o.close_up.is_none()) && !self.menu =>
            {
                self.brush.cancel();
                forest::visit(&mut self.camera);
            }
            KeyCode::KeyT
                if self.captured && !self.brush.dragging() && self.brush.tool != Tool::Part =>
            {
                self.edit_oak()?
            }
            _ => {}
        }
        Ok(())
    }
    fn deck(&self) -> &SpatialSnapshot {
        self.states
            .iter()
            .find(|s| s.id == self.deck_id)
            .expect("workshop deck")
    }

    fn hit(&self) -> Option<(&SpatialSnapshot, Hit)> {
        pick::pick_scene(
            &self.states,
            self.camera.position,
            self.camera.forward(),
            16.,
        )
    }

    fn target_index(&self) -> usize {
        self.brush
            .owner()
            .or_else(|| self.hit().map(|(s, _)| s.id))
            .and_then(|id| self.states.binary_search_by_key(&id, |s| s.id).ok())
            .unwrap_or(0)
    }

    fn part_aim(&self) -> Result<fittings::Aim, &'static str> {
        let catalog = self.catalog.as_ref().ok_or("部件库不可用")?;
        let (state, hit) = self.hit().ok_or("超出操作范围")?;
        self.parts.aim(catalog, state, hit.target)
    }

    fn sample_part(&mut self) {
        let part = pick::pick_scene(
            &self.states,
            self.camera.position,
            self.camera.forward(),
            16.,
        )
        .and_then(|(s, hit)| match hit.target {
            HitTarget::Part(key) => s.parts.get(key),
            HitTarget::Voxel { .. } => None,
        });
        let sampled = part
            .zip(self.catalog.as_ref())
            .is_some_and(|(p, c)| self.parts.sample(c, p));
        self.notice = Some((
            self.tick + 50,
            if sampled {
                "已吸取部件"
            } else {
                "请瞄准部件"
            },
        ));
    }

    fn edit_oak(&mut self) -> GameResult {
        let Some(trees) = &self.trees else {
            return Ok(());
        };
        let request = self
            .hit()
            .ok_or("请瞄准草地或树木")
            .and_then(|(target, _)| forest::edit(&trees.kind, &self.camera, target));
        self.submit_part(request)
    }

    fn submit_part(&mut self, request: Result<StructureCommand, &'static str>) -> GameResult {
        let command = match request {
            Ok(command) => command,
            Err(message) => {
                self.notice = Some((self.tick + 90, message));
                return Ok(());
            }
        };
        if let Driver::Live(live) = &mut self.driver {
            let queued = live.submit(command).map_err(BootError::Generic)?;
            self.notice = Some((
                self.tick + 30,
                if queued {
                    "正在编辑部件"
                } else {
                    "编辑队列已满，请重试"
                },
            ));
        } else {
            let count = self.replay_tick(self.tick, Some(command.into()))?;
            self.accepted(count);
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
        self.target.view.ao_enabled = enabled;
    }

    pub fn request(
        &mut self,
        tick: u64,
        action: Action,
        material: Symbol,
        cells: impl IntoIterator<Item = IVec3>,
    ) -> GameResult<usize> {
        let command = EditCommand {
            target: self.deck_id,
            action,
            material,
            cells: cells.into_iter().collect(),
        };
        self.replay_tick(tick, Some(command.into()))
    }

    pub fn model(&self) -> &ModelVersion {
        &self.deck().voxels
    }

    pub fn published_revision(&self) -> Option<u64> {
        self.renderer.as_ref()?.published_revision(self.deck_id)
    }

    pub fn scene_stats(&self) -> Option<SceneStats> {
        self.renderer.as_ref().map(RenderScene::stats)
    }

    pub fn advance(&mut self, tick: u64) -> GameResult {
        self.replay_tick(tick, None).map(|_| ())
    }

    fn install(&mut self, states: Vec<SpatialSnapshot>) {
        self.tick = states[0].tick;
        if states.iter().any(|s| {
            self.states
                .binary_search_by_key(&s.id, |old| old.id)
                .is_ok_and(|i| self.states[i].rejected != s.rejected)
        }) {
            self.notice = Some((self.tick + 160, "结构状态无效，操作已取消"));
        }
        if self
            .brush
            .owner()
            .is_some_and(|id| !states.iter().any(|s| s.id == id))
        {
            self.brush.cancel();
        }
        self.states = states;
    }

    // Selection previews may be drawn at S before the button is released at S.
    fn begin_input(&mut self, tick: u64) -> GameResult {
        let Driver::Replay(world) = &mut self.driver else {
            return Err(BootError::Generic("cannot seek a live world".into()));
        };
        world.advance_before(tick).map_err(BootError::Generic)?;
        let states = world.snapshots();
        self.install(states);
        self.tick = tick;
        Ok(())
    }

    fn replay_tick(
        &mut self,
        tick: u64,
        command: Option<crate::logic::Command>,
    ) -> GameResult<usize> {
        bootstarp_render::profile_zone!("Workshop.Authority");
        let Driver::Replay(world) = &mut self.driver else {
            return Err(BootError::Generic("cannot step a live world".into()));
        };
        if command.is_none() && world.next_tick().checked_sub(1) == Some(tick) {
            return Ok(0);
        }
        world.advance_before(tick).map_err(BootError::Generic)?;
        let mut report = world.step_commands(command).map_err(BootError::Generic)?;
        let states = world.snapshots();
        self.install(states);
        report
            .accepted
            .pop()
            .map_or(Ok(0), |r| r.map(|a| a.count))
            .map_err(BootError::Generic)
    }
    pub fn finish_profile(&self, d: &wgpu::Device, q: &wgpu::Queue) {
        self.target.finish_profile(d, q);
        if let Some(scene) = &self.renderer {
            scene.finish_profile();
        }
    }
    fn preview_at(&self, index: usize) -> Preview {
        let mut preview = self
            .brush
            .preview(&self.camera, &self.states[index], self.tick);
        if !self.captured {
            preview.area = None;
            preview.grid = None;
        }
        preview
    }

    fn preview(&self) -> Preview {
        self.preview_at(self.target_index())
    }

    fn press(&mut self) {
        let index = self.target_index();
        self.brush
            .press(&self.camera, &self.states[index], self.tick);
    }

    fn release(&mut self) -> GameResult {
        bootstarp_render::profile_zone!("Workshop.EditRequest");
        let index = self.target_index();
        let Some(command) = self
            .brush
            .release(&self.camera, &self.states[index], self.tick)
        else {
            self.accepted(0);
            return Ok(());
        };
        if let Driver::Live(live) = &mut self.driver {
            if !live.submit(command).map_err(BootError::Generic)? {
                self.notice = Some((self.tick + 65, "编辑队列已满，请重试"));
            }
        } else {
            let n = self.replay_tick(self.tick, Some(command.into()))?;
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
            let mut scene = RenderScene::with_materials(d, q, &materials).map_err(gpu_error)?;
            if let Some(catalog) = &self.catalog {
                catalog.meshes(&mut scene).map_err(gpu_error)?;
            }
            self.renderer = Some(scene);
        }
        let scene = self.renderer.as_mut().unwrap();
        scene.set_wireframe(self.wireframe);
        let states: Vec<_> = self.states.iter().collect();
        if let Publication::WaitingForMesh(name) = scene
            .prepare(states[0].tick, &states, &self.camera)
            .map_err(gpu_error)?
        {
            return Err(gpu_error(format!("unregistered workshop mesh: {name}")));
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
        let scene = self.renderer.as_ref().unwrap();
        bootstarp_render::profile_plot!("Workshop authority revision", self.model().version());
        bootstarp_render::profile_plot!(
            "Workshop published revision",
            self.published_revision().unwrap_or(0)
        );
        bootstarp_render::profile_plot!("Scene geometry bytes", scene.stats().geometry_bytes);
        let (previews, grid, part, state) = {
            bootstarp_render::profile_zone!("Workshop.SelectionHUD");
            let index = self.target_index();
            let preview = self.preview_at(index);
            let target = &self.states[index];
            let hit = (self.captured
                && (self.brush.tool == Tool::Part
                    || (self.brush.tool == Tool::Place
                        && preview.area.is_none()
                        && !self.brush.dragging())))
            .then(|| self.hit())
            .flatten()
            .map(|(_, hit)| hit);
            use overlay::Focus;
            let focus = match (self.brush.tool, preview.area, hit.map(|h| h.target)) {
                (Tool::Part, _, Some(hit)) => Some(Focus::Part(self.parts, hit)),
                (Tool::Place, Some(area), _) if area.volume() <= brush::MAX_CELLS => {
                    Some(Focus::Brush(area))
                }
                (Tool::Place, None, Some(HitTarget::Part(key))) => Some(Focus::Inspect(key)),
                _ => None,
            };
            overlay::Cache::update(&mut self.guides, target, focus, self.catalog.as_ref());
            let guidance = self.guides.as_ref().map(|c| &c.guidance);
            let grid = preview.grid.or_else(|| guidance?.grid(target.pose));
            let (selected, editable) =
                overlay::preview(target, self.tick, &self.brush, preview, guidance);
            let mut previews = vec![selected];
            for (other, s) in self.states.iter().enumerate() {
                if other != index && s.active().len() != 0 {
                    previews.push(
                        overlay::preview(
                            s,
                            self.tick,
                            &self.brush,
                            Preview {
                                area: None,
                                grid: None,
                                ..preview
                            },
                            None,
                        )
                        .0,
                    );
                }
            }
            let label = guidance.and_then(|g| g.label.as_deref());
            let hint = match (self.brush.tool, hit, label) {
                (Tool::Part, Some(hit), Some(label)) => {
                    Some(format!("{label}    {:.2} m", hit.distance))
                }
                (Tool::Part, None, _) if self.captured => Some("超出操作范围".into()),
                _ => label.map(str::to_owned),
            };
            let state = panel::State::new(self, preview, editable, hint);
            (
                previews,
                grid,
                guidance.and_then(|g| g.preview(target)),
                state,
            )
        };
        let reading = self.meter.as_ref().map(|m| m.reading);
        let overlays = OverlayFrame {
            grid,
            previews: &previews,
            part,
            hud: Some(self.panel.update(state, reading)),
        };
        self.target
            .submit(scene, &self.camera, view, timing, overlays)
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
                match receipt.accepted {
                    Ok(n) => self.accepted(n),
                    Err(reason) => {
                        eprintln!("workshop edit rejected: {reason}");
                        self.notice = Some((self.tick + 90, "操作冲突，请检查选区"));
                    }
                }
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
            self.target.view.resize(&ctx.gfx.device, w as u32, h as u32);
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
        } else if button == MouseButton::Left && self.brush.tool == Tool::Part {
            self.sample_part();
        } else if self.captured && button == MouseButton::Right {
            self.scroll = PixelScroll::default();
            self.notice = None;
            if self.brush.tool == Tool::Part {
                let request = self.part_aim().and_then(|aim| aim.command);
                self.submit_part(request)?;
            } else {
                self.press();
            }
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
        let (mode, _) = parse(&["--set", "height=5m", "--tree", "--set", "yaw=-90deg"]).unwrap();
        assert!(
            matches!(mode, Some(Mode::Tree(None, vars)) if vars == ["height=5m", "yaw=-90deg"])
        );
        let (mode, _) = parse(&["--capture-tree", "new"]).unwrap();
        assert!(matches!(mode, Some(Mode::Tree(Some(dir), _)) if dir == Path::new("new")));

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
            &["--set", "seed=12"],
            &["--tree", "--set", "seed"],
            &["--capture-tree", "--tree"],
            &["--tree", "--window-check"],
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

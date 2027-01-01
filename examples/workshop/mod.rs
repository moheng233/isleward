use crate::{
    logic::{
        Command, Control, EditCommand, LogicWorld, Pose, SpatialId, SpatialSnapshot,
        StructureCommand, WorkshopControl,
        pick::{self, Hit, HitTarget},
        realtime::Realtime,
    },
    placement::Action,
};
use bootstarp_render::{
    BootError, Context, ContextBuilder, EventHandler, GameResult, InputLayer, InputMode,
    WindowMode,
    error::WgpuError,
    event,
    winit::{
        event::{KeyEvent, MouseButton, MouseScrollDelta},
        keyboard::{KeyCode, PhysicalKey},
    },
};
use brush::{Brush, BuildItem, Form, Plane, Preview, Region, Tool};
use glam::{DVec3, IVec3};
use isleward::scenes::{MATERIALS, scene_materials, yard};
use isleward_render::{
    AntiAliasing, Camera, OverlayFrame, Publication, RenderScene, RenderView, SceneStats,
    ViewTiming,
};
use std::{
    ffi::OsString,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};
use voxel::{Face, MaterialId, Orientation, ShapeKind, Spin, StateId, Symbol};
#[cfg(test)]
use voxel::{Shape, VoxelModel};
mod audit;
mod brush;
mod build;
pub(super) mod capture;
mod fittings;
mod forest;
mod gravity;
mod helm;
mod inspector;
mod mechanisms;
mod overlay;
mod panel;
mod performance;
mod physics_replay;
mod platforms;
mod rotor;
mod tree;
mod voyage;
mod weld;

const USAGE: &str = "usage: workshop [--aa off|fxaa|smaa] [--capture-platforms NEW_DIRECTORY | --capture-travel NEW_DIRECTORY | --mechanisms | --capture-mechanisms NEW_DIRECTORY | --capture-rotor NEW_DIRECTORY | --tree | --capture-tree NEW_DIRECTORY | --capture-forest NEW_DIRECTORY | --capture-dir NEW_DIRECTORY | --capture-transactions NEW_DIRECTORY | --capture-ao NEW_DIRECTORY | --capture-materials NEW_DIRECTORY | --capture-physics NEW_DIRECTORY | --capture-gravity NEW_DIRECTORY | --capture-weld NEW_DIRECTORY | --capture-inspector NEW_DIRECTORY | --window-check]; tree modes accept --set name=value; stand on a pad and right-click a highlighted gate with empty hands; F4 toggles camera; F6 cycles AA; Shift+P physics inspector";

enum Mode {
    WindowCheck,
    Capture(audit::Capture, PathBuf),
    Physics(PathBuf),
    Mechanisms(Option<PathBuf>),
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
        if name == "--mechanisms" {
            mode = Some(Mode::Mechanisms(None));
            continue;
        }
        if name == "--capture-physics" {
            let dir = args.next().ok_or_else(usage)?;
            if dir.to_string_lossy().starts_with("--") {
                return Err(usage());
            }
            mode = Some(Mode::Physics(dir.into()));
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
        if name == "--capture-mechanisms" {
            mode = Some(Mode::Mechanisms(Some(dir.into())));
            continue;
        }
        let capture = match name {
            "--capture-platforms" => audit::Capture::Platforms,
            "--capture-travel" => audit::Capture::Travel,
            "--capture-forest" => audit::Capture::Forest,
            "--capture-rotor" => audit::Capture::Rotor,
            "--capture-gravity" => audit::Capture::Gravity,
            "--capture-weld" => audit::Capture::Weld,
            "--capture-inspector" => audit::Capture::Inspector,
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
        Some(Mode::Physics(dir)) => return physics_replay::run(&dir, aa),
        Some(Mode::Mechanisms(dir)) => return mechanisms::run(dir.as_deref(), aa),
        Some(Mode::Tree(dir, overrides)) => {
            let planted = tree::Planted::load(tree::Planting::CloseUp(&overrides))
                .map_err(BootError::Config)?;
            if let Some(dir) = dir {
                return audit::run(&dir, audit::Capture::Tree(Box::new(planted)), aa);
            }
            planted
        }
        None => platforms::load().map_err(BootError::Config)?,
        Some(Mode::WindowCheck) => {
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
    let make_host =
        move |ctx: &mut Context| Workshop::windowed(&ctx.gfx, aa, planted, !window_check);
    if window_check {
        event::try_run(config, events, move |ctx| {
            make_host(ctx).map(audit::Window::new)
        })
    } else {
        event::try_run(config, events, make_host)
    }
}

impl Workshop {
    fn windowed(
        g: &bootstarp_render::GraphicsContext,
        aa: AntiAliasing,
        planted: tree::Planted,
        live: bool,
    ) -> GameResult<Self> {
        let s = g.window.inner_size();
        let (w, h) = (s.width.max(1), s.height.max(1));
        let (device, queue, format) = (&g.device, &g.queue, g.surface_format);
        let catalog = fittings::Catalog::native();
        let (target, scene, ui) = std::thread::scope(|scope| -> GameResult<_> {
            let target = std::thread::Builder::new()
                .name("workshop-view".into())
                .spawn_scoped(scope, || RenderView::new(device, format, w, h, aa))?;
            let scene = std::thread::Builder::new()
                .name("workshop-scene".into())
                .spawn_scoped(scope, || Self::load_scene(device, queue, Some(&catalog)))?;
            let mut ui = bootstarp_ui::Ui::new(
                g,
                panel::Panel::default(),
                panel::settings(s, g.window.scale_factor()),
            );
            let scene = scene
                .join()
                .map_err(|_| gpu_error("scene loader panicked"))?
                .map_err(gpu_error)?;
            panel::warm_up(&mut ui, device, &scene, &catalog)?;
            let mut target = target
                .join()
                .map_err(|_| gpu_error("view loader panicked"))?;
            target.prepare_construction(&scene).map_err(gpu_error)?;
            Ok((target, scene, ui))
        })?;
        let mut host = Self::with_clock(target, w, h, live, Some((planted, catalog)));
        host.meter = Some(performance::Meter::default());
        host.renderer = Some(scene);
        host.panel = Some(ui);
        Ok(host)
    }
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
    Replay(Box<LogicWorld>),
    Live(Realtime<Vec<SpatialSnapshot>>),
}

struct Workshop {
    trees: Option<tree::Oaks>,
    voyage: Option<voyage::Voyage>,
    helm_camera: helm::View,
    catalog: Option<fittings::Catalog>,
    parts: fittings::PartTool,
    part_press: Option<build::PartPress>,
    pending_rotor: Option<(SpatialId, crate::logic::RotorCommand)>,
    rotor_menu: Option<rotor::Settings>,
    library: Option<panel::Library>,
    guides: Option<overlay::Cache>,
    driver: Driver,
    deck_id: SpatialId,
    states: Vec<SpatialSnapshot>,
    brush: Brush,
    held: Option<gravity::Handle>,
    pending_lock: Option<gravity::PendingLock>,
    replica: Option<gravity::Replica>,
    framing: gravity::Framing,
    weld: Option<weld::Selection>,
    weld_feedback: weld::Feedback,
    camera: Camera,
    debug_camera: bool,
    jump_pending: bool,
    tick: u64,
    captured: bool,
    wireframe: bool,
    inspector: inspector::Inspector,
    meter: Option<performance::Meter>,
    scroll: PixelScroll,
    notice: Option<(u64, &'static str)>,
    target: RenderView,
    panel: Option<bootstarp_ui::Ui<panel::Panel>>,
    renderer: Option<RenderScene>,
}

fn initialize_live_physics(world: &mut LogicWorld) -> Result<(), String> {
    initialize_physics(world, None)
}

fn initialize_physics(
    world: &mut LogicWorld,
    moving: Option<(SpatialId, DVec3)>,
) -> Result<(), String> {
    for state in world.snapshots() {
        let velocity = moving
            .filter(|&(id, _)| id == state.id)
            .map_or(DVec3::ZERO, |(_, v)| v);
        world.enable_island(state.id, IVec3::NEG_Z, velocity)?;
    }
    world.spawn_player(DVec3::new(0.3, -3.75, 0.))
}

impl Workshop {
    fn offscreen(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        w: u32,
        h: u32,
        aa: AntiAliasing,
        planted: Option<tree::Planted>,
    ) -> Self {
        let target = RenderView::new(device, format, w, h, aa);
        Self::with_clock(
            target,
            w,
            h,
            false,
            planted.map(|p| (p, fittings::Catalog::native())),
        )
    }

    fn with_clock(
        target: RenderView,
        w: u32,
        h: u32,
        live: bool,
        planted: Option<(tree::Planted, fittings::Catalog)>,
    ) -> Self {
        let mut camera = Camera::new(DVec3::ZERO);
        camera.resize(w, h);
        let voyage = planted
            .as_ref()
            .and_then(|(p, _)| p.gates)
            .map(voyage::Voyage::new);
        let (mut world, id, trees, catalog) = if let Some((planted, catalog)) = planted {
            (
                planted.world,
                planted.id,
                Some(planted.trees),
                Some(catalog),
            )
        } else {
            let mut world = LogicWorld::default();
            let id = world
                .spawn(yard::yard(), Pose::IDENTITY)
                .expect("valid yard");
            (world, id, None, None)
        };
        let debug_camera = trees.as_ref().is_some_and(|trees| trees.close_up.is_some());
        if live && voyage.is_none() {
            initialize_live_physics(&mut world).expect("valid workshop physics");
            if !debug_camera {
                gravity::practice_crate(&mut world).expect("clear deck for practice crate");
            }
        }
        let states = world.snapshots();
        let tick = states[0].tick;
        let mut brush = Brush::default();
        brush.physical_tools = states[0].player.is_some();
        let driver = if live {
            Driver::Live(Realtime::start_scene(world))
        } else {
            Driver::Replay(Box::new(world))
        };
        let mut host = Self {
            trees,
            voyage,
            catalog,
            parts: fittings::PartTool::default(),
            part_press: None,
            pending_rotor: None,
            rotor_menu: None,
            helm_camera: helm::View::default(),
            library: None,
            guides: None,
            driver,
            deck_id: id,
            states,
            brush,
            held: None,
            pending_lock: None,
            replica: None,
            framing: gravity::Framing::default(),
            weld: None,
            weld_feedback: weld::Feedback::default(),
            camera,
            debug_camera,
            jump_pending: false,
            tick,
            captured: false,
            wireframe: false,
            inspector: inspector::Inspector::default(),
            meter: None,
            scroll: PixelScroll::default(),
            notice: None,
            target,
            panel: None,
            renderer: None,
        };
        host.home();
        host
    }
    fn home(&mut self) {
        self.cancel_build();
        if let Some(nav) = &self.voyage {
            let player = self.deck().player.unwrap();
            let index = if self.debug_camera {
                platforms::HOME
            } else {
                nav.location(player.feet).unwrap_or(platforms::HOME)
            };
            let eye = if self.debug_camera {
                platforms::SITES[index].feet() + DVec3::Z * 1.62
            } else {
                player.eye()
            };
            platforms::SITES[index].arrive(&mut self.camera, eye);
            return;
        }
        if let Some(config) = self.trees.as_ref().and_then(|trees| trees.close_up) {
            tree::Oaks::frame(config, &mut self.camera);
            return;
        }
        self.camera.position = DVec3::new(0.3, -3.75, 1.62);
        self.camera.look_at(DVec3::new(0.03, 0.3, 0.));
    }
    fn equip(&mut self, tool: Tool) -> GameResult {
        self.drop_held()?;
        self.replica = None;
        self.weld = None;
        self.cancel_build();
        self.brush.tool = tool;
        self.brush.removing = false;
        self.notice = None;
        self.scroll = PixelScroll::default();
        Ok(())
    }

    fn toggle_meter(&mut self) {
        self.meter = self.meter.is_none().then(performance::Meter::default);
    }

    fn press_key(&mut self, ctx: &Context, key: KeyCode, repeat: bool) -> GameResult {
        if self.helm_key(key, repeat)?
            || self.navigation_key(key, repeat)?
            || self.rotor_key(key, repeat)?
        {
            return Ok(());
        }
        if repeat
            && !(self.library.is_some()
                && matches!(
                    key,
                    KeyCode::ArrowUp
                        | KeyCode::ArrowDown
                        | KeyCode::ArrowLeft
                        | KeyCode::ArrowRight
                ))
        {
            return Ok(());
        }
        if self.library.is_none() && self.inspector_key(ctx, key)? {
            return Ok(());
        }
        if let Some(library) = self.library
            && self.library_key(library, key)?
        {
            return Ok(());
        }
        if self.brush.placing_voxels()
            && matches!(key, KeyCode::KeyR | KeyCode::KeyX | KeyCode::KeyG)
            && self.brush.orientation_key(
                key,
                self.captured || self.library.is_some_and(|l| l.page() == BuildItem::Voxel),
                &self.camera,
                &self.states[self.target_index()],
            )
        {
            return Ok(());
        }
        match key {
            KeyCode::Escape => {
                self.library = None;
                self.jump_pending = false;
                self.grab(false)?;
            }
            KeyCode::Space if self.captured && !self.debug_camera => self.jump_pending = true,
            KeyCode::Tab if self.captured && self.brush.tool == Tool::Build => {
                self.grab(false)?;
                self.library = Some(panel::Library::Quick(self.brush.item));
                self.refresh_overlay()?;
            }
            KeyCode::Tab if !self.captured && self.library.is_none() => self.browse()?,
            KeyCode::KeyB if self.library.is_none() => self.activate_tool(Tool::Build)?,
            KeyCode::KeyQ | KeyCode::KeyE
                if self.library.is_none() && self.brush.physical_tools =>
            {
                let tool = if key == KeyCode::KeyQ {
                    Tool::Gravity
                } else {
                    Tool::Weld
                };
                self.activate_tool(if self.captured && self.brush.tool == tool {
                    Tool::Hand
                } else {
                    tool
                })?;
            }
            KeyCode::KeyF if self.captured && self.brush.tool == Tool::Build => {
                self.part_press = None;
                self.brush.toggle_removal();
                self.notice = None;
                self.scroll = PixelScroll::default();
            }
            KeyCode::KeyF if self.captured && self.brush.tool == Tool::Gravity => {
                self.toggle_replica();
            }
            KeyCode::KeyG if self.captured && self.brush.tool == Tool::Gravity => {
                self.toggle_position_lock()?;
            }
            KeyCode::KeyX if self.captured && self.brush.tool == Tool::Gravity => {
                self.begin_delete();
            }
            KeyCode::KeyR if self.brush.tool == Tool::Gravity => {}
            KeyCode::KeyR if self.captured && self.brush.tool == Tool::Weld => self.turn_weld(),
            KeyCode::KeyR if self.captured && self.brush.tool == Tool::Build => {
                if !self.brush.removing
                    && self.brush.item == BuildItem::Part
                    && !self.part_pressed()
                {
                    self.parts.spin = Orientation {
                        spin: self.parts.spin,
                        ..Orientation::default()
                    }
                    .rotate()
                    .spin;
                }
            }
            KeyCode::KeyV
                if self.captured && self.brush.editing_voxels() && !self.part_pressed() =>
            {
                self.brush.cycle_plane()
            }
            KeyCode::F3 => self.toggle_meter(),
            KeyCode::F4 => {
                self.cancel_build();
                self.release_control()?;
                self.debug_camera = !self.debug_camera;
                self.notice = Some((
                    self.tick + 90,
                    if self.debug_camera {
                        "调试自由相机"
                    } else {
                        "玩家相机"
                    },
                ));
            }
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
                if self.trees.as_ref().is_some_and(|o| o.close_up.is_none())
                    && self.library.is_none() =>
            {
                self.cancel_build();
                self.release_control()?;
                self.debug_camera = true;
                let offset = if self.voyage.is_some() {
                    platforms::SITES[platforms::CAMP].origin.as_dvec3()
                        - forest::CENTER.as_dvec3() / 8.
                } else {
                    DVec3::ZERO
                };
                self.camera.position -= offset;
                forest::visit(&mut self.camera);
                self.camera.position += offset;
            }
            KeyCode::KeyT
                if self.captured
                    && !self.brush.dragging()
                    && !self.part_pressed()
                    && matches!(self.brush.tool, Tool::Hand | Tool::Build) =>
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

    fn selection_target(&self) -> (usize, Option<Hit>) {
        let (id, hit) = match self.brush.owner() {
            Some(owner) => (Some(owner), None),
            None => self
                .build_hit()
                .map_or((None, None), |(s, hit)| (Some(s.id), Some(hit))),
        };
        let index = id
            .and_then(|id| self.states.binary_search_by_key(&id, |s| s.id).ok())
            .unwrap_or(0);
        (index, hit)
    }

    fn target_index(&self) -> usize {
        self.selection_target().0
    }

    fn part_aim(&self) -> Result<fittings::Aim, &'static str> {
        let catalog = self.catalog.as_ref().ok_or("部件库不可用")?;
        let (state, hit) = self.build_hit().ok_or("超出操作范围")?;
        self.parts
            .aim(catalog, state, hit.target, self.brush.removing)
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
        if matches!(self.driver, Driver::Live(_)) {
            if self.send_live(command, 30)? {
                self.notice = Some((self.tick + 30, "正在编辑部件"));
            }
        } else {
            let count = self.replay_tick(self.tick, Some(command.into()))?;
            self.accepted(count);
        }
        Ok(())
    }
    fn submit_object(&mut self, command: Command) -> GameResult<bool> {
        let Driver::Replay(world) = &self.driver else {
            return self.send_live(command, 65);
        };
        let tick = self.tick.max(world.next_tick());
        self.replay_tick(tick, Some(command))?;
        Ok(true)
    }

    fn send_live(&mut self, command: impl Into<Command>, retry_ticks: u64) -> GameResult<bool> {
        if self.stopped() {
            return Ok(false);
        }
        let Driver::Live(live) = &mut self.driver else {
            return Err(BootError::Generic("cannot enqueue a replay edit".into()));
        };
        match self.weld_feedback.send(live, command) {
            Ok(true) => return Ok(true),
            Ok(false) => {
                self.notice = Some((self.tick + retry_ticks, "编辑队列已满，请重试"));
            }
            Err(error) => self.stop_live(error)?,
        }
        Ok(false)
    }

    fn stop_live(&mut self, error: String) -> GameResult {
        let Driver::Live(live) = &mut self.driver else {
            return Err(BootError::Generic(error));
        };
        let Some((reason, last)) = live.take_failure() else {
            return Err(BootError::Generic(error));
        };
        self.library = None;
        self.inspector.settings = false;
        self.rotor_menu = None;
        self.stop_travel();
        self.pending_rotor = None;
        if let Some(states) = last {
            self.install(states)?;
            self.follow_player();
        }
        eprintln!(
            "工坊模拟已停止，最后有效画面：第 {} 刻：{reason}",
            self.tick
        );
        let ui = self.panel.as_mut().ok_or(BootError::Generic(error))?;
        ui.program.stop(self.tick, reason);
        self.grab(false)
    }

    fn reset_meter(&mut self) {
        if let Some(meter) = &mut self.meter {
            *meter = performance::Meter::default();
        }
    }
    fn release_control(&mut self) -> GameResult {
        self.jump_pending = false;
        self.helm_camera.center_stick();
        self.held = None;
        self.replica = None;
        self.weld = None;
        if self.stopped() {
            return Ok(());
        }
        match &mut self.driver {
            Driver::Live(live) => live.release_control().map_err(BootError::Generic)?,
            Driver::Replay(world) => {
                world.release_workshop_control();
                world.tractor(crate::logic::TractorInput::Release);
            }
        }
        Ok(())
    }

    fn grab(&mut self, lock: bool) -> GameResult {
        let lock = lock && !self.stopped();
        self.cancel_build();
        self.scroll = PixelScroll::default();
        if !lock {
            self.release_control()?;
        }
        self.captured = lock;
        if let Some(ui) = &mut self.panel {
            ui.set_mode(if lock {
                InputMode::Game
            } else {
                InputMode::Overlay
            });
        }
        Ok(())
    }
    fn set_view(&mut self, position: DVec3, target: DVec3) {
        self.camera.position = position;
        self.camera.look_at(target);
    }

    fn player_control(&self, ctx: &Context) -> WorkshopControl {
        if self.debug_camera || !self.captured {
            return WorkshopControl::default();
        }
        let velocity = flight_velocity(self.camera.yaw, |key| ctx.keyboard.is_key_down(key));
        let direction = DVec3::new(velocity.x, velocity.y, 0.).normalize_or_zero();
        WorkshopControl {
            movement: Control {
                direction,
                run: ctx.keyboard.is_key_down(KeyCode::ShiftLeft)
                    || ctx.keyboard.is_key_down(KeyCode::ShiftRight),
                jump: self.jump_pending,
            },
            jump_held: ctx.keyboard.is_key_down(KeyCode::Space),
            descend: ctx.keyboard.is_key_down(KeyCode::ControlLeft)
                || ctx.keyboard.is_key_down(KeyCode::ControlRight),
        }
    }

    fn flying(&self) -> bool {
        !self.debug_camera && self.deck().player.is_some_and(|player| player.flying())
    }

    fn follow_player(&mut self) {
        if self.follow_helm() {
            return;
        }
        if !self.debug_camera
            && let Some(player) = self.deck().player
        {
            self.camera.position = player.eye();
        }
    }

    fn set_ssao(&mut self, enabled: bool) {
        self.target.view.ao_enabled = enabled;
    }

    fn request(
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

    fn advance(&mut self, tick: u64) -> GameResult {
        self.replay_tick(tick, None).map(|_| ())
    }

    fn install(&mut self, states: Vec<SpatialSnapshot>) -> GameResult {
        self.tick = states[0].tick;
        self.reconcile_rotor(&states)?;
        self.reconcile_position_lock(&states);
        self.brush.physical_tools = states[0].player.is_some();
        if let Some(player) = states[0].player
            && player.flight_blocked()
            && !self.deck().player.is_some_and(|p| p.flight_blocked())
        {
            self.notice = Some((self.tick + 90, "空间不足，请移至空旷处再退出飞行"));
        }
        if let Some(weld) = &self.weld
            && !weld.valid_in(&states)
        {
            self.weld = None;
            self.notice = Some((self.tick + 70, "源结构已变更，请重新选面"));
        }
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
        self.inspector.reconcile(&self.states, &states);
        self.reconcile_helm(&states);
        self.states = states;
        if let Some(nav) = &mut self.voyage
            && let Some(player) = self.states[0].player
        {
            nav.update(player.feet);
        }
        Ok(())
    }

    // Selection previews may be drawn at S before the button is released at S.
    fn begin_input(&mut self, tick: u64) -> GameResult {
        let Driver::Replay(world) = &mut self.driver else {
            return Err(BootError::Generic("cannot seek a live world".into()));
        };
        let message = self.weld_feedback.advance(world, tick)?;
        let states = world.snapshots();
        self.install(states)?;
        self.tick = tick;
        if let Some(text) = message {
            self.notice = Some((tick + 80, text));
        }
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
        let skipped = self.weld_feedback.advance(world, tick)?;
        let weld = matches!(command, Some(crate::logic::Command::Weld(_)));
        let mut report = world.step_commands(command).map_err(BootError::Generic)?;
        let states = world.snapshots();
        self.install(states)?;
        if let Some(text) = self.weld_feedback.settle(&report.outcomes).or(skipped) {
            self.notice = Some((tick + 80, text));
        }
        let Some(result) = report.accepted.pop() else {
            return Ok(0);
        };
        let accepted = result.map_err(BootError::Generic)?;
        if weld {
            self.weld_feedback
                .replay(accepted.transaction.expect("accepted weld"));
        }
        Ok(accepted.count)
    }
    fn finish_profile(&self, d: &wgpu::Device, q: &wgpu::Queue) {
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
        self.update_drag();
        let index = self.target_index();
        let Some(command) = self
            .brush
            .release(&self.camera, &self.states[index], self.tick)
        else {
            self.accepted(0);
            return Ok(());
        };
        if matches!(self.driver, Driver::Live(_)) {
            self.send_live(command, 65)?;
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
    fn load_scene(
        d: &wgpu::Device,
        q: &wgpu::Queue,
        catalog: Option<&fittings::Catalog>,
    ) -> Result<RenderScene, String> {
        let mut scene = RenderScene::with_materials(d, q, &scene_materials())?;
        if let Some(catalog) = catalog {
            catalog.meshes(&mut scene)?;
        }
        Ok(scene)
    }
    fn prepare(&mut self, d: &wgpu::Device, q: &wgpu::Queue) -> GameResult {
        bootstarp_render::profile_zone!("Workshop.Prepare");
        if self.renderer.is_none() {
            let scene = Self::load_scene(d, q, self.catalog.as_ref()).map_err(gpu_error)?;
            if self.catalog.is_some() {
                self.target
                    .prepare_construction(&scene)
                    .map_err(gpu_error)?;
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
    fn render(
        &mut self,
        d: &wgpu::Device,
        q: &wgpu::Queue,
        view: &wgpu::TextureView,
    ) -> GameResult<wgpu::SubmissionIndex> {
        bootstarp_render::profile_zone!("Workshop.Render");
        self.prepare(d, q)?;
        self.refresh_replica();
        let weld = (self.captured && self.brush.tool == Tool::Weld).then(|| self.weld_aim());
        let scene = self.renderer.as_ref().unwrap();
        bootstarp_render::profile_plot!(
            "Workshop authority revision",
            self.deck().voxels.version()
        );
        bootstarp_render::profile_plot!(
            "Workshop published revision",
            scene.published_revision(self.deck_id).unwrap_or(0)
        );
        bootstarp_render::profile_plot!("Scene geometry bytes", scene.stats().geometry_bytes);
        let (previews, grid, part, state) = {
            bootstarp_render::profile_zone!("Workshop.SelectionHUD");
            let (index, hit) = self.selection_target();
            let preview = self.preview_at(index);
            let target = &self.states[index];
            let hit = hit.filter(|_| self.captured);
            let aiming_part = self.part_target(hit.map(|hit| hit.target));
            let sample = hit
                .filter(|_| self.brush.tool == Tool::Hand || self.brush.editing_voxels())
                .filter(|h| rotor::aimed(target, h.target).is_none())
                .and_then(|hit| brush::Sample::from_hit(target, hit.target));
            use overlay::Focus;
            let focus = match (preview.area, hit.map(|h| h.target)) {
                (_, Some(hit)) if aiming_part => {
                    Some(Focus::Part(self.parts, hit, self.brush.removing))
                }
                (Some(area), _) if self.brush.removing && area.volume() <= brush::MAX_CELLS => {
                    Some(Focus::Dismantle(area))
                }
                (Some(area), _)
                    if self.brush.placing_voxels() && area.volume() <= brush::MAX_CELLS =>
                {
                    Some(Focus::Brush(area, preview.symbol))
                }
                (None, Some(HitTarget::Part(key))) if self.brush.placing_voxels() => {
                    Some(Focus::Inspect(key))
                }
                _ => None,
            };
            overlay::Cache::update(&mut self.guides, target, focus, self.catalog.as_ref());
            let guidance = self.guides.as_ref().map(|c| &c.guidance);
            let mut grid = preview.grid.or_else(|| guidance?.grid(target.pose));
            let (mut selected, editable) =
                overlay::preview(target, self.tick, &self.brush, preview, guidance);
            let part = if let Some(aim) = &weld {
                aim.present(self.weld.as_ref(), target, &mut selected, &mut grid)
            } else {
                guidance.and_then(|g| g.preview(target))
            };
            let mut previews = vec![selected];
            let hovered = hit
                .filter(|_| self.brush.tool == Tool::Gravity && !self.debug_camera)
                .map(|_| target);
            let part = self
                .framing
                .present(
                    self.replica.as_ref(),
                    self.held.as_ref(),
                    &self.states,
                    hovered,
                    &mut previews,
                )
                .or(part);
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
            let hint = match (aiming_part, hit, label) {
                (true, Some(hit), Some(label)) => Some(format!("{label}    {:.2} m", hit.distance)),
                (true, None, _) if self.captured => Some("超出操作范围".into()),
                _ => label.map(str::to_owned),
            };
            let hint = weld.map(|aim| aim.message().into()).or(hint);
            let mut state = panel::State::new(self, preview, editable, hint, sample, aiming_part);
            if self.rotor_enabled() {
                state.rotor_target = hit.and_then(|h| rotor::aimed(target, h.target));
            }
            (previews, grid, part, state)
        };
        let reading = self.meter.as_ref().map(|m| m.reading);
        let mut inspection = self.inspection(scene);
        if let (Some(nav), Some(display)) = (&self.voyage, state.navigation) {
            nav.illuminate(display, &mut inspection.draw, &self.camera, self.tick);
        }
        if let Some(ship) = self.piloting() {
            self.helm_camera
                .draw_motion(&mut inspection.draw, &self.camera, ship);
        }
        let overlays = OverlayFrame {
            grid,
            previews: &previews,
            part,
            hud: None,
        };
        let scene_submission = self.target.submit_debug(
            scene,
            &self.camera,
            view,
            ViewTiming::default(),
            overlays,
            &inspection.draw,
        )?;
        let size =
            bootstarp_render::winit::dpi::PhysicalSize::new(self.camera.width, self.camera.height);
        let ui = self.panel.get_or_insert_with(|| {
            bootstarp_ui::Ui::from_device(
                d,
                q,
                capture::FORMAT,
                size,
                1.,
                panel::Panel::default(),
                panel::settings(size, 1.),
            )
        });
        ui.set_mode(if self.captured {
            InputMode::Game
        } else {
            InputMode::Overlay
        });
        ui.program.size = ui.viewport().map(|v| v.logical_size()).unwrap_or_default();
        ui.program.publish(
            scene,
            state,
            self.catalog.as_ref(),
            self.parts,
            reading,
            inspection.display,
        )?;
        Ok(ui.draw_to(view).unwrap_or(scene_submission))
    }

    fn present(&mut self, ctx: &Context) -> GameResult<bool> {
        if self.camera.view_projection().is_none() {
            return Ok(false);
        }
        let g = &ctx.gfx;
        let frame = match g.acquire_frame() {
            Ok(f) => f,
            Err(BootError::Wgpu(WgpuError::SurfaceTimeout)) => return Ok(false),
            Err(BootError::Wgpu(WgpuError::SurfaceOccluded)) => {
                self.reset_meter();
                return Ok(false);
            }
            Err(BootError::Wgpu(WgpuError::SurfaceOutdated | WgpuError::SurfaceLost)) => {
                self.reset_meter();
                g.surface.configure(&g.device, &g.config);
                return Ok(false);
            }
            Err(e) => return Err(e),
        };
        let start = self.meter.as_ref().map(|_| Instant::now());
        self.render(&g.device, &g.queue, frame.view())?;
        let render = start.map(|t| t.elapsed());
        frame.present();
        if let (Some(meter), Some(render)) = (&mut self.meter, render) {
            meter.presented(Instant::now(), self.states[0].tick, render, || {
                self.renderer.as_ref().unwrap().stats()
            });
        }
        Ok(true)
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
        WorkshopControl::FAST_FLY_SPEED
    } else {
        WorkshopControl::FLY_SPEED
    };
    direction.normalize_or_zero() * speed
}

impl Workshop {
    fn poll_live(&mut self) -> GameResult {
        let publication = match &mut self.driver {
            Driver::Live(live) => match live.poll() {
                Ok(publication) => publication,
                Err(error) => return self.stop_live(error),
            },
            Driver::Replay(_) => None,
        };
        if let Some(publication) = publication {
            self.install(publication.snapshot)?;
            for receipt in publication.receipts {
                let feedback = self.weld_feedback.receive(receipt.transaction);
                let feedback = match feedback {
                    weld::Submitted::Travel => {
                        self.travel_result(receipt.accepted);
                        continue;
                    }
                    weld::Submitted::Helm => {
                        if let Err(reason) = receipt.accepted {
                            self.notice =
                                Some((self.tick + 120, "驾驶操作未生效，请检查驾驶台和着陆状态"));
                            eprintln!("驾驶操作未生效 {reason}");
                        }
                        continue;
                    }
                    weld::Submitted::Edit(message) => message,
                };
                match (receipt.accepted, feedback) {
                    (Ok(_), Some(message)) => {
                        self.notice = Some((receipt.tick + Action::Place.duration(), message))
                    }
                    (Ok(n), None) => self.accepted(n),
                    (Err(reason), _) => {
                        self.pending_rotor = None;
                        eprintln!("workshop edit rejected: {reason}");
                        self.notice = Some((self.tick + 90, "操作冲突，请检查选区"));
                    }
                }
            }
            if let Some(text) = self.weld_feedback.settle(&publication.outcomes) {
                self.notice = Some((self.tick + 80, text));
            }
        }
        Ok(())
    }
}

impl EventHandler for Workshop {
    fn input_layer(&mut self) -> Option<&mut dyn InputLayer> {
        Some(self)
    }
    fn quit_event(&mut self, ctx: &mut Context) -> GameResult<bool> {
        self.finish_profile(&ctx.gfx.device, &ctx.gfx.queue);
        Ok(false)
    }
    fn update(&mut self, ctx: &mut Context) -> GameResult {
        self.apply_ui()?;
        if !self.stopped() {
            self.poll_live()?;
        }
        if self.stopped() {
            return Ok(());
        }
        if self.traveling() {
            self.advance_travel(ctx.time.delta.as_secs_f64().min(0.1));
            return Ok(());
        }
        if let Some((ship, powered)) = self.piloting().map(|s| (s.id, s.pilot.unwrap().powered)) {
            let mut input = helm::controls(|key| self.captured && ctx.keyboard.is_key_down(key));
            input.brake |= !self.captured;
            let look = self.captured && ctx.mouse.is_button_down(MouseButton::Right);
            let input = self
                .helm_camera
                .sample(input, powered, look, ctx.time.delta.as_secs_f64());
            self.steer(ship, input)?;
            self.follow_player();
            return Ok(());
        }
        let control = self.player_control(ctx);
        if let Driver::Live(live) = &self.driver {
            live.workshop_control(control).map_err(BootError::Generic)?;
        }
        self.jump_pending = false;
        self.follow_player();
        if self.debug_camera && self.captured {
            let velocity = flight_velocity(self.camera.yaw, |key| ctx.keyboard.is_key_down(key));
            self.camera.position += velocity * ctx.time.delta.as_secs_f64().min(0.1);
        }
        self.validate_part_press();
        self.update_drag();
        self.update_gravity(ctx)?;
        Ok(())
    }
    fn draw(&mut self, ctx: &mut Context) -> GameResult {
        self.present(ctx).map(drop)
    }
    fn resize_event(&mut self, ctx: &mut Context, w: f32, h: f32) -> GameResult {
        self.reset_meter();
        self.camera.resize(w as u32, h as u32);
        if w > 0. && h > 0. {
            self.target.view.resize(&ctx.gfx.device, w as u32, h as u32);
            if let Some(ui) = &mut self.panel {
                panel::resize(ui, &self.camera, ctx.gfx.window.scale_factor());
            }
        }
        Ok(())
    }
    fn focus_event(&mut self, ctx: &mut Context, gained: bool) -> GameResult {
        self.reset_meter();
        if !gained {
            ctx.keyboard = Default::default();
            ctx.mouse = Default::default();
            self.jump_pending = false;
            self.library = None;
            self.inspector.settings = false;
            self.rotor_menu = None;
            self.grab(false)?;
        }
        Ok(())
    }
    fn key_down_event(&mut self, ctx: &mut Context, input: KeyEvent, repeat: bool) -> GameResult {
        self.apply_ui()?;
        if !self.stopped()
            && let PhysicalKey::Code(key) = input.physical_key
        {
            self.press_key(ctx, key, repeat)?;
        }
        Ok(())
    }
    fn key_up_event(&mut self, _: &mut Context, input: KeyEvent) -> GameResult {
        self.apply_ui()?;
        if input.physical_key == PhysicalKey::Code(KeyCode::KeyX) {
            self.cancel_delete();
        }
        if matches!(self.library, Some(panel::Library::Quick(_)))
            && input.physical_key == PhysicalKey::Code(KeyCode::Tab)
        {
            self.library = None;
            self.grab(true)?;
        }
        Ok(())
    }
    fn mouse_button_down_event(
        &mut self,
        ctx: &mut Context,
        button: MouseButton,
        _: f32,
        _: f32,
    ) -> GameResult {
        if self.piloting().is_some() {
            if button == MouseButton::Left && !self.captured {
                self.grab(true)?;
            }
            return Ok(());
        }
        if self.inspector.settings
            || self.library.is_some()
            || self.rotor_menu.is_some()
            || self.traveling()
        {
            return Ok(());
        }
        if self.captured && button == MouseButton::Middle {
            self.pin_target(ctx);
        } else if button == MouseButton::Left && (self.brush.dragging() || self.part_pressed()) {
            self.cancel_build();
            self.notice = Some((self.tick + 45, "已取消选区"));
        } else if button == MouseButton::Left && !self.captured {
            self.grab(true)?;
        } else if self.captured && button == MouseButton::Right && self.brush.tool == Tool::Hand {
            self.launch_travel()?;
        } else if self.captured && self.brush.tool == Tool::Weld {
            match button {
                MouseButton::Right => self.select_weld()?,
                MouseButton::Left => self.cancel_weld(),
                _ => (),
            }
        } else if self.captured && self.brush.tool == Tool::Gravity {
            match button {
                MouseButton::Right => self.start_grab()?,
                MouseButton::Left => self.launch_held()?,
                _ => (),
            }
        } else if self.captured && self.brush.tool == Tool::Build {
            match button {
                MouseButton::Left => self.sample_build(),
                MouseButton::Right => self.begin_build(),
                _ => (),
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
        if self.captured && !self.traveling() && button == MouseButton::Right {
            if self.brush.tool == Tool::Gravity {
                self.drop_held()?;
            } else if self.part_pressed() {
                self.finish_part()?;
            } else if self.brush.dragging() {
                self.release()?;
            }
        }
        Ok(())
    }
    fn raw_mouse_motion_event(&mut self, ctx: &mut Context, dx: f64, dy: f64) -> GameResult {
        if self.captured && !self.traveling() && dx.is_finite() && dy.is_finite() {
            if let Some(ship) = self.piloting() {
                let look =
                    !ship.pilot.unwrap().powered || ctx.mouse.is_button_down(MouseButton::Right);
                self.helm_camera.motion(dx, dy, look);
                self.follow_player();
                return Ok(());
            }
            if (self.held.is_some() || self.replica.is_some())
                && ctx.keyboard.is_key_down(KeyCode::KeyR)
            {
                return self.rotate_held(dx, dy);
            }
            self.camera.yaw -= dx * 0.002;
            self.camera.pitch = (self.camera.pitch - dy * 0.002).clamp(-1.56, 1.56);
            self.validate_part_press();
            self.aim_held()?;
        }
        Ok(())
    }
    fn mouse_wheel_event(&mut self, ctx: &mut Context, _: f32, y: f32) -> GameResult {
        if !self.captured
            || self.traveling()
            || self.piloting().is_some()
            || self.part_pressed()
            || !y.is_finite()
            || y == 0.
        {
            return Ok(());
        }
        let manipulating = self.held.is_some() || self.replica.is_some();
        let editing = self.brush.dragging() || manipulating;
        let pressed = ctx.mouse.is_button_down(MouseButton::Right);
        let steps = match ctx.mouse.last_wheel_delta {
            Some(MouseScrollDelta::PixelDelta(p)) => {
                let dy = p.y / ctx.gfx.window.scale_factor();
                self.scroll.steps(Instant::now(), dy, editing || pressed)
            }
            _ => (y.signum() * y.abs().round().max(1.)) as i32,
        };
        if steps != 0 && manipulating {
            return self.reel_held(steps);
        }
        if steps != 0 && (editing || !pressed) {
            self.update_drag();
            self.notice = None;
            self.weld = None;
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
        let (mode, aa) = parse(&["--capture-physics", "physics", "--aa", "fxaa"]).unwrap();
        assert_eq!(aa, AntiAliasing::Fxaa);
        assert!(matches!(mode, Some(Mode::Physics(dir)) if dir == Path::new("physics")));
        let (mode, _) = parse(&["--mechanisms"]).unwrap();
        assert!(matches!(mode, Some(Mode::Mechanisms(None))));
        let (mode, _) = parse(&["--capture-mechanisms", "rig"]).unwrap();
        assert!(matches!(mode, Some(Mode::Mechanisms(Some(dir))) if dir == Path::new("rig")));

        for flag in [
            "--capture-dir",
            "--capture-platforms",
            "--capture-travel",
            "--capture-rotor",
            "--capture-gravity",
            "--capture-weld",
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
                    | ("--capture-platforms", audit::Capture::Platforms)
                    | ("--capture-travel", audit::Capture::Travel)
                    | ("--capture-rotor", audit::Capture::Rotor)
                    | ("--capture-gravity", audit::Capture::Gravity)
                    | ("--capture-weld", audit::Capture::Weld)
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
            &["--tree", "--mechanisms"],
            &["--capture-mechanisms", "--mechanisms"],
            &["--mechanisms", "--capture-mechanisms", "rig"],
            &["--aa"],
            &["--aa", "bad"],
            &["--aa", "smaa", "--aa", "fxaa"],
        ] {
            assert!(parse(args).is_err(), "{args:?}");
        }
    }

    #[test]
    fn live_physics_initialization_keeps_eight_islands_and_player_support() {
        let mut planted = tree::Planted::load(tree::Planting::Islands).unwrap();
        initialize_live_physics(&mut planted.world).unwrap();
        let spawn = DVec3::new(0.3, -3.75, 0.);
        assert_eq!(planted.world.player().unwrap().feet, spawn);
        planted.world.step_commands([]).unwrap();

        let before = planted.world.snapshots();
        assert_eq!(before.len(), 8);
        assert!(before.iter().all(|state| {
            state.family == state.id && state.linear == DVec3::ZERO && state.angular == DVec3::ZERO
        }));
        let player = planted.world.player().expect("default player");
        assert!(player.feet.abs_diff_eq(spawn, 1.1e-6), "{player:?}");
        assert_eq!(player.support.unwrap().body, planted.id.get());

        planted.world.control(Control {
            direction: DVec3::Y,
            run: false,
            jump: false,
        });
        planted.world.step_commands([]).unwrap();
        assert!(planted.world.player().unwrap().velocity.y > 0.);

        let command = EditCommand {
            target: planted.id,
            action: Action::Place,
            material: Symbol::cube(21),
            cells: vec![IVec3::new(0, 0, 0)],
        };
        planted.world.control(Control::default());
        let report = planted.world.step_commands([command.into()]).unwrap();
        assert_eq!(report.accepted[0].as_ref().unwrap().count, 1);
        planted
            .world
            .advance_before(report.tick + Action::Place.duration())
            .unwrap();
        assert_eq!(planted.world.step([]).unwrap().committed, 1);
        let after = planted.world.snapshots();
        assert_eq!(after.len(), before.len());
        assert_eq!(
            after
                .iter()
                .map(|state| state.id)
                .collect::<std::collections::BTreeSet<_>>(),
            before.iter().map(|state| state.id).collect()
        );
        assert!(after.iter().all(|state| state.family == state.id));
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

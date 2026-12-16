//! Deterministic GS0.1/2 replay of the authoritative voxel worlds through GPU compilation.

mod evidence;
mod hologram;
mod loading;
mod orders;
mod roam;
mod tour;

pub(super) const TOUR_END: u64 = tour::END;
pub(super) const ROAM_END: u64 = roam::END;

use placement::Action;
use std::{path::PathBuf, sync::Arc, time::Instant};

use super::options::{IslandMode, OrderMode};
use bootstarp_render::{
    GameResult,
    scene::{LogicalEntityId, RigidPose},
};
use glam::DVec3;
use loading::Loader;
use voxel_render::gpu::compiled::{GpuScene, SceneEntity, SceneStats, StreamPlan};

use crate::demo::{
    Camera, DEFAULT_SEED, DemoWorld,
    gs0::{EDIT_TICKS, KEYFRAMES, LAST_TICK, Replay, SHIP_INDEX, placement, pressure},
    island,
};

use super::{
    RunOptions,
    capture::{CaptureTarget, EXTENSION, FrameReadbacks, HEIGHT, WIDTH},
    gs0::{
        FINAL_GPU_WAIT, FixedOutput, FixedReplay, ReplayEnd, SurfaceFrame, WARMUP_LIMIT,
        capture_name, fail, ns, run_fixed, wait_for,
    },
    gs0_evidence::{JsonLines, SurfaceSample},
    gs0_timing::GpuTiming,
};
pub(super) use evidence::CompilePrepareSample;
use evidence::{AppliedEdit, End, FrameSample, ResourcePeaks, Start, Warmup};

pub(super) fn run(options: RunOptions, origin: DVec3) -> GameResult {
    let (replay, world, mut camera) = match options.fleet {
        Some(fleet) => Replay::new_harbor_world(origin, fleet),
        None => Replay::new_world(origin),
    }
    .map_err(fail)?;
    camera.resize(WIDTH, HEIGHT);
    let title = if options.fleet.is_some() {
        "Isleward | GS0.2 GPU industrial harbor"
    } else {
        "Isleward | GS0.1 GPU ship replay"
    };
    let scenario = Scenario {
        replay,
        world,
        camera,
    };
    run_fixed(
        options,
        title,
        move |device, adapter, options, target, window| {
            GpuReplay::new(device, adapter, options, target, window, scenario)
        },
    )
}

const EDIT_CAPTURE_TICKS: &[u64] = &[119, 120, 149, 150, 157, 165, 209, 210];
const ISLAND_ID: LogicalEntityId = LogicalEntityId(10_000);
const ISLAND_OFFSET: DVec3 = DVec3::new(138.0, 546.0, -32.0);

struct Island {
    id: LogicalEntityId,
    model: voxel::VoxelModel,
    plan: StreamPlan,
    pose: RigidPose,
    source_bytes: u64,
    voxels: u64,
    generation_ns: u128,
    plan_ns: u128,
}

#[derive(Clone, Copy)]
enum CapturePlan {
    Disabled,
    Staged(Action),
    FleetOrders,
    Pressure,
    PressureReverse,
    Loading { stress: bool },
    Tour,
    Roam,
    RoamEdits,
    Keyframes { harbor: bool },
    Edits,
}

impl CapturePlan {
    fn ticks(self) -> &'static [u64] {
        match self {
            Self::Disabled => &[],
            Self::FleetOrders => &[59, 75, 90, 135, 150, 270, 325, 330],
            Self::Staged(Action::Place) => &[89, 90, 96, 105, 119, 120, 121, 150],
            Self::Staged(Action::Dismantle) => &[120, 149, 150, 158, 165, 179, 180, 181],
            Self::Staged(Action::Destroy) => &[149, 150, 165, 170, 185, 190, 209, 210],
            Self::Pressure | Self::PressureReverse => {
                &[0, 119, 120, 121, 360, 599, 600, pressure::END]
            }
            Self::Tour => tour::CAPTURES,
            Self::Roam => roam::CAPTURES,
            Self::RoamEdits => roam::EDIT_CAPTURES,
            Self::Loading { stress: false } => &[0, 90, 144, 185, 240, 360, 480, 540],
            Self::Loading { stress: true } => &[0, 90, 144, 185, 240, 360, 720, 1200],
            Self::Keyframes { .. } => KEYFRAMES,
            Self::Edits => EDIT_CAPTURE_TICKS,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Disabled => "disabled",
            Self::FleetOrders => "fleet_orders",
            Self::Staged(Action::Place) => "placement",
            Self::Staged(Action::Dismantle) => "dismantle",
            Self::Staged(Action::Destroy) => "damage",
            Self::Pressure => "edit_pressure",
            Self::PressureReverse => "edit_pressure_reverse",
            Self::Tour => "island_tour",
            Self::Roam => "island_roam",
            Self::RoamEdits => "island_roam_edits",
            Self::Loading { .. } => "island_flight",
            Self::Keyframes { .. } => "scene_keyframes",
            Self::Edits => "edit_boundaries",
        }
    }

    fn filename(self, tick: u64) -> Option<String> {
        match self {
            Self::Disabled => None,
            Self::Roam | Self::Tour | Self::Loading { .. } => {
                self.ticks().contains(&tick).then(|| {
                    capture_name(tick, true)
                        .unwrap_or_else(|| format!("tick_{tick:03}_island.{EXTENSION}"))
                })
            }
            Self::Keyframes { harbor } => capture_name(tick, harbor),
            Self::Staged(_)
            | Self::FleetOrders
            | Self::Edits
            | Self::RoamEdits
            | Self::Pressure
            | Self::PressureReverse => self
                .ticks()
                .contains(&tick)
                .then(|| format!("tick_{tick:03}_edit.{EXTENSION}")),
        }
    }
}

struct Scenario {
    replay: Replay,
    world: DemoWorld,
    camera: Camera,
}

impl Scenario {
    fn ship(&self) -> &crate::demo::LogicEntity {
        &self.world.entities[SHIP_INDEX]
    }

    fn verify_publication(&self, scene: &GpuScene, tick: u64, late_placement: bool) -> GameResult {
        for entity in &self.world.entities {
            let expected = if late_placement && entity.identity == self.ship().identity {
                entity.model.version() - 1
            } else {
                entity.model.version()
            };
            let actual = scene.draw_revision(entity.identity);
            if actual != Some(expected) {
                return Err(fail(format_args!(
                    "GPU snapshot at tick {tick}, entity {}: expected source revision {expected}, published {actual:?}",
                    entity.identity.0,
                )));
            }
        }
        Ok(())
    }
}

struct GpuReplay {
    scenario: Scenario,
    staged: Option<Action>,
    fleet_orders: Option<Box<orders::ReplayOrders>>,
    preview: Option<hologram::Hologram>,
    order: Option<placement::Order>,
    placement_plan: Option<(Arc<voxel::ModelVersion>, StreamPlan)>,
    pressure: Option<pressure::Workload>,
    last_tick: u64,
    loader: Option<Loader>,
    mode: IslandMode,
    renderer: GpuScene,
    gpu_gate: bool,
    fixed_output: FixedOutput,
    timing: Option<GpuTiming>,
    output: Option<(JsonLines, Start)>,
    requested_frames: u64,
    capture_dir: Option<PathBuf>,
    capture_plan: CapturePlan,
    readbacks: FrameReadbacks,
    frames: Vec<FrameSample>,
    edits: Vec<AppliedEdit>,
    peaks: ResourcePeaks,
    warmup_start: Instant,
    warmup_pumps: u64,
    warmup_gpu_scene: Option<SceneStats>,
    warmup_ready_at: Option<Instant>,
    replay_start: Option<Instant>,
    previous_frame_start: Option<Instant>,
    previous_endpoint: Option<Instant>,
    last_submission: Option<wgpu::SubmissionIndex>,
    incomplete_tick: Option<(u64, &'static str)>,
}

impl GpuReplay {
    fn new(
        device: &wgpu::Device,
        adapter: &wgpu::AdapterInfo,
        options: RunOptions,
        target: CaptureTarget,
        window: Option<&wgpu::SurfaceConfiguration>,
        scenario: Scenario,
    ) -> GameResult<Self> {
        let mode = options.island;
        let last_tick = options.last_tick();
        let requested_frames = options.frames.unwrap_or(last_tick + 1);
        let loader = (mode != IslandMode::Off)
            .then(|| Loader::new(scenario.world.origin, mode))
            .transpose()?;
        let capture_plan = if options.capture_dir.is_none() {
            CapturePlan::Disabled
        } else if options.fleet_orders.is_some() {
            CapturePlan::FleetOrders
        } else if let Some(route) = options.staged {
            CapturePlan::Staged(route)
        } else if options.pressure.is_some() && options.capture_edits {
            CapturePlan::PressureReverse
        } else if options.pressure.is_some() {
            CapturePlan::Pressure
        } else if options.capture_edits && mode == IslandMode::Roam {
            CapturePlan::RoamEdits
        } else if options.capture_edits {
            CapturePlan::Edits
        } else if mode == IslandMode::Roam {
            CapturePlan::Roam
        } else if mode == IslandMode::Tour {
            CapturePlan::Tour
        } else if matches!(mode, IslandMode::Live | IslandMode::Stress) {
            CapturePlan::Loading {
                stress: mode == IslandMode::Stress,
            }
        } else {
            CapturePlan::Keyframes {
                harbor: options.fleet.is_some(),
            }
        };
        let output = JsonLines::reserve(options.capture_dir.as_deref(), "GS0 GPU")?;
        let fixed_output = FixedOutput::new(device, target, options.aa);
        let start = Start::new(
            &scenario,
            &options,
            requested_frames,
            capture_plan,
            (adapter, device.features()),
            window,
            fixed_output.anti_aliasing(),
        );
        let mut renderer = match GpuScene::with_workspace(
            device,
            options.gpu_input,
            options.gpu_wave_depth,
            options.gpu_workspace,
        ) {
            Ok(renderer) => renderer,
            Err(error) => {
                let error = fail(format_args!("GPU Scene initialization: {error}"));
                if let Err(output_error) = start.dump(
                    output,
                    &[],
                    End::setup_failure(&error.to_string(), options.capture_dir.is_some()),
                ) {
                    eprintln!("{output_error}");
                }
                return Err(error);
            }
        };
        renderer.set_draw_mode(options.draw_mode.unwrap_or_default());
        if options.precise {
            renderer.enable_precise_edits().map_err(fail)?;
        }
        let timing = options
            .gpu_timing
            .then(|| GpuTiming::new(device, adapter, requested_frames));
        Ok(Self {
            scenario,
            staged: options.staged,
            fleet_orders: options.fleet_orders.map(orders::ReplayOrders::new),
            preview: (options.staged.is_some() || options.fleet_orders.is_some())
                .then(|| hologram::Hologram::new(device)),
            order: None,
            placement_plan: None,
            pressure: options.pressure.map(pressure::Pressure::workload),
            last_tick,
            loader,
            mode,
            renderer,
            gpu_gate: options.gpu_gate,
            fixed_output,
            timing,
            output: Some((output, start)),
            requested_frames,
            capture_dir: options.capture_dir,
            capture_plan,
            readbacks: FrameReadbacks::new(),
            frames: Vec::with_capacity(requested_frames as usize),
            edits: Vec::with_capacity(EDIT_TICKS.len()),
            peaks: ResourcePeaks::default(),
            warmup_start: Instant::now(),
            warmup_pumps: 0,
            warmup_gpu_scene: None,
            warmup_ready_at: None,
            replay_start: None,
            previous_frame_start: None,
            previous_endpoint: None,
            last_submission: None,
            incomplete_tick: None,
        })
    }

    fn finish_warmup(&mut self) -> GameResult<bool> {
        if self.mode == IslandMode::Preload && !self.loader.as_mut().unwrap().preload_ready()? {
            return Ok(false);
        }
        self.warmup_ready_at = Some(Instant::now());
        Ok(true)
    }

    fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> GameResult {
        bootstarp_render::profile_zone!("GS0.Prepare");
        // The authoritative model and rigid pose are the only per-entity input.
        let mut entities: Vec<_> = self
            .scenario
            .world
            .entities
            .iter()
            .map(|entity| SceneEntity {
                id: entity.identity,
                model: &entity.model,
                pose: entity.pose,
            })
            .collect();
        let camera = &self.scenario.camera;
        let view_projection = camera
            .view_projection()
            .ok_or_else(|| fail("missing fixed camera projection"))?;
        if let Some(loader) = &self.loader {
            loader.append(&mut entities);
        }
        let island = self.loader.as_ref().and_then(Loader::candidate);
        let result = if let Some(orders) = &self.fleet_orders
            && orders.mode != OrderMode::Sync
        {
            self.renderer.prepare_scheduled(
                device,
                queue,
                &entities,
                (camera.position, view_projection),
                (orders.mode == OrderMode::Paced).then_some(self.frames.len() as u64),
                orders.targets(),
            )
        } else if let Some((_, plan)) = &self.placement_plan {
            self.renderer.prepare_streaming(
                device,
                queue,
                &entities,
                camera.position,
                view_projection,
                (self.scenario.ship().identity, plan),
            )
        } else if self.gpu_gate {
            self.renderer
                .prepare_gated(
                    device,
                    queue,
                    &entities,
                    camera.position,
                    view_projection,
                    island.map(|i| (i.id, &i.plan)),
                )
                .map(|ready| ready && island.is_some())
        } else if let Some(island) = island {
            self.renderer.prepare_streaming(
                device,
                queue,
                &entities,
                camera.position,
                view_projection,
                (island.id, &island.plan),
            )
        } else {
            self.renderer
                .prepare(device, queue, &entities, camera.position, view_projection)
                .map(|_| false)
        };
        self.peaks.observe(&self.renderer.stats());
        let published = result.map_err(|error| fail(format_args!("GPU Scene prepare: {error}")))?;
        if published && let Some((source, _)) = &self.placement_plan {
            if !Arc::ptr_eq(source, &self.scenario.ship().model.snapshot()) {
                return Err(fail("staged edit published before CPU authority"));
            }
            self.placement_plan = None;
        }
        if let Some(loader) = &mut self.loader {
            loader.prepared(&self.renderer, published)?;
        }
        Ok(())
    }

    fn encode(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        surface: Option<&SurfaceFrame<'_>>,
        slot: Option<usize>,
    ) -> wgpu::CommandBuffer {
        bootstarp_render::profile_zone!("GS0.Encode");
        self.fixed_output.encode(
            (device, queue),
            surface,
            self.timing.as_ref(),
            slot,
            (
                &self.renderer,
                self.scenario
                    .camera
                    .view_projection()
                    .expect("fixed projection"),
            ),
            self.preview.as_ref().map(|p| &p.overlay),
        )
    }
}

impl FixedReplay for GpuReplay {
    fn warmup_ready_at(&self) -> Option<Instant> {
        self.warmup_ready_at
    }

    fn previous_frame_start(&self) -> Option<Instant> {
        self.previous_frame_start
    }

    fn previous_endpoint(&self) -> Option<Instant> {
        self.previous_endpoint
    }

    fn more_frames(&self) -> bool {
        (self.frames.len() as u64) < self.requested_frames
    }

    fn warmup_step(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> GameResult<bool> {
        if self.warmup_start.elapsed() >= WARMUP_LIMIT {
            return Err(fail("initial GPU snapshot timed out"));
        }
        self.warmup_pumps += 1;
        if self.warmup_gpu_scene.is_some() {
            return self.finish_warmup();
        }
        // Tick 0 is already installed. Warmup never advances the script.
        let prepared = self.prepare(device, queue);
        let stats = self.renderer.stats();
        self.warmup_gpu_scene = Some(stats);
        prepared?;
        self.scenario.verify_publication(&self.renderer, 0, false)?;
        if stats.chunks == 0 || (stats.quads == 0 && stats.slopes == 0) {
            return Err(fail("initial GPU snapshot has no geometry"));
        }
        let submission = queue
            .submit([self.encode(device, queue, None, None)])
            .ok_or_else(|| fail("GPU warm-up submission was rejected"))?;
        self.last_submission = Some(submission.clone());
        let remaining = WARMUP_LIMIT.saturating_sub(self.warmup_start.elapsed());
        if remaining.is_zero() {
            return Err(fail("initial GPU snapshot exceeded the warm-up deadline"));
        }
        wait_for(device, submission, remaining)?;
        self.last_submission = None;
        self.finish_warmup()
    }

    fn frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        surface: Option<SurfaceFrame<'_>>,
    ) -> GameResult {
        bootstarp_render::profile_zone!("GS0.Frame");
        let tick = self.frames.len() as u64;
        debug_assert!(self.more_frames() && self.warmup_ready_at.is_some());
        let start = Instant::now();
        let base = *self.replay_start.get_or_insert(start);
        self.incomplete_tick = Some((tick, "logic"));
        let previous_revision = self.scenario.ship().model.version();
        let Scenario {
            replay,
            world,
            camera,
        } = &mut self.scenario;
        let (pressure, island_edit) = {
            bootstarp_render::profile_zone!("GS0.Simulation");
            let pressure = if let Some(orders) = &mut self.fleet_orders {
                orders
                    .logic
                    .step(replay, world, camera, tick)
                    .map_err(fail)?;
                None
            } else if let Some(route) = self.staged {
                placement::step(route, &mut self.order, replay, world, camera, tick)
                    .map_err(fail)?;
                None
            } else if let Some(work) = &self.pressure {
                let sample = work.step(replay, world, camera, tick).map_err(fail)?;
                if matches!(self.capture_plan, CapturePlan::PressureReverse) {
                    pressure::reverse_view(world, camera, tick);
                }
                Some(sample)
            } else {
                if tick <= LAST_TICK {
                    replay.step_world(world, camera, tick)
                } else {
                    replay.extend_harbor(world, camera, tick, self.last_tick)
                }
                .map_err(fail)?;
                None
            };
            let island_edit = if self.mode.has_catalogue() {
                if tick > LAST_TICK {
                    if self.mode == IslandMode::Roam {
                        roam::fly(world, camera, tick)?;
                    } else {
                        tour::fly(world, camera, tick)?;
                    }
                }
                self.loader.as_mut().unwrap().tour_logic(tick)?
            } else {
                None
            };
            (pressure, island_edit)
        };
        let logic_done = Instant::now();
        let ship = self.scenario.ship();
        let logical_revision = ship.model.version();
        let ship_id = ship.identity;
        let logical_done_offset_ns = ns(base, logic_done);
        let mut edit_event = None;
        if previous_revision != logical_revision {
            edit_event = if let Some(orders) = &self.fleet_orders {
                orders.logic.committed[0].map(Action::event)
            } else if let Some(route) = self.staged {
                Some(
                    if tick == placement::DUE {
                        Action::Place
                    } else {
                        route
                    }
                    .event(),
                )
            } else if pressure.is_some() {
                Some(if tick % 2 == 1 {
                    "roof_cut"
                } else {
                    "roof_repair"
                })
            } else {
                EDIT_TICKS
                    .iter()
                    .find_map(|&(at, event)| (at == tick).then_some(event))
            };
            self.edits.push(AppliedEdit {
                tick,
                event: edit_event,
                previous_revision,
                logical_revision,
                logical_done_offset_ns,
            });
        }

        self.incomplete_tick = Some((tick, "gpu_prepare"));
        let gpu_before_prepare = self.renderer.stats();
        let prepare_start = Instant::now();
        if let Some(orders) = &mut self.fleet_orders {
            orders.reconcile(&self.scenario.world)?;
        }
        if self.staged.is_some() {
            let current = ship.model.snapshot();
            // Keep a late committed plan until drawn. Retract a cancelled or
            // superseded speculative plan even if both targets have the same revision.
            if let Some((target, _)) = &self.placement_plan
                && !Arc::ptr_eq(target, &current)
                && !self
                    .order
                    .as_ref()
                    .is_some_and(|o| Arc::ptr_eq(target, o.prepared().candidate()))
            {
                self.placement_plan = None;
            }
            if self.placement_plan.is_none() {
                if self.renderer.draw_revision(ship_id) != Some(logical_revision) {
                    self.placement_plan = Some((current, StreamPlan::new(&ship.model)));
                } else if let Some(order) = &self.order {
                    let edit = order.prepared();
                    self.placement_plan = Some((
                        edit.candidate().clone(),
                        StreamPlan::for_edit(ship_id, edit),
                    ));
                }
            }
        }
        let mut load = match &mut self.loader {
            Some(loader) if self.mode == IslandMode::Roam => loader.roam_step(
                device,
                queue,
                ship.pose.translation(),
                &self.scenario.camera,
            )?,
            Some(loader) => loader.step(self.mode, tick, gpu_before_prepare.stream_waves)?,
            None => loading::Sample::default(),
        };
        if self.mode.has_catalogue() {
            load.tour.edit = island_edit;
            self.loader.as_mut().unwrap().tour_step(
                device,
                queue,
                &self.scenario.camera,
                &mut load,
            )?;
        }
        let load_host_ns = prepare_start.elapsed().as_nanos();
        self.prepare(device, queue)?;
        if let Some(preview) = &mut self.preview {
            if let Some(orders) = &mut self.fleet_orders {
                orders.acknowledge(&self.scenario.world, &self.renderer)?;
                preview.update(
                    queue,
                    &self.scenario.camera,
                    tick,
                    orders.previews(&self.scenario.world),
                );
            } else {
                let patch = (self.placement_plan.is_some() || self.order.is_some()).then(|| {
                    (
                        self.scenario.ship().pose,
                        placement::CELL.into(),
                        self.order.as_ref(),
                    )
                });
                preview.update(queue, &self.scenario.camera, tick, patch);
            }
        }
        let prepared = Instant::now();
        self.incomplete_tick = Some((tick, "gpu_publication"));
        let late_placement = self
            .placement_plan
            .as_ref()
            .is_some_and(|(target, _)| Arc::ptr_eq(target, &self.scenario.ship().model.snapshot()));
        let fleet_sample = if let Some(orders) = &self.fleet_orders {
            Some(orders.sample(
                &self.scenario.world,
                &self.renderer,
                self.preview.as_ref().unwrap().len(),
            )?)
        } else {
            self.scenario
                .verify_publication(&self.renderer, tick, late_placement)?;
            None
        };
        let latest_geometry_published = !late_placement
            && fleet_sample
                .as_ref()
                .is_none_or(|s| s.rows.iter().all(|r| r[1] == r[2]));
        let placement = self.staged.map(|_| evidence::PlacementSample {
            occupied: !self
                .scenario
                .ship()
                .model
                .symbol_at(placement::CELL)
                .is_air(),
            action: self.order.as_ref().map(placement::Order::action),
            flash: self.order.as_ref().map_or(0.0, |o| o.flash(tick)),
            held: self.renderer.stream_awaiting_commit(),
            syncing: late_placement,
        });
        let pressure = pressure.map(|sample| {
            let unconfirmed = self
                .scenario
                .world
                .entities
                .iter()
                .filter(|e| self.renderer.published_revision(e.identity) != Some(e.model.version()))
                .count();
            (sample, unconfirmed)
        });
        let gpu = self.renderer.stats();
        bootstarp_render::profile_plot!("Scene geometry bytes", gpu.geometry_bytes);
        bootstarp_render::profile_plot!("Scene resident chunks", gpu.chunks);
        bootstarp_render::profile_plot!(
            "Compiled chunks / frame",
            gpu.compiled_chunks - gpu_before_prepare.compiled_chunks
        );
        bootstarp_render::profile_plot!(
            "Compile waits / frame",
            gpu.compile_waits - gpu_before_prepare.compile_waits
        );
        if self.mode.has_catalogue() {
            load.tour.third = self.renderer.published_revision(tour::THIRD);
            self.loader.as_mut().unwrap().tour_prepared(
                tick,
                &mut load,
                gpu_before_prepare.geometry_bytes,
                gpu.geometry_bytes,
            )?;
        }
        let ship_geometry_revision = self.renderer.draw_revision(ship_id);

        self.incomplete_tick = Some((tick, "render_submit"));
        let encode_start = Instant::now();
        let commands = self.encode(device, queue, surface.as_ref(), Some(tick as usize));
        let encoded = Instant::now();
        let submission = {
            bootstarp_render::profile_zone!("GS0.Submit");
            queue
                .submit([commands])
                .ok_or_else(|| fail(format_args!("GPU frame {tick} submission was rejected")))?
        };
        let submitted = Instant::now();
        self.last_submission = Some(submission);
        let (endpoint, surface) = if let Some(surface) = surface {
            surface.frame.present();
            let presented = Instant::now();
            (
                presented,
                Some(SurfaceSample {
                    size: surface.size,
                    acquire_ns: surface.acquire_ns,
                    present_call_ns: ns(submitted, presented),
                    skipped: surface.skipped,
                }),
            )
        } else {
            (submitted, None)
        };
        let previous_endpoint = self.previous_endpoint.replace(endpoint);
        self.previous_frame_start = Some(start);

        self.incomplete_tick = Some((tick, "capture_enqueue"));
        let mut capture_copy_ns = None;
        let mut capture = None;
        let mut capture_result = Ok(());
        if let Some(directory) = &self.capture_dir
            && let Some(filename) = self.capture_plan.filename(tick)
        {
            let copy_start = Instant::now();
            capture_result = self
                .readbacks
                .enqueue(
                    device,
                    queue,
                    &self.fixed_output.target,
                    directory.join(&filename),
                )
                .map_err(|error| fail(format_args!("capture at tick {tick}: {error}")));
            capture_copy_ns = Some(copy_start.elapsed().as_nanos());
            if capture_result.is_ok() {
                capture = Some(filename);
            }
        }
        self.frames.push(FrameSample {
            tick,
            fleet_sample,
            placement,
            pressure,
            island_revision: self.renderer.draw_revision(ISLAND_ID),
            second_revision: self.renderer.published_revision(loading::SECOND),
            load,
            load_host_ns,
            logical_revision,
            ship_geometry_revision,
            latest_geometry_published,
            edit_event,
            ship_position: self.scenario.ship().pose.translation().to_array(),
            camera_position: self.scenario.camera.position.to_array(),
            gpu,
            gpu_before_prepare,
            logic_ns: ns(start, logic_done),
            logical_done_offset_ns,
            gpu_prepare_host_ns: ns(prepare_start, prepared),
            encode_ns: ns(encode_start, encoded),
            submit_ns: ns(encoded, submitted),
            gpu_ns: None,
            surface,
            endpoint_offset_ns: ns(base, endpoint),
            frame_interval_ns: previous_endpoint.map(|previous| ns(previous, endpoint)),
            capture_copy_ns,
            capture,
        });
        if capture_result.is_ok() {
            self.incomplete_tick = None;
        }
        capture_result
    }

    fn finish(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        end: ReplayEnd,
        surface_skips: u64,
    ) -> GameResult {
        let Some((output, start)) = self.output.take() else {
            return Ok(());
        };
        let aborted = matches!(end, ReplayEnd::WindowClosed);
        let full_script = self.frames.len() as u64 == self.last_tick + 1;
        let run = match end {
            ReplayEnd::FrameLimit
                if full_script
                    && self
                        .fleet_orders
                        .as_ref()
                        .is_some_and(|o| !o.complete(&self.scenario.world)) =>
            {
                Err(fail("unfinished fleet orders"))
            }
            ReplayEnd::FrameLimit
                if full_script
                    && let Some(route) = self.staged
                    && (self.placement_plan.is_some()
                        || self.scenario.ship().model.version() != route.final_revision()) =>
            {
                Err(fail("placement did not finish by end of replay"))
            }
            ReplayEnd::FrameLimit
                if full_script
                    && self
                        .loader
                        .as_ref()
                        .is_some_and(|loader| !loader.complete(self.mode)) =>
            {
                Err(fail("island not published by end of full harbor replay"))
            }
            ReplayEnd::FrameLimit => Ok(()),
            ReplayEnd::WindowClosed => Err(fail("window closed before the requested frame count")),
            ReplayEnd::Failed(error) => Err(error),
        };
        // A rejected or missing receipt invalidates the affected frame(s), even
        // if the draw target appeared to match the logical revision at submit.
        let receipt = self.renderer.finish_edits(queue).map_err(fail);
        self.fixed_output.profile.finish(device, queue);
        self.renderer.finish_profile(queue);
        let scene = self.renderer.stats();
        for frame in self
            .frames
            .iter_mut()
            .rev()
            .take_while(|f| f.gpu.gate_submitted > scene.gate_confirmed)
        {
            frame.latest_geometry_published = false;
            frame.ship_geometry_revision = None;
            frame.island_revision = None;
        }
        let run = run.and(receipt);
        let warmup = Warmup {
            attempts: self.warmup_pumps,
            elapsed_ns: ns(
                self.warmup_start,
                self.warmup_ready_at.unwrap_or_else(Instant::now),
            ),
            ready: self.warmup_ready_at.is_some(),
            gpu_scene: self.warmup_gpu_scene,
        };
        let queue_wait = self
            .last_submission
            .take()
            .map(|submission| wait_for(device, submission, FINAL_GPU_WAIT));
        let gpu_timing = self
            .timing
            .take()
            .map(|timing| timing.finish(device, queue, self.frames.len()));
        if let Some(report) = &gpu_timing {
            for (frame, &elapsed) in self.frames.iter_mut().zip(&report.frame_ns) {
                frame.gpu_ns = elapsed;
            }
        }
        let capture = std::mem::replace(&mut self.readbacks, FrameReadbacks::new())
            .finish_sync(device)
            .map_err(fail);
        let error = run
            .as_ref()
            .err()
            .or_else(|| queue_wait.as_ref().and_then(|result| result.as_ref().err()))
            .or_else(|| capture.as_ref().err())
            .map(ToString::to_string);
        let status = if aborted {
            "aborted"
        } else if error.is_some() {
            "failed"
        } else if full_script {
            "complete"
        } else {
            "truncated"
        };
        let capture_status = if self.capture_dir.is_none() {
            "disabled"
        } else if capture.is_err() {
            "write_failed_prefix_may_exist"
        } else if self.frames.iter().any(|frame| frame.capture.is_some()) {
            "enqueued_copies_written"
        } else {
            "no_copies_enqueued"
        };
        let capture_error = capture.as_ref().err().map(ToString::to_string);
        let failure_stage = if run.is_err() {
            let fallback = if aborted {
                "window_closed"
            } else if !warmup.ready {
                "warmup"
            } else {
                "replay"
            };
            Some(self.incomplete_tick.map_or(fallback, |(_, stage)| stage))
        } else if queue_wait.as_ref().is_some_and(Result::is_err) {
            Some("final_gpu_wait")
        } else if capture.is_err() {
            Some("capture_write")
        } else {
            None
        };
        let written = start.dump(
            output,
            &self.frames,
            End {
                status,
                error: error.as_deref(),
                failure_stage,
                incomplete_tick: self.incomplete_tick,
                warmup: Some(warmup),
                scene: Some(&scene),
                peaks: Some(&self.peaks),
                current_logical_revision: Some(self.scenario.ship().model.version()),
                current_ship_geometry_revision: self
                    .renderer
                    .published_revision(self.scenario.ship().identity),
                surface_skips,
                last_submission_completed: queue_wait.as_ref().map(Result::is_ok),
                capture_status,
                capture_error: capture_error.as_deref(),
                timing: gpu_timing.as_ref(),
                edits: &self.edits,
            },
        );
        let result = run.and(queue_wait.unwrap_or(Ok(()))).and(capture);
        if result.is_err()
            && let Err(write_error) = &written
        {
            eprintln!("{write_error}");
        }
        result.and(written)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loading_captures_follow_the_extended_flight_within_the_readback_limit() {
        for mode in [IslandMode::Live, IslandMode::Stress] {
            let plan = CapturePlan::Loading {
                stress: mode == IslandMode::Stress,
            };
            assert!(plan.ticks().len() <= super::super::capture::MAX_PENDING_FRAMES);
            assert_eq!(plan.ticks().last(), Some(&mode.last_tick()));
            for tick in 0..=mode.last_tick() {
                assert_eq!(plan.filename(tick).is_some(), plan.ticks().contains(&tick));
            }
        }
    }

    #[test]
    fn roam_capture_sets_fit_separately_and_include_actual_edit_frames() {
        for plan in [CapturePlan::Roam, CapturePlan::RoamEdits, CapturePlan::Tour] {
            assert!(plan.ticks().len() <= super::super::capture::MAX_PENDING_FRAMES);
            assert!(plan.ticks().windows(2).all(|pair| pair[0] < pair[1]));
            for tick in 0..=tour::END {
                assert_eq!(plan.filename(tick).is_some(), plan.ticks().contains(&tick));
            }
        }
        for tick in [120, 165, 210, 1190, 1200, 4112] {
            assert_eq!(
                CapturePlan::RoamEdits.filename(tick),
                Some(format!("tick_{tick}_edit.ppm"))
            );
        }
    }

    #[test]
    fn edit_capture_replaces_keyframes_without_growing_the_readback_queue() {
        assert_eq!(CapturePlan::Edits.ticks().len(), KEYFRAMES.len());
        assert!(EDIT_CAPTURE_TICKS.len() <= super::super::capture::MAX_PENDING_FRAMES);
        assert!(
            EDIT_CAPTURE_TICKS
                .windows(2)
                .all(|ticks| ticks[0] < ticks[1])
        );
        assert_eq!(
            CapturePlan::Edits.filename(120).as_deref(),
            Some("tick_120_edit.ppm")
        );
        assert_eq!(CapturePlan::Edits.filename(144), None);
        assert_eq!(CapturePlan::Keyframes { harbor: true }.filename(120), None);
        assert_eq!(CapturePlan::Disabled.filename(0), None);
    }
}

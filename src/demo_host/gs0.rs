//! GS0 deterministic replay over the same MeshCell frontend and Resolve as D1.

use std::{
    collections::HashSet,
    path::PathBuf,
    thread,
    time::{Duration, Instant},
};

use bootstarp_render::{
    BootError, Context, ContextBuilder, EventHandler, Frame, GameResult, GraphicsOptions,
    OffscreenDevice, WindowMode,
    error::WgpuError,
    event,
    scene::RenderHandle,
    winit::{
        event::KeyEvent,
        keyboard::{KeyCode, PhysicalKey},
    },
};
use glam::DVec3;
use voxel_render::{
    gpu::{
        GBuffer,
        scene::{PrepareProfile, SceneRenderer},
    },
    scene::{CellCoord, EntityGeometry, VoxelSceneError},
};

use crate::demo::{
    BuildDeadline, Camera, Demo,
    gs0::{
        DOCK_INDEX, KEYFRAME_NAMES, KEYFRAMES, LAST_TICK, Replay, SHIP_INDEX, edited_cells,
        harbor_scene_fingerprint,
    },
};

use super::{
    Resolve,
    capture::{CaptureTarget, EXTENSION, FORMAT, FrameReadbacks, HEIGHT, SurfaceBlit, WIDTH},
    gs0_evidence::{
        AsyncEditEnd, AsyncEditSample, CellSample, CpuActiveArtifactSample, CpuActiveCellSample,
        Evidence, FrameSample, HarborLoad, HarborRunEnd, RunEnd, RunStart, SurfaceSample,
    },
    gs0_stats::{self, EditLog},
    gs0_timing::GpuTiming,
    options::{Experiments, RunOptions},
};

pub(super) const WARMUP_LIMIT: Duration = Duration::from_secs(120);
const SURFACE_STALL_LIMIT: Duration = Duration::from_secs(120);
pub(super) const FINAL_GPU_WAIT: Duration = Duration::from_secs(10);
// Round up 1/60 s. Logic uses integer ticks, never this wall clock.
const FRAME_PERIOD: Duration = Duration::from_nanos(16_666_667);

pub(super) fn run(options: RunOptions, origin: DVec3) -> GameResult {
    let (replay, demo, mut camera) = match options.fleet {
        Some(fleet) => Replay::new_harbor(origin, fleet),
        None => Replay::new(origin),
    }
    .map_err(fail)?;
    camera.resize(WIDTH, HEIGHT);
    let scenario = Scenario {
        replay,
        demo,
        camera,
        edited_cells: edited_cells(),
    };
    let title = if options.fleet.is_some() {
        "Isleward | GS0.2 industrial harbor"
    } else {
        "Isleward | GS0.1 ship replay"
    };
    run_fixed(
        options,
        title,
        move |device, adapter, options, target, window| {
            ReplayHost::new(device, adapter, scenario, options, target, window)
        },
    )
}

/// Shared pacing and surface lifecycle; the two frontends own their independent
/// warmup, rendering and evidence. Surface retries never advance a replay tick.
pub(super) fn run_fixed<R: FixedReplay + 'static>(
    options: RunOptions,
    title: &'static str,
    create: impl FnOnce(
        &wgpu::Device,
        &wgpu::AdapterInfo,
        RunOptions,
        CaptureTarget,
        Option<&wgpu::SurfaceConfiguration>,
    ) -> GameResult<R>
    + 'static,
) -> GameResult {
    let graphics = if options.gpu_timing {
        GraphicsOptions::default().with_optional_timestamp_queries()
    } else {
        GraphicsOptions::default()
    };
    if options.offscreen {
        let gpu = OffscreenDevice::new_blocking(graphics)?;
        let target = CaptureTarget::new(&gpu.device);
        let mut host = create(&gpu.device, &gpu.adapter_info, options, target, None)?;
        let result = (|| {
            while !host.warmup_step(&gpu.device, &gpu.queue)? {
                thread::sleep(Duration::from_millis(1));
            }
            while host.more_frames() {
                host.pace();
                host.frame(&gpu.device, &gpu.queue, None)?;
            }
            Ok(())
        })();
        return host.finish(
            &gpu.device,
            &gpu.queue,
            result.map_or_else(ReplayEnd::Failed, |()| ReplayEnd::FrameLimit),
            0,
        );
    }

    let (configuration, event_loop) = ContextBuilder::new("gs0_demo", "isleward")
        .window_mode(
            WindowMode::default()
                .dimensions(1280.0, 720.0)
                .title(title)
                .graphics(graphics),
        )
        .build()?;
    event::run(configuration, event_loop, move |ctx| {
        let setup = (|| {
            let gfx = &ctx.gfx;
            let target = CaptureTarget::new(&gfx.device);
            let blit = SurfaceBlit::new(&gfx.device, &target, gfx.surface_format).map_err(fail)?;
            let host = create(
                &gfx.device,
                &gfx.adapter_info,
                options,
                target,
                Some(&gfx.config),
            )?;
            Ok(WindowReplay {
                host,
                blit,
                surface_skips: 0,
                skips_at_last_frame: 0,
            })
        })();
        WindowHost(setup)
    })
}

pub(super) fn fail(message: impl std::fmt::Display) -> BootError {
    BootError::Generic(format!("GS0: {message}"))
}

fn scene_error(error: VoxelSceneError) -> BootError {
    fail(format_args!("scene: {error:?}"))
}

struct Scenario {
    replay: Replay,
    demo: Demo,
    camera: Camera,
    edited_cells: Vec<CellCoord>,
}

impl Scenario {
    fn pump_mesh(&mut self) -> GameResult {
        let requests = self
            .demo
            .extract_with_camera(Some(&self.camera))
            .map_err(scene_error)?;
        self.demo
            .update_builds(&requests, Some(&self.camera), BuildDeadline::Deferred)
            .map_err(scene_error)
    }

    fn ship_geometry(&self) -> Option<&EntityGeometry> {
        self.geometry(self.demo.handles[SHIP_INDEX])
    }

    fn geometry(&self, handle: RenderHandle) -> Option<&EntityGeometry> {
        let instance = self.demo.render.instances.get(handle).ok()?;
        self.demo.render.geometry(instance.geometry?)
    }

    fn async_cpu_cell_samples(&self) -> GameResult<[CpuActiveCellSample; 4]> {
        let &[a, b, c, d] = self.edited_cells.as_slice() else {
            return Err(fail("GS0.4 expects four monitored Cells"));
        };
        let ship = self.demo.handles[SHIP_INDEX];
        Ok([a, b, c, d].map(|cell| CpuActiveCellSample {
            coord: cell.0.to_array(),
            artifact: self.demo.render.active_cell(ship, cell).map(|artifact| {
                let identity = artifact.identity();
                CpuActiveArtifactSample {
                    revision: identity.revision,
                    config_revision: identity.config.revision,
                    empty: artifact.is_empty(),
                }
            }),
        }))
    }

    fn harbor_load(&self, fleet: usize) -> GameResult<HarborLoad> {
        let entities = &self.demo.logic.entities;
        if entities.len() != fleet + 1 || self.demo.handles.len() != entities.len() {
            return Err(fail("GS0.2 entity count does not match fleet plus port"));
        }
        let mut initial_occupied_blocks = 0;
        let mut initial_occupied_voxels = 0;
        for entity in entities {
            let blocks = entity.model.occupied_blocks();
            let voxels = entity.model.occupied_voxels();
            if blocks == 0 || voxels == 0 {
                return Err(fail(format_args!(
                    "GS0.2 entity {:?} is empty",
                    entity.identity
                )));
            }
            initial_occupied_blocks += u64::from(blocks);
            initial_occupied_voxels += voxels;
        }
        let limits = &self.demo.render.metadata_limits;
        Ok(HarborLoad {
            fleet,
            fingerprint: harbor_scene_fingerprint(fleet),
            entity_count: entities.len(),
            initial_occupied_blocks,
            initial_occupied_voxels,
            meshcell_cells_per_entity_limit: limits.cells_per_entity,
            meshcell_page_watermarks_limit: limits.page_watermarks,
            meshcell_empty_cells_limit: limits.empty_cells,
        })
    }
}

pub(super) struct SurfaceFrame<'a> {
    pub frame: Frame<'a>,
    blit: &'a SurfaceBlit,
    pub size: [u32; 2],
    pub acquire_ns: u128,
    pub skipped: u64,
}

pub(super) struct FixedOutput {
    gbuffer: GBuffer,
    resolve: Resolve,
    pub target: CaptureTarget,
}

impl FixedOutput {
    pub fn new(device: &wgpu::Device, target: CaptureTarget) -> Self {
        let gbuffer = GBuffer::new(device, WIDTH, HEIGHT);
        let resolve = Resolve::new(device, FORMAT, &gbuffer);
        Self {
            gbuffer,
            resolve,
            target,
        }
    }

    pub fn encode(
        &self,
        device: &wgpu::Device,
        surface: Option<&SurfaceFrame<'_>>,
        timing: Option<&GpuTiming>,
        frame_slot: Option<usize>,
        draw: impl FnOnce(
            &mut wgpu::CommandEncoder,
            &GBuffer,
            Option<wgpu::RenderPassTimestampWrites<'_>>,
        ),
        overlay: impl FnOnce(&mut wgpu::CommandEncoder, &GBuffer, &wgpu::TextureView),
    ) -> wgpu::CommandBuffer {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("GS0 fixed frame"),
        });
        let begin = timing.and_then(|timing| timing.render_begin(frame_slot));
        let end = timing.and_then(|timing| timing.render_end(frame_slot));
        // Offscreen and final warmup stop at resolve; a window frame includes
        // the blit. Attach each endpoint to its existing real pass.
        let (resolve_end, blit_end) = if surface.is_some() {
            (None, end)
        } else {
            (end, None)
        };
        draw(&mut encoder, &self.gbuffer, begin);
        self.resolve
            .draw_with_timestamp_writes(&mut encoder, self.target.view(), resolve_end);
        overlay(&mut encoder, &self.gbuffer, self.target.view());
        if let Some(surface) = surface {
            surface.blit.encode(
                &mut encoder,
                surface.frame.view(),
                surface.size[0],
                surface.size[1],
                blit_end,
            );
        }
        encoder.finish()
    }
}

pub(super) enum ReplayEnd {
    FrameLimit,
    WindowClosed,
    Failed(BootError),
}

pub(super) trait FixedReplay {
    fn warmup_ready_at(&self) -> Option<Instant>;
    fn previous_frame_start(&self) -> Option<Instant>;
    fn previous_endpoint(&self) -> Option<Instant>;
    fn more_frames(&self) -> bool;
    fn warmup_step(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> GameResult<bool>;
    fn frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        surface: Option<SurfaceFrame<'_>>,
    ) -> GameResult;
    fn finish(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        end: ReplayEnd,
        surface_skips: u64,
    ) -> GameResult;

    fn pace(&self) {
        if let Some(previous) = self.previous_frame_start() {
            // Late frames get no catch-up ticks; the next deadline uses the real start.
            let sleep = FRAME_PERIOD.saturating_sub(previous.elapsed());
            if !sleep.is_zero() {
                thread::sleep(sleep);
            }
        }
    }
}

struct HarborRun {
    edits: EditLog,
    draw_vehicles: HashSet<RenderHandle>,
}

fn count_draw_vehicles(
    unique: &mut HashSet<RenderHandle>,
    draw_entities: impl Iterator<Item = RenderHandle>,
    port: RenderHandle,
) -> usize {
    unique.clear();
    unique.extend(draw_entities.filter(|&entity| entity != port));
    unique.len()
}

struct ReplayHost {
    scenario: Scenario,
    renderer: SceneRenderer,
    output: FixedOutput,
    evidence: Option<Evidence>,
    samples: Vec<FrameSample>,
    async_edit_samples: Option<Vec<AsyncEditSample>>,
    harbor: Option<HarborRun>,
    experiments: Experiments,
    gpu_timing: Option<GpuTiming>,
    capture_dir: Option<PathBuf>,
    readbacks: FrameReadbacks,
    requested_frames: u64,
    warmup_start: Instant,
    warmup_pumps: u64,
    warmup_ready_at: Option<Instant>,
    replay_start: Option<Instant>,
    previous_frame_start: Option<Instant>,
    previous_endpoint: Option<Instant>,
    last_render_submission: Option<wgpu::SubmissionIndex>,
}

impl ReplayHost {
    fn new(
        device: &wgpu::Device,
        adapter: &wgpu::AdapterInfo,
        scenario: Scenario,
        options: RunOptions,
        target: CaptureTarget,
        window: Option<&wgpu::SurfaceConfiguration>,
    ) -> GameResult<Self> {
        let requested_frames = options.frames.unwrap_or(LAST_TICK + 1);
        let harbor_load = options
            .fleet
            .map(|fleet| scenario.harbor_load(fleet))
            .transpose()?;
        let batched_renderer = options
            .experiments
            .batch_uniforms
            .then(|| SceneRenderer::new_with_batched_uniforms(device));
        let evidence = Evidence::new(
            options.capture_dir.as_deref(),
            RunStart {
                origin: scenario.demo.logic.origin.to_array(),
                requested_frames,
                adapter,
                features: device.features(),
                window,
                capture: options.capture_dir.is_some(),
                warmup_deadline_s: WARMUP_LIMIT.as_secs(),
                harbor: harbor_load.as_ref(),
                gpu_timing: options.gpu_timing,
                experiments: options.experiments,
                batch_uniform_layout: batched_renderer
                    .as_ref()
                    .and_then(SceneRenderer::batch_uniform_layout),
            },
        )?;
        let output = FixedOutput::new(device, target);
        let renderer = batched_renderer.unwrap_or_else(|| SceneRenderer::new(device));
        Ok(Self {
            scenario,
            renderer,
            output,
            evidence: Some(evidence),
            samples: Vec::with_capacity(requested_frames as usize),
            async_edit_samples: options
                .experiments
                .async_edits
                .then(|| Vec::with_capacity(requested_frames as usize)),
            harbor: options.fleet.map(|fleet| HarborRun {
                edits: EditLog::default(),
                draw_vehicles: HashSet::with_capacity(fleet),
            }),
            experiments: options.experiments,
            gpu_timing: options
                .gpu_timing
                .then(|| GpuTiming::new(device, adapter, requested_frames)),
            capture_dir: options.capture_dir,
            readbacks: FrameReadbacks::new(),
            requested_frames,
            warmup_start: Instant::now(),
            warmup_pumps: 0,
            warmup_ready_at: None,
            replay_start: None,
            previous_frame_start: None,
            previous_endpoint: None,
            last_render_submission: None,
        })
    }

    fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        profile: bool,
    ) -> GameResult<Option<PrepareProfile>> {
        let Scenario { demo, camera, .. } = &self.scenario;
        let view_projection = camera
            .view_projection()
            .ok_or_else(|| fail("missing fixed camera projection"))?;
        let result = if profile {
            self.renderer
                .prepare_profiled(
                    device,
                    queue,
                    &demo.render,
                    &demo.handles,
                    camera.position,
                    view_projection,
                )
                .map(Some)
        } else {
            self.renderer
                .prepare(
                    device,
                    queue,
                    &demo.render,
                    &demo.handles,
                    camera.position,
                    view_projection,
                )
                .map(|()| None)
        };
        result.map_err(scene_error)
    }

    fn encode(
        &self,
        device: &wgpu::Device,
        surface: Option<&SurfaceFrame<'_>>,
        frame_slot: Option<usize>,
    ) -> wgpu::CommandBuffer {
        self.output.encode(
            device,
            surface,
            self.gpu_timing.as_ref(),
            frame_slot,
            |encoder, gbuffer, stamps| {
                self.renderer
                    .draw_with_timestamp_writes(encoder, gbuffer, stamps);
            },
            |_, _, _| {},
        )
    }

    fn edited_cell_samples(&self) -> Vec<CellSample> {
        let geometry = self.scenario.ship_geometry();
        let handle = self.scenario.demo.handles[SHIP_INDEX];
        self.scenario
            .edited_cells
            .iter()
            .map(|&cell| CellSample {
                coord: cell.0.to_array(),
                cpu_revision: geometry
                    .and_then(|g| g.cells.lookup(cell))
                    .map(|mesh| mesh.identity().revision),
                gpu_revision: self.renderer.active_cell_revision(handle, cell),
                in_gpu_draw_list: self.renderer.cell_is_visible(handle, cell),
            })
            .collect()
    }
}

impl FixedReplay for ReplayHost {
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
        (self.samples.len() as u64) < self.requested_frames
    }

    fn warmup_step(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> GameResult<bool> {
        if self.warmup_start.elapsed() >= WARMUP_LIMIT {
            return Err(fail(format_args!(
                "initial snapshot timed out: cpu={:?} gpu={:?}",
                self.scenario.demo.diagnostics(),
                self.renderer.stats(),
            )));
        }
        // Replay::new already installed tick 0. No script tick or edit during warm-up.
        self.warmup_pumps += 1;
        self.scenario.pump_mesh()?;
        let _ = self.prepare(device, queue, false)?;
        let stats = self.renderer.stats();
        let ready = stats.pending_entities == 0
            && stats.blocked_entities == 0
            && stats.visible_cells != 0
            && self.scenario.demo.is_converged()
            && (self.harbor.is_none()
                || self.scenario.demo.handles.iter().all(|&handle| {
                    self.scenario
                        .geometry(handle)
                        .is_some_and(|geometry| !geometry.cells.is_empty())
                }))
            && self
                .edited_cell_samples()
                .iter()
                .all(|cell| cell.cpu_revision.is_some() && cell.cpu_revision == cell.gpu_revision);
        let submission = if ready {
            // Exercise the actual fixed passes once, outside the measured stream.
            queue.submit([self.encode(device, None, None)])
        } else {
            // Flush queued geometry/uniform writes without piling up 1440p render passes.
            queue.submit([])
        }
        .ok_or_else(|| fail("warm-up submission was rejected"))?;
        self.renderer.after_submit(queue);
        if ready {
            let remaining = WARMUP_LIMIT.saturating_sub(self.warmup_start.elapsed());
            if remaining.is_zero() {
                return Err(fail("initial snapshot exceeded the warm-up deadline"));
            }
            wait_for(device, submission, remaining)?;
            self.warmup_ready_at = Some(Instant::now());
        }
        Ok(ready)
    }

    fn frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        surface: Option<SurfaceFrame<'_>>,
    ) -> GameResult {
        let tick = self.samples.len() as u64;
        debug_assert!(self.more_frames() && self.warmup_ready_at.is_some());
        // A window caller supplies an already acquired frame. Recoverable surface
        // errors cannot reach this point; an error after a logical step is fatal.
        let start = Instant::now();
        let Scenario {
            replay,
            demo,
            camera,
            ..
        } = &mut self.scenario;
        let edit_source_revision = self
            .experiments
            .fast_edits
            .then(|| demo.logic.entities[SHIP_INDEX].model.version());
        replay.step(demo, camera, tick).map_err(fail)?;
        camera.resize(WIDTH, HEIGHT);
        let logical_revision = demo.logic.entities[SHIP_INDEX].model.version();
        let logic_done = Instant::now();
        let edit_revisions = if let Some(harbor) = &mut self.harbor
            && let Some(previous) = self
                .samples
                .last()
                .filter(|sample| sample.logical_revision != logical_revision)
        {
            // Preserve an applied edit even if mesh work or submission fails this tick.
            harbor.edits.record(
                tick,
                ns(self.replay_start.unwrap_or(start), logic_done),
                logical_revision,
            );
            Some((previous.logical_revision, logical_revision))
        } else {
            None
        };
        // Attempt only a real logical edit. Both outcomes keep the normal pump;
        // the CPU join and fallback checks are part of the measured mesh update.
        let immediate_edit = edit_source_revision
            .filter(|&source| source != logical_revision)
            .map(|source| demo.try_immediate_cell_edit(SHIP_INDEX, source, logical_revision))
            .transpose()
            .map_err(scene_error)?;
        // Also receive on motion and settle ticks, when there is no new edit.
        let async_edit_samples = self.async_edit_samples.as_mut();
        let async_edit_report = async_edit_samples
            .as_ref()
            .map(|_| demo.tick_async_cell_edit(SHIP_INDEX, edit_revisions))
            .transpose()
            .map_err(|error| fail(format_args!("async edit at tick {tick}: {error:?}")))?;
        self.scenario.pump_mesh()?;
        if let Some((samples, report)) = async_edit_samples.zip(async_edit_report) {
            debug_assert_eq!(samples.len() as u64, tick);
            samples.push(AsyncEditSample {
                edit_revisions,
                report,
                cpu_active_cells: self.scenario.async_cpu_cell_samples()?,
            });
        }
        let deferred_edit_snapshot = self
            .experiments
            .profile_phases
            .then(|| self.scenario.demo.deferred_edit_snapshot(SHIP_INDEX))
            .transpose()
            .map_err(scene_error)?;
        let mesh_done = Instant::now();
        let prepare_profile = self.prepare(device, queue, self.experiments.profile_phases)?;
        let prepare_done = Instant::now();
        let commands = self.encode(device, surface.as_ref(), Some(tick as usize));
        let encode_done = Instant::now();
        let submission = queue
            .submit([commands])
            .ok_or_else(|| fail(format_args!("frame {tick} submission was rejected")))?;
        let submit_done = Instant::now();
        self.renderer.after_submit(queue);
        let after_submit_done = Instant::now();
        let (endpoint, surface) = if let Some(surface) = surface {
            surface.frame.present();
            let present_done = Instant::now();
            (
                present_done,
                Some(SurfaceSample {
                    size: surface.size,
                    acquire_ns: surface.acquire_ns,
                    present_call_ns: ns(after_submit_done, present_done),
                    skipped: surface.skipped,
                }),
            )
        } else {
            (submit_done, None)
        };
        self.last_render_submission = Some(submission);

        // Copy from the fixed target, not from the swapchain. Queue ordering
        // retains this tick's pixels and no readback is awaited in this loop.
        let mut capture_copy_ns = None;
        let mut enqueued_capture = None;
        let mut copy_result = Ok(());
        if let Some(directory) = &self.capture_dir
            && let Some(file) = capture_name(tick, self.harbor.is_some())
        {
            let capture_start = Instant::now();
            copy_result = self
                .readbacks
                .enqueue(device, queue, &self.output.target, directory.join(&file))
                .map_err(|error| fail(format_args!("capture at tick {tick}: {error}")));
            capture_copy_ns = Some(capture_start.elapsed().as_nanos());
            if copy_result.is_ok() {
                enqueued_capture = Some(file);
            }
        }

        let base = *self.replay_start.get_or_insert(start);
        self.previous_frame_start = Some(start);
        let previous_endpoint = self.previous_endpoint.replace(endpoint);
        let draw_list_vehicles = self.harbor.as_mut().map(|harbor| {
            count_draw_vehicles(
                &mut harbor.draw_vehicles,
                self.renderer.draw_list_entity_runs(),
                self.scenario.demo.handles[DOCK_INDEX],
            )
        });
        self.samples.push(FrameSample {
            tick,
            logical_revision,
            render_geometry_revision: self.scenario.ship_geometry().map(|g| g.revision),
            cells: self.edited_cell_samples(),
            cpu_committed_groups: self.scenario.demo.publication.committed_groups,
            gpu: self.renderer.stats(),
            cumulative_uploaded_cells: self.renderer.uploaded_cells,
            cumulative_upload_activations: self.renderer.uploads,
            logic_ns: ns(start, logic_done),
            logic_done_offset_ns: ns(base, logic_done),
            mesh_update_ns: ns(logic_done, mesh_done),
            prepare_ns: ns(mesh_done, prepare_done),
            encode_ns: ns(prepare_done, encode_done),
            submit_ns: ns(encode_done, submit_done),
            after_submit_ns: ns(submit_done, after_submit_done),
            gpu_ns: None,
            frame_interval_ns: previous_endpoint.map(|previous| ns(previous, endpoint)),
            endpoint_offset_ns: ns(base, endpoint),
            surface,
            capture_copy_ns,
            enqueued_capture,
            draw_list_vehicles,
            batch_uniforms: self.experiments.batch_uniforms,
            immediate_edit,
            deferred_edit_snapshot,
            prepare_profile,
        });
        copy_result
    }

    fn finish(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        end: ReplayEnd,
        surface_skips: u64,
    ) -> GameResult {
        let aborted = matches!(end, ReplayEnd::WindowClosed);
        let last_sample_current = !matches!(end, ReplayEnd::Failed(_));
        let run = match end {
            ReplayEnd::FrameLimit => Ok(()),
            ReplayEnd::WindowClosed => Err(fail("window closed before the requested frame count")),
            ReplayEnd::Failed(error) => Err(error),
        };
        let Some(evidence) = self.evidence.take() else {
            return run;
        };
        // Snapshot before GPU drain/readback; do not advance content during finalization.
        let warmup_ready = self.warmup_ready_at.is_some();
        let warmup_ns = ns(
            self.warmup_start,
            self.warmup_ready_at.unwrap_or_else(Instant::now),
        );
        let async_edits = self.async_edit_samples.as_ref().map(|_| AsyncEditEnd {
            in_flight_revision: self.scenario.demo.async_edit_in_flight_revision(),
        });
        let cpu_content_converged =
            cpu_content_converged_at_end(self.scenario.demo.is_converged(), async_edits.as_ref());
        let latest_gpu_active = self
            .samples
            .last()
            .map(|sample| sample.gpu.pending_entities == 0 && sample.gpu.blocked_entities == 0);
        // After a failed tick, current CPU content can be newer than the last
        // successfully sampled frame. Leave its combined convergence unknown.
        let last_frame_converged = latest_gpu_active
            .filter(|_| last_sample_current)
            .map(|gpu_active| warmup_ready && cpu_content_converged && gpu_active);
        let queue_wait = self
            .last_render_submission
            .take()
            .map(|submission| wait_for(device, submission, FINAL_GPU_WAIT));
        let gpu_timing = self
            .gpu_timing
            .take()
            .map(|timing| timing.finish(device, queue, self.samples.len()));
        if let Some(report) = &gpu_timing {
            for (sample, &elapsed) in self.samples.iter_mut().zip(&report.frame_ns) {
                sample.gpu_ns = elapsed;
            }
        }
        let stats = self
            .harbor
            .as_ref()
            .map(|harbor| gs0_stats::summarize(&self.samples, &harbor.edits));
        let has_copies = self
            .samples
            .iter()
            .any(|sample| sample.enqueued_capture.is_some());
        let capture = std::mem::replace(&mut self.readbacks, FrameReadbacks::new())
            .finish_sync(device)
            .map_err(fail);
        let error = run
            .as_ref()
            .err()
            .or_else(|| queue_wait.as_ref().and_then(|r| r.as_ref().err()))
            .or_else(|| capture.as_ref().err())
            .map(ToString::to_string);
        let status = if aborted {
            "aborted"
        } else if error.is_some() {
            "failed"
        } else if self.samples.len() as u64 == LAST_TICK + 1 {
            "complete"
        } else {
            "truncated"
        };
        let capture_error = capture.as_ref().err().map(ToString::to_string);
        let capture_status = if self.capture_dir.is_none() {
            "disabled"
        } else if capture_error.is_some() {
            "write_failed_prefix_may_exist"
        } else if has_copies {
            "enqueued_copies_written"
        } else {
            "no_copies_enqueued"
        };
        let output = evidence.dump(
            &self.samples,
            self.async_edit_samples.as_deref(),
            RunEnd {
                status,
                error: error.as_deref(),
                warmup_pumps: self.warmup_pumps,
                warmup_ns,
                initial_snapshot_ready: warmup_ready,
                surface_skips,
                cpu_content_converged,
                latest_cpu_publication_gpu_active_at_last_frame: latest_gpu_active,
                last_render_submission_completed: queue_wait.as_ref().map(Result::is_ok),
                capture_status,
                capture_error: capture_error.as_deref(),
                async_edits,
                harbor: stats.as_ref().map(|stats| HarborRunEnd {
                    last_frame_converged,
                    stats,
                    gpu_timing: gpu_timing.as_ref(),
                }),
            },
        );
        let result = run.and(queue_wait.unwrap_or(Ok(()))).and(capture);
        if result.is_err()
            && let Err(error) = &output
        {
            eprintln!("{error}");
        }
        result.and(output)
    }
}

fn cpu_content_converged_at_end(demo_converged: bool, async_edits: Option<&AsyncEditEnd>) -> bool {
    demo_converged && async_edits.is_none_or(|edit| edit.in_flight_revision.is_none())
}

pub(super) fn capture_name(tick: u64, harbor: bool) -> Option<String> {
    let index = KEYFRAMES.iter().position(|&keyframe| keyframe == tick)?;
    let name = if harbor && tick == LAST_TICK {
        "harbor_flyby"
    } else {
        KEYFRAME_NAMES[index]
    };
    Some(format!("tick_{tick:03}_{name}.{EXTENSION}"))
}

pub(super) fn wait_for(
    device: &wgpu::Device,
    submission: wgpu::SubmissionIndex,
    timeout: Duration,
) -> GameResult {
    device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: Some(timeout),
        })
        .map_err(|error| fail(format_args!("GPU submission completion: {error}")))?;
    Ok(())
}

pub(super) fn ns(start: Instant, end: Instant) -> u128 {
    end.duration_since(start).as_nanos()
}

#[derive(Debug, PartialEq, Eq)]
enum SurfaceRecovery {
    Retry,
    Reconfigure,
}

fn recover_surface(error: &BootError) -> Option<SurfaceRecovery> {
    match error {
        BootError::Wgpu(WgpuError::SurfaceTimeout | WgpuError::SurfaceOccluded) => {
            Some(SurfaceRecovery::Retry)
        }
        BootError::Wgpu(WgpuError::SurfaceOutdated | WgpuError::SurfaceLost) => {
            Some(SurfaceRecovery::Reconfigure)
        }
        _ => None,
    }
}

struct WindowReplay<R> {
    host: R,
    blit: SurfaceBlit,
    surface_skips: u64,
    skips_at_last_frame: u64,
}

impl<R: FixedReplay> WindowReplay<R> {
    fn draw(&mut self, ctx: &mut Context) -> GameResult {
        let gfx = &ctx.gfx;
        let Some(ready_at) = self.host.warmup_ready_at() else {
            if !self.host.warmup_step(&gfx.device, &gfx.queue)? {
                thread::sleep(Duration::from_millis(1));
            }
            return Ok(());
        };
        if !self.host.more_frames() {
            return Ok(());
        }
        if self.host.previous_endpoint().unwrap_or(ready_at).elapsed() >= SURFACE_STALL_LIMIT {
            return Err(fail("window stalled without a present call"));
        }
        self.host.pace();
        let size = gfx.window.inner_size();
        if size.width == 0 || size.height == 0 {
            self.surface_skips += 1;
            thread::sleep(Duration::from_millis(8));
            return Ok(());
        }
        let acquired_at = Instant::now();
        let frame = match gfx.acquire_frame() {
            Ok(frame) => frame,
            Err(error) => {
                let Some(recovery) = recover_surface(&error) else {
                    return Err(error);
                };
                if recovery == SurfaceRecovery::Reconfigure {
                    gfx.surface.configure(&gfx.device, &gfx.config);
                }
                self.surface_skips += 1;
                thread::sleep(Duration::from_millis(8));
                return Ok(());
            }
        };
        let acquire_ns = acquired_at.elapsed().as_nanos();
        let skips = self.surface_skips - self.skips_at_last_frame;
        self.host.frame(
            &gfx.device,
            &gfx.queue,
            Some(SurfaceFrame {
                frame,
                blit: &self.blit,
                size: [gfx.config.width, gfx.config.height],
                acquire_ns,
                skipped: skips,
            }),
        )?;
        self.skips_at_last_frame = self.surface_skips;
        if !self.host.more_frames() {
            ctx.request_quit();
        }
        Ok(())
    }
}

struct WindowHost<R>(GameResult<WindowReplay<R>>);

impl<R: FixedReplay> EventHandler for WindowHost<R> {
    fn draw(&mut self, ctx: &mut Context) -> GameResult {
        self.0
            .as_mut()
            .map_err(|error| fail(format_args!("window setup: {error}")))?
            .draw(ctx)
    }

    fn quit_event(&mut self, ctx: &mut Context) -> GameResult<bool> {
        let run = self
            .0
            .as_mut()
            .map_err(|error| fail(format_args!("window setup: {error}")))?;
        let end = if run.host.more_frames() {
            ReplayEnd::WindowClosed
        } else {
            ReplayEnd::FrameLimit
        };
        run.host
            .finish(&ctx.gfx.device, &ctx.gfx.queue, end, run.surface_skips)?;
        Ok(false)
    }

    fn key_down_event(&mut self, ctx: &mut Context, key: KeyEvent, repeat: bool) -> GameResult {
        if !repeat && key.physical_key == PhysicalKey::Code(KeyCode::Escape) {
            ctx.request_quit();
        }
        Ok(())
    }

    fn on_error(
        &mut self,
        ctx: &mut Context,
        origin: event::ErrorOrigin,
        error: BootError,
    ) -> bool {
        if let Ok(run) = &mut self.0 {
            let _ = run.host.finish(
                &ctx.gfx.device,
                &ctx.gfx.queue,
                ReplayEnd::Failed(fail(format_args!("{origin}: {error}"))),
                run.surface_skips,
            );
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncated_async_slot_is_pending_even_with_idle_deferred_work() {
        let pending = AsyncEditEnd {
            in_flight_revision: Some(2),
        };
        let empty = AsyncEditEnd {
            in_flight_revision: None,
        };
        assert!(!cpu_content_converged_at_end(true, Some(&pending)));
        assert!(!cpu_content_converged_at_end(false, Some(&empty)));
        assert!(cpu_content_converged_at_end(true, Some(&empty)));
        assert!(cpu_content_converged_at_end(true, None));
    }

    #[test]
    fn keyframes_fit_the_bounded_capture_queue() {
        assert_eq!(KEYFRAMES.len(), KEYFRAME_NAMES.len());
        assert!(KEYFRAMES.len() <= super::super::capture::MAX_PENDING_FRAMES);
        assert!(KEYFRAMES.windows(2).all(|ticks| ticks[0] < ticks[1]));
        assert_eq!(KEYFRAMES.first(), Some(&0));
        assert_eq!(KEYFRAMES.last(), Some(&LAST_TICK));
        assert_eq!(
            capture_name(144, false).as_deref(),
            Some("tick_144_hole_open.ppm")
        );
        assert_eq!(capture_name(120, false), None);
        for &tick in &KEYFRAMES[..KEYFRAMES.len() - 1] {
            assert_eq!(capture_name(tick, false), capture_name(tick, true));
        }
        assert_eq!(
            capture_name(LAST_TICK, false).as_deref(),
            Some("tick_360_bridge.ppm")
        );
        assert_eq!(
            capture_name(LAST_TICK, true).as_deref(),
            Some("tick_360_harbor_flyby.ppm")
        );
    }

    #[test]
    fn draw_vehicles_exclude_port_and_deduplicate_across_pages() {
        let handle = |slot| RenderHandle {
            slot,
            generation: 0,
        };
        let (ship, port, boat) = (handle(0), handle(1), handle(2));
        let mut unique = HashSet::new();
        assert_eq!(
            count_draw_vehicles(
                &mut unique,
                [ship, port, ship, port, boat].into_iter(),
                port
            ),
            2,
        );
        assert_eq!(
            count_draw_vehicles(&mut unique, [port].into_iter(), port),
            0
        );
        assert_eq!(count_draw_vehicles(&mut unique, [].into_iter(), port), 0);
    }

    #[test]
    fn only_recoverable_surface_errors_retry_before_a_tick() {
        for error in [WgpuError::SurfaceTimeout, WgpuError::SurfaceOccluded] {
            assert_eq!(recover_surface(&error.into()), Some(SurfaceRecovery::Retry));
        }
        for error in [WgpuError::SurfaceOutdated, WgpuError::SurfaceLost] {
            assert_eq!(
                recover_surface(&error.into()),
                Some(SurfaceRecovery::Reconfigure)
            );
        }
        assert_eq!(recover_surface(&WgpuError::SurfaceValidation.into()), None);
        assert_eq!(recover_surface(&fail("render submission rejected")), None);
    }
}

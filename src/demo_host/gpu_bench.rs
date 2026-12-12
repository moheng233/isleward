use super::{
    gpu_bench_readback::{self as readback, PassTimes, Pixel},
    metrics::resident_bytes,
    options::{EditFlow, GpuMode, GpuOptions},
    *,
};
use bootstarp_render::{GraphicsOptions, OffscreenDevice, winit::dpi::PhysicalSize};
use glam::IVec3;
use std::{
    cell::Cell,
    rc::Rc,
    time::{Duration, Instant},
};
use voxel::Symbol;
use voxel_render::{
    gpu::scene::ResidencyStats,
    scene::{CellCoord, METERS_PER_VOXEL},
};

#[path = "gpu_edit_fixture.rs"]
mod edit_fixture;
#[path = "gpu_edit_flow.rs"]
mod edit_flow;
#[path = "gpu_bench_scale.rs"]
mod scale;
#[path = "gpu_throughput.rs"]
mod throughput;

// Exact subset of the flat original runway, avoiding its two raised lanes. The edit only
// changes the material of the existing solid surface; it does not add geometry to the world.
const PATCH_MIN: IVec3 = IVec3::new(-31, -30, 23);
const PATCH_MAX: IVec3 = IVec3::new(30, 30, 23);
// North-west of the approach tower's projection. At the supported viewport
// sizes the quantized pixel centre still strikes the patch inside this Cell.
const PROBE_VOXEL: IVec3 = IVec3::new(-22, 14, 23);
const BASE_MATERIAL: u8 = 23;
const EDIT_MATERIAL: u8 = 31;
const WINDOW_SURFACE_GRACE: Duration = Duration::from_secs(2);

fn failure(message: impl Into<String>) -> BootError {
    BootError::Generic(message.into())
}

fn viewport_mode(options: GpuOptions) -> &'static str {
    match options.mode {
        GpuMode::Offscreen => "offscreen",
        GpuMode::Window if options.scales_for_present() => "scaled",
        GpuMode::Window => "native",
    }
}

fn logged_present_size(options: GpuOptions) -> String {
    match options.mode {
        GpuMode::Offscreen => "not_applicable_offscreen".into(),
        GpuMode::Window => {
            let (w, h) = options.window_size();
            format!("{w}x{h}")
        }
    }
}

struct BenchSetup {
    demo: Demo,
    camera: Camera,
    fixture: Option<edit_fixture::EditFixture>,
    options: GpuOptions,
    start: Instant,
}

pub(super) fn run(options: GpuOptions, origin: DVec3) -> GameResult {
    if options.edit_flow == EditFlow::Pipelined && options.mode != GpuMode::Window {
        return Err(failure("pipelined edit flow requires a real Vulkan window"));
    }
    let generation = Instant::now();
    let world = island::world(DEFAULT_SEED, origin);
    println!(
        "gpu_bench_fixture world_generation_ms={:.3} entities={} island_nonempty_blocks={} island_occupied_voxels={} simulation_time_seconds=0 camera=island_stationary",
        elapsed_ms(generation),
        world.entities.len(),
        world.entities[0].model.occupied_blocks(),
        world.entities[0].model.occupied_voxels()
    );
    let start = Instant::now();
    let demo = Demo::from_island_world(world).map_err(scene_error)?;
    let mut camera = island::camera(demo.logic.origin);
    camera.resize(options.width, options.height);
    let fixture = (options.edit_flow == EditFlow::Pipelined)
        .then(|| {
            edit_fixture::EditFixture::new(
                &camera,
                demo.logic.origin,
                options.edit_workload,
                &demo.logic.entities[0].model,
            )
        })
        .transpose()?;
    print_configuration(&demo);
    let graphics = GraphicsOptions::strict_vulkan().with_optional_timestamp_queries();
    println!(
        "gpu_bench_setup mode={:?} render_size={}x{} present_size={} viewport_mode={} resolve_gpu_pass_scope=full_render_excludes_present_blit frame_wall_and_throughput_include_present_blit_when_scaled=true warmup={} samples={} edits={} timeout_s={:.3} timeout_scope=after_world_generation cpu_wall=acquire_logic_extract_build_prepare_encode_submit_present_excluding_gpu_wait frame_wall=cpu_plus_serial_gpu_completion_and_readback timed_frames_in_flight=1 edit_frames_in_flight_max={} throughput_frames_in_flight_max=2 present_is_scanout=false edit_flow={:?}",
        options.mode,
        options.width,
        options.height,
        logged_present_size(options),
        viewport_mode(options),
        options.warmup,
        options.samples,
        options.edits,
        options.timeout.as_secs_f64(),
        if fixture.is_some() { 2 } else { 1 },
        options.edit_flow,
    );
    let setup = BenchSetup {
        demo,
        camera,
        fixture,
        options,
        start,
    };
    match options.mode {
        GpuMode::Offscreen => {
            let gpu = OffscreenDevice::new_blocking(graphics)?;
            let format = wgpu::TextureFormat::Bgra8UnormSrgb;
            let mut bench = Bench::new(setup, &gpu.device, &gpu.queue, &gpu.adapter_info, format);
            let output = gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("D1 benchmark offscreen resolve output"),
                size: bench.target.size(),
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = output.create_view(&Default::default());
            while !bench.frame(&gpu.device, &gpu.queue, &view, Instant::now(), None::<fn()>)? {}
            Ok(())
        }
        GpuMode::Window => {
            let (width, height) = options.window_size();
            let (configuration, event_loop) = ContextBuilder::new("d1_demo", "isleward")
                .window_mode(
                    WindowMode {
                        resizable: false,
                        ..WindowMode::default()
                    }
                    .dimensions(width as f32, height as f32)
                    .title("Isleward | Vulkan GPU benchmark")
                    .graphics(graphics),
                )
                .build()?;
            let completed = Rc::new(Cell::new(false));
            let completion = Rc::clone(&completed);
            event::run(configuration, event_loop, move |ctx| {
                // WindowMode dimensions are logical; verify the measured swapchain is the
                // requested physical size, even on a compositor with non-unit DPI.
                let size = PhysicalSize::new(width, height);
                // Pin only the benchmark content area, in physical pixels. A window
                // manager may otherwise expand it after the first valid swapchain frames.
                ctx.gfx.window.set_min_inner_size(Some(size));
                ctx.gfx.window.set_max_inner_size(Some(size));
                if ctx.gfx.size != size
                    && let Some(actual) = ctx.gfx.window.request_inner_size(size)
                {
                    ctx.gfx.resize(actual);
                }
                WindowBench {
                    benchmark: Bench::new(
                        setup,
                        &ctx.gfx.device,
                        &ctx.gfx.queue,
                        &ctx.gfx.adapter_info,
                        ctx.gfx.surface_format,
                    ),
                    completion,
                    unavailable_since: None,
                    expected: size,
                }
            })?;
            if completed.get() {
                Ok(())
            } else {
                Err(failure(
                    "window GPU benchmark ended without full stable samples and verified edit",
                ))
            }
        }
    }
}

struct WindowBench {
    benchmark: Bench,
    completion: Rc<Cell<bool>>,
    unavailable_since: Option<Instant>,
    expected: PhysicalSize<u32>,
}

impl WindowBench {
    fn unavailable(&mut self, reason: String) -> GameResult {
        let expected = self.expected;
        let phase = self.benchmark.phase;
        let hint = "use a compatible physical window size (a smaller same-aspect --gpu-present-size preserves render resolution), or use --gpu-offscreen";
        if matches!(phase, Phase::Throughput | Phase::Baseline | Phase::Edit) {
            return Err(failure(format!(
                "Vulkan window surface unavailable during {phase:?}; expected={}x{}: {reason}; {hint}",
                expected.width, expected.height,
            )));
        }
        let since = *self.unavailable_since.get_or_insert_with(|| {
            eprintln!(
                "gpu_bench_surface_wait expected={}x{} cause={reason}",
                expected.width, expected.height
            );
            Instant::now()
        });
        if since.elapsed() >= WINDOW_SURFACE_GRACE {
            return Err(failure(format!(
                "Vulkan window surface unavailable for {:.2}s; expected={}x{}: {reason}; {hint}",
                since.elapsed().as_secs_f64(),
                expected.width,
                expected.height,
            )));
        }
        self.benchmark.reset_stable_window();
        self.benchmark.check_deadline()
    }
}

impl EventHandler for WindowBench {
    fn update(&mut self, _ctx: &mut Context) -> GameResult {
        self.benchmark.check_deadline()
    }

    fn quit_event(&mut self, _ctx: &mut Context) -> Result<bool, BootError> {
        if self.completion.get() {
            Ok(false)
        } else {
            Err(failure(
                "window closed before stable GPU samples and edit verification completed",
            ))
        }
    }

    fn draw(&mut self, ctx: &mut Context) -> GameResult {
        let start = Instant::now();
        self.benchmark.check_deadline()?;
        let window = ctx.gfx.window.inner_size();
        let configured = PhysicalSize::new(ctx.gfx.config.width, ctx.gfx.config.height);
        if configured != self.expected || window != self.expected {
            return self.unavailable(format!(
                "physical window={}x{}, configured swapchain={}x{} (no frame submitted)",
                window.width, window.height, configured.width, configured.height,
            ));
        }
        let frame = match ctx.gfx.acquire_frame() {
            Ok(frame) => frame,
            Err(BootError::Wgpu(
                error @ (WgpuError::SurfaceTimeout | WgpuError::SurfaceOccluded),
            )) => {
                return self.unavailable(format!("Vulkan swapchain acquire failed: {error}"));
            }
            Err(BootError::Wgpu(error @ (WgpuError::SurfaceOutdated | WgpuError::SurfaceLost))) => {
                self.unavailable(format!("Vulkan swapchain acquire failed: {error}"))?;
                ctx.gfx.surface.configure(&ctx.gfx.device, &ctx.gfx.config);
                return Ok(());
            }
            Err(error) => return Err(error),
        };
        let extent = frame.view().texture().size();
        if extent.width != self.expected.width || extent.height != self.expected.height {
            return self.unavailable(format!(
                "acquired swapchain texture={}x{} (frame discarded)",
                extent.width, extent.height,
            ));
        }
        self.unavailable_since = None;
        let view = frame.view().clone();
        if self.benchmark.frame(
            &ctx.gfx.device,
            &ctx.gfx.queue,
            &view,
            start,
            Some(|| frame.present()),
        )? {
            self.completion.set(true);
            ctx.request_quit();
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Settle,
    Throughput,
    Baseline,
    Edit,
    Complete,
}

#[derive(Default)]
struct Samples {
    cpu_wall_ms: Vec<f64>,
    frame_wall_ms: Vec<f64>,
    scene_gpu_ms: Vec<f64>,
    resolve_gpu_ms: Vec<f64>,
    pass_ticks: Vec<(u64, [u64; 4])>,
    cpu_stages: CpuStages,
}

#[derive(Default)]
struct CpuStages {
    acquire_and_view_ms: Vec<f64>,
    logic_ms: Vec<f64>,
    extract_ms: Vec<f64>,
    update_builds_ms: Vec<f64>,
    prepare_ms: Vec<f64>,
    encode_ms: Vec<f64>,
    submit_ms: Vec<f64>,
    after_submit_ms: Vec<f64>,
    present_ms: Vec<f64>,
}

#[derive(Default)]
struct Memory {
    active: u64,
    building: u64,
    retired: u64,
    arena: u64,
    gpu_uniforms: u64,
    cpu_geometry: u64,
    geometry_upload: u64,
    uniform_upload: u64,
    rss: Option<u64>,
}

struct Edit {
    revision: u64,
    previous_revision: u64,
    material: u8,
    previous_material: u8,
    requested: Instant,
    accepted: Instant,
    published: Instant,
    target_cells: usize,
    request_frame: u64,
    old_draw_frames: u64,
}

#[derive(Default)]
struct EditSamples {
    logic_ms: Vec<f64>,
    cpu_publish_ms: Vec<f64>,
    gpu_ready_ms: Vec<f64>,
    gpu_submit_ms: Vec<f64>,
    gpu_completed_ms: Vec<f64>,
    present_call_ms: Vec<f64>,
    present_return_ms: Vec<f64>,
    frames_to_new_draw: Vec<f64>,
}

struct Bench {
    demo: Demo,
    options: GpuOptions,
    start: Instant,
    last_progress: Instant,
    camera: Camera,
    target: GBuffer,
    renderer: SceneRenderer,
    resolve: Resolve,
    scale_blit: Option<scale::ScaleBlit>,
    times: Option<PassTimes>,
    pixel: Pixel,
    phase: Phase,
    warmup: u32,
    samples: Samples,
    throughput: throughput::ThroughputWindow,
    frames: u64,
    present_calls: u64,
    stable_resets: u64,
    first_resident_ms: Option<f64>,
    high: Memory,
    geometry_upload_bytes: u64,
    uniform_upload_bytes: u64,
    verified_surface: Option<(u64, u8)>,
    stable_residency: Option<ResidencyStats>,
    edit: Option<Edit>,
    edit_samples: EditSamples,
    last_edit_draw: Option<(Option<u64>, bool)>,
    edit_flow: Option<edit_flow::PipelinedEditWindow>,
}

impl Bench {
    fn new(
        setup: BenchSetup,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        adapter: &wgpu::AdapterInfo,
        format: wgpu::TextureFormat,
    ) -> Self {
        let BenchSetup {
            demo,
            camera,
            fixture,
            options,
            start,
        } = setup;
        let target = GBuffer::new(device, options.width, options.height);
        let resolve_format = if options.scales_for_present() {
            wgpu::TextureFormat::Bgra8UnormSrgb
        } else {
            format
        };
        let resolve = Resolve::new(device, resolve_format, &target);
        let scale_blit = options
            .scales_for_present()
            .then(|| scale::ScaleBlit::new(device, target.size(), resolve_format, format));
        let renderer = SceneRenderer::new(device);
        let times = fixture
            .is_none()
            .then(|| PassTimes::new(device, queue))
            .flatten();
        println!(
            "gpu_bench_device adapter={adapter:?} output_format={format:?} render_resolve_format={resolve_format:?} gpu_pass_timestamps={} present_mode={}",
            if fixture.is_some() {
                "disabled_pipelined"
            } else if times.is_some() {
                "supported"
            } else {
                "unavailable"
            },
            if options.mode == GpuMode::Offscreen {
                "none"
            } else {
                "fifo"
            }
        );
        Self {
            demo,
            options,
            start,
            last_progress: start,
            camera,
            target,
            renderer,
            resolve,
            scale_blit,
            times,
            pixel: Pixel::new(device),
            phase: Phase::Settle,
            warmup: 0,
            samples: Samples::default(),
            throughput: Default::default(),
            frames: 0,
            present_calls: 0,
            stable_resets: 0,
            first_resident_ms: None,
            high: Memory {
                rss: resident_bytes(),
                ..Memory::default()
            },
            geometry_upload_bytes: 0,
            uniform_upload_bytes: 0,
            verified_surface: None,
            stable_residency: None,
            edit: None,
            edit_samples: EditSamples::default(),
            last_edit_draw: None,
            edit_flow: fixture.map(|fixture| {
                edit_flow::PipelinedEditWindow::new(device, fixture, options, start)
            }),
        }
    }

    fn check_deadline(&self) -> GameResult {
        if self.start.elapsed() >= self.options.timeout {
            return Err(failure(format!(
                "GPU benchmark timeout after {:.3} ms; phase={:?} submitted_frames={} stable_samples={} warmup_frames={} first_resident_ms={:?} edits_verified={} logic_edit_revision={:?} last_edit_draw={:?} gpu_stats={:?} cpu_diagnostics={:?}",
                elapsed_ms(self.start),
                self.phase,
                self.frames,
                self.samples.cpu_wall_ms.len(),
                self.warmup,
                self.first_resident_ms,
                self.edit_flow.as_ref().map_or(
                    self.edit_samples.logic_ms.len(),
                    edit_flow::PipelinedEditWindow::verified_edits
                ),
                self.edit.as_ref().map(|edit| edit.revision),
                self.last_edit_draw,
                self.renderer.stats(),
                self.demo.diagnostics(),
            )));
        }
        Ok(())
    }

    fn reset_stable_window(&mut self) {
        if self.warmup > 0 || !self.samples.cpu_wall_ms.is_empty() {
            self.stable_resets += 1;
            self.warmup = 0;
            self.samples = Samples::default();
        }
        self.phase = Phase::Settle;
    }

    fn frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        output: &wgpu::TextureView,
        frame_start: Instant,
        present: Option<impl FnOnce()>,
    ) -> Result<bool, BootError> {
        let entered = Instant::now();
        self.check_deadline()?;
        let island = self.demo.handles[0];
        let cell = CellCoord::containing(PROBE_VOXEL);
        let pipeline_frame =
            self.edit_flow.is_some() && matches!(self.phase, Phase::Baseline | Phase::Edit);
        let frame_number = self.frames + 1;
        if pipeline_frame {
            let flow = self.edit_flow.as_mut().expect("pipeline mode");
            flow.begin_frame(device, &mut self.demo, frame_number)?;
        } else if self.phase == Phase::Edit && self.edit.is_none() {
            self.apply_edit(cell)?;
        }

        // Same scheduled logic and deferred CPU publication as the interactive host; time
        // is fixed to retain identical aircraft poses, view and visibility for every sample.
        let stage_logic = Instant::now();
        island::evaluate_scheduled(&mut self.demo.logic, &self.demo.tasks.executor(), 0.0)
            .map_err(|error| scene_error(VoxelSceneError::TaskFailed(error)))?;
        let stage_extract = Instant::now();
        let requests = self
            .demo
            .extract_with_camera(Some(&self.camera))
            .map_err(scene_error)?;
        let stage_builds = Instant::now();
        self.demo
            .update_builds(&requests, Some(&self.camera), BuildDeadline::Deferred)
            .map_err(scene_error)?;
        let projection = self
            .camera
            .view_projection()
            .expect("validated benchmark viewport");
        let stage_prepare = Instant::now();
        self.renderer
            .prepare(
                device,
                queue,
                &self.demo.render,
                &self.demo.handles,
                self.camera.position,
                projection,
            )
            .map_err(scene_error)?;
        // Earliest host observation of the revision selected by this frame's prepare;
        // distinct from submitting commands for that revision or completing them on GPU.
        let prepared = Instant::now();
        let edit_draw = if pipeline_frame {
            Some(
                self.edit_flow
                    .as_mut()
                    .expect("pipeline mode")
                    .observe_draw(&self.demo, &self.renderer, frame_number)?,
            )
        } else {
            None
        };

        let residency = self.renderer.stats();
        let mut cpu_cells = 0;
        let mut cpu_geometry_bytes = 0;
        for &handle in &self.demo.handles {
            let instance = self
                .demo
                .render
                .instances
                .get(handle)
                .map_err(VoxelSceneError::from)
                .map_err(scene_error)?;
            if let Some(geometry) = instance.geometry.and_then(|g| self.demo.render.geometry(g)) {
                cpu_cells += geometry.cells.len();
                cpu_geometry_bytes += geometry.cells.owned_capacity_bytes() as u64;
            }
        }
        self.high.active = self.high.active.max(residency.active_bytes);
        self.high.building = self.high.building.max(residency.building_bytes);
        self.high.retired = self.high.retired.max(residency.retired_bytes);
        self.high.arena = self.high.arena.max(residency.arena_bytes);
        self.high.gpu_uniforms = self.high.gpu_uniforms.max(residency.resident_uniform_bytes);
        self.high.cpu_geometry = self.high.cpu_geometry.max(cpu_geometry_bytes);
        self.high.geometry_upload = self
            .high
            .geometry_upload
            .max(residency.uploaded_bytes_this_frame);
        self.high.uniform_upload = self
            .high
            .uniform_upload
            .max(residency.uniform_bytes_this_frame);
        self.geometry_upload_bytes += residency.uploaded_bytes_this_frame;
        self.uniform_upload_bytes += residency.uniform_bytes_this_frame;
        let (draw_revision, cell_drawn) = if self.edit_flow.is_none() {
            (
                self.renderer.active_cell_revision(island, cell),
                self.renderer.cell_is_visible(island, cell),
            )
        } else {
            (None, false)
        };
        if pipeline_frame && residency.blocked_entities != 0 {
            return Err(failure(format!(
                "edit frame {frame_number}: GPU residency blocked: {:?}",
                self.renderer.last_block(island),
            )));
        }
        let target_cells_settled = if let Some(flow) = &self.edit_flow {
            if self.phase == Phase::Edit {
                false // Publication and visibility are independently checked per edit-frame below.
            } else {
                flow.targets_settled(&self.demo, &self.renderer)?
            }
        } else {
            cell_drawn && draw_revision.is_some() && self.cpu_cell_revision(cell)? == draw_revision
        };
        let settled = self.demo.is_converged()
            && cpu_cells > 0
            && residency.active_cells == cpu_cells
            && residency.pending_entities == 0
            && residency.blocked_entities == 0
            && residency.building_bytes == 0
            && residency.uploaded_bytes_this_frame == 0
            && residency.visible_cells > 0
            && target_cells_settled;
        if !settled {
            match self.phase {
                Phase::Throughput | Phase::Baseline => {
                    return Err(failure(
                        "CPU/GPU residency was lost during throughput or baseline verification",
                    ));
                }
                Phase::Edit => {}
                _ => self.reset_stable_window(),
            }
        }
        let sample = self.edit_flow.is_none()
            && settled
            && self.phase == Phase::Settle
            && self.warmup >= self.options.warmup;
        let timings = self
            .times
            .as_ref()
            .filter(|_| settled && self.phase == Phase::Settle);
        let probe = !pipeline_frame && matches!(self.phase, Phase::Baseline | Phase::Edit);
        let stage_encode = Instant::now();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("D1 Vulkan benchmark frame"),
        });
        self.renderer.draw_timed(
            &mut encoder,
            &self.target,
            timings.map(|timings| timings.writes(0)),
        );
        self.resolve.draw_timed(
            &mut encoder,
            self.scale_blit
                .as_ref()
                .map_or(output, |blit| &blit.resolve_target),
            timings.map(|timings| timings.writes(2)),
        );
        if let Some(blit) = &self.scale_blit {
            blit.draw(&mut encoder, output);
        }
        let probe_pixel = if probe {
            let pixel = self.probe_pixel()?;
            self.pixel
                .encode_readback(&mut encoder, &self.target, pixel);
            Some(pixel)
        } else {
            None
        };
        if let Some(flow) = self.edit_flow.as_ref().filter(|_| pipeline_frame) {
            flow.encode_readback(&mut encoder, &self.target)?;
        }
        let commands = encoder.finish();
        let stage_submit = Instant::now();
        let submission = queue.submit([commands]);
        let submitted = Instant::now();
        let submission =
            submission.ok_or_else(|| failure("GPU benchmark frame submission failed"))?;
        self.renderer.after_submit(queue);
        let submit_callback_registered = Instant::now();
        let presented = present.map(|present| {
            let call_start = Instant::now();
            present();
            let returned = Instant::now();
            self.present_calls += 1;
            (call_start, returned)
        });
        self.frames = frame_number;
        let cpu_wall = frame_start.elapsed();
        let cpu_ms = cpu_wall.as_secs_f64() * 1000.0;
        if self.phase == Phase::Throughput {
            let throughput_done = self.throughput.record(
                device,
                submission,
                throughput::FrameSample {
                    start: frame_start,
                    cpu_wall,
                    raw_frame_number: self.edit_flow.is_some().then_some(frame_number),
                },
                self.options.samples,
                self.options.timeout.saturating_sub(self.start.elapsed()),
            )?;
            self.check_deadline()?;
            if throughput_done {
                self.phase = Phase::Baseline;
            }
            return Ok(false);
        }
        if let Some(draw) = edit_draw {
            let done = self.edit_flow.as_mut().expect("pipeline mode").record(
                device,
                submission,
                draw,
                edit_flow::FrameTimings {
                    start: frame_start,
                    entered,
                    logic: stage_logic,
                    extract: stage_extract,
                    builds: stage_builds,
                    prepare: stage_prepare,
                    prepare_end: prepared,
                    encode: stage_encode,
                    submit_call: stage_submit,
                    submitted,
                    after_submit: submit_callback_registered,
                    presented,
                },
                residency,
                cpu_geometry_bytes,
            )?;
            if self.phase == Phase::Baseline {
                self.stable_residency = Some(residency);
                self.phase = Phase::Edit;
            }
            self.check_deadline()?;
            if done {
                let wall_ms = elapsed_ms(self.start);
                let flow = self.edit_flow.as_ref().expect("pipeline mode");
                let edits = flow.verified_edits();
                if let Some(rss) = resident_bytes() {
                    self.high.rss = Some(self.high.rss.unwrap_or(0).max(rss));
                }
                self.throughput.report_raw(self.start);
                flow.report();
                self.phase = Phase::Complete;
                self.report(residency, edits, Some(wall_ms));
            }
            return Ok(done);
        }
        let map_pixel = probe.then(|| self.pixel.map());
        readback::wait(
            device,
            submission,
            self.options.timeout.saturating_sub(self.start.elapsed()),
        )?;
        let completed = Instant::now();
        let gpu_sample = timings
            .map(|timings| {
                timings.collect_after_completion(
                    device,
                    queue,
                    self.options.timeout.saturating_sub(self.start.elapsed()),
                )
            })
            .transpose()?;
        let material = map_pixel
            .map(|mapped| self.pixel.material(mapped))
            .transpose()?;
        let frame_ms = elapsed_ms(frame_start);
        self.check_deadline()?;

        if settled && self.first_resident_ms.is_none() {
            self.first_resident_ms = Some(elapsed_ms(self.start));
            println!(
                "gpu_bench_resident status=observed frame={frame_number} wall_ms={:.3} cpu_published_cells={cpu_cells} gpu_visible_cells={}",
                self.first_resident_ms.unwrap(),
                residency.visible_cells
            );
        }
        if self.phase == Phase::Settle && settled {
            if sample {
                self.samples.cpu_wall_ms.push(cpu_ms);
                self.samples.frame_wall_ms.push(frame_ms);
                // Same frames as cpu_wall_ms; each interval includes wall time in the
                // named API/stage and a clock read. Encoding includes timestamp writes,
                // not the post-completion resolve/copy or map wait. Gaps and observation are not
                // allocated to these stages, and marginal percentiles do not add up.
                let stages = &mut self.samples.cpu_stages;
                stages
                    .logic_ms
                    .push(duration_ms(stage_extract, stage_logic));
                stages
                    .extract_ms
                    .push(duration_ms(stage_builds, stage_extract));
                stages
                    .update_builds_ms
                    .push(duration_ms(stage_prepare, stage_builds));
                stages.prepare_ms.push(duration_ms(prepared, stage_prepare));
                stages
                    .encode_ms
                    .push(duration_ms(stage_submit, stage_encode));
                stages.submit_ms.push(duration_ms(submitted, stage_submit));
                stages
                    .after_submit_ms
                    .push(duration_ms(submit_callback_registered, submitted));
                if let Some((call, returned)) = presented {
                    stages
                        .acquire_and_view_ms
                        .push(duration_ms(entered, frame_start));
                    stages.present_ms.push(duration_ms(returned, call));
                }
                if let Some(sample) = gpu_sample {
                    self.samples.scene_gpu_ms.push(sample.ms[0]);
                    self.samples.resolve_gpu_ms.push(sample.ms[1]);
                    self.samples.pass_ticks.push((frame_number, sample.ticks));
                }
                if self.samples.cpu_wall_ms.len() == self.options.samples as usize {
                    self.phase = Phase::Throughput;
                }
            } else {
                self.warmup += 1;
                if self.edit_flow.is_some() && self.warmup >= self.options.warmup {
                    self.phase = Phase::Throughput;
                }
            }
        } else if self.phase == Phase::Baseline {
            if material != Some(BASE_MATERIAL) {
                return Err(failure(format!(
                    "GPU baseline readback wrong material at {probe_pixel:?}: expected {BASE_MATERIAL}, got {material:?}"
                )));
            }
            self.validate_original_patch()?;
            self.verified_surface = draw_revision.map(|revision| (revision, BASE_MATERIAL));
            self.stable_residency = Some(residency);
            self.phase = Phase::Edit;
            println!(
                "gpu_edit_baseline frame={frame_number} cell={cell:?} pixel={probe_pixel:?} drawn_revision={draw_revision:?} material={BASE_MATERIAL} gpu_completed=true"
            );
        } else if self.phase == Phase::Edit {
            let edit = self.edit.as_mut().expect("edit phase applied before frame");
            self.last_edit_draw = Some((draw_revision, cell_drawn));
            if cell_drawn && draw_revision == Some(edit.revision) {
                if material != Some(edit.material) {
                    return Err(failure(format!(
                        "GPU submitted edited revision {} but framebuffer material at {probe_pixel:?} was {material:?}, expected {}",
                        edit.revision, edit.material,
                    )));
                }
                let logic_ms = duration_ms(edit.accepted, edit.requested);
                let cpu_publish_ms = duration_ms(edit.published, edit.requested);
                let gpu_ready_ms = duration_ms(prepared, edit.requested);
                let gpu_submit_ms = duration_ms(submitted, edit.requested);
                let gpu_completed_ms = duration_ms(completed, edit.requested);
                let frames_to_new_draw = frame_number - edit.request_frame;
                let samples = &mut self.edit_samples;
                samples.logic_ms.push(logic_ms);
                samples.cpu_publish_ms.push(cpu_publish_ms);
                samples.gpu_ready_ms.push(gpu_ready_ms);
                samples.gpu_submit_ms.push(gpu_submit_ms);
                samples.gpu_completed_ms.push(gpu_completed_ms);
                samples.frames_to_new_draw.push(frames_to_new_draw as f64);
                if let Some((call, returned)) = presented {
                    samples
                        .present_call_ms
                        .push(duration_ms(call, edit.requested));
                    samples
                        .present_return_ms
                        .push(duration_ms(returned, edit.requested));
                }
                println!(
                    "gpu_edit_verified edit={} request_frame={} draw_frame={frame_number} frames_to_new_draw={frames_to_new_draw} preserved_old_draw_frames={} old_revision={} logic_accepted_revision={} cpu_published_revision={} gpu_drawn_revision={} cpu_target_cells={} old_material={} gpu_material={} pixel={probe_pixel:?} edit_to_logic_accept_ms={logic_ms:.3} edit_to_cpu_publish_ms={cpu_publish_ms:.3} edit_to_gpu_ready_observed_ms={gpu_ready_ms:.3} edit_to_gpu_submit_ms={gpu_submit_ms:.3} edit_to_gpu_completed_observed_ms={gpu_completed_ms:.3} edit_to_present_call_ms={} edit_to_present_return_ms={} present_is_scanout=false",
                    samples.logic_ms.len(),
                    edit.request_frame,
                    edit.old_draw_frames,
                    edit.previous_revision,
                    edit.revision,
                    edit.revision,
                    edit.revision,
                    edit.target_cells,
                    edit.previous_material,
                    edit.material,
                    optional_ms(presented.map(|(call, _)| duration_ms(call, edit.requested))),
                    optional_ms(
                        presented.map(|(_, returned)| duration_ms(returned, edit.requested))
                    ),
                );
                self.verified_surface = Some((edit.revision, edit.material));
                self.edit = None;
                if samples.logic_ms.len() == self.options.edits as usize {
                    self.phase = Phase::Complete;
                }
            } else if !cell_drawn
                || draw_revision != Some(edit.previous_revision)
                || material != Some(edit.previous_material)
            {
                return Err(failure(format!(
                    "edited surface lost its last verified drawable revision before replacement: revision={draw_revision:?}, drawn={cell_drawn}, material={material:?}"
                )));
            } else {
                edit.old_draw_frames += 1;
            }
        }

        if self.last_progress.elapsed().as_secs_f64() >= 1.0 || self.phase == Phase::Complete {
            self.last_progress = Instant::now();
            if let Some(rss) = resident_bytes() {
                self.high.rss = Some(self.high.rss.unwrap_or(0).max(rss));
            }
            println!(
                "gpu_bench_progress phase={:?} age_ms={:.3} frames={} warmup={} samples={} cpu_converged={} cpu_published_cells={cpu_cells} cpu_geometry_bytes={cpu_geometry_bytes} gpu_stats={residency:?}",
                self.phase,
                elapsed_ms(self.start),
                self.frames,
                self.warmup,
                self.samples.cpu_wall_ms.len(),
                self.demo.is_converged()
            );
        }
        self.check_deadline()?;
        if self.phase == Phase::Complete {
            self.report(residency, self.edit_samples.logic_ms.len(), None);
        }
        Ok(self.phase == Phase::Complete)
    }

    fn cpu_cell_revision(&self, cell: CellCoord) -> Result<Option<u64>, BootError> {
        cpu_cell_revision(&self.demo, cell)
    }

    fn validate_original_patch(&self) -> GameResult {
        let model = &self.demo.logic.entities[0].model;
        let original = Symbol::new(1, BASE_MATERIAL);
        for y in PATCH_MIN.y..=PATCH_MAX.y {
            for x in PATCH_MIN.x..=PATCH_MAX.x {
                if model.symbol_at(IVec3::new(x, y, PATCH_MIN.z)) != original
                    || model.symbol_at(IVec3::new(x, y, PATCH_MIN.z + 1)) != Symbol::AIR
                {
                    return Err(failure(
                        "GPU benchmark patch no longer identifies the original exposed runway",
                    ));
                }
            }
        }
        Ok(())
    }

    fn apply_edit(&mut self, cell: CellCoord) -> GameResult {
        let (previous_revision, previous_material) = self
            .verified_surface
            .ok_or_else(|| failure("GPU benchmark edit requires a verified baseline"))?;
        let material = if previous_material == BASE_MATERIAL {
            EDIT_MATERIAL
        } else {
            BASE_MATERIAL
        };
        let model = &mut self.demo.logic.entities[0].model;
        let before = model.version();
        if model.symbol_at(PROBE_VOXEL) != Symbol::new(1, previous_material) {
            return Err(failure(
                "GPU benchmark edit's logic material does not match the verified surface",
            ));
        }
        let replacement = Symbol::new(1, material);
        let requested = Instant::now();
        let mut edit = model.begin_edit();
        edit.fill(PATCH_MIN, PATCH_MAX, replacement)
            .map_err(|error| failure(format!("GPU benchmark edit rejected: {error:?}")))?;
        edit.publish();
        let accepted = Instant::now();
        let revision = model.version();
        if revision == before || model.symbol_at(PATCH_MIN) != replacement {
            return Err(failure(
                "GPU benchmark logic edit did not change the model version and material",
            ));
        }
        // Same-frame host edit route, not a mutation of renderer internals or a synthetic upload.
        let publication = self
            .demo
            .apply_edit(self.demo.handles[0], before)
            .map_err(scene_error)?;
        let published = Instant::now();
        if publication.revision != revision
            || !publication.cells.contains(&cell)
            || self.cpu_cell_revision(cell)? != Some(revision)
        {
            return Err(failure(
                "GPU benchmark edit did not publish the target CPU cell revision",
            ));
        }
        self.edit = Some(Edit {
            revision,
            previous_revision,
            material,
            previous_material,
            requested,
            accepted,
            published,
            target_cells: publication.cells.len(),
            request_frame: self.frames + 1,
            old_draw_frames: 0,
        });
        Ok(())
    }

    fn probe_pixel(&self) -> Result<[u32; 2], BootError> {
        let top_center = (PROBE_VOXEL.as_dvec3() + DVec3::new(0.5, 0.5, 1.0)) * METERS_PER_VOXEL;
        let projection = self
            .camera
            .view_projection()
            .expect("validated benchmark viewport");
        let clip =
            projection * (self.demo.logic.origin - self.camera.position + top_center).extend(1.0);
        let ndc = clip.truncate() / clip.w;
        if clip.w <= 0.0
            || ndc.x.abs() >= 1.0
            || ndc.y.abs() >= 1.0
            || !(0.0..=1.0).contains(&ndc.z)
        {
            return Err(failure(format!(
                "GPU benchmark runway patch probe outside view: {ndc:?}"
            )));
        }
        Ok([
            ((ndc.x + 1.0) * 0.5 * f64::from(self.options.width)) as u32,
            ((1.0 - ndc.y) * 0.5 * f64::from(self.options.height)) as u32,
        ])
    }

    fn report(
        &self,
        last_residency: ResidencyStats,
        edits_verified: usize,
        measured_wall_ms: Option<f64>,
    ) {
        if self.edit_flow.is_none() {
            print_distribution("cpu_wall_ms", &self.samples.cpu_wall_ms);
            let stages = &self.samples.cpu_stages;
            for (label, values) in [
                ("cpu_logic_ms", &stages.logic_ms),
                ("cpu_extract_ms", &stages.extract_ms),
                (
                    "cpu_update_builds_and_projection_ms",
                    &stages.update_builds_ms,
                ),
                ("cpu_renderer_prepare_ms", &stages.prepare_ms),
                (
                    "cpu_encode_scene_resolve_optional_blit_and_timestamps_ms",
                    &stages.encode_ms,
                ),
                ("cpu_queue_submit_ms", &stages.submit_ms),
                ("cpu_renderer_after_submit_ms", &stages.after_submit_ms),
            ] {
                print_distribution(label, values);
            }
            if self.options.mode == GpuMode::Window {
                print_distribution(
                    "cpu_surface_acquire_and_view_ms",
                    &stages.acquire_and_view_ms,
                );
                print_distribution("cpu_window_present_ms", &stages.present_ms);
            }
            print_distribution("serialized_frame_wall_ms", &self.samples.frame_wall_ms);
            print_distribution("scene_gpu_pass_ms", &self.samples.scene_gpu_ms);
            print_distribution("resolve_gpu_pass_ms", &self.samples.resolve_gpu_ms);
            if let Some(timings) = &self.times {
                println!(
                    "gpu_query_clock period_ns={} resolve_protocol=separate_submission_after_producer_completion",
                    timings.period_ns()
                );
                for (frame, [a, b, c, d]) in &self.samples.pass_ticks {
                    println!(
                        "gpu_query_sample frame={frame} scene_begin={a} scene_end={b} resolve_begin={c} resolve_end={d}"
                    );
                }
            }
            let edits = &self.edit_samples;
            for (label, values) in [
                ("edit_to_logic_accept_ms", &edits.logic_ms),
                ("edit_to_cpu_publish_ms", &edits.cpu_publish_ms),
                ("edit_to_gpu_ready_observed_ms", &edits.gpu_ready_ms),
                ("edit_to_gpu_submit_ms", &edits.gpu_submit_ms),
                ("edit_to_gpu_completed_observed_ms", &edits.gpu_completed_ms),
                ("edit_frames_to_new_draw", &edits.frames_to_new_draw),
            ] {
                print_distribution(label, values);
            }
            if self.options.mode == GpuMode::Window {
                print_distribution("edit_to_present_call_ms", &edits.present_call_ms);
                print_distribution("edit_to_present_return_ms", &edits.present_return_ms);
            } else {
                println!("gpu_bench_present status=not_applicable_offscreen present_calls=0");
            }
        }
        println!(
            "gpu_bench_residency steady={:?} last={last_residency:?}",
            self.stable_residency.unwrap()
        );
        println!(
            "gpu_bench_memory scope=post_prepare_sampled_geometry_and_uniforms_not_driver_vram excludes_render_attachments=true gpu_active_bytes_high_water={} gpu_building_bytes_high_water={} gpu_retired_bytes_high_water={} gpu_arena_bytes_high_water={} gpu_resident_uniform_bytes_high_water={} cpu_geometry_bytes_sampled_high_water={} geometry_upload_bytes_total={} geometry_upload_bytes_frame_peak={} uniform_upload_bytes_total={} uniform_upload_bytes_frame_peak={} process_rss_bytes_sampled_high_water={:?}",
            self.high.active,
            self.high.building,
            self.high.retired,
            self.high.arena,
            self.high.gpu_uniforms,
            self.high.cpu_geometry,
            self.geometry_upload_bytes,
            self.high.geometry_upload,
            self.uniform_upload_bytes,
            self.high.uniform_upload,
            self.high.rss
        );
        println!(
            "gpu_bench_result=passed mode={:?} render_size={}x{} present_size={} viewport_mode={} resolve_gpu_pass_scope=full_render_excludes_present_blit frame_wall_and_throughput_include_present_blit_when_scaled=true wall_ms={:.3} stable_resets={} stable_samples={} throughput_samples={} frames={} present_calls={} present_is_scanout=false edit_pixel_verified=true edits_verified={}",
            self.options.mode,
            self.options.width,
            self.options.height,
            logged_present_size(self.options),
            viewport_mode(self.options),
            measured_wall_ms.unwrap_or_else(|| elapsed_ms(self.start)),
            self.stable_resets,
            self.samples.cpu_wall_ms.len(),
            self.options.samples,
            self.frames,
            self.present_calls,
            edits_verified,
        );
    }
}

fn cpu_cell_revision(demo: &Demo, cell: CellCoord) -> Result<Option<u64>, BootError> {
    let instance = demo
        .render
        .instances
        .get(demo.handles[0])
        .map_err(VoxelSceneError::from)
        .map_err(scene_error)?;
    Ok(instance
        .geometry
        .and_then(|handle| demo.render.geometry(handle))
        .and_then(|geometry| geometry.cells.lookup(cell))
        .map(|artifact| artifact.identity().revision))
}

fn elapsed_ms(from: Instant) -> f64 {
    duration_ms(Instant::now(), from)
}

fn duration_ms(to: Instant, from: Instant) -> f64 {
    to.duration_since(from).as_secs_f64() * 1000.0
}

fn optional_ms(value: Option<f64>) -> String {
    value.map_or_else(
        || "not_applicable_offscreen".into(),
        |ms| format!("{ms:.3}"),
    )
}

fn print_distribution(label: &str, values: &[f64]) {
    if values.is_empty() {
        println!("gpu_bench_distribution metric={label} value=unavailable");
        return;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let percentile = |percent: usize| sorted[(sorted.len() * percent).div_ceil(100) - 1];
    println!(
        "gpu_bench_distribution metric={label} count={} min={:.3} p50={:.3} p95={:.3} p99={:.3} max={:.3}",
        sorted.len(),
        sorted[0],
        percentile(50),
        percentile(95),
        percentile(99),
        sorted[sorted.len() - 1]
    );
}

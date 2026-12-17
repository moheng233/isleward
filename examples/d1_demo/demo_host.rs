use std::{
    path::Path,
    time::{Duration, Instant},
};

use bootstarp_render::error::WgpuError;
use bootstarp_render::winit::{
    event::{KeyEvent, MouseButton},
    keyboard::{KeyCode, PhysicalKey},
    window::CursorGrabMode,
};
use bootstarp_render::{
    BootError, Context, ContextBuilder, EventHandler, GameResult, WindowMode, event,
};
use bootstarp_tasks::TaskScheduler;
use glam::DVec3;
use voxel_render::gpu::{
    AntiAliasing, VoxelView,
    compiled::{GpuScene, SceneEntity, SceneStats},
};

use crate::demo::{Camera, DEFAULT_SEED, DemoWorld, TICK_SECONDS, island};

mod blit;
mod gpu_replay;
mod gs0;
mod gs0_evidence;
mod gs0_timing;
mod options;
use blit::SurfaceBlit;
use capture::{CaptureTarget, FrameReadbacks};
use gpu_replay::CompilePrepareSample;
use isleward::demo_host::{capture, overlay};
use options::RunOptions;

const ISLAND_CAPTURE: &str = "island.ppm";

pub fn run(arguments: impl Iterator<Item = String>) -> GameResult {
    bootstarp_render::profile::start();
    let options = RunOptions::parse(arguments)?;
    if options.help {
        println!("{}", options::HELP);
        return Ok(());
    }
    let origin = if options.far_origin {
        DVec3::new(1e9, -1e9, 1e9)
    } else {
        DVec3::ZERO
    };
    if options.gs0 {
        return gpu_replay::run(options, origin);
    }
    println!(
        "D1 seed={DEFAULT_SEED} origin_meters={:?} build={} replay={}",
        origin.to_array(),
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        },
        options.replay
    );
    println!(
        "scene=floating_island island_envelope_meters=512x384x15 aircraft=4 camera_speed_mps={}",
        island::CRUISE_SPEED_MPS
    );
    if let Some(directory) = &options.capture_dir {
        std::fs::create_dir_all(directory).map_err(|error| capture_error(directory, error))?;
        let output = directory.join(ISLAND_CAPTURE);
        if output
            .try_exists()
            .map_err(|error| capture_error(&output, error))?
        {
            return Err(capture_error(&output, "output already exists"));
        }
    }
    let world_start = Instant::now();
    let world = island::world(DEFAULT_SEED, origin);
    println!(
        "window_world mesh_compiler=gpu gpu_input={} world_generation_seconds={:.6} entities={} occupied_blocks={} gpu_wave_depth={} gpu_workspace={}",
        options.gpu_input_name(),
        world_start.elapsed().as_secs_f64(),
        world.entities.len(),
        world
            .entities
            .iter()
            .map(|entity| u64::from(entity.model.occupied_blocks()))
            .sum::<u64>(),
        options.gpu_wave_depth,
        options.gpu_workspace_name(),
    );
    let tasks = TaskScheduler::new(Default::default())
        .map_err(|error| BootError::Generic(format!("D1 logic scheduler: {error:?}")))?;
    let (configuration, event_loop) = ContextBuilder::new("d1_demo", "isleward")
        .window_mode(
            WindowMode::default()
                .dimensions(1280.0, 800.0)
                .title("Isleward | airborne archipelago"),
        )
        .build()?;
    event::run(configuration, event_loop, move |ctx| {
        DemoHost::new(ctx, world, tasks, options, world_start)
    })
}

fn capture_error(path: &Path, error: impl std::fmt::Display) -> BootError {
    BootError::Generic(format!("D1 capture {}: {error}", path.display()))
}

fn gpu_error(error: impl std::fmt::Debug) -> BootError {
    BootError::Generic(format!("D1 GPU scene: {error:?}"))
}

struct IslandCapture {
    view: VoxelView,
    output: CaptureTarget,
    blit: SurfaceBlit,
}

impl IslandCapture {
    fn new(
        device: &wgpu::Device,
        surface_format: wgpu::TextureFormat,
        aa: AntiAliasing,
    ) -> GameResult<Self> {
        let view =
            VoxelView::new_with_aa(device, capture::FORMAT, capture::WIDTH, capture::HEIGHT, aa);
        let output = CaptureTarget::new(device);
        let blit = SurfaceBlit::new(device, &output, surface_format)
            .map_err(|error| BootError::Generic(format!("D1 capture blit: {error}")))?;
        Ok(Self { view, output, blit })
    }
}

struct DemoHost {
    world: DemoWorld,
    tasks: TaskScheduler,
    // The window factory is infallible; initialize in draw to return GPU failures.
    renderer: Option<GpuScene>,
    before_latest_prepare: SceneStats,
    gpu_track: bootstarp_render::profile::GpuTrack,
    target: VoxelView,
    camera: Camera,
    options: RunOptions,
    world_start: Instant,
    ticks: u64,
    frames: u64,
    captured: bool,
    wireframe: bool,
    window_check_step: u8,
    last_progress: Instant,
}

impl DemoHost {
    fn new(
        ctx: &mut Context,
        world: DemoWorld,
        tasks: TaskScheduler,
        options: RunOptions,
        world_start: Instant,
    ) -> Self {
        let size = ctx.gfx.window.inner_size();
        let mut camera = island::camera(world.origin);
        camera.resize(size.width, size.height);
        let target = VoxelView::new_with_aa(
            &ctx.gfx.device,
            ctx.gfx.surface_format,
            size.width.max(1),
            size.height.max(1),
            options.aa,
        );
        println!(
            "GPU {:?} viewport={}x{} features={:?} aa={}",
            ctx.gfx.adapter_info,
            size.width,
            size.height,
            ctx.gfx.device.features(),
            target.anti_aliasing().as_str(),
        );
        Self {
            world,
            tasks,
            renderer: None,
            before_latest_prepare: SceneStats::default(),
            target,
            camera,
            options,
            world_start,
            ticks: 0,
            frames: 0,
            captured: false,
            wireframe: false,
            gpu_track: Default::default(),
            window_check_step: 0,
            last_progress: Instant::now(),
        }
    }
    fn release_mouse(&mut self, ctx: &Context) -> GameResult {
        ctx.gfx.window.set_cursor_grab(CursorGrabMode::None)?;
        ctx.gfx.window.set_cursor_visible(true);
        self.captured = false;
        Ok(())
    }
}

impl EventHandler for DemoHost {
    fn update(&mut self, ctx: &mut Context) -> GameResult {
        if self.options.window_check {
            if self.window_check_step == 0 && self.frames >= 20 {
                self.wireframe = true;
                let _ = ctx.gfx.window.request_inner_size(
                    bootstarp_render::winit::dpi::LogicalSize::new(640.0, 480.0),
                );
                self.window_check_step = 1;
            } else if self.window_check_step == 1 && self.frames >= 40 {
                self.resize_event(ctx, 0.0, 0.0)?;
                assert!(self.camera.view_projection().is_none());
                ctx.gfx.window.set_minimized(true);
                let window = ctx.gfx.window.clone();
                std::thread::spawn(move || {
                    let (_sender, receiver) = std::sync::mpsc::channel::<()>();
                    let _ = receiver.recv_timeout(std::time::Duration::from_millis(500));
                    window.set_minimized(false);
                    let _ = window.request_inner_size(
                        bootstarp_render::winit::dpi::LogicalSize::new(800.0, 600.0),
                    );
                });
                self.window_check_step = 2;
            } else if self.window_check_step == 2 && self.frames >= 60 {
                self.wireframe = false;
                assert!(self.camera.view_projection().is_some());
                assert_eq!(self.target.gbuffer().size().width, self.camera.width);
                assert_eq!(self.target.gbuffer().size().height, self.camera.height);
                println!(
                    "window_check=passed resize_zero_minimize_restore viewport={}x{} scale_factor={}",
                    self.camera.width,
                    self.camera.height,
                    ctx.gfx.window.scale_factor()
                );
                self.window_check_step = 3;
            }
        }
        self.ticks += 1;
        let time = if self.options.replay {
            (self.frames + 1) as f64 * TICK_SECONDS
        } else {
            ctx.time.total.as_secs_f64()
        };
        island::evaluate_scheduled(&mut self.world, &self.tasks.executor(), time)
            .map_err(|error| BootError::Generic(format!("D1 logic: {error:?}")))?;
        if self.options.replay {
            island::replay_camera(&mut self.camera, self.world.origin, time);
        } else if self.captured {
            let down = |key| {
                if ctx.keyboard.is_key_down(key) {
                    1.0
                } else {
                    0.0
                }
            };
            let forward = self.camera.forward();
            let right = forward.cross(DVec3::Z).normalize();
            let direction = forward * (down(KeyCode::KeyW) - down(KeyCode::KeyS))
                + right * (down(KeyCode::KeyD) - down(KeyCode::KeyA))
                + DVec3::Z * (down(KeyCode::Space) - down(KeyCode::ShiftLeft));
            if direction.length_squared() > 0.0 {
                self.camera.position +=
                    direction.normalize() * island::CRUISE_SPEED_MPS * ctx.time.delta.as_secs_f64();
            }
        }
        if self.last_progress.elapsed() >= Duration::from_secs(1)
            && let Some(renderer) = &self.renderer
        {
            let stats = renderer.stats();
            let compile = CompilePrepareSample::new(&self.before_latest_prepare, &stats);
            println!(
                "window_progress ticks={} gpu_scene={stats:?} gpu_wave_depth={} latest_compile_prepare={compile}",
                self.ticks, self.options.gpu_wave_depth,
            );
            self.last_progress = Instant::now();
            ctx.gfx.window.set_title(&format!(
                "Isleward | island + 4 aircraft | GPU entities={} chunks={} time={time:.2}s",
                stats.entities, stats.chunks,
            ));
        }
        Ok(())
    }
    fn draw(&mut self, ctx: &mut Context) -> GameResult {
        let Some(view_projection) = self.camera.view_projection() else {
            return Ok(());
        };
        let gfx = &ctx.gfx;
        let cold = self.renderer.is_none();
        if cold {
            gfx.window
                .set_title("Isleward | compiling island geometry on GPU");
            println!(
                "window_loading mesh_compiler=gpu entities={}",
                self.world.entities.len()
            );
            let start = Instant::now();
            self.renderer = Some(
                GpuScene::with_workspace(
                    &gfx.device,
                    self.options.gpu_input,
                    self.options.gpu_wave_depth,
                    self.options.gpu_workspace,
                )
                .map_err(gpu_error)?,
            );
            println!(
                "window_gpu_setup_seconds={:.6}",
                start.elapsed().as_secs_f64()
            );
        }
        let renderer = self.renderer.as_mut().expect("GPU scene initialized");
        let entities: Vec<_> = self
            .world
            .entities
            .iter()
            .map(|entity| SceneEntity {
                id: entity.identity,
                model: &entity.model,
                pose: entity.pose,
            })
            .collect();
        let view_projection = if self.options.capture_dir.is_some() {
            // Only the capture frame uses the fixed projection. The window's camera,
            // resize state and normal GBuffer retain their actual physical extent.
            let mut camera = self.camera.clone();
            camera.resize(capture::WIDTH, capture::HEIGHT);
            camera
                .view_projection()
                .expect("fixed capture viewport is nonzero")
        } else {
            view_projection
        };
        renderer.set_wireframe(self.wireframe);
        let prepare = |renderer: &mut GpuScene| {
            bootstarp_render::profile_zone!("D1.Prepare");
            renderer
                .prepare(
                    &gfx.device,
                    &gfx.queue,
                    &entities,
                    self.camera.position,
                    view_projection,
                )
                .map_err(gpu_error)
        };
        let before_prepare = renderer.stats();
        if cold {
            let start = Instant::now();
            prepare(renderer)?;
            for entity in &entities {
                let expected = entity.model.version();
                let active = renderer.published_revision(entity.id);
                if active != Some(expected) {
                    return Err(gpu_error(format_args!(
                        "cold build did not publish {:?} version {expected}; active={active:?}",
                        entity.id,
                    )));
                }
            }
            let cold_build_seconds = start.elapsed().as_secs_f64();
            let stats = renderer.stats();
            let compile = CompilePrepareSample::new(&before_prepare, &stats);
            println!(
                "window_cold_build_seconds={cold_build_seconds:.6} gpu_scene={stats:?} gpu_wave_depth={} latest_compile_prepare={compile}",
                self.options.gpu_wave_depth,
            );
            self.before_latest_prepare = before_prepare;
            gfx.window.set_title("Isleward | island + 4 aircraft | GPU");
        }
        // A cold build can be expensive: don't retain a swapchain image during it.
        let frame = match ctx.gfx.acquire_frame() {
            Ok(frame) => frame,
            Err(BootError::Wgpu(WgpuError::SurfaceTimeout | WgpuError::SurfaceOccluded)) => {
                return Ok(());
            }
            Err(BootError::Wgpu(WgpuError::SurfaceOutdated | WgpuError::SurfaceLost)) => {
                ctx.gfx.surface.configure(&ctx.gfx.device, &ctx.gfx.config);
                return Ok(());
            }
            Err(error) => return Err(error),
        };
        // Occluded or otherwise unacquired warm frames must not queue uniforms.
        if !cold {
            prepare(renderer)?;
            self.before_latest_prepare = before_prepare;
        }
        let capture = self
            .options
            .capture_dir
            .as_ref()
            .map(|_| {
                IslandCapture::new(&gfx.device, gfx.surface_format, self.target.anti_aliasing())
            })
            .transpose()?;
        let mut encoder = gfx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("D1 GPU frame"),
            });
        use bootstarp_render::profile::Pass;
        let mut gpu = self.gpu_track.begin(&gfx.device, &gfx.queue, "D1");
        let (target, output) = capture
            .as_ref()
            .map_or((&self.target, frame.view()), |c| (&c.view, c.output.view()));
        target.encode(
            renderer,
            view_projection,
            &gfx.queue,
            &mut encoder,
            output,
            &mut gpu,
            Default::default(),
        );
        if let Some(capture) = &capture {
            capture.blit.encode(
                &mut encoder,
                frame.view(),
                self.camera.width,
                self.camera.height,
                gpu.render(Pass::Blit),
            );
        }
        self.gpu_track.collect(&mut encoder);
        gpu.seal(&mut encoder);
        {
            bootstarp_render::profile_zone!("D1.Submit");
            gfx.queue
                .submit([encoder.finish()])
                .ok_or_else(|| BootError::Generic("D1 frame submission failed".into()))?;
        }
        frame.present();
        if self.frames == 0 {
            println!(
                "window_first_present_seconds={:.6} start=island_world_generation_start endpoint=present_call_return display_scanout=not_measured",
                self.world_start.elapsed().as_secs_f64(),
            );
        }
        self.frames += 1;
        if let (Some(capture), Some(directory)) = (capture, self.options.capture_dir.take()) {
            let output = directory.join(ISLAND_CAPTURE);
            let mut readback = FrameReadbacks::default();
            readback
                .enqueue(&gfx.device, &gfx.queue, &capture.output, output.clone())
                .and_then(|()| readback.finish_sync(&gfx.device))
                .map_err(|error| BootError::Generic(format!("D1 capture: {error}")))?;
            println!(
                "window_capture frame={} path={}",
                self.frames,
                output.display()
            );
        }
        if self
            .options
            .frames
            .is_some_and(|limit| self.frames >= limit)
        {
            if self.options.window_check && self.window_check_step != 3 {
                return Err(BootError::Generic(
                    "window check did not complete; use --frames >= 61".into(),
                ));
            }
            let stats = renderer.stats();
            let compile = CompilePrepareSample::new(&self.before_latest_prepare, &stats);
            println!(
                "window_final mesh_compiler=gpu frames={} gpu_scene={stats:?} gpu_wave_depth={} latest_compile_prepare={compile}",
                self.frames, self.options.gpu_wave_depth,
            );
            ctx.request_quit();
        }
        Ok(())
    }
    fn resize_event(&mut self, ctx: &mut Context, width: f32, height: f32) -> GameResult {
        self.camera.resize(width as u32, height as u32);
        if width > 0.0 && height > 0.0 {
            self.target
                .resize(&ctx.gfx.device, width as u32, height as u32);
        }
        println!(
            "viewport={}x{} suspended={}",
            width,
            height,
            width == 0.0 || height == 0.0
        );
        Ok(())
    }
    fn mouse_button_down_event(
        &mut self,
        ctx: &mut Context,
        button: MouseButton,
        _x: f32,
        _y: f32,
    ) -> GameResult {
        if button == MouseButton::Left && !self.options.replay {
            ctx.gfx
                .window
                .set_cursor_grab(CursorGrabMode::Locked)
                .or_else(|_| ctx.gfx.window.set_cursor_grab(CursorGrabMode::Confined))?;
            ctx.gfx.window.set_cursor_visible(false);
            self.captured = true;
        }
        Ok(())
    }
    fn raw_mouse_motion_event(&mut self, _ctx: &mut Context, dx: f64, dy: f64) -> GameResult {
        if self.captured {
            self.camera.yaw -= dx * 0.002;
            self.camera.pitch = (self.camera.pitch - dy * 0.002).clamp(-1.55, 1.55);
        }
        Ok(())
    }
    fn key_down_event(&mut self, ctx: &mut Context, input: KeyEvent, repeat: bool) -> GameResult {
        if repeat {
            return Ok(());
        }
        match input.physical_key {
            PhysicalKey::Code(KeyCode::Escape) => self.release_mouse(ctx)?,
            PhysicalKey::Code(KeyCode::KeyO) => self.target.ao_enabled = !self.target.ao_enabled,
            PhysicalKey::Code(KeyCode::F6) => {
                let aa = self.target.anti_aliasing().next();
                self.target.set_anti_aliasing(&ctx.gfx.device, aa);
                println!("aa={}", aa.as_str());
            }
            PhysicalKey::Code(KeyCode::KeyL) => {
                self.wireframe = !self.wireframe;
                println!("wireframe={}", self.wireframe);
            }
            PhysicalKey::Code(KeyCode::KeyR) => {
                self.options.replay = !self.options.replay;
                self.release_mouse(ctx)?;
            }
            _ => {}
        }
        Ok(())
    }
    fn focus_event(&mut self, ctx: &mut Context, gained: bool) -> GameResult {
        if !gained {
            ctx.keyboard = Default::default();
            ctx.mouse = Default::default();
            self.release_mouse(ctx)?;
        }
        Ok(())
    }
    fn quit_event(&mut self, ctx: &mut Context) -> GameResult<bool> {
        self.gpu_track.finish(&ctx.gfx.device, &ctx.gfx.queue);
        if let Some(scene) = &self.renderer {
            scene.finish_profile(&ctx.gfx.queue);
        }
        if let Some(directory) = &self.options.capture_dir {
            return Err(capture_error(
                directory,
                "window closed before a frame was captured",
            ));
        }
        Ok(false)
    }
}

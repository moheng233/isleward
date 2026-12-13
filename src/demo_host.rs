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
use voxel_render::{
    gpu::{
        GBuffer,
        compiled::{GpuScene, SceneEntity, SceneStats},
    },
    scene::VoxelSceneError,
};

use crate::demo::{BuildDeadline, Camera, DEFAULT_SEED, Demo, DemoWorld, TICK_SECONDS, island};

fn scene_error(error: VoxelSceneError) -> BootError {
    BootError::Generic(format!("D1 scene: {error:?}"))
}

fn print_configuration(demo: &Demo) {
    let limits = demo.scheduler.limits();
    println!(
        "configuration loading_mode={:?} metadata_hard_budget_bytes={} scheduler_cpu_hard_budgets={limits:?} queue_slot_limit={} result_slot_limit={} phase_soft_budget={:?} host_hard_limits={:?} source_model_lease_bytes=None rss_hard_upper_bound=not_claimed",
        demo.loading_policy(),
        demo.metadata_limit,
        limits.queued,
        limits.result_slots,
        demo.phase_budget,
        demo.host_budget_limits()
    );
}

mod capture;
mod gpu_replay;
mod gs0;
mod gs0_evidence;
mod gs0_stats;
mod gs0_timing;
mod headless;
mod metrics;
mod options;
pub mod workshop;
use capture::{CaptureTarget, FrameReadbacks, SurfaceBlit};
use gpu_replay::CompilePrepareSample;
use options::{CameraMode, RunOptions};

const ISLAND_CAPTURE: &str = "island.ppm";

pub fn run(arguments: impl Iterator<Item = String>) -> GameResult {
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
        return if options.legacy_meshcell {
            eprintln!("GS0: explicit legacy MeshCell CPU compilation + GPU rasterization");
            gs0::run(options, origin)
        } else {
            gpu_replay::run(options, origin)
        };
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
    if options.headless {
        println!("mode=legacy_cpu_diagnostic rendering=disabled (--headless)");
        return headless::run(&options, origin);
    }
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

struct Resolve {
    pipeline: wgpu::RenderPipeline,
    bind: wgpu::BindGroup,
}

impl Resolve {
    fn new(device: &wgpu::Device, format: wgpu::TextureFormat, target: &GBuffer) -> Self {
        let pipeline = Self::lighting(
            device,
            format,
            "fn ambient(p: vec2i, n: vec3f) -> f32 { return 0.42; }",
        );
        let bind = Self::bind(device, &pipeline, target);
        Self { pipeline, bind }
    }

    fn lighting(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        ambient: &str,
    ) -> wgpu::RenderPipeline {
        let lighting = r#"
@group(0) @binding(0) var albedo: texture_2d<f32>;
@group(0) @binding(1) var normals: texture_2d<f32>;
fn palette(material: u32, fallback: vec3f) -> vec3f {
    switch material {
        case 20u: { return vec3f(0.19, 0.43, 0.13); }
        case 21u: { return vec3f(0.31, 0.36, 0.40); }
        case 22u: { return vec3f(0.27, 0.16, 0.08); }
        case 23u: { return vec3f(0.17, 0.22, 0.26); }
        case 24u: { return vec3f(0.85, 0.17, 0.09); }
        case 25u: { return vec3f(0.06, 0.41, 0.61); }
        case 26u: { return vec3f(0.90, 0.65, 0.07); }
        case 27u: { return vec3f(0.67, 0.75, 0.77); }
        case 28u: { return vec3f(0.96, 0.85, 0.30); }
        case 29u: { return vec3f(0.07, 0.28, 0.11); }
        case 30u: { return vec3f(0.08, 0.60, 0.73); }
        case 31u: { return vec3f(1.0, 0.45, 0.08); }
        case 32u: { return vec3f(0.52, 0.62, 0.67); }
        default: { return fallback; }
    }
}
@fragment fn fs_main(@builtin(position) pixel: vec4f) -> @location(0) vec4f {
    let coordinate = vec2i(pixel.xy);
    let sample = textureLoad(albedo, coordinate, 0);
    let normal = textureLoad(normals, coordinate, 0).xyz;
    if dot(normal, normal) < 0.1 {
        if any(sample.rgb != vec3f(0.0)) {
            return vec4f(sample.rgb, 1.0);
        }
        let height = pixel.y / f32(textureDimensions(albedo).y);
        return vec4f(mix(vec3f(0.22, 0.48, 0.67), vec3f(0.75, 0.86, 0.87), height), 1.0);
    }
    let material = u32(round(sample.a * 255.0));
    let color = palette(material, sample.rgb);
    let n = normalize(normal);
    let light = ambient(coordinate, n) + 0.58 * max(dot(n, normalize(vec3f(-0.4, -0.6, 1.0))), 0.0);
    return vec4f(color * light, 1.0);
}
"#;
        Self::fullscreen(device, format, "D1 resolve", &[lighting, ambient].concat())
    }

    fn fullscreen(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        label: &str,
        fragment: &str,
    ) -> wgpu::RenderPipeline {
        let vertex = r#"
@vertex fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    let corner = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
    return vec4f(corner * 2.0 - 1.0, 0.0, 1.0);
}
"#;
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl([vertex, fragment].concat().into()),
        });
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        })
    }
    fn bind(
        device: &wgpu::Device,
        pipeline: &wgpu::RenderPipeline,
        target: &GBuffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("D1 resolve"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(target.color_views()[0]),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(target.color_views()[1]),
                },
            ],
        })
    }
    fn draw(&self, encoder: &mut wgpu::CommandEncoder, output: &wgpu::TextureView) {
        self.draw_with_timestamp_writes(encoder, output, None);
    }

    fn draw_with_timestamp_writes(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        output: &wgpu::TextureView,
        timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Fullscreen pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: output,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            occlusion_query_set: None,
            timestamp_writes,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind, &[]);
        pass.draw(0..3, 0..1);
    }
}

struct IslandCapture {
    gbuffer: GBuffer,
    output: CaptureTarget,
    resolve: Resolve,
    blit: SurfaceBlit,
}

impl IslandCapture {
    fn new(device: &wgpu::Device, surface_format: wgpu::TextureFormat) -> GameResult<Self> {
        let gbuffer = GBuffer::new(device, capture::WIDTH, capture::HEIGHT);
        let output = CaptureTarget::new(device);
        let resolve = Resolve::new(device, capture::FORMAT, &gbuffer);
        let blit = SurfaceBlit::new(device, &output, surface_format)
            .map_err(|error| BootError::Generic(format!("D1 capture blit: {error}")))?;
        Ok(Self {
            gbuffer,
            output,
            resolve,
            blit,
        })
    }
}

struct DemoHost {
    world: DemoWorld,
    tasks: TaskScheduler,
    // The window factory is infallible; initialize in draw to return GPU failures.
    renderer: Option<GpuScene>,
    before_latest_prepare: SceneStats,
    target: GBuffer,
    resolve: Resolve,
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
        let target = GBuffer::new(&ctx.gfx.device, size.width.max(1), size.height.max(1));
        let resolve = Resolve::new(&ctx.gfx.device, ctx.gfx.surface_format, &target);
        println!(
            "GPU {:?} viewport={}x{} features={:?}",
            ctx.gfx.adapter_info,
            size.width,
            size.height,
            ctx.gfx.device.features()
        );
        Self {
            world,
            tasks,
            renderer: None,
            before_latest_prepare: SceneStats::default(),
            target,
            resolve,
            camera,
            options,
            world_start,
            ticks: 0,
            frames: 0,
            captured: false,
            wireframe: false,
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
                assert_eq!(self.target.size().width, self.camera.width);
                assert_eq!(self.target.size().height, self.camera.height);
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
            .map(|_| IslandCapture::new(&gfx.device, gfx.surface_format))
            .transpose()?;
        let mut encoder = gfx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("D1 GPU frame"),
            });
        if let Some(capture) = &capture {
            renderer.draw(&mut encoder, &capture.gbuffer);
            capture.resolve.draw(&mut encoder, capture.output.view());
            capture.blit.encode(
                &mut encoder,
                frame.view(),
                self.camera.width,
                self.camera.height,
                None,
            );
        } else {
            renderer.draw(&mut encoder, &self.target);
            self.resolve.draw(&mut encoder, frame.view());
        }
        gfx.queue
            .submit([encoder.finish()])
            .ok_or_else(|| BootError::Generic("D1 frame submission failed".into()))?;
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
            let mut readback = FrameReadbacks::new();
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
            self.resolve.bind =
                Resolve::bind(&ctx.gfx.device, &self.resolve.pipeline, &self.target);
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
    fn quit_event(&mut self, _ctx: &mut Context) -> GameResult<bool> {
        if let Some(directory) = &self.options.capture_dir {
            return Err(capture_error(
                directory,
                "window closed before a frame was captured",
            ));
        }
        Ok(false)
    }
}

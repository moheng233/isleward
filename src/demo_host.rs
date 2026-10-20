use bootstarp_render::error::WgpuError;
use bootstarp_render::winit::{
    event::{KeyEvent, MouseButton},
    keyboard::{KeyCode, PhysicalKey},
    window::CursorGrabMode,
};
use bootstarp_render::{
    BootError, Context, ContextBuilder, EventHandler, GameResult, WindowMode, event,
};
use glam::DVec3;
use voxel_render::{
    gpu::{GBuffer, scene::SceneRenderer},
    scene::VoxelSceneError,
};

use crate::demo::{BuildDeadline, Camera, DEFAULT_SEED, Demo, TICK_SECONDS, island};

fn scene_error(error: VoxelSceneError) -> BootError {
    BootError::Generic(format!("D1 scene: {error:?}"))
}

#[derive(Debug, Default)]
struct RunOptions {
    replay: bool,
    headless: bool,
    frames: Option<u64>,
    far_origin: bool,
    window_check: bool,
}

pub fn run(arguments: impl Iterator<Item = String>) -> GameResult {
    let mut options = RunOptions::default();
    let mut arguments = arguments.peekable();
    while let Some(argument) = arguments.next() {
        match argument.as_str() {
            "--replay" => options.replay = true,
            "--headless" => {
                options.headless = true;
                options.replay = true;
            }
            "--far-origin" => options.far_origin = true,
            "--window-check" => options.window_check = true,
            "--frames" => {
                options.frames = Some(
                    arguments
                        .next()
                        .ok_or_else(|| {
                            BootError::Config("--frames requires a positive count".into())
                        })?
                        .parse()
                        .map_err(|_| BootError::Config("invalid --frames count".into()))?,
                );
                if options.frames == Some(0) {
                    return Err(BootError::Config("--frames must be positive".into()));
                }
            }
            _ => {
                return Err(BootError::Config(format!(
                    "unknown D1 argument: {argument}"
                )));
            }
        }
    }
    let origin = if options.far_origin {
        DVec3::new(1e9, -1e9, 1e9)
    } else {
        DVec3::ZERO
    };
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
    let mut demo = Demo::new_island(DEFAULT_SEED, origin).map_err(scene_error)?;
    let requests = demo.extract().map_err(scene_error)?;
    demo.update_builds(&requests, None, BuildDeadline::Deferred)
        .map_err(scene_error)?;
    println!("initial\n{}", demo.report());
    if options.headless {
        let mut camera = island::camera(origin);
        let mut visible_samples = 0;
        for tick in 1..=options.frames.unwrap_or(600) {
            let time = tick as f64 * TICK_SECONDS;
            island::evaluate_scheduled(&mut demo.logic, &demo.tasks.executor(), time)
                .map_err(|error| scene_error(VoxelSceneError::TaskFailed(error)))?;
            let requests = demo.extract().map_err(scene_error)?;
            island::replay_camera(&mut camera, origin, time);
            demo.update_builds(&requests, Some(&camera), BuildDeadline::Deferred).map_err(scene_error)?;
            std::thread::yield_now();
            for &handle in &demo.handles {
                visible_samples += demo
                    .render
                    .visible_cells(
                        handle,
                        camera.position,
                        camera.view_projection().expect("nonzero replay viewport"),
                    )
                    .map_err(scene_error)?
                    .len();
            }
        }
        println!(
            "final\n{}visible_cell_samples={visible_samples} gpu=not_run",
            demo.report()
        );
        return Ok(());
    }
    let (configuration, event_loop) = ContextBuilder::new("d1_demo", "isleward")
        .window_mode(
            WindowMode::default()
                .dimensions(1280.0, 800.0)
                .title("Isleward | airborne archipelago"),
        )
        .build()?;
    event::run(configuration, event_loop, move |ctx| {
        DemoHost::new(ctx, demo, options)
    })
}

struct Resolve {
    pipeline: wgpu::RenderPipeline,
    bind: wgpu::BindGroup,
}

impl Resolve {
    fn new(device: &wgpu::Device, format: wgpu::TextureFormat, target: &GBuffer) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("D1 resolve"),
            source: wgpu::ShaderSource::Wgsl(
                r#"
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
        default: { return fallback; }
    }
}
@vertex fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    let corner = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
    return vec4f(corner * 2.0 - 1.0, 0.0, 1.0);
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
    let light = 0.42 + 0.58 * max(dot(normalize(normal), normalize(vec3f(-0.4, -0.6, 1.0))), 0.0);
    return vec4f(color * light, 1.0);
}
"#
                .into(),
            ),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("D1 resolve"),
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
        });
        let bind = Self::bind(device, &pipeline, target);
        Self { pipeline, bind }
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
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("D1 resolve"),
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
            timestamp_writes: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind, &[]);
        pass.draw(0..3, 0..1);
    }
}

struct DemoHost {
    demo: Demo,
    renderer: SceneRenderer,
    target: GBuffer,
    resolve: Resolve,
    camera: Camera,
    options: RunOptions,
    ticks: u64,
    frames: u64,
    captured: bool,
    window_check_step: u8,
}

impl DemoHost {
    fn new(ctx: &mut Context, demo: Demo, options: RunOptions) -> Self {
        let size = ctx.gfx.window.inner_size();
        let mut camera = island::camera(demo.logic.origin);
        camera.resize(size.width, size.height);
        let target = GBuffer::new(&ctx.gfx.device, size.width, size.height);
        let resolve = Resolve::new(&ctx.gfx.device, ctx.gfx.surface_format, &target);
        let renderer = SceneRenderer::new(&ctx.gfx.device);
        println!(
            "GPU {:?} viewport={}x{} features={:?}",
            ctx.gfx.adapter_info,
            size.width,
            size.height,
            ctx.gfx.device.features()
        );
        Self {
            demo,
            renderer,
            target,
            resolve,
            camera,
            options,
            ticks: 0,
            frames: 0,
            captured: false,
            window_check_step: 0,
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
                self.renderer.set_wireframe(&ctx.gfx.device, true);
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
                self.renderer.set_wireframe(&ctx.gfx.device, false);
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
        island::evaluate_scheduled(&mut self.demo.logic, &self.demo.tasks.executor(), time)
            .map_err(|error| scene_error(VoxelSceneError::TaskFailed(error)))?;
        let requests = self.demo.extract().map_err(scene_error)?;
        self.demo
            .update_builds(&requests, Some(&self.camera), BuildDeadline::Deferred)
            .map_err(scene_error)?;
        if self.options.replay {
            island::replay_camera(&mut self.camera, self.demo.logic.origin, time);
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
        if self.ticks.is_multiple_of(60) {
            ctx.gfx.window.set_title(&format!(
                "Isleward | island + 4 aircraft | entities={} cells={} uploads={} time={time:.2}s",
                self.demo.handles.len(),
                self.renderer.visible_cells,
                self.renderer.uploads
            ));
        }
        Ok(())
    }
    fn draw(&mut self, ctx: &mut Context) -> GameResult {
        let Some(view_projection) = self.camera.view_projection() else {
            return Ok(());
        };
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
        self.renderer
            .prepare(
                &ctx.gfx.device,
                &ctx.gfx.queue,
                &self.demo.render,
                &self.demo.handles,
                self.camera.position,
                view_projection,
            )
            .map_err(scene_error)?;
        let mut encoder = ctx
            .gfx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("D1 frame"),
            });
        self.renderer.draw(&mut encoder, &self.target);
        self.resolve.draw(&mut encoder, frame.view());
        ctx.gfx.queue.submit([encoder.finish()]);
        frame.present();
        self.frames += 1;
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
            println!(
                "final\n{}frames={} uploads={} uploaded_cells={} visible_cells={}",
                self.demo.report(),
                self.frames,
                self.renderer.uploads,
                self.renderer.uploaded_cells,
                self.renderer.visible_cells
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
                self.renderer
                    .set_wireframe(&ctx.gfx.device, !self.renderer.wireframe_enabled());
                println!("wireframe={}", self.renderer.wireframe_enabled());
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
}

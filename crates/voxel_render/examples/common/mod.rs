mod render;
mod terrain;
use bootstarp_render::{
    BootError, Context, ContextBuilder, EventHandler, GameResult, WindowMode,
    error::WgpuError,
    event,
    winit::{
        event::{KeyEvent, MouseButton},
        keyboard::{KeyCode, PhysicalKey},
        window::CursorGrabMode,
    },
};
use glam::DVec3;
use voxel::{Shape, Symbol, VoxelModel};
use voxel_render::{camera::Camera, scene::METERS_PER_VOXEL};

pub fn run(large: bool) -> GameResult {
    bootstarp_render::profile::start();
    let usage = || BootError::Generic("expected [--frames POSITIVE_INTEGER]".into());
    let mut args = std::env::args().skip(1);
    let limit = match args.next().as_deref() {
        None => None,
        Some("--frames") => Some(
            args.next()
                .and_then(|n| n.parse::<u64>().ok())
                .filter(|n| *n > 0 && args.next().is_none())
                .ok_or_else(usage)?,
        ),
        _ => return Err(usage()),
    };
    let model = terrain::hills(large);
    let title = if large {
        "Isleward | hills"
    } else {
        "Isleward | slopes"
    };
    let (config, events) = ContextBuilder::new("voxel_demo", "isleward")
        .window_mode(WindowMode::default().dimensions(1280., 800.).title(title))
        .build()?;
    event::run(config, events, move |ctx| {
        let (eye, aim) = if large {
            (DVec3::new(10., -25., 20.), DVec3::new(10., 5., 6.))
        } else {
            (DVec3::new(72., -56., 44.), DVec3::new(80., 64., 10.))
        };
        let mut camera = Camera::new(DVec3::ZERO);
        camera.position = eye * METERS_PER_VOXEL;
        camera.look_at(aim * METERS_PER_VOXEL);
        let size = ctx.gfx.window.inner_size();
        camera.resize(size.width, size.height);
        Hills {
            model,
            camera,
            renderer: None,
            captured: false,
            wire: false,
            ao: voxel_render::gpu::VoxelView::DEFAULT_SSAO,
            edit_after_first: !large,
            frames: 0,
            limit,
        }
    })
}

struct Hills {
    model: VoxelModel,
    camera: Camera,
    renderer: Option<render::Renderer>,
    captured: bool,
    wire: bool,
    ao: bool,
    edit_after_first: bool,
    frames: u64,
    limit: Option<u64>,
}
impl Hills {
    fn release(&mut self, ctx: &Context) -> GameResult {
        if self.captured {
            ctx.gfx.window.set_cursor_grab(CursorGrabMode::None)?;
            ctx.gfx.window.set_cursor_visible(true);
            self.captured = false;
        }
        Ok(())
    }
}
impl EventHandler for Hills {
    fn update(&mut self, ctx: &mut Context) -> GameResult {
        let down = |k| u8::from(ctx.keyboard.is_key_down(k)) as f64;
        let f = DVec3::new(self.camera.yaw.cos(), self.camera.yaw.sin(), 0.);
        let dir = f * (down(KeyCode::KeyW) - down(KeyCode::KeyS))
            + f.cross(DVec3::Z) * (down(KeyCode::KeyD) - down(KeyCode::KeyA))
            + DVec3::Z * (down(KeyCode::Space) - down(KeyCode::ControlLeft));
        self.camera.position += dir.normalize_or_zero()
            * ctx.time.delta.as_secs_f64().min(0.1)
            * (4. + 12. * down(KeyCode::ShiftLeft));
        Ok(())
    }
    fn draw(&mut self, ctx: &mut Context) -> GameResult {
        if self.camera.view_projection().is_none() {
            return Ok(());
        }
        let gfx = &ctx.gfx;
        let (d, q) = (&gfx.device, &gfx.queue);
        if self.renderer.is_none() {
            self.renderer = Some(render::Renderer::new(d, gfx.surface_format, &self.camera)?);
        }
        let r = self.renderer.as_mut().unwrap();
        r.view.ao_enabled = self.ao;
        r.scene.set_wireframe(self.wire);
        r.prepare(d, q, &self.camera, &self.model)?;
        let frame = match gfx.acquire_frame() {
            Ok(frame) => frame,
            Err(BootError::Wgpu(WgpuError::SurfaceTimeout | WgpuError::SurfaceOccluded)) => {
                return Ok(());
            }
            Err(BootError::Wgpu(WgpuError::SurfaceLost | WgpuError::SurfaceOutdated)) => {
                gfx.surface.configure(d, &gfx.config);
                return Ok(());
            }
            Err(e) => return Err(e),
        };
        r.draw(d, q, &self.camera, frame.view())?;
        frame.present();
        self.frames += 1;
        if self.frames == 1 && self.edit_after_first {
            terrain::edit(&mut self.model);
        }
        if self.limit == Some(self.frames) {
            ctx.request_quit();
        }
        Ok(())
    }
    fn resize_event(&mut self, ctx: &mut Context, w: f32, h: f32) -> GameResult {
        self.camera.resize(w as u32, h as u32);
        if w >= 1.
            && h >= 1.
            && let Some(r) = &mut self.renderer
        {
            r.view.resize(&ctx.gfx.device, w as u32, h as u32);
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
        if button == MouseButton::Left && !self.captured {
            ctx.gfx
                .window
                .set_cursor_grab(CursorGrabMode::Locked)
                .or_else(|_| ctx.gfx.window.set_cursor_grab(CursorGrabMode::Confined))?;
            ctx.gfx.window.set_cursor_visible(false);
            self.captured = true;
        }
        Ok(())
    }
    fn raw_mouse_motion_event(&mut self, _: &mut Context, dx: f64, dy: f64) -> GameResult {
        if self.captured {
            self.camera.yaw -= 0.002 * dx;
            self.camera.pitch = (self.camera.pitch - 0.002 * dy).clamp(-1.55, 1.55);
        }
        Ok(())
    }
    fn key_down_event(&mut self, ctx: &mut Context, input: KeyEvent, repeat: bool) -> GameResult {
        if repeat {
            return Ok(());
        }
        let PhysicalKey::Code(key) = input.physical_key else {
            return Ok(());
        };
        match key {
            KeyCode::Escape => self.release(ctx)?,
            KeyCode::KeyL => self.wire = !self.wire,
            KeyCode::KeyO => self.ao = !self.ao,
            KeyCode::KeyT | KeyCode::KeyG => {
                let cell = (self.camera.position / METERS_PER_VOXEL + self.camera.forward() * 5.)
                    .floor()
                    .as_ivec3();
                let mat = [20, 21, 22, 29][self.model.version() as usize % 4];
                let symbol = if key == KeyCode::KeyT {
                    Symbol::from_geometry(Shape::Full as u8, mat)
                } else {
                    Symbol::AIR
                };
                let mut e = self.model.begin_edit();
                e.set(cell, symbol)
                    .map_err(|e| BootError::Generic(format!("edit: {e:?}")))?;
                e.publish();
            }
            _ => {}
        }
        Ok(())
    }
    fn focus_event(&mut self, ctx: &mut Context, gained: bool) -> GameResult {
        if !gained {
            ctx.keyboard = Default::default();
            self.release(ctx)?;
        }
        Ok(())
    }
    fn quit_event(&mut self, ctx: &mut Context) -> GameResult<bool> {
        if let Some(r) = &mut self.renderer {
            r.finish(&ctx.gfx.device, &ctx.gfx.queue);
            println!(
                "frames={} SSAO={} revision={} pages={}",
                self.frames,
                r.view.ao_enabled,
                self.model.version(),
                r.scene.stats().pages
            );
        }
        Ok(false)
    }
}

//! GS0 fixed output, pacing and surface lifecycle.
use std::{
    thread,
    time::{Duration, Instant},
};

use super::{
    capture::{CaptureTarget, EXTENSION, FORMAT, HEIGHT, SurfaceBlit, WIDTH},
    gs0_timing::GpuTiming,
    options::RunOptions,
};
use crate::demo::gs0::{KEYFRAME_NAMES, KEYFRAMES, LAST_TICK};
use bootstarp_render::{
    BootError, Context, ContextBuilder, EventHandler, Frame, GameResult, GraphicsOptions,
    OffscreenDevice, WindowMode,
    error::WgpuError,
    event,
    winit::{
        event::KeyEvent,
        keyboard::{KeyCode, PhysicalKey},
    },
};
use voxel_render::gpu::{AntiAliasing, ViewTiming, VoxelView, compiled::GpuScene};
pub(super) const WARMUP_LIMIT: Duration = Duration::from_secs(120);
const SURFACE_STALL_LIMIT: Duration = Duration::from_secs(120);
pub(super) const FINAL_GPU_WAIT: Duration = Duration::from_secs(10);
// Round up 1/60 s. Logic uses integer ticks, never this wall clock.
const FRAME_PERIOD: Duration = Duration::from_nanos(16_666_667);

/// Surface retries never advance a replay tick.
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
                bootstarp_render::profile::frame();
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

pub(super) struct SurfaceFrame<'a> {
    pub frame: Frame<'a>,
    blit: &'a SurfaceBlit,
    pub size: [u32; 2],
    pub acquire_ns: u128,
    pub skipped: u64,
}

pub(super) struct FixedOutput {
    view: VoxelView,
    pub profile: bootstarp_render::profile::GpuTrack,
    pub target: CaptureTarget,
}

impl FixedOutput {
    pub fn new(device: &wgpu::Device, target: CaptureTarget, aa: AntiAliasing) -> Self {
        Self {
            view: VoxelView::new_with_aa(device, FORMAT, WIDTH, HEIGHT, aa),
            profile: Default::default(),
            target,
        }
    }

    pub fn anti_aliasing(&self) -> AntiAliasing {
        self.view.anti_aliasing()
    }

    pub fn encode(
        &self,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        surface: Option<&SurfaceFrame<'_>>,
        timing: Option<&GpuTiming>,
        frame_slot: Option<usize>,
        (scene, projection): (&GpuScene, glam::DMat4),
        overlay: Option<&super::overlay::Overlay>,
    ) -> wgpu::CommandBuffer {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("GS0 fixed frame"),
        });
        let begin = timing.and_then(|timing| timing.render_begin(frame_slot));
        let end = timing.and_then(|timing| timing.render_end(frame_slot));
        // Offscreen and final warmup end at the voxel view output, before optional overlays.
        // A window frame also measures the overlay and final blit.
        let (view_end, blit_end) = if surface.is_some() {
            (None, end)
        } else {
            (end, None)
        };
        use bootstarp_render::profile::{GpuBatch, Pass};
        // Only one timestamp descriptor per pass. The calibrated GS0 protocol
        // owns both endpoints when requested; never replace or mix its queries.
        let mut gpu = if timing.is_some() {
            GpuBatch::default()
        } else {
            self.profile.begin(device, queue, "GS0")
        };
        self.view.encode(
            scene,
            projection,
            queue,
            &mut encoder,
            self.target.view(),
            &mut gpu,
            ViewTiming {
                begin,
                end: view_end,
            },
        );
        if let Some(overlay) = overlay {
            overlay.draw(
                &mut encoder,
                self.target.view(),
                self.view.gbuffer(),
                &mut gpu,
            );
        }
        if let Some(surface) = surface {
            surface.blit.encode(
                &mut encoder,
                surface.frame.view(),
                surface.size[0],
                surface.size[1],
                blit_end.or_else(|| gpu.render(Pass::Blit)),
            );
        }
        self.profile.collect(&mut encoder);
        gpu.seal(&mut encoder);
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

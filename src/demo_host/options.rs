use super::*;
use crate::demo::ForegroundStrategy;
use std::time::Duration;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum CameraMode {
    #[default]
    Stationary,
    Moving,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum GpuMode {
    Window,
    Offscreen,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum EditFlow {
    Diagnostic,
    Pipelined,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum EditWorkload {
    Single,
    Patch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct GpuOptions {
    pub mode: GpuMode,
    pub width: u32,
    pub height: u32,
    pub present_size: Option<(u32, u32)>,
    pub warmup: u32,
    pub samples: u32,
    pub edits: u32,
    pub edit_flow: EditFlow,
    pub edit_workload: EditWorkload,
    pub foreground: ForegroundStrategy,
    pub timeout: Duration,
}

impl GpuOptions {
    pub fn window_size(self) -> (u32, u32) {
        self.present_size.unwrap_or((self.width, self.height))
    }

    pub fn scales_for_present(self) -> bool {
        self.mode == GpuMode::Window && self.window_size() != (self.width, self.height)
    }
}

#[derive(Debug)]
pub(super) struct RunOptions {
    pub replay: bool,
    pub headless: bool,
    pub frames: Option<u64>,
    pub far_origin: bool,
    pub window_check: bool,
    pub until_converged: bool,
    pub timeout: Duration,
    pub stable: Duration,
    pub pace_60hz: bool,
    pub camera: CameraMode,
    pub gpu: Option<GpuOptions>,
    pub help: bool,
}

impl Default for RunOptions {
    fn default() -> Self {
        Self {
            replay: false,
            headless: false,
            frames: None,
            far_origin: false,
            window_check: false,
            until_converged: false,
            timeout: Duration::from_secs(120),
            stable: Duration::from_secs(1),
            pace_60hz: false,
            camera: CameraMode::Stationary,
            gpu: None,
            help: false,
        }
    }
}

pub(super) const HELP: &str = "D1 voxel demo verification\n\
  --headless [--frames N]          bounded smoke (default 600 ticks; not convergence certification)\n\
  --headless --until-converged     require true convergence throughout stable wall window\n\
  --timeout-seconds S              loading wall deadline, excluding world generation (default 120)\n\
  --stable-seconds S               positive convergence observation window (default 1)\n\
  --camera stationary|moving       headless camera script (default stationary)\n\
  --pace-60hz                      wall pacing; CPU headless ticks are NOT GPU frames\n\
  --gpu-bench [--gpu-offscreen]    strict hardware Vulkan; offscreen makes no present call\n\
  --gpu-size WxH                    render pixels (default 2560x1440; each dimension 640..4096)\n\
  --gpu-present-size WxH            window only; exact physical pixels, same aspect and no larger than --gpu-size\n\
                                    smaller swapchains use a separate bilinear blit after full-size resolve\n\
  --gpu-warmup N --gpu-samples N    consecutive resident warm-up/sample frames (default 30/120)\n\
  --gpu-edits N                    verified alternating runway edits after sampling (default 24)\n\
                                     --timeout-seconds applies to loading, sampling and edit together\n\
  --gpu-edit-flow diagnostic|pipelined   default diagnostic; pipelined measures a real window with async pixel checks\n\
  --gpu-edit-workload single|patch       pipelined only; 1 voxel or 3782 voxels crossing 4 Cells (default patch)\n\
  --gpu-foreground serial|candidate      pipelined only; CPU comparison with identical hard budgets (default serial)\n\
  --far-origin --replay --window-check --help\n\
  CPU example: cargo run --release --example d1_demo -- --headless --until-converged --camera moving --pace-60hz --timeout-seconds 120 --stable-seconds 2\n\
  GPU offscreen: cargo run --release --example d1_demo -- --gpu-bench --gpu-offscreen --gpu-size 2560x1440 --gpu-warmup 30 --gpu-samples 120 --gpu-edits 24 --timeout-seconds 120\n\
  GPU scaled window: cargo run --release --example d1_demo -- --gpu-bench --gpu-size 2560x1440 --gpu-present-size 1280x720";

fn gpu_size_arg(argument: &str, size: &str) -> Result<(u32, u32), BootError> {
    size.split_once('x')
        .and_then(|(w, h)| Some((w.parse::<u32>().ok()?, h.parse::<u32>().ok()?)))
        .filter(|(w, h)| (640..=4096).contains(w) && (640..=4096).contains(h))
        .ok_or_else(|| BootError::Config(format!("{argument} expects WxH in 640..4096 pixels")))
}

impl RunOptions {
    pub fn parse(arguments: impl Iterator<Item = String>) -> Result<Self, BootError> {
        let mut options = Self::default();
        let mut arguments = arguments;
        let mut cpu_options = false;
        let mut deadline_option = false;
        let mut gpu_bench = false;
        let mut gpu_option = false;
        let mut gpu_offscreen = false;
        let mut gpu_size = (2560, 1440);
        let mut gpu_present_size = None;
        let mut gpu_warmup = 30;
        let mut gpu_samples = 120;
        let mut gpu_edits = 24;
        let mut edit_flow = EditFlow::Diagnostic;
        let mut edit_workload = None;
        let mut foreground = None;
        while let Some(argument) = arguments.next() {
            cpu_options |= matches!(
                argument.as_str(),
                "--until-converged" | "--pace-60hz" | "--camera" | "--stable-seconds"
            );
            deadline_option |= argument == "--timeout-seconds";
            gpu_option |= matches!(
                argument.as_str(),
                "--gpu-offscreen"
                    | "--gpu-size"
                    | "--gpu-present-size"
                    | "--gpu-warmup"
                    | "--gpu-samples"
                    | "--gpu-edits"
                    | "--gpu-edit-flow"
                    | "--gpu-edit-workload"
                    | "--gpu-foreground"
            );
            let mut value = || {
                arguments
                    .next()
                    .ok_or_else(|| BootError::Config(format!("{argument} requires a value")))
            };
            match argument.as_str() {
                "--replay" => options.replay = true,
                "--headless" => {
                    options.headless = true;
                    options.replay = true;
                }
                "--far-origin" => options.far_origin = true,
                "--window-check" => options.window_check = true,
                "--until-converged" => options.until_converged = true,
                "--pace-60hz" => options.pace_60hz = true,
                "--gpu-bench" => gpu_bench = true,
                "--gpu-offscreen" => gpu_offscreen = true,
                "--gpu-size" => {
                    gpu_size = gpu_size_arg(&argument, &value()?)?;
                }
                "--gpu-present-size" => {
                    gpu_present_size = Some(gpu_size_arg(&argument, &value()?)?);
                }
                "--gpu-edit-flow" => {
                    edit_flow = match value()?.as_str() {
                        "diagnostic" => EditFlow::Diagnostic,
                        "pipelined" => EditFlow::Pipelined,
                        _ => {
                            return Err(BootError::Config(
                                "--gpu-edit-flow expects diagnostic or pipelined".into(),
                            ));
                        }
                    };
                }
                "--gpu-edit-workload" => {
                    edit_workload = Some(match value()?.as_str() {
                        "single" => EditWorkload::Single,
                        "patch" => EditWorkload::Patch,
                        _ => {
                            return Err(BootError::Config(
                                "--gpu-edit-workload expects single or patch".into(),
                            ));
                        }
                    });
                }
                "--gpu-foreground" => {
                    foreground = Some(match value()?.as_str() {
                        "serial" => ForegroundStrategy::Serial,
                        "candidate" => ForegroundStrategy::Candidate,
                        _ => {
                            return Err(BootError::Config(
                                "--gpu-foreground expects serial or candidate".into(),
                            ));
                        }
                    });
                }
                "--gpu-warmup" | "--gpu-samples" | "--gpu-edits" => {
                    let count = value()?
                        .parse::<u32>()
                        .ok()
                        .filter(|count| (1..=10_000).contains(count))
                        .ok_or_else(|| {
                            BootError::Config(format!("{argument} requires a count in 1..10000"))
                        })?;
                    match argument.as_str() {
                        "--gpu-warmup" => gpu_warmup = count,
                        "--gpu-samples" => gpu_samples = count,
                        _ => gpu_edits = count,
                    }
                }
                "--help" | "-h" => options.help = true,
                "--frames" => {
                    let count = value()?
                        .parse::<u64>()
                        .map_err(|_| BootError::Config("invalid --frames count".into()))?;
                    if count == 0 {
                        return Err(BootError::Config("--frames must be positive".into()));
                    }
                    options.frames = Some(count);
                }
                "--timeout-seconds" | "--stable-seconds" => {
                    let seconds = value()?
                        .parse::<f64>()
                        .map_err(|_| BootError::Config(format!("invalid {argument}")))?;
                    if !seconds.is_finite() || seconds <= 0.0 || seconds > 86_400.0 {
                        return Err(BootError::Config(format!(
                            "{argument} must be finite and in (0, 86400]"
                        )));
                    }
                    let duration = Duration::try_from_secs_f64(seconds)
                        .map_err(|_| BootError::Config(format!("invalid {argument}")))?;
                    if duration.is_zero() {
                        return Err(BootError::Config(format!(
                            "{argument} is below clock resolution"
                        )));
                    }
                    if argument == "--timeout-seconds" {
                        options.timeout = duration;
                    } else {
                        options.stable = duration;
                    }
                }
                "--camera" => {
                    options.camera = match value()?.as_str() {
                        "stationary" => CameraMode::Stationary,
                        "moving" => CameraMode::Moving,
                        _ => {
                            return Err(BootError::Config(
                                "--camera expects stationary or moving".into(),
                            ));
                        }
                    }
                }
                _ => {
                    return Err(BootError::Config(format!(
                        "unknown D1 argument: {argument}"
                    )));
                }
            }
        }
        if options.until_converged && options.frames.is_some() {
            return Err(BootError::Config(
                "--frames and --until-converged are mutually exclusive".into(),
            ));
        }
        if (!options.headless && cpu_options)
            || (!options.headless && !gpu_bench && deadline_option)
        {
            return Err(BootError::Config(
                "CPU verification options require --headless; --timeout-seconds also supports --gpu-bench".into(),
            ));
        }
        if gpu_option && !gpu_bench {
            return Err(BootError::Config("GPU options require --gpu-bench".into()));
        }
        if gpu_bench {
            if options.headless
                || options.replay
                || options.frames.is_some()
                || options.window_check
            {
                return Err(BootError::Config(
                    "--gpu-bench is incompatible with --headless, --replay, --frames and --window-check".into(),
                ));
            }
            if let Some((width, height)) = gpu_present_size {
                if gpu_offscreen {
                    return Err(BootError::Config(
                        "--gpu-present-size requires a window; remove --gpu-offscreen".into(),
                    ));
                }
                let (render_width, render_height) = gpu_size;
                if width > render_width
                    || height > render_height
                    || width * render_height != height * render_width
                {
                    return Err(BootError::Config(format!(
                        "--gpu-present-size {width}x{height} must have the same aspect ratio as and not exceed the render size {render_width}x{render_height}"
                    )));
                }
            }
            if (edit_workload.is_some() || foreground.is_some()) && edit_flow != EditFlow::Pipelined
            {
                return Err(BootError::Config(
                    "edit workload/foreground comparison requires --gpu-edit-flow pipelined".into(),
                ));
            }
            if edit_flow == EditFlow::Pipelined && gpu_offscreen {
                return Err(BootError::Config(
                    "pipelined edit-to-present measurement requires a real window".into(),
                ));
            }
            let foreground = foreground.unwrap_or(ForegroundStrategy::Serial);
            if !foreground.is_available() {
                return Err(BootError::Config(
                    "requested foreground strategy is not available in this build".into(),
                ));
            }
            options.gpu = Some(GpuOptions {
                mode: if gpu_offscreen {
                    GpuMode::Offscreen
                } else {
                    GpuMode::Window
                },
                width: gpu_size.0,
                height: gpu_size.1,
                present_size: gpu_present_size,
                warmup: gpu_warmup,
                samples: gpu_samples,
                edits: gpu_edits,
                edit_flow,
                edit_workload: edit_workload.unwrap_or(EditWorkload::Patch),
                foreground,
                timeout: options.timeout,
            });
        }
        if options.until_converged && options.stable >= options.timeout {
            return Err(BootError::Config(
                "--stable-seconds must be less than --timeout-seconds".into(),
            ));
        }
        Ok(options)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn parse(args: &[&str]) -> Result<RunOptions, BootError> {
        RunOptions::parse(args.iter().map(|s| (*s).to_owned()))
    }
    #[test]
    fn rejects_invalid_bounds_and_modes() {
        for args in [
            vec!["--frames", "0"],
            vec!["--timeout-seconds", "NaN"],
            vec!["--timeout-seconds", "inf"],
            vec!["--stable-seconds", "-1"],
            vec!["--stable-seconds", "1e-50"],
            vec!["--frames"],
            vec!["--camera", "other"],
            vec!["--until-converged"],
            vec!["--headless", "--until-converged", "--frames", "1"],
            vec!["--headless", "--until-converged", "--timeout-seconds", "1"],
            vec!["--gpu-offscreen"],
            vec!["--gpu-bench", "--headless"],
            vec!["--gpu-bench", "--frames", "1"],
            vec!["--gpu-bench", "--stable-seconds", "1"],
            vec!["--gpu-bench", "--gpu-size", "800x0"],
            vec!["--gpu-bench", "--gpu-samples", "0"],
            vec!["--gpu-bench", "--gpu-edits", "10001"],
            vec!["--gpu-present-size", "1280x720"],
            vec![
                "--gpu-bench",
                "--gpu-offscreen",
                "--gpu-present-size",
                "1280x720",
            ],
            vec![
                "--gpu-bench",
                "--gpu-present-size",
                "1280x720",
                "--gpu-size",
                "1920x1200",
            ],
            vec!["--gpu-bench", "--gpu-present-size", "3840x2160"],
            vec!["--gpu-bench", "--gpu-present-size", "640x360"],
            vec!["--gpu-bench", "--gpu-present-size"],
        ] {
            assert!(parse(&args).is_err(), "{args:?}");
        }
    }
    #[test]
    fn parses_reproducible_modes() {
        let smoke = parse(&["--headless", "--frames", "2"]).unwrap();
        assert_eq!(smoke.frames, Some(2));
        assert!(!smoke.until_converged);
        let full = parse(&[
            "--headless",
            "--until-converged",
            "--camera",
            "moving",
            "--pace-60hz",
        ])
        .unwrap();
        assert!(full.until_converged && full.pace_60hz);
        assert_eq!(full.camera, CameraMode::Moving);
    }

    #[test]
    fn gpu_uses_physical_1440p_and_independent_sampling_bounds() {
        let gpu = parse(&[
            "--gpu-bench",
            "--gpu-offscreen",
            "--gpu-samples",
            "9",
            "--timeout-seconds",
            "40",
        ])
        .unwrap()
        .gpu
        .unwrap();
        assert_eq!(gpu.mode, GpuMode::Offscreen);
        assert_eq!(
            (gpu.width, gpu.height, gpu.warmup, gpu.samples),
            (2560, 1440, 30, 9)
        );
        assert_eq!(gpu.edits, 24);
        assert_eq!(gpu.timeout, Duration::from_secs(40));
    }

    #[test]
    fn gpu_window_scales_only_with_a_smaller_explicit_output() {
        let scaled = parse(&["--gpu-bench", "--gpu-present-size", "1280x720"])
            .unwrap()
            .gpu
            .unwrap();
        assert_eq!(scaled.mode, GpuMode::Window);
        assert_eq!((scaled.width, scaled.height), (2560, 1440));
        assert_eq!(scaled.window_size(), (1280, 720));
        assert!(scaled.scales_for_present());
        for native in [
            parse(&["--gpu-bench"]),
            parse(&["--gpu-bench", "--gpu-present-size", "2560x1440"]),
        ] {
            let native = native.unwrap().gpu.unwrap();
            assert_eq!(native.window_size(), (2560, 1440));
            assert!(!native.scales_for_present());
        }
    }

    #[test]
    fn edit_flow_keeps_serial_diagnostic_and_requires_an_actual_window() {
        let default = parse(&["--gpu-bench"]).unwrap().gpu.unwrap();
        assert_eq!(default.edit_flow, EditFlow::Diagnostic);
        let measured = parse(&[
            "--gpu-bench",
            "--gpu-edit-flow",
            "pipelined",
            "--gpu-edit-workload",
            "single",
            "--gpu-foreground",
            "serial",
        ])
        .unwrap()
        .gpu
        .unwrap();
        assert_eq!(
            (
                measured.edit_flow,
                measured.edit_workload,
                measured.foreground
            ),
            (
                EditFlow::Pipelined,
                EditWorkload::Single,
                ForegroundStrategy::Serial
            )
        );
        for args in [
            vec![
                "--gpu-bench",
                "--gpu-offscreen",
                "--gpu-edit-flow",
                "pipelined",
            ],
            vec!["--gpu-bench", "--gpu-edit-workload", "patch"],
            vec!["--gpu-bench", "--gpu-foreground", "serial"],
            vec!["--gpu-edit-flow", "pipelined"],
            vec!["--gpu-bench", "--gpu-edit-flow", "auto"],
        ] {
            assert!(parse(&args).is_err(), "{args:?}");
        }
    }
}

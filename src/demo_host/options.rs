use bootstarp_render::BootError;
use std::time::Duration;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum CameraMode {
    #[default]
    Stationary,
    Moving,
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
  --far-origin --replay --window-check --help\n\
  CPU example: cargo run --release --example d1_demo -- --headless --until-converged --camera moving --pace-60hz --timeout-seconds 120 --stable-seconds 2";

impl RunOptions {
    pub fn parse(mut arguments: impl Iterator<Item = String>) -> Result<Self, BootError> {
        let mut options = Self::default();
        let mut cpu_options = false;
        while let Some(argument) = arguments.next() {
            cpu_options |= matches!(
                argument.as_str(),
                "--until-converged"
                    | "--pace-60hz"
                    | "--camera"
                    | "--stable-seconds"
                    | "--timeout-seconds"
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
        if !options.headless && cpu_options {
            return Err(BootError::Config(
                "CPU verification options require --headless".into(),
            ));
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
            vec!["--timeout-seconds", "1"],
            vec!["--headless", "--until-converged", "--frames", "1"],
            vec!["--headless", "--until-converged", "--timeout-seconds", "1"],
        ] {
            assert!(parse(&args).is_err(), "{args:?}");
        }
    }
    #[test]
    fn parses_reproducible_modes() {
        let window = parse(&[
            "--window-check",
            "--replay",
            "--far-origin",
            "--frames",
            "61",
        ])
        .unwrap();
        assert!(!window.headless);
        assert!(window.window_check && window.replay && window.far_origin);
        assert_eq!(window.frames, Some(61));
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
}

use bootstarp_render::BootError;
use std::path::PathBuf;
use voxel_render::gpu::{
    AntiAliasing,
    compiled::{DEFAULT_WAVE_DEPTH, DrawMode, InputMode, WorkspaceMode},
};

use crate::demo::gs0::{LAST_TICK, placement::Action};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum IslandMode {
    #[default]
    Off,
    Preload,
    Live,
    Stress,
    Tour,
    Roam,
}

impl IslandMode {
    pub fn has_catalogue(self) -> bool {
        matches!(self, Self::Tour | Self::Roam)
    }

    pub fn last_tick(self) -> u64 {
        match self {
            Self::Off | Self::Preload => LAST_TICK,
            Self::Live => 540,
            Self::Stress => 1200,
            Self::Tour => super::gpu_replay::TOUR_END,
            Self::Roam => super::gpu_replay::ROAM_END,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum OrderMode {
    Sync,
    Burst,
    Paced,
}

#[derive(Debug)]
pub(super) struct RunOptions {
    pub replay: bool,
    pub gs0: bool,
    pub gpu_input: InputMode,
    pub gpu_wave_depth: usize,
    pub gpu_workspace: WorkspaceMode,
    pub gpu_gate: bool,
    pub draw_mode: Option<DrawMode>,
    pub precise: bool,
    pub staged: Option<Action>,
    pub fleet_orders: Option<OrderMode>,
    pub pressure: Option<crate::demo::gs0::pressure::Pressure>,
    pub island: IslandMode,
    pub fleet: Option<usize>,
    pub gpu_timing: bool,
    pub aa: AntiAliasing,
    pub offscreen: bool,
    pub capture_dir: Option<PathBuf>,
    pub capture_edits: bool,
    pub frames: Option<u64>,
    pub far_origin: bool,
    pub window_check: bool,
    pub help: bool,
}

impl Default for RunOptions {
    fn default() -> Self {
        Self {
            replay: false,
            gs0: false,
            gpu_input: InputMode::Packed,
            gpu_wave_depth: DEFAULT_WAVE_DEPTH,
            gpu_workspace: WorkspaceMode::default(),
            gpu_gate: false,
            draw_mode: None,
            precise: false,
            staged: None,
            fleet_orders: None,
            pressure: None,
            island: IslandMode::Off,
            fleet: None,
            gpu_timing: false,
            aa: AntiAliasing::default(),
            offscreen: false,
            capture_dir: None,
            capture_edits: false,
            frames: None,
            far_origin: false,
            window_check: false,
            help: false,
        }
    }
}

pub(super) const HELP: &str = "Isleward GPU voxel demo\n\
  (default)                           D1 island window; GPU mesh compilation and rendering\n\
  --replay --window-check --far-origin --frames N  D1 window controls and bounded checks\n\
  --capture-dir PATH                  D1: one 2560x1440 island.ppm; GS0: keyframes and evidence.jsonl\n\
                                        no overwrite; GS0 without capture writes evidence to stdout\n\
  --gs0 [--far-origin] [--frames N]    fixed 2560x1440 GPU mesh replay, default ticks 0..360\n\
  --gs0 --fleet 1|10|100              GS0.2 industrial harbor; vehicle count includes the main ship\n\
  --stream-island                     GPU harbor: stream full D1 terrain from tick 0, one wave per frame\n\
  --load-island                       GPU harbor: request D1 at tick 30 during flight, ticks 0..540\n\
  --load-island-stress                GPU harbor: cancel, replace and load two islands, ticks 0..1200\n\
  --island-tour                       GPU harbor: two A-B-C-A laps with edits and eviction, ticks 0..9240\n\
  --island-roam                       GPU harbor: motion-driven residency and reversals, ticks 0..4232\n\
  --gs0 --offscreen                   same GPU passes without a window or present\n\
  --aa off|fxaa|smaa                  D1 and GS0 anti-aliasing, including captures (default smaa)\n\
  --gpu-gate                          GS0: device-selected incremental draws, deferred receipts\n\
  --draw-mode base|cull|linear|both   GS0: page frustum and/or linear quad vertices (default both)\n\
  --place-voxel                       GPU GS0: 30-tick roof placement, precompile then commit\n\
  --dismantle-voxel                   GPU GS0: place, then scan and dismantle over 30 ticks\n\
  --damage-voxel                      GPU GS0: place, then flash red three times before destruction\n\
  --edit-pressure N:KIND              GS0 fleet 100: 1|10|32|33|100 and local|spread|seam, 600 edits\n\
  --precise-edits                     Packed pressure: pooled GPU sparse patches (without Gate)\n\
  --gpu-input packed|raw              D1 and GS0 GPU mesh input (default packed)\n\
                                        packed: compact voxel upload and GPU neighborhood assembly\n\
                                        raw: CPU-assembled voxel halos, still GPU mesh compilation\n\
  --gpu-wave-depth 1|2                 D1 and GS0 in-flight compile wave limit (default 2)\n\
  --gpu-workspace bounded|worst        D1 and GS0 output reservation (default bounded)\n\
  --capture-edits                     GPU GS0 + --capture-dir only; edit comparisons (pressure: reverse roof view)\n\
  --gpu-timing                        GS0.2 only; calibrated GPU render timestamps, incompatible with capture\n\
                                        omit for the no-query control run\n\
  --fleet-orders[-sync|-burst]          GS0 fleet 100: scheduled placement / removal / damage
  SSAO defaults on. D1: O toggles SSAO, F6 cycles AA, L toggles wireframe.";

pub(super) fn parse_aa(value: &str) -> Result<AntiAliasing, BootError> {
    if value.starts_with("--") || value == "-h" {
        return Err(BootError::Config("--aa requires a value".into()));
    }
    value
        .parse()
        .map_err(|error| BootError::Config(format!("--aa: {error}")))
}

impl RunOptions {
    pub fn last_tick(&self) -> u64 {
        if self.pressure.is_some() {
            crate::demo::gs0::pressure::END
        } else {
            self.island.last_tick()
        }
    }

    pub fn gpu_workspace_name(&self) -> &'static str {
        match self.gpu_workspace {
            WorkspaceMode::WorstCase => "worst",
            WorkspaceMode::Bounded => "bounded",
        }
    }

    pub fn gpu_input_name(&self) -> &'static str {
        match self.gpu_input {
            InputMode::Packed => "packed",
            InputMode::Raw => "raw",
        }
    }

    pub fn parse(mut arguments: impl Iterator<Item = String>) -> Result<Self, BootError> {
        let mut options = Self::default();
        let mut explicit_gpu_input = false;
        let mut explicit_gpu_wave_depth = false;
        let mut explicit_gpu_workspace = false;
        let mut aa = None;
        while let Some(argument) = arguments.next() {
            let mut value = || {
                arguments
                    .next()
                    .ok_or_else(|| BootError::Config(format!("{argument} requires a value")))
            };
            match argument.as_str() {
                "--replay" => options.replay = true,
                "--gs0" => options.gs0 = true,
                "--fleet-orders" | "--fleet-orders-sync" | "--fleet-orders-burst" => {
                    if options
                        .fleet_orders
                        .replace(match argument.as_str() {
                            "--fleet-orders-sync" => OrderMode::Sync,
                            "--fleet-orders-burst" => OrderMode::Burst,
                            _ => OrderMode::Paced,
                        })
                        .is_some()
                    {
                        return Err(BootError::Config("select one fleet order replay".into()));
                    }
                }
                "--place-voxel" | "--dismantle-voxel" | "--damage-voxel" => {
                    if options.staged.is_some() {
                        return Err(BootError::Config("select one staged voxel replay".into()));
                    }
                    options.staged = Some(match argument.as_str() {
                        "--place-voxel" => Action::Place,
                        "--dismantle-voxel" => Action::Dismantle,
                        _ => Action::Destroy,
                    });
                }
                "--precise-edits" => options.precise = true,
                "--edit-pressure" => {
                    if options.pressure.is_some() {
                        return Err(BootError::Config("duplicate --edit-pressure".into()));
                    }
                    options.pressure = Some(
                        crate::demo::gs0::pressure::Pressure::parse(&value()?).ok_or_else(
                            || {
                                BootError::Config(
                                    "expected --edit-pressure 1|10|32|33|100:local|spread|seam"
                                        .into(),
                                )
                            },
                        )?,
                    );
                }
                "--draw-mode" => {
                    if options.draw_mode.is_some() {
                        return Err(BootError::Config("duplicate --draw-mode".into()));
                    }
                    options.draw_mode = Some(match value()?.as_str() {
                        "base" => DrawMode::Base,
                        "cull" => DrawMode::Cull,
                        "linear" => DrawMode::Linear,
                        "both" => DrawMode::Both,
                        _ => {
                            return Err(BootError::Config(
                                "--draw-mode expects base|cull|linear|both".into(),
                            ));
                        }
                    });
                }
                "--gpu-gate" => {
                    if options.gpu_gate {
                        return Err(BootError::Config("duplicate --gpu-gate".into()));
                    }
                    options.gpu_gate = true;
                }
                "--stream-island"
                | "--load-island"
                | "--load-island-stress"
                | "--island-tour"
                | "--island-roam" => {
                    if options.island != IslandMode::Off {
                        return Err(BootError::Config("choose only one island load mode".into()));
                    }
                    options.island = match argument.as_str() {
                        "--stream-island" => IslandMode::Preload,
                        "--load-island" => IslandMode::Live,
                        "--island-tour" => IslandMode::Tour,
                        "--island-roam" => IslandMode::Roam,
                        _ => IslandMode::Stress,
                    };
                }
                "--gpu-input" => {
                    if explicit_gpu_input {
                        return Err(BootError::Config(
                            "--gpu-input must be specified at most once".into(),
                        ));
                    }
                    options.gpu_input = match value()?.as_str() {
                        "packed" => InputMode::Packed,
                        "raw" => InputMode::Raw,
                        _ => {
                            return Err(BootError::Config(
                                "--gpu-input expects packed or raw".into(),
                            ));
                        }
                    };
                    explicit_gpu_input = true;
                }
                "--gpu-workspace" => {
                    if explicit_gpu_workspace {
                        return Err(BootError::Config(
                            "--gpu-workspace must be specified at most once".into(),
                        ));
                    }
                    options.gpu_workspace = match value()?.as_str() {
                        "bounded" => WorkspaceMode::Bounded,
                        "worst" => WorkspaceMode::WorstCase,
                        _ => {
                            return Err(BootError::Config(
                                "--gpu-workspace expects bounded or worst".into(),
                            ));
                        }
                    };
                    explicit_gpu_workspace = true;
                }
                "--gpu-wave-depth" => {
                    if explicit_gpu_wave_depth {
                        return Err(BootError::Config(
                            "--gpu-wave-depth must be specified at most once".into(),
                        ));
                    }
                    options.gpu_wave_depth = match value()?.as_str() {
                        "1" => 1,
                        "2" => 2,
                        next if next.starts_with("--") || next == "-h" => {
                            return Err(BootError::Config(
                                "--gpu-wave-depth requires a value".into(),
                            ));
                        }
                        _ => {
                            return Err(BootError::Config(
                                "--gpu-wave-depth expects 1 or 2".into(),
                            ));
                        }
                    };
                    explicit_gpu_wave_depth = true;
                }
                "--fleet" => {
                    if options.fleet.is_some() {
                        return Err(BootError::Config(
                            "--fleet must be specified at most once".into(),
                        ));
                    }
                    options.fleet = Some(match value()?.as_str() {
                        "1" => 1,
                        "10" => 10,
                        "100" => 100,
                        _ => return Err(BootError::Config("--fleet expects 1, 10 or 100".into())),
                    });
                }
                "--gpu-timing" => options.gpu_timing = true,
                "--aa" => {
                    if aa.is_some() {
                        return Err(BootError::Config("duplicate --aa".into()));
                    }
                    aa = Some(parse_aa(&value()?)?);
                }
                "--offscreen" => options.offscreen = true,
                "--capture-dir" => {
                    let path = value()?;
                    if path.is_empty() || path.starts_with("--") {
                        return Err(BootError::Config("--capture-dir requires a path".into()));
                    }
                    options.capture_dir = Some(PathBuf::from(path));
                }
                "--capture-edits" => options.capture_edits = true,
                "--far-origin" => options.far_origin = true,
                "--window-check" => options.window_check = true,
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
                _ => {
                    return Err(BootError::Config(format!(
                        "unknown D1 argument: {argument}"
                    )));
                }
            }
        }
        if options.fleet_orders.is_some()
            && (options.fleet != Some(100) || options.staged.is_some())
        {
            return Err(BootError::Config(
                "fleet orders require --fleet 100 without a single voxel route".into(),
            ));
        }
        if (options.staged.is_some() || options.fleet_orders.is_some())
            && (!options.gs0
                || options.pressure.is_some()
                || options.island != IslandMode::Off
                || options.capture_edits
                || options.gpu_gate)
        {
            return Err(BootError::Config("staged voxel replay requires GPU --gs0 without --gpu-gate, --capture-edits, island loading or pressure".into()));
        }
        if options.pressure.is_some()
            && (!options.gs0
                || options.fleet != Some(100)
                || !matches!(options.island, IslandMode::Off | IslandMode::Live))
        {
            return Err(BootError::Config(
                "--edit-pressure requires GPU --gs0 --fleet 100, optional --load-island".into(),
            ));
        }
        if options.precise
            && (options.pressure.is_none()
                || options.gpu_gate
                || options.gpu_input != InputMode::Packed)
        {
            return Err(BootError::Config(
                "--precise-edits requires packed pressure without Gate".into(),
            ));
        }
        if !options.gs0 && options.draw_mode.is_some() {
            return Err(BootError::Config("--draw-mode requires --gs0".into()));
        }
        if !options.gs0 && options.gpu_gate {
            return Err(BootError::Config("--gpu-gate requires --gs0".into()));
        }
        if !options.gs0 && options.offscreen {
            return Err(BootError::Config("--offscreen requires --gs0".into()));
        }
        if !options.gs0 && options.fleet.is_some() {
            return Err(BootError::Config("--fleet requires --gs0".into()));
        }
        if options.island != IslandMode::Off && (!options.gs0 || options.fleet.is_none()) {
            return Err(BootError::Config(
                "island loading requires GPU --gs0 --fleet 1|10|100".into(),
            ));
        }
        if options.capture_edits && (!options.gs0 || options.capture_dir.is_none()) {
            return Err(BootError::Config(
                "--capture-edits requires --gs0 --capture-dir PATH".into(),
            ));
        }
        if options.gpu_timing {
            if !options.gs0 || options.fleet.is_none() {
                return Err(BootError::Config(
                    "--gpu-timing requires --gs0 --fleet 1|10|100".into(),
                ));
            }
            if options.capture_dir.is_some() {
                return Err(BootError::Config(
                    "--gpu-timing and --capture-dir are mutually exclusive".into(),
                ));
            }
        }
        if options.gs0 {
            if options.replay || options.window_check {
                return Err(BootError::Config(
                    "--gs0 cannot be combined with D1 --replay or --window-check".into(),
                ));
            }
            let limit = options.last_tick() + 1;
            if options.frames.is_some_and(|count| count > limit) {
                return Err(BootError::Config(format!(
                    "--gs0 --frames must be in 1..={limit}"
                )));
            }
        }
        options.aa = aa.unwrap_or(options.aa);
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
    fn aa_applies_to_d1_and_gs0_window_offscreen_and_captures() {
        for base in [
            &[][..],
            &["--capture-dir", "D1 capture"],
            &["--gs0"],
            &["--gs0", "--offscreen", "--capture-dir", "GS0 capture"],
            &["--gs0", "--fleet", "10", "--offscreen", "--gpu-timing"],
        ] {
            assert_eq!(parse(base).unwrap().aa, AntiAliasing::default());
            for mode in [AntiAliasing::Off, AntiAliasing::Fxaa, AntiAliasing::Smaa] {
                assert_eq!(
                    parse(&[base, &["--aa", mode.as_str()]].concat())
                        .unwrap()
                        .aa,
                    mode
                );
            }
        }
    }

    #[test]
    fn aa_rejects_missing_invalid_or_duplicate_values() {
        for args in [
            &["--aa"][..],
            &["--aa", "--gs0"],
            &["--aa", "msaa"],
            &["--aa", "off", "--aa", "fxaa"],
        ] {
            assert!(
                parse(args).unwrap_err().to_string().contains("--aa"),
                "{args:?}"
            );
        }
    }

    #[test]
    fn draw_comparison_is_explicit_and_gs0_only() {
        assert_eq!(
            parse(&["--gs0"]).unwrap().draw_mode.unwrap_or_default(),
            DrawMode::Both
        );
        for (name, mode) in [
            ("base", DrawMode::Base),
            ("linear", DrawMode::Linear),
            ("cull", DrawMode::Cull),
            ("both", DrawMode::Both),
        ] {
            assert_eq!(
                parse(&["--gs0", "--draw-mode", name]).unwrap().draw_mode,
                Some(mode)
            );
        }
        for args in [
            &["--draw-mode", "base"][..],
            &["--gs0", "--draw-mode"],
            &["--gs0", "--draw-mode", "invalid"],
            &["--gs0", "--draw-mode", "base", "--draw-mode", "both"],
        ] {
            assert!(parse(args).is_err());
        }
    }

    #[test]
    fn fleet_order_comparison_is_exclusive() {
        for (flag, mode) in [
            ("--fleet-orders", OrderMode::Paced),
            ("--fleet-orders-sync", OrderMode::Sync),
            ("--fleet-orders-burst", OrderMode::Burst),
        ] {
            let base = ["--gs0", "--fleet", "100", flag];
            assert_eq!(parse(&base).unwrap().fleet_orders, Some(mode));
            assert!(parse(&["--gs0", "--fleet", "10", flag]).is_err());
            for extra in [
                "--fleet-orders-sync",
                "--damage-voxel",
                "--legacy-meshcell",
                "--gpu-gate",
                "--load-island",
            ] {
                assert!(parse(&[base.as_slice(), &[extra]].concat()).is_err());
            }
        }
    }
    #[test]
    fn placement_has_an_independent_timeline() {
        for (flag, route) in [
            ("--place-voxel", Action::Place),
            ("--dismantle-voxel", Action::Dismantle),
            ("--damage-voxel", Action::Destroy),
        ] {
            assert_eq!(
                parse(&["--gs0", flag, "--fleet", "100"]).unwrap().staged,
                Some(route)
            );
            assert!(parse(&["--gs0", flag, "--damage-voxel"]).is_err());
            assert!(parse(&[flag]).is_err());
        }
        for arg in [
            "--legacy-meshcell",
            "--load-island",
            "--gpu-gate",
            "--headless",
        ] {
            assert!(parse(&["--gs0", "--place-voxel", "--fleet", "100", arg]).is_err());
        }
        assert!(parse(&["--place-voxel"]).is_err());
    }
    #[test]
    fn edit_pressure_requires_the_full_gpu_fleet_and_its_own_route() {
        let base = ["--gs0", "--fleet", "100", "--edit-pressure", "33:local"];
        for extra in [
            &["--frames", "662"][..],
            &["--edit-pressure", "1:local"],
            &["--legacy-meshcell"],
            &["--island-tour"],
            &["--island-roam"],
            &["--stream-island"],
            &["--load-island-stress"],
            &["--capture-edits"],
        ] {
            assert!(
                parse(&[base.as_slice(), extra].concat()).is_err(),
                "{extra:?}"
            );
        }
        for arg in ["0:local", "101:local", "10", "100:unknown", "10:seam:"] {
            assert!(parse(&["--gs0", "--fleet", "100", "--edit-pressure", arg]).is_err());
        }
        assert!(parse(&["--gs0", "--fleet", "10", "--edit-pressure", "10:spread"]).is_err());
        let options = parse(
            &[
                base.as_slice(),
                &["--load-island", "--gpu-gate", "--frames", "661"],
            ]
            .concat(),
        )
        .unwrap();
        assert_eq!(options.last_tick(), 660);
        assert_eq!(options.pressure.unwrap().count, 33);
        let capture = ["--capture-edits", "--capture-dir", "target/unused"];
        assert!(
            parse(&[base.as_slice(), &capture].concat())
                .unwrap()
                .capture_edits
        );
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
        let default = parse(&[]).unwrap();
        assert!(!default.gs0);
        let window = parse(&[
            "--window-check",
            "--replay",
            "--far-origin",
            "--frames",
            "61",
            "--capture-dir",
            "out dir",
        ])
        .unwrap();
        assert!(window.window_check && window.replay && window.far_origin);
        assert_eq!(window.frames, Some(61));
        assert_eq!(window.capture_dir, Some(PathBuf::from("out dir")));
    }

    #[test]
    fn gate_is_an_explicit_gpu_replay_option() {
        assert!(!parse(&["--gs0"]).unwrap().gpu_gate);
        assert!(parse(&["--gs0", "--gpu-gate"]).unwrap().gpu_gate);
        for args in [
            &["--gpu-gate"][..],
            &["--gs0", "--gpu-gate", "--gpu-gate"],
            &["--gs0", "--gpu-gate", "--legacy-meshcell"],
            &["--gs0", "--gpu-gate", "--headless"],
        ] {
            assert!(parse(args).is_err());
        }
    }

    #[test]
    fn gpu_workspace_is_explicit_and_gpu_only() {
        for base in [&[][..], &["--gs0"], &["--gs0", "--fleet", "100"]] {
            for mode in ["worst", "bounded"] {
                let run = parse(&[base, &["--gpu-workspace", mode]].concat()).unwrap();
                assert_eq!(run.gpu_workspace_name(), mode);
            }
        }
        for extra in [&[][..], &["bad"], &["worst", "--gpu-workspace", "bounded"]] {
            let error = parse(&[&["--gpu-workspace"], extra].concat()).unwrap_err();
            assert!(error.to_string().contains("--gpu-workspace"));
        }
    }

    #[test]
    fn gpu_input_supports_both_modes_in_d1_shipyard_and_harbor() {
        for base in [
            &[][..],
            &["--gs0"],
            &["--gs0", "--fleet", "10", "--offscreen"],
        ] {
            assert_eq!(parse(base).unwrap().gpu_input, InputMode::Packed);
            for (name, mode) in [("packed", InputMode::Packed), ("raw", InputMode::Raw)] {
                let options = parse(&[base, &["--gpu-input", name]].concat()).unwrap();
                assert_eq!(options.gpu_input, mode);
                assert_eq!(options.gpu_input_name(), name);
            }
        }
    }

    #[test]
    fn gpu_input_rejects_missing_invalid_or_duplicate_values() {
        for (args, message) in [
            (&["--gpu-input"][..], "--gpu-input requires a value"),
            (&["--gpu-input", "cpu"], "--gpu-input expects packed or raw"),
            (&["--gpu-input", "RAW"], "--gpu-input expects packed or raw"),
            (
                &["--gpu-input", "packed", "--gpu-input", "packed"],
                "--gpu-input must be specified at most once",
            ),
            (
                &["--gpu-input", "raw", "--gpu-input", "packed"],
                "--gpu-input must be specified at most once",
            ),
        ] {
            let error = parse(args).unwrap_err().to_string();
            assert!(error.contains(message), "{args:?}: {error}");
        }
    }

    #[test]
    fn gpu_wave_depth_supports_both_inputs_in_d1_and_gs0() {
        for base in [
            &[][..],
            &["--gs0"],
            &["--gs0", "--fleet", "10", "--offscreen"],
        ] {
            let defaults = parse(base).unwrap();
            assert_eq!(defaults.gpu_wave_depth, 2);
            assert_eq!(defaults.gpu_workspace, WorkspaceMode::Bounded);
            for (depth_arg, depth) in [("1", 1), ("2", 2)] {
                for (input_arg, input) in [("packed", InputMode::Packed), ("raw", InputMode::Raw)] {
                    let options = parse(
                        &[
                            base,
                            &["--gpu-wave-depth", depth_arg, "--gpu-input", input_arg],
                        ]
                        .concat(),
                    )
                    .unwrap();
                    assert_eq!(options.gpu_wave_depth, depth);
                    assert_eq!(options.gpu_input, input);
                }
            }
        }
    }

    #[test]
    fn gpu_wave_depth_rejects_missing_invalid_or_duplicate_values() {
        for args in [&["--gpu-wave-depth"][..], &["--gpu-wave-depth", "--gs0"]] {
            let error = parse(args).unwrap_err().to_string();
            assert!(
                error.contains("--gpu-wave-depth requires a value"),
                "{args:?}: {error}"
            );
        }
        for value in ["", "0", "3", "-1", "01", "auto"] {
            let error = parse(&["--gpu-wave-depth", value]).unwrap_err().to_string();
            assert!(
                error.contains("--gpu-wave-depth expects 1 or 2"),
                "{value:?}: {error}"
            );
        }
        for second in ["1", "2"] {
            let args = ["--gpu-wave-depth", "1", "--gpu-wave-depth", second];
            let error = parse(&args).unwrap_err().to_string();
            assert!(
                error.contains("--gpu-wave-depth must be specified at most once"),
                "{args:?}: {error}"
            );
        }
    }

    #[test]
    fn gs0_gpu_modes_are_explicit_and_bounded() {
        let offscreen = parse(&[
            "--gs0",
            "--offscreen",
            "--far-origin",
            "--frames",
            "1",
            "--capture-dir",
            "out dir",
        ])
        .unwrap();
        assert!(offscreen.gs0 && offscreen.offscreen && offscreen.far_origin);
        assert!(!offscreen.replay);
        assert_eq!(offscreen.frames, Some(1));
        assert_eq!(offscreen.capture_dir, Some(PathBuf::from("out dir")));
        let gpu = parse(&["--gs0"]).unwrap();
        assert!(!gpu.offscreen && !gpu.gpu_timing && gpu.fleet.is_none());
        assert!(parse(&["--gs0", "--frames", &(LAST_TICK + 1).to_string()]).is_ok());
        for args in [
            vec!["--gs0", "--frames", "0"],
            vec!["--gs0", "--frames", &(LAST_TICK + 2).to_string()],
            vec!["--gs0", "--headless"],
            vec!["--gs0", "--replay"],
            vec!["--gs0", "--window-check"],
            vec!["--gs0", "--timeout-seconds", "1"],
            vec!["--offscreen"],
            vec!["--legacy-meshcell"],
            vec!["--headless", "--legacy-meshcell"],
            vec!["--capture-dir"],
            vec!["--gs0", "--capture-dir"],
            vec!["--gs0", "--capture-dir", "--offscreen"],
        ] {
            assert!(parse(&args).is_err(), "{args:?}");
        }
    }

    #[test]
    fn stream_island_requires_gpu_harbor() {
        let base = ["--gs0", "--fleet", "100"];
        assert_eq!(parse(&base).unwrap().island, IslandMode::Off);
        assert_eq!(
            parse(&[&base[..], &["--stream-island", "--offscreen"]].concat())
                .unwrap()
                .island,
            IslandMode::Preload
        );
        for (flag, limit) in [
            ("--load-island", 541),
            ("--load-island-stress", 1201),
            ("--island-tour", 9241),
            ("--island-roam", 4233),
        ] {
            assert!(parse(&[&base[..], &[flag, "--frames", &limit.to_string()]].concat()).is_ok());
            assert!(
                parse(&[&base[..], &[flag, "--frames", &(limit + 1).to_string()]].concat())
                    .is_err()
            );
            assert!(parse(&[&base[..], &[flag, "--stream-island"]].concat()).is_err());
            assert!(parse(&["--gs0", flag]).is_err());
        }
        for args in [
            &[][..],
            &["--gs0"],
            &["--gs0", "--fleet", "1", "--legacy-meshcell"],
        ] {
            assert!(parse(&[args, &["--stream-island"]].concat()).is_err());
        }
    }

    #[test]
    fn gs02_fleet_and_timing_require_explicit_compatible_modes() {
        for size in [1, 10, 100] {
            let fleet = size.to_string();
            let control = parse(&["--gs0", "--fleet", &fleet]).unwrap();
            assert_eq!(control.fleet, Some(size));
            assert!(!control.gpu_timing && !control.offscreen);
            let window = parse(&["--gpu-timing", "--fleet", &fleet, "--gs0"]).unwrap();
            assert!(window.gpu_timing && !window.offscreen);
            let offscreen =
                parse(&["--gs0", "--offscreen", "--fleet", &fleet, "--gpu-timing"]).unwrap();
            assert!(offscreen.gpu_timing && offscreen.offscreen);
            assert!(parse(&["--gs0", "--fleet", &fleet, "--capture-dir", "out"]).is_ok());
        }
        for args in [
            vec!["--fleet", "1"],
            vec!["--gs0", "--fleet"],
            vec!["--gs0", "--fleet", "0"],
            vec!["--gs0", "--fleet", "2"],
            vec!["--gs0", "--fleet", "1000"],
            vec!["--gs0", "--fleet", "1", "--fleet", "10"],
            vec!["--gpu-timing"],
            vec!["--gs0", "--gpu-timing"],
            vec!["--gs0", "--fleet", "10", "--headless"],
            vec![
                "--gs0",
                "--fleet",
                "1",
                "--gpu-timing",
                "--capture-dir",
                "out",
            ],
        ] {
            assert!(parse(&args).is_err(), "{args:?}");
        }
    }

    #[test]
    fn edit_keyframes_require_gpu_replay_and_a_capture_directory() {
        let base = ["--gs0", "--capture-dir", "visual"];
        assert!(!parse(&base).unwrap().capture_edits);
        assert!(
            parse(&[&base[..], &["--capture-edits"]].concat())
                .unwrap()
                .capture_edits
        );
        assert!(
            parse(&[
                "--gs0",
                "--fleet",
                "10",
                "--capture-dir",
                "visual",
                "--capture-edits",
                "--offscreen"
            ])
            .unwrap()
            .capture_edits
        );
        for args in [
            &["--capture-edits"][..],
            &["--capture-dir", "visual", "--capture-edits"],
            &["--gs0", "--capture-edits"],
        ] {
            let error = parse(args).unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("--capture-edits requires --gs0 --capture-dir")
            );
        }
    }

    #[test]
    fn retired_frontends_are_not_silent_aliases() {
        for flag in [
            "--headless",
            "--legacy-meshcell",
            "--fast-edits",
            "--async-edits",
            "--profile-phases",
            "--batch-uniforms",
        ] {
            assert!(
                parse(&["--gs0", "--fleet", "100", flag])
                    .unwrap_err()
                    .to_string()
                    .contains(flag)
            );
        }
    }
}

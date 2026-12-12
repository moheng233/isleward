//! 闸架 early-Z / 深度先验诊断；M4 Vulkan，1152×768，均非新产品渲染器。
//! `gate_early_z caps` 或 `gate_early_z MODE open|closed WARMUP SAMPLES`。
//! 无注解 audit 的实帧门禁通过后才创建相应 DepthLess 管线。fixed 仅作诊断。
use bootstarp_render::OffscreenDevice;
use std::{env, error::Error, path::Path};
pub use voxel_render::scene;
#[path = "gate_early_z/check.rs"]
mod check;
#[path = "gate_early_z/device.rs"]
mod device;
#[path = "gate_early_z/driver.rs"]
mod driver;
#[allow(dead_code)]
#[path = "tree64_preview/fixture.rs"]
mod fixture;
#[path = "gate_ab/verify.rs"]
mod gate_verify;
#[path = "gate_early_z/geometry.rs"]
mod geometry;
#[path = "gate_early_z/host.rs"]
mod host;
#[path = "gate_dda_rca/mask.rs"]
mod mask;
#[path = "gate_early_z/prime.rs"]
mod prime;
#[path = "gate_early_z/shader.rs"]
mod shader;
#[path = "gate_dda_rca/tight.rs"]
mod tight;
#[allow(dead_code)]
#[path = "gate_gpu_ab/timer.rs"]
mod timer;

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const WGSL: &str = include_str!("../src/gpu/tree64/tree64.wgsl");
const MODES: &[&str] = &[
    "base",
    "tree-any",
    "near-any",
    "far-any",
    "tree-less",
    "near-less",
    "far-less",
    "sw-zero",
    "sw-final",
    "sw-winner",
    "sw-winner-pass",
    "load-zero-any",
    "load-truth-any",
    "load-zero-less",
    "load-truth-less",
    "load-solid-any",
    "load-solid-less",
    "fixed-zero",
    "fixed-truth",
    "fixed-solid",
    "audit-none",
    "audit-guard",
];

fn seed(mode: &str, z: &[u32]) -> Option<Vec<u32>> {
    if !mode.starts_with("load-") && !mode.starts_with("fixed-") {
        return None;
    }
    Some(if mode.contains("zero") {
        vec![0; z.len()]
    } else if mode.contains("solid") {
        vec![1f32.to_bits(); z.len()]
    } else if mode == "fixed-truth" {
        z.to_vec()
    } else {
        z.iter().copied().map(prime::predecessor_bits).collect()
    })
}

fn audit(
    g: &OffscreenDevice,
    geom: &geometry::Geometry,
    report_mode: &str,
    audit_mode: &str,
    state: &str,
    truth: &check::Pixels,
    standalone: bool,
) -> Result<()> {
    let t = host::target(g)?;
    let s = host::Scene::new(g, geom, audit_mode, truth)?;
    timer::wait(g, driver::submit(g, &s, &t, None)?)?;
    check::verify(
        if standalone { "verify" } else { "guard_image" },
        audit_mode,
        state,
        truth,
        &check::pixels(g, &t)?,
        None,
    )?;
    let raw = check::words(g, s.audit.as_ref().ok_or("missing audit buffer")?)?;
    let violations = shader::violations(&raw);
    if standalone {
        shader::emit(&raw);
    }
    println!(
        "guard_gate mode={report_mode} audit_mode={audit_mode} state={state} order={} source=unannotated_audit counted_frames=1 violations={violations} conservative_ok={}",
        geom.order.name(),
        violations == 0
    );
    if audit_mode == "audit-guard" && violations != 0 {
        return Err("guarded actual output exceeded raster; refusing conservative promise".into());
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    if args.as_slice() == ["caps"] {
        let g = pollster::block_on(device::open())?;
        println!(
            "result=passed mode=caps early_supported={}",
            g.device
                .features()
                .contains(wgpu::Features::SHADER_EARLY_DEPTH_TEST)
        );
        return Ok(());
    }
    let [mode, state, warmup, samples] = args.as_slice() else {
        return Err("用法：gate_early_z caps | MODE open|closed WARMUP SAMPLES".into());
    };
    if !MODES.contains(&mode.as_str()) {
        return Err(format!("unknown mode {mode}; expected {MODES:?}").into());
    }
    let open = match state.as_str() {
        "open" => true,
        "closed" => false,
        _ => return Err("state must be open or closed".into()),
    };
    let warmup: usize = warmup.parse()?;
    let samples: usize = samples.parse()?;
    let audited = mode.starts_with("audit-");
    if !audited && (warmup == 0 || samples == 0 || warmup.checked_add(samples).is_none()) {
        return Err("positive non-overflowing warmup and samples required".into());
    }
    let g = pollster::block_on(device::open())?;
    let early = g
        .device
        .features()
        .contains(wgpu::Features::SHADER_EARLY_DEPTH_TEST);
    let less = mode.ends_with("-less");
    let fixed = mode.starts_with("fixed-");
    let primed = fixed || mode.starts_with("load-");
    let depth_load = if fixed {
        "readonly_load"
    } else if primed {
        "load"
    } else {
        "clear_zero"
    };
    println!(
        "setup mode={mode} state={state} size={}x{} attachment_bytes_per_pixel=28 timing={} warmup={} samples={} gpu_boundary={} period_ns={} gpu_excludes_prime=true producer_wait_before_separate_resolve={} depth_load={depth_load} depth_write={} depth_compare={} conservative_less={less} forced_early={} feature_enabled={early} prime_completion_before_timestamp={} wall_includes_prime={primed} wall_kind={} throughput_inflight_max={} throughput_window_frames={} throughput_query=false throughput_readback=false present=false",
        fixture::W,
        fixture::H,
        !audited,
        if audited { 0 } else { warmup },
        if audited { 0 } else { samples },
        if audited {
            "none"
        } else {
            timer::Bracket::MarkerEnd.name()
        },
        g.queue.get_timestamp_period(),
        !audited,
        !fixed,
        if fixed { "GreaterEqual" } else { "Greater" },
        early && fixed,
        primed,
        if primed {
            "diagnostic_prime_plus_draw"
        } else {
            "draw"
        },
        if audited { 0 } else { 2 },
        if audited { 0 } else { 8 }
    );
    if less && !early {
        println!(
            "result=unsupported mode={mode} state={state} reason=shader_early_depth_test_not_enabled"
        );
        return Ok(());
    }
    let mut m = fixture::gate();
    if open {
        fixture::remove_panel(&mut m);
    }
    let source = m.snapshot();
    if fixed {
        let a = source.aabb().ok_or("empty fixed source")?;
        if a.min.z < -128 || a.max.z > 127 {
            return Err("fixed packed z outside [-128,127]".into());
        }
    }
    let truth = host::native(&g, &source, open)?;
    if let Some(dir) = env::var_os("GATE_EARLY_DUMP") {
        check::dump(&truth, state, Path::new(&dir))?;
    }
    let tree = geometry::Geometry::new(&g, &source, geometry::Order::Tree)?;
    // 基准与每个变体使用同一掩码/绑定/每帧 uniform 策略，但原生对照独立走产品 API。
    let t = host::target(&g)?;
    {
        let baseline = host::Scene::new(&g, &tree, "base", &truth)?;
        timer::wait(&g, driver::submit(&g, &baseline, &t, None)?)?;
        check::verify(
            "anchor",
            "base",
            state,
            &truth,
            &check::pixels(&g, &t)?,
            None,
        )?;
    }
    let order = geometry::Order::for_mode(mode);
    let sorted = if order == geometry::Order::Tree {
        None
    } else {
        Some(geometry::Geometry::new(&g, &source, order)?)
    };
    let geom = sorted.as_ref().unwrap_or(&tree);
    if audited {
        audit(&g, geom, mode, mode, state, &truth, true)?;
        println!("result=passed mode={mode} state={state} measured_frames=0 counted_frames=1");
        return Ok(());
    }
    // 此处之前绝不能创建含 DepthLess 的管线。原生、base、候选不共用同帧写入的真值。
    if less {
        audit(&g, geom, mode, "audit-guard", state, &truth, false)?;
    }
    let actual = host::Scene::new(&g, geom, mode, &truth)?;
    let seed = seed(mode, &truth.depth);
    let prime = seed.as_ref().map(|z| prime::Prime::new(&g.device, z));
    if let (Some(z), Some(p)) = (&seed, &prime) {
        timer::wait(&g, driver::prime(&g, p, &t)?)?;
        let bytes = check::depth(&g, &t)?;
        let diff = bytes.iter().zip(z).filter(|(a, b)| a != b).count();
        println!(
            "prime_verify mode={mode} state={state} pixels={} seed_diff={diff}",
            z.len()
        );
        if diff != 0 {
            return Err("preloaded D32 does not match requested bits".into());
        }
    }
    timer::wait(&g, driver::submit(&g, &actual, &t, None)?)?;
    check::verify(
        "verify",
        mode,
        state,
        &truth,
        &check::pixels(&g, &t)?,
        seed.as_deref(),
    )?;
    drop(truth);
    drop(seed);
    driver::run(
        &g,
        &actual,
        [t, host::target(&g)?],
        prime.as_ref(),
        warmup,
        samples,
    )?;
    println!(
        "result=passed mode={mode} state={state} samples={samples} diagnostic_only={} prime_timed_on_wall={primed}",
        primed || mode.starts_with("sw-")
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn matched_primes_distinguish_readonly_truth_from_predecessor() {
        let input = [0, 1, 0.0042f32.to_bits(), 1f32.to_bits()];
        assert_eq!(seed("fixed-truth", &input).unwrap(), input);
        assert_eq!(
            seed("load-truth-less", &input).unwrap(),
            [0, 0, input[2] - 1, input[3] - 1]
        );
        assert_eq!(seed("load-zero-any", &input).unwrap(), [0; 4]);
        assert_eq!(seed("fixed-solid", &input).unwrap(), [1f32.to_bits(); 4]);
        assert!(seed("tree-less", &input).is_none());
    }
    #[test]
    fn no_force_fallback_is_still_fixed_only_no_frag_depth() {
        for name in ["fixed-zero", "fixed-truth", "fixed-solid"] {
            let src = host::code(name, false);
            assert!(!src.contains("@early_depth_test") && !src.contains("@builtin(frag_depth)"));
            let parsed = naga::front::wgsl::parse_str(&src).unwrap();
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&parsed)
            .unwrap();
        }
    }
}

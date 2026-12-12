//! 固定检修闸、M4 Vulkan 的片元归因实验，不是产品渲染器，也不修改冻结源。
//! `gate_dda_rca MODE open|closed WARMUP SAMPLES`；counts/counts-tight 允许 0 0，
//! 永远只清零并绘制一次计数帧，不计时。其余每个样本有 GPU + 独立无查询墙钟。
use bootstarp_render::OffscreenDevice;
use std::{env, error::Error};
pub use voxel_render::scene; // 冻结 image.rs/draw.rs 的原 crate 路径。

#[path = "gate_dda_rca/check.rs"]
mod check;
#[path = "gate_dda_rca/counters.rs"]
mod counters;
#[path = "gate_dda_rca/driver.rs"]
mod driver;
#[allow(dead_code)]
#[path = "tree64_preview/fixture.rs"]
mod fixture;
#[path = "gate_dda_rca/frame.rs"]
mod frame;
#[path = "gate_ab/verify.rs"]
mod gate_verify;
#[path = "gate_dda_rca/mask.rs"]
mod mask;
#[path = "gate_dda_rca/next.rs"]
mod next;
#[path = "gate_dda_rca/tight.rs"]
mod tight;
#[allow(dead_code)]
#[path = "gate_gpu_ab/timer.rs"]
mod timer;
#[path = "gate_dda_rca/variants.rs"]
mod variants;

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const WGSL: &str = include_str!("../src/gpu/tree64/tree64.wgsl");
const MODES: &[&str] = &[
    "native",
    "full",
    "proxy",
    "walk",
    "lookup",
    "fast-full",
    "lookup-fast",
    "compact",
    "winner",
    "counts",
    "tight",
    "tight-lookup-fast",
    "counts-tight",
    "cull",
    "face-mask",
    "tight-mask",
    "dda-next",
    "tight-lookup-fast-next",
];

fn counts(mode: &str) -> bool {
    matches!(mode, "counts" | "counts-tight")
}

fn native_reference(
    g: &OffscreenDevice,
    native: &frame::Native,
    open: bool,
) -> Result<check::Pixels> {
    use frame::Render;
    let target = frame::Target::new(g, false)?;
    let mut enc = g.device.create_command_encoder(&Default::default());
    native.encode(g, &mut enc, &target)?;
    let sub = g
        .queue
        .submit([enc.finish()])
        .ok_or("RCA reference submission failed")?;
    timer::wait(g, sub)?;
    let (id, _, _, depth) = target.textures();
    gate_verify::check(g, id, depth, false, open)?;
    check::pixels(g, &target)
}

fn main() -> Result<()> {
    let [mode, state, warmup, samples]: [String; 4] = env::args()
        .skip(1)
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| "用法：gate_dda_rca MODE open|closed WARMUP SAMPLES")?;
    if !MODES.contains(&mode.as_str()) {
        return Err(format!("unknown mode {mode}; available: {MODES:?}").into());
    }
    let open = match state.as_str() {
        "open" => true,
        "closed" => false,
        _ => return Err("state must be open or closed".into()),
    };
    let warmup: usize = warmup.parse()?;
    let samples: usize = samples.parse()?;
    if !counts(&mode) && (warmup == 0 || samples == 0 || warmup.checked_add(samples).is_none()) {
        return Err("timed modes require positive non-overflowing WARMUP/SAMPLES".into());
    }
    let gpu = pollster::block_on(timer::device())?;
    let mut m = fixture::gate();
    if open {
        fixture::remove_panel(&mut m);
    }
    let source = m.snapshot();
    let count = counts(&mode);
    let compact = mode == "compact";
    println!(
        "setup mode={mode} state={state} size={}x{} revision={} occupied={} attachment_bytes_per_pixel={} timing={} warmup={} samples={} gpu_boundary={} period_ns={} producer_wait_before_separate_resolve={} throughput_inflight_max={} throughput_window_frames={} throughput_query=false throughput_readback=false present=false",
        fixture::W,
        fixture::H,
        source.version(),
        source.occupied_voxels(),
        if compact { 20 } else { 28 },
        !count,
        if count { 0 } else { warmup },
        if count { 0 } else { samples },
        if count {
            "none"
        } else {
            timer::Bracket::MarkerEnd.name()
        },
        gpu.queue.get_timestamp_period(),
        !count,
        if count { 0 } else { 2 },
        if count { 0 } else { 8 }
    );
    let native = frame::Native::new(&gpu, &source)?;
    let reference = native_reference(&gpu, &native, open)?;
    let renderer: Box<dyn frame::Render> = if mode == "native" {
        Box::new(native)
    } else {
        drop(native);
        Box::new(frame::Probe::new(&gpu, &source, &mode, &reference)?)
    };
    let target = frame::Target::new(&gpu, compact)?;
    let mut first = gpu.device.create_command_encoder(&Default::default());
    if count {
        first.clear_buffer(
            renderer.counters().ok_or("missing counter buffer")?,
            0,
            None,
        );
    }
    renderer.encode(&gpu, &mut first, &target)?;
    let sub = gpu
        .queue
        .submit([first.finish()])
        .ok_or("RCA verification draw submission failed")?;
    timer::wait(&gpu, sub)?;
    let exact = check::compare(&mode, &state, &reference, &check::pixels(&gpu, &target)?);
    let require_exact = !matches!(
        mode.as_str(),
        "proxy"
            | "walk"
            | "fast-full"
            | "lookup-fast"
            | "tight-lookup-fast"
            | "tight-lookup-fast-next"
    );
    if require_exact && !exact {
        return Err(format!("{mode}: attachment equivalence gate failed; refusing samples").into());
    }
    if count {
        let words = check::counter_words(&gpu, renderer.counters().unwrap())?;
        if words.len() != counters::WORDS {
            return Err("invalid counter allocation".into());
        }
        counters::emit(&words);
        println!(
            "result=passed mode={mode} state={state} exact={exact} measured_frames=0 counted_frames=1"
        );
        return Ok(());
    }
    drop(reference);
    driver::run(
        &gpu,
        &*renderer,
        [target, frame::Target::new(&gpu, compact)?],
        warmup,
        samples,
    )?;
    println!("result=passed mode={mode} state={state} exact={exact} samples={samples}");
    Ok(())
}

//! 同一检修闸、同一静止相机；一次进程只跑一个后端和一个状态。
//! `gate_gpu_ab mesh|tree closed|open WARMUP SAMPLES`（macOS 用 run-with-vulkan.sh）。
//! SAMPLES 同时是 GPU 实帧样本数、无 query 的 8 帧吞吐窗口数，不把 FPS 当 GPU 时间。
//! 另加 `--probe encoder|marker-begin|marker-end` 可比较同场 1×/8× 负载及独立墙钟；
//! 探针绝不输出正式结果。M4 / MoltenVK 的裸 encoder 与 end→begin 均未通过标度检验。
use std::{env, error::Error, time::Instant};

use bootstarp_render::OffscreenDevice;

#[allow(dead_code)]
#[path = "tree64_preview/fixture.rs"]
mod fixture;
#[path = "gate_ab/verify.rs"]
mod gate_verify;
#[path = "gate_gpu_ab/render.rs"]
mod render;
#[path = "gate_gpu_ab/timer.rs"]
mod timer;

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const SLOTS: usize = 2;
const WINDOW: usize = 8;
const USAGE: &str = "用法：gate_gpu_ab mesh|tree closed|open WARMUP SAMPLES [--probe encoder|marker-begin|marker-end]（两个计数均须为正整数）";

/// 正式帧恰好一个原有 render pass。GPU 括号自前 marker 完成至后 marker 完成，
/// 包含一个尾部 1px marker；不包含 prepare、CPU 编码、submit 或读 query 的墙钟。
/// 空区间跟在同一 producer 中，不改动场景附件，不从 draw 中减去。
fn submit_frame(
    gpu: &OffscreenDevice,
    path: &mut dyn render::Path,
    slot: usize,
    timer: Option<&timer::GpuTimer>,
) -> Result<wgpu::SubmissionIndex> {
    submit_draws(gpu, path, slot, timer, 1)
}

fn submit_draws(
    gpu: &OffscreenDevice,
    path: &mut dyn render::Path,
    slot: usize,
    timer: Option<&timer::GpuTimer>,
    draws: usize,
) -> Result<wgpu::SubmissionIndex> {
    path.prepare(gpu)?;
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    if let Some(t) = timer {
        t.start(&mut enc, 0);
    }
    for _ in 0..draws {
        path.encode(gpu, &mut enc, slot)?;
    }
    if let Some(t) = timer {
        t.end(&mut enc, 1);
        t.start(&mut enc, 2);
        t.end(&mut enc, 3);
    }
    let submission = gpu
        .queue
        .submit([enc.finish()])
        .ok_or("gate draw submission failed")?;
    path.after_submit(&gpu.queue);
    Ok(submission)
}

/// 计时从准备第一帧前开始，含编码、提交、after_submit、限流和最后一个 submission 完成。
/// slot 重用前才等待该 slot（不是等最新一帧）。末帧完成蕴含同一队列中此前提交均已完成。
fn offscreen_window(
    gpu: &OffscreenDevice,
    path: &mut dyn render::Path,
    frames: usize,
) -> Result<u128> {
    let mut inflight = [None, None];
    let t0 = Instant::now();
    for i in 0..frames {
        let slot = i % SLOTS;
        if let Some(previous) = inflight[slot].take() {
            timer::wait(gpu, previous)?;
        }
        inflight[slot] = Some(submit_frame(gpu, path, slot, None)?);
    }
    timer::wait(gpu, inflight[(frames - 1) % SLOTS].take().unwrap())?;
    Ok(t0.elapsed().as_nanos())
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let (main_args, probe) = match args.as_slice() {
        [_, _, _, _] => (args.as_slice(), None),
        [_, _, _, _, opt, mode] if opt == "--probe" => {
            let mode = match mode.as_str() {
                "encoder" => timer::Bracket::Encoder,
                "marker-begin" => timer::Bracket::MarkerBegin,
                "marker-end" => timer::Bracket::MarkerEnd,
                _ => return Err(USAGE.into()),
            };
            (&args[..4], Some(mode))
        }
        _ => return Err(USAGE.into()),
    };
    let [path_name, state, warmup, samples] = main_args else {
        unreachable!()
    };
    let (mesh, open) = (
        match path_name.as_str() {
            "mesh" => true,
            "tree" => false,
            _ => return Err(USAGE.into()),
        },
        match state.as_str() {
            "closed" => false,
            "open" => true,
            _ => return Err(USAGE.into()),
        },
    );
    let count = |s: &str| s.parse::<usize>().ok().filter(|&n| n > 0).ok_or(USAGE);
    let (warmup, samples) = (count(warmup)?, count(samples)?);
    let total = warmup.checked_add(samples).ok_or(USAGE)?;
    let gpu = pollster::block_on(timer::device())?;
    let bracket = probe.unwrap_or(timer::Bracket::MarkerEnd);
    let timer = timer::GpuTimer::new(&gpu, bracket)?;
    println!(
        "setup path={path_name} state={state} size={}x{} samples={samples} warmup_frames_per_phase={warmup} gpu_inflight=1 throughput_inflight_max={SLOTS} throughput_window_frames={WINDOW} target_sets={SLOTS} attachment_bytes_per_pixel={} gpu_boundary={} trailing_1px_clear_store_in_interval={} period_ns={} producer_wait_before_separate_resolve=true empty_control=same_producer_after_draw subtract_empty=false throughput_query=false throughput_readback=false present=false mode={}",
        fixture::W,
        fixture::H,
        if mesh { 20 } else { 28 },
        bracket.name(),
        matches!(bracket, timer::Bracket::MarkerEnd),
        timer.period_ns,
        if probe.is_some() {
            "scale_probe"
        } else {
            "measurement"
        }
    );
    let mut model = fixture::gate();
    if open {
        fixture::remove_panel(&mut model);
    }
    let source = model.snapshot();
    println!(
        "model revision={} occupied={}",
        source.version(),
        source.occupied_voxels()
    );
    let mut path = render::create(&gpu, &source, mesh)?;

    // 首次实际使用两套 target，排除附件懒初始化；只读回第一套做全图 gate。
    for slot in 0..SLOTS {
        timer::wait(&gpu, submit_frame(&gpu, &mut *path, slot, None)?)?;
    }
    let (id, depth) = path.textures(0);
    gate_verify::check(&gpu, id, depth, mesh, open)?;

    if probe.is_some() {
        let mut previous = None;
        for i in 0..total {
            for n in if i % 2 == 0 { [1, 8] } else { [8, 1] } {
                let sub = submit_draws(&gpu, &mut *path, i % SLOTS, Some(&timer), n)?;
                let q = timer.read_after_producer(&gpu, sub)?;
                timer::validate(q, previous)?;
                previous = Some(q);
                let t0 = Instant::now();
                let plain = submit_draws(&gpu, &mut *path, i % SLOTS, None, n)?;
                timer::wait(&gpu, plain)?;
                let ns = t0.elapsed().as_nanos();
                if i >= warmup {
                    println!(
                        "scale_probe index={} draws={n} raw_ticks={q:?} draw_ns={:.3} empty_ns={:.3} unqueried_producer_wall_ns={ns}",
                        i - warmup,
                        (q[1] - q[0]) as f64 * timer.period_ns,
                        (q[3] - q[2]) as f64 * timer.period_ns
                    );
                }
            }
        }
        println!(
            "probe_result=diagnostic_only path={path_name} state={state} boundary={}",
            bracket.name()
        );
        return Ok(());
    }

    // 复用查询槽，但每帧严格序列化；上帧的 end/control 不能冒充下一帧的 ticks。
    let mut previous = None;
    let mut timestamps = Vec::with_capacity(samples);
    for i in 0..total {
        let sub = submit_frame(&gpu, &mut *path, i % SLOTS, Some(&timer))?;
        let ticks = timer.read_after_producer(&gpu, sub)?;
        timer::validate(ticks, previous).map_err(|err| format!("GPU sample {i}: {err}"))?;
        previous = Some(ticks);
        if i >= warmup {
            timestamps.push(ticks);
        }
    }
    // 吞吐窗口不创建 query、不编码 marker、不读纹理或缓冲；两种模式均重新预热。
    offscreen_window(&gpu, &mut *path, warmup)?;
    let mut wall = Vec::with_capacity(samples);
    for _ in 0..samples {
        wall.push(offscreen_window(&gpu, &mut *path, WINDOW)?);
    }
    // 不在计时窗口打印；保留原始 tick 和原始纳秒时长，便于独立统计。
    for (index, [start, end, a, b]) in timestamps.into_iter().enumerate() {
        println!(
            "gpu_sample index={index} start_tick={start} end_tick={end} gpu_ns={:.3}",
            (end - start) as f64 * timer.period_ns
        );
        println!(
            "empty_sample index={index} start_tick={a} end_tick={b} gpu_ns={:.3}",
            (b - a) as f64 * timer.period_ns
        );
    }
    for (index, ns) in wall.into_iter().enumerate() {
        println!("throughput_window index={index} frames={WINDOW} wall_ns={ns}");
    }
    println!("result=passed path={path_name} state={state} samples={samples}");
    Ok(())
}

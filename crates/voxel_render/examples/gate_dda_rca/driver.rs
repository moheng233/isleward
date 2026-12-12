//! 与冻结 gate_gpu_ab 相同的端点、producer/resolve 同步和八帧双槽墙钟。
use super::{
    Result,
    frame::{Render, Target},
    timer,
};
use bootstarp_render::OffscreenDevice;
use std::time::Instant;

fn submit(
    g: &OffscreenDevice,
    r: &dyn Render,
    target: &Target,
    timer: Option<&timer::GpuTimer>,
) -> Result<wgpu::SubmissionIndex> {
    let mut enc = g.device.create_command_encoder(&Default::default());
    if let Some(t) = timer {
        t.start(&mut enc, 0);
    }
    r.encode(g, &mut enc, target)?;
    if let Some(t) = timer {
        t.end(&mut enc, 1);
        t.start(&mut enc, 2);
        t.end(&mut enc, 3);
    }
    g.queue
        .submit([enc.finish()])
        .ok_or_else(|| "RCA draw submission failed".into())
}

fn window(g: &OffscreenDevice, r: &dyn Render, targets: &[Target; 2], n: usize) -> Result<u128> {
    let mut pending = [None, None];
    let t0 = Instant::now();
    for i in 0..n {
        let slot = i % 2;
        if let Some(prev) = pending[slot].take() {
            timer::wait(g, prev)?;
        }
        pending[slot] = Some(submit(g, r, &targets[slot], None)?);
    }
    timer::wait(g, pending[(n - 1) % 2].take().unwrap())?;
    Ok(t0.elapsed().as_nanos())
}

pub fn run(
    g: &OffscreenDevice,
    r: &dyn Render,
    targets: [Target; 2],
    warmup: usize,
    samples: usize,
) -> Result<()> {
    // 第二套附件首次初始化也在预热、采样之外。第一套已在校验使用。
    timer::wait(g, submit(g, r, &targets[1], None)?)?;
    let t = timer::GpuTimer::new(g, timer::Bracket::MarkerEnd)?;
    let mut raw = Vec::with_capacity(samples);
    let mut prev = None;
    for i in 0..warmup + samples {
        let q = t.read_after_producer(g, submit(g, r, &targets[i % 2], Some(&t))?)?;
        timer::validate(q, prev).map_err(|e| format!("timestamp sample {i}: {e}"))?;
        prev = Some(q);
        if i >= warmup {
            raw.push(q);
        }
    }
    window(g, r, &targets, warmup)?;
    let mut wall = Vec::with_capacity(samples);
    for _ in 0..samples {
        wall.push(window(g, r, &targets, 8)?);
    }
    for (i, [a, b, c, d]) in raw.into_iter().enumerate() {
        println!(
            "gpu_sample index={i} start_tick={a} end_tick={b} gpu_ns={:.3}",
            (b - a) as f64 * t.period_ns
        );
        println!(
            "empty_sample index={i} start_tick={c} end_tick={d} gpu_ns={:.3}",
            (d - c) as f64 * t.period_ns
        );
    }
    for (i, ns) in wall.into_iter().enumerate() {
        println!("throughput_window index={i} frames=8 wall_ns={ns}");
    }
    Ok(())
}

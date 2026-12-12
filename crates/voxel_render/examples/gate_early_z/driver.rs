//! GPU query：预填完成后另 submit 纯场景 producer。吞吐：若有预填，每帧实际生成，
//! 同一队列 prime→draw（不逐帧 CPU 等待）；相应墙钟是诊断组合成本，不是生产吞吐。
use super::{
    Result,
    host::{Scene, Target},
    prime::Prime,
    timer,
};
use bootstarp_render::OffscreenDevice;
use std::time::Instant;

pub fn prime(g: &OffscreenDevice, p: &Prime, t: &Target) -> Result<wgpu::SubmissionIndex> {
    let mut e = g.device.create_command_encoder(&Default::default());
    p.encode(&mut e, &t.textures()[2].create_view(&Default::default()));
    g.queue
        .submit([e.finish()])
        .ok_or_else(|| "early-Z depth priming submission failed".into())
}
pub fn submit(
    g: &OffscreenDevice,
    s: &Scene<'_>,
    t: &Target,
    q: Option<&timer::GpuTimer>,
) -> Result<wgpu::SubmissionIndex> {
    let mut e = g.device.create_command_encoder(&Default::default());
    if let Some(b) = s.audit.as_ref() {
        e.clear_buffer(b, 0, None);
    }
    if let Some(q) = q {
        q.start(&mut e, 0);
    }
    s.encode(g, &mut e, t)?;
    if let Some(q) = q {
        q.end(&mut e, 1);
        q.start(&mut e, 2);
        q.end(&mut e, 3);
    }
    g.queue
        .submit([e.finish()])
        .ok_or_else(|| "early-Z draw submission failed".into())
}
fn window(
    g: &OffscreenDevice,
    s: &Scene<'_>,
    ts: &[Target; 2],
    p: Option<&Prime>,
    n: usize,
) -> Result<u128> {
    let mut pending = [None, None];
    let wall = Instant::now();
    for i in 0..n {
        let k = i % 2;
        if let Some(prev) = pending[k].take() {
            timer::wait(g, prev)?;
        }
        if let Some(p) = p {
            prime(g, p, &ts[k])?;
        }
        pending[k] = Some(submit(g, s, &ts[k], None)?);
    }
    timer::wait(g, pending[(n - 1) % 2].take().unwrap())?;
    Ok(wall.elapsed().as_nanos())
}
pub fn run(
    g: &OffscreenDevice,
    s: &Scene<'_>,
    ts: [Target; 2],
    prime_pass: Option<&Prime>,
    warmup: usize,
    samples: usize,
) -> Result<()> {
    assert!(s.audit.is_none());
    if let Some(p) = prime_pass {
        timer::wait(g, prime(g, p, &ts[1])?)?;
    }
    timer::wait(g, submit(g, s, &ts[1], None)?)?;
    let q = timer::GpuTimer::new(g, timer::Bracket::MarkerEnd)?;
    let mut raw = Vec::with_capacity(samples);
    let mut previous = None;
    for i in 0..warmup + samples {
        let t = &ts[i % 2];
        if let Some(p) = prime_pass {
            timer::wait(g, prime(g, p, t)?)?;
        }
        let ticks = q.read_after_producer(g, submit(g, s, t, Some(&q))?)?;
        timer::validate(ticks, previous)?;
        previous = Some(ticks);
        if i >= warmup {
            raw.push(ticks);
        }
    }
    window(g, s, &ts, prime_pass, warmup)?;
    let mut wall = Vec::with_capacity(samples);
    for _ in 0..samples {
        wall.push(window(g, s, &ts, prime_pass, 8)?);
    }
    for (i, [a, b, c, d]) in raw.into_iter().enumerate() {
        println!(
            "gpu_sample index={i} start_tick={a} end_tick={b} gpu_ns={:.3}",
            (b - a) as f64 * q.period_ns
        );
        println!(
            "empty_sample index={i} start_tick={c} end_tick={d} gpu_ns={:.3}",
            (d - c) as f64 * q.period_ns
        );
    }
    for (i, ns) in wall.into_iter().enumerate() {
        println!(
            "throughput_window index={i} frames=8 wall_ns={ns} includes_prime={}",
            prime_pass.is_some()
        );
    }
    Ok(())
}

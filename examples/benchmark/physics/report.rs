use super::{Counters, Options, Result, WARMUP};
use isleward_bench::{Run, quantiles};
use std::{
    io::{self, Write},
    time::Duration,
};

fn ns(d: Duration) -> u64 {
    d.as_nanos() as u64
}
fn number(n: Option<u64>) -> String {
    n.map_or_else(|| "null".into(), |v| v.to_string())
}

pub(super) fn print(
    options: &Options,
    round: usize,
    deck: &str,
    construction: Duration,
    run: &Run<Counters>,
) -> Result<()> {
    let mut out = io::BufWriter::new(io::stdout().lock());
    let frames = run.samples.len();
    let fps = frames as f64 / run.elapsed.as_secs_f64();
    let label = format!("\"scenario\":\"physics\",\"round\":{round},\"deck\":\"{deck}\"");
    if options.jsonl {
        writeln!(
            out,
            "{{\"record\":\"run_start\",{label},\"width\":{},\"height\":{},\"aa\":\"{}\",\"ssao\":{},\"construction_init_ns\":{},\"warmup\":{WARMUP},\"max_in_flight\":{},\"gpu_timing\":{}}}",
            options.width,
            options.height,
            options.aa.as_str(),
            options.ssao,
            ns(construction),
            options.plan.max_in_flight(),
            options.gpu
        )?;
    } else {
        writeln!(
            out,
            "物理 / {deck} / 第 {round} 轮 / {}×{}，施工管线初始化 {:.2} ms，预热 {WARMUP} 帧，实测 {frames} 帧，离屏 {fps:.1} 帧/秒",
            options.width,
            options.height,
            construction.as_secs_f64() * 1e3
        )?;
    }
    let metrics = [
        "logic",
        "render_host",
        "host",
        "interval",
        "throttle",
        "scene_gpu",
    ];
    let mut series = metrics.map(|_| Vec::with_capacity(frames));
    for (tick, f) in run.samples.iter().enumerate() {
        let c = &f.counters;
        let values = [
            Some(ns(f.logic)),
            Some(ns(f.host - f.logic)),
            Some(ns(f.host)),
            f.interval.map(ns),
            Some(ns(f.throttle)),
            run.gpu_ns(tick),
        ];
        for (samples, value) in series.iter_mut().zip(values) {
            samples.extend(value);
        }
        if options.jsonl {
            write!(
                out,
                "{{\"record\":\"frame\",{label},\"tick\":{tick},\"event\":\"{}\",\"committed\":{},\"entities\":{},\"parts\":{},\"support\":{}",
                c.event,
                c.committed,
                c.entities,
                c.parts,
                number(c.support)
            )?;
            for (metric, value) in metrics.into_iter().zip(values) {
                write!(out, ",\"{metric}_ns\":{}", number(value))?;
            }
            writeln!(out, "}}")?;
        } else if c.event != "none" {
            writeln!(
                out,
                "tick={tick} event={} committed={} entities={} parts={} support={} logic_ns={} host_ns={} scene_gpu_ns={}",
                c.event,
                c.committed,
                c.entities,
                c.parts,
                number(c.support),
                ns(f.logic),
                ns(f.host),
                number(run.gpu_ns(tick))
            )?;
        }
    }
    for (metric, samples) in metrics.into_iter().zip(series) {
        let n = samples.len();
        if n == 0 {
            continue;
        }
        let [a, b, c, d] = quantiles(samples);
        if options.jsonl {
            writeln!(
                out,
                "{{\"record\":\"summary\",{label},\"metric\":\"{metric}\",\"samples\":{n},\"p50_ns\":{a},\"p95_ns\":{b},\"p99_ns\":{c},\"max_ns\":{d}}}"
            )?;
        } else {
            writeln!(
                out,
                "metric={metric} samples={n} p50_ns={a} p95_ns={b} p99_ns={c} max_ns={d}"
            )?;
        }
    }
    if options.jsonl {
        let timing = run
            .gpu
            .as_ref()
            .map_or_else(|| "null".into(), ToString::to_string);
        writeln!(
            out,
            "{{\"record\":\"run_end\",{label},\"frames\":{frames},\"elapsed_ns\":{},\"offscreen_fps\":{fps:.3},\"gpu_timing\":{timing}}}",
            ns(run.elapsed)
        )?;
    } else if let Some(timing) = &run.gpu {
        writeln!(out, "{timing}")?;
    }
    out.flush()?;
    Ok(())
}

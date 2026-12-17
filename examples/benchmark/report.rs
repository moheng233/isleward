use super::{Options, ROUND, Result, WARMUP, timing::GpuTimingReport};
use std::{
    io::{self, Write},
    time::Duration,
};
use voxel_render::gpu::compiled::SceneStats;

pub(super) struct Frame {
    pub phase: &'static str,
    pub revision: u64,
    pub interval: Option<Duration>,
    pub throttle: Duration,
    pub host: Duration,
    pub logic: Duration,
    pub chunks: u64,
    pub upload: u64,
    pub waits: u64,
}

fn ns(d: Duration) -> u64 {
    d.as_nanos() as u64
}

fn quantiles(mut values: Vec<u64>) -> [u64; 4] {
    values.sort_unstable();
    [50, 95, 99, 100].map(|p| values[(values.len() * p).div_ceil(100) - 1])
}

fn number(value: Option<u64>) -> String {
    value.map_or_else(|| "null".into(), |n| n.to_string())
}

fn json_string(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\0'..='\x1f' => out.push_str(&format!("\\u{:04x}", c as u32)),
            _ => out.push(c),
        }
    }
    out.push('"');
    out
}

pub(super) fn print(
    options: &Options,
    adapter: &wgpu::AdapterInfo,
    frames: &[Frame],
    elapsed: Duration,
    stats: &SceneStats,
    timing: Option<&GpuTimingReport>,
) -> Result<()> {
    let mut out = io::BufWriter::new(io::stdout().lock());
    let gpu = |i: usize| timing.and_then(|r| r.frame_ns[i]);
    let (w, h, aa, ssao, rounds) = (
        options.width,
        options.height,
        options.aa.as_str(),
        options.ssao,
        options.rounds,
    );
    let build = if cfg!(debug_assertions) {
        "debug"
    } else {
        "release"
    };
    let count = frames.len();
    let depth = options.max_in_flight();
    let throughput = count as f64 / elapsed.as_secs_f64();
    if options.jsonl {
        writeln!(
            out,
            "{{\"record\":\"run_start\",\"scenario\":\"workshop\",\"build\":\"{build}\",\"adapter\":{},\"backend\":\"{:?}\",\"driver\":{},\"width\":{w},\"height\":{h},\"aa\":\"{aa}\",\"ssao\":{ssao},\"warmup\":{WARMUP},\"rounds\":{rounds},\"frames_per_round\":{ROUND},\"max_in_flight\":{depth},\"gpu_timing\":{}}}",
            json_string(&adapter.name),
            adapter.backend,
            json_string(&adapter.driver_info),
            options.gpu
        )?;
        for (i, f) in frames.iter().enumerate() {
            writeln!(
                out,
                "{{\"record\":\"frame\",\"tick\":{},\"phase\":\"{}\",\"revision\":{},\"interval_ns\":{},\"throttle_ns\":{},\"host_ns\":{},\"logic_ns\":{},\"render_host_ns\":{},\"scene_gpu_ns\":{},\"compiled_chunks\":{},\"input_bytes\":{},\"compile_waits\":{}}}",
                i + 1,
                f.phase,
                f.revision,
                number(f.interval.map(ns)),
                ns(f.throttle),
                ns(f.host),
                ns(f.logic),
                ns(f.host - f.logic),
                number(gpu(i)),
                f.chunks,
                f.upload,
                f.waits
            )?;
        }
    } else {
        writeln!(
            out,
            "工坊 / {build} / {} {:?} / {w}x{h} / AA {aa} / SSAO {ssao}",
            adapter.name, adapter.backend
        )?;
        writeln!(
            out,
            "预热 {WARMUP} 帧，实测 {rounds} 轮共 {count} 帧，最多 {depth} 帧在途。离屏吞吐 {throughput:.1} 帧/秒（含最后一帧完成等待，不含呈现）"
        )?;
        writeln!(
            out,
            "阶段   指标 (ms)       样本       p50       p95       p99       max"
        )?;
    }
    for phase in ["still", "orbit", "edit", "all"] {
        let items = frames
            .iter()
            .enumerate()
            .filter(|(_, f)| phase == "all" || f.phase == phase);
        for (metric, values) in [
            (
                "interval",
                items
                    .clone()
                    .filter_map(|(_, f)| f.interval.map(ns))
                    .collect::<Vec<_>>(),
            ),
            (
                "throttle",
                items.clone().map(|(_, f)| ns(f.throttle)).collect(),
            ),
            ("host", items.clone().map(|(_, f)| ns(f.host)).collect()),
            ("logic", items.clone().map(|(_, f)| ns(f.logic)).collect()),
            (
                "render_host",
                items.clone().map(|(_, f)| ns(f.host - f.logic)).collect(),
            ),
            (
                "scene_gpu",
                items.clone().filter_map(|(i, _)| gpu(i)).collect(),
            ),
        ] {
            let n = values.len();
            if n == 0 {
                continue;
            }
            let q = quantiles(values);
            if options.jsonl {
                writeln!(
                    out,
                    "{{\"record\":\"summary\",\"phase\":\"{phase}\",\"metric\":\"{metric}\",\"samples\":{n},\"p50_ns\":{},\"p95_ns\":{},\"p99_ns\":{},\"max_ns\":{}}}",
                    q[0], q[1], q[2], q[3]
                )?;
            } else {
                let [a, b, c, d] = q.map(|n| n as f64 / 1e6);
                writeln!(
                    out,
                    "{phase:6} {metric:13} {n:5} {a:9.3} {b:9.3} {c:9.3} {d:9.3}"
                )?;
            }
        }
    }
    let chunks: u64 = frames.iter().map(|f| f.chunks).sum();
    let bytes: u64 = frames.iter().map(|f| f.upload).sum();
    let waits: u64 = frames.iter().map(|f| f.waits).sum();
    if options.jsonl {
        let clock = timing.map_or_else(|| "null".into(), ToString::to_string);
        writeln!(
            out,
            "{{\"record\":\"run_end\",\"frames\":{count},\"elapsed_ns\":{},\"offscreen_fps\":{throughput:.3},\"compiled_chunks\":{chunks},\"input_bytes\":{bytes},\"compile_waits\":{waits},\"final_revision\":{},\"final_pages\":{},\"final_chunks\":{},\"final_quads\":{},\"final_slopes\":{},\"geometry_bytes\":{},\"peak_work_bytes\":{},\"gpu_timing\":{clock}}}",
            ns(elapsed),
            frames.last().unwrap().revision,
            stats.pages,
            stats.chunks,
            stats.quads,
            stats.slopes,
            stats.geometry_bytes,
            stats.peak_work_bytes
        )?;
    } else {
        writeln!(
            out,
            "重编 {chunks} 块，输入 {bytes} B，编译显式等待 {waits} 次；终态 {} 页、{} 块、{} 矩形、{} 坡面、{} B 几何。",
            stats.pages, stats.chunks, stats.quads, stats.slopes, stats.geometry_bytes
        )?;
        writeln!(
            out,
            "interval 为相邻提交返回间隔，throttle 为队列限流等待，host 为逻辑开始至渲染提交（含 HUD，不含限流）。"
        )?;
        if let Some(r) = timing {
            if r.failure.is_some() {
                writeln!(out, "{r}")?;
            } else {
                writeln!(
                    out,
                    "scene_gpu 已校准：GBuffer 至光照或 AA 结束，不含编译、HUD 和呈现。"
                )?;
            }
        }
    }
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantiles_use_nearest_rank_even_for_small_samples() {
        assert_eq!(quantiles(vec![9, 7, 1, 2]), [2, 9, 9, 9]);
        assert_eq!(quantiles((1..=100).rev().collect()), [50, 95, 99, 100]);
    }
}

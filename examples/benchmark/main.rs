mod forest;
mod report;
mod timing;

use bootstarp_render::{GraphicsOptions, OffscreenDevice, profile};
use glam::{DVec3, IVec3};
use isleward::{placement::Action, workshop::Workshop};
use isleward_render::{AntiAliasing, ViewTiming};
use report::Frame;
use std::{
    collections::VecDeque,
    error::Error,
    time::{Duration, Instant},
};
use timing::GpuTiming;
use voxel::Symbol;

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
const WARMUP: usize = 30;
const STILL: usize = 60;
const MOTION: usize = 120;
const EDIT: usize = 120;
const ROUND: usize = STILL + MOTION + EDIT;
const HELP: &str =
    "benchmark [--rounds N] [--size WxH] [--aa off|fxaa|smaa] [--no-ssao] [--gpu-timing] [--jsonl] [--forest N [--lod-compare]]
--forest N：1..=100000 棵，单帧在途，全细节原始与紧凑布局各测林内和全景，每轮每机位 10 帧，输出 JSON 行摘要。
--lod-compare：固定紧凑布局，在 16/32/64 米实例页上分别对比全细节与投影分级。
默认 3 轮、2560x1440、SMAA、SSAO。离屏无休眠，最多两帧在途，预热 30 帧。
每轮静止 60 帧、环绕 120 帧、工坊建造/拆除/破坏 120 帧。--jsonl 输出逐帧记录。
--gpu-timing 限制为单帧在途，校准场景 GPU 用时（不含编译和 HUD）；校准失败时不报告 GPU 分位数并返回失败。";

struct Options {
    width: u32,
    height: u32,
    rounds: usize,
    aa: AntiAliasing,
    ssao: bool,
    gpu: bool,
    jsonl: bool,
    forest: Option<usize>,
    lod_compare: bool,
}

impl Options {
    fn max_in_flight(&self) -> usize {
        // The next frame's vertex work may overlap this frame's fragment work.
        if self.gpu || self.forest.is_some() {
            1
        } else {
            2
        }
    }

    fn parse(mut args: impl Iterator<Item = String>) -> Result<Option<Self>> {
        let mut options = Self {
            width: 2560,
            height: 1440,
            rounds: 3,
            aa: AntiAliasing::default(),
            ssao: true,
            gpu: false,
            jsonl: false,
            forest: None,
            lod_compare: false,
        };
        let mut seen = std::collections::HashSet::new();
        while let Some(arg) = args.next() {
            if !seen.insert(arg.clone()) {
                return Err(format!("重复参数：{arg}").into());
            }
            let mut value = || args.next().ok_or_else(|| format!("{arg} 缺少参数值"));
            match arg.as_str() {
                "--rounds" => options.rounds = value()?.parse()?,
                "--forest" => {
                    let n = value()?.parse()?;
                    if !(1..=100_000).contains(&n) {
                        return Err("森林规模须为 1..=100000".into());
                    }
                    options.forest = Some(n);
                }
                "--size" => {
                    let size = value()?;
                    let (w, h) = size.split_once('x').ok_or("分辨率格式应为 WxH")?;
                    options.width = w.parse()?;
                    options.height = h.parse()?;
                }
                "--aa" => options.aa = value()?.parse()?,
                "--no-ssao" => options.ssao = false,
                "--gpu-timing" => options.gpu = true,
                "--lod-compare" => options.lod_compare = true,
                "--jsonl" => options.jsonl = true,
                "--help" | "-h" => return Ok(None),
                _ => return Err(format!("未知参数：{arg}\n{HELP}").into()),
            }
        }
        if !(1..=100).contains(&options.rounds) || options.width == 0 || options.height == 0 {
            return Err("轮数须为 1..=100，宽高须为正数".into());
        }
        if options.lod_compare && options.forest.is_none() {
            return Err("--lod-compare 需要 --forest N".into());
        }
        let per_query = if options.forest.is_some() {
            forest::SAMPLES
        } else {
            ROUND
        };
        if options.gpu && timing::query_count((options.rounds * per_query) as u64).is_none() {
            return Err("GPU 计时查询槽不足，请减少 --rounds".into());
        }
        Ok(Some(options))
    }
}

fn step(host: &mut Workshop, frame: usize) -> Result<&'static str> {
    let tick = frame as u64 + 1;
    let phase = frame % ROUND;
    if phase == 0 {
        host.set_view(DVec3::new(0.3, -3.75, 1.62), DVec3::new(0.03, 0.3, 0.));
    }
    let name = if phase < STILL {
        "still"
    } else if phase < STILL + MOTION {
        let angle = std::f64::consts::TAU * (phase - STILL) as f64 / MOTION as f64;
        let (s, c) = angle.sin_cos();
        host.set_view(
            DVec3::new(4. * s, -4. * c, 1.62 + s),
            DVec3::new(0., 0.375, 0.5),
        );
        "orbit"
    } else {
        let edit = phase - STILL - MOTION;
        if edit == 0 {
            host.set_view(DVec3::new(0.3, -3.75, 1.62), DVec3::new(0., 0.375, 0.5));
        }
        let order = match edit {
            1 => Some((Action::Place, 8)),
            40 => Some((Action::Dismantle, 8)),
            50 => Some((Action::Destroy, 2)),
            _ => None,
        };
        if let Some((action, half)) = order {
            let cells = (0..8).flat_map(|z| {
                (2..4).flat_map(move |y| (-half..half).map(move |x| IVec3::new(x, y, z)))
            });
            let n = host.request(tick, action, Symbol::cube(31), cells)?;
            if n != half as usize * 32 {
                return Err(format!("第 {tick} 刻 {action:?} 实际接受 {n} 格").into());
            }
        }
        "edit"
    };
    host.advance(tick)?;
    Ok(name)
}

fn wait(d: &wgpu::Device, index: wgpu::SubmissionIndex) -> Result<()> {
    d.poll(wgpu::PollType::Wait {
        submission_index: Some(index),
        timeout: Some(Duration::from_secs(10)),
    })?;
    Ok(())
}

fn stamps(clock: Option<&GpuTiming>, frame: Option<usize>) -> ViewTiming<'_> {
    ViewTiming {
        begin: clock.and_then(|t| t.render_begin(frame)),
        end: clock.and_then(|t| t.render_end(frame)),
    }
}

fn main() -> Result<()> {
    let Some(options) = Options::parse(std::env::args().skip(1))? else {
        println!("{HELP}");
        return Ok(());
    };
    profile::start();
    let mut graphics = GraphicsOptions::default();
    if options.gpu {
        graphics = graphics.with_optional_timestamp_queries();
    }
    let gpu = OffscreenDevice::new_blocking(graphics)?;
    let (d, q) = (&gpu.device, &gpu.queue);
    let (width, height) = (options.width, options.height);
    if width.max(height) > d.limits().max_texture_dimension_2d {
        return Err("分辨率超过设备纹理上限".into());
    }
    let texture = d.create_texture(&wgpu::TextureDescriptor {
        label: Some("Workshop offscreen"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | if options.forest.is_some() {
                wgpu::TextureUsages::COPY_SRC
            } else {
                wgpu::TextureUsages::empty()
            },
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    if let Some(count) = options.forest {
        return forest::run(&gpu, &texture, &options, count);
    }
    let target = texture.create_view(&Default::default());
    let mut host = Workshop::new(d, FORMAT, width, height, options.aa);
    host.set_ssao(options.ssao);
    let count = options.rounds * ROUND;
    bootstarp_render::profile_plot!("Benchmark expected draws", WARMUP + count);
    let clock = options
        .gpu
        .then(|| GpuTiming::new(d, &gpu.adapter_info, count as u64));
    for i in 0..WARMUP {
        let marker = clock.as_ref().filter(|_| i + 1 == WARMUP);
        wait(d, host.render(d, q, &target, stamps(marker, None))?)?;
        profile::frame();
    }
    let mut stats = host.scene_stats().ok_or("预热未生成工坊场景")?;
    let mut frames = Vec::with_capacity(count);
    let max_in_flight = options.max_in_flight();
    let mut flight = VecDeque::with_capacity(max_in_flight);
    let start = Instant::now();
    let mut previous = start;
    for i in 0..count {
        let throttle = if flight.len() == max_in_flight {
            let at = Instant::now();
            wait(d, flight.pop_front().unwrap())?;
            at.elapsed()
        } else {
            Duration::ZERO
        };
        let begin = Instant::now();
        let phase = step(&mut host, i)?;
        let logic = Instant::now();
        flight.push_back(host.render(d, q, &target, stamps(clock.as_ref(), Some(i)))?);
        let end = Instant::now();
        let next = host.scene_stats().unwrap();
        let expected = 1
            + 3 * (i / ROUND) as u64
            + [31, 70, 110]
                .into_iter()
                .filter(|t| i % ROUND >= STILL + MOTION + t)
                .count() as u64;
        if host.model().version() != expected
            || host.published_revision() != Some(expected)
            || next.faults != 0
        {
            return Err(format!(
                "第 {} 刻版本或编译错误：预期 {expected}，模型 {}，绘制 {:?}，故障 {}",
                i + 1,
                host.model().version(),
                host.published_revision(),
                next.faults
            )
            .into());
        }
        frames.push(Frame {
            phase,
            revision: expected,
            interval: (i > 0).then_some(end - previous),
            throttle,
            host: end - begin,
            logic: logic - begin,
            chunks: next.compiled_chunks - stats.compiled_chunks,
            upload: next.input_bytes - stats.input_bytes,
            waits: next.compile_waits - stats.compile_waits,
        });
        stats = next;
        previous = end;
        profile::frame();
    }
    wait(d, flight.pop_back().unwrap())?;
    let elapsed = start.elapsed();
    host.finish_profile(d, q);
    let timing = clock.map(|clock| clock.finish(d, q, count));
    report::print(
        &options,
        &gpu.adapter_info,
        &frames,
        elapsed,
        &stats,
        timing.as_ref(),
    )?;
    if let Some(reason) = timing.and_then(|r| r.failure) {
        return Err(reason.into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn options_reject_invalid_workloads_instead_of_truncating_them() {
        for args in [
            "--rounds 0",
            "--size 0x480",
            "--size 1",
            "--aa none",
            "--aa",
            "--no-ssao --no-ssao",
            "--rounds 100 --gpu-timing",
            "--forest 0",
            "--forest 100001",
            "--lod-compare",
            "--forest 1 --lod-compare --lod-compare",
        ] {
            assert!(
                Options::parse(args.split_whitespace().map(str::to_owned)).is_err(),
                "{args}"
            );
        }
        let options = Options::parse(
            "--size 641x359 --rounds 1 --aa fxaa --no-ssao --jsonl --gpu-timing"
                .split_whitespace()
                .map(str::to_owned),
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            (options.width, options.height, options.rounds),
            (641, 359, 1)
        );
        assert_eq!(options.aa, AntiAliasing::Fxaa);
        assert!(options.gpu && options.jsonl && !options.ssao);
        assert_eq!(options.max_in_flight(), 1);
        let forest = Options::parse(
            "--forest 100000 --lod-compare"
                .split_whitespace()
                .map(str::to_owned),
        )
        .unwrap()
        .unwrap();
        assert_eq!(forest.forest, Some(100000));
        assert!(forest.lod_compare);
        let default = Options::parse(std::iter::empty()).unwrap().unwrap();
        assert_eq!(default.max_in_flight(), 2);
    }
}

//! E2③固定性能协议。fixture、反序进程与输出文件由调用者管理。

use crate::{Frame, Result};
use bootstarp_render::OffscreenDevice;
use std::{
    collections::VecDeque,
    io::Write,
    sync::{Arc, OnceLock, mpsc},
    time::{Duration, Instant},
};

pub const HEADER: &str = "stage,fixture,sample,position,k,t0,t1,period_ns,gpu_ns,stamp_status,submit_call_ns,call_start_to_callback_ns,submit_return_to_callback_ns,paired_start_ns";

const TIMEOUT: Duration = Duration::from_secs(30);
const IN_FLIGHT: usize = 2;
const TIMED_WARM: u32 = 24;
const TIMED_N: u32 = 400;
const CAL_WARM: u32 = 8;
const CAL_N: u32 = 24;
const CAL_K: [u32; 3] = [0, 1, 8];
const THROUGHPUT_WARM: usize = 12;
const THROUGHPUT_N: usize = 48;
const K: [u32; 3] = [1, 8, 32];
// 与 M1 formal throughput 相同；每个 K 在每个位置出现次数相等。
const ORDERS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [1, 2, 0],
    [2, 0, 1],
    [0, 2, 1],
    [2, 1, 0],
    [1, 0, 2],
];

fn encoder(g: &OffscreenDevice, label: &str) -> wgpu::CommandEncoder {
    g.device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) })
}

fn wait(g: &OffscreenDevice, submission: wgpu::SubmissionIndex) -> Result<()> {
    g.device.poll(wgpu::PollType::Wait {
        submission_index: Some(submission),
        timeout: Some(TIMEOUT),
    })?;
    Ok(())
}

struct Trial {
    start: Instant,
    returned: Instant,
    callback: Arc<OnceLock<Instant>>,
}

#[derive(Clone, Copy, Default)]
struct Wall {
    call: u64,
    from_start: u64,
    from_return: u64,
}

fn ns(end: Instant, start: Instant) -> Result<u64> {
    let elapsed = end
        .checked_duration_since(start)
        .ok_or("E2③ reversed monotonic CPU clock")?;
    Ok(u64::try_from(elapsed.as_nanos())?)
}

impl Trial {
    fn wall(&self) -> Result<Wall> {
        let end = *self.callback.get().ok_or("E2③ missing device callback")?;
        Ok(Wall {
            call: ns(self.returned, self.start)?,
            from_start: ns(end, self.start)?,
            from_return: ns(end, self.returned)?,
        })
    }
}

fn submit(
    g: &OffscreenDevice,
    command: wgpu::CommandBuffer,
) -> Result<(wgpu::SubmissionIndex, Trial)> {
    let callback = Arc::new(OnceLock::new());
    let cb = callback.clone();
    let start = Instant::now();
    let index = g.queue.submit([command]);
    let returned = Instant::now();
    let index = index.ok_or("E2 Resolve measured submission failed")?;
    g.queue.on_submitted_work_done(move || {
        let _ = cb.set(Instant::now());
    });
    Ok((
        index,
        Trial {
            start,
            returned,
            callback,
        },
    ))
}

struct Timeline {
    queries: wgpu::QuerySet,
    count: u32,
    period_ns: f64,
    resolved: wgpu::Buffer,
    mapped: wgpu::Buffer,
}

impl Timeline {
    fn new(g: &OffscreenDevice, count: u32) -> Result<Self> {
        if !(1..=wgpu::QUERY_SET_MAX_QUERIES).contains(&count) {
            return Err(format!("E2③ invalid timestamp query count: {count}").into());
        }
        let size = u64::from(count) * u64::from(wgpu::QUERY_SIZE);
        let buffer = |label, usage| {
            g.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        use wgpu::BufferUsages as U;
        Ok(Self {
            queries: g.device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("E2 Resolve unique marker end ticks"),
                ty: wgpu::QueryType::Timestamp,
                count,
            }),
            count,
            period_ns: f64::from(g.queue.get_timestamp_period()),
            resolved: buffer("E2 Resolve ticks resolve", U::QUERY_RESOLVE | U::COPY_SRC),
            mapped: buffer("E2 Resolve ticks readback", U::MAP_READ | U::COPY_DST),
        })
    }

    /// MoltenVK 可在同一个 producer 中 resolve 到陈旧 tick。只在整批 producer
    /// 完成后另提交一次 resolve/readback；回读不进入任何单样本窗口。
    fn read(&self, g: &OffscreenDevice) -> Result<Vec<u64>> {
        let mut enc = encoder(g, "E2 Resolve timestamps after completed producers");
        enc.resolve_query_set(&self.queries, 0..self.count, &self.resolved, 0);
        enc.copy_buffer_to_buffer(&self.resolved, 0, &self.mapped, 0, Some(self.mapped.size()));
        let submission = g
            .queue
            .submit([enc.finish()])
            .ok_or("E2 Resolve timestamp readback submission failed")?;
        let slice = self.mapped.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        wait(g, submission)?;
        rx.recv_timeout(TIMEOUT)??;
        let ticks = {
            let mapped = slice.get_mapped_range()?;
            let (words, tail) = mapped.as_chunks::<8>();
            if !tail.is_empty() || words.len() != self.count as usize {
                return Err("E2③ timestamp readback missing words".into());
            }
            words.iter().copied().map(u64::from_le_bytes).collect()
        };
        self.mapped.unmap();
        Ok(ticks)
    }
}

#[derive(Clone, Copy)]
pub enum Phase {
    Compact,
    Resolve,
    Raster,
    Joint,
}

impl Phase {
    fn name(self) -> &'static str {
        match self {
            Self::Compact => "compact",
            Self::Resolve => "resolve",
            Self::Raster => "raster",
            Self::Joint => "joint",
        }
    }

    fn work(&self, frame: &Frame<'_>, enc: &mut wgpu::CommandEncoder) {
        match self {
            Self::Compact => frame.encode_compact(enc),
            Self::Resolve => frame.encode_resolve(enc),
            Self::Raster => frame.encode_raster(enc),
            Self::Joint => frame.encode_joint(enc),
        }
    }

    fn marker(
        &self,
        frame: &Frame<'_>,
        enc: &mut wgpu::CommandEncoder,
        stamp: Option<(&wgpu::QuerySet, u32)>,
    ) {
        match self {
            Self::Compact => frame.encode_compact_marker(enc, stamp),
            Self::Resolve | Self::Joint => frame.encode_marker(enc, stamp),
            Self::Raster => frame.encode_raster_marker(enc, stamp),
        }
    }
}

struct Row {
    sample: usize,
    position: Option<usize>,
    k: u32,
    stamp: Option<(u64, u64, f64)>,
    gpu_ns: Option<f64>,
    stamp_status: &'static str,
    wall: Wall,
    paired_start_ns: Option<f64>,
}

impl Row {
    fn write(&self, out: &mut dyn Write, stage: &str, id: &str) -> Result<()> {
        fn cell<T: ToString>(v: Option<T>) -> String {
            v.map(|v| v.to_string()).unwrap_or_default()
        }
        let stamp = self.stamp.map_or(",,".into(), |(t0, t1, period)| {
            format!("{t0},{t1},{period}")
        });
        writeln!(
            out,
            "{stage},{id},{},{},{},{stamp},{},{},{},{},{},{}",
            self.sample,
            cell(self.position),
            self.k,
            cell(self.gpu_ns),
            self.stamp_status,
            self.wall.call,
            self.wall.from_start,
            self.wall.from_return,
            cell(self.paired_start_ns),
        )?;
        Ok(())
    }
}

fn bracket(
    stage: &str,
    g: &OffscreenDevice,
    frame: &Frame<'_>,
    phase: Phase,
    k: u32,
    (warm, n): (u32, u32),
    stamped: bool,
) -> Result<Vec<Row>> {
    let count = warm + n;
    let timeline = stamped.then(|| Timeline::new(g, 2 * count)).transpose()?;
    let mut pending = VecDeque::<(wgpu::SubmissionIndex, usize)>::with_capacity(IN_FLIGHT);
    let mut trials = Vec::<Trial>::with_capacity(count as usize);
    for i in 0..count {
        if pending.len() == IN_FLIGHT {
            let (oldest, trial) = pending.pop_front().expect("two pending submissions");
            g.device.poll(wgpu::PollType::Poll)?;
            if trials[trial].callback.get().is_none() {
                wait(g, oldest)?;
            }
        }
        let mut enc = encoder(g, stage);
        let stamp = |offset| timeline.as_ref().map(|t| (&t.queries, 2 * i + offset));
        phase.marker(frame, &mut enc, stamp(0));
        for _ in 0..k {
            phase.work(frame, &mut enc);
        }
        phase.marker(frame, &mut enc, stamp(1));
        let (index, trial) = submit(g, enc.finish())?;
        pending.push_back((index, trials.len()));
        trials.push(trial);
    }
    wait(g, pending.back().expect("nonempty batch").0.clone())?;
    let ticks = timeline.as_ref().map(|t| t.read(g)).transpose()?;
    let mut prior_end = None;
    trials
        .iter()
        .enumerate()
        .skip(warm as usize)
        .map(|(i, trial)| {
            let stamp = ticks
                .as_ref()
                .zip(timeline.as_ref())
                .map(|(ticks, t)| (ticks[2 * i], ticks[2 * i + 1], t.period_ns));
            let (stamp_status, gpu_ns) = match stamp {
                None => ("queryless", None),
                Some((_, _, p)) if !p.is_finite() || p <= 0.0 => ("invalid_period", None),
                Some((lo, hi, _)) if lo == 0 || lo >= hi || hi == u64::MAX => {
                    ("invalid_span", None)
                }
                Some((lo, _, _)) if prior_end.is_some_and(|p| p > lo) => ("overlap", None),
                Some((lo, hi, p)) => {
                    prior_end = Some(hi);
                    ("ok", Some((hi - lo) as f64 * p))
                }
            };
            Ok(Row {
                sample: i - warm as usize,
                position: None,
                k,
                stamp,
                gpu_ns,
                stamp_status,
                wall: trial.wall()?,
                paired_start_ns: None,
            })
        })
        .collect()
}

fn rank(values: impl IntoIterator<Item = f64>) -> Option<[f64; 3]> {
    let mut values: Vec<_> = values.into_iter().collect();
    if values.is_empty() {
        return None;
    }
    values.sort_unstable_by(f64::total_cmp);
    Some([50, 95, 99].map(|p| values[(p * values.len()).div_ceil(100) - 1]))
}

fn report_bracket(out: &mut dyn Write, stage: &str, id: &str, rows: &[Row]) -> Result<Option<f64>> {
    for row in rows {
        row.write(out, stage, id)?;
    }
    out.flush()?;
    let gpu = if rows.iter().all(|r| r.gpu_ns.is_some()) {
        rank(rows.iter().filter_map(|r| r.gpu_ns))
    } else {
        None
    };
    let from_start = rank(rows.iter().map(|r| r.wall.from_start as f64));
    let from_return = rank(rows.iter().map(|r| r.wall.from_return as f64));
    let invalid = rows
        .iter()
        .filter(|r| r.gpu_ns.is_none() && r.stamp.is_some())
        .count();
    if invalid != 0 {
        eprintln!(
            "E2③ {stage} {id}: {invalid}/{} unusable timestamp spans; raw ticks retained; no GPU percentile for this batch",
            rows.len()
        );
    }
    println!(
        "E2③ {stage} {id} n={} k={} p50_p95_p99_gpu_ns={gpu:?} start_cb_ns={from_start:?} return_cb_ns={from_return:?}",
        rows.len(),
        rows[0].k
    );
    // 校准的 queryless 对照沿用 M1 的 submit-return→callback；正式吞吐不同。
    let p = if rows[0].stamp.is_some() {
        gpu
    } else {
        from_return
    };
    Ok(p.map(|r| r[0]))
}

fn paired(base: Wall, repeat: Wall, k: u32) -> f64 {
    let delta = i128::from(repeat.from_start) - i128::from(base.from_start);
    delta as f64 / f64::from(k - 1)
}

fn throughput(
    stage: &str,
    phase: Phase,
    g: &OffscreenDevice,
    frame: &Frame<'_>,
    id: &str,
    out: &mut dyn Write,
) -> Result<()> {
    let mut measurements = Vec::with_capacity(THROUGHPUT_N);
    for j in 0..THROUGHPUT_WARM + THROUGHPUT_N {
        let seq = ORDERS[j % ORDERS.len()];
        let mut wall = [Wall::default(); K.len()];
        for i in seq {
            let mut enc = encoder(g, "E2 Resolve queryless one trial");
            for _ in 0..K[i] {
                phase.work(frame, &mut enc);
            }
            phase.marker(frame, &mut enc, None);
            let (index, trial) = submit(g, enc.finish())?;
            wait(g, index)?;
            wall[i] = trial.wall()?;
        }
        if j >= THROUGHPUT_WARM {
            measurements.push((seq, wall));
        }
    }
    for (sample, (seq, wall)) in measurements.iter().enumerate() {
        for (position, i) in seq.iter().copied().enumerate() {
            Row {
                sample,
                position: Some(position),
                k: K[i],
                stamp: None,
                gpu_ns: None,
                stamp_status: "queryless",
                wall: wall[i],
                paired_start_ns: (i != 0).then(|| paired(wall[0], wall[i], K[i])),
            }
            .write(out, stage, id)?;
        }
    }
    out.flush()?;
    for (i, k) in K.into_iter().enumerate().skip(1) {
        let values: Vec<_> = measurements
            .iter()
            .map(|(_, wall)| paired(wall[0], wall[i], k))
            .collect();
        let signed = rank(values.iter().copied());
        let nonnegative = rank(values.iter().copied().filter(|v| *v >= 0.0));
        let negatives: Vec<_> = values
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, v)| *v < 0.0)
            .collect();
        println!(
            "E2③ {stage} {id} k={k} p50_p95_p99_signed_ns={signed:?} nonnegative_ns={nonnegative:?} negative_count={} negative_sample_ns={negatives:?}",
            negatives.len()
        );
    }
    Ok(())
}

pub fn run(
    mode: &str,
    id: &str,
    frame: &Frame<'_>,
    g: &OffscreenDevice,
    writer: &mut dyn Write,
) -> Result<()> {
    let stamped = match mode {
        "timed" | "raster" | "calibrate" => true,
        "throughput" | "calibrate-queryless" => false,
        _ => return Err(format!("unknown E2③ bench mode {mode}").into()),
    };
    prepare(mode, id, frame, g, stamped)?;

    match mode {
        "timed" => {
            let rows = bracket(
                "resolve",
                g,
                frame,
                Phase::Resolve,
                1,
                (TIMED_WARM, TIMED_N),
                true,
            )?;
            report_bracket(writer, "resolve", id, &rows)?;
        }
        "throughput" => throughput("throughput", Phase::Resolve, g, frame, id, writer)?,
        "calibrate" | "calibrate-queryless" => {
            calibrate(mode, id, frame, g, writer, stamped)?;
        }
        "raster" => {}
        _ => unreachable!("bench mode validated above"),
    }
    if mode != "raster" {
        let digest = frame.check_marker(&g.queue)?;
        println!("E2③ {mode} {id} resolve_marker={digest:08x}");
    }
    if matches!(mode, "raster" | "timed") {
        let rows = bracket(
            "raster",
            g,
            frame,
            Phase::Raster,
            1,
            (TIMED_WARM, TIMED_N),
            true,
        )?;
        report_bracket(writer, "raster", id, &rows)?;
    }
    Ok(())
}

fn calibrate(
    tag: &str,
    id: &str,
    frame: &Frame<'_>,
    g: &OffscreenDevice,
    writer: &mut dyn Write,
    stamped: bool,
) -> Result<()> {
    let mut p50 = [None; 3];
    for (i, k) in CAL_K.into_iter().enumerate() {
        let rows = bracket(tag, g, frame, Phase::Resolve, k, (CAL_WARM, CAL_N), stamped)?;
        p50[i] = report_bracket(writer, tag, id, &rows)?;
    }
    let scale = p50[1].zip(p50[2]).and_then(|(one, eight)| {
        let ratio = eight / one;
        ratio.is_finite().then_some(ratio)
    });
    println!(
        "E2③ {tag} {id} p50_8_over_1={scale:?} meets_3x={}",
        p50.iter().all(Option::is_some) && scale.is_some_and(|r| r >= 3.0)
    );
    Ok(())
}

fn prepare(
    mode: &str,
    id: &str,
    frame: &Frame<'_>,
    g: &OffscreenDevice,
    stamped: bool,
) -> Result<()> {
    let has_timestamp = g
        .device
        .features()
        .contains(wgpu::Features::TIMESTAMP_QUERY);
    if has_timestamp != stamped {
        return Err(format!("E2③ {mode} requires TIMESTAMP_QUERY enabled={stamped}").into());
    }
    if (frame.camera.width, frame.camera.height) != (2560, 1440) {
        return Err(format!("E2③ {mode} fixture {id} must be the frozen 2560×1440 input").into());
    }

    // Resolve 的 V/D32 只准备一次，且在所有正式样本之外；Raster 始终复用该 compact 表。
    let mut prepare = encoder(g, "E2 Resolve untimed fixture preparation");
    frame.encode_compact(&mut prepare);
    frame.encode_raster(&mut prepare);
    let index = g
        .queue
        .submit([prepare.finish()])
        .ok_or("E2 Resolve fixture preparation submission failed")?;
    wait(g, index)?;
    Ok(())
}

#[derive(Clone, Copy)]
pub enum ReworkMode {
    Timed,
    Queryless,
}

pub fn calibrate_rework(
    mode: ReworkMode,
    tag: &str,
    id: &str,
    frame: &Frame<'_>,
    g: &OffscreenDevice,
    writer: &mut dyn Write,
) -> Result<()> {
    let stamped = matches!(mode, ReworkMode::Timed);
    prepare(tag, id, frame, g, stamped)?;
    calibrate(tag, id, frame, g, writer, stamped)?;
    let digest = frame.check_marker(&g.queue)?;
    println!("E2③ {tag} {id} resolve_marker={digest:08x}");
    Ok(())
}

/// Same sampler as the frozen experiment, but stage selection and variant tag
/// are explicit so an independent shader experiment need not fork the timer.
pub fn run_rework(
    mode: ReworkMode,
    tag: &str,
    phases: &[Phase],
    id: &str,
    frame: &Frame<'_>,
    g: &OffscreenDevice,
    writer: &mut dyn Write,
) -> Result<()> {
    let stamped = matches!(mode, ReworkMode::Timed);
    prepare(tag, id, frame, g, stamped)?;
    let vertices = frame.submitted_vertices(&g.queue)?;
    for &phase in phases {
        let stage = format!("{tag}/{}", phase.name());
        if stamped {
            let rows = bracket(&stage, g, frame, phase, 1, (TIMED_WARM, TIMED_N), true)?;
            report_bracket(writer, &stage, id, &rows)?;
        } else {
            throughput(&stage, phase, g, frame, id, writer)?;
        }
        let got = frame.submitted_vertices(&g.queue)?;
        if got != vertices {
            return Err(
                format!("E2③ {stage} {id} submit count changed {vertices:?} → {got:?}").into(),
            );
        }
        let digest = frame.check_marker(&g.queue)?;
        println!("E2③ {stage} {id} submitted_vertices={got:?} end_marker={digest:08x}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_rank_and_signed_pair() {
        assert_eq!(rank([9.0, 1.0, 2.0, 4.0]), Some([2.0, 9.0, 9.0]));
        let wall = |from_start| Wall {
            from_start,
            ..Wall::default()
        };
        assert_eq!(paired(wall(300), wall(230), 8), -10.0);
    }

    #[test]
    fn orders_balance_and_raw_rows_match_header() -> Result<()> {
        for pos in 0..3 {
            let mut seen = [0; 3];
            for seq in ORDERS {
                seen[seq[pos]] += 1;
            }
            assert_eq!(seen, [2; 3]);
        }
        let mut csv = Vec::new();
        Row {
            sample: 2,
            position: Some(1),
            k: 8,
            stamp: None,
            gpu_ns: None,
            stamp_status: "queryless",
            wall: Wall::default(),
            paired_start_ns: Some(-1.0),
        }
        .write(&mut csv, "throughput", "fixed")?;
        assert_eq!(
            String::from_utf8(csv)?.trim_end(),
            "throughput,fixed,2,1,8,,,,,queryless,0,0,0,-1"
        );
        assert_eq!(HEADER.split(',').count(), 14);
        Ok(())
    }
}

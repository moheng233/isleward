//! Fixed-B N experiment sampler. Mirrors E2 ③ batching without changing the
//! legacy runner. No image readback or receipt mapping enters a sample window.

use super::{Result, audit};
use bootstarp_render::OffscreenDevice;
use std::{
    collections::VecDeque,
    io::Write,
    sync::mpsc,
    time::{Duration, Instant},
};
use voxel_render::gpu::e2_resolve::{
    Camera,
    r5::{
        protocol as abi,
        runner::{self, Frame, Instance, Mode, Program, Stage, Submission},
    },
};

const TIMEOUT: Duration = Duration::from_secs(30);
const K: [u32; 3] = [1, 8, 32];
const ORDERS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];
pub const HEADER: &str = "fixture,mode,stage,kind,sample,slot,position,k,t0,t1,period_ns,gpu_ns,stamp_status,encoder_ns,submit_call_ns,call_start_to_callback_ns,submit_return_to_callback_ns,encode_start_to_callback_ns,paired_start_ns";
pub const RECEIPTS: &str = "fixture,mode,stage,batch_k,slot,sticky,observed,w0,w1,w2,w3,w4,w5";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Method {
    Timed,
    Throughput,
    Calibrate,
    CalibrateQueryless,
}

impl Method {
    pub fn timestamp(self) -> bool {
        matches!(self, Self::Timed | Self::Calibrate)
    }
    pub fn calibration(self) -> bool {
        matches!(self, Self::Calibrate | Self::CalibrateQueryless)
    }
}

#[derive(Clone, Copy, Default)]
struct Wall {
    encode: u64,
    submit: u64,
    start: u64,
    returned: u64,
}

impl Wall {
    fn wait(g: &OffscreenDevice, sub: Submission) -> Result<Self> {
        let t = sub.wait(&g.device)?;
        Ok(Self {
            encode: u64::try_from(t.encode.as_nanos())?,
            submit: u64::try_from(t.submit.as_nanos())?,
            start: u64::try_from(t.from_start.as_nanos())?,
            returned: u64::try_from(t.from_return.as_nanos())?,
        })
    }
}

struct Timeline {
    q: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    mapped: wgpu::Buffer,
    n: u32,
    period: f64,
}

impl Timeline {
    fn new(g: &OffscreenDevice, n: u32) -> Result<Self> {
        if !(1..=wgpu::QUERY_SET_MAX_QUERIES).contains(&n) {
            return Err("R5 timestamp query count".into());
        }
        let buf = |label, usage| {
            g.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: u64::from(n) * u64::from(wgpu::QUERY_SIZE),
                usage,
                mapped_at_creation: false,
            })
        };
        use wgpu::BufferUsages as U;
        Ok(Self {
            q: g.device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("R5 unique producer marker ticks"),
                ty: wgpu::QueryType::Timestamp,
                count: n,
            }),
            resolve: buf("R5 resolve completed ticks", U::QUERY_RESOLVE | U::COPY_SRC),
            mapped: buf("R5 map completed ticks", U::MAP_READ | U::COPY_DST),
            n,
            period: f64::from(g.queue.get_timestamp_period()),
        })
    }

    fn read(&self, g: &OffscreenDevice) -> Result<Vec<u64>> {
        let mut e = audit::encoder(g, "R5 query resolution after all producers");
        e.resolve_query_set(&self.q, 0..self.n, &self.resolve, 0);
        e.copy_buffer_to_buffer(&self.resolve, 0, &self.mapped, 0, Some(self.mapped.size()));
        let done = g
            .queue
            .submit([e.finish()])
            .ok_or("R5 timestamp readback submission failed")?;
        let (tx, rx) = mpsc::sync_channel(1);
        let slice = self.mapped.slice(..);
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        g.device.poll(wgpu::PollType::Wait {
            submission_index: Some(done),
            timeout: Some(TIMEOUT),
        })?;
        rx.recv_timeout(TIMEOUT)??;
        let data = slice.get_mapped_range()?;
        let (words, rest) = data.as_chunks::<8>();
        if !rest.is_empty() || words.len() != self.n as usize {
            return Err("R5 incomplete timestamp readback".into());
        }
        let out = words.iter().copied().map(u64::from_le_bytes).collect();
        drop(data);
        self.mapped.unmap();
        Ok(out)
    }
}

fn stage_name(p: Stage) -> &'static str {
    match p {
        Stage::Compact => "compact",
        Stage::Raster => "raster",
        Stage::Class => "classification",
        Stage::Material => "material-only",
        Stage::PostRaster => "post-raster",
        Stage::Joint => "joint",
    }
}

struct Row {
    warm: bool,
    sample: usize,
    slot: usize,
    position: Option<usize>,
    k: u32,
    wall: Wall,
    stamp: Option<(u64, u64, f64)>,
    gpu: Option<f64>,
    status: &'static str,
    pair: Option<f64>,
}

fn cell<T: ToString>(x: Option<T>) -> String {
    x.map(|v| v.to_string()).unwrap_or_default()
}

impl Row {
    fn write(&self, out: &mut dyn Write, key: &str, mode: Mode, stage: &str) -> Result<()> {
        let Self {
            warm,
            sample,
            slot,
            position,
            k,
            wall,
            stamp,
            gpu,
            status,
            pair,
        } = *self;
        writeln!(
            out,
            "{key},{mode},{stage},{},{sample},{slot},{},{k},{},{},{},{},{status},{},{},{},{},{},{}",
            if warm { "warm" } else { "sample" },
            cell(position),
            cell(stamp.map(|x| x.0)),
            cell(stamp.map(|x| x.1)),
            cell(stamp.map(|x| x.2)),
            cell(gpu),
            wall.encode,
            wall.submit,
            wall.start,
            wall.returned,
            wall.encode
                .checked_add(wall.start)
                .ok_or("R5 CPU interval overflow")?,
            cell(pair)
        )?;
        Ok(())
    }
}

fn rank(mut samples: Vec<f64>) -> Option<[f64; 3]> {
    if samples.is_empty() {
        return None;
    }
    samples.sort_by(f64::total_cmp);
    Some([50, 95, 99].map(|pct| samples[(samples.len() * pct).div_ceil(100) - 1]))
}

fn clear_slots(g: &OffscreenDevice, slots: &[Frame<'_, '_, '_>; 2]) -> Result<()> {
    for s in slots {
        s.record(&g.queue, "R5 measurement sticky receipt reset", |e| {
            e.reset_batch()
        })?
        .wait(&g.device)?;
    }
    Ok(())
}

fn finish_batch(g: &OffscreenDevice, slots: &[Frame<'_, '_, '_>; 2]) -> Result<()> {
    Ok(abi::check_batch_status(2, &sticky(g, slots)?)?)
}

fn sticky(g: &OffscreenDevice, slots: &[Frame<'_, '_, '_>; 2]) -> Result<[u32; 2]> {
    runner::batch_words(&g.queue, &[&slots[0], &slots[1]])?
        .try_into()
        .map_err(|_| "R5 incomplete two-slot sticky receipt".into())
}

type Batch = (Vec<Row>, [u32; 2]);

fn timed(
    g: &OffscreenDevice,
    slots: &[Frame<'_, '_, '_>; 2],
    phase: Stage,
    k: u32,
    warm: usize,
    n: usize,
) -> Result<Batch> {
    let total = warm + n;
    let clock = Timeline::new(g, u32::try_from(2 * total)?)?;
    clear_slots(g, slots)?;
    let mut pending = VecDeque::<(usize, Submission)>::with_capacity(2);
    let mut wall = vec![Wall::default(); total];
    for i in 0..total {
        if pending.len() == 2 {
            let (old, trial) = pending.pop_front().expect("R5 two slots");
            wall[old] = Wall::wait(g, trial)?;
        }
        let slot = &slots[i % 2];
        let q = 2 * i as u32;
        let sub = slot.record(&g.queue, "R5 timed sample", |e| {
            e.marker(phase, Some((&clock.q, q)));
            for _ in 0..k {
                e.work(phase)?;
            }
            e.marker(phase, Some((&clock.q, q + 1)));
            Ok(())
        })?;
        pending.push_back((i, sub));
    }
    for (i, trial) in pending {
        wall[i] = Wall::wait(g, trial)?;
    }
    let receipt = sticky(g, slots)?;
    let fault = receipt != [0, 0];
    let ticks = clock.read(g)?;
    let mut prev = None;
    let rows = (0..total)
        .map(|i| {
            let (lo, hi, p) = (ticks[2 * i], ticks[2 * i + 1], clock.period);
            let (status, gpu) = if !p.is_finite() || p <= 0.0 {
                ("invalid_period", None)
            } else if lo == 0 || lo >= hi || hi == u64::MAX {
                ("invalid_span", None)
            } else if prev.is_some_and(|t| t > lo) {
                ("overlap", None)
            } else {
                prev = Some(hi);
                ("ok", Some((hi - lo) as f64 * p))
            };
            Row {
                warm: i < warm,
                sample: if i < warm { i } else { i - warm },
                slot: i % 2,
                position: None,
                k,
                wall: wall[i],
                stamp: Some((lo, hi, p)),
                gpu: if fault { None } else { gpu },
                status: if fault { "rejected_batch" } else { status },
                pair: None,
            }
        })
        .collect();
    Ok((rows, receipt))
}

fn signed(base: u64, repeated: u64, k: u32) -> f64 {
    (i128::from(repeated) - i128::from(base)) as f64 / f64::from(k - 1)
}

fn queryless(
    g: &OffscreenDevice,
    slots: &[Frame<'_, '_, '_>; 2],
    phase: Stage,
    desc: bool,
) -> Result<Batch> {
    const WARM: usize = 12;
    const N: usize = 48;
    let mut out = Vec::with_capacity(3 * (WARM + N));
    clear_slots(g, slots)?;
    for j in 0..WARM + N {
        let perm = if desc {
            ORDERS.len() - 1 - j % ORDERS.len()
        } else {
            j % ORDERS.len()
        };
        let order = ORDERS[perm];
        let slot = &slots[j % 2];
        let mut wall = [Wall::default(); 3];
        for i in order {
            let sub = slot.record(&g.queue, "R5 queryless one trial", |e| {
                for _ in 0..K[i] {
                    e.work(phase)?;
                }
                e.marker(phase, None);
                Ok(())
            })?;
            wall[i] = Wall::wait(g, sub)?;
        }
        for (position, i) in order.into_iter().enumerate() {
            out.push(Row {
                warm: j < WARM,
                sample: if j < WARM { j } else { j - WARM },
                slot: j % 2,
                position: Some(position),
                k: K[i],
                wall: wall[i],
                stamp: None,
                gpu: None,
                status: "queryless",
                pair: (i != 0).then(|| signed(wall[0].start, wall[i].start, K[i])),
            });
        }
    }
    let receipt = sticky(g, slots)?;
    if receipt != [0, 0] {
        for row in &mut out {
            row.status = "rejected_batch";
            row.pair = None;
        }
    }
    Ok((out, receipt))
}

fn calibrate_queryless(
    g: &OffscreenDevice,
    slots: &[Frame<'_, '_, '_>; 2],
    phase: Stage,
    k: u32,
) -> Result<Batch> {
    const WARM: usize = 8;
    const N: usize = 24;
    clear_slots(g, slots)?;
    let mut rows = Vec::with_capacity(WARM + N);
    for i in 0..WARM + N {
        let slot = i % 2;
        let submission =
            slots[slot].record(&g.queue, "R5 independent queryless calibration", |e| {
                for _ in 0..k {
                    e.work(phase)?;
                }
                e.marker(phase, None);
                Ok(())
            })?;
        rows.push(Row {
            warm: i < WARM,
            sample: if i < WARM { i } else { i - WARM },
            slot,
            position: None,
            k,
            wall: Wall::wait(g, submission)?,
            stamp: None,
            gpu: None,
            status: "queryless",
            pair: None,
        });
    }
    let receipt = sticky(g, slots)?;
    if receipt != [0, 0] {
        for row in &mut rows {
            row.status = "rejected_batch";
        }
    }
    Ok((rows, receipt))
}

fn summarize(key: &str, mode: Mode, phase: &str, k: u32, rows: &[Row]) {
    let group = rows
        .iter()
        .filter(|r| !r.warm && r.k == k)
        .collect::<Vec<_>>();
    let cpu = rank(group.iter().map(|r| r.wall.encode as f64).collect());
    let from_encode = rank(
        group
            .iter()
            .map(|r| r.wall.encode as f64 + r.wall.start as f64)
            .collect(),
    );
    let gpu = group
        .iter()
        .all(|r| r.gpu.is_some())
        .then(|| rank(group.iter().filter_map(|r| r.gpu).collect()))
        .flatten();
    let signed = rank(group.iter().filter_map(|r| r.pair).collect());
    let invalid = group
        .iter()
        .filter(|r| r.stamp.is_some() && r.gpu.is_none())
        .count();
    let neg = group
        .iter()
        .filter(|r| r.pair.is_some_and(|v| v < 0.0))
        .count();
    println!(
        "r5_samples,{key},{mode},{phase},K={k},N={},encoder_ns={cpu:?},encode_to_callback_ns={from_encode:?},gpu_ns={gpu:?},paired_signed_ns={signed:?},invalid={invalid},negative={neg}",
        group.len()
    );
}

fn witness(
    out: &mut dyn Write,
    key: &str,
    mode: Mode,
    stage: &str,
    batch_k: Option<u32>,
    slot: usize,
    sticky: u32,
    observed: Option<u32>,
    words: [u32; 6],
) -> Result<()> {
    write!(
        out,
        "{key},{mode},{stage},{},{slot},{sticky},{}",
        cell(batch_k),
        cell(observed)
    )?;
    for word in words {
        write!(out, ",{word}")?;
    }
    writeln!(out)?;
    Ok(())
}

fn digest(words: [u32; 6]) -> u32 {
    words.into_iter().fold(0, |d, x| d ^ x)
}

pub fn run(
    g: &OffscreenDevice,
    p: &Program<'_>,
    camera: Camera,
    inputs: &[Instance<'_>],
    key: &str,
    method: Method,
    desc: bool,
    diagnostics: bool,
    (out, receipts): (&mut dyn Write, &mut dyn Write),
) -> Result<()> {
    let timestamp = g
        .device
        .features()
        .contains(wgpu::Features::TIMESTAMP_QUERY);
    if timestamp != method.timestamp() {
        return Err("R5 device timestamp feature mismatch".into());
    }
    let mut modes = [Mode::FullScan, Mode::PixelCompact];
    if desc {
        modes.reverse();
    }
    for mode in modes {
        let initialize = |i: usize| -> Result<Frame<'_, '_, '_>> {
            let prepare_start = Instant::now();
            let s = p.prepare(camera, inputs, audit::options(i as u64 + 1, mode, false))?;
            let t = s.prepare_time();
            let sub = s.record(
                &g.queue,
                "R5 initial real work / direct CPU+GPU wall",
                |e| {
                    e.reset_batch()?;
                    e.work(Stage::Joint)?;
                    e.marker(Stage::Joint, None);
                    Ok(())
                },
            )?;
            let wall = sub.wait(&g.device)?;
            let full = wall
                .completed
                .checked_duration_since(prepare_start)
                .ok_or("R5 reversed prep interval")?;
            println!(
                "r5_host_prepare,{key},{mode},slot={i},bytes={},prepare_ns={},entity_bind_create_ns={},common_bind_groups={}",
                s.allocated_bytes(),
                t.total.as_nanos(),
                t.entity_bindings.as_nanos(),
                3 * inputs.len()
            );
            println!(
                "r5_host_initial,{key},{mode},slot={i},prepare_to_completion_ns={},encoder_ns={},submit_ns={}",
                full.as_nanos(),
                wall.encode.as_nanos(),
                wall.submit.as_nanos()
            );
            Ok(s)
        };
        let slots = [initialize(0)?, initialize(1)?];
        finish_batch(g, &slots)?;
        let mut reference = None;
        for (i, s) in slots.iter().enumerate() {
            let material = s.read_terminal_words(&g.queue, Stage::Joint)?;
            let raster = s.read_terminal_words(&g.queue, Stage::Raster)?;
            let observed = s.read_marker(&g.queue)?;
            witness(
                receipts,
                key,
                mode,
                "reference-m",
                None,
                i,
                0,
                Some(observed),
                material,
            )?;
            witness(receipts, key, mode, "reference-v", None, i, 0, None, raster)?;
            receipts.flush()?;
            if digest(material) != observed || reference.is_some_and(|r| r != (material, raster)) {
                return Err(format!(
                    "R5 preflight marker or raw inputs differ on {key},{mode},slot={i}"
                )
                .into());
            }
            reference = Some((material, raster));
        }
        let (mat_ref, vis_ref) = reference.expect("two initialized slots");
        let mut calibration = [None; 3];
        let mut phases = if method.calibration() {
            vec![Stage::PostRaster]
        } else {
            vec![Stage::PostRaster, Stage::Joint]
        };
        if diagnostics && !method.calibration() {
            phases.extend([Stage::Compact, Stage::Raster]);
            if mode == Mode::PixelCompact {
                phases.extend([Stage::Class, Stage::Material]);
            }
        }
        if desc {
            phases.reverse();
        }
        for stage in phases {
            if stage == Stage::Material {
                for s in &slots {
                    s.record(&g.queue, "R5 diagnostic-only class preseed", |e| {
                        e.work(Stage::Class)
                    })?
                    .wait(&g.device)?;
                }
                finish_batch(g, &slots)?;
            }
            let mut ks = if method.calibration() {
                vec![0, 1, 8]
            } else if method == Method::Throughput {
                vec![0] // receipt batch ID; each triplet executes K=1/8/32
            } else {
                vec![1]
            };
            if desc {
                ks.reverse();
            }
            for k in ks {
                let (rows, sticky) = match method {
                    Method::Timed => timed(g, &slots, stage, k, 24, 400)?,
                    Method::Calibrate => timed(g, &slots, stage, k, 8, 24)?,
                    Method::Throughput => queryless(g, &slots, stage, desc)?,
                    Method::CalibrateQueryless => calibrate_queryless(g, &slots, stage, k)?,
                };
                let label = stage_name(stage);
                for row in &rows {
                    row.write(out, key, mode, label)?;
                }
                out.flush()?;
                let mut bad_witness = false;
                for (i, s) in slots.iter().enumerate() {
                    let observed = s.read_marker(&g.queue)?;
                    let words = s.read_terminal_words(&g.queue, stage)?;
                    witness(
                        receipts,
                        key,
                        mode,
                        label,
                        Some(k),
                        i,
                        sticky[i],
                        Some(observed),
                        words,
                    )?;
                    bad_witness |= digest(words) != observed
                        || match stage {
                            Stage::Raster => words != vis_ref,
                            Stage::PostRaster | Stage::Joint | Stage::Material => words != mat_ref,
                            Stage::Compact | Stage::Class => words[1..3] != [0, 0],
                        };
                    println!(
                        "r5_terminal,{key},{mode},{label},batch_k={k},slot={i},digest={observed:08x},resolve_bind_and_dispatch_calls={}",
                        if matches!(stage, Stage::Material | Stage::PostRaster | Stage::Joint) {
                            inputs.len()
                        } else {
                            0
                        }
                    );
                }
                receipts.flush()?;
                if let Err(error) = abi::check_batch_status(2, &sticky) {
                    return Err(format!(
                        "R5 rejected measurement batch {key},{mode},{label}: {error}"
                    )
                    .into());
                }
                if rows.iter().any(|r| {
                    r.status
                        != if method.timestamp() {
                            "ok"
                        } else {
                            "queryless"
                        }
                }) {
                    return Err(
                        format!("R5 invalid sample/tick in {key},{mode},{label},K={k}").into(),
                    );
                }
                if bad_witness {
                    return Err(format!(
                        "R5 invalid terminal witness in {key},{mode},{label},K={k}"
                    )
                    .into());
                }
                if method == Method::Throughput {
                    for k in K {
                        summarize(key, mode, label, k, &rows);
                    }
                } else {
                    summarize(key, mode, label, k, &rows);
                }
                if method.calibration() {
                    let samples = rows
                        .iter()
                        .filter(|r| !r.warm)
                        .map(|r| r.gpu.unwrap_or(r.wall.start as f64))
                        .collect();
                    let i = [0, 1, 8]
                        .into_iter()
                        .position(|n| n == k)
                        .expect("R5 calibration K");
                    calibration[i] = rank(samples).map(|r| r[0]);
                }
            }
        }
        if method.calibration() {
            let ratio = calibration[1]
                .zip(calibration[2])
                .map(|(one, eight)| eight / one);
            let accepted = calibration.iter().all(Option::is_some)
                && ratio.is_some_and(|v| v.is_finite() && v >= 3.0);
            println!(
                "r5_calibration,{key},{mode},{method:?},p50_0_1_8={calibration:?},ratio={ratio:?},accepted={accepted}"
            );
            if !accepted {
                return Err(format!(
                    "R5 calibration ratio below 3 on {key},{mode},{method:?}: {ratio:?}"
                )
                .into());
            }
        }
    }
    Ok(())
}

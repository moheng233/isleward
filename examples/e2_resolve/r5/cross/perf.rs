//! Isolated, measurement-only cross harness. All output is raw until validated.
use super::{
    Arm, Result,
    audit::{self, Reference},
    file,
    schedule::{self, Order},
};
use bootstarp_render::OffscreenDevice;
use std::{
    collections::{BTreeMap, VecDeque},
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
    time::{Duration, Instant},
};
use voxel_render::gpu::e2_resolve::{
    Camera,
    r5::runner::{
        Instance, Stage, Submission,
        cross::{CrossFrame, Program},
    },
};

const TIMEOUT: Duration = Duration::from_secs(30);
const STAGES: [Stage; 4] = [
    Stage::Compact,
    Stage::Raster,
    Stage::PostRaster,
    Stage::Joint,
];
const CAL_K: [u32; 3] = [0, 1, 8];
const REAL_K: [u32; 3] = [1, 8, 32];
const HEADER: &str = "fixture,arm,arm_position,stage,group,kind,sample,slot,k_position,k,t0,t1,period_ns,gpu_ns,status,encode_ns,submit_ns,start_ns,return_ns,encode_to_callback_ns,paired_ns";
const RECEIPTS: &str = "fixture,arm,arm_position,stage,group,slot,cull,r5_batch,r1_current,r1_lifetime,live_ordinals,live_triangles,ord0,ord1,vertices0,vertices1,triangles,classified,expected_digest,observed,w0,w1,w2,w3,w4,w5,w6,w7,w8,w9,w10,w11,accepted";

#[derive(Clone, Copy, Eq, PartialEq)]
pub enum Method {
    Device,
    Queryless,
    CalibrationDevice,
    CalibrationQueryless,
}

impl Method {
    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "r5-r1-cross-timed" => Self::Device,
            "r5-r1-cross-throughput" => Self::Queryless,
            "r5-r1-cross-calibrate" => Self::CalibrationDevice,
            "r5-r1-cross-calibrate-queryless" => Self::CalibrationQueryless,
            _ => return Err("R5 cross unknown timer method".into()),
        })
    }
    pub fn tag(self) -> &'static str {
        match self {
            Self::Device => "timed",
            Self::Queryless => "throughput",
            Self::CalibrationDevice => "calibrate",
            Self::CalibrationQueryless => "calibrate-queryless",
        }
    }
    pub fn timestamp(self) -> bool {
        matches!(self, Self::Device | Self::CalibrationDevice)
    }
    pub fn calibration(self) -> bool {
        matches!(self, Self::CalibrationDevice | Self::CalibrationQueryless)
    }
}

fn phase(s: Stage) -> &'static str {
    match s {
        Stage::Compact => "compact",
        Stage::Raster => "raster",
        Stage::PostRaster => "post-raster",
        Stage::Joint => "joint",
        _ => unreachable!("no standalone class/material in cross"),
    }
}

pub struct References(BTreeMap<(String, String), Reference>);

impl References {
    pub fn load(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path)?;
        let mut lines = text.lines();
        if lines.next() != Some(audit::HEADER) {
            return Err("R5 cross needs a static reference from exact audit".into());
        }
        let mut result = BTreeMap::new();
        for line in lines {
            let parts = line.split(',').collect::<Vec<_>>();
            let [key, tag, o0, o1, f, v0, v1, t, c, v, m, bytes] = parts.as_slice() else {
                return Err("R5 cross reference row width".into());
            };
            let arm = Arm::ALL
                .into_iter()
                .find(|x| x.tag() == *tag)
                .ok_or("R5 cross unknown audited arm")?;
            let r = Reference {
                ordinals: [o0.parse()?, o1.parse()?],
                foreground: f.parse()?,
                vertices: [v0.parse()?, v1.parse()?],
                triangles: t.parse()?,
                compact: c.parse()?,
                raster: v.parse()?,
                material: m.parse()?,
                bytes: bytes.parse()?,
            };
            if !schedule::CASES.contains(key)
                || r.ordinals[0] > r.ordinals[1]
                || r.foreground > 2560 * 1440
                || r.bytes == 0
                || (!arm.sparse()
                    && (r.triangles != 0
                        || [r.ordinals[0], r.ordinals[1] - r.ordinals[0]]
                            .map(|x| x.checked_mul(30))
                            != r.vertices.map(Some)))
                || (arm.sparse()
                    && (r.vertices[0] % 3 != 0
                        || r.vertices[1] % 3 != 0
                        || r.vertices[0] / 3 + r.vertices[1] / 3 != r.triangles))
                || result
                    .insert(((*key).to_owned(), (*tag).to_owned()), r)
                    .is_some()
            {
                return Err(format!("R5 cross invalid/duplicate reference {line}").into());
            }
        }
        if result.len() != schedule::CASES.len() * Arm::ALL.len() {
            return Err("R5 cross incomplete static reference".into());
        }
        let this = Self(result);
        for key in schedule::CASES {
            let a = this.get(key, Arm::FixedFull)?;
            let b = this.get(key, Arm::SparseFull)?;
            for arm in Arm::ALL {
                let r = this.get(key, arm)?;
                let geometry = if arm.sparse() { b } else { a };
                if (r.ordinals, r.foreground, r.raster, r.material)
                    != (a.ordinals, a.foreground, a.raster, a.material)
                    || (r.vertices, r.triangles, r.compact)
                        != (geometry.vertices, geometry.triangles, geometry.compact)
                {
                    return Err(
                        format!("R5 cross audited reference differs across arms: {key}").into(),
                    );
                }
            }
        }
        Ok(this)
    }
    pub fn get(&self, key: &str, arm: Arm) -> Result<Reference> {
        self.0
            .get(&(key.to_owned(), arm.tag().to_owned()))
            .copied()
            .ok_or_else(|| "R5 cross missing audited arm".into())
    }
}

pub struct Output {
    rows: BufWriter<File>,
    receipts: BufWriter<File>,
    events: BufWriter<File>,
}

impl Output {
    pub fn new(dir: &Path, m: Method, order: Order, reference: &Path) -> Result<Self> {
        let mut rows = file(dir, "samples.csv")?;
        let mut receipts = file(dir, "receipts.csv")?;
        let mut events = file(dir, "events.log")?;
        writeln!(rows, "{HEADER}")?;
        writeln!(receipts, "{RECEIPTS}")?;
        writeln!(
            events,
            "method={},order={},static_reference={}",
            m.tag(),
            order.tag(),
            reference.display()
        )?;
        events.flush()?;
        Ok(Self {
            rows,
            receipts,
            events,
        })
    }
    fn flush(&mut self) -> Result<()> {
        self.rows.flush()?;
        self.receipts.flush()?;
        self.events.flush()?;
        Ok(())
    }
    pub fn finish(&mut self, done: usize) -> Result<()> {
        writeln!(self.events, "complete,fixtures={done}")?;
        self.flush()
    }
}

#[derive(Default, Clone, Copy)]
struct Wall {
    encode: u64,
    submit: u64,
    start: u64,
    returned: u64,
    combined: u64,
}

fn ns(d: Duration) -> Result<u64> {
    Ok(u64::try_from(d.as_nanos())?)
}

impl Wall {
    fn read(g: &OffscreenDevice, t: Submission) -> Result<Self> {
        let w = t.wait(&g.device)?;
        let mut v = Self {
            encode: ns(w.encode)?,
            submit: ns(w.submit)?,
            start: ns(w.from_start)?,
            returned: ns(w.from_return)?,
            combined: 0,
        };
        v.combined = v.encode.checked_add(v.start).ok_or("R5 cross wall sum")?;
        if v.submit.checked_add(v.returned) != Some(v.start) {
            return Err("R5 cross inconsistent measured wall intervals".into());
        }
        Ok(v)
    }
}

struct Clock {
    query: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    mapped: wgpu::Buffer,
    count: u32,
    period: f64,
}

impl Clock {
    fn new(g: &OffscreenDevice, count: u32) -> Result<Self> {
        if count == 0 || count > wgpu::QUERY_SET_MAX_QUERIES {
            return Err("R5 cross invalid query count".into());
        }
        let query = g.device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("R1×R5 timestamp"),
            ty: wgpu::QueryType::Timestamp,
            count,
        });
        let buffer = |use_| {
            g.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("R1×R5 cold timestamp"),
                size: 8 * u64::from(count),
                usage: use_,
                mapped_at_creation: false,
            })
        };
        use wgpu::BufferUsages as B;
        Ok(Self {
            query,
            resolve: buffer(B::QUERY_RESOLVE | B::COPY_SRC),
            mapped: buffer(B::COPY_DST | B::MAP_READ),
            count,
            period: f64::from(g.queue.get_timestamp_period()),
        })
    }
    fn read(&self, g: &OffscreenDevice) -> Result<Vec<u64>> {
        let mut enc =
            crate::r5::audit::encoder(g, "R1×R5 resolve queries after producers complete");
        enc.resolve_query_set(&self.query, 0..self.count, &self.resolve, 0);
        enc.copy_buffer_to_buffer(&self.resolve, 0, &self.mapped, 0, Some(self.mapped.size()));
        let sq = g
            .queue
            .submit([enc.finish()])
            .ok_or("R5 cross timestamp readback submission failed")?;
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        let slice = self.mapped.slice(..);
        slice.map_async(wgpu::MapMode::Read, move |v| {
            let _ = tx.send(v);
        });
        g.device.poll(wgpu::PollType::Wait {
            submission_index: Some(sq),
            timeout: Some(TIMEOUT),
        })?;
        rx.recv_timeout(TIMEOUT)??;
        let v = slice.get_mapped_range()?;
        let ticks = v
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&bytes| u64::from_le_bytes(bytes))
            .collect::<Vec<_>>();
        drop(v);
        self.mapped.unmap();
        if ticks.len() != self.count as usize {
            return Err("R5 cross missing timestamp word".into());
        }
        Ok(ticks)
    }
}

#[derive(Clone, Copy)]
struct Row {
    warm: bool,
    sample: usize,
    slot: usize,
    position: Option<usize>,
    k: u32,
    stamp: Option<(u64, u64, f64)>,
    gpu: Option<f64>,
    status: &'static str,
    wall: Wall,
    paired: Option<f64>,
}

#[derive(Clone, Copy)]
struct Key<'a> {
    fixture: &'a str,
    arm: Arm,
    pos: usize,
    stage: Stage,
    group: &'a str,
}

fn cell<T: ToString>(v: Option<T>) -> String {
    v.map_or_else(String::new, |x| x.to_string())
}

impl Key<'_> {
    fn prefix(self, w: &mut dyn Write) -> Result<()> {
        write!(
            w,
            "{},{},{},{},{},",
            self.fixture,
            self.arm.tag(),
            self.pos,
            phase(self.stage),
            self.group
        )?;
        Ok(())
    }
}

fn raw(out: &mut dyn Write, key: Key<'_>, rows: &[Row], accepted: bool) -> Result<()> {
    for row in rows {
        key.prefix(out)?;
        let (lo, hi, period) = row
            .stamp
            .map_or((None, None, None), |(a, b, c)| (Some(a), Some(b), Some(c)));
        writeln!(
            out,
            "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
            if row.warm { "warm" } else { "sample" },
            row.sample,
            row.slot,
            cell(row.position),
            row.k,
            cell(lo),
            cell(hi),
            cell(period),
            cell(row.gpu),
            if accepted {
                row.status
            } else {
                "rejected_batch"
            },
            row.wall.encode,
            row.wall.submit,
            row.wall.start,
            row.wall.returned,
            row.wall.combined,
            cell(row.paired)
        )?;
    }
    out.flush()?;
    Ok(())
}

fn warm_real(method: Method) -> (usize, usize) {
    match method {
        Method::Device => (24, 400),
        Method::Queryless => (12, 48),
        _ => (8, 24),
    }
}

fn device(
    g: &OffscreenDevice,
    slots: &[CrossFrame<'_, '_, '_>; 2],
    method: Method,
    stage: Stage,
    k: u32,
    previous_tick: &mut Option<u64>,
) -> Result<Vec<Row>> {
    let (warm, real) = warm_real(method);
    let n = warm + real;
    let clock = Clock::new(g, u32::try_from(2 * n)?)?;
    let mut pending = VecDeque::with_capacity(2);
    let mut wall = vec![Wall::default(); n];
    for i in 0..n {
        if pending.len() == 2 {
            let (old, s) = pending
                .pop_front()
                .ok_or("R5 cross missing in-flight slot")?;
            wall[old] = Wall::read(g, s)?;
        }
        let f = &slots[i % 2];
        let t = 2 * i as u32;
        let s = f.record(&g.queue, "R1×R5 device trial", |x| {
            x.marker(stage, Some((&clock.query, t)));
            for _ in 0..k {
                x.work(stage)?;
            }
            x.marker(stage, Some((&clock.query, t + 1)));
            Ok(())
        })?;
        pending.push_back((i, s));
    }
    for (i, s) in pending {
        wall[i] = Wall::read(g, s)?;
    }
    let ticks = clock.read(g)?;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let [lo, hi] = [ticks[2 * i], ticks[2 * i + 1]];
        let p = clock.period;
        let (status, elapsed) = if !p.is_finite() || p <= 0.0 {
            ("invalid_period", None)
        } else if lo == 0 || lo >= hi || hi == u64::MAX {
            ("invalid_span", None)
        } else if previous_tick.is_some_and(|last| last > lo) {
            ("overlap", None)
        } else {
            *previous_tick = Some(hi);
            ("ok", Some((hi - lo) as f64 * p))
        };
        out.push(Row {
            warm: i < warm,
            sample: if i < warm { i } else { i - warm },
            slot: i % 2,
            position: None,
            k,
            stamp: Some((lo, hi, p)),
            gpu: elapsed,
            status,
            wall: wall[i],
            paired: None,
        });
    }
    Ok(out)
}

fn queryless(
    g: &OffscreenDevice,
    slots: &[CrossFrame<'_, '_, '_>; 2],
    method: Method,
    stage: Stage,
    order: Order,
) -> Result<Vec<Row>> {
    let (warm, real) = warm_real(method);
    let ks = if method.calibration() { CAL_K } else { REAL_K };
    let mut out = Vec::with_capacity(3 * (warm + real));
    for i in 0..warm + real {
        let f = &slots[i % 2];
        let mut wall = [Wall::default(); 3];
        let perm = order.k_order(i);
        for j in perm {
            let s = f.record(&g.queue, "R1×R5 queryless trial", |x| {
                for _ in 0..ks[j] {
                    x.work(stage)?;
                }
                x.marker(stage, None);
                Ok(())
            })?;
            wall[j] = Wall::read(g, s)?;
        }
        for (position, j) in perm.into_iter().enumerate() {
            let paired = (!method.calibration() && j != 0).then(|| {
                (i128::from(wall[j].start) - i128::from(wall[0].start)) as f64
                    / f64::from(ks[j] - 1)
            });
            out.push(Row {
                warm: i < warm,
                sample: if i < warm { i } else { i - warm },
                slot: i % 2,
                position: Some(position),
                k: ks[j],
                stamp: None,
                gpu: None,
                status: "queryless",
                wall: wall[j],
                paired,
            });
        }
    }
    Ok(out)
}

fn check_slots(
    g: &OffscreenDevice,
    slots: &[CrossFrame<'_, '_, '_>; 2],
    key: Key<'_>,
    reference: Reference,
    dest: &mut dyn Write,
) -> Result<bool> {
    let expected = match key.stage {
        Stage::Compact => reference.compact,
        Stage::Raster => reference.raster,
        Stage::PostRaster | Stage::Joint => reference.material,
        _ => unreachable!(),
    };
    let mut accepted = true;
    for (i, f) in slots.iter().enumerate() {
        let h = f.read_health(&g.queue)?;
        let t = f.read_terminal(&g.queue, key.stage)?;
        let counted = f.read_counters(&g.queue, key.stage);
        if let Err(error) = &counted {
            let _ = writeln!(
                std::io::stderr().lock(),
                "R5 cross counter read failed: fixture={} arm={} stage={} group={} slot={i}: {error}",
                key.fixture,
                key.arm.tag(),
                phase(key.stage),
                key.group,
            );
        }
        let c = counted.as_ref().ok();
        let classified = (matches!(key.stage, Stage::Joint | Stage::PostRaster)
            && matches!(key.arm, Arm::FixedPixel | Arm::SparsePixel))
        .then_some(reference.foreground);
        let pass = h.check().is_ok()
            && t.check().is_ok()
            && t.seen == expected
            && (h.live_ordinals, h.live_triangles) == (reference.ordinals[1], reference.triangles)
            && c.is_some_and(|c| {
                (c.ordinals, c.vertices, c.triangles, c.classified)
                    == (
                        reference.ordinals,
                        reference.vertices,
                        reference.triangles,
                        classified,
                    )
            });
        accepted &= pass;
        key.prefix(dest)?;
        write!(
            dest,
            "{i},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
            h.cull,
            h.r5_batch,
            h.r1_current,
            h.r1_lifetime,
            h.live_ordinals,
            h.live_triangles,
            cell(c.map(|c| c.ordinals[0])),
            cell(c.map(|c| c.ordinals[1])),
            cell(c.map(|c| c.vertices[0])),
            cell(c.map(|c| c.vertices[1])),
            cell(c.map(|c| c.triangles)),
            cell(c.and_then(|c| c.classified)),
            expected,
            t.seen
        )?;
        for w in t.words {
            write!(dest, ",{w}")?;
        }
        writeln!(dest, ",{}", u8::from(pass))?;
        dest.flush()?;
    }
    Ok(accepted)
}

fn seed(g: &OffscreenDevice, slots: &[CrossFrame<'_, '_, '_>; 2], phase: Stage) -> Result<()> {
    for f in slots {
        f.record(&g.queue, "R1×R5 outside-window initial valid frame", |x| {
            x.reset_batch()?;
            x.work(Stage::Joint)?;
            x.marker(phase, None);
            Ok(())
        })?
        .wait(&g.device)?;
    }
    Ok(())
}

pub fn one(
    g: &OffscreenDevice,
    p: &Program<'_>,
    camera: Camera,
    x: &[Instance<'_>; 2],
    id: &str,
    pos: usize,
    arm: Arm,
    reference: Reference,
    method: Method,
    order: Order,
    out: &mut Output,
) -> Result<()> {
    if g.device
        .features()
        .contains(wgpu::Features::TIMESTAMP_QUERY)
        != method.timestamp()
    {
        return Err("R5 cross timestamp feature differs from this process method".into());
    }
    let prepare = |epoch| -> Result<_> {
        let t0 = Instant::now();
        let f = p.prepare(
            camera,
            x,
            arm,
            crate::r5::audit::options(epoch, arm.mode(), false),
        )?;
        if f.allocated_bytes() != reference.bytes {
            return Err("R5 cross allocation differs from the production audit".into());
        }
        let completed = f
            .record(
                &g.queue,
                "R1×R5 first full frame, outside measured window",
                |r| {
                    r.reset_batch()?;
                    r.work(Stage::Joint)?;
                    r.marker(Stage::Joint, None);
                    Ok(())
                },
            )?
            .wait(&g.device)?
            .completed;
        let cold = completed
            .checked_duration_since(t0)
            .ok_or("R5 cross first-frame wall interval")?;
        Ok((f, cold))
    };
    let (a, a_cold) = prepare(1)?;
    let (b, b_cold) = prepare(2)?;
    let slots = [a, b];
    for (i, (f, cold)) in slots.iter().zip([a_cold, b_cold]).enumerate() {
        writeln!(
            out.events,
            "allocation,{id},{},{pos},{i},bytes={},prepare_ns={},bindings_ns={},first_direct_ns={}",
            arm.tag(),
            f.allocated_bytes(),
            ns(f.prepare_time().total)?,
            ns(f.prepare_time().entity_bindings)?,
            ns(cold)?
        )?;
    }
    out.flush()?;
    let phases = if method.calibration() {
        &STAGES[3..]
    } else {
        &STAGES[..]
    };
    let mut previous_tick = None;
    for &stage in phases {
        seed(g, &slots, stage)?;
        let base = Key {
            fixture: id,
            arm,
            pos,
            stage,
            group: "seed",
        };
        if !check_slots(g, &slots, base, reference, &mut out.receipts)? {
            return Err("R5 cross seed gate".into());
        }
        if method.timestamp() {
            let groups: &[(&str, u32)] = if method.calibration() && order.reversed() {
                &[("8", 8), ("1", 1), ("0", 0)]
            } else if method.calibration() {
                &[("0", 0), ("1", 1), ("8", 8)]
            } else {
                &[("1", 1)]
            };
            for &(group, k) in groups {
                seed(g, &slots, stage)?;
                let key = Key { group, ..base };
                writeln!(
                    out.events,
                    "begin,{id},{},{pos},{},{group}",
                    arm.tag(),
                    phase(stage)
                )?;
                out.flush()?;
                let rows = device(g, &slots, method, stage, k, &mut previous_tick)?;
                raw(&mut out.rows, key, &rows, true)?; // raw spans survive a later receipt rejection
                let okay = check_slots(g, &slots, key, reference, &mut out.receipts)?;
                if !okay || rows.iter().any(|r| r.status != "ok") {
                    return Err(format!(
                        "R5 cross rejected device window: {id}/{}/{}/{group}",
                        arm.tag(),
                        phase(stage)
                    )
                    .into());
                }
            }
        } else {
            let key = Key {
                group: "triplet",
                ..base
            };
            writeln!(
                out.events,
                "begin,{id},{},{pos},{},triplet",
                arm.tag(),
                phase(stage)
            )?;
            out.flush()?;
            let rows = queryless(g, &slots, method, stage, order)?;
            raw(&mut out.rows, key, &rows, true)?;
            if !check_slots(g, &slots, key, reference, &mut out.receipts)? {
                return Err(format!(
                    "R5 cross rejected queryless window: {id}/{}/{}",
                    arm.tag(),
                    phase(stage)
                )
                .into());
            }
        }
    }
    Ok(())
}

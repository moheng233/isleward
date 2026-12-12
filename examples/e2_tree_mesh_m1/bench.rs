//! M1 per-case measurement; preparation, ordering and correctness audits belong to the caller.

use crate::{Result, m0_time};
use bootstarp_render::OffscreenDevice;
use std::{
    collections::VecDeque,
    io::Write,
    sync::{Arc, OnceLock},
    time::Instant,
};

pub const BENCH_HEADER: &str = "order,timed,case,primary,chunks,fixture,input_fingerprint,sample,t0,t1,period_ns,mesh_gpu_ns,submit_to_callback_ns,quads,slopes,mesh_bytes,spill,overflow_slices,max_slice,digest";
pub const CALIBRATION_HEADER: &str = "timed,case,chunks,fixture,input_fingerprint,repetitions,sample,t0,t1,period_ns,mesh_gpu_ns,submit_to_callback_ns";
pub const THROUGHPUT_HEADER: &str = "order,condition,case,primary,chunks,fixture,fingerprint,triplet,position,k,submit_call_ns,call_start_to_callback_ns,submit_return_to_callback_ns,quads,slopes,mesh_bytes,spill,overflow_slices,max_slice,digest";

const IN_FLIGHT: usize = 2;
const BENCH_WARM: u32 = 24;
const BENCH_N: u32 = 400;
const CAL_WARM: u32 = 8;
const CAL_N: u32 = 24;
const CAL: [u32; 3] = [0, 1, 8];
const THROUGHPUT_WARM: usize = 12;
const THROUGHPUT_N: usize = 48;
const K: [u32; 3] = [1, 8, 32];
const ORDERS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [1, 2, 0],
    [2, 0, 1],
    [0, 2, 1],
    [2, 1, 0],
    [1, 0, 2],
];

#[derive(Clone, Copy)]
pub struct Case<'a> {
    pub id: &'a str,
    pub primary: bool,
    pub chunks: usize,
    pub fixture: u64,
    pub fingerprint: u64,
}

type Marker<'a> = dyn Fn(&mut wgpu::CommandEncoder, Option<(&wgpu::QuerySet, u32)>) + 'a;

#[derive(Clone, Copy)]
pub struct Work<'a> {
    /// One GPU halo build followed by the original mesh count/prefix/emit passes.
    /// Append commands only; reuse the same resources and do not submit.
    pub round: &'a dyn Fn(&mut wgpu::CommandEncoder),
    /// A real output consumer even when uninstrumented. If stamped, write the
    /// associated query only at the consumer compute pass's end.
    pub marker: &'a Marker<'a>,
}

pub struct Output {
    pub quads: u32,
    pub slopes: u32,
    pub spill: u32,
    pub overflow_slices: u32,
    pub max_slice: u32,
    pub digest: u32,
}

impl Output {
    fn mesh_bytes(&self) -> u64 {
        4 * (u64::from(self.quads) + u64::from(self.slopes))
    }

    fn csv(counts: &Result<Self>) -> String {
        counts.as_ref().map_or_else(
            |_| ",,,,,,".into(),
            |c| {
                format!(
                    "{},{},{},{},{},{},{:08x}",
                    c.quads,
                    c.slopes,
                    c.mesh_bytes(),
                    c.spill,
                    c.overflow_slices,
                    c.max_slice,
                    c.digest
                )
            },
        )
    }
}

#[derive(Clone, Copy)]
pub enum Condition<'a> {
    Baseline,
    Warm(&'a FrameLoad),
    Frame(&'a FrameLoad),
}

impl Condition<'_> {
    fn label(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::Warm(_) => "warm",
            Self::Frame(_) => "frame",
        }
    }
}

fn encoder(gpu: &OffscreenDevice, label: &str) -> wgpu::CommandEncoder {
    gpu.device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) })
}

struct Trial {
    start: Instant,
    returned: Instant,
    callback: Arc<OnceLock<Instant>>,
}

#[derive(Clone, Copy, Default)]
struct Timing {
    submit_call_ns: u64,
    call_start_to_callback_ns: u64,
    submit_return_to_callback_ns: u64,
}

fn submit(
    gpu: &OffscreenDevice,
    command: wgpu::CommandBuffer,
) -> Result<(wgpu::SubmissionIndex, Trial)> {
    let callback = Arc::new(OnceLock::new());
    let cb = callback.clone();
    let start = Instant::now();
    let index = gpu.queue.submit([command]);
    let returned = Instant::now();
    let index = index.ok_or("M1 measured submission failed")?;
    gpu.queue.on_submitted_work_done(move || {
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

fn ns(end: Instant, start: Instant) -> Result<u64> {
    let elapsed = end
        .checked_duration_since(start)
        .ok_or("reversed monotonic CPU clock")?;
    Ok(u64::try_from(elapsed.as_nanos())?)
}

impl Trial {
    fn timing(&self) -> Result<Timing> {
        let end = *self
            .callback
            .get()
            .ok_or("missing submission completion callback")?;
        Ok(Timing {
            submit_call_ns: ns(self.returned, self.start)?,
            call_start_to_callback_ns: ns(end, self.start)?,
            submit_return_to_callback_ns: ns(end, self.returned)?,
        })
    }
}

struct Stamps {
    period_ns: f64,
    raw: Vec<u64>,
}

fn valid_span(lo: u64, hi: u64) -> bool {
    lo != 0 && lo < hi && hi != u64::MAX
}

struct Samples {
    stamps: Option<Stamps>,
    wall_ns: Vec<u64>,
    warmup: usize,
}

impl Samples {
    fn raw_stamp(&self, sample: usize) -> Option<(u64, u64, f64)> {
        let stamp = self.stamps.as_ref()?;
        let i = 2 * (self.warmup + sample);
        Some((stamp.raw[i], stamp.raw[i + 1], stamp.period_ns))
    }

    fn csv_stamp(&self, sample: usize) -> String {
        let Some((lo, hi, period)) = self.raw_stamp(sample) else {
            return ",,,".into();
        };
        if valid_span(lo, hi) {
            let gpu_ns = (hi - lo) as f64 * period;
            format!("{lo},{hi},{period},{gpu_ns}")
        } else {
            // Preserve corrupt raw ticks; never turn them into a usable duration.
            format!("{lo},{hi},{period},")
        }
    }

    /// Must be called only after persisting raw evidence. No filtering or clamping.
    fn gpu_ns(&self) -> Result<Option<Vec<f64>>> {
        let Some(stamp) = &self.stamps else {
            return Ok(None);
        };
        let mut prior_end = None;
        let mut values = Vec::with_capacity(self.wall_ns.len());
        for sample in 0..self.wall_ns.len() {
            let (lo, hi, period) = self.raw_stamp(sample).expect("timestamped batch");
            if !valid_span(lo, hi) || prior_end.is_some_and(|p| p > lo) {
                return Err(format!("invalid raw timestamp order or span at sample {sample}: prior_end={prior_end:?} t0={lo} t1={hi} period_ns={}", stamp.period_ns).into());
            }
            prior_end = Some(hi);
            values.push((hi - lo) as f64 * period);
        }
        Ok(Some(values))
    }
}

fn rank(mut samples: Vec<f64>) -> [f64; 3] {
    samples.sort_unstable_by(f64::total_cmp);
    [50, 95, 99].map(|p| samples[(p * samples.len()).div_ceil(100) - 1])
}

fn sample(
    gpu: &OffscreenDevice,
    work: Work<'_>,
    repetitions: u32,
    warmup: u32,
    samples: u32,
    timed: bool,
) -> Result<Samples> {
    let count = warmup + samples;
    let clock = timed
        .then(|| m0_time::Timeline::new(gpu, 2 * count))
        .transpose()?;
    let mut pending: VecDeque<(wgpu::SubmissionIndex, usize)> = VecDeque::with_capacity(IN_FLIGHT);
    let mut trials: Vec<Trial> = Vec::with_capacity(count as usize);
    for i in 0..count {
        if pending.len() == IN_FLIGHT {
            let (oldest, trial) = pending.pop_front().expect("full pending queue");
            gpu.device.poll(wgpu::PollType::Poll)?;
            if trials[trial].callback.get().is_none() {
                m0_time::wait(gpu, oldest)?;
            }
        }
        let mut enc = encoder(gpu, "E2 M1 one bracket per submission");
        let stamp = |offset| clock.as_ref().map(|t| (&t.queries, 2 * i + offset));
        (work.marker)(&mut enc, stamp(0));
        for _ in 0..repetitions {
            (work.round)(&mut enc);
        }
        (work.marker)(&mut enc, stamp(1));
        let (index, trial) = submit(gpu, enc.finish())?;
        pending.push_back((index, trials.len()));
        trials.push(trial);
    }

    let producer = pending
        .back()
        .expect("nonempty measurement batch")
        .0
        .clone();
    m0_time::wait(gpu, producer.clone())?;
    let wall_ns = trials
        .iter()
        .skip(warmup as usize)
        .map(|t| Ok(t.timing()?.submit_return_to_callback_ns))
        .collect::<Result<Vec<_>>>()?;
    let stamps = if let Some(t) = clock {
        // Timeline waits for the final producer, then submits a single separate resolve.
        let raw = t.read(gpu, producer)?;
        Some(Stamps {
            period_ns: t.period_ns,
            raw,
        })
    } else {
        None
    };
    Ok(Samples {
        stamps,
        wall_ns,
        warmup: warmup as usize,
    })
}

pub fn benchmark(
    gpu: &OffscreenDevice,
    out: &mut dyn Write,
    order: &str,
    timed: bool,
    case: Case<'_>,
    work: Work<'_>,
    census: impl FnOnce() -> Result<Output>,
) -> Result<()> {
    if !timed
        && gpu
            .device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
    {
        return Err(
            "M1 queryless benchmark requires a device without timestamp query enabled".into(),
        );
    }
    let Case {
        id,
        primary,
        chunks,
        fixture,
        fingerprint,
    } = case;
    println!(
        "bench begin order={order} timed={timed} case={id} primary={primary} chunks={chunks} fixture={fixture:016x} fingerprint={fingerprint:016x} warm={BENCH_WARM} samples={BENCH_N} in_flight={IN_FLIGHT}"
    );
    let rows = sample(gpu, work, 1, BENCH_WARM, BENCH_N, timed)?;
    let counts = census();
    let suffix = Output::csv(&counts);
    for (i, wall) in rows.wall_ns.iter().enumerate() {
        let stamp = rows.csv_stamp(i);
        writeln!(
            out,
            "{order},{timed},{id},{primary},{chunks},{fixture:016x},{fingerprint:016x},{i},{stamp},{wall},{suffix}"
        )?;
    }
    out.flush()?;
    let gpu_rank = rows.gpu_ns()?.map(rank);
    let counts = counts?;
    let callback_rank = rank(rows.wall_ns.into_iter().map(|n| n as f64).collect());
    println!(
        "bench done case={id} quads={} slopes={} mesh_bytes={} digest={:08x} gpu_ns_p50_p95_p99={gpu_rank:?} callback_ns_p50_p95_p99={callback_rank:?}",
        counts.quads,
        counts.slopes,
        counts.mesh_bytes(),
        counts.digest
    );
    Ok(())
}

pub fn calibrate(
    gpu: &OffscreenDevice,
    out: &mut dyn Write,
    case: Case<'_>,
    work: Work<'_>,
) -> Result<()> {
    let Case {
        id,
        chunks,
        fixture,
        fingerprint,
        ..
    } = case;
    if id != "ship-1000" || chunks != 1_000 {
        return Err(format!(
            "calibration requires the fixed ship-1000 case, got {id} with {chunks} chunks"
        )
        .into());
    }
    println!(
        "calibrate case={id} fixture={fixture:016x} fingerprint={fingerprint:016x} repetitions={CAL:?} warm={CAL_WARM} n={CAL_N} in_flight={IN_FLIGHT}"
    );
    let mut p50 = [[f64::NAN; 3]; 2];
    let mut invalid_ticks = Vec::new();
    for (mode, timed) in [true, false].into_iter().enumerate() {
        for (k, repetitions) in CAL.into_iter().enumerate() {
            let rows = sample(gpu, work, repetitions, CAL_WARM, CAL_N, timed)?;
            for (i, wall) in rows.wall_ns.iter().enumerate() {
                let stamp = rows.csv_stamp(i);
                writeln!(
                    out,
                    "{timed},{id},{chunks},{fixture:016x},{fingerprint:016x},{repetitions},{i},{stamp},{wall}"
                )?;
            }
            out.flush()?;
            let wall_rank = rank(rows.wall_ns.iter().map(|&n| n as f64).collect());
            match rows.gpu_ns() {
                Ok(stamps) => {
                    let gpu_rank = stamps.map(rank);
                    p50[mode][k] = gpu_rank.map_or(wall_rank[0], |r| r[0]);
                    println!(
                        "calibrate timed={timed} repetitions={repetitions} gpu_ns_p50_p95_p99={gpu_rank:?} callback_ns_p50_p95_p99={wall_rank:?}"
                    );
                }
                Err(e) => invalid_ticks.push(format!("repetitions={repetitions}: {e}")),
            }
        }
    }
    let [gpu_scale, wall_scale] = p50.map(|p| p[2] / p[1]);
    let reliable = invalid_ticks.is_empty()
        && [gpu_scale, wall_scale]
            .into_iter()
            .all(|s| s.is_finite() && s >= 3.0);
    println!(
        "calibrate 8/1 gpu={gpu_scale:.3} queryless_callback={wall_scale:.3} reliable={reliable}"
    );
    if !reliable {
        return Err(format!("M1 calibration failed; raw CSV retained; invalid ticks={invalid_ticks:?}; 8/1 gpu={gpu_scale:.3} queryless_callback={wall_scale:.3}").into());
    }
    Ok(())
}

fn throughput_once(
    gpu: &OffscreenDevice,
    work: Work<'_>,
    condition: Condition<'_>,
    k: u32,
) -> Result<Timing> {
    let mut enc = encoder(gpu, "E2 M1 throughput one sample");
    if let Condition::Frame(load) = condition {
        // An identical fixed dispatch precedes K rounds for every member of the triplet.
        load.encode(&mut enc);
    }
    for _ in 0..k {
        (work.round)(&mut enc);
    }
    (work.marker)(&mut enc, None);
    let (index, trial) = submit(gpu, enc.finish())?;
    m0_time::wait(gpu, index)?;
    trial.timing()
}

pub fn throughput(
    gpu: &OffscreenDevice,
    out: &mut dyn Write,
    order: &str,
    condition: Condition<'_>,
    case: Case<'_>,
    work: Work<'_>,
    census: impl FnOnce() -> Result<Output>,
) -> Result<()> {
    if gpu
        .device
        .features()
        .contains(wgpu::Features::TIMESTAMP_QUERY)
    {
        return Err("M1 throughput requires a device without timestamp query enabled".into());
    }
    let Case {
        id,
        primary,
        chunks,
        fixture,
        fingerprint,
    } = case;
    let label = condition.label();
    println!(
        "throughput begin order={order} condition={label} case={id} fixture={fixture:016x} fingerprint={fingerprint:016x} k={K:?} warm_triplets={THROUGHPUT_WARM} measured_triplets={THROUGHPUT_N}"
    );
    if !matches!(condition, Condition::Baseline) {
        println!(
            "throughput diagnostic condition={label} kind=compute-not-raster dispatch={FRAME_GROUPS}x1x1 workgroup={FRAME_LANES}x1x1 steps_per_invocation={FRAME_STEPS} storage_bytes={} prebatch_dispatches={} in_sample_dispatches={} position=before-mesh",
            FRAME_BYTES,
            if matches!(condition, Condition::Warm(_)) {
                WARM_DISPATCHES
            } else {
                0
            },
            u8::from(matches!(condition, Condition::Frame(_)))
        );
    }
    if let Condition::Warm(load) = condition {
        let mut enc = encoder(gpu, "E2 M1 diagnostic fixed warm load before batch");
        for _ in 0..WARM_DISPATCHES {
            load.encode(&mut enc);
        }
        let index = gpu
            .queue
            .submit([enc.finish()])
            .ok_or("M1 frame load warmup submission failed")?;
        m0_time::wait(gpu, index)?;
    }
    let mut measurements = Vec::with_capacity(THROUGHPUT_N);
    for j in 0..THROUGHPUT_WARM + THROUGHPUT_N {
        let seq = ORDERS[j % ORDERS.len()];
        let mut rows = [Timing::default(); 3];
        for k in seq {
            rows[k] = throughput_once(gpu, work, condition, K[k])?;
        }
        if j >= THROUGHPUT_WARM {
            measurements.push((seq, rows));
        }
    }
    let counts = census();
    let suffix = Output::csv(&counts);
    for (triplet, (seq, rows)) in measurements.iter().enumerate() {
        for (pos, k) in seq.iter().copied().enumerate() {
            let v = rows[k];
            writeln!(
                out,
                "{order},{label},{id},{primary},{chunks},{fixture:016x},{fingerprint:016x},{triplet},{pos},{},{},{},{},{suffix}",
                K[k], v.submit_call_ns, v.call_start_to_callback_ns, v.submit_return_to_callback_ns
            )?;
        }
    }
    out.flush()?;
    let counts = counts?;
    for k in 1..K.len() {
        let paired = |field: fn(Timing) -> u64| {
            rank(
                measurements
                    .iter()
                    .map(|(_, rows)| {
                        // Signed difference: retain negative estimates caused by jitter.
                        (i128::from(field(rows[k])) - i128::from(field(rows[0]))) as f64
                            / f64::from(K[k] - 1)
                    })
                    .collect(),
            )
        };
        let from_start = paired(|t| t.call_start_to_callback_ns);
        let from_return = paired(|t| t.submit_return_to_callback_ns);
        println!(
            "throughput done case={id} condition={label} k={} digest={:08x} paired_start_ns_p50_p95_p99={from_start:?} paired_return_ns_p50_p95_p99={from_return:?}",
            K[k], counts.digest
        );
    }
    Ok(())
}

const FRAME_GROUPS: u32 = 1_024;
const FRAME_LANES: u32 = 64;
const FRAME_STEPS: u32 = 96;
const FRAME_BYTES: u64 = FRAME_GROUPS as u64 * FRAME_LANES as u64 * 4;
const WARM_DISPATCHES: u32 = 16;

pub struct FrameLoad {
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
}

impl FrameLoad {
    pub fn new(gpu: &OffscreenDevice) -> Result<Self> {
        let limits = gpu.device.limits();
        if FRAME_BYTES > limits.max_buffer_size
            || FRAME_BYTES > limits.max_storage_buffer_binding_size
            || FRAME_GROUPS > limits.max_compute_workgroups_per_dimension
            || FRAME_LANES > limits.max_compute_invocations_per_workgroup
            || FRAME_LANES > limits.max_compute_workgroup_size_x
        {
            return Err("device limits do not support the fixed M1 diagnostic frame load".into());
        }
        let scratch = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("E2 M1 diagnostic private frame scratch"),
            size: FRAME_BYTES,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("E2 M1 diagnostic compute frame load, not rasterization"),
                source: wgpu::ShaderSource::Wgsl(include_str!("frame_load.wgsl").into()),
            });
        let pipeline = gpu
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("E2 M1 diagnostic frame load"),
                layout: None,
                module: &shader,
                entry_point: Some("frame_load"),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &[
                        ("lanes", f64::from(FRAME_LANES)),
                        ("steps", f64::from(FRAME_STEPS)),
                    ],
                    ..Default::default()
                },
                cache: None,
            });
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("E2 M1 diagnostic private storage binding"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: scratch.as_entire_binding(),
            }],
        });
        Ok(Self { pipeline, group })
    }

    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("E2 M1 diagnostic synthetic frame dispatch (no raster)"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        pass.dispatch_workgroups(FRAME_GROUPS, 1, 1);
    }
}

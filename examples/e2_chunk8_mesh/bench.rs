use crate::{IN_FLIGHT, Result, m0_time, workload};
use bootstarp_render::OffscreenDevice;
use std::{
    collections::VecDeque,
    fs::File,
    io::{BufWriter, Write},
    path::Path,
    sync::{Arc, OnceLock},
    time::Instant,
};
use voxel_render::gpu::chunk8_mesh::{Batch, Halo, Mesher};

const N: u32 = 400;
const WARM: u32 = 24;
const CAL_N: u32 = 24;
const CAL_WARM: u32 = 8;
const CAL: [u32; 3] = [0, 1, 8];

struct Trial {
    submitted: Instant,
    observed: Arc<OnceLock<Instant>>,
}

struct Samples {
    ticks: Option<(f64, Vec<u64>)>,
    observed_ns: Vec<f64>,
    warmup: u32,
}

impl Samples {
    fn ticks(&self, i: usize) -> Option<(u64, u64, f64, f64)> {
        let (p, a) = self.ticks.as_ref()?;
        let t = 2 * (i + self.warmup as usize);
        let (lo, hi) = (a[t], a[t + 1]);
        Some((lo, hi, *p, (hi - lo) as f64 * p))
    }

    fn gpu(&self) -> Vec<f64> {
        (0..self.observed_ns.len())
            .filter_map(|i| self.ticks(i).map(|t| t.3))
            .collect()
    }
}

fn rank(mut samples: Vec<f64>) -> [f64; 3] {
    samples.sort_unstable_by(f64::total_cmp);
    [50, 95, 99].map(|p| samples[(p * samples.len()).div_ceil(100) - 1])
}

fn sample(
    gpu: &OffscreenDevice,
    mesher: &Mesher,
    batch: &Batch,
    repetitions: u32,
    warmup: u32,
    samples: u32,
    timed: bool,
) -> Result<Samples> {
    let count = warmup + samples;
    let ticks = timed
        .then(|| m0_time::Timeline::new(gpu, 2 * count))
        .transpose()?;
    let mut pending: VecDeque<(wgpu::SubmissionIndex, Arc<OnceLock<Instant>>)> =
        VecDeque::with_capacity(IN_FLIGHT);
    let mut trials = Vec::with_capacity(count as usize);
    for i in 0..count {
        if pending.len() == IN_FLIGHT {
            let (oldest, done) = pending.pop_front().expect("full");
            gpu.device.poll(wgpu::PollType::Poll)?;
            if done.get().is_none() {
                m0_time::wait(gpu, oldest)?;
            }
        }
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("E2 mesh one measured submission"),
            });
        mesher.encode_marker(&mut enc, batch, ticks.as_ref().map(|t| (&t.queries, 2 * i)));
        for _ in 0..repetitions {
            mesher.encode(&mut enc, batch);
        }
        mesher.encode_marker(
            &mut enc,
            batch,
            ticks.as_ref().map(|t| (&t.queries, 2 * i + 1)),
        );
        let index = gpu.queue.submit([enc.finish()]);
        let submitted = Instant::now();
        let index = index.ok_or("Chunk8 measured submission failed")?;
        let observed = Arc::new(OnceLock::new());
        let ready = observed.clone();
        gpu.queue.on_submitted_work_done(move || {
            let _ = ready.set(Instant::now());
        });
        pending.push_back((index, observed.clone()));
        trials.push(Trial {
            submitted,
            observed,
        });
    }
    let producer = pending.back().expect("nonempty measurement").0.clone();
    m0_time::wait(gpu, producer.clone())?;
    let observed_ns = trials
        .iter()
        .skip(warmup as usize)
        .map(|x| {
            x.observed
                .get()
                .map(|t| t.saturating_duration_since(x.submitted).as_secs_f64() * 1e9)
                .ok_or("missing submission callback")
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let ticks = if let Some(t) = ticks {
        let a = t.read(gpu, producer)?;
        for (i, x) in a.chunks_exact(2).enumerate().skip(warmup as usize) {
            if x[0] == 0 || x[0] >= x[1] {
                return Err(format!("invalid unfiltered timestamp #{i}: {x:?}").into());
            }
        }
        Some((t.period_ns, a))
    } else {
        None
    };
    Ok(Samples {
        ticks,
        observed_ns,
        warmup,
    })
}

pub struct Case<'a> {
    pub id: &'static str,
    pub primary: bool,
    pub fixture: u64,
    pub fingerprint: u64,
    pub chunks: Vec<Halo<'a>>,
    pub classes: &'a [u8; 256],
}

impl<'a> From<&'a workload::Batch> for Case<'a> {
    fn from(source: &'a workload::Batch) -> Self {
        Self {
            id: source.id,
            primary: source.primary,
            fixture: source.fixture,
            fingerprint: source.fingerprint,
            classes: &[0; 256],
            chunks: source
                .chunks
                .iter()
                .map(|c| Halo {
                    chunk: c.coord.to_array(),
                    raw: &c.raw,
                })
                .collect(),
        }
    }
}

fn prepare(gpu: &Mesher, source: &Case<'_>) -> Result<Batch> {
    Ok(gpu.prepare(source.chunks.iter().copied(), source.classes)?)
}

pub fn benchmark(
    gpu: &OffscreenDevice,
    mesher: &Mesher,
    cases: &[Case<'_>],
    asc: bool,
    timed: bool,
    output: &Path,
) -> Result<()> {
    let order = if asc { "asc" } else { "desc" };
    let mut indices: Vec<usize> = (0..cases.len()).collect();
    if !asc {
        indices.reverse();
    }
    let mut out = BufWriter::new(File::create(output)?);
    writeln!(
        out,
        "order,timed,case,primary,chunks,input_fingerprint,sample,t0,t1,period_ns,mesh_gpu_ns,submit_to_callback_ns,quads,slopes,mesh_bytes,halo_bytes,spill,overflow_slices,max_slice,digest"
    )?;
    for i in indices {
        let case = &cases[i];
        let batch = prepare(mesher, case)?;
        println!(
            "bench begin order={order} timed={timed} case={} primary={} chunks={} fixture={:016x} fingerprint={:016x} warm={WARM} samples={N} in_flight={IN_FLIGHT}",
            case.id,
            case.primary,
            case.chunks.len(),
            case.fixture,
            case.fingerprint
        );
        let result = sample(gpu, mesher, &batch, 1, WARM, N, timed)?;
        let (_, total, digest) = batch.census(&gpu.queue)?;
        let mesh_bytes = 4 * (u64::from(total.quads) + u64::from(total.slopes));
        for (j, &wall) in result.observed_ns.iter().enumerate() {
            let stamp = result.ticks(j).map_or(",,,".into(), |(a, b, p, ns)| {
                format!("{a},{b},{p:.9},{ns:.3}")
            });
            writeln!(
                out,
                "{order},{timed},{},{},{},{:016x},{j},{stamp},{wall:.0},{},{},{mesh_bytes},{},{},{},{},{digest:08x}",
                case.id,
                case.primary,
                case.chunks.len(),
                case.fingerprint,
                total.quads,
                total.slopes,
                batch.bytes.halo,
                total.spill,
                total.overflow_slices,
                total.max_slice
            )?;
        }
        let cb = rank(result.observed_ns.clone());
        let stamped = result.gpu();
        let g = (!stamped.is_empty()).then(|| rank(stamped));
        println!(
            "bench done case={} counts={total:?} mesh_bytes={mesh_bytes} halo_bytes={} digest={digest:08x} gpu_ns_p50_p95_p99={g:?} callback_ns_p50_p95_p99={cb:?}",
            case.id, batch.bytes.halo
        );
        out.flush()?;
    }
    Ok(())
}

pub fn calibrate(
    gpu: &OffscreenDevice,
    mesher: &Mesher,
    cases: &[workload::Batch],
    output: &Path,
) -> Result<()> {
    let fixture = cases
        .iter()
        .find(|b| b.id == "ship-1000")
        .ok_or("missing calibration fixture")?;
    let batch = prepare(mesher, &Case::from(fixture))?;
    let mut out = BufWriter::new(File::create(output)?);
    writeln!(
        out,
        "mode,repetitions,sample,t0,t1,period_ns,mesh_gpu_ns,submit_to_callback_ns"
    )?;
    let mut p50 = [[0.0; 3]; 2];
    println!(
        "calibrate fixture={} fingerprint={:016x} repetitions={CAL:?} warm={CAL_WARM} n={CAL_N} in_flight={IN_FLIGHT}",
        fixture.id, fixture.fingerprint
    );
    for (mode, timed) in [true, false].into_iter().enumerate() {
        for (k, reps) in CAL.into_iter().enumerate() {
            let result = sample(gpu, mesher, &batch, reps, CAL_WARM, CAL_N, timed)?;
            for (i, &wall) in result.observed_ns.iter().enumerate() {
                let stamp = result.ticks(i).map_or(",,,".into(), |(a, b, p, ns)| {
                    format!("{a},{b},{p:.9},{ns:.3}")
                });
                writeln!(out, "{timed},{reps},{i},{stamp},{wall:.0}")?;
            }
            let dropped_by_design = result.gpu();
            let wall = rank(result.observed_ns);
            let measured = timed.then(|| rank(dropped_by_design));
            p50[mode][k] = measured.map_or(wall[0], |p| p[0]);
            println!(
                "calibrate timed={timed} repetitions={reps} gpu_ns_p50_p95_p99={measured:?} callback_ns_p50_p95_p99={wall:?}"
            );
        }
    }
    out.flush()?;
    let scales = p50.map(|p| p[2] / p[1]);
    let reliable_scale = scales.into_iter().all(|x| x.is_finite() && x >= 3.0);
    println!(
        "calibrate scale 8/1 GPU={:.3} queryless_callback={:.3} reliable={reliable_scale}",
        scales[0], scales[1]
    );
    if !reliable_scale {
        return Err("Chunk8 timestamp scale did not pass; retain all raw samples".into());
    }
    Ok(())
}

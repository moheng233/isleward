//! 固定种子 E2 M0。只消费生产 CPU 权威，本例不触碰旧回放。
#[path = "e2_tree64_m0/audit_cases.rs"]
mod audit_cases;
#[path = "e2_tree64_m0/timing.rs"]
mod timing;
#[path = "e2_tree64_m0/workload.rs"]
mod workload;

use std::{
    collections::VecDeque,
    fs::File,
    io::{BufWriter, Write},
    path::Path,
    sync::Arc,
    time::{Duration, Instant},
};

use bootstarp_render::{OffscreenDevice, conf::GraphicsOptions};
use glam::{DVec3, IVec3};
use voxel::{ModelVersion, Symbol, VoxelModel};
use voxel_render::gpu::tree64_pool::{
    EditTimings, EditUpload, GpuTree, PoolConfig, ProbePoint, ProbeStamp, Ticket,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const SEED: u32 = 24301;
const IN_FLIGHT: usize = 2;

fn publish(
    model: &mut VoxelModel,
    writes: impl IntoIterator<Item = (IVec3, Symbol)>,
) -> Result<Arc<ModelVersion>> {
    let mut edit = model.begin_edit();
    for (p, v) in writes {
        edit.set(p, v)
            .map_err(|e| format!("CPU edit {p} -> {v:?}: {e:?}"))?;
    }
    edit.publish();
    Ok(model.snapshot())
}

fn ns(d: Duration) -> f64 {
    d.as_secs_f64() * 1e9
}

fn load(g: &OffscreenDevice, upload: EditUpload) -> Result<(VoxelModel, GpuTree)> {
    let start = Instant::now();
    let w = isleward::demo::island::world(SEED, DVec3::ZERO);
    let model = w.entities.into_iter().next().ok_or("island missing")?.model;
    let generated = start.elapsed();
    let snap = model.snapshot();
    assert_eq!(
        (snap.occupied_blocks(), snap.occupied_voxels()),
        (20_742, 355_311_360)
    );
    let (tree, t) =
        GpuTree::load_with_upload(&g.device, &g.queue, PoolConfig::ISLAND, snap, upload)?;
    println!(
        "load seed={SEED} revision={} generate_ns={:.0} derive_ns={:.0} prepare_ns={:.0} encode_ns={:.0} submit_ns={:.0} callback_total_ns={:.0} upload_bytes={:?} usage={:?}",
        tree.revision(),
        ns(generated),
        ns(t.derive),
        ns(t.prepare),
        ns(t.encode),
        ns(t.submit),
        ns(t.callback_total),
        t.upload_bytes,
        tree.usage()
    );
    Ok((model, tree))
}

#[derive(Clone)]
struct Row {
    item: EditTimings,
    ticket: Ticket,
    request: Instant,
    ready: Instant,
    ring_wait: Duration,
}

fn histogram(values: impl Iterator<Item = f64>) -> [f64; 3] {
    let mut a: Vec<_> = values.collect();
    a.sort_unstable_by(f64::total_cmp);
    [50, 95, 99].map(|p| a[(a.len() * p).div_ceil(100) - 1])
}

fn measure(
    gpu: &OffscreenDevice,
    asc: bool,
    destination: &Path,
    timed: bool,
    upload: EditUpload,
) -> Result<()> {
    let (mut model, mut tree) = load(gpu, upload)?;
    let mut counts = workload::COUNTS;
    if !asc {
        counts.reverse();
    }
    let tapes = {
        let original = model.snapshot();
        counts.map(|n| workload::tape(&original, n))
    };
    let mut out = BufWriter::new(File::create(destination)?);
    writeln!(
        out,
        "dirty,sample,frame,revision,input_fingerprint,candidate,authoritative_ns,maintain_ns,derive_ns,stage_ns,encode_ns,submit_ns,commit_cpu_ns,ring_wait_ns,ready_to_submit_ns,submit_to_callback_ns,ready_to_callback_ns,request_to_callback_ns,copy_commands,upload_bytes,node_bytes,header_bytes,payload0_bytes,payload1_bytes,payload2_bytes,t0,t1,t2,timestamp_period_ns,gpu_copy_bracket_ns,gpu_switch_bracket_ns,gpu_total_bracket_ns,ready_to_consume_estimate_ns,ingress_bytes,explicit_staging_bytes,receipt_bytes,scatter_dispatches,scatter_descriptors"
    )?;
    for (n, tape) in counts.into_iter().zip(tapes) {
        println!(
            "bench begin order={} timestamps={timed} dirty={n} fingerprint={:016x} warmup={} samples={} in_flight={IN_FLIGHT} original_uniform={} original_mixed={}",
            if asc { "asc" } else { "desc" },
            tape.fingerprint,
            workload::WARMUP,
            workload::SAMPLES,
            tape.uniform_bricks,
            tape.mixed_bricks
        );
        let timeline = timed
            .then(|| timing::Timeline::new(gpu, 3 * tape.edits.len() as u32))
            .transpose()?;
        // One stable representative tree lookup per marker. In the audit mode all
        // dirty voxels are verified; this probe is kept fixed for fair timing.
        let anchor = tape.edits[0][0].0;
        let probe = tree.new_probe(&[ProbePoint::tree(anchor)])?;
        let mut pending: VecDeque<Ticket> = VecDeque::with_capacity(IN_FLIGHT);
        let mut records = Vec::with_capacity(tape.edits.len());
        for (i, writes) in tape.edits.iter().enumerate() {
            let gate = Instant::now();
            if pending.len() == IN_FLIGHT {
                let oldest = pending.pop_front().unwrap();
                gpu.device.poll(wgpu::PollType::Poll)?;
                if oldest.observed_done().is_none() {
                    timing::wait(gpu, oldest.index)?;
                }
            }
            let request = Instant::now();
            let target = publish(&mut model, writes.iter().copied())?;
            let ready = Instant::now();
            let (item, ticket) = tree
                .edit(
                    target,
                    Some(&probe),
                    timeline.as_ref().map(|timeline| ProbeStamp {
                        query_set: &timeline.queries,
                        first: 3 * i as u32,
                    }),
                )?
                .expect("net edit must publish");
            assert_eq!(item.dirty_bricks, n);
            if upload == EditUpload::ComputeScatter {
                assert_eq!(
                    (
                        item.copy_commands,
                        item.scatter_dispatches,
                        item.receipt_bytes
                    ),
                    (3, 1, 4)
                );
            }
            pending.push_back(ticket.clone());
            records.push(Row {
                item,
                ticket,
                request,
                ready,
                ring_wait: request - gate,
            });
        }
        let last = pending.back().unwrap().index.clone();
        let ticks = if let Some(timeline) = &timeline {
            Some(timeline.read(gpu, last)?)
        } else {
            timing::wait(gpu, last)?;
            None
        };
        let values = tree.read_probe(&probe)?;
        let expected = model.snapshot();
        assert_eq!(values[0].revision(), expected.version());
        assert_eq!(values[0].raw, u32::from(expected.symbol_at(anchor).0));
        let mut rows = Vec::with_capacity(workload::SAMPLES);
        for (i, r) in records.iter().enumerate().skip(workload::WARMUP) {
            let observed = r
                .ticket
                .observed_done()
                .ok_or("submitted work callback missing")?;
            let callback = ns(observed.saturating_duration_since(r.ticket.submitted_at));
            let ready_callback = ns(observed.saturating_duration_since(r.ready));
            let request_callback = ns(observed.saturating_duration_since(r.request));
            let ready_submit = ns(r.ticket.submitted_at - r.ready);
            let (copy, switch, total, proxy, stamp_csv) = if let Some((period, ticks)) =
                timeline.as_ref().map(|t| t.period_ns).zip(ticks.as_ref())
            {
                let [t0, t1, t2] = *<&[u64; 3]>::try_from(&ticks[3 * i..3 * i + 3])?;
                let interval = |a: u64, b: u64| -> Result<f64> {
                    let dt = b
                        .checked_sub(a)
                        .filter(|&dt| dt > 0)
                        .ok_or("invalid timestamp bracket")?;
                    Ok(dt as f64 * period)
                };
                let copy = interval(t0, t1)?;
                let switch = interval(t1, t2)?;
                let total = interval(t0, t2)?;
                let proxy = ready_submit + total;
                (
                    copy,
                    switch,
                    total,
                    proxy,
                    format!(
                        "{t0},{t1},{t2},{period:.9},{copy:.3},{switch:.3},{total:.3},{proxy:.3}"
                    ),
                )
            } else {
                (
                    f64::NAN,
                    f64::NAN,
                    f64::NAN,
                    f64::NAN,
                    String::from(",,,,,,,"),
                )
            };
            let x = r.item;
            let bytes = x.upload_bytes.iter().sum::<u64>();
            let [node, header, p0, p1, p2] = x.upload_bytes;
            writeln!(
                out,
                "{n},{},{},{},{:016x},{},{:.0},{:.0},{:.0},{:.0},{:.0},{:.0},{:.0},{:.0},{ready_submit:.0},{callback:.0},{ready_callback:.0},{request_callback:.0},{},{bytes},{node},{header},{p0},{p1},{p2},{stamp_csv},{},{},{},{},{}",
                i - workload::WARMUP,
                x.frame,
                x.revision,
                tape.fingerprint,
                x.candidate_bricks,
                ns(r.ready - r.request),
                ns(x.maintain),
                ns(x.derive),
                ns(x.stage),
                ns(x.encode),
                ns(x.submit),
                ns(x.commit_cpu),
                ns(r.ring_wait),
                x.copy_commands,
                x.ingress_bytes,
                x.explicit_staging_bytes,
                x.receipt_bytes,
                x.scatter_dispatches,
                x.scatter_descriptors,
            )?;
            rows.push([
                ns(r.ready - r.request),
                ns(x.derive),
                bytes as f64,
                copy,
                switch,
                total,
                proxy,
                ready_callback,
                request_callback,
            ]);
        }
        assert_eq!(rows.len(), workload::SAMPLES);
        for (k, label) in [
            "authority_ns",
            "derive_ns",
            "upload_bytes",
            "copy_bracket_ns",
            "switch_bracket_ns",
            "gpu_total_ns",
            "ready_to_consume_estimate_ns",
            "ready_to_callback_ns",
            "request_to_callback_ns",
        ]
        .into_iter()
        .enumerate()
        {
            if !timed && (3..=6).contains(&k) {
                continue;
            }
            let [p50, p95, p99] = histogram(rows.iter().map(|r| r[k]));
            println!(
                "bench dirty={n} metric={label} n={} p50={p50:.3} p95={p95:.3} p99={p99:.3}",
                rows.len()
            );
        }
        out.flush()?;
    }
    timing::wait(gpu, tree.idle_frame()?.index)?;
    timing::wait(gpu, tree.idle_frame()?.index)?;
    tree.collect()?;
    assert_eq!(tree.usage().retired_bytes, [0; 5]);
    if upload == EditUpload::ComputeScatter {
        assert_eq!(
            tree.scatter_receipts(),
            [
                (workload::COUNTS.len() * (workload::SAMPLES + workload::WARMUP)) as u64,
                0
            ]
        );
    }
    let proof = tree.audit(&model.snapshot())?;
    assert_eq!(
        (
            proof.sectors,
            proof.uniform_bricks,
            proof.mixed_bricks,
            proof.occupied_voxels
        ),
        (316, 4_451_632, 1_513_968, 355_311_360)
    );
    println!(
        "bench drained proof={proof:?} usage={:?} reclaimed={:?} scatter_receipts={:?}",
        tree.usage(),
        tree.reclaimed_bytes(),
        tree.scatter_receipts(),
    );
    Ok(())
}

fn main() -> Result<()> {
    let mut args: Vec<_> = std::env::args().skip(1).collect();
    let upload = if args.first().is_some_and(|a| a == "scatter") {
        args.remove(0);
        EditUpload::ComputeScatter
    } else {
        EditUpload::CopyRuns
    };
    let usage = "usage: scripts/run-with-vulkan.sh <e2_tree64_m0> [scatter] small|audit|calibrate [submitted]|bench asc|desc <csv> [queryless]";
    if !matches!(
        args.iter()
            .map(String::as_str)
            .collect::<Vec<_>>()
            .as_slice(),
        ["small" | "audit" | "calibrate"]
            | ["calibrate", "submitted"]
            | ["bench", "asc" | "desc", _]
            | ["bench", "asc" | "desc", _, "queryless"]
    ) {
        return Err(usage.into());
    }
    if std::env::var("BOOTSTARP_GPU_BACKEND").as_deref() != Ok("vulkan") {
        return Err("run this executable via scripts/run-with-vulkan.sh".into());
    }
    let queryless = args.first().is_some_and(|command| command == "bench")
        && args.last().is_some_and(|argument| argument == "queryless")
        && args.len() == 4;
    let g = OffscreenDevice::new_blocking(
        GraphicsOptions::strict_vulkan().with_timestamp_queries(!queryless),
    )?;
    let limits = g.device.limits();
    println!(
        "e2_m0 device={:?} upload={upload:?} build={} timestamp_period_ns={} max_storage_binding={} max_buffer={} max_storage_per_stage={}",
        g.adapter_info,
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        },
        g.queue.get_timestamp_period(),
        limits.max_storage_buffer_binding_size,
        limits.max_buffer_size,
        limits.max_storage_buffers_per_shader_stage
    );
    match args[0].as_str() {
        "small" => audit_cases::small(&g, upload)?,
        "audit" => {
            audit_cases::small(&g, upload)?;
            let (mut model, mut tree) = load(&g, upload)?;
            audit_cases::island(&g, &mut model, &mut tree)?;
        }
        "calibrate" => timing::calibration(&g, args.len() == 2)?,
        "bench" => measure(
            &g,
            args[1] == "asc",
            Path::new(&args[2]),
            !queryless,
            upload,
        )?,
        _ => unreachable!(),
    }
    Ok(())
}

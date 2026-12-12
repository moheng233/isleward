use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
    sync::{Arc, OnceLock},
    time::Instant,
};

use bootstarp_render::OffscreenDevice;
use voxel_render::gpu::chunk8_mesh::{Batch, Mesher};

use crate::{Result, bench::Case, m0_time};

const K: [u32; 3] = [1, 8, 32];
const ORDERS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [1, 2, 0],
    [2, 0, 1],
    [0, 2, 1],
    [2, 1, 0],
    [1, 0, 2],
];
const WARM: usize = 12;
const N: usize = 48;

#[derive(Clone, Copy, Default)]
struct Timing {
    submit_call_ns: u64,
    call_start_to_callback_ns: u64,
    submit_return_to_callback_ns: u64,
}

fn once(g: &OffscreenDevice, m: &Mesher, b: &Batch, k: u32) -> Result<Timing> {
    let mut enc = g
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("E2 throughput one submission"),
        });
    for _ in 0..k {
        // Count, allocation and emit are separate Vulkan dispatches with
        // storage hazards between them, also across repetitions on this batch.
        m.encode(&mut enc, b);
    }
    m.encode_marker(&mut enc, b, None);
    let cmd = enc.finish();
    let observed = Arc::new(OnceLock::new());
    let cb = observed.clone();
    let start = Instant::now();
    let idx = g.queue.submit([cmd]);
    let returned = Instant::now();
    let idx = idx.ok_or("Chunk8 throughput submission failed")?;
    g.queue.on_submitted_work_done(move || {
        let _ = cb.set(Instant::now());
    });
    // No other work is in flight. Do not include encoder construction,
    // query resolution, readback, or the next sample's work in this interval.
    m0_time::wait(g, idx)?;
    let end = observed
        .get()
        .ok_or("missing isolated throughput callback")?;
    let ns = |a: Instant, b: Instant| u64::try_from(a.duration_since(b).as_nanos());
    Ok(Timing {
        submit_call_ns: ns(returned, start)?,
        call_start_to_callback_ns: ns(*end, start)?,
        submit_return_to_callback_ns: ns(*end, returned)?,
    })
}

pub fn run(
    g: &OffscreenDevice,
    m: &Mesher,
    cases: &[Case<'_>],
    asc: bool,
    output: &Path,
) -> Result<()> {
    let mut out = BufWriter::new(File::create(output)?);
    writeln!(
        out,
        "order,case,primary,chunks,fingerprint,triplet,position,k,submit_call_ns,call_start_to_callback_ns,submit_return_to_callback_ns,quads,slopes,mesh_bytes,digest"
    )?;
    let order = if asc { "asc" } else { "desc" };
    let mut order_indices = (0..cases.len())
        .filter(|&i| cases[i].primary || cases[i].id == "synthetic-worst")
        .collect::<Vec<_>>();
    if !asc {
        order_indices.reverse();
    }
    for i in order_indices {
        let case = &cases[i];
        let b = m.prepare(case.chunks.iter().copied(), case.classes)?;
        println!(
            "throughput begin case={} order={order} k={K:?} warm_triplets={WARM} measured_triplets={N} fingerprint={:016x}",
            case.id, case.fingerprint
        );
        let mut measurements = Vec::with_capacity(N);
        for j in 0..WARM + N {
            let seq = ORDERS[j % ORDERS.len()];
            let mut records = [Timing::default(); 3];
            for k in seq {
                records[k] = once(g, m, &b, K[k])?;
            }
            if j >= WARM {
                measurements.push((seq, records));
            }
        }
        let (_, totals, digest) = b.census(&g.queue)?;
        let bytes = 4 * (u64::from(totals.quads) + u64::from(totals.slopes));
        for (t, (seq, records)) in measurements.into_iter().enumerate() {
            for (pos, k) in seq.into_iter().enumerate() {
                let v = records[k];
                writeln!(
                    out,
                    "{order},{},{},{},{:016x},{t},{pos},{},{},{},{},{},{},{bytes},{digest:08x}",
                    case.id,
                    case.primary,
                    case.chunks.len(),
                    case.fingerprint,
                    K[k],
                    v.submit_call_ns,
                    v.call_start_to_callback_ns,
                    v.submit_return_to_callback_ns,
                    totals.quads,
                    totals.slopes
                )?;
            }
        }
        out.flush()?;
        println!(
            "throughput done case={} order={order} output={totals:?} mesh_bytes={bytes} digest={digest:08x}",
            case.id
        );
    }
    Ok(())
}

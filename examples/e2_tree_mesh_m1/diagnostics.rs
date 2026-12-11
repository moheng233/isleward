//! Diagnostic runs only; never append these rows to the formal throughput protocol.

use crate::{
    Engine, Result, bench,
    corpus::{Corpus, Item},
};
use bootstarp_render::OffscreenDevice;
use std::io::Write;
use voxel_render::gpu::e2_m1::DirectBatch;

const ISLAND_100: &str = "island-100";

/// Run `sandwich` and `alone` in separate processes with the same initialization.
pub fn position(
    g: &OffscreenDevice,
    e: &Engine,
    mode: &str,
    writer: &mut impl Write,
) -> Result<()> {
    let sandwich = match mode {
        "sandwich" => true,
        "alone" => false,
        _ => return Err("M1 position diagnostic requires sandwich or alone".into()),
    };
    let corpus = Corpus::new(e, false)?;
    if corpus.cases.len() != 9 {
        return Err("M1 position diagnostic requires the frozen nine-case corpus".into());
    }
    let island = corpus
        .cases
        .iter()
        .find(|item| item.desc.id == ISLAND_100)
        .ok_or("missing island-100 diagnostic case")?;
    writeln!(writer, "{}", bench::THROUGHPUT_HEADER)?;
    // Keep the original DirectBatch alive across every intervening case.
    island.with_work(e, |work, census| {
        let condition = bench::Condition::Baseline;
        let first = if sandwich { "first" } else { "alone" };
        let mut first_output = None;
        bench::throughput(g, writer, first, condition, island.desc, work, || {
            let output = census()?;
            first_output = Some(mesh_signature(&output));
            Ok(output)
        })?;
        if sandwich {
            for item in corpus.ordered("asc").filter(|item| item.desc.id != ISLAND_100) {
                item.with_work(e, |work, census| {
                    bench::throughput(g, writer, "middle", condition, item.desc, work, census)
                })?;
            }
            let mut tail_output = None;
            bench::throughput(g, writer, "tail", condition, island.desc, work, || {
                let output = census()?;
                tail_output = Some(mesh_signature(&output));
                Ok(output)
            })?;
            // Keep the raw evidence in the CSV before enforcing the invariant.
            if first_output != tail_output {
                return Err(format!(
                    "{ISLAND_100} changed mesh output from first {first_output:?} to tail {tail_output:?}"
                )
                .into());
            }
        }
        Ok(())
    })
}

fn mesh_signature(m: &bench::Output) -> [u32; 6] {
    [
        m.quads,
        m.slopes,
        m.spill,
        m.overflow_slices,
        m.max_slice,
        m.digest,
    ]
}

/// Run `asc` and `desc` in separate processes, reversing both case and stage order.
pub fn stages(g: &OffscreenDevice, e: &Engine, order: &str, writer: &mut impl Write) -> Result<()> {
    let stages = match order {
        "asc" => [Stage::Gather, Stage::Mesh],
        "desc" => [Stage::Mesh, Stage::Gather],
        _ => return Err("M1 stage diagnostic requires asc or desc".into()),
    };
    let corpus = Corpus::new(e, false)?;
    if corpus.cases.iter().filter(|item| item.desc.primary).count() != 4 {
        return Err("M1 stage diagnostic requires the frozen four primary cases".into());
    }
    writeln!(writer, "{}", bench::THROUGHPUT_HEADER)?;
    for item in corpus.ordered(order).filter(|item| item.desc.primary) {
        let batch = item.prepare(e)?;
        for stage in stages {
            stage.measure(g, e, writer, order, item, &batch)?;
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum Stage {
    Gather,
    Mesh,
}

impl Stage {
    fn measure(
        self,
        g: &OffscreenDevice,
        e: &Engine,
        writer: &mut impl Write,
        order: &str,
        item: &Item,
        batch: &DirectBatch,
    ) -> Result<()> {
        if matches!(self, Self::Mesh) {
            // Populate the real mesh input in a separate, completed submission.
            let mut enc = e.encoder("E2 M1 mesh-only diagnostic gather setup");
            e.encode_gather(&mut enc, batch);
            e.run(enc)?;
        }
        let stage = match self {
            Self::Gather => "gather",
            Self::Mesh => "mesh",
        };
        let label = format!("{order}-{stage}");
        let round = |enc: &mut wgpu::CommandEncoder| match self {
            Self::Gather => e.encode_gather(enc, batch),
            Self::Mesh => e.encode_mesh(enc, batch),
        };
        let marker =
            |enc: &mut wgpu::CommandEncoder, stamp: Option<(&wgpu::QuerySet, u32)>| match self {
                Self::Gather => e.encode_gather_marker(enc, batch),
                Self::Mesh => e.marker(enc, batch, stamp),
            };
        let census = || match self {
            Self::Gather => gather_census(e, batch, &label, item.desc.id),
            Self::Mesh => mesh_census(e, batch, item.desc.id),
        };
        bench::throughput(
            g,
            writer,
            &label,
            bench::Condition::Baseline,
            item.desc,
            bench::Work {
                round: &round,
                marker: &marker,
            },
            census,
        )
    }
}

fn gather_census(
    e: &Engine,
    batch: &DirectBatch,
    order: &str,
    case: &str,
) -> Result<bench::Output> {
    // Read the halo only after all measurements. These rows have no mesh outputs.
    let words = e.read_packed_halo(batch)?;
    let packed_bytes = words.len() * std::mem::size_of::<u32>();
    let digest = words
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .fold(0x811c_9dc5_u32, |acc, b| {
            (acc ^ u32::from(b)).wrapping_mul(0x0100_0193)
        });
    println!(
        "diagnostic gather order={order} case={case} packed_bytes={packed_bytes} packed_fnv1a32={digest:08x} mesh_fields=unused_zero"
    );
    Ok(bench::Output {
        quads: 0,
        slopes: 0,
        spill: 0,
        overflow_slices: 0,
        max_slice: 0,
        digest,
    })
}

fn mesh_census(e: &Engine, batch: &DirectBatch, case: &str) -> Result<bench::Output> {
    let (m, digest) = e.census(batch)?;
    if m.faults != 0 {
        return Err(format!("{case} benchmark mesh faults: {}", m.faults).into());
    }
    Ok(bench::Output {
        quads: m.quads,
        slopes: m.slopes,
        spill: m.spill,
        overflow_slices: m.overflow_slices,
        max_slice: m.max_slice,
        digest,
    })
}

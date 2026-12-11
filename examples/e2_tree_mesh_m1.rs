//! E2 M1: experimental tree64 halo and resident edit integration on Vulkan.
#[path = "e2_tree_mesh_m1/bench.rs"]
mod bench;
#[path = "e2_tree_mesh_m1/corpus.rs"]
mod corpus;
#[path = "e2_tree_mesh_m1/diagnostics.rs"]
mod diagnostics;
#[path = "e2_tree_mesh_m1/edits.rs"]
mod edits;
#[path = "e2_tree_mesh_m1/verify_halo.rs"]
mod verify_halo;
#[path = "e2_tree_mesh_m1/verify_store.rs"]
mod verify_store;

#[allow(dead_code)]
#[path = "e2_tree64_m0/workload.rs"]
mod edit_tape;
#[allow(dead_code)]
#[path = "e2_tree64_m0/timing.rs"]
mod m0_time;
#[path = "e2_chunk8_mesh/oracle.rs"]
mod oracle;
#[path = "e2_chunk8_mesh/synthetic.rs"]
mod synthetic;
#[allow(dead_code)]
#[path = "e2_chunk8_mesh/workload.rs"]
mod workload;

use bootstarp_render::{OffscreenDevice, conf::GraphicsOptions};
use glam::IVec3;
use std::{
    fs::File,
    io::{BufWriter, Write},
    sync::Arc,
};
use voxel::{ModelVersion, Symbol, VoxelModel};
use voxel_render::gpu::e2_m1::Engine;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const IN_FLIGHT: usize = 2; // frozen M0 timing helper, not the joint edit policy
const OPAQUE: [u8; 256] = [0; 256];

fn publish(
    model: &mut VoxelModel,
    writes: impl IntoIterator<Item = (IVec3, Symbol)>,
) -> Result<Arc<ModelVersion>> {
    let mut transaction = model.begin_edit();
    for (p, s) in writes {
        transaction
            .set(p, s)
            .map_err(|x| format!("CPU authority edit {p} -> {s:?}: {x:?}"))?;
    }
    transaction.publish();
    Ok(model.snapshot())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let cmd: Vec<_> = args.iter().map(String::as_str).collect();
    if !matches!(
        cmd.as_slice(),
        ["small" | "halo-audit" | "boot"]
            | ["edit-audit", _]
            | ["calibrate", _]
            | ["bench" | "edit-bench", "asc" | "desc", _]
            | ["bench" | "edit-bench", "asc" | "desc", _, "queryless"]
            | ["diagnose-position", "sandwich" | "alone", _]
            | ["diagnose-stages", "asc" | "desc", _]
            | [
                "throughput",
                "baseline" | "warm" | "frame",
                "asc" | "desc",
                _
            ]
    ) {
        return Err("usage: scripts/run-with-vulkan.sh <e2_tree_mesh_m1> small | halo-audit | boot | edit-audit <1|4|16|256> | calibrate <csv> | bench|edit-bench asc|desc <csv> [queryless] | throughput baseline|warm|frame asc|desc <csv> | diagnose-position sandwich|alone <csv> | diagnose-stages asc|desc <csv>".into());
    }
    if std::env::var("BOOTSTARP_GPU_BACKEND").as_deref() != Ok("vulkan") {
        return Err("launch with scripts/run-with-vulkan.sh".into());
    }
    let timed = cmd[0] == "calibrate" || matches!(cmd[0], "bench" | "edit-bench") && cmd.len() == 3;
    let g = OffscreenDevice::new_blocking(
        GraphicsOptions::strict_vulkan().with_timestamp_queries(timed),
    )?;
    g.device
        .set_device_lost_callback(|why, msg| eprintln!("M1 device lost {why:?}: {msg}"));
    let x = g.device.limits();
    println!(
        "M1 device={:?} build={} timestamps={timed} period_ns={} max_storage_binding={} max_buffer={} max_storage_per_stage={} workgroup_storage={}",
        g.adapter_info,
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        },
        g.queue.get_timestamp_period(),
        x.max_storage_buffer_binding_size,
        x.max_buffer_size,
        x.max_storage_buffers_per_shader_stage,
        x.max_compute_workgroup_storage_size
    );
    let engine = Engine::new(&g.device, &g.queue)?;
    let open = |file: &str, header: &str| -> Result<BufWriter<File>> {
        let mut w = BufWriter::new(File::create(file)?);
        writeln!(w, "{header}")?;
        Ok(w)
    };
    match cmd.as_slice() {
        ["small"] => {
            verify_halo::edges(&engine)?;
            verify_store::small(&engine)
        }
        ["halo-audit"] => corpus::audit(&engine),
        ["boot"] => edits::boot(&engine),
        ["edit-audit", count] => edits::audit(&engine, count.parse()?),
        ["edit-bench", order, path, ..] => {
            edits::bench(&g, &engine, order, timed, &mut open(path, edits::HEADER)?)
        }
        ["diagnose-position", mode, path] => {
            diagnostics::position(&g, &engine, mode, &mut BufWriter::new(File::create(path)?))
        }
        ["diagnose-stages", order, path] => {
            diagnostics::stages(&g, &engine, order, &mut BufWriter::new(File::create(path)?))
        }
        ["calibrate", path] => {
            let data = corpus::Corpus::new(&engine, true)?;
            let b = data
                .cases
                .iter()
                .find(|b| b.desc.id == "ship-1000")
                .ok_or("missing calibration case")?;
            let mut file = open(path, bench::CALIBRATION_HEADER)?;
            b.with_work(&engine, |work, _| {
                bench::calibrate(&g, &mut file, b.desc, work)
            })
        }
        ["bench", order, path, ..] => {
            let data = corpus::Corpus::new(&engine, false)?;
            let mut w = open(path, bench::BENCH_HEADER)?;
            for b in data.ordered(order) {
                b.with_work(&engine, |work, census| {
                    bench::benchmark(&g, &mut w, order, timed, b.desc, work, census)
                })?;
            }
            Ok(())
        }
        ["throughput", condition, order, path] => {
            let data = corpus::Corpus::new(&engine, false)?;
            let load = (*condition != "baseline")
                .then(|| bench::FrameLoad::new(&g))
                .transpose()?;
            let condition = match *condition {
                "baseline" => bench::Condition::Baseline,
                "warm" => bench::Condition::Warm(load.as_ref().unwrap()),
                "frame" => bench::Condition::Frame(load.as_ref().unwrap()),
                _ => unreachable!(),
            };
            let mut w = open(path, bench::THROUGHPUT_HEADER)?;
            for b in data.ordered(order) {
                b.with_work(&engine, |work, census| {
                    bench::throughput(&g, &mut w, order, condition, b.desc, work, census)
                })?;
            }
            Ok(())
        }
        _ => unreachable!(),
    }
}

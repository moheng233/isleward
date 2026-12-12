//! E2 ③-R0: classify the already published mesh and count actual B winners.
//! This example does not add or replace a render pass in the benchmark.
#[path = "e2_resolve/fixture.rs"]
mod fixture;
#[path = "e2_r0/mesh.rs"]
mod mesh;
#[path = "e2_r0/output.rs"]
mod output;
#[path = "e2_r0/topology.rs"]
mod topology;

use bootstarp_render::{OffscreenDevice, conf::GraphicsOptions};
use std::{io::Write, path::Path, sync::Arc, time::Instant};
use voxel::ModelVersion;
use voxel_render::gpu::{
    e2_m1::{EditOptions, Engine, Resident, Snapshot, StoreConfig},
    e2_resolve::{Camera, Expansion, Renderer, decode_map},
    tree64_pool::PoolConfig,
};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const CONFIGS: [StoreConfig; 2] = [StoreConfig::ISLAND, StoreConfig::SHIP];
const HULL: PoolConfig = PoolConfig {
    node: 8 << 20,
    brick_header: 8 << 20,
    brick_payload: [8 << 20; 3],
};
const OPAQUE: [u8; 256] = [0; 256];

fn load(engine: &Engine, source: Arc<ModelVersion>, entity: usize) -> Result<(Resident, Snapshot)> {
    let (r, _) = Resident::load(
        engine,
        source,
        [PoolConfig::ISLAND, HULL][entity],
        CONFIGS[entity],
        OPAQUE,
    )?;
    let snap = r.snapshot(engine)?;
    Ok((r, snap))
}

fn camera(c: fixture::Camera) -> Camera {
    Camera {
        eye: c.eye,
        forward: c.forward,
        up: c.up,
        near: c.near,
        far: c.far,
        fov_y: c.fov_y,
        width: c.width,
        height: c.height,
    }
}

fn main() -> Result<()> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    let [out] = args.as_slice() else {
        return Err(
            "usage: scripts/run-with-vulkan.sh target/release/examples/e2_r0 <out-dir>".into(),
        );
    };
    if std::env::var("BOOTSTARP_GPU_BACKEND").as_deref() != Ok("vulkan") || cfg!(debug_assertions) {
        return Err("R0 requires the Vulkan wrapper and a release build".into());
    }
    capture(Path::new(out))?;
    println!("r0 gpu_complete=true all_cases=8");
    Ok(())
}

fn capture(out: &Path) -> Result<()> {
    let fixture = fixture::load()?;
    let g = OffscreenDevice::new_blocking(
        GraphicsOptions::strict_vulkan().with_timestamp_queries(false),
    )?;
    g.device
        .set_device_lost_callback(|why, text| eprintln!("E2 R0 device lost {why:?}: {text}"));
    println!(
        "r0 device={:?} build=release seed={} period={} tape={} sha256={}",
        g.adapter_info,
        fixture::SEED,
        fixture::PERIOD,
        fixture::TAPE_PATH,
        fixture::TAPE_SHA256
    );
    let engine = Engine::new(&g.device, &g.queue)?;
    let renderer = Renderer::new(&g.device)?;
    let mut csv = output::Csv::new(out)?;

    let (island, island_snap) = load(&engine, fixture.initial[0].clone(), 0)?;
    let island_edges = renderer.edges(&island, &island_snap)?;
    let island = Live {
        mesh: mesh::Catalog::read(&island, &island_snap, &fixture.initial[0], 0, &island_edges)?,
        resident: island,
        snap: island_snap,
        edges: island_edges,
    };
    csv.version(&island.mesh)?;
    let mut ship: Option<Live> = None;
    for case in &fixture.cases {
        let target = &case.snapshots[1];
        println!(
            "r0 case={} phase={} tick={:?} seed={} case_hash={:016x} tape_frame_hash={:?} rev={}/{}",
            case.id,
            case.phase,
            case.tick,
            case.seed,
            case.hash,
            case.tape_frame_hash,
            case.snapshots[0].version(),
            target.version()
        );
        if let Some(edit) = case.edit.as_ref().filter(|e| !e.before) {
            let old = ship.as_mut().ok_or("missing the pre-377 hull resident")?;
            if old.resident.revision() != edit.old_version {
                return Err("unpaired 377 M1 transaction".into());
            }
            let record = old
                .resident
                .edit(
                    &engine,
                    target.clone(),
                    EditOptions {
                        ready: Instant::now(),
                        stamps: None,
                        audit: true,
                    },
                )?
                .ok_or("missing the 377 M1 transaction")?;
            if record.faults != 0 || record.revision != edit.new_version {
                return Err(format!("377 M1 publication failed: {record:?}").into());
            }
            let snap = old.resident.snapshot(&engine)?;
            let (_, rebuilt) = load(&engine, target.clone(), 1)?;
            snap.same_semantics(&rebuilt)?;
            let edges = renderer.edges(&old.resident, &snap)?;
            let mesh = mesh::Catalog::read(&old.resident, &snap, target, 1, &edges)?;
            let before = fixture
                .cases
                .iter()
                .find(|c| c.id == "hull-panel-old")
                .ok_or("missing 377 old fixture")?;
            csv.edit(edit, &old.mesh, &mesh, &before.snapshots[1], target)?;
            println!(
                "r0 edit old={} new={} writes={} affected_chunks={} old_observe={} new_observe={} same_full_slots={} faults=0",
                edit.old_version,
                edit.new_version,
                edit.writes.len(),
                record.dirty.dispatched_chunks(),
                record.old.len(),
                record.after.len(),
                snap.slots.len()
            );
            csv.version(&mesh)?;
            old.snap = snap;
            old.edges = edges;
            old.mesh = mesh;
        } else if ship
            .as_ref()
            .is_none_or(|s| s.resident.revision() != target.version())
        {
            let (resident, snap) = load(&engine, target.clone(), 1)?;
            let edges = renderer.edges(&resident, &snap)?;
            let mesh = mesh::Catalog::read(&resident, &snap, target, 1, &edges)?;
            csv.version(&mesh)?;
            ship = Some(Live {
                resident,
                snap,
                edges,
                mesh,
            });
        }
        let ship = ship.as_ref().ok_or("missing hull")?;
        let entities = [&island, ship];
        let frame = renderer.prepare(
            camera(case.camera),
            entities.map(|s| &s.resident),
            case.poses,
            entities.map(|s| &s.edges),
            Expansion::B,
            true,
        )?;
        let mut encoder = g.device.create_command_encoder(&Default::default());
        frame.encode_compact(&mut encoder);
        frame.encode_raster(&mut encoder);
        frame.encode_resolve(&mut encoder);
        let submission_index = g
            .queue
            .submit([encoder.finish()])
            .ok_or("R0 frame submission failed")?;
        g.device.poll(wgpu::PollType::Wait {
            submission_index: Some(submission_index),
            timeout: None,
        })?;
        let list = frame.draw_list(&g.queue)?;
        let prefix = decode_map(
            CONFIGS,
            entities.map(|s| &s.snap),
            &list.header,
            &list.entries,
        )?;
        let image = frame.read(&g.queue)?;
        csv.case(
            case,
            entities.map(|s| &s.mesh),
            entities.map(|s| &s.edges),
            &list,
            &prefix,
            &image,
        )?;
        std::io::stdout().flush()?;
    }
    csv.flush()
}

struct Live {
    resident: Resident,
    snap: Snapshot,
    edges: voxel_render::gpu::e2_resolve::EdgeTable,
    mesh: mesh::Catalog,
}

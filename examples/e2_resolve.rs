//! E2 experiment §③. No change to the production renderer or frozen drivers.
#[path = "e2_resolve/audit.rs"]
mod audit;
#[path = "e2_resolve/bench.rs"]
mod bench;
#[path = "e2_resolve/discontinuity.rs"]
mod discontinuity;
#[path = "e2_resolve/fixture.rs"]
mod fixture;
#[path = "e2_resolve/png.rs"]
mod png;
#[path = "e2_resolve/r1.rs"]
mod r1;
#[path = "e2_resolve/r2.rs"]
mod r2;
#[path = "e2_resolve/r4/mod.rs"]
mod r4;
#[path = "e2_resolve/r5/mod.rs"]
mod r5;
#[path = "e2_resolve/r6/mod.rs"]
mod r6;
#[path = "e2_resolve/support.rs"]
mod support;
#[path = "e2_resolve/truth.rs"]
mod truth;

use bootstarp_render::{OffscreenDevice, conf::GraphicsOptions};
use std::{
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};
use voxel_render::gpu::{
    e2_m1::{EditOptions, Engine, Resident, Snapshot, StoreConfig},
    e2_resolve::{Camera, Expansion, Frame, Renderer, r2_probe},
    tree64_pool::PoolConfig,
};
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const HULL: PoolConfig = PoolConfig {
    node: 8 << 20,
    brick_header: 8 << 20,
    brick_payload: [8 << 20; 3],
};
const OPAQUE: [u8; 256] = [0; 256];
const USAGE: &str = "e2_resolve fixture | smoke|r3-smoke|r4-smoke | audit|slow|slow-off|r1-audit|r1-slow|r2-audit|r2-slow|r2-witness|r3-audit|r3-slow|r3-witness|r4-audit|r4-slow <dir> [case] | r2-census <r0-enhanced-dir> <dir> | timed|throughput|raster|calibrate|calibrate-queryless <asc|desc> <csv> <a|b> | r1-timed|r1-throughput|r3-timed|r3-throughput|r3-calibrate|r3-calibrate-queryless|r4-timed|r4-throughput|r4-calibrate|r4-calibrate-queryless <asc|desc> <csv>";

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
fn submit(g: &OffscreenDevice, e: wgpu::CommandEncoder) -> Result<()> {
    let t = g
        .queue
        .submit([e.finish()])
        .ok_or("E2 Resolve frame submission failed")?;
    g.device.poll(wgpu::PollType::Wait {
        submission_index: Some(t),
        timeout: None,
    })?;
    Ok(())
}
fn render(g: &OffscreenDevice, f: &Frame<'_>) -> Result<()> {
    let mut e = g.device.create_command_encoder(&Default::default());
    f.encode_joint(&mut e);
    submit(g, e)
}

fn smoke(g: &OffscreenDevice, engine: &Engine, r: &Renderer, r3: bool) -> Result<()> {
    use bootstarp_render::scene::RigidPose;
    use glam::{DQuat, DVec3, IVec3};
    use voxel::{Shape, Symbol, VoxelModel};
    let mut a = VoxelModel::empty();
    let mut b = VoxelModel::empty();
    let mut va = a.begin_edit();
    va.fill(
        IVec3::new(-20, -5, -2),
        IVec3::new(-16, 3, -2),
        Symbol::new(1, 28),
    )
    .map_err(|e| format!("smoke fill: {e:?}"))?;
    va.fill(
        IVec3::new(-15, -5, -2),
        IVec3::new(4, 3, -2),
        Symbol::new(1, 23),
    )
    .map_err(|e| format!("smoke fill: {e:?}"))?;
    va.publish();
    let mut vb = b.begin_edit();
    vb.set(IVec3::ZERO, Symbol::new(Shape::RampUpXPos as u8, 4))
        .map_err(|e| format!("smoke slope: {e:?}"))?;
    vb.publish();
    let aa = a.snapshot();
    let bb = b.snapshot();
    let (a, _) = Resident::load(engine, aa.clone(), HULL, StoreConfig::SHIP, OPAQUE)?;
    let (b, _) = Resident::load(engine, bb.clone(), HULL, StoreConfig::SHIP, OPAQUE)?;
    let snap = [a.snapshot(engine)?, b.snapshot(engine)?];
    let e = [r.edges(&a, &snap[0])?, r.edges(&b, &snap[1])?];
    let pose = [
        RigidPose::new(DVec3::ZERO, DQuat::IDENTITY).unwrap(),
        RigidPose::new(DVec3::new(-0.4, 0.10, -0.125), DQuat::IDENTITY).unwrap(),
    ];
    let c = Camera {
        eye: DVec3::new(-0.48, -1.6, 1.2),
        forward: DVec3::new(0.0, 1.6, -1.2).normalize(),
        up: DVec3::Z,
        near: 0.025,
        far: 512.0,
        fov_y: 60.0_f64.to_radians(),
        width: 320,
        height: 192,
    };
    let edges = [&e[0], &e[1]];
    let expansion = if r3 { Expansion::B } else { Expansion::A };
    let f = r.prepare(c, [&a, &b], pose, edges, expansion, true)?;
    render(g, &f)?;
    let m = f.draw_list(&g.queue)?;
    let image = f.read(&g.queue)?;
    let p = voxel_render::gpu::e2_resolve::decode_map(
        [StoreConfig::SHIP; 2],
        [&snap[0], &snap[1]],
        &m.header,
        &m.entries,
    )?;
    let s = audit::pixel_check(
        c,
        &pose,
        [aa.as_ref(), bb.as_ref()],
        &p,
        &image,
        Some((expansion, edges)),
    )?;
    println!(
        "smoke map={} draw={:?} pixels={s:?}",
        p.len(),
        &m.header[..10]
    );
    if !s.passes() || s.entities.contains(&0) || s.slopes == 0 {
        return Err(
            "smoke failed to cover both actual GPU entities and a slope or pixel tuple mismatch"
                .into(),
        );
    }
    if r3 {
        audit::r3_smoke(g, r, c, [&a, &b], pose, edges, &m)?;
    }
    Ok(())
}

fn boot(
    engine: &Engine,
    source: Arc<voxel::ModelVersion>,
    island: bool,
) -> Result<(Resident, Snapshot)> {
    let (r, stat) = Resident::load(
        engine,
        source,
        if island { PoolConfig::ISLAND } else { HULL },
        if island {
            StoreConfig::ISLAND
        } else {
            StoreConfig::SHIP
        },
        OPAQUE,
    )?;
    let snap = r.snapshot(engine)?;
    println!(
        "boot island={island} revision={} nodes={} slots={} blocks={} boot={stat:?}",
        r.revision(),
        r.logical_keys().len(),
        snap.usage.active_slots,
        snap.usage.live_blocks
    );
    Ok((r, snap))
}

fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let a = args.iter().map(String::as_str).collect::<Vec<_>>();
    if a == ["fixture"] {
        let f = fixture::load()?;
        describe(&f);
        return Ok(());
    }
    if let ["r2-census", baseline, output] = a.as_slice() {
        return r2::run(Path::new(baseline), Path::new(output));
    }
    let r4 = r4::Command::parse(&a)?;
    let r5 = r5::Command::parse(&a)?;
    let r6 = r6::Command::parse(&a)?;
    if r4.is_none()
        && r5.is_none()
        && r6.is_none()
        && !matches!(
            a.as_slice(),
            ["smoke" | "r3-smoke"]
                | [
                    "audit"
                        | "slow"
                        | "slow-off"
                        | "r1-audit"
                        | "r1-slow"
                        | "r2-audit"
                        | "r2-slow"
                        | "r2-witness"
                        | "r3-audit"
                        | "r3-slow"
                        | "r3-witness",
                    _
                ]
                | [
                    "audit"
                        | "slow"
                        | "slow-off"
                        | "r1-audit"
                        | "r1-slow"
                        | "r2-audit"
                        | "r2-slow"
                        | "r2-witness"
                        | "r3-audit"
                        | "r3-slow"
                        | "r3-witness",
                    _,
                    _
                ]
                | [
                    "r1-timed"
                        | "r1-throughput"
                        | "r3-timed"
                        | "r3-throughput"
                        | "r3-calibrate"
                        | "r3-calibrate-queryless",
                    "asc" | "desc",
                    _
                ]
                | [
                    "timed" | "throughput" | "raster" | "calibrate" | "calibrate-queryless",
                    "asc" | "desc",
                    _,
                    "a" | "b"
                ]
        )
    {
        return Err(USAGE.into());
    }
    if std::env::var("BOOTSTARP_GPU_BACKEND").as_deref() != Ok("vulkan") {
        return Err("launch with scripts/run-with-vulkan.sh".into());
    }
    let timed = r4.is_some_and(r4::Command::timed)
        || r5.as_ref().is_some_and(r5::Command::timed)
        || r6.is_some_and(r6::Command::timed)
        || matches!(
            a[0],
            "timed" | "raster" | "calibrate" | "r1-timed" | "r3-timed" | "r3-calibrate"
        );
    let g = OffscreenDevice::new_blocking(
        GraphicsOptions::strict_vulkan().with_timestamp_queries(timed),
    )?;
    g.device
        .set_device_lost_callback(|why, text| eprintln!("E2 §③ device lost {why:?}: {text}"));
    println!(
        "e2_resolve device={:?} build={} timestamp={timed} period_ns={} limits_storage_count={} limit_storage_each={} max_texture={} mode={}",
        g.adapter_info,
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        },
        g.queue.get_timestamp_period(),
        g.device.limits().max_storage_buffers_per_shader_stage,
        g.device.limits().max_storage_buffer_binding_size,
        g.device.limits().max_texture_dimension_2d,
        a[0]
    );
    let engine = Engine::new(&g.device, &g.queue)?;
    let r = Renderer::new(&g.device)?;
    if let Some(command) = r4 {
        return r4::run(&g, &engine, &r, command);
    }
    if let Some(command) = r5 {
        return r5::run(&g, &engine, &r, command);
    }
    if let Some(command) = r6 {
        return r6::run(&g, &engine, &r, command);
    }
    if matches!(a[0], "smoke" | "r3-smoke") {
        return smoke(&g, &engine, &r, a[0] == "r3-smoke");
    }
    let r2_probe = matches!(a[0], "r2-audit" | "r2-slow" | "r2-witness")
        .then(|| r2_probe::Probe::new(&r))
        .transpose()?;
    let f = fixture::load()?;
    describe(&f);
    let (island, island_snapshot) = boot(&engine, f.initial[0].clone(), true)?;
    let island_edges = r.edges(&island, &island_snapshot)?;
    println!("edge table island={:?}", island_edges.stats);
    let audit_mode = matches!(
        a[0],
        "audit"
            | "slow"
            | "slow-off"
            | "r1-audit"
            | "r1-slow"
            | "r2-audit"
            | "r2-slow"
            | "r2-witness"
            | "r3-audit"
            | "r3-slow"
            | "r3-witness"
    );
    let edit_audit = matches!(
        a[0],
        "audit" | "r1-audit" | "r1-slow" | "r2-audit" | "r2-slow" | "r3-audit" | "r3-slow"
    );
    let out = if audit_mode {
        let p = PathBuf::from(a[1]);
        std::fs::create_dir_all(&p)?;
        Some(p)
    } else {
        None
    };
    let mut log = if audit_mode {
        None
    } else {
        let mut w = BufWriter::new(std::fs::File::create(a[2])?);
        writeln!(w, "{}", bench::HEADER)?;
        Some(w)
    };
    let mut order = f.cases.iter().collect::<Vec<_>>();
    if !audit_mode && a[1] == "desc" {
        order.reverse();
    }
    if matches!(
        a[0],
        "calibrate" | "calibrate-queryless" | "r3-calibrate" | "r3-calibrate-queryless"
    ) {
        order.retain(|c| c.id == "cabin");
    }
    if a[0] == "r3-witness" {
        order.retain(|c| matches!(c.id, "far" | "graze"));
    }
    if a[0] == "r2-witness" {
        order.retain(|c| matches!(c.id, "graze" | "hull-panel-old" | "turn"));
    }
    if audit_mode && a.len() == 3 {
        order.retain(|c| c.id == a[2]);
    }
    if order.is_empty() {
        return Err("no fixture matches the fixed run".into());
    }
    let mut ship: Option<(Resident, Snapshot)> = None;
    let mut bad = [0; 2];
    for case in order {
        if edit_audit
            && case.edit.as_ref().is_some_and(|e| !e.before)
            && ship.as_ref().is_none_or(|(ship, _)| ship.revision() != 126)
        {
            let old = f
                .cases
                .iter()
                .find(|x| x.id == "hull-panel-old")
                .ok_or("missing paired edit source")?;
            ship = Some(boot(&engine, old.snapshots[1].clone(), false)?);
        }
        let revision = case.snapshots[1].version();
        if edit_audit
            && let Some(edit) = &case.edit
            && !edit.before
        {
            let (active, snap) = ship.as_mut().ok_or("missing pre-edit Resident")?;
            if active.revision() != edit.old_version {
                return Err("unpaired incremental fixture".into());
            }
            let rec = active
                .edit(
                    &engine,
                    case.snapshots[1].clone(),
                    EditOptions {
                        ready: Instant::now(),
                        stamps: None,
                        audit: true,
                    },
                )?
                .ok_or("missing edit transaction")?;
            if rec.faults != 0 || rec.revision != edit.new_version {
                return Err(format!("edit failed: {:?}", rec).into());
            }
            *snap = active.snapshot(&engine)?;
            let (_, full) = boot(&engine, case.snapshots[1].clone(), false)?;
            snap.same_semantics(&full)?;
            println!(
                "edit after old={} new={} writes={} affected_chunks={} old_observe={} new_observe={} same_full_slots={} faults=0",
                edit.old_version,
                edit.new_version,
                edit.writes.len(),
                rec.dirty.dispatched_chunks(),
                rec.old.len(),
                rec.after.len(),
                snap.slots.len()
            );
        } else if !audit_mode
            || ship
                .as_ref()
                .is_none_or(|(ship, _)| ship.revision() != revision)
        {
            // The formal asc/desc processes build every scene the same way.
            ship = Some(boot(&engine, case.snapshots[1].clone(), false)?);
        }
        let (ship_res, ship_snapshot) = ship.as_ref().unwrap();
        let ship_edges = r.edges(ship_res, ship_snapshot)?;
        println!("edge table case={} hull={:?}", case.id, ship_edges.stats);
        let scene = audit::Scene {
            g: &g,
            r: &r,
            res: [&island, ship_res],
            snap: [&island_snapshot, ship_snapshot],
            edges: [&island_edges, &ship_edges],
            case,
        };
        if let Some(out) = &out {
            let failures = match a[0] {
                "r1-audit" | "r1-slow" => {
                    r1::audit_case(&scene, out, a[0] == "r1-slow")?;
                    continue;
                }
                "r2-audit" | "r2-slow" | "r2-witness" => {
                    let candidate =
                        r2::GpuCase::new(&scene, r2_probe.as_ref().ok_or("missing R2 probe")?)?;
                    if a[0] == "r2-witness" {
                        audit::r2_witness(&scene, out, &candidate)?;
                        continue;
                    }
                    audit::r2_case(&scene, out, &candidate, a[0] == "r2-slow")?
                }
                "r3-audit" | "r3-slow" => audit::r3_case(&scene, out, a[0] == "r3-slow")?,
                "r3-witness" => {
                    audit::r3_witness(&scene, out)?;
                    continue;
                }
                "audit" => audit::static_case(&scene, out)?,
                _ => audit::slow_case(&scene, out, a[0] == "slow-off")?,
            };
            for i in 0..2 {
                bad[i] += failures[i];
            }
        } else if matches!(a[0], "r1-timed" | "r1-throughput") {
            r1::bench_case(&scene, timed, a[1] == "desc", log.as_mut().unwrap())?;
        } else if a[0].starts_with("r3-") {
            r3_bench_case(&scene, a[0], timed, a[1] == "desc", log.as_mut().unwrap())?;
        } else {
            let variant = if a[3] == "a" {
                Expansion::A
            } else {
                Expansion::B
            };
            let frame = r.prepare(
                camera(case.camera),
                scene.res,
                case.poses,
                scene.edges,
                variant,
                false,
            )?;
            bench::run(a[0], case.id, &frame, &g, log.as_mut().unwrap())?;
        }
    }
    if let Some(mut log) = log {
        log.flush()?;
    }
    match a[0] {
        "r1-audit" | "r1-slow" => {
            println!("run end r1_equivalence=passed frozen_truth_gate=not_run");
            return Ok(());
        }
        "r1-timed" | "r1-throughput" => {
            println!("run end r1_sampling=complete frozen_truth_gate=not_run");
            return Ok(());
        }
        "r2-audit" | "r2-slow" => {
            println!(
                "run end r2_hard_faults_B_R2={bad:?} same_directory=passed gpu_pull=passed non_timed=true"
            );
            return if bad[1] == 0 {
                Ok(())
            } else {
                Err(format!(
                    "R2 hard pixel/temporal failures: {} (B observation: {})",
                    bad[1], bad[0]
                )
                .into())
            };
        }
        "r2-witness" => {
            println!("run end r2_original_a_witness=complete formal_gate=unchanged non_timed=true");
            return Ok(());
        }
        "r3-audit" | "r3-slow" => {
            println!("run end r3_hard_faults_B_R3={bad:?}");
            return if bad[1] == 0 {
                Ok(())
            } else {
                Err(format!("hard pixel/temporal failures B/R3: {bad:?}").into())
            };
        }
        "r3-witness" => {
            println!("run end r3_material_witness=complete formal_gate=unchanged");
            return Ok(());
        }
        "r3-timed" | "r3-throughput" | "r3-calibrate" | "r3-calibrate-queryless" => {
            println!("run end r3_sampling=complete frozen_truth_gate=not_run");
            return Ok(());
        }
        _ => {}
    }
    println!("run end audit_hard_faults_A_B={bad:?}");
    if bad.iter().all(|&n| n != 0) {
        return Err(format!("hard pixel/temporal failures A/B: {bad:?}").into());
    }
    Ok(())
}

fn r3_bench_case(
    s: &audit::Scene<'_>,
    command: &str,
    timed: bool,
    reverse: bool,
    writer: &mut dyn Write,
) -> Result<()> {
    use bench::{Phase, ReworkMode};
    let mode = if timed {
        ReworkMode::Timed
    } else {
        ReworkMode::Queryless
    };
    let c = camera(s.case.camera);
    for r3 in [reverse, !reverse] {
        let (tag, frame) = if r3 {
            (
                "r3",
                s.r.prepare_r3(c, s.res, s.case.poses, s.edges, false)?,
            )
        } else {
            (
                "b-fixed",
                s.r.prepare(c, s.res, s.case.poses, s.edges, Expansion::B, false)?,
            )
        };
        if command.starts_with("r3-calibrate") {
            bench::calibrate_rework(
                mode,
                &format!("{tag}/calibrate"),
                s.case.id,
                &frame,
                s.g,
                writer,
            )?;
        } else {
            let phases: &[Phase] = if timed {
                &[Phase::Compact, Phase::Raster, Phase::Resolve, Phase::Joint]
            } else {
                &[Phase::Resolve, Phase::Joint]
            };
            bench::run_rework(mode, tag, phases, s.case.id, &frame, s.g, writer)?;
        }
    }
    Ok(())
}

fn describe(f: &fixture::Fixture) {
    println!(
        "fixture seed={} tape={} sha256={} period={} cases={}",
        fixture::SEED,
        fixture::TAPE_PATH,
        fixture::TAPE_SHA256,
        fixture::PERIOD,
        f.cases.len()
    );
    for c in &f.cases {
        println!(
            "fixture id={} phase={} tick={:?} case_hash={:016x} tape_frame_hash={:?} revisions={}/{} eye={:?} edit={:?}",
            c.id,
            c.phase,
            c.tick,
            c.hash,
            c.tape_frame_hash,
            c.snapshots[0].version(),
            c.snapshots[1].version(),
            c.camera.eye,
            c.edit
                .as_ref()
                .map(|e| (e.before, e.old_version, e.new_version, e.writes.len()))
        );
    }
}

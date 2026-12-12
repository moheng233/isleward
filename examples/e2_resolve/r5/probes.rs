//! Real-Vulkan R5 gates. Synthetic V is only used after real B drawing and
//! may never substitute for the 100-instance/100-model audit.

use super::{EDIT_CELL, Fixture, Installed, Result, SMALL_POOL, SMALL_STORE, audit, plan};
use bootstarp_render::{OffscreenDevice, scene::RigidPose};
use glam::{DQuat, DVec3};
use std::io::Write;
use voxel::VoxelModel;
use voxel_render::gpu::{
    e2_m1::Engine,
    e2_resolve::{
        Camera, Renderer,
        r5::{
            protocol as abi,
            runner::{self, Frame, Instance, Mode, Options, Probe, Program, Stage},
        },
    },
};

fn pose(x: f64, z: f64) -> Result<RigidPose> {
    RigidPose::new(DVec3::new(x, 0.0, z), DQuat::IDENTITY)
        .map_err(|err| format!("R5 invalid probe pose: {err:?}").into())
}

fn camera() -> Camera {
    Camera {
        eye: DVec3::ZERO,
        forward: DVec3::Z,
        up: DVec3::Y,
        near: 0.025,
        far: 16.0,
        fov_y: 60.0_f64.to_radians(),
        width: 17,
        height: 19,
    }
}

fn options(p: Probe) -> Options {
    Options {
        probe: Some(p),
        ..audit::options(1, Mode::PixelCompact, true)
    }
}

pub fn run(
    g: &OffscreenDevice,
    engine: &Engine,
    r: &Renderer,
    p: &Program<'_>,
    report: &mut dyn Write,
) -> Result<()> {
    let f = Fixture::independent(plan::Plan::new(
        2,
        plan::AssetMode::IndependentSmall,
        plan::Arrangement::Grid,
    )?)?;
    let a = f.assets[0].install(engine, r, 1)?;
    let b = f.assets[1].install(engine, r, 2)?;
    let empty = Installed::load(
        engine,
        r,
        VoxelModel::empty().snapshot(),
        SMALL_POOL,
        SMALL_STORE,
        10,
        10,
    )?;
    let c = camera();
    let e = pose(0.0, 5.0)?;
    let solo = audit::paired(
        g,
        p,
        None,
        c,
        &[a.instance(1, e, 1)],
        "one-real-owner",
        true,
        report,
    )?;
    if solo.jobs == 0 || solo.nonempty_commands != 1 {
        return Err("R5 E=1 did not exercise classification".into());
    }
    let owners = [
        empty.instance(1, e, 1),
        a.instance(2, pose(-1.1, 5.0)?, 1),
        empty.instance(3, e, 1),
        b.instance(4, pose(1.1, 5.0)?, 1),
        empty.instance(5, e, 1),
    ];
    let positive = audit::paired(
        g,
        p,
        None,
        c,
        &owners,
        "odd-extent-repeated-ends",
        true,
        report,
    )?;
    if !matches!(positive.winners.as_slice(), [0, a, 0, b, 0] if *a > 0 && *b > 0) {
        return Err(format!("R5 small real two owners absent: {:?}", positive.winners).into());
    }
    terminal_probe(g, p, c, &owners, report)?;
    let occluded = [
        a.instance(1, pose(0.0, 8.0)?, 1),
        a.instance(2, pose(0.0, 3.5)?, 1),
    ];
    let covered = audit::paired(
        g,
        p,
        None,
        c,
        &occluded,
        "real-far-first-near-wins",
        false,
        report,
    )?;
    if covered.directory.draws[0][1] == 0 || covered.winners[0] != 0 || covered.winners[1] == 0 {
        return Err("R5 hidden but admitted far object unexpectedly won".into());
    }
    let mut hits = positive
        .image
        .vis
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, id)| *id != abi::SKY);
    let first = hits.next().ok_or("R5 first probe pixel absent")?;
    let second = hits.next().ok_or("R5 second probe pixel absent")?;
    let mut vis = vec![abi::SKY; (c.width * c.height) as usize];
    vis[first.0] = first.1;
    vis[second.0] = second.1;

    let slot = p.prepare(
        c,
        &owners,
        options(Probe {
            job_capacity: Some(1),
            ..Probe::default()
        }),
    )?;
    let stride = 4 + 32 * u64::from(slot.plan().entities());
    let stage = g.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("R5 two exact probe packets"),
        size: 2 * stride,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    slot.record(
        &g.queue,
        "R5 overflow then success on same slot without readback",
        |e| {
            e.reset_batch()?;
            e.work(Stage::Compact)?;
            e.work(Stage::Raster)?;
            e.probe_visibility(&vis)?;
            e.work(Stage::PostRaster)?;
            e.probe_status(&stage, 0)?;
            vis[second.0] = abi::SKY;
            e.probe_visibility(&vis)?;
            e.work(Stage::PostRaster)?;
            e.probe_status(&stage, stride)
        },
    )?
    .wait(&g.device)?;
    let words = runner::read_audit_words(&g.device, &g.queue, &stage)?;
    let (failed, final_packet) = words.split_at((stride / 4) as usize);
    let after_draw = 1 + 4 * owners.len();
    if failed[0] != abi::FAULT_CAPACITY
        || failed[after_draw..]
            .chunks_exact(4)
            .any(|x| x != [0, 1, 1, 0])
        || final_packet[0] != 0
        || final_packet[after_draw..]
            .chunks_exact(4)
            .filter(|x| x[0] != 0)
            .count()
            != 1
    {
        return Err(format!("R5 failed/last packets invalid {failed:?} / {final_packet:?}").into());
    }
    let class = slot.read_class(&g.queue)?;
    let got = class.decode(slot.plan())?;
    abi::verify_device(slot.plan(), &got.ranges, &vis, 0, &got.segments, got.jobs)?;
    let batch = runner::batch_words(&g.queue, &[&slot])?;
    if abi::check_batch_status(1, &batch) != Err(abi::Error::DeviceFault(abi::FAULT_CAPACITY)) {
        return Err(format!("R5 batch accepted poisoned first repeat: {batch:?}").into());
    }
    slot.record(&g.queue, "R5 next batch reset recovers", |e| {
        e.reset_batch()?;
        e.work(Stage::PostRaster)
    })?
    .wait(&g.device)?;
    abi::check_batch_status(1, &runner::batch_words(&g.queue, &[&slot])?)?;
    writeln!(
        report,
        "sticky overflow first={:08x},last={:08x},batch={batch:?}; fresh batch accepted",
        failed[0], final_packet[0]
    )?;

    let stress = p.prepare(
        c,
        &owners,
        options(Probe {
            dispatch_limit: Some(3),
            ..Probe::default()
        }),
    )?;
    stress
        .record(
            &g.queue,
            "R5 classify without initialized geometry directory",
            |e| {
                e.reset_batch()?;
                e.work(Stage::PostRaster)
            },
        )?
        .wait(&g.device)?;
    reject(&stress, g, abi::FAULT_RANGE)?;
    vis.fill(first.1);
    injected(g, &stress, &vis, true)?;
    let packet = stress.read_class(&g.queue)?;
    let decoded = packet.decode(stress.plan())?;
    if !decoded
        .segments
        .iter()
        .any(|s| s.count == 323 && s.dispatch.0 == [3, 2, 1])
    {
        return Err("R5 2-D indirect did not arm [3,2,1]".into());
    }
    abi::verify_device(
        stress.plan(),
        &decoded.ranges,
        &vis,
        0,
        &decoded.segments,
        decoded.jobs,
    )?;
    vis.fill(abi::SKY);
    injected(g, &stress, &vis, false)?;
    let packet = stress.read_class(&g.queue)?;
    let decoded = packet.decode(stress.plan())?;
    if !decoded.jobs.is_empty()
        || decoded
            .segments
            .iter()
            .any(|s| s.dispatch != abi::Dispatch::ZERO)
    {
        return Err("R5 all-sky inherited previous jobs".into());
    }
    let sky_image = stress.read_image(&g.queue)?;
    if sky_image.resolved.iter().any(|&m| m != abi::SKY)
        || sky_image
            .source
            .as_ref()
            .is_none_or(|s| s.iter().any(|&p| p != [0; 4]))
    {
        return Err("R5 empty indirect left stale M/source over sky".into());
    }
    vis[first.0] = first.1 | abi::FRONTEND_BIT;
    injected(g, &stress, &vis, false)?;
    reject(&stress, g, abi::FAULT_VIS)?;
    vis[first.0] = abi::ORDINAL_MASK;
    injected(g, &stress, &vis, false)?;
    reject(&stress, g, abi::FAULT_VIS)?;
    let short = p.prepare(
        c,
        &owners,
        options(Probe {
            ordinal_capacity: Some(1),
            ..Probe::default()
        }),
    )?;
    short
        .record(&g.queue, "R5 N cull capacity fail-closed", |e| {
            e.reset_batch()?;
            e.work(Stage::Joint)?;
            e.probe_status(&stage, 0)
        })?
        .wait(&g.device)?;
    reject(&short, g, abi::FAULT_RANGE)?;
    let short_words = runner::read_audit_words(&g.device, &g.queue, &stage)?;
    if short_words[1..after_draw].iter().any(|&x| x != 0)
        || runner::batch_words(&g.queue, &[&short])?[0] & abi::FAULT_CULL == 0
    {
        return Err("R5 cull overflow left partial draws or hid prep fault".into());
    }

    let highest = (0..128)
        .map(|i| {
            if i == 127 {
                a.instance(i, e_pose(), 1)
            } else {
                empty.instance(i, e_pose(), 1)
            }
        })
        .collect::<Vec<_>>();
    let top = audit::paired(
        g,
        p,
        None,
        c,
        &highest,
        "129th-owner-rejected/owner-127-valid",
        false,
        report,
    )?;
    if top.winners[..127].iter().any(|&x| x != 0) || top.winners[127] == 0 {
        return Err("R5 7-bit owner boundary not exercised".into());
    }
    let mut overflow = highest;
    overflow.push(empty.instance(128, e_pose(), 1));
    if p.prepare(c, &overflow, audit::options(3, Mode::PixelCompact, true))
        .is_ok()
    {
        return Err("R5 admitted 129 entities".into());
    }
    let receipt = p.prepare(c, &owners, options(Probe::default()))?;
    receipt.probe_publication(&g.queue)?;
    if receipt.submit_for_publication(&g.queue).is_ok() {
        return Err("R5 published probe frame".into());
    }
    writeln!(
        report,
        "probes coverage=real odd=17x19 repeated_ends=true indirect_zero=true indirect_2d=true owner127=true overflow=true reserved=true packet_empty_partial_stale=rejected"
    )?;
    publication(g, engine, r, p, report)?;
    Ok(())
}

fn terminal_probe(
    g: &OffscreenDevice,
    p: &Program<'_>,
    c: Camera,
    owners: &[Instance<'_>],
    report: &mut dyn Write,
) -> Result<()> {
    for mode in [Mode::FullScan, Mode::PixelCompact] {
        let slots = [
            p.prepare(c, owners, audit::options(1, mode, false))?,
            p.prepare(c, owners, audit::options(2, mode, false))?,
        ];
        let mut stages = vec![
            Stage::Joint,
            Stage::PostRaster,
            Stage::Compact,
            Stage::Raster,
        ];
        if mode == Mode::PixelCompact {
            stages.extend([Stage::Class, Stage::Material]);
        }
        for stage in stages {
            for (i, s) in slots.iter().enumerate() {
                s.record(&g.queue, "R5 two-slot terminal correctness only", |t| {
                    t.reset_batch()?;
                    t.work(stage)?;
                    t.marker(stage, None);
                    Ok(())
                })?
                .wait(&g.device)?;
                let raw = s.read_terminal_words(&g.queue, stage)?;
                let observed = s.read_marker(&g.queue)?;
                if raw.into_iter().fold(0, |a, b| a ^ b) != observed {
                    return Err(format!(
                        "R5 {mode}/{stage:?}/{i} terminal does not match raw witness"
                    )
                    .into());
                }
                writeln!(
                    report,
                    "terminal,{mode},{stage:?},slot={i},observed={observed:08x},raw={raw:08x?}"
                )?;
            }
            abi::check_batch_status(2, &runner::batch_words(&g.queue, &[&slots[0], &slots[1]])?)?;
        }
    }
    Ok(())
}

fn e_pose() -> RigidPose {
    RigidPose::new(DVec3::new(0.0, 0.0, 5.0), DQuat::IDENTITY).expect("finite R5 probe pose")
}

fn injected(
    g: &OffscreenDevice,
    slot: &Frame<'_, '_, '_>,
    words: &[u32],
    prepare: bool,
) -> Result<()> {
    slot.record(&g.queue, "R5 isolated synthetic V probe", |e| {
        e.reset_batch()?;
        if prepare {
            e.work(Stage::Compact)?;
            e.work(Stage::Raster)?;
        }
        e.probe_visibility(words)?;
        e.work(Stage::PostRaster)
    })?
    .wait(&g.device)?;
    Ok(())
}

fn reject(slot: &Frame<'_, '_, '_>, g: &OffscreenDevice, fault: u32) -> Result<()> {
    let p = slot.read_class(&g.queue)?;
    if p.tail[abi::CLASS_STATUS as usize] != fault
        || p.args.chunks_exact(4).any(|x| x != [0, 1, 1, 0])
        || p.decode(slot.plan()).is_ok()
    {
        return Err(format!("R5 wrong failed packet, expected fault={fault:08x}").into());
    }
    Ok(())
}

fn publication(
    g: &OffscreenDevice,
    engine: &Engine,
    r: &Renderer,
    p: &Program<'_>,
    report: &mut dyn Write,
) -> Result<()> {
    let mut f = Fixture::independent(plan::Plan::new(
        2,
        plan::AssetMode::IndependentSmall,
        plan::Arrangement::Grid,
    )?)?;
    let mut a = f.assets[0].install(engine, r, 41)?;
    let mut b = f.assets[1].install(engine, r, 42)?;
    let c = Camera {
        width: 129,
        height: 97,
        ..camera()
    };
    let poses = [pose(-1.15, 3.2)?, pose(1.15, 3.2)?];
    let a_pose = poses[0];
    let opts = |epoch| audit::options(epoch, Mode::PixelCompact, true);
    let mut current = p
        .prepare(c, &pair(&a, &b, poses, 10), opts(10))?
        .submit_for_publication(&g.queue)?
        .confirm()?;
    let before = audit::published(g, &current)?;
    let submitted_old = p
        .prepare(c, &pair(&a, &b, poses, 11), opts(11))?
        .submit_for_publication(&g.queue)?;
    let new_a = f.edit_independent(1, 250)?;
    let failure = a
        .probe_edit_without_edges(engine, new_a.clone())
        .err()
        .ok_or("R5 injected failure accepted")?;
    if failure.to_string() != "R5 injected post-confirm edge rebuild failure"
        || a.resident_revision() != new_a.version()
        || a.model().version() >= new_a.version()
        || a.instance(1, a_pose, 12).legacy_parts().is_ok()
        || p.prepare(c, &pair(&a, &b, poses, 12), opts(12)).is_ok()
    {
        return Err(format!(
            "R5 post-confirm rejection did not preserve drawable generation: {failure}"
        )
        .into());
    }
    audit::equal_images(
        "old archived output after failed edge rebuild",
        &before,
        &audit::published(g, &current)?,
        true,
        report,
    )?;
    audit::equal_images(
        "old draw queued before mutation",
        &before,
        &audit::published(g, &submitted_old.confirm()?)?,
        true,
        report,
    )?;
    a.rebuild_edges(engine, r)?;
    let recovered = p
        .prepare(c, &pair(&a, &b, poses, 12), opts(12))?
        .submit_for_publication(&g.queue)?
        .confirm()?;
    let after = audit::published(g, &recovered)?;
    let rebuilt_hits = audit::check_recolor(&before, &after, &[(0, EDIT_CELL, 1, 250)])?;
    let retired = current.replace(recovered)?;
    if retired.epoch() != 10 || current.epoch() != 12 {
        return Err("R5 wrong replaced publication epoch".into());
    }

    let shadow_a = Installed::load(
        engine,
        r,
        f.edit_independent(1, 251)?,
        SMALL_POOL,
        SMALL_STORE,
        a.identity().0,
        51,
    )?;
    let shadow_b = Installed::load(
        engine,
        r,
        f.edit_independent(2, 252)?,
        SMALL_POOL,
        SMALL_STORE,
        b.identity().0,
        52,
    )?;
    let tiny = Options {
        budget: 1,
        ..opts(14)
    };
    if p.prepare(c, &pair(&shadow_a, &shadow_b, poses, 14), tiny)
        .is_ok()
    {
        return Err("R5 invalid shadow backing admitted".into());
    }
    audit::equal_images(
        "allocation rejection retained complete old output",
        &after,
        &audit::published(g, &current)?,
        true,
        report,
    )?;
    let old_roster = p.prepare(c, &pair(&a, &b, poses, 13), opts(13))?;
    let new_roster = p.prepare(c, &pair(&shadow_a, &shadow_b, poses, 14), opts(14))?;
    let old_ticket = old_roster.submit_for_publication(&g.queue)?;
    let new_ticket = new_roster.submit_for_publication(&g.queue)?;
    let next = new_ticket.confirm()?;
    let old = old_ticket.confirm()?;
    audit::equal_images(
        "two enqueued immutable rosters: old image",
        &after,
        &audit::published(g, &old)?,
        true,
        report,
    )?;
    let shadow_hits = audit::check_recolor(
        &after,
        &audit::published(g, &next)?,
        &[(0, EDIT_CELL, 250, 251), (1, EDIT_CELL, 2, 252)],
    )?;
    let _replaced = current.replace(next)?;
    if current.epoch() != 14 || current.replace(old).is_ok() {
        return Err("R5 accepted stale output epoch".into());
    }
    let retire_before = a.retirement_count() + b.retirement_count();
    a.drain(engine)?;
    b.drain(engine)?;
    writeln!(
        report,
        "publication post_confirm_edges_blocked=true old_output_preserved=true recover_hits={rebuilt_hits:?} allocation_rejected=true shadow_hits={shadow_hits:?} queued_pair=true retire_before={retire_before} retire_after={}",
        a.retirement_count() + b.retirement_count()
    )?;
    Ok(())
}

fn pair<'a>(
    a: &'a Installed,
    b: &'a Installed,
    p: [RigidPose; 2],
    epoch: u64,
) -> [Instance<'a>; 2] {
    [a.instance(1, p[0], epoch), b.instance(2, p[1], epoch)]
}

/// Ordinary B geometry close to the camera, not a manufactured visibility
/// target. Retain an actual single-owner and two-owner full view at fixed E.
pub const HOT_CASES: [&str; 2] = ["hot-single-128", "hot-split-128"];

pub fn hotspots(
    engine: &Engine,
    r: &Renderer,
    selector: Option<&str>,
    reverse: bool,
    mut visit: impl for<'a> FnMut(&str, Camera, &[Instance<'a>], usize) -> Result<()>,
) -> Result<usize> {
    let chosen = HOT_CASES
        .into_iter()
        .enumerate()
        .filter(|&(_, key)| selector.is_none_or(|s| s == key))
        .collect::<Vec<_>>();
    if chosen.is_empty() {
        return Ok(0);
    }
    let f = Fixture::independent(plan::Plan::new(
        2,
        plan::AssetMode::IndependentSmall,
        plan::Arrangement::Grid,
    )?)?;
    let a = f.assets[0].install(engine, r, 1)?;
    let b = f.assets[1].install(engine, r, 2)?;
    let empty = Installed::load(
        engine,
        r,
        VoxelModel::empty().snapshot(),
        SMALL_POOL,
        SMALL_STORE,
        10,
        10,
    )?;
    let c = Camera {
        width: plan::WIDTH,
        height: plan::HEIGHT,
        ..camera()
    };
    let zero = pose(0.0, 0.828125)?;
    let mut chosen = chosen;
    if reverse {
        chosen.reverse();
    }
    let n = chosen.len();
    for (mode, key) in chosen {
        let mut roster = (0..128)
            .map(|i| empty.instance(i, zero, 1))
            .collect::<Vec<_>>();
        if mode == 0 {
            roster[0] = a.instance(0, zero, 1);
        } else {
            roster[0] = a.instance(0, pose(-0.55, 0.828125)?, 1);
            roster[127] = b.instance(127, pose(0.55, 0.828125)?, 1);
        }
        visit(key, c, &roster, mode + 1)?;
    }
    Ok(n)
}

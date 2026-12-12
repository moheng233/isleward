//! Real M1 admission, rejection, queue ordering, and retention witnesses.

use super::{
    Arm, EditWork, Gpu, Result, Scene, Stage,
    audit::{self, Capture, Pixels},
    capture, empty, load, publish, require,
    tape::{self, Phase, Revision, View},
};
use std::{
    sync::{Arc, Mutex},
    time::Instant,
};
use voxel::ModelVersion;
use voxel_render::gpu::{
    e2_m1::{CAPACITY_REJECT, EditOptions, EditRecord, Resident, Snapshot, StoreConfig},
    e2_resolve::{
        decode_map,
        r4::{self, capture::Staging, mode, shader::Route},
    },
    tree64_pool::RETIRE_FRAMES,
};

pub fn mode_rejections(gpu: &Gpu<'_>) -> Result<()> {
    let [initial, target, ..] = tape::revisions()?;
    let mut raw = load(gpu.raw, initial.source.clone(), tape::STORE)?;
    let mut packed = load(gpu.packed, initial.source.clone(), tape::STORE)?;
    for (resident, owner, mismatched) in [
        (&mut raw, gpu.raw, gpu.packed),
        (&mut packed, gpu.packed, gpu.raw),
    ] {
        let before = resident.snapshot(owner)?;
        let root = resident.tree().audit(&initial.source)?;
        let pool = resident.tree().usage();
        let keys = resident.logical_keys().to_vec();
        let frame = resident.frame();
        let retire = resident.pending_retirements();
        let bad = resident.edit(
            mismatched,
            target.source.clone(),
            EditOptions {
                ready: Instant::now(),
                stamps: None,
                audit: true,
            },
        );
        require(
            bad.err()
                .is_some_and(|e| e.to_string().contains(mode::EDIT_MISMATCH)),
            "mis-matched Engine did not explicitly refuse edit before transaction",
        )?;
        let after = resident.snapshot(owner)?;
        require(
            before.revision == after.revision
                && before.slots == after.slots
                && before.usage == after.usage
                && frame == resident.frame()
                && retire == resident.pending_retirements()
                && keys.as_slice() == resident.logical_keys()
                && pool == resident.tree().usage()
                && root == resident.tree().audit(&initial.source)?,
            "mismatched Engine caused a retirement, revision, frame, allocation, or root change",
        )?;
    }

    let (raw_empty, raw_empty_snap) = empty(gpu.raw)?;
    let (packed_empty, packed_empty_snap) = empty(gpu.packed)?;
    let raw_snap = raw.snapshot(gpu.raw)?;
    let packed_snap = packed.snapshot(gpu.packed)?;
    for scene in [
        Scene {
            entity: &raw,
            empty: &packed_empty,
            snapshot: &raw_snap,
            empty_snapshot: &packed_empty_snap,
        },
        Scene {
            entity: &packed,
            empty: &raw_empty,
            snapshot: &packed_snap,
            empty_snapshot: &raw_empty_snap,
        },
    ] {
        require(
            scene
                .frame(gpu.renderer, Arm::Fast, View::Bottom, true)
                .err()
                .is_some_and(|e| e.to_string().contains(mode::RESOLVE_MISMATCH)),
            "packed-fast accepted a Raw entity binding",
        )?;
    }
    Ok(())
}

struct FramePair {
    control: Capture,
    production: Capture,
}

fn verify_view(
    gpu: &Gpu<'_>,
    packed: &Scene<'_>,
    raw: &Scene<'_>,
    v: View,
    source: &ModelVersion,
) -> Result<(Pixels, FramePair)> {
    let raw_capture = capture(gpu, raw, Arm::B, v, true)?;
    let control = capture(gpu, packed, Arm::B, v, true)?;
    audit::same_pixels(&raw_capture, &control)?;
    require(
        raw_capture.image.source == control.image.source,
        "B/raw and packed-control source differs",
    )?;
    let diagnostic = capture(gpu, packed, Arm::Fast, v, true)?;
    let production = capture(gpu, packed, Arm::Fast, v, false)?;
    let stats = audit::verify_pixels(
        v,
        [tape::STORE, super::EMPTY_STORE],
        [packed.snapshot, packed.empty_snapshot],
        source,
        &control,
        &diagnostic,
        &production,
    )?;
    Ok((
        stats,
        FramePair {
            control,
            production,
        },
    ))
}

fn verify_stage(
    gpu: &Gpu<'_>,
    packed: &Scene<'_>,
    raw: &Scene<'_>,
    revision: &Revision,
    dirty: Option<EditWork>,
) -> Result<(Stage, FramePair)> {
    let source = &revision.source;
    let phase = revision.phase;
    audit::same_geometry(raw.snapshot, packed.snapshot)?;
    require(
        raw.snapshot
            .slots
            .values()
            .flat_map(|s| &s.words)
            .all(|&w| w == r4::geometry(w)),
        "raw B Mesh contains R4 bits",
    )?;
    audit::fixture_witness(packed.snapshot, phase)?;
    let published = audit::verify_published(packed.entity, packed.snapshot, source)?;
    let fresh = load(gpu.packed, source.clone(), tape::STORE)?;
    let fresh_snap = fresh.snapshot(gpu.packed)?;
    packed.snapshot.same_semantics(&fresh_snap)?;
    let (bottom, saved) = verify_view(gpu, packed, raw, View::Bottom, source)?;
    let (ramp, _) = verify_view(gpu, packed, raw, View::Ramp, source)?;
    Ok((
        Stage {
            phase,
            revision: source.version(),
            color_only_cells: revision.color_only_cells,
            published,
            bottom,
            ramp,
            dirty,
        },
        saved,
    ))
}

fn successful(
    rec: &EditRecord,
    resident: &Resident,
    old: &Snapshot,
    new: &Snapshot,
    target: &Revision,
) -> Result<()> {
    require(
        rec.faults == 0
            && rec.revision == target.source.version()
            && rec.dirty_bricks > 0
            && rec.mesh_scratch_bytes > 0
            && rec.scatter_dispatches > 0,
        format_args!("pure material edit did not prepare and publish: {rec:?}"),
    )?;
    audit::verify_receipt(rec, resident.logical_keys(), old, new)?;
    audit::same_geometry(old, new)?;
    for (key, a) in &old.slots {
        let b = &new.slots[key];
        require(
            if rec.dirty.node16.contains(key) {
                a.physical_id != b.physical_id
            } else {
                a == b
            },
            format_args!(
                "wrong CoW lifetime for {key:?}: {} -> {}",
                a.physical_id, b.physical_id
            ),
        )?;
    }
    Ok(())
}

#[derive(Debug)]
pub struct OldFrameEvidence {
    pub from: Phase,
    pub to: Phase,
    pub old_revision: u64,
    pub new_revision: u64,
    pub old_completed_observed_after_edit_submit: bool,
    pub delayed_submit_at_frame: u64,
    pub old_panel_routes: [[u64; 3]; 4],
    pub new_panel_routes: [[u64; 3]; 4],
}

struct OldBuffers {
    submitted: Staging,
    observed: Arc<Mutex<Option<Instant>>>,
    delayed: Staging,
    delayed_commands: wgpu::CommandBuffer,
}

fn stage_old(gpu: &Gpu<'_>, scene: &Scene<'_>) -> Result<OldBuffers> {
    // Both frames are created and encoded while `scene` references the old
    // publication. The delayed frame submits only compact/raster before edit.
    let held = scene.frame(gpu.renderer, Arm::Fast, View::Bottom, true)?;
    let mut prefix = gpu.packed.encoder("R4 delayed old compact/raster");
    held.encode_compact(&mut prefix);
    held.encode_raster(&mut prefix);
    let mut eventual = gpu.packed.encoder("R4 delayed old Resolve and copy");
    held.encode_resolve(&mut eventual);
    let delayed = held.encode_r4_capture(&mut eventual)?;
    gpu.queue
        .submit([prefix.finish()])
        .ok_or("R4 delayed old frame prefix submission failed")?;

    let frame = scene.frame(gpu.renderer, Arm::Fast, View::Bottom, true)?;
    let mut first = gpu.packed.encoder("R4 immediately submitted old frame");
    frame.encode_joint(&mut first);
    let submitted = frame.encode_r4_capture(&mut first)?;
    let observed = Arc::new(Mutex::new(None));
    let stamp = observed.clone();
    gpu.queue
        .submit([first.finish()])
        .ok_or("R4 immediate old frame submission failed")?;
    gpu.queue.on_submitted_work_done(move || {
        *stamp.lock().unwrap() = Some(Instant::now());
    });
    Ok(OldBuffers {
        submitted,
        observed,
        delayed,
        delayed_commands: eventual.finish(),
    })
}

fn panel_only(stats: &Pixels, route: Route) -> bool {
    stats.panel > 0
        && stats.panel_route_and_path[route as usize - 1]
            .iter()
            .sum::<u64>()
            == stats.panel
}

pub fn recolors(gpu: &Gpu<'_>) -> Result<(Vec<Stage>, Vec<OldFrameEvidence>)> {
    require(
        RETIRE_FRAMES == 2,
        "update the R4 explicit H−1/H test for a changed retirement horizon",
    )?;
    let tape = tape::revisions()?;
    let (raw_empty, raw_empty_snapshot) = empty(gpu.raw)?;
    let (packed_empty, packed_empty_snapshot) = empty(gpu.packed)?;
    let mut raw = load(gpu.raw, tape[0].source.clone(), tape::STORE)?;
    let mut packed = load(gpu.packed, tape[0].source.clone(), tape::STORE)?;
    let mut raw_snap = raw.snapshot(gpu.raw)?;
    let mut packed_snap = packed.snapshot(gpu.packed)?;
    let (initial, mut old_reference) = verify_stage(
        gpu,
        &Scene::new(&packed, &packed_snap, &packed_empty, &packed_empty_snapshot),
        &Scene::new(&raw, &raw_snap, &raw_empty, &raw_empty_snapshot),
        &tape[0],
        None,
    )?;
    let mut stages = vec![initial];
    let mut lifetime = Vec::new();
    for pair in tape.windows(2) {
        let [previous, target] = pair else {
            unreachable!()
        };
        let raw_edit = publish(gpu.raw, &mut raw, target.source.clone())?;
        let next_raw = raw.snapshot(gpu.raw)?;
        successful(&raw_edit, &raw, &raw_snap, &next_raw, target)?;
        let lifetime_case = matches!(
            (previous.phase, target.phase),
            (Phase::MixedSpot, Phase::Restored) | (Phase::Restored, Phase::MixedRamp)
        );
        let old = lifetime_case
            .then(|| {
                stage_old(
                    gpu,
                    &Scene::new(&packed, &packed_snap, &packed_empty, &packed_empty_snapshot),
                )
            })
            .transpose()?;
        let rec = publish(gpu.packed, &mut packed, target.source.clone())?;
        let next_packed = packed.snapshot(gpu.packed)?;
        successful(&rec, &packed, &packed_snap, &next_packed, target)?;
        require(
            packed.pending_retirements() == 1
                && packed.idle(gpu.packed)? == 0
                && packed.frame() == rec.frame + 1
                && packed.pending_retirements() == 1,
            "old allocation did not survive through H−1",
        )?;
        let delayed_at = packed.frame();
        let old_stats = if let Some(hold) = old {
            // A white-box finite H−1 submission, not a general promise for
            // arbitrary command buffers kept beyond the Frame's borrow.
            gpu.queue
                .submit([hold.delayed_commands])
                .ok_or("R4 delayed old frame completion submission failed")?;
            let submitted = Capture::from(hold.submitted.collect()?);
            let delayed = Capture::from(hold.delayed.collect()?);
            let snapshots = [&packed_snap, &packed_empty_snapshot];
            let verify = |cap| {
                audit::verify_pixels(
                    View::Bottom,
                    [tape::STORE, super::EMPTY_STORE],
                    snapshots,
                    &previous.source,
                    &old_reference.control,
                    cap,
                    &old_reference.production,
                )
            };
            let a = verify(&submitted)?;
            let b = verify(&delayed)?;
            require(
                a == b && submitted.image == delayed.image,
                "old submitted and H−1 delayed frames differ",
            )?;
            let stamp = hold
                .observed
                .lock()
                .unwrap()
                .ok_or("old queue callback missing")?;
            Some((a, stamp > rec.ticket.submitted_at))
        } else {
            None
        };
        require(
            packed.idle(gpu.packed)? == 1
                && packed.pending_retirements() == 0
                && packed.frame() == rec.frame + RETIRE_FRAMES
                && raw.idle(gpu.raw)? == 0
                && raw.idle(gpu.raw)? == 1,
            "expected M1/CoW horizon did not release the old publication",
        )?;
        let edit = EditWork {
            dirty_bricks: rec.dirty_bricks,
            dispatched_chunks: rec.dirty.dispatched_chunks(),
            rebuilt_node16: rec.dirty.node16.len(),
            scatter_dispatches: rec.scatter_dispatches,
            mesh_scratch_bytes: rec.mesh_scratch_bytes,
        };
        let (stage, latest) = verify_stage(
            gpu,
            &Scene::new(&packed, &next_packed, &packed_empty, &packed_empty_snapshot),
            &Scene::new(&raw, &next_raw, &raw_empty, &raw_empty_snapshot),
            target,
            Some(edit),
        )?;
        if let Some((before, observed_overlap)) = old_stats {
            let new = &stage.bottom;
            let (a, b) = if previous.phase == Phase::MixedSpot {
                (Route::NoSummary, Route::QuadFast)
            } else {
                (Route::QuadFast, Route::NoSummary)
            };
            require(
                panel_only(&before, a) && panel_only(new, b),
                format_args!("same panel failed its route transition: {a:?} -> {b:?}"),
            )?;
            lifetime.push(OldFrameEvidence {
                from: previous.phase,
                to: target.phase,
                old_revision: packed_snap.revision,
                new_revision: next_packed.revision,
                old_completed_observed_after_edit_submit: observed_overlap,
                delayed_submit_at_frame: delayed_at,
                old_panel_routes: before.panel_route_and_path,
                new_panel_routes: new.panel_route_and_path,
            });
        }
        stages.push(stage);
        old_reference = latest;
        packed_snap = next_packed;
        raw_snap = next_raw;
    }
    require(
        lifetime.len() == 2,
        "both old cache/mixed directions are required",
    )?;
    Ok((stages, lifetime))
}

#[derive(Debug)]
pub struct RollbackEvidence {
    pub case: &'static str,
    pub live_revision: u64,
    pub rejected_target: u64,
    pub scatter_dispatches: usize,
    pub mesh_scratch_bytes: u64,
    pub reused_panel_word: Option<u32>,
}

fn rejected(
    gpu: &Gpu<'_>,
    resident: &mut Resident,
    config: StoreConfig,
    source: &Revision,
    target: &Revision,
    case: &'static str,
    needed: (bool, bool),
) -> Result<RollbackEvidence> {
    let before = resident.snapshot(gpu.packed)?;
    let root = resident.tree().audit(&source.source)?;
    let mut pool = resident.tree().usage();
    let keys = resident.logical_keys().to_vec();
    let retired = resident.pending_retirements();
    let frame = resident.frame();
    let fresh = load(gpu.packed, target.source.clone(), tape::STORE)?;
    let built = fresh.snapshot(gpu.packed)?;
    audit::verify_published(&fresh, &built, &target.source)?;
    let demand = (
        built
            .slots
            .keys()
            .filter(|k| before.slots.contains_key(*k))
            .count()
            > before.usage.free_slots as usize,
        built.usage.live_blocks > before.usage.free_blocks,
    );
    require(
        demand == needed,
        format_args!("{case}: did not isolate the real CoW shortfall: {demand:?}"),
    )?;
    let (dummy, dummy_snap) = empty(gpu.packed)?;
    let rendered_before = capture(
        gpu,
        &Scene {
            entity: resident,
            empty: &dummy,
            snapshot: &before,
            empty_snapshot: &dummy_snap,
        },
        Arm::Fast,
        View::Bottom,
        true,
    )?;
    let r = publish(gpu.packed, resident, target.source.clone())?;
    let after = resident.snapshot(gpu.packed)?;
    // M0 updates this historical peak during admission before it sees a
    // negative receipt. All current accounting must still match exactly.
    pool.peak_occupied_bytes = resident.tree().usage().peak_occupied_bytes;
    require(
        r.faults == CAPACITY_REJECT
            && r.frame == frame + 1
            && r.scatter_dispatches > 0
            && r.mesh_scratch_bytes > 0
            && r.reclaimed_groups == 0
            && after.revision == source.source.version()
            && before.slots == after.slots
            && before.usage == after.usage
            && resident.tree().usage() == pool
            && resident.logical_keys() == keys.as_slice()
            && retired == resident.pending_retirements()
            && resident.tree().audit(&source.source)? == root
            && after.usage.active_slots <= config.slots
            && after.usage.live_blocks <= config.blocks,
        format_args!("{case}: negative receipt leaked visible or retired state: {r:?}"),
    )?;
    audit::verify_receipt(&r, resident.logical_keys(), &before, &after)?;
    audit::verify_published(resident, &after, &source.source)?;
    let rendered_after = capture(
        gpu,
        &Scene {
            entity: resident,
            empty: &dummy,
            snapshot: &after,
            empty_snapshot: &dummy_snap,
        },
        Arm::Fast,
        View::Bottom,
        true,
    )?;
    audit::same_pixels(&rendered_before, &rendered_after)?;
    require(
        rendered_before.image == rendered_after.image,
        "rollback changed candidate source or route texels",
    )?;
    Ok(RollbackEvidence {
        case,
        live_revision: after.revision,
        rejected_target: target.source.version(),
        scatter_dispatches: r.scatter_dispatches,
        mesh_scratch_bytes: r.mesh_scratch_bytes,
        reused_panel_word: None,
    })
}

fn panel_address(gpu: &Gpu<'_>, resident: &Resident, config: StoreConfig) -> Result<u32> {
    let snap = resident.snapshot(gpu.packed)?;
    let (dummy, dummy_snap) = empty(gpu.packed)?;
    let cap = capture(
        gpu,
        &Scene {
            entity: resident,
            empty: &dummy,
            snapshot: &snap,
            empty_snapshot: &dummy_snap,
        },
        Arm::Fast,
        View::Bottom,
        true,
    )?;
    let p = decode_map(
        [config, super::EMPTY_STORE],
        [&snap, &dummy_snap],
        &cap.list.header,
        &cap.list.entries,
    )?;
    let mut panel = p.iter().filter(|p| {
        p.quad()
            .is_some_and(|q| q.dir == 4 && q.source == tape::BOARD && q.width == 8 && q.height == 8)
    });
    let address = panel
        .next()
        .ok_or("panel missing from actual frame table")?
        .address;
    require(
        address & (1 << 31) != 0 && panel.next().is_none(),
        "panel does not refer to one MicroBlock word",
    )?;
    Ok(address)
}

pub fn rollbacks(gpu: &Gpu<'_>) -> Result<Vec<RollbackEvidence>> {
    let [zero, max, mixed, ..] = tape::revisions()?;
    let mut out = Vec::new();
    for (name, config, expected) in [
        (
            "slot-short",
            StoreConfig {
                slots: 2,
                ..tape::STORE
            },
            (true, false),
        ),
        (
            "block-short",
            StoreConfig {
                blocks: 1,
                ..tape::STORE
            },
            (false, true),
        ),
    ] {
        let mut r = load(gpu.packed, zero.source.clone(), config)?;
        out.push(rejected(gpu, &mut r, config, &zero, &max, name, expected)?);
    }

    // Exactly two blocks: one live, one retired by the first transition.
    // Refuse the next target at H−1, then retry the exact same target at H.
    let config = StoreConfig {
        blocks: 2,
        ..tape::STORE
    };
    let mut r = load(gpu.packed, zero.source.clone(), config)?;
    let original = panel_address(gpu, &r, config)?;
    let a = r.snapshot(gpu.packed)?;
    let first = publish(gpu.packed, &mut r, max.source.clone())?;
    let b = r.snapshot(gpu.packed)?;
    successful(&first, &r, &a, &b, &max)?;
    require(
        panel_address(gpu, &r, config)? != original,
        "before H the panel block was reused",
    )?;
    let mut retry = rejected(
        gpu,
        &mut r,
        config,
        &max,
        &mixed,
        "retired-block-short",
        (false, true),
    )?;
    require(
        r.frame() == first.frame + 1 && r.pending_retirements() == 1,
        "failure disturbed the retiring slot/block",
    )?;
    require(
        r.idle(gpu.packed)? == 1 && r.frame() == first.frame + RETIRE_FRAMES,
        "H did not return the retired block",
    )?;
    let second = publish(gpu.packed, &mut r, mixed.source.clone())?;
    let after = r.snapshot(gpu.packed)?;
    successful(&second, &r, &b, &after, &mixed)?;
    audit::verify_published(&r, &after, &mixed.source)?;
    let reused = panel_address(gpu, &r, config)?;
    require(
        reused == original,
        "retry did not reuse the retired MicroBlock word",
    )?;
    retry.reused_panel_word = Some(reused);
    out.push(retry);
    Ok(out)
}

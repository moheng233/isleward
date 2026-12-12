//! Three-arm frozen B/Q46 experiment. Capture checks and CPU image oracles
//! run only under audit commands, never in the formal sample windows.

use super::{Command, Result, audit as proof, golden, publish, require};
use crate::{audit, bench, boot, camera, describe, fixture, render};
use bootstarp_render::OffscreenDevice;
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
    sync::Arc,
};
use voxel::ModelVersion;
use voxel_render::{
    gpu::{
        e2_m1::{Engine, Resident, Snapshot, StoreConfig},
        e2_resolve::{
            Camera, DrawList, Expansion, Frame, FrameImage, Primitive, Renderer, decode_map,
        },
    },
    scene::METERS_PER_VOXEL as M,
};

const CONFIG: [StoreConfig; 2] = [StoreConfig::ISLAND, StoreConfig::SHIP];
const ARMS: [&str; 3] = ["b-raw", "b-packed-control", "b-packed-fast"];

struct Pair([(Resident, Snapshot); 2]);

impl Pair {
    fn load(e: [&Engine; 2], source: &Arc<ModelVersion>, island: bool) -> Result<Self> {
        let [raw, packed] = e;
        Ok(Self([
            boot(raw, source.clone(), island)?,
            boot(packed, source.clone(), island)?,
        ]))
    }

    fn revision(&self) -> u64 {
        self.0[0].0.revision()
    }

    fn audit(&self, label: &str, model: &ModelVersion, config: StoreConfig) -> Result<()> {
        let [(r, raw), (p, packed)] = &self.0;
        require(
            raw.revision == packed.revision && raw.usage == packed.usage,
            "raw/packed revision or storage usage differs",
        )?;
        require(
            raw.slots
                .values()
                .flat_map(|s| &s.words)
                .all(|&w| w == voxel_render::gpu::e2_resolve::r4::geometry(w)),
            "B/raw carries a nonzero summary",
        )?;
        proof::same_geometry(raw, packed)?;
        let old = r.tree().audit(model)?;
        let new = proof::verify_published(p, packed, model)?;
        let usage = packed.usage;
        let n = new.uniform_quad + new.mixed_quad + new.slope;
        println!(
            "r4 published={label} rev={} uniform_quad={} mixed_quad={} slope={} full_probe_incidences={} checked_derivation_loads={} logical_load_bytes={} mixed_stopped_after={:?} words={} packed_word_bytes={} arena_bytes={} microblock_bytes={} retired_slots={} retired_blocks={} extra_summary_backing=0 raw_root={old:?} config={config:?}",
            packed.revision,
            new.uniform_quad,
            new.mixed_quad,
            new.slope,
            new.visits,
            new.logical_loads,
            4 * new.logical_loads,
            new.mixed_stopped_after,
            n,
            4 * n,
            usage.arena_bytes,
            usage.microblock_bytes,
            usage.retired_slots,
            usage.retired_blocks,
        );
        Ok(())
    }

    fn edit(
        &mut self,
        engines: [&Engine; 2],
        edit: &fixture::HullEdit,
        target: &Arc<ModelVersion>,
    ) -> Result<()> {
        for ((resident, before), (e, arm)) in self.0.iter_mut().zip(engines.into_iter().zip(ARMS)) {
            require(
                resident.revision() == edit.old_version,
                "unpaired frozen 377 edit",
            )?;
            let record = publish(e, resident, target.clone())?;
            require(
                record.faults == 0 && record.revision == edit.new_version,
                format_args!("377 {arm} failed: {record:?}"),
            )?;
            let after = resident.snapshot(e)?;
            proof::verify_receipt(&record, resident.logical_keys(), before, &after)?;
            let (_, full) = boot(e, target.clone(), false)?;
            after.same_semantics(&full)?;
            println!(
                "r4 real_377 arm={arm} old={} new={} writes={} dirty_bricks={} chunks={} rebuilt_node16={} gpu_scatter={} mesh_scratch_bytes={} root_ingress={} retired_slots={} retired_blocks={} coherent_audit=pass",
                before.revision,
                after.revision,
                edit.writes.len(),
                record.dirty_bricks,
                record.dirty.dispatched_chunks(),
                record.dirty.node16.len(),
                record.scatter_dispatches,
                record.mesh_scratch_bytes,
                record.tree_ingress,
                after.usage.retired_slots,
                after.usage.retired_blocks
            );
            *before = after;
        }
        Ok(())
    }
}

fn frame<'s>(
    s: &'s audit::Scene<'_>,
    c: Camera,
    fast: bool,
    diagnostic: bool,
) -> Result<Frame<'s>> {
    Ok(if fast {
        s.r.prepare_r4(c, s.res, s.case.poses, s.edges, diagnostic)?
    } else {
        s.r.prepare(c, s.res, s.case.poses, s.edges, Expansion::B, diagnostic)?
    })
}

pub(crate) fn capture(
    s: &audit::Scene<'_>,
    frame: &Frame<'_>,
    diagnostic: bool,
) -> Result<proof::Capture> {
    if diagnostic {
        let mut encoder = s.g.device.create_command_encoder(&Default::default());
        frame.encode_joint(&mut encoder);
        let staging = frame.encode_r4_capture(&mut encoder)?;
        s.g.queue
            .submit([encoder.finish()])
            .ok_or("R4 diagnostic capture submission failed")?;
        Ok(staging.collect()?.into())
    } else {
        render(s.g, frame)?;
        Ok(proof::Capture {
            list: frame.draw_list(&s.g.queue)?,
            image: frame.read(&s.g.queue)?,
        })
    }
}

fn audit_capture(
    s: &audit::Scene<'_>,
    c: Camera,
    arm: usize,
    repeats: usize,
) -> Result<proof::Capture> {
    let f = frame(s, c, arm == 2, true)?;
    let first = capture(s, &f, true)?;
    for _ in 1..repeats {
        let got = capture(s, &f, true)?;
        require(
            first.list == got.list && first.image == got.image,
            format_args!("{} {} static repeat changed", s.case.id, ARMS[arm]),
        )?;
    }
    Ok(first)
}

pub(crate) struct PairedFrame {
    pub list: DrawList,
    pub image: FrameImage,
    pub primitives: Vec<Primitive>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum FrozenFrame<'a> {
    Static(&'a Path),
    Sweep(usize),
}

fn write_words(out: &mut impl Write, words: impl IntoIterator<Item = u32>) -> std::io::Result<()> {
    let mut bytes = [0_u8; 32768];
    let mut used = 0;
    for word in words {
        bytes[used..used + 4].copy_from_slice(&word.to_le_bytes());
        used += 4;
        if used == bytes.len() {
            out.write_all(&bytes)?;
            used = 0;
        }
    }
    out.write_all(&bytes[..used])
}

// Little-endian lossless deduplication of the GPU readbacks already proved
// bit-equal. Raw/control/full V, D32 and out are preserved verbatim. R4's exact
// original source.w is common B w OR the separately saved *actual* high byte.
// The Raw/control geometry word relation is independently checked at the
// published snapshot (not inferred from the colors here).
fn archive(
    dir: &Path,
    revision: [u64; 2],
    b: &proof::Capture,
    r4: &proof::Capture,
    map: &[Primitive],
) -> Result<()> {
    let mut out = BufWriter::new(File::create_new(dir.join("paired-original.r4bin"))?);
    let g = &b.image;
    let xyz = g.source.as_deref().ok_or("B source absent from archive")?;
    let tags: Vec<_> = r4
        .image
        .source
        .as_deref()
        .ok_or("R4 source absent from archive")?
        .iter()
        .map(|pixel| (pixel[3] as u32 >> 24) as u8)
        .collect();
    out.write_all(b"E2R4R01\0")?;
    write_words(&mut out, [g.width, g.height, map.len().try_into()?])?;
    for r in revision {
        out.write_all(&r.to_le_bytes())?;
    }
    write_words(&mut out, b.list.header)?;
    write_words(&mut out, b.list.entries.iter().flatten().copied())?;
    write_words(&mut out, map.iter().map(|p| p.word))?;
    for channel in [&g.vis, &g.depth, &g.resolved] {
        write_words(&mut out, channel.iter().copied())?;
    }
    write_words(&mut out, xyz.iter().flatten().map(|&w| w as u32))?;
    out.write_all(&tags)?;
    out.flush()?;
    Ok(())
}

pub(crate) fn paired_frame(
    raw: &audit::Scene<'_>,
    packed: &audit::Scene<'_>,
    c: Camera,
    location: FrozenFrame<'_>,
) -> Result<PairedFrame> {
    let id = packed.case.id;
    let sweep = match location {
        FrozenFrame::Sweep(i) => Some(i),
        FrozenFrame::Static(_) => None,
    };
    let reps = if sweep.is_some() { 1 } else { 3 };
    let control = audit_capture(packed, c, 1, reps)?;
    let original = audit_capture(raw, c, 0, reps)?;
    if sweep.is_none() {
        golden::raw(id, &original)?;
    }
    proof::same_pixels(&original, &control)
        .map_err(|e| format!("{id} {sweep:?} raw/control: {e}"))?;
    require(
        original.image.source == control.image.source,
        format_args!("{id} {sweep:?} raw/control B source differs"),
    )?;
    drop(original);
    let mut candidate = audit_capture(packed, c, 2, reps)?;
    proof::same_pixels(&control, &candidate)
        .map_err(|e| format!("{id} {sweep:?} control/fast audit: {e}"))?;
    let arms: &[usize] = if sweep.is_none() { &[0, 1, 2] } else { &[2] };
    for &i in arms {
        let s = if i == 0 { raw } else { packed };
        let f = frame(s, c, i == 2, false)?;
        let production = capture(s, &f, false)?;
        // raw and fast diagnostics were compared against control above. This
        // same comparison proves parity with each arm's own diagnostic output.
        proof::same_pixels(&control, &production)
            .map_err(|e| format!("{id} {sweep:?} {} production: {e}", ARMS[i]))?;
        require(
            production.image.source.is_none(),
            format_args!("{} production returned a source attachment", ARMS[i]),
        )?;
    }
    let primitives = decode_map(
        CONFIG,
        packed.snap,
        &candidate.list.header,
        &candidate.list.entries,
    )?;
    if sweep.is_none() {
        let poses = packed.case.poses;
        let sites = proof::verify_r3_sites(
            id,
            CONFIG,
            packed.snap,
            packed.case.snapshots.each_ref().map(Arc::as_ref),
            &control,
            &candidate,
            |[x, y], p| {
                let pose = poses[p.entity as usize];
                let eye = pose.inverse_point(c.eye) / M;
                let dir = pose.rotation().conjugate() * c.ray(x, y) / M;
                audit::source(p, eye, dir)
                    .map(|hit| hit.0)
                    .ok_or_else(|| "no independent hit for R3 site".into())
            },
        )?;
        for site in sites {
            let [x, y] = site.pixel;
            println!(
                "r4 r3_site case={id} x={x} y={y} entity={} geometry={:08x} f64={:?} b_cell={:?} b_raw={} route={:?} path={} mixed_quad={} b_correct={}",
                site.entity,
                site.geometry,
                site.independent_cell,
                site.b_cell,
                site.b_raw,
                site.r4_route,
                site.b_path,
                site.mixed_quad,
                site.b_correct
            );
        }
        if let Some(edit) = &packed.case.edit {
            let points = control.image.source.as_ref().ok_or("377 B source absent")?;
            let [x, y, z, w] = points[(1015 * c.width + 964) as usize];
            require(
                [x, y, z, w & 65535]
                    == if edit.before {
                        [-115, -16, 30, 161]
                    } else {
                        [-115, -16, 29, 97]
                    },
                "frozen 377 B probe changed",
            )?;
        }
    }
    let n = proof::frozen_routes(&control, &candidate, &primitives)?;
    if let FrozenFrame::Static(dir) = location {
        archive(
            dir,
            packed.snap.map(|s| s.revision),
            &control,
            &candidate,
            &primitives,
        )?;
    }
    // Only after full route/path scrutiny is the original audit ABI restored.
    // The exact B source parity is checked by frozen_routes before this move.
    candidate.image.source = control.image.source;
    println!(
        "r4 paired case={id} moving={sweep:?} repeats={reps} verified_production_arms={arms:?} rev={:?} prefix={:?} route_path_quad={:?} route_path_slope={:?} sky={} table={:016x} image={:016x}",
        packed.snap.map(|s| s.revision),
        n.prefix,
        n.route_path[0],
        n.route_path[1],
        n.sky,
        audit::hash(candidate.list.entries.iter().flatten().copied()),
        audit::fimg(&candidate.image)
    );
    Ok(PairedFrame {
        list: candidate.list,
        image: candidate.image,
        primitives,
    })
}

fn time_case(
    scenes: [&audit::Scene<'_>; 2],
    mode: bench::ReworkMode,
    desc: bool,
    calibrate: bool,
    log: &mut dyn Write,
) -> Result<()> {
    let c = camera(scenes[0].case.camera);
    let order = if desc { [2, 1, 0] } else { [0, 1, 2] };
    for i in order {
        let s = scenes[usize::from(i != 0)];
        let f = frame(s, c, i == 2, false)?;
        if calibrate {
            bench::calibrate_rework(
                mode,
                &format!("{}/calibrate", ARMS[i]),
                s.case.id,
                &f,
                s.g,
                log,
            )?;
        } else {
            use bench::{Phase, ReworkMode};
            let phases: &[Phase] = if matches!(mode, ReworkMode::Timed) {
                &[Phase::Compact, Phase::Raster, Phase::Resolve, Phase::Joint]
            } else {
                &[Phase::Resolve, Phase::Joint]
            };
            bench::run_rework(mode, ARMS[i], phases, s.case.id, &f, s.g, log)?;
        }
        log.flush()?;
    }
    Ok(())
}

pub(super) fn run(
    g: &OffscreenDevice,
    engines: [&Engine; 2],
    r: &Renderer,
    cmd: Command<'_>,
) -> Result<()> {
    let f = fixture::load()?;
    describe(&f);
    let auditing = matches!(cmd, Command::Audit { .. });
    let mut log = match cmd {
        Command::Time { csv, .. } => {
            let mut w = BufWriter::new(File::create(csv)?);
            writeln!(w, "{}", bench::HEADER)?;
            Some(w)
        }
        _ => None,
    };
    let mut cases: Vec<_> = f
        .cases
        .iter()
        .enumerate()
        .filter(|(_, case)| match cmd {
            Command::Audit { only, .. } => only.is_none_or(|id| id == case.id),
            Command::Time {
                calibrate: true, ..
            } => case.id == "cabin",
            _ => true,
        })
        .map(|(i, _)| i)
        .collect();
    require(!cases.is_empty(), "no frozen case selected")?;
    if matches!(cmd, Command::Time { desc: true, .. }) {
        cases.reverse();
    }
    let mut frozen_hard = 0;
    visit_scenes(
        g,
        engines,
        r,
        &f,
        &cases,
        auditing,
        SceneLayout::Legacy,
        |_, raw, packed| {
            match cmd {
                Command::Audit { out, slow, .. } => {
                    let hard = audit::r4_case(raw, packed, out, slow)?;
                    println!(
                        "r4 case={} same_generation=pass equivalence=pass original_b_absolute_hard={hard}",
                        raw.case.id
                    );
                    frozen_hard += hard;
                }
                Command::Time {
                    mode,
                    desc,
                    calibrate,
                    ..
                } => {
                    time_case(
                        [raw, packed],
                        mode,
                        desc,
                        calibrate,
                        log.as_mut().ok_or("missing timing writer")?,
                    )?;
                }
                Command::Smoke | Command::Extra(_) => unreachable!(),
            }
            Ok(())
        },
    )?;
    if auditing {
        println!(
            "run end r4_three_arm_equivalence=pass original_b_absolute_hard={frozen_hard} original_frozen_gate_waived=false"
        );
        if frozen_hard != 0 {
            return Err(format!(
                "R4 is equivalent to B; original frozen absolute gate still fails: {frozen_hard}"
            )
            .into());
        }
    } else {
        println!("run end r4_sampling=complete frozen_truth_gate=not_run");
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SceneLayout {
    Legacy,
    /// Each original case has one publication recipe, regardless of visiting
    /// order/operation. This does not normalize any GPU address.
    R6Canonical,
}

pub(crate) fn visit_scenes(
    g: &OffscreenDevice,
    engines: [&Engine; 2],
    r: &Renderer,
    f: &fixture::Fixture,
    cases: &[usize],
    auditing: bool,
    layout: SceneLayout,
    mut visit: impl FnMut(usize, &audit::Scene<'_>, &audit::Scene<'_>) -> Result<()>,
) -> Result<()> {
    let canonical = layout == SceneLayout::R6Canonical;
    let first_publish = |rev| {
        f.cases
            .iter()
            .find(|c| c.snapshots[1].version() == rev)
            .ok_or("missing initial source for frozen publication revision")
    };
    let island = Pair::load(engines, &f.initial[0], true)?;
    if auditing {
        island.audit("island", &f.initial[0], CONFIG[0])?;
    }
    let [i0, i1] = &island.0;
    let ie0 = r.edges(&i0.0, &i0.1)?;
    let ie1 = r.edges(&i1.0, &i1.1)?;
    let mut ship: Option<Pair> = None;
    for &i in cases {
        let case = f.cases.get(i).ok_or("frozen case index out of bounds")?;
        if (auditing || canonical)
            && let Some(edit) = &case.edit
            && !edit.before
        {
            if canonical
                || ship
                    .as_ref()
                    .is_none_or(|p| p.revision() != edit.old_version)
            {
                let old = if canonical {
                    first_publish(edit.old_version)?
                } else {
                    f.cases
                        .iter()
                        .find(|p| p.id == "hull-panel-old")
                        .ok_or("missing frozen hull-panel-old")?
                };
                ship = Some(Pair::load(engines, &old.snapshots[1], false)?);
            }
            ship.as_mut()
                .ok_or("missing edit source")?
                .edit(engines, edit, &case.snapshots[1])?;
        } else if canonical
            || !auditing
            || ship
                .as_ref()
                .is_none_or(|p| p.revision() != case.snapshots[1].version())
        {
            let anchor = if canonical {
                first_publish(case.snapshots[1].version())?
            } else {
                case
            };
            ship = Some(Pair::load(engines, &anchor.snapshots[1], false)?);
        }
        let ship = ship.as_ref().ok_or("missing frozen ship")?;
        let [s0, s1] = &ship.0;
        let se0 = r.edges(&s0.0, &s0.1)?;
        let se1 = r.edges(&s1.0, &s1.1)?;
        let raw = audit::Scene {
            g,
            r,
            res: [&i0.0, &s0.0],
            snap: [&i0.1, &s0.1],
            edges: [&ie0, &se0],
            case,
        };
        let packed = audit::Scene {
            g,
            r,
            res: [&i1.0, &s1.0],
            snap: [&i1.1, &s1.1],
            edges: [&ie1, &se1],
            case,
        };
        if auditing {
            ship.audit(case.id, &case.snapshots[1], CONFIG[1])?;
        }
        visit(i, &raw, &packed)?;
    }
    Ok(())
}

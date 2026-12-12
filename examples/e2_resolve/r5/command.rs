//! CLI and scale/audit execution, deliberately isolated from the frozen CLI.

#[path = "cross/mod.rs"]
mod cross;

use super::{
    EDIT_CELL, Fixture, HULL_POOL, Installed, Result, TAPE_SHA256, audit, perf, plan, probes,
};
use crate::fixture as frozen;
use bootstarp_render::OffscreenDevice;
use std::{
    fs,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
};
use voxel_render::gpu::{
    e2_m1::{Engine, StoreConfig},
    e2_resolve::{
        Camera, Renderer,
        r5::runner::{Instance, Mode, Program},
    },
    tree64_pool::PoolConfig,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Suite {
    Frozen,
    Scale,
    All,
}

pub enum Command {
    Cross(cross::Command),
    Smoke(PathBuf),
    Stress(PathBuf),
    Frozen {
        out: PathBuf,
        case: Option<String>,
        slow: bool,
    },
    Scale {
        out: PathBuf,
        case: Option<String>,
    },
    Bench {
        out: PathBuf,
        case: Option<String>,
        reversed: bool,
        method: perf::Method,
        suite: Suite,
    },
}

impl Command {
    pub fn parse(args: &[&str]) -> Result<Option<Self>> {
        if let Some(command) = cross::Command::parse(args)? {
            return Ok(Some(Self::Cross(command)));
        }
        if args.first().is_none_or(|s| !s.starts_with("r5-")) {
            return Ok(None);
        }
        let select = |a: &[&str]| a.first().map(|s| (*s).to_owned());
        Ok(Some(match args {
            ["r5-smoke", path] => Self::Smoke((*path).into()),
            ["r5-stress", path] => Self::Stress((*path).into()),
            [cmd @ ("r5-audit" | "r5-slow"), path, rest @ ..] if rest.len() <= 1 => Self::Frozen {
                out: (*path).into(), case: select(rest), slow: *cmd == "r5-slow",
            },
            ["r5-scale", path, rest @ ..] if rest.len() <= 1 => Self::Scale { out: (*path).into(), case: select(rest) },
            [cmd @ ("r5-timed" | "r5-throughput" | "r5-calibrate" | "r5-calibrate-queryless"), direction @ ("asc" | "desc"), path, group, rest @ ..] if rest.len() <= 1 => {
                let suite = match *group { "frozen" => Suite::Frozen, "scale" => Suite::Scale, "all" => Suite::All, _ => return Err("R5 suite must be frozen, scale, or all".into()) };
                let method = match *cmd {
                    "r5-timed" => perf::Method::Timed, "r5-throughput" => perf::Method::Throughput, "r5-calibrate" => perf::Method::Calibrate,
                    _ => perf::Method::CalibrateQueryless,
                };
                if method.calibration() && (suite != Suite::Frozen || !rest.is_empty()) { return Err("R5 calibration uses the frozen cabin only".into()); }
                Self::Bench { out: (*path).into(), case: select(rest), reversed: *direction == "desc", method, suite }
            }
            _ => return Err("usage: r5-smoke|r5-stress DIR | r5-audit|r5-slow|r5-scale DIR [CASE] | r5-timed|r5-throughput|r5-calibrate|r5-calibrate-queryless asc|desc CSV frozen|scale|all [CASE]".into()),
        }))
    }

    pub fn timed(&self) -> bool {
        match self {
            Self::Cross(command) => command.timed(),
            _ => matches!(self, Self::Bench { method, .. } if method.timestamp()),
        }
    }
}

pub fn run(g: &OffscreenDevice, engine: &Engine, r: &Renderer, command: Command) -> Result<()> {
    if let Command::Cross(command) = command {
        return cross::run(g, engine, r, command);
    }
    let p = Program::new(r)?;
    match command {
        Command::Cross(_) => unreachable!("cross command dispatched before N program creation"),
        Command::Smoke(out) => {
            fs::create_dir_all(&out)?;
            let mut w = text(&out.join("probes.csv"))?;
            probes::run(g, engine, r, &p, &mut w)?;
            w.flush()?;
        }
        Command::Stress(out) => {
            fs::create_dir_all(&out)?;
            let mut log = text(&out.join("hotspots-audit.csv"))?;
            probes::hotspots(engine, r, None, false, |key, c, x, owners| {
                let got = audit::paired(g, &p, None, c, x, key, false, &mut log)?;
                if got.jobs != c.width * c.height || got.nonempty_commands != owners {
                    return Err(format!(
                        "R5 hotspot fixture coverage differs: {key}, jobs={}, owners={}",
                        got.jobs, got.nonempty_commands
                    )
                    .into());
                }
                writeln!(
                    log,
                    "hot,{key},real_foreground={},owners={owners},hottest_bucket={}",
                    got.jobs, got.hottest_bucket
                )?;
                log.flush()?;
                Ok(())
            })?;
        }
        Command::Frozen { out, case, slow } => {
            fs::create_dir_all(&out)?;
            let f = frozen::load()?;
            let mut log = text(&out.join(if slow {
                "frozen-slow.csv"
            } else {
                "frozen-audit.csv"
            }))?;
            if visit_frozen(g, engine, r, &f, case.as_deref(), false, |id, c, x| {
                let n = if slow { 17 } else { 1 };
                let (step, _) = crate::audit::slow_step(id, c);
                for i in 0..n {
                    let c = Camera {
                        eye: c.eye + f64::from(i) * step,
                        ..c
                    };
                    let key = if slow {
                        format!("{id}-slow-{i:02}")
                    } else {
                        id.to_owned()
                    };
                    audit::paired(g, &p, Some(r), c, &x, &key, i == 0, &mut log)?;
                }
                log.flush()?;
                Ok(())
            })? == 0
            {
                return Err("R5 no frozen audit case matched".into());
            }
        }
        Command::Scale { out, case } => {
            fs::create_dir_all(&out)?;
            let f = frozen::load()?;
            let mut log = text(&out.join("scale-audit.csv"))?;
            if visit_scale(&f, case.as_deref(), false, true, |key, built| {
                scale_audit(g, engine, r, &p, key, built, &out, &mut log)
            })? == 0
            {
                return Err("R5 no scale case matched".into());
            }
        }
        Command::Bench {
            out,
            case,
            reversed,
            method,
            suite,
        } => {
            let f = frozen::load()?;
            let mut log = text(&out)?;
            let mut receipts = text(&out.with_extension("receipts.csv"))?;
            writeln!(log, "{}", perf::HEADER)?;
            writeln!(receipts, "{}", perf::RECEIPTS)?;
            let frozen_case = if method.calibration() {
                Some("cabin")
            } else {
                case.as_deref()
            };
            let mut seen = 0;
            // Reverse the entire suite order, then the selector and mode orders within it.
            let mut suites = match suite {
                Suite::All => vec![Suite::Frozen, Suite::Scale],
                _ => vec![suite],
            };
            if reversed {
                suites.reverse();
            }
            for pass in suites {
                match pass {
                    Suite::Frozen => {
                        seen +=
                            visit_frozen(g, engine, r, &f, frozen_case, reversed, |id, c, x| {
                                perf::run(
                                    g,
                                    &p,
                                    c,
                                    &x,
                                    id,
                                    method,
                                    reversed,
                                    true,
                                    (&mut log, &mut receipts),
                                )
                            })?
                    }
                    Suite::Scale => {
                        seen += visit_scale(&f, case.as_deref(), reversed, false, |key, f| {
                            let a = install(engine, r, &f, &mut std::io::sink())?;
                            let inputs = placements(&f, &a, 1);
                            // The sweep times formal endpoints for all N; detailed
                            // pass timing at N=100 and all frozen fixtures only.
                            perf::run(
                                g,
                                &p,
                                f.camera,
                                &inputs,
                                key,
                                method,
                                reversed,
                                inputs.len() == 100,
                                (&mut log, &mut receipts),
                            )
                        })?
                    }
                    Suite::All => unreachable!(),
                }
            }
            // Hotspot cases are opt-in selectors, not silently mixed into the
            // gain sweep or calibration. Validate r5-stress before sampling.
            if matches!(suite, Suite::Scale | Suite::All)
                && case
                    .as_deref()
                    .is_some_and(|x| probes::HOT_CASES.contains(&x))
            {
                seen += probes::hotspots(engine, r, case.as_deref(), reversed, |key, c, x, _| {
                    perf::run(
                        g,
                        &p,
                        c,
                        x,
                        key,
                        method,
                        reversed,
                        true,
                        (&mut log, &mut receipts),
                    )
                })?;
            }
            if seen == 0 {
                return Err("R5 no measured case matched".into());
            }
            log.flush()?;
            receipts.flush()?;
        }
    }
    Ok(())
}

fn text(path: &Path) -> Result<BufWriter<fs::File>> {
    Ok(BufWriter::new(fs::File::create(path)?))
}

fn visit_frozen(
    g: &OffscreenDevice,
    engine: &Engine,
    r: &Renderer,
    f: &frozen::Fixture,
    selector: Option<&str>,
    reverse: bool,
    mut visit: impl for<'a> FnMut(&str, Camera, [Instance<'a>; 2]) -> Result<()>,
) -> Result<usize> {
    let mut cases = f
        .cases
        .iter()
        .filter(|c| selector.is_none_or(|key| key == c.id))
        .collect::<Vec<_>>();
    if cases.is_empty() {
        return Ok(0);
    }
    if reverse {
        cases.reverse();
    }
    let island = Installed::load(
        engine,
        r,
        f.initial[0].clone(),
        PoolConfig::ISLAND,
        StoreConfig::ISLAND,
        0,
        0,
    )?;
    let n = cases.len();
    for c in cases {
        let mut ship = if c.edit.as_ref().is_some_and(|e| !e.before) {
            let old = f
                .cases
                .iter()
                .find(|x| x.id == "hull-panel-old")
                .ok_or("R5 missing frozen 377 old revision")?;
            let mut ship = Installed::load(
                engine,
                r,
                old.snapshots[1].clone(),
                HULL_POOL,
                StoreConfig::SHIP,
                1,
                1,
            )?;
            let edit = c.edit.as_ref().expect("new edit echo");
            if ship.model().version() != edit.old_version {
                return Err("R5 wrong 377 edit base".into());
            }
            let rec = ship.edit(engine, r, c.snapshots[1].clone())?;
            if rec.revision != edit.new_version {
                return Err("R5 wrong 377 edit result".into());
            }
            let rebuilt = Installed::load(
                engine,
                r,
                c.snapshots[1].clone(),
                HULL_POOL,
                StoreConfig::SHIP,
                1,
                2,
            )?;
            ship.snapshot().same_semantics(rebuilt.snapshot())?;
            println!(
                "r5_frozen_edit,{},old={},new={},dirty={},observe_old={},observe_new={}",
                c.id,
                edit.old_version,
                edit.new_version,
                rec.dirty.dispatched_chunks(),
                rec.old.len(),
                rec.after.len()
            );
            ship
        } else {
            Installed::load(
                engine,
                r,
                c.snapshots[1].clone(),
                HULL_POOL,
                StoreConfig::SHIP,
                1,
                1,
            )?
        };
        println!(
            "r5_frozen,{},seed={},case={:016x},tape={:?},revisions={}/{}",
            c.id,
            c.seed,
            c.hash,
            c.tape_frame_hash,
            island.model().version(),
            ship.model().version()
        );
        visit(
            c.id,
            crate::camera(c.camera),
            [
                island.instance(0, c.poses[0], 1),
                ship.instance(1, c.poses[1], 1),
            ],
        )?;
        if ship.retirement_count() != 0 {
            ship.drain(engine)?;
        }
        // Ensure generation/frame backing is released before booting the next case.
        g.device.poll(wgpu::PollType::wait_indefinitely())?;
    }
    Ok(n)
}

fn scale_key(mode: plan::AssetMode, arrangement: plan::Arrangement, n: u32) -> String {
    let head = match mode {
        plan::AssetMode::SharedFrozenHull => "shared",
        plan::AssetMode::IndependentSmall => "independent",
    };
    let shape = match arrangement {
        plan::Arrangement::Grid => "grid",
        plan::Arrangement::EqualDepthStack => "equal",
        plan::Arrangement::Layered => "layered",
        plan::Arrangement::MostlyOffscreen => "offscreen",
        plan::Arrangement::AllSky => "sky",
    };
    format!("{head}-{shape}-{n}")
}

fn visit_scale(
    f: &frozen::Fixture,
    selector: Option<&str>,
    reverse: bool,
    extras: bool,
    mut visit: impl FnMut(&str, Fixture) -> Result<()>,
) -> Result<usize> {
    use plan::{Arrangement::*, AssetMode::*};
    let mut order = Vec::new();
    for a in [SharedFrozenHull, IndependentSmall] {
        for n in plan::SCALE_COUNTS {
            order.push((a, Grid, n));
        }
        // Occlusion/empty counterpoints also get actual endpoint samples. The
        // expensive slow/f64 audit is only a cold validation path.
        for arrangement in [EqualDepthStack, Layered, MostlyOffscreen, AllSky] {
            order.push((a, arrangement, 100));
        }
    }
    if reverse {
        order.reverse();
    }
    let n = order
        .iter()
        .filter(|&&(a, s, n)| selector.is_none_or(|id| id == scale_key(a, s, n)))
        .count();
    for (a, s, n) in order {
        let key = scale_key(a, s, n);
        if selector.is_some_and(|id| id != key) {
            continue;
        }
        let plan = plan::Plan::new(n, a, s)?;
        let built = match a {
            SharedFrozenHull => Fixture::shared(plan, f.initial[1].clone(), TAPE_SHA256)?,
            IndependentSmall => Fixture::independent(plan)?,
        };
        println!(
            "r5_fixture case={key} flags={a:?}/{s:?} island=0 extent={}x{} seed={} plan={:016x} archive_audit={extras} residents={}",
            built.camera.width,
            built.camera.height,
            plan::SEED,
            built.plan.fingerprint(),
            built.plan.unique_assets()
        );
        visit(&key, built)?;
    }
    Ok(n)
}

fn install(
    engine: &Engine,
    r: &Renderer,
    f: &Fixture,
    log: &mut dyn Write,
) -> Result<Vec<Installed>> {
    let mut out = Vec::new();
    out.try_reserve_exact(f.assets.len())?;
    let mut bytes = 0;
    for (i, a) in f.assets.iter().enumerate() {
        let ready = a.install(engine, r, i as u64 + 1)?;
        let size = audit::resident_bytes(&ready)?;
        bytes += size;
        let m = ready.snapshot();
        let usage = ready.pool_usage();
        writeln!(
            log,
            "asset,{},{},{},{},{},{},tree_reserved={:?},tree_live={:?},tree_retired={:?},mesh_slots={},mesh_live_blocks={},mesh_retired_slots={},mesh_retired_blocks={}",
            f.plan.fingerprint(),
            a.stable_asset_id,
            i + 1,
            ready.model().version(),
            ready.model().occupied_voxels(),
            size,
            usage.reserved_bytes,
            usage.live_bytes,
            usage.retired_bytes,
            m.usage.active_slots,
            m.usage.live_blocks,
            m.usage.retired_slots,
            m.usage.retired_blocks
        )?;
        out.push(ready);
    }
    println!(
        "r5_resident_backing,plan={:016x},unique={},reserved={bytes}",
        f.plan.fingerprint(),
        out.len()
    );
    Ok(out)
}

fn placements<'a>(f: &Fixture, a: &'a [Installed], epoch: u64) -> Vec<Instance<'a>> {
    f.plan
        .entities()
        .iter()
        .zip(&f.poses)
        .map(|(x, &pose)| a[x.asset].instance(x.stable_id, pose, epoch))
        .collect()
}

fn scale_audit(
    g: &OffscreenDevice,
    engine: &Engine,
    r: &Renderer,
    p: &Program<'_>,
    key: &str,
    mut f: Fixture,
    out: &Path,
    log: &mut dyn Write,
) -> Result<()> {
    use plan::{Arrangement, AssetMode};
    let mut a = install(engine, r, &f, log)?;
    let initial = placements(&f, &a, 1);
    let base = audit::paired(g, p, None, f.camera, &initial, key, true, log)?;
    let counts = f.plan.check_winners(&base.winners, 0)?;
    writeln!(
        log,
        "winners,{key},E={},actual={},P={},F={},T={},K={},nonempty={},min={:?}",
        initial.len(),
        counts.visible_entities,
        f.camera.width * f.camera.height,
        base.jobs,
        base.tiles,
        base.active_tile_owners,
        base.nonempty_commands,
        counts.smallest_nonzero
    )?;
    let max = initial.len() == 100;
    if max
        && matches!(
            f.plan.arrangement(),
            Arrangement::Grid | Arrangement::EqualDepthStack | Arrangement::Layered
        )
    {
        let assets = f
            .plan
            .entities()
            .iter()
            .map(|x| &a[x.asset])
            .collect::<Vec<_>>();
        let models = assets
            .iter()
            .map(|a| a.model().as_ref())
            .collect::<Vec<_>>();
        let witness = key == "shared-layered-100";
        let mut gaps = Vec::new();
        audit::f64_scale(
            f.camera,
            &models,
            &f.poses,
            &base,
            &out.join(format!("{key}-ideal.csv")),
            witness.then_some(&mut gaps),
        )?;
        if witness {
            audit::ownership_witness(
                g,
                p,
                f.camera,
                &initial,
                &assets,
                &f.poses,
                &base,
                &gaps,
                &out.join(format!("{key}-ownership.tsv")),
            )?;
        }
    }
    drop(initial);
    if max && f.plan.arrangement() == Arrangement::Layered {
        let step = f.camera.basis()[0]
            * (2.0 * f.camera.inv_focal()[0] * (f.poses.len() as f64)
                / (16.0 * f64::from(f.camera.width)));
        let mut changed = 0;
        let mut before = base.image.vis.clone();
        for i in 1..=16 {
            let c = Camera {
                eye: f.camera.eye + f64::from(i) * step,
                ..f.camera
            };
            let inputs = placements(&f, &a, i as u64 + 1);
            let now = audit::paired(
                g,
                p,
                None,
                c,
                &inputs,
                &format!("{key}-slow-{i:02}"),
                false,
                log,
            )?;
            changed += now
                .image
                .vis
                .iter()
                .zip(&before)
                .filter(|(a, b)| a != b)
                .count();
            before = now.image.vis;
        }
        if changed == 0 {
            return Err("R5 layered slow path had no actual visibility change".into());
        }
        writeln!(log, "slow,{key},frames=17,adjacent_V_changes={changed}")?;
    }
    if max
        && f.plan.arrangement() == Arrangement::Grid
        && f.plan.mode() == AssetMode::IndependentSmall
    {
        let revisions = a.iter().map(|x| x.model().clone()).collect::<Vec<_>>();
        let old = p
            .prepare(
                f.camera,
                &placements(&f, &a, 10),
                audit::options(10, Mode::PixelCompact, true),
            )?
            .submit_for_publication(&g.queue)?;
        for (idx, material) in [(0usize, 250u8), (99usize, 251u8)] {
            let id = f.plan.entities()[idx].stable_id;
            let new = f.edit_independent(id, material)?;
            let record = a[idx].edit(engine, r, new)?;
            writeln!(
                log,
                "edit,{key},stable_id={id},old_revision={},new_revision={},dirty={},old_observe={},new_observe={}",
                revisions[idx].version(),
                record.revision,
                record.dirty.dispatched_chunks(),
                record.old.len(),
                record.after.len()
            )?;
        }
        let proved_old = audit::published(g, &old.confirm()?)?;
        audit::equal_images(
            "100 independent: queued old after the head/tail edits",
            &base.image,
            &proved_old,
            true,
            log,
        )?;
        if (1..99).any(|i| {
            !std::sync::Arc::ptr_eq(&revisions[i], a[i].model())
                || revisions[i].version() != a[i].resident_revision()
        }) {
            return Err("R5 head/tail edits changed one of the 98 independent assets".into());
        }
        let inputs = placements(&f, &a, 11);
        let edited = audit::paired(
            g,
            p,
            None,
            f.camera,
            &inputs,
            "independent-grid-100-edited",
            true,
            log,
        )?;
        f.plan.check_winners(&edited.winners, 0)?;
        let witnessed = audit::check_recolor(
            &base.image,
            &edited.image,
            &[(0, EDIT_CELL, 1, 250), (99, EDIT_CELL, 100, 251)],
        )?;
        let models = f
            .plan
            .entities()
            .iter()
            .map(|x| a[x.asset].model().as_ref())
            .collect::<Vec<_>>();
        audit::f64_scale(
            f.camera,
            &models,
            &f.poses,
            &edited,
            &out.join("independent-grid-100-edited-ideal.csv"),
            None,
        )?;
        drop(inputs);
        let retire_before = a[0].retirement_count() + a[99].retirement_count();
        a[0].drain(engine)?;
        a[99].drain(engine)?;
        writeln!(
            log,
            "edit_checks,{key},visible_witnesses={witnessed:?},unaffected_models=98,retire_before={retire_before},retire_after={}",
            a[0].retirement_count() + a[99].retirement_count()
        )?;
    }
    log.flush()?;
    Ok(())
}

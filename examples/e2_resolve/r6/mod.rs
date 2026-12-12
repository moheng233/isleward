//! R6-only entry and evidence gates. Integration must opt in explicitly.
mod capture;
mod hard;
mod layout;
mod schedule;

use crate::{Result, audit, bench, camera, describe, fixture, r4};
use bootstarp_render::OffscreenDevice;
pub(crate) use capture::AuditCase;
use schedule::{Arm, CALIBRATION_CASE, CASES, Order};
use std::{
    collections::BTreeSet,
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
};
use voxel_render::gpu::{
    e2_m1::{Engine, MaterialMode, Resident},
    e2_resolve::{Camera, Expansion, Frame, FrameOptions, RasterSubmission, Renderer},
};

const STATIC_STATUS: &str = "r6-audit-status.csv";
const SLOW_STATUS: &str = "r6-slow-status.csv";
const STATUS_HEADER: &str = "case,combination_identity,original_b_records,absolute_hard";
const USAGE: &str = "r6-audit|r6-slow <dir> [case] | r6-layout|r6-layout-queryless <asc|desc> <dir> | r6-calibrate|r6-calibrate-queryless|r6-timed|r6-throughput <asc|desc> <csv>";

#[derive(Clone, Copy)]
pub(super) struct Command<'a>(Work<'a>);

#[derive(Clone, Copy)]
enum Work<'a> {
    Audit {
        dir: &'a Path,
        only: Option<&'a str>,
        slow: bool,
    },
    Layout {
        dir: &'a Path,
        order: Order,
        mode: bench::ReworkMode,
    },
    Time {
        csv: &'a Path,
        order: Order,
        mode: bench::ReworkMode,
        calibrate: bool,
    },
}

impl<'a> Command<'a> {
    pub(super) fn parse(args: &[&'a str]) -> Result<Option<Self>> {
        let work = match args {
            [kind @ ("r6-audit" | "r6-slow"), dir] => Work::Audit {
                dir: Path::new(*dir),
                only: None,
                slow: *kind == "r6-slow",
            },
            [kind @ ("r6-audit" | "r6-slow"), dir, case] if CASES.contains(case) => Work::Audit {
                dir: Path::new(*dir),
                only: Some(*case),
                slow: *kind == "r6-slow",
            },
            [
                kind @ ("r6-layout" | "r6-layout-queryless"),
                order @ ("asc" | "desc"),
                dir,
            ] => Work::Layout {
                dir: Path::new(*dir),
                order: if *order == "asc" {
                    Order::Asc
                } else {
                    Order::Desc
                },
                mode: if *kind == "r6-layout" {
                    bench::ReworkMode::Timed
                } else {
                    bench::ReworkMode::Queryless
                },
            },
            [
                kind @ ("r6-calibrate" | "r6-calibrate-queryless" | "r6-timed" | "r6-throughput"),
                order @ ("asc" | "desc"),
                csv,
            ] => Work::Time {
                csv: Path::new(*csv),
                order: if *order == "asc" {
                    Order::Asc
                } else {
                    Order::Desc
                },
                mode: if matches!(*kind, "r6-timed" | "r6-calibrate") {
                    bench::ReworkMode::Timed
                } else {
                    bench::ReworkMode::Queryless
                },
                calibrate: kind.starts_with("r6-calibrate"),
            },
            [kind, ..] if kind.starts_with("r6-") => return Err(USAGE.into()),
            _ => return Ok(None),
        };
        Ok(Some(Self(work)))
    }

    pub(super) fn timed(self) -> bool {
        matches!(
            self.0,
            Work::Time {
                mode: bench::ReworkMode::Timed,
                ..
            } | Work::Layout {
                mode: bench::ReworkMode::Timed,
                ..
            }
        )
    }
}

fn prepare<'a>(
    scene: &'a audit::Scene<'_>,
    c: Camera,
    arm: Arm,
    diagnostic: bool,
) -> Result<Frame<'a>> {
    let submission = if arm.sparse() {
        RasterSubmission::Sparse
    } else {
        RasterSubmission::Fixed
    };
    let expected = if arm.packed() {
        MaterialMode::Summary
    } else {
        MaterialMode::Raw
    };
    let modes = scene.res.map(Resident::material_mode);
    if modes != [expected; 2] {
        return Err(format!("R6 {} expected {expected:?} x2, got {modes:?}", arm.tag()).into());
    }
    if arm.packed() {
        Ok(scene.r.prepare_r4_with_submission(
            c,
            scene.res,
            scene.case.poses,
            scene.edges,
            diagnostic,
            submission,
        )?)
    } else {
        Ok(scene.r.prepare_with_options(
            c,
            scene.res,
            scene.case.poses,
            scene.edges,
            FrameOptions {
                expansion: Expansion::B,
                diagnostic,
                submission,
            },
        )?)
    }
}

fn read_status(dir: &Path, file: &str) -> Result<(BTreeSet<String>, usize)> {
    let path = dir.join(file);
    let data = fs::read_to_string(&path).map_err(|err| format!("{}: {err}", path.display()))?;
    let mut lines = data.lines();
    if lines.next() != Some(STATUS_HEADER) {
        return Err(format!("bad R6 status header: {}", path.display()).into());
    }
    let (mut cases, mut total) = (BTreeSet::new(), 0_usize);
    for line in lines {
        let mut cells = line.split(',');
        let case = cells.next().ok_or("missing R6 case")?;
        if cells.next() != Some("pass")
            || cells.next() != Some("exact")
            || !CASES.contains(&case)
            || !cases.insert(case.to_owned())
        {
            return Err(format!("bad R6 status row {}: {line}", path.display()).into());
        }
        total = total
            .checked_add(cells.next().ok_or("missing R6 hard total")?.parse()?)
            .ok_or("overflow in R6 hard status")?;
        if cells.next().is_some() {
            return Err(format!("extra R6 status fields: {line}").into());
        }
    }
    Ok((cases, total))
}

fn require_all_audits(dir: &Path) -> Result<()> {
    for (file, frozen) in [(STATIC_STATUS, 579), (SLOW_STATUS, 4096)] {
        let (cases, failures) = read_status(dir, file)?;
        if cases.len() != CASES.len() || failures != frozen {
            return Err(format!(
                "R6 {file} incomplete or non-frozen (cases={}, hard={failures}, frozen={frozen})",
                cases.len()
            )
            .into());
        }
    }
    Ok(())
}

fn require_static(dir: &Path) -> Result<()> {
    let (cases, failures) = read_status(dir, STATIC_STATUS)?;
    if cases.len() == CASES.len() && failures == 579 {
        Ok(())
    } else {
        Err("R6 layout check requires all 8 exact fixed-B static scene anchors".into())
    }
}

pub(super) fn run(
    g: &OffscreenDevice,
    raw: &Engine,
    r: &Renderer,
    command: Command<'_>,
) -> Result<()> {
    if cfg!(debug_assertions)
        || g.adapter_info.backend != wgpu::Backend::Vulkan
        || g.device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
            != command.timed()
    {
        return Err(
            "R6 requires a release Vulkan device with timestamps enabled only for device windows"
                .into(),
        );
    }
    let fixture = fixture::load()?;
    if !fixture.cases.iter().map(|c| c.id).eq(CASES) {
        return Err("R6 fixture indices shifted".into());
    }
    describe(&fixture);
    let packed = Engine::new_with_material_mode(&g.device, &g.queue, MaterialMode::Summary)?;
    let engines = [raw, &packed];
    match command.0 {
        Work::Audit { dir, only, slow } => run_audit(g, engines, r, &fixture, dir, only, slow),
        Work::Layout { dir, order, mode } => layout::run(g, engines, r, &fixture, dir, order, mode),
        Work::Time {
            csv,
            order,
            mode,
            calibrate,
        } => run_time(g, engines, r, &fixture, csv, order, mode, calibrate),
    }
}

fn run_audit(
    g: &OffscreenDevice,
    engines: [&Engine; 2],
    r: &Renderer,
    fixture: &fixture::Fixture,
    dir: &Path,
    only: Option<&str>,
    slow: bool,
) -> Result<()> {
    fs::create_dir_all(dir)?;
    let selected = (0..CASES.len())
        .filter(|&i| only.is_none_or(|name| name == CASES[i]))
        .collect::<Vec<_>>();
    if slow {
        let (done, _) = read_status(dir, STATIC_STATUS)?;
        if selected.iter().any(|&i| !done.contains(CASES[i])) {
            return Err(
                "R6 slow requires matching original static evidence in this run directory".into(),
            );
        }
    }
    for &i in &selected {
        AuditCase::preflight(dir, CASES[i], slow)?;
    }
    let mut out = BufWriter::new(File::create_new(dir.join(if slow {
        SLOW_STATUS
    } else {
        STATIC_STATUS
    }))?);
    writeln!(out, "{STATUS_HEADER}")?;
    let mut total = 0;
    r4::frozen::visit_scenes(
        g,
        engines,
        r,
        fixture,
        &selected,
        true,
        r4::frozen::SceneLayout::R6Canonical,
        |i, raw, packed| {
            let observer = AuditCase::new(packed, dir, slow)?;
            let hard = audit::r6_case(raw, &observer, dir, slow)?;
            if !slow {
                observer.finish_static()?;
            }
            writeln!(out, "{},pass,exact,{hard}", CASES[i])?;
            out.flush()?;
            total += hard;
            Ok(())
        },
    )?;
    let target = if slow { 4096 } else { 579 };
    if only.is_none() && total != target {
        return Err(format!(
            "R6 unchanged original records but unexpected hard total: {total} != {target}"
        )
        .into());
    }
    let phase = if slow { "slow" } else { "static" };
    println!(
        "run end r6_audit={phase} combination=pass original_b_records=exact historical_hard={total} absolute={} manual=not_reviewed",
        if total == 0 { "pass" } else { "fail" }
    );
    Ok(())
}

fn run_time(
    g: &OffscreenDevice,
    engines: [&Engine; 2],
    r: &Renderer,
    fixture: &fixture::Fixture,
    csv: &Path,
    order: Order,
    mode: bench::ReworkMode,
    calibrate: bool,
) -> Result<()> {
    let dir = csv
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    require_all_audits(dir)?;
    layout::require_receipt(dir, mode, order)?;
    let mut out = BufWriter::new(File::create_new(csv)?);
    let mut schedule = BufWriter::new(File::create_new(csv.with_extension("schedule.csv"))?);
    writeln!(out, "{}", bench::HEADER)?;
    writeln!(schedule, "order,case_index,case,arm_id,arm,arm_position")?;
    let indices = order.indices();
    let selected: &[usize] = if calibrate {
        &[CALIBRATION_CASE]
    } else {
        &indices
    };
    use bench::Phase::{Compact, Joint, Raster, Resolve};
    let phases: &[bench::Phase] = match mode {
        bench::ReworkMode::Timed => &[Compact, Raster, Resolve, Joint],
        bench::ReworkMode::Queryless => &[Resolve, Joint],
    };
    r4::frozen::visit_scenes(
        g,
        engines,
        r,
        fixture,
        selected,
        false,
        r4::frozen::SceneLayout::R6Canonical,
        |i, raw, packed| {
            let c = camera(raw.case.camera);
            let id = raw.case.id;
            let anchor = layout::Anchor::read(&dir.join(id))?;
            for (position, arm) in order.arms(i).into_iter().enumerate() {
                let scene = if arm.packed() { packed } else { raw };
                writeln!(
                    schedule,
                    "{},{i},{id},{},{},{position}",
                    order.tag(),
                    arm as u8,
                    arm.tag()
                )?;
                schedule.flush()?;
                let frame = prepare(scene, c, arm, false)?;
                if calibrate {
                    bench::calibrate_rework(
                        mode,
                        &format!("{}/calibrate", arm.tag()),
                        id,
                        &frame,
                        g,
                        &mut out,
                    )?;
                    let vertices = frame.submitted_vertices(&g.queue)?;
                    println!("R6 {} {id} calibration_vertices={vertices:?}", arm.tag());
                } else {
                    bench::run_rework(mode, arm.tag(), phases, id, &frame, g, &mut out)?;
                }
                let stem = csv
                    .file_stem()
                    .and_then(|x| x.to_str())
                    .ok_or("invalid R6 sample filename")?;
                let evidence = dir.join(id).join(format!("{stem}-{}", arm.tag()));
                anchor.check_frame(&g.queue, &frame, arm, &evidence)?;
                println!("R6 {} {id} actual_layout=exact", arm.tag());
                out.flush()?;
            }
            Ok(())
        },
    )?;
    println!(
        "run end r6_sampling=complete order={} calibration={calibrate} manual=not_reviewed",
        order.tag()
    );
    Ok(())
}

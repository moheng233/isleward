//! R1×R5 CLI, compiled only after its explicit registration. No N main changes.

mod audit;
mod perf;
mod schedule;

use super::visit_frozen;
use crate::{
    fixture,
    r5::{Fixture, Result, plan},
};
use bootstarp_render::{OffscreenDevice, scene::RigidPose};
use glam::{DQuat, DVec3};
use schedule::Order;
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
};
use voxel_render::gpu::{
    e2_m1::Engine,
    e2_resolve::{
        Camera, Renderer,
        r5::runner::{
            Probe,
            cross::{Arm, Program, probe_r1_sticky},
        },
    },
};

pub enum Command {
    Smoke(PathBuf),
    Audit {
        dir: PathBuf,
        selector: Option<String>,
        slow: bool,
    },
    Bench {
        dir: PathBuf,
        audited: PathBuf,
        method: perf::Method,
        order: Order,
    },
}

impl Command {
    pub fn parse(args: &[&str]) -> Result<Option<Self>> {
        if args.first().is_none_or(|s| !s.starts_with("r5-r1-cross-")) {
            return Ok(None);
        }
        Ok(Some(match args {
            ["r5-r1-cross-smoke", dir] => Self::Smoke((*dir).into()),
            [command @ ("r5-r1-cross-audit" | "r5-r1-cross-slow"), dir, rest @ ..] if rest.len() <= 1 => Self::Audit {
                dir: (*dir).into(), selector: rest.first().map(|s| (*s).to_string()), slow: *command == "r5-r1-cross-slow",
            },
            [command @ ("r5-r1-cross-timed" | "r5-r1-cross-throughput" | "r5-r1-cross-calibrate" | "r5-r1-cross-calibrate-queryless"), direction, dir, audit] => Self::Bench {
                dir: (*dir).into(), audited: (*audit).into(), order: Order::parse(direction)?, method: perf::Method::parse(command)?,
            },
            _ => return Err("R5 cross usage: r5-r1-cross-smoke DIR | r5-r1-cross-{audit,slow} DIR [CASE] | r5-r1-cross-{calibrate,calibrate-queryless,timed,throughput} asc|desc DIR STATIC-REFERENCE.csv".into()),
        }))
    }

    pub fn timed(&self) -> bool {
        matches!(self, Self::Bench { method, .. } if method.timestamp())
    }
}

fn file(dir: &Path, name: &str) -> Result<BufWriter<File>> {
    Ok(BufWriter::new(
        File::options()
            .create_new(true)
            .write(true)
            .open(dir.join(name))?,
    ))
}

pub fn run(g: &OffscreenDevice, e: &Engine, r: &Renderer, cmd: Command) -> Result<()> {
    let p = Program::new(r)?;
    match cmd {
        Command::Smoke(dir) => {
            fs::create_dir(&dir)?;
            smoke(g, e, r, &p, &dir)?;
        }
        Command::Audit {
            dir,
            selector,
            slow,
        } => {
            fs::create_dir(&dir)?;
            let f = fixture::load()?;
            verify_cases(&f)?;
            let mut refs = file(
                &dir,
                if slow {
                    "slow-reference.csv"
                } else {
                    "static-reference.csv"
                },
            )?;
            let mut diag = file(&dir, "correctness.log")?;
            writeln!(refs, "{}", audit::HEADER)?;
            let done = visit_frozen(
                g,
                e,
                r,
                &f,
                selector.as_deref(),
                false,
                |id, camera, inputs| {
                    let (step, _) = crate::audit::slow_step(id, camera);
                    for i in 0..if slow { 17 } else { 1 } {
                        let c = Camera {
                            eye: camera.eye + f64::from(i) * step,
                            ..camera
                        };
                        let key = if slow {
                            format!("{id}-slow-{i:02}")
                        } else {
                            id.to_owned()
                        };
                        audit::case(
                            g,
                            r,
                            &p,
                            c,
                            inputs,
                            &key,
                            Order::Asc.arms(id)?,
                            None,
                            !slow,
                            &mut refs,
                            &mut diag,
                        )?;
                    }
                    Ok(())
                },
            )?;
            if done
                != if selector.is_some() {
                    1
                } else {
                    schedule::CASES.len()
                }
            {
                return Err("R5 cross frozen audit is incomplete".into());
            }
            writeln!(
                diag,
                "completed,fixtures={done},frames_per_fixture={},arms=4,old_paths=2",
                if slow { 17 } else { 1 }
            )?;
            refs.flush()?;
            diag.flush()?;
        }
        Command::Bench {
            dir,
            audited,
            method,
            order,
        } => {
            let f = fixture::load()?;
            verify_cases(&f)?;
            let references = perf::References::load(&audited)?;
            fs::create_dir(&dir)?;
            let mut out = perf::Output::new(&dir, method, order, &audited)?;
            let select = method.calibration().then_some(schedule::CALIBRATION);
            let done = visit_frozen(g, e, r, &f, select, order.reversed(), |id, c, inputs| {
                for (pos, arm) in order.arms(id)?.into_iter().enumerate() {
                    perf::one(
                        g,
                        &p,
                        c,
                        &inputs,
                        id,
                        pos,
                        arm,
                        references.get(id, arm)?,
                        method,
                        order,
                        &mut out,
                    )?;
                }
                Ok(())
            })?;
            if done
                != if method.calibration() {
                    1
                } else {
                    schedule::CASES.len()
                }
            {
                return Err("R5 cross sample fixture count".into());
            }
            out.finish(done)?;
        }
    }
    Ok(())
}

fn verify_cases(f: &fixture::Fixture) -> Result<()> {
    if f.cases.iter().map(|c| c.id).ne(schedule::CASES) {
        return Err("R5 cross frozen fixture order drift".into());
    }
    Ok(())
}

fn make_pose(x: f64, z: f64) -> Result<RigidPose> {
    RigidPose::new(DVec3::new(x, 0.0, z), DQuat::IDENTITY)
        .map_err(|e| format!("R5 cross probe pose: {e:?}").into())
}

fn smoke(g: &OffscreenDevice, e: &Engine, r: &Renderer, p: &Program<'_>, dir: &Path) -> Result<()> {
    // Actual old and new draws of two small independently versioned assets.
    let f = Fixture::independent(plan::Plan::new(
        2,
        plan::AssetMode::IndependentSmall,
        plan::Arrangement::Grid,
    )?)?;
    let a = f.assets[0].install(e, r, 11)?;
    let b = f.assets[1].install(e, r, 12)?;
    let c = Camera {
        eye: DVec3::ZERO,
        forward: DVec3::Z,
        up: DVec3::Y,
        near: 0.025,
        far: 16.0,
        fov_y: 60.0_f64.to_radians(),
        width: 17,
        height: 19,
    };
    let mut refs = file(dir, "smoke-reference.csv")?;
    let mut log = file(dir, "smoke.log")?;
    writeln!(refs, "{}", audit::HEADER)?;
    let near0 = make_pose(-0.7, 4.0)?;
    let near1 = make_pose(0.7, 4.5)?;
    let far = make_pose(64.0, 4.0)?;
    let mut good = None;
    for (key, poses, empty) in [
        ("odd-both", [near0, near1], [false, false]),
        ("odd-empty-start", [far, near1], [true, false]),
        ("odd-empty-end", [near0, far], [false, true]),
        ("odd-all-sky", [far, far], [true, true]),
    ] {
        let x = [a.instance(0, poses[0], 1), b.instance(1, poses[1], 1)];
        audit::case(
            g,
            r,
            p,
            c,
            x,
            key,
            Arm::ALL,
            Some(empty),
            true,
            &mut refs,
            &mut log,
        )?;
        if key == "odd-both" {
            good = Some(x);
        }
    }
    let good = good.ok_or("R5 cross missing smoke input")?;
    for arm in Arm::ALL {
        let opts = voxel_render::gpu::e2_resolve::r5::runner::Options {
            probe: Some(Probe {
                ordinal_capacity: Some(1),
                ..Probe::default()
            }),
            ..crate::r5::audit::options(1, arm.mode(), true)
        };
        let rejected = p
            .prepare(c, &good, arm, opts)?
            .probe_rejected_cull(&g.queue)?;
        writeln!(
            log,
            "cull_fault,{},all_present_commands_zero=true,{rejected:?}",
            arm.tag()
        )?;
        let before = crate::r5::audit::options(1, arm.mode(), true);
        let rejected = p.prepare(
            c,
            &good,
            arm,
            voxel_render::gpu::e2_resolve::r5::runner::Options {
                budget: 1,
                ..before
            },
        );
        if rejected.is_ok() {
            return Err("R5 cross accepted impossible resource budget".into());
        }
        writeln!(
            log,
            "budget_fault,{},rejected_before_submit=true",
            arm.tag()
        )?;
        log.flush()?;
    }
    let [overflow, success] = probe_r1_sticky(&g.device, &g.queue)?;
    writeln!(
        log,
        "r1_triangle_fault,first={overflow:?},last={success:?},batch_rejected=true"
    )?;
    for arm in [Arm::FixedPixel, Arm::SparsePixel] {
        let opts = voxel_render::gpu::e2_resolve::r5::runner::Options {
            probe: Some(Probe {
                job_capacity: Some(0),
                ..Probe::default()
            }),
            ..crate::r5::audit::options(1, arm.mode(), true)
        };
        let ([first, last], status) = p
            .prepare(c, &good, arm, opts)?
            .probe_rejected_class(&g.queue)?;
        writeln!(
            log,
            "r5_class_fault,{},first={first},last={last},health={status:?},batch_rejected=true",
            arm.tag()
        )?;
    }
    log.flush()?;
    Ok(())
}

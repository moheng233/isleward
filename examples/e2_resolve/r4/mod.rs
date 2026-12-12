//! R4 GPU fixtures. Every summary starts at real GPU Gather, never a CPU image.

pub mod audit;
pub(crate) mod frozen;
pub(crate) mod golden;
mod mixed;
pub mod tape;
pub mod transaction;
mod update;

use bootstarp_render::scene::RigidPose;
use glam::{DQuat, DVec3};
use std::{fmt::Display, path::Path, sync::Arc, time::Instant};
use voxel::{ModelVersion, VoxelModel};
use voxel_render::gpu::{
    e2_m1::{EditOptions, EditRecord, Engine, MaterialMode, Resident, Snapshot, StoreConfig},
    e2_resolve::{Expansion, Frame, Renderer},
};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub(crate) fn require(ok: bool, what: impl Display) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(format!("R4 fixture: {what}").into())
    }
}

pub struct Gpu<'a> {
    pub queue: &'a wgpu::Queue,
    pub raw: &'a Engine,
    pub packed: &'a Engine,
    pub renderer: &'a Renderer,
}

#[derive(Clone, Copy)]
pub(crate) enum Arm {
    B,
    Fast,
}

pub(crate) const EMPTY_STORE: StoreConfig = StoreConfig {
    logical: 1,
    slots: 1,
    blocks: 1,
};

pub(crate) fn load(
    engine: &Engine,
    source: Arc<ModelVersion>,
    config: StoreConfig,
) -> Result<Resident> {
    Ok(Resident::load(engine, source, tape::TREE, config, tape::CLASSES)?.0)
}

pub(crate) fn pose() -> Result<RigidPose> {
    RigidPose::new(DVec3::ZERO, DQuat::IDENTITY)
        .map_err(|e| format!("R4 identity pose failed: {e:?}").into())
}

pub(crate) fn publish(
    engine: &Engine,
    resident: &mut Resident,
    target: Arc<ModelVersion>,
) -> Result<EditRecord> {
    resident
        .edit(
            engine,
            target,
            EditOptions {
                ready: Instant::now(),
                stamps: None,
                audit: true,
            },
        )?
        .ok_or_else(|| "R4 expected an actual M1 publication submission".into())
}

pub(crate) struct Scene<'a> {
    pub entity: &'a Resident,
    pub empty: &'a Resident,
    pub snapshot: &'a Snapshot,
    pub empty_snapshot: &'a Snapshot,
}

impl<'a> Scene<'a> {
    pub fn new(
        entity: &'a Resident,
        snapshot: &'a Snapshot,
        empty: &'a Resident,
        empty_snapshot: &'a Snapshot,
    ) -> Self {
        Self {
            entity,
            empty,
            snapshot,
            empty_snapshot,
        }
    }

    pub fn frame<'b>(
        &'b self,
        renderer: &'b Renderer,
        arm: Arm,
        view: tape::View,
        diagnostic: bool,
    ) -> Result<Frame<'b>> {
        let a = renderer.edges(self.entity, self.snapshot)?;
        let b = renderer.edges(self.empty, self.empty_snapshot)?;
        let c = view.camera();
        let res = [self.entity, self.empty];
        let pose = [pose()?; 2];
        let edges = [&a, &b];
        Ok(match arm {
            Arm::B => renderer.prepare(c, res, pose, edges, Expansion::B, diagnostic)?,
            Arm::Fast => renderer.prepare_r4(c, res, pose, edges, diagnostic)?,
        })
    }
}

pub(crate) fn capture(
    gpu: &Gpu<'_>,
    scene: &Scene<'_>,
    arm: Arm,
    view: tape::View,
    diagnostic: bool,
) -> Result<audit::Capture> {
    let frame = scene.frame(gpu.renderer, arm, view, diagnostic)?;
    let mut enc = gpu.packed.encoder("R4 real B visibility and Resolve");
    frame.encode_joint(&mut enc);
    gpu.packed.run(enc)?;
    Ok(audit::Capture {
        list: frame.draw_list(gpu.queue)?,
        image: frame.read(gpu.queue)?,
    })
}

#[derive(Debug)]
pub struct Stage {
    pub phase: tape::Phase,
    pub revision: u64,
    pub color_only_cells: usize,
    pub published: audit::Published,
    pub bottom: audit::Pixels,
    pub ramp: audit::Pixels,
    pub dirty: Option<EditWork>,
}

#[derive(Debug)]
pub struct EditWork {
    pub dirty_bricks: usize,
    pub dispatched_chunks: usize,
    pub rebuilt_node16: usize,
    pub scatter_dispatches: usize,
    pub mesh_scratch_bytes: u64,
}

#[derive(Debug)]
pub struct Report {
    pub stages: Vec<Stage>,
    pub old_frames: Vec<transaction::OldFrameEvidence>,
    pub rollback: Vec<transaction::RollbackEvidence>,
}

/// Real GPU readback, including two already-encoded old frames.
fn verify(gpu: &Gpu<'_>) -> Result<Report> {
    transaction::mode_rejections(gpu)?;
    println!("r4 mode edit_both_directions=pass resolve_both_entities=pass");
    let (stages, old_frames) = transaction::recolors(gpu)?;
    let rollback = transaction::rollbacks(gpu)?;
    Ok(Report {
        stages,
        old_frames,
        rollback,
    })
}

fn smoke(
    g: &bootstarp_render::OffscreenDevice,
    raw: &Engine,
    packed: &Engine,
    r: &Renderer,
) -> Result<()> {
    let report = verify(&Gpu {
        queue: &g.queue,
        raw,
        packed,
        renderer: r,
    })?;
    for s in report.stages {
        println!(
            "r4 phase={:?} revision={} color_only_cells={} published={:?} bottom={:?} ramp={:?}",
            s.phase, s.revision, s.color_only_cells, s.published, s.bottom, s.ramp
        );
        if let Some(w) = s.dirty {
            println!(
                "r4 edit bricks={} chunks={} node16={} scatter={} mesh_scratch_bytes={}",
                w.dirty_bricks,
                w.dispatched_chunks,
                w.rebuilt_node16,
                w.scatter_dispatches,
                w.mesh_scratch_bytes
            );
        }
    }
    for s in report.old_frames {
        println!(
            "r4 old {:?}->{:?} revision={}->{} callback_observed_after_edit_submit={} H_minus_one_frame={} old_panel_route_path={:?} new_panel_route_path={:?}",
            s.from,
            s.to,
            s.old_revision,
            s.new_revision,
            s.old_completed_observed_after_edit_submit,
            s.delayed_submit_at_frame,
            s.old_panel_routes,
            s.new_panel_routes
        );
    }
    for s in report.rollback {
        println!(
            "r4 rollback={} live_revision={} rejected_target={} scatter={} mesh_scratch_bytes={} reused_panel_word={:?}",
            s.case,
            s.live_revision,
            s.rejected_target,
            s.scatter_dispatches,
            s.mesh_scratch_bytes,
            s.reused_panel_word
        );
    }
    println!("run end r4_synthetic=pass");
    Ok(())
}

#[derive(Clone, Copy)]
pub(super) enum Command<'a> {
    Smoke,
    Extra(Extra<'a>),
    Audit {
        out: &'a Path,
        only: Option<&'a str>,
        slow: bool,
    },
    Time {
        csv: &'a Path,
        desc: bool,
        mode: crate::bench::ReworkMode,
        calibrate: bool,
    },
}

#[derive(Clone, Copy)]
pub(super) enum Extra<'a> {
    MixedAudit,
    MixedTime {
        csv: &'a Path,
        desc: bool,
        mode: crate::bench::ReworkMode,
    },
    Update {
        out: &'a Path,
        desc: bool,
        mode: update::Mode,
    },
}

impl<'a> Command<'a> {
    pub(super) fn parse(args: &[&'a str]) -> Result<Option<Self>> {
        use crate::bench::ReworkMode;
        let cmd = match *args {
            ["r4-smoke"] => Self::Smoke,
            ["r4-mixed-audit"] => Self::Extra(Extra::MixedAudit),
            [
                kind @ ("r4-mixed-timed" | "r4-mixed-throughput"),
                order @ ("asc" | "desc"),
                csv,
            ] => Self::Extra(Extra::MixedTime {
                csv: Path::new(csv),
                desc: order == "desc",
                mode: if kind == "r4-mixed-timed" {
                    ReworkMode::Timed
                } else {
                    ReworkMode::Queryless
                },
            }),
            [
                kind @ ("r4-update-audit"
                | "r4-update-boot"
                | "r4-update-timed"
                | "r4-update-queryless"),
                order @ ("asc" | "desc"),
                dir,
            ] => Self::Extra(Extra::Update {
                out: Path::new(dir),
                desc: order == "desc",
                mode: match kind {
                    "r4-update-audit" => update::Mode::Audit,
                    "r4-update-boot" => update::Mode::Boot,
                    "r4-update-timed" => update::Mode::Device,
                    _ => update::Mode::Queryless,
                },
            }),
            [kind @ ("r4-audit" | "r4-slow"), dir, ref tail @ ..] if tail.len() <= 1 => {
                Self::Audit {
                    out: Path::new(dir),
                    only: tail.first().copied(),
                    slow: kind == "r4-slow",
                }
            }
            [
                kind @ ("r4-timed" | "r4-throughput" | "r4-calibrate" | "r4-calibrate-queryless"),
                order @ ("asc" | "desc"),
                csv,
            ] => Self::Time {
                csv: Path::new(csv),
                desc: order == "desc",
                mode: if matches!(kind, "r4-timed" | "r4-calibrate") {
                    ReworkMode::Timed
                } else {
                    ReworkMode::Queryless
                },
                calibrate: kind.starts_with("r4-calibrate"),
            },
            [kind, ..] if kind.starts_with("r4-") => {
                return Err(format!(
                    "{} | r4-mixed-audit | r4-mixed-timed|r4-mixed-throughput <asc|desc> <csv> | r4-update-audit|r4-update-boot|r4-update-timed|r4-update-queryless <asc|desc> <dir>",
                    crate::USAGE
                ).into());
            }
            _ => return Ok(None),
        };
        Ok(Some(cmd))
    }

    pub(super) fn timed(self) -> bool {
        matches!(
            self,
            Self::Time {
                mode: crate::bench::ReworkMode::Timed,
                ..
            } | Self::Extra(Extra::MixedTime {
                mode: crate::bench::ReworkMode::Timed,
                ..
            }) | Self::Extra(Extra::Update {
                mode: update::Mode::Device,
                ..
            })
        )
    }
}

pub(super) fn run(
    g: &bootstarp_render::OffscreenDevice,
    raw: &Engine,
    r: &Renderer,
    cmd: Command<'_>,
) -> Result<()> {
    let packed = Engine::new_with_material_mode(&g.device, &g.queue, MaterialMode::Summary)?;
    match cmd {
        Command::Smoke => smoke(g, raw, &packed, r),
        Command::Extra(Extra::MixedAudit) => mixed::audit(g, [raw, &packed], r),
        Command::Extra(Extra::MixedTime { csv, desc, mode }) => {
            mixed::time(g, [raw, &packed], r, csv, desc, mode)
        }
        Command::Extra(Extra::Update { out, desc, mode }) => {
            update::run(g, [raw, &packed], r, out, desc, mode)
        }
        _ => frozen::run(g, [raw, &packed], r, cmd),
    }
}

pub(crate) fn empty(engine: &Engine) -> Result<(Resident, Snapshot)> {
    let resident = load(engine, VoxelModel::empty().snapshot(), EMPTY_STORE)?;
    let snap = resident.snapshot(engine)?;
    require(
        snap.slots.is_empty(),
        "second entity unexpectedly has geometry",
    )?;
    Ok((resident, snap))
}

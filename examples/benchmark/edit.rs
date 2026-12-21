mod hud;
mod report;

use super::Options;
use glam::{DVec3, IVec3};
use isleward::{
    logic::{EditCommand, LogicWorld, Pose, SpatialSnapshot},
    placement::Action,
    scenes::{MATERIALS, yard},
};
use isleward_bench::{Harness, Result, Workload};
use isleward_render::{
    Camera, OverlayFrame, Publication, RenderScene, RenderView, SceneStats, ViewTiming,
    preview::VoxelPreview,
};
use voxel::Symbol;

pub(super) const WARMUP: usize = 30;
const STILL: usize = 60;
const MOTION: usize = 120;
const EDIT: usize = 120;
pub(super) const ROUND: usize = STILL + MOTION + EDIT;
const HOME: DVec3 = DVec3::new(0.3, -3.75, 1.62);
const TARGET: DVec3 = DVec3::new(0., 0.375, 0.5);

struct Replay {
    world: LogicWorld,
    state: SpatialSnapshot,
    camera: Camera,
    scene: RenderScene,
    view: RenderView,
    overlay: hud::Overlay,
    previous: SceneStats,
}

struct Counters {
    phase: &'static str,
    revision: u64,
    chunks: u64,
    upload: u64,
    waits: u64,
}

pub(super) fn run(harness: &Harness, options: &Options) -> Result<()> {
    let gpu = &harness.gpu;
    let mut world = LogicWorld::default();
    let id = world.spawn(yard::yard(), Pose::IDENTITY)?;
    let state = world.snapshot(id).ok_or("missing edit target")?;
    let mut camera = Camera::new(HOME);
    camera.resize(options.width, options.height);
    aim(&mut camera, 0);
    let materials = MATERIALS.map(|(material, _)| material);
    let mut replay = Replay {
        world,
        state,
        camera,
        scene: RenderScene::with_materials(&gpu.device, &gpu.queue, &materials)?,
        view: options.view(&gpu.device),
        overlay: hud::Overlay::new(),
        previous: SceneStats::default(),
    };
    bootstarp_render::profile_plot!("Benchmark expected draws", options.plan.draws());
    let result = harness.run(options.plan, &mut replay, |replay, run| {
        report::print(options, &gpu.adapter_info, run, &replay.previous)
    });
    replay.view.finish_profile(&gpu.device, &gpu.queue);
    replay.scene.finish_profile();
    result
}

fn aim(camera: &mut Camera, phase: usize) {
    let (position, target) = match phase {
        0 => (HOME, DVec3::new(0.03, 0.3, 0.)),
        p if (STILL..STILL + MOTION).contains(&p) => {
            let angle = std::f64::consts::TAU * (p - STILL) as f64 / MOTION as f64;
            let (s, c) = angle.sin_cos();
            (DVec3::new(4. * s, -4. * c, 1.62 + s), TARGET)
        }
        p if p == STILL + MOTION => (HOME, TARGET),
        _ => return,
    };
    camera.position = position;
    camera.look_at(target);
}

fn order(phase: usize) -> Option<(Action, i32)> {
    match phase.checked_sub(STILL + MOTION)? {
        1 => Some((Action::Place, 8)),
        40 => Some((Action::Dismantle, 8)),
        50 => Some((Action::Destroy, 2)),
        _ => None,
    }
}

impl Workload for Replay {
    type Counters = Counters;

    fn ready(&mut self) -> Result<()> {
        self.previous = self.scene.stats();
        if self.scene.published_revision(self.state.id) != Some(1) || self.previous.faults != 0 {
            return Err("预热后编辑场景版本或编译状态错误".into());
        }
        Ok(())
    }

    fn advance(&mut self, frame: usize) -> Result<()> {
        bootstarp_render::profile_zone!("Benchmark.Authority");
        let phase = frame % ROUND;
        let tick = frame as u64 + 1;
        aim(&mut self.camera, phase);
        let edits = order(phase);
        let command = edits.map(|(action, half)| EditCommand {
            target: self.state.id,
            action,
            material: Symbol::cube(31),
            cells: (0..8)
                .flat_map(|z| {
                    (2..4).flat_map(move |y| (-half..half).map(move |x| IVec3::new(x, y, z)))
                })
                .collect(),
        });
        self.world.advance_before(tick)?;
        let mut report = self.world.step_commands(command.map(Into::into))?;
        if let Some((action, half)) = edits {
            let accepted = report.accepted.pop().ok_or("missing edit receipt")??.count;
            if accepted != half as usize * 32 {
                return Err(format!("第 {tick} 刻 {action:?} 实际接受 {accepted} 格").into());
            }
            bootstarp_render::profile_plot!("Benchmark accepted cells", accepted);
        }
        self.state = self
            .world
            .snapshot(self.state.id)
            .ok_or("missing edit target")?;
        Ok(())
    }

    fn submit(
        &mut self,
        output: &wgpu::TextureView,
        timing: ViewTiming<'_>,
    ) -> Result<wgpu::SubmissionIndex> {
        let state = &self.state;
        if self.scene.prepare(state.tick, &[state], &self.camera)? != Publication::Current {
            return Err(format!("第 {} 刻编辑未发布", state.tick).into());
        }
        bootstarp_render::profile_plot!("Benchmark authority revision", state.voxels.version());
        bootstarp_render::profile_plot!(
            "Benchmark published revision",
            self.scene.published_revision(state.id).unwrap_or(0)
        );
        bootstarp_render::profile_plot!("Scene geometry bytes", self.scene.stats().geometry_bytes);
        let preview = VoxelPreview {
            pose: state.pose,
            animations: state
                .active()
                .filter_map(|tx| tx.animation(state.tick))
                .collect(),
            ghosts: Vec::new(),
            selection: None,
        };
        let overlays = OverlayFrame {
            previews: &[preview],
            hud: Some(self.overlay.update(&self.camera, state.active().len())),
            ..Default::default()
        };
        Ok(self
            .view
            .submit(&self.scene, &self.camera, output, timing, overlays)?)
    }

    fn verify(&mut self, frame: usize) -> Result<Counters> {
        let phase = frame % ROUND;
        let revision = 1
            + 3 * (frame / ROUND) as u64
            + [31, 70, 110]
                .into_iter()
                .filter(|t| phase >= STILL + MOTION + t)
                .count() as u64;
        let next = self.scene.stats();
        let actual = self.state.voxels.version();
        let published = self.scene.published_revision(self.state.id);
        if actual != revision || published != Some(revision) || next.faults != 0 {
            return Err(format!("第 {} 刻版本或编译错误：预期 {revision}，模型 {actual}，绘制 {published:?}，故障 {}", frame + 1, next.faults).into());
        }
        let previous = std::mem::replace(&mut self.previous, next);
        Ok(Counters {
            phase: if phase < STILL {
                "still"
            } else if phase < STILL + MOTION {
                "orbit"
            } else {
                "edit"
            },
            revision,
            chunks: next.compiled_chunks - previous.compiled_chunks,
            upload: next.input_bytes - previous.input_bytes,
            waits: next.compile_waits - previous.compile_waits,
        })
    }
}

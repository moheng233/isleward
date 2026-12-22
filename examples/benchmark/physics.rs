mod report;
mod script;

use super::Options;
use glam::DVec3;
use isleward::{
    part::{PartId, PartType},
    scenes::{MATERIALS, fittings},
};
use isleward_bench::{Harness, Result, Workload};
use isleward_render::{
    Camera, OverlayFrame, Publication, RenderScene, RenderView, ViewTiming, preview::VoxelPreview,
};
use script::Script;
use std::time::Instant;

pub(super) const WARMUP: usize = 10;
pub(super) const ROUND: usize = script::ROUND;

struct Replay {
    script: Script,
    camera: Camera,
    scene: RenderScene,
    view: RenderView,
}

struct Counters {
    event: &'static str,
    committed: usize,
    entities: usize,
    support: Option<u64>,
    parts: usize,
}

pub(super) fn run(harness: &Harness, options: &Options) -> Result<()> {
    let gpu = &harness.gpu;
    let materials = MATERIALS.map(|(m, _)| m);
    let mesh = fittings::cargo();
    let kind = PartType::native(PartId::Cargo);
    for round in 1..=options.rounds {
        for (deck, velocity) in [
            ("static", DVec3::ZERO),
            ("moving", DVec3::new(0.75, 0.25, 0.)),
        ] {
            let script = Script::new(velocity)?;
            let mut camera = Camera::new(script.states[0].player.ok_or("角色未初始化")?.eye());
            camera.resize(options.width, options.height);
            let mut scene = RenderScene::with_materials(&gpu.device, &gpu.queue, &materials)?;
            scene.register_mesh(&kind, &mesh.vertices, &mesh.indices)?;
            let mut replay = Replay {
                script,
                camera,
                scene,
                view: options.view(&gpu.device),
            };
            let start = Instant::now();
            replay.view.prepare_construction(&replay.scene)?;
            let construction = start.elapsed();
            let result = harness.run(options.plan, &mut replay, |_, run| {
                report::print(options, round, deck, construction, run)
            });
            replay.view.finish_profile(&gpu.device, &gpu.queue);
            replay.scene.finish_profile();
            result?;
        }
    }
    Ok(())
}

impl Replay {
    fn published(&self) -> Result<()> {
        let states = &self.script.states;
        if self.scene.stats().faults != 0
            || self.scene.part_stats().instances
                != states.iter().map(|s| s.parts.len()).sum::<usize>()
        {
            return Err(format!("第 {} 刻场景故障或部件数不符", states[0].tick).into());
        }
        for s in states {
            if self.scene.published_structure(s.id) != Some(s.structure_revision)
                || self.scene.published_revision(s.id) != Some(s.voxels.version())
            {
                return Err(
                    format!("第 {} 刻实体 {} 结构或体素未完整发布", s.tick, s.id.get()).into(),
                );
            }
        }
        Ok(())
    }
}

impl Workload for Replay {
    type Counters = Counters;

    fn ready(&mut self) -> Result<()> {
        self.published()
    }

    fn advance(&mut self, frame: usize) -> Result<()> {
        bootstarp_render::profile_zone!("Benchmark.Authority");
        self.script.advance(frame)
    }

    fn submit(
        &mut self,
        output: &wgpu::TextureView,
        timing: ViewTiming<'_>,
    ) -> Result<wgpu::SubmissionIndex> {
        let states = &self.script.states;
        let deck = &states[0];
        self.camera.position = deck.player.ok_or("缺少角色视点")?.eye();
        self.camera
            .look_at(deck.pose.point(DVec3::new(0.5, 0.375, 0.25)));
        let parents: Vec<_> = states.iter().collect();
        if self.scene.prepare(deck.tick, &parents, &self.camera)? != Publication::Current {
            return Err(format!("第 {} 刻未能同步发布场景", deck.tick).into());
        }
        let previews: Vec<_> = states
            .iter()
            .filter(|s| s.active().len() > 0)
            .map(|s| VoxelPreview {
                pose: s.pose,
                animations: s
                    .active()
                    .filter_map(|order| order.animation(s.tick))
                    .collect(),
                ghosts: vec![],
                selection: None,
            })
            .collect();
        let overlay = OverlayFrame {
            previews: &previews,
            ..Default::default()
        };
        Ok(self
            .view
            .submit(&self.scene, &self.camera, output, timing, overlay)?)
    }

    fn verify(&mut self, frame: usize) -> Result<Counters> {
        self.script.verify(frame)?;
        self.published()?;
        Ok(Counters {
            event: self.script.event,
            committed: self.script.committed,
            entities: self.script.states.len(),
            support: self.script.states[0]
                .player
                .unwrap()
                .support
                .map(|s| s.body),
            parts: self.scene.part_stats().instances,
        })
    }
}

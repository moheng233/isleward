use super::Options;
use bootstarp_render::OffscreenDevice;
use glam::{DQuat, DVec3};
use isleward::{
    logic::{LogicWorld, Pose, SpatialSnapshot, StructureCommand},
    part::{PartId, PartType, Placement},
    placement::Action,
    scenes::forest::{distribute, settle},
};
use isleward_bench::{Harness, Result, Run, Workload, quantiles};
use isleward_render::{
    Camera, Material, PartPageSize, PartStats, PieceEncoding, Publication, RenderScene, RenderView,
    ViewTiming,
};
use std::{sync::Arc, time::Instant};
use voxel::VoxelModel;

pub(super) const WARMUP: usize = 10;
pub(super) const SAMPLES: usize = 10;

#[derive(Clone, Copy)]
struct Variant {
    encoding: PieceEncoding,
    size: PartPageSize,
    lod: bool,
}

impl std::fmt::Display for Variant {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            r#""encoding":"{:?}","page_m":{},"lod":{}"#,
            self.encoding,
            self.size.meters(),
            self.lod
        )
    }
}

fn variants(compare_lod: bool) -> impl Iterator<Item = Variant> {
    use PartPageSize::{M16, M32, M64};
    use PieceEncoding::{Compact, Full};
    let (sizes, pair): (&[_], _) = if compare_lod {
        (&[M16, M32, M64], [(Compact, false), (Compact, true)])
    } else {
        (&[M16], [(Full, false), (Compact, false)])
    };
    sizes.iter().flat_map(move |&size| {
        pair.map(|(encoding, lod)| Variant {
            encoding,
            size,
            lod,
        })
    })
}

struct Trial {
    scene: RenderScene,
    view: RenderView,
    variant: Variant,
}

struct Shot<'a> {
    trial: &'a mut Trial,
    state: &'a SpatialSnapshot,
    camera: &'a Camera,
    phase: &'static str,
    baseline: PartStats,
}

pub(super) fn run(
    harness: &Harness,
    options: &Options,
    count: usize,
    compare_lod: bool,
) -> Result<()> {
    let gpu = &harness.gpu;
    let cold = Instant::now();
    let kind = PartType::native(PartId::Oak);
    let definitions_ns = cold.elapsed().as_nanos();
    let mut world = LogicWorld::default();
    let id = world.spawn(VoxelModel::empty(), Pose::IDENTITY)?;
    let begin = Instant::now();
    let install = distribute(&kind, count)?;
    let first = install.first().ok_or("empty forest")?.clone();
    let start = Instant::now();
    settle(
        &mut world,
        StructureCommand {
            target: id,
            action: Action::Place,
            voxels: vec![],
            remove: vec![],
            install,
        },
    )?;
    let mut state = world.snapshot(id).ok_or("missing forest")?;
    if state.parts.len() != count || state.structure_revision != 1 || state.active().len() != 0 {
        return Err("incomplete batch install".into());
    }
    println!(
        r#"{{"record":"forest","trees":{count},"width":{},"height":{},"backend":"{:?}","aa":"{:?}","ssao":{},"definitions_ns":{definitions_ns},"generate_us":{},"install_us":{}}}"#,
        options.width,
        options.height,
        gpu.adapter_info.backend,
        options.aa,
        options.ssao,
        start.duration_since(begin).as_micros(),
        start.elapsed().as_micros()
    );
    let edits = edit_snapshots(&mut world, &state, &first)?;
    let mut reference: Option<(Vec<u8>, Vec<u8>)> = None;
    bootstarp_render::profile_plot!(
        "Benchmark expected draws",
        variants(compare_lod).count() * (2 * options.plan.draws() + 2 + edits.len())
    );
    for variant in variants(compare_lod) {
        let mut trial = Trial::new(gpu, options, &kind, variant)?;
        state.pose = Pose::IDENTITY;
        let mut camera = Camera::new(DVec3::ZERO);
        camera.resize(options.width, options.height);
        let focus = (first.target.as_dvec3() + DVec3::splat(0.5)) / 8. + DVec3::Z * 2.5;
        camera.position = focus + DVec3::new(1., -10., 5.);
        camera.look_at(focus);
        let start = Instant::now();
        trial.prepare(&state, &camera)?;
        let build_us = start.elapsed().as_micros();
        let p = trial.scene.part_stats();
        let stride = match variant.encoding {
            PieceEncoding::Full => 1616,
            PieceEncoding::Compact => 816,
        };
        if p.instances != count
            || p.meshes != 1
            || p.mesh_levels != 4
            || p.active_bytes != stride * count as u64
            || p.pages as u64 != p.page_uploads
            || p.visible_instances == 0
        {
            return Err(format!("invalid resident forest: {p:?}").into());
        }
        println!(
            r#"{{"record":"resident",{variant},"trees":{count},"mesh_levels":{},"mesh_bytes":{},"instance_bytes":{},"page_uploads":{},"uploaded_bytes":{},"prepare_us":{build_us}}}"#,
            p.mesh_levels, p.mesh_bytes, p.active_bytes, p.page_uploads, p.uploaded_bytes
        );
        trial
            .shot("near", &state, &camera)
            .sample(harness, options)?;
        let pixels = harness.pixels()?;
        trial.scene.set_part_culling(false);
        let check = Instant::now();
        harness.draw_once(&mut trial.shot("unculled", &state, &camera))?;
        let uncull_us = check.elapsed().as_micros();
        if trial.scene.part_stats().visible_instances != count || pixels != harness.pixels()? {
            return Err("page culling changed the resolved view".into());
        }
        trial.scene.set_part_culling(true);
        println!(
            r#"{{"record":"unculled_check",{variant},"wall_us":{uncull_us},"identical":true}}"#
        );
        let motion = Pose {
            translation: DVec3::new(1.0e6, -4., -8.),
            rotation: DQuat::from_rotation_z(0.86),
        };
        state.pose = motion;
        let mut moving = camera.clone();
        moving.position = motion.translation + motion.rotation * camera.position;
        moving.look_at(motion.translation + motion.rotation * focus);
        harness.draw_once(&mut trial.shot("motion", &state, &moving))?;
        let moved = trial.scene.part_stats();
        if moved.uploaded_bytes != p.uploaded_bytes
            || moved.page_uploads != p.page_uploads
            || moved.visible_instances != p.visible_instances
            || moved.lod_instances != p.lod_instances
            || moved.lod_pages != p.lod_pages
        {
            return Err("motion changed visible detail or rewrote instances".into());
        }
        println!(
            r#"{{"record":"motion",{variant},"instances":{},"upload_bytes":0}}"#,
            moved.visible_instances
        );
        state.pose = Pose::IDENTITY;
        let (min, max) = trial.scene.part_bounds(id).ok_or("missing forest bounds")?;
        let center = (min + max) * 0.5;
        let dimensions = max - min;
        let distance = dimensions
            .y
            .max(dimensions.x * options.height as f64 / options.width as f64)
            * 0.85
            + dimensions.z;
        let mut overview = camera.clone();
        overview.position = center + DVec3::new(0., -0.015, 1.) * distance;
        overview.look_at(center);
        trial
            .shot("all", &state, &overview)
            .sample(harness, options)?;
        let all = harness.pixels()?;
        if let Some((near_ref, all_ref)) = reference.take() {
            compare(variant, "near", &pixels, &near_ref)?;
            compare(variant, "all", &all, &all_ref)?;
        } else {
            reference = Some((pixels, all));
        }
        for edit in &edits {
            trial.edit(harness, edit, &camera)?;
        }
        trial.view.finish_profile(&gpu.device, &gpu.queue);
        trial.scene.finish_profile();
    }
    Ok(())
}

struct Edit {
    action: Action,
    snapshot: SpatialSnapshot,
    logic_us: u128,
}

fn edit_snapshots(
    world: &mut LogicWorld,
    state: &SpatialSnapshot,
    first: &Placement,
) -> Result<Vec<Edit>> {
    let key = state
        .parts
        .occupant(first.target)
        .ok_or("missing sample tree")?;
    let mut edits = Vec::new();
    for remove in [true, false] {
        let action = if remove {
            Action::Dismantle
        } else {
            Action::Place
        };
        let start = Instant::now();
        settle(
            world,
            StructureCommand {
                target: state.id,
                action,
                voxels: vec![],
                remove: if remove { vec![key] } else { vec![] },
                install: if remove { vec![] } else { vec![first.clone()] },
            },
        )?;
        let snapshot = world.snapshot(state.id).unwrap();
        let logic_us = start.elapsed().as_micros();
        if snapshot.parts.len() != state.parts.len() - usize::from(remove)
            || !Arc::ptr_eq(&snapshot.voxels, &state.voxels)
            || snapshot.parts.get(key).is_some()
            || snapshot.parts.occupant(first.target).is_some() == remove
        {
            return Err(format!("failed {action:?} on the sample tree").into());
        }
        edits.push(Edit {
            action,
            snapshot,
            logic_us,
        });
    }
    Ok(edits)
}

impl Trial {
    fn new(
        gpu: &OffscreenDevice,
        options: &Options,
        kind: &PartType,
        variant: Variant,
    ) -> Result<Self> {
        let mut scene = RenderScene::with_part_page_size(
            &gpu.device,
            &gpu.queue,
            &[Material::solid(20, [0.19, 0.43, 0.13])],
            variant.size,
        )?;
        scene.set_part_lod(variant.lod);
        scene.register_tree_with_encoding(kind, variant.encoding)?;
        Ok(Self {
            scene,
            view: options.view(&gpu.device),
            variant,
        })
    }

    fn prepare(&mut self, state: &SpatialSnapshot, camera: &Camera) -> Result<()> {
        if self.scene.prepare(state.tick, &[state], camera)? != Publication::Current
            || self.scene.published_structure(state.id) != Some(state.structure_revision)
        {
            return Err("unpublished forest".into());
        }
        Ok(())
    }

    fn shot<'a>(
        &'a mut self,
        phase: &'static str,
        state: &'a SpatialSnapshot,
        camera: &'a Camera,
    ) -> Shot<'a> {
        Shot {
            trial: self,
            state,
            camera,
            phase,
            baseline: PartStats::default(),
        }
    }

    fn edit(&mut self, harness: &Harness, edit: &Edit, camera: &Camera) -> Result<()> {
        let Edit {
            action,
            snapshot,
            logic_us,
        } = edit;
        let before = self.scene.part_stats();
        let cpu = harness
            .draw_once(&mut self.shot("edit", snapshot, camera))?
            .as_nanos();
        let after = self.scene.part_stats();
        let pages = after.page_uploads - before.page_uploads;
        let bytes = after.uploaded_bytes - before.uploaded_bytes;
        if after.instances != snapshot.parts.len()
            || self.scene.stats().compiled_chunks != 0
            || pages > 1
            || (*action == Action::Place && pages != 1)
        {
            return Err(format!("non-local or failed {action:?}: {before:?} -> {after:?}").into());
        }
        println!(
            r#"{{"record":"edit",{},"action":"{action:?}","logic_us":{logic_us},"submit_ns":{cpu},"page_uploads":{pages},"bytes":{bytes},"peak_bytes":{}}}"#,
            self.variant, after.peak_bytes
        );
        Ok(())
    }
}

impl Workload for Shot<'_> {
    type Counters = ();

    fn ready(&mut self) -> Result<()> {
        let p = self.trial.scene.part_stats();
        if self.phase == "all" && p.visible_instances != self.state.parts.len() {
            return Err(format!("overview clipped the forest: {p:?}").into());
        }
        if p.lod_instances.iter().sum::<usize>() != p.visible_instances
            || p.lod_pages.iter().sum::<usize>() != p.visible_pages
            || (!self.trial.variant.lod && p.lod_instances[0] != p.visible_instances)
            || p.triangles
                != p.lod_instances
                    .into_iter()
                    .zip([614, 320, 200, 144])
                    .map(|(n, t)| n as u64 * t)
                    .sum::<u64>()
        {
            return Err(format!("inconsistent level counts: {p:?}").into());
        }
        self.baseline = p;
        Ok(())
    }

    fn advance(&mut self, _: usize) -> Result<()> {
        Ok(())
    }

    fn submit(
        &mut self,
        output: &wgpu::TextureView,
        timing: ViewTiming<'_>,
    ) -> Result<wgpu::SubmissionIndex> {
        self.trial.prepare(self.state, self.camera)?;
        Ok(self.trial.view.submit(
            &self.trial.scene,
            self.camera,
            output,
            timing,
            Default::default(),
        )?)
    }

    fn verify(&mut self, _: usize) -> Result<()> {
        let p = self.baseline;
        let now = self.trial.scene.part_stats();
        if now.page_uploads != p.page_uploads
            || now.uploaded_bytes != p.uploaded_bytes
            || now.lod_instances != p.lod_instances
            || now.lod_pages != p.lod_pages
        {
            return Err(format!("unstable static view: {p:?} -> {now:?}").into());
        }
        Ok(())
    }
}

impl Shot<'_> {
    fn sample(&mut self, harness: &Harness, options: &Options) -> Result<()> {
        harness.run(options.plan, self, |shot, run| {
            shot.print(run, options.jsonl)
        })
    }

    fn print(&self, run: &Run<()>, jsonl: bool) -> Result<()> {
        let p = self.baseline;
        let variant = self.trial.variant;
        let phase = self.phase;
        let count = run.samples.len();
        if let Some(report) = &run.gpu {
            println!(r#"{{"record":"clock",{variant},"phase":"{phase}","timing":{report}}}"#);
            if report.failure.is_some() {
                return Ok(());
            }
        }
        let mut cpu_samples = Vec::with_capacity(count);
        let mut wall_samples = Vec::with_capacity(count);
        for (i, sample) in run.samples.iter().enumerate() {
            let cpu = sample.host.as_nanos() as u64;
            let wall = sample
                .completion
                .ok_or("missing completion fence")?
                .as_nanos() as u64;
            cpu_samples.push(cpu);
            wall_samples.push(wall);
            if jsonl {
                println!(
                    r#"{{"record":"frame",{variant},"phase":"{phase}","index":{i},"cpu_ns":{cpu},"wall_ns":{wall},"gpu_ns":{}}}"#,
                    run.gpu_ns(i)
                        .map_or_else(|| "null".into(), |v| v.to_string())
                );
            }
        }
        let cpu = quantiles(cpu_samples);
        let wall = quantiles(wall_samples);
        let (cpu, wall) = (&cpu[..2], &wall[..2]);
        let timing = if run.gpu.is_some() {
            let ns = (0..count)
                .map(|i| run.gpu_ns(i))
                .collect::<Option<Vec<_>>>()
                .ok_or("missing GPU sample")?;
            format!("{:?}", &quantiles(ns)[..2])
        } else {
            "null".into()
        };
        println!(
            r#"{{"record":"view",{variant},"phase":"{phase}","frames":{count},"instances":{},"draws":{},"lod_instances":{:?},"lod_pages":{:?},"triangles":{},"cpu_ns_p50_p95":{cpu:?},"wall_ns_p50_p95":{wall:?},"gpu_ns_p50_p95":{timing}}}"#,
            p.visible_instances, p.visible_pages, p.lod_instances, p.lod_pages, p.triangles
        );
        Ok(())
    }
}

fn compare(variant: Variant, phase: &str, candidate: &[u8], reference: &[u8]) -> Result<()> {
    let (compact, tail) = candidate.as_chunks::<4>();
    let (full, other_tail) = reference.as_chunks::<4>();
    if !tail.is_empty()
        || !other_tail.is_empty()
        || compact.is_empty()
        || compact.len() != full.len()
    {
        return Err("incompatible forest readback sizes".into());
    }
    let mut total = 0u64;
    let mut changed = 0;
    let mut above_eight = 0;
    for (a, b) in compact.iter().zip(full) {
        let diff = [0, 1, 2].map(|c| a[c].abs_diff(b[c]));
        total += diff.into_iter().map(u64::from).sum::<u64>();
        changed += usize::from(diff.iter().any(|&v| v != 0));
        above_eight += usize::from(diff.iter().any(|&v| v > 8));
    }
    let pixels = compact.len();
    let mae = total as f64 / (3 * pixels) as f64;
    let record = if variant.lod {
        "lod_vs_detail"
    } else {
        "compact_vs_full"
    };
    println!(
        r#"{{"record":"{record}",{variant},"phase":"{phase}","pixels":{pixels},"changed":{changed},"above_eight":{above_eight},"rgb_mae":{mae}}}"#
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_distribution_extends_the_same_forest() {
        let kind = PartType::native(PartId::Oak);
        let signature = |p: Placement| {
            let isleward::part::PartConfig::Tree(c) = p.config else {
                unreachable!()
            };
            (p.target, c)
        };
        let small = distribute(&kind, 100).unwrap();
        let large = distribute(&kind, 1000).unwrap();
        assert_eq!(large.len(), 1000);
        assert!(
            small
                .into_iter()
                .map(signature)
                .eq(large.into_iter().take(100).map(signature))
        );
        assert!(Options::parse(["forest".into(), "0".into()].into_iter()).is_err());
    }
}

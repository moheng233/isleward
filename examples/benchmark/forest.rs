use super::{FORMAT, GpuTiming, OffscreenDevice, Options, Result, stamps, wait};
use glam::{DQuat, DVec3};
use isleward::{
    logic::{LogicWorld, Pose, SpatialSnapshot, StructureCommand},
    part::{PartType, Placement},
    placement::Action,
    workshop::forest::{settle, workload},
};
use isleward_content::Package;
use isleward_render::{
    Camera, Material, PartPageSize, PieceEncoding, Publication, RenderScene, RenderView,
};
use std::{path::Path, sync::Arc, time::Instant};
use voxel::VoxelModel;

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

struct Trial<'a> {
    gpu: &'a OffscreenDevice,
    options: &'a Options,
    texture: &'a wgpu::Texture,
    output: wgpu::TextureView,
    scene: RenderScene,
    view: RenderView,
    variant: Variant,
}

pub(super) fn run(
    gpu: &OffscreenDevice,
    texture: &wgpu::Texture,
    options: &Options,
    count: usize,
) -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("content/isleward/world");
    let package = Package::load("isleward", &root)?;
    let tree = package.tree("OakTree")?;
    let mut world = LogicWorld::default();
    let id = world.spawn(VoxelModel::empty(), Pose::IDENTITY)?;
    let kind = tree.register(&mut world)?;
    let begin = Instant::now();
    let install = workload(tree, &kind, count)?;
    let first = install[0].clone();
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
        r#"{{"record":"forest","trees":{count},"width":{},"height":{},"backend":"{:?}","aa":"{:?}","ssao":{},"generate_us":{},"install_us":{}}}"#,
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
    for variant in variants(options.lod_compare) {
        let mut trial = Trial::new(gpu, texture, options, &kind, variant)?;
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
        trial.sample("near", &state, &camera)?;
        let pixels = trial.pixels()?;
        trial.scene.set_part_culling(false);
        let check = Instant::now();
        trial.render(&state, &camera, None, None)?;
        let uncull_us = check.elapsed().as_micros();
        if trial.scene.part_stats().visible_instances != count || pixels != trial.pixels()? {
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
        trial.render(&state, &moving, None, None)?;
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
        trial.sample("all", &state, &overview)?;
        let all = trial.pixels()?;
        if let Some((near_ref, all_ref)) = reference.take() {
            compare(variant, "near", &pixels, &near_ref)?;
            compare(variant, "all", &all, &all_ref)?;
        } else {
            reference = Some((pixels, all));
        }
        for edit in &edits {
            trial.edit(edit, &camera)?;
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

impl<'a> Trial<'a> {
    fn new(
        gpu: &'a OffscreenDevice,
        texture: &'a wgpu::Texture,
        options: &'a Options,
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
        let mut view = RenderView::new(
            &gpu.device,
            FORMAT,
            options.width,
            options.height,
            options.aa,
        );
        view.view.ao_enabled = options.ssao;
        Ok(Self {
            gpu,
            options,
            texture,
            output: texture.create_view(&Default::default()),
            scene,
            view,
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

    fn render(
        &mut self,
        state: &SpatialSnapshot,
        camera: &Camera,
        clock: Option<&GpuTiming>,
        slot: Option<usize>,
    ) -> Result<[u64; 2]> {
        let start = Instant::now();
        self.prepare(state, camera)?;
        let submission = self.view.submit(
            &self.scene,
            camera,
            &self.output,
            stamps(clock, slot),
            Default::default(),
        )?;
        let cpu = start.elapsed();
        wait(&self.gpu.device, submission)?;
        Ok([cpu.as_nanos() as u64, start.elapsed().as_nanos() as u64])
    }

    fn sample(&mut self, phase: &str, state: &SpatialSnapshot, camera: &Camera) -> Result<()> {
        let count = self.options.rounds * SAMPLES;
        let clock = self
            .options
            .gpu
            .then(|| GpuTiming::new(&self.gpu.device, &self.gpu.adapter_info, count as u64));
        const WARMUP: usize = 10;
        for i in 0..WARMUP {
            self.render(
                state,
                camera,
                clock.as_ref().filter(|_| i + 1 == WARMUP),
                None,
            )?;
        }
        let p = self.scene.part_stats();
        let variant = self.variant;
        if phase == "all" && p.visible_instances != state.parts.len() {
            return Err(format!("overview clipped the forest: {p:?}").into());
        }
        if p.lod_instances.iter().sum::<usize>() != p.visible_instances
            || p.lod_pages.iter().sum::<usize>() != p.visible_pages
            || (!variant.lod && p.lod_instances[0] != p.visible_instances)
            || p.triangles
                != p.lod_instances
                    .into_iter()
                    .zip([614, 320, 200, 144])
                    .map(|(n, t)| n as u64 * t)
                    .sum::<u64>()
        {
            return Err(format!("inconsistent level counts: {p:?}").into());
        }
        let mut samples = Vec::with_capacity(count);
        for i in 0..count {
            samples.push(self.render(state, camera, clock.as_ref(), Some(i))?);
            let now = self.scene.part_stats();
            if now.page_uploads != p.page_uploads
                || now.lod_instances != p.lod_instances
                || now.lod_pages != p.lod_pages
            {
                return Err(format!("unstable static view: {p:?} -> {now:?}").into());
            }
        }
        let gpu = clock.map(|c| c.finish(&self.gpu.device, &self.gpu.queue, count));
        if let Some(report) = &gpu {
            println!(r#"{{"record":"clock",{variant},"phase":"{phase}","timing":{report}}}"#);
            if let Some(reason) = report.failure {
                return Err(reason.into());
            }
        }
        let gpu_ns = |i| gpu.as_ref().and_then(|r| r.frame_ns[i]);
        if self.options.jsonl {
            for (i, [cpu, wall]) in samples.iter().enumerate() {
                println!(
                    r#"{{"record":"frame",{variant},"phase":"{phase}","index":{i},"cpu_ns":{cpu},"wall_ns":{wall},"gpu_ns":{}}}"#,
                    gpu_ns(i).map_or_else(|| "null".into(), |v| v.to_string())
                );
            }
        }
        let cpu = quantiles(samples.iter().map(|t| t[0]));
        let wall = quantiles(samples.iter().map(|t| t[1]));
        let timing = if gpu.is_some() {
            let ns = (0..count)
                .map(gpu_ns)
                .collect::<Option<Vec<_>>>()
                .ok_or("missing GPU sample")?;
            format!("{:?}", quantiles(ns.into_iter()))
        } else {
            "null".into()
        };
        println!(
            r#"{{"record":"view",{variant},"phase":"{phase}","frames":{count},"instances":{},"draws":{},"lod_instances":{:?},"lod_pages":{:?},"triangles":{},"cpu_ns_p50_p95":{cpu:?},"wall_ns_p50_p95":{wall:?},"gpu_ns_p50_p95":{timing}}}"#,
            p.visible_instances, p.visible_pages, p.lod_instances, p.lod_pages, p.triangles
        );
        Ok(())
    }

    fn edit(&mut self, edit: &Edit, camera: &Camera) -> Result<()> {
        let Edit {
            action,
            snapshot,
            logic_us,
        } = edit;
        let before = self.scene.part_stats();
        let [cpu, _] = self.render(snapshot, camera, None, None)?;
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

    fn pixels(&self) -> Result<Vec<u8>> {
        let (d, q) = (&self.gpu.device, &self.gpu.queue);
        let row = self.texture.width() * 4;
        let padded = row.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buffer = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Forest pixel check"),
            size: u64::from(padded) * u64::from(self.texture.height()),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = d.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            self.texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: None,
                },
            },
            self.texture.size(),
        );
        let id = q
            .submit([encoder.finish()])
            .ok_or("forest readback submission failed")?;
        let (tx, rx) = std::sync::mpsc::channel();
        buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        wait(d, id)?;
        rx.recv_timeout(std::time::Duration::from_secs(5))??;
        let data = buffer.slice(..).get_mapped_range()?;
        Ok(data
            .chunks_exact(padded as usize)
            .flat_map(|line| line[..row as usize].iter().copied())
            .collect())
    }
}

fn quantiles(samples: impl Iterator<Item = u64>) -> [u64; 2] {
    let mut sorted: Vec<_> = samples.collect();
    sorted.sort_unstable();
    [50, 95].map(|q| sorted[(sorted.len() * q).div_ceil(100) - 1])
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

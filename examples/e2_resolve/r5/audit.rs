//! Separate B scheduling parity, actual winner counts and ideal-continuous f64.

use super::{Installed, Result};
use crate::{render, truth};
use bootstarp_render::{OffscreenDevice, scene::RigidPose};
use glam::{DQuat, DVec3, IVec3};
use std::{
    collections::{BTreeMap, BTreeSet},
    io::Write,
    path::Path,
};
use voxel::{ModelVersion, VoxelModel};
use voxel_render::{
    gpu::e2_resolve::{
        Camera, Expansion, FrameImage, Primitive, Renderer, decode_map,
        r5::{
            protocol as abi,
            runner::{self, Directory, Frame, Instance, Mode, Options, Program, Published, Stage},
        },
    },
    scene::METERS_PER_VOXEL,
};

pub const SLOT_BUDGET: u64 = 256 << 20;

pub struct Captured {
    pub image: FrameImage,
    pub directory: Directory,
    pub winners: Vec<u64>,
    pub tiles: u32,
    pub active_tile_owners: u32,
    pub jobs: u32,
    pub nonempty_commands: usize,
    pub hottest_bucket: u32,
}

pub fn options(epoch: u64, mode: Mode, diagnostic: bool) -> Options {
    Options {
        epoch,
        mode,
        diagnostic,
        budget: SLOT_BUDGET,
        probe: None,
    }
}

pub fn encoder(g: &OffscreenDevice, label: &str) -> wgpu::CommandEncoder {
    g.device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) })
}

pub fn draw(g: &OffscreenDevice, frame: &Frame<'_, '_, '_>) -> Result<()> {
    let s = frame.record(&g.queue, "R5 isolated audited draw", |x| {
        x.reset_batch()?;
        x.work(Stage::Joint)?;
        x.marker(Stage::Joint, None);
        Ok(())
    })?;
    s.wait(&g.device)?;
    Ok(abi::check_batch_status(
        1,
        &runner::batch_words(&g.queue, &[frame])?,
    )?)
}

fn verify_marker(image: &FrameImage, observed: u32) -> Result<()> {
    let [x, y] = [image.width / 2, image.height / 2];
    if y < 8 || x + 8 >= image.width {
        return Err("R5 audited B marker requires an in-bounds four-point stencil".into());
    }
    let expected = [
        [x, y],
        [x / 2, y / 2],
        [x + x / 2, y + y / 2],
        [x + 8, y - 8],
    ]
    .iter()
    .map(|&[i, j]| image.resolved[(j * image.width + i) as usize])
    .fold(0, |a, b| a ^ b);
    if expected != observed {
        return Err(format!("R5 terminal observation differs from CPU image reference: expected={expected:08x} observed={observed:08x}").into());
    }
    Ok(())
}

pub(super) fn published(g: &OffscreenDevice, frame: &Published) -> Result<FrameImage> {
    let image = frame.read(&g.queue)?;
    verify_marker(&image, frame.observed_marker())?;
    Ok(image)
}

fn captured(g: &OffscreenDevice, frame: &Frame<'_, '_, '_>) -> Result<FrameImage> {
    let image = frame.read_image(&g.queue)?;
    verify_marker(&image, frame.read_marker(&g.queue)?)?;
    Ok(image)
}

fn hash(image: &FrameImage) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for value in image
        .vis
        .iter()
        .chain(&image.depth)
        .chain(&image.resolved)
        .copied()
        .chain(image.source.iter().flatten().flatten().map(|&v| v as u32))
    {
        for byte in value.to_le_bytes() {
            h = (h ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

pub(super) fn equal_images(
    what: &str,
    a: &FrameImage,
    b: &FrameImage,
    source: bool,
    report: &mut dyn Write,
) -> Result<()> {
    let same = a.width == b.width
        && a.height == b.height
        && a.vis == b.vis
        && a.depth == b.depth
        && a.resolved == b.resolved
        && (!source || a.source == b.source);
    if same {
        return Ok(());
    }
    let len = a.vis.len().min(b.vis.len());
    let i = (0..len).find(|&i| {
        (a.vis[i], a.depth[i], a.resolved[i]) != (b.vis[i], b.depth[i], b.resolved[i])
            || (source && a.source.as_ref().map(|s| s[i]) != b.source.as_ref().map(|s| s[i]))
    });
    if let Some(i) = i {
        writeln!(
            report,
            "mismatch {what} xy={:?} expected={:08x}/{:08x}/{:08x} {:?} actual={:08x}/{:08x}/{:08x} {:?}",
            [i % a.width as usize, i / a.width as usize],
            a.vis[i],
            a.depth[i],
            a.resolved[i],
            a.source.as_ref().map(|s| s[i]),
            b.vis[i],
            b.depth[i],
            b.resolved[i],
            b.source.as_ref().map(|s| s[i])
        )?;
    }
    report.flush()?;
    Err(format!(
        "R5 non-equivalent full frame {what} len={}/{} first={i:?}",
        a.vis.len(),
        b.vis.len()
    )
    .into())
}

/// Exact GPU scheduling parity, not waiver of legacy B geometric failures.
/// `old_b` additionally replays the original two-entity command chain.
pub fn paired(
    g: &OffscreenDevice,
    p: &Program<'_>,
    legacy: Option<&Renderer>,
    c: Camera,
    inputs: &[Instance<'_>],
    key: &str,
    full_production_check: bool,
    report: &mut dyn Write,
) -> Result<Captured> {
    if legacy.is_some()
        && (inputs.len() != 2 || inputs[0].version().stable_id >= inputs[1].version().stable_id)
    {
        return Err("R5 frozen parity order".into());
    }
    let control = p.prepare(c, inputs, options(1, Mode::FullScan, true))?;
    draw(g, &control)?;
    let expected_dir = control.read_directory(&g.queue)?;
    let expected = captured(g, &control)?;
    let control_bytes = control.allocated_bytes();
    drop(control);
    if let Some(r) = legacy {
        let [a, b] = [inputs[0], inputs[1]];
        let [(ar, ae), (br, be)] = [a.legacy_parts()?, b.legacy_parts()?];
        let old = r.prepare(
            c,
            [ar, br],
            [a.pose(), b.pose()],
            [ae, be],
            Expansion::B,
            true,
        )?;
        render(g, &old)?;
        let list = old.draw_list(&g.queue)?;
        if list.entries != expected_dir.entries
            || expected_dir.ends.ends() != [list.header[1], list.header[9]]
        {
            return Err(format!("R5 changed old B ordinal directory: {key}").into());
        }
        equal_images(
            "old B vs N full-scan",
            &old.read(&g.queue)?,
            &expected,
            true,
            report,
        )?;
    }
    let next = p.prepare(c, inputs, options(2, Mode::PixelCompact, true))?;
    draw(g, &next)?;
    let directory = next.read_directory(&g.queue)?;
    if directory != expected_dir {
        return Err(format!("R5 changed fixed raster stream {key}").into());
    }
    let image = captured(g, &next)?;
    equal_images("N full-scan vs jobs", &expected, &image, true, report)?;
    let stable_hash = hash(&image);
    let class = next.read_class(&g.queue)?;
    let decoded = class.decode(next.plan())?;
    if decoded.ranges != directory.ends {
        return Err("R5 class/draw operand mismatch".into());
    }
    abi::verify_device(
        next.plan(),
        &decoded.ranges,
        &image.vis,
        0,
        &decoded.segments,
        decoded.jobs,
    )?;
    let (winners, tiles, k, hot) = workload(&image, &directory.ends)?;
    let jobs = decoded.jobs.len() as u32;
    let pixels = u64::from(image.width) * u64::from(image.height);
    let foreground = u64::from(jobs);
    if winners.iter().sum::<u64>() != foreground || foreground > pixels {
        return Err("R5 logical traffic disagrees with independently counted V winners".into());
    }
    // Successful-path logical loads, not physical memory transactions:
    // post-class Resolve re-loads V once for every validated job.
    let full_v = pixels * inputs.len() as u64;
    let compact_v = pixels + foreground;
    let nonempty_commands = winners.iter().filter(|&&x| x != 0).count();
    let jobs_bytes = next.allocated_bytes();
    let roster = next.roster().entries();
    for (i, w) in winners.iter().enumerate() {
        writeln!(
            report,
            "owner,{key},{},{},{},{},{},{}",
            i,
            roster[i].stable_id,
            roster[i].geometry.asset_id,
            roster[i].geometry.resident_id,
            directory.draws[i][1],
            w
        )?;
    }
    writeln!(
        report,
        "pair,{key},E={},F={jobs},T={tiles},K={k},nonempty={nonempty_commands},empty={},fixed_vertices={},full_bytes={control_bytes},jobs_bytes={jobs_bytes},V_reads_full={full_v},V_reads_jobs_class={pixels},V_reads_jobs_resolve={foreground},V_reads_jobs_total={compact_v},key_writes={pixels},key_reads={pixels},job_writes={foreground},job_reads={foreground},global_ticket_rmw={jobs},hottest_bucket={hot},digest={stable_hash:016x}",
        inputs.len(),
        inputs.len() - nonempty_commands,
        30 * u64::from(directory.ends.total()),
    )?;
    for _ in 0..2 {
        draw(g, &next)?;
        equal_images(
            "repeated jobs audit",
            &image,
            &captured(g, &next)?,
            true,
            report,
        )?;
    }
    drop(next);
    if full_production_check {
        for mode in [Mode::FullScan, Mode::PixelCompact] {
            let frame = p.prepare(c, inputs, options(3, mode, false))?;
            draw(g, &frame)?;
            equal_images(
                "production vs diagnostic",
                &image,
                &captured(g, &frame)?,
                false,
                report,
            )?;
        }
    }
    Ok(Captured {
        image,
        directory,
        winners,
        tiles,
        active_tile_owners: k,
        jobs,
        nonempty_commands,
        hottest_bucket: hot,
    })
}

fn workload(image: &FrameImage, ranges: &abi::Ranges) -> Result<(Vec<u64>, u32, u32, u32)> {
    let [w, h] = [image.width, image.height];
    let mut winners = vec![0; ranges.ends().len()];
    let mut buckets = vec![0u32; winners.len() * abi::STRIPES as usize];
    let mut tiles = 0;
    let mut distinct = 0;
    for y0 in (0..h).step_by(8) {
        for x0 in (0..w).step_by(8) {
            let mut owners = 0u128;
            for y in y0..(y0 + 8).min(h) {
                for x in x0..(x0 + 8).min(w) {
                    let i = y * w + x;
                    if let Some(owner) = ranges.visible_owner(image.vis[i as usize], i)? {
                        owners |= 1 << owner;
                        winners[owner as usize] += 1;
                        buckets
                            [(tiles % abi::STRIPES) as usize * winners.len() + owner as usize] += 1;
                    }
                }
            }
            tiles += 1;
            distinct += owners.count_ones();
        }
    }
    Ok((
        winners,
        tiles,
        distinct,
        buckets.into_iter().max().unwrap_or(0),
    ))
}

pub struct OwnershipGap {
    xy: [u32; 2],
    ideal: truth::Hit,
    gpu: u32,
}

/// Independent original CPU mesh/shape ray tracer for N sources. Conservative
/// screen AABB bins are only an audit accelerator, not an R5 GPU input.
pub fn f64_scale(
    c: Camera,
    models: &[&ModelVersion],
    poses: &[RigidPose],
    captured: &Captured,
    path: &Path,
    mut ownership: Option<&mut Vec<OwnershipGap>>,
) -> Result<()> {
    if models.len() != poses.len() || models.len() != captured.winners.len() {
        return Err("R5 f64 roster".into());
    }
    const TILE: u32 = 32;
    let [cols, rows] = [c.width.div_ceil(TILE), c.height.div_ceil(TILE)];
    let mut buckets = vec![Vec::<usize>::new(); (cols * rows) as usize];
    let empty = VoxelModel::empty().snapshot();
    let identity = RigidPose::new(DVec3::ZERO, DQuat::IDENTITY)
        .map_err(|err| format!("R5 invalid reference identity pose: {err:?}"))?;
    let scenes = models
        .iter()
        .zip(poses)
        .map(|(&m, &p)| truth::Scene::new([m, empty.as_ref()], &[p, identity]))
        .collect::<Vec<_>>();
    for (i, (&m, &p)) in models.iter().zip(poses).enumerate() {
        let Some(bounds) = m.aabb() else {
            continue;
        };
        let lo = bounds.min.as_dvec3();
        let hi = bounds.max.as_dvec3() + DVec3::ONE;
        let mut mn = [f64::INFINITY; 2];
        let mut mx = [f64::NEG_INFINITY; 2];
        let mut fallback = false;
        for mask in 0..8 {
            let point = DVec3::from_array(std::array::from_fn(|a| {
                if (mask >> a) & 1 == 0 { lo[a] } else { hi[a] }
            }));
            let world = p.transform_point(point * METERS_PER_VOXEL);
            if let Some((x, y, _)) = c.project(world) {
                mn[0] = mn[0].min(x);
                mn[1] = mn[1].min(y);
                mx[0] = mx[0].max(x);
                mx[1] = mx[1].max(y);
            } else {
                fallback = true;
            }
        }
        let (x0, y0, x1, y1) = if fallback {
            (0, 0, cols, rows)
        } else {
            let lo = |v: f64, cap: u32| ((v.floor() - 2.0).max(0.0) as u32 / TILE).min(cap);
            let hi = |v: f64, cap: u32| ((v.ceil() + 2.0).max(0.0) as u32).div_ceil(TILE).min(cap);
            (
                lo(mn[0], cols),
                lo(mn[1], rows),
                hi(mx[0], cols),
                hi(mx[1], rows),
            )
        };
        for y in y0..y1 {
            for x in x0..x1 {
                buckets[(y * cols + x) as usize].push(i);
            }
        }
    }
    let image = &captured.image;
    let source = image.source.as_ref().ok_or("R5 f64 needs audit source")?;
    let mut file = std::io::BufWriter::new(std::fs::File::create(path)?);
    writeln!(
        file,
        "x,y,reason,reference_owner,gpu_owner,reference_t,gpu_t,reference_xyz,gpu_xyz,reference_material,gpu_material"
    )?;
    let mut counts = [0u64; 6];
    let mut both_hit_material_diff = 0;
    for y in 0..c.height {
        for x in 0..c.width {
            let n = (y * c.width + x) as usize;
            let ray = c.ray(x, y);
            let mut hit: Option<truth::Hit> = None;
            for &i in &buckets[((y / TILE) * cols + x / TILE) as usize] {
                if let Some(mut h) = scenes[i].trace(c.eye, ray, c.near, c.far) {
                    h.entity = i as u32;
                    let nearer = hit.is_none_or(|b| {
                        h.meters + 32.0 * f64::EPSILON * h.meters.abs().max(b.meters.abs()).max(1.0)
                            < b.meters
                    });
                    if nearer {
                        hit = Some(h);
                    }
                }
            }
            let owner = captured
                .directory
                .ends
                .visible_owner(image.vis[n], n as u32)?;
            let z = owner.map(|_| c.meters(f64::from(f32::from_bits(image.depth[n]))));
            let xyz = owner.map(|_| IVec3::from_array([source[n][0], source[n][1], source[n][2]]));
            let mat = owner.map(|_| image.resolved[n] as u8);
            if let (Some(h), Some(material)) = (hit, mat) {
                both_hit_material_diff += u64::from(h.material != material);
            }
            let kind = match (hit, owner) {
                (None, None) => 0,
                (None, Some(_)) | (Some(_), None) => 1,
                (Some(h), Some(o)) if h.entity != o => 2,
                (Some(h), Some(_))
                    if (h.meters - z.unwrap()).abs() > 2.0e-5 * h.meters.max(1.0) =>
                {
                    3
                }
                (Some(h), Some(_)) if Some(h.voxel) != xyz => 4,
                (Some(h), Some(_)) if Some(h.material) != mat => 5,
                _ => 0,
            };
            counts[kind] += 1;
            if kind == 2
                && let Some(out) = &mut ownership
            {
                out.push(OwnershipGap {
                    xy: [x, y],
                    ideal: hit.unwrap(),
                    gpu: owner.unwrap(),
                });
            }
            if kind != 0 {
                writeln!(
                    file,
                    "{x},{y},{kind},{:?},{owner:?},{:?},{z:?},{:?},{xyz:?},{:?},{mat:?}",
                    hit.map(|h| h.entity),
                    hit.map(|h| h.meters),
                    hit.map(|h| h.voxel),
                    hit.map(|h| h.material)
                )?;
            }
        }
    }
    file.flush()?;
    println!(
        "R5 independent f64 diagnostic counts exact/coverage/owner/depth/source/material={counts:?},both_hit_material_diff={both_hit_material_diff}"
    );
    Ok(())
}

// World unit normal/distance, view t, local hit, outside-base tangent gaps, B masks.
type Plane = (DVec3, f64, f64, DVec3, Option<DVec3>, u8);

fn plane(c: Camera, xy: [u32; 2], pose: RigidPose, p: Primitive, flags: u8) -> Option<Plane> {
    let quad = p.quad();
    let (origin, normal) = if let Some(q) = quad {
        (q.corners()[0], p.normal()?.as_dvec3())
    } else {
        let [a, b, z] = p.triangle()?;
        (a, (b - a).as_dvec3().cross((z - a).as_dvec3()))
    };
    let world = pose.transform_point(origin.as_dvec3() * METERS_PER_VOXEL);
    let n = (pose.rotation() * normal).try_normalize()?;
    let ray = c.ray(xy[0], xy[1]);
    let t = (world - c.eye).dot(n) / ray.dot(n);
    if !t.is_finite() {
        return None;
    }
    let local = pose.inverse_point(c.eye + ray * t) / METERS_PER_VOXEL;
    let gaps = quad.map(|q| {
        let mut d = DVec3::ZERO;
        let [_, u, v] = q.axes();
        for (axis, span) in [(u, q.width), (v, q.height)] {
            let lo = f64::from(q.source[axis]);
            d[axis] = (lo - local[axis])
                .max(local[axis] - (lo + f64::from(span)))
                .max(0.0);
        }
        d
    });
    Some((n, world.dot(n), t, local, gaps, flags >> 4))
}

struct Isolation {
    pick: Option<([u32; 2], Plane)>,
    depth: u32,
    material: u8,
    ideal: Option<truth::Hit>,
}

/// Replay the distinct owners alone under the same B raster and compare each
/// raw D32/primitive with the original multi-entity winner. A correct hardware
/// tie does not erase a continuous-geometry/material discrepancy.
pub fn ownership_witness(
    g: &OffscreenDevice,
    p: &Program<'_>,
    c: Camera,
    inputs: &[Instance<'_>],
    assets: &[&Installed],
    poses: &[RigidPose],
    actual: &Captured,
    gaps: &[OwnershipGap],
    path: &Path,
) -> Result<()> {
    let owners = gaps
        .iter()
        .flat_map(|h| [h.ideal.entity, h.gpu])
        .collect::<BTreeSet<_>>();
    let empty = VoxelModel::empty().snapshot();
    let mut isolated = BTreeMap::new();
    for owner in owners {
        let i = owner as usize;
        let a = assets[i];
        let f = p.prepare(c, &inputs[i..=i], options(1, Mode::FullScan, true))?;
        draw(g, &f)?;
        let image = captured(g, &f)?;
        let dir = f.read_directory(&g.queue)?;
        let mut h = [0; 16];
        h[1] = dir.ends.total();
        h[9] = dir.ends.total();
        let geom = decode_map([a.config(); 2], [a.snapshot(); 2], &h, &dir.entries)?;
        let (_, edges) = inputs[i].legacy_parts()?;
        let solo = truth::Scene::new(
            [a.model().as_ref(), empty.as_ref()],
            &[poses[i], RigidPose::default()],
        );
        for gap in gaps
            .iter()
            .filter(|h| owner == h.ideal.entity || owner == h.gpu)
        {
            let [x, y] = gap.xy;
            let linear = (y * c.width + x) as usize;
            let vis = image.vis[linear];
            let pick = if vis == abi::SKY {
                None
            } else {
                let ordinal = (vis & abi::ORDINAL_MASK) as usize;
                let hit = *geom
                    .get(ordinal)
                    .ok_or("R5 isolated B witness has invalid ordinal")?;
                let support = plane(c, gap.xy, poses[i], hit, edges.flags_at(hit.address))
                    .ok_or("R5 isolated B witness has no finite support plane")?;
                Some((dir.entries[ordinal], support))
            };
            isolated.insert(
                (owner, gap.xy),
                Isolation {
                    pick,
                    depth: image.depth[linear],
                    material: image.resolved[linear] as u8,
                    ideal: solo.trace(c.eye, c.ray(x, y), c.near, c.far),
                },
            );
        }
    }
    let mut file = std::io::BufWriter::new(std::fs::File::create(path)?);
    writeln!(
        file,
        "x\ty\tideal_slot\tgpu_slot\tverdict\tcombined_d32\tiso_ideal_d32\tiso_gpu_d32\tq46_material_combined\tq46_material_iso_ideal\tq46_material_iso_gpu\tideal_trace_at_ideal\tideal_trace_at_gpu\tiso_ideal_gpu_map_and_plane\tiso_gpu_map_and_plane"
    )?;
    let mut counts = BTreeMap::<&str, usize>::new();
    for gap in gaps {
        let [x, y] = gap.xy;
        let linear = (y * c.width + x) as usize;
        let n = (actual.image.vis[linear] & abi::ORDINAL_MASK) as usize;
        let a = &isolated[&(gap.ideal.entity, gap.xy)];
        let b = &isolated[&(gap.gpu, gap.xy)];
        let d = actual.image.depth[linear];
        let classification = if b
            .pick
            .as_ref()
            .is_none_or(|(entry, _)| *entry != actual.directory.entries[n])
            || b.depth != d
            || b.material != actual.image.resolved[linear] as u8
        {
            "combined-winner-not-isolated-equivalent"
        } else if a.pick.is_none() {
            "ideal-owner-not-raster-covered"
        } else if a.depth > b.depth {
            "closer-isolated-raster-lost"
        } else if a.depth < b.depth {
            "isolated-raster-depth-differs"
        } else if gap.gpu < gap.ideal.entity {
            "equal-d32-fixed-draw-order"
        } else {
            "equal-d32-order-disagreement"
        };
        *counts.entry(classification).or_default() += 1;
        writeln!(
            file,
            "{x}\t{y}\t{}\t{}\t{classification}\t{d:08x}\t{:08x}\t{:08x}\t{}\t{}\t{}\t{:?}\t{:?}\t{:?}\t{:?}",
            gap.ideal.entity,
            gap.gpu,
            a.depth,
            b.depth,
            actual.image.resolved[linear] as u8,
            a.material,
            b.material,
            a.ideal,
            b.ideal,
            a.pick,
            b.pick
        )?;
    }
    file.flush()?;
    println!(
        "r5_ownership_witness pixels={} verdicts={counts:?}",
        gaps.len()
    );
    Ok(())
}

pub fn check_recolor(
    a: &FrameImage,
    b: &FrameImage,
    witnesses: &[(u32, IVec3, u8, u8)],
) -> Result<Vec<u64>> {
    if a.width != b.width || a.height != b.height || a.vis != b.vis || a.depth != b.depth {
        return Err("R5 material-only edit changed visibility/depth".into());
    }
    let av = a
        .source
        .as_ref()
        .ok_or("R5 old material edit missing source")?;
    let bv = b
        .source
        .as_ref()
        .ok_or("R5 new material edit missing source")?;
    let mut hits = vec![0; witnesses.len()];
    for i in 0..a.vis.len() {
        let old = a.resolved[i];
        let new = b.resolved[i];
        let owner = (old >> 16) & 0x3fff;
        let witness = (a.vis[i] != abi::SKY)
            .then(|| {
                witnesses
                    .iter()
                    .position(|&(o, cell, _, _)| o == owner && av[i][..3] == cell.to_array())
            })
            .flatten();
        if let Some(k) = witness {
            let (_, _, old_mat, new_mat) = witnesses[k];
            if old as u8 != old_mat
                || new as u8 != new_mat
                || old & !255 != new & !255
                || av[i][..3] != bv[i][..3]
            {
                return Err(format!(
                    "R5 wrong edit witness owner={owner} pixel={i} packed={old:08x}/{new:08x}"
                )
                .into());
            }
            hits[k] += 1;
        } else if old != new || av[i] != bv[i] {
            return Err(
                format!("R5 edit changed an unselected pixel owner={owner} pixel={i}").into(),
            );
        }
    }
    if hits.contains(&0) {
        return Err(format!("R5 edit witness not actually visible {hits:?}").into());
    }
    Ok(hits)
}

pub fn resident_bytes(a: &Installed) -> Result<u64> {
    let c = a.config();
    let arena_words = 16 + u64::from(c.logical) + 21 * u64::from(c.slots) + 2 * u64::from(c.blocks);
    let edges = (arena_words + 64 * u64::from(c.blocks)).next_multiple_of(4);
    let pool = a.pool();
    Ok(u64::try_from(pool.node)?
        + u64::try_from(pool.brick_header)?
        + pool
            .brick_payload
            .into_iter()
            .map(u64::try_from)
            .collect::<std::result::Result<Vec<_>, _>>()?
            .into_iter()
            .sum::<u64>()
        + 4 * arena_words
        + 256 * u64::from(c.blocks)
        + edges)
}

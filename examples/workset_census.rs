//! E2 Chunk8 普查。主产物为可复跑 CSV，解释见 reports/e2-workset-20261211/REPORT.md。
#[path = "workset_census/camera.rs"]
mod camera;
#[path = "workset_census/geometry.rs"]
mod geometry;
#[allow(dead_code, unused_imports)]
#[path = "../crates/voxel_render/examples/mechanical_replay/workload.rs"]
mod workload;

use camera::{Bytes, Mode, PS, ROUTES, SPEEDS, View};
use geometry::{Census, LEVELS, Level, VOXEL_M};
use glam::{DVec3, IVec3};
use std::error::Error;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;
use voxel::ModelVersion;

pub type Result<T> = std::result::Result<T, Box<dyn Error>>;
const SEED: u32 = 24_301;
const OUTPUT: &str = "reports/e2-workset-20261211";

#[test]
fn workset_invariants() {
    camera::self_checks();
    geometry::self_checks();
}

fn csv(dir: &Path, name: &str, header: &str) -> Result<BufWriter<File>> {
    let mut w = BufWriter::new(File::create(dir.join(name))?);
    writeln!(w, "{header}")?;
    Ok(w)
}

fn nearest_rank<T: Copy>(sorted: &[T], p: usize) -> T {
    sorted[(sorted.len() * p).div_ceil(100) - 1]
}

fn write_census(dir: &Path, count: &Census) -> Result<()> {
    assert_eq!(count.occupied_voxels, 355_311_360);
    assert_eq!(count.sectors, 316);
    assert_eq!(count.occupied_32, 20_742);
    assert_eq!((count.uniform_16, count.mixed_16), (43_044, 72_620));
    assert_eq!((count.uniform_4, count.mixed_4), (4_451_632, 1_513_968));
    let mut w = csv(
        dir,
        "fixture.csv",
        "seed,occupied_voxels,non_full_voxels,sectors,nonempty_32,uniform_16,mixed_16,uniform_4,mixed_4",
    )?;
    writeln!(
        w,
        "{SEED},{},{},{},{},{},{},{},{}",
        count.occupied_voxels,
        count.non_full_voxels,
        count.sectors,
        count.occupied_32,
        count.uniform_16,
        count.mixed_16,
        count.uniform_4,
        count.mixed_4
    )?;
    w.flush()?;
    Ok(())
}

fn write_distances(dir: &Path) -> Result<()> {
    let mut w = csv(
        dir,
        "distances.csv",
        "p,theta_rad,fov_x_deg,near_m,far_m,d1_m,d2_m,d3_m,d4_m,d5_m,h1_m,h2_m,h3_m,h4_m,h5_m",
    )?;
    for p in PS {
        write!(
            w,
            "{p},{:.15},{:.9},{},{}",
            camera::theta(),
            (2.0 * camera::tan_x().atan()).to_degrees(),
            isleward::demo::NEAR_METERS,
            isleward::demo::FAR_METERS
        )?;
        let radii = camera::distances(p);
        for d in &radii[1..] {
            write!(w, ",{d:.9}")?;
        }
        for d in &radii[1..] {
            write!(w, ",{:.9}", d * camera::HYSTERESIS)?;
        }
        writeln!(w)?;
    }
    w.flush()?;
    Ok(())
}

fn write_raw_chunks(
    w: &mut impl Write,
    dataset: &str,
    entity: usize,
    levels: &[Level; LEVELS],
) -> Result<()> {
    for (lod, level) in levels.iter().enumerate() {
        for s in &level.surface {
            let [x, y, z] = s.coord.to_array();
            writeln!(
                w,
                "{dataset},{entity},{lod},{x},{y},{z},{},{},{},{}",
                s.exposed_faces, s.quads, s.transposed_quads, s.template_triangles
            )?;
        }
    }
    Ok(())
}

fn write_stats(w: &mut impl Write, dataset: &str, runs: &[[Level; LEVELS]]) -> Result<()> {
    for lod in 0..LEVELS {
        let mut q = Vec::new();
        let mut t = Vec::new();
        let (mut occupied, mut chunks, mut unmerged, mut tq, mut diff, mut diff_max) =
            (0, 0, 0u64, 0u64, 0, 0);
        for run in runs {
            let l = &run[lod];
            occupied += l.occupied_voxels;
            chunks += l.occupied_chunks;
            for s in &l.surface {
                q.push(s.quads);
                t.push(s.template_triangles);
                unmerged += u64::from(s.exposed_faces);
                tq += u64::from(s.transposed_quads);
                diff += u32::from(s.quads != s.transposed_quads);
                diff_max = diff_max.max(s.quads.abs_diff(s.transposed_quads));
            }
        }
        q.sort_unstable();
        t.sort_unstable();
        let (qt, tt) = (
            q.iter().map(|&x| u64::from(x)).sum::<u64>(),
            t.iter().map(|&x| u64::from(x)).sum::<u64>(),
        );
        write!(
            w,
            "{dataset},{lod},{occupied},{chunks},{},{unmerged},{qt},{tt},{tq},{diff},{diff_max}",
            q.len()
        )?;
        for (v, sum) in [(&q, qt), (&t, tt)] {
            assert!(!v.is_empty());
            for p in [50, 90, 99, 100] {
                write!(w, ",{}", nearest_rank(v, p))?;
            }
            write!(w, ",{:.9}", sum as f64 / v.len() as f64)?;
        }
        writeln!(w)?;
    }
    Ok(())
}

fn top_at(snapshot: &ModelVersion, point: DVec3) -> Option<f64> {
    let xy = (point / VOXEL_M).floor().as_ivec3();
    let b = snapshot.aabb().unwrap();
    (b.min.z..=b.max.z).rev().find_map(|z| {
        (!snapshot.symbol_at(IVec3::new(xy.x, xy.y, z)).is_air())
            .then_some(f64::from(z + 1) * VOXEL_M)
    })
}

fn write_views(dir: &Path, island: &ModelVersion, views: &[View]) -> Result<()> {
    let mut w = csv(
        dir,
        "views.csv",
        "view,eye_x_m,eye_y_m,eye_z_m,target_x_m,target_y_m,target_z_m,forward_x,forward_y,forward_z,yaw_deg,pitch_deg,column_top_m,eye_clearance_m",
    )?;
    for &view in views {
        let f = view.forward();
        write!(w, "{}", view.name)?;
        for x in [view.eye, view.target, f] {
            for y in x.to_array() {
                write!(w, ",{y:.12}")?;
            }
        }
        write!(
            w,
            ",{:.6},{:.6}",
            f.y.atan2(f.x).to_degrees(),
            f.z.asin().to_degrees()
        )?;
        if let Some(z) = top_at(island, view.eye) {
            assert!(z < view.eye.z, "机位在物体内或内部空洞：{}", view.name);
            write!(w, ",{z:.3},{:.3}", view.eye.z - z)?;
        } else {
            write!(w, ",,")?;
        }
        writeln!(w)?;
    }
    w.flush()?;

    let mut w = csv(
        dir,
        "routes.csv",
        "route,view,axis,sign,travel_m,minimum_column_clearance_m",
    )?;
    for route in ROUTES {
        let view = views[route.view];
        let total_fine_voxels = (f64::from(camera::TRAVEL_M) / VOXEL_M) as u32;
        let min_clearance = (0..=total_fine_voxels)
            .filter_map(|i| {
                let mut eye = view.eye;
                eye[route.axis] += route.sign * f64::from(i) * VOXEL_M;
                top_at(island, eye).map(|z| eye.z - z)
            })
            .reduce(f64::min)
            .expect("轨迹须穿过有地表的列");
        assert!(min_clearance > 0.0, "{} 穿过岛体", route.name);
        writeln!(
            w,
            "{},{},{},{:.0},{},{:.3}",
            route.name,
            view.name,
            ["x", "y"][route.axis],
            route.sign,
            camera::TRAVEL_M,
            min_clearance
        )?;
    }
    w.flush()?;
    Ok(())
}

type Residency = [[camera::Group; 4]; PS.len()];

fn write_worksets(dir: &Path, views: &[View], levels: &[Level; LEVELS]) -> Result<Vec<Residency>> {
    let mut w = csv(
        dir,
        "workset.csv",
        "view,p,mode,lod0,lod1,lod2,lod3,lod4,fine,total",
    )?;
    let mut vram = csv(
        dir,
        "memory.csv",
        "view,p,mode,scope,chunks,mesh_bytes,tight_bytes,fixed_plus_mesh256_bytes,fixed_plus_mesh1024_bytes,packed256_bytes,packed1024_bytes",
    )?;
    let mut all = Vec::new();
    for &view in views {
        let rows = camera::residency(view, levels);
        for (i, p) in PS.into_iter().enumerate() {
            let r = &rows[i];
            for lod in 0..LEVELS {
                assert!(r[0].counts[lod] <= r[1].counts[lod]);
                assert!(r[2].counts[lod] <= r[3].counts[lod]);
                assert!(r[2].counts[lod] <= r[0].counts[lod]);
                assert!(r[3].counts[lod] <= r[1].counts[lod]);
            }
            for (mode, group) in Mode::MODES.into_iter().zip(r) {
                let n = group.counts;
                writeln!(
                    w,
                    "{},{p},{},{},{},{},{},{},{},{}",
                    view.name,
                    mode.label(),
                    n[0],
                    n[1],
                    n[2],
                    n[3],
                    n[4],
                    n[0] + n[1],
                    n.iter().sum::<usize>()
                )?;
                for (scope, slice) in [
                    ("lod0", 0..1),
                    ("lod1", 1..2),
                    ("lod2", 2..3),
                    ("lod3", 3..4),
                    ("lod4", 4..5),
                    ("fine", 0..2),
                    ("all", 0..5),
                ] {
                    let mut bytes = Bytes::default();
                    for &b in &group.bytes[slice.clone()] {
                        bytes.add(b);
                    }
                    writeln!(
                        vram,
                        "{},{p},{},{scope},{},{},{},{},{},{},{}",
                        view.name,
                        mode.label(),
                        n[slice].iter().sum::<usize>(),
                        bytes.geom,
                        bytes.raw,
                        bytes.fixed_plus_256,
                        bytes.fixed_plus_1024,
                        bytes.packed_256,
                        bytes.packed_1024
                    )?;
                }
            }
        }
        all.push(rows);
    }
    w.flush()?;
    vram.flush()?;
    Ok(all)
}

fn write_stream(
    dir: &Path,
    views: &[View],
    levels: &[Level; LEVELS],
    residencies: &[Residency],
) -> Result<()> {
    let mut w = csv(
        dir,
        "stream.csv",
        "route,p,speed_mps,mode,sampled_transitions,lod0_p50,lod0_max,lod1_p50,lod1_max,fine_p50,fine_max,fine_mean,over_limit_frames,max_backlog_no_edits,end_backlog_no_edits,max_fine_resident,peak_entry_frame",
    )?;
    let mut raw = csv(
        dir,
        "stream_frames.csv",
        "route,p,speed_mps,mode,frame,lod0_new,lod1_new,lod0_resident,lod1_resident",
    )?;
    for route in ROUTES {
        let view = views[route.view];
        for (p_idx, p) in PS.into_iter().enumerate() {
            for speed in SPEEDS {
                for (mode, hyst) in [(Mode::All, false), (Mode::AllH, true)] {
                    let rows = camera::stream(view, route, speed, p, hyst, levels);
                    let static_initial = residencies[route.view][p_idx][mode as usize].counts;
                    assert_eq!(
                        rows[0].resident,
                        [static_initial[0] as i64, static_initial[1] as i64],
                        "{},p={p},speed={speed},{}",
                        route.name,
                        mode.label()
                    );
                    let mut entry = [Vec::new(), Vec::new(), Vec::new()];
                    let mut sum_fine = 0;
                    let mut over_limit = 0;
                    let (mut backlog, mut max_backlog) = (0usize, 0usize);
                    let (mut max_entry, mut max_resident, mut peak_frame) = (0, 0, 0);
                    for (i, row) in rows.iter().enumerate() {
                        let sum = row.new.iter().sum::<usize>();
                        max_resident = max_resident.max(row.resident.iter().sum::<i64>());
                        if i != 0 {
                            entry[0].push(row.new[0]);
                            entry[1].push(row.new[1]);
                            entry[2].push(sum);
                            sum_fine += sum;
                            over_limit += usize::from(sum > camera::UPLOAD_LIMIT);
                            backlog = (backlog + sum).saturating_sub(camera::UPLOAD_LIMIT);
                            max_backlog = max_backlog.max(backlog);
                            if sum > max_entry {
                                max_entry = sum;
                                peak_frame = i;
                            }
                        }
                        let mode = mode.label();
                        writeln!(
                            raw,
                            "{},{p},{speed},{mode},{i},{},{},{},{}",
                            route.name, row.new[0], row.new[1], row.resident[0], row.resident[1]
                        )?;
                    }
                    write!(
                        w,
                        "{},{p},{speed},{},{}",
                        route.name,
                        mode.label(),
                        rows.len() - 1
                    )?;
                    for v in &mut entry {
                        v.sort_unstable();
                        write!(w, ",{},{}", nearest_rank(v, 50), v.last().unwrap())?;
                    }
                    writeln!(
                        w,
                        ",{:.9},{over_limit},{max_backlog},{backlog},{max_resident},{peak_frame}",
                        sum_fine as f64 / (rows.len() - 1) as f64
                    )?;
                }
            }
        }
    }
    w.flush()?;
    raw.flush()?;
    Ok(())
}

fn main() -> Result<()> {
    let t0 = Instant::now();
    let mut args = std::env::args_os().skip(1);
    let first = args.next();
    if args.next().is_some() || first.as_ref().is_some_and(|s| s == "--help" || s == "-h") {
        eprintln!("用法：workset_census [输出目录 | --self-check]；默认 {OUTPUT}");
        if first.as_ref().is_some_and(|s| s == "--help" || s == "-h") {
            return Ok(());
        }
        return Err("参数过多".into());
    }
    camera::self_checks();
    let checks = geometry::self_checks();
    for s in &checks {
        eprintln!("{s:?}");
    }
    if first.as_ref().is_some_and(|s| s == "--self-check") {
        return Ok(());
    }

    let out = first.map_or_else(|| PathBuf::from(OUTPUT), PathBuf::from);
    std::fs::create_dir_all(&out)?;
    let mut check = csv(
        &out,
        "self_checks.csv",
        "scene,surface_chunks,exposed_faces,quads,template_triangles",
    )?;
    for s in checks {
        writeln!(
            check,
            "{},{},{},{},{}",
            s.name, s.chunks, s.faces, s.quads, s.template_triangles
        )?;
    }
    check.flush()?;
    write_distances(&out)?;

    let views = camera::views();
    // terrain() 私有；经正式生成入口取首实体，不读取/统计生成入口附带的四架飞机。
    let island = isleward::demo::island::world(SEED, DVec3::ZERO)
        .entities
        .into_iter()
        .next()
        .unwrap()
        .model
        .snapshot();
    eprintln!("已生成真实岛快照，用时 {:.3}s", t0.elapsed().as_secs_f64());
    write_views(&out, &island, &views)?;
    let (count, island_levels) = geometry::all_levels(&island);
    drop(island);
    write_census(&out, &count)?;
    let mut chunks = csv(
        &out,
        "surface_chunks.csv",
        "dataset,entity,lod,cx,cy,cz,exposed_faces,quads,transposed_quads,template_triangles",
    )?;
    let mut stats = csv(
        &out,
        "geometry.csv",
        "dataset,lod,occupied_voxels,occupied_chunks,surface_chunks,exposed_faces,quads,template_triangles,transposed_quads,transpose_changed_chunks,transpose_max_abs_delta,quad_p50,quad_p90,quad_p99,quad_max,quad_mean,tri_p50,tri_p90,tri_p99,tri_max,tri_mean",
    )?;
    write_raw_chunks(&mut chunks, "island", 0, &island_levels)?;
    write_stats(&mut stats, "island", std::slice::from_ref(&island_levels))?;
    eprintln!(
        "已计岛体几何，LOD0–4 各 {} 个表面块；累计 {:.3}s",
        island_levels
            .each_ref()
            .map(|l| l.surface.len())
            .map(|n| n.to_string())
            .join("/"),
        t0.elapsed().as_secs_f64()
    );

    let world = workload::World::new(u64::from(SEED))?;
    assert_eq!(world.models.len(), 31);
    let mut mechanical_levels = Vec::new();
    let mut occupied_mechanical = 0;
    let mut nonfull_mechanical = 0;
    for (entity, model) in world.models.iter().enumerate() {
        let (c, l) = geometry::all_levels(&model.snapshot());
        occupied_mechanical += c.occupied_voxels;
        nonfull_mechanical += c.non_full_voxels;
        write_raw_chunks(&mut chunks, "mechanical", entity, &l)?;
        mechanical_levels.push(l);
    }
    assert!(nonfull_mechanical > 0);
    let mut mech = csv(
        &out,
        "mechanical_fixture.csv",
        "seed,entities,initial_hash_hex,occupied_voxels,non_full_voxels",
    )?;
    writeln!(
        mech,
        "{SEED},{},{:016x},{occupied_mechanical},{nonfull_mechanical}",
        world.models.len(),
        world.initial_hash()
    )?;
    mech.flush()?;
    write_stats(&mut stats, "mechanical_all", &mechanical_levels)?;
    write_stats(&mut stats, "mechanical_hull", &mechanical_levels[..1])?;
    write_stats(&mut stats, "mechanical_moving", &mechanical_levels[1..])?;
    chunks.flush()?;
    stats.flush()?;
    eprintln!(
        "已计机械回放几何和原始数据；累计 {:.3}s",
        t0.elapsed().as_secs_f64()
    );

    let worksets = write_worksets(&out, &views, &island_levels)?;
    write_stream(&out, &views, &island_levels, &worksets)?;
    eprintln!(
        "完成：{}，总用时 {:.3}s",
        out.display(),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

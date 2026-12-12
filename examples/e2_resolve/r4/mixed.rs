//! Supplemental 1440p all-fallback workload. No substitution for the eight
//! frozen scenes and no CPU-generated mesh, visibility, or packed summary.

use super::{Result, audit as proof, empty, load, pose, require, tape};
use crate::{audit, bench, render};
use bootstarp_render::OffscreenDevice;
use glam::{DVec3, IVec3};
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
    sync::Arc,
};
use voxel::{ModelVersion, Shape, Symbol, VoxelModel};
use voxel_render::{
    gpu::{
        e2_m1::{Engine, Resident, Snapshot},
        e2_resolve::{Camera, Expansion, Frame, Renderer, decode_map},
    },
    scene::METERS_PER_VOXEL,
};

const LABELS: [&str; 3] = ["b-raw", "b-packed-control", "b-packed-fast"];
const EXTENT: [u32; 2] = [2560, 1440];

fn camera() -> Camera {
    Camera {
        eye: DVec3::new(-3.9123, 3.9367, -3.0) * METERS_PER_VOXEL,
        forward: DVec3::Z,
        up: DVec3::Y,
        near: 0.025,
        far: 32.0,
        fov_y: 60_f64.to_radians(),
        width: EXTENT[0],
        height: EXTENT[1],
    }
}

fn symbol(mixed: bool, p: IVec3) -> Symbol {
    let material = if mixed && (p.x + p.y).rem_euclid(2) == 1 {
        255
    } else {
        1
    };
    Symbol::new(Shape::Full.as_u8(), material)
}

fn authority(mixed: bool) -> Result<Arc<ModelVersion>> {
    let mut model = VoxelModel::empty();
    let mut e = model.begin_edit();
    for p in tape::board_cells() {
        e.set(p, symbol(mixed, p))
            .map_err(|x| format!("mixed board edit: {x:?}"))?;
    }
    // Same Node16, disconnected, and outside the view. Makes the real board
    // spill into a MicroBlock in both modes, without affecting its own face.
    e.set(tape::SPILL_WITNESS, symbol(false, tape::SPILL_WITNESS))
        .map_err(|x| format!("mixed board spill witness: {x:?}"))?;
    e.publish();
    Ok(model.snapshot())
}

fn fixture_name(mixed: bool) -> &'static str {
    if mixed {
        "checkerboard-mixed"
    } else {
        "checkerboard-uniform"
    }
}

type Scene = [(Resident, Snapshot); 2];

fn scene(e: &Engine, source: &Arc<ModelVersion>) -> Result<Scene> {
    let r = load(e, source.clone(), tape::STORE)?;
    let s = r.snapshot(e)?;
    require(s.usage.live_blocks == 1, "board needs one real MicroBlock")?;
    Ok([(r, s), empty(e)?])
}

fn frame<'a>(r: &'a Renderer, scene: &'a Scene, fast: bool, diagnostic: bool) -> Result<Frame<'a>> {
    let [(a, sa), (b, sb)] = scene;
    let (ea, eb) = (r.edges(a, sa)?, r.edges(b, sb)?);
    let c = camera();
    let p = [pose()?; 2];
    Ok(if fast {
        r.prepare_r4(c, [a, b], p, [&ea, &eb], diagnostic)?
    } else {
        r.prepare(c, [a, b], p, [&ea, &eb], Expansion::B, diagnostic)?
    })
}

fn capture(g: &OffscreenDevice, f: &Frame<'_>) -> Result<proof::Capture> {
    render(g, f)?;
    Ok(proof::Capture {
        list: f.draw_list(&g.queue)?,
        image: f.read(&g.queue)?,
    })
}

pub(super) fn audit(g: &OffscreenDevice, engines: [&Engine; 2], r: &Renderer) -> Result<()> {
    let empty_model = VoxelModel::empty().snapshot();
    let mut reference = None;
    for mixed in [false, true] {
        let model = authority(mixed)?;
        let raw = scene(engines[0], &model)?;
        let packed = scene(engines[1], &model)?;
        proof::same_geometry(&raw[0].1, &packed[0].1)?;
        raw[0].0.tree().audit(&model)?;
        let published = proof::verify_published(&packed[0].0, &packed[0].1, &model)?;
        let [b, control, fast] = [(&raw, false), (&packed, false), (&packed, true)]
            .map(|(s, fast)| frame(r, s, fast, true).and_then(|f| capture(g, &f)));
        let (b, control, fast) = (b?, control?, fast?);
        proof::same_pixels(&b, &control)?;
        proof::same_pixels(&control, &fast)?;
        require(
            b.image.source == control.image.source,
            "mixed B/control source differs",
        )?;
        let map = decode_map(
            [tape::STORE, super::EMPTY_STORE],
            [&packed[0].1, &packed[1].1],
            &fast.list.header,
            &fast.list.entries,
        )?;
        let p = [pose()?; 2];
        let truth = audit::pixel_check(camera(), &p, [&model, &empty_model], &map, &b.image, None)?;
        require(
            truth.passes(),
            format_args!("checkerboard independent f64: {truth:?}"),
        )?;
        let routes = proof::frozen_routes(&b, &fast, &map)?;
        let mut expected = [[[0; 3]; 4]; 2];
        expected[0][if mixed { 2 } else { 0 }][2] = u64::from(EXTENT[0]) * u64::from(EXTENT[1]);
        require(
            routes.sky == 0 && routes.route_path == expected,
            format_args!(
                "{} did not cover every pixel with its expected path=2 route: sky={} routes={:?}",
                fixture_name(mixed),
                routes.sky,
                routes.route_path
            ),
        )?;
        let mut materials = [0_u64; 256];
        for &word in &fast.image.resolved {
            materials[(word & 255) as usize] += 1;
        }
        require(
            (materials[1] > 0 && materials[255] > 0) == mixed,
            "checkerboard color coverage did not match its authority",
        )?;
        for (s, use_fast) in [(&raw, false), (&packed, false), (&packed, true)] {
            let prod = capture(g, &frame(r, s, use_fast, false)?)?;
            require(
                prod.image.source.is_none(),
                "checkerboard production has source",
            )?;
            proof::same_pixels(&b, &prod)?;
        }
        if let Some((old, vis, depth)) = &reference {
            proof::same_geometry(old, &packed[0].1)?;
            require(
                vis == &b.image.vis && depth == &b.image.depth,
                "board color topology changed its geometry visibility or depth",
            )?;
        } else {
            let [(_, snapshot), _] = packed;
            reference = Some((snapshot, b.image.vis, b.image.depth));
        }
        println!(
            "r4 mixed fixture={} revision={} geometry_same=true size={EXTENT:?} sky={} path={:?} materials_1_255={:?} published={published:?}",
            fixture_name(mixed),
            model.version(),
            routes.sky,
            routes.route_path,
            [materials[1], materials[255]]
        );
    }
    println!("run end r4_all_mixed_audit=pass");
    Ok(())
}

pub(super) fn time(
    g: &OffscreenDevice,
    engines: [&Engine; 2],
    r: &Renderer,
    csv: &Path,
    desc: bool,
    mode: bench::ReworkMode,
) -> Result<()> {
    let mut w = BufWriter::new(File::create_new(csv)?);
    writeln!(w, "{}", bench::HEADER)?;
    for mixed in if desc { [true, false] } else { [false, true] } {
        let model = authority(mixed)?;
        let scenes = [scene(engines[0], &model)?, scene(engines[1], &model)?];
        proof::same_geometry(&scenes[0][0].1, &scenes[1][0].1)?;
        println!(
            "r4 mixed sample fixture={} revision={} size={EXTENT:?} camera={:?}",
            fixture_name(mixed),
            model.version(),
            camera()
        );
        for arm in if desc { [2, 1, 0] } else { [0, 1, 2] } {
            let f = frame(r, &scenes[usize::from(arm != 0)], arm == 2, false)?;
            bench::run_rework(
                mode,
                LABELS[arm],
                &[bench::Phase::Resolve, bench::Phase::Joint],
                fixture_name(mixed),
                &f,
                g,
                &mut w,
            )?;
            w.flush()?;
        }
    }
    println!("run end r4_all_mixed_sampling=complete frozen_truth_gate=not_run");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkerboard_changes_exactly_half_the_board_without_changing_shape_or_class() {
        let a = authority(false).unwrap();
        let b = authority(true).unwrap();
        let mut changed = 0;
        for p in tape::board_cells().chain([tape::SPILL_WITNESS]) {
            let (one, two) = (a.symbol_at(p), b.symbol_at(p));
            assert_eq!(one.shape(), two.shape());
            assert_eq!(
                tape::CLASSES[one.material() as usize],
                tape::CLASSES[two.material() as usize]
            );
            changed += usize::from(one != two);
        }
        assert_eq!(changed, 32);
    }
}

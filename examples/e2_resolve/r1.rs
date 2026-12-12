//! R1 against frozen B. No perceptual mask or f64 exception is applied to this
//! comparison; the old f64 failure of B remains a separate question.
use crate::{Camera, Expansion, Frame, Result, StoreConfig, audit, bench, camera, render};
use std::{io::Write, path::Path};
use voxel_render::gpu::e2_resolve::{
    DrawList, FrameImage, FrameOptions, RasterSubmission, RasterTriangle, SparseDrawList,
    decode_map,
};

use RasterSubmission::{Fixed, Sparse};

fn prepare<'a>(
    s: &audit::Scene<'a>,
    c: Camera,
    submission: RasterSubmission,
    diagnostic: bool,
) -> Result<Frame<'a>> {
    Ok(s.r.prepare_with_options(
        c,
        s.res,
        s.case.poses,
        s.edges,
        FrameOptions {
            expansion: Expansion::B,
            diagnostic,
            submission,
        },
    )?)
}

pub fn bench_case(
    s: &audit::Scene<'_>,
    timed: bool,
    reversed: bool,
    writer: &mut dyn Write,
) -> Result<()> {
    use bench::Phase::{Compact, Joint, Raster, Resolve};
    let mut variants = [(Fixed, "r1-fixed"), (Sparse, "r1-sparse")];
    if reversed {
        variants.reverse();
    }
    let (mode, phases): (_, &[_]) = if timed {
        (bench::ReworkMode::Timed, &[Compact, Raster, Resolve, Joint])
    } else {
        (bench::ReworkMode::Queryless, &[Resolve, Joint])
    };
    for (submission, tag) in variants {
        let frame = prepare(s, camera(s.case.camera), submission, false)?;
        bench::run_rework(mode, tag, phases, s.case.id, &frame, s.g, writer)?;
    }
    Ok(())
}

fn local_triangles(slope: bool, edges: u8) -> impl Iterator<Item = u8> {
    (0..10).filter(move |&local| {
        if slope {
            local == 0
        } else if local < 2 {
            true
        } else {
            edges & (1 << ((local - 2) / 2)) != 0
        }
    })
}

#[derive(Default)]
pub(crate) struct Sent {
    quads: usize,
    slopes: usize,
    skirts: usize,
}

pub(crate) fn verify_stream(
    s: &audit::Scene<'_>,
    map: &DrawList,
    draw: &SparseDrawList,
) -> Result<Sent> {
    let prims = decode_map(
        [StoreConfig::ISLAND, StoreConfig::SHIP],
        s.snap,
        &map.header,
        &map.entries,
    )?;
    let mut actual = draw.triangles();
    let mut tris = [0u32; 2];
    let mut sent = Sent::default();
    for (i, p) in prims.into_iter().enumerate() {
        let ent = p.entity as usize;
        let enabled = s.edges[ent].flags_at(p.address) >> 4;
        if p.slope {
            sent.slopes += 1;
        } else {
            sent.quads += 1;
            sent.skirts += enabled.count_ones() as usize;
        }
        for local in local_triangles(p.slope, enabled) {
            let expected = RasterTriangle {
                ordinal: u32::try_from(i)?,
                local,
            };
            let got = actual.next();
            if got != Some(expected) {
                return Err(format!(
                    "R1 draw order/geometry: entity={ent} expected={expected:?} got={got:?}"
                )
                .into());
            }
            tris[ent] += 1;
        }
    }
    let [v0, v1] = tris.map(|n| n * 3);
    let expected = [
        [v0, u32::from(v0 != 0), 0, 0],
        [v1, u32::from(v1 != 0), v0, 0],
    ];
    if actual.len() != 0 || draw.commands != expected {
        return Err(format!(
            "R1 unexpected draw ranges/triangles: expected={expected:?} got={:?} trailing={}",
            draw.commands,
            actual.len()
        )
        .into());
    }
    Ok(sent)
}

fn difference<T: PartialEq>(a: &[T], b: &[T]) -> (usize, Option<usize>) {
    if a == b {
        return (0, None);
    }
    let mut bad = a.len().abs_diff(b.len());
    let mut first = (bad != 0).then(|| a.len().min(b.len()));
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        if x != y {
            bad += 1;
            first = Some(first.map_or(i, |at| at.min(i)));
        }
    }
    (bad, first)
}

fn equal_image(a: &FrameImage, b: &FrameImage, diagnostic: bool) -> Result<()> {
    if (a.width, a.height) != (b.width, b.height) {
        return Err("R1 compared unequal extents".into());
    }
    let xyz = if diagnostic {
        difference(
            a.source.as_ref().ok_or("R1 missing fixed XYZ")?,
            b.source.as_ref().ok_or("R1 missing comparison XYZ")?,
        )
    } else {
        (0, None)
    };
    let diff = [
        difference(&a.vis, &b.vis),
        difference(&a.depth, &b.depth),
        difference(&a.resolved, &b.resolved),
        xyz,
    ];
    if diff.iter().any(|d| d.0 != 0) {
        let width = a.width as usize;
        let first = diff.map(|(_, i)| i.map(|p| (p % width, p / width)));
        return Err(format!(
            "R1 V/D32/Resolve/XYZ differing_pixels={:?} first_xy={first:?}",
            diff.map(|d| d.0)
        )
        .into());
    }
    Ok(())
}

fn audit_frame(s: &audit::Scene<'_>, c: Camera, out: &Path, steady: bool, step: u32) -> Result<()> {
    let fixed = prepare(s, c, Fixed, true)?;
    let sparse = prepare(s, c, Sparse, true)?;
    let q = &s.g.queue;
    render(s.g, &fixed)?;
    let fm = fixed.draw_list(q)?;
    let fi = fixed.read(q)?;
    render(s.g, &sparse)?;
    let sm = sparse.draw_list(q)?;
    let si = sparse.read(q)?;
    let sd = sparse
        .sparse_draw_list(q)?
        .ok_or("R1 sparse mode did not allocate a stream")?;
    let compare = equal_image(&fi, &si, true);
    if steady || compare.is_err() {
        let tag = if steady {
            "static".into()
        } else {
            format!("slow-{step:02}")
        };
        audit::write_resolved_png(&out.join(format!("{tag}-fixed.png")), s.case.poses, &fi)?;
        audit::write_resolved_png(&out.join(format!("{tag}-sparse.png")), s.case.poses, &si)?;
    }
    compare?;
    if fm != sm {
        return Err(format!(
            "R1 frozen frame map differs (headers {:?} != {:?})",
            fm.header, sm.header
        )
        .into());
    }
    let sent = verify_stream(s, &fm, &sd)?;
    if steady {
        for (frame, original, opt) in [(&fixed, &fi, Fixed), (&sparse, &si, Sparse)] {
            for repeat in 1..3 {
                render(s.g, frame)?;
                let got = frame.sparse_draw_list(q)?;
                let ref_draw = (opt == Sparse).then_some(&sd);
                if frame.draw_list(q)? != fm || got.as_ref() != ref_draw {
                    return Err(
                        format!("R1 {opt:?} diagnostic repeat {repeat} changed draw data").into(),
                    );
                }
                equal_image(original, &frame.read(q)?, true)?;
            }
            let prod = prepare(s, c, opt, false)?;
            render(s.g, &prod)?;
            let got = prod.sparse_draw_list(q)?;
            if prod.draw_list(q)? != fm || got.as_ref() != (opt == Sparse).then_some(&sd) {
                return Err(format!("R1 {opt:?} production changed diagnostic draw data").into());
            }
            equal_image(original, &prod.read(q)?, false)?;
        }
        if let Some(edit) = &s.case.edit {
            let xyz =
                fi.source.as_ref().ok_or("R1 missing edit XYZ")?[(1015 * c.width + 964) as usize];
            let expected = if edit.before {
                [-115, -16, 30, 161]
            } else {
                [-115, -16, 29, 97]
            };
            let actual = [xyz[0], xyz[1], xyz[2], xyz[3] & 65535];
            if actual != expected {
                return Err(format!("R1 frozen edit probe {actual:?} != {expected:?}").into());
            }
        }
    }
    let fx = [
        u64::from(fm.header[0]) * u64::from(fm.header[1]),
        u64::from(fm.header[4]) * u64::from(fm.header[5]),
    ];
    let sx = sd
        .commands
        .map(|draw| u64::from(draw[0]) * u64::from(draw[1]));
    println!(
        "R1 {} case={} step={step} pixels={} primitives={} fixed0={} fixed1={} sparse0={} sparse1={} quads={} slopes={} skirts={} map={:016x} fixed_vdm={:016x} sparse_vdm={:016x} xyz={:016x} triangle_stream={:016x} diff=0",
        if steady { "static" } else { "slow" },
        s.case.id,
        fi.vis.len(),
        fm.entries.len(),
        fx[0],
        fx[1],
        sx[0],
        sx[1],
        sent.quads,
        sent.slopes,
        sent.skirts,
        audit::hash(fm.entries.iter().flatten().copied()),
        audit::fimg(&fi),
        audit::fimg(&si),
        audit::hash(
            fi.source
                .as_ref()
                .unwrap()
                .iter()
                .flatten()
                .map(|&w| w as u32)
        ),
        audit::hash(sd.triangles().map(|t| t.ordinal << 4 | u32::from(t.local))),
    );
    Ok(())
}

pub fn audit_case(s: &audit::Scene<'_>, out: &Path, slow: bool) -> Result<()> {
    let c = camera(s.case.camera);
    let d = out.join(s.case.id);
    std::fs::create_dir_all(&d)?;
    let (step, _) = audit::slow_step(s.case.id, c);
    for k in 0..if slow { 17 } else { 1 } {
        let shifted = Camera {
            eye: c.eye + step * f64::from(k),
            ..c
        };
        if let Err(e) = audit_frame(s, shifted, &d, !slow, k) {
            return Err(format!("R1 witness case={} slow={slow} step={k}: {e}", s.case.id).into());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base_and_each_enabled_skirt_remain_in_fixed_order() {
        for mask in 0..16u8 {
            let want = [0, 1].into_iter().chain(
                (0..4)
                    .filter(|e| mask & (1 << e) != 0)
                    .flat_map(|e| [2 + 2 * e, 3 + 2 * e]),
            );
            assert!(local_triangles(false, mask).eq(want));
            assert!(local_triangles(true, mask).eq([0]));
        }
    }

    #[test]
    fn difference_keeps_pixel_count_and_first_coordinate() {
        assert_eq!(difference(&[5, 2, 1], &[5, 0, 1]), (1, Some(1)));
        assert_eq!(difference(&[5, 2, 1], &[0, 2]), (2, Some(0)));
        assert_eq!(difference(&[[0, -1, 2, 3]], &[[0, -1, 2, 3]]), (0, None));
    }
}

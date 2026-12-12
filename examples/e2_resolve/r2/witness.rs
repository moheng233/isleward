//! Explicit replays of the three frozen A defects, independent of the whole
//! image gate. The point labels come from the same f64/pinhole classifiers.

use super::{
    AuditRaster, Camera, Expansion, FrameImage, IVec3, M, ORDINAL, Primitive, Result, SKY, Scene,
    camera, compare, contour, full_truth, normal_code, pinholes, slow_step, source, truth,
};
use crate::r2::GpuCase;
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Id {
    entity: u32,
    cell: IVec3,
    normal: u8,
    mat: u8,
}

fn id(cell: [i32; 3], normal: [i32; 3], mat: u8) -> Id {
    Id {
        entity: 1,
        cell: IVec3::from_array(cell),
        normal: normal_code(IVec3::from_array(normal)),
        mat,
    }
}

struct Anchor {
    frame: usize,
    xy: [u32; 2],
    reference_m: f64,
    reference: Id,
    a: Option<(f64, Id)>,
    origin: &'static str,
}

fn frozen(case: &str) -> Option<Anchor> {
    // Snapshot of the original decimal fields, not adjusted to the live run.
    Some(match case {
        "graze" => Anchor {
            frame: 0,
            xy: [260, 1099],
            reference_m: 1.426185514383,
            reference: id([-110, -31, -12], [0, -1, 0], 5),
            a: Some((4.001201706873, id([-124, -18, -32], [0, 0, 1], 2))),
            origin: "e2-resolve-20261211/validated-images/graze/A-f64.csv:4",
        },
        "hull-panel-old" => Anchor {
            frame: 0,
            xy: [1100, 1025],
            reference_m: 1.343456834182,
            reference: id([-114, -16, 30], [0, -1, 0], 5),
            a: Some((8.848123119912, id([-115, -3, -32], [0, 0, 1], 2))),
            origin: "e2-resolve-20261211/validated-images/hull-panel-old/A-f64.csv:5",
        },
        "turn" => Anchor {
            frame: 4,
            xy: [1948, 77],
            reference_m: 6.691080587358,
            reference: id([-29, 30, 28], [0, -1, 0], 1),
            a: None,
            origin: "e2-resolve-20261211/validated-images/turn/slow-A-f64.csv:3;slow-A-pinholes.csv:2",
        },
        _ => return None,
    })
}

struct Point {
    vis: u32,
    d32: u32,
    out: u32,
    plane_m: Option<f64>,
    d32_m: Option<f64>,
    geometry_entity: Option<u32>,
    picked: Option<Id>,
    reason: String,
    geometry_class: String,
    pinhole: String,
    neighbor_entity: String,
}

fn observe(
    a: &Anchor,
    s: &Scene<'_>,
    c: Camera,
    image: &FrameImage,
    primitives: &[Primitive],
    oracle: &truth::Scene<'_>,
    reference: &[Option<truth::Hit>],
    mask: &[u8],
) -> Result<Point> {
    let [x, y] = a.xy;
    let i = (y * c.width + x) as usize;
    let at = format!("{},{x},{y},", a.frame);
    let mut geometry = Vec::new();
    compare(
        c,
        image,
        reference,
        mask,
        &s.case.poses,
        primitives,
        oracle,
        a.frame,
        &mut geometry,
    )?;
    let mut needles = Vec::new();
    pinholes(
        c,
        image,
        oracle,
        Some(reference),
        Some(mask),
        a.frame,
        &mut needles,
    )?;
    let mut g = std::str::from_utf8(&geometry)?
        .lines()
        .find_map(|l| l.strip_prefix(&at))
        .unwrap_or("")
        .split(',');
    let mut p = std::str::from_utf8(&needles)?
        .lines()
        .find_map(|l| l.strip_prefix(&at))
        .unwrap_or("not_pinhole")
        .split(',');
    let [vis, d32, out] = [image.vis[i], image.depth[i], image.resolved[i]];
    let mut observation = Point {
        vis,
        d32,
        out,
        plane_m: None,
        d32_m: None,
        geometry_entity: None,
        picked: None,
        reason: g.next().unwrap_or_default().to_owned(),
        geometry_class: g.next().unwrap_or("within_existing_gate").to_owned(),
        pinhole: p.next().unwrap_or_default().to_owned(),
        neighbor_entity: p.next().unwrap_or_default().to_owned(),
    };
    if vis != SKY {
        let primitive = *primitives
            .get((vis & ORDINAL) as usize)
            .ok_or("witness: original V ordinal out of range")?;
        let pose = s.case.poses[primitive.entity as usize];
        let (_, _, _, _, plane_m) = source(
            primitive,
            pose.inverse_point(c.eye) / M,
            pose.rotation().conjugate() * c.ray(x, y) / M,
        )
        .ok_or("witness: no intersection with the candidate's own plane")?;
        observation.plane_m = Some(plane_m);
        observation.d32_m = Some(c.meters(f64::from(f32::from_bits(d32))));
        observation.geometry_entity = Some(primitive.entity);
        if out != SKY {
            let q = image
                .source
                .as_ref()
                .ok_or("witness: missing source attachment")?[i];
            observation.picked = Some(Id {
                entity: out >> 16 & 1,
                cell: IVec3::new(q[0], q[1], q[2]),
                normal: (out >> 8) as u8,
                mat: out as u8,
            });
        }
    }
    Ok(observation)
}

fn tuple(v: Option<Id>) -> String {
    v.map_or_else(
        || ",,,".into(),
        |v| {
            format!(
                "{},{}:{}:{},{},{}",
                v.entity, v.cell.x, v.cell.y, v.cell.z, v.normal, v.mat
            )
        },
    )
}

fn meters(m: Option<f64>) -> String {
    m.map_or_else(String::new, |x| format!("{x:.12}"))
}

pub(crate) fn run(s: &Scene<'_>, out: &Path, candidate: &GpuCase<'_>) -> Result<()> {
    let a = frozen(s.case.id).ok_or("no frozen R2 witness for this case")?;
    let c = camera(s.case.camera);
    let (step, _) = slow_step(s.case.id, c);
    let c = Camera {
        eye: c.eye + step * a.frame as f64,
        ..c
    };
    let [x, y] = a.xy;
    if x >= c.width || y >= c.height {
        return Err("frozen R2 witness outside the original extent".into());
    }
    let oracle = truth::Scene::new(s.models(), &s.case.poses);
    let reference = full_truth(c, &oracle);
    let mask = contour(c, &reference);
    let i = (y * c.width + x) as usize;
    let h = reference[i];
    let truth_id = h.map(|h| Id {
        entity: h.entity,
        cell: h.voxel,
        normal: normal_code(IVec3::from_array(h.normal).signum()),
        mat: h.material,
    });
    let mut points = Vec::with_capacity(3);
    let mut directory = None;
    for v in [
        AuditRaster::Base(Expansion::A),
        AuditRaster::Base(Expansion::B),
        AuditRaster::Demand(candidate),
    ] {
        let (list, image, primitives) = v.capture_slow(s, c)?;
        if let Some(baseline) = directory.as_ref() {
            if baseline != &list {
                return Err("A/B/R2 witness used different frame directories".into());
            }
        } else {
            directory = Some(list);
        }
        points.push(observe(
            &a,
            s,
            c,
            &image,
            &primitives,
            &oracle,
            &reference,
            &mask,
        )?);
    }
    let [old, _b, got] = points.as_slice() else {
        return Err("missing A/B/R2 witness observation".into());
    };
    // Use decimal-report tolerance only to identify the archived witness; it
    // does not alter the original f64 comparison or relax candidate acceptance.
    let same_reported =
        |actual: Option<f64>, expected: f64| actual.is_some_and(|m| (m - expected).abs() < 1e-9);
    let frozen_reference = truth_id == Some(a.reference)
        && same_reported(h.map(|h| h.meters), a.reference_m)
        && mask[i] == 0;
    let a_reproduced = frozen_reference
        && old.geometry_class == "hard_defect"
        && match a.a {
            Some((depth, pick)) => {
                old.reason == "candidate_farther"
                    && old.picked == Some(pick)
                    && old.geometry_entity == Some(pick.entity)
                    && same_reported(old.plane_m, depth)
            }
            None => {
                old.reason == "hole"
                    && old.pinhole == "interior"
                    && old.neighbor_entity == "1"
                    && old.vis == SKY
            }
        };
    let r2_correct = got.picked.is_some()
        && got.picked == truth_id
        && got.geometry_entity == truth_id.map(|q| q.entity)
        && got.reason.is_empty()
        && got.pinhole == "not_pinhole";
    let result = match (a_reproduced, r2_correct) {
        (true, true) => "repaired",
        (true, false) => "still_fails",
        (false, _) => "not_reproduced",
    };
    let d = out.join(s.case.id);
    std::fs::create_dir_all(&d)?;
    let mut csv = BufWriter::new(File::create(d.join("R2-original-A-witness.csv"))?);
    writeln!(
        csv,
        "case,fixture_hash,frame,x,y,variant,origin,frozen_ref_match,a_reproduced,r2_correct,result,band,f64_m,f64_entity,f64_cell,f64_normal_code,f64_material,gpu_plane_m,gpu_d32_m,gpu_geometry_entity,gpu_resolved_entity,gpu_cell,gpu_normal_code,gpu_material,v,d32,out,geometry_reason,geometry_class,pinhole,pinhole_neighbors_entity"
    )?;
    for (name, g) in ["A", "B", "R2"].into_iter().zip(&points) {
        writeln!(
            csv,
            "{},{:016x},{},{x},{y},{name},{},{frozen_reference},{a_reproduced},{r2_correct},{result},{},{},{},{},{},{},{},{:08x},{:08x},{:08x},{},{},{},{}",
            s.case.id,
            s.case.hash,
            a.frame,
            a.origin,
            mask[i],
            meters(h.map(|h| h.meters)),
            tuple(truth_id),
            meters(g.plane_m),
            meters(g.d32_m),
            g.geometry_entity
                .map_or_else(String::new, |e| e.to_string()),
            tuple(g.picked),
            g.vis,
            g.d32,
            g.out,
            g.reason,
            g.geometry_class,
            g.pinhole,
            g.neighbor_entity,
        )?;
    }
    csv.flush()?;
    println!(
        "r2 original A case={} frame={} pixel={x},{y} frozen_reference={frozen_reference} reproduced={a_reproduced} r2_correct={r2_correct} result={result}",
        s.case.id, a.frame
    );
    Ok(())
}

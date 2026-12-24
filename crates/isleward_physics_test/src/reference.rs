pub(crate) mod friction;
mod normal;

use crate::{
    Case, Checks, Tier,
    world::{Frame, World, cuboid},
};
use glam::DVec3;
const X: DVec3 = DVec3::X;
const Y: DVec3 = DVec3::Y;
const Z: DVec3 = DVec3::Z;
const ZERO: DVec3 = DVec3::ZERO;
use isleward_physics::DT;
use normal::Face;

type Result<T> = std::result::Result<T, &'static str>;
const MU: f64 = 0.65;
const ID: &str = "PVS-REFERENCE-001";

#[derive(Clone, Copy)]
struct Block {
    p: DVec3,
    v: DVec3,
    h: DVec3,
    kg: f64,
    fixed: bool,
}

impl Block {
    fn inv_mass(self) -> f64 {
        if self.fixed { 0. } else { 1. / self.kg }
    }
}

struct Solution {
    time: f64,
    faces: Vec<Face>,
    loads: Vec<DVec3>,
    velocity: Vec<DVec3>,
}

fn predict(boxes: &[Block]) -> Result<Solution> {
    let (time, faces) = normal::impact(boxes, DT)?;
    let lambda = normal::solve(boxes, &faces)?;
    let mut velocity: Vec<_> = boxes.iter().map(|b| b.v).collect();
    let mut loads = Vec::new();
    for (f, &j) in faces.iter().zip(&lambda) {
        let a = boxes[f.a];
        let b = boxes[f.b];
        let relative = b.v - a.v;
        let shear = relative - f.n * relative.dot(f.n);
        let mut load = f.n * j;
        if shear != ZERO {
            if boxes.len() != 2 || !a.fixed || b.fixed || f.n != Y || j <= 0. {
                return Err("friction needs a single supported body on a fixed plane");
            }
            let demand = -b.kg * shear;
            let limit = MU * j;
            if (demand.length() - limit).abs() < 1e-10 {
                return Err("stick/slip boundary");
            }
            let tangent = demand * (limit / demand.length()).min(1.);
            // A shifted center of pressure must cancel the torque of the tangential resultant.
            let offset = -b.h.y * tangent / j;
            if offset.x.abs() >= f.half.x || offset.z.abs() >= f.half.z {
                return Err("center of pressure outside support");
            }
            load += tangent;
        }
        loads.push(load);
        velocity[f.a] -= a.inv_mass() * load;
        velocity[f.b] += b.inv_mass() * load;
    }
    let w: Vec<_> = faces
        .iter()
        .map(|f| f.n.dot(velocity[f.b] - velocity[f.a]))
        .collect();
    if !normal::residual_ok(&lambda, &w) {
        return Err("post-impact complementarity unresolved");
    }
    for (i, a) in boxes.iter().enumerate() {
        for (j, b) in boxes.iter().enumerate().skip(i + 1) {
            let v = velocity[j] - velocity[i];
            let d = b.p - a.p + (b.v - a.v) * time;
            if let Some(f) = faces.iter().find(|f| f.a == i && f.b == j) {
                if f.n.cross(v).length() > 1e-11 {
                    let end = (d + v * (DT - time)).abs() + b.h;
                    if !a.fixed || f.n != Y || end.x >= a.h.x || end.z >= a.h.z {
                        return Err("support changes after impact");
                    }
                }
            } else if normal::entry(d, v, a.h + b.h, DT - time)?.is_some() {
                return Err("second impact in tick");
            }
        }
    }
    Ok(Solution {
        time,
        faces,
        loads,
        velocity,
    })
}

fn compare(c: &mut Checks, boxes: &[Block], s: &Solution, frame: &Frame) {
    let mut loads = vec![ZERO; s.faces.len()];
    let mut first = vec![f64::INFINITY; s.faces.len()];
    let mut moments = vec![ZERO; boxes.len()];
    for row in &frame.contacts {
        let (a, b, sign) = if row.first < row.second {
            (row.first, row.second, 1.)
        } else {
            (row.second, row.first, -1.)
        };
        let at = format_args!("{a}:{b}@{}", row.time);
        let Some(k) = s
            .faces
            .iter()
            .position(|f| f.a as u64 + 1 == a && f.b as u64 + 1 == b)
        else {
            c.require("geometry-pair", at, false);
            continue;
        };
        let f = s.faces[k];
        c.vector("geometry-normal", at, sign * row.normal, f.n, 1e-12);
        let center = f.point + s.velocity[f.b] * (row.time - s.time);
        let outside = ((row.point - center).abs() - f.half).max(ZERO);
        c.vector("geometry-patch[m]", at, outside, ZERO, 1e-8);
        first[k] = first[k].min(row.time);
        let j = sign * (row.normal * row.normal_impulse + row.friction_impulse);
        loads[k] += j;
        for (i, impulse) in [(f.a, -j), (f.b, j)] {
            let center = boxes[i].p + boxes[i].v * s.time + s.velocity[i] * (row.time - s.time);
            moments[i] += (row.point - center).cross(impulse);
        }
    }
    for (k, f) in s.faces.iter().enumerate() {
        let at = format_args!("{}:{}", f.a + 1, f.b + 1);
        if s.loads[k] != ZERO {
            c.scalar("event-first[s]", at, first[k], s.time, DT * 1e-6);
        } else {
            c.require("inactive-face", at, first[k].is_infinite());
        }
    }
    for (k, f) in s.faces.iter().enumerate() {
        let at = format_args!("{}:{}", f.a + 1, f.b + 1);
        c.vector("solve-J[Ns]", at, loads[k], s.loads[k], 1e-8);
        let j = loads[k].dot(f.n);
        let tangent = loads[k] - f.n * j;
        c.scalar(
            "solve-cone[Ns]",
            at,
            (tangent.length() - MU * j).max(0.),
            0.,
            1e-10,
        );
        if boxes[f.a].fixed {
            let v = frame.after[f.b].linear;
            let slip = v - f.n * v.dot(f.n);
            if s.velocity[f.b].length() < 1e-11 {
                c.vector("solve-stick[m/s]", at, slip, ZERO, 1e-8);
            } else {
                c.vector(
                    "solve-slip[Ns]",
                    at,
                    tangent,
                    -MU * j * slip.normalize_or_zero(),
                    1e-8,
                );
            }
        }
    }
    for (i, b) in frame.after.iter().enumerate() {
        let x = boxes[i];
        c.vector(
            "solve-v[m/s]",
            b.id,
            b.linear,
            s.velocity[i],
            if boxes.len() == 2 { 1e-8 } else { 1e-6 },
        );
        c.vector("solve-spin[rad/s]", b.id, b.angular, ZERO, 1e-8);
        c.vector(
            "solve-x[m]",
            b.id,
            b.pose.translation,
            x.p + x.v * s.time + s.velocity[i] * (DT - s.time),
            1e-5,
        );
        if !x.fixed {
            c.vector("solve-moment[Nms]", b.id, moments[i], ZERO, 1e-8);
        }
    }
}

fn execute(c: &mut Checks, boxes: &[Block]) -> Frame {
    let mut bodies: Vec<_> = boxes
        .iter()
        .enumerate()
        .map(|(i, b)| {
            let mut body = cuboid(i as u64 + 1, b.h, b.kg, b.p, b.v);
            body.prescribed = b.fixed;
            body
        })
        .collect();
    World::default().step(c, &mut bodies)
}

fn run(c: &mut Checks, boxes: &[Block], time: f64, expected: &[DVec3]) {
    let s = match predict(boxes) {
        Ok(s) => s,
        Err(reason) => {
            c.undecided(reason);
            return;
        }
    };
    c.scalar("calibration-time[s]", 0, s.time, time, 1e-14);
    c.scalar(
        "calibration-faces",
        0,
        s.faces.len() as f64,
        expected.len() as f64,
        0.,
    );
    for (k, (&j, &exact)) in s.loads.iter().zip(expected).enumerate() {
        c.vector("calibration-J[Ns]", k, j, exact, 1e-10);
    }
    if s.faces.len() != expected.len()
        || (s.time - time).abs() > 1e-14
        || s.loads
            .iter()
            .zip(expected)
            .any(|(j, x)| (*j - *x).length() > 1e-10)
    {
        return;
    }
    let frame = execute(c, boxes);
    compare(c, boxes, &s, &frame);
}

fn line(axis: DVec3, gap: f64, motion: &[(f64, f64)]) -> Vec<Block> {
    motion
        .iter()
        .enumerate()
        .map(|(i, &(kg, speed))| Block {
            p: axis * (i as f64 - if i == 0 { gap } else { 0. }),
            v: axis * speed,
            h: DVec3::splat(0.5),
            kg,
            fixed: false,
        })
        .collect()
}

fn plane(speed: f64) -> [Block; 2] {
    [
        Block {
            p: ZERO,
            v: ZERO,
            h: DVec3::new(3., 0.5, 3.),
            kg: 100.,
            fixed: true,
        },
        Block {
            p: Y,
            v: speed * DVec3::new(0.6, 0., 0.8) - 2. * Y,
            h: DVec3::splat(0.5),
            kg: 100.,
            fixed: false,
        },
    ]
}

pub(crate) fn register(out: &mut Vec<Case>) {
    out.push(Case::new(ID, "impact=four-way", Tier::Full, |c| {
        let axes = [X, -X, Z, -Z];
        let mut boxes = line(X, 0., &[(100., 0.)]);
        boxes.extend(axes.map(|axis| Block {
            p: 0.75 * axis,
            v: -3. * axis,
            h: DVec3::splat(0.25),
            kg: 100.,
            fixed: false,
        }));
        run(c, &boxes, 0., &axes.map(|axis| 300. * axis));
    }));
    for (name, axis, gap, motion, j) in [
        (
            "unequal",
            X,
            1. / 64.,
            vec![(100., 3.), (200., 0.)],
            vec![200.],
        ),
        (
            "clamp",
            -Z,
            0.,
            vec![(100., 3.), (100., 0.), (100., -3.)],
            vec![300., 300.],
        ),
        (
            "release",
            Y,
            0.,
            vec![(100., 3.), (100., 0.), (100., 2.)],
            vec![150., 0.],
        ),
        (
            "two-pools",
            X,
            0.,
            vec![(100., 3.), (200., 0.), (100., 4.), (100., 0.)],
            vec![200., 0., 200.],
        ),
        (
            "sixteen",
            Z,
            1. / 64.,
            (0..16)
                .map(|i| (100., if i == 0 { 3. } else { 0. }))
                .collect(),
            (1..16).map(|k| 300. * (16 - k) as f64 / 16.).collect(),
        ),
    ] {
        let boxes = line(axis, gap, &motion);
        let expected: Vec<_> = j.iter().map(|&x| axis * x).collect();
        out.push(Case::new(
            ID,
            format!("impact={name}"),
            Tier::Full,
            move |c| run(c, &boxes, gap / 3., &expected),
        ));
    }
    for (name, speed, j) in [
        ("stick", 0.5, DVec3::new(-30., 200., -40.)),
        ("slide", -2., DVec3::new(78., 200., 104.)),
    ] {
        out.push(Case::new(
            ID,
            format!("impact={name}"),
            Tier::Full,
            move |c| run(c, &plane(speed), 0., &[j]),
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_unsupported_motion() {
        let mut boxes = line(X, 0., &[(100., 3.), (100., 0.), (100., 0.)]);
        boxes[2].p.x += 1. / 64.;
        assert_eq!(predict(&boxes).err(), Some("second impact in tick"));
        boxes[0].p.y += 0.25;
        assert_eq!(
            predict(&boxes).err(),
            Some("off-center impact needs angular Jacobian")
        );
        assert_eq!(predict(&plane(1.3)).err(), Some("stick/slip boundary"));
    }

    #[test]
    fn reject_perturbations() {
        let boxes = plane(-2.);
        let s = predict(&boxes).unwrap();
        for fault in 0..6 {
            let mut c = Checks::default();
            let mut frame = execute(&mut c, &boxes);
            let row = &mut frame.contacts[0];
            match fault {
                0 => (),
                1 => row.point += 2. * X,
                2 => frame.contacts.iter_mut().for_each(|r| r.time += 0.001),
                3 => row.normal_impulse += 1.,
                4 => frame
                    .contacts
                    .iter_mut()
                    .for_each(|r| r.friction_impulse *= -1.),
                _ => frame
                    .contacts
                    .iter_mut()
                    .for_each(|r| r.friction_impulse *= 1.1),
            }
            compare(&mut c, &boxes, &s, &frame);
            assert_eq!(c.failed(), fault != 0, "fault={fault}");
        }
        for (j, w) in [(-1., 0.), (0., -1.), (1., 1.)] {
            assert!(!normal::residual_ok(&[j], &[w]));
        }
    }
}

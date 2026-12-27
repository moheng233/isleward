use super::*;
use crate::{statics::SLEEP_WARMUP, world::SUBSTEP_DT};
use isleward_physics::{Collider, geometry::Geometry};
use voxel::{MaterialId, VoxelModel};

fn cargo(long: bool) -> Body {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    for z in 0..6 {
        for y in -3..3 {
            for x in if long { -13..14 } else { -4..4 } {
                let material = match (long, x, y, z) {
                    (true, -13 | 13, -3 | 2, 0 | 5)
                    | (false, -1 | 0, -3, 3 | 4)
                    | (false, -4 | 3, -3 | 2, 0 | 5) => 3,
                    (true, -7..=7, 0, 3)
                    | (false, -4 | 3, -3 | 2, _)
                    | (false, _, -3 | 2, 0 | 5)
                    | (false, -4 | 3, _, 0 | 5) => 2,
                    _ => 1,
                };
                edit.set(IVec3::new(x, y, z), Symbol::cube(material))
                    .unwrap();
            }
        }
    }
    edit.publish();
    let g = Geometry::compile(&model.snapshot(), None, |MaterialId(m)| match m {
        2 => 750.,
        3 => 1200.,
        _ => 200.,
    });
    assert_eq!(g.mass().kg, if long { 411.42578125 } else { 196.09375 });
    Body {
        id: 2,
        pose: Pose::IDENTITY,
        linear: O,
        angular: O,
        mass: g.mass(),
        colliders: g.colliders().into(),
        prescribed: false,
        sleeping: false,
        gravity: -G * Z,
    }
}

fn terrain(height: f64) -> Body {
    let mut b = cuboid(1, DVec3::new(8., 8., 1.), 0., -Z, O);
    b.prescribed = true;
    if height > 0. {
        b.colliders = vec![
            Collider::cuboid(DVec3::new(-8., -8., -1.), DVec3::new(8., 0., 1. + height)),
            Collider::cuboid(DVec3::new(-8., 0., -1.), DVec3::new(8., 8., 1.)),
        ]
        .into();
    }
    b
}

fn place(b: &mut Body, center: DVec3, yaw: f64, roll: f64, pitch: f64) {
    let q =
        DQuat::from_rotation_z(yaw) * DQuat::from_rotation_y(pitch) * DQuat::from_rotation_x(roll);
    let (min, max) = b.colliders.iter().fold(
        (DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY)),
        |(l, r), s| (l.min(s.min), r.max(s.max)),
    );
    let half = 0.5 * (max - min);
    let h = (q.conjugate() * Z).abs().dot(half);
    let local = 0.5 * (max + min);
    b.pose = Pose {
        translation: center + h * Z - q * local,
        rotation: q,
    };
}

const DEADLINE: usize = 600;

pub(crate) fn register(out: &mut Vec<Case>) {
    for (height, yaw, roll, ledge, tier) in [
        (CELL, 0.19, 0.77, false, Tier::Quick),
        (CELL, 0.04, -0.38, false, Tier::Full),
        (0., 0.19, 0.77, false, Tier::Full),
        (CELL, 0., 0., true, Tier::Full),
    ] {
        out.push(Case::new(
            "PVS-BEAM-001",
            format!("height={height},yaw={yaw},roll={roll},ledge={ledge}"),
            tier,
            move |c| beam(c, height, yaw, roll, ledge),
        ));
    }
    for (n, mode) in [
        (2, "tilt"),
        (4, "tilt"),
        (7, "tilt"),
        (8, "tilt"),
        (8, "offset"),
        (8, "aligned"),
        (9, "tilt"),
        (10, "tilt"),
        (12, "tilt"),
        (16, "aligned"),
    ] {
        out.push(Case::new(
            "PVS-RELOAD-001",
            format!("layers={n},mode={mode}"),
            if n > 8 { Tier::Stress } else { Tier::Full },
            move |c| tower(c, n, mode, 1., 0.),
        ));
    }
    for (n, side, dh) in [
        (7, -1., 1e-6),
        (8, 1., 2.5e-9),
        (8, -1., -1e-6),
        (7, -1., 0.),
        (8, 1., -1e-6),
        (7, -1., -1e-6),
        (8, -1., 1e-6),
    ] {
        out.push(Case::new(
            "PVS-RELOAD-002",
            format!("layers={n},side={side},dh={dh:e}"),
            Tier::Full,
            move |c| tower(c, n, "tilt", side, dh),
        ));
    }
}

fn stable(c: &mut Checks, world: &mut World, bodies: &mut [Body]) {
    for b in &bodies[1..] {
        c.require("sleep-deadline", b.id, b.sleeping);
    }
    if c.first_rule.is_some() {
        return;
    }
    c.stage = "bearing";
    crate::statics::observe(c, world, bodies);
    let free = bodies[1..].to_vec();
    let released = step(c, world, &mut bodies[1..]);
    c.require("release-no-ghost", 1, released.contacts.is_empty());
    for (before, b) in free.iter().zip(&bodies[1..]) {
        c.require("release-awake", b.id, !b.sleeping);
        c.vector("release-v[m/s]", b.id, b.linear, -G * DT * Z, 1e-8);
        c.vector(
            "release-x[m]",
            b.id,
            b.center(),
            before.center() - 0.5 * G * DT * (DT + SUBSTEP_DT) * Z,
            1e-8,
        );
    }
}

fn beam(c: &mut Checks, height: f64, yaw: f64, roll: f64, ledge: bool) {
    let mut world = World::default();
    let mut beam = cargo(true);
    let mut floor = terrain(height);
    if ledge {
        floor.colliders = vec![floor.colliders[0].clone()].into();
    }
    place(
        &mut beam,
        (height + 0.25) * Z + 0.18 * Y,
        yaw,
        roll,
        if ledge { 0. } else { 0.013 },
    );
    let start = beam.center();
    let mut bodies = [floor, beam];
    let mut impact = false;
    let mut turning = false;
    c.stage = "beam";
    for _ in 0..if ledge { 60 } else { DEADLINE } {
        let f = step(c, &mut world, &mut bodies);
        impact |= impulse(&f, 1, 2).z > 0.;
        turning |= bodies[1].angular.length() > 0.01;
        if ledge {
            c.require("ledge-awake", 2, !bodies[1].sleeping);
        }
    }
    c.require("beam-impact", 2, impact && turning);
    if ledge {
        c.require("ledge-fall", 2, bodies[1].center().z < start.z - 0.5);
        return;
    }
    stable(c, &mut world, &mut bodies);
}

fn tower(c: &mut Checks, n: usize, mode: &str, side: f64, dh: f64) {
    let mut world = World::default();
    let mut bodies = vec![terrain(0.)];
    let model = cargo(false);
    for i in 0..n {
        let mut b = model.clone();
        b.id = i as u64 + 2;
        place(&mut b, 0.75 * i as f64 * Z, 0., 0., 0.);
        bodies.push(b);
    }
    c.stage = "settled-column";
    for _ in 0..SLEEP_WARMUP + 4 {
        step(c, &mut world, &mut bodies);
    }
    for b in &bodies[1..] {
        c.require("initial-sleep", b.id, b.sleeping);
    }
    let mut top = model;
    top.id = n as u64 + 2;
    let offset = if mode == "aligned" {
        O
    } else {
        side * (0.19 * X + 0.12 * Y)
    };
    place(
        &mut top,
        (n as f64 * 0.75 + 0.25 + dh) * Z + offset,
        if mode == "aligned" { 0. } else { 0.37 },
        if mode == "tilt" { 0.035 } else { 0. },
        0.,
    );
    let id = top.id;
    let weight = top.mass.kg * G;
    bodies.push(top);
    let mut hit = false;
    c.stage = "additional-load";
    for i in 1..=DEADLINE {
        let f = step(c, &mut world, &mut bodies);
        crate::statics::check_advance(c, &f);
        let j = impulse(&f, id - 1, id);
        if !hit && j.z > 0. {
            c.require("first-impact", id, i == 14);
            hit = true;
        }
        if !hit || mode != "tilt" {
            for (before, b) in f.before[1..=n].iter().zip(&bodies[1..=n]) {
                c.vector("quiet-lower[m]", b.id, b.center(), before.center(), 1e-8);
                c.vector("quiet-v[m/s]", b.id, b.linear, O, 1e-8);
                c.vector("quiet-spin[rad/s]", b.id, b.angular, O, 1e-8);
            }
        }
        if c.first_rule.is_some() {
            return;
        }
        if i == DEADLINE {
            for k in 1..=n + 1 {
                c.vector(
                    "transmitted-load[Ns]",
                    k,
                    impulse(&f, k as u64, k as u64 + 1),
                    weight * DT * (n + 2 - k) as f64 * Z,
                    1e-6,
                );
            }
        }
    }
    c.require("top-contact", id, hit);
    stable(c, &mut world, &mut bodies);
}

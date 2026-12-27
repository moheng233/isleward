use crate::{
    Case, Checks, Tier,
    world::{Frame, SUBSTEP_DT, SUBSTEPS, World, cuboid},
};
use glam::{DQuat, DVec3, IVec3};
use isleward_physics::{
    Body, CELL, Collider, DT,
    geometry::{Geometry, cell_colliders},
};
use std::f64::consts::FRAC_PI_4;
use voxel::{Shape, Symbol, VoxelModel};

const X: DVec3 = DVec3::X;
const Y: DVec3 = DVec3::Y;
const Z: DVec3 = DVec3::Z;
const O: DVec3 = DVec3::ZERO;
const U: DVec3 = DVec3::new(1.5, -2., 0.75);
const G: f64 = 9.81;
const H: f64 = CELL / 2.;

pub(crate) fn geometry(cells: impl IntoIterator<Item = (IVec3, Symbol)>) -> Geometry {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    for (p, s) in cells {
        edit.set(p, s).unwrap();
    }
    edit.publish();
    Geometry::compile(&model.snapshot(), None, |_| 1000.)
}

fn panel(hole: bool) -> Vec<(IVec3, Symbol)> {
    let mut cells = Vec::new();
    for x in -4..4 {
        for y in -4..4 {
            if !hole || !(-2..2).contains(&x) || !(-2..2).contains(&y) {
                cells.push((IVec3::new(x, y, -1), Symbol::cube(1)));
            }
        }
    }
    cells
}

pub(crate) fn wedge() -> Body {
    let mut cells = Vec::new();
    let slope = Symbol::from_geometry(Shape::RampUpXPos as u8, 1);
    for x in -4..4 {
        for y in -4..4 {
            for z in -4..-x {
                cells.push((
                    IVec3::new(x, y, z),
                    if z == -x - 1 { slope } else { Symbol::cube(1) },
                ));
            }
        }
    }
    let g = geometry(cells);
    let mut b = cuboid(1, DVec3::splat(0.5), 500., O, U);
    b.mass = g.mass();
    b.colliders = g.colliders().into();
    b
}

fn motion(c: &mut Checks, b: &Body, p: DVec3, v: DVec3, q: DQuat) {
    c.vector("surface-x[m]", b.id, b.center(), p, 1e-5);
    c.vector("surface-v[m/s]", b.id, b.linear, v, 1e-8);
    c.vector("surface-w[rad/s]", b.id, b.angular, O, 1e-8);
    c.scalar(
        "surface-rotation[rad]",
        b.id,
        (b.pose.rotation * q.conjugate()).to_scaled_axis().length(),
        0.,
        1e-8,
    );
}

fn reaction(c: &mut Checks, f: &Frame, upper: u64, n: DVec3, expected: DVec3, t: f64) {
    let mut j = O;
    let mut first = f64::INFINITY;
    for r in &f.contacts {
        let pair = [r.first.min(r.second), r.first.max(r.second)];
        c.require("surface-pair", r.time, pair[1] == pair[0] + 1);
        if pair[1] != upper {
            continue;
        }
        let s = if r.second == upper { 1. } else { -1. };
        c.vector("surface-normal", upper, s * r.normal, n, 1e-10);
        j += s * (r.normal * r.normal_impulse + r.friction_impulse);
        first = first.min(r.time);
    }
    c.scalar("surface-first[s]", upper, first, t, DT * 1e-6);
    c.vector(
        "surface-J[Ns]",
        upper,
        j,
        expected,
        1e-8 * f.before[(upper - 1) as usize].mass.kg,
    );
}

fn plate(kind: &str) -> Body {
    let half = 0.5 * (X + Y) + H * Z;
    let mut b = cuboid(1, half, 125., O, U);
    b.mass.center = -H * Z;
    b.colliders = match kind {
        "single" => vec![Collider::cuboid(-half - H * Z, half - H * Z)],
        "split" => vec![
            Collider::cuboid(-half - H * Z, 0.5 * Y),
            Collider::cuboid(-0.5 * Y - CELL * Z, half - H * Z),
        ],
        "cells" => panel(false)
            .into_iter()
            .flat_map(|(p, s)| cell_colliders(p, s))
            .collect(),
        "chunks" | "reverse" => {
            let g = geometry(panel(false));
            b.mass = g.mass();
            let mut leaves = g.colliders();
            assert!(leaves.len() > 1);
            if kind == "reverse" {
                leaves.reverse();
            }
            leaves
        }
        _ => unreachable!(),
    }
    .into();
    b
}

fn impact(c: &mut Checks, mut base: Body, n: DVec3, closing: bool) -> Vec<[Body; 2]> {
    let q = if n == Z {
        DQuat::IDENTITY
    } else {
        DQuat::from_rotation_y(FRAC_PI_4)
    };
    let (m, p) = if n == Z {
        (125., -H * Z)
    } else {
        (500., -(X + Z) / 6.)
    };
    c.scalar("base-mass[kg]", 1, base.mass.kg, m, 1e-10);
    c.vector("base-center[m]", 1, base.center(), p, 1e-12);
    if n == Z {
        for axis in [X, Y, Z] {
            let d = if axis == Z { 2. } else { 1. + CELL * CELL };
            c.vector(
                "plate-I[kg.m2]",
                axis,
                base.mass.inertia * axis,
                m * d / 12. * axis,
                1e-10,
            );
        }
    }
    let sign = if closing { 1. } else { -1. };
    let hit = DT / 2.;
    let start = (H + 3. * hit) * n;
    base.linear = U + sign * n;
    let mut load = cuboid(2, 0.25 * (X + Y) + H * Z, 50., start, U - 2. * sign * n);
    load.pose.rotation = q;
    let mut bodies = [base, load];
    let mut world = World::default();
    let common = if bodies[0].prescribed {
        U + n
    } else {
        U + (m - 100.) / (m + 50.) * n
    };
    let mut trace = Vec::new();
    for tick in 1..=4 {
        let f = world.step(c, &mut bodies);
        if closing && tick == 1 {
            reaction(c, &f, 2, n, 50. * (common - U + 2. * n), hit);
        }
        if !closing {
            c.require("separating-no-impulse", 2, f.contacts.is_empty());
        }
        let time = tick as f64 * DT;
        for (i, (x, v, rot)) in [
            (p, U + sign * n, DQuat::IDENTITY),
            (start, U - 2. * sign * n, q),
        ]
        .into_iter()
        .enumerate()
        {
            let (pos, vel) = if closing {
                (x + v * hit + common * (time - hit), common)
            } else {
                (x + v * time, v)
            };
            motion(c, &bodies[i], pos, vel, rot);
        }
        trace.push(bodies.clone());
    }
    trace
}

fn partition(c: &mut Checks, kind: &str) {
    let reference = impact(c, plate("single"), Z, true);
    if kind == "single" {
        return;
    }
    let actual = impact(c, plate(kind), Z, true);
    for (tick, (a, b)) in reference.iter().zip(actual).enumerate() {
        c.tick = tick + 1;
        for (x, y) in a.iter().zip(b) {
            c.vector("partition-x[m]", x.id, y.center(), x.center(), 1e-5);
            c.vector("partition-v[m/s]", x.id, y.linear, x.linear, 1e-8);
            c.vector("partition-w[rad/s]", x.id, y.angular, x.angular, 1e-8);
            c.scalar(
                "partition-rotation[rad]",
                x.id,
                (y.pose.rotation * x.pose.rotation.conjugate())
                    .to_scaled_axis()
                    .length(),
                0.,
                1e-8,
            );
            c.require("partition-sleep", x.id, y.sleeping == x.sleeping);
        }
    }
}

fn opening(c: &mut Checks, wide: bool) {
    let mut deck = plate("chunks");
    deck.prescribed = true;
    let h = if wide { 3. * CELL } else { CELL };
    let mut load = cuboid(2, h * (X + Y) + H * Z, 50., H * Z, U);
    load.gravity = -G * Z;
    let mut bodies = [deck, load];
    let mut world = World::default();
    for tick in 1..=20 {
        if tick == 3 {
            let frame = geometry(panel(true));
            bodies[0].colliders = frame.colliders().into();
            bodies[0].mass = frame.mass();
        }
        let f = world.step(c, &mut bodies);
        let k = if wide || tick <= 2 {
            0.
        } else {
            (tick - 2) as f64
        };
        if k == 0. {
            reaction(c, &f, 2, Z, 50. * G * DT * Z, 0.);
            if tick >= 3 {
                for row in &f.contacts {
                    let p = row.point - U * ((tick - 1) as f64 * DT + row.time);
                    c.require(
                        "no-support-inside-hole",
                        p,
                        p.x.abs().max(p.y.abs()) >= 2. * CELL - 1e-10,
                    );
                }
            }
        } else {
            c.require(
                "free-through-hole",
                2,
                f.contacts.is_empty() && !bodies[1].sleeping,
            );
        }
        motion(
            c,
            &bodies[1],
            U * (tick as f64 * DT) + (H - 0.5 * G * DT * k * (k * DT + SUBSTEP_DT)) * Z,
            U - G * DT * k * Z,
            DQuat::IDENTITY,
        );
    }
    if !wide {
        c.require(
            "cleared-frame",
            2,
            (bodies[1].center() - bodies[0].pose.translation).z + H < -CELL,
        );
    }
}

fn loaded_slide(c: &mut Checks, lateral: f64) {
    let mut base = wedge();
    base.prescribed = true;
    let q = DQuat::from_rotation_y(FRAC_PI_4);
    let n = q * Z;
    let downhill = q * X;
    let mut bodies = vec![base];
    let start = -0.25 * downhill;
    let mut v = downhill + lateral * Y;
    for i in 0..2 {
        let mut b = cuboid(
            2 + i,
            0.25 * (X + Y) + H * Z,
            50.,
            start + (1. + 2. * i as f64) * H * n,
            U + v,
        );
        b.pose.rotation = q;
        b.gravity = -G * Z;
        bodies.push(b);
    }
    let mut world = World::default();
    let mut p = start;
    for _ in 1..=12 {
        let f = world.step(c, &mut bodies);
        let mut dv = O;
        let normal = G * SUBSTEP_DT * n.z;
        for _ in 0..SUBSTEPS {
            let free = v + downhill * normal;
            let drag = 0.65 * normal * free.normalize();
            dv += normal * n - drag;
            v = free - drag;
            p += (U + v) * SUBSTEP_DT;
        }
        reaction(c, &f, 2, n, 100. * dv, 0.);
        reaction(c, &f, 3, n, 50. * dv, 0.);
        for b in &bodies[1..] {
            motion(
                c,
                b,
                p + if b.id == 2 { H * n } else { 3. * H * n },
                U + v,
                q,
            );
        }
    }
}

pub(crate) fn register(out: &mut Vec<Case>) {
    for kind in ["single", "split", "cells", "chunks", "reverse"] {
        out.push(Case::new(
            "PVS-SURFACE-001",
            format!("plate={kind}"),
            Tier::Full,
            move |c| partition(c, kind),
        ));
    }
    for wide in [false, true] {
        out.push(Case::new(
            "PVS-SURFACE-002",
            format!("wide={wide}"),
            Tier::Full,
            move |c| opening(c, wide),
        ));
    }
    for prescribed in [false, true] {
        for closing in [false, true] {
            out.push(Case::new(
                "PVS-SURFACE-003",
                format!("prescribed={prescribed},closing={closing}"),
                Tier::Full,
                move |c| {
                    let mut b = wedge();
                    b.prescribed = prescribed;
                    impact(c, b, (X + Z).normalize(), closing);
                },
            ));
        }
    }
    for lateral in [0., 0.5] {
        out.push(Case::new(
            "PVS-SURFACE-004",
            format!("lateral={lateral}"),
            Tier::Full,
            move |c| loaded_slide(c, lateral),
        ));
    }
}

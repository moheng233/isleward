use super::*;
use std::f64::consts::{FRAC_PI_4, SQRT_2};

#[cfg(test)]
mod tests;

const CARRIER: f64 = 500.;
const CARGO: f64 = 50.;
const H: f64 = CELL / 2.;
const A: f64 = 1.5 * CELL;
const D: f64 = SQRT_2 / 6.;
const SPEED: f64 = 1.6;
const CLOSING: f64 = 0.6;

struct Impact {
    hit: f64,
    u: DVec3,
    t: DVec3,
    relative: DVec3,
    fixed: bool,
    normal: f64,
    spin: f64,
    cop: f64,
    j: DVec3,
}

pub(super) fn register(out: &mut Vec<Case>) {
    for arm in [-0.2, 0., 0.2] {
        for fixed in [false, true] {
            for reverse in [false, true] {
                let quick = arm == 0.2 && !fixed && !reverse;
                out.push(Case::new(
                    "PVS-RECOIL-001",
                    format!("arm={arm},fixed={fixed},reverse={reverse}"),
                    if quick { Tier::Quick } else { Tier::Full },
                    move |c| slide(c, arm, fixed, reverse),
                ));
            }
        }
    }
}

fn slide(c: &mut Checks, arm: f64, fixed: bool, reverse: bool) {
    let mut ramp = wedge();
    let q = DQuat::from_rotation_y(FRAC_PI_4);
    let (n, t) = (q * Z, q * X);
    let u = if reverse { U } else { O };
    ramp.prescribed = fixed;
    ramp.linear = u;
    c.scalar("recoil-mass[kg]", 1, ramp.mass.kg, CARRIER, 1e-10);
    c.vector("recoil-center[m]", 1, ramp.center(), -D * n, 1e-12);
    let ib = CARRIER / 9.;
    let il = CARGO * (A * A + H * H) / 3.;
    c.vector("recoil-I[kg.m2]", 1, ramp.mass.inertia * Y, ib * Y, 1e-10);
    let hit = DT / 2.;
    let relative = SPEED * t - CLOSING * n;
    let x = arm - MU * (H + D);
    // 从半刻的指定力臂与入射速度反推，确保前两个重力子步不改变碰撞条件。
    let initial = relative + G * hit * Z;
    let start = x * t + H * n - relative * hit - 0.5 * G * hit * (hit - SUBSTEP_DT) * Z;
    let mut load = cuboid(2, DVec3::new(A, 2. * CELL, H), CARGO, start, u + initial);
    load.gravity = -G * Z;
    load.pose.rotation = q;
    let mut bodies = [ramp, load];
    if reverse {
        bodies.reverse();
    }
    // 整个承压面法向共速要求两体角速度相同。两条力矩式相加先消去压力中心。
    let compliance = 1. / CARGO + if fixed { 0. } else { 1. / CARRIER };
    let spin_per_j = if fixed { 0. } else { arm / (ib + il) };
    let normal = CLOSING / (compliance + x * spin_per_j);
    let spin = spin_per_j * normal;
    let cop = x + MU * H - il * spin_per_j;
    let j = normal * (n - MU * t);
    c.require(
        "interior-load",
        cop,
        (cop - x).abs() < A && cop.abs() < SQRT_2 / 2.,
    );
    c.require(
        "sliding-impact",
        arm,
        SPEED - MU * normal * compliance - (H + D) * spin > 0.,
    );
    let mut world = World::default();
    let mut p = CARGO * initial;
    for tick in 1..=10 {
        let f = step(c, &mut world, &mut bodies);
        let base = &bodies[usize::from(reverse)];
        let top = &bodies[usize::from(!reverse)];
        let received = impulse(&f, 1, 2);
        p -= CARGO * G * DT * Z;
        if fixed {
            p += received;
            c.vector(
                "locked-wedge[m]",
                1,
                base.center(),
                u * (DT * f64::from(tick)) - D * n,
                1e-10,
            );
        }
        let actual = CARGO * (top.linear - u) + CARRIER * (base.linear - u);
        c.vector(
            "recoil-P[Ns]",
            tick,
            actual,
            p,
            1e-9 + 1e-10 * CARGO * (SPEED + CLOSING),
        );
        c.require(
            "loaded-wedge",
            tick,
            received.dot(base.pose.rotation * n) > 0.,
        );
        c.require(
            "downhill",
            tick,
            (top.linear - base.linear).dot(base.pose.rotation * t) > 0.,
        );
        if tick == 1 {
            check_impact(
                c,
                &f,
                tick,
                Impact {
                    hit,
                    u,
                    t,
                    relative,
                    fixed,
                    normal,
                    spin,
                    cop,
                    j,
                },
            );
        }
    }
}

fn check_impact(c: &mut Checks, f: &Frame, tick: i32, expected: Impact) {
    let Impact {
        hit,
        u,
        t,
        relative,
        fixed,
        normal,
        spin,
        cop,
        j,
    } = expected;
    let Some(first) = boundaries(f)
        .flat_map(|view| view.iter())
        .find(|phase| phase.rows.iter().any(|r| r.net.normal_impulse > 0.))
    else {
        c.require("wedge-impact", tick, false);
        return;
    };
    c.scalar("recoil-first[s]", 2, first.time, hit, DT * 1e-6);
    c.require(
        "wedge-impact",
        format_args!("t={}:{:?}", first.time, first.kind),
        first.kind == PhaseKind::Impact,
    );
    let mut weighted = O;
    let mut sum = O;
    for row in first.rows {
        let d = row.net;
        let sign = if d.first == 1 { 1. } else { -1. };
        sum += sign * (d.normal_impulse * d.normal + d.friction_impulse);
        weighted += d.normal_impulse * (d.point - u * first.time);
    }
    c.vector("recoil-J[Ns]", 2, sum, j, 1e-6);
    c.vector("pressure-center[m]", 2, weighted / normal, cop * t, 1e-6);
    for m in first.solved {
        let v = if m.id == 2 {
            relative + j / CARGO
        } else if fixed {
            O
        } else {
            -j / CARRIER
        };
        c.vector("recoil-v[m/s]", m.id, m.linear, u + v, 1e-8);
        c.vector("recoil-w[rad/s]", m.id, m.angular, spin * Y, 1e-8);
    }
}

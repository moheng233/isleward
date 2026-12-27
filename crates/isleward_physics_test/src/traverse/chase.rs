use super::*;
use std::f64::consts::FRAC_PI_4;

pub(super) fn register(out: &mut Vec<Case>) {
    for mode in ["catch", "parallel", "bypass"] {
        for ratio in [1., 4.] {
            for reverse in [false, true] {
                let quick = mode == "catch" && ratio == 4. && !reverse;
                out.push(Case::new(
                    "PVS-CHASE-001",
                    format!("mode={mode},ratio={ratio},reverse={reverse}"),
                    if quick { Tier::Quick } else { Tier::Full },
                    move |c| chase(c, mode, ratio, reverse),
                ));
            }
        }
    }
}

fn chase(c: &mut Checks, mode: &str, ratio: f64, reverse: bool) {
    let q = DQuat::from_rotation_y(FRAC_PI_4);
    let (t, n) = (q * X, q * Z);
    let kg = [25., 25. * ratio];
    let speed = [if mode == "parallel" { 0.5 } else { 2. }, 0.5];
    let gap = 0.1375;
    let s = [-0.45, -0.45 + 2. * CELL + gap];
    let offset = if mode == "bypass" { 1.5 * CELL } else { 0. };
    let u = if reverse { U } else { O };
    let mut ramp = wedge();
    ramp.prescribed = true;
    ramp.linear = u;
    let start = |i: usize| s[i] * t + (2. * i as f64 - 1.) * offset * Y + 0.5 * CELL * n;
    let load = |i: usize| {
        let mut b = cuboid(
            i as u64 + 2,
            CELL * (X + Y + 0.5 * Z),
            kg[i],
            start(i),
            u + speed[i] * t,
        );
        b.pose.rotation = q;
        b.gravity = -G * Z;
        b
    };
    let mut bodies = [ramp, load(0), load(1)];
    if reverse {
        bodies.reverse();
    }
    let mut world = World::default();
    let hit = if mode == "catch" {
        gap / (speed[0] - speed[1])
    } else {
        f64::INFINITY
    };
    let common = (speed[0] + ratio * speed[1]) / (1. + ratio);
    let j = kg[1] * (common - speed[1]);
    let dv = G * DT * (n.z * (1. - MU));
    let mut first = None;
    for tick in 1..=18 {
        let f = step(c, &mut world, &mut bodies);
        let k = f64::from(tick);
        let time = k * DT;
        let impact = time >= hit && time - DT < hit;
        for r in f.contacts.iter().filter(|r| r.first != 1 && r.second != 1) {
            c.require("chase-no-ghost", r.time, mode == "catch");
            first.get_or_insert((k - 1.) * DT + r.time);
        }
        c.vector(
            "chase-transfer[Ns]",
            tick,
            impulse(&f, 2, 3),
            if impact { j * t } else { O },
            1e-6,
        );
        for i in 0..2 {
            let id = i as u64 + 2;
            let b = bodies.iter().find(|b| b.id == id).unwrap();
            let distance = speed[i] * time.min(hit)
                + common * (time - hit).max(0.)
                + 0.5 * dv * k * (time + SUBSTEP_DT);
            let v = if time < hit { speed[i] } else { common } + dv * k;
            c.require("on-incline", id, (s[i] + distance).abs() + CELL < 0.5 / n.z);
            c.vector(
                "chase-ground[Ns]",
                id,
                impulse(&f, 1, id),
                kg[i] * G * DT * n.z * (n - MU * t),
                1e-6,
            );
            c.vector("chase-v[m/s]", id, b.linear, u + v * t, 1e-6);
            c.vector(
                "chase-x[m]",
                id,
                b.center(),
                start(i) + time * u + distance * t,
                1e-5,
            );
            c.vector("chase-w[rad/s]", id, b.angular, O, 1e-6);
            c.vector(
                "chase-turn[rad]",
                id,
                (b.pose.rotation * q.conjugate()).to_scaled_axis(),
                O,
                1e-6,
            );
        }
    }
    if hit.is_finite() {
        c.scalar(
            "chase-first[s]",
            3,
            first.unwrap_or(f64::INFINITY),
            hit,
            DT * 1e-6,
        );
    } else {
        c.require("chase-clear", mode, first.is_none());
        if mode == "bypass" {
            c.require(
                "overtaken",
                mode,
                18. * DT * (speed[0] - speed[1]) > s[1] - s[0],
            );
        }
    }
}

use super::*;

pub(super) fn register(out: &mut Vec<Case>) {
    for withdrawal in [false, true] {
        out.push(Case::new(
            "PVS-TREE-001",
            format!("withdraw-loaded={withdrawal}"),
            Tier::Quick,
            move |c| tree(c, withdrawal),
        ));
    }
    for (n, mode, x, tier) in [
        (2, "points", 0., Tier::Full),
        (2, "points", 0.75, Tier::Quick),
        (2, "points", -0.75, Tier::Full),
        (2, "points", 2., Tier::Quick),
        (2, "points", -2., Tier::Full),
        (2, "pads", 0.75, Tier::Quick),
        (2, "pads", 2., Tier::Full),
        (2, "withdraw", 0., Tier::Quick),
        (2, "mixed", 0.75, Tier::Full),
        (3, "lowered", 0.75, Tier::Full),
        (3, "pads", 0.75, Tier::Full),
        (4, "pads", 0.75, Tier::Full),
        (8, "pads", 0.75, Tier::Full),
        (16, "pads", 0.75, Tier::Full),
    ] {
        out.push(Case::new(
            "PVS-BRIDGE-001",
            format!("n={n},mode={mode},x={x}"),
            tier,
            move |c| bridge(c, n, mode, x),
        ));
    }
}

fn tree(c: &mut Checks, withdrawal: bool) {
    const CUTS: [(u64, u64, &[u64]); 5] = [
        (1, 2, &[2, 3, 4, 5, 6]),
        (2, 3, &[3, 5]),
        (2, 4, &[4, 6]),
        (3, 5, &[5]),
        (4, 6, &[6]),
    ];
    let mut bodies = vec![
        fixed(cuboid(1, DVec3::new(3., 1., 0.25), 0., -0.25 * Z, O)),
        weighted(cuboid(2, DVec3::new(2.5, 0.75, 0.25), 200., 0.25 * Z, O)),
    ];
    for (i, sign) in [-1., 1.].into_iter().enumerate() {
        let id = i as u64 + 3;
        bodies.push(weighted(cuboid(
            id,
            DVec3::new(1., 0.75, 0.25),
            50.,
            sign * 1.25 * X + 0.75 * Z,
            O,
        )));
        bodies.push(weighted(cube(
            id + 2,
            (i + 1) as f64 * 100.,
            sign * 1.5 * X + 1.5 * Z,
            O,
        )));
    }
    let mut world = World::default();
    for stage in 0..=if withdrawal { 1 } else { 2 } {
        if stage != 0 {
            let removed = if withdrawal || stage == 2 { 4 } else { 6 };
            bodies.retain(|b| b.id != removed);
        }
        let f = world.step(c, &mut bodies);
        let falling = |id| stage == 1 && withdrawal && id == 6;
        for (old, b) in f.before.iter().zip(&f.after) {
            let v = if falling(b.id) { -G * DT * Z } else { O };
            translate(c, b, old.center(), v);
            if falling(b.id) {
                c.require("released-awake", b.id, !b.sleeping);
            }
        }
        for row in &f.contacts {
            let (a, b) = pair(row);
            c.require(
                "live-tree-edge",
                format_args!("{a}:{b}"),
                !falling(b) && CUTS.iter().any(|&(l, h, _)| (l, h) == (a, b)),
            );
        }
        for (a, b, branch) in CUTS {
            let mut load = Load::default();
            for row in f.contacts.iter().filter(|r| pair(r) == (a, b)) {
                load.add(row, b, O);
            }
            let mut kg = 0.;
            let mut first = O;
            for part in f
                .before
                .iter()
                .filter(|p| branch.contains(&p.id) && !falling(p.id))
            {
                kg += part.mass.kg;
                first += part.mass.kg * part.center();
            }
            load.check(c, format_args!("{a}:{b}"), kg, first, G * DT);
        }
    }
}

const BEAM: u64 = 100;
const HALF_SPAN: f64 = 1.5;

fn bridge(c: &mut Checks, n: u64, mode: &str, x: f64) {
    let width = 0.5 / n as f64;
    let support_x = |i: u64| HALF_SPAN * (2. * (i - 1) as f64 / (n - 1) as f64 - 1.);
    let mut bodies = vec![weighted(cuboid(
        BEAM,
        DVec3::new(4., 0.75, 0.25),
        200.,
        x * X + 0.25 * Z,
        O,
    ))];
    for i in 1..=n {
        let p = support_x(i) * X;
        if mode == "points" {
            // 沿体对角线立起；最高点是唯一顶点，而非用窄面近似点支座。
            let mut point = fixed(cube(i, 0., p - 0.5 * 3_f64.sqrt() * Z, O));
            point.pose.rotation = DQuat::from_rotation_arc(DVec3::ONE.normalize(), Z);
            bodies.push(point);
            continue;
        }
        let half = DVec3::new(width, 0.5, 0.25);
        let gap = if mode == "lowered" && i == 2 {
            0.125
        } else {
            0.
        };
        let pad = cuboid(i, half, 50., p - (0.25 + gap) * Z, O);
        if mode == "mixed" && i == 1 {
            bodies.push(weighted(pad));
            bodies.push(fixed(cuboid(101, half, 0., p - 0.75 * Z, O)));
        } else {
            bodies.push(fixed(pad));
        }
    }
    let mut world = World::default();
    let f = world.step(c, &mut bodies);
    if x.abs() > HALF_SPAN + width {
        let near = if x > 0. { 2 } else { 1 };
        tip(c, &f, near, x.signum());
        return;
    }
    for (old, b) in f.before.iter().zip(&f.after).filter(|(_, b)| !b.prescribed) {
        translate(c, b, old.center(), O);
    }
    let mut reaction = Load::default();
    let mut external = Load::default();
    for row in &f.contacts {
        let (pad, other) = pair(row);
        if mode == "mixed" && (pad, other) == (1, 101) {
            external.add(row, 1, O);
            continue;
        }
        c.require("support-edge", pad, (1..=n).contains(&pad) && other == BEAM);
        if mode == "points" {
            c.vector("tip-position[m]", pad, row.point, support_x(pad) * X, 1e-8);
        } else {
            let p = (row.point - support_x(pad) * X).abs();
            c.require(
                "inside-pad",
                pad,
                p.x <= width + 1e-8 && p.y <= 0.5 + 1e-8 && p.z <= 1e-8,
            );
        }
        c.scalar(
            "upward-J[Ns]",
            pad,
            impulse(row, BEAM).z,
            row.normal_impulse,
            J_NS,
        );
        reaction.add(row, BEAM, O);
        if mode != "mixed" || pad != 1 {
            external.add(row, BEAM, O);
        }
    }
    reaction.check(c, BEAM, 200., 200. * x * X, G * DT);
    match mode {
        "points" => {
            let weight = 200. * G;
            let left = weight * (HALF_SPAN - x) / (2. * HALF_SPAN);
            for (i, r) in [(1, left), (2, weight - left)] {
                c.scalar("reaction[N]", i, pressure(&f, i, BEAM) / DT, r, J_NS / DT);
            }
        }
        "mixed" => external.check(c, "ground", 250., (200. * x - 50. * HALF_SPAN) * X, G * DT),
        "lowered" => c.require("no-gap-support", 2, pressure(&f, 2, BEAM) == 0.),
        "withdraw" => {
            bodies.retain(|b| b.id != 2);
            let f = world.step(c, &mut bodies);
            tip(c, &f, 1, 1.);
        }
        "pads" => (),
        _ => unreachable!(),
    }
}

fn tip(c: &mut Checks, f: &Frame, near: u64, sign: f64) {
    let beam = &f.after[0];
    c.require("pivot-loaded", near, pressure(f, near, BEAM) > 0.);
    c.require("far-end-free", 3 - near, pressure(f, 3 - near, BEAM) == 0.);
    c.require("tip-awake", BEAM, !beam.sleeping && beam.linear.z < -1e-6);
    c.require(
        "tilt-to-load",
        BEAM,
        beam.angular.y * sign > 1e-6 && (beam.pose.rotation * X).z * sign < 0.,
    );
}

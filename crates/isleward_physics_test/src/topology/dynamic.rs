use super::*;
use crate::reference::friction;

pub(super) fn register(out: &mut Vec<Case>) {
    let mut add = |params, check: Box<dyn Fn(&mut Checks)>| {
        out.push(Case::new("PVS-DYNAMIC-001", params, Tier::Full, check));
    };
    for sign in [-1., 1.] {
        add(
            format!("bridge={sign}"),
            Box::new(move |c| crossing(c, sign)),
        );
    }
    for closed in [false, true] {
        for clearance in [0., 0.001] {
            add(
                format!("closed={closed},clearance={clearance}"),
                Box::new(move |c| slot(c, closed, clearance)),
            );
        }
    }
    for branch in [false, true] {
        for impact in [false, true] {
            add(
                format!("branch={branch},impact={impact}"),
                Box::new(move |c| {
                    lateral(c, branch, impact, None);
                }),
            );
        }
    }
    for branch in [false, true] {
        out.push(Case::new(
            "PVS-FRICTION-001",
            format!("branch={branch}"),
            Tier::Quick,
            move |c| reduced(c, branch),
        ));
        for moving in [false, true] {
            out.push(Case::new(
                "PVS-ISO-002",
                format!("branch={branch},moving={moving}"),
                Tier::Full,
                move |c| isolated_lateral(c, branch, moving),
            ));
        }
    }
}

fn crossing(c: &mut Checks, sign: f64) {
    let arm = 1.5;
    let mut x = -0.75 * sign;
    let mut v = sign * 5.;
    let mut bodies = vec![
        weighted(cuboid(3, DVec3::new(3., 0.75, 0.25), 200., 0.25 * Z, O)),
        weighted(cuboid(
            4,
            DVec3::new(0.5, 0.5, 0.25),
            50.,
            x * X + 0.75 * Z,
            v * X,
        )),
    ];
    for (id, p) in [(1, -arm), (2, arm)] {
        let mut foot = fixed(cube(id, 0., p * X - 0.5 * 3_f64.sqrt() * Z, O));
        foot.pose.rotation = DQuat::from_rotation_arc(DVec3::ONE.normalize(), Z);
        bodies.push(foot);
    }
    let mut world = World::default();
    let mut seen = [false; 2];
    for _ in 0..60 {
        let f = world.step(c, &mut bodies);
        friction::check(c, &f);
        let normal = 50. * G * DT;
        let total = 250. * G * DT;
        let mut tangent = 0.;
        let mut moment = 0.;
        // 每段先施加支撑与制动冲量，力臂取段首箱体位置。
        let mut centers = [O; SUBSTEPS];
        for center in &mut centers {
            *center = x * X + 0.75 * Z;
            let drag = sign * (0.65 * G * SUBSTEP_DT).min(v.abs());
            tangent += 50. * drag;
            moment += 50. * (G * SUBSTEP_DT * x + drag * 0.75);
            v -= drag;
            x += v * SUBSTEP_DT;
        }
        let mut supports = Load::default();
        let mut load = Load::default();
        for row in &f.contacts {
            match pair(row) {
                (1 | 2, 3) => supports.add(row, 3, O),
                (3, 4) => {
                    let k = (0..SUBSTEPS)
                        .rfind(|&i| row.time >= i as f64 * SUBSTEP_DT)
                        .unwrap();
                    load.add(row, 4, centers[k]);
                }
                other => c.require("bridge-edge", format_args!("{other:?}"), false),
            }
        }
        c.vector("deck-J[Ns]", 3, supports.j, total * Z - tangent * X, J_NS);
        c.vector("deck-L[Nms]", 3, supports.moment, -moment * Y, 1e-6);
        c.vector("cargo-J[Ns]", 4, load.j, normal * Z - tangent * X, J_NS);
        c.vector("cargo-L[Nms]", 4, load.moment, O, 1e-6);
        for (id, side) in [(1, -1.), (2, 1.)] {
            let expected = 0.5 * (total + side * moment / arm);
            c.scalar("leg-J[Ns]", id, pressure(&f, id, 3), expected, J_NS);
        }
        seen[usize::from(moment > 0.)] = true;
        translate(c, &bodies[0], 0.25 * Z, O);
        motion(c, &bodies[1], x * X + 0.75 * Z, v * X);
    }
    c.require(
        "crossed-and-stopped",
        4,
        seen == [true; 2] && v == 0. && x * sign > 0.,
    );
}

fn slot(c: &mut Checks, closed: bool, clearance: f64) {
    let mut bodies = vec![
        cube(1, 100., -X, 3. * X),
        cube(2, 100., O, O),
        cube(3, 100., X, O),
    ];
    if closed {
        bodies.push(fixed(cube(4, 0., 2. * X, O)));
    }
    for (id, side) in [(5, -1.), (6, 1.)] {
        bodies.push(fixed(cuboid(
            id,
            DVec3::new(2.5, 0.25, 0.5),
            0.,
            side * (0.75 + clearance) * Y,
            O,
        )));
    }
    let f = once(c, bodies);
    let speed = if closed { 0. } else { 1. };
    for i in 0..3 {
        translate(c, &f.after[i], f.before[i].center(), speed * X);
        let id = i as u64 + 1;
        c.scalar(
            "slot-J[Ns]",
            id,
            pressure(&f, id, id + 1),
            300. - id as f64 * 100. * speed,
            J_NS,
        );
    }
    for r in &f.contacts {
        let (a, b) = pair(r);
        c.require(
            "axial-contact",
            format_args!("{a}:{b}@{}s Jn={}Ns", r.time, r.normal_impulse),
            b == a + 1 && b <= 4 && r.time == 0.,
        );
    }
}

fn stack() -> Vec<Body> {
    let mut bodies = vec![fixed(cuboid(1, DVec3::new(3., 3., 0.25), 0., -0.25 * Z, O))];
    for (id, sign) in [(2, -1.), (3, 1.)] {
        bodies.push(weighted(cube(id, 100., sign * X + 0.5 * Z, O)));
    }
    bodies.push(weighted(cuboid(
        4,
        DVec3::new(2., 0.75, 0.25),
        200.,
        1.25 * Z,
        O,
    )));
    for (id, sign) in [(5, -1.), (6, 1.)] {
        bodies.push(weighted(cube(id, 100., sign * X + 2. * Z, O)));
    }
    bodies
}

fn striker(target: &Body, impact: bool) -> Body {
    cuboid(
        7,
        DVec3::splat(0.25) + 0.25 * Y,
        50.,
        target.center() - Y,
        if impact { 4. * Y } else { -4. * Y },
    )
}

fn reduced(c: &mut Checks, branch: bool) {
    let mut bodies = stack();
    let target = if branch { 5 } else { 2 };
    bodies.push(striker(&bodies[target - 1], true));
    bodies.retain(|b| b.id != 3 && b.id != 6);
    let f = World::default().step(c, &mut bodies);
    for (a, b) in [(1, 2), (2, 4), (4, 5), (target as u64, 7)] {
        c.require(
            "loaded-path",
            format_args!("{a}:{b}"),
            pressure(&f, a, b) > 0.,
        );
    }
    friction::check(c, &f);
}

fn lateral(c: &mut Checks, branch: bool, impact: bool, remote: Option<bool>) -> Frame {
    let mut bodies = stack();
    let mut world = World::default();
    for _ in 0..2 {
        let f = world.step(c, &mut bodies);
        friction::check(c, &f);
        for id in [2, 3] {
            c.scalar("preload[Ns]", id, pressure(&f, 1, id), 300. * G * DT, J_NS);
        }
    }
    let target = if branch { 5 } else { 2 };
    bodies.push(striker(&bodies[target - 1], impact));
    if let Some(moving) = remote {
        let far = 100. * Y;
        bodies.push(cube(1001, 100., far, if moving { 3. * X } else { O }));
        bodies.push(cube(1002, 100., far + (1. + 1.5 * DT) * X, O));
    }
    let f = world.step(c, &mut bodies);
    friction::check(c, &f);
    let j = pressure(&f, target as u64, 7);
    if !impact {
        c.require("no-hit", 7, j == 0.);
        for (b, old) in bodies[1..6].iter().zip(&f.before[1..6]) {
            translate(c, b, old.center(), O);
        }
        return f;
    }
    let struck = &bodies[target - 1];
    c.require(
        "lateral-hit",
        7,
        j > 0. && !struck.sleeping && struck.linear.y > 0.,
    );
    let mut external = O;
    let mut shear = O;
    for row in &f.contacts {
        let (a, b) = pair(row);
        if a == 1 {
            external += impulse(row, b);
        }
        if (a, b) == if branch { (4, 5) } else { (2, 4) } {
            shear += impulse(row, 4);
        }
        if b == 7 {
            c.require("hit-target", a, a == target as u64);
        }
    }
    c.require("transmitted", 4, shear.y > 0.);
    let mut momentum = O;
    let mut energy = 0.;
    for b in &bodies[1..7] {
        momentum += b.mass.kg * b.linear;
        let omega = b.pose.rotation.conjugate() * b.angular;
        energy += 0.5 * (b.mass.kg * b.linear.length_squared() + omega.dot(b.mass.inertia * omega));
    }
    c.vector(
        "lateral-p[kg.m/s]",
        target,
        momentum,
        200. * Y - 600. * G * DT * Z + external,
        1e-9 + 1e-10 * (200. + 600. * G * DT),
    );
    c.require(
        "impact-dissipation",
        energy,
        energy < 400. + 0.5 * 600. * (G * DT).powi(2),
    );
    f
}

fn isolated_lateral(c: &mut Checks, branch: bool, moving: bool) {
    let base = lateral(c, branch, true, None);
    let actual = lateral(c, branch, true, Some(moving));
    let mut first = None;
    for row in &actual.contacts {
        let (a, b) = pair(row);
        c.require(
            "disjoint",
            format_args!("{a}:{b}"),
            b <= 7 || (a, b) == (1001, 1002),
        );
        if a == 1001 {
            first.get_or_insert(row.time);
        }
    }
    if moving {
        c.require(
            "far-time",
            1001,
            first.is_some_and(|t| (t / DT - 0.5).abs() < 1e-6),
        );
        c.scalar("far-J[Ns]", 1001, pressure(&actual, 1001, 1002), 150., J_NS);
    } else {
        c.require("far-static", 1001, first.is_none());
    }
    for b in &base.after {
        let id = b.id;
        let a = actual.after.iter().find(|a| a.id == id).unwrap();
        c.vector("iso-v[m/s]", id, a.linear, b.linear, 1e-6);
        c.vector("iso-omega[rad/s]", id, a.angular, b.angular, 1e-6);
        c.vector("iso-position[m]", id, a.center(), b.center(), 1e-5);
        c.scalar(
            "iso-turn[rad]",
            id,
            a.pose.rotation.angle_between(b.pose.rotation),
            0.,
            1e-6,
        );
        c.require("iso-sleep", id, a.sleeping == b.sleeping);
        for other in id + 1..=7 {
            let exchange = |f: &Frame| -> DVec3 {
                f.contacts
                    .iter()
                    .filter(|r| pair(r) == (id, other))
                    .map(|r| impulse(r, id))
                    .sum()
            };
            c.vector(
                "iso-J[Ns]",
                format_args!("{id}:{other}"),
                exchange(&actual),
                exchange(&base),
                J_NS,
            );
        }
    }
}

use super::*;

pub(super) fn register(out: &mut Vec<Case>) {
    for (n, mode, tier) in [
        (4, "balanced", Tier::Quick),
        (6, "balanced", Tier::Full),
        (4, "couple", Tier::Quick),
        (4, "missing", Tier::Quick),
        (6, "biased", Tier::Full),
    ] {
        out.push(Case::new(
            "PVS-STAR-001",
            format!("arms={n},mode={mode}"),
            tier,
            move |c| star(c, n, mode),
        ));
    }
    for closing in [true, false] {
        out.push(Case::new(
            "PVS-LOOP-001",
            format!("ring=closing-{closing}"),
            Tier::Quick,
            move |c| ring(c, closing),
        ));
    }
    for squeeze in [1., 0.5] {
        out.push(Case::new(
            "PVS-LOOP-001",
            format!("clamp-g={squeeze}"),
            Tier::Full,
            move |c| clamp(c, squeeze),
        ));
    }
}

fn star(c: &mut Checks, n: usize, mode: &str) {
    let mut bodies = vec![cuboid(1, DVec3::splat(2.), 100., O, O)];
    for (i, axis) in [X, -X, Y, -Y, Z, -Z].into_iter().take(n).enumerate() {
        if mode == "missing" && axis == X {
            continue;
        }
        let speed = if mode == "biased" && axis == -X {
            6.
        } else {
            3.
        };
        // 偏心力臂的下界 1.625 - 0.25 m 大于摩擦抵消力矩的极限 0.65 × 2 m。
        let offset = if mode == "couple" {
            1.625 * Z.cross(axis)
        } else {
            O
        };
        bodies.push(cuboid(
            i as u64 + 2,
            DVec3::splat(0.25),
            100.,
            2.25 * axis + offset,
            -speed * axis,
        ));
    }
    let f = once(c, bodies);
    for row in &f.contacts {
        c.require("core-only", pair(row).1, pair(row).0 == 1);
    }
    let mut p = O;
    let mut scale = 0.;
    let mut energy = 0.;
    for (old, b) in f.before.iter().zip(&f.after) {
        let w = b.pose.rotation.conjugate() * b.angular;
        p += b.mass.kg * (b.linear - old.linear);
        scale += b.mass.kg * old.linear.length();
        energy += 0.5
            * (b.mass.kg * (b.linear.length_squared() - old.linear.length_squared())
                + w.dot(b.mass.inertia * w));
        if mode == "balanced" {
            translate(c, b, old.center(), O);
        }
        if b.id == 1 {
            continue;
        }
        let first = f.contacts.iter().find(|r| pair(r) == (1, b.id));
        c.scalar(
            "first-J[s]",
            b.id,
            first.map_or(f64::NAN, |r| r.time),
            0.,
            1e-13,
        );
        c.require(
            "spoke-braked",
            b.id,
            old.linear.dot(old.linear - b.linear) > 0.,
        );
        if mode == "balanced" {
            c.scalar("spoke-J[Ns]", b.id, pressure(&f, 1, b.id), 300., J_NS);
        }
    }
    c.vector("delta-p[kg.m/s]", "star", p, O, 1e-9 + 1e-10 * scale);
    c.require("impact-dissipates", "star", energy < 0.);
    let core = &f.after[0];
    match mode {
        "couple" => {
            c.vector("couple-v[m/s]", 1, core.linear, O, 1e-6);
            c.vector(
                "tilt[rad/s]",
                1,
                core.angular.reject_from_normalized(Z),
                O,
                1e-6,
            );
            c.require(
                "positive-turn",
                1,
                core.angular.z > 1e-6 && (core.pose.rotation * X).y > 0.,
            );
        }
        "biased" | "missing" => {
            c.require(
                "unbalanced-kick",
                1,
                core.linear.x > 1e-6 && core.center().x > 0.,
            );
            c.vector(
                "side-v[m/s]",
                1,
                core.linear.reject_from_normalized(X),
                O,
                1e-6,
            );
            c.vector("omega[rad/s]", 1, core.angular, O, 1e-6);
        }
        "balanced" => (),
        _ => unreachable!(),
    }
}

fn ring(c: &mut Checks, closing: bool) {
    let mut bodies = Vec::new();
    for (i, sign) in [-1., 1.].into_iter().enumerate() {
        let v = (if closing { -3. } else { 3. }) * sign * Y;
        bodies.push(cuboid(
            1 + i as u64,
            DVec3::new(1.5, 0.25, 0.5),
            100.,
            sign * 1.25 * Y,
            v,
        ));
        bodies.push(cuboid(
            3 + i as u64,
            DVec3::new(0.25, 1., 0.5),
            100.,
            sign * 1.25 * X,
            O,
        ));
    }
    let f = once(c, bodies);
    for (old, b) in f.before.iter().zip(&f.after) {
        translate(c, b, old.center(), if closing { O } else { old.linear });
    }
    if !closing {
        return c.require("ring-released", "ring", f.contacts.is_empty());
    }
    for plate in [1, 2] {
        let js = [3, 4].map(|post| pressure(&f, plate, post));
        c.require("ring-closed", plate, js.iter().all(|&j| j > 0.));
        c.scalar("plate-J[Ns]", plate, js[0] + js[1], 300., J_NS);
    }
}

fn clamp(c: &mut Checks, squeeze: f64) {
    let mut bodies = vec![weighted(cube(1, 100., O, O))];
    for (i, sign) in [-1., 1.].into_iter().enumerate() {
        let mut jaw = cuboid(
            2 + i as u64,
            DVec3::new(0.25, 0.5, 0.5),
            100.,
            sign * 0.75 * X,
            O,
        );
        jaw.gravity = G * (0.5 * Z - sign * squeeze * X);
        bodies.push(jaw);
    }
    let mut world = World::default();
    let f = world.step(c, &mut bodies);
    // 两侧合计竖直驱动恰好抵消载荷；每侧可传递 min(mg/2, μN)。
    let transfer = (0.65 * squeeze).min(0.5);
    for (old, b) in f.before.iter().zip(&f.after) {
        let dv = if b.id == 1 {
            2. * transfer - 1.
        } else {
            0.5 - transfer
        };
        translate(c, b, old.center(), dv * G * DT * Z);
        if b.id != 1 {
            c.scalar(
                "jaw-J[Ns]",
                b.id,
                pressure(&f, 1, b.id),
                100. * squeeze * G * DT,
                J_NS,
            );
        }
    }
    if transfer < 0.5 {
        return;
    }
    for jaw in &mut bodies[1..] {
        jaw.gravity.x = 0.;
    }
    let released = world.step(c, &mut bodies);
    for (old, b) in released.before.iter().zip(&released.after) {
        translate(c, b, old.center(), b.gravity * DT);
    }
    c.scalar(
        "released-J[Ns]",
        "jaws",
        released.contacts.iter().map(|r| r.normal_impulse).sum(),
        0.,
        J_NS,
    );
}

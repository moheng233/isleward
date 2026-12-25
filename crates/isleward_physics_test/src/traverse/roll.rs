use super::*;
use isleward_physics::solver::audit::Substep;
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_4};

const PROFILE: [(i32, i32); 8] = [
    (-3, -7),
    (3, -7),
    (7, -3),
    (7, 3),
    (3, 7),
    (-3, 7),
    (-7, 3),
    (-7, -3),
];

pub(super) fn register(out: &mut Vec<Case>) {
    for pass in [false, true] {
        for reverse in [false, true] {
            for moving in [false, true] {
                let quick = !pass && !reverse && !moving;
                out.push(Case::new(
                    "PVS-ROLL-001",
                    format!("pass={pass},reverse={reverse},moving={moving}"),
                    if quick { Tier::Quick } else { Tier::Full },
                    move |c| roll(c, pass, reverse, moving),
                ));
            }
        }
    }
}

fn valley(u: DVec3) -> Body {
    let mut cells = Vec::new();
    for x in -16..16 {
        let z = if x < 0 { -1 - x } else { x };
        let shape = if x < 0 {
            Shape::RampUpXPos
        } else {
            Shape::RampUpXNeg
        };
        for y in -6..6 {
            cells.push((IVec3::new(x, y, z), Symbol::from_geometry(shape as u8, 1)));
            cells.push((IVec3::new(x, y, z - 1), Symbol::cube(1)));
        }
    }
    let g = geometry(cells);
    Body {
        id: 1,
        mass: g.mass(),
        colliders: g.colliders().into(),
        pose: Pose::IDENTITY,
        linear: u,
        angular: O,
        prescribed: true,
        sleeping: false,
        gravity: O,
    }
}

fn ring(b: &Body, origin: DVec3) -> [DVec3; 8] {
    PROFILE.map(|(x, z)| {
        b.center() - origin + b.pose.rotation * (0.5 * CELL * DVec3::new(x as f64, 0., z as f64))
    })
}

fn surface(p: DVec3) -> f64 {
    let a = p.abs();
    (a.x.max(a.z) - 3.5 * CELL)
        .max((a.x + a.z - 5. * CELL) * FRAC_1_SQRT_2)
        .max(a.y - 2. * CELL)
}

fn front(m: Motion, sign: f64, dt: f64) -> DVec3 {
    let q = DQuat::from_rotation_y(m.angular.y * dt) * m.pose.rotation;
    PROFILE
        .map(|(x, z)| q * (0.5 * CELL * DVec3::new(x as f64, 0., z as f64)))
        .into_iter()
        .max_by(|a, b| (sign * a.x).total_cmp(&(sign * b.x)))
        .unwrap()
}

fn state(states: &[Motion], id: u64) -> Motion {
    *states.iter().find(|m| m.id == id).unwrap()
}

fn first_impact(c: &mut Checks, prev: &Substep, hit: &Substep) {
    let (a, b) = (state(&prev.after, 2), state(&prev.after, 3));
    let gap = |t: f64| {
        (b.center.x - a.center.x) + (b.linear.x - a.linear.x) * t + front(b, -1., t).x
            - front(a, 1., t).x
    };
    let dt = hit.time - prev.time;
    let mut lo = 0.;
    let mut hi = dt + DT * 1e-6;
    c.require("roll-bracket", hit.time, gap(lo) > 0. && gap(hi) <= 0.);
    for _ in 0..52 {
        let mid = (lo + hi) * 0.5;
        if gap(mid) > 0. {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    c.scalar("roll-first[s]", 2, hit.time, prev.time + hi, DT * 1e-6);
    c.scalar("roll-contact-gap[m]", hit.time, gap(dt), 0., 1e-8);
    let (a, b) = (state(&hit.before, 2), state(&hit.before, 3));
    let (ra, rb) = (front(a, 1., 0.), front(b, -1., 0.));
    let close = (a.linear + a.angular.cross(ra) - b.linear - b.angular.cross(rb)).x;
    c.require(
        "rolling-in",
        hit.time,
        close > 0. && a.angular.y > 0. && b.angular.y < 0. && a.linear.x > b.linear.x,
    );
    // 镜像接触棱的切向点速相同，截去四个直角三角形后绕轴的单位质量惯量为 1609/246 格²。
    let kg = 41. * 4. * CELL.powi(3) * 1000.;
    let inertia = kg * CELL.powi(2) * 1609. / 246.;
    let expected = close / (2. / kg + (ra.z.powi(2) + rb.z.powi(2)) / inertia);
    let mut j = O;
    for row in &hit.rows {
        let d = row.net;
        if d.normal_impulse == 0. {
            continue;
        }
        c.require("isolated-hit", d.time, d.first != 1 && d.second != 1);
        c.require(
            "horizontal-in-cone",
            d.normal,
            (d.normal.cross(X)).length() <= MU * d.normal.x.abs(),
        );
        j += if d.second == 3 { 1. } else { -1. }
            * (d.normal * d.normal_impulse + d.friction_impulse);
    }
    c.vector("roll-exchange[Ns]", hit.time, j, expected * X, kg * 1e-8);
    for (m, r, sign) in [(a, ra, -1.), (b, rb, 1.)] {
        let solved = state(&hit.solved, m.id);
        c.vector(
            "roll-kick[m/s]",
            m.id,
            solved.linear,
            m.linear + sign * expected / kg * X,
            1e-8,
        );
        c.vector(
            "roll-spin[rad/s]",
            m.id,
            solved.angular,
            m.angular + sign * r.z * expected / inertia * Y,
            1e-8,
        );
    }
}

fn roll(c: &mut Checks, pass: bool, reverse: bool, moving: bool) {
    let u = if moving { U } else { O };
    let load = |id, dir: f64| {
        let center = 1.5 * (Z - dir * X)
            + 3.5 * CELL * FRAC_1_SQRT_2 * (Z + dir * X)
            + if pass { dir * 3. * CELL * Y } else { O };
        let mut b = drum(id, center);
        b.pose.rotation = DQuat::from_rotation_y(dir * FRAC_PI_4);
        b.pose.translation = center - b.pose.rotation * b.mass.center;
        b.linear = u;
        b
    };
    let mut bodies = [valley(u), load(2, 1.), load(3, -1.)];
    if reverse {
        for b in &mut bodies {
            std::sync::Arc::make_mut(&mut b.colliders).reverse();
        }
        bodies.reverse();
    }
    let mut world = World::default();
    let mut hit = None;
    let mut overlap = false;
    let mut spin = [0.; 2];
    let mut edges = [[false; 8]; 2];
    let mut exchange = O;
    for tick in 1..=90 {
        let f = step(c, &mut world, &mut bodies);
        let origin = f64::from(tick) * DT * u;
        let left = bodies.iter().find(|b| b.id == 2).unwrap();
        let right = bodies.iter().find(|b| b.id == 3).unwrap();
        for (index, sub) in f.audit.substeps.iter().enumerate() {
            for row in &sub.rows {
                let d = row.net;
                if d.normal_impulse == 0. {
                    continue;
                }
                for (i, id) in [2, 3].into_iter().enumerate() {
                    if d.first != id && d.second != id {
                        continue;
                    }
                    let m = sub.before.iter().find(|m| m.id == id).unwrap();
                    let p = m.pose.rotation.conjugate() * (d.point - m.center);
                    c.scalar("drum-surface[m]", id, surface(p), 0., 1e-8);
                    if (d.first == 1 || d.second == 1) && hit.is_none() {
                        for (k, (x, z)) in PROFILE.into_iter().enumerate() {
                            let q = 0.5 * CELL * DVec3::new(x as f64, 0., z as f64);
                            edges[i][k] |= (p - q).cross(Y).length() < 1e-8;
                        }
                    }
                }
                if d.first == 1 || d.second == 1 {
                    continue;
                }
                c.require("no-side-contact", d.time, !pass);
                if hit.is_none() {
                    if index > 0 {
                        first_impact(c, &f.audit.substeps[index - 1], sub);
                    } else {
                        c.require("missed-previous-step", tick, false);
                    }
                    hit = Some(tick);
                }
            }
        }
        exchange += impulse(&f, 2, 3);
        let mut fronts = [0.; 2];
        for (i, b) in [left, right].into_iter().enumerate() {
            let dir = if i == 0 { 1. } else { -1. };
            let old = f.before.iter().find(|a| a.id == b.id).unwrap();
            if hit.is_none() {
                spin[i] += dir
                    * (b.pose.rotation * old.pose.rotation.conjugate())
                        .to_scaled_axis()
                        .y;
                c.scalar(
                    "planar-roll[m]",
                    b.id,
                    (b.center() - origin).y,
                    if pass { dir * 3. * CELL } else { 0. },
                    1e-5,
                );
            }
            let points = ring(b, origin);
            for p in points {
                c.scalar(
                    "roll-ramp-depth[m]",
                    b.id,
                    ((p.x.abs() - p.z) * FRAC_1_SQRT_2).max(0.),
                    0.,
                    1e-10,
                );
            }
            fronts[i] = points
                .iter()
                .map(|p| dir * p.x)
                .fold(f64::NEG_INFINITY, f64::max);
        }
        if hit.is_none() {
            let mirrored =
                (left.center() - origin) * DVec3::new(-1., if pass { -1. } else { 1. }, 1.);
            c.vector(
                "roll-mirror[m]",
                tick,
                right.center() - origin,
                mirrored,
                1e-5,
            );
        }
        if !pass {
            c.require("unmissed-fronts", tick, fronts[0] + fronts[1] <= 1e-10);
        }
        overlap |= fronts[0] + fronts[1] > CELL;
    }
    for i in 0..2 {
        c.require(
            "roll-switches",
            i,
            edges[i].iter().filter(|v| **v).count() >= 3 && spin[i] > FRAC_PI_4,
        );
    }
    if pass {
        c.require(
            "side-pass",
            overlap,
            overlap && hit.is_none() && exchange == O,
        );
    } else {
        c.require(
            "roll-hit",
            exchange,
            hit.is_some_and(|k| k < 90) && exchange.x > 0.,
        );
    }
}

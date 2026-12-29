use crate::{
    Case, Checks, Tier,
    ledger::{Phases, phases},
    statics::SLEEP_WARMUP,
    world::{Frame, SUBSTEP_DT, SUBSTEPS, World, cube, cuboid, once},
};
use glam::{DQuat, DVec3};
use isleward_physics::{
    Body, DT,
    broad_phase::{BroadPhase, Pair},
    solver::ContactDiagnostic,
};
use std::f64::consts::PI;

const X: DVec3 = DVec3::X;
const Y: DVec3 = DVec3::Y;
const Z: DVec3 = DVec3::Z;
const ZERO: DVec3 = DVec3::ZERO;
const BAND_M: f64 = 1e-8;
const CLOCK_S: f64 = 1e-13;

#[cfg(test)]
mod phase_tests;

fn broad(c: &mut Checks, bodies: &[Body], now: &[[usize; 2]], swept: &[[usize; 2]]) {
    let mut linear = BroadPhase::default();
    let mut tree = BroadPhase::bp2();
    let mut timed = BroadPhase::default();
    for (dt, indices) in [(0., now), (DT, swept), (0., now)] {
        let expected: Vec<_> = indices
            .iter()
            .map(|&[a, b]| Pair { a, b, ca: 0, cb: 0 })
            .collect();
        c.require(
            "BP1-leaf-set",
            dt,
            linear.pairs_linear(bodies, dt) == expected,
        );
        c.require("BP2-leaf-set", dt, tree.pairs(bodies, dt) == expected);
        let actual = timed.pairs(bodies, dt);
        c.require(
            "BP3-subset",
            dt,
            actual.iter().all(|p| expected.contains(p)),
        );
        if dt == 0. {
            c.require("BP3-instant", dt, actual == expected);
        }
    }
}

#[derive(Clone, Copy)]
struct Hit {
    pair: [u64; 2],
    time: f64,
    impulse: DVec3,
}

fn axial(a: u64, time: f64, impulse: f64) -> Hit {
    Hit {
        pair: [a, a + 1],
        time,
        impulse: impulse * X,
    }
}

fn events(c: &mut Checks, f: &Frame, expected: &[Hit], time_error: f64, j_error: f64) {
    event_rows(c, f, &f.contacts, expected, time_error, j_error);
}

fn event_rows(
    c: &mut Checks,
    f: &Frame,
    rows: &[ContactDiagnostic],
    expected: &[Hit],
    time_error: f64,
    j_error: f64,
) {
    let mut sums = vec![ZERO; expected.len()];
    let mut first = vec![None; expected.len()];
    let mut previous = 0.;
    let mut extra = 0.;
    let steps = &f.audit.substeps;
    let mut committed = (0..steps.len())
        .flat_map(|index| {
            phases(steps, index)
                .expect("incomplete event sample")
                .iter()
        })
        .filter(|phase| !phase.rows.is_empty())
        .enumerate()
        .flat_map(|(solve, phase)| {
            phase
                .committed()
                .map(move |(index, source)| (solve, phase, index, source))
        });
    for row in rows {
        let (solve, phase, index, source) = committed.next().expect("unobserved committed row");
        assert_eq!(source.net, *row, "misordered committed row {index}");
        let pair = [row.first.min(row.second), row.first.max(row.second)];
        let at = format_args!("{}:{}@{}", pair[0], pair[1], row.time);
        c.require("event-order", at, (previous..=DT).contains(&row.time));
        previous = row.time;
        c.require("positive-Jn", at, row.normal_impulse > 0.);
        let Some(k) = expected
            .iter()
            .position(|h| h.pair == pair && (h.time - row.time).abs() <= time_error)
        else {
            let point_v = |id| {
                let b = phase.before.iter().find(|b| b.id == id).unwrap();
                b.linear + b.angular.cross(row.point - b.center)
            };
            let vn = (point_v(row.second) - point_v(row.first)).dot(row.normal);
            let seed = source.seed_normal;
            let diagnostic = &f.solves[solve];
            assert_eq!((diagnostic.time, diagnostic.pass), (row.time, phase.kind));
            c.scalar(
                "outside-stage-Jn[Ns]",
                format_args!(
                    "{at}:{:?}:row={index}:vn={vn:e}:seed={seed:e}:iters={}:stab={}",
                    phase.kind, diagnostic.iterations, diagnostic.stabilization_iterations
                ),
                row.normal_impulse,
                0.,
                0.,
            );
            extra += row.normal_impulse + row.friction_impulse.length();
            continue;
        };
        first[k].get_or_insert(row.time);
        let sign = if row.first == pair[0] { 1. } else { -1. };
        sums[k] += sign * (row.normal * row.normal_impulse + row.friction_impulse);
    }
    c.scalar("outside-stage-sum[Ns]", "all", extra, 0., 0.);
    let mut stages = 0;
    for (i, h) in expected.iter().enumerate() {
        let at = format_args!("{}:{}@{}", h.pair[0], h.pair[1], h.time);
        c.scalar(
            "first-J[s]",
            at,
            first[i].unwrap_or(f64::NAN),
            h.time,
            time_error,
        );
        c.vector("stage-J[Ns]", at, sums[i], h.impulse, j_error);
        if h.time > 0. && h.time < DT && !expected[..i].iter().any(|e| e.time == h.time) {
            stages += 1;
        }
    }
    c.require(
        "sweep-after-dv",
        f.stats.sweep_queries,
        f.stats.sweep_queries > stages,
    );
}

fn linear(c: &mut Checks, f: &Frame, hits: &[Hit], clock: f64) {
    let (dv, impulse_ns) = if f.after.len() <= 2 {
        (1e-8, 1e-8)
    } else {
        (1e-6, 1e-6)
    };
    events(c, f, hits, clock, impulse_ns);
    for (start, end) in f.before.iter().zip(&f.after) {
        let mut v = start.linear + start.gravity * DT;
        let mut p = start.center() + (start.linear + 0.5 * (DT + SUBSTEP_DT) * start.gravity) * DT;
        let mut dx = 1e-12 + dv * DT;
        for h in hits {
            if start.prescribed || !h.pair.contains(&start.id) {
                continue;
            }
            let sign = if h.pair[0] == start.id { -1. } else { 1. };
            let delta = sign * h.impulse / start.mass.kg;
            v += delta;
            p += delta * (DT - h.time);
            dx += delta.length() * clock;
        }
        c.vector("v[m/s]", end.id, end.linear, v, dv);
        c.vector("remaining-x[m]", end.id, end.center(), p, dx);
        c.vector("omega[rad/s]", end.id, end.angular, ZERO, 1e-6);
        c.scalar(
            "turn[rad]",
            end.id,
            end.pose.rotation.angle_between(DQuat::IDENTITY),
            0.,
            1e-7,
        );
    }
}

fn overlap_window(d: DVec3, v: DVec3, h: DVec3) -> Option<(f64, f64)> {
    let (mut lo, mut hi) = (0_f64, DT);
    for k in 0..3 {
        if v[k] == 0. {
            if d[k].abs() > h[k] {
                return None;
            }
            continue;
        }
        let a = (-h[k] - d[k]) / v[k];
        let b = (h[k] - d[k]) / v[k];
        lo = lo.max(a.min(b));
        hi = hi.min(a.max(b));
    }
    (lo <= hi).then_some((lo, hi))
}

fn translation(c: &mut Checks, wall: bool) {
    let half = if wall {
        DVec3::splat(1. / 16.)
    } else {
        DVec3::new(1. / 64., 0.5, 0.5)
    };
    let other = if wall {
        DVec3::new(1. / 16., 2., 2.)
    } else {
        half
    };
    let (u, v) = if wall { (80., 0.) } else { (48., -32.) };
    let a = cuboid(1, half, 1., -0.5 * X, u * X);
    let mut b = cuboid(2, other, 1., 0.5 * X, v * X);
    b.prescribed = wall;
    let d = b.center() - a.center();
    let (enter, leave) = overlap_window(d, b.linear - a.linear, half + other).unwrap();
    c.require(
        "mid-step-crossing",
        1,
        0. < enter && enter < leave && leave < DT,
    );
    if !wall {
        c.require(
            "both-sweeps-needed",
            1,
            overlap_window(d, -a.linear, half + other).is_none()
                && overlap_window(d, b.linear, half + other).is_none(),
        );
    }
    let bodies = vec![a, b];
    broad(c, &bodies, &[], &[[0, 1]]);
    let f = once(c, bodies);
    let j = if wall { u } else { (u - v) / 2. };
    linear(c, &f, &[axial(1, enter, j)], BAND_M / (u - v) + CLOCK_S);
}

fn crossing(c: &mut Checks, offset: f64) {
    let half = DVec3::splat(1. / 16.);
    let a = cuboid(1, half, 1., -0.25 * X, 60. * X);
    let b = cuboid(2, half, 1., -offset * Y, 60. * Y);
    let d = b.center() - a.center();
    let v = b.linear - a.linear;
    let h = 2. * half + DVec3::splat(BAND_M);
    c.require(
        "cross-both-axes",
        offset,
        (0..2).all(|i| d[i] * (d[i] + v[i] * DT) < 0.),
    );
    c.require(
        "disjoint-axis-windows",
        offset,
        overlap_window(d, v, h).is_none(),
    );
    let bodies = vec![a, b];
    broad(c, &bodies, &[], &[[0, 1]]);
    c.require(
        "BP3-disjoint",
        offset,
        BroadPhase::default().pairs(&bodies, DT).is_empty(),
    );
    let f = once(c, bodies);
    linear(c, &f, &[], CLOCK_S);
}

const LENGTH: f64 = 4.;
const WIDTH: f64 = 0.01;
const ANGLE: f64 = PI / 12.;
const SPIN: f64 = 10. * PI;

fn rod(c: &mut Checks, dual: bool, miss: bool) {
    let radius = LENGTH.hypot(WIDTH);
    let d = if miss { radius + 1e-4 } else { 3.92 };
    let half = DVec3::new(LENGTH, WIDTH, WIDTH);
    let mut a = cuboid(1, half, 1., ZERO, ZERO);
    a.pose.rotation = DQuat::from_rotation_z(-ANGLE);
    a.angular = SPIN * Z;
    let mut b = if dual {
        cuboid(2, half, 1., 2. * d * X, ZERO)
    } else {
        cuboid(
            2,
            DVec3::new(1. / 16., 2., 0.2),
            1.,
            (d + 1. / 16.) * X,
            ZERO,
        )
    };
    if dual {
        b.pose.rotation = DQuat::from_rotation_z(ANGLE);
        b.angular = -SPIN * Z;
    } else {
        b.prescribed = true;
    }
    let bodies = vec![a, b];
    broad(c, &bodies, &[], &[[0, 1]]);
    let support = |theta: f64| LENGTH * theta.cos().abs() + WIDTH * theta.sin().abs();
    c.require(
        "endpoints-clear",
        1,
        support(-ANGLE) < d && support(SPIN * DT - ANGLE) < d,
    );
    let f = once(c, bodies);
    if miss {
        c.require("full-orbit-clear", 1, d > radius + BAND_M);
        events(c, &f, &[], CLOCK_S, 0.);
        for (a, b) in f.before.iter().zip(&f.after) {
            c.vector("free-x[m]", b.id, b.center(), a.center(), 1e-12);
            c.vector("free-v[m/s]", b.id, b.linear, ZERO, 1e-8);
            c.vector("free-omega[rad/s]", b.id, b.angular, a.angular, 1e-8);
            let rotation = DQuat::from_scaled_axis(a.angular * DT) * a.pose.rotation;
            c.scalar(
                "free-turn[rad]",
                b.id,
                b.pose.rotation.angle_between(rotation),
                0.,
                1e-7,
            );
        }
        return;
    }
    // 两根杆关于 x=d 镜像，最外棱同高。首次接触解 L cos α + w sin α = d 的大角根。
    let angle = |x: f64| WIDTH.atan2(LENGTH) + (x / radius).acos();
    let t = (ANGLE - angle(d)) / SPIN;
    c.require("mid-arc-hit", 1, t > 0. && t < 0.5 * DT && LENGTH > d);
    let clock = (angle(d - BAND_M) - angle(d)) / SPIN + CLOCK_S;
    let inertia = radius * radius / 3.;
    let mu = if dual { 0. } else { 0.65 };
    // 单杆沿墙滑动；双杆镜像，切向点速相同，合冲量沿 X。质量均为 1 kg。
    let response = |x: f64| {
        let arm = (radius * radius - x * x).sqrt();
        let j = SPIN * arm / (1. + arm * (arm + mu * x) / inertia);
        let omega = SPIN - j * (arm + mu * x) / inertia;
        (j * (X + mu * Y), omega)
    };
    let (j, w) = response(d);
    let (early_j, early_w) = response(d - BAND_M);
    let impulse_ns = j.distance(early_j) + 1e-8;
    let dv = impulse_ns / f.before[0].mass.kg;
    let dw = (w - early_w).abs() + 1e-6;
    if dual {
        c.require("mirror-stick-cone", 1, angle(d - BAND_M).tan() < 0.65);
    } else {
        c.require("wall-tip-in-span", 1, (radius * radius - d * d).sqrt() < 2.);
        c.require("wall-slip", 1, w * d > j.y);
    }
    // 到换棱前支撑函数凹；换棱后其正向速度最多为 w·WIDTH，低于退离速度。
    c.require(
        "no-second-arc-hit",
        1,
        w > 0. && w * (DT - t) - angle(d) < PI / 2. && j.x > w * WIDTH,
    );
    events(
        c,
        &f,
        &[Hit {
            pair: [1, 2],
            time: t,
            impulse: j,
        }],
        clock,
        impulse_ns,
    );
    for (i, end) in f.after.iter().enumerate() {
        let sign = if i == 0 {
            1.
        } else if dual {
            -1.
        } else {
            0.
        };
        let v = -sign * j;
        let theta = sign * (-ANGLE + SPIN * t + w * (DT - t));
        let turn = end
            .pose
            .rotation
            .angle_between(DQuat::from_rotation_z(theta));
        c.vector("rod-v[m/s]", end.id, end.linear, v, dv);
        c.vector("rod-omega[rad/s]", end.id, end.angular, sign * w * Z, dw);
        c.scalar(
            "rod-turn[rad]",
            end.id,
            turn,
            0.,
            1e-7 + DT * dw + SPIN * clock,
        );
        c.vector(
            "rod-remaining-x[m]",
            end.id,
            end.center(),
            f.before[i].center() + (DT - t) * v,
            dv * DT + clock * j.length(),
        );
        if sign != 0. {
            let axis = end.pose.rotation.conjugate() * X;
            c.require(
                "rod-no-crossing",
                end.id,
                sign * (d - end.center().x) >= axis.abs().dot(half) - BAND_M,
            );
        }
    }
}

fn train_stage(c: &mut Checks, view: &Phases<'_>, i: usize, speed: f64, t: f64) {
    let Some(impact) = view.impact else {
        c.require("stage-impact", t, false);
        return;
    };
    let n = (i + 1) as f64;
    for (k, (pre, post)) in impact.before.iter().zip(impact.solved).enumerate() {
        let at = format_args!("t={t}:id={}", pre.id);
        let u = if k <= i { speed / n } else { 0. };
        let v = if k <= i + 1 { speed / (n + 1.) } else { 0. };
        c.vector("stage-pre[m/s]", at, pre.linear, u * X, 1e-6);
        c.vector("stage-post[m/s]", at, post.linear, v * X, 1e-6);
        c.vector("stage-omega[rad/s]", at, post.angular, ZERO, 1e-6);
        let net = view.step.after[k];
        c.vector("stage-net[m/s]", at, net.linear, v * X, 1e-6);
        c.vector("stage-net-omega[rad/s]", at, net.angular, ZERO, 1e-6);
    }
}

fn train(c: &mut Checks, gaps: &[f64]) {
    let speed = 12.;
    let mut bodies = vec![cube(1, 1., ZERO, speed * X)];
    let mut x = 0.;
    for (i, gap) in gaps.iter().enumerate() {
        x += 1. + gap;
        bodies.push(cube(i as u64 + 2, 1., x * X, ZERO));
    }
    broad(c, &bodies, &[], &[[0, 1]]);
    let f = once(c, bodies);
    let mut hits = Vec::new();
    let (mut t, mut clock) = (0., CLOCK_S);
    for (i, gap) in gaps.iter().enumerate() {
        let n = (i + 1) as f64;
        t += gap * n / speed;
        if t >= DT {
            break;
        }
        clock += BAND_M * n / speed;
        let pair = [i as u64 + 1, i as u64 + 2];
        let at = format_args!("{}:{}@{t}", pair[0], pair[1]);
        let arrival = f.audit.substeps.windows(2).position(|w| {
            w[0].sweep_limit
                .is_some_and(|[a, b]| [a.min(b), a.max(b)] == pair)
                && (w[1].time - t).abs() <= clock
        });
        c.require("recheck-frontier", at, arrival.is_some());
        if let Some(previous) = arrival {
            let view = phases(&f.audit.substeps, previous + 1).expect("incomplete train stage");
            c.scalar("frontier-time[s]", at, view.step.time, t, clock);
            train_stage(c, &view, i, speed, t);
        }
        let loss = speed / (n * (n + 1.));
        for k in 1..=i + 1 {
            hits.push(axial(k as u64, t, k as f64 * loss));
        }
    }
    c.require(
        "secondary-inside-tick",
        3,
        hits.iter().any(|h| h.pair == [2, 3]),
    );
    linear(c, &f, &hits, clock);
}

fn independent(c: &mut Checks, world: &mut World, bodies: &mut [Body], hits: &[Hit]) {
    let clock = BAND_M / 12. + CLOCK_S;
    let left = once(c, bodies[..2].to_vec());
    let right = once(c, bodies[2..].to_vec());
    let together = world.step(c, bodies);
    linear(c, &left, &hits[..1], clock);
    linear(c, &right, &hits[1..], clock);
    linear(c, &together, hits, clock);
    for (a, b) in bodies.iter().zip(left.after.iter().chain(&right.after)) {
        c.vector("independent-v[m/s]", a.id, a.linear, b.linear, 1e-6);
        c.vector("independent-x[m]", a.id, a.center(), b.center(), 1e-5);
        c.scalar(
            "independent-turn[rad]",
            a.id,
            a.pose.rotation.angle_between(b.pose.rotation),
            0.,
            1e-7,
        );
        c.vector("independent-omega[rad/s]", a.id, a.angular, b.angular, 1e-6);
        c.require("independent-sleep", a.id, a.sleeping == b.sleeping);
    }
}

fn adjacent_deadlines(c: &mut Checks, extra: f64) {
    let mut bodies = Vec::new();
    let mut isolated = Vec::new();
    let mut hits = Vec::new();
    for (id, gap, start) in [(1, 0.05, ZERO), (3, 0.05 + extra, 10. * Y)] {
        let pair = vec![
            cube(id, 1., start, 12. * X),
            cube(id + 1, 1., start + (1. + gap) * X, ZERO),
        ];
        let f = once(c, pair.clone());
        let hit = axial(id, gap / 12., 6.);
        linear(c, &f, &[hit], BAND_M / 12. + CLOCK_S);
        isolated.push(f.contacts[0].time);
        bodies.extend(pair);
        hits.push(hit);
    }
    let f = once(c, bodies);
    linear(c, &f, &hits, BAND_M / 12. + CLOCK_S);
    for (event, time) in hits.iter().zip(isolated) {
        for row in f.contacts.iter().filter(|r| event.pair.contains(&r.first)) {
            c.scalar("iso-time[s]", row.first, row.time, time, CLOCK_S);
        }
    }
}

fn regroup(c: &mut Checks) {
    let mut world = World::default();
    let mut bodies = [
        cube(1, 1., -1.05 * X, 12. * X),
        cube(2, 1., ZERO, ZERO),
        cube(3, 1., 1.2 * X, ZERO),
        cube(4, 1., 2.35 * X, -12. * X),
    ];
    independent(
        c,
        &mut world,
        &mut bodies,
        &[axial(1, DT / 4., 6.), axial(3, 3. * DT / 4., 6.)],
    );
    let t = (bodies[2].center().x - bodies[1].center().x - 1.) / 12.;
    c.scalar("join-time[s]", 2, t, DT / 2., BAND_M / 12. + CLOCK_S);
    let joint = world.step(c, &mut bodies);
    linear(
        c,
        &joint,
        &[axial(1, t, 6.), axial(2, t, 12.), axial(3, t, 6.)],
        BAND_M / 12. + CLOCK_S,
    );
    for (b, kick) in bodies.iter_mut().zip([-12., -6., 6., 12.]) {
        b.linear += kick * X;
    }
    let split = world.step(c, &mut bodies);
    linear(c, &split, &[], CLOCK_S);
    c.require(
        "groups-separated",
        2,
        bodies[2].center().x - bodies[1].center().x > 1.,
    );
    bodies[0].linear += 18. * X;
    bodies[3].linear -= 30. * X;
    let [a, b, d, e] = bodies.each_ref().map(|b| b.center().x);
    independent(
        c,
        &mut world,
        &mut bodies,
        &[
            axial(1, (b - a - 1.) / 12., 6.),
            axial(3, (e - d - 1.) / 24., 12.),
        ],
    );
}

fn wake_slide(c: &mut Checks, f: &Frame, rows: &[ContactDiagnostic]) {
    let weight = 9.81 * SUBSTEP_DT;
    let mu = 0.65;
    // 三个等质量箱同速，只有两个受重力；箱间静摩擦可重新分配地面载荷。
    let slowdown = 2. * mu * weight / 3.;
    let mut speed = 15. / 3.;
    let mut distance = 0.;
    let mut remaining = rows;
    for k in SUBSTEPS / 2..SUBSTEPS {
        let t = k as f64 * SUBSTEP_DT;
        let stage = f.audit.substeps.iter().find(|s| s.time == t).unwrap();
        let count = remaining.partition_point(|r| r.time == t);
        let (contacts, next) = remaining.split_at(count);
        remaining = next;
        let mut supports = [0.; 2];
        let mut floor = ZERO;
        let mut torque = (stage.before[1].center + stage.before[2].center).cross(-weight * Y);
        for row in contacts {
            let pair = (row.first.min(row.second), row.first.max(row.second));
            c.require("event-order", t, row.time == t);
            c.require("positive-Jn", t, row.normal_impulse > 0.);
            c.require(
                "slide-pair",
                t,
                matches!(pair, (1, 2) | (2, 3) | (2, 4) | (3, 4)),
            );
            if pair.1 != 4 || !matches!(pair.0, 2 | 3) {
                continue;
            }
            let sign = if row.first == 4 { 1. } else { -1. };
            let j = sign * (row.normal * row.normal_impulse + row.friction_impulse);
            c.vector(
                "sliding-J[Ns]",
                t,
                j,
                row.normal_impulse * (Y - mu * X),
                1e-6,
            );
            supports[pair.0 as usize - 2] += row.normal_impulse;
            floor += j;
            torque += row.point.cross(j);
        }
        c.require("both-supported", t, supports.iter().all(|&load| load > 0.));
        c.vector("floor-J[Ns]", t, floor, 2. * weight * (Y - mu * X), 1e-6);
        c.vector("external-moment[Nms]", t, torque, ZERO, 1e-6);
        speed -= slowdown;
        distance += speed * SUBSTEP_DT;
        let end = (k + 1) as f64 * SUBSTEP_DT;
        let arrival = f.audit.substeps.iter().find(|s| s.time == end).unwrap();
        let mut angular_momentum = ZERO;
        for (i, b) in stage.after[..3].iter().enumerate() {
            c.vector("v[m/s]", b.id, b.linear, speed * X, 1e-6);
            c.vector("omega[rad/s]", b.id, b.angular, ZERO, 1e-6);
            c.vector(
                "remaining-x[m]",
                b.id,
                arrival.before[i].center,
                (i as f64 - 1. + distance) * X,
                1e-12 + 1e-6 * DT,
            );
            c.scalar(
                "turn[rad]",
                b.id,
                arrival.before[i]
                    .pose
                    .rotation
                    .angle_between(DQuat::IDENTITY),
                0.,
                1e-7,
            );
            angular_momentum += b.center.cross(b.linear) + b.angular / 6.;
        }
        c.vector("angular-momentum[Nms]", t, angular_momentum, ZERO, 1e-6);
    }
    for b in &f.after[..3] {
        c.vector("final-v[m/s]", b.id, b.linear, speed * X, 1e-6);
        c.vector("final-omega[rad/s]", b.id, b.angular, ZERO, 1e-6);
    }
    let floor = &f.after[3];
    c.require(
        "fixed-floor",
        floor.id,
        floor.pose == f.before[3].pose && floor.linear == ZERO && floor.angular == ZERO,
    );
    c.require(
        "no-extra-slide-impulses",
        remaining.len(),
        remaining.is_empty(),
    );
}

fn wake(c: &mut Checks) {
    let mut world = World::default();
    let mut floor = cuboid(4, DVec3::new(0.75, 0.5, 1.), 1., 0.5 * X - Y, ZERO);
    floor.prescribed = true;
    let mut bodies = vec![cube(2, 1., ZERO, ZERO), cube(3, 1., X, ZERO), floor];
    for b in &mut bodies[..2] {
        b.gravity = -9.81 * Y;
    }
    let pairs = [[0, 1], [0, 2], [1, 2]];
    broad(c, &bodies, &pairs, &pairs);
    let hits: Vec<_> = (0..SUBSTEPS)
        .flat_map(|k| {
            [2, 3].map(|id| Hit {
                pair: [id, 4],
                time: k as f64 * SUBSTEP_DT,
                impulse: -9.81 * SUBSTEP_DT * Y,
            })
        })
        .collect();
    for _ in 0..=SLEEP_WARMUP {
        let rest = world.step(c, &mut bodies);
        linear(c, &rest, &hits, CLOCK_S);
    }
    for b in &bodies[..2] {
        c.require("initial-sleep", b.id, b.sleeping);
    }
    bodies.insert(0, cube(1, 1., -1.125 * X, 15. * X));
    let impact = world.step(c, &mut bodies);
    wake_impact(c, &bodies, impact, hits);
}

fn wake_impact(c: &mut Checks, bodies: &[Body], impact: Frame, mut hits: Vec<Hit>) {
    hits.retain(|h| h.time < DT / 2.);
    hits.extend([axial(1, DT / 2., 10.), axial(2, DT / 2., 5.)]);
    let clock = BAND_M / 15. + CLOCK_S;
    let steps = &impact.audit.substeps;
    let middle = steps.iter().position(|s| s.time == DT / 2.).unwrap();
    let nominal = phases(steps, middle).expect("incomplete wake boundary");
    let first_slide = impact.contacts.partition_point(|row| row.time < DT / 2.)
        + nominal.impact.map_or(0, |hit| hit.committed().count());
    let (collision, slide) = impact.contacts.split_at(first_slide);
    event_rows(c, &impact, collision, &hits, clock, 1e-6);
    wake_slide(c, &impact, slide);
    // 半刻的 Kick 已经扣除滑动摩擦，后到的冲击不能倒填这一刻。
    let hit = (0..=middle)
        .filter(|&i| DT / 2. - steps[i].time <= clock)
        .find_map(|i| {
            let phase = phases(steps, i).expect("incomplete wake arrival").impact?;
            phase
                .committed()
                .any(|(_, row)| matches!((row.net.first, row.net.second), (1, 2) | (2, 1)))
                .then_some((&steps[i], phase.solved))
        });
    c.require("stage-impact", DT / 2., hit.is_some());
    let (arrival, solved) = hit.unwrap_or((nominal.step, &nominal.step.incoming));
    for b in &solved[..3] {
        c.vector("impact-v[m/s]", b.id, b.linear, 5. * X, 1e-6);
        c.vector("impact-omega[rad/s]", b.id, b.angular, ZERO, 1e-6);
    }
    for k in 1..3 {
        c.require(
            "asleep-until-impact",
            bodies[k].id,
            impact
                .audit
                .substeps
                .iter()
                .take_while(|s| s.time < arrival.time)
                .all(|s| s.after[k].sleeping)
                && arrival.incoming[k].sleeping,
        );
        c.require(
            "awake-on-impact",
            bodies[k].id,
            !solved[k].sleeping && !arrival.after[k].sleeping,
        );
        c.require("awake-after-impact", bodies[k].id, !bodies[k].sleeping);
    }
}

pub(crate) fn register(out: &mut Vec<Case>) {
    const ID: &str = "PVS-CCD-001";
    for extra in [0., 4e-9] {
        out.push(Case::new(
            "PVS-CCD-002",
            format!("extra_m={extra}"),
            Tier::Full,
            move |c| adjacent_deadlines(c, extra),
        ));
    }
    for (scene, wall) in [("wall", true), ("plates", false)] {
        out.push(Case::new(
            ID,
            format!("scene={scene},relative_mps=80"),
            Tier::Quick,
            move |c| translation(c, wall),
        ));
    }
    for offset in [0.75, 0.500001] {
        out.push(Case::new(
            ID,
            format!("scene=cross,offset_m={offset}"),
            Tier::Quick,
            move |c| crossing(c, offset),
        ));
    }
    for dual in [false, true] {
        for miss in [false, true] {
            out.push(Case::new(
                ID,
                format!("scene=rod,rpm=300,dual={dual},miss={miss}"),
                Tier::Quick,
                move |c| rod(c, dual, miss),
            ));
        }
    }
    for gaps in [
        &[0.05, 0.025][..],
        &[0.025, 0.0125, 0.025, 0.01],
        &[0.05, 0.025, 0.05],
    ] {
        let values = gaps
            .iter()
            .map(f64::to_string)
            .collect::<Vec<_>>()
            .join("+");
        out.push(Case::new(
            ID,
            format!("scene=train,gaps_m={values}"),
            Tier::Quick,
            move |c| train(c, gaps),
        ));
    }
    out.push(Case::new(ID, "scene=regroup", Tier::Quick, regroup));
    out.push(Case::new(ID, "scene=wake", Tier::Quick, wake));
}

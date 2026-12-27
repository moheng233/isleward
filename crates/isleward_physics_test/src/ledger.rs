use crate::{
    Case, Checks, Tier,
    world::{Frame, SUBSTEP_DT, SUBSTEPS, World, cube, once},
};
use glam::{DMat3, DQuat, DVec3};
use isleward_physics::{
    Body, DT,
    solver::audit::{AttemptKind, Substep},
};
use std::collections::BTreeMap;

const ABS_NS: f64 = 1e-9;
const ABS_NMS: f64 = 1e-9;
const REL: f64 = 1e-10;
const MU: f64 = 0.65;

#[derive(Default)]
struct Exchange {
    impulse: DVec3,
    moment: DVec3,
    impulse_scale: f64,
    moment_scale: f64,
}

fn contact_totals(c: &mut Checks, s: &Substep, ids: &BTreeMap<u64, usize>) -> Vec<Exchange> {
    let mut sums: Vec<_> = (0..ids.len()).map(|_| Exchange::default()).collect();
    for (k, row) in s.rows.iter().enumerate() {
        let j = row.net;
        let n = j.normal;
        let a = ids[&j.first];
        let b = ids[&j.second];
        let at = format_args!("t={}:{}:{}:row={k}", s.time, j.first, j.second);
        c.require(
            "source",
            at,
            a != b && j.time == s.time && j.penetration.is_finite() && j.point.is_finite(),
        );
        c.scalar("normal-length", at, n.length(), 1., 1e-12);
        c.require(
            "compression",
            at,
            j.normal_impulse >= 0. && j.normal_impulse.is_finite(),
        );
        let tol = 1e-12 * (1. + j.normal_impulse.abs());
        c.scalar("tangent[Ns]", at, j.friction_impulse.dot(n), 0., tol);
        c.scalar(
            "cone[Ns]",
            at,
            (j.friction_impulse.length() - MU * j.normal_impulse).max(0.),
            0.,
            tol,
        );
        let impulse = n * j.normal_impulse + j.friction_impulse;
        for (i, center, load) in [(a, row.centers[0], -impulse), (b, row.centers[1], impulse)] {
            let sum = &mut sums[i];
            c.require("contact-center", at, center == s.before[i].center);
            let moment = (j.point - center).cross(load);
            sum.impulse += load;
            sum.moment += moment;
            sum.impulse_scale += load.length();
            sum.moment_scale += moment.length();
        }
    }
    sums
}

fn arrival(c: &mut Checks, body: &Body, i: usize, previous: Option<&Substep>, s: &Substep, h: f64) {
    let id = body.id;
    let at = format_args!("t={}:id={id}", s.time);
    let before = s.before[i];
    let incoming = s.fit_from.get(i).copied().unwrap_or(before);
    let (linear, angular) = if let Some(prev) = previous {
        let old = prev.after[i];
        let path = prev.path[i];
        let elapsed = s.time - prev.time;
        c.require(
            "path-origin",
            at,
            path.id == id && path.center == old.center && path.pose == old.pose,
        );
        c.vector(
            "remaining[m]",
            at,
            incoming.center,
            old.center + path.linear * elapsed,
            1e-10 + 16. * f64::EPSILON * (1. + old.center.length() + body.mass.center.length()),
        );
        let rotation = DQuat::from_scaled_axis(path.angular * elapsed) * old.pose.rotation;
        let error = incoming.pose.rotation * rotation.conjugate();
        c.scalar(
            "remaining[rad]",
            at,
            2. * error.xyz().length().atan2(error.w.abs()),
            0.,
            1e-10,
        );
        // 纠偏只影响飞行轨迹，不给下一边界引入额外动量。
        (old.linear, old.angular)
    } else {
        c.require(
            "initial-pose",
            at,
            incoming.pose == body.pose && incoming.center == body.center(),
        );
        if before.sleeping && !body.prescribed && !body.sleeping {
            (DVec3::ZERO, DVec3::ZERO)
        } else {
            (body.linear, body.angular)
        }
    };
    let dv = if body.prescribed {
        DVec3::ZERO
    } else {
        body.gravity * h
    };
    let impulse = body.mass.kg * dv;
    c.require(
        "free-flight",
        at,
        before.linear == linear + dv && before.angular == angular,
    );
    c.vector(
        "gravity[Ns]",
        at,
        body.mass.kg * (before.linear - linear),
        impulse,
        ABS_NS + REL * impulse.length(),
    );
    c.require(
        "pose-only-fit",
        at,
        incoming.id == id
            && (incoming.linear == linear || incoming.linear == before.linear)
            && incoming.angular == angular,
    );
}

pub(crate) fn reconcile(c: &mut Checks, frame: &Frame) {
    let audit = &frame.audit;
    let ids: BTreeMap<_, _> = frame
        .before
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    assert_eq!(ids.len(), frame.before.len(), "duplicate body id");
    if frame.before.iter().all(|b| b.prescribed) {
        c.require(
            "read-only",
            "all",
            audit.substeps.is_empty() && frame.solves.is_empty(),
        );
        return;
    }
    assert_eq!(audit.external.len(), ids.len());
    assert_eq!(audit.substeps.len(), frame.stats.sweep_queries + 1);
    assert_eq!(audit.substeps[0].time, 0.);
    assert_eq!(audit.substeps.last().unwrap().time, DT);
    let mut sleep = audit.sleep.iter();
    let mut suspended = Vec::with_capacity(ids.len());
    for (b, a) in frame.before.iter().zip(&audit.substeps[0].before) {
        let frozen = a.sleeping && !b.prescribed;
        suspended.push(frozen);
        if frozen && !b.sleeping {
            c.require(
                "sleep-projection",
                b.id,
                sleep.next().is_some_and(|p| {
                    p.id == b.id
                        && p.quiet_seconds.is_finite()
                        && p.quiet_seconds >= 0.5
                        && p.linear == b.linear
                        && p.angular == b.angular
                }),
            );
        }
    }
    c.require("unused-sleep-projection", "all", sleep.next().is_none());
    for (body, &(id, external)) in frame.before.iter().zip(&audit.external) {
        let expected = if body.prescribed {
            DVec3::ZERO
        } else {
            body.gravity * (body.mass.kg * DT)
        };
        c.require("force-id", body.id, id == body.id);
        c.vector(
            "external[Ns]",
            id,
            external,
            expected,
            ABS_NS + REL * expected.length(),
        );
    }
    let mut kicks = 0;
    let mut solves = frame.solves.iter();
    for (step, s) in audit.substeps.iter().enumerate() {
        assert_eq!(s.before.len(), ids.len());
        assert_eq!(s.solved.len(), ids.len());
        assert_eq!(s.after.len(), ids.len());
        assert!(s.fit_from.is_empty() || s.fit_from.len() == ids.len());
        if s.time < DT {
            assert_eq!(s.path.len(), ids.len());
        }
        let previous = step.checked_sub(1).map(|i| &audit.substeps[i]);
        if let Some(prev) = previous {
            c.require("time-order", s.time, s.time > prev.time);
        }
        let slice_start = kicks < SUBSTEPS && s.time == kicks as f64 * SUBSTEP_DT;
        let h = if slice_start { SUBSTEP_DT } else { 0. };
        c.require("external-dt[s]", s.time, s.external_dt == h);
        kicks += usize::from(slice_start);
        if !s.rows.is_empty() {
            let solve = solves.next().expect("missing solve diagnostic");
            c.require("solve-time", s.time, solve.time == s.time);
            c.require("row-count", s.time, solve.constraints == s.rows.len());
            let mut warm_count = 0;
            for attempt in s
                .attempts
                .iter()
                .filter(|a| a.kind == AttemptKind::Warm && a.accepted)
            {
                warm_count += attempt.rows.len();
                c.require(
                    "warm-seed",
                    s.time,
                    attempt
                        .rows
                        .iter()
                        .all(|&i| s.rows.get(i).is_some_and(|r| r.seed_normal > 0.)),
                );
            }
            c.require("warm-count", s.time, solve.warm_rows == warm_count);
            c.require(
                "warm-at-slice-start",
                s.time,
                slice_start || warm_count == 0,
            );
        }
        let sums = contact_totals(c, s, &ids);
        for (i, body) in frame.before.iter().enumerate() {
            let id = body.id;
            let at = format_args!("t={}:id={id}", s.time);
            let (a, b, end) = (s.before[i], s.solved[i], s.after[i]);
            c.require("id", at, [a.id, b.id, end.id] == [id; 3]);
            c.require(
                "fixed-contact-frame",
                at,
                a.pose == b.pose
                    && a.center == b.center
                    && b.pose == end.pose
                    && b.center == end.center,
            );
            arrival(c, body, i, previous, s, h);
            if body.prescribed {
                c.require(
                    "prescribed",
                    at,
                    a.linear == end.linear && a.angular == end.angular,
                );
                continue;
            }
            let load = &sums[i];
            let r = DMat3::from_quat(a.pose.rotation);
            let inertia = r * body.mass.inertia * r.transpose();
            c.vector(
                "balance[Ns]",
                at,
                body.mass.kg * (b.linear - a.linear),
                load.impulse,
                ABS_NS + REL * load.impulse_scale,
            );
            c.vector(
                "balance[Nms]",
                at,
                inertia * (b.angular - a.angular),
                load.moment,
                ABS_NMS + REL * load.moment_scale,
            );
            if suspended[i] && end.sleeping && end.linear == DVec3::ZERO {
                c.require(
                    "suspended",
                    at,
                    a.sleeping
                        && a.linear == body.gravity * h
                        && a.angular == DVec3::ZERO
                        && end.angular == DVec3::ZERO
                        && end.pose == body.pose
                        && s.path
                            .get(i)
                            .is_none_or(|p| p.linear == DVec3::ZERO && p.angular == DVec3::ZERO),
                );
                continue;
            }
            suspended[i] = false;
            c.require(
                "no-midstep-sleep",
                at,
                !end.sleeping || end.linear != DVec3::ZERO,
            );
            let projection = if s.balanced.get(i) == Some(&true) {
                1e-8
            } else {
                0.
            };
            c.vector("sleep-v[m/s]", at, end.linear, b.linear, projection);
            c.vector("sleep-w[rad/s]", at, end.angular, b.angular, projection);
        }
    }
    c.require("external-slices", kicks, kicks == SUBSTEPS);
    assert!(solves.next().is_none(), "missing audited substep");
    for (end, b) in audit
        .substeps
        .last()
        .unwrap()
        .after
        .iter()
        .zip(&frame.after)
    {
        c.require(
            "final",
            b.id,
            (end.id, end.pose, end.linear, end.angular, end.sleeping)
                == (b.id, b.pose, b.linear, b.angular, b.sleeping),
        );
    }
}

pub(crate) fn register(out: &mut Vec<Case>) {
    out.push(Case::new(
        "PVS-LEDGER-001",
        "kind=subthreshold",
        Tier::Quick,
        |c| {
            let f = once(
                c,
                vec![
                    cube(1, 100., DVec3::ZERO, 1e-12 * DVec3::X),
                    cube(2, 100., DVec3::X, DVec3::ZERO),
                ],
            );
            let total: f64 = f.contacts.iter().map(|r| r.normal_impulse).sum();
            c.require("unfiltered", 1, total > 0. && total < 1e-10);
            c.scalar("small-J[Ns]", 1, total, 5e-11, 5e-12);
        },
    ));
    out.push(Case::new("PVS-LEDGER-001", "kind=hud", Tier::Full, |c| {
        let mut bodies = Vec::new();
        for k in 0..260 {
            let p = DVec3::Y * (2. * k as f64);
            bodies.push(cube(2 * k + 1, 100., p, 3. * DVec3::X));
            bodies.push(cube(2 * k + 2, 100., p + DVec3::X, DVec3::ZERO));
        }
        let mut world = World::default();
        let first = world.step(c, &mut bodies);
        c.require(
            "hud-is-bounded",
            1,
            first.hud_truncated && first.contacts.len() > 1024,
        );
        let second = world.step(c, &mut bodies);
        for b in bodies {
            c.vector("no-replay[m/s]", b.id, b.linear, 1.5 * DVec3::X, 1e-8);
        }
        c.scalar(
            "no-replay[Ns]",
            2,
            second.contacts.iter().map(|r| r.normal_impulse).sum(),
            0.,
            1e-8,
        );
    }));
}

#[test]
fn rejected_sleep_mutations() {
    let mut world = World::default();
    let mut c = Checks::default();
    let mut bodies = [cube(11, 1., DVec3::ZERO, 0.01 * DVec3::X)];
    bodies[0].angular.z = 0.01;
    for _ in 1..30 {
        world.step(&mut c, &mut bodies);
    }
    let mut frame = world.step(&mut c, &mut bodies);
    assert!(!c.failed() && frame.after[0].sleeping);
    let original = frame.audit.clone();
    for mutation in 0..6 {
        frame.audit.clone_from(&original);
        match mutation {
            0 => frame.audit.sleep.clear(),
            1 => frame.audit.sleep[0].quiet_seconds = 0.49,
            2 => frame.audit.sleep[0].linear = DVec3::ZERO,
            3 => frame.audit.sleep[0].angular = DVec3::ZERO,
            4 => frame.audit.substeps[1].before[0].sleeping = false,
            _ => frame.audit.substeps[1].path[0].linear.x = 0.001,
        }
        let mut checks = Checks::default();
        reconcile(&mut checks, &frame);
        assert!(checks.failed(), "undetected sleep mutation {mutation}");
    }
}

#[test]
fn rejected_slice_mutations() {
    let mut body = cube(11, 100., DVec3::ZERO, DVec3::X);
    body.gravity = -9.81 * DVec3::Y;
    let mut c = Checks::default();
    let mut frame = once(&mut c, vec![body]);
    assert!(!c.failed());
    let original = frame.audit.clone();
    for mutation in 0..5 {
        frame.audit.clone_from(&original);
        let s = &mut frame.audit.substeps[1];
        match mutation {
            0 => s.external_dt = 0.,
            1 => s.before[0].linear.y -= 9.81 * SUBSTEP_DT,
            2 => s.path[0].linear.x += 0.125,
            3 => s.path[0].angular.z += 0.125,
            _ => frame.audit.external[0].1 *= 0.25,
        }
        let mut checks = Checks::default();
        reconcile(&mut checks, &frame);
        assert!(checks.failed(), "undetected slice mutation {mutation}");
    }
}

#[test]
fn rejected_ledger_mutations() {
    let mut c = Checks::default();
    let mut frame = once(
        &mut c,
        vec![
            cube(11, 100., DVec3::ZERO, DVec3::new(3., 0.2, 0.)),
            cube(42, 100., DVec3::X, DVec3::ZERO),
        ],
    );
    assert!(!c.failed());
    let original = frame.audit.substeps[0].rows.clone();
    let k = original
        .iter()
        .position(|r| r.net.friction_impulse.length() > 1e-5)
        .unwrap();
    for mutation in 0..4 {
        let rows = &mut frame.audit.substeps[0].rows;
        rows.clone_from(&original);
        match mutation {
            0 => {
                rows.remove(k);
            }
            1 => rows.push(original[k].clone()),
            2 => rows[k].net.friction_impulse *= -1.,
            _ => rows[k].net.point.y += 0.125,
        }
        let mut checks = Checks::default();
        reconcile(&mut checks, &frame);
        assert!(checks.failed(), "undetected mutation {mutation}");
    }
}

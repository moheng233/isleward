use crate::{
    Case, Checks, Tier,
    world::{Frame, World, cube, once},
};
use glam::{DMat3, DVec3};
use isleward_physics::{
    DT,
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
    let mut solves = frame.solves.iter();
    for (step, s) in audit.substeps.iter().enumerate() {
        assert_eq!(s.before.len(), ids.len());
        assert_eq!(s.solved.len(), ids.len());
        assert_eq!(s.after.len(), ids.len());
        if !s.rows.is_empty() {
            let solve = solves.next().expect("missing solve diagnostic");
            c.require("solve-time", s.time, solve.time == s.time);
            c.require("row-count", s.time, solve.constraints == s.rows.len());
            let warm_count = s
                .attempts
                .iter()
                .filter(|a| a.kind == AttemptKind::Warm && a.accepted)
                .map(|a| a.rows.len())
                .sum::<usize>();
            c.require("warm-count", s.time, solve.warm_rows == warm_count);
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
                a.pose == b.pose && a.center == b.center,
            );
            let m = body.mass.kg;
            if step == 0 {
                let (target, external) = audit.external[i];
                let expected = if body.prescribed {
                    DVec3::ZERO
                } else {
                    body.gravity * (m * DT)
                };
                c.require("force-id", at, target == id);
                c.vector(
                    "external[Ns]",
                    at,
                    external,
                    expected,
                    ABS_NS + REL * expected.length(),
                );
                c.vector(
                    "gravity[Ns]",
                    at,
                    m * (a.linear - body.linear),
                    expected,
                    ABS_NS + REL * expected.length(),
                );
                c.require("initial-spin", at, a.angular == body.angular);
            } else {
                let prev = &audit.substeps[step - 1];
                let old = prev.after[i];
                c.require("time-order", at, s.time > prev.time);
                c.require(
                    "free-flight",
                    at,
                    a.linear == old.linear && a.angular == old.angular,
                );
                let arrival = if s.fit_from.is_empty() {
                    a
                } else {
                    s.fit_from[i]
                };
                c.require(
                    "pose-only-fit",
                    at,
                    arrival.linear == a.linear && arrival.angular == a.angular,
                );
                c.vector(
                    "remaining[m]",
                    at,
                    arrival.center,
                    old.center + old.linear * (s.time - prev.time),
                    1e-10
                        + 16.
                            * f64::EPSILON
                            * (1. + old.center.length() + body.mass.center.length()),
                );
            }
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
                m * (b.linear - a.linear),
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
            let projection = if end.sleeping { 1e-8 } else { 0. };
            c.vector("sleep-v[m/s]", at, end.linear, b.linear, projection);
            c.vector("sleep-w[rad/s]", at, end.angular, b.angular, projection);
        }
    }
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

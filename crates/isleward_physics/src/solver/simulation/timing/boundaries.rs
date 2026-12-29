use crate::{Body, Collider, Mass, Pose, broad_phase::BroadPhase, solver::audit::StepAudit};
use glam::DVec3;

const DT: f64 = 1. / 64.;
const H: f64 = DT / 4.;
const OFFSET: f64 = H / 32.;
const SPEED: f64 = 16.;
const X: DVec3 = DVec3::X;
const Y: DVec3 = DVec3::Y;
const Z: DVec3 = DVec3::Z;
const ZERO: DVec3 = DVec3::ZERO;

fn cube(id: u64, center: DVec3, prescribed: bool) -> Body {
    let half = DVec3::splat(1. / 16.);
    Body {
        id,
        pose: Pose {
            translation: center,
            ..Pose::IDENTITY
        },
        linear: ZERO,
        angular: ZERO,
        gravity: ZERO,
        mass: Mass::cuboid(-half, half, 1.),
        colliders: [Collider::cuboid(-half, half)].into(),
        prescribed,
        sleeping: false,
    }
}

fn impact(at: f64) -> [Body; 2] {
    let mut moving = cube(1, -(0.125 + SPEED * at) * X, false);
    moving.linear = SPEED * X;
    [moving, cube(2, ZERO, true)]
}

fn times(audit: &StepAudit, at: Option<f64>) {
    let mut expected = vec![0., H, 2. * H, 3. * H, DT];
    if let Some(t) = at
        && !expected.contains(&t)
    {
        expected.push(t);
    }
    expected.sort_by(f64::total_cmp);
    let steps = &audit.substeps;
    assert_eq!(
        steps.len(),
        expected.len(),
        "expected {expected:?}, got {:?}",
        steps.iter().map(|s| s.time).collect::<Vec<_>>()
    );
    assert!(steps.windows(2).all(|s| s[0].time < s[1].time));
    for (s, t) in steps.iter().zip(expected) {
        assert!(
            (s.time - t).abs() <= 1e-8 / SPEED + 1e-13,
            "{} vs {t}",
            s.time
        );
        let kick = [0., H, 2. * H, 3. * H].contains(&t);
        assert_eq!(s.external_dt, if kick { H } else { 0. });
        assert_eq!(s.free[0].applied, kick);
    }
}

#[test]
fn a_boundary_collision_is_charged_once_across_two_ticks() {
    for at in [
        0.,
        H - OFFSET,
        H,
        H + OFFSET,
        2. * H,
        DT,
        DT + OFFSET,
        3. * DT,
    ] {
        let mut bodies = impact(at);
        let mut engine = BroadPhase::default();
        for tick in 0..2 {
            let start = tick as f64 * DT;
            let hit =
                ((at > start || (tick == 0 && at == 0.)) && at <= start + DT).then_some(at - start);
            let incoming = bodies[0].linear;
            let frame = engine.step_with_audit(&mut bodies, DT).unwrap();
            times(&frame, hit);
            let mut j = ZERO;
            let mut warm = 0.;
            for s in &frame.substeps {
                for row in &s.rows {
                    let c = row.net;
                    warm += row.seed_normal;
                    let signed = if c.first == 1 { -1. } else { 1. };
                    j += signed * (c.normal * c.normal_impulse + c.friction_impulse);
                    if c.normal_impulse > 1e-10 {
                        assert!(
                            hit.is_some_and(|t| (c.time - t).abs() <= 1e-8 / SPEED + 1e-13),
                            "t={at} tick={tick} {c:?}"
                        );
                    }
                }
            }
            let expected = if hit.is_some() { -SPEED * X } else { ZERO };
            let v = if at <= start + DT { ZERO } else { SPEED * X };
            let x = -0.125 - SPEED * (at - start - DT).max(0.);
            eprintln!(
                "at={at} tick={tick} J={j:?} warm={warm} v={:?} x={}",
                bodies[0].linear,
                bodies[0].center().x
            );
            assert!(
                j.distance(expected) < 1e-8 && (bodies[0].linear - incoming).distance(j) < 1e-10
            );
            assert!(
                bodies[0].linear.distance(v) < 1e-8 && bodies[0].center().distance(x * X) < 1e-8
            );
            assert!(bodies[0].angular.length() < 1e-6);
        }
    }
}

fn resting_load(audit: &StepAudit) -> [(DVec3, f64); 4] {
    let mut loaded = [(ZERO, 0.); 4];
    for s in &audit.substeps {
        for row in &s.rows {
            let c = row.net;
            if c.first != 4 && c.second != 4 {
                continue;
            }
            let index = [0., H, 2. * H, 3. * H]
                .iter()
                .position(|&t| t == s.time)
                .unwrap_or_else(|| panic!("remote support re-solved during impact {c:?}"));
            let signed = if c.first == 4 { -1. } else { 1. };
            loaded[index].0 += signed * (c.normal * c.normal_impulse + c.friction_impulse);
            loaded[index].1 += row.seed_normal;
        }
    }
    loaded
}

#[test]
fn a_remote_supported_body_retains_its_real_load_and_valid_seed() {
    let floor = cube(3, 30. * Y, true);
    let mut load = cube(4, 30. * Y + 0.125 * Z, false);
    load.gravity = -9.81 * Z;
    let mut alone = [floor, load];
    let mut together = impact(H + OFFSET).to_vec();
    together.extend(alone.clone());
    let a = BroadPhase::default()
        .step_with_audit(&mut alone, DT)
        .unwrap();
    let b = BroadPhase::default()
        .step_with_audit(&mut together, DT)
        .unwrap();
    let expected = resting_load(&a);
    let actual = resting_load(&b);
    let mut total = ZERO;
    for ((j, seed), (baseline, prior)) in actual.into_iter().zip(expected) {
        assert!(j.distance(baseline) <= 1e-10 && (seed - prior).abs() <= 1e-10);
        total += j;
    }
    assert!(expected[2].1 > 0. && actual[2].1 > 0.);
    assert!((together[3].linear - together[3].gravity * DT).distance(total) <= 1e-10);
    assert!(together[3].center().distance(alone[1].center()) <= 1e-10);
    assert!(together[3].linear.distance(alone[1].linear) <= 1e-10);
    assert!(together[3].angular.distance(alone[1].angular) <= 1e-10);
}

#[test]
fn gravity_and_an_impact_on_the_same_clock_have_separate_impulse_ledgers() {
    let gravity = 8.;
    for k in 0..=4 {
        let time = k as f64 * H;
        let drop = SPEED * time + gravity * H * H * (k * (k + 1) / 2) as f64;
        let floor = cube(2, ZERO, true);
        let mut load = cube(1, (drop + 0.125) * Z, false);
        load.gravity = -gravity * Z;
        load.linear = -SPEED * Z;
        for reverse in [false, true] {
            let mut bodies = [load.clone(), floor.clone()];
            if reverse {
                bodies.reverse();
            }
            let index = usize::from(reverse);
            let audit = BroadPhase::default()
                .step_with_audit(&mut bodies, DT)
                .unwrap();
            assert_eq!(audit.substeps.len(), 5, "k={k} reverse={reverse}");
            let mut total = ZERO;
            for (i, s) in audit.substeps.iter().enumerate() {
                assert_eq!(s.time, i as f64 * H);
                assert_eq!(s.external_dt, if i < 4 { H } else { 0. });
                assert_eq!(s.drift_dt, if i < 4 { H } else { 0. });
                assert_eq!(s.free[index].applied, i < 4);
                let dv = -gravity * s.external_dt * Z;
                assert_eq!(s.free[index].external_linear, dv);
                assert_eq!(s.impact.is_some(), i == k && k < 4);
                let (before, solved, split) = match &s.impact {
                    Some(impact) => {
                        assert_eq!(impact.rows.start, 0);
                        assert_eq!(impact.before[index].linear, s.incoming[index].linear);
                        assert_eq!(impact.solved[index].center, s.before[index].center);
                        (impact.before[index], impact.solved[index], impact.rows.end)
                    }
                    None if i == k => (s.before[index], s.solved[index], s.rows.len()),
                    None => (s.incoming[index], s.incoming[index], 0),
                };
                let mut js = [ZERO; 2];
                for (r, row) in s.rows.iter().enumerate() {
                    let c = row.net;
                    assert_eq!(c.time, s.time);
                    let signed = if c.first == 1 { -1. } else { 1. };
                    js[usize::from(r >= split)] +=
                        signed * (c.normal * c.normal_impulse + c.friction_impulse);
                    if r < split {
                        assert_eq!((row.seed_normal, row.seed_friction), (0., ZERO));
                    }
                }
                let impact_j = if i == k {
                    (SPEED + gravity * time) * Z
                } else {
                    ZERO
                };
                assert!(js[0].distance(impact_j) < 1e-8, "k={k} slice={i} {js:?}");
                assert!((solved.linear - before.linear).distance(js[0]) < 1e-10);
                if i < 4 {
                    assert!((s.before[index].linear - solved.linear).distance(dv) < 1e-10);
                    assert!(
                        (s.solved[index].linear - s.before[index].linear).distance(js[1]) < 1e-10
                    );
                    assert!(
                        js[1].distance(if i >= k { -dv } else { ZERO }) < 1e-8,
                        "k={k} i={i} reverse={reverse} js={js:?} dv={dv:?}"
                    );
                }
                total += js[0] + js[1];
            }
            assert!(total.distance((SPEED + gravity * DT) * Z) < 1e-8);
            assert!(bodies[index].linear.length() < 1e-8);
            assert!(bodies[index].center().distance(0.125 * Z) < 1e-8);
        }
    }
}

#[test]
fn a_slow_strike_reaches_the_loaded_contact_before_the_first_kick() {
    for speed in [0., 3e-5] {
        let mut bodies = [
            cube(1, ZERO, false),
            cube(2, 0.125 * Z, false),
            cube(3, -0.25 * Z, false),
        ];
        bodies[0].gravity = 8. * Z;
        bodies[1].gravity = -8. * Z;
        let mut world = BroadPhase::default();
        let prior = world.step_with_audit(&mut bodies, DT).unwrap();
        let last = prior.substeps.iter().rfind(|s| s.external_dt > 0.).unwrap();
        assert!(
            last.rows
                .iter()
                .any(|r| r.seed_normal > 0. && r.net.normal_impulse > 0.)
        );

        bodies[2].pose.translation = bodies[0].center() - 0.125 * Z;
        bodies[2].linear = speed * Z;
        let incoming = bodies.each_ref().map(|b| b.linear.z);
        let shared = incoming.iter().sum::<f64>() / 3.;
        let audit = world.step_with_audit(&mut bodies, DT).unwrap();
        let s = &audit.substeps[0];
        assert_eq!((s.time, s.external_dt), (0., H));
        assert_eq!(s.impact.is_some(), speed > 0., "speed={speed}");
        let mut impulses = [[0.; 2]; 2];
        let mut seed = 0.;
        for (i, row) in s.rows.iter().enumerate() {
            let impact = s.impact.as_ref().is_some_and(|p| p.rows.contains(&i));
            let c = row.net;
            let loaded = c.first == 2 || c.second == 2;
            impulses[usize::from(!impact)][usize::from(loaded)] += c.normal_impulse;
            if loaded && !impact {
                seed += row.seed_normal;
            }
        }
        let [[strike, transmitted], [extra, support]] = impulses;
        assert!((strike - (incoming[2] - shared)).abs() < 1e-12);
        assert!((transmitted - (shared - incoming[1])).abs() < 1e-12);
        assert!(extra.abs() < 1e-12 && (support - 8. * H).abs() < 1e-12);
        assert_eq!(seed > 0., speed == 0.);
        for (i, body) in bodies.iter().enumerate() {
            let hit = s
                .impact
                .as_ref()
                .map_or(incoming[i], |p| p.solved[i].linear.z);
            assert!((hit - shared).abs() < 1e-12);
            assert_eq!(s.free[i].external_linear, body.gravity * H);
            assert!((s.before[i].linear.z - hit - body.gravity.z * H).abs() < 1e-12);
            assert!((body.linear.z - shared).abs() < 1e-12);
        }
    }
}

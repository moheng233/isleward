use super::*;
use crate::traverse::tests::{half_tick, merge_into_kick};
use isleward_physics::solver::ContactDiagnostic;

fn crossing(u: DVec3) -> (Frame, [DVec3; 2]) {
    let mut bodies = scene(Deck::Split, u);
    let elapsed = (CROSS - 1) as f64 * DT;
    for b in &mut bodies {
        b.pose.translation += elapsed * u;
    }
    let runner = &mut bodies[2];
    let entry = (CROSS - 1) * SUBSTEPS;
    runner.pose.translation += distance(entry) * DOWN;
    runner.linear = u + speed(entry) * DOWN;
    let center = runner.mass.center;
    let foot = |flat: bool, at: DVec3, normal_impulse: f64| {
        let (normal, tangent) = if flat { (Z, X) } else { (N, DOWN) };
        ContactDiagnostic {
            first: if flat { 2 } else { 1 },
            second: 3,
            point: at - center.dot(normal) * (normal - MU * tangent),
            time: ARRIVAL,
            normal,
            penetration: 0.,
            normal_impulse,
            friction_impulse: -MU * normal_impulse * tangent,
        }
    };
    let landing = center - 0.5 * CELL * Y + (elapsed + ARRIVAL) * u;
    let j = MASS * (0.5 * S + ARRIVAL_STEP as f64 * G * SUBSTEP_DT * (1. - MU) / 2.);
    let weight = MASS * G * SUBSTEP_DT;
    let f = half_tick(bodies, foot(true, landing, j), |k, b| {
        let flat = k >= SUBSTEPS / 2;
        Some(foot(
            flat,
            b.center(),
            if flat { weight } else { S * weight },
        ))
    });
    (
        f,
        [
            2. * weight * S * (N - MU * DOWN),
            (j + 2. * weight) * (Z - MU * X),
        ],
    )
}

fn check(f: &Frame, u: DVec3, expected: [DVec3; 2]) -> Option<&'static str> {
    let mut c = Checks::default();
    c.tick = CROSS;
    reactions(&mut c, f, Deck::Split, u, expected);
    c.first_rule
}

#[test]
fn toe_cannot_replace_the_arrival_with_a_kick() {
    let (mut f, expected) = crossing(O);
    merge_into_kick(&mut f);
    assert_eq!(check(&f, O, expected), Some("toe-impact"));
}

#[test]
fn toe_reads_arrival_velocity_before_the_gravity_kick_but_keeps_both_loads() {
    for u in [O, U] {
        let (mut f, expected) = crossing(u);
        let s = &f.audit.substeps[2];
        let hit = s.impact.as_ref().unwrap();
        let v = DVec3::new(0.4250846405932737, 0., -0.4250846405932737);
        let out = 0.1487796242076458 * X;
        assert!(hit.before[2].linear.distance(u + v) < 1e-12);
        assert!(hit.solved[2].linear.distance(u + out) < 1e-12);
        assert!(s.before[2].linear.distance(u + out - G * SUBSTEP_DT * Z) < 1e-12);
        assert!(s.solved[2].linear.distance(u + 0.12221087420764579 * X) < 1e-12);
        assert_eq!(check(&f, u, expected), None);
        let original = s.clone();
        for (kind, rule) in ["toe-incoming[m/s]", "toe-outgoing[m/s]", "toe-J[Ns]"]
            .into_iter()
            .enumerate()
        {
            let s = &mut f.audit.substeps[2];
            s.clone_from(&original);
            let hit = s.impact.as_mut().unwrap();
            match kind {
                0 => hit.before[2].linear += 1e-7 * X,
                1 => hit.solved[2].linear += 1e-7 * X,
                _ => s.rows[1].net.normal_impulse += 1e-5,
            }
            assert_eq!(check(&f, u, expected), Some(rule));
        }
    }
}

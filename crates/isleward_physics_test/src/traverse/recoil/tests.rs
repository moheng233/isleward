use super::*;
use crate::traverse::tests::{half_tick, merge_into_kick};
use isleward_physics::solver::ContactDiagnostic;

fn fixed_wedge() -> (Frame, Impact) {
    let mut ramp = wedge();
    ramp.prescribed = true;
    ramp.linear = O;
    let q = DQuat::from_rotation_y(FRAC_PI_4);
    let (n, t) = (q * Z, q * X);
    let hit = DT / 2.;
    let relative = SPEED * t - CLOSING * n;
    let cop = -MU * D;
    let at = (cop - MU * H) * t + H * n;
    let start = at - relative * hit - G * SUBSTEP_DT.powi(2) * Z;
    let mut cargo = cuboid(
        2,
        DVec3::new(A, 2. * CELL, H),
        CARGO,
        start,
        relative + G * hit * Z,
    );
    cargo.pose.rotation = q;
    cargo.gravity = -G * Z;
    let row = |point, normal_impulse| ContactDiagnostic {
        first: 1,
        second: 2,
        point,
        time: hit,
        normal: n,
        penetration: 0.,
        normal_impulse,
        friction_impulse: -MU * normal_impulse * t,
    };
    let support = CARGO * G * SUBSTEP_DT / SQRT_2;
    let f = half_tick(vec![ramp, cargo], row(cop * t, 30.), |k, b| {
        (k >= 2).then(|| row(b.center() + cop * t - at, support))
    });
    let expected = Impact {
        hit,
        u: O,
        t,
        relative,
        fixed: true,
        normal: 30.,
        spin: 0.,
        cop,
        j: 30. * (n - MU * t),
    };
    (f, expected)
}

#[test]
fn recoil_cannot_replace_the_first_hit_with_a_kick() {
    let (mut f, expected) = fixed_wedge();
    merge_into_kick(&mut f);
    let mut c = Checks::default();
    check_impact(&mut c, &f, 1, expected);
    assert_eq!(c.first_rule, Some("wedge-impact"));
}

#[test]
fn recoil_separates_the_30_ns_hit_from_same_clock_support() {
    let (f, expected) = fixed_wedge();
    let s = &f.audit.substeps[2];
    assert_eq!(s.impact.as_ref().unwrap().rows, 0..1);
    assert_eq!(s.rows[0].net.normal_impulse, 30.);
    let support = 1.4451494840500065;
    assert!((s.rows[1].net.normal_impulse - support).abs() < 1e-12);
    assert!(impulse(&f, 1, 2).distance((1. + 2. * support / 30.) * expected.j) < 1e-12);
    let mut c = Checks::default();
    check_impact(&mut c, &f, 1, expected);
    assert_eq!(c.first_rule, None);
}

#[test]
fn support_cannot_mask_a_bad_first_hit() {
    for (kind, rule) in [
        "recoil-J[Ns]",
        "pressure-center[m]",
        "recoil-v[m/s]",
        "recoil-w[rad/s]",
    ]
    .into_iter()
    .enumerate()
    {
        let (mut f, expected) = fixed_wedge();
        let s = &mut f.audit.substeps[2];
        let hit = s.impact.as_mut().unwrap();
        match kind {
            0 => {
                s.rows[0].net.normal_impulse -= 1e-4;
                s.rows[1].net.normal_impulse += 1e-4;
            }
            1 => s.rows[0].net.point += 1e-5 * Y,
            2 => hit.solved[1].linear += 1e-7 * X,
            _ => hit.solved[1].angular += 1e-7 * Y,
        }
        let mut c = Checks::default();
        check_impact(&mut c, &f, 1, expected);
        assert_eq!(c.first_rule, Some(rule), "mutation={kind}");
    }
}

use crate::{Body, Collider, DT, Mass, Pose, broad_phase::BroadPhase, solver::ContactDiagnostic};
use glam::{DMat3, DVec3};

const X: DVec3 = DVec3::X;
const Y: DVec3 = DVec3::Y;
const Z: DVec3 = DVec3::Z;
const ZERO: DVec3 = DVec3::ZERO;
const H: f64 = DT / 4.;

fn brick(id: u64, x: f64, v: f64, half: DVec3, kg: f64) -> Body {
    Body {
        id,
        pose: Pose {
            translation: x * X,
            ..Pose::IDENTITY
        },
        linear: v * X,
        angular: ZERO,
        gravity: ZERO,
        mass: Mass::cuboid(-half, half, kg),
        colliders: [Collider::cuboid(-half, half)].into(),
        prescribed: false,
        sleeping: false,
    }
}

fn hit(c: &ContactDiagnostic) -> ([u64; 2], f64, DVec3) {
    let j = c.normal * c.normal_impulse + c.friction_impulse;
    if c.first < c.second {
        ([c.first, c.second], c.time, j)
    } else {
        ([c.second, c.first], c.time, -j)
    }
}

fn axial(initial: Vec<Body>, expected: &[([u64; 2], f64, f64)], end: &[(f64, f64)]) {
    let mut cases = Vec::new();
    for reversed in [false, true] {
        let mut bodies = initial.clone();
        if reversed {
            bodies.reverse();
        }
        let mut plain = bodies.clone();
        let rows = BroadPhase::default()
            .step_with_diagnostics(&mut bodies, DT)
            .unwrap();
        BroadPhase::default().step(&mut plain, DT).unwrap();
        for (a, b) in plain.iter().zip(&bodies) {
            assert_eq!(
                (a.pose, a.linear, a.angular, a.sleeping),
                (b.pose, b.linear, b.angular, b.sleeping)
            );
        }
        bodies.sort_by_key(|b| b.id);
        let values: Vec<_> = bodies
            .iter()
            .map(|b| (b.center().x, b.linear.x, b.angular.length()))
            .collect();
        let events: Vec<_> = rows.iter().map(hit).collect();
        eprintln!("reversed={reversed} (x,v,w)={values:?} (pair,t,J)={events:?}");
        cases.push((bodies, events));
    }
    for (bodies, events) in cases {
        assert!(events.windows(2).all(|p| p[0].1 <= p[1].1));
        let mut sums = vec![ZERO; expected.len()];
        for (pair, t, j) in events {
            let clock = if bodies.len() == 2 {
                1e-8 / 80. + 1e-13
            } else {
                1e-8
            };
            let i = expected
                .iter()
                .position(|&(p, at, _)| p == pair && (at - t).abs() <= clock)
                .unwrap_or_else(|| panic!("unexpected {pair:?} @ {t}: {j:?}"));
            sums[i] += j;
        }
        for (j, &(_, _, expected_j)) in sums.iter().zip(expected) {
            assert!(
                j.distance(expected_j * X) <= 1e-8,
                "actual={j:?} expected={expected_j}"
            );
        }
        for (b, &(x, v)) in bodies.iter().zip(end) {
            assert!(b.center().distance(x * X) <= 1e-8, "{b:?}");
            assert!(
                b.linear.distance(v * X) <= if bodies.len() == 2 { 1e-8 } else { 1e-10 },
                "{b:?}"
            );
            assert!(
                b.angular.length() < 1e-6
                    && b.pose.rotation.angle_between(Pose::IDENTITY.rotation) < 1e-7
            );
            if b.prescribed {
                assert_eq!(b.linear, initial[(b.id - 1) as usize].linear);
                assert_eq!(b.angular, ZERO);
            }
        }
    }
}

fn plates() -> Vec<Body> {
    let half = DVec3::new(1. / 64., 0.5, 0.5);
    vec![brick(1, -0.5, 48., half, 1.), brick(2, 0.5, -32., half, 1.)]
}

#[test]
fn plates_80_transfer_momentum_at_contact_and_share_the_remainder() {
    let t = (1. - 1. / 32.) / 80.;
    axial(
        plates(),
        &[([1, 2], t, 40.)],
        &[(8. * DT - 1. / 64., 8.), (8. * DT + 1. / 64., 8.)],
    );
}

#[test]
fn prescribed_wall_keeps_its_velocity_and_sweeps_a_stationary_body() {
    let mut wall = brick(2, 0.5, -80., DVec3::new(1. / 16., 2., 2.), 1.);
    wall.prescribed = true;
    let t = (1. - 1. / 8.) / 80.;
    axial(
        vec![brick(1, -0.5, 0., DVec3::splat(1. / 16.), 1.), wall],
        &[([1, 2], t, 80.)],
        &[(-0.5 - 80. * (DT - t), -80.), (0.5 - 80. * DT, -80.)],
    );
}

fn chain(split: bool) {
    let (kg, x, half, distance) = if split {
        (100., 0.62, 0.02, 0.1)
    } else {
        (1., 0.6025, 0.0625, 0.04)
    };
    let mut mid = brick(2, 0., 0., DVec3::splat(0.5), kg);
    if split {
        mid.colliders = [
            Collider::cuboid(-DVec3::splat(0.5), DVec3::new(0., 0.5, 0.5)),
            Collider::cuboid(DVec3::new(0., -0.5, -0.5), DVec3::splat(0.5)),
        ]
        .into();
    }
    let mut wall = brick(3, x, 0., DVec3::new(half, 1., 1.), 1.);
    wall.prescribed = true;
    let first = 0.04 / 80.;
    let second = first + distance / 40.;
    axial(
        vec![brick(1, -1.04, 80., DVec3::splat(0.5), kg), mid, wall],
        &[
            ([1, 2], first, 40. * kg),
            ([1, 2], second, 40. * kg),
            ([2, 3], second, 80. * kg),
        ],
        &[(distance - 1., 0.), (distance, 0.), (x, 0.)],
    );
}

#[test]
fn two_impacts_in_the_first_slice_reactivate_the_complete_chain() {
    chain(false);
}

#[test]
fn counts_passes_separately_from_contact_rows_and_hit_sites() {
    let mut wall = brick(3, 0.6025, 0., DVec3::new(0.0625, 1., 1.), 1.);
    wall.prescribed = true;
    let mut bodies = [
        brick(1, -1.04, 80., DVec3::splat(0.5), 1.),
        brick(2, 0., 0., DVec3::splat(0.5), 1.),
        wall,
    ];
    let mut solver = crate::solver::small_steps::SmallSteps::default();
    solver
        .step(&mut BroadPhase::default(), &mut bodies, DT)
        .unwrap();
    let s = solver.stats();
    assert_eq!(
        (
            s.kicks.passes,
            s.initial_impacts.passes,
            s.swept_impacts.passes
        ),
        (4, 0, 2)
    );
    assert_eq!(s.sweeps, s.swept_impacts.passes);
    assert!(s.new_pair_hits >= 2 && s.sweep_queries >= 6);
    assert!(s.swept_impacts.contact_rows > s.swept_impacts.passes);
    assert_eq!(
        s.kicks.body_steps + s.swept_impacts.body_steps,
        s.active_body_steps
    );
    assert_eq!(
        s.kicks.contact_rows + s.swept_impacts.contact_rows,
        s.contacts
    );
    assert_eq!(
        s.max_normal_error_mps,
        s.kicks
            .max_normal_error_mps
            .max(s.swept_impacts.max_normal_error_mps)
    );
}

#[test]
fn redirected_compound_finds_a_wall_beyond_the_first_sweep() {
    chain(true);
}

#[test]
fn remote_free_flight_keeps_its_own_four_kicks_and_angular_path() {
    let mut remote = brick(7, 0., 2., DVec3::new(0.2, 0.4, 0.5), 4.);
    remote.pose.translation += 100. * Y;
    remote.gravity = -9.81 * Z;
    remote.angular = DVec3::new(-1., 0.5, 0.25);
    let mut alone = [remote.clone()];
    let mut together = plates();
    together.push(remote);
    BroadPhase::default().step(&mut alone, DT).unwrap();
    let log = BroadPhase::default()
        .step_with_audit(&mut together, DT)
        .unwrap();
    let (a, b) = (&alone[0], &together[2]);
    assert_eq!(
        (a.pose, a.linear, a.angular, a.sleeping),
        (b.pose, b.linear, b.angular, b.sleeping)
    );
    assert_eq!(log.substeps.iter().filter(|s| s.free[2].applied).count(), 4);
    assert!(
        log.substeps
            .iter()
            .any(|s| (s.time - 0.012109375).abs() <= 1.251e-10 && s.external_dt == 0.)
    );
    for s in &log.substeps {
        if s.external_dt == 0. {
            assert!(
                s.rows
                    .iter()
                    .all(|r| r.seed_normal == 0. && r.seed_friction == ZERO)
            );
        }
    }
}

#[test]
fn crossing_does_not_shorten_the_path_or_charge_the_far_bank_at_departure() {
    let mut results = Vec::new();
    for gap in [None, Some(0.), Some(0.015625)] {
        let mut deck = brick(1, 0., 0., DVec3::ONE, 1.);
        deck.prescribed = true;
        deck.mass = Mass {
            kg: 0.,
            center: ZERO,
            inertia: DMat3::IDENTITY,
        };
        let lo = DVec3::new(-1., -1., -0.25);
        let hi = DVec3::new(1., 1., 0.);
        deck.colliders = match gap {
            None => [Collider::cuboid(lo, hi)].into(),
            Some(d) => [
                Collider::cuboid(lo, DVec3::new(1., -d, 0.)),
                Collider::cuboid(DVec3::new(-1., d, -0.5), hi),
            ]
            .into(),
        };
        let mut load = brick(2, 0., 0., DVec3::new(0.03125, 0.0078125, 0.00390625), 1.);
        load.pose.translation = -0.03125 * Y + 0.00390625 * Z;
        load.linear = 16. * Y;
        load.gravity = -9.81 * Z;
        let inertia = load.mass.inertia;
        let mut scene = [deck, load];
        let audit = BroadPhase::default()
            .step_with_audit(&mut scene, DT)
            .unwrap();
        let first = &audit.substeps[0];
        let before = first.before[1];
        let after = first.solved[1];
        let mut j = ZERO;
        let mut torque = ZERO;
        let mut lateral = 0.;
        for row in &first.rows {
            let (_, _, impulse) = hit(&row.net);
            j += impulse;
            torque += (row.net.point - before.center).cross(impulse);
            if row.net.normal.z.abs() < 0.9999999 {
                lateral += row.net.normal_impulse;
            }
        }
        let dy = audit
            .substeps
            .iter()
            .find(|s| s.time == H)
            .unwrap()
            .incoming[1]
            .center
            .y
            - before.center.y;
        let drift = first.path[1];
        let angular_error = (torque - inertia * (after.angular - before.angular)).length();
        eprintln!(
            "gap={gap:?} vy={}→{} path_vy={} dy={dy} lateral={lateral} J={j:?} torque={torque:?} ω_from_J={} path_ω={} cap={} solved_ω={} ΔL={angular_error}",
            before.linear.y,
            after.linear.y,
            drift.linear.y,
            (before.angular + inertia.inverse() * torque).length(),
            drift.angular.length(),
            std::f64::consts::FRAC_PI_4 / H,
            after.angular.length()
        );
        results.push((
            dy,
            lateral,
            (j - (after.linear - before.linear)).length(),
            angular_error,
        ));
    }
    for (dy, lateral, linear_error, angular_error) in results {
        assert!((0.066..0.067).contains(&dy));
        assert_eq!(lateral, 0.);
        assert!(linear_error <= 1e-10 && angular_error <= 1e-10);
    }
}

mod prediction;

use super::*;
use crate::precision::RIGID_CONTACT_M;
use crate::solver::kernel::Pose;

const H: f64 = crate::DT / 4.;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum History {
    Cold,
    Loaded,
    Returned,
}

#[derive(Clone, Copy, Debug)]
struct Input {
    old: History,
    kg: f64,
    down: f64,
    gravity: f64,
    bounce: f64,
}

#[derive(Debug)]
struct ResultAtZero {
    split: bool,
    was_loaded: bool,
    incoming: f64,
    impact_j: f64,
    impact_v: f64,
    kick_j: f64,
    kick_v: f64,
    kick_seed: f64,
}

fn run(case: Input, compare_threshold: bool) -> ResultAtZero {
    let (mut w, mut pipeline) = fixture();
    w.integration_parameters.dt = H;
    let mut support = ColliderBuilder::cuboid(1., 1., 0.5).friction(0.);
    support.restitution = case.bounce;
    let mut cargo = ColliderBuilder::ball(0.5)
        .friction(0.)
        .density(6. * case.kg / std::f64::consts::PI);
    cargo.restitution = case.bounce;
    let (floor, _) = w.insert(RigidBodyBuilder::fixed().binding(1, 0), support);
    let (body, _) = w.insert(
        RigidBodyBuilder::dynamic()
            .binding(2, 1)
            .translation(Vector::Z),
        cargo,
    );
    if case.old != History::Cold {
        w.gravity = -8. * Vector::Z;
        pipeline.step(&mut w, &());
        assert!(
            w.narrow_phase
                .contact_pairs()
                .next()
                .unwrap()
                .total_impulse_magnitude()
                > 0.
        );
        if case.old == History::Returned {
            w.bodies[floor].set_position(Pose::from_translation(-2. * Vector::Z), true);
            pipeline.step(&mut w, &());
            assert!(
                w.narrow_phase
                    .contact_pairs()
                    .all(|pair| !pair.has_any_active_contact())
            );
            w.bodies[floor].set_position(Pose::IDENTITY, true);
        }
        w.bodies[body].set_position(Pose::from_translation(Vector::Z), true);
    }
    w.gravity = -case.gravity * Vector::Z;
    w.bodies[body].set_linvel(-case.down * Vector::Z, true);
    let mut clock = Clock::default();
    clock.begin(&w, &[floor, body], 0., H);
    let initial = pipeline.initial_due(&mut w, &(), &mut clock);
    let pair = w.narrow_phase.contact_pairs().next().unwrap();
    let manifold = &pair.solver_manifolds()[0];
    assert_eq!(manifold.data.solver_contacts.len(), 1);
    let was_loaded = manifold.data.solver_contacts[0].was_loaded();
    let incoming = w.bodies[body].linvel().z;
    let mut pass = SolvedPass::new(Phase::Impact, clock.window(0.));
    let mut impact_j = 0.;
    let mut impact_v = incoming;
    let selected = initial.filter(|_| !compare_threshold || -incoming * H > RIGID_CONTACT_M);
    let split = selected.is_some();
    if let Some(selection) = selected {
        pipeline
            .step_pass(&mut w, &(), &mut clock, &selection, &mut pass)
            .unwrap();
        assert_eq!(
            (
                clock.time,
                pass.window.time,
                pass.window.external_dt,
                pass.window.drift_dt
            ),
            (0., 0., 0., 0.)
        );
        assert_eq!(pipeline.free_motion().count(), 0);
        assert_eq!(pipeline.warm_rows(), 0);
        assert_eq!(pass.rows.len(), 1);
        impact_j = w
            .narrow_phase
            .contact_pairs()
            .next()
            .unwrap()
            .total_impulse_magnitude();
        impact_v = w.bodies[body].linvel().z;
        pipeline.refresh_history(&mut w, &pass);
    }
    pass.begin(Phase::Kick, clock.window(H));
    pipeline.build_islands_and_solve_velocity_constraints(
        &mut w,
        &(),
        Some((&SolveSelection::kick(), &mut pass)),
    );
    assert_eq!(pass.rows.len(), 1);
    assert_eq!(pass.window.time, 0.);
    let mut free = pipeline.free_motion();
    let (id, delta, free_v, _) = free.next().unwrap().unwrap();
    assert_eq!(id, body);
    assert!(free.next().is_none());
    assert!((free_v.z - impact_v - delta.z).abs() <= 1e-14);
    assert!(
        (delta.z + H * case.gravity).abs() <= 1e-14,
        "free={delta:?}"
    );
    let kick_j = w
        .narrow_phase
        .contact_pairs()
        .next()
        .unwrap()
        .total_impulse_magnitude();
    let kick_v = w.bodies[body].linvel().z;
    let kick_seed = pipeline.seeds().map(|s| s.3).sum();
    let result = ResultAtZero {
        split,
        was_loaded,
        incoming,
        impact_j,
        impact_v,
        kick_j,
        kick_v,
        kick_seed,
    };
    assert!(
        (impact_j - case.kg * (impact_v - incoming)).abs() < 1e-10,
        "{case:?}: {result:?}"
    );
    assert!(
        (kick_j - case.kg * (kick_v - impact_v + H * case.gravity)).abs() < 1e-10,
        "{case:?}: {result:?}"
    );
    result
}

#[test]
fn an_initial_velocity_band_would_fold_a_real_impact_into_the_gravity_kick() {
    let edge = RIGID_CONTACT_M / H;
    let mut below = edge.next_down();
    let mut above = edge.next_up();
    while below * H >= RIGID_CONTACT_M {
        below = below.next_down();
    }
    while above * H <= RIGID_CONTACT_M {
        above = above.next_up();
    }
    for (old, kg, gravity, bounce) in [
        (History::Loaded, 1., 8., 0.),
        (History::Loaded, 1., 0., 0.),
        (History::Cold, 1., 8., 0.5),
        (History::Cold, 65536., 0., 0.5),
        (History::Returned, 1., 8., 0.5),
    ] {
        for down in [0., 1e-10, below, edge, above, 1.] {
            let case = Input {
                old,
                kg,
                down,
                gravity,
                bounce,
            };
            let exact = run(case, false);
            let band = run(case, true);
            eprintln!("{case:?} strict={exact:?} band={band:?}");
            assert_eq!(exact.was_loaded, old == History::Loaded);
            assert_eq!(exact.incoming, -down);
            assert_eq!(exact.split, down > 0.);
            assert_eq!(band.split, down * H > RIGID_CONTACT_M);
            assert!((exact.impact_j - kg * down * (1. + bounce)).abs() < 1e-10);
            assert!((exact.impact_v - bounce * down).abs() < 1e-12);
            assert!((exact.kick_v - (bounce * down - gravity * H).max(0.)).abs() < 1e-12);
            assert!(
                (exact.impact_j + exact.kick_j - kg * (exact.kick_v + down + H * gravity)).abs()
                    < 1e-10
            );
            if exact.split {
                assert_eq!(exact.kick_seed, 0.);
            }
            if down == 0. && old == History::Loaded {
                assert!(exact.kick_seed > 0.);
            }
            if exact.split && !band.split {
                assert_eq!(band.impact_j, 0.);
                assert!(exact.impact_j > 0.);
            }
        }
    }
}

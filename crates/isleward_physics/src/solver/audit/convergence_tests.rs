use super::{ContactRow, Motion, Report, StepAudit};
use crate::{
    Body, Collider, DT, Mass, Pose,
    broad_phase::BroadPhase,
    solver::{SolveDiagnostic, SolvePass, SolveStop, small_steps::SmallSteps},
};
use glam::DVec3;

const X: DVec3 = DVec3::X;
const Z: DVec3 = DVec3::Z;
const ZERO: DVec3 = DVec3::ZERO;
const H: f64 = DT / 4.;
const KG: f64 = 100.;

fn cube(id: u64, center: DVec3, linear: DVec3) -> Body {
    let half = DVec3::splat(0.5);
    Body {
        id,
        pose: Pose {
            translation: center,
            ..Pose::IDENTITY
        },
        mass: Mass::cuboid(-half, half, KG),
        colliders: [Collider::cuboid(-half, half)].into(),
        prescribed: false,
        sleeping: false,
        linear,
        angular: ZERO,
        gravity: ZERO,
    }
}

fn support() -> [Body; 2] {
    let offset = 10. * DVec3::Y;
    let mut floor = cube(3, offset, ZERO);
    floor.prescribed = true;
    let mut load = cube(4, offset + Z, ZERO);
    load.gravity = -9.81 * Z;
    [floor, load]
}

fn check_pass(s: &SolveDiagnostic, pass: SolvePass, time: f64, rows: &[ContactRow]) {
    assert_eq!(s.pass, pass);
    assert_eq!(s.time, time);
    assert_eq!(s.constraints, rows.len());
    assert!(!s.stopped_by_delta);
    assert!(s.last_delta_mps.is_finite() && s.max_normal_error_mps.is_finite());
    let warm = rows
        .iter()
        .filter(|r| r.seed_normal != 0. || r.seed_friction != ZERO)
        .count();
    assert_eq!(s.warm_rows, warm);
    let rounds = match s.pass {
        SolvePass::Impact => {
            assert_eq!(warm, 0);
            assert_eq!(s.stop, SolveStop::RepeatedState { skipped: 112 });
            (0, 16)
        }
        SolvePass::Kick => {
            assert_eq!(s.stop, SolveStop::FixedBudget);
            (12, 12)
        }
        SolvePass::Untimed => panic!("untimed solve at {time}"),
    };
    assert_eq!((s.iterations, s.stabilization_iterations), rounds);
}

fn measure(initial: &[Body]) -> (StepAudit, Vec<SolveDiagnostic>) {
    let mut plain = initial.to_vec();
    let mut engine = SmallSteps::default();
    engine
        .step(&mut BroadPhase::default(), &mut plain, DT)
        .unwrap();
    let mut observed = initial.to_vec();
    let solves = BroadPhase::default()
        .step_with_convergence(&mut observed, DT)
        .unwrap();
    let mut audited = initial.to_vec();
    let audit = BroadPhase::default()
        .step_with_audit(&mut audited, DT)
        .unwrap();
    for end in [observed, audited] {
        assert_eq!(Motion::snapshot(&end), Motion::snapshot(&plain));
    }
    let stats = engine.stats();
    let impacts = solves
        .iter()
        .filter(|s| s.pass == SolvePass::Impact)
        .count();
    assert_eq!(stats.kicks.skipped_iterations, 0);
    assert_eq!(
        stats.initial_impacts.repeated_passes + stats.swept_impacts.repeated_passes,
        impacts
    );
    assert_eq!(
        stats.initial_impacts.skipped_iterations + stats.swept_impacts.skipped_iterations,
        impacts * 112
    );
    assert_eq!(solves.len(), stats.solves);
    assert_eq!(
        solves.iter().map(|s| s.constraints).sum::<usize>(),
        stats.contacts
    );
    assert_eq!(
        solves.iter().map(|s| s.warm_rows).sum::<usize>(),
        stats.warm_rows
    );
    assert!(audit.substeps.windows(2).all(|p| p[0].time < p[1].time));
    let mut actual = solves.iter();
    for s in &audit.substeps {
        let split = match &s.impact {
            Some(hit) => {
                assert_eq!(hit.rows.start, 0);
                assert!(s.external_dt > 0.);
                hit.rows.end
            }
            None if s.external_dt == 0. => s.rows.len(),
            None => 0,
        };
        let (impact, kick) = s.rows.split_at(split);
        for (pass, rows) in [(SolvePass::Impact, impact), (SolvePass::Kick, kick)] {
            if !rows.is_empty() {
                check_pass(actual.next().unwrap(), pass, s.time, rows);
            }
        }
    }
    assert_eq!(actual.next(), None);
    (audit, solves)
}

fn visits(solves: &[SolveDiagnostic]) -> (usize, usize) {
    solves.iter().fold((0, 0), |(biased, stable), s| {
        (
            biased + s.constraints * s.iterations,
            stable + s.constraints * s.stabilization_iterations,
        )
    })
}

#[test]
fn equal_time_and_row_count_preserve_both_samples_in_execution_order() {
    let impact = SolveDiagnostic {
        time: H,
        pass: SolvePass::Impact,
        constraints: 4,
        warm_rows: 0,
        iterations: 0,
        stabilization_iterations: 128,
        stop: SolveStop::FixedBudget,
        stopped_by_delta: false,
        last_delta_mps: 0.25,
        max_normal_error_mps: 0.125,
    };
    let kick = SolveDiagnostic {
        pass: SolvePass::Kick,
        iterations: 12,
        stabilization_iterations: 12,
        last_delta_mps: 0.0625,
        max_normal_error_mps: 0.5,
        ..impact
    };
    let mut records = Vec::new();
    let mut report = Report::Convergence(&mut records);
    report.convergence(impact);
    report.convergence(kick);
    assert_eq!(records, [impact, kick]);
}

#[test]
fn touching_cubes_keep_the_zero_load_kick_after_the_same_time_impact() {
    for reverse in [false, true] {
        let mut pair = [cube(1, ZERO, 3. * X), cube(2, X, ZERO)];
        if reverse {
            pair.reverse();
        }
        let (audit, solves) = measure(&pair);
        assert_eq!(audit.substeps.len(), 5);
        let first = &audit.substeps[0];
        assert_eq!(first.impact.as_ref().unwrap().rows, 0..4);
        assert_eq!(first.rows.len(), 8);
        let impact: f64 = first.rows[..4].iter().map(|r| r.net.normal_impulse).sum();
        assert!((impact - KG * 3. / 2.).abs() < 1e-8);
        assert!(first.rows[4..].iter().all(|r| r.net.normal_impulse < 1e-10));
        assert_eq!(solves.len(), 5);
        assert!(solves.iter().all(|s| s.constraints == 4));
        assert_eq!(solves[0].time, 0.);
        assert_eq!(solves[0].pass, SolvePass::Impact);
        assert_eq!(solves[1].warm_rows, 0);
        for (i, s) in solves[1..].iter().enumerate() {
            assert_eq!(s.time, i as f64 * H);
            assert_eq!(s.pass, SolvePass::Kick);
        }
        assert_eq!(visits(&solves[..2]), (48, 112));
        assert_eq!(visits(&solves), (192, 256));
        eprintln!(
            "reverse={reverse} first={:?} visits={:?}",
            &solves[..2],
            visits(&solves)
        );
    }
}

#[test]
fn remote_support_is_in_the_kick_but_outside_the_impact_closure() {
    let mut scene = vec![cube(1, ZERO, 3. * X), cube(2, X, ZERO)];
    scene.extend(support());
    let (audit, solves) = measure(&scene);
    let first = &audit.substeps[0];
    assert_eq!(first.impact.as_ref().unwrap().rows, 0..4);
    assert!(
        first.rows[..4]
            .iter()
            .all(|r| r.net.first <= 2 && r.net.second <= 2)
    );
    let remote: f64 = first.rows[4..]
        .iter()
        .filter(|r| r.net.first == 4 || r.net.second == 4)
        .map(|r| r.net.normal_impulse)
        .sum();
    assert!((remote - KG * 9.81 * H).abs() < 1e-8);
    assert_eq!((solves[0].constraints, solves[1].constraints), (4, 8));
    assert_eq!(visits(&solves[..2]), (96, 160));
    assert!(solves[2..].iter().any(|s| s.warm_rows > 0));
}

#[test]
fn only_nonempty_passes_are_reported_even_at_the_terminal_boundary() {
    let (_, kicks) = measure(&support());
    assert_eq!(kicks.len(), 4);
    assert!(kicks.iter().all(|s| s.pass == SolvePass::Kick));
    assert_eq!(visits(&kicks), (192, 192));

    let speed = 15.;
    let (audit, hits) = measure(&[
        cube(1, ZERO, speed * X),
        cube(2, (1. + speed * DT) * X, ZERO),
    ]);
    assert_eq!(hits.len(), 1);
    assert_eq!((hits[0].pass, hits[0].time), (SolvePass::Impact, DT));
    assert_eq!(visits(&hits), (0, 64));
    let end = audit.substeps.last().unwrap();
    assert_eq!((end.time, end.external_dt, end.drift_dt), (DT, 0., 0.));
    assert_eq!(end.rows.len(), 4);

    let (free, none) = measure(&[cube(1, ZERO, X)]);
    assert!(none.is_empty());
    assert!(free.substeps.iter().all(|s| s.rows.is_empty()));
}

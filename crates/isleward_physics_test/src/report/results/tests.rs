use super::*;
use crate::{Tier, cube, world::World};
use glam::DVec3;
use std::collections::BTreeMap;

fn solve(
    stop: SolveStop,
    rounds: [usize; 2],
    warm: usize,
    delta: f64,
    error: f64,
) -> SolveDiagnostic {
    SolveDiagnostic {
        pass: isleward_physics::solver::SolvePass::Kick,
        time: 0.,
        constraints: 4,
        warm_rows: warm,
        iterations: rounds[0],
        stabilization_iterations: rounds[1],
        stop,
        stopped_by_delta: stop == SolveStop::Delta,
        last_delta_mps: delta,
        max_normal_error_mps: error,
    }
}

fn fields(checks: &Checks) -> BTreeMap<&'static str, String> {
    let case = Case::new("test", "n=1", Tier::Quick, |_| {});
    let mut line = Vec::new();
    checks.write_result(&mut line, &case, "pass", 123).unwrap();
    let line = String::from_utf8(line).unwrap();
    let values = line.strip_suffix('\n').unwrap().split('\t');
    assert_eq!(HEADER.split('\t').count(), values.clone().count());
    let row: BTreeMap<_, _> = HEADER.split('\t').zip(values.map(String::from)).collect();
    assert_eq!(row.len(), 28);
    row
}

#[test]
fn legacy_prefix_and_actual_stop_counts_survive_multiple_frames() {
    assert!(HEADER.starts_with(concat!(
        "id\tparams\tstatus\tchecks\tcapped\tsolves\tsweeps\tblock_ok\tblock_rejected\twarm",
        "\tresidual_mps\tpenetration_m\tviolations\tfirst\ttransfer_ok\ttransfer_rejected",
        "\titerations\telapsed_us\tfriction_ok\tfriction_rejected\t",
    )));
    let mut checks = Checks::default();
    checks.convergence.record(&[
        solve(SolveStop::FixedBudget, [5, 3], 2, 0.25, 0.5),
        solve(SolveStop::Delta, [2, 0], 0, 0.01, 0.75),
    ]);
    checks
        .convergence
        .record(&[solve(SolveStop::IterationLimit, [6, 1], 1, 0.125, 0.1)]);
    let row = fields(&checks);
    assert_eq!(row["elapsed_us"], "123");
    assert_eq!(row["convergence_frames"], "2");
    assert_eq!(row["solves"], "3");
    assert_eq!(row["fixed_budget"], "1");
    assert_eq!(row["stopped_by_delta"], "1");
    assert_eq!(row["capped"], "1");
    assert_eq!(row["unobserved"], "0");
    assert_eq!(row["iterations"], "13");
    assert_eq!(row["stabilization_iterations"], "4");
    assert_eq!(row["warm"], "3");
    assert_eq!(row["max_last_delta_mps"], "2.5e-1");
    assert_eq!(row["residual_mps"], "7.5e-1");
    let mut cycle = solve(
        SolveStop::RepeatedState { skipped: 112 },
        [0, 16],
        0,
        1e-17,
        0.,
    );
    cycle.pass = isleward_physics::SolvePass::Impact;
    checks.convergence.record(&[cycle]);
    let row = fields(&checks);
    assert_eq!(row["solves"], "4");
    assert_eq!(row["stabilization_iterations"], "20");
    assert_eq!(row["repeated_state"], "1");
    assert_eq!(row["skipped_iterations"], "112");
    assert_eq!(row["fixed_budget"], "1");
    assert_eq!(row["stopped_by_delta"], "1");
}

#[test]
fn uninstrumented_empty_and_measured_zero_are_distinct() {
    let mut checks = Checks::default();
    checks.record_group(&[], &Default::default());
    for n in 0..=1 {
        if n == 1 {
            checks.convergence.record(&[]);
        }
        let row = fields(&checks);
        assert_eq!(row["convergence_frames"], n.to_string());
        assert_eq!(row["solves"], "0");
        assert_eq!(row["residual_mps"], "0e0");
        assert_eq!(row["stabilization_iterations"], "NA");
        assert_eq!(row["skipped_iterations"], "NA");
        assert_eq!(row["max_last_delta_mps"], "NA");
    }
    checks
        .convergence
        .record(&[solve(SolveStop::FixedBudget, [1, 0], 0, 0., 0.)]);
    let row = fields(&checks);
    assert_eq!(row["stabilization_iterations"], "0");
    assert_eq!(row["skipped_iterations"], "0");
    assert_eq!(row["max_last_delta_mps"], "0e0");
    assert_eq!(row["capped"], "0");
    checks
        .convergence
        .record(&[solve(SolveStop::Delta, [0, 0], 0, 0., 0.)]);
    assert_eq!(fields(&checks)["max_last_delta_mps"], "NA");
}

#[test]
fn missing_observations_are_not_zero_or_a_complete_peak() {
    let mut checks = Checks::default();
    checks
        .convergence
        .record(&[solve(SolveStop::Unobserved, [0, 0], 0, 0., 0.)]);
    let missing = fields(&checks);
    assert_eq!(missing["solves"], "1");
    assert_eq!(missing["unobserved"], "1");
    assert_eq!(missing["stabilization_iterations"], "NA");
    assert_eq!(missing["skipped_iterations"], "NA");
    assert_eq!(missing["max_last_delta_mps"], "NA");
    checks
        .convergence
        .record(&[solve(SolveStop::FixedBudget, [3, 2], 1, 0.25, 0.125)]);
    let partial = fields(&checks);
    assert_eq!(partial["solves"], "2");
    assert_eq!(partial["unobserved"], "1");
    assert_eq!(partial["capped"], "0");
    assert_eq!(partial["iterations"], "3");
    assert_eq!(partial["warm"], "1");
    assert_eq!(partial["residual_mps"], "1.25e-1");
    assert_eq!(partial["stabilization_iterations"], "NA");
    assert_eq!(partial["skipped_iterations"], "NA");
    assert_eq!(partial["max_last_delta_mps"], "NA");
}

#[test]
fn supported_body_reports_current_seeds_and_fixed_rounds() {
    let mut bodies = [
        cube(1, 1., -0.5 * DVec3::Z, DVec3::ZERO),
        cube(2, 100., 0.5 * DVec3::Z, DVec3::ZERO),
    ];
    bodies[0].prescribed = true;
    bodies[1].gravity = -9.81 * DVec3::Z;
    let mut checks = Checks::default();
    let frame = World::default().step(&mut checks, &mut bodies);
    let seeds = frame
        .audit
        .substeps
        .iter()
        .flat_map(|s| &s.rows)
        .filter(|r| r.seed_normal != 0. || r.seed_friction != DVec3::ZERO)
        .count();
    assert!(seeds > 0);
    assert_eq!(frame.solves.len(), crate::world::SUBSTEPS);
    let row = fields(&checks);
    assert_eq!(row["convergence_frames"], "1");
    assert_eq!(row["warm"], seeds.to_string());
    assert_eq!(row["fixed_budget"], frame.solves.len().to_string());
    assert_eq!(row["capped"], "0");
    assert_eq!(row["iterations"], (12 * frame.solves.len()).to_string());
    assert_eq!(row["stabilization_iterations"], row["iterations"]);
    let peak = frame
        .solves
        .iter()
        .map(|s| s.last_delta_mps)
        .reduce(f64::max)
        .unwrap();
    assert_eq!(row["max_last_delta_mps"].parse::<f64>().unwrap(), peak);
}

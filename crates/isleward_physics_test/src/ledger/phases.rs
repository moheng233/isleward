use super::*;
use crate::world::cuboid;
use isleward_physics::solver::audit::{Attempt, ContactRow};

const O: DVec3 = DVec3::ZERO;
const X: DVec3 = DVec3::X;

fn verify(f: &Frame) -> Option<&'static str> {
    let mut c = Checks::default();
    reconcile(&mut c, f);
    c.first_rule
}

fn load() -> Frame {
    let mut falling = cube(1, 1., O, 3. * X);
    falling.gravity = 9.81 * X;
    let mut wall = cube(2, 1., X, O);
    wall.prescribed = true;
    once(&mut Checks::default(), vec![falling, wall])
}

fn impulse(rows: &[ContactRow]) -> f64 {
    rows.iter().map(|r| r.net.normal_impulse).sum()
}

fn wall_load(rows: &[ContactRow]) -> (DVec3, DVec3) {
    let mut impulse = O;
    let mut moment = O;
    for row in rows {
        let j = row.net;
        let sign = if j.second == 2 { 1. } else { -1. };
        let load = sign * (j.normal * j.normal_impulse + j.friction_impulse);
        impulse += load;
        moment += j.point.cross(load);
    }
    (impulse, moment)
}

fn update_contacts(f: &mut Frame) {
    f.contacts = f
        .audit
        .substeps
        .iter()
        .flat_map(|s| &s.rows)
        .map(|r| r.net)
        .filter(|j| j.normal_impulse != 0. || j.friction_impulse != O)
        .collect();
}

#[test]
fn touching_pair_keeps_the_impact_out_of_the_gravity_kick() {
    for reverse in [false, true] {
        let mut pair = [cube(1, 100., O, 3. * X), cube(2, 100., X, O)];
        if reverse {
            pair.reverse();
        }
        let mut c = Checks::default();
        let mut world = World::default();
        let first = world.step(&mut c, &mut pair);
        let work = |solves: &[SolveDiagnostic]| {
            solves
                .iter()
                .map(|s| s.constraints * (s.iterations + s.stabilization_iterations))
                .sum::<usize>()
        };
        assert_eq!(first.solves.len(), 5);
        assert_eq!(
            first.solves[0].stop,
            SolveStop::RepeatedState { skipped: 112 }
        );
        assert_eq!(first.solves[0].stabilization_iterations, 16);
        assert_eq!(work(&first.solves[..2]), 160);
        assert_eq!(work(&first.solves), 448);
        let s = &first.audit.substeps[0];
        let hit = s.impact.as_ref().unwrap();
        assert_eq!(hit.before, s.incoming);
        assert!((impulse(&s.rows[hit.rows.clone()]) - 150.).abs() < ABS_NS);
        assert!(impulse(&s.rows[hit.rows.end..]) < ABS_NS);
        for (b, a) in first.before.iter().zip(&first.after) {
            assert!(a.linear.distance(1.5 * X) < 1e-8);
            assert!((a.center() - b.center()).distance(0.025 * X) < 1e-10);
        }
        let second = world.step(&mut c, &mut pair);
        assert!(
            second
                .contacts
                .iter()
                .map(|j| j.normal_impulse)
                .sum::<f64>()
                < ABS_NS
        );
        assert!(!c.failed(), "{:?}", c.first_rule);
    }
}

#[test]
fn repeated_state_must_account_for_whole_cycles_of_a_cold_impact() {
    let mut f = once(
        &mut Checks::default(),
        vec![cube(1, 100., O, 3. * X), cube(2, 100., X, O)],
    );
    assert_eq!(verify(&f), None);
    let original = f.solves.clone();
    for (index, rounds, skipped) in [
        (0, 16, 0),
        (0, 17, 111),
        (0, 8, 120),
        (0, 16, 104),
        (1, 16, 112),
    ] {
        f.solves.clone_from(&original);
        let solve = &mut f.solves[index];
        solve.iterations = 0;
        solve.stabilization_iterations = rounds;
        solve.stop = SolveStop::RepeatedState { skipped };
        assert_eq!(verify(&f), Some("solve-stop"));
    }
    f.solves.clone_from(&original);
    f.solves[0].stop = SolveStop::FixedBudget;
    assert_eq!(verify(&f), Some("solve-stop"));
}

#[test]
fn same_clock_and_same_row_count_are_not_a_solve_identity() {
    let mut f = once(
        &mut Checks::default(),
        vec![cube(1, 100., O, 3. * X), cube(2, 100., X, O)],
    );
    assert_eq!(verify(&f), None);
    let original = f.solves.clone();
    let (hit, kick) = (original[0], original[1]);
    for s in [hit, kick] {
        assert_eq!((s.time, s.constraints, s.warm_rows), (0., 4, 0));
    }
    assert_eq!((hit.pass, kick.pass), (PhaseKind::Impact, PhaseKind::Kick));
    for (mutation, expected) in [
        "solve-pass",
        "solve-pass",
        "solve-time",
        "missing-solve",
        "unused-solve",
        "row-count",
        "solve-observed",
        "solve-stop",
        "warm-count",
        "solve-time",
    ]
    .into_iter()
    .enumerate()
    {
        f.solves.clone_from(&original);
        let solves = &mut f.solves;
        match mutation {
            0 => solves.swap(0, 1),
            1 => solves[1].pass = PhaseKind::Impact,
            2 => {
                solves.remove(1);
            }
            3 => {
                solves.pop();
            }
            4 => solves.push(kick),
            5 => {
                solves.remove(1);
                solves[0].constraints += kick.constraints;
                solves[0].iterations += kick.iterations;
                solves[0].stabilization_iterations += kick.stabilization_iterations;
            }
            6 => solves[1].stop = SolveStop::Unobserved,
            7 => solves[0].stop = SolveStop::IterationLimit,
            8 => solves[1].warm_rows += 1,
            _ => solves[0].time = SUBSTEP_DT,
        }
        assert_eq!(verify(&f), Some(expected), "mutation={mutation}");
    }
}

#[test]
fn a_matching_warm_count_must_belong_to_the_correct_phase() {
    let mut f = load();
    assert_eq!(verify(&f), None);
    let s = &mut f.audit.substeps[0];
    let n = s.impact.as_ref().unwrap().rows.end;
    assert!(s.attempts.is_empty());
    s.rows[n].seed_normal = 0.001;
    s.attempts.push(Attempt {
        kind: AttemptKind::Warm,
        accepted: true,
        rows: vec![n],
    });
    f.solves[1].warm_rows = 1;
    assert_eq!(verify(&f), None);
    f.solves[1].warm_rows = 0;
    f.solves[0].warm_rows = 1;
    assert_eq!(verify(&f), Some("warm-count"));
    let s = &mut f.audit.substeps[0];
    s.attempts[0].rows[0] = 0;
    s.rows[0].seed_normal = s.rows[n].seed_normal;
    s.rows[n].seed_normal = 0.;
    assert_eq!(verify(&f), Some("impact-cold"));
}

#[test]
fn empty_passes_do_not_consume_a_solve() {
    let mut free = once(&mut Checks::default(), vec![cube(1, 1., O, X)]);
    assert!(free.solves.is_empty());
    assert_eq!(verify(&free), None);
    let mut extra = load().solves[1];
    extra.constraints = 0;
    free.solves.push(extra);
    assert_eq!(verify(&free), Some("unused-solve"));
}

#[test]
fn interior_and_boundary_impacts_use_their_own_time_and_row_range() {
    for t in [SUBSTEP_DT / 2., SUBSTEP_DT, DT] {
        let mut c = Checks::default();
        let f = once(
            &mut c,
            vec![cube(1, 1., O, 15. * X), cube(2, 1., (1. + 15. * t) * X, O)],
        );
        let s = f.audit.substeps.iter().find(|s| s.time == t).unwrap();
        assert_eq!(s.impact.is_some(), t == SUBSTEP_DT);
        assert_eq!(s.free[0].applied, t == SUBSTEP_DT);
        assert_eq!(s.drift_dt == 0., t == DT);
        assert!((impulse(&s.rows) - 7.5).abs() < ABS_NS);
        assert!(!c.failed(), "t={t} {:?}", c.first_rule);
    }
}

#[test]
fn offset_impact_changes_the_free_spin_input() {
    let mut a = cuboid(1, DVec3::new(0.5, 0.35, 0.2), 1., O, 3. * X);
    a.angular = DVec3::new(1., 0.5, -0.4);
    let b = cube(2, 1., DVec3::new(1., 0.65, 0.), O);
    let mut f = once(&mut Checks::default(), vec![a, b]);
    let s = &f.audit.substeps[0];
    let hit = s.impact.as_ref().unwrap();
    assert!(hit.solved[0].angular.distance(hit.before[0].angular) > 0.1);
    let dw = s.before[0].angular - hit.solved[0].angular;
    assert_eq!(dw, s.free[0].gyroscopic_angular);
    assert!(dw.length() > 1e-6);
    assert_eq!(verify(&f), None);
    let s = &mut f.audit.substeps[0];
    s.before[0].angular = s.impact.as_ref().unwrap().solved[0].angular;
    s.free[0].gyroscopic_angular = O;
    assert_eq!(verify(&f), Some("gyroscopic[Nms]"));
}

#[test]
fn static_load_cannot_replace_the_measured_recoil() {
    let mut f = load();
    let s = &f.audit.substeps[0];
    let hit = s.impact.as_ref().unwrap();
    let n = hit.rows.end;
    let body = &f.before[0];
    assert_eq!(body.mass.kg * body.linear, 3. * X);
    assert!((impulse(&s.rows[..n]) - 3.).abs() < ABS_NS);
    let static_j = 9.81 * SUBSTEP_DT;
    let pressure = wall_load(&s.rows[n..]).0;
    let p_after = body.mass.kg * s.solved[0].linear;
    let p_hit = body.mass.kg * hit.solved[0].linear;
    assert!((pressure + p_after - p_hit - static_j * X).length() < ABS_NS);
    assert_eq!(verify(&f), None);

    // 冻结实测反例，不能要求求解器永远保留这一残速。
    let measured = 0.040875022912233105;
    let recoil = -2.2912232992833292e-8;
    assert!((measured - static_j).abs() > ABS_NS);
    assert!((measured + recoil - static_j).abs() < ABS_NS);
    let s = &mut f.audit.substeps[0];
    s.rows[n].net.normal_impulse += static_j - pressure.x;
    assert!((impulse(&s.rows[n..]) - static_j).abs() < ABS_NS);
    s.solved[0].linear.x = recoil;
    s.after[0].linear.x = recoil;
    update_contacts(&mut f);
    assert_eq!(verify(&f), Some("balance[Ns]"));
}

#[test]
fn equal_and_opposite_booking_errors_do_not_cancel_across_phases() {
    for couple in [false, true] {
        let mut f = load();
        assert_eq!(verify(&f), None);
        let s = &mut f.audit.substeps[0];
        let n = s.impact.as_ref().unwrap().rows.end;
        let original = wall_load(&s.rows);
        let hit = wall_load(&s.rows[..n]);
        let arm = s.rows[0].net.point - s.rows[1].net.point;
        let delta = 1e-4 * s.rows[0].net.normal.cross(arm).normalize();
        for i in 0..=usize::from(couple) {
            let p = s.rows[i].net.point;
            let k = n + s.rows[n..].iter().position(|r| r.net.point == p).unwrap();
            let change = if i == 0 { delta } else { -delta };
            for (index, d) in [(i, change), (k, -change)] {
                let j = &mut s.rows[index].net;
                j.friction_impulse += if j.second == 2 { d } else { -d };
                assert!(j.friction_impulse.dot(j.normal).abs() < 1e-12);
                assert!(j.friction_impulse.length() <= MU * j.normal_impulse);
            }
        }
        let changed = wall_load(&s.rows);
        assert!(changed.0.distance(original.0) < ABS_NS);
        assert!(changed.1.distance(original.1) < ABS_NMS);
        let hit_after = wall_load(&s.rows[..n]);
        assert_eq!(hit_after.0.distance(hit.0) < ABS_NS, couple);
        assert!(hit_after.1.distance(hit.1) > ABS_NMS);
        update_contacts(&mut f);
        let expected = if couple {
            "balance[Nms]"
        } else {
            "balance[Ns]"
        };
        assert_eq!(verify(&f), Some(expected));
    }
}

#[test]
fn moved_rows_and_intermediate_motion_are_observed() {
    let mut f = load();
    let n = f.audit.substeps[0].impact.as_ref().unwrap().rows.end;
    assert_eq!(verify(&f), None);
    let original = f.audit.clone();
    for mutation in 0..6 {
        f.audit.clone_from(&original);
        let s = &mut f.audit.substeps[0];
        let hit = s.impact.as_mut().unwrap();
        match mutation {
            0 => s.rows.swap(0, n),
            1 => hit.rows.end -= 1,
            2 => hit.rows.end += 1,
            3 => {
                hit.solved[0].linear += X;
                s.before[0].linear += X;
            }
            4 => s.rows[0] = s.rows[1].clone(),
            _ => {
                hit.solved[0].angular += X;
                s.before[0].angular += X;
            }
        }
        assert!(verify(&f).is_some(), "missed mutation {mutation}");
    }
}

#[test]
fn moving_a_zero_row_across_the_boundary_changes_each_phase_count() {
    let mut f = once(
        &mut Checks::default(),
        vec![cube(1, 100., O, 3. * X), cube(2, 100., X, O)],
    );
    assert_eq!(verify(&f), None);
    let s = &mut f.audit.substeps[0];
    let hit = s.impact.as_mut().unwrap();
    let row = &s.rows[hit.rows.end];
    assert_eq!((row.seed_normal, row.seed_friction), (0., O));
    assert_eq!((row.net.normal_impulse, row.net.friction_impulse), (0., O));
    hit.rows.end += 1;
    assert_eq!(verify(&f), Some("row-count"));
}

#[test]
fn a_single_body_cannot_forge_an_empty_impact_at_dt() {
    let mut f = once(&mut Checks::default(), vec![cube(1, 1., O, X)]);
    assert_eq!(verify(&f), None);
    let s = &mut f.audit.substeps[SUBSTEPS - 1];
    s.sweep_limit = Some([1, 1]);
    s.sweep_pairs.push([(1, 0), (1, 0)]);
    assert_eq!(verify(&f), Some("sweep-source"));
}

#[test]
fn every_raw_leaf_must_belong_to_the_sampled_body() {
    let mut f = once(
        &mut Checks::default(),
        vec![cube(1, 1., O, 15. * X), cube(2, 1., 1.0625 * X, O)],
    );
    assert_eq!(verify(&f), None);
    let original = f.audit.clone();
    assert!(!original.substeps[0].sweep_pairs.is_empty());
    for bad in [[(1, 0), (2, 1)], [(1, 0), (7, 0)], [(2, 0), (2, 0)]] {
        f.audit.clone_from(&original);
        f.audit.substeps[0].sweep_pairs.push(bad);
        assert_eq!(verify(&f), Some("sweep-source"));
    }
    f.audit.clone_from(&original);
    f.audit.substeps[1].rows[0].leaves[0] = usize::MAX;
    assert_eq!(verify(&f), Some("source"));
}

#[test]
fn a_shared_pose_edit_cannot_hide_behind_an_unchanged_center() {
    let mut f = once(&mut Checks::default(), vec![cube(1, 1., O, X)]);
    assert_eq!(verify(&f), None);
    let s = &mut f.audit.substeps[1];
    for motions in [
        &mut s.incoming,
        &mut s.before,
        &mut s.solved,
        &mut s.after,
        &mut s.path,
    ] {
        motions[0].pose.translation += X;
    }
    assert_eq!(verify(&f), Some("motion-center"));
}

#[test]
fn every_body_has_one_projection_flag_and_a_matching_drift_origin() {
    let mut f = once(&mut Checks::default(), vec![cube(1, 1., O, O)]);
    assert_eq!(verify(&f), None);
    let original = f.audit.clone();
    for (kind, rule) in [
        "incomplete-boundary",
        "incomplete-boundary",
        "sleep-state",
        "path-origin",
    ]
    .into_iter()
    .enumerate()
    {
        f.audit.clone_from(&original);
        let s = &mut f.audit.substeps[1];
        match kind {
            0 => s.balanced.clear(),
            1 => s.balanced.push(false),
            2 => s.balanced[0] = !s.balanced[0],
            _ => s.path[0].sleeping = !s.path[0].sleeping,
        }
        assert_eq!(verify(&f), Some(rule));
    }
}

#[test]
fn malformed_or_unobserved_boundary_impacts_are_rejected() {
    let mut f = load();
    assert_eq!(verify(&f), None);
    let original = f.audit.clone();
    for mutation in 0..10 {
        f.audit.clone_from(&original);
        let s = &mut f.audit.substeps[0];
        let hit = s.impact.as_mut().unwrap();
        match mutation {
            0 => hit.rows.start = 1,
            1 => hit.rows.end = s.rows.len() + 1,
            2 => hit.before.clear(),
            3 => hit.solved.clear(),
            4 => hit.before[0].id = 2,
            5 => hit.solved[0].center += X,
            6 => hit.before[0].linear = O,
            7 => hit.solved[1].angular += X,
            8 => s.impact = None,
            _ => {
                s.rows[0].seed_normal = 1.;
                s.attempts.push(Attempt {
                    kind: AttemptKind::Warm,
                    accepted: true,
                    rows: vec![0],
                });
                f.solves[0].warm_rows += 1;
            }
        }
        assert!(verify(&f).is_some(), "missed mutation {mutation}");
    }
}

#[test]
fn a_phase_view_rejects_an_orphan_terminal_and_truncated_drift() {
    let mut f = once(&mut Checks::default(), vec![cube(1, 1., O, X)]);
    let steps = &mut f.audit.substeps;
    assert!(phases(steps, 0).is_ok());
    assert!(phases(&steps[SUBSTEPS..], 0).is_err());
    assert!(phases(&steps[..SUBSTEPS], SUBSTEPS - 1).is_err());
    steps[1].path.clear();
    assert!(phases(steps, 1).is_err());
}

#[test]
fn a_drift_gap_or_an_extra_terminal_kick_cannot_be_unobserved() {
    let mut f = once(&mut Checks::default(), vec![cube(1, 1., O, X)]);
    assert_eq!(verify(&f), None);
    let original = f.audit.clone();
    for mutation in 0..5 {
        f.audit.clone_from(&original);
        let steps = &mut f.audit.substeps;
        match mutation {
            0 => steps[0].drift_dt = 0.,
            1 => steps[1].drift_dt *= 0.5,
            2 => steps[SUBSTEPS].drift_dt = SUBSTEP_DT,
            3 => steps[SUBSTEPS].free[0].applied = true,
            _ => steps[SUBSTEPS].impact = Some(Default::default()),
        }
        assert!(verify(&f).is_some(), "missed mutation {mutation}");
    }
}

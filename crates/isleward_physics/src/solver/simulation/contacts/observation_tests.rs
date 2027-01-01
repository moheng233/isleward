use super::*;
use crate::solver::simulation::Simulation;
use crate::{
    Body, Collider, DT, Mass, Pose, SolvePhase,
    broad_phase::BroadPhase,
    solver::audit::{StepAudit, Substep},
};

const H: f64 = 1. / 240.;

fn world() -> r::State {
    let mut w = Simulation::new(Default::default()).world;
    w.integration_parameters.dt = H;
    w
}

fn observed_patches() -> Contacts {
    let mut w = world();
    w.gravity = -r::Vector::Z * 9.81;
    w.insert(
        r::RigidBodyBuilder::fixed().binding(10, 0),
        r::ColliderBuilder::cuboid(10., 10., 0.5),
    );
    for slot in [3, 1, 2] {
        w.insert(
            r::RigidBodyBuilder::dynamic()
                .translation(r::Vector::new(slot as f64 * 2., 0., 1.))
                .binding(10 - slot as u64, slot),
            r::ColliderBuilder::cuboid(0.5, 0.5, 0.5),
        );
    }
    let mut contacts = Contacts::default();
    contacts.begin(&w);
    r::PhysicsPipeline::new().step(&mut w, &());
    contacts.collect(&w, 0., H, &mut SmallStepStats::default(), &mut Report::Off);
    assert_eq!(contacts.rows.len(), 12);
    contacts
}

#[test]
fn patch_indices_preserve_collection_order_and_filtered_frame_positions() {
    let mut contacts = observed_patches();
    let mut expected: Vec<_> = (0..12).collect();
    expected.sort_by_key(|&i| contacts.rows[i].source.patch);
    assert_eq!(contacts.retained, expected);
    assert_eq!(
        contacts.impulses(),
        expected
            .iter()
            .map(|&i| contacts.rows[i].net)
            .filter(|net| net.normal_impulse > REPORT_IMPULSE_NS)
            .collect::<Vec<_>>()
    );

    contacts.retained.retain(|i| i % 3 != 1);
    expected.retain(|i| i % 3 != 1);
    let delta = DVec3::new(1., 2., 3.);
    let ends: Vec<_> = expected
        .iter()
        .map(|&i| contacts.rows[i].end + delta)
        .collect();
    contacts.translate(delta);
    let frame = contacts.frame(H);
    assert_eq!(frame.final_contacts.len(), ends.len());
    for (sample, point) in frame.final_contacts.iter().zip(ends) {
        assert_eq!(sample.point, point);
    }
}

#[test]
fn cached_order_rechecks_current_keys_ties_and_length_after_clear() {
    let mut contacts = observed_patches();
    let mut rows = std::mem::take(&mut contacts.rows);
    let original = contacts.order.clone();
    contacts.clear();
    assert_eq!(contacts.order, original);
    assert!(contacts.frame(H).final_contacts.is_empty());

    let mut check = |rows: &[Row]| {
        update_patch_order(rows, &mut contacts.order);
        let mut expected: Vec<_> = (0..rows.len()).collect();
        expected.sort_by_key(|&i| rows[i].source.patch);
        assert_eq!(contacts.order, expected);
    };
    check(&rows);
    for (i, row) in rows.iter_mut().enumerate() {
        row.source.patch.bodies = [1, 2];
        row.source.patch.leaves = [0, i % 3];
    }
    check(&rows);
    for row in &mut rows {
        row.source.patch.leaves = [0, 0];
    }
    check(&rows);
    check(&rows[..5]);
    check(&rows[1..]);
    check(&[]);
    check(&rows);
}

fn run_sweep(
    biased: usize,
    stabilization: usize,
    observed: bool,
) -> (r::State, Option<SolveDiagnostic>) {
    let mut w = world();
    w.integration_parameters.num_internal_pgs_iterations = biased;
    w.integration_parameters
        .num_internal_stabilization_iterations = stabilization;
    let axis = r::Vector::new(0.42, -0.13, 0.71);
    let rotation = r::Rotation::from_scaled_axis(axis);
    for (i, (offset, speed)) in [
        (r::Vector::ZERO, r::Vector::new(-0.4, 0.8, 0.2)),
        (
            r::Vector::new(0.3, -0.2, 0.999),
            r::Vector::new(1.4, -0.55, -1.2),
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let rb = r::RigidBodyBuilder::dynamic()
            .translation(rotation * offset)
            .rotation(axis)
            .linvel(rotation * speed)
            .binding(20 - i as u64, i);
        let shape = r::ColliderBuilder::cuboid(0.5, 0.5, 0.5).density(1. + i as f64);
        assert_eq!(
            (rb.linear_damping, rb.angular_damping, shape.restitution),
            (0., 0., 0.)
        );
        w.insert(rb, shape);
    }
    let mut pipeline = r::PhysicsPipeline::new();
    let mut contacts = Contacts::default();
    contacts.begin(&w);
    pipeline.set_diagnostics(observed, false);
    pipeline.step(&mut w, &());
    if !observed {
        assert_eq!(pipeline.iterations().unwrap(), None);
        return (w, None);
    }
    let mut reports = vec![];
    contacts
        .collect_observed(
            &w,
            &pipeline,
            0.,
            H,
            &mut SmallStepStats::default(),
            &mut Report::Convergence(&mut reports),
        )
        .unwrap();
    assert_eq!(reports.len(), 1);
    (w, reports.pop())
}

fn point_speeds(w: &r::State) -> Vec<([r::Vector; 2], r::Vector, r::Vector)> {
    let mut samples = Vec::new();
    for pair in w.narrow_phase.contact_pairs() {
        let a = &w.bodies[w.colliders[pair.collider1].parent().unwrap()];
        let b = &w.bodies[w.colliders[pair.collider2].parent().unwrap()];
        for m in pair.solver_manifolds() {
            for contact in &m.data.solver_contacts {
                let p = &m.points[contact.contact_indices()[0] as usize].data;
                let v1 = a.linvel() + a.angvel().cross(p.solver_dp1);
                let v2 = b.linvel() + b.angvel().cross(p.solver_dp2);
                samples.push((
                    [p.solver_dp1, p.solver_dp2],
                    v2 - v1,
                    b.linvel() - a.linvel(),
                ));
            }
        }
    }
    samples
}

#[test]
fn final_sweep_matches_a_shorter_unobserved_solve_at_frozen_arms() {
    for (short, long, phase) in [
        ((3, 1), (3, 2), SolvePhase::Stabilization),
        ((1, 0), (2, 0), SolvePhase::Biased),
    ] {
        let (one_less, _) = run_sweep(short.0, short.1, false);
        let (observed, report) = run_sweep(long.0, long.1, true);
        let (plain, _) = run_sweep(long.0, long.1, false);
        let sampled = point_speeds(&observed);
        let baseline = point_speeds(&one_less);
        let full = point_speeds(&plain);
        assert_eq!(sampled, full);
        assert_eq!(baseline.len(), full.len());
        assert!(full.len() > 1);
        let mut expected = 0_f64;
        for ((arms, v, _), (old_arms, old_v, _)) in full.iter().zip(&baseline) {
            assert_eq!(arms, old_arms);
            expected = expected.max((*v - *old_v).length());
        }
        let linear_only = (full[0].2 - baseline[0].2).length();
        let report = report.unwrap();
        eprintln!("{phase:?}: independent={expected:e}, center_only={linear_only:e}, {report:?}");
        assert!(expected > 1e-5 && (expected - linear_only).abs() > 1e-5);
        assert!((report.last_delta_mps - expected).abs() < 1e-12);
        assert!((report.max_normal_error_mps - expected).abs() > 1e-5);
        assert_eq!(report.pass, SolvePass::Untimed);
        assert_eq!((report.iterations, report.stabilization_iterations), long);
        assert_eq!(report.constraints, full.len());
        assert_eq!(report.last_phase(), Some(phase));
        assert_eq!(report.stop, SolveStop::FixedBudget);
        assert_eq!(report.stopped_by_delta, report.stop == SolveStop::Delta);
        assert_eq!(report.warm_rows, 0);
    }
}

#[test]
fn exact_zero_is_an_observed_fixed_budget_not_an_early_stop_or_no_solve() {
    let mut w = world();
    let mut pipeline = r::PhysicsPipeline::new();
    let mut contacts = Contacts::default();
    let mut out = vec![];
    pipeline.set_diagnostics(true, false);
    w.insert(
        r::RigidBodyBuilder::fixed().binding(3, 0),
        r::ColliderBuilder::cuboid(1., 1., 0.5),
    );
    contacts.begin(&w);
    pipeline.step(&mut w, &());
    contacts
        .collect_observed(
            &w,
            &pipeline,
            0.,
            H,
            &mut SmallStepStats::default(),
            &mut Report::Convergence(&mut out),
        )
        .unwrap();
    assert!(out.is_empty());
    assert_eq!(pipeline.iterations().unwrap(), None);
    w.insert(
        r::RigidBodyBuilder::dynamic()
            .translation(r::Vector::Z)
            .binding(1, 1),
        r::ColliderBuilder::ball(0.5),
    );
    contacts.begin(&w);
    pipeline.step(&mut w, &());
    contacts
        .collect_observed(
            &w,
            &pipeline,
            H,
            H,
            &mut SmallStepStats::default(),
            &mut Report::Convergence(&mut out),
        )
        .unwrap();
    let [d] = out.as_slice() else {
        panic!("{out:?}")
    };
    assert_eq!(d.constraints, 1);
    assert_eq!(d.stop, SolveStop::FixedBudget);
    assert!(!d.stopped_by_delta);
    assert_eq!(d.pass, SolvePass::Untimed);
    assert_eq!(d.last_phase(), Some(SolvePhase::Stabilization));
    assert_eq!((d.iterations, d.stabilization_iterations), (12, 12));
    assert_eq!((d.last_delta_mps, d.max_normal_error_mps), (0., 0.));
    assert_eq!(
        SolveDiagnostic {
            stop: SolveStop::Unobserved,
            ..*d
        }
        .last_phase(),
        None
    );
}

#[test]
fn rotating_normal_reprojects_the_previous_world_seed_before_scaling() {
    for coefficient in [0., 0.5, 1.] {
        let mut w = world();
        w.gravity = -r::Vector::Z * 9.81;
        w.insert(r::RigidBodyBuilder::fixed(), r::ColliderBuilder::ball(0.5));
        w.insert(
            r::RigidBodyBuilder::dynamic()
                .translation(r::Vector::Z)
                .linvel(r::Vector::new(0.4, -0.21, -0.15)),
            r::ColliderBuilder::ball(0.5),
        );
        let mut pipeline = r::PhysicsPipeline::new();
        pipeline.set_diagnostics(false, true);
        pipeline.step(&mut w, &());
        assert_eq!(pipeline.warm_rows(), 0);
        let (_, _, _, cold, cold_friction) = pipeline.seeds().next().unwrap();
        assert_eq!((cold, cold_friction), (0., r::Vector::ZERO));
        let pair = w.narrow_phase.contact_pairs().next().unwrap();
        let cache = &pair.solver_manifolds()[0].points[0].data;
        let (n, t) = (cache.warmstart_impulse, cache.warmstart_tangent_world);
        assert!(n > 0. && t.length() > 1e-6);
        w.integration_parameters.warmstart_coefficient = coefficient;
        pipeline.step(&mut w, &());
        let normal = w
            .narrow_phase
            .contact_pairs()
            .next()
            .unwrap()
            .solver_manifolds()[0]
            .data
            .normal;
        assert!(normal.dot(t).abs() > 1e-6);
        let expected = (t - normal * normal.dot(t)) * coefficient;
        let mut seeds = pipeline.seeds();
        let (_, _, _, actual_normal, actual_friction) = seeds.next().unwrap();
        assert!(seeds.next().is_none());
        eprintln!(
            "coefficient={coefficient}: old=({n}, {t}), new=({actual_normal}, {actual_friction}), projected={expected}"
        );
        assert_eq!(actual_normal, n * coefficient);
        assert!((actual_friction - expected).length() < 1e-12);
        assert_eq!(pipeline.warm_rows(), usize::from(coefficient != 0.));
        assert_eq!(pipeline.iterations().unwrap(), None);
    }
}

#[test]
fn missing_measurements_are_errors_with_context_and_a_clean_retry() {
    let mut w = world();
    let mut pipeline = r::PhysicsPipeline::new();
    let mut contacts = Contacts::default();
    w.gravity = -r::Vector::Z * 9.81;
    w.insert(
        r::RigidBodyBuilder::fixed().binding(3, 0),
        r::ColliderBuilder::cuboid(1., 1., 0.5),
    );
    w.insert(
        r::RigidBodyBuilder::dynamic()
            .translation(r::Vector::Z)
            .binding(1, 1),
        r::ColliderBuilder::ball(0.5),
    );
    contacts.begin(&w);
    pipeline.step(&mut w, &());
    let mut out = vec![];
    let mut audit = StepAudit::default();
    audit.substeps.push(Substep::default());
    for (mut report, reason) in [
        (
            Report::Convergence(&mut out),
            "unobserved contact solve at 0.25: 1 rows",
        ),
        (
            Report::Audit(&mut audit),
            "missing contact seed at 0.25: 0/0/0",
        ),
    ] {
        let err = contacts
            .collect_observed(
                &w,
                &pipeline,
                0.25,
                H,
                &mut SmallStepStats::default(),
                &mut report,
            )
            .unwrap_err();
        assert_eq!(err, reason);
    }
    assert!(out.is_empty() && audit.substeps[0].rows.is_empty());
    contacts.clear();
    contacts.begin(&w);
    pipeline.set_diagnostics(true, false);
    pipeline.step(&mut w, &());
    contacts
        .collect_observed(
            &w,
            &pipeline,
            H,
            H,
            &mut SmallStepStats::default(),
            &mut Report::Convergence(&mut out),
        )
        .unwrap();
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].stop, SolveStop::FixedBudget);
    assert_eq!(out[0].warm_rows, 1);
    assert_eq!(contacts.impulses().len(), 1);
}

fn cargo(id: u64, dynamic: bool) -> Body {
    let half = DVec3::splat(0.5);
    Body {
        id,
        pose: Pose {
            translation: if dynamic { DVec3::Z } else { DVec3::ZERO },
            ..Pose::IDENTITY
        },
        linear: DVec3::ZERO,
        angular: DVec3::ZERO,
        mass: Mass::cuboid(-half, half, 1.),
        colliders: [Collider::cuboid(-half, half)].into(),
        prescribed: !dynamic,
        sleeping: false,
        gravity: -9.81 * DVec3::Z,
    }
}

#[test]
fn one_instance_can_switch_modes_sleep_wake_and_reuse_slots_without_stale_seeds() {
    let mut world = BroadPhase::default();
    let mut plain = BroadPhase::default();
    let mut bodies = [cargo(20, false), cargo(10, true)];
    let mut reference = bodies.clone();
    for tick in 0..240 {
        plain.step(&mut reference, DT).unwrap();
        match tick % 4 {
            1 => {
                let log = world.step_with_audit(&mut bodies, DT).unwrap();
                if tick == 1 {
                    assert!(log.substeps[0].rows.iter().any(|r| r.seed_normal > 0.));
                    assert!(
                        log.substeps[0]
                            .attempts
                            .iter()
                            .any(|a| a.kind == AttemptKind::Warm && a.accepted)
                    );
                }
            }
            3 => {
                let solves = world.step_with_convergence(&mut bodies, DT).unwrap();
                if tick == 3 {
                    assert_eq!(solves.len(), 4);
                    assert!(
                        solves
                            .iter()
                            .all(|s| s.stop == SolveStop::FixedBudget && s.warm_rows != 0)
                    );
                }
            }
            _ => world.step(&mut bodies, DT).unwrap(),
        }
        for (b, r) in bodies.iter().zip(&reference) {
            assert_eq!(
                (b.pose, b.linear, b.angular, b.sleeping),
                (r.pose, r.linear, r.angular, r.sleeping)
            );
        }
        if bodies[1].sleeping {
            break;
        }
    }
    assert!(bodies[1].sleeping);
    assert!(
        world
            .step_with_convergence(&mut bodies, DT)
            .unwrap()
            .is_empty()
    );
    let sleeping = world.step_with_audit(&mut bodies, DT).unwrap();
    assert!(
        sleeping
            .substeps
            .iter()
            .all(|s| s.rows.is_empty() && !s.free[1].applied)
    );
    let awake = world.step_with_audit(&mut bodies[1..], DT).unwrap();
    assert!(awake.substeps[0].free[0].applied);
    assert!(awake.substeps.iter().all(|s| s.rows.is_empty()));
    assert!(bodies[1].linear.z < 0.);
    let mut replacements = [cargo(90, true), cargo(80, false)];
    let log = world.step_with_audit(&mut replacements, DT).unwrap();
    assert_eq!(log.substeps[0].rows.len(), 4);
    assert!(
        log.substeps[0]
            .rows
            .iter()
            .all(|r| r.seed_normal == 0. && r.seed_friction == DVec3::ZERO)
    );
    assert!(log.substeps[1].rows.iter().any(|r| r.seed_normal > 0.));
    replacements.swap(0, 1);
    let log = world.step_with_audit(&mut replacements, DT).unwrap();
    assert!(
        log.substeps[0]
            .rows
            .iter()
            .all(|r| (r.net.first, r.net.second) == (80, 90))
    );
}

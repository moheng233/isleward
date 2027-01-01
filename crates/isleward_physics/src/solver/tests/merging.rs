use super::*;
use crate::DT;

fn stack(velocity: DVec3) -> Vec<Body> {
    let mut floor = body(1, -DVec3::Z, 0., DVec3::ZERO);
    let half = DVec3::new(10., 5., 0.5);
    floor.colliders = [Collider::cuboid(-half, half)].into();
    let g = -9.81 * DVec3::Z;
    let mut bodies = vec![
        floor,
        body(2, DVec3::ZERO, 20., g),
        body(3, DVec3::Z, 10., g),
    ];
    for b in &mut bodies {
        b.linear = velocity;
    }
    bodies
}

#[test]
fn solver_layout_follows_committed_groups_and_release_without_changing_motion() {
    use crate::solver::layout::SolverBackend;
    let mut live = stack(DVec3::X);
    let mut reference = live.clone();
    let (mut broad, mut other) = (BroadPhase::default(), BroadPhase::default());
    let (mut solver, mut plain) = (SmallSteps::default(), SmallSteps::default());
    for tick in 0..5 {
        solver.set_layout_debug((1..=3).contains(&tick));
        if tick == 3 {
            solver.mark_driven(2);
            plain.mark_driven(2);
        }
        solver.step(&mut broad, &mut live, DT).unwrap();
        plain.step(&mut other, &mut reference, DT).unwrap();
        for (a, b) in live.iter().zip(&reference) {
            assert_eq!(
                (a.pose, a.linear, a.angular, a.sleeping),
                (b.pose, b.linear, b.angular, b.sleeping)
            );
        }
        assert_eq!(solver.impulses(), plain.impulses());
        assert_eq!(
            solver.stats().kicks.merged_bodies,
            plain.stats().kicks.merged_bodies
        );
        assert!(plain.solver_layout().is_none());
        if tick == 0 || tick == 4 {
            assert!(solver.solver_layout().is_none());
            continue;
        }
        let layout = solver.solver_layout().unwrap();
        assert!(!layout.truncated);
        if tick == 3 {
            assert!(layout.merged.is_empty());
            #[cfg(feature = "avbd")]
            assert_eq!(layout.backend, SolverBackend::Avbd);
            #[cfg(not(feature = "avbd"))]
            {
                assert_eq!(layout.backend, SolverBackend::Pgs { workers: 1 });
                assert_eq!(layout.constraints.len(), 2);
                assert_ne!(layout.constraints[0].color, layout.constraints[1].color);
                assert!(
                    layout
                        .constraints
                        .iter()
                        .all(|c| c.color.is_some() && !c.parallel_batch)
                );
            }
            continue;
        }
        assert_eq!(layout.backend, SolverBackend::Idle);
        assert!(layout.constraints.is_empty());
        assert_eq!(layout.merged.len(), 2);
        let member = |id| layout.merged.iter().find(|m| m.body == id).unwrap();
        assert_eq!(member(3).support, Some(2));
        assert_eq!(member(2).support, None);
        assert_eq!(member(2).root, member(3).root);
        assert!(matches!(member(2).root, 2 | 3));
    }
}

#[test]
fn moving_stack_balances_each_body_at_original_application_points() {
    let speed = DVec3::new(2., -0.5, 0.);
    let mut bodies = stack(speed);
    bodies[2].pose.translation.x = 0.15;
    bodies[2].gravity.y = 0.4;
    let mut audited = bodies.clone();
    let mut broad = BroadPhase::default();
    let mut plain = BroadPhase::default();
    let mut solver = SmallSteps::default();
    for _ in 0..8 {
        solver.step(&mut plain, &mut bodies, DT).unwrap();
        assert_eq!(solver.stats().kicks.merged_bodies, 8);
        let report = broad.step_with_audit(&mut audited, DT).unwrap();
        let (end, steps) = report.substeps.split_last().unwrap();
        assert_eq!((end.time, end.external_dt), (DT, 0.));
        assert!(end.rows.is_empty());
        assert_eq!(steps.len(), 4);
        for pass in steps {
            assert_eq!(pass.external_dt, DT / 4.);
            assert_eq!(pass.rows.len(), 8);
            for (i, b) in bodies.iter().enumerate().skip(1) {
                assert_eq!(audited[i].pose, b.pose);
                assert_eq!(b.linear, speed);
                assert_eq!(b.angular, DVec3::ZERO);
                let mut impulse = b.gravity * (b.mass.kg * pass.external_dt);
                let mut torque = DVec3::ZERO;
                for row in &pass.rows {
                    let c = row.net;
                    let Some(side) = [c.first, c.second].iter().position(|&id| id == b.id) else {
                        continue;
                    };
                    assert!(c.normal_impulse > 0.);
                    assert!(c.friction_impulse.length() <= FRICTION * c.normal_impulse);
                    let j = (c.normal * c.normal_impulse + c.friction_impulse) * [-1., 1.][side];
                    impulse += j;
                    torque += (c.point - row.centers[side]).cross(j);
                }
                assert!(impulse.length() < 1e-12, "{impulse:?}");
                assert!(torque.length() < 1e-12, "{torque:?}");
            }
        }
    }
}

#[test]
fn accelerating_platform_supplies_the_tangential_impulse_of_the_whole_stack() {
    let mut bodies = stack(DVec3::X);
    let mut broad = BroadPhase::default();
    let mut solver = SmallSteps::default();
    for step in 0..10 {
        let dv = if step == 0 { 0. } else { 0.0025 };
        bodies[0].linear.x += dv;
        solver.step(&mut broad, &mut bodies, DT).unwrap();
        assert_eq!(solver.stats().kicks.merged_bodies, 8);
        assert_eq!(bodies[2].linear, bodies[0].linear);
        for (parent, mass) in [(1, 30.), (2, 10.)] {
            let j: DVec3 = solver
                .impulses()
                .iter()
                .filter(|c| c.first == parent)
                .map(|c| c.normal * c.normal_impulse + c.friction_impulse)
                .sum();
            let expected = mass * DVec3::new(dv, 0., 9.81 * DT);
            assert!(j.distance(expected) < 1e-12, "{step} {parent} {j:?}");
        }
    }
}

#[test]
fn small_disturbance_is_arrested_by_measured_contact_impulses() {
    let speed = DVec3::X;
    let mut bodies = stack(speed);
    let mut broad = BroadPhase::default();
    let mut solver = SmallSteps::default();
    solver.step(&mut broad, &mut bodies, DT).unwrap();
    let mut audited = stack(speed);
    let mut observer = BroadPhase::default();
    observer.step_with_audit(&mut audited, DT).unwrap();
    let slip = 0.003 * DVec3::Y;
    let spin = 0.004 * DVec3::Z;
    for b in [&mut bodies[2], &mut audited[2]] {
        b.linear += slip;
        b.angular = spin;
    }
    solver.step(&mut broad, &mut bodies, DT).unwrap();
    assert_eq!(solver.stats().kicks.merged_bodies, 8);
    let report = observer.step_with_audit(&mut audited, DT).unwrap();
    let pass = &report.substeps[0];
    assert_eq!(pass.external_dt, DT / 4.);
    for (i, b) in bodies.iter().enumerate().skip(1) {
        assert_eq!(b.linear, speed);
        assert_eq!(b.angular, DVec3::ZERO);
        assert_eq!(audited[i].pose, b.pose);
        assert_eq!(audited[i].linear, speed);
        assert_eq!(audited[i].angular, DVec3::ZERO);
        let mut momentum = b.mass.kg * b.gravity * pass.external_dt;
        let mut angular = DVec3::ZERO;
        if i == 2 {
            momentum += b.mass.kg * slip;
            angular += b.mass.inertia * spin;
        }
        for row in &pass.rows {
            let c = row.net;
            let Some(side) = [c.first, c.second].iter().position(|&id| id == b.id) else {
                continue;
            };
            assert!(c.normal_impulse > 0.);
            assert!(c.friction_impulse.length() <= FRICTION * c.normal_impulse);
            let impulse = (c.normal * c.normal_impulse + c.friction_impulse) * [-1., 1.][side];
            momentum += impulse;
            angular += (c.point - row.centers[side]).cross(impulse);
        }
        assert!(momentum.length() < 1e-12, "{momentum:?}");
        assert!(angular.length() < 1e-12, "{angular:?}");
    }
}

#[test]
fn recapture_requires_previous_load_and_cannot_arrest_departure_or_sliding() {
    for change in ["cold", "lift", "spin", "slide"] {
        let mut bodies = stack(DVec3::X);
        let mut broad = BroadPhase::default();
        let mut solver = SmallSteps::default();
        if change != "cold" {
            solver.step(&mut broad, &mut bodies, DT).unwrap();
        }
        match change {
            "cold" => bodies[2].linear.y = 0.003,
            "lift" => bodies[2].linear.z = 0.005,
            "spin" => bodies[2].angular.z = 0.02,
            _ => bodies[2].linear.y = 0.2,
        }
        solver.step(&mut broad, &mut bodies, DT).unwrap();
        assert!(solver.stats().kicks.merged_bodies < 8, "{change}");
        if change == "slide" {
            assert!(bodies[2].linear.y > 0.);
        }
    }
}

#[test]
fn free_base_and_payload_share_thrust_until_the_base_falls_away() {
    let mut bodies = stack(DVec3::X);
    bodies.remove(0);
    bodies[0].gravity.z = 7.905;
    let mut broad = BroadPhase::default();
    let mut solver = SmallSteps::default();
    for tick in 1..=10 {
        solver.step(&mut broad, &mut bodies, DT).unwrap();
        assert_eq!(solver.stats().kicks.merged_bodies, 8);
        let load: f64 = solver.impulses().iter().map(|c| c.normal_impulse).sum();
        assert!((load - 10. * (9.81 + 2.) * DT).abs() < 1e-12);
        assert_eq!(bodies[0].linear, bodies[1].linear);
        assert!((bodies[0].linear.z - 2. * tick as f64 * DT).abs() < 1e-12);
    }
    let vz = bodies[0].linear.z;
    bodies[0].gravity.z = -15.;
    solver.step(&mut broad, &mut bodies, DT).unwrap();
    assert_eq!(solver.stats().kicks.merged_bodies, 0);
    assert!((bodies[1].linear.z - vz + 9.81 * DT).abs() < 1e-10);
    assert!((bodies[0].linear.z - vz + 15. * DT).abs() < 1e-10);
}

#[test]
fn off_center_thrust_cannot_discard_the_base_torque() {
    let mut bodies = stack(DVec3::ZERO);
    bodies.remove(0);
    bodies[0].gravity.z = 7.905;
    bodies[1].pose.translation.x = 0.125;
    let mut solver = SmallSteps::default();
    solver
        .step(&mut BroadPhase::default(), &mut bodies, DT)
        .unwrap();
    assert_eq!(solver.stats().kicks.merged_bodies, 0);
    assert!(bodies[0].angular.y > 0.);
    let p: DVec3 = bodies.iter().map(|b| b.mass.kg * b.linear).sum();
    assert!(p.distance(30. * 2. * DT * DVec3::Z) < 1e-10);
}

#[test]
fn withdrawal_stop_drive_and_excess_shear_release_before_solving() {
    for action in ["withdraw", "stop", "drive", "slide", "tip"] {
        let mut bodies = stack(2. * DVec3::X);
        let mut broad = BroadPhase::default();
        let mut solver = SmallSteps::default();
        solver.step(&mut broad, &mut bodies, DT).unwrap();
        assert_eq!(solver.stats().kicks.merged_bodies, 8);
        match action {
            "withdraw" => bodies[0].linear.z = -3.,
            "stop" => bodies[0].linear = DVec3::ZERO,
            "drive" => solver.mark_driven(2),
            "slide" => bodies[2].gravity.x = 10.,
            _ => bodies[2].pose.translation.x += 0.6,
        }
        solver.step(&mut broad, &mut bodies, DT).unwrap();
        assert_eq!(solver.stats().kicks.merged_bodies, 0, "{action}");
        match action {
            "withdraw" => assert!((bodies[2].linear.z + 9.81 * DT).abs() < 1e-8),
            "stop" => assert!(bodies[1].linear.x > 1.5),
            "slide" => assert!(bodies[2].linear.x > bodies[1].linear.x),
            "tip" => assert!(bodies[2].angular.y > 0.),
            _ => (),
        }
    }
}

#[test]
fn same_deck_allows_a_remote_column_to_slide_independently() {
    let mut bodies = stack(DVec3::ZERO);
    for i in 1..=2 {
        let mut b = bodies[i].clone();
        b.id += 2;
        b.pose.translation.x += 3.;
        b.linear = DVec3::X;
        bodies.push(b);
    }
    let mut observed = bodies.clone();
    let mut broad = BroadPhase::default();
    let mut solver = SmallSteps::default();
    solver.step(&mut broad, &mut bodies, DT).unwrap();
    assert_eq!(solver.stats().kicks.merged_bodies, 8);
    assert_eq!(bodies[2].linear, DVec3::ZERO);
    assert!(bodies[3].linear.x > 0. && bodies[3].linear.x < 1.);
    let audit = BroadPhase::default()
        .step_with_audit(&mut observed, DT)
        .unwrap();
    for (a, b) in observed.iter().zip(&bodies) {
        assert_eq!((a.pose, a.linear, a.angular), (b.pose, b.linear, b.angular));
    }
    let mut kicks = 0;
    for step in audit.substeps.iter().filter(|s| s.external_dt > 0.) {
        kicks += 1;
        let support = step
            .rows
            .iter()
            .filter(|r| r.net.second == 3)
            .map(|r| r.net.normal_impulse)
            .sum::<f64>();
        assert!((support - 10. * 9.81 * step.external_dt).abs() < 1e-12);
    }
    assert_eq!(kicks, 4);
}

#[test]
fn incoming_projectile_keeps_its_time_of_impact_and_unloads_the_stack() {
    let mut bodies = stack(DVec3::ZERO);
    let mut projectile = body(4, DVec3::new(-1.03, 0., 1.), 5., DVec3::ZERO);
    projectile.linear.x = 10.;
    bodies.push(projectile);
    let mut solver = SmallSteps::default();
    solver
        .step(&mut BroadPhase::default(), &mut bodies, DT)
        .unwrap();
    let first = solver
        .impulses()
        .iter()
        .find(|c| c.second == 4 && c.normal_impulse > 0.)
        .unwrap();
    assert!((first.time - 0.003).abs() < 1e-10, "{first:?}");
    assert_eq!(solver.stats().swept_impacts.merged_bodies, 0);
    assert_eq!(solver.stats().kicks.merged_bodies, 2);
    assert!(bodies[2].linear.x > 0. && bodies[3].linear.x < 10.);
}

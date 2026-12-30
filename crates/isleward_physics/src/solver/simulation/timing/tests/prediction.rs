use super::*;
use crate::solver::{
    SolvePass,
    small_steps::{SmallStepStats, SmallSteps},
};

fn step(bodies: &mut [Body]) -> SmallStepStats {
    let mut steps = SmallSteps::default();
    steps.step(&mut BroadPhase::default(), bodies, DT).unwrap();
    steps.stats()
}

fn wall_scene(axis: DVec3, gap: f64) -> [Body; 2] {
    let mut wall = brick(2, 0., 0., DVec3::splat(2.), 1.);
    wall.prescribed = true;
    wall.pose.translation = axis * (2.5 + gap);
    let mut load = brick(1, 0., 0., DVec3::splat(0.5), 100.);
    load.linear = 4. * axis;
    [load, wall]
}

#[test]
fn fixed_faces_project_at_the_actual_arrival_in_both_orders() {
    for axis in [X, -X, Y, -Z] {
        for reversed in [false, true] {
            let mut scene = wall_scene(axis, 0.002);
            if reversed {
                scene.reverse();
            }
            let mut audit_scene = scene.clone();
            let mut observed = scene.clone();
            let s = step(&mut scene);
            assert_eq!(s.swept_impacts.projected_passes, 1, "{s:?}");
            assert_eq!(
                (s.swept_impacts.passes, s.swept_impacts.contact_rows),
                (1, 4)
            );
            let log = BroadPhase::default()
                .step_with_audit(&mut audit_scene, DT)
                .unwrap();
            let solves = BroadPhase::default()
                .step_with_convergence(&mut observed, DT)
                .unwrap();
            for (i, b) in scene.iter().enumerate() {
                for other in [&audit_scene[i], &observed[i]] {
                    assert_eq!(
                        (other.pose, other.linear, other.angular),
                        (b.pose, b.linear, b.angular)
                    );
                }
            }
            let load = usize::from(reversed);
            assert!(scene[load].center().distance(axis * 0.002) < 1e-12);
            assert!(scene[load].linear.length() < 1e-12);
            assert_eq!(scene[load].angular, ZERO);
            let impact = &log.substeps[1];
            assert!(log.substeps[0].rows.is_empty());
            assert!((impact.time - 0.0005).abs() < 1e-12);
            assert_eq!(impact.external_dt, 0.);
            assert_eq!(impact.before[load].linear, axis * 4.);
            assert!(
                impact
                    .rows
                    .iter()
                    .all(|r| r.seed_normal == 0. && r.seed_friction == ZERO)
            );
            assert_eq!(
                impact
                    .rows
                    .iter()
                    .filter(|r| r.net.normal_impulse > 0.)
                    .count(),
                2
            );
            let impulse: f64 = impact.rows.iter().map(|r| r.net.normal_impulse).sum();
            assert!((impulse - 400.).abs() < 1e-10);
            let hit = solves.iter().find(|s| s.pass == SolvePass::Impact).unwrap();
            assert_eq!(hit.time, impact.time);
            assert_eq!(
                (hit.iterations, hit.stabilization_iterations, hit.warm_rows),
                (0, 2, 0)
            );
            assert!(hit.last_delta_mps < 1e-12 && hit.max_normal_error_mps < 1e-12);
        }
    }
}

#[test]
fn oblique_and_off_center_hits_keep_full_friction_and_torque() {
    let mut sliding = wall_scene(X, 0.002);
    sliding[0].linear += Y;
    let stats = step(&mut sliding);
    assert!(stats.swept_impacts.passes > 0);
    assert_eq!(stats.swept_impacts.projected_passes, 0);
    assert!(sliding[0].linear.y < 1.);

    let mut glancing = wall_scene(X, 0.002);
    glancing[0].pose.translation.y = 2.25;
    let stats = step(&mut glancing);
    assert!(stats.swept_impacts.passes > 0);
    assert_eq!(stats.swept_impacts.projected_passes, 0);
    assert!(glancing[0].angular.length() > 0.1);
}

#[test]
fn a_simultaneous_contact_on_the_opposite_face_keeps_the_full_closure() {
    let half = DVec3::splat(0.5);
    let mut scene = [
        brick(1, -1.002, 4., half, 1.),
        brick(2, 0., 0., half, 1.),
        brick(3, 1.002, -4., half, 1.),
    ];
    let stats = step(&mut scene);
    assert_eq!(stats.swept_impacts.projected_passes, 0);
    assert!(stats.swept_impacts.contact_rows >= 8);
    for b in scene {
        assert!(b.linear.length() < 1e-10 && b.angular.length() < 1e-10);
    }
}

#[test]
fn unequal_masses_keep_common_tangential_motion_and_momentum() {
    for reversed in [false, true] {
        let half = DVec3::splat(0.5);
        let mut scene = [
            brick(1, -0.502, 6., half, 3.),
            brick(2, 0.502, -2., half, 5.),
        ];
        for b in &mut scene {
            b.linear += Y * 3.;
        }
        if reversed {
            scene.reverse();
        }
        let mut audit_scene = scene.clone();
        let s = step(&mut scene);
        assert_eq!(s.swept_impacts.projected_passes, 1, "{s:?}");
        let log = BroadPhase::default()
            .step_with_audit(&mut audit_scene, DT)
            .unwrap();
        let impact = &log.substeps[1];
        assert!((impact.time - 0.0005).abs() < 1e-12);
        let normal: f64 = impact.rows.iter().map(|r| r.net.normal_impulse).sum();
        assert!((normal - 15.).abs() < 1e-11);
        for (b, observed) in scene.iter().zip(audit_scene) {
            let x = if b.id == 1 { -0.499 } else { 0.501 };
            let end = (x + DT - 0.0005) * X + DT * 3. * Y;
            assert!(b.center().distance(end) < 1e-12);
            assert!(b.linear.distance(X + 3. * Y) < 1e-12);
            assert!(b.angular.length() < 1e-12);
            assert_eq!(
                (b.pose, b.linear, b.angular),
                (observed.pose, observed.linear, observed.angular)
            );
        }
    }
}

#[test]
fn a_nearby_dynamic_load_keeps_the_chain_solver_before_the_second_gap_closes() {
    let half = DVec3::splat(0.5);
    for reversed in [false, true] {
        for (gap, projected) in [(0.004, 0), (3., 1)] {
            let mut scene = [
                brick(1, -1.002, 4., half, 1.),
                brick(2, 0., 0., half, 1.),
                brick(3, 1. + gap, 0., half, 1.),
            ];
            if reversed {
                scene.reverse();
            }
            let stats = step(&mut scene);
            assert_eq!(stats.swept_impacts.projected_passes, projected);
            let front = usize::from(!reversed) * 2;
            if projected == 0 {
                assert_eq!(stats.swept_impacts.passes, 2);
                assert!(scene[front].linear.distance(X * (4. / 3.)) < 1e-10);
            } else {
                assert_eq!(stats.swept_impacts.passes, 1);
                assert_eq!(scene[front].linear, ZERO);
            }
        }
    }
}

#[test]
fn projected_hit_rechecks_the_remainder_and_reactivates_the_first_pair() {
    let half = DVec3::splat(0.5);
    let mut wall = brick(3, 0.6025, 0., DVec3::new(0.0625, 1., 1.), 1.);
    wall.prescribed = true;
    let mut scene = [
        brick(1, -1.04, 80., half, 1.),
        brick(2, 0., 0., half, 1.),
        wall,
    ];
    let mut observed = scene.clone();
    let s = step(&mut scene);
    assert_eq!(
        (s.swept_impacts.passes, s.swept_impacts.projected_passes),
        (2, 1)
    );
    let log = BroadPhase::default()
        .step_with_convergence(&mut observed, DT)
        .unwrap();
    let impacts: Vec<_> = log.iter().filter(|p| p.pass == SolvePass::Impact).collect();
    assert_eq!(impacts.len(), 2);
    assert!((impacts[0].time - 0.0005).abs() < 1e-12);
    assert!((impacts[1].time - 0.0015).abs() < 1e-12);
    assert_eq!(impacts[0].stabilization_iterations, 2);
    assert_eq!((impacts[0].constraints, impacts[1].constraints), (4, 8));
    for b in scene {
        assert!(b.linear.length() < 1e-10);
    }
}

fn shared_floor(x: f64) -> [Body; 3] {
    let [mut a, floor] = wall_scene(-Z, 0.002);
    a.pose.translation.x = -1.;
    let mut b = brick(3, x, 0., DVec3::splat(0.5), 50.);
    b.linear = a.linear;
    [a, floor, b]
}

#[test]
fn independent_boxes_share_the_floor_and_keep_their_own_impulses() {
    for order in 0..3 {
        let mut scene = shared_floor(1.);
        scene.rotate_left(order);
        let mut audit = scene.clone();
        let mut observed = scene.clone();
        let stats = step(&mut scene);
        assert_eq!(stats.swept_impacts.projected_passes, 1, "{stats:?}");
        assert_eq!(stats.swept_impacts.contact_rows, 8);
        let log = BroadPhase::default()
            .step_with_audit(&mut audit, DT)
            .unwrap();
        let solves = BroadPhase::default()
            .step_with_convergence(&mut observed, DT)
            .unwrap();
        let hit = solves.iter().find(|p| p.pass == SolvePass::Impact).unwrap();
        assert_eq!((hit.constraints, hit.stabilization_iterations), (8, 2));
        assert!(hit.max_normal_error_mps < 1e-12 && hit.last_delta_mps < 1e-12);
        let mut impulses: Vec<_> = log.substeps[1]
            .rows
            .iter()
            .map(|r| r.net.normal_impulse)
            .collect();
        impulses.sort_by(f64::total_cmp);
        assert_eq!(impulses, [0., 0., 0., 0., 100., 100., 200., 200.]);
        for (i, body) in scene.iter().enumerate() {
            assert_eq!(body.linear, ZERO);
            assert_eq!(body.angular, ZERO);
            assert_eq!(body.pose, audit[i].pose);
            assert_eq!(body.pose, observed[i].pose);
        }
    }
}

#[test]
fn off_center_arrival_rejects_the_whole_batch_before_writeback() {
    for reversed in [false, true] {
        let mut scene = shared_floor(2.25);
        if reversed {
            scene.reverse();
        }
        let mut audit = scene.clone();
        let stats = step(&mut scene);
        assert_eq!(stats.swept_impacts.projected_passes, 0);
        let log = BroadPhase::default()
            .step_with_audit(&mut audit, DT)
            .unwrap();
        let hit = &log.substeps[1];
        assert_eq!(hit.rows.len(), 8);
        let total: f64 = hit.rows.iter().map(|r| r.net.normal_impulse).sum();
        assert!(total > 400. && total < 600., "{total}");
        let centered = usize::from(reversed) * 2;
        assert!(scene[centered].linear.length() < 1e-10);
        assert!(scene[2 - centered].angular.length() > 0.1);
    }
}

#[test]
fn a_rising_deck_keeps_its_path_and_catches_both_free_boxes() {
    let drift = 3. * Y + 4. * Z;
    for order in 0..3 {
        let mut scene = shared_floor(1.);
        for b in &mut scene {
            b.linear += drift;
        }
        scene.rotate_left(order);
        let start = scene.clone();
        let mut audit = scene.clone();
        let mut observed = scene.clone();
        let stats = step(&mut scene);
        assert_eq!(stats.swept_impacts.projected_passes, 1, "{stats:?}");
        let log = BroadPhase::default()
            .step_with_audit(&mut audit, DT)
            .unwrap();
        let solves = BroadPhase::default()
            .step_with_convergence(&mut observed, DT)
            .unwrap();
        let impact = &log.substeps[1];
        assert!((impact.time - 0.0005).abs() < 1e-12);
        for (i, b) in start.iter().enumerate().filter(|(_, b)| !b.prescribed) {
            let mut impulse = ZERO;
            let mut moment = ZERO;
            for row in &impact.rows {
                let ([a, c], _, j) = hit(&row.net);
                if b.id == a || b.id == c {
                    let j = if b.id == a { -j } else { j };
                    impulse += j;
                    moment += (row.net.point - impact.before[i].center).cross(j);
                }
            }
            assert!(impulse.distance(4. * b.mass.kg * Z) < 1e-10);
            assert!(moment.length() < 1e-10);
        }
        for motion in &impact.after {
            assert_eq!((motion.linear, motion.angular), (drift, ZERO));
        }
        let hit = solves.iter().find(|s| s.pass == SolvePass::Impact).unwrap();
        assert_eq!((hit.constraints, hit.stabilization_iterations), (8, 2));
        assert!(hit.last_delta_mps < 1e-12 && hit.max_normal_error_mps < 1e-12);
        for (i, b) in scene.iter().enumerate() {
            let gap = if b.prescribed { 0. } else { 0.002 };
            let end = start[i].center() + DT * drift - gap * Z;
            assert!(b.center().distance(end) < 1e-12);
            if b.prescribed {
                assert_eq!((b.linear, b.angular), (drift, ZERO));
            } else {
                assert!(b.linear.distance(drift) <= 8. * f64::EPSILON * drift.length());
                assert!(b.angular.length() < 1e-12);
            }
            for other in [&audit[i], &observed[i]] {
                assert_eq!(
                    (b.pose, b.linear, b.angular),
                    (other.pose, other.linear, other.angular)
                );
            }
        }
    }
}

#[test]
fn spinning_load_on_a_moving_deck_keeps_torsional_friction() {
    let mut scene = wall_scene(-Z, 0.002);
    scene[0].linear = ZERO;
    scene[0].angular = Z;
    scene[1].linear = 4. * Z;
    let stats = step(&mut scene);
    assert!(stats.swept_impacts.passes > 0);
    assert_eq!(stats.swept_impacts.projected_passes, 0);
    assert!(scene[0].angular.z.abs() < 1.);
    assert_eq!(scene[1].linear, 4. * Z);
}

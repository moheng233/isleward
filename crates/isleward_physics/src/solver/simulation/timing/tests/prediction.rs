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

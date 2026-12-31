use glam::DVec3;
use isleward_physics::{
    Body, Collider, DT, HZ, Mass, Pose, broad_phase::BroadPhase, solver::SolveStop,
};
use std::sync::Arc;

fn slab(id: u64, half: DVec3, z: f64, kg: f64) -> Body {
    let floor = id == 1;
    Body {
        id,
        pose: Pose {
            translation: DVec3::Z * z,
            ..Pose::IDENTITY
        },
        mass: Mass::cuboid(-half, half, kg),
        colliders: Arc::from([Collider::cuboid(-half, half)]),
        prescribed: floor,
        gravity: if floor { DVec3::ZERO } else { -9.81 * DVec3::Z },
        linear: DVec3::ZERO,
        angular: DVec3::ZERO,
        sleeping: false,
    }
}

#[derive(Default)]
struct Exits {
    count: usize,
    peak_normal_error_mps: f64,
}

impl Exits {
    fn peak_json(&self) -> String {
        if self.count == 0 {
            return "null".into();
        }
        format!("{:e}", self.peak_normal_error_mps)
    }
}

fn stack(layers: u64, top_ratio: f64) -> Result<(), String> {
    let mut bodies = vec![slab(1, DVec3::new(5., 5., 0.5), -0.5, 1.)];
    for i in 1..=layers {
        let kg = if i == layers { 100. * top_ratio } else { 100. };
        bodies.push(slab(i + 1, DVec3::splat(0.5), i as f64 - 0.5, kg));
    }
    let mut broad = BroadPhase::default();
    let mut solves = 0;
    let mut fixed = Exits::default();
    let mut repeated = Exits::default();
    let mut skipped_rounds = 0;
    let mut delta = Exits::default();
    let mut limit = Exits::default();
    let mut unobserved = 0;
    let mut biased_row_visits = 0;
    let mut stabilization_row_visits = 0;
    let mut warm_rows = 0;
    for _ in 0..HZ {
        for s in broad.step_with_convergence(&mut bodies, DT)? {
            solves += 1;
            let exits = match s.stop {
                SolveStop::FixedBudget => &mut fixed,
                SolveStop::RepeatedState { skipped } => {
                    skipped_rounds += skipped;
                    &mut repeated
                }
                SolveStop::Delta => &mut delta,
                SolveStop::IterationLimit => &mut limit,
                SolveStop::Unobserved => {
                    unobserved += 1;
                    continue;
                }
            };
            assert!(s.max_normal_error_mps.is_finite());
            exits.count += 1;
            exits.peak_normal_error_mps = exits.peak_normal_error_mps.max(s.max_normal_error_mps);
            // 此示例的有效接触行同轮求解，按实测轮数换算逻辑行次，不计 SIMD 补位。
            biased_row_visits += s.constraints * s.iterations;
            stabilization_row_visits += s.constraints * s.stabilization_iterations;
            warm_rows += s.warm_rows;
        }
    }
    assert_eq!(
        solves,
        fixed.count + repeated.count + delta.count + limit.count + unobserved
    );
    let top_z = bodies[layers as usize].center().z;
    println!(
        concat!(
            r#"{{"layers":{},"top_ratio":{},"ticks":{},"solves":{},"at_limit":{},"#,
            r#""row_visits":{},"warm_rows":{},"delta_exit_peak_normal_error_mps":{},"#,
            r#""limit_exit_peak_normal_error_mps":{},"top_z_m":{},"fixed_budget":{},"#,
            r#""stopped_by_delta":{},"unobserved":{},"fixed_budget_peak_normal_error_mps":{},"#,
            r#""stabilization_row_visits":{},"total_row_visits":{},"repeated_state":{},"#,
            r#""skipped_iterations":{},"repeated_state_peak_normal_error_mps":{}}}"#,
        ),
        layers,
        top_ratio,
        HZ,
        solves,
        limit.count,
        biased_row_visits,
        warm_rows,
        delta.peak_json(),
        limit.peak_json(),
        top_z,
        fixed.count,
        delta.count,
        unobserved,
        fixed.peak_json(),
        stabilization_row_visits,
        biased_row_visits + stabilization_row_visits,
        repeated.count,
        skipped_rounds,
        repeated.peak_json(),
    );
    Ok(())
}

fn main() -> Result<(), String> {
    for (layers, ratio) in [(1, 1.), (2, 1.), (4, 1.), (8, 1.), (4, 100.), (4, 0.01)] {
        stack(layers, ratio)?;
    }
    Ok(())
}

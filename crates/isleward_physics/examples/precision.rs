use glam::DVec3;
use isleward_physics::{Body, Collider, DT, HZ, Mass, Pose, broad_phase::BroadPhase};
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

fn stack(layers: u64, top_ratio: f64) -> Result<(), String> {
    let mut bodies = vec![slab(1, DVec3::new(5., 5., 0.5), -0.5, 1.)];
    for i in 1..=layers {
        let kg = if i == layers { 100. * top_ratio } else { 100. };
        bodies.push(slab(i + 1, DVec3::splat(0.5), i as f64 - 0.5, kg));
    }
    let mut broad = BroadPhase::default();
    let mut solves = 0;
    let mut capped = 0;
    let mut rows = 0;
    let mut warm_rows = 0;
    let mut peak_delta = 0_f64;
    let mut peak_limit = 0_f64;
    for _ in 0..HZ {
        for s in broad.step_with_convergence(&mut bodies, DT)? {
            solves += 1;
            rows += s.constraints * s.iterations;
            warm_rows += s.warm_rows;
            if s.stopped_by_delta {
                peak_delta = peak_delta.max(s.max_normal_error_mps);
            } else {
                capped += 1;
                peak_limit = peak_limit.max(s.max_normal_error_mps);
            }
        }
    }
    let top_z = bodies[layers as usize].center().z;
    println!(
        r#"{{"layers":{layers},"top_ratio":{top_ratio},"ticks":{HZ},"solves":{solves},"at_limit":{capped},"row_visits":{rows},"warm_rows":{warm_rows},"delta_exit_peak_normal_error_mps":{peak_delta:e},"limit_exit_peak_normal_error_mps":{peak_limit:e},"top_z_m":{top_z}}}"#
    );
    Ok(())
}

fn main() -> Result<(), String> {
    for (layers, ratio) in [(1, 1.), (2, 1.), (4, 1.), (8, 1.), (4, 100.), (4, 0.01)] {
        stack(layers, ratio)?;
    }
    Ok(())
}

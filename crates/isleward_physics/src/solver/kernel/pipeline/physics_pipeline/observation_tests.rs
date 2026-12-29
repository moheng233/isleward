use super::PhysicsPipeline;
use crate::solver::kernel::{
    ColliderBuilder, Pose, RigidBodyBuilder, Rotation, SharedShape, State, Vector,
};

#[test]
fn free_motion_applies_external_loads_before_optional_gyroscopic_correction() {
    let dt = 1. / 240.;
    let gravity = -Vector::Z * 9.81;
    let force = Vector::new(12., -18., 6.);
    let torque = Vector::new(-3., 4., 2.);
    let v = Vector::new(0.5, -1., 2.);
    let spin = Vector::new(1., 2., -0.75);
    // 单位密度 1 × 2 × 3 长方体的解析值，不从内核回读主轴。
    let mass = 6.;
    let inertia = Vector::new(6.5, 5., 2.5);
    let dv = (gravity + force / mass) * dt;
    let kicked = spin + torque * dt / inertia;
    let momentum = inertia * kicked;
    let corrected = (momentum - kicked.cross(momentum) * dt).normalize() * momentum.length();
    for gyro in [false, true] {
        let mut world = State {
            gravity,
            ..State::default()
        };
        world.integration_parameters.dt = dt;
        world.integration_parameters.num_solver_iterations = 1;
        let mut builder = RigidBodyBuilder::dynamic().linvel(v);
        builder.gyroscopic_forces_enabled = !gyro;
        let (id, _) = world.insert(builder, ColliderBuilder::cuboid(0.5, 1., 1.5).density(1.));
        let body = &mut world.bodies[id];
        body.set_angvel(spin, false);
        body.add_force(force, false);
        body.forces.user_torque = torque;
        body.enable_gyroscopic_forces(gyro);

        let mut pipeline = PhysicsPipeline::new();
        pipeline.set_diagnostics(false, true);
        pipeline.step(&mut world, &());
        let mut samples = pipeline.free_motion();
        let (sample_id, increment, linear, angular) = samples.next().unwrap().unwrap();
        assert!(samples.next().is_none());
        assert_eq!(sample_id, id);
        let expected = if gyro { corrected / inertia } else { kicked };
        assert!(increment.abs_diff_eq(dv, 1e-14));
        assert!(linear.abs_diff_eq(v + dv, 1e-14));
        assert!(angular.abs_diff_eq(expected, 1e-13));

        let body = &world.bodies[id];
        assert_eq!(body.user_force(), force);
        assert_eq!(body.user_torque(), torque);
        assert_eq!(body.gyroscopic_forces_enabled(), gyro);
        assert_eq!(body.linvel(), linear);
        assert_eq!(body.angvel(), angular);
        let angle = 2. * (expected.length() * dt * 0.5).atan();
        let rotation = Rotation::from_scaled_axis(expected.normalize() * angle);
        let pose = body.position();
        assert!(pose.translation.abs_diff_eq((v + dv) * dt, 1e-14));
        assert!(pose.rotation.abs_diff_eq(rotation, 1e-13));
    }
}

#[test]
fn mixed_lanes_padding_and_second_manifold_match_with_one_and_three_workers() {
    const COUNT: usize = 257;
    let run = |workers| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        let mut w = State {
            gravity: -Vector::Z * 9.81,
            ..State::default()
        };
        let p = &mut w.integration_parameters;
        p.dt = 1. / 240.;
        p.num_solver_iterations = 1;
        p.contact_recycling = false;
        p.contact_clustering = false;
        w.insert(
            RigidBodyBuilder::fixed(),
            ColliderBuilder::cuboid(COUNT as f64 + 2., 1., 0.5),
        );
        let mut handles = vec![];
        for i in 0..COUNT {
            let shape = if i == 0 {
                let feet = [-0.4, 0.4].map(|x| {
                    let mut pose = Pose::identity();
                    pose.translation.x = x;
                    (pose, SharedShape::cuboid(0.24, 0.5, 0.5))
                });
                ColliderBuilder::new(SharedShape::compound(feet.into()))
            } else if i % 2 == 0 {
                ColliderBuilder::cuboid(0.5, 0.5, 0.5)
            } else {
                ColliderBuilder::ball(0.5)
            };
            let x = (2 * i + 1) as f64 - COUNT as f64;
            let body = RigidBodyBuilder::dynamic()
                .translation(Vector::new(x, 0., 1.))
                .linvel(Vector::X * 0.07);
            handles.push(w.insert(body, shape).0);
        }
        let mut pipeline = PhysicsPipeline::new();
        for (convergence, audit) in [(false, false), (false, true), (true, false)] {
            pipeline.set_diagnostics(convergence, audit);
            pool.install(|| pipeline.step(&mut w, &()));
            assert_eq!(pipeline.staged_solver.diagnostics.workers(), workers);
            assert_eq!(pipeline.iterations().unwrap().is_some(), convergence);
            if audit {
                let rows = &pipeline
                    .staged_solver
                    .contact_constraints
                    .simd_velocity_coulomb_constraints;
                let mut padding = 0;
                let mut inactive = 0;
                let mut secondary = 0;
                for batch in rows {
                    for (lane, id) in batch.manifold_id.iter().enumerate() {
                        if id.is_padding() {
                            padding += 1;
                            continue;
                        }
                        secondary += usize::from(id.manifold > 0);
                        inactive += batch.manifold_contact_id[..batch.num_contacts as usize]
                            .iter()
                            .filter(|r| r[lane] == u8::MAX)
                            .count();
                    }
                }
                let expected = 128 * 4 + 128 + 2 * 4;
                let active = pipeline
                    .seeds()
                    .filter(|&(_, _, _, n, f)| n != 0. || f != Vector::ZERO)
                    .count();
                eprintln!(
                    "workers={workers} rows={} warm={active} padding={padding} inactive={inactive} secondary={secondary}",
                    pipeline.seeds().count()
                );
                assert_eq!(pipeline.seeds().count(), expected);
                assert!(padding > 0 && inactive > 0 && secondary == 1 && active > 0);
                assert_eq!(pipeline.warm_rows(), active);
                assert_eq!(
                    pipeline
                        .free_motion()
                        .try_fold(0, |n, item| item.map(|_| n + 1)),
                    Ok(COUNT)
                );
            } else {
                assert_eq!(pipeline.seeds().count(), 0);
                assert_eq!(pipeline.free_motion().count(), 0);
            }
        }
        let state: Vec<_> = handles
            .into_iter()
            .map(|h| {
                let body = &w.bodies[h];
                (*body.position(), body.linvel(), body.angvel())
            })
            .collect();
        (state, pipeline.warm_rows())
    };
    assert_eq!(run(1), run(3));
}

mod swept_simd_tests;

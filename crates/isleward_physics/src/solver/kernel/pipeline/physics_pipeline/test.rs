// Adapted by Isleward from Rapier b0f27467, src/pipeline/physics_pipeline/test.rs (Apache-2.0, see LICENSE-RAPIER).
#[test]
fn deferred_bvh_join_runs_pending_work_when_other_worker_is_blocked() {
    use std::sync::mpsc;
    use std::time::Duration;

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    let (blocked_tx, blocked_rx) = mpsc::channel();
    let (resume_tx, resume_rx) = mpsc::channel();
    let (done_tx, done_rx) = mpsc::channel();
    let worker_resume_tx = resume_tx.clone();

    let worker = std::thread::spawn(move || {
        let result = pool.install(move || {
            // Occupy the second worker so the deferred optimization job stays
            // queued. The joining worker must take and run that pending work.
            rayon::spawn(move || {
                blocked_tx.send(()).unwrap();
                let _ = resume_rx.recv();
            });
            blocked_rx
                .recv_timeout(Duration::from_secs(2))
                .expect("the second Rayon worker did not start");

            let job = super::DeferredBvhOptimizeJob::spawn(41usize, |value| *value += 1);
            let result = job.join();
            let _ = worker_resume_tx.send(());
            result
        });
        let _ = done_tx.send(result);
    });

    match done_rx.recv_timeout(Duration::from_secs(2)) {
        Ok(result) => {
            assert_eq!(result, 42);
            worker.join().expect("deferred-work test worker panicked");
        }
        Err(mpsc::RecvTimeoutError::Timeout) => {
            // Release the parked worker so an incorrect blocking join can exit
            // and the test reports a failure instead of wedging the harness.
            let _ = resume_tx.send(());
            let _ = done_rx.recv_timeout(Duration::from_secs(2));
            panic!("joining deferred work blocked while the other worker was busy");
        }
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            panic!("deferred-work test worker died before reporting a result");
        }
    }
}

#[test]
fn shared_deck_has_no_writable_contact_slot_while_fixed() {
    use crate::solver::kernel::{ColliderBuilder, RigidBodyBuilder, RigidBodyType, State, Vector};

    const BOXES: usize = 257;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    let add_deck = |world: &mut State| {
        world
            .insert(
                RigidBodyBuilder::fixed().translation(-Vector::Z * 0.5),
                ColliderBuilder::cuboid(BOXES as f64 + 1., 1., 0.5),
            )
            .0
    };
    for deck_first in [true, false] {
        let mut world = State {
            gravity: -Vector::Z * 9.81,
            ..State::default()
        };
        let params = &mut world.integration_parameters;
        params.dt = 1. / 240.;
        params.num_solver_iterations = 1;
        params.contact_recycling = false;
        params.contact_clustering = false;
        let deck = deck_first.then(|| add_deck(&mut world));
        let cargo: Vec<_> = (0..BOXES)
            .map(|i| {
                let x = (2 * i + 1) as f64 - BOXES as f64;
                world
                    .insert(
                        RigidBodyBuilder::dynamic().translation(Vector::new(x, 0., 0.5)),
                        ColliderBuilder::cuboid(0.5, 0.5, 0.5),
                    )
                    .0
            })
            .collect();
        let deck = deck.unwrap_or_else(|| add_deck(&mut world));
        let mut pipeline = super::PhysicsPipeline::new();
        for speed in [0., 0.5, 0., -0.5, 0.] {
            let kind = if speed == 0. {
                RigidBodyType::Fixed
            } else {
                RigidBodyType::KinematicVelocityBased
            };
            world.bodies[deck].set_body_type(kind, true);
            world.bodies[deck].set_linvel(Vector::X * speed, true);
            pool.install(|| pipeline.step(&mut world, &()));
            let deck_slot = if speed == 0. {
                u32::MAX
            } else {
                let slot = world.bodies[deck].ids.active_set_id;
                assert_ne!(slot, u32::MAX);
                slot
            };
            let mut expected: std::collections::BTreeSet<_> = cargo
                .iter()
                .map(|&handle| world.bodies[handle].ids.active_set_id)
                .collect();
            assert_eq!(expected.len(), BOXES);
            assert!(!expected.contains(&u32::MAX));
            for row in &pipeline
                .staged_solver
                .contact_constraints
                .simd_velocity_coulomb_constraints
            {
                for (i, contact) in row.manifold_id.iter().enumerate() {
                    let (a, b) = (row.solver_vel1[i], row.solver_vel2[i]);
                    if contact.is_padding() {
                        assert_eq!((a, b), (u32::MAX, u32::MAX));
                    } else if a == deck_slot {
                        assert!(expected.remove(&b));
                    } else {
                        assert_eq!(b, deck_slot);
                        assert!(expected.remove(&a));
                    }
                }
            }
            assert!(expected.is_empty());
        }
    }
}

use super::*;
use crate::{DT, Mass};
use bootstarp_tasks::{TaskClass, TaskLimits, TaskScheduler};

#[test]
fn moving_bodies_make_progress_when_the_other_worker_is_busy() {
    use std::{collections::BTreeSet, sync::mpsc, time::Duration};

    let scheduler = TaskScheduler::new(TaskLimits {
        workers: 2,
        background_workers: 1,
        ..TaskLimits::default()
    })
    .unwrap();
    let executor = scheduler.executor();
    let (ready, started) = mpsc::channel();
    let (release, wait) = mpsc::channel();
    let busy = executor
        .submit(TaskClass::Background, move |_| {
            ready.send(()).unwrap();
            wait.recv_timeout(Duration::from_secs(3))
        })
        .unwrap();
    started.recv_timeout(Duration::from_secs(3)).unwrap();
    let mut broad = BroadPhase::default();
    broad.set_executor(Some(executor));
    let mut bodies = [
        body(1, DVec3::ZERO, 1., DVec3::ZERO),
        body(2, 5. * DVec3::X, 0., DVec3::ZERO),
    ];
    bodies[0].linear = 48. * DVec3::X;
    let mut furthest = 0_f64;
    let mut impulse = 0.;
    for _ in 0..12 {
        let contacts = broad.step_with_diagnostics(&mut bodies, DT).unwrap();
        impulse += contacts.iter().map(|c| c.normal_impulse).sum::<f64>();
        furthest = furthest.max(bodies[0].center().x);
        assert_eq!(broad.island_stats().tasks, 1);
    }
    assert!((furthest - 4.).abs() < 1e-9, "{furthest}");
    assert!(impulse > 0. && bodies[0].linear.x <= 0.);

    let mut stack = Vec::new();
    for i in 0..128 {
        let offset = 3. * i as f64 * DVec3::X;
        stack.push(body(2 * i, offset, 0., DVec3::ZERO));
        stack.push(body(2 * i + 1, offset + DVec3::Z, 1., -DVec3::Z));
    }
    let expected: BTreeSet<_> = stack
        .as_chunks::<2>()
        .0
        .iter()
        .map(|[a, b]| (a.id, b.id))
        .collect();
    let supported = |solver: &SmallSteps| {
        solver
            .impulses()
            .iter()
            .filter(|c| c.normal_impulse > 0.)
            .map(|c| (c.first.min(c.second), c.first.max(c.second)))
            .collect::<BTreeSet<_>>()
    };
    let mut solver = SmallSteps::default();
    solver.step(&mut broad, &mut stack, DT).unwrap();
    let _ = release.send(());
    assert_eq!(busy.wait().unwrap(), Ok(()));
    assert_eq!(solver.stats().pool_threads, 1);
    assert_eq!(broad.island_stats().retries, 1);
    assert_eq!(supported(&solver), expected);

    let (send, idle) = mpsc::channel();
    let executor = scheduler.executor();
    let wake = scheduler
        .executor()
        .on_capacity_available(move || {
            if executor.stats().running == 0 {
                let _ = send.send(());
            }
        })
        .unwrap();
    idle.recv_timeout(Duration::from_secs(3)).unwrap();
    drop(wake);
    solver.step(&mut broad, &mut stack, DT).unwrap();
    assert_eq!(solver.stats().pool_threads, 2);
    assert_eq!(broad.island_stats().tasks, 1);
    assert_eq!(supported(&solver), expected);
}

#[test]
fn parallel_compound_contacts_follow_each_leaf_across_removal_and_reuse() {
    const PAIRS: usize = 1031;
    let scheduler = TaskScheduler::new(TaskLimits {
        workers: 3,
        background_workers: 0,
        ..TaskLimits::default()
    })
    .unwrap();
    let mut broad = BroadPhase::default();
    broad.set_executor(Some(scheduler.executor()));
    let pads: Arc<[_]> = [
        Collider::cuboid(-0.5 * DVec3::ONE, DVec3::new(-0.125, 0.5, 0.5)),
        Collider::cuboid(DVec3::new(0.125, -0.5, -0.5), 0.5 * DVec3::ONE),
    ]
    .into();
    let mut scene = Vec::new();
    for i in 0..PAIRS as u64 {
        let offset = 3. * i as f64 * DVec3::X;
        let mut floor = body(2 * i, offset, 0., DVec3::ZERO);
        floor.colliders = pads.clone();
        scene.push(floor);
        scene.push(body(2 * i + 1, offset + DVec3::Z, 1., -9.81 * DVec3::Z));
    }
    for tick in 0..5 {
        if tick == 1 {
            scene.retain(|b| b.id % 6 != 0);
        }
        if matches!(tick, 2 | 3) {
            for floor in scene.iter_mut().filter(|b| b.id % 6 == 2) {
                floor.colliders = if tick == 2 {
                    [Collider::cuboid(-0.5 * DVec3::ONE, 0.5 * DVec3::ONE)].into()
                } else {
                    pads.clone()
                };
            }
        }
        scene.reverse();
        let mut before = vec![0.; PAIRS];
        for b in scene.iter().filter(|b| !b.prescribed) {
            before[b.id as usize / 2] = b.linear.z;
        }
        let audit = broad.step_with_audit(&mut scene, DT).unwrap();
        assert_eq!(broad.island_stats().retries, 0);
        let mut loads = vec![[0.; 2]; PAIRS];
        for row in audit.substeps.iter().flat_map(|s| &s.rows) {
            let c = row.net;
            assert_eq!(c.first ^ 1, c.second);
            let floor = c.first as usize % 2;
            assert_eq!(row.leaves[1 - floor], 0);
            loads[c.first as usize / 2][row.leaves[floor]] += c.normal_impulse;
        }
        for b in scene.iter().filter(|b| !b.prescribed) {
            let i = b.id as usize / 2;
            let [left, right] = loads[i];
            let supported = tick == 0 || i % 3 != 0;
            assert_eq!(left > 0., supported, "tick={tick} pair={i}");
            assert_eq!(right > 0., supported && !(tick == 2 && i % 3 == 1));
            let external = b.gravity.z * DT;
            assert!((b.linear.z - before[i] - external - left - right).abs() < 1e-10);
        }
    }
}

#[test]
fn rapier_follows_the_host_pool_across_resets_and_scheduler_changes() {
    let mut bodies = [body(1, DVec3::ZERO, 1., -DVec3::Z)];
    let mut broad = BroadPhase::default();
    let mut solver = SmallSteps::default();
    let standalone = TaskLimits::default()
        .workers
        .min(std::thread::available_parallelism().map_or(1, usize::from));
    solver.step(&mut broad, &mut bodies, DT).unwrap();
    assert_eq!(solver.stats().pool_threads, standalone);
    for workers in [1, 3] {
        let scheduler = TaskScheduler::new(TaskLimits {
            workers,
            background_workers: 0,
            outstanding: 1,
            background_outstanding: 0,
        })
        .unwrap();
        let executor = scheduler.executor();
        broad.set_executor(Some(executor.clone()));
        for _ in 0..2 {
            solver.step(&mut broad, &mut bodies, DT).unwrap();
            assert_eq!(solver.stats().pool_threads, workers);
            assert_eq!(broad.island_stats().tasks, 1);
            assert_eq!(broad.island_stats().retries, 0);
            assert_eq!(executor.stats().outstanding, 0);
            solver.reset();
        }
        let handle = executor.submit(TaskClass::Render, |_| ()).unwrap();
        solver.step(&mut broad, &mut bodies, DT).unwrap();
        assert_eq!(solver.stats().pool_threads, 1);
        assert_eq!(broad.island_stats().retries, 1);
        handle.wait().unwrap();
        drop(scheduler);
        solver.step(&mut broad, &mut bodies, DT).unwrap();
        assert_eq!(solver.stats().pool_threads, 1);
        assert_eq!(broad.island_stats().retries, 1);
    }
    assert!(bodies[0].linear.abs_diff_eq(-DVec3::Z * (9. * DT), 1e-12));
}

#[test]
fn local_gravity_survives_reordering_mass_changes_and_explicit_reset() {
    let mut bodies = [
        body(15, 4. * DVec3::X, 2., DVec3::NEG_Z * 9.),
        body(3, -4. * DVec3::X, 7., DVec3::Y * 3.),
    ];
    let mut solver = SmallSteps::default();
    let mut broad = BroadPhase::default();
    for tick in 0..10 {
        bodies.reverse();
        if tick == 3 {
            bodies[1].mass.kg *= 2.;
        }
        if tick == 5 {
            solver.reset();
        }
        solver.step(&mut broad, &mut bodies, DT).unwrap();
        for b in &bodies {
            assert!(
                b.linear
                    .abs_diff_eq(b.gravity * (tick + 1) as f64 * DT, 1e-12)
            );
        }
    }
    bodies[0].gravity = DVec3::ZERO;
    let v = bodies[0].linear;
    solver.step(&mut broad, &mut bodies, DT).unwrap();
    assert_eq!(bodies[0].linear, v);
}

#[test]
fn asymmetric_compound_orbits_its_gameplay_center_of_mass() {
    let mut b = body(4, DVec3::new(3., -9., 1.), 7., DVec3::ZERO);
    b.mass.center = DVec3::new(0.5, -0.1, 0.125);
    let basis = DMat3::from_rotation_y(0.7);
    b.mass.inertia = basis * DMat3::from_diagonal(DVec3::new(1., 2., 2.5)) * basis.transpose();
    b.colliders = [
        Collider::cuboid(-DVec3::ONE, DVec3::ZERO),
        Collider::cuboid(DVec3::X, 2. * DVec3::ONE),
    ]
    .into();
    b.angular = DVec3::Z * 1.5;
    let center = b.center();
    let mut world = BroadPhase::default();
    for _ in 0..60 {
        world.step(std::slice::from_mut(&mut b), DT).unwrap();
        assert!(b.center().abs_diff_eq(center, 1e-10));
    }
    assert!(b.pose.translation.distance(DVec3::new(3., -9., 1.)) > 0.1);
}

#[test]
fn prescribed_motion_and_dynamic_gravity_can_switch_on_the_same_id() {
    let mut b = body(1, DVec3::ZERO, 0., DVec3::NEG_Z);
    let mut world = BroadPhase::default();
    for (prescribed, velocity) in [
        (true, DVec3::ZERO),
        (true, DVec3::X),
        (false, DVec3::Y),
        (true, DVec3::ZERO),
        (false, DVec3::ZERO),
    ] {
        b.prescribed = prescribed;
        b.linear = velocity;
        b.mass = if prescribed {
            Mass::default()
        } else {
            Mass::cuboid(-DVec3::ONE, DVec3::ONE, 7.)
        };
        let start = b.center();
        world.step(std::slice::from_mut(&mut b), DT).unwrap();
        if prescribed {
            assert!(b.center().abs_diff_eq(start + velocity * DT, 1e-12));
            assert_eq!(b.linear, velocity);
        } else {
            assert!(b.linear.abs_diff_eq(velocity + b.gravity * DT, 1e-12));
        }
    }
}

#[test]
fn sleeping_load_wakes_on_revision_or_removal_of_the_floor() {
    for remove in [false, true] {
        let mut bodies = vec![
            body(1, DVec3::ZERO, 0., DVec3::ZERO),
            body(2, DVec3::Z, 1., -9.81 * DVec3::Z),
        ];
        let mut world = BroadPhase::default();
        for _ in 0..180 {
            world.step(&mut bodies, DT).unwrap();
        }
        assert!(bodies[1].sleeping);
        let z = bodies[1].center().z;
        if remove {
            bodies.remove(0);
        } else {
            bodies[0].colliders = [Collider::cuboid(3. * DVec3::X, 4. * DVec3::ONE)].into();
        }
        world.step(&mut bodies, DT).unwrap();
        let b = bodies.last().unwrap();
        assert!(!b.sleeping && b.center().z < z, "removed={remove}: {b:?}");
    }
}

#[test]
fn high_speed_bodies_stop_at_a_thin_wall_or_each_other() {
    let bullet = |id, sign: f64| {
        let mut b = body(id, sign * 1.5 * DVec3::X, 1., DVec3::ZERO);
        b.linear = -sign * 100. * DVec3::X;
        b.colliders = [Collider::cuboid(-DVec3::splat(0.1), DVec3::splat(0.1))].into();
        b
    };
    let mut wall = body(2, DVec3::ZERO, 0., DVec3::ZERO);
    let h = DVec3::new(0.01, 1., 1.);
    wall.colliders = [Collider::cuboid(-h, h)].into();
    for target in [wall, bullet(2, 1.)] {
        let mut bodies = [bullet(1, -1.), target];
        let mut world = BroadPhase::default();
        let events = world.step_with_diagnostics(&mut bodies, 0.02).unwrap();
        assert!(!events.is_empty(), "{bodies:?}");
        assert!(bodies[0].center().x < bodies[1].center().x, "{bodies:?}");
        assert!(bodies[0].linear.x < 1., "{bodies:?}");
    }
}

#[test]
fn reused_handles_switch_between_fast_translation_and_rotation() {
    let mut rod = body(1, DVec3::ZERO, 1., DVec3::ZERO);
    let half = DVec3::new(2., 0.08, 0.08);
    rod.colliders = [Collider::cuboid(-half, half)].into();
    rod.pose.rotation = DQuat::from_rotation_z(std::f64::consts::FRAC_PI_2);
    let mut wall = body(2, DVec3::X * 1.5, 0., DVec3::ZERO);
    let extent = DVec3::new(0.04, 2., 2.);
    wall.colliders = [Collider::cuboid(-extent, extent)].into();
    let mut bodies = [rod.clone(), wall];
    let mut world = BroadPhase::default();
    for (linear, spin) in [(-100., 0.), (0., -40.), (100., 0.)] {
        bodies[0] = rod.clone();
        bodies[0].linear = DVec3::X * linear;
        bodies[0].angular = DVec3::Z * spin;
        let events = world.step_with_diagnostics(&mut bodies, 0.04).unwrap();
        let b = &bodies[0];
        let reach = (b.pose.rotation.conjugate() * DVec3::X).abs().dot(half);
        assert!(b.center().x + reach <= 1.5 - extent.x, "{b:?}");
        assert_eq!(events.is_empty(), linear < 0.);
        if spin != 0. {
            assert!(b.angular.z.abs() < spin.abs());
        }
    }
}

#[test]
fn invalid_bindings_fail_without_poisoning_the_next_step() {
    let b = body(1, DVec3::ZERO, 1., -DVec3::Z);
    let mut bodies = [b.clone(), b];
    let mut world = BroadPhase::default();
    assert!(
        world
            .step(&mut bodies, DT)
            .unwrap_err()
            .contains("duplicate")
    );
    bodies[1].id = 2;
    bodies[1].pose.translation = 3. * DVec3::X;
    world.step(&mut bodies, DT).unwrap();
    assert!(
        bodies
            .iter()
            .all(|b| b.linear.abs_diff_eq(-DVec3::Z * DT, 1e-12))
    );
}

#[test]
fn audit_tracks_subnanoradian_motion_without_changing_the_step() {
    let mut b = body(1, DVec3::ZERO, 2., -9.81 * DVec3::Z);
    b.angular = 1e-7 * DVec3::Y;
    let mut plain = [b.clone()];
    let mut observed = [b];
    let mut broad = BroadPhase::default();
    let audit = broad.step_with_audit(&mut observed, DT).unwrap();
    BroadPhase::default().step(&mut plain, DT).unwrap();
    assert_eq!(plain[0].pose, observed[0].pose);
    assert_eq!(plain[0].linear, observed[0].linear);
    assert_eq!(audit.substeps.len(), broad.step_stats().sweep_queries + 1);
    for slices in audit.substeps.windows(2) {
        let h = slices[1].time - slices[0].time;
        let path = slices[0].path[0];
        assert!(path.angular.abs_diff_eq(plain[0].angular, 1e-15));
        let next = DQuat::from_scaled_axis(h * path.angular) * path.pose.rotation;
        assert!(next.abs_diff_eq(slices[1].before[0].pose.rotation, 1e-15));
    }
    assert_eq!(audit.substeps.last().unwrap().after[0].pose, plain[0].pose);
}

#[test]
fn a_positive_determinant_is_not_sufficient_for_physical_inertia() {
    let mut b = body(1, DVec3::ZERO, 1., DVec3::ZERO);
    for inertia in [
        DMat3::from_diagonal(DVec3::new(-1., -1., 1.)),
        DMat3::from_cols(DVec3::X + DVec3::Z, DVec3::Y, DVec3::Z),
    ] {
        assert!(inertia.determinant() > 0.);
        b.mass.inertia = inertia;
        assert!(step(std::slice::from_mut(&mut b), DT).is_err());
    }
}

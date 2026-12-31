use super::*;
use crate::geometry::contact::BoundGeometry;
use crate::solver::kernel::RigidBodyType;
use crate::solver::kernel::geometry::{
    ColliderHandle, ColliderType, CollisionEvent, CollisionEventFlags, ContactPair,
    persistence::Seed,
};
use crate::solver::kernel::pipeline::{ActiveEvents, EventHandler};
use glam::DVec3;
use std::sync::Mutex;

fn cuboid(
    state: &mut State,
    order: &mut Vec<RigidBodyHandle>,
    body: RigidBodyBuilder,
    half: Vector,
) -> ColliderHandle {
    let slot = order.len();
    let (h, co) = state.insert(
        body.binding(1 + slot as u64, slot),
        ColliderBuilder::cuboid(half.x, half.y, half.z)
            .density(1.)
            .friction(0.),
    );
    let half = DVec3::from_array(half.to_array());
    state.colliders.index_mut_internal(co).geometry = Some(BoundGeometry::One(
        [crate::Collider::cuboid(-half, half)].into(),
    ));
    order.push(h);
    co
}

#[test]
fn onset_then_end_arrival_share_one_external_step_and_reset_the_roots() {
    let (mut w, mut pipeline) = fixture();
    let h = 1. / 64.;
    w.integration_parameters.dt = h;
    w.gravity = 8. * Vector::X;
    let mut order = Vec::new();
    let half = Vector::splat(0.0625);
    for (y, gap, speed) in [(0., 0., 64.), (2., 1., 64. - 8. * h)] {
        cuboid(
            &mut w,
            &mut order,
            RigidBodyBuilder::dynamic()
                .translation(y * Vector::Y)
                .linvel(speed * Vector::X),
            half,
        );
        cuboid(
            &mut w,
            &mut order,
            RigidBodyBuilder::fixed().translation(Vector::new(0.125 + gap, y, 0.)),
            half,
        );
    }
    let mut clock = Clock::default();
    clock.begin(&w, &order, 0., h);
    let mut selection = pipeline.initial_due(&mut w, &(), &mut clock).unwrap();
    let mut pass = SolvedPass::new(selection.phase, clock.window(h));
    assert_eq!(pass.window.external_dt, 0.);
    assert_eq!(pass.window.drift_dt, h);
    for (roots, phase, external, drift, more) in [
        (&order[0..1], Phase::Impact, 0., 0., true),
        (&order[0..0], Phase::Kick, h, h, true),
        (&order[2..3], Phase::Impact, 0., 0., false),
    ] {
        assert_eq!(selection.phase, phase);
        assert_eq!(selection.roots(), roots);
        pass.begin(phase, clock.window(h));
        assert_eq!(pass.window.external_dt, external);
        pipeline.wake_due(&mut w, &clock.due);
        pipeline
            .step_pass(&mut w, &(), &mut clock, &selection, &mut pass)
            .unwrap();
        assert_eq!(pass.window.drift_dt, drift);
        if !more {
            assert_eq!(pass.arrivals.len(), 4);
            assert_eq!(pass.rows.len(), 4);
            assert_eq!(pass.affected, roots);
        }
        assert_eq!(
            pipeline.free_motion().count(),
            if external > 0. { 2 } else { 0 }
        );
        assert_eq!(
            pipeline.resume_substep(&mut w, &clock, &pass, &mut selection),
            more
        );
    }
    assert_eq!(clock.time, h);
    assert!(clock.due.hits.is_empty());
    assert_eq!(selection.phase, Phase::Kick);
    assert!(selection.roots().is_empty());
    for i in [0, 2] {
        assert!(w.bodies[order[i]].linvel().length() < 1e-10);
    }
}

#[test]
fn repeated_impacts_rebase_the_rotation_bound_on_the_remaining_interval() {
    let (mut w, mut pipeline) = fixture();
    let h = 1.;
    let spin = 2.;
    let cap = std::f64::consts::FRAC_PI_4;
    w.integration_parameters.dt = h;
    let mut order = Vec::new();
    for (x, v) in [(0., 2.), (1.5, 0.), (-12., 0.)] {
        let mut rb = RigidBodyBuilder::dynamic()
            .translation(x * Vector::X)
            .linvel(v * Vector::X);
        rb.angvel = spin * Vector::X;
        cuboid(&mut w, &mut order, rb, Vector::splat(0.5));
    }
    cuboid(
        &mut w,
        &mut order,
        RigidBodyBuilder::fixed().translation(3. * Vector::X),
        Vector::new(0.5, 2., 2.),
    );
    let mut clock = Clock::default();
    clock.begin(&w, &order, 0., h);
    assert!(pipeline.initial_due(&mut w, &(), &mut clock).is_none());
    let mut pass = SolvedPass::new(Phase::Kick, clock.window(h));
    let mut angle = 0.;
    for (i, (at, until, path_spin, speed)) in [
        (0., 0.25, cap, 2.),
        (0.25, 0.75, cap / 0.75, 1.),
        (0.75, 1., spin, 0.),
    ]
    .into_iter()
    .enumerate()
    {
        assert!((clock.time - at).abs() < 1e-12);
        let selection = if i == 0 {
            SolveSelection::kick()
        } else {
            assert!(!clock.due.hits.is_empty());
            pipeline.wake_due(&mut w, &clock.due);
            SolveSelection::impact(&clock.due, &w.bodies)
        };
        pass.begin(selection.phase, clock.window(if i == 0 { h } else { 0. }));
        pipeline
            .step_pass(&mut w, &(), &mut clock, &selection, &mut pass)
            .unwrap();
        assert!(
            (clock.time - until).abs() < 1e-12,
            "{i}: {:?}",
            clock.due.hits
        );
        assert!((pass.window.drift_dt - (until - at)).abs() < 1e-12);
        angle += path_spin * (until - at);
        for &id in &order[..3] {
            let b = &w.bodies[id];
            let remote = id == order[2];
            let a = if remote { cap * until } else { angle };
            let rate = if remote { cap } else { path_spin };
            assert!(
                (b.angvel() - spin * Vector::X).length() < 1e-10,
                "{i}: {:?}",
                b.angvel()
            );
            assert!((b.ccd_vels.angvel - rate * Vector::X).length() < 1e-10);
            assert!(
                (*b.rotation() * Vector::Y - Vector::new(0., a.cos(), a.sin())).length() < 1e-10
            );
            if i > 0 {
                assert_eq!(pass.affected.contains(&id), !remote);
            }
        }
        assert!((w.bodies[order[0]].linvel() - speed * Vector::X).length() < 1e-10);
    }
    assert!(clock.due.hits.is_empty());
    clock.begin(&w, &order, h, 2. * h);
    pass.begin(Phase::Kick, clock.window(h));
    pipeline
        .step_pass(&mut w, &(), &mut clock, &SolveSelection::kick(), &mut pass)
        .unwrap();
    assert!((w.bodies[order[0]].ccd_vels.angvel - cap * Vector::X).length() < 1e-10);
}

fn support(
    w: &State,
    pipeline: &PhysicsPipeline,
    pass: &SolvedPass,
    floor: ColliderHandle,
    cargo: ColliderHandle,
) -> (f64, f64, usize) {
    let (edge, pair) = w
        .narrow_phase
        .contact_pairs()
        .enumerate()
        .find(|(_, pair)| {
            let ids = [pair.collider1, pair.collider2];
            ids.contains(&floor) && ids.contains(&cargo)
        })
        .unwrap();
    let mut j = 0.;
    let mut unloaded = 0;
    for row in pass.rows.iter().filter(|row| row.edge == edge) {
        let m = &pair.solver_manifolds()[row.ordinal];
        let data = m.points[row.point as usize].data;
        j += data.impulse;
        if data.impulse == 0. {
            unloaded += 1;
            assert_eq!(Seed::from_solved(&data), Seed::default());
        }
    }
    let seed = pipeline.seeds().filter(|s| s.0 == edge).map(|s| s.3).sum();
    (j, seed, unloaded)
}

fn side_scene() -> (
    State,
    PhysicsPipeline,
    Vec<RigidBodyHandle>,
    [ColliderHandle; 3],
) {
    let (mut w, pipeline) = fixture();
    let h = 1. / 64.;
    w.integration_parameters.dt = h;
    let mut order = Vec::new();
    let floor = cuboid(
        &mut w,
        &mut order,
        RigidBodyBuilder::fixed(),
        Vector::new(15., 1., 0.5),
    );
    let cargo = cuboid(
        &mut w,
        &mut order,
        RigidBodyBuilder::dynamic().translation(Vector::Z),
        Vector::splat(0.5),
    );
    let remote = cuboid(
        &mut w,
        &mut order,
        RigidBodyBuilder::dynamic().translation(Vector::Z + 12. * Vector::X),
        Vector::splat(0.5),
    );
    for &body in &order[1..] {
        w.bodies[body].add_force(-8. * Vector::Z, true);
    }
    let fast = RigidBodyBuilder::new(RigidBodyType::KinematicVelocityBased)
        .translation(Vector::Z - 1.25 * Vector::X)
        .linvel(64. * Vector::X);
    cuboid(&mut w, &mut order, fast, Vector::splat(0.5));
    cuboid(
        &mut w,
        &mut order,
        RigidBodyBuilder::dynamic().translation(Vector::Z + 1.25 * Vector::X),
        Vector::splat(0.5),
    );
    (w, pipeline, order, [floor, cargo, remote])
}

#[test]
fn side_impacts_account_for_all_applied_rows_and_events_until_the_endpoint() {
    let (mut w, mut pipeline, order, [_, cargo, _]) = side_scene();
    let h = w.integration_parameters.dt;
    w.colliders.index_mut_internal(cargo).flags.active_events = ActiveEvents::CONTACT_FORCE_EVENTS;
    let events = Events::default();
    let mut clock = Clock::default();
    clock.begin(&w, &order, 0., h);
    let mut pass = SolvedPass::new(Phase::Kick, clock.window(h));
    assert!(pipeline.initial_due(&mut w, &(), &mut clock).is_none());
    let mut selection = SolveSelection::kick();
    let mut total = Vector::ZERO;
    let mut free = 0.;
    loop {
        let start = clock.time;
        let kick = selection.phase == Phase::Kick;
        let before = w.bodies[order[1]].linvel();
        let event_start = events.forces.lock().unwrap().len();
        pass.begin(selection.phase, clock.window(if kick { h } else { 0. }));
        pipeline
            .step_pass_with_events(&mut w, &(), &mut clock, &selection, &mut pass, &events)
            .unwrap();
        let mut applied = Vector::ZERO;
        let mut rows = Vec::new();
        for (edge, pair) in w.narrow_phase.contact_pairs().enumerate() {
            if ![pair.collider1, pair.collider2].contains(&cargo) {
                continue;
            }
            let sign = if pair.collider1 == cargo { -1. } else { 1. };
            for row in pass.rows.iter().filter(|r| r.edge == edge) {
                let m = &pair.solver_manifolds()[row.ordinal];
                let d = m.points[row.point as usize].data;
                applied += sign * m.data.normal * d.impulse;
                rows.push((
                    edge,
                    row.point,
                    d.impulse,
                    d.loaded,
                    m.data.solver_contacts[row.row].was_loaded(),
                    d.warmstart_impulse,
                ));
            }
        }
        let external = if kick { -8. * h } else { 0. };
        free += external;
        total += applied;
        let delta = w.bodies[order[1]].linvel() - before;
        eprintln!(
            "side t={start:.17e} external={external} J={applied:?} Δv={delta:?} rows={rows:?} events={:?}",
            &events.forces.lock().unwrap()[event_start..]
        );
        assert!((delta - applied - external * Vector::Z).length() < 1e-10);
        if !kick {
            assert_eq!(pipeline.warm_rows(), 0);
            assert_eq!(pipeline.free_motion().count(), 0);
            assert!(!pass.affected.contains(&order[2]));
        }
        if clock.due.hits.is_empty() {
            break;
        }
        assert!(clock.time > start);
        pipeline.wake_due(&mut w, &clock.due);
        selection = SolveSelection::impact(&clock.due, &w.bodies);
    }
    assert_eq!(clock.time, h);
    assert_eq!(free, -8. * h);
    assert!((total + free * Vector::Z - 64. * Vector::X).length() < 1e-8);
    assert!((w.bodies[order[4]].linvel() - 64. * Vector::X).length() < 1e-8);
}

#[test]
fn two_side_impacts_only_carry_actual_support_into_the_next_kick() {
    let (mut w, mut pipeline, order, [floor, cargo, remote]) = side_scene();
    let h = w.integration_parameters.dt;
    let mut clock = Clock::default();
    let mut pass = SolvedPass::new(Phase::Kick, clock.window(h));
    clock.begin(&w, &order, 0., h);
    assert!(pipeline.initial_due(&mut w, &(), &mut clock).is_none());
    let mut selection = SolveSelection::kick();
    for (index, time) in [0., h / 4., h / 2., h, 2. * h].into_iter().enumerate() {
        assert!(
            (clock.time - time).abs() < 1e-10,
            "index {index}: {} vs {time}",
            clock.time
        );
        let impact = (1..3).contains(&index);
        if impact {
            assert!(!clock.due.hits.is_empty());
            pipeline.wake_due(&mut w, &clock.due);
            selection = SolveSelection::impact(&clock.due, &w.bodies);
        } else if index > 0 {
            assert!(clock.due.hits.is_empty());
            clock.begin(&w, &order, time, time + h);
            selection = SolveSelection::kick();
        }
        pass.begin(selection.phase, clock.window(if impact { 0. } else { h }));
        pipeline
            .step_pass(&mut w, &(), &mut clock, &selection, &mut pass)
            .unwrap();
        for hit in &clock.due.hits {
            let [a, b] = hit.bodies.map(|h| &w.bodies[h]);
            let witness = hit.site.point;
            let point = *a.position() * Vector::from_array(witness.local[0].to_array());
            let n = a.position().rotation * Vector::from_array(witness.n_a.to_array());
            let vn = (b.velocity_at_point(point) - a.velocity_at_point(point)).dot(n);
            let paths = [a, b].map(|rb| clock.paths[rb.slot]);
            let [va, vb] = paths.map(|path| path.velocity_at(hit.at, point));
            eprintln!(
                "index={index} t={} ids={:?} gap={} vn={vn} path_vn={} n={n:?} paths={paths:?}",
                hit.at,
                [a.id, b.id],
                witness.gap,
                (vb - va).dot(n)
            );
        }
        let (j, seed, zero) = support(&w, &pipeline, &pass, floor, cargo);
        let (other, remote_seed, _) = support(&w, &pipeline, &pass, floor, remote);
        if impact {
            assert!(pass.affected.contains(&order[1]));
            assert!(!pass.affected.contains(&order[2]));
            assert_eq!((other, remote_seed, seed), (0., 0., 0.));
            assert!(zero != 0, "the support has no unloaded row at {time}: {j}");
            assert_eq!(pipeline.warm_rows(), 0);
        } else {
            assert!((other - 8. * h).abs() < 1e-8, "remote J={other}");
            assert_eq!(remote_seed > 0., index > 0);
            if index == 3 {
                assert_eq!(seed, 0.);
            }
            if index == 4 {
                assert!(seed > 0.);
            }
        }
    }
}

#[test]
fn support_reentry_is_cold_after_separation_or_removing_the_support() {
    for remove in [false, true] {
        let (mut w, mut pipeline) = fixture();
        let h = w.integration_parameters.dt;
        let mut order = Vec::new();
        let mut floor = cuboid(
            &mut w,
            &mut order,
            RigidBodyBuilder::fixed(),
            Vector::splat(0.5),
        );
        let cargo = cuboid(
            &mut w,
            &mut order,
            RigidBodyBuilder::dynamic().translation(Vector::Z),
            Vector::splat(0.5),
        );
        let cargo_body = order[1];
        w.bodies[cargo_body].add_force(-8. * Vector::Z, true);
        let mut clock = Clock::default();
        for step in 0..5 {
            if step == 2 {
                if remove {
                    w.remove_collider(floor);
                } else {
                    w.bodies[order[0]].set_position(
                        crate::solver::kernel::Pose::from_translation(-Vector::Z),
                        true,
                    );
                }
            }
            if step == 3 {
                if remove {
                    let old = floor;
                    floor = w.colliders.insert_with_parent(
                        ColliderBuilder::cuboid(0.5, 0.5, 0.5).friction(0.),
                        order[0],
                        &mut w.bodies,
                    );
                    let half = DVec3::splat(0.5);
                    w.colliders.index_mut_internal(floor).geometry = Some(BoundGeometry::One(
                        [crate::Collider::cuboid(-half, half)].into(),
                    ));
                    assert_ne!(old, floor);
                } else {
                    w.bodies[order[0]].set_position(crate::solver::kernel::Pose::IDENTITY, true);
                }
                w.bodies[cargo_body].set_position(
                    crate::solver::kernel::Pose::from_translation(Vector::Z),
                    true,
                );
                w.bodies[cargo_body].set_linvel(Vector::ZERO, true);
                w.bodies[cargo_body].set_angvel(Vector::ZERO, true);
            }
            let t = step as f64 * h;
            clock.begin(&w, &order, t, t + h);
            let mut pass = SolvedPass::new(Phase::Kick, clock.window(h));
            pipeline
                .step_pass(&mut w, &(), &mut clock, &SolveSelection::kick(), &mut pass)
                .unwrap();
            assert!(clock.due.hits.is_empty());
            if step == 2 {
                assert!(pass.rows.is_empty());
                assert_eq!(pipeline.warm_rows(), 0);
                assert!(w.bodies[cargo_body].linvel().z < 0.);
                continue;
            }
            let (j, warm, _) = support(&w, &pipeline, &pass, floor, cargo);
            assert!(
                (j - 8. * h).abs() < 1e-8,
                "remove={remove}, step={step}, impulse={j}"
            );
            assert_eq!(warm > 0., matches!(step, 1 | 4));
        }
    }
}

#[derive(Default)]
struct Events {
    sensors: Mutex<Vec<(bool, ColliderHandle, ColliderHandle)>>,
    forces: Mutex<Vec<(f64, f64)>>,
}

impl EventHandler for Events {
    fn handle_collision_event(
        &self,
        _: &RigidBodySet,
        _: &ColliderSet,
        event: CollisionEvent,
        pair: Option<&ContactPair>,
    ) {
        let (enter, a, b, flags) = match event {
            CollisionEvent::Started(a, b, flags) => (true, a, b, flags),
            CollisionEvent::Stopped(a, b, flags) => (false, a, b, flags),
        };
        assert!(flags.contains(CollisionEventFlags::SENSOR));
        assert!(pair.is_none());
        self.sensors.lock().unwrap().push((enter, a, b));
    }

    fn handle_contact_force_event(
        &self,
        dt: f64,
        _: &RigidBodySet,
        _: &ColliderSet,
        pair: &ContactPair,
        force: f64,
    ) {
        assert!((pair.total_impulse_magnitude() - force * dt).abs() < 1e-12);
        self.forces.lock().unwrap().push((dt, force));
    }
}

#[test]
fn only_sensor_crossings_before_the_wall_are_emitted_and_the_wall_gets_one_force_event() {
    let (mut w, mut pipeline) = fixture();
    let events = Events::default();
    let h = 1. / 64.;
    w.integration_parameters.dt = h;
    let mut order = Vec::new();
    let half = Vector::splat(1. / 16.);
    let mover = cuboid(
        &mut w,
        &mut order,
        RigidBodyBuilder::dynamic().linvel(64. * Vector::X),
        half,
    );
    let [before, _after] = [0.375, 1.0625].map(|x| {
        let id = cuboid(
            &mut w,
            &mut order,
            RigidBodyBuilder::fixed().translation(x * Vector::X),
            half,
        );
        let co = w.colliders.index_mut_internal(id);
        co.coll_type = ColliderType::Sensor;
        co.flags.active_events = ActiveEvents::COLLISION_EVENTS;
        id
    });
    let wall = cuboid(
        &mut w,
        &mut order,
        RigidBodyBuilder::fixed().translation(0.875 * Vector::X),
        half,
    );
    w.colliders.index_mut_internal(wall).flags.active_events = ActiveEvents::CONTACT_FORCE_EVENTS;
    let mut clock = Clock::default();
    clock.begin(&w, &order, 0., h);
    let mut pass = SolvedPass::new(Phase::Kick, clock.window(h));
    pipeline
        .step_pass_with_events(
            &mut w,
            &(),
            &mut clock,
            &SolveSelection::kick(),
            &mut pass,
            &events,
        )
        .unwrap();
    assert_eq!(clock.time, h * 0.75);
    assert_eq!(clock.due.sensors.len(), 1);
    assert!(pass.rows.is_empty());
    let impact = SolveSelection::impact(&clock.due, &w.bodies);
    pipeline.wake_due(&mut w, &clock.due);
    pass.begin(Phase::Impact, clock.window(0.));
    pipeline
        .step_pass_with_events(&mut w, &(), &mut clock, &impact, &mut pass, &events)
        .unwrap();
    assert_eq!(clock.time, h);
    assert!(clock.due.hits.is_empty());
    assert!(w.bodies[order[0]].linvel().length() < 1e-10);
    let crossings = events.sensors.into_inner().unwrap();
    assert_eq!(crossings.len(), 2);
    for ((enter, a, b), expected) in crossings.into_iter().zip([true, false]) {
        assert_eq!(enter, expected);
        assert!([a, b].contains(&mover) && [a, b].contains(&before));
    }
    let forces = events.forces.into_inner().unwrap();
    assert_eq!(forces.len(), 1);
    assert_eq!(forces[0].0, h);
    assert!((forces[0].1 * h - 64. * (1. / 8_f64).powi(3)).abs() < 1e-12);
}

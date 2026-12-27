use glam::{DQuat, DVec3};
use isleward_physics::{
    Body, Collider, DT, HZ, Mass, Pose,
    broad_phase::BroadPhase,
    solver::{ContactDiagnostic, audit::StepAudit},
};
use std::sync::Arc;

const G: f64 = 9.81;
const SUBSTEPS: usize = 4;
const SETTLE_TICKS: u64 = HZ / 2 + 2;

fn block(id: u64, center: DVec3, size: DVec3, kg: f64) -> Body {
    let h = size * 0.5;
    Body {
        id,
        pose: Pose {
            translation: center,
            ..Pose::IDENTITY
        },
        linear: DVec3::ZERO,
        angular: DVec3::ZERO,
        mass: Mass::cuboid(-h, h, kg),
        colliders: Arc::from([Collider::cuboid(-h, h)]),
        prescribed: false,
        sleeping: false,
        gravity: -G * DVec3::Z,
    }
}

fn planks(left_end: f64) -> Arc<[Collider]> {
    [(-6., left_end), (0., 6.)]
        .map(|(a, b)| Collider::cuboid(DVec3::new(a, -1., -0.5), DVec3::new(b, 1., 0.5)))
        .into()
}

fn stacks(xs: &[f64]) -> Vec<Body> {
    let mut deck = block(0, -0.5 * DVec3::Z, DVec3::new(12., 2., 1.), 4.);
    deck.prescribed = true;
    deck.gravity = DVec3::ZERO;
    deck.colliders = planks(0.);
    let mut bodies = vec![deck];
    for &x in xs {
        for z in [0.5, 1.5] {
            bodies.push(block(
                bodies.len() as u64,
                DVec3::new(x, 0., z),
                DVec3::ONE,
                1.,
            ));
        }
    }
    bodies
}

fn same_kinematics(actual: &[Body], expected: &[Body]) {
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.iter().zip(expected) {
        assert_eq!(a.id, b.id);
        assert_eq!(a.pose, b.pose, "id={}", a.id);
        assert_eq!(a.linear, b.linear, "id={}", a.id);
        assert_eq!(a.angular, b.angular, "id={}", a.id);
    }
}

fn same_motion(actual: &[Body], expected: &[Body]) {
    same_kinematics(actual, expected);
    for (a, b) in actual.iter().zip(expected) {
        assert_eq!(a.sleeping, b.sleeping, "id={}", a.id);
    }
}

fn cold_start(bodies: &[Body]) -> Vec<Body> {
    let mut cold = bodies.to_vec();
    for b in &mut cold {
        b.sleeping = false;
    }
    cold
}

#[derive(Default)]
struct Replay {
    live: BroadPhase,
    audited: BroadPhase,
}

impl Replay {
    fn settled(bodies: &mut [Body]) -> Self {
        let mut replay = Self::default();
        let moving_deck = bodies[0].linear != DVec3::ZERO;
        for tick in 1..=SETTLE_TICKS {
            replay.step(bodies);
            if tick <= HZ / 2 {
                for b in &bodies[1..] {
                    assert_eq!(b.sleeping, moving_deck, "tick={tick} id={}", b.id);
                }
            }
        }
        assert!(bodies[1..].iter().all(|b| b.sleeping));
        replay
    }

    fn step(&mut self, bodies: &mut [Body]) -> StepAudit {
        let mut cold = cold_start(bodies);
        let mut traced = bodies.to_vec();
        BroadPhase::default().step(&mut cold, DT).unwrap();
        let log = self.audited.step_with_audit(&mut traced, DT).unwrap();
        self.live.step(bodies, DT).unwrap();
        // 冷启动没有跨刻休眠计时；带历史的两条路径仍须逐刻同睡同醒。
        same_kinematics(bodies, &cold);
        same_motion(bodies, &traced);
        log
    }
}

fn contacts(log: &StepAudit, a: u64, b: u64) -> impl Iterator<Item = ContactDiagnostic> {
    log.substeps
        .iter()
        .flat_map(|s| &s.rows)
        .map(|r| r.net)
        .filter(move |c| {
            ((c.first, c.second) == (a, b) || (c.first, c.second) == (b, a))
                && c.normal_impulse > 0.
        })
}

fn impulse(log: &StepAudit, a: u64, b: u64) -> f64 {
    contacts(log, a, b).map(|c| c.normal_impulse).sum()
}

#[test]
fn convoy_translates_the_index_until_relative_motion_requires_a_sweep() {
    for spin in [false, true] {
        let mut replay = Replay::default();
        let mut bodies: Vec<_> = (0..32)
            .map(|i| {
                let x = if i == 1 { 0.4 } else { 4. * i as f64 };
                let mut b = block(i, DVec3::X * x, DVec3::new(0.2, 2., 0.5), 1.);
                b.gravity = DVec3::ZERO;
                b.linear = DVec3::new(80., -3.1, 1.25);
                b.prescribed = i == 1;
                b
            })
            .collect();
        for _ in 0..8 {
            let log = replay.step(&mut bodies);
            assert_eq!(log.substeps.len(), SUBSTEPS + 1);
            assert!(log.substeps.iter().all(|s| s.rows.is_empty()));
            assert!(replay.live.island_stats().common_translation);
            assert_eq!(replay.live.stats().reinserts, 0);
            assert!(replay.live.query_pairs().is_empty());
        }
        if spin {
            bodies[0].angular.z = 5. * std::f64::consts::TAU;
        } else {
            bodies[1].linear.x -= 30.;
        }
        let log = replay.step(&mut bodies);
        assert!(!replay.live.island_stats().common_translation);
        let hit = contacts(&log, 0, 1).next().unwrap();
        assert!(hit.time > 0. && hit.time < DT);
        let mut cold = BroadPhase::default();
        assert_eq!(replay.live.query_pairs(), cold.pairs(&bodies, 0.));
    }
}

#[test]
fn relative_drift_keeps_substep_rounding_and_rechecks_an_approaching_pair() {
    let mut replay = Replay::default();
    let mut bodies: Vec<_> = (0..16)
        .map(|i| {
            let mut b = block(i, DVec3::new(4. * i as f64, 1e10, -2.), DVec3::ONE, 1.);
            b.gravity = DVec3::ZERO;
            b.linear = DVec3::new(80. + (i % 3) as f64, -3.1, 0.1);
            b
        })
        .collect();
    for _ in 0..12 {
        let log = replay.step(&mut bodies);
        assert!(log.substeps.iter().all(|s| s.rows.is_empty()));
        assert_eq!(replay.live.step_stats().contact_queries, 1);
        assert!(!replay.live.island_stats().common_translation);
        assert!(replay.live.query_pairs().is_empty());
    }
    let mut fresh = BroadPhase::default();
    for b in &mut bodies {
        b.pose.translation.y = 0.;
        b.linear = 80. * DVec3::X;
    }
    bodies[1].pose.translation = bodies[0].pose.translation + 1.11 * DVec3::X;
    bodies[0].linear.x += 4.;
    bodies[1].linear.x -= 4.;
    let log = replay.step(&mut bodies);
    let hit = contacts(&log, 0, 1).next().unwrap();
    assert!((hit.time - 0.11 / 8.).abs() < 1e-8);
    assert!((impulse(&log, 0, 1) - 4.).abs() < 1e-8);
    assert!(bodies[..2].iter().all(|b| (b.linear.x - 80.).abs() < 1e-8));
    assert_eq!(replay.live.query_pairs(), fresh.pairs(&bodies, 0.));
}

#[test]
fn drift_rechecks_forces_spin_and_body_indices_every_tick() {
    let mut replay = Replay::default();
    let mut bodies = [0, 1, 2].map(|i| {
        let mut b = block(i, DVec3::X * (4. * i as f64), DVec3::ONE, 1.);
        b.linear = (79. + i as f64) * DVec3::X;
        b.gravity = DVec3::ZERO;
        b
    });
    replay.step(&mut bodies);
    assert_eq!(replay.live.step_stats().contact_queries, 1);

    bodies[1].gravity = -G * DVec3::Z;
    replay.step(&mut bodies);
    assert_eq!(replay.live.step_stats().contact_queries, SUBSTEPS);
    assert!((bodies[1].linear.z + G * DT).abs() < 1e-12);

    bodies[1].gravity = DVec3::ZERO;
    bodies[0].angular = DVec3::Y;
    replay.step(&mut bodies);
    assert_eq!(replay.live.step_stats().contact_queries, SUBSTEPS);
    assert!(
        bodies[0]
            .pose
            .rotation
            .angle_between(DQuat::from_rotation_y(DT))
            < 1e-7
    );

    bodies[0].angular = DVec3::ZERO;
    bodies.swap(0, 2);
    replay.step(&mut bodies);
    assert_eq!(replay.live.step_stats().contact_queries, 1);
    assert!(replay.live.query_pairs().is_empty());
}

fn four_layers() -> Vec<Body> {
    let mut initial = stacks(&[-2., 2.]);
    for b in &mut initial[1..] {
        b.mass = Mass::cuboid(-DVec3::splat(0.5), DVec3::splat(0.5), 1000.);
    }
    for x in [-2., 2.] {
        for z in [2.5, 3.5] {
            initial.push(block(
                initial.len() as u64,
                DVec3::new(x, 0., z),
                DVec3::ONE,
                1000.,
            ));
        }
    }
    initial
}

#[test]
fn moving_stack_rechecks_levers_before_reusing_the_solution() {
    for velocity in [DVec3::new(3.75, -1.875, 0.), DVec3::new(2.3, -0.8, 0.)] {
        let mut bodies = four_layers();
        for b in &mut bodies {
            b.linear = velocity;
        }
        let mut replay = Replay::settled(&mut bodies);
        let mut remote = block(98, 40. * DVec3::X, DVec3::ONE, 1.);
        remote.linear = DVec3::Y;
        bodies.push(remote);
        for _ in 0..12 {
            let log = replay.step(&mut bodies);
            assert_eq!(replay.live.island_stats().fixed_rows, 0);
            assert_eq!(log.substeps.len(), SUBSTEPS + 1);
            for s in &log.substeps[..SUBSTEPS] {
                assert_eq!(s.rows.len(), 32);
                assert!(s.rows.iter().all(|r| r.net.normal_impulse > 0.));
            }
            for base in [1, 3] {
                assert!((impulse(&log, 0, base) - 4000. * G * DT).abs() < 1e-9);
            }
        }
        bodies[0].linear -= 0.5 * DVec3::Z;
        replay.step(&mut bodies);
        assert_eq!(replay.live.island_stats().restored_rows, 0);
        assert!(bodies[1..9].iter().all(|b| !b.sleeping));
    }
}

#[test]
fn fixed_stack_skips_the_solver_but_preserves_warm_start_and_wakes_on_any_change() {
    let initial = four_layers();
    for change in 0..10 {
        let mut bodies = initial.clone();
        let mut replay = Replay::settled(&mut bodies);
        replay.step(&mut bodies);
        assert_eq!(replay.live.island_stats().fixed_rows, 32 * SUBSTEPS);
        let mut dt = DT;
        match change {
            0 => bodies[6].gravity.z = -11.,
            1 => bodies[6].mass.kg *= 2.,
            2 => bodies[6].colliders = bodies[6].colliders.to_vec().into(),
            3 => bodies[6].id += 100,
            4 => bodies[6].sleeping = false,
            5 => bodies[6].linear.x = 1.,
            6 => dt *= 0.5,
            7 => bodies[0].colliders = planks(-4.),
            8 => bodies[6].mass.inertia *= 1.25,
            _ => bodies.swap(1, 2),
        }
        let mut reference = bodies.clone();
        replay.audited.step_with_audit(&mut reference, dt).unwrap();
        replay.live.step(&mut bodies, dt).unwrap();
        same_motion(&bodies, &reference);
        for b in &bodies[1..] {
            let asleep = matches!(change, 6 | 9) || matches!(b.id, 3 | 4 | 7 | 8);
            assert_eq!(b.sleeping, asleep, "change={change} id={}", b.id);
        }
        let stats = replay.live.island_stats();
        // 每座四层堆每步 16 行；重新认证允许复用反力，不等于重新入睡。
        let (partial, fixed) = match change {
            4 => (2, SUBSTEPS - 2),
            5 => (SUBSTEPS, 0),
            6 => (0, SUBSTEPS - 1),
            7 => (SUBSTEPS - 1, 0),
            _ => (1, SUBSTEPS - 1),
        };
        assert_eq!(
            (stats.restored_rows, stats.fixed_rows),
            (16 * partial + 32 * fixed, 32 * fixed),
            "change={change}"
        );
        let audited = replay.audited.step_with_audit(&mut reference, dt).unwrap();
        let observed = replay.live.step_with_audit(&mut bodies, dt).unwrap();
        same_motion(&bodies, &reference);
        let rows = |log: &StepAudit| {
            log.substeps
                .iter()
                .flat_map(|s| s.rows.iter().map(|r| r.net))
                .collect::<Vec<_>>()
        };
        assert_eq!(rows(&audited), rows(&observed), "change={change}");
    }
}

#[test]
fn last_instant_impact_rechecks_the_whole_stack_but_not_the_other_stack() {
    let mut bodies = four_layers();
    let mut replay = Replay::settled(&mut bodies);
    let mut striker = block(81, DVec3::new(-2., 0., 5. + 5e-9), DVec3::ONE, 1000.);
    striker.linear = -30. * DVec3::Z;
    striker.gravity = DVec3::ZERO;
    bodies.push(striker);
    let log = replay.step(&mut bodies);
    assert_eq!(
        replay.live.step_stats().sweep_queries + 1,
        log.substeps.len()
    );
    assert_eq!(contacts(&log, 6, 81).next().unwrap().time, DT);
    assert!(contacts(&log, 0, 1).any(|c| c.time == DT && c.normal_impulse > 0.));
    let work = replay.live.island_stats();
    assert_eq!(work.local_body_steps, 5);
    for b in &bodies[1..] {
        assert_eq!(b.sleeping, matches!(b.id, 3 | 4 | 7 | 8), "id={}", b.id);
    }
    for (a, b) in [(0, 1), (1, 2), (2, 5), (5, 6)] {
        assert!(contacts(&log, a, b).any(|c| c.time == DT && c.normal_impulse > 0.));
    }
    for (a, b) in [(0, 3), (3, 4), (4, 7), (7, 8)] {
        assert!(contacts(&log, a, b).all(|c| c.time < DT));
    }
}

#[test]
fn resting_rows_require_a_fixed_point_and_rejoin_the_active_set_before_impact() {
    let mut bodies = stacks(&[-4., -2., 2., 4.]);
    let mut replay = Replay::settled(&mut bodies);
    let log = replay.step(&mut bodies);
    assert_eq!(replay.live.island_stats().restored_rows, 32 * SUBSTEPS);
    assert_eq!(log.substeps[0].rows.len(), 32);
    let mut striker = block(81, DVec3::new(-4., 0., 3.), DVec3::ONE, 1.);
    striker.linear = -80. * DVec3::Z;
    bodies.push(striker);
    let hit = replay.step(&mut bodies);
    let h = DT / SUBSTEPS as f64;
    let arrival = h + (0.5 - (80. + G * h) * h) / (80. + 2. * G * h);
    let impact = contacts(&hit, 2, 81).next().unwrap().time;
    assert!((impact - arrival).abs() < 1e-9);
    assert!(contacts(&hit, 0, 1).any(|j| j.time == impact && j.normal_impulse > 0.));
    for s in &hit.substeps {
        assert_eq!(s.before[1].sleeping, s.time <= impact);
        assert_eq!(s.after[1].sleeping, s.time < impact);
    }
    assert!(impulse(&hit, 0, 1) > 70.);
    for b in &bodies[1..] {
        assert_eq!(b.sleeping, matches!(b.id, 3..=8), "impact id={}", b.id);
    }
    assert_eq!(
        replay.live.island_stats().restored_rows,
        32 * 2 + 24 * (SUBSTEPS - 2)
    );
    bodies[8].gravity *= 1.5;
    let settled = replay.step(&mut bodies);
    for (base, weight) in [(1, 3.), (3, 2.), (5, 2.), (7, 2.5)] {
        assert!((impulse(&settled, 0, base) - weight * G * DT).abs() < 1e-10);
    }
    for b in &bodies[1..] {
        assert_eq!(b.sleeping, matches!(b.id, 3..=6), "load change id={}", b.id);
    }
    let stats = replay.live.island_stats();
    assert_eq!(stats.fixed_rows, 36 * (SUBSTEPS - 1));
    assert_eq!(stats.restored_rows, 28 + stats.fixed_rows);
}

#[test]
fn remote_impact_and_translating_stacks_match_separate_ticks() {
    for velocity in [DVec3::ZERO, DVec3::new(3.75, -1.875, 0.)] {
        let mut factory = stacks(&[-4., -2., 2., 4.]);
        let origins: Vec<_> = factory.iter().map(Body::center).collect();
        for b in &mut factory {
            b.linear = velocity;
        }
        let mut remote = [64, 70].map(|id| block(id, id as f64 * DVec3::X, DVec3::ONE, 1.));
        for b in &mut remote {
            b.gravity = DVec3::ZERO;
        }
        remote[0].linear.x = 80.;
        let mut mixed = factory.clone();
        mixed.extend_from_slice(&remote);
        let mut all = BroadPhase::default();
        let mut local = BroadPhase::default();
        let mut far = BroadPhase::default();
        for tick in 1..=SETTLE_TICKS {
            all.step(&mut mixed, DT).unwrap();
            local.step(&mut factory, DT).unwrap();
            far.step(&mut remote, DT).unwrap();
            let (cargo, pair) = mixed.split_at(factory.len());
            same_motion(cargo, &factory);
            same_motion(pair, &remote);
            for (b, &origin) in cargo.iter().zip(&origins) {
                assert_eq!(b.center(), origin + velocity * DT * tick as f64);
                assert_eq!(b.linear, velocity);
                if !b.prescribed && tick <= HZ / 2 {
                    assert_eq!(
                        b.sleeping,
                        velocity != DVec3::ZERO,
                        "tick={tick} id={}",
                        b.id
                    );
                }
            }
            let target = if tick < 4 { 0. } else { 40. };
            assert!((pair[1].linear.x - target).abs() < 1e-10);
        }
        assert!(factory[1..].iter().all(|b| b.sleeping));
    }
}

#[test]
fn changed_support_or_external_impulse_wakes_the_affected_cargo_immediately() {
    #[derive(Clone, Copy, Debug)]
    enum Change {
        Cut,
        Shift,
        Descend,
        Launch,
    }
    use Change::*;
    for change in [Cut, Shift, Descend, Launch] {
        let mut bodies = stacks(&[-2., 2.]);
        let mut replay = Replay::settled(&mut bodies);
        match change {
            Cut => bodies[0].colliders = planks(-4.),
            Shift => bodies[0].pose.translation.x += 5.,
            Descend => bodies[0].linear.z = -2.,
            Launch => bodies[2].linear.z += 2.,
        }
        for tick in 1..=4 {
            replay.step(&mut bodies);
            for b in bodies.iter().filter(|b| !b.prescribed) {
                let moving = match change {
                    Cut | Shift => b.id <= 2,
                    Descend => true,
                    Launch => b.id == 2,
                };
                let awake = moving || (matches!(change, Launch) && b.id == 1);
                assert_eq!(b.sleeping, !awake, "{change:?} id={}", b.id);
                let initial = if matches!(change, Launch) && b.id == 2 {
                    2.
                } else {
                    0.
                };
                let vz = if moving {
                    initial - G * DT * tick as f64
                } else {
                    0.
                };
                assert!((b.linear.z - vz).abs() < 1e-12, "{change:?} id={}", b.id);
            }
            bodies.rotate_right(2);
        }
    }
}

fn projectile_scene() -> (Replay, Vec<Body>) {
    let mut bodies = stacks(&[-1., 0.25, 4.]);
    bodies.retain(|b| !matches!(b.id, 2 | 4));
    let replay = Replay::settled(&mut bodies);
    let mut projectile = block(7, DVec3::new(-2.25, 0., 0.5), DVec3::ONE, 1.);
    projectile.gravity = DVec3::ZERO;
    projectile.linear.x = 80.;
    bodies.insert(0, projectile);
    (replay, bodies)
}

#[test]
fn inserted_projectile_reaches_two_sleeping_targets_in_one_tick() {
    let (mut replay, mut bodies) = projectile_scene();
    let initial = bodies.clone();
    let log = replay.step(&mut bodies);
    let first = contacts(&log, 7, 1).next().unwrap().time;
    let second = contacts(&log, 1, 3).next().unwrap();
    assert!((first - 0.25 / 80.).abs() < 1e-9);
    let first_j: f64 = contacts(&log, 7, 1)
        .filter(|c| c.time == first)
        .map(|c| c.normal_impulse)
        .sum();
    assert!((first_j - 40.).abs() < 1e-9);
    assert!(first < second.time && second.time < DT);
    assert_eq!(impulse(&log, 7, 3), 0.);

    // 子步重力在两击之间引入地面摩擦与转动。沿第二击的接触法向独立投影两只单位箱。
    let before = log
        .substeps
        .iter()
        .rev()
        .find(|s| s.time < second.time)
        .unwrap();
    let separation = |t: f64| {
        let support = |id, n: DVec3| {
            let b = before.after.iter().find(|b| b.id == id).unwrap();
            let dt = t - before.time;
            let q = DQuat::from_scaled_axis(b.angular * dt) * b.pose.rotation;
            (b.center + b.linear * dt).dot(n) + 0.5 * (q.conjugate() * n).abs().element_sum()
        };
        -support(second.first, second.normal) - support(second.second, -second.normal)
    };
    assert!(separation(second.time - 1e-9) > 0.);
    assert!(separation(second.time + 1e-9) < 0.);
    assert!(
        contacts(&log, 0, 1)
            .any(|c| c.time > first && c.time < second.time && c.friction_impulse.x < 0.)
    );
    for (start, end) in initial.iter().zip(&bodies).filter(|(b, _)| !b.prescribed) {
        let mut j = start.gravity * (DT * start.mass.kg);
        for row in log.substeps.iter().flat_map(|s| &s.rows) {
            let c = row.net;
            let impulse = c.normal * c.normal_impulse + c.friction_impulse;
            if start.id == c.first {
                j -= impulse;
            }
            if start.id == c.second {
                j += impulse;
            }
        }
        assert!(j.distance((end.linear - start.linear) * start.mass.kg) < 1e-10);
        if matches!(end.id, 5 | 6) {
            assert!(end.sleeping && end.linear == DVec3::ZERO);
        } else {
            assert!(!end.sleeping && end.linear.x > 0.);
        }
    }
}

#[test]
fn projectile_and_two_targets_preserve_the_analytic_solution_without_floor_friction() {
    let (mut replay, mut bodies) = projectile_scene();
    for body in &mut bodies {
        if matches!(body.id, 1 | 3) {
            body.gravity = DVec3::ZERO;
        }
    }
    let log = replay.step(&mut bodies);
    for (a, b, time, j) in [(7, 1, 0.25 / 80., 160. / 3.), (1, 3, 0.75 / 80., 80. / 3.)] {
        let hit = contacts(&log, a, b).next().unwrap();
        assert!((hit.time - time).abs() < 1e-9, "{hit:?}");
        assert!((impulse(&log, a, b) - j).abs() < 1e-9);
    }
    assert_eq!(impulse(&log, 7, 3), 0.);
    for b in &bodies {
        match b.id {
            7 | 1 | 3 => assert!(!b.sleeping && (b.linear.x - 80. / 3.).abs() < 1e-10),
            5 | 6 => assert!(b.sleeping && b.linear == DVec3::ZERO),
            _ => (),
        }
    }
}

#[test]
fn a_bridge_joins_sleeping_stacks_and_unloads_both_when_removed() {
    let mut bodies = stacks(&[-2., 2., 5.]);
    let mut replay = Replay::settled(&mut bodies);
    bodies.push(block(7, 2.25 * DVec3::Z, DVec3::new(5., 1., 0.5), 2.));
    for tick in 0..4 {
        if tick == 2 {
            bodies.pop();
        }
        let log = replay.step(&mut bodies);
        let weight = G * DT;
        let mut total = 0.;
        for bottom in [1, 3, 5] {
            let carried = impulse(&log, bottom + 1, 7);
            assert_eq!(carried > 0., tick < 2 && bottom != 5);
            assert!((impulse(&log, 0, bottom) - 2. * weight - carried).abs() < 1e-10);
            total += carried;
        }
        let expected = if tick < 2 { 2. * weight } else { 0. };
        assert!((total - expected).abs() < 1e-10);
    }
}

#[test]
fn releasing_the_deck_couples_both_sleeping_stacks_through_one_ship_mass() {
    let mut bodies = stacks(&[-2., 2.]);
    let mut broad = Replay::settled(&mut bodies).live;
    bodies[0].prescribed = false;
    let mut released = cold_start(&bodies);
    let mut independent = BroadPhase::default();
    for tick in 1..=4 {
        independent.step(&mut released, DT).unwrap();
        broad.step(&mut bodies, DT).unwrap();
        same_motion(&bodies, &released);
        // 只有四只 1 kg 箱子受重力，另有 4 kg 船体共享同一竖直速度。
        let expected = -0.5 * G * DT * tick as f64 * DVec3::Z;
        for b in &bodies {
            assert!(!b.sleeping);
            assert!(
                b.linear.distance(expected) < 1e-10,
                "id={} v={}",
                b.id,
                b.linear
            );
            assert!(b.angular.length() < 1e-10);
        }
    }
}

fn volley(count: usize, spacing: f64) -> Vec<Body> {
    let mut bodies = stacks(&[-4., -2., 2., 4.]);
    for lane in 0..count {
        let gap = 0.05 + 0.04 * (lane % 3) as f64;
        for (i, x) in [-1. - gap, 0., spacing].into_iter().enumerate() {
            let start = DVec3::new(x, 8. * (lane + 1) as f64, 0.);
            let mut b = block(bodies.len() as u64, start, DVec3::ONE, 1.);
            b.gravity = DVec3::ZERO;
            if i == 0 {
                b.mass = Mass::cuboid(-0.5 * DVec3::ONE, 0.5 * DVec3::ONE, 4.);
                b.linear.x = 80.;
            }
            bodies.push(b);
        }
    }
    bodies
}

#[test]
fn independent_impacts_match_the_common_clock_including_simultaneous_limits() {
    for reversed in [false, true] {
        let mut bodies = volley(12, 1.15);
        if reversed {
            bodies.reverse();
        }
        let mut audited = bodies.clone();
        let mut live = BroadPhase::default();
        let mut common = BroadPhase::default();
        for tick in 0..4 {
            live.step(&mut bodies, DT).unwrap();
            let log = common.step_with_audit(&mut audited, DT).unwrap();
            same_motion(&bodies, &audited);
            assert_eq!(live.step_stats().sweep_queries + 1, log.substeps.len());
            if tick == 0 {
                for lane in 0..12 {
                    let first = 9 + 3 * lane;
                    let hit = contacts(&log, first, first + 1).next().unwrap();
                    let next = contacts(&log, first + 1, first + 2).next().unwrap();
                    assert!(0. < hit.time && hit.time < next.time && next.time < DT);
                }
            }
        }
    }
}

#[test]
fn impact_exiting_the_original_sweep_joins_a_previously_unreachable_third_body() {
    let mut bodies = volley(2, 1.75);
    let mut live = BroadPhase::default();
    assert!(live.pairs(&bodies, DT).iter().all(|p| p.b != 11));
    let mut control = bodies.clone();
    let log = BroadPhase::default()
        .step_with_audit(&mut control, DT)
        .unwrap();
    live.step(&mut bodies, DT).unwrap();
    assert_eq!(live.island_stats().retries, 0);
    assert_eq!(live.island_stats().groups, 4);
    same_motion(&bodies, &control);
    let second = contacts(&log, 10, 11).next().unwrap();
    assert!(0. < second.time && second.time < DT);
    assert!((bodies[11].linear.x - 320. / 6.).abs() < 1e-8);
}

#[test]
fn isolated_fast_impacts_include_distant_prescribed_stops_without_a_global_retry() {
    for speed in [0., -4.] {
        let mut bodies = volley(2, 1.75);
        let (lanes, rest) = bodies[9..].as_chunks_mut::<3>();
        assert!(rest.is_empty());
        for [_, _, stop] in lanes {
            stop.prescribed = true;
            stop.linear.x = speed;
        }
        let mut replay = Replay::default();
        let log = replay.step(&mut bodies);
        for id in [9, 12] {
            let first = contacts(&log, id, id + 1).next().unwrap().time;
            let second = contacts(&log, id + 1, id + 2).next().unwrap().time;
            assert!(0. < first && first < second && second < DT);
            for b in &bodies[id as usize..id as usize + 3] {
                assert!(b.linear.distance(speed * DVec3::X) < 1e-8);
            }
        }
        let stats = replay.live.island_stats();
        assert_eq!(
            replay.live.step_stats().sweep_queries + 1,
            log.substeps.len()
        );
        assert_eq!((stats.groups, stats.retries), (4, 0));
    }
}

#[test]
fn local_time_only_visits_the_impacted_lanes() {
    let mut bodies = volley(6, 1.15);
    for b in &mut bodies[9..] {
        if b.linear.x != 0. {
            b.linear.x = 8.;
        }
    }
    let mut live = BroadPhase::default();
    let mut control = bodies.clone();
    let audit = BroadPhase::default()
        .step_with_audit(&mut control, DT)
        .unwrap();
    live.step(&mut bodies, DT).unwrap();
    same_motion(&bodies, &control);
    let stats = live.island_stats();
    assert_eq!(stats.retries, 0);
    assert_eq!(stats.groups, 6);
    assert_eq!(live.step_stats().sweep_queries + 1, audit.substeps.len());
    assert!(stats.local_body_steps < (audit.substeps.len() - 2) * bodies.len());
}

#[test]
fn small_batches_of_simple_impacts_avoid_worker_dispatch() {
    use bootstarp_tasks::{TaskLimits, TaskScheduler};
    let pool = TaskScheduler::new(TaskLimits {
        workers: 4,
        ..TaskLimits::default()
    })
    .unwrap();
    for count in [16, 128] {
        let mut floor = block(0, -0.5 * DVec3::Z, DVec3::new(512., 4., 1.), 1.);
        floor.prescribed = true;
        floor.gravity = DVec3::ZERO;
        let mut bodies = vec![floor];
        for i in 0..count {
            let center = DVec3::new(3. * (i as f64 - count as f64 / 2.), 0., 0.525);
            let mut b = block(1 + i as u64, center, DVec3::ONE, 1.);
            b.linear.z = -3.;
            bodies.push(b);
        }
        let mut reference = bodies.clone();
        let audit = BroadPhase::default()
            .step_with_audit(&mut reference, DT)
            .unwrap();
        let mut live = BroadPhase::default();
        live.set_executor(Some(pool.executor()));
        live.step(&mut bodies, DT).unwrap();
        same_motion(&bodies, &reference);
        for b in &bodies[1..] {
            assert!((impulse(&audit, 0, b.id) - (3. + G * DT)).abs() < 1e-8);
        }
        let stats = live.island_stats();
        assert_eq!((stats.groups, stats.retries), (count, 0));
        assert_eq!(stats.tasks > 0, count == 128, "{stats:?}");
    }
}

#[test]
fn parallel_islands_commit_in_order_or_retry_from_the_shared_boundary() {
    use bootstarp_tasks::{TaskLimits, TaskScheduler};
    let mut initial = volley(18, 1.15);
    for b in &mut initial[9..] {
        if b.linear.x != 0. {
            b.linear.x = 8.;
        }
    }
    for (workers, capacity, closed) in
        [(2, 32, false), (4, 32, false), (2, 1, false), (2, 32, true)]
    {
        let scheduler = TaskScheduler::new(TaskLimits {
            workers,
            outstanding: capacity,
            background_workers: 0,
            background_outstanding: 0,
        })
        .unwrap();
        let mut live = BroadPhase::default();
        live.set_executor(Some(scheduler.executor()));
        let _runtime = (!closed).then_some(scheduler);
        let mut actual = initial.clone();
        let mut expected = initial.clone();
        let mut control = BroadPhase::default();
        for tick in 0..6 {
            control.step_with_audit(&mut expected, DT).unwrap();
            live.step(&mut actual, DT).unwrap();
            same_motion(&actual, &expected);
            if tick == 0 {
                let work = live.island_stats();
                if capacity == 1 || closed {
                    assert_eq!((work.groups, work.retries, work.tasks), (18, 1, 0));
                } else {
                    assert_eq!((work.groups, work.retries), (18, 0));
                    assert!(work.tasks >= 2 && work.tasks <= 3 * workers, "{work:?}");
                }
            }
        }
    }
}

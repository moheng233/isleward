use super::super::super::geometry_tests::{IDLE, disk, rotor};
use super::super::{BroadPhase, Drive, Ship, SmallSteps, advance_mixed};
use super::*;
use crate::{Body, Collider, Mass, Pose, solver::audit::Motion};
use std::sync::Arc;

mod balance;
mod remote;

const H: f64 = DT / 4.;
const X: DVec3 = DVec3::X;
const Y: DVec3 = DVec3::Y;
const Z: DVec3 = DVec3::Z;
const ZERO: DVec3 = DVec3::ZERO;
const SPEED: f64 = 80.;
const CARRIER: DVec3 = DVec3::new(0., 4., 0.);

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1e-8,
        "{actual:e} vs {expected:e}"
    );
}

fn same(a: DVec3, b: DVec3) {
    assert!(a.distance(b) <= 1e-8, "{a:?} vs {b:?}");
}

fn energy(axis: &Axis) -> [f64; 4] {
    [axis.impulse, axis.consumed, axis.loss, axis.braking]
}

#[derive(Debug)]
struct Sample {
    phase: Phase,
    time: f64,
    drift: f64,
    selected: bool,
    limit: Option<Limit>,
    motor: f64,
    bearing: Load,
    second: Option<(bool, Load)>,
    root: Load,
    impulses: Vec<ContactDiagnostic>,
}

struct Probe {
    driver: Driver<Arc<[Collider]>>,
    controls: Vec<(f64, f64)>,
    passes: Vec<Sample>,
}

impl r::PhysicsHooks for Probe {
    fn exclusion(&self, pair: [usize; 2]) -> Option<Exclusion> {
        self.driver.exclusion(pair)
    }
}

impl JointDriver for Probe {
    fn mount_filter(&self, slot: usize) -> Option<MountFilter> {
        self.driver.mount_filter(slot)
    }

    fn prepare(
        &mut self,
        world: &mut r::State,
        handles: &[r::RigidBodyHandle],
    ) -> Result<(), String> {
        self.driver.prepare(world, handles)
    }

    fn before_step(&mut self, world: &mut r::State, dt: f64) {
        self.controls.push((self.driver.drive_time, dt));
        self.driver.before_step(world, dt);
    }

    fn before_impact(&mut self, world: &r::State, time: f64) {
        self.driver.before_impact(world, time);
    }

    fn after_pass(&mut self, world: &r::State, pass: &SolvedPass, impulses: &[ContactDiagnostic]) {
        let axis = &self.driver.axes[0];
        let selected = pass.solved_joint(axis.handle);
        let totals = energy(axis);
        let limits = self.driver.limits.len();
        let control = self.driver.drive_time;
        self.driver.after_pass(world, pass, impulses);
        let axis = &self.driver.axes[0];
        if pass.phase == Phase::Impact {
            assert_eq!(pass.window.external_dt, 0.);
            assert_eq!(self.driver.drive_time, control);
            assert_eq!(energy(axis), totals);
        } else {
            assert_eq!((pass.window.time, pass.window.external_dt), (control, H));
        }
        if !selected {
            assert_eq!(energy(axis), totals);
            assert_eq!(self.driver.limits.len(), limits);
        }
        let motor = if selected && pass.phase == Phase::Kick {
            let joint = &world.impulse_joints.get(axis.handle).unwrap().data;
            -joint.motor(AXIS).map_or(0., |m| m.impulse)
        } else {
            0.
        };
        assert!(self.driver.limits.len() <= limits + 1);
        assert!(impulses.iter().all(|c| c.time == pass.window.time));
        self.passes.push(Sample {
            phase: pass.phase,
            time: pass.window.time,
            drift: pass.window.drift_dt,
            selected,
            limit: self.driver.limits.get(limits).copied(),
            motor,
            bearing: axis.bearing,
            second: self
                .driver
                .axes
                .get(1)
                .map(|a| (pass.solved_joint(a.handle), a.bearing)),
            root: self.driver.parts[0].on_root,
            impulses: impulses.to_vec(),
        });
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Target {
    Disk,
    Remote,
    Held,
    Stop,
}

fn assembly(target: Target, speed: f64) -> Ship {
    let far = Collider::cuboid(disk().min + 10. * X, disk().max + 10. * X);
    let (pivot, axis) = match target {
        Target::Disk | Target::Remote => (ZERO, Z),
        Target::Held | Target::Stop => (X, Y),
    };
    let mut model: Ship = rotor([far].into(), [disk()].into(), pivot, axis, speed);
    let mut hull = model.hull().clone();
    hull.linear = CARRIER;
    if target == Target::Stop {
        model.rig.nodes[0].joint.mount.limits = Some([0., 1.]);
    }
    let stamp = model.stamp();
    let mut ship =
        Ship::mounted(hull, model.rig, stamp, &[(2, State { speed, angle: 0. })]).unwrap();
    ship.begin(stamp).unwrap();
    ship.set_gravity(2, -9.81 * Z).unwrap();
    ship
}

fn brick(id: u64, x: f64, t: f64) -> Body {
    let half = DVec3::splat(0.125);
    Body {
        id,
        pose: Pose {
            translation: x * X + (0.25 + SPEED * t) * Z,
            ..Pose::IDENTITY
        },
        mass: Mass::cuboid(-half, half, 1.),
        linear: CARRIER - SPEED * Z,
        angular: ZERO,
        gravity: ZERO,
        colliders: [Collider::cuboid(-half, half)].into(),
        prescribed: false,
        sleeping: false,
    }
}

fn point_speed(state: Motion, point: DVec3) -> DVec3 {
    state.linear + state.angular.cross(point - state.center)
}

fn run(target: Target, speed: f64, drive: Drive, times: &[f64]) -> GroupStep {
    let remote = matches!(target, Target::Remote | Target::Held);
    let mut ship = assembly(target, speed);
    let mut bodies = vec![ship.hull().clone(), ship.members()[0].clone()];
    for (i, &time) in times.iter().enumerate() {
        let x = if i == 0 { -0.5 } else { 0.5 };
        bodies.push(brick(3 + i as u64, if remote { x + 10. } else { x }, time));
    }
    let mut loose = bodies[2..].to_vec();
    let mut driver = Driver::new();
    for (i, body) in bodies.iter().enumerate() {
        driver
            .add_body(body, if i < 2 { 0 } else { i }, None)
            .unwrap();
    }
    let cmd = Command {
        drive,
        ..ship.commands[0]
    };
    driver.add_joint(&ship.rig.nodes[0], cmd, 0);
    let mut probe = Probe {
        driver,
        controls: vec![],
        passes: vec![],
    };
    let mut solver = SmallSteps::default();
    let audit = solver
        .step_jointed_audit(&mut BroadPhase::default(), &mut bodies, DT, &mut probe)
        .unwrap();
    let step = probe
        .driver
        .finish(&bodies, solver.impulses().to_vec(), 2)
        .unwrap();
    let (plain, _) = advance_mixed(
        std::slice::from_mut(&mut ship),
        &[(2, drive)],
        &mut loose,
        &mut BroadPhase::default(),
        false,
    )
    .unwrap();
    for (a, b) in bodies.iter().zip(
        std::iter::once(ship.hull())
            .chain(ship.members())
            .chain(&loose),
    ) {
        assert_eq!((a.pose, a.linear, a.angular), (b.pose, b.linear, b.angular));
    }
    assert_eq!(step.contacts, plain.contacts);
    assert_eq!(step.impact_j, plain.impact_j);
    let (a, b) = (&step.axes[0], &plain.axes[0]);
    assert_eq!(a.state, b.state);
    assert_eq!(
        (a.motor_impulse, a.loss_j, a.consumed_j, a.braking_j),
        (b.motor_impulse, b.loss_j, b.consumed_j, b.braking_j)
    );
    assert_eq!(
        (a.bearing.linear, a.bearing.angular),
        (b.bearing.linear, b.bearing.angular)
    );
    assert_eq!(probe.controls, [(0., H), (H, H), (2. * H, H), (3. * H, H)]);
    assert_eq!(
        probe
            .passes
            .iter()
            .filter(|p| p.phase == Phase::Kick)
            .count(),
        4
    );
    close(probe.passes.iter().map(|s| s.drift).sum(), DT);
    close(a.motor_impulse, probe.passes.iter().map(|s| s.motor).sum());
    close(
        a.loss_j,
        probe
            .passes
            .iter()
            .map(|s| 0.001 * (s.motor / H).powi(2) * H)
            .sum(),
    );
    let mut work = 0.;
    for sample in &probe.passes {
        let s = audit
            .substeps
            .iter()
            .find(|s| s.time == sample.time)
            .unwrap();
        let (before, solved) = match (&s.impact, sample.phase) {
            (Some(hit), Phase::Impact) => (&hit.before, &hit.solved),
            (Some(hit), Phase::Kick) => (&hit.solved, &s.solved),
            _ => (&s.incoming, &s.solved),
        };
        for c in &sample.impulses {
            let relative = |state: &[Motion]| {
                let point = |id| point_speed(state[id as usize - 1], c.point);
                point(c.first) - point(c.second)
            };
            let impulse = c.normal * c.normal_impulse + c.friction_impulse;
            work += (0.5 * impulse.dot(relative(before) + relative(solved))).max(0.);
        }
        if let Some(limit) = sample.limit {
            assert_eq!(target, Target::Stop);
            assert_eq!((limit.id, limit.time), (2, sample.time));
            let speed = |state: &[Motion]| state[1].angular.y - state[0].angular.y;
            work += (-limit.impulse * (speed(before) + speed(solved)) * 0.5).max(0.);
        }
    }
    close(step.impact_j, work);
    for (i, &t) in times.iter().enumerate() {
        let id = i as u64 + 3;
        let hit = probe
            .passes
            .iter()
            .find(|s| s.impulses.iter().any(|c| c.first == id || c.second == id))
            .unwrap();
        assert!(
            (hit.time - t).abs() <= 1e-8 / SPEED + 1e-13,
            "{hit:?}, expected {t}"
        );
        assert_eq!((hit.phase, hit.selected), (Phase::Impact, !remote));
        if t == 0. || t == H {
            assert_eq!(hit.drift, 0.);
            assert!(
                audit
                    .substeps
                    .iter()
                    .any(|s| s.time == t && s.impact.is_some())
            );
        }
        let mut net = ZERO;
        for c in &step.contacts {
            assert!(c.first < 3 && c.second >= 3);
            if c.second == id {
                net += c.normal * c.normal_impulse + c.friction_impulse;
            }
        }
        same(net, loose[i].linear - (CARRIER - SPEED * Z));
    }
    eprintln!(
        "drive {target:?} times={times:?} controls={:?} passes={:?} J={} used={} loss={} braking={} bearing={:?} impact={}",
        probe.controls,
        probe
            .passes
            .iter()
            .map(|s| (s.phase, s.time, s.selected))
            .collect::<Vec<_>>(),
        a.motor_impulse,
        a.consumed_j,
        a.loss_j,
        a.braking_j,
        a.bearing,
        step.impact_j
    );
    step
}

#[test]
fn locked_reactions_use_the_instantaneous_lever_at_start_inside_and_at_the_boundary() {
    for times in [&[0.][..], &[H * 0.5], &[H], &[0.001, 0.003]] {
        let result = run(Target::Disk, 0., IDLE, times);
        let a = &result.axes[0];
        let mut force = ZERO;
        let mut bearing = ZERO;
        let mut root = ZERO;
        for c in &result.contacts {
            let j = -(c.normal * c.normal_impulse + c.friction_impulse);
            force += j;
            bearing += (c.point - c.time * CARRIER).cross(j);
            root += (c.point - DT * CARRIER).cross(j);
        }
        same(result.roots[0].external.linear, force);
        same(result.roots[0].external.angular, root);
        let expected = force - 6. * (DT * 9.81 * Z + a.member.linear - CARRIER);
        same(a.bearing.linear, expected);
        same(result.roots[0].on_root.linear, expected);
        same(
            a.bearing.angular,
            bearing - a.member.mass.inertia * a.member.angular,
        );
        assert_eq!(
            (a.motor_impulse, a.loss_j, a.consumed_j, a.braking_j),
            (0., 0., 0., 0.)
        );
    }
}

#[test]
fn two_remote_hits_share_no_drive_budget_or_braking_with_the_local_axis() {
    for (speed, target, available, impulse, brake) in [
        (0., 5., 20., 2., 0.),
        (0., -5., 20., -2., 0.),
        (2., -5., 20., -2., 3.5),
        (-2., 5., 20., 2., 3.5),
        (2., -5., 0., 0., 0.),
    ] {
        let drive = Drive {
            target_speed: target,
            available_j: available,
        };
        let quiet = run(Target::Remote, speed, drive, &[]);
        let busy = run(Target::Remote, speed, drive, &[0.001, 0.003]);
        let (a, b) = (&quiet.axes[0], &busy.axes[0]);
        assert_eq!(a.state, b.state);
        assert_eq!(
            (a.motor_impulse, a.consumed_j, a.loss_j, a.braking_j),
            (b.motor_impulse, b.consumed_j, b.loss_j, b.braking_j)
        );
        same(a.bearing.linear, b.bearing.linear);
        same(a.bearing.angular, b.bearing.angular);
        close(b.motor_impulse, impulse);
        close(b.state.speed, speed + impulse / 4.);
        close(b.loss_j, if available == 0. { 0. } else { 0.24 });
        close(b.braking_j, brake);
        close(
            b.consumed_j,
            b.loss_j + (2. * (b.state.speed.powi(2) - speed.powi(2))).max(0.),
        );
    }
}

#[test]
fn powered_axis_uses_each_command_once_through_two_local_impacts() {
    let drive = Drive {
        target_speed: 5.,
        available_j: 20.,
    };
    for times in [[0., 0.003], [0.001, 0.003]] {
        let step = run(Target::Disk, 0.5, drive, &times);
        let a = &step.axes[0];
        close(a.motor_impulse, 120. * DT);
        close(a.loss_j, 120_f64.powi(2) * 0.001 * DT);
        assert!(a.consumed_j > a.loss_j && a.consumed_j <= drive.available_j);
    }
}

#[test]
fn holding_and_passive_stops_keep_their_distinct_loads() {
    let drive = Drive {
        target_speed: 0.,
        available_j: 20.,
    };
    let quiet = run(Target::Held, 0., drive, &[]);
    let busy = run(Target::Held, 0., drive, &[0.001, 0.003]);
    let (a, b) = (&quiet.axes[0], &busy.axes[0]);
    assert!(a.motor_impulse > 0. && a.loss_j > 0.);
    assert_eq!(
        (a.motor_impulse, a.consumed_j, a.loss_j),
        (b.motor_impulse, b.consumed_j, b.loss_j)
    );
    let stop = run(Target::Stop, 0., IDLE, &[H * 0.5]);
    assert!(
        stop.limits.iter().any(|l| l.id == 2
            && (l.time - H * 0.5).abs() <= 1e-8 / SPEED + 1e-13
            && l.impulse > 0.)
    );
    assert_eq!(stop.axes[0].motor_impulse, 0.);
    assert_eq!(stop.axes[0].consumed_j, 0.);
}

fn locked_ledger(gravity: DVec3, speed: f64, times: &[f64]) -> Vec<Sample> {
    let mut ship = assembly(Target::Disk, 0.);
    ship.set_gravity(2, gravity).unwrap();
    let mut bodies = vec![ship.hull().clone(), ship.members()[0].clone()];
    for (i, &time) in times.iter().enumerate() {
        let mut body = brick(i as u64 + 3, i as f64 - 0.5, time);
        body.linear = CARRIER - speed * Z;
        body.pose.translation.z = 0.25 + speed * time;
        bodies.push(body);
    }
    let mut loose = bodies[2..].to_vec();
    let mut driver = Driver::new();
    for (i, body) in bodies.iter().enumerate() {
        driver
            .add_body(body, if i < 2 { 0 } else { i }, None)
            .unwrap();
    }
    driver.add_joint(
        &ship.rig.nodes[0],
        Command {
            drive: IDLE,
            ..ship.commands[0]
        },
        0,
    );
    let mut probe = Probe {
        driver,
        controls: vec![],
        passes: vec![],
    };
    let mut solver = SmallSteps::default();
    let audit = solver
        .step_jointed_audit(&mut BroadPhase::default(), &mut bodies, DT, &mut probe)
        .unwrap();
    let step = probe
        .driver
        .finish(&bodies, solver.impulses().to_vec(), 2)
        .unwrap();
    let (plain, _) = advance_mixed(
        std::slice::from_mut(&mut ship),
        &[(2, IDLE)],
        &mut loose,
        &mut BroadPhase::default(),
        false,
    )
    .unwrap();
    assert_eq!(step.contacts, plain.contacts);
    assert_eq!(step.impact_j, plain.impact_j);
    for (body, control) in bodies.iter().zip(
        std::iter::once(ship.hull())
            .chain(ship.members())
            .chain(&loose),
    ) {
        assert_eq!(
            (body.pose, body.linear, body.angular),
            (control.pose, control.linear, control.angular)
        );
    }
    assert_eq!(probe.controls, [(0., H), (H, H), (2. * H, H), (3. * H, H)]);
    assert_eq!(energy(&probe.driver.axes[0]), [0.; 4]);
    let mut previous = Load::ZERO;
    let mut root = ZERO;
    let mut external = ZERO;
    let mut box_totals = vec![ZERO; times.len()];
    for p in &probe.passes {
        let i = audit
            .substeps
            .iter()
            .position(|s| s.time == p.time)
            .unwrap();
        let s = &audit.substeps[i];
        if p.phase == Phase::Impact && p.drift == 0. {
            let hit = s.impact.as_ref().unwrap();
            assert_eq!(s.external_dt, H);
            assert_eq!(hit.rows.start, 0);
            assert!(!hit.rows.is_empty());
        }
        let (before, solved) = match (&s.impact, p.phase) {
            (Some(hit), Phase::Impact) => (&hit.before, &hit.solved),
            (Some(hit), Phase::Kick) => (&hit.solved, &s.solved),
            _ => (&s.incoming, &s.solved),
        };
        let pivot = CARRIER * p.time;
        let dt = if p.phase == Phase::Kick { H } else { 0. };
        let mut j = ZERO;
        let mut torque = ZERO;
        for (i, total) in box_totals.iter_mut().enumerate() {
            let (a, b) = (before[i + 2], solved[i + 2]);
            let impulse = a.linear - b.linear;
            *total += impulse;
            j += impulse;
            torque += (a.center - pivot).cross(impulse) + (a.angular - b.angular) / 96.;
        }
        let (mut observed, mut moment) = (ZERO, ZERO);
        for c in &p.impulses {
            assert_eq!(c.first, 2);
            let impulse = -(c.normal * c.normal_impulse + c.friction_impulse);
            observed += impulse;
            moment += (c.point - pivot).cross(impulse);
        }
        let dv = solved[1].linear - before[1].linear;
        let dw = solved[1].angular - before[1].angular;
        let passive = 6. * (gravity * dt - dv);
        let disk_spin = |q: DQuat, w: DVec3| {
            let n = q * Z;
            (65. * w + 63. * n * n.dot(w)) / 32.
        };
        let end = if p.drift == 0. {
            before[1].pose.rotation
        } else {
            audit.substeps[i + 1].incoming[1].pose.rotation
        };
        let spin = disk_spin(end, solved[1].angular)
            - disk_spin(before[1].pose.rotation, before[1].angular);
        let expected = j + passive;
        let expected_moment = torque + (before[1].center - pivot).cross(passive) - spin;
        let actual = p.bearing.linear - previous.linear;
        let actual_moment = p.bearing.angular - previous.angular;
        eprintln!(
            "ledger {:?} t={:.17e} drift={:.17e} rows={} box_J={j:?} box_L={torque:?} dv={dv:?} dw={dw:?} axis_J={actual:?} axis_L={actual_moment:?} residual={:?}/{:?}",
            p.phase,
            p.time,
            p.drift,
            p.impulses.len(),
            actual - expected,
            actual_moment - expected_moment
        );
        same(observed, j);
        same(moment, torque);
        same(actual, expected);
        same(actual_moment, expected_moment);
        previous = p.bearing;
        let shift = pivot - DT * CARRIER;
        root += expected_moment + shift.cross(expected);
        external += torque + shift.cross(j);
    }
    eprintln!(
        "ledger end boxes={box_totals:?} axis={previous:?} root={:?} external={:?} impact={}",
        step.roots[0].on_root, step.roots[0].external, step.impact_j
    );
    same(step.roots[0].on_root.angular, root);
    same(step.roots[0].on_root.linear, previous.linear);
    same(step.roots[0].external.angular, external);
    same(
        step.roots[0].external.linear,
        box_totals.iter().copied().sum(),
    );
    for (i, (j, &at)) in box_totals.into_iter().zip(times).enumerate() {
        let hit = probe
            .passes
            .iter()
            .find(|s| s.impulses.iter().any(|c| c.second == i as u64 + 3))
            .unwrap();
        assert_eq!((hit.phase, hit.selected), (Phase::Impact, true));
        assert!((hit.time - at).abs() <= 1e-8 / speed + 1e-13);
        same(j, -speed * Z);
    }
    probe.passes
}

#[test]
fn locked_gravity_double_hit_closes_each_stage_on_the_moving_pivot() {
    let stages = locked_ledger(-9.81 * Z, SPEED, &[0.001, 0.003]);
    let end = stages.last().unwrap();
    same(end.bearing.linear, -160.981 * Z);
    same(end.bearing.angular, ZERO);
}

#[test]
fn locked_zero_gravity_exact_boundary_impacts_before_the_second_kick() {
    let stages = locked_ledger(ZERO, 60., &[H]);
    assert_eq!(
        (stages[0].phase, stages[0].time, stages[0].drift),
        (Phase::Kick, 0., H)
    );
    assert!(stages[0].impulses.is_empty());
    assert_eq!(
        (stages[1].phase, stages[1].time, stages[1].drift),
        (Phase::Impact, H, 0.)
    );
    assert_eq!((stages[2].phase, stages[2].time), (Phase::Kick, H));
    let end = stages.last().unwrap();
    same(end.bearing.linear, -60. * Z);
    same(end.bearing.angular, -30. * Y);
}

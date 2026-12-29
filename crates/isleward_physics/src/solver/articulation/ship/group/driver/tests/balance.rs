use super::*;
use crate::solver::{
    articulation::{Articulation, ship::Phase as ShipPhase},
    audit::StepAudit,
};

struct Tick {
    passes: Vec<Sample>,
    audit: StepAudit,
    step: GroupStep,
}

impl Tick {
    fn velocities(&self, p: &Sample) -> (&[Motion], &[Motion]) {
        let s = self
            .audit
            .substeps
            .iter()
            .find(|s| s.time == p.time)
            .unwrap();
        if p.phase == Phase::Impact
            && let Some(hit) = &s.impact
        {
            return (&hit.before, &hit.solved);
        }
        (&s.before, &s.solved)
    }
}

fn tick(ship: &mut Ship, loose: &mut [Body]) -> Tick {
    let ShipPhase::Ready { kicks, .. } = &ship.phase else {
        unreachable!()
    };
    let mut driver = Driver::new();
    let mut bodies = Vec::new();
    for (slot, body) in std::iter::once(ship.hull())
        .chain(ship.members())
        .enumerate()
    {
        driver.add_body(body, 0, kicks.get(slot)).unwrap();
        bodies.push(body.clone());
    }
    let attached = bodies.len();
    let mut drives = Vec::new();
    for (node, &cmd) in ship.rig.nodes.iter().zip(&ship.commands) {
        driver.add_joint(node, Command { drive: IDLE, ..cmd }, 0);
        drives.push((cmd.id, IDLE));
    }
    for body in loose.iter() {
        driver.add_body(body, bodies.len(), None).unwrap();
        bodies.push(body.clone());
    }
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
        .finish(&bodies, solver.impulses().to_vec(), attached)
        .unwrap();
    let (plain, _) = advance_mixed(
        std::slice::from_mut(ship),
        &drives,
        loose,
        &mut BroadPhase::default(),
        false,
    )
    .unwrap();
    assert_eq!(probe.controls, [(0., H), (H, H), (2. * H, H), (3. * H, H)]);
    assert_eq!(step.contacts, plain.contacts);
    assert_eq!(step.impact_j, plain.impact_j);
    for (a, b) in bodies.iter().zip(
        std::iter::once(ship.hull())
            .chain(ship.members())
            .chain(loose.iter()),
    ) {
        assert_eq!((a.pose, a.linear, a.angular), (b.pose, b.linear, b.angular));
    }
    for (i, a) in step.axes.iter().enumerate() {
        let b = &plain.axes[i];
        assert_eq!(a.state, b.state);
        assert_eq!(energy(&probe.driver.axes[i]), [0.; 4]);
        assert_eq!(
            (a.bearing.linear, a.bearing.angular),
            (b.bearing.linear, b.bearing.angular)
        );
    }
    let (a, b) = (&step.roots[0], &plain.roots[0]);
    assert_eq!(
        (a.on_root.linear, a.on_root.angular),
        (b.on_root.linear, b.on_root.angular)
    );
    assert_eq!(
        (a.external.linear, a.external.angular),
        (b.external.linear, b.external.angular)
    );
    Tick {
        passes: probe.passes,
        audit,
        step,
    }
}

fn check(load: Load, j: DVec3, l: DVec3) {
    same(load.linear, j);
    same(load.angular, l);
}

fn delta(next: Load, last: Load) -> Load {
    Load {
        linear: next.linear - last.linear,
        angular: next.angular - last.angular,
    }
}

fn disk_reaction(a: Motion, b: Motion, pivot: DVec3) -> (DVec3, DVec3) {
    assert_eq!(a.pose, b.pose);
    let n = a.pose.rotation * Z;
    let j = 6. * (a.linear - b.linear);
    let dw = a.angular - b.angular;
    let spin = (65. * dw + 63. * n * n.dot(dw)) / 32.;
    (j, spin + (a.center - pivot).cross(j))
}

fn oblique(loose: &mut [Body]) -> Tick {
    let base = assembly(Target::Remote, 0.);
    let hull = base.hull().clone();
    let speed = std::f64::consts::SQRT_2;
    let model = rotor(
        hull.colliders.clone(),
        base.members()[0].colliders.clone(),
        ZERO,
        (X + Z).normalize(),
        speed,
    );
    let mut ship = Ship::mounted(
        hull,
        model.rig,
        base.stamp(),
        &[(2, State { speed, angle: 0. })],
    )
    .unwrap();
    ship.begin(ship.stamp()).unwrap();
    ship.set_gravity(2, -9.81 * Z).unwrap();
    tick(&mut ship, loose)
}

#[test]
fn distant_impacts_leave_all_four_oblique_kicks_unchanged() {
    let quiet = oblique(&mut []);
    let hit = oblique(&mut [brick(3, 9.5, 0.001), brick(4, 10.5, 0.003)]);
    assert_eq!((quiet.passes.len(), hit.passes.len()), (4, 6));
    let mut kicks = quiet.passes.iter();
    let (mut last, mut reference) = (Load::ZERO, Load::ZERO);
    for p in &hit.passes {
        let change = delta(p.bearing, last);
        last = p.bearing;
        if p.phase == Phase::Impact {
            assert!(!p.selected);
            assert_eq!((change.linear, change.angular), (ZERO, ZERO));
            continue;
        }
        let q = kicks.next().unwrap();
        assert_eq!(
            (p.time, p.selected, q.phase, q.selected),
            (q.time, true, Phase::Kick, true)
        );
        let (a, b) = quiet.velocities(q);
        let (c, d) = hit.velocities(p);
        for (u, v) in [(a[1], c[1]), (b[1], d[1])] {
            same(u.center, v.center);
            same(u.linear, v.linear);
            same(u.angular, v.angular);
            same(u.pose.rotation * X, v.pose.rotation * X);
            same(u.pose.rotation * Z, v.pose.rotation * Z);
        }
        let (j, l) = disk_reaction(a[1], b[1], a[0].center);
        check(delta(q.bearing, reference), j, l);
        check(change, j, l);
        reference = q.bearing;
    }
    assert!(kicks.next().is_none());
    let (a, b) = (&quiet.step.axes[0], &hit.step.axes[0]);
    close(a.state.angle, b.state.angle);
    close(a.state.speed, b.state.speed);
    check(a.bearing, b.bearing.linear, b.bearing.angular);
}

#[test]
fn initial_remote_impact_carries_the_unselected_projection_exactly_once() {
    let mut direct = assembly(Target::Remote, 0.5);
    let mut projected = assembly(Target::Remote, 0.);
    projected
        .apply_kicks(&[(2, -Z, 192. / 65. * Y + 0.5 * Z)])
        .unwrap();
    same(projected.members()[0].linear, CARRIER);
    same(projected.members()[0].angular, 0.5 * Z);
    let mut boxes = [brick(3, 9.5, 0.)];
    let mut controls = boxes.clone();
    for i in 0..2 {
        let a = tick(&mut projected, &mut boxes);
        let b = tick(&mut direct, &mut controls);
        if i == 0 {
            let initial = &a.passes[0];
            assert_eq!(
                (initial.phase, initial.time, initial.drift, initial.selected),
                (Phase::Impact, 0., 0., false)
            );
            assert!(!initial.impulses.is_empty());
            assert_eq!((a.passes[1].phase, a.passes[1].time), (Phase::Kick, 0.));
            assert!(a.audit.substeps[0].impact.is_some());
        }
        let scale = if i == 0 { 1. } else { 0. };
        let j = -6. * scale * Z;
        let l = 6. * scale * Y;
        assert_eq!(a.passes.len(), b.passes.len());
        for (p, q) in a.passes.iter().zip(&b.passes) {
            assert_eq!((p.phase, p.time, p.selected), (q.phase, q.time, q.selected));
            check(delta(p.bearing, q.bearing), j, l);
            check(delta(p.root, q.root), j, l);
        }
        let (p, q) = (&a.step.roots[0], &b.step.roots[0]);
        let torque = l - (DT * CARRIER).cross(j);
        check(delta(p.on_root, q.on_root), j, torque);
        check(delta(p.external, q.external), j, torque + 2. * scale * Z);
        same(projected.members()[0].angular, direct.members()[0].angular);
        projected.begin(projected.stamp()).unwrap();
        direct.begin(direct.stamp()).unwrap();
    }
}

fn chain(prescribed: bool) -> Ship {
    let base = assembly(Target::Remote, 0.);
    let mut hull = base.hull().clone();
    hull.prescribed = prescribed;
    let parent = base.rig.nodes[0].joint.clone();
    let mut child = parent.clone();
    child.mount.base_id = 2;
    child.mount.pivot = 4. * if prescribed { X } else { Z };
    child.link.id = 3;
    child.link.rest.translation = child.mount.pivot;
    let rig = Articulation::new(1, vec![parent, child]).unwrap();
    let state = State {
        angle: 0.,
        speed: 0.,
    };
    let states = [(2, state), (3, state)];
    let mut ship = if prescribed {
        Ship::mounted(hull, rig, base.stamp(), &states)
    } else {
        Ship::new(hull, rig, base.stamp(), &states)
    }
    .unwrap();
    ship.begin(ship.stamp()).unwrap();
    ship
}

#[test]
fn projected_load_transfers_to_both_pivots_and_the_mobile_root_once() {
    for fixed in [true, false] {
        let mut ship = chain(fixed);
        let dw = if fixed { 384. / 65. * Y } else { ZERO };
        ship.apply_kicks(&[(3, -4. * Z, dw)]).unwrap();
        for k in [1., 0.] {
            let t = tick(&mut ship, &mut []);
            let (parent, child, l, tip) = if fixed {
                (-24., -24., 108., 12.)
            } else {
                (-12., -18., 0., 0.)
            };
            for p in &t.passes {
                check(p.bearing, k * parent * Z, k * l * Y);
                check(p.second.unwrap().1, k * child * Z, k * tip * Y);
                check(p.root, k * parent * Z, k * l * Y);
            }
            let velocity = if fixed { CARRIER } else { CARRIER - Z };
            for body in std::iter::once(ship.hull()).chain(ship.members()) {
                same(body.linear, velocity);
                same(body.angular, ZERO);
            }
            let shift = -DT * velocity;
            let root = &t.step.roots[0];
            check(
                root.on_root,
                k * parent * Z,
                k * (l * Y + shift.cross(parent * Z)),
            );
            check(
                root.external,
                -24. * k * Z,
                k * (l * Y + shift.cross(-24. * Z)),
            );
            ship.begin(ship.stamp()).unwrap();
        }
    }
}

#[test]
fn two_bearings_balance_the_box_and_both_disks_at_the_action_pose() {
    let mut ship = chain(true);
    let t = tick(&mut ship, &mut [brick(4, 4.5, 0.)]);
    assert!(
        t.step
            .contacts
            .iter()
            .any(|c| (c.first, c.second) == (3, 4) && c.normal_impulse > 0.)
    );
    let mut parent = Load::ZERO;
    let mut child = Load::ZERO;
    let (mut root_j, mut root_l, mut external_j, mut external_l) = (ZERO, ZERO, ZERO, ZERO);
    for p in &t.passes {
        let (f, s) = t.velocities(p);
        let (selected, downstream) = p.second.unwrap();
        if !p.impulses.is_empty() {
            assert!(p.selected && selected);
            assert!(p.impulses.iter().all(|c| (c.first, c.second) == (3, 4)));
        }
        let pivot = f[0].center;
        let tip = f[1].pose.point(4. * X);
        let j = f[3].linear - s[3].linear;
        let l = (f[3].angular - s[3].angular) / 96.;
        let (cj, cl) = disk_reaction(f[2], s[2], tip);
        check(
            delta(downstream, child),
            j + cj,
            l + (f[3].center - tip).cross(j) + cl,
        );
        let (bj, bl) = disk_reaction(f[1], s[1], pivot);
        let (_, al) = disk_reaction(f[2], s[2], pivot);
        let total = j + cj + bj;
        let moment = l + (f[3].center - pivot).cross(j) + al + bl;
        check(delta(p.bearing, parent), total, moment);
        root_j += total;
        root_l += moment + pivot.cross(total);
        external_j += j;
        external_l += l + f[3].center.cross(j);
        check(p.root, root_j, root_l);
        (parent, child) = (p.bearing, downstream);
    }
    let root = &t.step.roots[0];
    let end = ship.hull().center();
    check(root.on_root, root_j, root_l - end.cross(root_j));
    check(
        root.external,
        external_j,
        external_l - end.cross(external_j),
    );
}

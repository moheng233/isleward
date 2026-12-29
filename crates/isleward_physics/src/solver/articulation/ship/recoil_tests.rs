use super::geometry_tests::{IDLE, compiled, disk, rotor};
use super::*;
use crate::{TreeBody, broad_phase::BroadPhase};
use std::cell::Cell;

const X: DVec3 = DVec3::X;
const Y: DVec3 = DVec3::Y;
const Z: DVec3 = DVec3::Z;
const ZERO: DVec3 = DVec3::ZERO;

#[derive(Clone, Copy, Debug, Default)]
struct Cost {
    factors: usize,
    solves: usize,
    dofs: usize,
    basis: usize,
    scratch: usize,
    prior: usize,
}

thread_local! {
    static COST: Cell<Cost> = Cell::new(Cost::default());
}

pub(super) fn factor_capacity(dofs: usize, basis: usize) {
    let mut cost = COST.get();
    cost.factors += 1;
    cost.dofs = dofs;
    cost.basis = basis;
    COST.set(cost);
}

pub(super) fn solve_capacity(bytes: usize) {
    let mut cost = COST.get();
    cost.solves += 1;
    cost.scratch = bytes;
    COST.set(cost);
}

pub(super) fn prior_capacity(bytes: usize) {
    let mut cost = COST.get();
    cost.prior = bytes;
    COST.set(cost);
}

fn mechanism(count: usize, prescribed: bool, axis: DVec3, pivot: DVec3) -> Ship<LocalTree> {
    let model = rotor(
        compiled(1, []),
        compiled(2, [(20, 0, disk())]),
        pivot,
        axis,
        0.,
    );
    let mut hull = model.hull().clone();
    hull.prescribed = prescribed;
    hull.pose.translation = DVec3::new(2., 3., 4.);
    hull.pose.rotation = DQuat::from_rotation_z(0.67);
    hull.linear = 1.25 * Z;
    let mut joints = Vec::new();
    let mut initial = Vec::new();
    for i in 0..count as u64 {
        let mut joint = model.rig.nodes[0].joint.clone();
        let id = i + 2;
        joint.link.id = id;
        joint.link.colliders = compiled(id, [(10 * id, 0, disk())]);
        if i > 0 {
            joint.mount.base_id = id - 1;
            joint.link.rest.translation = 4. * axis;
        }
        joints.push(joint);
        initial.push((
            id,
            State {
                angle: 0.,
                speed: 0.5,
            },
        ));
    }
    let rig = Articulation::new(1, joints).unwrap();
    let mut ship = if prescribed {
        Ship::mounted(hull, rig, model.stamp(), &initial)
    } else {
        Ship::new(hull, rig, model.stamp(), &initial)
    }
    .unwrap();
    ship.begin(ship.stamp()).unwrap();
    ship
}

fn staging(ship: &Ship<LocalTree>) -> Vec<TreeBody> {
    std::iter::once(ship.hull())
        .chain(ship.members())
        .cloned()
        .collect()
}

fn vertical_kick(body: &TreeBody, point: DVec3, impulse: f64) -> (u64, DVec3, DVec3) {
    let load = -impulse * Z;
    let rotation = body.pose.rotation;
    let spin = rotation.conjugate() * (point - body.center()).cross(load);
    (
        body.id,
        load / body.mass.kg,
        rotation * (body.mass.inertia.inverse() * spin),
    )
}

fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() < 1e-10, "{actual} vs {expected}");
}

fn check_jump(mut ship: Ship<LocalTree>, local: DVec3, speed: f64, inverse: f64) {
    let staged = staging(&ship);
    let target = staged.last().unwrap();
    let point = target.pose.point(local);
    COST.set(Cost::default());
    let response = ship.point_response(target.id, point, Z, &staged).unwrap();
    let query = COST.get();
    close(response.speed, speed);
    close(response.inverse_mass, inverse);
    assert_eq!(query.factors, 1);
    assert_eq!(query.solves, 1);
    assert_eq!(query.prior, 0);
    assert_eq!(
        query.dofs,
        ship.members.len() + if ship.hull.prescribed { 0 } else { 6 }
    );
    assert_eq!(ship.members().last().unwrap().linear, target.linear);
    assert_eq!(ship.members().last().unwrap().angular, target.angular);
    let player = speed + 0.75;
    let impulse = (7. - (player - response.speed)) / (1. / 80. + response.inverse_mass);
    close(impulse, 6.25 / (1. / 80. + inverse));
    ship.apply_kicks(&[vertical_kick(target, point, impulse)])
        .unwrap();
    let applied = COST.get();
    assert_eq!((applied.factors, applied.solves), (1, 2));
    let support = ship.members().last().unwrap().velocity_at(point).z;
    close(support - speed, -impulse * inverse);
    close(player + impulse / 80. - support, 7.);
    eprintln!(
        "axes={} prescribed={} inverse={inverse} initial={speed} jump={impulse} query={query:?} applied={applied:?}",
        ship.members.len(),
        ship.hull.prescribed
    );
    for body in &staged {
        body.colliders.assert_unexported();
    }
}

#[test]
fn projected_point_response_matches_locked_and_rotating_axes_with_initial_motion() {
    for local in [ZERO, X] {
        check_jump(mechanism(1, true, Z, ZERO), local, 1.25, 0.);
    }
    // 2×2×0.25 的 6 kg 实心盘，绕质心 Y 轴 I=65/32，边缘支点另加 6(1²+0.125²)。
    check_jump(mechanism(1, true, Y, ZERO), X, 0.75, 32. / 65.);
    check_jump(mechanism(1, true, Y, X - 0.125 * Z), ZERO, 1.75, 1. / 8.125);
    check_jump(mechanism(2, true, Y, ZERO), X, 0.25, 32. / 65.);
}

#[test]
fn coaxial_free_root_uses_the_entire_mass_and_the_inertia_about_its_center() {
    for count in [1, 2, 8, 32] {
        check_jump(
            mechanism(count, false, Z, ZERO),
            ZERO,
            1.25,
            1. / (12. + 6. * count as f64),
        );
    }
    // 两盘位于 z=0,4，根位于 z=0。总质心 z=1，横轴惯量为 8+2×65/32+12+6+54。
    check_jump(
        mechanism(2, false, Z, ZERO),
        X,
        1.25,
        1. / 24. + 1. / 84.0625,
    );
}

#[test]
fn staged_loads_on_other_members_and_the_foot_share_one_factorization() {
    let mut ship = mechanism(2, false, Z, ZERO);
    let mut prior = mechanism(2, false, Z, ZERO);
    let mut bodies = staging(&ship);
    let point = bodies[2].pose.point(X + 0.125 * Z);
    let before = bodies[2].velocity_at(point).z;
    let earlier = [
        (1, 0.25 * Z, ZERO),
        (2, ZERO, 0.5 * Y),
        (3, 0.125 * X, 0.375 * X),
    ];
    for (body, &(id, dv, dw)) in bodies.iter_mut().zip(&earlier) {
        assert_eq!(body.id, id);
        body.linear += dv;
        body.angular += dw;
    }
    prior.apply_kicks(&earlier).unwrap();
    let initial = prior.members()[1].velocity_at(point).z;
    assert!((initial - before).abs() > 1e-3);
    assert!((initial - bodies[2].velocity_at(point).z).abs() > 1e-3);
    COST.set(Cost::default());
    let response = ship.point_response(3, point, Z, &bodies).unwrap();
    close(response.speed, initial);
    close(response.inverse_mass, 1. / 24. + 1. / 84.0625);
    let query = COST.get();
    assert_eq!((query.factors, query.solves), (1, 1));
    assert!(query.prior > 0);
    let actor = 0.625;
    let impulse = (7. - (actor - response.speed)) / (1. / 80. + response.inverse_mass);
    let mut kicks = earlier.to_vec();
    kicks.push(vertical_kick(&bodies[2], point, impulse));
    ship.apply_kicks(&kicks).unwrap();
    let applied = COST.get();
    assert_eq!((applied.factors, applied.solves), (1, 2));
    let final_speed = ship.members()[1].velocity_at(point).z;
    close(actor + impulse / 80. - final_speed, 7.);
    eprintln!(
        "staged={initial} before={before} kick={impulse} query={query:?} applied={applied:?}"
    );
}

#[test]
fn projection_stays_local_to_the_current_motion_and_is_released_after_advancing() {
    let mut ship = mechanism(2, false, Z, ZERO);
    let mut bodies = staging(&ship);
    let point = bodies[2].center();
    let mut rigid = Ship::rigid(bodies[0].clone(), ship.stamp()).unwrap();
    rigid.begin(rigid.stamp()).unwrap();
    COST.set(Cost::default());
    assert_eq!(
        rigid.point_response(1, point, Z, &bodies),
        Err(Error::Input)
    );
    assert_eq!(ship.point_response(4, point, Z, &bodies), Err(Error::Input));
    assert_eq!(
        ship.point_response(3, point, ZERO, &bodies),
        Err(Error::Input)
    );
    assert_eq!(
        ship.point_response(3, point, Z, &bodies[1..]),
        Err(Error::Input)
    );
    bodies[1].colliders = compiled(2, [(20, 0, disk())]);
    assert_eq!(ship.point_response(3, point, Z, &bodies), Err(Error::Input));
    bodies[1] = ship.members()[0].clone();
    bodies[2].pose.translation += Z;
    assert_eq!(ship.point_response(3, point, Z, &bodies), Err(Error::Input));
    bodies[2] = ship.members()[1].clone();
    ship.apply_kicks(&[]).unwrap();
    assert_eq!((COST.get().factors, COST.get().solves), (0, 0));
    let response = ship.point_response(3, point, Z, &bodies).unwrap();
    let impulse = 7. / (1. / 80. + response.inverse_mass);
    ship.apply_kicks(&[vertical_kick(&bodies[2], point, impulse)])
        .unwrap();
    let mut broad = BroadPhase::default();
    for expected in [impulse, 0.] {
        let (step, frame) = advance_mixed(
            std::slice::from_mut(&mut ship),
            &[(2, IDLE), (3, IDLE)],
            &mut [],
            &mut broad,
            true,
        )
        .unwrap();
        assert!(step.contacts.is_empty() && frame.final_contacts.is_empty());
        close(step.roots[0].external.linear.z, -expected);
        close(step.roots[0].on_root.linear.z, -expected * 0.5);
        close(step.axes[0].bearing.linear.z, -expected * 0.5);
        close(step.axes[1].bearing.linear.z, -expected * 0.75);
        close(ship.hull.linear.z, 1.25 - impulse / 24.);
        assert!(ship.pending().is_none());
        assert_eq!(ship.point_response(3, point, Z, &bodies), Err(Error::Input));
        ship.begin(ship.stamp()).unwrap();
        let Phase::Ready { basis, .. } = &ship.phase else {
            unreachable!()
        };
        assert!(basis.get().is_none());
    }
    assert_eq!((COST.get().factors, COST.get().solves), (1, 2));
    let current = staging(&ship);
    ship.point_response(3, current[2].center(), Z, &current)
        .unwrap();
    assert_eq!((COST.get().factors, COST.get().solves), (2, 3));
}

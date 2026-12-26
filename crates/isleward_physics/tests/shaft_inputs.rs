use glam::{DQuat, DVec3};
use isleward_physics::{
    Body, Collider, DT, Mass, Pose,
    solver::{
        articulation::{Articulation, Joint, Ship, Stamp, advance_group},
        revolute::{Drive, Link, Motor, Mount, State},
    },
};

const O: DVec3 = DVec3::ZERO;
const X: DVec3 = DVec3::X;
const Y: DVec3 = DVec3::Y;
const Z: DVec3 = DVec3::Z;
const REST: State = State {
    angle: 0.,
    speed: 0.,
};
const OFF: Drive = Drive {
    target_speed: 0.,
    available_j: 0.,
};
const STAMP: Stamp = Stamp {
    id: 1,
    generation: 9,
    tick: 32,
};

fn root(prescribed: bool) -> Body {
    let h = DVec3::ONE;
    Body {
        id: 1,
        mass: Mass::cuboid(-h, h, 6.),
        pose: Pose::IDENTITY,
        linear: O,
        angular: O,
        gravity: O,
        sleeping: false,
        prescribed,
        colliders: vec![Collider::cuboid(-h, h)].into(),
    }
}

fn joint(id: u64, axis: DVec3, pivot: DVec3, center: DVec3, h: DVec3) -> Joint {
    Joint {
        mount: Mount {
            base_id: id - 1,
            pivot,
            axis,
            limits: None,
        },
        motor: Motor {
            max_torque: 120.,
            loss_w_per_nm2: 0.001,
        },
        link: Link {
            id,
            mass: Mass::cuboid(-h, h, 6.),
            colliders: vec![Collider::cuboid(-h, h)].into(),
            rest: Pose {
                translation: center,
                ..Pose::IDENTITY
            },
        },
    }
}

fn rotor(body: Body, center: DVec3) -> Ship {
    let rig = Articulation::new(1, vec![joint(2, Z, O, center, DVec3::splat(0.5))]).unwrap();
    if body.prescribed {
        Ship::mounted(body, rig, STAMP, &[(2, REST)]).unwrap()
    } else {
        Ship::new(body, rig, STAMP, &[(2, REST)]).unwrap()
    }
}

fn near(a: f64, b: f64) {
    assert!((a - b).abs() <= 1e-10, "{a:?} != {b:?}");
}

fn vector(a: DVec3, b: DVec3) {
    assert!((a - b).length() <= 1e-10, "{a:?} != {b:?}");
}

#[test]
fn off_axis_pull_rotates_the_mount_and_only_the_bearing_takes_the_remainder() {
    let mut base = root(true);
    base.linear = 30. * Y;
    let mut ship = rotor(base, 2. * X);
    ship.begin(STAMP).unwrap();
    ship.apply_kicks(&[(2, 2. * Y, Z)]).unwrap();
    // 12 N·s × 2 m + 1 N·m·s 与平行轴后的 25 kg·m²。
    near(ship.states().next().unwrap().1.speed, 1.);
    vector(ship.hull().linear, 30. * Y);
    vector(ship.members()[0].linear, 32. * Y);
    vector(ship.members()[0].angular, Z);
    let result = advance_group(std::slice::from_mut(&mut ship), &[(2, OFF)]).unwrap();
    let axis = &result.axes[0];
    near(axis.state.angle, DT);
    near(axis.consumed_j, 0.);
    near(result.impact_j, 0.);
    let end = DQuat::from_rotation_z(DT) * Y;
    vector(axis.bearing.linear, 12. * (Y - end));
    vector(axis.bearing.angular, O);
    vector(result.roots[0].external.linear, 12. * Y);
    vector(result.roots[0].external.angular, 25. * Z);
    assert!(ship.pending().is_none());
}

#[test]
fn separate_gravity_falls_once_and_the_bearing_carries_only_the_field_difference() {
    for fixed in [false, true] {
        for (g, local) in [(-9.81, 0.), (0., -9.81), (-9.81, -2.)] {
            let mut base = root(fixed);
            base.gravity = g * Z;
            let mut s = rotor(base, 2. * Z);
            s.begin(STAMP).unwrap();
            s.apply_kicks(&[(2, (local - g) * DT * Z, O)]).unwrap();
            let step = advance_group(std::slice::from_mut(&mut s), &[(2, OFF)]).unwrap();
            let dv = if fixed { O } else { 0.5 * (local + g) * DT * Z };
            vector(s.hull().linear, dv);
            vector(s.members()[0].linear, dv);
            vector(s.members()[0].center(), 2. * Z + dv * DT);
            let bearing = 6. * (local * DT * Z - dv);
            vector(step.axes[0].bearing.linear, bearing);
            vector(step.roots[0].on_root.linear, bearing);
            vector(step.roots[0].direct.linear, bearing);
            vector(step.roots[0].external.linear, 6. * (local - g) * DT * Z);
            near(step.impact_j, 0.);
            assert!(s.pending().is_none());
            s.begin(s.stamp()).unwrap();
            let next = advance_group(std::slice::from_mut(&mut s), &[(2, OFF)]).unwrap();
            vector(next.roots[0].external.linear, O);
            vector(
                next.axes[0].bearing.linear,
                if fixed { 6. * g * DT * Z } else { O },
            );
        }
    }
}

#[test]
fn waiting_character_reaction_preserves_the_exact_pending_motor_receipt() {
    let mut s = rotor(root(false), 2. * Z);
    s.begin(STAMP).unwrap();
    advance_group(
        std::slice::from_mut(&mut s),
        &[(
            2,
            Drive {
                target_speed: 10.,
                available_j: 10.,
            },
        )],
    )
    .unwrap();
    let due = s.stamp();
    let before = s.pending().unwrap().impulse;
    vector(before.angular, -2. * Z);
    vector(s.hull().angular, O);
    s.apply_kicks(&[(1, -2. * Z, Z), (2, O, 0.5 * Z)]).unwrap();
    vector(s.hull().linear, -Z);
    vector(s.hull().angular, Z);
    vector(s.members()[0].linear, -Z);
    vector(s.members()[0].angular, 2.5 * Z);
    near(s.states().next().unwrap().1.speed, 2.);
    assert_eq!(s.pending().unwrap().impulse.angular, before.angular);
    let receipt = s.begin(due).unwrap().unwrap();
    assert_eq!((receipt.issued, receipt.due), (STAMP, due));
    vector(s.hull().angular, 0.5 * Z);
    assert!(s.begin(due).is_err());
    let next = advance_group(std::slice::from_mut(&mut s), &[(2, OFF)]).unwrap();
    vector(next.axes[0].bearing.linear, O);
    vector(next.axes[0].bearing.angular, O);
    vector(next.roots[0].external.linear, O);
    vector(next.roots[0].external.angular, O);
    vector(s.members()[0].angular, 2.5 * Z);
    near(next.axes[0].consumed_j, 0.);
    assert!(s.pending().is_none());
}

#[test]
fn rotated_anisotropic_tip_impulse_drives_both_parent_and_child() {
    let mut base = root(true);
    let q = DQuat::from_rotation_y(0.46) * DQuat::from_rotation_z(-0.74);
    base.pose.rotation = q;
    let rig = Articulation::new(
        1,
        vec![
            joint(3, X, 2. * Z, 2. * Z, DVec3::new(1., 0.5, 0.5)),
            joint(2, Z, O, 2. * Z, DVec3::splat(0.5)),
        ],
    )
    .unwrap();
    let mut s = Ship::mounted(base, rig, STAMP, &[(3, REST), (2, REST)]).unwrap();
    s.begin(STAMP).unwrap();
    s.apply_kicks(&[(3, O, q * (3. * X + Y + 2.8 * Z))])
        .unwrap();
    let states: Vec<_> = s.states().collect();
    assert_eq!((states[0].0, states[1].0), (2, 3));
    // I₂z = 1, I₃z = 2.5，共同偏航 2.5 × 2.8 / 3.5。
    near(states[0].1.speed, 2.);
    near(states[1].1.speed, 3.);
    vector(s.members()[0].angular, q * (2. * Z));
    vector(s.members()[1].angular, q * (2. * Z + 3. * X));
    vector(s.members()[1].linear, O);
}

#[test]
fn repeated_inputs_sum_and_invalid_batches_never_partially_change_the_state() {
    let mut s = rotor(root(false), 2. * Z);
    s.begin(STAMP).unwrap();
    s.apply_kicks(&[(2, Z, O), (2, Z, O)]).unwrap();
    s.apply_kicks(&[(1, 2. * Z, O)]).unwrap();
    for bad in [(84, X, Z), (1, DVec3::NAN, O), (2, O, f64::INFINITY * X)] {
        assert!(s.apply_kicks(&[(2, Y, Z), bad]).is_err());
    }
    s.apply_kicks(&[]).unwrap();
    vector(s.hull().linear, 2. * Z);
    vector(s.members()[0].linear, 2. * Z);
    assert_eq!(s.states().next(), Some((2, REST)));
    assert!(advance_group(std::slice::from_mut(&mut s), &[]).is_err());
    let step = advance_group(std::slice::from_mut(&mut s), &[(2, OFF)]).unwrap();
    vector(step.roots[0].external.linear, 24. * Z);
    vector(step.roots[0].direct.linear, 12. * Z);
    vector(step.axes[0].bearing.linear, O);
    vector(step.roots[0].on_root.linear, 12. * Z);
    near(step.axes[0].motor_impulse, 0.);
    near(step.impact_j, 0.);
}

#[test]
fn prescribed_base_reports_blocked_loads_even_for_the_single_ship_entry() {
    let mut s = rotor(root(true), 2. * X);
    s.begin(STAMP).unwrap();
    s.apply_kicks(&[(2, -Z, O)]).unwrap();
    vector(s.members()[0].linear, O);
    let step = s.advance(&[(2, OFF)]).unwrap();
    vector(step.on_root.linear, -6. * Z);
    vector(step.on_root.angular, 12. * Y);
    vector(step.axes[0].bearing.linear, -6. * Z);
    vector(step.axes[0].bearing.angular, 12. * Y);
}

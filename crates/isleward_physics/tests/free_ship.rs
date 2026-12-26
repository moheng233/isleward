use glam::{DQuat, DVec3};
use isleward_physics::{
    Body, Collider, DT, Mass, Pose,
    solver::{
        articulation::{Articulation, Joint, Ship, Stamp},
        revolute::{Drive, Link, Motor, Mount, State},
    },
};

const X: DVec3 = DVec3::X;
const Y: DVec3 = DVec3::Y;
const Z: DVec3 = DVec3::Z;
const O: DVec3 = DVec3::ZERO;
const REST: State = State {
    angle: 0.,
    speed: 0.,
};
const OFF: Drive = Drive {
    target_speed: 0.,
    available_j: 0.,
};
const RUN: Drive = Drive {
    target_speed: 15.,
    available_j: 10.,
};

fn stamp(tick: u64) -> Stamp {
    Stamp {
        id: 1,
        generation: 7,
        tick,
    }
}

fn near(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-10, "{a} != {b}");
}

fn vec_near(a: DVec3, b: DVec3) {
    assert!((a - b).length() < 1e-9, "{a:?} != {b:?}");
}

fn hull() -> Body {
    let h = DVec3::ONE;
    Body {
        id: 1,
        pose: Pose::IDENTITY,
        linear: O,
        angular: O,
        mass: Mass::cuboid(-h, h, 6.),
        colliders: vec![Collider::cuboid(-h, h)].into(),
        prescribed: false,
        sleeping: false,
        gravity: O,
    }
}

fn rotor(id: u64, parent: u64, center: DVec3) -> Joint {
    let h = DVec3::splat(0.5);
    Joint {
        mount: Mount {
            base_id: parent,
            pivot: O,
            axis: Z,
            limits: None,
        },
        motor: Motor {
            max_torque: 120.,
            loss_w_per_nm2: 0.001,
        },
        link: Link {
            id,
            rest: Pose {
                translation: center,
                ..Pose::IDENTITY
            },
            mass: Mass::cuboid(-h, h, 6.),
            colliders: vec![Collider::cuboid(-h, h)].into(),
        },
    }
}

fn ship(body: Body, joints: Vec<Joint>) -> Ship {
    let states: Vec<_> = joints.iter().map(|j| (j.link.id, REST)).collect();
    Ship::new(
        body,
        Articulation::new(1, joints).unwrap(),
        stamp(0),
        &states,
    )
    .unwrap()
}

#[test]
fn the_hull_receives_only_the_due_impulse_after_a_successful_step() {
    let mut b = hull();
    let q = DQuat::from_rotation_y(0.53);
    b.pose.rotation = q;
    b.linear = 30. * Y;
    let mut s = ship(b, vec![rotor(2, 1, 2. * Z)]);
    assert!(s.advance(&[(2, RUN)]).is_err());
    assert!(s.begin(stamp(0)).unwrap().is_none());
    assert!(s.advance(&[(19, RUN)]).is_err());
    let out = s.advance(&[(2, RUN)]).unwrap();
    let axis = &out.axes[0];
    near(axis.motor_impulse, 2.);
    near(axis.state.speed, 2.5);
    near(axis.state.angle, 2.5 * DT);
    near(axis.consumed_j, 2.74);
    vec_near(axis.bearing.angular, q * (-2. * Z));
    vec_near(out.on_root.angular, q * (-2. * Z));
    vec_near(s.hull().pose.translation, 30. * Y * DT);
    vec_near(s.hull().angular, O);
    assert_eq!(s.hull().pose.rotation, q);
    assert!(s.advance(&[(2, RUN)]).is_err());
    for wrong in [
        stamp(0),
        stamp(2),
        Stamp {
            generation: 8,
            ..stamp(1)
        },
        Stamp { id: 2, ..stamp(1) },
    ] {
        assert!(s.begin(wrong).is_err());
        vec_near(s.hull().angular, O);
        assert_eq!(s.pending().unwrap().due, stamp(1));
    }
    let received = s.begin(stamp(1)).unwrap().unwrap();
    vec_near(received.impulse.angular, q * (-2. * Z));
    vec_near(received.point, s.hull().center());
    assert!(s.pending().is_none());
    assert!(s.begin(stamp(1)).is_err());
    vec_near(s.hull().angular, q * (-0.5 * Z));
    vec_near(s.members()[0].angular, q * (2. * Z));
    let coast = s.advance(&[(2, OFF)]).unwrap();
    near(coast.axes[0].consumed_j, 0.);
    vec_near(coast.on_root.angular, O);
    s.begin(stamp(2)).unwrap();
    vec_near(s.hull().angular, q * (-0.5 * Z));
}

#[test]
fn reversal_and_braking_pay_for_the_whole_assembly_without_self_excitation() {
    let mut s = ship(hull(), vec![rotor(2, 1, 2. * Z)]);
    let mut work = 0.;
    for tick in 0..=3600 {
        s.begin(stamp(tick)).unwrap();
        let a = s.hull().angular.z;
        let b = s.members()[0].angular.z;
        near(4. * a + b, 0.);
        near(2. * a * a + 0.5 * b * b, work);
        if tick % 12 == 0 {
            near(work, 0.);
        }
        if tick == 3600 {
            break;
        }
        let target_speed = match tick % 12 {
            0..=2 => 1.,
            3..=5 => -1.,
            _ => 0.,
        };
        let step = s
            .advance(&[(
                2,
                Drive {
                    target_speed,
                    ..RUN
                },
            )])
            .unwrap();
        let m = &step.axes[0];
        near(m.state.speed, target_speed);
        work += m.consumed_j - m.loss_j - m.braking_j - step.impact_j;
    }
}

#[test]
fn counter_rotors_share_one_hull_and_cancel_without_erasing_each_motor() {
    let mut s = ship(hull(), vec![rotor(3, 1, -2. * Z), rotor(2, 1, 2. * Z)]);
    s.begin(stamp(0)).unwrap();
    let out = s
        .advance(&[
            (
                3,
                Drive {
                    target_speed: -15.,
                    ..RUN
                },
            ),
            (2, RUN),
        ])
        .unwrap();
    for (a, sign) in out.axes.iter().zip([1., -1.]) {
        near(a.state.speed, 2. * sign);
        near(a.consumed_j, 2.24);
        vec_near(a.bearing.angular, -2. * sign * Z);
    }
    vec_near(out.on_root.linear, O);
    vec_near(out.on_root.angular, O);
    s.begin(stamp(1)).unwrap();
    vec_near(s.hull().linear, O);
    vec_near(s.hull().angular, O);
}

#[test]
fn ten_stages_neither_multiply_nor_delay_the_same_reaction() {
    for n in [1, 2, 10] {
        let joints = (2..=n + 1).map(|id| rotor(id, id - 1, 2. * Z)).collect();
        let mut s = ship(hull(), joints);
        s.begin(stamp(0)).unwrap();
        let drives: Vec<_> = (2..=n + 1)
            .map(|id| (id, if id == 2 { RUN } else { OFF }))
            .collect();
        let out = s.advance(&drives).unwrap();
        near(out.axes[0].motor_impulse, 2.);
        vec_near(out.on_root.angular, -2. * Z);
        for a in &out.axes[1..] {
            vec_near(a.bearing.angular, O);
        }
        vec_near(s.hull().angular, O);
        s.begin(stamp(1)).unwrap();
        vec_near(s.hull().angular, -0.5 * Z);
        for (i, b) in s.members().iter().enumerate() {
            vec_near(b.angular, if i == 0 { 2. * Z } else { O });
        }
    }
}

fn totals(bodies: &[&Body], origin: DVec3, u: DVec3) -> (DVec3, DVec3, f64) {
    let (mut p, mut l, mut k) = (O, O, 0.);
    for b in bodies {
        let v = b.linear - u;
        let mv = b.mass.kg * v;
        let w = b.pose.rotation.conjugate() * b.angular;
        let spin = b.mass.inertia * w;
        p += mv;
        l += (b.center() - origin).cross(mv) + b.pose.rotation * spin;
        k += 0.5 * (mv.dot(v) + w.dot(spin));
    }
    (p, l, k)
}

#[test]
fn off_axis_transfer_conserves_world_momentum_and_is_invariant_to_choice_of_hull_origin() {
    let q = DQuat::from_scaled_axis(0.3 * X + 0.5 * Y);
    let g = -9.81 * Z;
    let u = 20. * X - 30. * Y;
    let mut result = None;
    for offset in [O, -3. * X + 2. * Z] {
        let mut b = hull();
        b.pose = Pose {
            translation: 30. * X - q * offset,
            rotation: q,
        };
        b.mass.center = offset;
        b.colliders = vec![Collider::cuboid(offset - DVec3::ONE, offset + DVec3::ONE)].into();
        b.gravity = g;
        b.linear = u;
        let mut j = rotor(2, 1, offset + 2. * X);
        j.mount.pivot = offset;
        let mut s = ship(b, vec![j]);
        s.begin(stamp(0)).unwrap();
        let out = s.advance(&[(2, RUN)]).unwrap();
        // μ=3 kg，Ishape=1+3×2²，船惯量 4，两者的相对角加速度分别相加。
        near(out.axes[0].state.speed, 2. / 13. + 0.5);
        vec_near(s.hull().linear, u + g * DT);
        let load = out.on_root;
        let due = s.begin(stamp(1)).unwrap().unwrap();
        vec_near(load.linear, due.impulse.linear);
        vec_near(
            load.angular - (q * offset).cross(load.linear),
            due.impulse.angular,
        );
        let ship = s.hull();
        let parts = s.members();
        let c = &parts[0];
        let (p, l, k) = totals(&[ship, c], ship.center(), u + g * DT);
        vec_near(p, O);
        vec_near(l, O);
        near(k, out.axes[0].consumed_j - out.axes[0].loss_j);
        vec_near(ship.angular, -0.5 * (q * Z));
        if let Some((v, w, t)) = result {
            vec_near(c.linear, v);
            vec_near(c.angular, w);
            vec_near(c.center(), t);
        }
        result = Some((c.linear, c.angular, c.center()));
    }
}

#[test]
fn a_powered_turn_into_a_hull_stop_transfers_no_net_momentum_twice() {
    let mut b = hull();
    let mut j = rotor(2, 1, 2. * Z);
    j.mount.pivot = 2. * Z;
    b.colliders = vec![Collider::cuboid(
        2. * Z + 0.2 * X + 0.5 * Y - 0.1 * Z,
        2. * Z + 0.4 * X + 0.6 * Y + 0.1 * Z,
    )]
    .into();
    let mut s = Ship::new(
        b,
        Articulation::new(1, vec![j]).unwrap(),
        stamp(0),
        &[(
            2,
            State {
                angle: -1.25 * DT,
                speed: 0.,
            },
        )],
    )
    .unwrap();
    s.begin(stamp(0)).unwrap();
    let hit = s.advance(&[(2, RUN)]).unwrap();
    assert!(!hit.contacts.is_empty());
    for c in &hit.contacts {
        near(c.time, DT / 2.);
    }
    near(hit.impact_j, 2.5);
    vec_near(hit.on_root.angular, O);
    vec_near(hit.on_root.linear, O);
    near(hit.axes[0].state.speed, 0.);
    s.begin(stamp(1)).unwrap();
    vec_near(s.hull().angular, O);
    let stall = s.advance(&[(2, RUN)]).unwrap();
    near(stall.axes[0].consumed_j, 0.24);
    near(stall.impact_j, 0.);
    assert!(!stall.contacts.is_empty());
    s.begin(stamp(2)).unwrap();
    vec_near(s.hull().linear, O);
    vec_near(s.hull().angular, O);
}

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
fn only_a_nonzero_residual_creates_a_receipt_even_below_the_contact_reporting_floor() {
    let mut s = ship(hull(), vec![rotor(2, 1, 2. * Z)]);
    s.begin(stamp(0)).unwrap();
    let idle = s.advance(&[(2, OFF)]).unwrap();
    assert_eq!(idle.on_root.linear, O);
    assert_eq!(idle.on_root.angular, O);
    assert!(s.pending().is_none());
    assert!(s.begin(stamp(1)).unwrap().is_none());
    assert!(s.begin(stamp(1)).is_err());

    let drive = Drive {
        target_speed: 1e-12,
        ..RUN
    };
    let step = s.advance(&[(2, drive)]).unwrap();
    let expected = -drive.target_speed / (1. + 1. / 4.);
    assert!((step.on_root.angular.z - expected).abs() <= 1e-25);
    assert_eq!(s.pending().unwrap().impulse.angular, step.on_root.angular);
    let received = s.begin(stamp(2)).unwrap().unwrap();
    assert_eq!(received.issued, stamp(1));
    assert!((s.hull().angular.z - expected / 4.).abs() <= 1e-25);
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
    assert!(s.pending().is_none(), "{:?}", s.pending());
    assert!(s.begin(stamp(1)).unwrap().is_none());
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

#[test]
fn two_driven_axes_hit_the_same_ship_at_half_tick_then_stall() {
    let mut b = hull();
    b.mass.center = 3. * Z;
    b.colliders = vec![
        Collider::cuboid(DVec3::new(0.55, 1., -0.1), DVec3::new(0.85, 1.05, 0.1)),
        Collider::cuboid(DVec3::new(0.55, -0.1, -1.05), DVec3::new(0.85, 0.1, -1.)),
    ]
    .into();
    let yaw = rotor(2, 1, -3. * Z);
    let mut pitch = rotor(3, 2, 3. * Z);
    pitch.mount.pivot = 3. * Z;
    pitch.mount.axis = Y;
    pitch.link.mass = Mass::cuboid(-DVec3::ONE, DVec3::ONE, 6.);
    pitch.link.colliders = vec![Collider::cuboid(-DVec3::ONE, DVec3::ONE)].into();
    let drive = Drive {
        target_speed: 0.4,
        ..RUN
    };
    let state = State {
        angle: -drive.target_speed * DT / 2.,
        ..REST
    };
    let mut s = Ship::new(
        b,
        Articulation::new(1, vec![pitch, yaw]).unwrap(),
        stamp(0),
        &[(3, state), (2, state)],
    )
    .unwrap();
    s.begin(stamp(0)).unwrap();
    let hit = s.advance(&[(2, drive), (3, drive)]).unwrap();
    let mut faces = [O; 2];
    let mut torque = O;
    for row in &hit.contacts {
        assert_eq!((row.first, row.second), (1, 3));
        near(row.time, DT / 2.);
        let face = usize::from(row.point.z < -0.5);
        let normal = [-Y, Z][face];
        near(row.point.dot(normal), -1.);
        assert!((row.normal - normal).length() <= 16. * f64::EPSILON);
        faces[face] += row.normal_impulse * row.normal;
        torque += row
            .point
            .cross(row.normal_impulse * row.normal + row.friction_impulse);
    }
    let iy = 4. * 113. / 117.;
    let iz = 5. * 4. / 9.;
    assert!(faces[0].dot(-Y) > 0. && faces[1].dot(Z) > 0.);
    near(torque.y, -iy * 0.4);
    near(torque.z, -iz * 0.4);
    near(hit.impact_j, 0.5 * (iy + iz) * 0.4 * 0.4);
    for (a, m) in hit.axes.iter().zip([iz, iy]) {
        near(a.state.angle, 0.);
        near(a.state.speed, 0.);
        near(a.motor_impulse, 0.4 * m);
        assert!(a.bearing.linear.length() > 0.1);
    }
    s.begin(stamp(1)).unwrap();
    vec_near(s.hull().angular, O);
    vec_near(s.hull().linear, O);
    let stalled = s.advance(&[(3, RUN), (2, RUN)]).unwrap();
    for a in &stalled.axes {
        near(a.consumed_j, 0.24);
        near(a.state.speed, 0.);
    }
    near(stalled.impact_j, 0.);
    vec_near(stalled.on_root.angular, O);
}

fn offset_turret() -> Ship {
    let mut b = hull();
    b.angular = 0.47 * X - 0.32 * Y + 0.3 * Z;
    b.pose.rotation = DQuat::from_scaled_axis(Y - 0.7 * X);
    b.linear = 0.35 * Y;
    let yaw = rotor(2, 1, 3. * Z);
    let mut pitch = rotor(3, 2, 3. * Z + 0.8 * X);
    pitch.mount.axis = Y;
    pitch.mount.pivot = 3. * Z;
    let states = [
        (
            2,
            State {
                angle: 0.51,
                speed: 0.73,
            },
        ),
        (
            3,
            State {
                angle: 0.31,
                speed: -1.18,
            },
        ),
    ];
    Ship::new(
        b,
        Articulation::new(1, vec![yaw, pitch]).unwrap(),
        stamp(0),
        &states,
    )
    .unwrap()
}

fn assembly(s: &Ship) -> (DVec3, DVec3, DVec3, f64) {
    let b = [s.hull(), &s.members()[0], &s.members()[1]];
    let center = b.iter().map(|x| x.center() * x.mass.kg).sum::<DVec3>() / 18.;
    let (p, l, k) = totals(&b, center, O);
    (center, p, l, k)
}

#[test]
fn eccentric_turret_conserves_inertial_momentum_and_tracks_the_motor_work_on_a_spinning_hull() {
    for powered in [false, true] {
        let mut s = offset_turret();
        let (c0, p0, l0, mut energy) = assembly(&s);
        for tick in 0..=600 {
            s.begin(stamp(tick)).unwrap();
            let (center, p, l, k) = assembly(&s);
            vec_near(center, c0 + p0 * (tick as f64 * DT / 18.));
            vec_near(p, p0);
            vec_near(l, l0);
            assert!(
                (energy - k).abs() <= 1e-9,
                "powered={powered} tick={tick} {energy} != {k}"
            );
            if tick == 600 {
                break;
            }
            let input = |id| {
                let angle = (tick as f64 * 0.03 + id as f64).sin();
                let drive = Drive {
                    target_speed: 2. * angle,
                    available_j: 0.003 + (angle + 1.) * 0.2,
                };
                (id, if powered { drive } else { OFF })
            };
            let out = s
                .advance(&[input(3), input(2)])
                .unwrap_or_else(|e| panic!("powered={powered} tick={tick}: {e:?}"));
            assert!(out.contacts.is_empty());
            for a in &out.axes {
                assert!(a.consumed_j <= input(a.member.id).1.available_j);
                energy += a.consumed_j - a.loss_j - a.braking_j;
            }
        }
    }
}

#[test]
fn two_power_limited_motors_must_not_overdraw_or_lose_both_commands() {
    let mut errors = Vec::new();
    for i in 0..128 {
        let mut s = offset_turret();
        let input = |id| {
            (
                id,
                Drive {
                    target_speed: if i & id == 0 { 6. } else { -6. },
                    available_j: 0.001 * (1. + (i * id % 71) as f64),
                },
            )
        };
        let (_, p, l, k) = assembly(&s);
        s.begin(stamp(0)).unwrap();
        let step = match s.advance(&[input(2), input(3)]) {
            Ok(out) => out,
            Err(e) => {
                errors.push((i, e));
                continue;
            }
        };
        let mut work = 0.;
        for a in &step.axes {
            let d = input(a.member.id).1;
            assert!(a.consumed_j <= d.available_j);
            assert!(a.motor_impulse * d.target_speed > 0.);
            near(a.consumed_j, d.available_j);
            work += a.consumed_j - a.loss_j - a.braking_j;
        }
        s.begin(stamp(1)).unwrap();
        let (_, after_p, after_l, after_k) = assembly(&s);
        vec_near(p, after_p);
        vec_near(l, after_l);
        near(k + work, after_k);
    }
    assert!(
        errors.is_empty(),
        "{} failed, first={:?}",
        errors.len(),
        errors.first()
    );
}

fn same_motion(a: &Body, b: &Body) {
    assert_eq!(a.id, b.id);
    assert_eq!(a.mass, b.mass);
    assert_eq!(a.pose, b.pose);
    assert_eq!(a.linear, b.linear);
    assert_eq!(a.angular, b.angular);
    assert_eq!(a.colliders, b.colliders);
}

#[test]
fn removing_the_last_motor_after_spinup_does_not_discard_or_clone_the_due_reaction() {
    let mut s = ship(hull(), vec![rotor(2, 1, 2. * Z)]);
    s.begin(stamp(0)).unwrap();
    assert!(s.detach(stamp(0), 2).is_err());
    let step = s.advance(&[(2, RUN)]).unwrap();
    for (when, id) in [(stamp(0), 2), (stamp(1), 1), (stamp(1), 3)] {
        assert!(s.detach(when, id).is_err());
        assert_eq!(s.stamp(), stamp(1));
        assert_eq!(s.pending().unwrap().due, stamp(1));
        same_motion(&s.members()[0], &step.axes[0].member);
    }
    let mut wheel = s.detach(stamp(1), 2).unwrap();
    let parent = Stamp {
        generation: 8,
        ..stamp(1)
    };
    let released = Stamp { id: 2, ..parent };
    assert_eq!(s.stamp(), parent);
    assert_eq!(wheel.stamp(), released);
    assert!(s.members().is_empty() && wheel.members().is_empty());
    assert!(s.begin(stamp(1)).is_err());
    assert!(wheel.begin(parent).is_err());
    assert!(wheel.begin(released).unwrap().is_none());
    same_motion(wheel.hull(), &step.axes[0].member);
    assert_eq!(s.hull().angular, O);
    let receipt = s.begin(parent).unwrap().unwrap();
    assert_eq!(receipt.issued, stamp(0));
    assert_eq!(receipt.due, parent);
    vec_near(receipt.impulse.angular, -2. * Z);
    assert!(s.begin(parent).is_err());
    assert!(s.advance(&[(2, RUN)]).is_err());
    for tick in 2..=120 {
        for x in [&mut s, &mut wheel] {
            let coast = x.advance(&[]).unwrap();
            assert!(coast.axes.is_empty() && coast.contacts.is_empty());
            vec_near(coast.on_root.angular, O);
            x.begin(Stamp { tick, ..x.stamp() }).unwrap();
        }
        vec_near(s.hull().angular, -0.5 * Z);
        vec_near(wheel.hull().angular, 2. * Z);
        let (p, l, k) = totals(&[s.hull(), wheel.hull()], O, O);
        vec_near(p, O);
        vec_near(l, O);
        near(k, 2.5);
    }
}

#[test]
fn separating_a_driven_subtree_preserves_both_world_states_and_all_internal_axes() {
    let mut b = hull();
    b.pose.rotation = DQuat::from_scaled_axis(0.4 * X + 0.8 * Y);
    b.pose.translation = 3. * Y - 2. * X;
    b.linear = X - 3. * Y;
    b.angular = 0.1 * X + 0.2 * Z;
    let mut link = rotor(3, 2, 2. * Z + X);
    link.mount.axis = Y;
    link.mount.pivot = 2. * Z;
    let mut s = ship(
        b,
        vec![
            rotor(5, 1, -3. * Z),
            rotor(4, 3, 2. * Z),
            link,
            rotor(2, 1, 2. * Z),
        ],
    );
    let start = std::iter::once(s.hull())
        .chain(s.members())
        .collect::<Vec<_>>();
    let (p0, l0, k0) = totals(&start, O, O);
    s.begin(stamp(0)).unwrap();
    let out = s
        .advance(&[(4, RUN), (3, RUN), (2, OFF), (5, OFF)])
        .unwrap();
    let k1 = k0
        + out
            .axes
            .iter()
            .map(|a| a.consumed_j - a.loss_j - a.braking_j)
            .sum::<f64>();
    let pending = s.pending().unwrap().impulse;
    assert!(pending.linear.length() > 0.01 && pending.angular.length() > 0.01);
    let mut branch = s.detach(stamp(1), 3).unwrap();
    assert_eq!(s.members().iter().map(|b| b.id).collect::<Vec<_>>(), [2, 5]);
    assert_eq!(branch.hull().id, 3);
    assert_eq!(branch.members().len(), 1);
    assert!(branch.pending().is_none());
    for a in &out.axes {
        let member = s
            .members()
            .iter()
            .chain([branch.hull()])
            .chain(branch.members())
            .find(|b| b.id == a.member.id)
            .unwrap();
        same_motion(member, &a.member);
    }
    let received = s.begin(s.stamp()).unwrap().unwrap();
    assert_eq!(received.impulse.linear, pending.linear);
    assert_eq!(received.impulse.angular, pending.angular);
    branch.begin(branch.stamp()).unwrap();
    for _ in 0..120 {
        let bodies = [s.hull(), branch.hull()]
            .into_iter()
            .chain(s.members())
            .chain(branch.members())
            .collect::<Vec<_>>();
        let (p, l, k) = totals(&bodies, O, O);
        vec_near(p, p0);
        vec_near(l, l0);
        near(k, k1);
        s.advance(&[(5, OFF), (2, OFF)]).unwrap();
        branch.advance(&[(4, OFF)]).unwrap();
        s.begin(s.stamp()).unwrap();
        branch.begin(branch.stamp()).unwrap();
    }
}

fn spinning_arm(limits: Option<[f64; 2]>, side: f64) -> Ship {
    let mut b = hull();
    b.angular = Z;
    let mut j = rotor(2, 1, 2. * X + side * Y);
    j.mount.pivot = 2. * X;
    j.mount.limits = limits;
    ship(b, vec![j])
}

#[test]
fn a_radial_bulkhead_supports_the_turning_load_without_a_new_hit() {
    let mut b = hull();
    b.angular = Z;
    b.colliders = vec![Collider::cuboid(
        DVec3::new(2.5, 0.8, -0.1),
        DVec3::new(2.6, 1.2, 0.1),
    )]
    .into();
    let mut arm = rotor(2, 1, 2. * X + Y);
    arm.mount.pivot = 2. * X;
    let mut s = ship(b, vec![arm]);
    s.begin(stamp(0)).unwrap();
    let out = s.advance(&[(2, OFF)]).unwrap();
    assert!(!out.contacts.is_empty());
    let mut torque = 0.;
    for c in &out.contacts {
        near(c.time, 0.);
        vec_near(c.normal, -X);
        torque += (c.point - 2. * X)
            .cross(c.normal * c.normal_impulse + c.friction_impulse)
            .z;
    }
    near(torque, 6. * DT);
    near(out.axes[0].state.speed, 0.);
    near(out.impact_j, 0.);
    s.begin(stamp(1)).unwrap();
    vec_near(s.hull().angular, Z);
}

#[test]
fn centrifugal_load_starts_an_idle_joint_even_at_zero_relative_speed() {
    for side in [-1., 1.] {
        let mut s = spinning_arm(None, side);
        s.begin(stamp(0)).unwrap();
        let out = s.advance(&[(2, OFF)]).unwrap();
        assert!(out.limits.is_empty() && out.contacts.is_empty());
        let axis = &out.axes[0];
        near(axis.consumed_j, 0.);
        // 两个 6 kg 刚体的约化质量 3 kg。绕整组质心 I=20−12 sin(q)，交叉项 B=4−6 sin(q)。
        let v = axis.state.speed * side;
        let q = axis.state.angle * side;
        assert!(v < 0. && q < 0., "{axis:?}");
        near(q, 0.5 * DT * v);
        s.begin(stamp(1)).unwrap();
        let w = s.hull().angular.z;
        let i = 20. - 12. * q.sin();
        let b = 4. - 6. * q.sin();
        near(i * w + b * side * v, 20.);
        near(i * w * w + 2. * b * w * side * v + 4. * v * v, 20.);
        near(
            b * w + 4. * side * v - 4.,
            -6. * side * DT * (q.sin() / q) * (w + 0.5 * side * v),
        );
    }
}

#[test]
fn a_closed_stop_carries_the_centrifugal_load_without_a_fictitious_impact() {
    for side in [-1., 1.] {
        let bounds = if side > 0. { [0., 1.] } else { [-1., 0.] };
        let mut s = spinning_arm(Some(bounds), side);
        for tick in 0..60 {
            s.begin(stamp(tick)).unwrap();
            let out = s.advance(&[(2, OFF)]).unwrap();
            assert_eq!(out.limits.len(), 1);
            near(out.limits[0].impulse, side * 6. * DT);
            near(out.axes[0].state.angle, 0.);
            near(out.axes[0].state.speed, 0.);
            near(out.impact_j, 0.);
            near(s.hull().angular.z, 1.);
        }
    }
}

#[test]
fn a_stop_reached_by_centrifugal_motion_charges_one_impact_then_supports_the_remainder() {
    for gap in [1e-6_f64, 1e-4, 2.25e-4] {
        let inertia = 20. + 12. * gap.sin();
        let reduced = 4. - (4. + 6. * gap.sin()).powi(2) / inertia;
        let omega = 20. / inertia;
        let loss = 120. * gap.sin() / inertia;
        let incoming = (2. * loss / reduced).sqrt();
        let t = 2. * gap / incoming;
        assert!(t > 0. && t < DT);
        for side in [-1., 1.] {
            let limits = if side > 0. { [-gap, 1.] } else { [-1., gap] };
            let mut s = spinning_arm(Some(limits), side);
            s.begin(stamp(0)).unwrap();
            let out = s.advance(&[(2, OFF)]).unwrap();
            assert_eq!(
                out.limits.len(),
                2,
                "gap={gap} side={side} {:?}",
                out.limits
            );
            for event in &out.limits {
                near(event.time, t);
            }
            near(out.limits[0].impulse, side * reduced * incoming);
            near(
                out.limits[1].impulse,
                side * 6. * gap.cos() * omega * omega * (DT - t),
            );
            near(out.axes[0].state.angle, -side * gap);
            near(out.axes[0].state.speed, 0.);
            near(out.impact_j, loss);
            s.begin(stamp(1)).unwrap();
            near(s.hull().angular.z, omega);
            near(s.advance(&[(2, OFF)]).unwrap().impact_j, 0.);
        }
    }
}

#[test]
fn a_turning_hull_catches_a_coasting_arm_at_the_corner_and_keeps_the_support() {
    for gap in [1e-6_f64, 1e-4, 2.25e-4] {
        let inertia = 20. + 12. * gap.sin();
        let reduced = 4. - (4. + 6. * gap.sin()).powi(2) / inertia;
        let omega = 20. / inertia;
        let loss = 120. * gap.sin() / inertia;
        let incoming = (2. * loss / reduced).sqrt();
        let t = 2. * gap / incoming;
        for side in [-1., 1.] {
            let mut b = hull();
            b.angular = Z;
            let face = 2. + 0.5 * gap.cos() + 1.5 * gap.sin();
            let p = face * X + side * 1.5 * Y;
            let h = 0.2 * (Y + Z);
            b.colliders = vec![Collider::cuboid(p - h, p + h + 0.1 * X)].into();
            let mut arm = rotor(2, 1, 2. * X + side * Y);
            arm.mount.pivot = 2. * X;
            let mut s = ship(b, vec![arm]);
            s.begin(stamp(0)).unwrap();
            let out = s.advance(&[(2, OFF)]).unwrap();
            assert!(out.limits.is_empty());
            let mut moment = 0.;
            for c in &out.contacts {
                near(c.time, t);
                let local = DQuat::from_rotation_z(-c.time);
                vec_near(local * c.normal, -X);
                // 从整组质心的直线运动还原接触时刻的活动轴心。
                let center = X + 0.5 * side * Y;
                let world_center = center + Z.cross(center) * t;
                let local_center = X + 0.5 * (gap.sin() * X + side * gap.cos() * Y);
                let point = local * (c.point - world_center) + local_center;
                near(point.x, face);
                near(point.y, side * (1.5 * gap.cos() - 0.5 * gap.sin()));
                let j = local * (c.normal * c.normal_impulse + c.friction_impulse);
                moment += (point - 2. * X).cross(j).z;
            }
            let support = 6. * gap.cos() * omega * omega * (DT - t);
            near(moment, side * (reduced * incoming + support));
            near(out.axes[0].state.angle, -side * gap);
            near(out.axes[0].state.speed, 0.);
            near(out.impact_j, loss);
            s.begin(stamp(1)).unwrap();
            near(s.hull().angular.z, omega);
            let held = s.advance(&[(2, OFF)]).unwrap();
            assert!(!held.contacts.is_empty());
            near(held.impact_j, 0.);
            near(held.axes[0].state.angle, -side * gap);
            near(held.axes[0].state.speed, 0.);
        }
    }
}

#[test]
fn an_arm_reversing_inside_a_tick_must_hit_the_near_stop_and_clear_the_far_one() {
    for side in [-1., 1.] {
        let speed = 0.01;
        let spin = 20. + side * 4. * speed;
        let initial = 10. + side * 4. * speed + 2. * speed * speed;
        for gap in [1e-5_f64, 5e-5] {
            let mut b = hull();
            b.angular = Z;
            let mut arm = rotor(2, 1, 2. * X + side * Y);
            arm.mount.pivot = 2. * X;
            arm.mount.limits = Some(if side > 0. { [-1., gap] } else { [-gap, 1.] });
            let start = State {
                angle: 0.,
                speed: side * speed,
            };
            let mut s = Ship::new(
                b,
                Articulation::new(1, vec![arm]).unwrap(),
                stamp(0),
                &[(2, start)],
            )
            .unwrap();
            s.begin(stamp(0)).unwrap();
            let out = s.advance(&[(2, OFF)]).unwrap();
            let inertia = 20. - 12. * gap.sin();
            let reduced = 4. - (4. - 6. * gap.sin()).powi(2) / inertia;
            let available = initial - spin * spin / (2. * inertia);
            if available > 0. {
                let incoming = (2. * available / reduced).sqrt();
                let t = 2. * gap / (speed + incoming);
                assert!(t < DT);
                assert_eq!(out.limits.len(), 1, "side={side} gap={gap} {out:?}");
                near(out.limits[0].time, t);
                near(out.limits[0].impulse, -side * reduced * incoming);
                near(out.impact_j, available);
            } else {
                assert!(out.limits.is_empty());
                near(out.impact_j, 0.);
            }
            let end = out.axes[0].state;
            assert!(end.speed * side < 0. && end.angle * side < 0.);
            s.begin(stamp(1)).unwrap();
            let w = s.hull().angular.z;
            let d = side * end.angle.sin();
            near((20. - 12. * d) * w + (4. - 6. * d) * end.speed, spin);
            near(
                (10. - 6. * d) * w * w + (4. - 6. * d) * w * end.speed + 2. * end.speed.powi(2),
                initial - out.impact_j,
            );
        }
    }
}

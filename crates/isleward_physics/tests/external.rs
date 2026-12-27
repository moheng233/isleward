use glam::{DQuat, DVec3};
use isleward_physics::{
    Body, Collider, DT, Mass, Pose,
    broad_phase::BroadPhase,
    solver::{
        articulation::{
            Articulation, Command, GroupStep, Joint, Ship, Stamp, advance_group, advance_mixed,
        },
        revolute::{Drive, Link, Motor, Mount, State},
    },
};

const O: DVec3 = DVec3::ZERO;
const X: DVec3 = DVec3::X;
const Y: DVec3 = DVec3::Y;
const Z: DVec3 = DVec3::Z;
const OFF: Drive = Drive {
    target_speed: 0.,
    available_j: 0.,
};

fn stamp(id: u64) -> Stamp {
    Stamp {
        id,
        generation: 7,
        tick: 1,
    }
}

fn near(a: f64, b: f64) {
    assert!((a - b).abs() <= 1e-9, "{a:?} != {b:?}");
}

fn vector(a: DVec3, b: DVec3) {
    assert!((a - b).length() <= 1e-9, "{a:?} != {b:?}");
}

fn body(id: u64, p: DVec3, h: DVec3, kg: f64, fixed: bool) -> Body {
    Body {
        id,
        mass: Mass::cuboid(-h, h, kg),
        colliders: vec![Collider::cuboid(-h, h)].into(),
        pose: Pose {
            translation: p,
            rotation: DQuat::IDENTITY,
        },
        prescribed: fixed,
        sleeping: false,
        linear: O,
        angular: O,
        gravity: O,
    }
}

fn loose(b: Body) -> Ship {
    let id = b.id;
    Ship::rigid(b, stamp(id)).unwrap()
}

fn rotor(base: Body, axis: DVec3, leaves: Vec<Collider>, angle: f64, speed: f64) -> Ship {
    let id = base.id;
    let joint = Joint {
        mount: Mount {
            base_id: id,
            axis,
            pivot: O,
            limits: None,
        },
        link: Link {
            id: id + 1,
            rest: Pose::IDENTITY,
            colliders: leaves.into(),
            mass: Mass::cuboid(-DVec3::ONE, DVec3::ONE, 6.),
        },
        motor: Motor {
            max_torque: 120.,
            loss_w_per_nm2: 0.001,
        },
    };
    let rig = Articulation::new(id, vec![joint]).unwrap();
    let states = [(id + 1, State { angle, speed })];
    if base.prescribed {
        Ship::mounted(base, rig, stamp(id), &states).unwrap()
    } else {
        Ship::new(base, rig, stamp(id), &states).unwrap()
    }
}

fn blades() -> Vec<Collider> {
    let a = 1.5 * X - 0.2 * Y - 0.25 * Z;
    let b = 2. * X + 0.25 * Z;
    vec![Collider::cuboid(a, b), Collider::cuboid(-b, -a)]
}

fn hub(id: u64, p: DVec3, fixed: bool) -> Body {
    body(id, p, DVec3::splat(0.25), 6., fixed)
}

fn begin(ships: &mut [Ship]) {
    for s in ships {
        let receipt = s.begin(s.stamp()).unwrap();
        assert!(
            receipt.is_none(),
            "unexpected deferred response: {receipt:?}"
        );
    }
}

#[test]
fn an_almost_straight_double_arm_couples_coulomb_slip_and_deck_pressure() {
    let dx: f64 = 0.75;
    let a: f64 = 0.375;
    for b in [0.35, 0.4, 0.374, 0.376] {
        let mut base = hub(1, O, true);
        let floor = -(a + b) * Z;
        base.colliders = vec![Collider::cuboid(floor - 3. * X - Y - Z, floor + X + Y)].into();
        let joint = |id, offset, shape| Joint {
            mount: Mount {
                base_id: id - 1,
                pivot: offset,
                axis: -Y,
                limits: None,
            },
            motor: Motor {
                max_torque: 120.,
                loss_w_per_nm2: 0.001,
            },
            link: Link {
                id,
                rest: Pose {
                    translation: offset,
                    ..Pose::IDENTITY
                },
                colliders: vec![shape].into(),
                mass: Mass::cuboid(-DVec3::ONE, DVec3::ONE, 6.),
            },
        };
        let edge = -dx * X - b * Z;
        let pad = DVec3::splat(0.125);
        let joints = vec![
            joint(2, O, Collider::cuboid(-pad, pad)),
            joint(
                3,
                -dx * X - a * Z,
                Collider::cuboid(edge - 0.125 * Y, edge + pad),
            ),
        ];
        let mut rig = Articulation::new(1, joints).unwrap();
        let initial = [
            (
                2,
                State {
                    angle: 0.,
                    speed: 0.,
                },
            ),
            (
                3,
                State {
                    angle: 0.,
                    speed: 2.,
                },
            ),
        ];
        let commands = initial.map(|(id, state)| Command {
            id,
            state,
            drive: OFF,
        });
        let local = rig.step(&base, &commands, O);
        let mut ships = [Ship::mounted(base, rig, stamp(1), &initial).unwrap()];
        begin(&mut ships);
        let result = advance_group(&mut ships, &[(2, OFF), (3, OFF)]).unwrap();

        // 两质心各在本轴上，绝对转角下的惯量为对角阵。末端不穿地要求碰后两段绝对角速互为相反数。
        let inertia = 4. + 6. * (dx * dx + a * a);
        let ratio = 0.65 * (a - b).signum();
        let first = (-dx + ratio * a) / inertia;
        let second = (-dx + ratio * b) / 4.;
        let pressure = -2. / (first + second);
        let omega = first * pressure;
        assert!(pressure > 0. && (a - b) * omega * ratio < 0.);
        impulse(&result, 1, 3, 0., pressure * (Z + ratio * X));
        near(result.axes[0].state.speed, omega);
        near(result.axes[1].state.speed, -2. * omega);
        near(result.impact_j, 8. - 0.5 * (inertia + 4.) * omega.powi(2));
        let tip = result.axes[1].member.pose.point(edge);
        assert!(tip.z > floor.z);

        let local = local.unwrap_or_else(|e| panic!("isolated arm b={b}: {e:?}"));
        let mut applied = O;
        for c in local.contacts {
            assert_eq!((c.first, c.second), (1, 3));
            near(c.time, 0.);
            applied += c.normal * c.normal_impulse + c.friction_impulse;
        }
        vector(applied, pressure * (Z + ratio * X));
        near(local.axes[0].state.speed, omega);
        near(local.axes[1].state.speed, -2. * omega);
        near(local.impact_j, 8. - 0.5 * (inertia + 4.) * omega.powi(2));
    }
}

fn impulse(step: &GroupStep, a: u64, b: u64, time: f64, expected: DVec3) {
    let mut j = O;
    let mut count = 0;
    for r in &step.contacts {
        let sign = if (r.first, r.second) == (a, b) {
            1.
        } else if (r.first, r.second) == (b, a) {
            -1.
        } else {
            continue;
        };
        near(r.time, time);
        assert!(
            r.normal_impulse > 0. && r.friction_impulse.length() <= 0.65 * r.normal_impulse + 1e-12
        );
        near(r.normal.dot(r.friction_impulse), 0.);
        j += sign * (r.normal * r.normal_impulse + r.friction_impulse);
        count += 1;
    }
    assert!(count > 0, "missing {a}-{b}");
    vector(j, expected);
}

#[test]
fn sweeping_paddle_hits_a_free_crate_and_finishes_the_tick_in_the_moving_frame() {
    for fixed in [false, true] {
        for u in [O, 30. * X - 6. * Z + 1.5 * Y] {
            for t in [0., DT / 4., DT / 2., DT * 0.875] {
                let mut base = hub(1, O, fixed);
                let mut target = body(3, 2. * X + 0.25 * Y, DVec3::splat(0.25), 2., false);
                base.linear = u;
                target.linear = u;
                let mut pair = [rotor(base, Z, blades(), -3. * t, 3.), loose(target)];
                begin(&mut pair);
                let s = advance_group(&mut pair, &[(2, OFF)]).unwrap();
                let inv = if fixed { 0. } else { 1. / 12. };
                let j = 6. / (2. * 2. / 4. + inv + 0.5);
                let w = 3. - 2. * j / 4.;
                impulse(&s, 2, 3, t, j * Y);
                near(s.impact_j, 3. * j);
                vector(pair[0].hull().linear, u - inv * j * Y);
                vector(pair[0].hull().angular, O);
                vector(pair[0].members()[0].angular, w * Z);
                near(s.axes[0].state.angle, w * (DT - t));
                vector(pair[1].hull().linear, u + j * 0.5 * Y);
                vector(pair[1].hull().angular, O);
                vector(
                    pair[1].hull().center(),
                    2. * X + 0.25 * Y + DT * u + j * 0.5 * (DT - t) * Y,
                );
                vector(s.axes[0].bearing.linear, (inv * 6. - 1.) * j * Y);
                begin(&mut pair);
                let next = advance_group(&mut pair, &[(2, OFF)]).unwrap();
                assert!(next.contacts.is_empty());
                vector(pair[1].hull().linear, u + j * 0.5 * Y);
            }
        }
    }
}

#[test]
fn crossing_blades_share_both_ships_and_ignore_storage_order() {
    for reverse in [false, true] {
        let t = DT * 0.625;
        let mut ships = [
            rotor(hub(1, O, false), Z, blades(), -3. * t, 3.),
            rotor(hub(3, 4. * X, false), Z, blades(), -3. * t, 3.),
        ];
        if reverse {
            ships.reverse();
        }
        begin(&mut ships);
        let result = advance_group(&mut ships, &[(4, OFF), (2, OFF)]).unwrap();
        let j = 12. / (2. * (1. + 1. / 12.));
        impulse(&result, 2, 4, t, j * Y);
        near(result.impact_j, 6. * j);
        for s in &ships {
            let sign = if s.stamp().id == 1 { -1. } else { 1. };
            vector(s.hull().linear, sign * j / 12. * Y);
            vector(s.hull().angular, O);
            vector(s.members()[0].angular, (3. - j / 2.) * Z);
            assert!(s.pending().is_none());
        }
    }
}

#[test]
fn translating_barrel_is_stopped_by_the_bulkhead_in_the_contact_tick() {
    for speed in [3., 80.] {
        let t = DT * 0.375;
        let mut b = hub(1, O, false);
        b.linear = speed * X;
        let tube = Collider::cuboid(0.5 * X - 0.1 * (Y + Z), 2. * X + 0.1 * (Y + Z));
        let wall = body(3, (2.01 + speed * t) * X, 0.01 * X + Y + Z, 10., true);
        let mut ships = [rotor(b, X, vec![tube], 0., 0.), loose(wall)];
        begin(&mut ships);
        let result = advance_group(&mut ships, &[(2, OFF)]).unwrap();
        impulse(&result, 2, 3, t, 12. * speed * X);
        near(result.impact_j, 6. * speed * speed);
        vector(result.axes[0].bearing.linear, -6. * speed * X);
        vector(ships[0].hull().center(), t * speed * X);
        vector(ships[0].hull().linear, O);
        vector(ships[0].members()[0].linear, O);
        begin(&mut ships);
        let next = advance_group(&mut ships, &[(2, OFF)]).unwrap();
        assert!(next.contacts.is_empty());
        vector(ships[0].hull().center(), t * speed * X);
    }
}

#[test]
fn a_second_impact_reopens_the_first_contact_and_each_exchange_is_counted_once() {
    let mut b = hub(1, O, false);
    b.linear = 6. * X;
    let tube = Collider::cuboid(0.5 * X - 0.25 * (Y + Z), 2. * X + 0.25 * (Y + Z));
    let t1 = DT / 4.;
    let t2 = 3. * DT / 4.;
    let p = 2.25 + 6. * t1;
    let mut ships = [
        rotor(b, X, vec![tube], 0., 0.),
        loose(body(3, p * X, DVec3::splat(0.25), 12., false)),
        loose(body(
            4,
            (p + 0.5 + 3. * (t2 - t1)) * X,
            DVec3::splat(0.25),
            12.,
            false,
        )),
    ];
    begin(&mut ships);
    let result = advance_group(&mut ships, &[(2, OFF)]).unwrap();
    let mut sums = [0.; 3];
    for r in &result.contacts {
        let i = match (r.first, r.second) {
            (2, 3) if r.time < DT / 2. => 0,
            (2, 3) => 1,
            (3, 4) => 2,
            _ => panic!("{r:?}"),
        };
        near(r.time, if i == 0 { t1 } else { t2 });
        sums[i] += r.normal_impulse;
    }
    for (a, b) in sums.into_iter().zip([36., 12., 24.]) {
        near(a, b);
    }
    for s in &ships {
        vector(s.hull().linear, 2. * X);
    }
    vector(
        ships[0].hull().center(),
        (6. * t1 + 3. * (t2 - t1) + 2. * (DT - t2)) * X,
    );
    near(result.impact_j, 144.);
    begin(&mut ships);
}

#[test]
fn a_mixed_step_replays_from_the_same_boundary_when_the_first_crate_reaches_a_second_one() {
    let mut b = hub(1, O, false);
    b.linear = 6. * X;
    let tube = Collider::cuboid(0.5 * X - 0.25 * (Y + Z), 2. * X + 0.25 * (Y + Z));
    let mut ships = [rotor(b, X, vec![tube], 0., 0.)];
    let t1 = DT / 4.;
    let t2 = 3. * DT / 4.;
    let p = 2.25 + 6. * t1;
    let q = p + 0.5 + 3. * (t2 - t1);
    let mut crates = [p, q, 50.].map(|x| body(3, x * X, DVec3::splat(0.25), 12., false));
    crates[1].id = 4;
    crates[2].id = 5;
    let mut broad = BroadPhase::default();
    begin(&mut ships);
    let (step, trace) =
        advance_mixed(&mut ships, &[(2, OFF)], &mut crates, &mut broad, true).unwrap();
    assert!(trace.events.is_empty());
    let mut sums = [0.; 3];
    for r in &step.contacts {
        let i = match (r.first, r.second) {
            (2, 3) if r.time < DT / 2. => 0,
            (2, 3) => 1,
            (3, 4) => 2,
            _ => panic!("{r:?}"),
        };
        near(r.time, if i == 0 { t1 } else { t2 });
        sums[i] += r.normal_impulse;
    }
    for (actual, expected) in sums.into_iter().zip([36., 12., 24.]) {
        near(actual, expected);
    }
    near(step.impact_j, 144.);
    for tick in 1..=3 {
        let x = 6. * t1 + 3. * (t2 - t1) + 2. * (f64::from(tick) * DT - t2);
        for (b, offset) in [
            (ships[0].hull(), 0.),
            (&crates[0], 2.25),
            (&crates[1], 2.75),
        ] {
            vector(b.center(), (x + offset) * X);
            vector(b.linear, 2. * X);
            vector(b.angular, O);
        }
        vector(crates[2].center(), 50. * X);
        begin(&mut ships);
        let (step, _) =
            advance_mixed(&mut ships, &[(2, OFF)], &mut crates, &mut broad, false).unwrap();
        assert!(step.contacts.is_empty());
        near(step.impact_j, 0.);
    }
}

#[test]
fn spinning_cargo_in_the_gap_between_blades_keeps_its_ordinary_free_flight() {
    let mut ships = [rotor(hub(1, O, true), Z, blades(), 0., 1.5)];
    let mut b = body(3, 0.8 * X, DVec3::new(0.18, 0.12, 0.1), 12., false);
    b.linear = 0.25 * Y;
    b.angular = X + 2. * Y + 3. * Z;
    b.gravity = -9.81 * Z;
    let mut cargo = [b.clone()];
    begin(&mut ships);
    let (step, _) = advance_mixed(
        &mut ships,
        &[(2, OFF)],
        &mut cargo,
        &mut BroadPhase::default(),
        false,
    )
    .unwrap();
    assert!(step.contacts.is_empty());
    let root = step.roots.iter().find(|r| r.id == b.id).unwrap();
    vector(root.direct.linear, O);
    vector(root.direct.angular, O);
    vector(cargo[0].angular, b.angular);
    vector(cargo[0].pose.rotation.to_scaled_axis(), b.angular * DT);
    vector(cargo[0].linear, b.linear + DT * b.gravity);
    vector(cargo[0].center(), b.center() + DT * cargo[0].linear);
}

#[test]
#[cfg(feature = "small-steps")]
fn joining_two_crates_does_not_reapply_gravity_to_remote_cargo() {
    let mut b = hub(1, O, false);
    b.linear = 6. * X;
    let tube = Collider::cuboid(0.5 * X - 0.25 * (Y + Z), 2. * X + 0.25 * (Y + Z));
    let mut ships = [rotor(b, X, vec![tube], 0., 0.)];
    let p = 2.25 + 6. * DT / 4.;
    let q = p + 0.5 + 3. * DT / 2.;
    let mut cargo =
        [(3, p), (4, q), (5, 50.)].map(|(id, x)| body(id, x * X, DVec3::splat(0.25), 12., false));
    cargo[2].gravity = -9.81 * Z;
    let mut solver = isleward_physics::solver::small_steps::SmallSteps::default();
    let mut broad = BroadPhase::default();
    for tick in 1..=4 {
        begin(&mut ships);
        let (step, trace) = solver
            .advance_mixed(
                &mut ships,
                &[(2, OFF)],
                &mut cargo,
                &mut broad,
                tick % 2 == 1,
            )
            .unwrap();
        assert!(solver.impulses().is_empty() && trace.events.is_empty());
        near(step.impact_j, if tick == 1 { 144. } else { 0. });
        for item in &cargo[..2] {
            vector(item.linear, 2. * X);
        }
        let n = 4. * f64::from(tick);
        let h = DT / 4.;
        vector(cargo[2].linear, -9.81 * h * n * Z);
        vector(
            cargo[2].center(),
            50. * X - 9.81 * h * h * n * (n + 1.) * 0.5 * Z,
        );
    }
}

#[test]
#[cfg(feature = "small-steps")]
fn joining_the_rotor_only_corrects_overlap_left_by_the_previous_step() {
    use isleward_physics::solver::{revolute::Error, small_steps::SmallSteps};
    let deck = body(1, -0.25 * Z, DVec3::new(3., 3., 0.25), 1000., true);
    let arm = Collider::cuboid(X - Y * 0.3 + Z * 0.30, X * 1.5 + Y * 0.3 + Z * 0.70);
    let mut ships = [rotor(deck, Z, vec![arm], 0., 0.)];
    let mut cargo = [body(
        3,
        0.65 * X + 0.2498 * Z,
        DVec3::splat(0.25),
        12.,
        false,
    )];
    cargo[0].linear = 4. * X;
    let mut solver = SmallSteps::default();
    let mut broad = BroadPhase::default();
    begin(&mut ships);
    let (first, _) = solver
        .advance_mixed(&mut ships, &[(2, OFF)], &mut cargo, &mut broad, false)
        .unwrap();
    assert!(first.roots.iter().all(|r| r.id != 3));
    assert!((0.2498..0.25).contains(&cargo[0].center().z));
    begin(&mut ships);
    let pose = cargo[0].pose;
    let rejected =
        SmallSteps::default().advance_mixed(&mut ships, &[(2, OFF)], &mut cargo, &mut broad, false);
    assert!(matches!(rejected, Err(Error::Interference)));
    assert_eq!(cargo[0].pose, pose);
    let mut moved = cargo.clone();
    moved[0].pose.translation.y += 0.0001;
    let mut edited = cargo.clone();
    std::sync::Arc::make_mut(&mut edited[0].colliders)[0].max.y += 0.0001;
    for mut changed in [moved, edited] {
        let pose = changed[0].pose;
        let rejected =
            solver.advance_mixed(&mut ships, &[(2, OFF)], &mut changed, &mut broad, false);
        assert!(matches!(rejected, Err(Error::Interference)));
        assert_eq!(changed[0].pose, pose);
    }
    let (hit, _) = solver
        .advance_mixed(&mut ships, &[(2, OFF)], &mut cargo, &mut broad, false)
        .unwrap();
    assert!(
        hit.contacts
            .iter()
            .any(|c| c.first == 2 && c.second == 3 && c.normal_impulse > 0.)
    );
    assert!(cargo[0].center().z >= 0.25 - 1e-9);
}

#[test]
fn centered_loose_cargo_spins_up_by_friction_and_never_becomes_welded() {
    for speed in [0., 0.01, 3., -3.] {
        let plate = Collider::cuboid(-X - Y + 0.4 * Z, X + Y + 0.5 * Z);
        let mut cargo = body(3, 0.75 * Z, DVec3::splat(0.25), 6., false);
        cargo.gravity = -9.81 * Z;
        let mut ships = [
            rotor(hub(1, O, true), Z, vec![plate], 0., speed),
            loose(cargo),
        ];
        let j = 6. * 9.81 * DT;
        let cap = 0.65 * j * 0.25 * 2f64.sqrt();
        let mut plate_speed = speed;
        let mut box_speed = 0.;
        for _ in 0..120 {
            begin(&mut ships);
            let result = advance_group(&mut ships, &[(2, OFF)]).unwrap();
            let k = ((plate_speed - box_speed) / (1. / 4. + 1. / 0.25)).clamp(-cap, cap);
            plate_speed -= k / 4.;
            box_speed += k / 0.25;
            impulse(&result, 2, 3, 0., j * Z);
            vector(ships[0].members()[0].angular, plate_speed * Z);
            vector(ships[1].hull().angular, box_speed * Z);
            vector(ships[1].hull().center(), 0.75 * Z);
            vector(result.axes[0].bearing.linear, -j * Z);
        }
        let [_, mut free] = ships;
        free.begin(free.stamp()).unwrap();
        advance_group(std::slice::from_mut(&mut free), &[]).unwrap();
        vector(free.hull().linear, -9.81 * DT * Z);
        vector(free.hull().angular, box_speed * Z);
    }
}

#[test]
fn a_released_turntable_and_its_load_stick_together_below_the_torsion_limit() {
    for sign in [-1., 1.] {
        let omega = sign * 0.15110817752207092;
        let base = body(1, 0.5 * Z, DVec3::new(0.5, 0.5, 0.25), 1000., true);
        let mut plate = body(2, 0.875 * Z, DVec3::new(1., 1., 0.125), 676.171875, false);
        let mut load = body(
            3,
            1.3125 * Z,
            DVec3::new(0.375, 0.375, 0.3125),
            421.875,
            false,
        );
        plate.mass.inertia = glam::DMat3::from_diagonal(DVec3::new(
            256.22117754905497,
            256.22117754905497,
            505.89599609376364,
        ));
        plate.pose.rotation = DQuat::from_rotation_z(0.36);
        load.pose.rotation = DQuat::from_rotation_z(-2.43);
        plate.gravity = -9.81 * Z;
        load.gravity = plate.gravity;
        plate.angular = omega * Z;
        load.angular = omega * Z;
        let base_j = (plate.mass.kg + load.mass.kg) * 9.81 * DT;
        let load_j = load.mass.kg * 9.81 * DT;
        let inertia = plate.mass.inertia.z_axis.z + load.mass.inertia.z_axis.z;
        assert!(inertia * omega.abs() < 0.65 * base_j * 0.5_f64.sqrt());
        assert!(load.mass.inertia.z_axis.z * omega.abs() < 0.65 * load_j * 0.375 * 2_f64.sqrt());
        let mut ships = [loose(base), loose(plate), loose(load)];
        begin(&mut ships);
        let step = advance_group(&mut ships, &[]).unwrap();
        impulse(&step, 1, 2, 0., base_j * Z);
        impulse(&step, 2, 3, 0., load_j * Z);
        let mut torque = O;
        for c in step.contacts {
            assert!(c.friction_impulse.length() <= 0.65 * c.normal_impulse + 1e-12);
            if c.first == 1 {
                torque += c
                    .point
                    .cross(c.normal * c.normal_impulse + c.friction_impulse);
            }
        }
        vector(torque, -inertia * omega * Z);
        near(
            step.impact_j,
            0.5 * inertia * omega.powi(2) + 0.5 * base_j * 9.81 * DT,
        );
        for ship in &ships[1..] {
            vector(ship.hull().angular, O);
            vector(ship.hull().linear, O);
        }
    }
}

#[test]
fn a_refitted_pad_cannot_react_against_axial_rotation_by_roundoff() {
    for tilt in [-6.4e-15, 6.4e-15] {
        for speed in [-2., 2.] {
            let mut base = hub(1, O, true);
            base.gravity = -9.81 * Z;
            let plate = Collider::cuboid(-X - Y + 0.25 * Z, X + Y + 0.5 * Z);
            let axis = DQuat::from_rotation_x(tilt) * Z;
            let mut ships = [rotor(base, axis, vec![plate], 0.8, speed)];
            for _ in 0..60 {
                begin(&mut ships);
                let result = advance_group(&mut ships, &[(2, OFF)]).unwrap();
                assert!(result.contacts.is_empty(), "{:?}", result.contacts);
                vector(result.axes[0].bearing.linear, -6. * 9.81 * DT * Z);
                near(result.axes[0].state.speed, speed);
            }
        }
    }
}

#[test]
fn a_loaded_refit_has_no_axial_leverage_against_its_own_pad() {
    for tilt in [-6.4e-15, 6.4e-15] {
        for speed in [-2., 2.] {
            let mut base = hub(1, O, true);
            base.gravity = -9.81 * Z;
            let plate = Collider::cuboid(-X - Y + 0.25 * Z, X + Y + 0.5 * Z);
            let mut cargo = body(3, 0.75 * Z, DVec3::splat(0.25), 6., false);
            cargo.gravity = base.gravity;
            cargo.angular = speed * Z;
            let axis = DQuat::from_rotation_x(tilt) * Z;
            let table = rotor(base, axis, vec![plate], 0.8, speed);
            let mut ships = [table, loose(cargo)];
            begin(&mut ships);
            let result = advance_group(&mut ships, &[(2, OFF)]).unwrap();
            impulse(&result, 2, 3, 0., 6. * 9.81 * DT * Z);
            vector(result.axes[0].bearing.linear, -12. * 9.81 * DT * Z);
            assert!(result.contacts.iter().all(|c| c.first != 1));
            near(result.axes[0].state.speed, speed);
        }
    }
}

#[test]
fn an_axially_invariant_pad_cannot_brake_a_refitted_rotor_at_existing_depth() {
    for tilt in [-7.5e-14, 7.5e-14] {
        for depth in [5e-14, 2e-12, 2e-10] {
            let mut root = hub(1, O, true);
            root.gravity = -9.81 * Z;
            let plate = Collider::cuboid(-X - Y + (0.25 - depth) * Z, X + Y + 0.5 * Z);
            let joint = Joint {
                mount: Mount {
                    base_id: 1,
                    axis: Z,
                    pivot: O,
                    limits: None,
                },
                motor: Motor {
                    max_torque: 120.,
                    loss_w_per_nm2: 0.001,
                },
                link: Link {
                    id: 2,
                    rest: Pose {
                        rotation: DQuat::from_rotation_x(tilt),
                        translation: O,
                    },
                    mass: Mass::cuboid(-DVec3::ONE, DVec3::ONE, 6.),
                    colliders: vec![plate].into(),
                },
            };
            let rig = Articulation::new(1, vec![joint]).unwrap();
            let state = State {
                angle: 0.8,
                speed: 2.,
            };
            let mut ships = [Ship::mounted(root, rig, stamp(1), &[(2, state)]).unwrap()];
            begin(&mut ships);
            let step = advance_group(&mut ships, &[(2, OFF)]);
            if depth > 1e-10 {
                assert!(matches!(
                    step,
                    Err(isleward_physics::solver::revolute::Error::Interference)
                ));
            } else {
                let report = step.unwrap();
                assert!(report.contacts.is_empty(), "{:?}", report.contacts);
                vector(report.axes[0].bearing.linear, -6. * 9.81 * DT * Z);
                near(report.axes[0].state.speed, state.speed);
            }
        }
    }
}

#[test]
fn a_refitted_bearing_carries_the_existing_contact_without_a_second_impact() {
    for dz in [0., -7e-14, -4e-12, -2e-10] {
        for leaving in [false, true] {
            let plate = Collider::cuboid(-X - Y + 0.4 * Z, X + Y + 0.5 * Z);
            let mut cargo = body(3, (0.75 + dz) * Z, DVec3::splat(0.25), 6., false);
            cargo.gravity = -9.81 * Z;
            if leaving {
                cargo.linear = 2. * Z;
            }
            let mut ships = [rotor(hub(1, O, true), Z, vec![plate], 0., 0.), loose(cargo)];
            begin(&mut ships);
            let result = advance_group(&mut ships, &[(2, OFF)]);
            if dz < -1e-10 {
                assert!(matches!(
                    result,
                    Err(isleward_physics::solver::revolute::Error::Interference)
                ));
                assert_eq!(ships[1].stamp(), stamp(3));
                continue;
            }
            let step = result.unwrap();
            if leaving {
                assert!(step.contacts.is_empty());
                vector(ships[1].hull().linear, (2. - 9.81 * DT) * Z);
            } else {
                impulse(&step, 2, 3, 0., 6. * 9.81 * DT * Z);
                vector(ships[1].hull().linear, O);
                assert!((ships[1].hull().center().z - (0.75 + dz)).abs() < 1e-14);
            }
        }
    }
}

#[test]
fn group_rejects_duplicate_ids_wrong_epoch_and_incomplete_drives_atomically() {
    let mut ships = [
        rotor(hub(1, O, false), Z, blades(), 0., 0.),
        loose(hub(2, 7. * X, false)),
    ];
    begin(&mut ships);
    assert!(advance_group(&mut ships, &[(2, OFF)]).is_err());
    ships[1] = loose(hub(3, 7. * X, false));
    assert!(advance_group(&mut ships, &[(2, OFF)]).is_err());
    begin(&mut ships[1..]);
    assert!(advance_group(&mut ships, &[]).is_err());
    assert!(advance_group(&mut ships, &[(2, OFF), (2, OFF)]).is_err());
    assert_eq!(ships[0].stamp(), stamp(1));
    advance_group(&mut ships, &[(2, OFF)]).unwrap();
    assert!(advance_group(&mut ships, &[(2, OFF)]).is_err());
    begin(&mut ships);
    advance_group(&mut ships[..1], &[(2, OFF)]).unwrap();
    begin(&mut ships[..1]);
    assert!(advance_group(&mut ships, &[(2, OFF)]).is_err());
}

#[test]
fn a_live_motor_pressed_against_another_island_pays_only_for_the_confirmed_hold() {
    let wall = body(3, 2. * X + 0.25 * Y, DVec3::splat(0.25), 10., true);
    let mut ships = [rotor(hub(1, O, true), Z, blades(), 0., 0.), loose(wall)];
    for available_j in [0.06, 0.24, 1., 0.06, 0.] {
        begin(&mut ships);
        let input = Drive {
            target_speed: 3.,
            available_j,
        };
        let s = advance_group(&mut ships, &[(2, input)]).unwrap();
        let j = (available_j * DT / 0.001).sqrt().min(120. * DT);
        let a = &s.axes[0];
        near(a.state.angle, 0.);
        near(a.state.speed, 0.);
        near(a.motor_impulse, j);
        near(a.consumed_j, 0.001 * j * j / DT);
        near(a.loss_j, a.consumed_j);
        assert!(a.consumed_j <= available_j);
        near(s.impact_j, 0.);
        near(s.roots[0].external.angular.z, -j);
        vector(s.roots[1].external.linear, -s.roots[0].external.linear);
        assert!(s.contacts.iter().all(|r| r.time == 0.));
        assert_eq!(s.contacts.is_empty(), j == 0.);
    }
    begin(&mut ships);
    let s = advance_group(
        &mut ships,
        &[(
            2,
            Drive {
                target_speed: -3.,
                available_j: 1.,
            },
        )],
    )
    .unwrap();
    near(s.axes[0].state.speed, -0.5);
    near(s.axes[0].consumed_j, 0.74);
    assert!(s.contacts.is_empty());
}

fn barrel(omega: DVec3, angle: f64, speed: f64) -> Ship {
    let mut hull = hub(1, O, false);
    hull.angular = omega;
    let a = 0.5 * X - 0.2 * Y - 0.125 * Z;
    let b = 2. * X + 0.125 * Z;
    let joint = Joint {
        mount: Mount {
            base_id: 1,
            axis: Z,
            pivot: O,
            limits: None,
        },
        motor: Motor {
            max_torque: 120.,
            loss_w_per_nm2: 0.001,
        },
        link: Link {
            id: 2,
            rest: Pose::IDENTITY,
            mass: Mass::cuboid(a, b + 0.2 * Y, 6.),
            colliders: vec![Collider::cuboid(a, b)].into(),
        },
    };
    Ship::new(
        hull,
        Articulation::new(1, vec![joint]).unwrap(),
        stamp(1),
        &[(2, State { angle, speed })],
    )
    .unwrap()
}

#[test]
fn off_center_barrel_transfers_the_reduced_inertia_and_not_fixed_deck_impulse() {
    for kg in [1., 3., 6.] {
        let mut ships = [
            barrel(O, 0., 3.),
            loose(body(3, 2. * X + 0.25 * Y, DVec3::splat(0.25), kg, false)),
        ];
        begin(&mut ships);
        let result = advance_group(&mut ships, &[(2, OFF)]).unwrap();
        let iz = 6. * (1.5_f64.powi(2) + 0.4_f64.powi(2)) / 12. + 3. * 1.25_f64.powi(2);
        let arm = 2. - 0.625;
        let j = 6. / (1. / kg + 1. / 12. + arm * arm / iz);
        impulse(&result, 2, 3, 0., j * Y);
        near(result.impact_j, 3. * j);
        near(result.axes[0].state.speed, 3. - arm * j / iz);
        vector(ships[1].hull().linear, j / kg * Y);
        vector(result.roots[0].external.linear, -j * Y);
        vector(
            result.roots[0].direct.linear,
            6. * (-j / 12. + 0.625 * arm * j / iz) * Y,
        );
        let hull = &mut ships[0];
        let receipt = hull.begin(hull.stamp()).unwrap().unwrap();
        assert!(receipt.impulse.linear.length() > 1e-6);
        let link = &hull.members()[0];
        vector(
            6. * (hull.hull().linear + link.linear) + j * Y,
            6. * 1.25 * 3. * Y,
        );
        vector(hull.hull().angular, O);
        vector(link.angular, result.axes[0].state.speed * Z);
    }
}

#[test]
fn distant_toi_does_not_subdivide_an_unconnected_turret() {
    let local = || barrel(0.7 * X + 0.41 * Y + 0.8 * Z, 0.15, 2.);
    let mut control = [local()];
    begin(&mut control);
    let reference = advance_group(&mut control, &[(2, OFF)]).unwrap();
    for fraction in [0.25, 0.5, 0.75] {
        let mut a = hub(3, 100. * Y, false);
        a.linear = 3. * X;
        let b = hub(4, a.center() + (0.5 + 3. * DT * fraction) * X, false);
        let mut ships = [loose(b), local(), loose(a)];
        begin(&mut ships);
        let result = advance_group(&mut ships, &[(2, OFF)]).unwrap();
        impulse(&result, 3, 4, DT * fraction, 9. * X);
        let actual = &result.axes[0];
        let expected = &reference.axes[0];
        near(actual.state.angle, expected.state.angle);
        near(actual.state.speed, expected.state.speed);
        vector(actual.member.angular, expected.member.angular);
        vector(actual.member.center(), expected.member.center());
        vector(actual.bearing.linear, expected.bearing.linear);
        vector(
            ships[1].pending().unwrap().impulse.angular,
            control[0].pending().unwrap().impulse.angular,
        );
    }
}

#[test]
fn a_blade_leaving_one_corner_then_hitting_the_other_has_a_new_time_of_impact() {
    let omega = 0.01;
    for delta in [4e-8_f64, 4e-7, 4e-5] {
        let (sin, cos) = delta.sin_cos();
        let face = 2. * cos + 0.05 * sin;
        let arm = 0.05 * cos - 2. * sin;
        let time = 2. * delta / omega;
        let drift = omega * face * Y;
        let blade = Collider::cuboid(0.5 * X - 0.05 * (Y + Z), 2. * X + 0.05 * (Y + Z));
        let start = (face + 0.25) * X - arm * Y - drift * time;
        let mut target = body(3, start, DVec3::splat(0.25), 2., false);
        target.linear = drift;
        let mut pair = [
            rotor(hub(1, O, true), Z, vec![blade], -delta, omega),
            loose(target),
        ];
        begin(&mut pair);
        let s = advance_group(&mut pair, &[(2, OFF)]).unwrap();
        // 法向冲量也会降低桨端切向速度，粘着时两方向的碰后相对点速均为零。
        let i_box = 2. * (0.5 * 0.5 + 0.5 * 0.5) / 12.;
        let xx = 0.5 + arm * arm / 4.;
        let yy = 0.5 + 0.25 * 0.25 / i_box + face * face / 4.;
        let xy = arm * face / 4.;
        let j = omega * arm * (yy * X - xy * Y) / (xx * yy - xy * xy);
        assert!(j.y.abs() < 0.65 * j.x);
        impulse(&s, 2, 3, time, j);
        near(s.axes[0].state.speed, omega - (arm * j.x + face * j.y) / 4.);
        vector(pair[1].hull().linear, drift + 0.5 * j);
        vector(pair[1].hull().angular, -0.25 * j.y / i_box * Z);
        vector(
            pair[1].hull().center(),
            start + drift * DT + 0.5 * j * (DT - time),
        );
    }
}

#[test]
fn an_external_radial_extremum_requires_crossing_not_touching() {
    let r = 2_f64.hypot(0.05);
    for w in [
        std::f64::consts::TAU,
        -std::f64::consts::TAU,
        50. * std::f64::consts::TAU,
    ] {
        for gap in [0., 1e-9, -2.5e-8, -1e-5] {
            let p = (r + gap + 0.125) * X;
            let start = -w.signum() * 0.05;
            let arm = Collider::cuboid(0.5 * X - 0.05 * (Y + Z), 2. * X + 0.05 * (Y + Z));
            let mut pair = [
                rotor(hub(1, O, true), Z, vec![arm], start, w),
                loose(body(3, p, DVec3::splat(0.125), 1., true)),
            ];
            begin(&mut pair);
            let s =
                advance_group(&mut pair, &[(2, OFF)]).unwrap_or_else(|e| panic!("{w} {gap} {e:?}"));
            if gap >= 0. {
                assert!(s.contacts.is_empty());
                near(s.axes[0].state.angle, start + DT * w);
                continue;
            }
            let expected = -w.signum() * (0.05_f64.atan2(2.) + ((r + gap) / r).acos());
            near(s.axes[0].state.angle, expected);
            near(s.axes[0].state.speed, 0.);
            near(s.contacts[0].time, (expected - start) / w);
            near(s.impact_j, 2. * w * w);
            near(s.roots[0].external.angular.z, -4. * w);
        }
    }
}

#[test]
fn prescribed_deck_advances_once_and_receives_both_independent_landings() {
    for reverse in [false, true] {
        let u = 12. * X - 1.5 * Y + 0.25 * Z;
        let mut deck = body(1, -0.25 * Z, 5. * X + Y + 0.25 * Z, 1., true);
        deck.linear = u;
        let drop = |id, x: f64, speed: f64, t: f64| {
            let mut b = hub(id, x * X + (0.25 + speed * t) * Z, false);
            b.linear = u - speed * Z;
            loose(b)
        };
        let mut ships = [
            loose(deck),
            drop(2, -3., 2., 0.75 * DT),
            drop(3, 2., 4., DT / 4.),
        ];
        if reverse {
            ships.reverse();
        }
        begin(&mut ships);
        let s = advance_group(&mut ships, &[]).unwrap();
        impulse(&s, 1, 2, 0.75 * DT, 12. * Z);
        impulse(&s, 1, 3, DT / 4., 24. * Z);
        near(s.impact_j, 60.);
        assert!(s.contacts.windows(2).all(|p| p[0].time <= p[1].time));
        vector(s.roots[0].external.linear, -36. * Z);
        vector(s.roots[0].external.angular, 12. * Y);
        vector(s.roots[0].on_root.linear, -36. * Z);
        for ship in &ships {
            vector(ship.hull().linear, u);
            vector(ship.hull().angular, O);
            let start = match ship.stamp().id {
                1 => -0.25 * Z,
                2 => -3. * X + 0.25 * Z,
                _ => 2. * X + 0.25 * Z,
            };
            vector(ship.hull().center(), start + DT * u);
        }
        begin(&mut ships);
        assert!(advance_group(&mut ships, &[]).unwrap().contacts.is_empty());
    }
}

#[test]
fn simultaneous_opposing_blade_hits_keep_the_couple_and_cancel_only_translation() {
    for fixed in [false, true] {
        for sign in [-1., 1.] {
            let t = DT * 0.375;
            let mut pair = [
                rotor(hub(1, O, fixed), Z, blades(), -3. * t, 3.),
                loose(body(
                    3,
                    sign * (2. * X + 0.25 * Y),
                    DVec3::splat(0.25),
                    2.,
                    false,
                )),
                loose(body(
                    4,
                    -sign * (2. * X + 0.25 * Y),
                    DVec3::splat(0.25),
                    2.,
                    false,
                )),
            ];
            begin(&mut pair);
            let s = advance_group(&mut pair, &[(2, OFF)]).unwrap();
            let j = 6. / (2. * 4. / 4. + 0.5);
            impulse(&s, 2, 3, t, sign * j * Y);
            impulse(&s, 2, 4, t, -sign * j * Y);
            vector(s.roots[0].external.linear, O);
            vector(s.roots[0].external.angular, -4. * j * Z);
            vector(pair[0].hull().linear, O);
            vector(pair[0].hull().angular, O);
            near(s.axes[0].state.speed, 3. - j);
            near(s.impact_j, 6. * j);
            begin(&mut pair);
        }
    }
}

#[test]
fn a_replanned_impact_chain_transfers_momentum_to_a_previously_unreachable_group() {
    let mut a = hub(1, O, false);
    a.linear = 12. * X;
    let mut ships = vec![loose(a)];
    let mut p = 0.;
    for id in 2..=5 {
        p += 0.5 + 12. * DT * 0.2 / (id - 1) as f64;
        ships.push(loose(hub(id, p * X, false)));
    }
    ships.reverse();
    begin(&mut ships);
    let s = advance_group(&mut ships, &[]).unwrap();
    for ship in &ships {
        vector(ship.hull().linear, 2.4 * X);
        vector(ship.hull().angular, O);
    }
    for id in 1..5 {
        let at = s
            .contacts
            .iter()
            .filter(|c| (c.first, c.second) == (id, id + 1));
        let first = at.clone().map(|c| c.time).fold(f64::INFINITY, f64::min);
        near(first, id as f64 * DT / 5.);
        near(
            at.map(|c| c.normal_impulse).sum(),
            6. * 2.4 * (5 - id) as f64,
        );
    }
    near(s.impact_j, 0.5 * 6. * (144. - 5. * 2.4 * 2.4));
    begin(&mut ships);
}

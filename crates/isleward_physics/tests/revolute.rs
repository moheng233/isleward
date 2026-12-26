use glam::{DQuat, DVec3, IVec3};
use isleward_physics::{
    Body, CELL, Collider, DT, Mass, Pose,
    geometry::{Geometry, cell_colliders},
    solver::revolute::{Drive, Error, Link, Motor, Mount, Revolute, State, Stop},
};
use std::f64::consts::{FRAC_PI_2, PI, TAU};
use voxel::{Shape, Symbol, VoxelModel};

const X: DVec3 = DVec3::X;
const Y: DVec3 = DVec3::Y;
const Z: DVec3 = DVec3::Z;
const O: DVec3 = DVec3::ZERO;
const PIVOT: DVec3 = DVec3::new(2., -1., 0.5);
const REST: State = State {
    angle: 0.,
    speed: 0.,
};
const MOTOR: Motor = Motor {
    max_torque: 120.,
    loss_w_per_nm2: 0.001,
};

fn near(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol,
        "{actual} != {expected} ± {tol}"
    );
}

fn vector(actual: DVec3, expected: DVec3) {
    assert!(
        (actual - expected).length() <= 1e-10,
        "{actual:?} != {expected:?}"
    );
}

fn drive(target_speed: f64, available_j: f64) -> Drive {
    Drive {
        target_speed,
        available_j,
    }
}

fn island(q: DQuat, velocity: DVec3) -> Body {
    Body {
        id: 10,
        pose: Pose {
            translation: DVec3::new(16., -8., 2.),
            rotation: q,
        },
        linear: velocity,
        angular: O,
        mass: Mass::default(),
        colliders: [].into(),
        gravity: O,
        prescribed: true,
        sleeping: false,
    }
}

fn mount() -> Mount {
    Mount {
        base_id: 10,
        pivot: PIVOT,
        axis: Z,
        limits: None,
    }
}

fn table(loaded: bool) -> Link {
    let half = X + Y + 0.125 * Z;
    let mut mass = Mass::cuboid(-half, half, 6.);
    let mut pieces = vec![Collider::cuboid(-half, half)];
    if loaded {
        let center = 0.75 * X + 0.25 * Z;
        let half = 0.25 * (X + Y) + 0.125 * Z;
        mass = mass.combined(Mass::cuboid(center - half, center + half, 12.));
        pieces.push(Collider::cuboid(center - half, center + half));
    }
    Link {
        id: 2,
        rest: Pose {
            translation: PIVOT,
            rotation: DQuat::IDENTITY,
        },
        mass,
        colliders: pieces.into(),
    }
}

#[test]
fn the_mounted_workpiece_contributes_mass_moments_and_bearing_load() {
    for loaded in [false, true] {
        let inertia = if loaded { 11.25 } else { 4. };
        let kg = if loaded { 18. } else { 6. };
        for q in [DQuat::IDENTITY, DQuat::from_rotation_x(0.37)] {
            let base = island(q, 30. * X - 2. * Z);
            let g = q * (-9.81 * Z);
            let mut joint = Revolute::new(mount(), table(loaded), MOTOR).unwrap();
            near(joint.inertia(), inertia, 1e-13);
            for sign in [-1., 1.] {
                let step = joint.step(&base, REST, g, drive(sign * 8., 10.)).unwrap();
                let w = sign * 2. / inertia;
                let turn = DQuat::from_rotation_z(w * DT);
                let r = if loaded { 0.5 * X + Z / 6. } else { O };
                let v = q * (w * Z).cross(turn * r);
                near(step.motor_impulse, sign * 2., 1e-13);
                near(step.state.speed, w, 1e-13);
                near(step.state.angle, w * DT, 1e-13);
                near(step.energy.loss_j, 0.24, 1e-13);
                near(step.energy.consumed_j, 0.24 + 2. / inertia, 1e-13);
                assert!(step.stop.is_none());
                let pivot = base.pose.point(PIVOT) + base.linear * DT;
                vector(step.member.center(), pivot + q * (turn * r));
                vector(step.member.linear, base.linear + v);
                vector(step.member.velocity_at(pivot), base.linear);
                vector(step.member.angular, q * (w * Z));
                vector(step.bearing.linear, kg * (g * DT - v));
                // 偏置工件的 Ixz = −12 × 0.75 × 0.25；轴承还要承担横向力矩。
                let hz = if loaded { -2.25 * X } else { O } + inertia * Z;
                let h = (q * r).cross(kg * g * DT) - q * (turn * (w * hz));
                vector(step.bearing.angular, h);
                vector(
                    step.on_root.angular,
                    h + (q * PIVOT).cross(step.bearing.linear),
                );
                vector(step.on_root.linear, step.bearing.linear);
            }
        }
    }
}

#[test]
fn limited_power_braking_reversal_and_counter_rotation_do_not_share_a_motor() {
    let base = island(DQuat::IDENTITY, O);
    let mut a = Revolute::new(mount(), table(false), MOTOR).unwrap();
    let mut b = Revolute::new(
        mount(),
        Link {
            id: 3,
            ..table(false)
        },
        MOTOR,
    )
    .unwrap();
    let left = a.step(&base, REST, O, drive(20., 0.185)).unwrap();
    let right = b.step(&base, REST, O, drive(-20., 0.185)).unwrap();
    near(left.state.speed, 0.25, 1e-13);
    vector(left.on_root.angular + right.on_root.angular, O);
    for step in [&left, &right] {
        assert!(step.energy.consumed_j <= 0.185);
        near(step.energy.consumed_j, 0.185, 1e-13);
        near(step.energy.loss_j, 0.06, 1e-13);
        near(step.bearing.angular.length(), 1., 1e-13);
    }
    let coast = a.step(&base, left.state, O, drive(-10., 0.)).unwrap();
    assert_eq!(coast.state.speed, left.state.speed);
    assert_eq!(coast.energy.consumed_j, 0.);
    vector(coast.on_root.angular, O);
    let reverse = a.step(&base, coast.state, O, drive(-1., 10.)).unwrap();
    near(reverse.state.speed, -0.25, 1e-13);
    near(reverse.energy.braking_j, 0.125, 1e-13);
    near(reverse.energy.consumed_j, 0.365, 1e-13);
    let brake = a.step(&base, reverse.state, O, drive(0., 10.)).unwrap();
    near(brake.state.speed, 0., 1e-13);
    near(brake.energy.consumed_j, 0.06, 1e-13);
    near(brake.energy.braking_j, 0.125, 1e-13);
}

#[test]
fn tilted_axis_feels_gravity_and_holding_is_not_free() {
    let base = island(DQuat::IDENTITY, 10. * Y);
    let mut link = table(false);
    link.rest.translation += X;
    link.rest.rotation = DQuat::from_rotation_x(-FRAC_PI_2);
    let mut joint = Revolute::new(Mount { axis: Y, ..mount() }, link, MOTOR).unwrap();
    near(joint.inertia(), 10., 1e-13);
    let hold = joint.step(&base, REST, -10. * Z, drive(0., 1.)).unwrap();
    near(hold.state.speed, 0., 1e-13);
    near(hold.motor_impulse, -1., 1e-13);
    near(hold.energy.consumed_j, 0.06, 1e-13);
    near(hold.energy.braking_j, 0., 1e-13);
    vector(hold.bearing.angular, Y);
    let fall = joint.step(&base, REST, -10. * Z, drive(0., 0.)).unwrap();
    near(fall.state.speed, 0.1, 1e-13);
    near(fall.bearing.angular.y, 0., 1e-13);
    vector(
        fall.member
            .velocity_at(base.pose.point(PIVOT) + base.linear * DT),
        base.linear,
    );
}

#[test]
fn mechanical_stops_are_unilateral_and_do_not_replay_the_impact() {
    let base = island(DQuat::IDENTITY, O);
    let mut joint = Revolute::new(
        Mount {
            limits: Some([-0.125, 0.125]),
            ..mount()
        },
        table(false),
        MOTOR,
    )
    .unwrap();
    for sign in [-1., 1.] {
        let incoming = State {
            angle: sign * 0.12,
            speed: sign,
        };
        let hit = joint.step(&base, incoming, O, drive(sign, 0.)).unwrap();
        let Some(Stop::Limit { time }) = hit.stop else {
            panic!("{:?}", hit.stop)
        };
        near(time, 0.005, 1e-13);
        assert_eq!(
            hit.state,
            State {
                angle: sign * 0.125,
                speed: 0.
            }
        );
        near(hit.energy.impact_j, 2., 1e-13);
        vector(hit.on_root.angular, sign * 4. * Z);
        let lock = joint.step(&base, hit.state, O, drive(sign, 1.)).unwrap();
        assert_eq!(lock.state, hit.state);
        near(lock.energy.consumed_j, 0.24, 1e-13);
        assert_eq!(lock.energy.impact_j, 0.);
        vector(lock.on_root.angular, O);
        let release = joint.step(&base, hit.state, O, drive(-sign, 1.)).unwrap();
        assert!(release.stop.is_none());
        near(release.state.speed, -sign * 0.5, 1e-13);
    }
}

fn arm() -> Link {
    let min = DVec3::new(0., -0.05, -0.05);
    let max = DVec3::new(2., 0.05, 0.05);
    Link {
        id: 2,
        rest: Pose {
            translation: PIVOT,
            rotation: DQuat::IDENTITY,
        },
        mass: Mass::cuboid(min, max, 3.),
        colliders: [Collider::cuboid(min, max)].into(),
    }
}

fn wall(lift: f64) -> Collider {
    let at = PIVOT + lift * Z;
    Collider::cuboid(
        at + DVec3::new(1.4, -0.01, -0.1),
        at + DVec3::new(1.6, 0.01, 0.1),
    )
}

#[test]
fn midway_self_collision_blocks_the_joint_but_does_not_launch_its_island() {
    let inertia = 4.0025;
    let angle = -(0.05 / 1.4_f64.hypot(0.01)).asin() - 0.01_f64.atan2(1.4);
    for sign in [-1., 1.] {
        for q in [DQuat::IDENTITY, DQuat::from_rotation_x(0.6)] {
            for drift in [O, 30. * X - 4. * Z] {
                let mut base = island(q, drift);
                let mut joint = Revolute::new(mount(), arm(), MOTOR).unwrap();
                let start = State {
                    angle: -sign * PI / 12.,
                    speed: sign * 5. * TAU,
                };
                let idle = drive(start.speed, 0.);
                base.colliders = [wall(0.151)].into();
                let clear = joint.step(&base, start, O, idle).unwrap();
                assert!(clear.stop.is_none());
                near(clear.state.angle, -start.angle, 1e-13);
                base.colliders = [wall(0.)].into();
                let hit = joint.step(&base, start, O, idle).unwrap();
                let Some(Stop::Contact(rows)) = &hit.stop else {
                    panic!("{:?}", hit.stop)
                };
                assert!(!rows.is_empty());
                near(hit.state.angle, sign * angle, 1e-8);
                assert_eq!(hit.state.speed, 0.);
                vector(hit.member.linear, drift);
                let mut j = O;
                let mut h = O;
                for row in rows {
                    assert_eq!((row.first, row.second), (10, 2));
                    near(
                        row.time,
                        (sign * angle - start.angle) / start.speed,
                        DT * 1e-6,
                    );
                    assert!(row.normal_impulse > 0. && row.penetration <= 1e-10);
                    let r = row.point - base.pose.point(PIVOT) - drift * row.time;
                    let p = q.conjugate() * r;
                    near(p.x, 1.4, 1e-8);
                    near(p.y, -sign * 0.01, 1e-8);
                    let impulse = row.normal_impulse * row.normal + row.friction_impulse;
                    j += impulse;
                    h += r.cross(impulse);
                }
                near(h.dot(q * Z), -inertia * start.speed, 1e-10);
                let p0 = q * (3. * start.speed * (DQuat::from_rotation_z(start.angle) * Y));
                vector(hit.bearing.linear, p0 + j);
                vector(hit.bearing.angular, q * (inertia * start.speed * Z) + h);
                vector(hit.on_root.linear, p0);
                vector(
                    hit.on_root.angular,
                    q * (inertia * start.speed * Z) + (q * PIVOT).cross(p0),
                );
                near(
                    hit.energy.impact_j,
                    0.5 * inertia * start.speed.powi(2),
                    1e-9,
                );
                let push = drive(sign, 1.);
                let hold = joint.step(&base, hit.state, O, push).unwrap();
                assert!(
                    matches!(&hold.stop, Some(Stop::Contact(c)) if !c.is_empty() && c[0].time == 0.)
                );
                assert_eq!(hold.state, hit.state);
                near(hold.energy.consumed_j, 0.24, 1e-13);
                near(hold.bearing.angular.dot(q * Z), -2. * sign, 1e-12);
                vector(hold.on_root.linear, O);
                vector(hold.on_root.angular, O);
                let away = joint.step(&base, hold.state, O, drive(-sign, 1.)).unwrap();
                assert!(away.stop.is_none() && away.state.speed * sign < 0.);
                base.colliders = [].into();
                let released = joint.step(&base, hold.state, O, push).unwrap();
                assert!(released.stop.is_none() && released.state.speed * sign > 0.);
            }
        }
    }
}

#[test]
fn invalid_geometry_identity_and_unsupported_roots_fail_before_advancing() {
    let bad_mount = |axis, limits| {
        Revolute::new(
            Mount {
                axis,
                limits,
                ..mount()
            },
            table(false),
            MOTOR,
        )
    };
    assert!(matches!(bad_mount(O, None), Err(Error::Mount)));
    assert!(matches!(bad_mount(Z, Some([2., 1.])), Err(Error::Mount)));
    let mut empty = arm();
    empty.mass = Mass::default();
    assert!(matches!(
        Revolute::new(mount(), empty, MOTOR),
        Err(Error::Link)
    ));
    let mut base = island(DQuat::IDENTITY, O);
    let mut joint = Revolute::new(mount(), arm(), MOTOR).unwrap();
    let input = drive(1., 2.);
    base.id = 11;
    assert!(matches!(
        joint.step(&base, REST, O, input),
        Err(Error::Base)
    ));
    base.id = 10;
    base.angular = Z;
    assert!(matches!(
        joint.step(&base, REST, O, input),
        Err(Error::Base)
    ));
    base.angular = O;
    base.prescribed = false;
    assert!(matches!(
        joint.step(&base, REST, O, input),
        Err(Error::Base)
    ));
    base.prescribed = true;
    assert!(matches!(
        joint.step(&base, REST, O, drive(f64::NAN, 0.)),
        Err(Error::Input)
    ));
    base.colliders = [wall(0.)].into();
    assert!(matches!(
        joint.step(&base, REST, O, input),
        Err(Error::Interference)
    ));
    base.colliders = [].into();
    let step = joint.step(&base, REST, O, input).unwrap();
    near(step.motor_impulse, 2., 1e-13);
}

fn voxel_arm() -> Link {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    for x in 0..16 {
        for y in -1..=0 {
            for z in -1..=0 {
                edit.set(IVec3::new(x, y, z), Symbol::cube(1)).unwrap();
            }
        }
    }
    edit.publish();
    let g = Geometry::compile(&model.snapshot(), None, |_| 512.);
    let min = DVec3::new(1.69, -0.04, CELL);
    let max = DVec3::new(1.81, 0.04, CELL + 0.08);
    let mut leaves = g.colliders();
    leaves.push(Collider::cuboid(min, max));
    Link {
        id: 2,
        rest: Pose {
            translation: PIVOT,
            rotation: DQuat::IDENTITY,
        },
        mass: g.mass().combined(Mass::cuboid(min, max, 4.)),
        colliders: leaves.into(),
    }
}

#[test]
fn voxel_arm_with_a_metric_fitting_balances_thirty_start_stop_cycles() {
    let inertia = 64. * (4. / 3. + 0.25 * 0.25 / 12.)
        + 4. * (1.75 * 1.75 + (0.12 * 0.12 + 0.08 * 0.08) / 12.);
    let mut joint = Revolute::new(mount(), voxel_arm(), MOTOR).unwrap();
    near(joint.inertia(), inertia, 1e-12);
    let mut base = island(DQuat::IDENTITY, 30. * X - 3. * Y);
    let mut shaft = REST;
    let mut net = 0.;
    for i in 0..3600 {
        let target = [0.25, 0., -0.25, 0.][(i / 30) % 4];
        let step = joint.step(&base, shaft, O, drive(target, 1.)).unwrap();
        assert!(step.stop.is_none() && step.energy.consumed_j <= 1.);
        assert!(step.motor_impulse.abs() <= MOTOR.max_torque * DT);
        near(step.bearing.angular.z, -step.motor_impulse, 1e-11);
        near(step.member.mass.kg, 68., 1e-12);
        let energy = step.energy;
        let work = energy.consumed_j - energy.loss_j - energy.braking_j;
        near(
            work,
            0.5 * inertia * (step.state.speed.powi(2) - shaft.speed.powi(2)),
            1e-12,
        );
        net += work;
        shaft = step.state;
        base.pose.translation += base.linear * DT;
        vector(step.member.velocity_at(base.pose.point(PIVOT)), base.linear);
        if i % 30 == 29 {
            near(shaft.speed, target, 1e-13);
        }
    }
    near(net, 0., 1e-10);
    near(shaft.angle, 0., 1e-12);
}

#[test]
fn a_new_voxel_can_stop_the_fitting_without_blocking_the_underlying_arm() {
    let mut base = island(DQuat::IDENTITY, 30. * X);
    let mut joint = Revolute::new(mount(), voxel_arm(), MOTOR).unwrap();
    let start = State {
        angle: -PI / 12.,
        speed: 5. * TAU,
    };
    let coast = drive(start.speed, 0.);
    for (layer, blocked) in [(2, false), (1, true), (2, false)] {
        let cell = IVec3::new(29, -8, 4 + layer);
        base.colliders = cell_colliders(cell, Symbol::cube(1)).into();
        let step = joint.step(&base, start, O, coast).unwrap();
        if !blocked {
            assert!(step.stop.is_none());
            continue;
        }
        // 构件顶角的 y 首次到达 0；下方横梁仅在 z = CELL 相切。
        let contact_angle = -0.04_f64.atan2(1.69);
        near(step.state.angle, contact_angle, 1e-8);
        let Some(Stop::Contact(rows)) = step.stop else {
            panic!()
        };
        assert!(!rows.is_empty());
        for row in rows {
            let p = row.point - base.pose.point(PIVOT) - base.linear * row.time;
            near(p.y, 0., 1e-8);
            near(p.x, 1.69_f64.hypot(0.04), 1e-8);
            assert!(p.z >= CELL - 1e-8);
        }
    }
}

#[test]
fn axial_tangency_does_not_hide_a_thin_overlapping_stop() {
    for sign in [-1., 1.] {
        let mut base = island(DQuat::from_rotation_x(0.3), 30. * Y);
        let start = State {
            angle: -sign * PI / 12.,
            speed: sign * 5. * TAU,
        };
        let mut joint = Revolute::new(mount(), arm(), MOTOR).unwrap();
        let coast = drive(start.speed, 0.);
        for dz in [0., 2.5e-8, -2.5e-8, 0.] {
            base.colliders = [wall(sign * (0.15 + dz))].into();
            let step = joint.step(&base, start, O, coast).unwrap();
            if dz < 0. {
                let Some(Stop::Contact(rows)) = step.stop else {
                    panic!("missing side contact")
                };
                let angle = -(0.05 / 1.4_f64.hypot(0.01)).asin() - 0.01_f64.atan2(1.4);
                near(step.state.angle, sign * angle, 1e-8);
                assert!(rows.iter().all(|r| r.normal_impulse > 0.));
            } else {
                assert!(step.stop.is_none(), "sign={sign} dz={dz} {:?}", step.stop);
                near(step.state.angle, -start.angle, 1e-13);
            }
        }
    }
}

#[test]
fn only_a_crossing_of_the_radial_extremum_can_stop_the_arm() {
    let radius = 2_f64.hypot(0.05);
    let mut joint = Revolute::new(mount(), arm(), MOTOR).unwrap();
    let mut base = island(DQuat::from_rotation_y(0.61), -15. * X + 42. * Z);
    for speed in [TAU, -TAU, TAU * 50.] {
        let state = State {
            angle: -speed.signum() * 0.05,
            speed,
        };
        for gap in [-2.5e-8, 0., 1e-9, -1e-5] {
            let center = PIVOT + X * (radius + gap + 0.125);
            base.colliders = [Collider::cuboid(center - 0.125, center + 0.125)].into();
            let step = joint.step(&base, state, O, drive(speed, 0.)).unwrap();
            if gap >= 0. {
                assert!(step.stop.is_none(), "{speed} {gap} {:?}", step.stop);
                near(step.state.angle, state.angle + speed * DT, 1e-13);
                assert_eq!(step.energy.impact_j, 0.);
                continue;
            }
            let Some(Stop::Contact(rows)) = step.stop else {
                panic!("missed: {speed} {gap}")
            };
            let theta = -speed.signum() * (0.05_f64.atan2(2.) + ((radius + gap) / radius).acos());
            near(rows[0].time, (theta - state.angle) / speed, DT * 1e-6);
            near(step.state.angle, theta, 1e-8);
            let lever = (-gap * (2. * radius + gap)).sqrt();
            let impulse: f64 = rows.iter().map(|c| c.normal_impulse).sum();
            let expected = 4.0025 * speed.abs();
            near(impulse * lever, expected, 1e-7 * expected);
        }
    }
}

#[test]
fn spinning_tangent_to_a_voxel_ramp_has_no_normal_approach() {
    let mut base = island(DQuat::IDENTITY, 5. * Y);
    base.colliders = cell_colliders(
        IVec3::ZERO,
        Symbol::from_geometry(Shape::RampUpXPos as u8, 1),
    )
    .into();
    let pivot = DVec3::splat(CELL / 2.);
    let rotation = DQuat::from_rotation_y(PI / 4.);
    let min = -0.02 * (X + Y);
    let max = DVec3::splat(0.02);
    for axis in [(X + Z).normalize(), rotation * Z] {
        let link = Link {
            id: 2,
            rest: Pose {
                translation: pivot,
                rotation,
            },
            mass: Mass::cuboid(min, max, 0.5),
            colliders: [Collider::cuboid(min, max)].into(),
        };
        let mut joint = Revolute::new(
            Mount {
                pivot,
                axis,
                ..mount()
            },
            link,
            MOTOR,
        )
        .unwrap();
        for speed in [-TAU, TAU] {
            let mut state = State { angle: 0., speed };
            for tick in 1..=60 {
                let step = joint.step(&base, state, O, drive(speed, 0.)).unwrap();
                assert!(step.stop.is_none(), "{axis:?} tick={tick} {:?}", step.stop);
                near(step.state.angle, speed * tick as f64 * DT, 1e-13);
                vector(step.on_root.linear, O);
                vector(step.on_root.angular, O);
                state = step.state;
            }
        }
    }
}

#[test]
fn shifting_the_mount_along_the_same_shaft_only_transports_the_bearing_moment() {
    let q = DQuat::from_rotation_x(0.61);
    let mut base = island(q, 30. * X - 2. * Z);
    let mut reference = Revolute::new(mount(), arm(), MOTOR).unwrap();
    for offset in [-3.5 * Z, 2.25 * Z] {
        let mut shifted = Revolute::new(
            Mount {
                pivot: PIVOT + offset,
                ..mount()
            },
            arm(),
            MOTOR,
        )
        .unwrap();
        near(shifted.inertia(), reference.inertia(), 1e-13);
        for blocked in [false, true] {
            base.colliders = if blocked {
                [wall(0.)].into()
            } else {
                [].into()
            };
            for sign in [-1., 1.] {
                let state = State {
                    angle: -sign * PI / 12.,
                    speed: sign * TAU * 5.,
                };
                let input = drive(0., 3.);
                let a = reference.step(&base, state, -9.81 * Z, input).unwrap();
                let b = shifted.step(&base, state, -9.81 * Z, input).unwrap();
                assert_eq!(a.stop.is_some(), blocked);
                assert_eq!(b.stop.is_some(), blocked);
                near(a.state.angle, b.state.angle, 1e-12);
                near(a.state.speed, b.state.speed, 1e-12);
                vector(a.member.center(), b.member.center());
                vector(a.member.linear, b.member.linear);
                vector(a.on_root.linear, b.on_root.linear);
                vector(a.on_root.angular, b.on_root.angular);
                vector(a.bearing.linear, b.bearing.linear);
                vector(
                    a.bearing.angular - (q * offset).cross(a.bearing.linear),
                    b.bearing.angular,
                );
            }
        }
    }
}

#[test]
fn a_skew_inertia_cannot_model_a_rigid_member() {
    let mut link = arm();
    link.mass.inertia.x_axis.y += 1.;
    assert!(matches!(
        Revolute::new(mount(), link, MOTOR),
        Err(Error::Link)
    ));
}

#[test]
fn an_overflowing_spin_cannot_publish_a_nonfinite_reaction() {
    let base = island(DQuat::IDENTITY, O);
    let mut joint = Revolute::new(mount(), arm(), MOTOR).unwrap();
    let spin = State {
        speed: f64::MAX,
        ..REST
    };
    assert!(matches!(
        joint.step(&base, spin, O, drive(0., 0.)),
        Err(Error::Input)
    ));
    let valid = joint.step(&base, REST, O, drive(1., 2.)).unwrap();
    near(valid.motor_impulse, 2., 1e-13);
}

use glam::{DQuat, DVec3};
use isleward_physics::{
    Body, Collider, DT, Mass, Pose,
    solver::{
        articulation::{Articulation, Command, Joint, Step},
        revolute::{Drive, Error, Link, Motor, Mount, State},
    },
};
use std::f64::consts::PI;

const X: DVec3 = DVec3::X;
const Y: DVec3 = DVec3::Y;
const Z: DVec3 = DVec3::Z;
const O: DVec3 = DVec3::ZERO;
const MOTOR: Motor = Motor {
    max_torque: 120.,
    loss_w_per_nm2: 0.001,
};

fn near(a: f64, b: f64) {
    assert!((a - b).abs() <= 1e-10, "{a} != {b}");
}

fn vector(a: DVec3, b: DVec3) {
    assert!((a - b).length() <= 1e-9, "{a:?} != {b:?}");
}

fn base(q: DQuat, linear: DVec3, walls: Vec<Collider>) -> Body {
    Body {
        id: 1,
        pose: Pose {
            translation: 13. * X - 21. * Y,
            rotation: q,
        },
        prescribed: true,
        sleeping: false,
        linear,
        angular: O,
        gravity: O,
        mass: Mass::default(),
        colliders: walls.into(),
    }
}

fn joint(id: u64, pivot: DVec3, axis: DVec3, center: DVec3, half: DVec3, kg: f64) -> Joint {
    Joint {
        mount: Mount {
            base_id: id - 1,
            pivot,
            axis,
            limits: None,
        },
        motor: MOTOR,
        link: Link {
            id,
            rest: Pose {
                translation: center,
                ..Pose::IDENTITY
            },
            mass: Mass::cuboid(-half, half, kg),
            colliders: vec![Collider::cuboid(-half, half)].into(),
        },
    }
}

fn command(id: u64, angle: f64, speed: f64, target_speed: f64, available_j: f64) -> Command {
    Command {
        id,
        state: State { angle, speed },
        drive: Drive {
            target_speed,
            available_j,
        },
    }
}

fn coax(count: u64) -> Vec<Joint> {
    (2..2 + count)
        .map(|i| joint(i, O, Z, 2. * Z, DVec3::splat(0.5), 6.))
        .collect()
}

#[test]
fn an_idle_hinge_under_a_turning_stage_transmits_load_at_its_stop() {
    let island = base(DQuat::IDENTITY, O, vec![]);
    let mut joints = coax(1);
    let mut arm = joint(3, 2. * X, Z, 2. * X + Y, DVec3::splat(0.5), 6.);
    arm.mount.limits = Some([0., 1.]);
    joints.push(arm);
    let mut rig = Articulation::new(1, joints).unwrap();
    let mut input = vec![command(2, 0., 1., 0., 0.), command(3, 0., 0., 0., 0.)];
    for tick in 1..=60 {
        let out = rig.step(&island, &input, O).unwrap();
        near(out.axes[0].state.angle, tick as f64 * DT);
        near(out.axes[0].state.speed, 1.);
        near(out.axes[1].state.angle, 0.);
        near(out.axes[1].state.speed, 0.);
        assert_eq!(out.limits.len(), 1);
        assert_eq!(out.limits[0].id, 3);
        near(out.limits[0].impulse, 12. * DT);
        near(out.impact_j, 0.);
        near(out.on_root.angular.z, 0.);
        input = replay(&out, 0., 0.);
    }
}

fn barrel() -> Vec<Joint> {
    vec![
        joint(2, O, Z, -3. * Z, DVec3::splat(0.5), 6.),
        joint(3, 3. * Z, Y, 3. * Z + X, X + 0.125 * (Y + Z), 12.),
    ]
}

fn replay(step: &Step, target: f64, budget: f64) -> Vec<Command> {
    step.axes
        .iter()
        .map(|a| command(a.member.id, a.state.angle, a.state.speed, target, budget))
        .collect()
}

#[test]
fn internal_motor_counter_rotates_the_stage_without_pushing_the_root() {
    let island = base(DQuat::IDENTITY, O, vec![]);
    for depth in [2, 3, 10] {
        let mut chain = coax(depth);
        chain.reverse();
        let mut rig = Articulation::new(1, chain).unwrap();
        let mut input: Vec<_> = (2..depth + 2)
            .map(|id| command(id, 0., 0., 20., if id == depth + 1 { 10. } else { 0. }))
            .collect();
        input.reverse();
        let out = rig.step(&island, &input, O).unwrap();
        assert_eq!(out.axes.len(), depth as usize);
        vector(out.on_root.angular, O);
        vector(out.on_root.linear, O);
        for (i, a) in out.axes.iter().enumerate() {
            let end = depth as usize - i;
            let speed = match end {
                1 => 4.,
                2 => -2.,
                _ => 0.,
            };
            near(a.state.speed, speed);
            near(a.state.angle, speed * DT);
            vector(
                a.member.angular,
                match end {
                    1 => 2. * Z,
                    2 => -2. * Z,
                    _ => O,
                },
            );
            vector(a.bearing.angular, if end == 1 { -2. * Z } else { O });
            near(a.consumed_j, if end == 1 { 4.24 } else { 0. });
        }
    }
}

#[test]
fn holding_the_pitch_load_uses_power_and_transmits_weight_through_yaw() {
    let mut rig = Articulation::new(1, barrel()).unwrap();
    let q = DQuat::from_rotation_x(0.4);
    let island = base(q, 30. * X, vec![]);
    let input = [command(2, 0., 0., 0., 10.), command(3, 0., 0., 0., 10.)];
    let g = q * (-9.81 * Z);
    let step = rig.step(&island, &input, g).unwrap();
    let [yaw, pitch] = step.axes.as_slice() else {
        panic!()
    };
    let j = 12. * 9.81 * DT;
    near(pitch.motor_impulse, -j);
    near(pitch.consumed_j, 0.001 * j * j / DT);
    near(yaw.consumed_j, 0.);
    near(pitch.state.speed, 0.);
    vector(pitch.bearing.linear, 12. * DT * g);
    vector(yaw.bearing.linear, 18. * DT * g);
    vector(yaw.bearing.angular, q * (j * Y));
    vector(step.on_root.angular, q * (j * Y));
    vector(pitch.member.center(), island.pose.point(X) + 30. * DT * X);
    let loose = rig.step(&island, &replay(&step, 0., 0.), g).unwrap();
    near(loose.axes[1].state.speed, j / 16.0625);
    near(loose.axes[1].consumed_j, 0.);
}

fn walls(side: f64) -> Vec<Collider> {
    vec![
        Collider::cuboid(
            DVec3::new(0.55, side, -0.1),
            DVec3::new(0.85, side + 0.05, 0.1),
        ),
        Collider::cuboid(
            DVec3::new(0.55, -0.1, -side - 0.05),
            DVec3::new(0.85, 0.1, -side),
        ),
    ]
}

fn balanced() -> Vec<Joint> {
    let mut links = barrel();
    links[1] = joint(3, 3. * Z, Y, 3. * Z, DVec3::ONE, 6.);
    links
}

#[test]
fn yaw_and_pitch_hit_the_bridge_together_then_stall_without_replaying_the_impact() {
    let w = 10. * PI;
    for (q, u) in [
        (DQuat::IDENTITY, O),
        (DQuat::from_scaled_axis(0.6 * X - 0.3 * Z), 30. * Y - X),
    ] {
        let mut rig = Articulation::new(1, balanced()).unwrap();
        let root = base(q, u, walls(1.));
        let fired = [2, 3].map(|id| command(id, -w * DT / 2., w, w, 0.));
        let result = rig.step(&root, &fired, O).unwrap();
        let mut total = O;
        for c in &result.contacts {
            assert_eq!((c.first, c.second), (1, 3));
            near(c.time, DT / 2.);
            assert!(c.normal_impulse > 0.);
            let p = root.pose.local(c.point - u * c.time);
            total += p.cross(q.conjugate() * (c.normal * c.normal_impulse + c.friction_impulse));
        }
        near(total.z, -5. * w);
        near(total.y, -4. * w);
        near(result.impact_j, 4.5 * w * w);
        let pitch_start = DQuat::from_rotation_z(-w * DT / 2.) * Y;
        vector(
            result.on_root.angular,
            q * (w * (5. * Z + 4. * pitch_start)),
        );
        vector(
            result.axes[0].bearing.angular,
            result.on_root.angular + q * total,
        );
        vector(
            result.axes[1].bearing.angular,
            q * (4. * w * (Z + pitch_start) + total),
        );
        vector(result.on_root.linear, O);
        for a in &result.axes {
            near(a.state.angle, 0.);
            near(a.state.speed, 0.);
            assert!(a.bearing.linear.length() > 1.);
        }
        let held = rig.step(&root, &replay(&result, w, 1.), O).unwrap();
        vector(held.on_root.angular, O);
        vector(held.on_root.linear, O);
        near(held.impact_j, 0.);
        assert!(!held.contacts.is_empty());
        for a in &held.axes {
            near(a.motor_impulse, 2.);
            near(a.consumed_j, 0.24);
            near(a.state.speed, 0.);
            near(a.bearing.angular.dot(q * Y), -2.);
            near(a.bearing.angular.dot(q * Z), -2.);
        }
        let free = rig
            .step(&base(q, u, vec![]), &replay(&held, w, 1.), O)
            .unwrap();
        near(free.axes[0].state.speed, 0.4);
        near(free.axes[1].state.speed, 0.5);
    }
}

#[test]
fn a_slewing_eccentric_barrel_hits_both_faces_with_the_inertia_at_contact() {
    let pitch_inertia = 16.0625;
    let yaw_end = 1. + pitch_inertia;
    for (pitch, yaw_rate, pitch_rate) in [(-0.025_f64, 3.5, 4.), (-0.08, 8., 12.)] {
        let yaw_start = 1. + pitch_inertia * pitch.cos().powi(2) + 0.125 * pitch.sin().powi(2);
        let p = yaw_start * yaw_rate;
        let k = 0.5 * (p * yaw_rate + pitch_inertia * pitch_rate * pitch_rate);
        let incoming = ((2. * k - p * p / yaw_end) / pitch_inertia).sqrt();
        let time = -2. * pitch / (pitch_rate + incoming);
        let yaw = -0.5 * time * (yaw_rate + p / yaw_end);
        assert!(time > 0. && time < DT);
        let q = DQuat::from_scaled_axis(0.2 * Z - 0.6 * X);
        let u = 30. * Y - X;
        let root = base(q, u, walls(0.125));
        let mut rig = Articulation::new(1, barrel()).unwrap();
        let input = [
            command(3, pitch, pitch_rate, 0., 0.),
            command(2, yaw, yaw_rate, 0., 0.),
        ];
        let hit = rig.step(&root, &input, O).unwrap();
        let mut moment = O;
        let mut faces = [0.; 2];
        for row in &hit.contacts {
            assert_eq!((row.first, row.second), (1, 3));
            near(row.time, time);
            let local = root.pose.local(row.point - row.time * u);
            let normal = q.conjugate() * row.normal;
            let face = usize::from(normal.z > 0.5);
            vector(normal, [-Y, Z][face]);
            near(local.dot(normal), -0.125);
            faces[face] += row.normal_impulse;
            moment +=
                local.cross(normal * row.normal_impulse + q.conjugate() * row.friction_impulse);
        }
        assert!(faces.iter().all(|&j| j > 0.));
        near(moment.z, -p);
        near(moment.y, -pitch_inertia * incoming);
        near(hit.impact_j, k);
        for a in &hit.axes {
            near(a.state.speed, 0.);
            near(a.state.angle, 0.);
            assert!(a.bearing.linear.length() > 1.);
        }
        let mut next = root;
        next.pose.translation += u * DT;
        let blocked = rig.step(&next, &replay(&hit, 2., 1.), O).unwrap();
        near(blocked.impact_j, 0.);
        for a in &blocked.axes {
            near(a.consumed_j, 0.24);
            near(a.state.speed, 0.);
        }
        next.colliders = Vec::new().into();
        next.pose.translation += u * DT;
        let clear = rig.step(&next, &replay(&blocked, 2., 1.), O).unwrap();
        assert!(clear.contacts.is_empty());
        assert!(
            clear
                .axes
                .iter()
                .all(|a| a.state.speed > 0. && a.state.angle > 0.)
        );
    }
}

#[test]
fn first_limit_releases_the_other_axis_to_complete_the_remainder() {
    let mut joints = balanced();
    joints[0].mount.limits = Some([-1., 0.]);
    joints[1].mount.limits = Some([-1., 0.]);
    let mut rig = Articulation::new(1, joints).unwrap();
    let free = [
        command(2, -DT / 2., 2., 0., 0.),
        command(3, -3. * DT, 4., 0., 0.),
    ];
    let step = rig
        .step(&base(DQuat::IDENTITY, O, vec![]), &free, O)
        .unwrap();
    assert_eq!(step.limits.len(), 2);
    near(step.limits[0].time, DT / 4.);
    near(step.limits[1].time, 3. * DT / 4.);
    near(step.limits[0].impulse, -10.);
    near(step.limits[1].impulse, -16.);
    near(step.impact_j, 42.);
    for a in &step.axes {
        near(a.state.angle, 0.);
        near(a.state.speed, 0.);
    }
}

#[test]
fn a_barrel_against_both_faces_loads_both_bearings_without_root_thrust() {
    let mut rig = Articulation::new(1, barrel()).unwrap();
    let input = [2, 3].map(|id| command(id, 0., 0., 2., 1.));
    let step = rig
        .step(&base(DQuat::IDENTITY, O, walls(0.125)), &input, O)
        .unwrap();
    assert!(step.contacts.iter().all(|c| c.time == 0.));
    assert!(step.contacts.iter().any(|c| c.normal == -Y));
    assert!(step.contacts.iter().any(|c| c.normal == Z));
    for a in &step.axes {
        near(a.state.speed, 0.);
        near(a.consumed_j, 0.24);
        near(a.bearing.angular.dot(Y), -2.);
        near(a.bearing.angular.dot(Z), -2.);
    }
    vector(step.on_root.angular, O);
    vector(step.on_root.linear, O);
}

#[test]
fn missing_parents_cycles_duplicate_ids_and_stale_controls_are_not_a_partial_assembly() {
    let mut cycle = barrel();
    cycle[0].mount.base_id = 3;
    assert!(matches!(Articulation::new(1, cycle), Err(Error::Mount)));
    let mut orphan = barrel();
    orphan.remove(0);
    assert!(Articulation::new(1, orphan).is_err());
    let mut duplicate = barrel();
    duplicate[1].link.id = 2;
    assert!(Articulation::new(1, duplicate).is_err());
    let mut rig = Articulation::new(1, barrel()).unwrap();
    let wrong = [command(2, 0., 0., 0., 0.); 2];
    assert!(matches!(
        rig.step(&base(DQuat::IDENTITY, O, vec![]), &wrong, O),
        Err(Error::Input)
    ));
}

#[test]
fn one_limit_charges_only_copper_while_the_other_axis_does_work() {
    let mut joints = balanced();
    joints[0].mount.limits = Some([-1., 0.]);
    let mut rig = Articulation::new(1, joints).unwrap();
    for (budget, impulse) in [(0.06, 1.), (0.24, 2.), (1., 2.)] {
        let input = [command(2, 0., 0., 3., budget), command(3, 0., 0., 3., 1.)];
        let result = rig
            .step(&base(DQuat::IDENTITY, O, vec![]), &input, O)
            .unwrap();
        let blocked = &result.axes[0];
        let free = &result.axes[1];
        near(blocked.state.speed, 0.);
        near(blocked.motor_impulse, impulse);
        near(blocked.consumed_j, impulse * impulse * 0.06);
        assert!(blocked.consumed_j <= budget);
        near(result.impact_j, 0.);
        assert_eq!(result.limits.len(), 1);
        near(result.limits[0].impulse, -impulse);
        near(free.state.speed, 0.5);
        near(free.consumed_j, 0.74);
        vector(result.on_root.angular, -2. * Y);
    }
}

#[test]
fn opposing_arms_exchange_one_impact_without_propelling_their_parent() {
    let mut left = joint(2, -Y, Z, X - Y, X + 0.125 * (Y + Z), 12.);
    let mut right = joint(3, Y, Z, X + Y, X + 0.125 * (Y + Z), 12.);
    right.mount.base_id = 1;
    let speed = 40.;
    let first = (1. / 2f64.hypot(0.125)).asin() - (0.125_f64 / 2.).atan();
    let start = first - speed * DT * 0.5;
    let input = [
        command(2, start, speed, 0., 0.),
        command(3, -start, -speed, 0., 0.),
    ];
    left.motor.max_torque = 0.;
    let mut rig = Articulation::new(1, vec![right, left]).unwrap();
    let out = rig
        .step(&base(DQuat::IDENTITY, O, vec![]), &input, O)
        .unwrap();
    assert!(!out.contacts.is_empty());
    for c in &out.contacts {
        assert_eq!((c.first, c.second), (2, 3));
        near(c.time, DT / 2.);
        near(c.point.y, -21.);
    }
    let [a, b] = out.axes.as_slice() else {
        panic!()
    };
    near(a.state.angle, first);
    near(b.state.angle, -first);
    near(a.state.speed, 0.);
    near(b.state.speed, 0.);
    near(out.impact_j, 16.0625 * speed * speed);
    vector(out.on_root.angular, O);
    vector(out.on_root.linear, -24. * speed * start.sin() * X);
    vector(a.bearing.linear + b.bearing.linear, out.on_root.linear);
}

#[test]
fn a_coasting_barrel_conserves_yaw_momentum_as_pitch_changes_the_inertia() {
    let mut rig = Articulation::new(1, barrel()).unwrap();
    let mut input = vec![command(2, 0., 2., 0., 0.), command(3, 0., 3., 0., 0.)];
    let island = base(DQuat::IDENTITY, O, vec![]);
    let mut range: f64 = 0.;
    for _ in 0..600 {
        let out = rig.step(&island, &input, O).unwrap();
        let yaw = out.axes[0].state;
        let pitch = out.axes[1].state;
        let iz = 1. + 16.0625 * pitch.angle.cos().powi(2) + 0.125 * pitch.angle.sin().powi(2);
        near(yaw.speed * iz, 2. * 17.0625);
        near(
            0.5 * (yaw.speed.powi(2) * iz + pitch.speed.powi(2) * 16.0625),
            2. * 17.0625 + 4.5 * 16.0625,
        );
        near(out.on_root.angular.z, 0.);
        assert!(out.contacts.is_empty());
        range = range.max(yaw.speed);
        input = replay(&out, 0., 0.);
    }
    assert!(range > 4.);
}

#[test]
fn eccentric_weight_goes_through_every_mount_only_once() {
    let q = DQuat::from_scaled_axis(0.43 * Y - 0.22 * Z);
    for n in [2, 3, 10] {
        let mut parts = coax(n);
        parts.last_mut().unwrap().link.rest.translation += X;
        let mut rig = Articulation::new(1, parts).unwrap();
        let input: Vec<_> = (2..n + 2).map(|i| command(i, 0., 0., 0., 0.)).collect();
        let result = rig
            .step(&base(q, 25. * X, vec![]), &input, q * (-9.81 * Z))
            .unwrap();
        let j = 6. * DT * 9.81;
        for (i, axis) in result.axes.iter().enumerate() {
            vector(axis.bearing.linear, q * (-(n as f64 - i as f64) * j * Z));
            vector(axis.bearing.angular, q * (j * Y));
            near(axis.motor_impulse, 0.);
            near(axis.consumed_j, 0.);
        }
        vector(result.on_root.linear, q * (-(n as f64) * j * Z));
        vector(result.on_root.angular, q * (j * Y));
    }
}

fn boom() -> Articulation {
    let mut joints = barrel();
    joints[1] = joint(3, 3. * Z, Z, 3. * Z + X, X + 0.05 * (Y + Z), 3.);
    Articulation::new(1, joints).unwrap()
}

#[test]
fn distal_boom_skims_the_bridge_or_hits_its_thin_side_in_mid_turn() {
    let mut rig = boom();
    for sign in [-1., 1.] {
        let speed = sign * 10. * PI;
        let input = [
            command(2, 0., 0., 0., 0.),
            command(3, -speed * DT / 2., speed, 0., 0.),
        ];
        for dz in [0., 2.5e-8, -2.5e-8, 0.] {
            let lift = sign * (0.15 + dz) * Z;
            let wall = Collider::cuboid(
                lift + DVec3::new(1.4, -0.01, -0.1),
                lift + DVec3::new(1.6, 0.01, 0.1),
            );
            let out = rig
                .step(
                    &base(DQuat::from_rotation_x(0.3), 30. * Y, vec![wall]),
                    &input,
                    O,
                )
                .unwrap();
            near(out.axes[0].state.speed, 0.);
            if dz >= 0. {
                assert!(out.contacts.is_empty(), "{sign} {dz} {:?}", out.contacts);
                near(out.axes[1].state.angle, speed * DT / 2.);
                continue;
            }
            let angle = -sign * ((0.05 / 1.4f64.hypot(0.01)).asin() + 0.01f64.atan2(1.4));
            near(out.contacts[0].time, DT / 2. + angle / speed);
            near(out.axes[1].state.speed, 0.);
            near(out.axes[1].state.angle, angle);
            near(out.impact_j, 0.5 * 4.0025 * speed * speed);
        }
    }
}

#[test]
fn a_touching_boom_leaves_the_bridge_before_its_opposite_edge_closes() {
    let mut rig = boom();
    for (speed, delta) in [(0.001_f64, 4e-8_f64), (-0.01, 4e-7), (1., 0.004)] {
        let start = -speed.signum() * delta;
        let x = 2. * delta.cos() + 0.05 * delta.sin();
        let wall = Collider::cuboid(x * X - 0.25 * (Y + Z), x * X + 0.25);
        let input = [command(2, 0., 0., 0., 0.), command(3, start, speed, 0., 0.)];
        let root = base(DQuat::IDENTITY, O, vec![wall]);
        let out = rig.step(&root, &input, O).unwrap();
        let time = 2. * delta / speed.abs();
        assert!(time < DT && !out.contacts.is_empty());
        for row in &out.contacts {
            near(row.time, time);
            let point = root.pose.local(row.point);
            near(point.x, x);
            near(
                point.y,
                speed.signum() * (2. * delta.sin() - 0.05 * delta.cos()),
            );
        }
        near(out.axes[1].state.angle, -start);
        near(out.axes[1].state.speed, 0.);
        near(out.impact_j, 0.5 * 4.0025 * speed.powi(2));
    }
}

#[test]
fn a_departing_edge_does_not_move_the_next_impact_by_its_initial_overlap() {
    let mut rig = boom();
    let delta = 4e-5_f64;
    let offset = 1e-9_f64;
    let x = 2. * delta.cos() + 0.05 * delta.sin();
    let wall = Collider::cuboid(x * X - 0.25 * (Y + Z), x * X + 0.25);
    let root = base(DQuat::IDENTITY, O, vec![wall]);
    for sign in [-1., 1.] {
        let start = -sign * (delta + offset);
        let run = |rig: &mut Articulation, angle: f64, speed: f64| {
            rig.step(
                &root,
                &[command(2, 0., 0., 0., 0.), command(3, angle, speed, 0., 0.)],
                O,
            )
        };
        assert!(matches!(
            run(&mut rig, -sign * (delta + 4. * offset), sign * 0.01),
            Err(Error::Interference)
        ));
        let speed = sign * 0.001;
        let departing = run(&mut rig, start, speed).unwrap();
        assert!(departing.contacts.is_empty());
        near(departing.axes[1].state.angle, start + speed * DT);
        near(departing.axes[1].state.speed, speed);
        let speed = sign * 0.01;
        let hit = run(&mut rig, start, speed).unwrap();
        assert!(!hit.contacts.is_empty());
        for row in &hit.contacts {
            near(row.time, (2. * delta + offset) / speed.abs());
        }
        near(hit.axes[1].state.angle, sign * delta);
        near(hit.axes[1].state.speed, 0.);
        near(hit.impact_j, 0.5 * 4.0025 * speed.powi(2));
    }
}

#[test]
fn distal_boom_must_cross_the_radial_extremum_to_generate_an_impulse() {
    let mut rig = boom();
    let r = 2f64.hypot(0.05);
    for speed in [2. * PI, -2. * PI, 100. * PI] {
        let start = -speed.signum() * 0.05;
        let input = [command(2, 0., 0., 0., 0.), command(3, start, speed, 0., 0.)];
        for gap in [0., 1e-9, -1e-5, -2.5e-8] {
            let p = (r + gap + 0.125) * X;
            let wall = Collider::cuboid(p - 0.125, p + 0.125);
            let out = rig
                .step(
                    &base(DQuat::from_rotation_y(0.61), -15. * X + 42. * Z, vec![wall]),
                    &input,
                    O,
                )
                .unwrap();
            near(out.axes[0].state.speed, 0.);
            if gap >= 0. {
                assert!(out.contacts.is_empty());
                near(out.axes[1].state.angle, start + speed * DT);
                continue;
            }
            let angle = -speed.signum() * (0.05f64.atan2(2.) + ((r + gap) / r).acos());
            near(out.contacts[0].time, (angle - start) / speed);
            near(out.axes[1].state.angle, angle);
            near(out.axes[1].state.speed, 0.);
            let j: f64 = out.contacts.iter().map(|c| c.normal_impulse).sum();
            let lever = (-gap * (2. * r + gap)).sqrt();
            let expected = 4.0025 * speed.abs();
            assert!(
                (j * lever - expected).abs() <= expected * 1e-7,
                "{speed} {gap} {j} {lever}"
            );
        }
    }
}

#[test]
fn tilted_bearings_can_rotate_flush_against_a_voxel_slope() {
    use isleward_physics::{CELL, geometry::cell_colliders};
    use voxel::{Shape, Symbol};
    let slope = Symbol::from_geometry(Shape::RampUpXPos as u8, 1);
    let root = base(
        DQuat::IDENTITY,
        30. * X,
        cell_colliders(glam::IVec3::ZERO, slope),
    );
    let q = DQuat::from_rotation_y(PI * 0.25);
    let pivot = DVec3::splat(CELL * 0.5);
    for axis in [q * Z, (X + Z).normalize()] {
        let mut carrier = joint(2, pivot, axis, pivot - 3. * axis, DVec3::splat(0.5), 6.);
        carrier.link.rest.rotation = q;
        let wrist = joint(3, 3. * Z, Z, 3.02 * Z, DVec3::splat(0.02), 0.5);
        let mut rig = Articulation::new(1, vec![carrier, wrist]).unwrap();
        let mut input = vec![command(2, 0., 2., 0., 0.), command(3, 0., 5., 0., 0.)];
        for tick in 1..=60 {
            let result = rig.step(&root, &input, O).unwrap();
            assert!(result.contacts.is_empty());
            near(result.axes[0].state.angle, 2. * DT * tick as f64);
            near(result.axes[1].state.angle, 5. * DT * tick as f64);
            input = replay(&result, 0., 0.);
        }
    }
}

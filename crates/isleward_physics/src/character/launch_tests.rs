use super::*;
use crate::{
    DT,
    solver::{
        articulation::{Articulation, Joint, Ship, Stamp},
        revolute::{Link, Motor, Mount, State},
    },
};

fn supported(foot: DVec3, id: u64) -> Character {
    let mut actor = Character::new(foot);
    actor.support = Some(Support {
        body: id,
        point: foot,
        normal: DVec3::Z,
    });
    actor.support_load = 1.;
    actor
}

fn platform() -> Body {
    let half = DVec3::new(1., 0.5, 0.25);
    Body {
        id: 2,
        pose: Pose::IDENTITY,
        linear: DVec3::ZERO,
        angular: DVec3::ZERO,
        mass: crate::Mass::cuboid(-half, half, 80.),
        colliders: [Collider::cuboid(-half, half)].into(),
        prescribed: false,
        sleeping: false,
        gravity: DVec3::ZERO,
    }
}

fn mounted(axis: DVec3) -> Ship {
    let top = platform();
    let joint = Joint {
        mount: Mount {
            base_id: 1,
            pivot: DVec3::ZERO,
            axis,
            limits: None,
        },
        motor: Motor {
            max_torque: 120.,
            loss_w_per_nm2: 0.001,
        },
        link: Link {
            id: top.id,
            mass: top.mass,
            colliders: top.colliders,
            rest: Pose::IDENTITY,
        },
    };
    let root = Body {
        id: 1,
        prescribed: true,
        colliders: [Collider::cuboid(
            DVec3::new(-1., -1., -4.),
            DVec3::new(1., 1., -2.),
        )]
        .into(),
        ..platform()
    };
    let rig = Articulation::new(1, vec![joint]).unwrap();
    let stamp = Stamp {
        id: 1,
        generation: 1,
        tick: 0,
    };
    let mut ship = Ship::mounted(
        root,
        rig,
        stamp,
        &[(
            2,
            State {
                angle: 0.,
                speed: 0.,
            },
        )],
    )
    .unwrap();
    ship.begin(stamp).unwrap();
    ship
}

#[test]
fn combined_kicks_reach_the_projected_jump_target_without_braking_a_faster_ascent() {
    let foot = DVec3::new(0.75, 0., 0.25);
    let inertia_y = 80. * (2.0_f64.powi(2) + 0.5_f64.powi(2)) / 12.;
    for (axis, direction, initial, workshop) in [
        (DVec3::Z, DVec3::ZERO, 0., false),
        (DVec3::Y, DVec3::X, 0., false),
        (DVec3::Y, -DVec3::X, 0.25, true),
        (DVec3::Z, DVec3::ZERO, 8., false),
    ] {
        let mut ship = mounted(axis);
        let mut bodies = [ship.hull().clone(), ship.members()[0].clone()];
        bodies[1].linear.z = initial;
        let mut actor = supported(foot, 2);
        actor.velocity.z = initial;
        let jump = Control {
            direction,
            jump: true,
            ..Control::default()
        };
        let (drive, target) = if workshop {
            (Drive::workshop(jump, false), 4.7)
        } else {
            (Drive::new(jump, DT), 7.)
        };
        let lateral = direction.x * 3200. * DT;
        let speed = foot.x * foot.z * lateral / inertia_y;
        let inverse = if axis == DVec3::Y {
            foot.x.powi(2) / inertia_y
        } else {
            0.
        };
        let expected = (target - (initial - speed)).max(0.) / (1. / 80. + inverse);
        let mut calls = 0;
        let walk = actor
            .move_indexed(
                &mut BroadPhase::default(),
                &mut bodies,
                drive,
                DVec3::ZERO,
                |staged, id, point, up| {
                    calls += 1;
                    assert_eq!((id, point, up), (2, foot, DVec3::Z));
                    assert!((staged[1].linear.x * 80. + lateral).abs() < 1e-11);
                    assert_eq!(staged[1].linear.z, initial);
                    let response = ship.point_response(id, point, up, staged).unwrap();
                    assert!((response.speed - speed).abs() < 1e-11);
                    assert!((response.inverse_mass - inverse).abs() < 1e-11);
                    Ok(Some(response))
                },
            )
            .unwrap();
        assert_eq!(walk, Walk::Jumped);
        assert_eq!(calls, 1);
        assert!(((actor.velocity.z - initial) * 80. - expected).abs() < 1e-10);
        assert!(((bodies[1].linear.z - initial) * 80. + expected).abs() < 1e-10);
        assert_eq!(ship.members()[0].linear, DVec3::ZERO);
        assert_eq!(ship.members()[0].angular, DVec3::ZERO);
        ship.apply_kicks(&[(2, bodies[1].linear, bodies[1].angular)])
            .unwrap();
        let after = ship.members()[0].velocity_at(foot);
        let relative = actor.velocity.z - after.z;
        assert!((relative - target.max(initial - speed)).abs() < 1e-11);
    }
}

#[test]
fn a_response_is_only_requested_for_a_valid_loaded_jump() {
    let foot = DVec3::Z * 0.25;
    let jump = Control {
        jump: true,
        ..Control::default()
    };
    for (point, load, control) in [
        (foot, 1., Control::default()),
        (foot, 0., jump),
        (foot + DVec3::X * 2., 1., jump),
    ] {
        let mut actor = supported(point, 2);
        actor.support_load = load;
        actor
            .move_indexed(
                &mut BroadPhase::default(),
                &mut [platform()],
                Drive::new(control, DT),
                DVec3::ZERO,
                |_, _, _, _| panic!("no supported jump"),
            )
            .unwrap();
    }
    let mut actor = supported(foot, 2);
    let mut bodies = [platform()];
    let result = actor.move_indexed(
        &mut BroadPhase::default(),
        &mut bodies,
        Drive::new(jump, DT),
        DVec3::ZERO,
        |_, _, _, _| Err("stale assembly".into()),
    );
    assert_eq!(result, Err("stale assembly".into()));
    assert_eq!(actor.velocity, DVec3::ZERO);
    assert_eq!(bodies[0].linear, DVec3::ZERO);
}

#[test]
fn an_unbound_platform_preserves_the_bare_launch_with_a_lateral_push() {
    let point = DVec3::new(0.75, 0., 0.25);
    let mut bare = supported(point, 2);
    let mut indexed = bare;
    let mut a = [platform()];
    let mut b = a.clone();
    let jump = Control {
        direction: DVec3::X,
        jump: true,
        ..Control::default()
    };
    bare.step_indexed(&mut BroadPhase::default(), &mut a, jump, DVec3::ZERO, DT)
        .unwrap();
    let mut calls = 0;
    indexed
        .move_indexed(
            &mut BroadPhase::default(),
            &mut b,
            Drive::new(jump, DT),
            DVec3::ZERO,
            |staged, id, p, axis| {
                calls += 1;
                assert_eq!((id, p, axis), (2, point, DVec3::Z));
                assert!(staged[0].linear.x < 0. && staged[0].angular.y < 0.);
                Ok(None)
            },
        )
        .unwrap();
    let inertia_y = 80. * (2.0_f64.powi(2) + 0.5_f64.powi(2)) / 12.;
    let expected = 7. / (2. / 80. + 0.75_f64.powi(2) / inertia_y);
    assert!((80. * bare.velocity.z - expected).abs() < 1e-10);
    assert_eq!(calls, 1);
    assert_eq!(bare, indexed);
    assert_eq!(a[0].linear, b[0].linear);
    assert_eq!(a[0].angular, b[0].angular);
}

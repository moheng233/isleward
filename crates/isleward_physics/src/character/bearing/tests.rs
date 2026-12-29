use super::*;
use crate::{
    Body, Collider, DT, Pose, TreeBody,
    broad_phase::{Aabb, LocalTree},
    character::{Character, Control, JUMP_SPEED, Support},
    geometry::{
        Geometry,
        boundary::{Generation, GridKey, Revision, SourceKey},
    },
    solver::{
        articulation::{Articulation, Joint, Ship, Stamp},
        revolute::{Link, Motor, Mount, State, TreeLink},
        step_with_diagnostics,
    },
};

fn base(geometry: impl Into<std::sync::Arc<[Collider]>>) -> Body {
    Body {
        id: 1,
        pose: Pose::IDENTITY,
        linear: DVec3::ZERO,
        angular: DVec3::ZERO,
        mass: Mass::default(),
        colliders: geometry.into(),
        prescribed: true,
        sleeping: false,
        gravity: DVec3::ZERO,
    }
}

#[test]
fn a_centered_jump_matches_a_single_analytic_impulse_even_before_the_solver_runs() {
    let platform = |id, kg| {
        let lo = DVec3::new(-0.5, -0.5, 0.);
        let hi = DVec3::new(0.5, 0.5, 1.);
        Body {
            id,
            prescribed: false,
            mass: Mass::cuboid(lo, hi, kg),
            ..base([Collider::cuboid(lo, hi)])
        }
    };
    for (bottom, top) in [(0., 1.), (120., 120.), (200., 1.), (1., 200.)] {
        let mut upper = platform(2, top);
        let lower = if bottom == 0. {
            upper.sleeping = true;
            base([Collider::cuboid(
                DVec3::new(-10., -10., -0.2),
                DVec3::new(10., 10., 0.),
            )])
        } else {
            upper.pose.translation = DVec3::Z;
            platform(1, bottom)
        };
        let mut actor = Character::new(upper.pose.point(DVec3::Z));
        actor.support = Some(Support {
            body: upper.id,
            point: DVec3::Z,
            normal: DVec3::Z,
        });
        actor.support_load = 1.;
        let mut bodies = [lower, upper];
        let mut direct = bodies.clone();
        let inverse = if bottom == 0. {
            0.
        } else {
            (bottom + top).recip()
        };
        let impulse = JUMP_SPEED / (actor.mass.recip() + inverse);
        direct[1].linear.z = -impulse * top.recip();
        direct[1].sleeping = false;
        actor
            .step(
                &mut bodies,
                Control {
                    jump: true,
                    ..Control::default()
                },
                DVec3::ZERO,
                DT,
            )
            .unwrap();
        assert!((actor.mass * actor.velocity.z - impulse).abs() < 1e-10);
        let compare = |a: &[Body; 2], b: &[Body; 2]| {
            for (a, b) in a.iter().zip(b) {
                assert_eq!(a.pose, b.pose);
                assert_eq!(a.linear, b.linear);
                assert_eq!(a.angular, b.angular);
                assert_eq!(a.sleeping, b.sleeping);
            }
        };
        compare(&bodies, &direct);
        let control = step_with_diagnostics(&mut direct, DT).unwrap();
        let actual = step_with_diagnostics(&mut bodies, DT).unwrap();
        let applied: f64 = control.iter().map(|r| r.normal_impulse).sum();
        eprintln!(
            "bottom={bottom} top={top} J={impulse} direct_ground_or_bottom={applied} direct_vz={:?}",
            direct.each_ref().map(|b| b.linear.z)
        );
        assert_eq!(control, actual);
        compare(&bodies, &direct);
    }
}

#[test]
fn only_touching_bearings_carry_the_platform_above_an_opening() {
    let pads = [
        Collider::cuboid(DVec3::new(-0.5, -0.5, -0.2), DVec3::new(-0.25, 0.5, 0.)),
        Collider::cuboid(DVec3::new(0.25, -0.5, -0.2), DVec3::new(0.5, 0.5, 0.)),
        Collider::cuboid(DVec3::new(0.5, -0.5, 0.), DVec3::new(0.75, 0.5, 0.5)),
    ];
    let carrier = TreeBody {
        id: 1,
        pose: Pose::IDENTITY,
        linear: DVec3::ZERO,
        angular: DVec3::ZERO,
        mass: Mass::default(),
        colliders: LocalTree::new(pads.into()),
        prescribed: true,
        sleeping: false,
        gravity: DVec3::ZERO,
    };
    for (half, gap, speed, expected) in [
        (0.5, 0., 0., 0.),
        (0.125, 0., 0., 1. / 12.),
        (0.5, 2_f64.powi(-35), 0., 1. / 12.),
        (0.5, 0.0001, 0., 1. / 12.),
        (0.5, 0., 1., 1. / 12.),
    ] {
        let min = DVec3::new(-half, -0.5, 0.);
        let max = DVec3::new(half, 0.5, 0.125);
        let platform = TreeBody {
            id: 2,
            pose: Pose {
                translation: DVec3::Z * gap,
                ..Pose::IDENTITY
            },
            linear: DVec3::Z * speed,
            angular: DVec3::ZERO,
            mass: Mass::cuboid(min, max, 12.),
            colliders: LocalTree::new([Collider::cuboid(min, max)].into()),
            prescribed: false,
            sleeping: false,
            gravity: DVec3::ZERO,
        };
        let bodies = [carrier.clone(), platform];
        let mut broad = BroadPhase::default();
        broad.sync(&bodies, 0.);
        let foot = DVec3::Z * (0.125 + gap);
        let inverse = reaction(&broad, &bodies, 1, foot).unwrap().inverse_mass();
        assert!(
            (inverse - expected).abs() < 1e-12,
            "{half}, {gap}, {speed}, {inverse}"
        );
    }
}

#[test]
fn attached_housing_only_supports_the_uncut_half_and_detachment_restores_the_face() {
    let housing = Collider::cuboid(-DVec3::ONE, DVec3::new(1., 1., -0.125));
    let half = DVec3::new(1., 1., 0.125);
    let joint = Joint {
        mount: Mount {
            base_id: 1,
            pivot: DVec3::ZERO,
            axis: DVec3::Z,
            limits: None,
        },
        motor: Motor {
            max_torque: 120.,
            loss_w_per_nm2: 0.001,
        },
        link: Link {
            id: 2,
            rest: Pose::IDENTITY,
            mass: Mass::cuboid(-half, half, 6.),
            colliders: [Collider::cuboid(-half, half)].into(),
        },
    };
    let rig = Articulation::new(1, vec![joint]).unwrap();
    let stamp = Stamp {
        id: 1,
        generation: 1,
        tick: 0,
    };
    let initial = State {
        angle: 0.,
        speed: 0.,
    };
    let mut ship = Ship::mounted(base([housing.clone()]), rig, stamp, &[(2, initial)]).unwrap();
    let mask = Aabb {
        min: -half,
        max: half.with_x(0.),
    };
    ship.set_mount_interface(2, &housing, mask).unwrap();
    let mut broad = BroadPhase::default();
    let bodies = [ship.members()[0].clone(), ship.hull().clone()];
    broad.sync(&bodies, 0.);
    broad.set_mounts(std::slice::from_ref(&ship));
    let support = |broad: &BroadPhase, x| {
        let load = DVec3::new(x, 0., 0.125);
        bearing(broad, &bodies, 0, load, &[0]).unwrap().unwrap().1
    };
    assert!(support(&broad, -0.5).x.abs() < 1e-12);
    assert!((support(&broad, 0.5).x - 0.5).abs() < 1e-12);
    broad.clear_mounts();
    assert!((support(&broad, -0.5).x + 0.5).abs() < 1e-12);
}

#[test]
fn the_separating_segment_of_a_masked_corner_cannot_carry_the_player() {
    let half = DVec3::splat(0.5);
    let cube = Collider::cuboid(-half, half);
    let center = DVec3::new(1., 1., 0.25);
    let joint = Joint {
        mount: Mount {
            base_id: 1,
            pivot: DVec3::ZERO,
            axis: DVec3::X,
            limits: None,
        },
        motor: Motor {
            max_torque: 120.,
            loss_w_per_nm2: 0.001,
        },
        link: Link {
            id: 2,
            rest: Pose {
                translation: center,
                ..Pose::IDENTITY
            },
            mass: Mass::cuboid(-half, half, 6.),
            colliders: [cube.clone()].into(),
        },
    };
    let stamp = Stamp {
        id: 1,
        generation: 1,
        tick: 0,
    };
    let rig = Articulation::new(1, vec![joint]).unwrap();
    let mut ship = Ship::mounted(
        base([cube.clone()]),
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
    let mut broad = BroadPhase::default();
    for up in [false, true] {
        let rot = if up {
            glam::DQuat::from_xyzw(-0.5, -0.5, -0.5, 0.5)
        } else {
            glam::DQuat::IDENTITY
        };
        let mut bodies = [ship.hull().clone(), ship.members()[0].clone()];
        for body in &mut bodies {
            body.pose.translation = rot * body.pose.translation;
            body.pose.rotation = rot;
        }
        let load = bodies[1].pose.translation + DVec3::Z * 0.5;
        bodies[1].linear = rot * DVec3::new(-1., 1., 0.);
        bodies[1].angular = rot * (-8. * DVec3::X);
        broad.sync(&bodies, 0.);
        for opening in [true, false] {
            let min = if opening {
                -DVec3::ONE
            } else {
                (-DVec3::ONE).with_z(0.)
            };
            let max = if opening {
                DVec3::ONE.with_z(0.)
            } else {
                DVec3::ONE
            };
            ship.set_mount_interface(2, &cube, Aabb { min, max })
                .unwrap();
            broad.set_mounts(std::slice::from_ref(&ship));
            assert!(broad.exclusion([1, 0]).is_some());
            let contact = bearing(&broad, &bodies, 1, load, &[1]).unwrap();
            assert_eq!(
                contact.is_some(),
                up && !opening,
                "{up} {opening} {contact:?}"
            );
        }
    }
}

#[test]
fn only_the_mounted_source_loses_its_contact_before_joint_projection() {
    let half = DVec3::new(0.25, 0.25, 0.0625);
    let kg = 32.8125;
    let housing = Collider::cuboid(-DVec3::ONE, DVec3::new(1., 1., -half.z));
    let key = SourceKey::Part { part: 9, piece: 0 };
    for duplicate in [false, true] {
        let mut parts = vec![(9, 0, housing.clone())];
        if duplicate {
            parts.push((4, 0, housing.clone()));
        }
        let tree = Geometry::default().sourced_tree(
            GridKey(1),
            Revision::new(1),
            Generation(1),
            parts,
            None,
        );
        let hull = TreeBody {
            id: 1,
            pose: Pose::IDENTITY,
            linear: DVec3::ZERO,
            angular: DVec3::ZERO,
            mass: Mass::default(),
            colliders: tree.clone(),
            prescribed: true,
            sleeping: false,
            gravity: DVec3::ZERO,
        };
        let joint = Joint {
            mount: Mount {
                base_id: 1,
                pivot: DVec3::ZERO,
                axis: DVec3::Z,
                limits: None,
            },
            motor: Motor {
                max_torque: 120.,
                loss_w_per_nm2: 0.001,
            },
            link: TreeLink {
                id: 2,
                rest: Pose::IDENTITY,
                mass: Mass::cuboid(-half, half, kg),
                colliders: LocalTree::new([Collider::cuboid(-half, half)].into()),
            },
        };
        let stamp = Stamp {
            id: 1,
            generation: 1,
            tick: 0,
        };
        let states = [(
            2,
            State {
                angle: 0.,
                speed: 0.,
            },
        )];
        let rig = Articulation::new(1, vec![joint]).unwrap();
        let mut ship = Ship::mounted(hull, rig, stamp, &states).unwrap();
        ship.set_sourced_mount_interface(
            2,
            &tree,
            key,
            Aabb {
                min: -half,
                max: half,
            },
        )
        .unwrap();
        let mut broad = BroadPhase::default();
        let load = DVec3::Z * half.z;
        for mounted in [true, false] {
            if mounted {
                broad.set_mounts(std::slice::from_ref(&ship));
            } else {
                broad.clear_mounts();
            }
            for disk in [0, 1] {
                let mut bodies = [ship.members()[0].clone(), ship.hull().clone()];
                bodies.swap(0, disk);
                broad.sync(&bodies, 0.);
                let exclusion = broad.exclusion([disk, 1 - disk]);
                assert_eq!(exclusion.is_some(), mounted);
                if let Some(mask) = exclusion {
                    assert_eq!(mask.parent, 1);
                    assert_eq!(mask.raw_housing(&View::Tree(&tree)), tree.raw_for(key));
                }
                let supported = !mounted || duplicate;
                let contact = bearing(&broad, &bodies, disk, load, &[disk]).unwrap();
                assert_eq!(contact.is_some(), supported);
                let inverse = if supported { 0. } else { kg.recip() };
                assert_eq!(
                    reaction(&broad, &bodies, disk, load)
                        .unwrap()
                        .inverse_mass(),
                    inverse
                );
                let mut actor = Character::new(load);
                actor.support = Some(Support {
                    body: 2,
                    point: load,
                    normal: DVec3::Z,
                });
                actor.support_load = 1.;
                let expected = 7. / (1. / 80. + inverse);
                actor
                    .step_indexed(
                        &mut broad,
                        &mut bodies,
                        Control {
                            jump: true,
                            ..Control::default()
                        },
                        DVec3::ZERO,
                        DT,
                    )
                    .unwrap();
                assert!((actor.mass * actor.velocity.z - expected).abs() < 1e-10);
                assert!((bodies[disk].linear.z * kg + expected).abs() < 1e-10);
                assert_eq!(bodies[1 - disk].linear, DVec3::ZERO);
            }
        }
    }
}

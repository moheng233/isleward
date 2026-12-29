use super::*;
use crate::{Collider, DT, Mass, Pose, broad_phase::BroadPhase};
use glam::DQuat;
use std::f64::consts::TAU;

const O: DVec3 = DVec3::ZERO;
const X: DVec3 = DVec3::X;
const Y: DVec3 = DVec3::Y;
const Z: DVec3 = DVec3::Z;
const STAMP: Stamp = Stamp {
    id: 1,
    generation: 1,
    tick: 0,
};
const OFF: Drive = Drive {
    target_speed: 0.,
    available_j: 0.,
};

fn base(prescribed: bool) -> Body {
    Body {
        id: 1,
        pose: Pose::IDENTITY,
        mass: Mass::cuboid(-DVec3::ONE, DVec3::ONE, 12.),
        colliders: [].into(),
        linear: O,
        angular: O,
        gravity: O,
        prescribed,
        sleeping: false,
    }
}

fn joint(axis: DVec3) -> Joint {
    let half = DVec3::new(1., 1., 0.125);
    Joint {
        mount: Mount {
            base_id: 1,
            axis,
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
            mass: Mass::cuboid(-half, half, 6.),
            colliders: [Collider::cuboid(-half, half)].into(),
        },
    }
}

#[test]
fn jointed_and_audited_steps_share_the_supplied_pool() {
    use bootstarp_tasks::{TaskLimits, TaskScheduler};
    let scheduler = TaskScheduler::new(TaskLimits {
        workers: 2,
        background_workers: 1,
        ..TaskLimits::default()
    })
    .unwrap();
    let mut broad = BroadPhase::default();
    broad.set_executor(Some(scheduler.executor()));
    let rig = Articulation::new(1, vec![joint(Z)]).unwrap();
    let initial = State {
        angle: 0.,
        speed: 0.,
    };
    let mut ship = Ship::mounted(base(true), rig, STAMP, &[(2, initial)]).unwrap();
    ship.begin(ship.stamp()).unwrap();
    advance_mixed(&mut [ship], &[(2, OFF)], &mut [], &mut broad, true).unwrap();
    assert_eq!(broad.solver.as_ref().unwrap().stats().pool_threads, 2);
    broad.step_with_audit(&mut [base(false)], DT).unwrap();
    assert_eq!(broad.solver.as_ref().unwrap().stats().pool_threads, 2);
    assert_eq!(scheduler.executor().stats().outstanding, 0);
}

#[test]
fn an_idle_assembly_sleeps_then_restarts_and_releases_its_joint() {
    let rig = Articulation::new(1, vec![joint(Z)]).unwrap();
    let initial = State {
        angle: 0.,
        speed: 0.,
    };
    let mut ship = Ship::mounted(base(true), rig, STAMP, &[(2, initial)]).unwrap();
    let mut broad = BroadPhase::default();
    for _ in 0..300 {
        ship.begin(ship.stamp()).unwrap();
        advance_mixed(
            std::slice::from_mut(&mut ship),
            &[(2, OFF)],
            &mut [],
            &mut broad,
            false,
        )
        .unwrap();
        if ship.members()[0].sleeping {
            break;
        }
    }
    assert!(ship.members()[0].sleeping);
    let drive = Drive {
        target_speed: 5.,
        available_j: 20.,
    };
    ship.begin(ship.stamp()).unwrap();
    let (out, _) = advance_mixed(
        std::slice::from_mut(&mut ship),
        &[(2, drive)],
        &mut [],
        &mut broad,
        false,
    )
    .unwrap();
    assert!(!ship.members()[0].sleeping);
    assert!(out.axes[0].state.speed > 0. && out.axes[0].consumed_j > 0.);
    let mut branch = ship.detach(ship.stamp(), 2).unwrap();
    branch.apply_kicks(&[(2, X, O)]).unwrap();
    let mut ships = [ship, branch];
    for s in &mut ships {
        s.begin(s.stamp()).unwrap();
    }
    advance_mixed(&mut ships, &[], &mut [], &mut broad, false).unwrap();
    assert!((ships[1].hull().center().x - DT).abs() < 1e-10);
}

fn disk_on_housing() -> (Ship, Collider, Aabb) {
    let mut hull = base(true);
    let housing = Collider::cuboid(-DVec3::ONE, DVec3::new(1., 1., -0.125));
    hull.colliders = [housing.clone()].into();
    let disk = joint(Z);
    let head = &disk.link.colliders[0];
    let face = Aabb {
        min: head.min,
        max: head.max,
    };
    let rig = Articulation::new(1, vec![disk]).unwrap();
    let initial = State {
        angle: 0.,
        speed: 0.,
    };
    let ship = Ship::mounted(hull, rig, STAMP, &[(2, initial)]).unwrap();
    (ship, housing, face)
}

#[test]
fn bearing_lookup_tracks_the_bound_pair_across_reordering_and_detachment() {
    let (mut ship, housing, face) = disk_on_housing();
    ship.set_mount_interface(2, &housing, face).unwrap();
    ship.begin(STAMP).unwrap();
    let mut broad = BroadPhase::default();
    let mut third = ship.members()[0].clone();
    third.id = 3;
    let preview = [ship.hull().clone(), ship.members()[0].clone(), third];
    broad.sync(&preview, 0.);
    assert!(broad.exclusion([0, 1]).is_none());
    broad.set_mounts(std::slice::from_ref(&ship));
    assert_eq!(broad.exclusion([0, 1]).unwrap().head_local, face);
    assert!(broad.exclusion([0, 2]).is_none());
    assert!(broad.exclusion([1, 2]).is_none());
    broad.set_mounts(&[] as &[Ship]);
    assert!(broad.exclusion([0, 1]).is_none());
    advance_mixed(
        std::slice::from_mut(&mut ship),
        &[(2, OFF)],
        &mut [],
        &mut broad,
        false,
    )
    .unwrap();
    assert_eq!(broad.exclusion([0, 1]).unwrap().parent, 0);
    let mut pair = [ship.members()[0].clone(), ship.hull().clone()];
    broad.sync(&pair, 0.);
    let mask = broad.exclusion([0, 1]).unwrap();
    assert_eq!((mask.parent, mask.head_local), (1, face));
    pair[1].colliders = pair[1].colliders.to_vec().into();
    broad.sync(&pair, 0.);
    assert_eq!(broad.exclusion([0, 1]), None);
    let detached = ship.detach(ship.stamp(), 2).unwrap();
    let mut ships = [ship, detached];
    for s in &mut ships {
        s.begin(s.stamp()).unwrap();
    }
    advance_mixed(&mut ships, &[], &mut [], &mut broad, false).unwrap();
    assert_eq!(broad.exclusion([1, 0]), None);
}

#[test]
fn a_merged_leaf_keeps_contacts_outside_the_declared_interface() {
    let (mut ship, housing, mut face) = disk_on_housing();
    face.max.x = 0.;
    ship.set_mount_interface(2, &housing, face).unwrap();
    ship.begin(STAMP).unwrap();
    let (_, frame) = advance_mixed(
        &mut [ship],
        &[(2, OFF)],
        &mut [],
        &mut BroadPhase::default(),
        true,
    )
    .unwrap();
    assert!(!frame.final_contacts.is_empty());
    assert!(frame.final_contacts.iter().all(|c| c.point.x > 0.));
}

#[test]
fn detaching_a_disk_restores_contacts_at_the_old_bearing() {
    let (mut ship, housing, face) = disk_on_housing();
    ship.set_mount_interface(2, &housing, face).unwrap();
    ship.begin(STAMP).unwrap();
    ship.set_gravity(2, -9.81 * Z).unwrap();
    let mut broad = BroadPhase::default();
    let (_, frame) = advance_mixed(
        std::slice::from_mut(&mut ship),
        &[(2, OFF)],
        &mut [],
        &mut broad,
        true,
    )
    .unwrap();
    assert!(frame.events.is_empty() && frame.final_contacts.is_empty());

    let detached = ship.detach(ship.stamp(), 2).unwrap();
    let mut ships = [ship, detached];
    for s in &mut ships {
        s.begin(s.stamp()).unwrap();
    }
    let (step, _) = advance_mixed(&mut ships, &[], &mut [], &mut broad, true).unwrap();
    assert!(step.contacts.iter().any(|c| c.normal_impulse > 0.));
    assert!(ships[1].hull().linear.z.abs() < 1e-4);
}

#[test]
fn a_slow_motor_keeps_turning_beyond_the_sleep_timeout() {
    let rig = Articulation::new(1, vec![joint(Z)]).unwrap();
    let initial = State {
        angle: 0.,
        speed: 0.,
    };
    let mut ship = Ship::mounted(base(true), rig, STAMP, &[(2, initial)]).unwrap();
    let mut broad = BroadPhase::default();
    let drive = Drive {
        target_speed: 0.01,
        available_j: 20.,
    };
    for tick in 1..=120 {
        ship.begin(ship.stamp()).unwrap();
        let (out, _) = advance_mixed(
            std::slice::from_mut(&mut ship),
            &[(2, drive)],
            &mut [],
            &mut broad,
            false,
        )
        .unwrap();
        let state = out.axes[0].state;
        assert!(!ship.members()[0].sleeping, "tick={tick}");
        let target = tick as f64 * DT * drive.target_speed;
        assert!(
            (state.angle - target).abs() < drive.target_speed * DT,
            "{state:?}"
        );
    }
}

#[test]
fn continuous_angle_survives_reversal_and_stops_at_both_limits() {
    let mut j = joint(-Y);
    j.link.rest.rotation = DQuat::from_rotation_arc(Z, -Y);
    let center = 7. * TAU;
    j.mount.limits = Some([center - 0.04, center + 0.04]);
    let mut rig = Revolute::new(j.mount, j.link, j.motor).unwrap();
    let mut state = State {
        angle: center,
        speed: 0.,
    };
    let mut hull = base(true);
    hull.pose.rotation = DQuat::from_rotation_x(0.35);
    hull.linear = 2. * X;
    for direction in [1., -1., 1.] {
        let mut stopped = false;
        let drive = Drive {
            target_speed: direction * 4.,
            available_j: 1.,
        };
        for _ in 0..30 {
            let step = rig.step(&hull, state, O, drive).unwrap();
            assert!((step.state.angle - center).abs() <= 0.04000001);
            assert!(step.motor_impulse.abs() <= 120. * DT);
            assert!((0.0..=drive.available_j).contains(&step.energy.consumed_j));
            assert!(step.energy.loss_j <= step.energy.consumed_j);
            assert!((step.member.center() - hull.linear * DT).length() < 1e-8);
            state = step.state;
            if let Some(crate::solver::revolute::Stop::Limit { .. }) = step.stop {
                assert!((state.angle - center) * direction > 0.039, "{state:?}");
                stopped = true;
                break;
            }
        }
        assert!(stopped, "{direction} {state:?}");
    }
}

#[test]
fn per_member_gravity_and_projected_velocity_do_not_reapply_the_next_tick() {
    let rig = Articulation::new(1, vec![joint(Z)]).unwrap();
    let mut ship = Ship::mounted(
        base(true),
        rig,
        STAMP,
        &[(
            2,
            State {
                angle: 0.,
                speed: 0.,
            },
        )],
    )
    .unwrap();
    ship.begin(STAMP).unwrap();
    ship.set_gravity(2, -9.81 * Z).unwrap();
    assert_eq!(ship.hull().gravity, O);
    assert!(ship.set_gravity(7, O).is_err());
    ship.apply_kicks(&[(2, O, Z)]).unwrap();
    let first = ship.advance(&[(2, OFF)]).unwrap();
    assert!((first.axes[0].bearing.linear + 6. * 9.81 * DT * Z).length() < 1e-8);
    assert!((first.axes[0].state.speed - 1.).abs() < 1e-8);
    ship.begin(ship.stamp()).unwrap();
    ship.set_gravity(2, O).unwrap();
    let second = ship.advance(&[(2, OFF)]).unwrap();
    assert!((second.axes[0].state.speed - 1.).abs() < 1e-8);
    assert!(second.axes[0].bearing.linear.length() < 1e-8);
    assert_eq!(second.axes[0].consumed_j, 0.);
}

#[test]
fn momentum_shift_matches_independent_endpoint_momenta_on_skew_axes() {
    let axis = DVec3::new(2., 1., -3.).normalize();
    let mut j = joint(axis);
    j.link.rest.rotation = DQuat::from_rotation_arc(Z, axis);
    let mut hull = base(false);
    hull.pose.rotation = DQuat::from_rotation_y(0.35);
    let axis = hull.pose.rotation * axis;
    let rig = Articulation::new(1, vec![j]).unwrap();
    let mut ship = Ship::new(
        hull,
        rig,
        STAMP,
        &[(
            2,
            State {
                angle: 0.,
                speed: 0.,
            },
        )],
    )
    .unwrap();
    ship.begin(STAMP).unwrap();
    let step = ship
        .advance(&[(
            2,
            Drive {
                target_speed: 15.,
                available_j: 10.,
            },
        )])
        .unwrap();
    let momentum = |b: &Body| {
        let q = b.pose.rotation;
        q * (b.mass.inertia * (q.conjugate() * b.angular))
    };
    let p = momentum(ship.hull());
    let q = momentum(&ship.members()[0]);
    assert!((p + q).length() < 1e-10, "{p:?} {q:?}");
    assert!((p + 120. * DT * axis).length() < 1e-9, "{p:?}");
    assert!((p - step.on_root.angular).length() < 1e-10);
    assert!(ship.pending().is_none());
    let stamp = ship.stamp();
    let branch = ship.detach(stamp, 2).unwrap();
    assert!(ship.begin(ship.stamp()).unwrap().is_none());
    assert_eq!(momentum(ship.hull()), p);
    assert_eq!(momentum(branch.hull()), q);
}

#[test]
fn a_sliding_crate_on_a_turning_plate_retains_the_microslip_direction() {
    let rig = Articulation::new(1, vec![joint(Z)]).unwrap();
    let speed = 1.6162342312638054;
    let mut table =
        Ship::mounted(base(true), rig, STAMP, &[(2, State { angle: 0., speed })]).unwrap();
    table.begin(STAMP).unwrap();
    let half = DVec3::splat(0.125);
    let mut cargo = base(false);
    cargo.id = 3;
    cargo.mass = Mass::cuboid(-half, half, 15.625);
    cargo.colliders = [Collider::cuboid(-half, half)].into();
    cargo.pose.translation = DVec3::new(0.14345137906845107, -0.10614319849079185, 0.25);
    cargo.angular = speed * Z;
    let slip = DVec3::new(1e-4, -1e-4, 0.);
    cargo.linear = cargo.angular.cross(cargo.center()) + slip;
    cargo.gravity = -9.81 * Z;
    let before = cargo.linear;
    let (step, events) = advance_mixed(
        std::slice::from_mut(&mut table),
        &[(2, OFF)],
        std::slice::from_mut(&mut cargo),
        &mut BroadPhase::default(),
        true,
    )
    .unwrap();
    assert!(!step.contacts.is_empty());
    assert!(!events.truncated);
    let observed: f64 = events
        .events
        .iter()
        .chain(&events.final_contacts)
        .map(|c| c.normal_impulse)
        .sum();
    let delivered: f64 = step.contacts.iter().map(|c| c.normal_impulse).sum();
    assert!((observed - delivered).abs() < 1e-10);
    let mut impulse = O;
    for c in &step.contacts {
        let sign = if c.second == cargo.id { 1. } else { -1. };
        impulse += sign * (c.normal_impulse * c.normal + c.friction_impulse);
    }
    assert!(impulse.z > 0. && impulse.dot(slip) < 0., "{impulse:?}");
    assert!((impulse + step.roots[0].external.linear).length() < 1e-10);
    let replay = before + DT * cargo.gravity + impulse / cargo.mass.kg;
    assert!(
        (cargo.linear - replay).length() < 1e-9,
        "{:?} {replay:?}",
        cargo.linear
    );
}

#[test]
fn parallel_joint_batches_keep_each_motors_impulse_across_reuse() {
    use bootstarp_tasks::{TaskLimits, TaskScheduler};

    let scheduler = TaskScheduler::new(TaskLimits {
        workers: 3,
        background_workers: 0,
        ..TaskLimits::default()
    })
    .unwrap();
    let mut broad = BroadPhase::default();
    broad.set_executor(Some(scheduler.executor()));
    let mount = |i: u64, tick| {
        let id = 2 * i + 1;
        let mut root = base(true);
        root.id = id;
        root.pose.translation = X * (4. * i as f64);
        let mut axis = joint(Z);
        axis.mount.base_id = id;
        axis.link.id = id + 1;
        if i % 2 == 0 {
            axis.mount.limits = Some([-1.5, 1.5]);
        }
        let rig = Articulation::new(id, vec![axis]).unwrap();
        let stamp = Stamp { id, tick, ..STAMP };
        let initial = State {
            angle: 0.,
            speed: 0.,
        };
        Ship::mounted(root, rig, stamp, &[(id + 1, initial)]).unwrap()
    };
    let mut ships: Vec<_> = (0..257).map(|i| mount(i, 0)).collect();
    for tick in 0..6 {
        if tick == 2 {
            ships.retain(|s| s.stamp().id % 5 != 0);
        }
        if tick == 3 {
            ships.extend((257..310).map(|i| mount(i, tick)));
        }
        ships.reverse();
        let mut previous = BTreeMap::new();
        let mut drives = Vec::new();
        for ship in &mut ships {
            ship.begin(ship.stamp()).unwrap();
            let disk = &ship.members()[0];
            let drive = match (disk.id / 2 + tick / 2) % 3 {
                0 => Drive {
                    target_speed: 8.,
                    available_j: 20.,
                },
                1 => Drive {
                    target_speed: -8.,
                    available_j: 20.,
                },
                _ => OFF,
            };
            previous.insert(disk.id, (disk.angular.z, drive));
            drives.push((disk.id, drive));
        }
        let (out, _) = advance_mixed(&mut ships, &drives, &mut [], &mut broad, false).unwrap();
        assert_eq!(broad.solver.as_ref().unwrap().stats().pool_threads, 3);
        assert!(out.limits.is_empty() && out.contacts.is_empty());
        for axis in out.axes {
            let (initial, drive) = previous.remove(&axis.member.id).unwrap();
            let delta = axis.member.mass.inertia.z_axis.z * (axis.member.angular.z - initial);
            assert!((axis.motor_impulse - delta).abs() < 1e-10);
            assert!((axis.bearing.angular.z + delta).abs() < 1e-10);
            if drive.available_j == 0. {
                assert_eq!((axis.motor_impulse, axis.consumed_j), (0., 0.));
            } else {
                assert!(drive.target_speed * delta > 0. && axis.consumed_j > 0.);
            }
        }
        assert!(previous.is_empty());
    }
}

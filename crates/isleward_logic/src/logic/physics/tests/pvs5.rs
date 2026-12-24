use super::*;
use crate::logic::weld::{WeldCommand, WeldFace};
use glam::DMat3;

fn model(cells: impl IntoIterator<Item = IVec3>) -> VoxelModel {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    for cell in cells {
        edit.set(cell, FULL).unwrap();
    }
    edit.publish();
    model
}

#[test]
fn rotating_beam_accounts_for_removed_cell_and_both_survivors() {
    let mut world = LogicWorld::default();
    let pose = Pose {
        translation: DVec3::new(4., -3., 2.),
        rotation: DQuat::from_rotation_x(0.7),
    };
    let v = DVec3::new(1., -2., 3.);
    let omega = pose.rotation * DVec3::Z * 2.;
    let id = world
        .spawn_rigid(model((-2..=3).map(|x| IVec3::X * x)), pose, v)
        .unwrap();
    let entity = world.entities.get_mut(&id).unwrap();
    entity.simulation.rigid.as_mut().unwrap().body.angular = omega;
    world.physics.publish(id, Some(entity));
    let (due, tickets) = accept(&mut world, [brush(id, Action::Dismantle, BASE)]);
    world.advance_before(due).unwrap();
    let old = world.snapshot(id).unwrap();
    let unit = 1000. * CELL.powi(3);
    let center = |x| old.pose.point(DVec3::new(x, 0.5, 0.5) * CELL);
    let parent = center(1.);
    let speed = |p| v + omega.cross(p - parent);
    assert_eq!(old.free_mass, Some(6. * unit));
    assert!(old.angular.distance(omega) < 1e-12 && old.linear.distance(v) < 1e-12);
    let report = world.step([]).unwrap();
    assert_eq!(report.tick, due);
    assert_eq!(report.outcomes, [Outcome::Committed(tickets[0], 1)]);
    let cut = center(0.5);
    let mut momentum = speed(cut) * unit;
    let mut angular = (cut - parent).cross(momentum) + omega * (unit * CELL.powi(2) / 6.);
    let group = world.snapshots();
    assert_eq!(group.len(), 2);
    for (first, last) in [(-2, -1), (1, 3)] {
        let s = group
            .iter()
            .find(|s| s.voxels.symbol_at(IVec3::X * first) == FULL)
            .unwrap();
        let n = f64::from(last - first + 1);
        let kg = unit * n;
        assert_eq!(s.free_mass, Some(kg));
        assert!(s.voxels.symbol_at(BASE).is_air());
        let mass = world.entities[&s.id]
            .simulation
            .rigid
            .as_ref()
            .unwrap()
            .body
            .mass;
        let diagonal = DVec3::new(2., n * n + 1., n * n + 1.) * (kg * CELL.powi(2) / 12.);
        assert!(
            mass.inertia
                .abs_diff_eq(DMat3::from_diagonal(diagonal), 1e-13)
        );
        let point = center(f64::from(first + last + 1) / 2.);
        let expected = speed(point);
        assert!(
            s.linear.distance(expected) < 1e-10,
            "tick={due} id={:?} v={:?} expected={expected:?} m/s",
            s.id,
            s.linear
        );
        assert!(s.angular.distance(omega) < 1e-10);
        let actual = s.pose.point(mass.center);
        assert!(actual.distance(point + expected * DT) < 1e-10);
        let rotation = DMat3::from_quat(s.pose.rotation);
        momentum += kg * s.linear;
        angular += (actual - parent).cross(kg * s.linear)
            + rotation * mass.inertia * rotation.transpose() * s.angular;
    }
    let initial_l = omega * (6. * unit * 37. * CELL.powi(2) / 12.);
    assert!(
        momentum.distance(6. * unit * v) < 1e-10,
        "p={momentum:?} kg m/s"
    );
    assert!(
        angular.distance(initial_l) < 1e-10,
        "L={angular:?} expected={initial_l:?} kg m²/s"
    );
}

#[test]
fn two_same_tick_cuts_route_due_check_and_future_reservation_once() {
    let top = IVec3::Z * 4;
    for order in [[1, 3], [3, 1]] {
        let (mut world, id) = island((0..=4).map(|z| IVec3::Z * z), DVec3::X);
        let mut install = structure(id, vec![]);
        install.install.push(
            Placement::new(
                PartType::native(PartId::Oak),
                top + IVec3::Z,
                Orientation::default(),
            )
            .supported_by(top),
        );
        let (at, _) = accept(&mut world, [install.into()]);
        assert_eq!(settle(&mut world, at).committed, 1);
        let old = world.attachments(id).unwrap().next().unwrap().0;
        let damage = Health {
            current: 64,
            limit: 100,
        };
        world.set_health(old, damage).unwrap();
        let (due, cuts) = accept(
            &mut world,
            order.map(|z| brush(id, Action::Dismantle, IVec3::Z * z)),
        );
        let check = world.schedule_health_check(old, due).unwrap();
        let extra = top + IVec3::X;
        let (later, tx) = accept(&mut world, [brush(id, Action::Place, extra)]);
        assert_eq!(later, due + 1);
        world.advance_before(due).unwrap();
        assert!(world.snapshot(id).unwrap().reserved(extra));
        let report = world.step([]).unwrap();
        assert_eq!(
            report.outcomes,
            [
                Outcome::Committed(cuts[0], 2),
                Outcome::Committed(cuts[1], if order[0] == 1 { 2 } else { 3 })
            ]
        );
        let group = world.snapshots();
        assert_eq!(group.len(), 3);
        let owner = group
            .iter()
            .find(|s| s.voxels.symbol_at(top) == FULL)
            .unwrap();
        let new = owner.part_ref(old.key()).unwrap();
        assert!(world.part(old).is_none());
        assert!(!world.cancel_health_check(check));
        let [(ticket, health)] = report.health_checks.as_slice() else {
            panic!("order={order:?} checks={:?}", report.health_checks)
        };
        assert_eq!((ticket.target(), ticket.due(), *health), (new, due, damage));
        for s in &group {
            assert_eq!(s.reserved(extra), s.id == owner.id);
            assert_eq!(s.transaction(tx[0]).is_some(), s.id == owner.id);
        }
        world.rebuild_indexes();
        let next = world.step([]).unwrap();
        assert_eq!(next.tick, later);
        assert_eq!(owner.structure_revision, 1);
        assert_eq!(next.outcomes, [Outcome::Committed(tx[0], 2)]);
        assert!(next.health_checks.is_empty());
        for s in world.snapshots() {
            assert!(!s.reserved(extra));
            assert_eq!(s.voxels.symbol_at(extra) == FULL, s.id == owner.id);
        }
        assert_eq!(world.health(new), Ok(damage));
        assert_eq!(world.state_counts().checks, 0);
    }
}

#[test]
fn loaded_weld_replaces_sleeping_support_then_releases_cargo_on_deadline() {
    let velocity = DVec3::new(0.75, 0.25, 0.);
    let (mut world, base) = island([BASE], velocity);
    let post = world
        .spawn_rigid(model([STRUT]), Pose::IDENTITY, velocity)
        .unwrap();
    let cargo = world
        .spawn_rigid(model([TOP]), Pose::IDENTITY, velocity)
        .unwrap();
    world.set_contact_debug(true);
    let check_support = |world: &LogicWorld, expected: Option<SpatialId>| {
        let snapshot = world.snapshot(cargo).unwrap();
        let frame = snapshot.debug_contacts().unwrap();
        assert_eq!(frame.tick, snapshot.tick);
        assert!(!frame.truncated);
        let mut found = false;
        for contact in &frame.final_contacts {
            let other = if contact.first == cargo {
                contact.second
            } else if contact.second == cargo {
                contact.first
            } else {
                continue;
            };
            assert_eq!(
                Some(other),
                expected,
                "tick={} contact={contact:?}",
                frame.tick
            );
            found |= contact.supporting && contact.normal_impulse > 0.;
        }
        assert_eq!(
            found,
            expected.is_some(),
            "tick={} frame={frame:?}",
            frame.tick
        );
    };
    world.advance_before(90).unwrap();
    let source = world.snapshot(post).unwrap();
    assert!(source.sleeping && world.snapshot(cargo).unwrap().sleeping);
    let weld = WeldCommand {
        source: WeldFace::new(&source, STRUT, IVec3::NEG_Z),
        target: WeldFace::new(&world.snapshot(base).unwrap(), BASE, IVec3::Z),
        turns: 0,
    };
    let (due, orders) = accept(&mut world, [Command::Weld(weld)]);
    world.advance_before(due).unwrap();
    assert!(world.snapshot(post).unwrap().reserved(STRUT));
    check_support(&world, Some(post));
    let report = world.step([]).unwrap();
    assert_eq!(report.outcomes, [Outcome::Committed(orders[0], 1)]);
    assert!(world.snapshot(post).is_none());
    check_support(&world, Some(base));
    assert_eq!(world.snapshot(base).unwrap().voxels.symbol_at(STRUT), FULL);
    let (cut, orders) = accept(&mut world, [brush(base, Action::Dismantle, STRUT)]);
    world.advance_before(cut).unwrap();
    let before = world.snapshot(cargo).unwrap();
    assert!(before.sleeping);
    assert!(
        before
            .pose
            .translation
            .distance(world.snapshot(base).unwrap().pose.translation)
            < 1e-5
    );
    assert_eq!(
        world.step([]).unwrap().outcomes,
        [Outcome::Committed(orders[0], 2)]
    );
    for n in 1..=4 {
        if n > 1 {
            assert!(world.step([]).unwrap().outcomes.is_empty());
        }
        let state = world.snapshot(cargo).unwrap();
        check_support(&world, None);
        assert!(!state.sleeping);
        let expected = velocity - DVec3::Z * (9.81 * DT * f64::from(n));
        assert!(
            state.linear.distance(expected) < 1e-10,
            "tick={} cargo={cargo:?} v={:?} expected={expected:?} m/s",
            state.tick,
            state.linear
        );
        assert!(state.angular.length() < 1e-10);
    }
}

#[test]
fn deck_jump_replay_is_observer_independent_and_inherits_base_speed() {
    let feet = DVec3::new(0.75, 0.75, CELL);
    for velocity in [DVec3::ZERO, DVec3::new(0.75, 0.25, 0.)] {
        let run = |observe: bool| {
            let (mut world, id) = island(
                (0..12).flat_map(|x| (0..12).map(move |y| IVec3::new(x, y, 0))),
                velocity,
            );
            world.spawn_player(feet).unwrap();
            let mut frames = vec![];
            for tick in 0..50 {
                world.set_contact_debug(observe && tick % 3 != 0);
                if observe {
                    let _ = world.snapshots();
                }
                world.control(Control {
                    jump: tick == 30,
                    ..Control::default()
                });
                assert_eq!(world.step([]).unwrap().tick, tick);
                let player = world.player().unwrap();
                let deck = world.snapshot(id).unwrap();
                assert_eq!(
                    player.support.map(|s| s.body),
                    (tick < 30).then_some(id.get()),
                    "tick={tick} velocity={velocity:?}"
                );
                assert!(player.velocity.truncate().distance(velocity.truncate()) < 1e-8);
                let local = deck.pose.local(player.feet);
                assert!(local.truncate().distance(feet.truncate()) < 1e-5);
                if tick < 30 {
                    assert!(local.distance(feet) < 1e-5);
                } else {
                    assert!(local.z > feet.z && player.velocity.z > 0.);
                }
                frames.push((player, deck.pose, deck.linear, deck.angular, deck.sleeping));
            }
            frames
        };
        let plain = run(false);
        let debug = run(true);
        for (tick, (a, b)) in plain.iter().zip(debug).enumerate() {
            assert_eq!(*a, b, "tick={tick} velocity={velocity:?}");
        }
    }
}

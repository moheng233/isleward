use super::*;

fn request(w: &LogicWorld, target: SpatialId, locked: bool) -> TractorInput {
    let TractorInput::Grab {
        revision,
        direction,
        ..
    } = ray(w, target)
    else {
        unreachable!()
    };
    TractorInput::SetLocked {
        target,
        revision,
        direction,
        locked,
    }
}

#[test]
fn locking_a_moving_grip_stops_at_the_actual_world_pose_until_released() {
    let (mut w, deck, id) = fixture(DVec3::X * 0.75, DVec3::ZERO);
    w.tractor(ray(&w, id));
    aim(&mut w, DVec3::Y, 2., DQuat::from_rotation_z(1.2));
    step(&mut w, 6);
    let moving = w.snapshot(id).unwrap();
    assert!(moving.grip.is_some() && moving.linear.z > 0. && moving.angular.z > 0.);
    aim(&mut w, DVec3::X, 8., DQuat::IDENTITY);
    w.tractor(TractorInput::LockHeld);
    w.tractor(TractorInput::Release);
    step(&mut w, 1);
    let locked = w.snapshot(id).unwrap();
    assert!(locked.position_locked && locked.grip.is_none());
    assert_eq!(locked.pose, moving.pose);
    assert_eq!((locked.linear, locked.angular), (DVec3::ZERO, DVec3::ZERO));
    assert_eq!(locked.object_mass(), moving.free_mass);
    assert_eq!(locked.structure_revision, moving.structure_revision);
    assert!(locked.debug_body().unwrap().prescribed);
    assert!(!moving.debug_body().unwrap().prescribed);

    w.tractor(ray(&w, id));
    w.tractor(TractorInput::Launch {
        direction: DVec3::Z,
    });
    step(&mut w, 120);
    assert!(w.snapshot(deck).unwrap().pose.translation.x > 1.);
    assert_eq!(w.snapshot(id).unwrap().pose, moving.pose);
    w.tractor(request(&w, id, false));
    step(&mut w, 1);
    let free = w.snapshot(id).unwrap();
    assert!(!free.position_locked && !free.debug_body().unwrap().prescribed);
    assert_eq!(free.free_mass, moving.free_mass);
    assert!(free.linear.abs_diff_eq(DVec3::NEG_Z * 9.81 * DT, 1e-12));
    assert_eq!(free.angular, DVec3::ZERO);
    assert!(free.pose.translation.z < locked.pose.translation.z);
    assert!(locked.debug_body().unwrap().prescribed);
}

#[test]
fn unlocking_a_resting_box_restarts_its_sleep_timer_without_losing_the_load() {
    let (mut w, deck, id) = fixture(DVec3::ZERO, DVec3::ZERO);
    w.set_contact_debug(true);
    w.advance_before(35).unwrap();
    let before = w.snapshot(id).unwrap();
    assert!(before.sleeping && w.physics.balanced);
    let weight = before.free_mass.unwrap() * 9.81 * DT;

    w.tractor(request(&w, id, true));
    step(&mut w, 1);
    let locked = w.snapshot(id).unwrap();
    assert!(locked.position_locked && !locked.sleeping);
    assert!(locked.debug_contacts().unwrap().final_contacts.is_empty());
    step(&mut w, 35);
    w.tractor(request(&w, id, false));
    for n in 1..=35 {
        step(&mut w, 1);
        let s = w.snapshot(id).unwrap();
        let frame = s.debug_contacts().unwrap();
        assert!(!s.position_locked && !frame.truncated);
        assert!(s.pose.translation.distance(before.pose.translation) < 1e-10);
        if n < 30 {
            assert!(!s.sleeping && !w.physics.balanced, "n={n}");
            assert_eq!(frame.source_tick, s.tick);
        } else if n == 35 {
            assert!(s.sleeping && w.physics.balanced);
            assert!(frame.source_tick < s.tick && frame.events.is_empty());
        }
        let load: f64 = frame
            .events
            .iter()
            .chain(&frame.final_contacts)
            .filter(|c| (c.first, c.second) == (deck, id))
            .map(|c| c.normal_impulse)
            .sum();
        assert!((load - weight).abs() < 1e-10, "n={n} load={load}");
    }
}

#[test]
fn a_locked_body_carries_an_impact_and_unlocking_wakes_the_load_in_the_same_tick() {
    let (mut w, _, _) = fixture(DVec3::ZERO, DVec3::ZERO);
    let pose = Pose {
        translation: BOX + 2. * DVec3::X + DVec3::Z,
        ..Pose::IDENTITY
    };
    let model = solid(IVec3::new(-2, -2, 0), IVec3::new(1, 1, 3));
    let base = w.spawn_rigid(model.clone(), pose, DVec3::ZERO).unwrap();
    let load = w
        .spawn_rigid(
            model,
            Pose {
                translation: pose.translation + DVec3::Z,
                ..pose
            },
            -DVec3::Z,
        )
        .unwrap();
    w.tractor(request(&w, base, true));
    step(&mut w, 120);
    let support = w.snapshot(base).unwrap();
    let cargo = w.snapshot(load).unwrap();
    assert!(support.position_locked && support.debug_body().unwrap().prescribed);
    assert_eq!(support.pose, pose);
    assert!((cargo.pose.translation.z - 1.5).abs() < 1e-8);
    assert!(cargo.sleeping && w.physics.balanced);
    w.tractor(request(&w, base, false));
    step(&mut w, 1);
    for id in [base, load] {
        let s = w.snapshot(id).unwrap();
        assert!(!s.position_locked && !s.sleeping);
        assert!(s.linear.abs_diff_eq(DVec3::NEG_Z * 9.81 * DT, 1e-10));
    }
}

#[test]
fn locking_cancels_a_queued_launch_and_copies_stay_free() {
    let (mut w, deck, id) = fixture(DVec3::ZERO, DVec3::ZERO);
    let pose = w.snapshot(id).unwrap().pose;
    let input = ray(&w, id);
    let TractorInput::Grab { direction, .. } = input else {
        unreachable!()
    };
    w.tractor(input);
    w.tractor(TractorInput::Launch { direction });
    w.tractor(request(&w, id, true));
    step(&mut w, 1);
    let original = w.snapshot(id).unwrap();
    assert!(original.position_locked);
    assert_eq!((original.pose, original.linear), (pose, DVec3::ZERO));
    let sample = ObjectCopy::pick(&w.snapshots(), direction).unwrap();
    let destination = Pose {
        translation: pose.translation + DVec3::X + DVec3::Z,
        ..pose
    };
    let result = w
        .step_commands([ObjectCommand::Copy {
            sample,
            pose: destination,
        }
        .into()])
        .unwrap();
    assert_eq!(result.accepted[0].as_ref().unwrap().count, 1);
    let copy = w
        .snapshots()
        .into_iter()
        .find(|s| s.id != deck && s.id != id)
        .unwrap();
    assert!(!copy.position_locked && copy.linear.z < 0.);
    assert_eq!(copy.free_mass, original.object_mass());
    assert_eq!(w.snapshot(id).unwrap().pose, pose);
    assert!(w.snapshot(id).unwrap().position_locked);
}

#[test]
fn repeated_unlock_does_not_cancel_a_new_grip() {
    let (mut w, _, id) = fixture(DVec3::ZERO, DVec3::ZERO);
    w.tractor(request(&w, id, true));
    step(&mut w, 1);
    let unlock = request(&w, id, false);
    w.tractor(unlock);
    w.tractor(ray(&w, id));
    w.tractor(unlock);
    step(&mut w, 1);
    let s = w.snapshot(id).unwrap();
    assert!(s.grip.is_some() && !s.position_locked);
}

#[test]
fn direct_locks_validate_sight_revision_identity_and_player_support() {
    let (mut w, deck, id) = fixture(DVec3::ZERO, DVec3::ZERO);
    let (other, _, foreign) = fixture(DVec3::ZERO, DVec3::ZERO);
    w.tractor(request(&other, foreign, true));
    for (target, revision, direction, locked) in [
        (deck, 0, DVec3::NEG_Z, false),
        (
            id,
            1,
            BOX + 0.25 * DVec3::Z - w.player().unwrap().eye(),
            true,
        ),
        (id, 0, DVec3::NAN, true),
        (id, 0, DVec3::NEG_Z, true),
    ] {
        w.tractor(TractorInput::SetLocked {
            target,
            revision,
            direction,
            locked,
        });
    }
    step(&mut w, 1);
    assert!(!w.snapshot(id).unwrap().position_locked);
    assert!(w.snapshot(deck).unwrap().debug_body().unwrap().prescribed);
    w.tractor(ray(&w, id));
    step(&mut w, 1);
    assert!(w.snapshot(id).unwrap().grip.is_some());
    let wall = w
        .spawn(
            solid(IVec3::new(-6, 10, 0), IVec3::new(6, 10, 20)),
            Pose::IDENTITY,
        )
        .unwrap();
    w.enable_island(wall, IVec3::new(0, 10, 0), DVec3::ZERO)
        .unwrap();
    w.tractor(TractorInput::LockHeld);
    w.tractor(request(&w, id, true));
    step(&mut w, 1);
    assert!(!w.snapshot(id).unwrap().position_locked);
    let (mut w, _, id) = fixture(DVec3::ZERO, BOX + 0.5 * DVec3::Z);
    assert_eq!(w.player().unwrap().support.unwrap().body, id.get());
    w.tractor(request(&w, id, true));
    step(&mut w, 1);
    assert!(!w.snapshot(id).unwrap().position_locked);
}

#[test]
fn the_retained_grid_stays_locked_but_fragments_can_fall_and_the_anchor_can_be_removed() {
    let (mut w, _, id) = fixture(DVec3::ZERO, DVec3::ZERO);
    w.tractor(ray(&w, id));
    aim(&mut w, DVec3::Y, 3., DQuat::IDENTITY);
    step(&mut w, 60);
    w.tractor(TractorInput::LockHeld);
    step(&mut w, 1);
    let original = w.snapshot(id).unwrap();
    assert!(original.position_locked && original.pose.translation.z > 1.);
    let stale = request(&w, id, false);
    let cut = |columns: std::ops::Range<i32>| EditCommand {
        target: id,
        action: Action::Dismantle,
        material: Symbol::cube(31),
        cells: columns
            .flat_map(|x| (-2..2).flat_map(move |y| (0..4).map(move |z| IVec3::new(x, y, z))))
            .collect(),
    };
    let tick = w.step([cut(0..1)]).unwrap().tick;
    w.advance_before(tick + Action::Dismantle.duration())
        .unwrap();
    w.tractor(stale);
    assert_eq!(w.step([]).unwrap().committed, 16);
    let retained = w.snapshot(id).unwrap();
    assert!(retained.position_locked);
    assert_eq!(retained.pose, original.pose);
    let child = w
        .snapshots()
        .into_iter()
        .find(|s| s.family == original.family && s.id != id)
        .unwrap();
    assert!(!child.position_locked && child.linear.z < 0.);
    let tick = w.step([cut(-2..2)]).unwrap().tick;
    w.advance_before(tick + Action::Dismantle.duration() + 1)
        .unwrap();
    assert!(w.snapshot(id).is_none());
}

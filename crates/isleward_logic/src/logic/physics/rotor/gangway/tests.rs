use super::*;

fn slab(x: std::ops::Range<i32>, z: std::ops::Range<i32>) -> VoxelModel {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    for x in x {
        for y in -6..6 {
            for z in z.clone() {
                let shape = if x == -1 {
                    Shape::RampDownXPos
                } else {
                    Shape::Full
                };
                edit.set(
                    IVec3::new(x, y, z),
                    Symbol::from_geometry(shape.as_u8(), STEEL_PANEL),
                )
                .unwrap();
            }
        }
    }
    edit.publish();
    model
}

fn docked() -> Result<(LogicWorld, SpatialId, SpatialId), String> {
    let mut world = LogicWorld::default();
    let base = world.spawn(slab(0..16, -2..0), Pose::IDENTITY)?;
    world.enable_island(base, IVec3::new(10, 0, -1), DVec3::ZERO)?;
    let head = world.mount_gangway(base, slab(-18..0, -1..0), IVec3::ZERO)?;
    Ok((world, base, head))
}

#[test]
fn edits_cannot_remove_or_isolate_either_bearing() -> Result<(), String> {
    let (mut world, base, head) = docked()?;
    let cut = |target, cells| EditCommand {
        target,
        action: Action::Dismantle,
        material: Symbol::AIR,
        cells,
    };
    let result = world.step([
        cut(base, vec![-IVec3::Z]),
        cut(head, vec![-IVec3::Z - IVec3::X]),
    ])?;
    assert!(result.accepted.iter().all(Result::is_err));
    let seam = (-6..6)
        .flat_map(|y| (-2..0).map(move |z| IVec3::new(1, y, z)))
        .collect();
    let result = world.step([cut(base, seam)])?;
    assert_eq!(result.accepted[0], Ok(24));
    world.advance_before(result.tick + Action::Dismantle.duration())?;
    let done = world.step([])?;
    assert!(
        matches!(done.outcomes.as_slice(), [Outcome::Rejected(_,reason)] if reason.contains("铰链"))
    );
    assert_eq!(world.snapshots().len(), 2);
    assert!(world.gangway(base).unwrap().deployed());
    Ok(())
}

#[test]
fn stow_requires_a_clear_tread_and_a_live_mount() -> Result<(), String> {
    let (mut world, base, head) = docked()?;
    assert!(!world.despawn(base) && !world.despawn(head));
    assert!(world.snapshot(head).unwrap().check_position_lock().is_err());
    assert!(
        world
            .mount_gangway(base, slab(-18..0, -1..0), IVec3::ZERO)
            .is_err()
    );
    world.spawn_player(DVec3::new(-1., 0., 0.001))?;
    world.advance_before(30)?;
    let player = world.player().unwrap();
    assert_eq!(player.support.unwrap().body, head.local);
    assert!(world.set_gangway(base, true).is_err());
    world.advance_before(90)?;
    let reading = world.snapshot(base).unwrap().gangway().unwrap();
    assert!(reading.deployed(), "{reading:?}");
    assert_eq!(world.gangway(base).unwrap(), reading);
    assert_eq!(world.player().unwrap().support.unwrap().body, head.local);
    Ok(())
}

#[test]
fn obstruction_stops_the_motor_short_of_the_stowed_signal() -> Result<(), String> {
    let (mut world, base, head) = docked()?;
    let wall = world.spawn(slab(-15..-9, 4..6), Pose::IDENTITY)?;
    world.enable_island(wall, IVec3::new(-12, 0, 4), DVec3::ZERO)?;
    world.set_gangway(base, true)?;
    world.advance_before(20)?;
    assert!(world.gangway(base).unwrap().moving());
    world.advance_before(210)?;
    let reading = world.gangway(base).unwrap();
    assert!(
        reading.blocked && !reading.stowed() && !reading.moving(),
        "{reading:?}"
    );
    assert!((0.12..0.35).contains(&reading.angle), "{reading:?}");
    world.set_gangway(base, false)?;
    world.advance_before(300)?;
    assert!(world.gangway(base).unwrap().deployed());
    world.set_gangway(base, true)?;
    world.advance_before(390)?;
    assert!(world.gangway(base).unwrap().blocked);
    assert!(world.despawn(wall));
    world.advance_before(600)?;
    let reading = world.gangway(base).unwrap();
    assert!(reading.stowed() && !reading.blocked, "{reading:?}");
    let actual = world.snapshot(head).unwrap().pose.rotation;
    assert!(
        actual.angle_between(DQuat::from_rotation_y(STOWED)) < 0.003,
        "{actual:?}"
    );
    world.set_gangway(base, false)?;
    world.advance_before(810)?;
    let reading = world.gangway(base).unwrap();
    assert!(reading.deployed(), "{reading:?}");
    Ok(())
}

#[test]
fn free_hull_recoils_while_hinge_follows_the_root() -> Result<(), String> {
    let mut world = LogicWorld::default();
    let velocity = DVec3::new(0.5, -0.1, 0.2);
    let base = world.spawn_rigid(slab(0..16, -4..0), Pose::IDENTITY, velocity)?;
    let head = world.mount_gangway(base, slab(-18..0, -1..0), IVec3::ZERO)?;
    let center = |world: &LogicWorld| {
        let root = world.physics.projection.body(base).unwrap();
        let ramp = world.physics.projection.body(head).unwrap();
        (root.mass.kg * root.center() + ramp.mass.kg * ramp.center())
            / (root.mass.kg + ramp.mass.kg)
    };
    let start = center(&world);
    world.set_gangway(base, true)?;
    for t in 1..=240 {
        world.step([])?;
        let a = world.snapshot(base).unwrap();
        let b = world.snapshot(head).unwrap();
        let axis = b.pose.point(REST.local(DVec3::ZERO));
        assert!(
            a.pose.translation.distance(axis) < 0.001,
            "tick {t} {:?} {:?}",
            a.pose,
            b.pose
        );
        let error = (start + velocity * (f64::from(t) * DT)).distance(center(&world));
        assert!(error < 0.001, "tick {t} COM {error}");
        if t == 60 {
            assert!(
                a.angular.y < -0.01 && b.angular.y > 0.01,
                "{:?} {:?}",
                a.angular,
                b.angular
            );
        }
    }
    let reading = world.gangway(base).unwrap();
    assert!(reading.stowed(), "{reading:?}");
    Ok(())
}

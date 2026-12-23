use super::*;

mod structure;

fn edit(target: SpatialId, action: Action, cells: Vec<IVec3>) -> EditCommand {
    EditCommand {
        target,
        action,
        material: Symbol::cube(31),
        cells,
    }
}

fn wall(half: i32) -> Vec<IVec3> {
    (0..8)
        .flat_map(|z| (2..4).flat_map(move |y| (-half..half).map(move |x| IVec3::new(x, y, z))))
        .collect()
}

#[test]
fn edit_commands_settle_identically_without_frames_and_at_different_frame_rates() {
    for fps in [0, 15, 60, 144] {
        let mut world = LogicWorld::default();
        let id = world.spawn(VoxelModel::empty(), Pose::IDENTITY).unwrap();
        let mut displayed = None;
        let mut frame = 0;
        let mut commits = Vec::new();
        for tick in 0..=118 {
            let input = match tick {
                1 => Some((Action::Place, 8, 256)),
                40 => Some((Action::Dismantle, 8, 256)),
                50 => Some((Action::Destroy, 2, 64)),
                55 => Some((Action::Destroy, 2, 0)),
                _ => None,
            };
            let report = world
                .step(input.map(|(action, half, _)| edit(id, action, wall(half))))
                .unwrap();
            assert_eq!(report.tick, tick);
            assert_eq!(
                report.accepted,
                input.map(|(_, _, n)| Ok(n)).into_iter().collect::<Vec<_>>()
            );
            if report.committed != 0 {
                commits.push((tick, report.committed));
            }
            while frame * 60 < (tick + 1) * fps {
                let state = world.snapshot(id).unwrap();
                assert_eq!(state.tick, tick);
                assert_eq!(state.structure_revision, commits.len() as u64);
                for cell in wall(8) {
                    let solid = (31..70).contains(&tick)
                        || ((70..110).contains(&tick) && (-2..2).contains(&cell.x));
                    assert_eq!(state.voxels.symbol_at(cell).is_air(), !solid);
                }
                displayed = Some(state);
                frame += 1;
            }
        }
        assert_eq!(commits, [(31, 256), (70, 192), (110, 64)]);
        assert_eq!(displayed.is_some(), fps != 0);
        let state = world.snapshot(id).unwrap();
        assert_eq!(state.voxels.occupied_voxels(), 0);
        assert_eq!((state.structure_revision, state.voxels.version()), (3, 3));
        assert!(state.candidate.is_none() && state.active().len() == 0);
    }
}

#[test]
fn preemption_keeps_the_old_projection_immutable_and_publishes_only_the_exact_successor() {
    let mut world = LogicWorld::default();
    let id = world.spawn(VoxelModel::empty(), Pose::IDENTITY).unwrap();
    let pair = vec![IVec3::ZERO, IVec3::X];
    world.step([edit(id, Action::Place, pair.clone())]).unwrap();
    world.advance_before(40).unwrap();
    world.step([edit(id, Action::Dismantle, pair)]).unwrap();
    let before = world.snapshot(id).unwrap();
    world.advance_before(50).unwrap();
    world
        .step([edit(id, Action::Destroy, vec![IVec3::X])])
        .unwrap();
    let after = world.snapshot(id).unwrap();
    assert_eq!(before.active().next().unwrap().changes().len(), 2);
    assert_eq!(after.active().next().unwrap().changes().len(), 1);
    assert!(Arc::ptr_eq(&before.voxels, &after.voxels));
    let stale = before.candidate.as_ref().unwrap();
    let valid = after.candidate.as_ref().unwrap();
    assert_eq!(stale.version(), valid.version());
    assert!(!Arc::ptr_eq(stale, valid));
    world.advance_before(71).unwrap();
    let committed = world.snapshot(id).unwrap();
    assert!(Arc::ptr_eq(&committed.voxels, valid));
    assert!(before.reserved(IVec3::ZERO) && !committed.reserved(IVec3::ZERO));
    assert!(committed.reserved(IVec3::X));
    assert!(world.advance_before(70).is_err());
    assert_eq!(world.next_tick(), 71);
    world.advance_before(111).unwrap();
    assert_eq!(world.snapshot(id).unwrap().voxels.occupied_voxels(), 0);
}

#[test]
fn reservations_are_local_and_stale_targets_cannot_edit_replacements() {
    let mut world = LogicWorld::default();
    let pose = Pose {
        translation: DVec3::X * 1e6,
        rotation: DQuat::from_rotation_z(0.5),
    };
    let a = world.spawn(VoxelModel::empty(), Pose::IDENTITY).unwrap();
    let b = world.spawn(VoxelModel::empty(), pose).unwrap();
    let place = |id| edit(id, Action::Place, vec![IVec3::ZERO]);
    let result = world.step([place(a), place(b), place(a)]).unwrap();
    assert_eq!(result.accepted, [Ok(1), Ok(1), Ok(0)]);
    assert!(world.despawn(a));
    let replacement = world.spawn(VoxelModel::empty(), Pose::IDENTITY).unwrap();
    assert_ne!(a, replacement);
    let invalid = EditCommand {
        material: Symbol::AIR,
        ..place(replacement)
    };
    let result = world.step([place(a), invalid, place(b)]).unwrap();
    assert!(result.accepted[0].is_err() && result.accepted[1].is_err());
    assert_eq!(result.accepted[2], Ok(0));
    world.advance_before(30).unwrap();
    let result = world
        .step([edit(b, Action::Dismantle, vec![IVec3::ZERO])])
        .unwrap();
    assert_eq!(result.accepted, [Ok(0)]);
    assert_eq!(result.committed, 1);
    let second = world.snapshot(b).unwrap();
    assert_eq!(second.pose, pose);
    assert_eq!(second.voxels.occupied_voxels(), 1);
    assert!(world.snapshot(a).is_none());
    assert_eq!(world.snapshot(replacement).unwrap().voxels.version(), 0);
}

#[test]
fn contact_debug_is_opt_in_and_does_not_fabricate_empty_body_samples() {
    let mut world = LogicWorld::default();
    let id = world.spawn(VoxelModel::empty(), Pose::IDENTITY).unwrap();
    let initial = world.snapshot(id).unwrap();
    assert!(initial.debug_contacts().is_none());
    assert!(initial.debug_body().is_none());
    assert!(initial.debug_player_support().is_none());

    world.set_contact_debug(true);
    world.step([]).unwrap();
    let enabled = world.snapshot(id).unwrap();
    assert!(enabled.debug_contacts().is_none());

    world.set_contact_debug(false);
    assert!(world.snapshot(id).unwrap().debug_contacts().is_none());
}

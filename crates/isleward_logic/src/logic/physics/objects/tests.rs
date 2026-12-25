use super::*;
use crate::{
    logic::weld::{WeldCommand, WeldFace},
    part::{PartConfig, PartId, PartType, TreeConfig},
};
use voxel::Orientation;

const TOP: IVec3 = IVec3::new(0, 0, 3);
const ORIGIN: DVec3 = DVec3::new(0., 4., 1.375);

fn pose(translation: DVec3) -> Pose {
    Pose {
        translation,
        ..Pose::IDENTITY
    }
}

fn block() -> VoxelModel {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    edit.fill(IVec3::new(-2, -2, 0), IVec3::new(1, 1, 3), Symbol::cube(31))
        .unwrap();
    edit.publish();
    model
}

fn fixture(velocity: DVec3) -> (LogicWorld, SpatialId) {
    let mut w = LogicWorld::default();
    let id = w.spawn_rigid(block(), pose(ORIGIN), velocity).unwrap();
    w.spawn_player(DVec3::ZERO).unwrap();
    (w, id)
}

fn install(w: &mut LogicWorld, target: SpatialId, part: PartId) -> PartRef {
    let mut install = Placement::new(
        PartType::native(part),
        TOP + IVec3::Z,
        Orientation::default().rotate(),
    )
    .supported_by(TOP);
    if part == PartId::Oak {
        install.orientation = Orientation::default();
        install.config = PartConfig::Tree(TreeConfig {
            seed: 58,
            height_mm: 5000,
            crown_width_mm: 4200,
            trunk_diameter_mm: 390,
            yaw_deg: -90,
            foliage: [0xd7, 0x7e, 0x27],
            bark: [0x89, 0x45, 0x22],
        });
    }
    let order = StructureCommand {
        target,
        action: Action::Place,
        voxels: vec![],
        remove: vec![],
        install: vec![install],
    };
    let report = w.step_commands([order.into()]).unwrap();
    assert_eq!(report.accepted[0].as_ref().unwrap().count, 1);
    w.advance_before(report.tick + Action::Place.duration())
        .unwrap();
    assert_eq!(w.step([]).unwrap().committed, 1);
    w.attachments(target).unwrap().next().unwrap().0
}

fn aim(w: &LogicWorld, id: SpatialId) -> DVec3 {
    let state = w.snapshot(id).unwrap();
    state.pose.point(DVec3::new(0.12, -0.25, 0.25)) - w.player().unwrap().eye()
}

fn sample(w: &LogicWorld, id: SpatialId) -> ObjectCopy {
    let sample = ObjectCopy::pick(&w.snapshots(), aim(w, id)).unwrap();
    assert_eq!(sample.target(), id);
    assert!(
        sample
            .local_point()
            .abs_diff_eq(DVec3::new(0.12, -0.25, 0.25), 1e-6)
    );
    sample
}

fn grab(w: &mut LogicWorld, target: SpatialId) -> ObjectCommand {
    let revision = w.snapshot(target).unwrap().structure_revision;
    w.tractor(TractorInput::Grab {
        target,
        revision,
        direction: aim(w, target),
    });
    w.step([]).unwrap();
    assert!(w.snapshot(target).unwrap().grip.is_some());
    ObjectCommand::Delete { target, revision }
}

fn append(target: SpatialId) -> Command {
    EditCommand {
        target,
        action: Action::Place,
        material: Symbol::cube(31),
        cells: vec![IVec3::X * 2],
    }
    .into()
}

#[test]
fn repeated_copy_forks_configuration_without_motion_damage_or_due_work() {
    let (mut w, id) = fixture(DVec3::X);
    let tree = install(&mut w, id, PartId::Oak);
    grab(&mut w, id);
    w.tractor(TractorInput::Aim {
        direction: DVec3::Y,
        distance: 3.75,
        turn: DQuat::from_rotation_z(0.15),
    });
    w.step([]).unwrap();
    w.tractor(TractorInput::Release);
    w.step([]).unwrap();
    let wounded = Health {
        current: 30,
        limit: 100,
    };
    w.set_health(tree, wounded).unwrap();
    let check = w.schedule_health_check(tree, w.next_tick() + 80).unwrap();
    let source = w.snapshot(id).unwrap();
    assert_ne!(source.linear, DVec3::ZERO);
    assert_ne!(source.angular, DVec3::ZERO);
    let sample = sample(&w, id);
    let places = [-6., 6.].map(|x| Pose {
        rotation: DQuat::from_rotation_z(0.3),
        translation: ORIGIN + DVec3::X * x,
    });
    let report = w
        .step_commands(places.map(|pose| ObjectCommand::Copy { sample, pose }.into()))
        .unwrap();
    assert_eq!(report.committed, 2, "{:?}", report.accepted);
    assert!(report.accepted.iter().all(|a| *a
        == Ok(Acceptance {
            transaction: None,
            count: 1
        })));
    let snapshots = w.snapshots();
    assert_eq!(snapshots.len(), 3);
    let mut keys = BTreeSet::from([tree.key()]);
    let original = w.part(tree).unwrap();
    for (copy, expected_pose) in snapshots[1..].iter().zip(places) {
        assert_eq!(copy.family, copy.id);
        assert_eq!(copy.family_size(), 1);
        assert_eq!(copy.pose, expected_pose);
        assert_eq!(copy.linear, DVec3::ZERO);
        assert_eq!(copy.angular, DVec3::ZERO);
        assert_eq!(copy.free_mass, source.free_mass);
        assert!(Arc::ptr_eq(&copy.voxels, &source.voxels));
        assert!(copy.grip.is_none() && copy.active().len() == 0);
        let cloned = copy.parts.iter().next().unwrap();
        assert!(keys.insert(cloned.key()));
        assert_eq!(cloned.tree_config(), original.tree_config());
        assert_eq!(cloned.attachment(), original.attachment());
        assert_eq!(cloned.support(), Some(TOP));
        assert_eq!(
            w.health(copy.part_ref(cloned.key()).unwrap())
                .unwrap()
                .current,
            100
        );
    }
    assert_eq!(w.state_counts().checks, 1);
    assert_eq!(w.state_counts().health_rows, 1);
    let fork = snapshots[1].id;
    let report = w.step_commands([append(fork)]).unwrap();
    w.advance_before(report.tick + Action::Place.duration())
        .unwrap();
    assert_eq!(w.step([]).unwrap().committed, 1);
    for s in w.snapshots() {
        let mut cells = 0;
        s.visit_occupied_voxels(|at, symbol| {
            assert_eq!(symbol, s.voxels.symbol_at(at));
            assert!(!symbol.is_air());
            cells += 1;
        });
        assert_eq!(cells, if s.id == fork { 65 } else { 64 });
    }
    w.advance_before(check.due()).unwrap();
    assert_eq!(w.step([]).unwrap().health_checks, [(check, wounded)]);
}

#[test]
fn preview_and_commit_check_original_player_part_and_same_tick_copies() {
    let (mut w, id) = fixture(DVec3::ZERO);
    install(&mut w, id, PartId::Cargo);
    let sample = sample(&w, id);
    let dest = pose(ORIGIN + 3. * DVec3::X);
    assert!(sample.preview(&w.snapshot(id).unwrap(), dest).is_ok());
    let blocker = w
        .spawn_rigid(
            block(),
            pose(dest.translation + DVec3::Z * 0.75),
            DVec3::ZERO,
        )
        .unwrap();
    let s = w.snapshot(id).unwrap();
    for placement in [
        s.pose,
        Pose::IDENTITY,
        dest,
        pose(DVec3::Y * 30.),
        pose(DVec3::NAN),
    ] {
        assert!(sample.preview(&s, placement).is_err());
        let r = w
            .step_commands([ObjectCommand::Copy {
                sample,
                pose: placement,
            }
            .into()])
            .unwrap();
        assert!(r.accepted[0].is_err() && r.committed == 0);
    }
    assert!(w.despawn(blocker));
    let command = ObjectCommand::Copy { sample, pose: dest };
    let result = w.step_commands([command.into(), command.into()]).unwrap();
    assert!(matches!(&result.accepted[..], [Ok(_), Err(_)]));
    assert_eq!(result.committed, 1);
    assert_eq!(w.snapshots().len(), 2);
    let original = s.parts.iter().next().unwrap();
    let copy = w.snapshots().pop().unwrap();
    let part = copy.parts.iter().next().unwrap();
    assert_eq!(part.attachment(), original.attachment());
    assert_ne!(part.key(), original.key());
}

#[test]
fn contact_is_allowed_but_rotating_the_copy_through_the_original_is_not() {
    let (mut w, id) = fixture(DVec3::ZERO);
    let sample = sample(&w, id);
    let touching = pose(ORIGIN + 0.5 * DVec3::X);
    let penetrating = Pose {
        rotation: DQuat::from_rotation_z(std::f64::consts::FRAC_PI_4),
        ..touching
    };
    let source = w.snapshot(id).unwrap();
    assert!(sample.preview(&source, touching).is_ok());
    assert!(sample.preview(&source, penetrating).is_err());
    let received = w
        .step_commands(
            [penetrating, touching].map(|pose| ObjectCommand::Copy { sample, pose }.into()),
        )
        .unwrap();
    assert!(matches!(&received.accepted[..], [Err(_), Ok(_)]));
}

#[test]
fn image_enumeration_does_not_span_the_empty_gap_or_drop_extreme_coordinates() {
    let mut w = LogicWorld::default();
    let mut voxels = VoxelModel::empty();
    let mut edit = voxels.begin_edit();
    let occupied = [i32::MIN, -1, 0, i32::MAX];
    for x in occupied {
        edit.set(IVec3::new(x, 3, 2), Symbol::cube(22)).unwrap();
    }
    edit.publish();
    let id = w.spawn(voxels, Pose::IDENTITY).unwrap();
    let mut seen = vec![];
    w.snapshot(id)
        .unwrap()
        .visit_occupied_voxels(|cell, symbol| {
            assert_eq!(symbol, Symbol::cube(22));
            seen.push(cell.x);
        });
    seen.sort_unstable();
    assert_eq!(seen, occupied);
}

#[test]
fn intervening_copy_occludes_both_preview_and_commit() {
    let (mut w, id) = fixture(DVec3::ZERO);
    let sample = sample(&w, id);
    let source = w.snapshot(id).unwrap();
    let dest = pose(ORIGIN + DVec3::X * 2.);
    let between = pose(ORIGIN - DVec3::Y * 2.);
    let first = w
        .step_commands([ObjectCommand::Copy {
            sample,
            pose: between,
        }
        .into()])
        .unwrap();
    assert_eq!(first.committed, 1);
    assert!(sample.preview(&source, dest).is_ok());
    assert!(sample.preview(&w.snapshot(id).unwrap(), dest).is_err());
    let second = w
        .step_commands([ObjectCommand::Copy { sample, pose: dest }.into()])
        .unwrap();
    assert!(second.accepted[0].is_err() && second.committed == 0);
}

#[test]
fn delete_needs_the_live_grip_and_clears_body_lock_and_part_deadlines_once() {
    let (mut w, id) = fixture(DVec3::ZERO);
    let tree = install(&mut w, id, PartId::Oak);
    w.set_health(
        tree,
        Health {
            current: 50,
            limit: 100,
        },
    )
    .unwrap();
    let check = w.schedule_health_check(tree, w.next_tick() + 6).unwrap();
    let sample = sample(&w, id);
    let stale = ObjectCommand::Delete {
        target: id,
        revision: sample.revision(),
    };
    let result = w.step_commands([stale.into()]).unwrap();
    assert!(result.accepted[0].is_err());
    let delete = grab(&mut w, id);
    let direction = aim(&w, id);
    w.tractor(TractorInput::Aim {
        direction,
        distance: 3.,
        turn: DQuat::IDENTITY,
    });
    let result = w.step_commands([delete.into(), delete.into()]).unwrap();
    assert!(matches!(&result.accepted[..], [Ok(_), Err(_)]));
    assert_eq!(result.committed, 1);
    assert!(w.snapshot(id).is_none() && w.part(tree).is_none());
    assert!(w.physics.tractor.grip(id, sample.revision()).is_none());
    assert!(
        w.pick(w.player().unwrap().eye(), direction, Grip::REACH)
            .is_none()
    );
    assert_eq!(w.state_counts().checks, 0);
    assert_eq!(w.state_counts().health_rows, 0);
    assert!(!w.cancel_health_check(check));
    let replacement = w.spawn_rigid(block(), pose(ORIGIN), DVec3::ZERO).unwrap();
    assert_ne!(replacement, id);
    let copy = ObjectCommand::Copy {
        sample,
        pose: pose(ORIGIN + DVec3::X),
    };
    let report = w.step_commands([delete.into(), copy.into()]).unwrap();
    assert!(report.accepted.iter().all(Result::is_err));
    assert!(w.snapshot(replacement).is_some());
    w.advance_before(check.due()).unwrap();
    assert!(w.step([]).unwrap().health_checks.is_empty());
}

#[test]
fn release_launch_regrab_and_obstruction_all_cancel_delete() {
    for input in [
        Some(TractorInput::Release),
        Some(TractorInput::Launch {
            direction: DVec3::Y,
        }),
        None,
    ] {
        let (mut w, id) = fixture(DVec3::ZERO);
        let other = w
            .spawn_rigid(block(), pose(ORIGIN + DVec3::X * 2.), DVec3::ZERO)
            .unwrap();
        let delete = grab(&mut w, id);
        let wrong_revision = ObjectCommand::Delete {
            target: id,
            revision: 1,
        };
        let wrong_target = ObjectCommand::Delete {
            target: other,
            revision: 0,
        };
        let r = w
            .step_commands([wrong_revision.into(), wrong_target.into()])
            .unwrap();
        assert!(r.accepted.iter().all(Result::is_err));
        w.tractor(input.unwrap_or_else(|| TractorInput::Grab {
            target: other,
            revision: 0,
            direction: aim(&w, other),
        }));
        let r = w
            .step_commands([delete.into(), wrong_target.into()])
            .unwrap();
        assert!(r.accepted.iter().all(Result::is_err));
        assert_eq!(w.snapshots().len(), 2);
    }
    let (mut w, id) = fixture(DVec3::ZERO);
    let delete = grab(&mut w, id);
    w.spawn_rigid(block(), pose(ORIGIN - DVec3::Y * 2.), DVec3::ZERO)
        .unwrap();
    let result = w.step_commands([delete.into()]).unwrap();
    assert!(result.accepted[0].is_err());
    assert!(w.snapshot(id).unwrap().grip.is_none());
}

#[test]
fn pending_construction_and_weld_export_protect_source_even_with_a_grip() {
    for welding in [false, true] {
        let (mut w, id) = fixture(DVec3::ZERO);
        let sample = sample(&w, id);
        let delete = grab(&mut w, id);
        let busy = if welding {
            let target = w
                .spawn_rigid(block(), pose(ORIGIN + DVec3::X * 5.), DVec3::ZERO)
                .unwrap();
            Command::Weld(WeldCommand {
                source: WeldFace::new(&w.snapshot(id).unwrap(), IVec3::ZERO, IVec3::NEG_Z),
                target: WeldFace::new(&w.snapshot(target).unwrap(), TOP, IVec3::Z),
                turns: 0,
            })
        } else {
            append(id)
        };
        let copy = ObjectCommand::Copy {
            sample,
            pose: pose(ORIGIN - DVec3::X * 3.),
        };
        let r = w.step_commands([busy, copy.into(), delete.into()]).unwrap();
        assert!(
            matches!(&r.accepted[..], [Ok(_), Err(_), Err(_)]),
            "{:?}",
            r.accepted
        );
        assert!(w.snapshot(id).unwrap().check_object_edit().is_err());
        w.advance_before(r.tick + Action::Place.duration()).unwrap();
        assert!(w.step([]).unwrap().committed > 0);
        assert!(w.step_commands([copy.into()]).unwrap().accepted[0].is_err());
    }
}

#[test]
fn fixed_bodies_player_support_and_distant_originals_are_not_copy_sources() {
    let mut w = LogicWorld::default();
    let island = w.spawn(block(), Pose::IDENTITY).unwrap();
    w.enable_island(island, IVec3::ZERO, DVec3::ZERO).unwrap();
    let id = w
        .spawn_rigid(block(), pose(DVec3::Z * 0.5), DVec3::ZERO)
        .unwrap();
    w.spawn_player(DVec3::Z).unwrap();
    w.advance_before(8).unwrap();
    assert_eq!(w.player().unwrap().support.unwrap().body, id.get());
    assert!(w.snapshot(island).unwrap().check_object_edit().is_err());
    assert!(w.snapshot(id).unwrap().check_object_edit().is_err());
    assert!(ObjectCopy::pick(&w.snapshots(), DVec3::NEG_Z).is_err());

    let (mut w, id) = fixture(DVec3::Y * 8.);
    let sample = sample(&w, id);
    w.advance_before(120).unwrap();
    assert!(sample.check_source(&w.snapshot(id).unwrap()).is_err());
    let copy = ObjectCommand::Copy {
        sample,
        pose: pose(ORIGIN),
    };
    assert!(w.step_commands([copy.into()]).unwrap().accepted[0].is_err());
}

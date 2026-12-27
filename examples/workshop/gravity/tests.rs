use super::*;
use crate::part::{PartId, PartType, Placement};
use isleward_render::PartIntent;

fn fixture() -> (LogicWorld, SpatialId, Camera) {
    let mut world = LogicWorld::default();
    let id = practice_crate(&mut world).unwrap();
    let cell = IVec3::new(0, 0, 5);
    let cargo = Placement::new(
        PartType::native(PartId::Cargo),
        cell + IVec3::Z,
        Orientation::default(),
    )
    .supported_by(cell);
    let install = StructureCommand {
        target: id,
        action: Action::Place,
        voxels: vec![],
        remove: vec![],
        install: vec![cargo],
    };
    let report = world.step_commands([install.into()]).unwrap();
    assert!(report.accepted[0].is_ok());
    world.advance_before(Action::Place.duration() + 1).unwrap();
    assert_eq!(world.snapshot(id).unwrap().parts.len(), 1);
    world
        .spawn_player(PRACTICE + DVec3::new(0., -3., -1.2))
        .unwrap();
    let mut camera = Camera::new(PRACTICE);
    camera.position = world.player().unwrap().eye();
    camera.look_at(PRACTICE + DVec3::new(0.2, -0.375, 0.42));
    (world, id, camera)
}

fn grab(world: &mut LogicWorld, target: SpatialId, camera: &Camera) -> Handle {
    let revision = world.snapshot(target).unwrap().structure_revision;
    let issued_for = world.next_tick();
    world.tractor(TractorInput::Grab {
        target,
        revision,
        direction: camera.forward(),
    });
    world.step([]).unwrap();
    let distance = world.snapshot(target).unwrap().grip.unwrap().distance;
    Handle {
        target,
        revision,
        issued_for,
        distance,
        turn: DQuat::IDENTITY,
        delete: None,
    }
}

#[test]
fn replica_keeps_offset_grip_and_previews_each_placement_without_moving_source() {
    let (mut world, id, mut camera) = fixture();
    let original = world.snapshot(id).unwrap();
    let mut copy = Replica::pick(&world.snapshots(), &camera).unwrap();
    assert_eq!(copy.sample.target(), id);
    assert!(copy.sample.local_point().x > 0.15);
    assert!(copy.placement().is_err());
    let mut layers = Vec::new();
    let mut framing = Framing::default();
    let blocked = framing
        .present(Some(&copy), None, &world.snapshots(), None, &mut layers)
        .unwrap();
    assert_eq!(blocked.intent, PartIntent::Blocked);
    assert_eq!(blocked.pose, copy.pose);
    assert!(layers.is_empty());

    copy.distance = 3.5;
    copy.pose.rotation = DQuat::from_rotation_z(0.6);
    for direction in [DVec3::X, DVec3::NEG_Y] {
        camera.look_at(camera.position + direction);
        copy.update(&world.snapshots(), &camera).unwrap();
        let point = copy.pose.point(copy.sample.local_point());
        assert!(point.abs_diff_eq(camera.position + direction * copy.distance, 1e-9));
        let preview = framing
            .present(Some(&copy), None, &world.snapshots(), None, &mut layers)
            .unwrap();
        assert_eq!(preview.pose, copy.pose);
        assert_eq!(preview.intent, PartIntent::Place);
        assert!(layers.is_empty());
        let report = world
            .step_commands([copy.placement().unwrap().into()])
            .unwrap();
        report.accepted[0].as_ref().unwrap();
        copy.update(&world.snapshots(), &camera).unwrap();
        assert!(copy.placement().is_err());
    }
    let states = world.snapshots();
    assert_eq!(states.len(), 3);
    assert!(states.iter().all(|state| state.parts.len() == 1));
    assert_eq!(world.snapshot(id).unwrap().pose, original.pose);
    assert!(world.despawn(id));
    assert!(copy.update(&world.snapshots(), &camera).is_err());
}

#[test]
fn delete_requires_confirmed_lock_then_waits_48_ticks_and_submits_once() {
    let (mut world, id, camera) = fixture();
    let before = world.snapshots();
    let mut handle = grab(&mut world, id, &camera);
    let start = handle.issued_for;
    assert!(handle.begin_delete(&before, start).is_err());
    handle.begin_delete(&world.snapshots(), start).unwrap();
    assert_eq!(handle.delete.as_ref().unwrap().progress(start + 24), 0.5);
    let mut layers = Vec::new();
    let mut framing = Framing::default();
    let red = framing
        .present(None, Some(&handle), &world.snapshots(), None, &mut layers)
        .unwrap();
    assert_eq!(red.intent, PartIntent::Blocked);
    let outline = layers[0].selection.as_ref().unwrap();
    assert_eq!(outline.max.z, 10);
    world.advance_before(start + 48).unwrap();
    assert!(
        handle
            .advance_delete(&world.snapshots(), start + 47)
            .is_none()
    );
    world.step([]).unwrap();
    let command = handle
        .advance_delete(&world.snapshots(), start + 48)
        .unwrap();
    assert_eq!(
        command,
        ObjectCommand::Delete {
            target: id,
            revision: handle.revision
        }
    );
    assert!(
        handle
            .advance_delete(&world.snapshots(), start + 49)
            .is_none()
    );
    let report = world.step_commands([command.into()]).unwrap();
    report.accepted[0].as_ref().unwrap();
    assert!(world.snapshot(id).is_none());
}

#[test]
fn frame_includes_installed_parts_and_never_switches_to_a_bystander_during_a_grab() {
    let (mut world, id, camera) = fixture();
    let mut framing = Framing::default();
    let mut layers = Vec::new();
    let actor = world.snapshot(id).unwrap();
    framing.present(None, None, &world.snapshots(), Some(&actor), &mut layers);
    let aim = layers.pop().unwrap().selection.unwrap();
    assert_eq!(aim.max.z, 10);
    let mut copy = Replica::pick(&world.snapshots(), &camera).unwrap();
    let mut side = camera;
    side.look_at(side.position + DVec3::X);
    copy.update(&world.snapshots(), &side).unwrap();
    world
        .step_commands([copy.placement().unwrap().into()])
        .unwrap()
        .accepted[0]
        .as_ref()
        .unwrap();
    side.look_at(PRACTICE + DVec3::new(0.2, -0.375, 0.42));
    let handle = grab(&mut world, id, &side);
    let states = world.snapshots();
    let other = states.iter().find(|s| s.id != id).unwrap();
    framing.present(None, Some(&handle), &states, Some(other), &mut layers);
    assert_eq!(layers.pop().unwrap().pose, world.snapshot(id).unwrap().pose);
    world.tractor(TractorInput::Release);
    world.step([]).unwrap();
    framing.present(
        None,
        Some(&handle),
        &world.snapshots(),
        Some(other),
        &mut layers,
    );
    assert!(layers.is_empty());
}

#[test]
fn losing_or_replacing_the_grip_cancels_the_countdown() {
    let (mut world, id, mut camera) = fixture();
    let mut copy = Replica::pick(&world.snapshots(), &camera).unwrap();
    let old = camera.forward();
    camera.look_at(camera.position + DVec3::X);
    copy.update(&world.snapshots(), &camera).unwrap();
    let report = world
        .step_commands([copy.placement().unwrap().into()])
        .unwrap();
    report.accepted[0].as_ref().unwrap();
    let other = world
        .snapshots()
        .into_iter()
        .find(|s| s.id != id)
        .unwrap()
        .id;
    camera.look_at(camera.position + old);
    let mut handle = grab(&mut world, id, &camera);
    handle
        .begin_delete(&world.snapshots(), handle.issued_for)
        .unwrap();
    camera.look_at(camera.position + DVec3::X);
    let replacement = grab(&mut world, other, &camera);
    assert!(replacement.gripped(&world.snapshots()).is_some());
    assert!(
        handle
            .advance_delete(&world.snapshots(), handle.issued_for + 48)
            .is_none()
    );
    assert!(handle.delete.is_none());
    assert_eq!(world.snapshots().len(), 2);
}

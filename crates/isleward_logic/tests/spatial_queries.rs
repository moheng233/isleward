use glam::{DQuat, DVec3, IVec3};
use isleward_logic::{
    logic::{
        LogicWorld, Pose, SpatialId, SpatialSnapshot, StructureCommand,
        pick::{HitTarget, pick_scene},
    },
    part::{PartId, PartType, Placement},
    placement::Action,
};
use voxel::{Orientation, Symbol, VoxelModel};

fn cube() -> VoxelModel {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    edit.set(IVec3::ZERO, Symbol::cube(22)).unwrap();
    edit.publish();
    model
}

fn check_ray(states: &[SpatialSnapshot], eye: DVec3, ray: DVec3, reach: f64) -> Option<SpatialId> {
    let expected = states
        .iter()
        .filter_map(|s| Some((s.id, s.pick(eye, ray, reach)?)))
        .min_by(|(i, a), (j, b)| a.distance.total_cmp(&b.distance).then(i.cmp(j)));
    let indexed = pick_scene(states, eye, ray, reach).map(|(s, h)| (s.id, h));
    assert_eq!(indexed, expected, "{eye:?} {ray:?} reach={reach}");
    indexed.map(|(id, _)| id)
}

#[test]
fn moving_blocker_is_visible_only_in_its_own_publication() -> Result<(), String> {
    let mut world = LogicWorld::default();
    let deck = world.spawn(cube(), Pose::IDENTITY)?;
    world.enable_island(deck, IVec3::ZERO, DVec3::ZERO)?;
    let pose = Pose {
        translation: DVec3::new(-1., 0., 0.125),
        ..Pose::IDENTITY
    };
    let crossing = world.spawn(cube(), pose)?;
    world.enable_island(crossing, IVec3::ZERO, 7.5 * DVec3::X)?;
    let before = world.snapshots();
    world.advance_before(8)?;
    let during = world.snapshots();
    world.advance_before(16)?;
    let after = world.snapshots();
    assert!(world.despawn(crossing));
    world.rebuild_indexes();
    let current = world.snapshots();
    let eye = DVec3::new(0.0625, 0.0625, 1.);
    for (scene, blocked) in [
        (&current, false),
        (&during, true),
        (&after, false),
        (&before, false),
    ] {
        let target = scene.iter().find(|s| s.id == deck).unwrap();
        assert_eq!(target.blocked_cell(IVec3::Z, Symbol::cube(22)), blocked);
        assert!(!target.blocked_cell(IVec3::Z * 2, Symbol::cube(22)));
        assert_eq!(
            check_ray(scene, eye, DVec3::NEG_Z, 2.),
            Some(if blocked { crossing } else { deck })
        );
    }
    let mut mixed = vec![
        current.into_iter().next().unwrap(),
        during.into_iter().last().unwrap(),
    ];
    assert_eq!(check_ray(&mixed, eye, DVec3::NEG_Z, 2.), Some(crossing));
    mixed.reverse();
    assert_eq!(check_ray(&mixed, eye, DVec3::NEG_Z, 2.), Some(crossing));
    Ok(())
}

#[test]
fn pickup_outside_voxel_extent_does_not_require_a_rigid_body() -> Result<(), String> {
    let mut world = LogicWorld::default();
    let id = world.spawn(VoxelModel::empty(), Pose::IDENTITY)?;
    let placement = Placement::new(
        PartType::native(PartId::Cargo),
        IVec3::new(-32, 64, 0),
        Orientation::default(),
    );
    let accepted = world.step_commands([StructureCommand {
        target: id,
        action: Action::Place,
        voxels: vec![],
        remove: vec![],
        install: vec![placement],
    }
    .into()])?;
    assert!(accepted.accepted[0].is_ok());
    let pending = world.snapshots();
    world.advance_before(accepted.tick + Action::Place.duration())?;
    assert_eq!(world.step([])?.committed, 1);
    let scene = world.snapshots();
    let cargo = scene[0].parts.iter().next().unwrap();
    for x in [-4.25, -3.75] {
        let from = DVec3::new(x, 8., 2.);
        assert_eq!(check_ray(&pending, from, DVec3::NEG_Z, 16.), None);
        assert_eq!(check_ray(&scene, from, DVec3::NEG_Z, 16.), Some(id));
        let hit = pick_scene(&scene, from, DVec3::NEG_Z, 16.).unwrap().1;
        assert_eq!(hit.target, HitTarget::Part(cargo.key()));
    }
    Ok(())
}

#[test]
fn rotated_subset_and_overridden_poses_match_exact_local_picks() -> Result<(), String> {
    let mut world = LogicWorld::default();
    let origin = DVec3::new(-1e6, 3e5, 7.);
    for i in 0..64 {
        let pose = Pose {
            translation: origin + DVec3::new((i % 8) as f64, (i / 8) as f64, 0.),
            rotation: DQuat::from_rotation_y(0.07 * i as f64) * DQuat::from_rotation_z(i as f64),
        };
        world.spawn(cube(), pose)?;
    }
    let mut states = world.snapshots();
    states.reverse();
    let excluded = states.last().unwrap().pose;
    states.truncate(47);
    let excluded_eye = excluded.point(DVec3::new(0.0625, 0.0625, 0.625));
    assert_eq!(check_ray(&states, excluded_eye, DVec3::NEG_Z, 0.8), None);
    for state in &states {
        let eye = state.pose.point(DVec3::new(0.0625, 0.0625, 0.625));
        let ray = state.pose.rotation * (DVec3::NEG_Z * 7.);
        let hit = state.pick(eye, ray, 0.8).unwrap();
        assert_eq!(check_ray(&states, eye, ray, 0.8), Some(state.id));
        check_ray(&states, eye, ray, hit.distance);
        check_ray(&states, eye, ray, hit.distance.next_up());
    }
    states[0].pose.translation.x -= 32.;
    states[1].pose = states[0].pose;
    for (i, state) in states.iter().enumerate() {
        let eye = state.pose.point(DVec3::new(0.0625, 0.0625, 0.625));
        let ray = state.pose.rotation * (DVec3::NEG_Z * 7.);
        assert_eq!(check_ray(&states, eye, ray, 0.49), None);
        assert_eq!(check_ray(&states, eye, ray, 0.8), Some(states[i.max(1)].id));
        check_ray(&states, eye, DVec3::new(1., 0.1, -0.2), 32.);
    }
    Ok(())
}

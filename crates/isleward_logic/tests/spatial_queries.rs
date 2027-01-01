use glam::{DQuat, DVec3, IVec3};
use isleward_logic::{
    logic::{
        Control, EditCommand, LogicWorld, Pose, SpatialId, SpatialSnapshot, StructureCommand,
        WorkshopControl,
        pick::{HitTarget, brush_hit, pick_scene},
    },
    material::GLASS,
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
fn glass_blocks_picking_and_adds_mass_only_while_installed() -> Result<(), String> {
    let mut world = LogicWorld::default();
    let target = world.spawn_rigid(cube(), Pose::IDENTITY, DVec3::ZERO)?;
    let eye = DVec3::new(0.0625, 0.0625, 1.);
    let check = |state: SpatialSnapshot, cell: IVec3, kg: f64| {
        assert_eq!(state.free_mass, Some(kg));
        let normal = IVec3::Z;
        let hit = state.pick(eye, DVec3::NEG_Z, 2.).unwrap();
        assert_eq!(hit.target, HitTarget::Voxel { cell, normal });
        let brush = brush_hit(&state, eye * 8., DVec3::NEG_Z, 16.).unwrap();
        assert_eq!((brush.0, brush.1), (cell, normal));
    };
    let glass = Symbol::cube(GLASS);
    let wood = 1.46484375;
    let both = wood + 4.8828125;
    for (action, before, after) in [
        (Action::Place, (IVec3::ZERO, wood), (IVec3::Z, both)),
        (Action::Dismantle, (IVec3::Z, both), (IVec3::ZERO, wood)),
    ] {
        let mut pending = world.step([EditCommand {
            target,
            action,
            material: glass,
            cells: vec![IVec3::Z],
        }])?;
        assert_eq!(pending.accepted.pop().unwrap()?, 1);
        world.advance_before(pending.tick + action.duration())?;
        check(world.snapshot(target).unwrap(), before.0, before.1);
        assert_eq!(world.step([])?.committed, 1);
        check(world.snapshot(target).unwrap(), after.0, after.1);
    }
    Ok(())
}

#[test]
fn walk_through_a_glass_partition_only_after_removal() -> Result<(), String> {
    let mut deck = VoxelModel::empty();
    let mut edit = deck.begin_edit();
    edit.fill(
        IVec3::new(-12, -10, -1),
        IVec3::new(32, 10, -1),
        Symbol::cube(34),
    )
    .unwrap();
    let glass = Symbol::cube(GLASS);
    let cells: Vec<_> = (0..18)
        .flat_map(|z| (-8..=8).map(move |y| IVec3::new(8, y, z)))
        .collect();
    for &cell in &cells {
        edit.set(cell, glass).unwrap();
    }
    edit.publish();
    let mut world = LogicWorld::default();
    let target = world.spawn(deck, Pose::IDENTITY)?;
    world.enable_island(target, IVec3::NEG_Z, DVec3::ZERO)?;
    world.spawn_player(DVec3::ZERO)?;
    world.workshop_control(WorkshopControl {
        movement: Control {
            direction: DVec3::X,
            ..Control::default()
        },
        ..WorkshopControl::default()
    });
    world.advance_before(world.next_tick() + 40)?;
    let stop = world.player().unwrap().feet;
    assert!((stop.x - 0.7).abs() < 1e-4, "{stop:?}");
    let count = cells.len();
    let mut report = world.step([EditCommand {
        target,
        action: Action::Dismantle,
        material: glass,
        cells,
    }])?;
    assert_eq!(report.accepted.pop().unwrap()?, count);
    world.advance_before(report.tick + Action::Dismantle.duration())?;
    assert!((world.player().unwrap().feet.x - stop.x).abs() < 1e-4);
    assert_eq!(world.step([])?.committed, count);
    world.advance_before(world.next_tick() + 22)?;
    assert!(world.player().unwrap().feet.x > 2.);
    Ok(())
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

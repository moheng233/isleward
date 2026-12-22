use glam::{DQuat, DVec3, IVec3};
use isleward_logic::{
    logic::{
        Command, EditCommand, Health, LogicWorld, Outcome, Pose, SpatialId, StructureCommand,
        TransactionId,
        weld::{WeldCommand, WeldError, WeldFace},
    },
    part::{PartConfig, PartId, PartType, Placement},
    placement::Action,
};
use isleward_physics::{CELL, DT};
use voxel::{Orientation, Symbol, VoxelModel};

const STONE: Symbol = Symbol::cube(7);
const ROOT: IVec3 = IVec3::new(-33, -2, -1);
const BASE: IVec3 = IVec3::ZERO;
const SEAM: IVec3 = IVec3::Z;

fn model(cells: &[IVec3]) -> VoxelModel {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    for &cell in cells {
        edit.set(cell, STONE).unwrap();
    }
    edit.publish();
    model
}

fn source(world: &mut LogicWorld, cells: &[IVec3]) -> SpatialId {
    let pose = Pose {
        translation: DVec3::X * 40.,
        ..Pose::IDENTITY
    };
    world.spawn_rigid(model(cells), pose, DVec3::Y).unwrap()
}

fn weld(world: &LogicWorld, from: SpatialId, to: SpatialId) -> WeldCommand {
    WeldCommand {
        source: WeldFace::new(&world.snapshot(from).unwrap(), ROOT, IVec3::NEG_Z),
        target: WeldFace::new(&world.snapshot(to).unwrap(), BASE, IVec3::Z),
        turns: 1,
    }
}

fn brush(target: SpatialId, action: Action, cell: IVec3) -> Command {
    EditCommand {
        target,
        action,
        material: STONE,
        cells: vec![cell],
    }
    .into()
}

fn submit(world: &mut LogicWorld, command: Command) -> TransactionId {
    let report = world.step_commands([command]).unwrap();
    assert!(report.outcomes.is_empty());
    report.accepted[0].as_ref().unwrap().transaction.unwrap()
}

#[test]
fn rotated_oak_moves_once_at_deadline_then_survives_a_cut() {
    let mut world = LogicWorld::default();
    let support = ROOT + IVec3::Z + IVec3::X;
    let from = source(&mut world, &[ROOT, ROOT + IVec3::Z, support]);
    let island = world.spawn(model(&[BASE]), Pose::IDENTITY).unwrap();
    world.enable_island(island, BASE, DVec3::ZERO).unwrap();
    let oak = PartType::native(PartId::Oak);
    let mut config = oak.definition().default_tree_config().unwrap();
    config.seed += 1;
    let mut tree =
        Placement::new(oak, support + IVec3::Z, Orientation::default()).supported_by(support);
    tree.config = PartConfig::Tree(config);
    let install = StructureCommand {
        target: from,
        action: Action::Place,
        voxels: vec![],
        remove: vec![],
        install: vec![tree],
    };
    let placed = submit(&mut world, install.into());
    world.advance_before(Action::Place.duration()).unwrap();
    assert_eq!(
        world.step([]).unwrap().outcomes,
        [Outcome::Committed(placed, 1)]
    );
    let old = world.attachments(from).unwrap().next().unwrap().0;
    let command = weld(&world, from, island);
    let src = world.snapshot(from).unwrap();
    let dst = world.snapshot(island).unwrap();
    let preview = command.preview(&src, &dst).unwrap();
    preview.check(&src, &dst).unwrap();
    let moved_support = SEAM * 2 + IVec3::Y;
    assert_eq!(preview.parts()[0].support(), Some(moved_support));
    assert_eq!(Action::Place.duration(), 30);
    let due = world.next_tick() + 30;
    let check = world.schedule_health_check(old, due).unwrap();
    let tx = submit(&mut world, Command::Weld(command));
    let damage = Health {
        current: 47,
        limit: 105,
    };
    world.set_health(old, damage).unwrap();
    world
        .advance_before_with(due, |r| {
            assert!(r.outcomes.is_empty() && r.health_checks.is_empty());
        })
        .unwrap();
    let src = world.snapshot(from).unwrap();
    let dst = world.snapshot(island).unwrap();
    assert_eq!(world.health(old), Ok(damage));
    assert!(src.reserved(support));
    assert_eq!(src.voxels.symbol_at(support), STONE);
    assert_eq!(dst.transaction(tx).unwrap().due(), due);
    assert!(dst.parts.is_empty());
    for cell in [SEAM, SEAM * 2, moved_support] {
        assert!(dst.reserved(cell));
        assert!(dst.voxels.symbol_at(cell).is_air());
    }
    let report = world.step([]).unwrap();
    assert_eq!(report.tick, due);
    assert_eq!(report.outcomes, [Outcome::Committed(tx, 1)]);
    assert!(world.snapshot(from).is_none());
    assert!(world.part(old).is_none());
    assert!(world.set_health(old, damage).is_err());
    assert!(!world.cancel_health_check(check));
    let dst = world.snapshot(island).unwrap();
    assert_eq!(dst.free_mass, None);
    assert_eq!(dst.voxels.occupied_voxels(), 4);
    for cell in [BASE, SEAM, SEAM * 2, moved_support] {
        assert_eq!(dst.voxels.symbol_at(cell), STONE);
        assert!(!dst.reserved(cell));
    }
    let new = dst.part_ref(old.key()).unwrap();
    let tree = world.part(new).unwrap();
    assert_eq!(tree.tree_config(), Some(config));
    assert_eq!(tree.support(), Some(moved_support));
    assert_eq!(
        tree.attachment().orientation(),
        preview.parts()[0].attachment().orientation()
    );
    assert_ne!(tree.attachment().orientation(), Orientation::default());
    let [(ticket, value)] = report.health_checks.as_slice() else {
        panic!("expected one migrated check")
    };
    assert_eq!((ticket.target(), ticket.due(), *value), (new, due, damage));
    let cut_due = world.next_tick() + Action::Dismantle.duration();
    let cut = submit(&mut world, brush(island, Action::Dismantle, SEAM));
    world.advance_before(cut_due).unwrap();
    assert_eq!(
        world.step([]).unwrap().outcomes,
        [Outcome::Committed(cut, 2)]
    );
    let bodies = world.snapshots();
    assert_eq!(bodies.len(), 2);
    let fragment = bodies.iter().find(|b| b.free_mass.is_some()).unwrap();
    assert_eq!(fragment.family, island);
    assert_ne!(fragment.id, from);
    assert!(world.health(new).is_err());
    assert_eq!(
        world.health(fragment.part_ref(old.key()).unwrap()),
        Ok(damage)
    );
    assert_eq!(world.state_counts().health_rows, 1);
    assert_eq!(world.state_counts().checks, 0);
}

fn free_pair() -> (LogicWorld, SpatialId, SpatialId) {
    let mut world = LogicWorld::default();
    world.advance_before(103).unwrap();
    let from = source(&mut world, &[ROOT]);
    let pose = Pose {
        translation: DVec3::Y * 2.,
        rotation: DQuat::from_rotation_y(0.7),
    };
    let to = world.spawn_rigid(model(&[BASE]), pose, DVec3::X).unwrap();
    (world, from, to)
}

#[test]
fn cancel_unlocks_both_bodies_and_retry_keeps_target_motion() {
    let (mut world, from, to) = free_pair();
    let command = weld(&world, from, to);
    let mut other = command;
    other.target.normal = IVec3::X;
    let tx = submit(&mut world, Command::Weld(command));
    assert_eq!(
        other.source.check_source(&world.snapshot(from).unwrap()),
        Err(WeldError::Busy)
    );
    let busy = world
        .step_commands([Command::Weld(other), brush(from, Action::Dismantle, ROOT)])
        .unwrap();
    assert!(busy.accepted.iter().all(Result::is_err));
    let cancelled = world.step_commands([Command::Cancel(tx)]).unwrap();
    assert_eq!(cancelled.outcomes, [Outcome::Cancelled(tx)]);
    let src = world.snapshot(from).unwrap();
    let dst = world.snapshot(to).unwrap();
    assert!(!src.reserved(ROOT) && !dst.reserved(SEAM));
    let mass = src.free_mass.unwrap() + dst.free_mass.unwrap();
    let due = world.next_tick() + Action::Place.duration();
    let retry = submit(&mut world, Command::Weld(command));
    assert_ne!(tx, retry);
    world
        .advance_before_with(due, |r| assert!(r.outcomes.is_empty()))
        .unwrap();
    let before = world.snapshot(to).unwrap();
    assert_eq!(
        world.step([]).unwrap().outcomes,
        [Outcome::Committed(retry, 1)]
    );
    assert!(world.snapshot(from).is_none());
    let after = world.snapshot(to).unwrap();
    assert_eq!(after.free_mass, Some(mass));
    assert_eq!(after.linear, DVec3::X);
    assert_eq!(after.angular, DVec3::ZERO);
    assert_eq!(after.pose.rotation, before.pose.rotation);
    assert!(
        after
            .pose
            .translation
            .abs_diff_eq(before.pose.translation + DT * before.linear, 1e-12)
    );
    assert!(world.step([]).unwrap().outcomes.is_empty());
}

#[test]
fn despawning_either_end_never_leaves_a_lock_or_materializes_a_copy() {
    for delete_source in [false, true] {
        let (mut world, from, to) = free_pair();
        let command = weld(&world, from, to);
        let due = world.next_tick() + Action::Place.duration();
        let tx = submit(&mut world, Command::Weld(command));
        world.advance_before(due - 1).unwrap();
        world.rebuild_indexes();
        assert!(world.despawn(if delete_source { from } else { to }));
        if !delete_source {
            command
                .source
                .check_source(&world.snapshot(from).unwrap())
                .unwrap();
        }
        world.advance_before(due).unwrap();
        let report = world.step([]).unwrap();
        assert_eq!(report.committed, 0);
        if delete_source {
            assert!(matches!(&report.outcomes[..], [Outcome::Rejected(id, _)] if *id == tx));
        } else {
            assert!(report.outcomes.is_empty());
        }
        let snapshots = world.snapshots();
        let [remaining] = &snapshots[..] else {
            panic!("expected one survivor")
        };
        assert_eq!(remaining.voxels.occupied_voxels(), 1);
        assert_eq!(remaining.active().len(), 0);
        assert!(!remaining.reserved(ROOT) && !remaining.reserved(SEAM));
        assert_eq!(
            remaining
                .voxels
                .symbol_at(if delete_source { BASE } else { ROOT }),
            STONE
        );
    }
}

#[test]
fn moving_body_blocks_at_deadline_and_removal_allows_retry() {
    let (mut world, from, to) = free_pair();
    let command = weld(&world, from, to);
    let target = world.snapshot(to).unwrap();
    let axis = target.pose.rotation * DVec3::Z;
    let pose = Pose {
        translation: target.pose.translation + axis * CELL * 3.,
        ..target.pose
    };
    let duration = Action::Place.duration();
    let velocity = target.linear - axis * (1.5 * CELL / (duration as f64 * DT));
    let blocker = world.spawn_rigid(model(&[BASE]), pose, velocity).unwrap();
    let due = world.next_tick() + duration;
    let tx = submit(&mut world, Command::Weld(command));
    world.advance_before(due).unwrap();
    let report = world.step([]).unwrap();
    assert!(matches!(&report.outcomes[..], [Outcome::Rejected(id, _)] if *id == tx));
    assert_eq!(report.committed, 0);
    let src = world.snapshot(from).unwrap();
    let dst = world.snapshot(to).unwrap();
    assert_eq!(src.voxels.symbol_at(ROOT), STONE);
    assert_eq!(dst.voxels.occupied_voxels(), 1);
    assert!(!src.reserved(ROOT) && !dst.reserved(SEAM));
    assert_eq!(
        command.preview(&src, &dst).unwrap().check(&src, &dst),
        Err(WeldError::Obstructed)
    );
    assert!(world.despawn(blocker));
    submit(&mut world, Command::Weld(command));
}

#[test]
fn earlier_same_tick_edit_invalidates_weld_without_consuming_source() {
    let (mut world, from, to) = free_pair();
    let command = weld(&world, from, to);
    let report = world
        .step_commands([brush(to, Action::Place, IVec3::X), Command::Weld(command)])
        .unwrap();
    let edit = report.accepted[0].as_ref().unwrap().transaction.unwrap();
    let tx = report.accepted[1].as_ref().unwrap().transaction.unwrap();
    world
        .advance_before(report.tick + Action::Place.duration())
        .unwrap();
    let report = world.step([]).unwrap();
    assert!(
        matches!(&report.outcomes[..], [Outcome::Committed(a, 1), Outcome::Rejected(b, _)] if (*a, *b) == (edit, tx))
    );
    let src = world.snapshot(from).unwrap();
    let dst = world.snapshot(to).unwrap();
    assert_eq!(src.voxels.symbol_at(ROOT), STONE);
    assert_eq!(dst.voxels.symbol_at(IVec3::X), STONE);
    assert!(dst.voxels.symbol_at(SEAM).is_air());
    assert!(!src.reserved(ROOT) && !dst.reserved(SEAM));
    assert!(matches!(command.preview(&src, &dst), Err(WeldError::Stale)));
    let retry = weld(&world, from, to);
    let mut occupied = retry;
    occupied.target.normal = IVec3::X;
    assert_eq!(
        occupied.preview(&src, &dst).unwrap().check(&src, &dst),
        Err(WeldError::Occupied)
    );
    let report = world
        .step_commands([Command::Weld(occupied), Command::Weld(retry)])
        .unwrap();
    assert!(report.accepted[0].is_err());
    assert!(report.accepted[1].as_ref().unwrap().transaction.is_some());
}

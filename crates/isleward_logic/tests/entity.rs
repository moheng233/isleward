use glam::IVec3;
use isleward_logic::{
    logic::{Health, LogicWorld, Outcome, PartRef, Pose, SpatialId, StructureCommand},
    part::{PartId, PartKey, PartType, Placement},
    placement::Action,
};
use voxel::{Orientation, VoxelModel};

fn spawn(world: &mut LogicWorld) -> SpatialId {
    world.spawn(VoxelModel::empty(), Pose::IDENTITY).unwrap()
}

fn place(target: SpatialId, part: PartId) -> StructureCommand {
    StructureCommand {
        target,
        action: Action::Place,
        voxels: vec![],
        remove: vec![],
        install: vec![Placement::new(
            PartType::native(part),
            IVec3::ZERO,
            Orientation::default(),
        )],
    }
}

fn remove(target: SpatialId, key: PartKey) -> StructureCommand {
    StructureCommand {
        target,
        action: Action::Dismantle,
        voxels: vec![],
        remove: vec![key],
        install: vec![],
    }
}

fn only_part(world: &LogicWorld, parent: SpatialId) -> PartRef {
    let mut attachments = world.attachments(parent).unwrap();
    let (target, part) = attachments.next().unwrap();
    assert!(attachments.next().is_none());
    assert_eq!((target.parent(), target.key()), (parent, part.key()));
    target
}

fn install<const N: usize>(
    world: &mut LogicWorld,
    parts: [(SpatialId, PartId); N],
) -> [PartRef; N] {
    let accepted = world
        .step_commands(parts.map(|(id, kind)| place(id, kind).into()))
        .unwrap();
    assert!(accepted.accepted.iter().all(Result::is_ok));
    world
        .advance_before(accepted.tick + Action::Place.duration())
        .unwrap();
    assert_eq!(world.step([]).unwrap().committed, N);
    parts.map(|(id, _)| only_part(world, id))
}

fn health(current: u32, limit: u32) -> Health {
    Health { current, limit }
}

#[test]
fn committed_identity_cannot_alias_a_candidate_foreign_part_or_replacement() {
    let (mut world, mut foreign) = (LogicWorld::default(), LogicWorld::default());
    let parent = spawn(&mut world);
    let sibling = spawn(&mut world);
    let foreign_parent = spawn(&mut foreign);
    assert_eq!(parent.get(), foreign_parent.get());
    assert_ne!(parent, foreign_parent);
    let [foreign_part] = install(&mut foreign, [(foreign_parent, PartId::Oak)]);

    let submitted = world
        .step_commands([place(parent, PartId::Oak).into()])
        .unwrap();
    let pending = world.snapshot(parent).unwrap();
    let key = pending
        .part_candidate
        .as_ref()
        .unwrap()
        .iter()
        .next()
        .unwrap()
        .key();
    assert_ne!(key, foreign_part.key());
    assert!(pending.part_ref(key).is_none());
    assert!(world.part_ref(parent, key).is_none());
    assert_eq!(world.attachments(parent).unwrap().count(), 0);
    world
        .advance_before(submitted.tick + Action::Place.duration())
        .unwrap();
    assert_eq!(world.step([]).unwrap().committed, 1);
    let target = only_part(&world, parent);
    let old = world.snapshot(parent).unwrap();
    assert_eq!(world.part_ref(parent, key), Some(target));
    assert_eq!(old.part_ref(key), Some(target));
    assert!(world.part_ref(sibling, key).is_none());
    assert!(world.part_ref(parent, foreign_part.key()).is_none());
    assert!(world.attachments(foreign_parent).is_none());
    assert!(world.part(foreign_part).is_none());
    let forged = world
        .step_commands([
            remove(parent, foreign_part.key()).into(),
            remove(foreign_parent, key).into(),
        ])
        .unwrap();
    assert!(forged.accepted.iter().all(Result::is_err));
    assert!(world.part(target).is_some());
    assert!(foreign.part(foreign_part).is_some());

    world.set_health(target, health(70, 100)).unwrap();
    let dismantle = world.step_commands([remove(parent, key).into()]).unwrap();
    let transaction = dismantle.accepted[0].as_ref().unwrap().transaction.unwrap();
    let due = dismantle.tick + Action::Dismantle.duration();
    let ticket = world.schedule_health_check(target, due).unwrap();
    assert!(!foreign.cancel_health_check(ticket));
    world.advance_before(due).unwrap();
    let committed = world.step([]).unwrap();
    assert_eq!(
        committed.outcomes,
        [Outcome::Committed(transaction, old.structure_revision + 1)]
    );
    assert!(committed.health_checks.is_empty());
    assert_eq!(world.state_counts().health_rows, 0);
    assert_eq!(world.state_counts().checks, 0);
    let [replacement] = install(&mut world, [(parent, PartId::Oak)]);
    assert_ne!(replacement.key(), key);
    assert_eq!(old.part_ref(key), Some(target));
    assert!(old.part_ref(replacement.key()).is_none());
    assert!(world.part(target).is_none());
    assert!(world.health(target).is_err());
    assert!(world.set_health(target, health(0, 100)).is_err());
    let now = world.next_tick();
    assert!(world.schedule_health_check(target, now).is_err());
    let current = world.schedule_health_check(replacement, now).unwrap();
    assert!(!world.cancel_health_check(ticket));
    assert_eq!(
        world.step([]).unwrap().health_checks,
        [(current, health(100, 100))]
    );
}

#[test]
fn health_values_are_sparse_and_independent_of_structure_and_obligations() {
    let mut world = LogicWorld::default();
    let (oak, beacon) = (spawn(&mut world), spawn(&mut world));
    let [tree, inert] = install(&mut world, [(oak, PartId::Oak), (beacon, PartId::Beacon)]);
    let before = world.snapshot(oak).unwrap();
    let full = health(100, 100);
    let due = world.next_tick();
    assert_eq!(world.health(tree).unwrap(), full);
    assert!(world.health(inert).is_err());
    assert!(world.set_health(inert, full).is_err());
    assert!(world.schedule_health_check(inert, due).is_err());
    assert_eq!(world.state_counts().health_rows, 0);
    let ticket = world.schedule_health_check(tree, due).unwrap();

    for value in [
        health(0, 100),
        health(70, 100),
        health(100, 100),
        health(100, 110),
    ] {
        world.set_health(tree, value).unwrap();
        assert_eq!(world.health(tree).unwrap(), value);
    }
    for invalid in [health(0, 0), health(111, 110)] {
        assert!(world.set_health(tree, invalid).is_err());
        assert_eq!(world.health(tree).unwrap(), health(100, 110));
        assert_eq!(world.state_counts().health_rows, 1);
        assert_eq!(world.state_counts().checks, 1);
    }
    world.set_health(tree, full).unwrap();
    assert_eq!(world.health(tree).unwrap(), full);
    assert_eq!(world.state_counts().health_rows, 0);
    assert_eq!(world.state_counts().checks, 1);
    assert_eq!(
        world.step_commands([]).unwrap().health_checks,
        [(ticket, full)]
    );
    let after = world.snapshot(oak).unwrap();
    assert_eq!(before.structure_revision, after.structure_revision);
    assert_eq!(before.parts.version(), after.parts.version());
    assert_eq!(after.part_ref(tree.key()), Some(tree));
}

#[test]
fn deadline_order_and_live_tickets_survive_index_rebuild() {
    for rebuild in [false, true] {
        let mut world = LogicWorld::default();
        let (low, high, removed) = (spawn(&mut world), spawn(&mut world), spawn(&mut world));
        let [a, b, gone] = install(&mut world, [low, high, removed].map(|id| (id, PartId::Oak)));
        let due = world.next_tick() + 1;
        let old = world.schedule_health_check(a, due).unwrap();
        let first = world.schedule_health_check(b, due).unwrap();
        let superseded = world.schedule_health_check(a, due + 1).unwrap();
        assert!(!world.cancel_health_check(old));
        assert!(world.cancel_health_check(superseded));
        let second = world.schedule_health_check(a, due).unwrap();
        assert_eq!((second.target(), second.due()), (a, due));
        assert_ne!(old, second);

        world.set_health(gone, health(50, 100)).unwrap();
        let orphaned = world.schedule_health_check(gone, due).unwrap();
        assert!(world.despawn(removed));
        assert!(world.attachments(removed).is_none());
        assert!(world.health(gone).is_err());
        assert!(!world.cancel_health_check(orphaned));
        assert!(world.schedule_health_check(a, u64::MAX).is_err());
        world.set_health(b, health(70, 100)).unwrap();
        if rebuild {
            world.rebuild_indexes();
        }
        assert_eq!(world.state_counts().checks, 2);
        assert_eq!(world.state_counts().health_rows, 1);
        assert!(!world.cancel_health_check(old));
        let idle = world.step([]).unwrap();
        assert_eq!(idle.visited_structures, 0);
        assert!(idle.health_checks.is_empty());
        let wake = world.step([]).unwrap();
        assert_eq!(wake.visited_structures, 0);
        assert_eq!(
            wake.health_checks,
            [(first, health(70, 100)), (second, health(100, 100))]
        );
        assert_eq!(world.state_counts().checks, 0);
        assert!(!world.cancel_health_check(first));
        assert!(world.schedule_health_check(a, due).is_err());
        assert!(world.step([]).unwrap().health_checks.is_empty());
    }
}

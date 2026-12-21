use super::{CAPACITY, LogicWorld, Outcome, Realtime, SpatialId, SpatialSnapshot};
use crate::{
    logic::{Command, Health, Pose, StructureCommand},
    part::{CellBox, PartDefinition, PartDefinitions, PartId, PartType, Placement},
    placement::Action,
};
use glam::{DQuat, DVec3, IVec3};
use std::{
    sync::LazyLock,
    thread,
    time::{Duration, Instant},
};
use voxel::{Orientation, VoxelModel};

const CELL: IVec3 = IVec3::new(-2, 3, 7);

fn scene() -> (LogicWorld, [(SpatialId, Pose); 2], PartType) {
    static DEFS: LazyLock<PartDefinitions> = LazyLock::new(|| {
        let extent = CellBox {
            min: IVec3::ZERO,
            max: IVec3::ONE,
        };
        let post =
            PartDefinition::new(IVec3::ONE, IVec3::ZERO, vec![extent], vec![], None).unwrap();
        PartDefinitions::fixture([("test:part/post", post)]).unwrap()
    });
    let mut world = LogicWorld::with_definitions(&DEFS);
    let part = DEFS.get("test:part/post").unwrap();
    let entities = [
        Pose {
            translation: DVec3::new(3., 4., -5.),
            rotation: DQuat::from_rotation_x(0.2),
        },
        Pose {
            translation: DVec3::new(-77., 1., 60.),
            rotation: DQuat::from_rotation_z(-0.7),
        },
    ]
    .map(|pose| (world.spawn(VoxelModel::empty(), pose).unwrap(), pose));
    (world, entities, part)
}

fn install(target: SpatialId, part: &PartType) -> StructureCommand {
    StructureCommand {
        target,
        action: Action::Place,
        voxels: vec![],
        remove: vec![],
        install: vec![Placement::new(*part, CELL, Orientation::default())],
    }
}

fn assert_scene(snapshots: &[SpatialSnapshot], entities: [(SpatialId, Pose); 2], tick: u64) {
    assert_eq!(snapshots.len(), entities.len());
    for (snapshot, (id, pose)) in snapshots.iter().zip(entities) {
        assert_eq!(
            (snapshot.id, snapshot.pose, snapshot.tick),
            (id, pose, tick)
        );
    }
}

#[test]
fn world_snapshots_share_a_tick_but_keep_reservations_and_commits_local() {
    let (mut world, entities, part) = scene();
    let [(low, _), (high, _)] = entities;
    let accepted = world
        .step_commands([install(high, &part).into(), install(low, &part).into()])
        .unwrap();
    let [high_tx, low_tx] = [0, 1].map(|i| {
        let entry = accepted.accepted[i].as_ref().unwrap();
        assert_eq!(entry.count, 1);
        entry.transaction.unwrap()
    });
    assert_ne!(low_tx, high_tx);

    let pending = world.snapshots();
    assert_scene(&pending, entities, accepted.tick);
    for (snapshot, (own, other)) in pending.iter().zip([(low_tx, high_tx), (high_tx, low_tx)]) {
        assert!(snapshot.parts.is_empty() && snapshot.reserved(CELL));
        assert!(snapshot.transaction(own).is_some());
        assert!(snapshot.transaction(other).is_none());
    }

    let cancelled = world.step_commands([Command::Cancel(high_tx)]).unwrap();
    assert_eq!(cancelled.outcomes, [Outcome::Cancelled(high_tx)]);
    let split = world.snapshots();
    assert_scene(&split, entities, cancelled.tick);
    assert!(split[0].reserved(CELL) && !split[1].reserved(CELL));

    world
        .advance_before(accepted.tick + Action::Place.duration())
        .unwrap();
    let settled = world.step([]).unwrap();
    assert_eq!(settled.outcomes, [Outcome::Committed(low_tx, 1)]);
    let current = world.snapshots();
    assert_scene(&current, entities, settled.tick);
    assert_eq!(current[0].structure_revision, 1);
    assert!(current[0].parts.occupant(CELL).is_some());
    assert_eq!(current[1].structure_revision, 0);
    assert!(current[1].parts.is_empty());
    assert!(
        pending
            .iter()
            .all(|s| s.reserved(CELL) && s.parts.is_empty())
    );

    assert!(world.despawn(low));
    let current = world.snapshots();
    assert_eq!(current.len(), 1);
    assert_eq!(current[0].id, high);
    assert!(world.despawn(high));
    assert!(world.snapshots().is_empty());
}

#[test]
fn coalescing_scene_frames_preserves_each_due_read_exactly_once() {
    let mut world = LogicWorld::default();
    let oak = PartType::native(PartId::Oak);
    let ids = [(); 2].map(|_| world.spawn(VoxelModel::empty(), Pose::IDENTITY).unwrap());
    let accepted = world
        .step_commands(ids.map(|id| install(id, &oak).into()))
        .unwrap();
    world
        .advance_before(accepted.tick + Action::Place.duration() + 1)
        .unwrap();
    let [a, b] = ids.map(|id| world.attachments(id).unwrap().next().unwrap().0);
    let tick = world.next_tick();
    let damaged = Health {
        current: 52,
        limit: 100,
    };
    world.set_health(a, damaged).unwrap();
    let later = world.schedule_health_check(a, tick + 2).unwrap();
    let first = world.schedule_health_check(b, tick).unwrap();
    let full = world.health(b).unwrap();
    let mut host = Realtime::start_scene(world);
    let limit = Instant::now() + Duration::from_secs(5);
    while !host
        .latest
        .lock()
        .unwrap()
        .as_ref()
        .is_some_and(|p| p.snapshot[0].tick > later.due())
    {
        assert!(Instant::now() < limit, "scene worker did not advance");
        thread::park_timeout(Duration::from_millis(10));
    }
    let update = host.poll().unwrap().unwrap();
    assert_eq!(update.health_checks, [(first, full), (later, damaged)]);
    assert!(update.receipts.is_empty() && update.outcomes.is_empty());
    loop {
        if let Some(update) = host.poll().unwrap() {
            assert!(update.health_checks.is_empty());
            break;
        }
        assert!(Instant::now() < limit, "scene worker did not advance");
        thread::park_timeout(Duration::from_millis(10));
    }
}

#[test]
fn realtime_scene_coalesces_snapshots_without_losing_receipts_or_outcomes() {
    let (mut world, entities, part) = scene();
    let [(low, _), (high, _)] = entities;
    let missing = world.spawn(VoxelModel::empty(), Pose::IDENTITY).unwrap();
    assert!(world.despawn(missing));
    let mut host = Realtime::start_scene(world);
    assert!(host.submit(install(high, &part)).unwrap());
    assert!(host.submit(install(low, &part)).unwrap());
    for _ in 2..CAPACITY {
        assert!(host.submit(install(missing, &part)).unwrap());
    }

    let limit = Instant::now() + Duration::from_secs(5);
    while !host.latest.lock().unwrap().as_ref().is_some_and(|p| {
        p.receipts.len() == CAPACITY
            && p.outcomes.len() == 2
            && p.snapshot[0].tick > p.receipts[1].tick + Action::Place.duration()
    }) {
        assert!(Instant::now() < limit, "scene worker did not advance");
        thread::park_timeout(Duration::from_millis(10));
    }
    assert!(!host.submit(install(missing, &part)).unwrap());

    let update = host.poll().unwrap().unwrap();
    assert_scene(&update.snapshot, entities, update.snapshot[0].tick);
    let [a, b] = update.snapshot.as_slice() else {
        panic!("expected two live spatial entities");
    };
    assert_eq!((a.structure_revision, b.structure_revision), (1, 1));
    assert_ne!(
        a.parts.occupant(CELL).unwrap(),
        b.parts.occupant(CELL).unwrap()
    );
    assert_eq!(update.receipts.len(), CAPACITY);
    assert_eq!(update.outcomes.len(), 2);
    for (receipt, target) in update.receipts[..2].iter().zip([high, low]) {
        assert_eq!(receipt.accepted, Ok(1));
        let transaction = receipt.transaction.unwrap();
        assert_eq!(transaction.target, target);
        assert!(
            update
                .outcomes
                .contains(&Outcome::Committed(transaction, 1))
        );
    }
    for receipt in &update.receipts[2..] {
        assert_eq!(
            receipt.accepted.as_ref().unwrap_err(),
            "unknown spatial entity"
        );
        assert!(receipt.transaction.is_none());
    }
    assert!(host.submit(install(missing, &part)).unwrap());
}

use super::*;
use crate::{
    logic::{Command, EditCommand, Outcome, Pose, StructureCommand, TickReport},
    part::{PartId, PartType, Placement},
    placement::{Action, Change},
};
use glam::IVec3;
use std::sync::Arc;
use voxel::{Orientation, Symbol, VoxelModel};

const REMOTE: IVec3 = IVec3::new(-80, 0, 0);
const STONE: Symbol = Symbol::cube(31);
const FULL: Health = Health {
    current: 100,
    limit: 100,
};
const WOUNDED: Health = Health {
    current: 70,
    ..FULL
};

fn grove<const N: usize>() -> (LogicWorld, [PartRef; N]) {
    let mut world = LogicWorld::default();
    let islands: [_; N] =
        std::array::from_fn(|_| world.spawn(VoxelModel::empty(), Pose::IDENTITY).unwrap());
    let planted = world
        .step_commands(islands.map(|target| {
            StructureCommand {
                target,
                action: Action::Place,
                voxels: vec![],
                remove: vec![],
                install: vec![Placement::new(
                    PartType::native(PartId::Oak),
                    IVec3::ZERO,
                    Orientation::default(),
                )],
            }
            .into()
        }))
        .unwrap();
    assert!(planted.accepted.iter().all(Result::is_ok));
    world.advance_before(Action::Place.duration()).unwrap();
    assert_eq!(world.step([]).unwrap().committed, N);
    let trees = islands.map(|id| world.attachments(id).unwrap().next().unwrap().0);
    (world, trees)
}

fn remove(tree: PartRef, action: Action) -> StructureCommand {
    StructureCommand {
        target: tree.parent,
        action,
        voxels: vec![],
        remove: vec![tree.key],
        install: vec![],
    }
}

fn place(target: SpatialId) -> EditCommand {
    EditCommand {
        target,
        action: Action::Place,
        material: STONE,
        cells: vec![REMOTE],
    }
}

#[test]
fn a_stored_default_cannot_be_distinguished_by_queries_or_due_reads() {
    let (mut world, [a, b]) = grove();
    let before = world.snapshot(b.parent).unwrap();
    world
        .entities
        .get_mut(&b.parent)
        .unwrap()
        .simulation
        .parts
        .health
        .insert(b.key, FULL);
    assert_eq!(world.state_counts().health_rows, 1);
    assert_eq!(world.health(a), world.health(b));
    assert_eq!(world.part_ref(b.parent, b.key), Some(b));
    let [first, second] = [b, a].map(|target| {
        world
            .schedule_health_check(target, world.next_tick())
            .unwrap()
    });
    assert_eq!(
        world.step([]).unwrap().health_checks,
        [(first, FULL), (second, FULL)]
    );
    for value in [WOUNDED, FULL] {
        for target in [a, b] {
            world.set_health(target, value).unwrap();
            assert_eq!(world.health(target), Ok(value));
        }
    }
    assert_eq!(world.state_counts(), StateCounts::default());
    let after = world.snapshot(b.parent).unwrap();
    assert!(Arc::ptr_eq(&before.parts, &after.parts));
    assert!(Arc::ptr_eq(&before.voxels, &after.voxels));
    assert_eq!(before.structure_revision, after.structure_revision);
}

#[test]
fn rebuilding_from_orders_and_checks_and_skipping_idle_ticks_preserve_delivery() {
    for rebuild in [false, true] {
        for skip in [false, true] {
            let (mut world, [a, b, c]) = grove();
            let start = world.next_tick();
            let early = start + Action::Place.duration();
            let late = start + Action::Destroy.duration();
            let requests = world
                .step_commands([
                    remove(a, Action::Destroy).into(),
                    place(b.parent).into(),
                    place(a.parent).into(),
                ])
                .unwrap();
            assert_eq!(requests.visited_structures, 2);
            let tx = |i: usize| requests.accepted[i].as_ref().unwrap().transaction.unwrap();
            let candidate = world.snapshot(a.parent).unwrap().candidate.unwrap();
            world.set_health(c, WOUNDED).unwrap();
            let first = world.schedule_health_check(c, early).unwrap();
            let second = world.schedule_health_check(b, early).unwrap();
            let cancelled_at_commit = world.schedule_health_check(a, late).unwrap();
            if rebuild {
                world.editing = DueIndex::default();
                world.checks.clear_index();
                world.rebuild_indexes();
                assert_eq!(
                    world.state_counts(),
                    StateCounts {
                        health_rows: 1,
                        checks: 3,
                        editing: 2
                    }
                );
                assert!(Arc::ptr_eq(
                    &candidate,
                    &world.snapshot(a.parent).unwrap().candidate.unwrap()
                ));
            }
            let mut work = Vec::new();
            let mut collect = |report: TickReport| {
                if report.visited_structures == 0 && report.health_checks.is_empty() {
                    assert!(!skip && report.outcomes.is_empty() && report.committed == 0);
                } else {
                    work.push(report);
                }
            };
            if skip {
                world.advance_before_with(late, collect).unwrap();
            } else {
                while world.next_tick() < late {
                    collect(world.step([]).unwrap());
                }
            }
            assert_eq!(work.len(), 1);
            let ready = &work[0];
            assert_eq!(
                (ready.tick, ready.visited_structures, ready.committed),
                (early, 2, 2)
            );
            assert_eq!(
                ready.outcomes,
                [Outcome::Committed(tx(2), 2), Outcome::Committed(tx(1), 2)]
            );
            assert_eq!(ready.health_checks, [(first, WOUNDED), (second, FULL)]);
            assert_eq!(world.next_tick(), late);
            assert_eq!(world.health(a), Ok(FULL));
            assert!(Arc::ptr_eq(
                &candidate,
                &world.snapshot(a.parent).unwrap().voxels
            ));
            let final_tick = world.step([]).unwrap();
            assert_eq!(
                (
                    final_tick.tick,
                    final_tick.visited_structures,
                    final_tick.committed
                ),
                (late, 1, 1)
            );
            assert_eq!(final_tick.outcomes, [Outcome::Committed(tx(0), 3)]);
            assert!(final_tick.health_checks.is_empty());
            assert!(!world.cancel_health_check(cancelled_at_commit));
            assert!(world.part(a).is_none());
            assert_eq!(world.health(c), Ok(WOUNDED));
            assert_eq!(world.state_counts().editing, 0);
        }
    }
}

#[test]
fn cancellation_and_preemption_do_not_retire_live_state_or_leave_stale_wakes() {
    let (mut world, [tree]) = grove();
    world.set_health(tree, WOUNDED).unwrap();
    let order = world
        .step_commands([remove(tree, Action::Dismantle).into()])
        .unwrap();
    let id = order.accepted[0].as_ref().unwrap().transaction.unwrap();
    let due = order.tick + Action::Dismantle.duration();
    let read = world.schedule_health_check(tree, due).unwrap();
    world.advance_before(due).unwrap();
    let cancel = world.step_commands([Command::Cancel(id)]).unwrap();
    assert_eq!(cancel.outcomes, [Outcome::Cancelled(id)]);
    assert_eq!(cancel.health_checks, [(read, WOUNDED)]);
    assert_eq!(world.state_counts().editing, 0);

    let orders = world
        .step_commands([
            remove(tree, Action::Dismantle).into(),
            remove(tree, Action::Destroy).into(),
        ])
        .unwrap();
    let withdrawn = orders.accepted[0].as_ref().unwrap().transaction.unwrap();
    assert_eq!(orders.outcomes, [Outcome::Cancelled(withdrawn)]);
    let earlier = orders.tick + Action::Dismantle.duration();
    let later = orders.tick + Action::Destroy.duration();
    let read = world.schedule_health_check(tree, earlier).unwrap();
    world
        .advance_before_with(later, |report| {
            assert_eq!(report.tick, earlier);
            assert_eq!(report.visited_structures, 0);
            assert_eq!(report.health_checks, [(read, WOUNDED)]);
        })
        .unwrap();
    assert_eq!(world.state_counts().checks, 0);
    assert_eq!(world.health(tree), Ok(WOUNDED));
    assert_eq!(world.step([]).unwrap().committed, 1);
    assert_eq!(world.state_counts(), StateCounts::default());
}

#[test]
fn failed_mixed_commit_leaves_state_and_the_same_tick_check_intact() {
    let (mut world, [tree]) = grove();
    world.set_health(tree, WOUNDED).unwrap();
    let mut replacement = remove(tree, Action::Place);
    replacement.voxels.push(Change {
        cell: REMOTE,
        before: Symbol::AIR,
        after: STONE,
    });
    let order = world.step_commands([replacement.into()]).unwrap();
    let id = order.accepted[0].as_ref().unwrap().transaction.unwrap();
    let due = order.tick + Action::Place.duration();
    let read = world.schedule_health_check(tree, due).unwrap();
    world.advance_before(due).unwrap();
    let config = &mut world.entities.get_mut(&tree.parent).unwrap().config;
    let mut edit = config.voxels.begin_edit();
    edit.set(REMOTE, Symbol::cube(22)).unwrap();
    edit.publish();
    let rejected = world.step([]).unwrap();
    assert!(matches!(&rejected.outcomes[..], [Outcome::Rejected(tx, _)] if *tx == id));
    assert_eq!(rejected.health_checks, [(read, WOUNDED)]);
    assert_eq!(world.health(tree), Ok(WOUNDED));
    assert_eq!(world.state_counts().editing, 0);
}

#[test]
fn unreachable_ticks_and_exhausted_serials_cannot_replace_a_valid_obligation() {
    let (mut world, [tree]) = grove();
    let last = u64::MAX - 1;
    world
        .advance_before(last - Action::Place.duration())
        .unwrap();
    let read = world.schedule_health_check(tree, last).unwrap();
    world.checks.last = u64::MAX;
    assert!(world.schedule_health_check(tree, last).is_err());
    assert!(world.step([place(tree.parent)]).unwrap().accepted[0].is_ok());
    let unreachable = world
        .step_commands([remove(tree, Action::Dismantle).into()])
        .unwrap();
    assert!(unreachable.accepted[0].is_err());
    world.advance_before(last).unwrap();
    let final_tick = world.step([]).unwrap();
    assert_eq!(final_tick.committed, 1);
    assert_eq!(final_tick.health_checks, [(read, FULL)]);
    assert!(world.step([]).is_err());
    assert_eq!(world.state_counts(), StateCounts::default());
}

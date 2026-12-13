use super::*;
use crate::demo::gs0::{LAST_TICK, Replay, SHIP_INDEX, edited_cells};
use crate::demo::tests::{
    active_revision, drive_normal_async, foreground_edit_fixture, shared_plane_area, single_demo,
    wait_prepared,
};
use bootstarp_tasks::{TaskClass, TaskLimits, TaskScheduler};
use voxel_render::scene::{BuildConfig, CellCoord};

use DeferredEditPhase as Phase;
use ImmediateEditFallback as Fallback;
use ImmediateEditOutcome::{Deferred, Published};

fn seed(demo: &mut Demo) -> Vec<CellInputBatch> {
    let requests = demo.extract().unwrap();
    demo.build(&requests).unwrap();
    requests
}

fn change(demo: &mut Demo, point: IVec3, symbol: Symbol) -> (u64, u64) {
    let model = &mut demo.logic.entities[0].model;
    let source = model.version();
    let mut edit = model.begin_edit();
    edit.set(point, symbol).unwrap();
    edit.publish();
    let target = model.version();
    assert_eq!(target, source + 1);
    (source, target)
}

#[test]
fn cross_cell_edits_are_atomic_and_reuse_the_previous_cpu_publication() {
    let mut demo = single_demo();
    let solid = Symbol::new(1, 1);
    let left = IVec3::new(31, 5, 5);
    for point in [left, left + IVec3::X, IVec3::new(70, 5, 5)] {
        change(&mut demo, point, solid);
    }
    let requests = seed(&mut demo);
    let entity = demo.handles[0];
    let stable = |demo: &Demo| {
        Arc::clone(
            demo.render
                .active_cell(entity, CellCoord(IVec3::X * 2))
                .unwrap(),
        )
    };
    let unchanged = stable(&demo);
    let stale = CellCommitGroup::new(
        CommitGroupId {
            entity,
            sequence: 0,
        },
        CellBatchTarget::from(&requests[0]),
        requests[0]
            .cells()
            .iter()
            .map(|&c| Arc::clone(demo.render.active_cell(entity, c).unwrap()))
            .collect(),
    )
    .unwrap();
    let groups = demo.publication.committed_groups;

    // No extract, upload or activation between these revisions.
    for (symbol, expected_seam) in [(Symbol::AIR, 1.0), (solid, 0.0), (Symbol::AIR, 1.0)] {
        let (source, target) = change(&mut demo, left, symbol);
        assert_eq!(active_revision(&demo), source);
        let report = demo.try_immediate_cell_edit(0, source, target).unwrap();
        assert_eq!(report.outcome, Published);
        assert_eq!(report.touched_cells, 2);
        assert_eq!(active_revision(&demo), target);
        assert_eq!(shared_plane_area(&demo, 32.0), expected_seam);
        for coord in [IVec3::ZERO, IVec3::X] {
            assert_eq!(
                demo.render
                    .active_cell(entity, CellCoord(coord))
                    .unwrap()
                    .identity()
                    .revision,
                target
            );
        }
        assert!(Arc::ptr_eq(&unchanged, &stable(&demo)));
        let snapshot = demo.deferred_edit_snapshot(0).unwrap();
        assert_eq!(snapshot.phase, Phase::Idle);
        assert_eq!(snapshot.published_revision, Some(target));
        assert_eq!(snapshot.target_revision, None);
    }
    assert_eq!(demo.publication.committed_groups, groups + 3);
    assert!(matches!(
        demo.render
            .publish_commit_group(stale, &demo.logic.entities[0].model),
        Err(VoxelSceneError::Scene(SceneError::RevisionRegression))
    ));
    assert_eq!(shared_plane_area(&demo, 32.0), 1.0);
}

#[test]
fn real_gs0_replay_can_publish_all_eighteen_revisions_on_the_cpu() {
    let (mut replay, mut demo, mut camera) = Replay::new(DVec3::new(1e9, -1e9, 1e9)).unwrap();
    demo.build(&[]).unwrap();
    let entity = demo.handles[SHIP_INDEX];
    let cells = edited_cells();
    let originals: Vec<_> = cells
        .iter()
        .map(|&c| Arc::clone(demo.render.active_cell(entity, c).unwrap()))
        .collect();
    let mut count = [0; MAX_IMMEDIATE_CELLS + 1];

    for tick in 1..=LAST_TICK {
        let source = demo.logic.entities[SHIP_INDEX].model.version();
        replay.step(&mut demo, &mut camera, tick).unwrap();
        let target = demo.logic.entities[SHIP_INDEX].model.version();
        if target != source {
            let report = demo
                .try_immediate_cell_edit(SHIP_INDEX, source, target)
                .unwrap();
            assert_eq!(report.outcome, Published, "tick {tick}, revision {target}");
            assert_eq!(active_revision(&demo), target);
            count[report.touched_cells] += 1;
        }
    }

    assert_eq!(
        count[2] + count[4],
        18,
        "actual touched-cell histogram: {count:?}"
    );
    assert!(count[2] != 0 && count[4] != 0);
    for (&cell, old) in cells.iter().zip(originals) {
        let current = demo.render.active_cell(entity, cell).unwrap();
        assert_eq!(current.rects, old.rects);
        assert_eq!(current.template.indices, old.template.indices);
    }
}

#[test]
fn cpu_budget_rejection_changes_no_cells_and_known_empty_survives_deferred() {
    let (mut demo, source) = foreground_edit_fixture();
    let target = demo.logic.entities[0].model.version();
    let entity = demo.handles[0];
    let [left, right] = [CellCoord(IVec3::ZERO), CellCoord(IVec3::X)];
    let cells = |demo: &Demo| {
        [left, right].map(|coord| Arc::clone(demo.render.active_cell(entity, coord).unwrap()))
    };
    let before = cells(&demo);
    let groups = demo.publication.committed_groups;
    let original_budget = demo.render.cpu_budget_bytes;
    demo.render.cpu_budget_bytes = demo.render.cpu_owned_bytes();
    let report = demo.try_immediate_cell_edit(0, source, target).unwrap();
    assert!(matches!(
        report.outcome,
        Deferred(Fallback::BudgetBlocked(BudgetBlocked {
            kind: BudgetKind::ResultBytes,
            ..
        }))
    ));
    assert_eq!(report.touched_cells, 2);
    assert_eq!(active_revision(&demo), source);
    assert_eq!(demo.publication.committed_groups, groups);
    assert!(
        before
            .iter()
            .zip(cells(&demo))
            .all(|(a, b)| Arc::ptr_eq(a, &b))
    );
    assert_eq!(shared_plane_area(&demo, 32.0), 0.0);

    demo.render.cpu_budget_bytes = original_budget;
    assert_eq!(
        demo.try_immediate_cell_edit(0, source, target)
            .unwrap()
            .outcome,
        Published
    );
    let removed = demo.render.active_cell(entity, left).unwrap();
    assert!(removed.is_empty());
    assert_eq!(removed.identity().revision, target);
    let view = demo.render.cell_input_view(entity).unwrap();
    assert_eq!(view.baseline().unwrap().revision, target);
    assert!(view.active(left).is_some());
    assert_eq!(shared_plane_area(&demo, 32.0), 1.0);

    let (_, restored) = change(&mut demo, IVec3::new(31, 5, 5), Symbol::new(1, 1));
    drive_normal_async(&mut demo, None);
    assert_eq!(active_revision(&demo), restored);
    assert!(!demo.render.active_cell(entity, left).unwrap().is_empty());
    assert_eq!(shared_plane_area(&demo, 32.0), 0.0);
}

#[test]
fn journal_and_boundary_limits_both_leave_the_whole_delta_for_deferred() {
    for many_dirty_blocks in [true, false] {
        let mut demo = single_demo();
        seed(&mut demo);
        let entity = demo.handles[0];
        let source = active_revision(&demo);
        let model = &mut demo.logic.entities[0].model;
        let mut edit = model.begin_edit();
        let positions: Vec<_> = if many_dirty_blocks {
            (1..=5).map(|x| IVec3::new(32 * x + 5, 5, 5)).collect()
        } else {
            // One dirty block, but its two corners invalidate all six halos.
            vec![IVec3::ZERO, IVec3::splat(31)]
        };
        for p in positions {
            edit.set(p, Symbol::new(1, 1)).unwrap();
        }
        edit.publish();
        let target = model.version();
        let report = demo.try_immediate_cell_edit(0, source, target).unwrap();
        assert_eq!(report.touched_cells, 0);
        assert!(matches!(
            report.outcome,
            Deferred(Fallback::CellLimit(BudgetBlocked {
                limit: 4,
                required: 5,
                ..
            }))
        ));
        assert_eq!(active_revision(&demo), source);
        if many_dirty_blocks {
            // The large journal rejected before D1 even observed content.
            assert_eq!(demo.render.instances.get(entity).unwrap().revision, source);
        }
        drive_normal_async(&mut demo, None);
        assert_eq!(active_revision(&demo), target);
    }
}

#[test]
fn missing_baseline_wrong_revisions_history_and_config_are_explicit() {
    let mut demo = single_demo();
    demo.logic.entities[0].model = VoxelModel::with_history_capacity(1);
    let point = IVec3::splat(5);
    let (source, target) = change(&mut demo, point, Symbol::new(1, 1));
    let report =
        |demo: &mut Demo, src, dst| demo.try_immediate_cell_edit(0, src, dst).unwrap().outcome;
    assert_eq!(
        report(&mut demo, source, target),
        Deferred(Fallback::MissingBaseline)
    );
    assert_eq!(
        report(&mut demo, target, target),
        Deferred(Fallback::NoChange)
    );
    seed(&mut demo);

    let (old, next) = change(&mut demo, point, Symbol::new(1, 2));
    assert_eq!(
        report(&mut demo, old, next + 1),
        Deferred(Fallback::TargetRevisionMismatch)
    );
    assert_eq!(
        report(&mut demo, source, next),
        Deferred(Fallback::SourceRevisionMismatch)
    );
    let (_, latest) = change(&mut demo, point, Symbol::new(1, 3));
    let model = &demo.logic.entities[0].model;
    assert!(model.dirty_blocks_between(old, &model.snapshot()).is_none());
    assert_eq!(
        report(&mut demo, old, latest),
        Deferred(Fallback::MissingEditHistory)
    );
    assert_eq!(active_revision(&demo), old);
    demo.render
        .set_build_config(BuildConfig {
            revision: 1,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(
        report(&mut demo, old, latest),
        Deferred(Fallback::ConfigMismatch)
    );
    let entity = demo.handles[0];
    demo.render.remove(entity).unwrap();
    assert!(matches!(
        demo.try_immediate_cell_edit(0, old, latest),
        Err(VoxelSceneError::Scene(SceneError::StaleHandle))
    ));
}

#[test]
fn own_in_flight_revision_is_not_taken_over_and_snapshot_tracks_the_next() {
    let mut demo = single_demo();
    seed(&mut demo);
    let point = IVec3::splat(5);
    let (_, target) = change(&mut demo, point, Symbol::new(1, 2));
    demo.extract_with_camera(None).unwrap();
    let queued = demo.deferred_edit_snapshot(0).unwrap();
    assert_eq!(queued.phase, Phase::QueuedDiscovery);
    assert!(queued.discovery_queued && !queued.discovering);
    assert_eq!(queued.target_revision, Some(target));
    assert!(!queued.pending_next);

    let (_, latest) = change(&mut demo, point, Symbol::new(1, 3));
    let blocked = demo.try_immediate_cell_edit(0, target, latest).unwrap();
    assert_eq!(blocked.outcome, Deferred(Fallback::InFlight));
    assert_eq!(blocked.touched_cells, 0);
    let next = demo.deferred_edit_snapshot(0).unwrap();
    assert_eq!(next.target_revision, Some(target));
    assert_eq!(next.logical_revision, latest);
    assert!(next.pending_next);
    assert!(next.oldest_demand_age >= queued.oldest_demand_age);

    demo.pump_normal(true).unwrap(); // Deterministic test-only transition.
    let prepare = demo.deferred_edit_snapshot(0).unwrap();
    assert_eq!(prepare.phase, Phase::Preparation);
    assert_eq!(prepare.preparing_pages, 1);
    wait_prepared(&mut demo);
    let build = demo.deferred_edit_snapshot(0).unwrap();
    assert_eq!(build.phase, Phase::BuildOrResult);
    assert_eq!(build.waiting_build_or_result_groups, 1);

    demo.frame_budget.commit_groups = 0;
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        demo.tick_builds(None).unwrap();
        let publication = demo.deferred_edit_snapshot(0).unwrap();
        if publication.phase == Phase::ValidationOrPublication {
            assert_eq!(publication.validation_or_publication_groups, 1);
            assert_eq!(publication.target_revision, Some(target));
            assert!(publication.pending_next);
            break;
        }
        assert!(Instant::now() < deadline, "result reception stalled");
        std::thread::yield_now();
    }
    demo.frame_budget = FrameBuildBudget::default();
    drive_normal_async(&mut demo, None);
    assert_eq!(demo.deferred_edit_snapshot(0).unwrap().phase, Phase::Idle);
    assert_eq!(active_revision(&demo), latest);
}

#[test]
fn urgent_edit_does_not_pump_or_wait_for_a_different_entity() {
    let (mut demo, source) = foreground_edit_fixture();
    let target = demo.logic.entities[0].model.version();
    let mut other = single_demo().logic.entities.remove(0);
    other.identity = LogicalEntityId(2);
    demo.handles
        .push(demo.render.register(other.identity, other.pose).unwrap());
    demo.logic.entities.push(other);
    let executor = demo.tasks.executor();
    let mut background = Vec::new();
    for _ in 0..executor.limits().background_workers {
        let (started, running) = std::sync::mpsc::channel();
        let (release, gate) = std::sync::mpsc::channel();
        let task = executor
            .submit(TaskClass::Background, move |_| {
                started.send(()).unwrap();
                gate.recv_timeout(Duration::from_secs(10)).unwrap();
            })
            .unwrap();
        running.recv_timeout(Duration::from_secs(10)).unwrap();
        background.push((release, task));
    }
    demo.start_normal(1, None, None, false).unwrap();
    demo.pump_normal(false).unwrap();
    let other = demo.deferred_edit_snapshot(1).unwrap();
    assert_eq!(other.phase, Phase::Discovery);
    let report = demo.try_immediate_cell_edit(0, source, target).unwrap();
    assert_eq!(report.outcome, Published);
    assert_eq!(report.touched_cells, 2);
    assert_eq!(executor.stats().background_running, background.len());
    let after = demo.deferred_edit_snapshot(1).unwrap();
    assert_eq!(after.phase, Phase::Discovery);
    assert_eq!(after.target_revision, other.target_revision);
    assert_eq!(after.published_revision, None);
    for (release, task) in background {
        release.send(()).unwrap();
        task.wait().unwrap();
    }
    drive_normal_async(&mut demo, None);
}

#[test]
fn full_task_capacity_defers_without_waiting_or_raising_the_limit() {
    let (mut demo, source) = foreground_edit_fixture();
    let target = demo.logic.entities[0].model.version();
    demo.tasks = TaskScheduler::new(TaskLimits {
        workers: 1,
        background_workers: 0,
        outstanding: 1,
        background_outstanding: 0,
    })
    .unwrap();
    let executor = demo.tasks.executor();
    let (release, gate) = std::sync::mpsc::channel();
    let occupied = executor
        .submit(TaskClass::Logic, move |_| {
            gate.recv_timeout(Duration::from_secs(10)).unwrap();
        })
        .unwrap();

    let report = demo.try_immediate_cell_edit(0, source, target).unwrap();
    assert_eq!(
        report.outcome,
        Deferred(Fallback::TaskCapacity {
            required: 2,
            limit: 1
        })
    );
    assert_eq!(report.touched_cells, 2);
    assert_eq!(active_revision(&demo), source);
    release.send(()).unwrap();
    occupied.wait().unwrap();
    assert_eq!(executor.limits().outstanding, 1);
}

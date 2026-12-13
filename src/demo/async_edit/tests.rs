use super::AsyncEditReport;
use crate::demo::gs0::{EDIT_TICKS, Replay, SHIP_INDEX, edited_cells};
use crate::demo::tests::{drive_normal_async, shared_plane_area};
use crate::demo::{
    BuildDeadline, Camera, Demo, DemoWorld, FrameBuildBudget, ImmediateEditFallback as Fallback,
    ImmediateEditOutcome::{Deferred, Published},
    LoadingPolicy, LogicEntity, scene_specs,
};
use bootstarp_render::scene::{GeometryHandle, LogicalEntityId, RigidPose};
use bootstarp_tasks::{TaskClass, TaskLimits, TaskScheduler};
use glam::{DQuat, DVec3, IVec3};
use std::collections::HashSet;
use std::sync::{Arc, atomic::AtomicBool, atomic::Ordering, mpsc};
use std::time::{Duration, Instant};
use voxel::{Shape, Symbol, VoxelModel};
use voxel_render::scene::{
    BudgetBlocked, BudgetKind, BuildConfig, CellBuildInput, CellCoord, MeshArtifact, MeshScheduler,
    build_mesh_artifact,
};

const DEADLINE: Duration = Duration::from_secs(30);
const SOLID: Symbol = Symbol::new(Shape::Full as u8, 1);
const LEFT: IVec3 = IVec3::new(31, 5, 5);
const RIGHT: IVec3 = IVec3::new(32, 5, 5);
const ANCHOR: IVec3 = IVec3::new(70, 5, 5);
const SEAM: [CellCoord; 2] = [CellCoord(IVec3::ZERO), CellCoord(IVec3::X)];

// Gate the actual Render closure, not the host or all available workers.
// Disconnect opens the gate on panic; the deadline also turns an accidental
// host-side join into a test failure rather than deadlocking the suite.
struct Gate {
    started: mpsc::Receiver<()>,
    release: mpsc::Sender<()>,
    held: Arc<AtomicBool>,
}

impl Gate {
    fn pair() -> (Self, impl FnOnce() + Send + 'static) {
        let (enter, started) = mpsc::channel();
        let (release, leave) = mpsc::channel();
        let held = Arc::new(AtomicBool::new(false));
        let worker_held = Arc::clone(&held);
        let worker = move || {
            worker_held.store(true, Ordering::Release);
            let _ = enter.send(());
            let result = leave.recv_timeout(DEADLINE);
            worker_held.store(false, Ordering::Release);
            assert_ne!(
                result,
                Err(mpsc::RecvTimeoutError::Timeout),
                "Render gate expired"
            );
        };
        (
            Self {
                started,
                release,
                held,
            },
            worker,
        )
    }

    fn arm(demo: &mut Demo) -> Self {
        let (gate, worker) = Self::pair();
        assert!(
            demo.async_edit_test_gate
                .replace(Box::new(worker))
                .is_none()
        );
        gate
    }

    fn wait_started(&self) {
        self.started
            .recv_timeout(DEADLINE)
            .expect("Render worker did not enter gate");
        self.assert_held();
    }

    fn assert_held(&self) {
        assert!(
            self.held.load(Ordering::Acquire),
            "Render gate no longer held"
        );
    }

    fn open(self) {
        self.assert_held();
        self.release.send(()).unwrap();
    }
}

fn until(label: &str, mut condition: impl FnMut() -> bool) {
    let deadline = Instant::now() + DEADLINE;
    while !condition() {
        assert!(Instant::now() < deadline, "{label} did not complete");
        std::thread::yield_now();
    }
}

// No ordinary work is introduced while waiting. The pool removes an active
// task only after its result sender has run, so this does not steal the result.
fn wait_result(demo: &Demo) {
    let executor = demo.tasks.executor();
    until("Render result", || {
        let stats = executor.stats();
        stats.running == 0 && stats.queued == 0
    });
}

fn apply(model: &mut VoxelModel, writes: &[(IVec3, Symbol)]) -> (u64, u64) {
    let source = model.version();
    let mut edit = model.begin_edit();
    for &(point, symbol) in writes {
        edit.set(point, symbol).unwrap();
    }
    edit.publish();
    let target = model.version();
    assert_eq!(target, source + 1);
    (source, target)
}

fn model(points: &[IVec3]) -> VoxelModel {
    let mut model = VoxelModel::empty();
    let writes: Vec<_> = points.iter().map(|&point| (point, SOLID)).collect();
    apply(&mut model, &writes);
    model
}

fn seed(demo: &mut Demo) {
    let requests = demo.extract().unwrap();
    demo.build(&requests).unwrap();
    assert!(demo.is_converged());
}

fn fixture(models: Vec<VoxelModel>) -> Demo {
    let mut demo = Demo::from_world(DemoWorld {
        entities: models
            .into_iter()
            .enumerate()
            .map(|(index, model)| LogicEntity {
                identity: LogicalEntityId((index + 1) as u64),
                model,
                pose: RigidPose::default(),
                spec: scene_specs().remove(0),
            })
            .collect(),
        origin: DVec3::ZERO,
        simulation_time: 0.0,
    })
    .unwrap();
    demo.set_loading_policy(LoadingPolicy::StrictAtomic);
    seed(&mut demo);
    demo
}

fn ordinary(demo: &mut Demo, camera: Option<&Camera>) {
    let requests = demo.extract_with_camera(camera).unwrap();
    assert!(requests.is_empty());
    demo.update_builds(&requests, camera, BuildDeadline::Deferred)
        .unwrap();
}

fn async_tick(demo: &mut Demo, index: usize, edit: Option<(u64, u64)>) -> AsyncEditReport {
    demo.tick_async_cell_edit(index, edit).unwrap()
}

fn submit_held(demo: &mut Demo, edit: (u64, u64), cells: usize) -> Gate {
    let gate = Gate::arm(demo);
    let report = async_tick(demo, 0, Some(edit));
    let sent = report.submitted.expect("frozen group not submitted");
    assert_eq!(
        (
            sent.source_revision,
            sent.target_revision,
            sent.touched_cells
        ),
        (edit.0, edit.1, cells)
    );
    assert!(report.received.is_none() && report.fallback.is_none());
    assert_eq!(report.in_flight_revision, Some(edit.1));
    gate.wait_started();
    gate
}

// Every nonempty Cell in the entity, plus the supplied coordinates that may be
// absent or known empty. Keep the real artifact Arcs, not just revision stamps.
struct CpuVector {
    geometry: GeometryHandle,
    revision: u64,
    config: BuildConfig,
    cells: Vec<(CellCoord, Option<Arc<MeshArtifact>>)>,
}

fn cpu_vector(demo: &Demo, index: usize, extra: &[CellCoord]) -> CpuVector {
    let handle = demo.handles[index];
    let geometry = demo.render.instances.get(handle).unwrap().geometry.unwrap();
    let active = demo.render.geometry(geometry).unwrap();
    let mut coords: Vec<_> = active.cells.iter().map(|cell| cell.cell).collect();
    coords.extend_from_slice(extra);
    coords.sort_unstable_by_key(|coord| coord.0.to_array());
    coords.dedup();
    CpuVector {
        geometry,
        revision: active.revision,
        config: active.config,
        cells: coords
            .into_iter()
            .map(|coord| (coord, demo.render.active_cell(handle, coord).cloned()))
            .collect(),
    }
}

fn assert_unchanged(previous: &CpuVector, current: &CpuVector) {
    assert_eq!(
        (current.geometry, current.revision, current.config),
        (previous.geometry, previous.revision, previous.config)
    );
    assert_eq!(current.cells.len(), previous.cells.len());
    for ((previous_coord, previous), (current_coord, current)) in
        previous.cells.iter().zip(&current.cells)
    {
        assert_eq!(previous_coord, current_coord);
        assert!(
            match (previous, current) {
                (Some(previous), Some(current)) => Arc::ptr_eq(previous, current),
                (None, None) => true,
                _ => false,
            },
            "Cell {current_coord:?} changed its CPU artifact"
        );
    }
}

fn assert_mesh(demo: &Demo, index: usize, model: &VoxelModel, cells: &[CellCoord]) {
    let entity = demo.handles[index];
    for &coord in cells {
        let expected = build_mesh_artifact(
            &CellBuildInput::capture_local(entity, model, coord, demo.render.build_config())
                .unwrap(),
        )
        .unwrap();
        let actual = demo
            .render
            .active_cell(entity, coord)
            .expect("unknown Cell");
        assert_eq!(actual.identity().entity, entity);
        assert_eq!(actual.identity().config, expected.identity().config);
        assert_eq!(actual.rects, expected.rects, "Cell {coord:?} rectangles");
        assert_eq!(
            actual.template, expected.template,
            "Cell {coord:?} template"
        );
        assert_eq!(actual.keys, expected.keys, "Cell {coord:?} material keys");
        assert_eq!(actual.bounds(), expected.bounds(), "Cell {coord:?} bounds");
        assert!(
            actual.boundary() == expected.boundary(),
            "Cell {coord:?} contact planes"
        );
    }
}

#[test]
fn blocked_render_keeps_old_group_while_pose_and_other_entity_advance() {
    let other_point = IVec3::splat(5);
    let mut demo = fixture(vec![model(&[LEFT, RIGHT, ANCHOR]), model(&[other_point])]);
    let entity = demo.handles[0];
    let other = demo.handles[1];
    let old = cpu_vector(&demo, 0, &SEAM);
    let anchor = demo
        .render
        .active_cell(entity, CellCoord::containing(ANCHOR))
        .unwrap()
        .clone();
    assert_eq!(shared_plane_area(&demo, 32.0), 0.0);
    let change = apply(&mut demo.logic.entities[0].model, &[(LEFT, Symbol::AIR)]);
    let gate = submit_held(&mut demo, change, 2);
    let other_change = apply(
        &mut demo.logic.entities[1].model,
        &[(other_point, Symbol::new(1, 2))],
    );
    assert_eq!(
        change, other_change,
        "exercise equal revision numbers in distinct lineages"
    );

    let busy = async_tick(&mut demo, 1, Some(other_change));
    assert_eq!(busy.fallback, Some(Fallback::InFlight));
    assert!(busy.submitted.is_none() && busy.received.is_none());

    let mut frames = 0;
    until("unrelated entity publication while Render is held", || {
        frames += 1;
        let pose = RigidPose::new(
            DVec3::new(f64::from(frames), -1e9, 1e9),
            DQuat::from_rotation_z(0.5),
        )
        .unwrap();
        demo.logic.entities[0].pose = pose;
        let report = async_tick(&mut demo, 0, None);
        gate.assert_held();
        assert!(report.submitted.is_none() && report.received.is_none());
        assert_eq!(report.in_flight_revision, Some(change.1));
        assert_unchanged(&old, &cpu_vector(&demo, 0, &SEAM));
        ordinary(&mut demo, None);
        assert_eq!(demo.render.instances.get(entity).unwrap().pose, pose);
        assert_unchanged(&old, &cpu_vector(&demo, 0, &SEAM));
        assert!(!demo.pending.contains_key(&entity));
        assert!(!demo.normal.iter().any(|demand| demand.entity == entity));
        let instance = demo.render.instances.get(other).unwrap();
        demo.render
            .geometry(instance.geometry.unwrap())
            .unwrap()
            .revision
            == other_change.1
    });
    assert_mesh(
        &demo,
        1,
        &demo.logic.entities[1].model,
        &[CellCoord(IVec3::ZERO)],
    );
    let other_done = cpu_vector(&demo, 1, &[]);

    gate.open();
    wait_result(&demo);
    assert_unchanged(&old, &cpu_vector(&demo, 0, &SEAM));
    let groups = demo.publication.committed_groups;
    // The caller selects B for new work; receipt still belongs to A's handle,
    // even though B's completed revision is numerically the same as A's target.
    let report = async_tick(&mut demo, 1, None);
    let received = report
        .received
        .expect("completed Render result not received");
    assert_eq!(received.outcome, Published);
    assert_eq!(received.submission.entity, entity);
    assert_eq!(received.submission.target_revision, change.1);
    assert_eq!(report.in_flight_revision, None);
    assert_eq!(demo.publication.committed_groups, groups + 1);
    assert_eq!(cpu_vector(&demo, 0, &SEAM).revision, change.1);
    assert!(demo.render.active_cell(entity, SEAM[0]).unwrap().is_empty());
    for cell in SEAM {
        assert_eq!(
            demo.render
                .active_cell(entity, cell)
                .unwrap()
                .identity()
                .revision,
            change.1
        );
    }
    assert!(Arc::ptr_eq(
        &anchor,
        demo.render
            .active_cell(entity, CellCoord::containing(ANCHOR))
            .unwrap()
    ));
    assert_eq!(shared_plane_area(&demo, 32.0), 1.0);
    assert_mesh(&demo, 0, &demo.logic.entities[0].model, &SEAM);
    assert_unchanged(&other_done, &cpu_vector(&demo, 1, &[]));
}

#[test]
fn full_task_capacity_leaves_the_whole_delta_for_ordinary_builds() {
    let mut demo = fixture(vec![model(&[LEFT, RIGHT])]);
    demo.tasks = TaskScheduler::new(TaskLimits {
        workers: 2,
        background_workers: 1,
        outstanding: 2,
        background_outstanding: 1,
    })
    .unwrap();
    demo.scheduler = MeshScheduler::new(demo.scheduler.limits(), demo.tasks.executor());
    let executor = demo.tasks.executor();
    let occupied: [_; 2] = std::array::from_fn(|_| {
        let (gate, worker) = Gate::pair();
        let task = executor
            .submit(TaskClass::Render, move |_| worker())
            .unwrap();
        gate.wait_started();
        (gate, task)
    });
    let old = cpu_vector(&demo, 0, &SEAM);
    let groups = demo.publication.committed_groups;
    let change = apply(&mut demo.logic.entities[0].model, &[(LEFT, Symbol::AIR)]);

    let report = async_tick(&mut demo, 0, Some(change));
    for (gate, _) in &occupied {
        gate.assert_held();
    }
    assert_eq!(
        report.fallback,
        Some(Fallback::TaskCapacity {
            required: 3,
            limit: 2
        })
    );
    assert!(report.submitted.is_none() && report.received.is_none());
    assert_eq!(report.in_flight_revision, None);
    assert_eq!(executor.stats().outstanding, 2);
    assert_eq!(demo.publication.committed_groups, groups);
    assert_unchanged(&old, &cpu_vector(&demo, 0, &SEAM));

    for (gate, task) in occupied {
        gate.open();
        until("capacity holder completion", || {
            task.try_take().unwrap().is_some()
        });
    }
    until("capacity credits release", || {
        executor.stats().outstanding == 0
    });
    drive_normal_async(&mut demo, None);
    assert_eq!(executor.limits().outstanding, 2);
    assert_eq!(cpu_vector(&demo, 0, &SEAM).revision, change.1);
    assert_mesh(&demo, 0, &demo.logic.entities[0].model, &SEAM);
}

#[test]
fn ready_group_is_not_partially_published_when_cpu_budget_tightens() {
    let mut demo = fixture(vec![model(&[LEFT, RIGHT, ANCHOR])]);
    let old = cpu_vector(&demo, 0, &SEAM);
    let groups = demo.publication.committed_groups;
    let change = apply(&mut demo.logic.entities[0].model, &[(LEFT, Symbol::AIR)]);
    let gate = submit_held(&mut demo, change, 2);
    let original_budget = demo.render.cpu_budget_bytes;
    gate.open();
    wait_result(&demo);

    demo.render.cpu_budget_bytes = demo.render.cpu_owned_bytes();
    let report = async_tick(&mut demo, 0, None);
    let received = report
        .received
        .expect("completed group not checked against CPU budget");
    assert_eq!(received.submission.target_revision, change.1);
    assert!(
        received.build_wall.is_some(),
        "rejection must happen after the worker built the group"
    );
    assert!(matches!(
        received.outcome,
        Deferred(Fallback::BudgetBlocked(BudgetBlocked {
            kind: BudgetKind::ResultBytes,
            ..
        }))
    ));
    assert!(report.submitted.is_none() && report.in_flight_revision.is_none());
    assert_eq!(demo.publication.committed_groups, groups);
    assert_unchanged(&old, &cpu_vector(&demo, 0, &SEAM));
    assert_eq!(shared_plane_area(&demo, 32.0), 0.0);

    demo.render.cpu_budget_bytes = original_budget;
    drive_normal_async(&mut demo, None);
    assert_eq!(cpu_vector(&demo, 0, &SEAM).revision, change.1);
    assert_mesh(&demo, 0, &demo.logic.entities[0].model, &SEAM);
    assert_eq!(shared_plane_area(&demo, 32.0), 1.0);
}

#[test]
fn exact_frozen_source_budget_admits_an_all_empty_group_but_one_byte_less_does_not() {
    let required = SEAM.len()
        * (CellBuildInput::frozen_retained_bytes_upper_bound()
            + CellBuildInput::local_retained_bytes());
    for limit in [required - 1, required] {
        let mut demo = fixture(vec![model(&[LEFT, RIGHT])]);
        let old = cpu_vector(&demo, 0, &SEAM);
        let groups = demo.publication.committed_groups;
        demo.foreground_limits.snapshot_bytes = limit;
        let change = apply(
            &mut demo.logic.entities[0].model,
            &[(LEFT, Symbol::AIR), (RIGHT, Symbol::AIR)],
        );

        if limit < required {
            let report = async_tick(&mut demo, 0, Some(change));
            assert_eq!(
                report.fallback,
                Some(Fallback::BudgetBlocked(BudgetBlocked {
                    kind: BudgetKind::Snapshot,
                    required,
                    limit,
                }))
            );
            assert!(
                report.submitted.is_none()
                    && report.received.is_none()
                    && report.in_flight_revision.is_none()
            );
            assert_eq!(demo.publication.committed_groups, groups);
            assert_unchanged(&old, &cpu_vector(&demo, 0, &SEAM));
            drive_normal_async(&mut demo, None);
        } else {
            let gate = submit_held(&mut demo, change, SEAM.len());
            assert_unchanged(&old, &cpu_vector(&demo, 0, &SEAM));
            gate.open();
            wait_result(&demo);
            let report = async_tick(&mut demo, 0, None);
            let received = report.received.expect("all-empty group not received");
            assert_eq!(received.outcome, Published);
            assert_eq!(received.submission.target_revision, change.1);
            assert!(report.in_flight_revision.is_none());
            assert_eq!(demo.publication.committed_groups, groups + 1);
            for cell in SEAM {
                let artifact = demo
                    .render
                    .active_cell(demo.handles[0], cell)
                    .expect("expected known-empty Cell");
                assert!(artifact.is_empty());
                assert_eq!(artifact.identity().revision, change.1);
            }
            assert_mesh(&demo, 0, &demo.logic.entities[0].model, &SEAM);
        }
        let active = cpu_vector(&demo, 0, &SEAM);
        let geometry = demo.render.geometry(active.geometry).unwrap();
        assert_eq!(active.revision, change.1);
        assert!(geometry.cells.is_empty() && geometry.bounds.is_none());
        assert!(demo.is_converged());
    }
}

#[test]
fn receiving_one_revision_can_submit_the_next_real_edit_in_the_same_tick() {
    let mut demo = fixture(vec![model(&[LEFT, RIGHT])]);
    let removed = apply(&mut demo.logic.entities[0].model, &[(LEFT, Symbol::AIR)]);
    let hole = demo.logic.entities[0].model.clone();
    let first = submit_held(&mut demo, removed, 2);
    let restored = apply(&mut demo.logic.entities[0].model, &[(LEFT, SOLID)]);
    first.open();
    wait_result(&demo);

    let second = Gate::arm(&mut demo);
    let handoff = async_tick(&mut demo, 0, Some(restored));
    let received = handoff
        .received
        .expect("first completed group was not taken");
    assert_eq!(received.outcome, Published);
    assert_eq!(received.submission.target_revision, removed.1);
    let next = handoff
        .submitted
        .expect("adjacent edit was not submitted after receipt");
    assert_eq!(
        (
            next.source_revision,
            next.target_revision,
            next.touched_cells
        ),
        (restored.0, restored.1, 2)
    );
    assert_eq!(handoff.in_flight_revision, Some(restored.1));
    second.wait_started();
    let pending_undo = cpu_vector(&demo, 0, &SEAM);
    assert_eq!(pending_undo.revision, removed.1);
    assert_eq!(shared_plane_area(&demo, 32.0), 1.0);
    assert_mesh(&demo, 0, &hole, &SEAM);
    ordinary(&mut demo, None);
    second.assert_held();
    assert_unchanged(&pending_undo, &cpu_vector(&demo, 0, &SEAM));

    second.open();
    wait_result(&demo);
    let report = async_tick(&mut demo, 0, None);
    let received = report.received.expect("restored group not received");
    assert_eq!(received.outcome, Published);
    assert_eq!(received.submission.target_revision, restored.1);
    assert!(report.submitted.is_none() && report.in_flight_revision.is_none());
    assert_eq!(watermark(&demo, 0), Some(restored.1));
    assert_eq!(shared_plane_area(&demo, 32.0), 0.0);
    assert_mesh(&demo, 0, &demo.logic.entities[0].model, &SEAM);
}

#[test]
fn one_dirty_cell_with_four_contact_neighbors_falls_back_as_a_whole() {
    let contacts = [
        (IVec3::new(0, 5, 5), -IVec3::X),
        (IVec3::new(31, 6, 6), IVec3::X),
        (IVec3::new(5, 0, 7), -IVec3::Y),
        (IVec3::new(7, 31, 8), IVec3::Y),
    ];
    let points: Vec<_> = contacts
        .iter()
        .flat_map(|&(point, step)| [point, point + step])
        .collect();
    let cells = [IVec3::ZERO, -IVec3::X, IVec3::X, -IVec3::Y, IVec3::Y].map(CellCoord);
    let mut demo = fixture(vec![model(&points)]);
    let old = cpu_vector(&demo, 0, &cells);
    let groups = demo.publication.committed_groups;
    let writes = contacts.map(|(point, _)| (point, Symbol::AIR));
    let change = apply(&mut demo.logic.entities[0].model, &writes);
    assert_eq!(
        demo.logic.entities[0]
            .model
            .snapshot()
            .journal()
            .changes
            .len(),
        1
    );

    let report = async_tick(&mut demo, 0, Some(change));
    assert!(matches!(
        report.fallback,
        Some(Fallback::CellLimit(BudgetBlocked {
            limit: 4,
            required: 5,
            ..
        }))
    ));
    assert!(
        report.submitted.is_none()
            && report.received.is_none()
            && report.in_flight_revision.is_none()
    );
    assert_eq!(demo.publication.committed_groups, groups);
    assert_unchanged(&old, &cpu_vector(&demo, 0, &cells));

    drive_normal_async(&mut demo, None);
    assert_eq!(cpu_vector(&demo, 0, &cells).revision, change.1);
    assert_mesh(&demo, 0, &demo.logic.entities[0].model, &cells);
    assert!(
        demo.render
            .active_cell(demo.handles[0], cells[0])
            .unwrap()
            .is_empty()
    );
}

#[test]
fn finite_frame_quotas_leave_the_delta_to_ordinary_scheduling() {
    for (dispatches, commit_groups) in [(0, 0), (1, usize::MAX), (usize::MAX, 1)] {
        let mut demo = fixture(vec![model(&[LEFT, RIGHT])]);
        let old = cpu_vector(&demo, 0, &SEAM);
        let change = apply(&mut demo.logic.entities[0].model, &[(LEFT, Symbol::AIR)]);
        demo.frame_budget = FrameBuildBudget {
            dispatches,
            commit_groups,
        };

        let report = async_tick(&mut demo, 0, Some(change));
        assert_eq!(report.fallback, Some(Fallback::FrameBudget));
        assert!(
            report.submitted.is_none()
                && report.received.is_none()
                && report.in_flight_revision.is_none()
        );
        assert_unchanged(&old, &cpu_vector(&demo, 0, &SEAM));

        ordinary(&mut demo, None);
        assert_eq!(demo.frame_budget.dispatches, dispatches);
        assert_eq!(demo.frame_budget.commit_groups, commit_groups);
        if dispatches == 0 {
            assert_unchanged(&old, &cpu_vector(&demo, 0, &SEAM));
            demo.frame_budget = FrameBuildBudget::default();
        }
        drive_normal_async(&mut demo, None);
        assert_eq!(cpu_vector(&demo, 0, &SEAM).revision, change.1);
        assert_mesh(&demo, 0, &demo.logic.entities[0].model, &SEAM);
    }
}

#[test]
fn tightening_frame_quota_cannot_publish_an_already_admitted_group() {
    let mut demo = fixture(vec![model(&[LEFT, RIGHT])]);
    let old = cpu_vector(&demo, 0, &SEAM);
    let change = apply(&mut demo.logic.entities[0].model, &[(LEFT, Symbol::AIR)]);
    let gate = submit_held(&mut demo, change, 2);
    demo.frame_budget = FrameBuildBudget {
        dispatches: usize::MAX,
        commit_groups: 0,
    };

    let waiting = async_tick(&mut demo, 0, None);
    gate.assert_held();
    assert!(waiting.submitted.is_none() && waiting.received.is_none());
    assert_eq!(waiting.in_flight_revision, Some(change.1));
    assert_unchanged(&old, &cpu_vector(&demo, 0, &SEAM));
    gate.open();
    wait_result(&demo);

    let report = async_tick(&mut demo, 0, None);
    let received = report
        .received
        .expect("withdrawn work did not reach terminal receipt");
    assert_eq!(received.outcome, Deferred(Fallback::FrameBudget));
    assert_eq!(received.submission.target_revision, change.1);
    assert!(report.submitted.is_none() && report.in_flight_revision.is_none());
    ordinary(&mut demo, None);
    assert_unchanged(&old, &cpu_vector(&demo, 0, &SEAM));

    demo.frame_budget = FrameBuildBudget::default();
    drive_normal_async(&mut demo, None);
    assert_eq!(cpu_vector(&demo, 0, &SEAM).revision, change.1);
    assert_mesh(&demo, 0, &demo.logic.entities[0].model, &SEAM);
}

fn watermark(demo: &Demo, index: usize) -> Option<u64> {
    let instance = demo.render.instances.get(demo.handles[index]).unwrap();
    instance
        .geometry
        .map(|geometry| demo.render.geometry(geometry).unwrap().revision)
}

#[test]
fn withdrawal_holds_the_worker_slot_but_does_not_overwrite_an_undo() {
    let mut demo = fixture(vec![model(&[LEFT, RIGHT])]);
    let entity = demo.handles[0];
    let removed = apply(&mut demo.logic.entities[0].model, &[(LEFT, Symbol::AIR)]);
    let gate = submit_held(&mut demo, removed, 2);
    demo.withdraw(entity);
    let undone = apply(&mut demo.logic.entities[0].model, &[(LEFT, SOLID)]);

    let busy = async_tick(&mut demo, 0, Some(undone));
    gate.assert_held();
    assert!(busy.submitted.is_none() && busy.received.is_none());
    assert_eq!(busy.in_flight_revision, Some(removed.1));
    until("ordinary undo while canceled Render still runs", || {
        ordinary(&mut demo, None);
        gate.assert_held();
        assert_eq!(shared_plane_area(&demo, 32.0), 0.0);
        watermark(&demo, 0) == Some(undone.1)
    });
    let intact = cpu_vector(&demo, 0, &SEAM);
    assert_mesh(&demo, 0, &demo.logic.entities[0].model, &SEAM);

    gate.open();
    wait_result(&demo);
    let report = async_tick(&mut demo, 0, None);
    let received = report.received.expect("canceled group not reaped");
    assert_eq!(received.outcome, Deferred(Fallback::Cancelled));
    assert_eq!(received.submission.target_revision, removed.1);
    assert!(report.submitted.is_none() && report.in_flight_revision.is_none());
    assert_unchanged(&intact, &cpu_vector(&demo, 0, &SEAM));
    drive_normal_async(&mut demo, None);
}

#[test]
fn ready_old_generation_cannot_write_to_reused_slot_or_index() {
    let mut demo = fixture(vec![model(&[LEFT, RIGHT])]);
    let old = demo.handles[0];
    let removed = apply(&mut demo.logic.entities[0].model, &[(LEFT, Symbol::AIR)]);
    let gate = submit_held(&mut demo, removed, 2);

    // Exercise the registry's generation guard independently of Demo::withdraw.
    // Keep index, logical identity and even model revision adversarially equal.
    demo.render.remove(old).unwrap();
    let logic = &mut demo.logic.entities[0];
    logic.model = model(&[LEFT, RIGHT]);
    let replacement_change = apply(&mut logic.model, &[(IVec3::splat(7), SOLID)]);
    assert_eq!(replacement_change, removed);
    let replacement = demo.render.register(logic.identity, logic.pose).unwrap();
    assert_eq!(replacement.slot, old.slot);
    assert_ne!(replacement.generation, old.generation);
    demo.handles[0] = replacement;

    until(
        "replacement publication while old Render still runs",
        || {
            ordinary(&mut demo, None);
            gate.assert_held();
            watermark(&demo, 0) == Some(replacement_change.1)
        },
    );
    let active = cpu_vector(&demo, 0, &SEAM);
    assert_mesh(&demo, 0, &demo.logic.entities[0].model, &SEAM);
    gate.open();
    wait_result(&demo);

    let report = async_tick(&mut demo, 0, None);
    let received = report.received.expect("stale generation not reaped");
    assert_eq!(received.outcome, Deferred(Fallback::StaleEntity));
    assert_eq!(received.submission.entity, old);
    assert_eq!(received.submission.target_revision, replacement_change.1);
    assert!(report.submitted.is_none() && report.in_flight_revision.is_none());
    assert_unchanged(&active, &cpu_vector(&demo, 0, &SEAM));
    assert_eq!(shared_plane_area(&demo, 32.0), 0.0);
}

#[test]
fn configuration_switch_rejects_a_ready_result_before_normal_epoch_cutover() {
    let mut demo = fixture(vec![model(&[LEFT, RIGHT, ANCHOR])]);
    let old = cpu_vector(&demo, 0, &SEAM);
    let change = apply(&mut demo.logic.entities[0].model, &[(LEFT, Symbol::AIR)]);
    let gate = submit_held(&mut demo, change, 2);
    gate.open();
    wait_result(&demo);

    let next_config = BuildConfig {
        revision: old.config.revision + 1,
        ..old.config
    };
    demo.render.set_build_config(next_config).unwrap();
    let groups = demo.publication.committed_groups;
    let report = async_tick(&mut demo, 0, None);
    let received = report.received.expect("old config result not reaped");
    assert_eq!(received.outcome, Deferred(Fallback::ConfigMismatch));
    assert_eq!(received.submission.target_revision, change.1);
    assert!(report.submitted.is_none() && report.in_flight_revision.is_none());
    assert_eq!(demo.publication.committed_groups, groups);
    assert_unchanged(&old, &cpu_vector(&demo, 0, &SEAM));

    drive_normal_async(&mut demo, None);
    let active = cpu_vector(&demo, 0, &SEAM);
    assert_eq!((active.revision, active.config), (change.1, next_config));
    for (coord, artifact) in active.cells {
        if let Some(artifact) = artifact {
            assert_eq!(
                artifact.identity().config,
                next_config,
                "mixed config at {coord:?}"
            );
        }
    }
    assert_mesh(
        &demo,
        0,
        &demo.logic.entities[0].model,
        &[SEAM[1], CellCoord::containing(ANCHOR)],
    );
    assert_eq!(shared_plane_area(&demo, 32.0), 1.0);
}

fn observe_progress<const N: usize>(
    demo: &Demo,
    index: usize,
    cells: &[CellCoord; N],
    previous: &mut (u64, [u64; N]),
) {
    let handle = demo.handles[index];
    let logical = demo.logic.entities[index].model.version();
    let current = (
        watermark(demo, index).unwrap(),
        cells.map(|cell| {
            demo.render
                .active_cell(handle, cell)
                .unwrap()
                .identity()
                .revision
        }),
    );
    assert!(
        (previous.0..=logical).contains(&current.0),
        "entity watermark {previous:?} -> {current:?}, logical {logical}"
    );
    for ((coord, prior), next) in cells.iter().zip(previous.1).zip(current.1) {
        assert!(
            (prior..=logical).contains(&next),
            "Cell {coord:?} regressed or became speculative: {prior} -> {next}, logical {logical}"
        );
    }
    *previous = current;
}

#[test]
fn real_consecutive_gs0_growth_publishes_a_frozen_prefix_then_converges() {
    let (mut replay, mut demo, mut camera) = Replay::new(DVec3::new(1e9, -1e9, 1e9)).unwrap();
    let cells: [CellCoord; 4] = edited_cells().try_into().unwrap();
    let growth: Vec<_> = EDIT_TICKS
        .iter()
        .filter_map(|&(tick, event)| (event == "hole_expand").then_some(tick))
        .collect();
    assert_eq!(growth.len(), 16);
    assert!(growth.windows(2).all(|ticks| ticks[0] + 1 == ticks[1]));
    assert_eq!(SHIP_INDEX, 0);

    // Seed with the real, already-open wall one tick before the continuous
    // growth run, not a synthetic mesh or a reduced number of growth edits.
    for tick in 1..growth[0] {
        replay.step(&mut demo, &mut camera, tick).unwrap();
    }
    seed(&mut demo);
    let old = cpu_vector(&demo, SHIP_INDEX, &cells);
    let handle = demo.handles[SHIP_INDEX];
    let mut previous = (
        old.revision,
        cells.map(|cell| {
            demo.render
                .active_cell(handle, cell)
                .unwrap()
                .identity()
                .revision
        }),
    );
    let old_cell_revisions = previous.1;
    let mut held = Some(Gate::arm(&mut demo));
    let mut first_frozen = None;
    let mut seen_blocks = HashSet::new();
    let mut repeated_block = false;

    for (index, tick) in growth.into_iter().enumerate() {
        let source = demo.logic.entities[SHIP_INDEX].model.version();
        replay.step(&mut demo, &mut camera, tick).unwrap();
        let model = &demo.logic.entities[SHIP_INDEX].model;
        let target = model.version();
        assert_eq!(target, source + 1, "logical edit at tick {tick}");
        for change in &model.snapshot().journal().changes {
            assert!(cells.contains(&CellCoord(change.block)));
            repeated_block |= !seen_blocks.insert(change.block);
        }

        if index == 0 {
            first_frozen = Some(model.clone());
        } else if index == 6 {
            held.take().unwrap().open();
            wait_result(&demo);
        }

        let report = async_tick(&mut demo, SHIP_INDEX, Some((source, target)));
        if index == 0 {
            let submitted = report
                .submitted
                .expect("real first growth did not enter async path");
            assert_eq!(
                (
                    submitted.entity,
                    submitted.source_revision,
                    submitted.target_revision
                ),
                (handle, source, target)
            );
            assert!([2, 4].contains(&submitted.touched_cells));
            held.as_ref().unwrap().wait_started();
        }
        if let Some(gate) = &held {
            gate.assert_held();
            assert!(report.received.is_none());
            assert_eq!(report.in_flight_revision, Some(old.revision + 1));
            assert_unchanged(&old, &cpu_vector(&demo, SHIP_INDEX, &cells));
        } else if index == 6 {
            let frozen = first_frozen.as_ref().unwrap();
            let received = report
                .received
                .expect("frozen first growth result not polled");
            assert_eq!(
                received.outcome, Published,
                "must progress before the last nine growth edits"
            );
            assert_eq!(received.submission.target_revision, frozen.version());
            assert_eq!(target - frozen.version(), 6);
            assert_eq!(watermark(&demo, SHIP_INDEX), Some(frozen.version()));
            assert_eq!(report.fallback, Some(Fallback::SourceRevisionMismatch));
            assert!(report.submitted.is_none());
            let now = cells.map(|cell| {
                demo.render
                    .active_cell(handle, cell)
                    .unwrap()
                    .identity()
                    .revision
            });
            let changed = old_cell_revisions
                .iter()
                .zip(now)
                .filter(|(before, after)| **before != *after)
                .count();
            assert_eq!(changed, received.submission.touched_cells);
            assert!(
                now.iter()
                    .zip(old_cell_revisions)
                    .all(|(&after, before)| after == before || after == frozen.version())
            );
            assert!(
                old.cells.iter().any(|(coord, before)| {
                    cells.contains(coord)
                        && before.as_ref().is_some_and(|before| {
                            let after = demo.render.active_cell(handle, *coord).unwrap();
                            before.rects != after.rects || before.template != after.template
                        })
                }),
                "first growth advanced only stamps, not actual geometry"
            );
            assert_mesh(&demo, SHIP_INDEX, frozen, &cells);
        }
        observe_progress(&demo, SHIP_INDEX, &cells, &mut previous);
        ordinary(&mut demo, Some(&camera));
        observe_progress(&demo, SHIP_INDEX, &cells, &mut previous);
        if let Some(gate) = &held {
            gate.assert_held();
            assert_unchanged(&old, &cpu_vector(&demo, SHIP_INDEX, &cells));
        }
    }
    assert!(
        repeated_block,
        "fixture did not exercise repeated edits to the same block"
    );
    let latest = demo.logic.entities[SHIP_INDEX].model.version();
    assert_eq!(latest, old.revision + 16);

    until("real growth after the last logical edit", || {
        async_tick(&mut demo, SHIP_INDEX, None);
        observe_progress(&demo, SHIP_INDEX, &cells, &mut previous);
        ordinary(&mut demo, Some(&camera));
        observe_progress(&demo, SHIP_INDEX, &cells, &mut previous);
        demo.async_edit_in_flight_revision().is_none() && demo.is_converged()
    });
    assert_eq!(watermark(&demo, SHIP_INDEX), Some(latest));
    assert_mesh(
        &demo,
        SHIP_INDEX,
        &demo.logic.entities[SHIP_INDEX].model,
        &cells,
    );
}

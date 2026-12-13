use super::*;

fn sparse_demo(cell_counts: &[i32]) -> Demo {
    let spec = scene_specs()[0];
    let entities = cell_counts
        .iter()
        .enumerate()
        .map(|(index, &count)| {
            let mut model = VoxelModel::empty();
            let mut edit = model.begin_edit();
            for x in 0..count {
                let origin = IVec3::X * (64 * x);
                edit.fill(origin, origin + IVec3::splat(31), Symbol::new(1, 1))
                    .unwrap();
            }
            edit.publish();
            LogicEntity {
                identity: LogicalEntityId(index as u64 + 1),
                model,
                spec,
                pose: RigidPose::new(DVec3::ZERO, DQuat::IDENTITY).unwrap(),
            }
        })
        .collect();
    let mut demo = Demo::from_world(DemoWorld {
        entities,
        origin: DVec3::ZERO,
        simulation_time: 0.0,
    })
    .unwrap();
    demo.foreground_limits.cells = 1;
    demo
}

fn freeze_first_page(demo: &mut Demo) -> RenderHandle {
    let handle = demo.handles[0];
    demo.start_normal(0, None, None, false).unwrap();
    demo.pump_normal(true).unwrap();
    assert_eq!(demo.frozen_bytes, demo.pending[&handle].frozen_bytes);
    handle
}

fn deferred(demo: &mut Demo) {
    let requests = demo.extract_with_camera(None).unwrap();
    assert!(requests.is_empty());
    demo.update_builds(&requests, None, BuildDeadline::Deferred)
        .unwrap();
}

fn until(demo: &mut Demo, mut step: impl FnMut(&mut Demo) -> bool) {
    let deadline = Instant::now() + Duration::from_secs(30);
    while !step(demo) {
        assert!(Instant::now() < deadline, "{:?}", demo.diagnostics());
        std::thread::yield_now();
    }
}

fn assert_converges(demo: &mut Demo, expected_cells: &[usize]) {
    until(demo, |demo| {
        deferred(demo);
        demo.is_converged()
    });
    assert!(demo.normal_snapshot_wait.is_none());
    assert_eq!(demo.frozen_bytes, 0);
    assert_eq!(demo.building_bytes, 0);
    for (&handle, &count) in demo.handles.iter().zip(expected_cells) {
        let geometry = demo.render.instances.get(handle).unwrap().geometry.unwrap();
        assert_eq!(demo.render.geometry(geometry).unwrap().cells.len(), count);
    }
}

#[test]
fn temporary_admission_shortage_keeps_turn_and_pumps_existing_page() {
    let mut demo = sparse_demo(&[1, 1]);
    let first = freeze_first_page(&mut demo);
    let second = demo.handles[1];
    let held = demo.frozen_bytes;
    demo.frozen_limit = held + 2 * CAPTURE_SCRATCH - 1;
    demo.frame_budget.dispatches = 0;
    for _ in 0..8 {
        deferred(&mut demo);
        let waiting = demo.normal_snapshot_wait.unwrap();
        assert_eq!(waiting.entity, second);
        assert_eq!(waiting.required, 2 * CAPTURE_SCRATCH);
        assert!(demo.normal.is_empty());
        assert_eq!(demo.frozen_bytes, held);
        assert!(demo.budget_blocked.is_none());
    }
    assert!(demo.pending.contains_key(&first));
    demo.frame_budget = FrameBuildBudget::default();
    assert_converges(&mut demo, &[1, 1]);
}

#[test]
fn temporary_worker_shortage_promotes_prefetch_without_losing_cursor_or_turn() {
    let mut demo = sparse_demo(&[2, 1]);
    let first = freeze_first_page(&mut demo);
    let second = demo.handles[1];
    let predecessor = &demo.pending[&first];
    let cursor = predecessor.continuation.clone().unwrap();
    let origin = (predecessor.created_tick, predecessor.created);
    let held = demo.frozen_bytes;
    demo.frozen_limit = held + 2 * CAPTURE_SCRATCH;
    demo.start_normal(0, Some(cursor.clone()), None, true)
        .unwrap();
    assert_eq!(demo.normal[0].reserve, 2 * CAPTURE_SCRATCH);
    until(&mut demo, |demo| {
        demo.pump_normal(false).unwrap();
        demo.normal.is_empty()
    });
    let waiting = demo.normal_snapshot_wait.unwrap();
    assert_eq!(waiting.entity, first);
    assert!((2 * CAPTURE_SCRATCH + 1..=demo.frozen_limit).contains(&waiting.required));
    assert_eq!(demo.frozen_bytes, held);
    assert!(demo.normal_wait[&first].prefetch);
    assert_eq!(demo.normal_wait[&first].origin, origin);
    let retained = demo.normal_wait[&first].cursor.as_ref().unwrap();
    assert_eq!(retained.index_identity(), cursor.index_identity());
    assert_eq!(
        retained.remaining_candidates(),
        cursor.remaining_candidates()
    );

    let trace_len = demo.normal_trace.lock().unwrap().len();
    demo.frame_budget.dispatches = 0;
    for _ in 0..8 {
        deferred(&mut demo);
        assert!(demo.normal.is_empty());
        assert!(demo.prefetch.is_empty());
        assert_eq!(demo.normal_trace.lock().unwrap().len(), trace_len);
        assert_eq!(demo.frozen_bytes, held);
    }
    assert!(demo.normal_wait.contains_key(&second));
    demo.frame_budget = FrameBuildBudget::default();
    until(&mut demo, |demo| {
        deferred(demo);
        !demo.normal.is_empty()
    });
    let next = &demo.normal[0];
    assert_eq!(
        next.entity, first,
        "another demand jumped the parked continuation"
    );
    assert!(!next.prefetch);
    assert_eq!(next.origin, origin);
    assert_eq!(
        next.retry_cursor.as_ref().unwrap().index_identity(),
        cursor.index_identity()
    );
    assert_converges(&mut demo, &[2, 1]);
}

#[test]
fn permanent_snapshot_shortage_reports_hard_limit_at_admission_and_completion() {
    let mut demo = sparse_demo(&[1]);
    demo.frozen_limit = 2 * CAPTURE_SCRATCH - 1;
    assert!(matches!(
        demo.extract_with_camera(None),
        Err(VoxelSceneError::BudgetBlocked(BudgetBlocked {
            kind: BudgetKind::Snapshot,
            required,
            limit,
        })) if required == 2 * CAPTURE_SCRATCH && limit == demo.frozen_limit
    ));
    assert_eq!(demo.frozen_bytes, 0);

    demo.frozen_limit = 2 * CAPTURE_SCRATCH;
    demo.extract_with_camera(None).unwrap();
    assert_eq!(demo.frozen_bytes, demo.frozen_limit);
    let mut failure = None;
    until(&mut demo, |demo| {
        match demo.update_builds(&[], None, BuildDeadline::Deferred) {
            Err(VoxelSceneError::BudgetBlocked(blocked)) => failure = Some(blocked),
            Err(error) => panic!("unexpected capture error: {error:?}"),
            Ok(()) => assert!(!demo.normal.is_empty(), "permanent failure was swallowed"),
        }
        failure.is_some()
    });
    let blocked = failure.unwrap();
    assert_eq!(blocked.kind, BudgetKind::Snapshot);
    assert!(blocked.required > blocked.limit);
    assert_eq!(blocked.limit, demo.frozen_limit);
    assert!(demo.normal.is_empty());
    assert!(demo.pending.is_empty());
    assert_eq!(demo.frozen_bytes, 0);
    assert_eq!(demo.building_bytes, 0);
    assert!(matches!(
        demo.extract_with_camera(None),
        Err(VoxelSceneError::BudgetBlocked(reason)) if reason == blocked
    ));
}

#[test]
fn parked_snapshot_turn_is_cleared_on_cancel_and_config_change() {
    let mut demo = sparse_demo(&[1, 1]);
    freeze_first_page(&mut demo);
    let handle = demo.handles[1];
    demo.frozen_limit = demo.frozen_bytes + 2 * CAPTURE_SCRATCH - 1;
    demo.extract_with_camera(None).unwrap();
    assert_eq!(demo.normal_snapshot_wait.unwrap().entity, handle);
    demo.cancel_normal(handle);
    assert!(demo.normal_snapshot_wait.is_none());
    assert!(!demo.normal_wait.contains_key(&handle));

    demo.extract_with_camera(None).unwrap();
    assert_eq!(demo.normal_snapshot_wait.unwrap().entity, handle);
    demo.render
        .set_build_config(voxel_render::scene::BuildConfig {
            revision: 1,
            ..Default::default()
        })
        .unwrap();
    demo.pump_normal(false).unwrap();
    assert!(demo.normal_snapshot_wait.is_none());
    assert!(!demo.normal_wait.contains_key(&handle));
}

#[test]
fn blocking_build_drains_earlier_pages_before_readmitting_a_snapshot_batch() {
    for explicit_requests in [false, true] {
        let mut demo = sparse_demo(&[1, 1]);
        demo.foreground_limits.cells = 2;
        demo.phase_budget.extraction = Duration::MAX;
        // Either page fits alone, but once one is frozen the other cannot
        // reserve the full per-input upper bound used by compatibility capture.
        demo.frozen_limit = CellBuildInput::frozen_retained_bytes_upper_bound();
        let requests = if explicit_requests {
            let requests = demo.extract().unwrap();
            assert_eq!(requests.len(), 2);
            requests
        } else {
            Vec::new()
        };
        demo.build(&requests).unwrap();
        assert!(demo.is_converged());
        assert_eq!(demo.host_stats.captures, 2);
        assert_converges(&mut demo, &[1, 1]);
    }
}

#[test]
fn blocking_build_reports_a_snapshot_page_that_cannot_fit_alone() {
    let mut demo = sparse_demo(&[1]);
    let page_reserve = CellBuildInput::frozen_retained_bytes_upper_bound();
    demo.frozen_limit = page_reserve - 1;
    assert!(matches!(
        demo.build(&[]),
        Err(VoxelSceneError::BudgetBlocked(BudgetBlocked {
            kind: BudgetKind::Snapshot,
            required,
            limit,
        })) if required == page_reserve && limit == demo.frozen_limit
    ));
    assert!(!demo.is_converged());
    assert_eq!(demo.frozen_bytes, 0);
}

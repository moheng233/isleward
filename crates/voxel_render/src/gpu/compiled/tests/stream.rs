use super::*;
use std::time::Duration;

const EXTRA_PAGES: i32 = 65;
const SOLID: Symbol = Symbol::from_geometry(1, 0);
const MAX_STEPS: usize = 32;

#[test]
fn precise_cross_entity_patches_preserve_geometry_and_atomicity() {
    let gpu = HeadlessContext::create().unwrap();
    let mut scene = GpuScene::new(&gpu.device).unwrap();
    scene.enable_precise_edits().unwrap();
    let (mut a, mut b) = (single_voxel(), single_voxel());
    let at = I3::new(-1, 1, 1);
    let slope = Symbol::from_geometry(2, 3);
    paint(
        &mut a,
        &[(I3::new(18, 1, 1), slope), (at, SOLID), (at + I3::X, SOLID)],
    );
    preparation(&gpu, &mut scene, &inputs(&a, &b, RigidPose::default())).unwrap();
    let initial = scene.stats();
    paint(&mut a, &[(at, Symbol::AIR)]);
    paint(&mut b, &[(I3::splat(1), slope)]);
    scene.workspace.force_capacity_fault = true;
    assert!(preparation(&gpu, &mut scene, &inputs(&a, &b, RigidPose::default())).is_err());
    assert_eq!(initial.geometry_bytes, scene.stats().geometry_bytes);
    scene.workspace.force_capacity_fault = false;
    scene.retry_failed();
    let old = scene.stats();
    preparation(&gpu, &mut scene, &inputs(&a, &b, RigidPose::default())).unwrap();
    assert_eq!(scene.stats().compile_batches - old.compile_batches, 1);
    assert_eq!(scene.stats().compiled_chunks - old.compiled_chunks, 2);
    let mut e = a.begin_edit();
    e.set(I3::splat(1), Symbol::AIR).unwrap();
    let e = e.prepare().unwrap();
    let plan = StreamPlan::for_precise_edit(SHIP, &e);
    let orders = [(SHIP, 30, &plan)];
    assert!(!scheduled(&gpu, &mut scene, &a, &b, orders).unwrap());
    device_wait(&gpu);
    assert!(!scheduled(&gpu, &mut scene, &a, &b, orders).unwrap());
    assert!(scene.awaiting_commit(SHIP));
    assert_eq!(scene.published_revision(SHIP), Some(a.version()));
    assert!(e.try_publish(&mut a));
    assert!(scheduled(&gpu, &mut scene, &a, &b, orders).unwrap());
    let mut full = GpuScene::new(&gpu.device).unwrap();
    preparation(&gpu, &mut full, &inputs(&a, &b, RigidPose::default())).unwrap();
    let counts = |s: SceneStats| (s.pages, s.chunks, s.quads, s.slopes, s.geometry_bytes);
    assert_eq!(counts(scene.stats()), counts(full.stats()));
    paint(&mut a, &[(I3::new(18, 1, 1), Symbol::AIR)]);
    preparation(&gpu, &mut scene, &inputs(&a, &b, RigidPose::default())).unwrap();
    assert_eq!(scene.stats().chunks, 2);
    assert_eq!(scene.stats().compiled_chunks, old.compiled_chunks + 3);
}

#[test]
fn precise_rebuilds_across_skipped_deadlines_and_same_number_branches() {
    let gpu = HeadlessContext::create().unwrap();
    let mut scene = GpuScene::new(&gpu.device).unwrap();
    scene.enable_precise_edits().unwrap();
    let other = VoxelModel::empty();
    let mut m = single_voxel();
    let mut draw = |model: &VoxelModel| {
        preparation(
            &gpu,
            &mut scene,
            &inputs(model, &other, RigidPose::default()),
        )
        .unwrap();
        assert_eq!(scene.published_revision(SHIP), Some(model.version()));
        let s = scene.stats();
        (s.pages, s.chunks, s.quads, s.compiled_chunks)
    };
    assert_eq!(draw(&m), (1, 1, 6, 1));
    let left = I3::new(-129, 1, 1);
    paint(&mut m, &[(left, SOLID)]);
    paint(&mut m, &[(I3::splat(1), Symbol::AIR)]);
    assert_eq!(draw(&m), (1, 1, 6, 2));
    let mut alt = VoxelModel::empty();
    paint(&mut alt, &[(left, SOLID)]);
    paint(&mut alt, &[(left + I3::X, SOLID)]);
    paint(&mut alt, &[(I3::splat(1), SOLID)]);
    assert_eq!(m.version(), alt.version());
    assert_eq!(draw(&alt), (3, 3, 16, 5));
    // Removing a whole negative page must uncover its surviving face neighbour.
    paint(&mut alt, &[(left, Symbol::AIR)]);
    assert_eq!(draw(&alt), (2, 2, 12, 6));
    paint(
        &mut alt,
        &[(left + I3::X, Symbol::AIR), (I3::splat(1), Symbol::AIR)],
    );
    assert_eq!(draw(&alt), (0, 0, 0, 6));
}

fn single_voxel() -> VoxelModel {
    let mut model = VoxelModel::empty();
    paint(&mut model, &[(I3::splat(1), SOLID)]);
    model
}

fn future(m: &mut VoxelModel, pages: i32) -> voxel::model::PreparedEdit {
    let mut edit = m.begin_edit();
    for i in 0..pages {
        edit.set(I3::new(i * 128 + 2, 1, 1), SOLID).unwrap();
    }
    edit.prepare().unwrap()
}

fn scheduled<'a>(
    gpu: &HeadlessContext,
    scene: &mut GpuScene,
    ship: &VoxelModel,
    other: &VoxelModel,
    orders: impl IntoIterator<Item = (LogicalEntityId, u64, &'a StreamPlan)>,
) -> Result<bool, CompiledSceneError> {
    let before = scene.stats();
    let result = scene.prepare_scheduled(
        &gpu.device,
        &gpu.queue,
        &inputs(ship, other, RigidPose::default()),
        (DVec3::ZERO, DMat4::IDENTITY),
        None,
        orders,
    );
    let after = scene.stats();
    assert_eq!(after.compile_waits, before.compile_waits);
    assert!(after.compile_waves - before.compile_waves <= 1);
    result
}

#[test]
fn shared_wave_fault_keeps_both_predecessors_until_explicit_retry() {
    let gpu = HeadlessContext::create().unwrap();
    let mut scene = GpuScene::new(&gpu.device).unwrap();
    let (mut a, mut b) = (single_voxel(), single_voxel());
    preparation(&gpu, &mut scene, &inputs(&a, &b, RigidPose::default())).unwrap();
    let before = scene.stats();
    let (ea, eb) = (future(&mut a, 1), future(&mut b, 1));
    let pa = StreamPlan::for_edit(SHIP, &ea);
    let pb = StreamPlan::for_edit(OTHER, &eb);
    let orders = [(SHIP, 30, &pa), (OTHER, 60, &pb)];
    scene.workspace.force_capacity_fault = true;
    assert!(!scheduled(&gpu, &mut scene, &a, &b, orders).unwrap());
    device_wait(&gpu);
    assert!(scheduled(&gpu, &mut scene, &a, &b, orders).is_err());
    scene.workspace.force_capacity_fault = false;
    assert!(ea.try_publish(&mut a) && eb.try_publish(&mut b));
    assert!(scheduled(&gpu, &mut scene, &a, &b, orders).is_err());
    assert_published(&scene, Some(1), before);
    assert_eq!(scene.published_revision(OTHER), Some(1));
    assert!(!scene.stream_awaiting_commit());
    assert_eq!(scene.stats().stream_waves, 1);
    scene.retry_failed();
    assert!(!scheduled(&gpu, &mut scene, &a, &b, orders).unwrap());
    device_wait(&gpu);
    assert!(scheduled(&gpu, &mut scene, &a, &b, orders).unwrap());
    assert_eq!(scene.draw_revision(SHIP), Some(2));
    assert_eq!(scene.draw_revision(OTHER), Some(2));
    assert_eq!(scene.stats().stream_waves, 2);
}

#[test]
fn cancelling_one_ready_order_does_not_clear_its_neighbor_or_revive_on_return() {
    let gpu = HeadlessContext::create().unwrap();
    let mut scene = GpuScene::new(&gpu.device).unwrap();
    let (mut a, mut b) = (single_voxel(), single_voxel());
    preparation(&gpu, &mut scene, &inputs(&a, &b, RigidPose::default())).unwrap();
    let (ea, eb) = (future(&mut a, 1), future(&mut b, 1));
    let pa = StreamPlan::for_edit(SHIP, &ea);
    let pb = StreamPlan::for_edit(OTHER, &eb);
    let orders = [(SHIP, 30, &pa), (OTHER, 60, &pb)];
    scheduled(&gpu, &mut scene, &a, &b, orders).unwrap();
    device_wait(&gpu);
    scheduled(&gpu, &mut scene, &a, &b, orders).unwrap();
    assert!(scene.awaiting_commit(SHIP) && scene.awaiting_commit(OTHER));
    let bytes = scene.stats().stream_geometry_bytes;
    scheduled(&gpu, &mut scene, &a, &b, [orders[1]]).unwrap();
    assert!(!scene.awaiting_commit(SHIP) && scene.awaiting_commit(OTHER));
    assert_eq!(scene.stats().stream_geometry_bytes * 2, bytes);
    scheduled(&gpu, &mut scene, &a, &b, orders).unwrap();
    assert!(!scene.awaiting_commit(SHIP) && scene.awaiting_commit(OTHER));
    assert_eq!(scene.stats().stream_batches, 3);
    device_wait(&gpu);
    assert!(ea.try_publish(&mut a) && eb.try_publish(&mut b));
    assert!(scheduled(&gpu, &mut scene, &a, &b, orders).unwrap());
    assert_eq!(scene.stats().stream_geometry_bytes, 0);
}

#[test]
fn urgent_arrival_preempts_large_edit_and_commits_before_its_last_wave() {
    let gpu = HeadlessContext::create().unwrap();
    let mut scene = GpuScene::new(&gpu.device).unwrap();
    let (mut a, mut b) = (single_voxel(), single_voxel());
    preparation(&gpu, &mut scene, &inputs(&a, &b, RigidPose::default())).unwrap();
    let long = future(&mut a, 96);
    let short = future(&mut b, 1);
    let pa = StreamPlan::for_edit(SHIP, &long);
    let pb = StreamPlan::for_edit(OTHER, &short);
    let orders = [(SHIP, 60, &pa), (OTHER, 30, &pb)];
    assert!(!scheduled(&gpu, &mut scene, &a, &b, [orders[0]]).unwrap());
    device_wait(&gpu);
    assert!(!scheduled(&gpu, &mut scene, &a, &b, orders).unwrap());
    device_wait(&gpu);
    assert!(!scheduled(&gpu, &mut scene, &a, &b, orders).unwrap());
    assert!(scene.awaiting_commit(OTHER));
    assert!(!scene.awaiting_commit(SHIP));
    assert_eq!(scene.stats().stream_batches, 96);
    assert!(short.try_publish(&mut b));
    assert!(long.try_publish(&mut a)); // deliberately late: one batch not yet dispatched
    device_wait(&gpu);
    assert!(!scheduled(&gpu, &mut scene, &a, &b, orders).unwrap());
    assert_eq!(scene.draw_revision(OTHER), Some(2));
    assert_eq!(scene.draw_revision(SHIP), Some(1));
    device_wait(&gpu);
    assert!(scheduled(&gpu, &mut scene, &a, &b, orders).unwrap());
    assert_eq!(scene.draw_revision(SHIP), Some(2));
    assert_eq!(scene.stats().stream_batches, 97);
    assert_eq!(scene.stats().stream_geometry_bytes, 0);
}

#[test]
fn same_revision_replacement_in_shared_wave_does_not_rebuild_its_neighbor() {
    let gpu = HeadlessContext::create().unwrap();
    let mut scene = GpuScene::new(&gpu.device).unwrap();
    let (mut a, mut b) = (single_voxel(), single_voxel());
    preparation(&gpu, &mut scene, &inputs(&a, &b, RigidPose::default())).unwrap();
    let old = future(&mut a, 1);
    let new = future(&mut a, 2);
    let other = future(&mut b, 1);
    let pa = StreamPlan::for_edit(SHIP, &old);
    let next = StreamPlan::for_edit(SHIP, &new);
    let pb = StreamPlan::for_edit(OTHER, &other);
    let order = (OTHER, 30, &pb);
    assert!(scheduled(&gpu, &mut scene, &a, &b, [order, order]).is_err());
    assert!(!scheduled(&gpu, &mut scene, &a, &b, [(SHIP, 30, &pa), order]).unwrap());
    assert_eq!(scene.stats().stream_waves, 1);
    assert!(other.try_publish(&mut b));
    device_wait(&gpu);
    let orders = [(SHIP, 65, &next), order];
    assert!(!scheduled(&gpu, &mut scene, &a, &b, orders).unwrap());
    assert!(!scene.awaiting_commit(SHIP));
    assert_eq!(scene.draw_revision(OTHER), Some(2));
    device_wait(&gpu);
    assert!(!scheduled(&gpu, &mut scene, &a, &b, orders).unwrap());
    assert!(scene.awaiting_commit(SHIP));
    assert!(new.try_publish(&mut a));
    assert!(scheduled(&gpu, &mut scene, &a, &b, orders).unwrap());
    assert_eq!(scene.stats().stream_batches, 4);
    assert_eq!(scene.stats().pages, 3);
    assert_eq!(scene.stats().stream_geometry_bytes, 0);
}

#[test]
fn staged_edit_holds_until_exact_cpu_commit_then_merges_without_recompile() {
    let gpu = HeadlessContext::create().unwrap();
    let mut scene = GpuScene::new(&gpu.device).unwrap();
    let mut ship = single_voxel();
    paint(&mut ship, &[(I3::new(260, 3, 3), SOLID)]);
    let other = single_voxel();
    preparation(
        &gpu,
        &mut scene,
        &inputs(&ship, &other, RigidPose::default()),
    )
    .unwrap();
    let before = scene.stats();
    let mut write = ship.begin_edit();
    write.set(I3::new(2, 1, 1), SOLID).unwrap();
    let prepared = write.prepare().unwrap();
    let plan = StreamPlan::for_edit(SHIP, &prepared);
    for _ in 0..4 {
        assert!(!background_step(&gpu, &mut scene, &ship, &other, &plan).unwrap());
        assert_published(&scene, Some(ship.version()), before);
        device_wait(&gpu);
    }
    assert!(scene.stream_awaiting_commit());
    assert!(scene.stats().stream_geometry_bytes > 0);
    assert_eq!(scene.stats().stream_chunks, 1);
    let waves = scene.stats().compile_waves;
    assert!(prepared.try_publish(&mut ship));
    assert!(background_step(&gpu, &mut scene, &ship, &other, &plan).unwrap());
    assert!(!scene.stream_awaiting_commit());
    assert_eq!(scene.stats().compile_waves, waves);
    assert_eq!(scene.stats().pages, before.pages);
    assert_eq!(scene.stats().revision, before.revision + 1);
    assert_eq!(scene.draw_revision(SHIP), Some(ship.version()));
    assert_eq!(scene.stats().stream_geometry_bytes, 0);
    assert!(step(&gpu, &mut scene, &ship, &other, &plan).unwrap());
    assert_eq!(scene.stats().revision, before.revision + 1);
}

#[test]
fn completed_cancelled_stream_does_not_force_the_next_edit_to_wait() {
    let gpu = HeadlessContext::create().unwrap();
    let mut scene = GpuScene::new(&gpu.device).unwrap();
    let (mut ship, mut other) = (single_voxel(), single_voxel());
    let pose = RigidPose::default();
    preparation(&gpu, &mut scene, &inputs(&ship, &other, pose)).unwrap();

    let mut edit = ship.begin_edit();
    edit.set(I3::splat(4), SOLID).unwrap();
    let plan = StreamPlan::for_edit(SHIP, &edit.prepare().unwrap());
    assert!(!background_step(&gpu, &mut scene, &ship, &other, &plan).unwrap());
    device_wait(&gpu);
    assert!(!background_step(&gpu, &mut scene, &ship, &other, &plan).unwrap());
    assert!(scene.awaiting_commit(SHIP));
    preparation(&gpu, &mut scene, &inputs(&ship, &other, pose)).unwrap();
    assert!(!scene.awaiting_commit(SHIP));
    device_wait(&gpu);

    let before = scene.stats();
    paint(&mut other, &[(I3::splat(4), SOLID)]);
    scene
        .prepare_gated(
            &gpu.device,
            &gpu.queue,
            &inputs(&ship, &other, pose),
            DVec3::ZERO,
            DMat4::IDENTITY,
            None,
        )
        .unwrap();
    let after = scene.stats();
    assert_eq!(after.gate_fallback, None);
    assert_eq!(after.gate_submitted, before.gate_submitted + 1);
    assert_eq!(after.compile_waits, before.compile_waits);
    assert_eq!(scene.draw_revision(OTHER), Some(other.version()));
    scene.finish_edits(&gpu.queue).unwrap();
    assert_eq!(scene.published_revision(OTHER), Some(other.version()));
    assert_eq!(scene.published_revision(SHIP), Some(ship.version()));
}

#[test]
fn staged_edit_cancel_rejects_sibling_and_late_removal_keeps_unmodified_pages() {
    let gpu = HeadlessContext::create().unwrap();
    let mut scene = GpuScene::new(&gpu.device).unwrap();
    let mut ship = single_voxel();
    let other = single_voxel();
    preparation(
        &gpu,
        &mut scene,
        &inputs(&ship, &other, RigidPose::default()),
    )
    .unwrap();
    let mut write = ship.begin_edit();
    write.set(I3::new(130, 2, 3), SOLID).unwrap();
    let abandoned = write.prepare().unwrap();
    let stale = StreamPlan::for_edit(SHIP, &abandoned);
    assert!(!step(&gpu, &mut scene, &ship, &other, &stale).unwrap());
    drop(abandoned);
    preparation(
        &gpu,
        &mut scene,
        &inputs(&ship, &other, RigidPose::default()),
    )
    .unwrap();
    assert!(!scene.stream_awaiting_commit());
    let mut write = ship.begin_edit();
    write.set(I3::splat(1), Symbol::AIR).unwrap();
    write.set(I3::new(260, 3, 3), SOLID).unwrap();
    let prepared = write.prepare().unwrap();
    let plan = StreamPlan::for_edit(SHIP, &prepared);
    let old = ship.version();
    assert!(prepared.try_publish(&mut ship));
    assert!(step(&gpu, &mut scene, &ship, &other, &stale).is_err());
    assert!(!background_step(&gpu, &mut scene, &ship, &other, &plan).unwrap());
    assert_eq!(scene.draw_revision(SHIP), Some(old));
    finish_stream(&gpu, &mut scene, &ship, &other, &plan, |s| {
        assert_eq!(s.draw_revision(SHIP), Some(old))
    });
    assert_eq!(scene.stats().pages, 2);
    assert_eq!(scene.draw_revision(SHIP), Some(ship.version()));
    assert_eq!(scene.stats().stream_geometry_bytes, 0);
}

fn add_sparse_pages(model: &mut VoxelModel) {
    // 一页一个孤立 Chunk8，65 批超过两个 32 批满波。
    let cells: Vec<_> = (1..=EXTRA_PAGES)
        .map(|page| (I3::new(128 * page + 1, 1, 1), SOLID))
        .collect();
    paint(model, &cells);
}

fn step(
    gpu: &HeadlessContext,
    scene: &mut GpuScene,
    ship: &VoxelModel,
    other: &VoxelModel,
    plan: &StreamPlan,
) -> Result<bool, CompiledSceneError> {
    scene.prepare_streaming(
        &gpu.device,
        &gpu.queue,
        &inputs(ship, other, RigidPose::default()),
        DVec3::ZERO,
        DMat4::IDENTITY,
        (SHIP, plan),
    )
}

#[track_caller]
fn background_step(
    gpu: &HeadlessContext,
    scene: &mut GpuScene,
    ship: &VoxelModel,
    other: &VoxelModel,
    plan: &StreamPlan,
) -> Result<bool, CompiledSceneError> {
    let before = scene.stats();
    let result = step(gpu, scene, ship, other, plan);
    let after = scene.stats();
    assert!(after.compile_waves - before.compile_waves <= 1, "{after:?}");
    assert_eq!(after.compile_waits, before.compile_waits);
    result
}

fn device_wait(gpu: &HeadlessContext) {
    gpu.device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(Duration::from_secs(5)),
        })
        .expect("stream test GPU progress");
}

#[track_caller]
fn finish_stream(
    gpu: &HeadlessContext,
    scene: &mut GpuScene,
    ship: &VoxelModel,
    other: &VoxelModel,
    plan: &StreamPlan,
    check_pending: impl Fn(&GpuScene),
) {
    for _ in 0..MAX_STEPS {
        device_wait(gpu);
        if background_step(gpu, scene, ship, other, plan).unwrap() {
            return;
        }
        check_pending(scene);
    }
    panic!("stream did not publish: {:?}", scene.stats());
}

#[track_caller]
fn assert_published(scene: &GpuScene, ship_revision: Option<u64>, expected: SceneStats) {
    let actual = scene.stats();
    assert_eq!(scene.published_revision(SHIP), ship_revision);
    assert_eq!(
        (
            actual.revision,
            actual.pages,
            actual.quads,
            actual.geometry_bytes
        ),
        (
            expected.revision,
            expected.pages,
            expected.quads,
            expected.geometry_bytes
        ),
    );
}

#[test]
fn single_slot_edits_do_not_discard_ready_waves() {
    let gpu = HeadlessContext::create().unwrap();
    let mut scene =
        GpuScene::with_input_mode_and_wave_depth(&gpu.device, InputMode::Packed, 1).unwrap();
    let mut ship = single_voxel();
    add_sparse_pages(&mut ship);
    let mut other = single_voxel();
    let plan = StreamPlan::new(&ship);
    assert!(!step(&gpu, &mut scene, &ship, &other, &plan).unwrap());
    for i in 1..=3 {
        device_wait(&gpu);
        paint(&mut other, &[(I3::new(2 * i, 3, 7), SOLID)]);
        assert_eq!(
            step(&gpu, &mut scene, &ship, &other, &plan).unwrap(),
            i == 3
        );
        assert_eq!(scene.published_revision(OTHER), Some(other.version()));
    }
    assert_eq!(scene.stats().peak_compile_waves_in_flight, 1);
    assert_eq!(scene.stats().stream_waves, 3);
    assert_eq!(
        (scene.stats().stream_batches, scene.stats().stream_chunks),
        (66, 66)
    );
}

#[test]
fn foreground_reclaims_unpublished_geometry_before_exceeding_budget() {
    let gpu = HeadlessContext::create().unwrap();
    let mut scene = GpuScene::new(&gpu.device).unwrap();
    let mut ship = single_voxel();
    let mut other = single_voxel();
    preparation(
        &gpu,
        &mut scene,
        &inputs(&ship, &other, RigidPose::default()),
    )
    .unwrap();
    let old = ship.version();
    add_sparse_pages(&mut ship);
    let plan = StreamPlan::new(&ship);
    assert!(!step(&gpu, &mut scene, &ship, &other, &plan).unwrap());
    device_wait(&gpu);
    assert!(!step(&gpu, &mut scene, &ship, &other, &plan).unwrap());
    let partial = scene.stats();
    assert!(partial.stream_geometry_bytes > 0);
    scene.geometry_budget = partial.geometry_bytes + partial.stream_geometry_bytes;
    paint(&mut other, &[(I3::new(4, 3, 7), SOLID)]);
    assert!(!step(&gpu, &mut scene, &ship, &other, &plan).unwrap());
    assert_eq!(scene.published_revision(OTHER), Some(other.version()));
    assert_eq!(scene.published_revision(SHIP), Some(old));
    assert_eq!(scene.stats().stream_geometry_bytes, 0);
    assert!(scene.stats().peak_geometry_bytes <= scene.geometry_budget);
    scene.geometry_budget = GEOMETRY_BUDGET;
    finish_stream(&gpu, &mut scene, &ship, &other, &plan, |_| {});
    assert_eq!(scene.published_revision(SHIP), Some(ship.version()));
}

#[test]
fn multi_wave_stream_keeps_old_directory_and_publishes_foreground_edit() {
    let gpu = HeadlessContext::create().expect("GPU compiled-scene device");
    let mut scene = GpuScene::new(&gpu.device).unwrap();
    let old_ship = single_voxel();
    let mut other = single_voxel();
    let pose = RigidPose::default();
    preparation(&gpu, &mut scene, &inputs(&old_ship, &other, pose)).unwrap();
    let cold = scene.stats();

    let mut ship = old_ship.clone();
    add_sparse_pages(&mut ship);
    let plan = StreamPlan::new(&ship);
    assert!(!background_step(&gpu, &mut scene, &ship, &other, &plan).unwrap());
    assert_published(&scene, Some(old_ship.version()), cold);

    paint(&mut other, &[(I3::new(4, 3, 7), SOLID)]);
    let before_edit = scene.stats();
    // 至少要发三波，第二帧即使设备很快也还不能换出旧目录。
    assert!(!step(&gpu, &mut scene, &ship, &other, &plan).unwrap());
    let edited = scene.stats();
    assert!((1..=2).contains(&(edited.compile_waves - before_edit.compile_waves)));
    assert_eq!(scene.published_revision(SHIP), Some(old_ship.version()));
    assert_eq!(scene.published_revision(OTHER), Some(other.version()));
    assert_eq!(
        (edited.revision, edited.pages, edited.quads),
        (cold.revision + 1, 2, 18)
    );

    finish_stream(&gpu, &mut scene, &ship, &other, &plan, |scene| {
        assert_published(scene, Some(old_ship.version()), edited);
    });
    let finished = scene.stats();
    assert_eq!(scene.published_revision(SHIP), Some(ship.version()));
    assert_eq!(scene.published_revision(OTHER), Some(other.version()));
    assert_eq!(finished.revision, edited.revision + 1);
    assert_eq!(
        (finished.pages, finished.chunks, finished.quads),
        (67, 67, 408)
    );
    assert_eq!(finished.compile_waves - cold.compile_waves, 4);
    assert_eq!(finished.compile_waits, edited.compile_waits);
}

#[test]
fn streaming_rejects_wrong_source_and_cancels_on_replacement_or_removal() {
    let gpu = HeadlessContext::create().expect("GPU compiled-scene device");
    let mut scene = GpuScene::new(&gpu.device).unwrap();
    let old_ship = single_voxel();
    let other = single_voxel();
    let pose = RigidPose::default();
    preparation(&gpu, &mut scene, &inputs(&old_ship, &other, pose)).unwrap();
    let cold = scene.stats();

    let mut ship = old_ship.clone();
    add_sparse_pages(&mut ship);
    let plan = StreamPlan::new(&ship);
    let mut replacement = old_ship.clone();
    paint(&mut replacement, &[(I3::new(129, 1, 1), SOLID)]);
    assert_eq!(replacement.version(), ship.version(), "同版本号的独立快照");
    let mut rejected_other = other.clone();
    paint(&mut rejected_other, &[(I3::new(4, 3, 7), SOLID)]);
    assert!(step(&gpu, &mut scene, &replacement, &rejected_other, &plan).is_err());
    assert_published(&scene, Some(old_ship.version()), cold);
    assert_eq!(scene.published_revision(OTHER), Some(other.version()));
    assert_eq!(scene.stats().compile_waves, cold.compile_waves);

    assert!(!background_step(&gpu, &mut scene, &ship, &other, &plan).unwrap());
    assert_eq!(scene.stats().compile_waves, cold.compile_waves + 1);
    let replacement_plan = StreamPlan::new(&replacement);
    assert!(!background_step(&gpu, &mut scene, &replacement, &other, &replacement_plan).unwrap());
    assert_published(&scene, Some(old_ship.version()), cold);
    finish_stream(
        &gpu,
        &mut scene,
        &replacement,
        &other,
        &replacement_plan,
        |scene| {
            assert_published(scene, Some(old_ship.version()), cold);
        },
    );
    assert_eq!(scene.published_revision(SHIP), Some(replacement.version()));
    assert_eq!((scene.stats().pages, scene.stats().quads), (3, 18));

    // 普通 prepare 要丢弃已提交的候选；再次添加同一快照应重新编译全部三波。
    let mut ship = replacement.clone();
    add_sparse_pages(&mut ship);
    let plan = StreamPlan::new(&ship);
    let waves = scene.stats().compile_waves;
    assert!(!background_step(&gpu, &mut scene, &ship, &other, &plan).unwrap());
    assert_eq!(scene.stats().compile_waves, waves + 1);
    let entities = inputs(&ship, &other, pose);
    preparation(&gpu, &mut scene, &entities[1..]).unwrap();
    let removed = scene.stats();
    assert_eq!(scene.published_revision(SHIP), None);
    assert_eq!(scene.published_revision(OTHER), Some(other.version()));
    assert_eq!((removed.entities, removed.pages, removed.quads), (1, 1, 6));

    finish_stream(&gpu, &mut scene, &ship, &other, &plan, |scene| {
        assert_published(scene, None, removed);
    });
    assert_eq!(scene.published_revision(SHIP), Some(ship.version()));
    assert_eq!(scene.stats().compile_waves - removed.compile_waves, 3);
}

#[test]
fn streaming_gpu_fault_rolls_back_and_requires_explicit_retry() {
    let gpu = HeadlessContext::create().expect("GPU compiled-scene device");
    let mut scene = GpuScene::new(&gpu.device).unwrap();
    let old_ship = single_voxel();
    let mut other = single_voxel();
    preparation(
        &gpu,
        &mut scene,
        &inputs(&old_ship, &other, RigidPose::default()),
    )
    .unwrap();
    let cold = scene.stats();
    let mut ship = old_ship.clone();
    add_sparse_pages(&mut ship);
    let plan = StreamPlan::new(&ship);

    assert!(!background_step(&gpu, &mut scene, &ship, &other, &plan).unwrap());
    assert_eq!(scene.stats().compile_waves, cold.compile_waves + 1);
    // 首波正常；在后续波的实际 GPU 写出中触发容量故障。
    scene.workspace.force_capacity_fault = true;
    let error = (0..MAX_STEPS)
        .find_map(|_| {
            device_wait(&gpu);
            let result = background_step(&gpu, &mut scene, &ship, &other, &plan);
            assert_published(&scene, Some(old_ship.version()), cold);
            assert_ne!(result, Ok(true), "故障候选不能发布");
            result.err()
        })
        .expect("later stream wave should report a GPU fault");
    let failed = scene.stats();
    assert_eq!(failed.last_gpu_faults, CAPACITY_FAULT);
    assert_eq!(failed.faults, cold.faults + 1);
    assert_eq!(failed.compact_waves, cold.compact_waves + 1);

    scene.workspace.force_capacity_fault = false;
    assert_eq!(
        background_step(&gpu, &mut scene, &ship, &other, &plan),
        Err(error.clone())
    );
    assert_eq!(scene.stats().compile_waves, failed.compile_waves);
    assert_eq!(scene.stats().faults, failed.faults);
    assert_published(&scene, Some(old_ship.version()), cold);

    paint(&mut other, &[(I3::new(4, 3, 7), SOLID)]);
    assert_eq!(step(&gpu, &mut scene, &ship, &other, &plan), Err(error));
    let edited = scene.stats();
    assert_eq!(scene.published_revision(SHIP), Some(old_ship.version()));
    assert_eq!(scene.published_revision(OTHER), Some(other.version()));
    assert_eq!((edited.revision, edited.quads), (cold.revision + 1, 18));
    assert_eq!(edited.compile_waves, failed.compile_waves + 1);
    assert_eq!(edited.faults, failed.faults);

    scene.retry_failed();
    finish_stream(&gpu, &mut scene, &ship, &other, &plan, |scene| {
        assert_published(scene, Some(old_ship.version()), edited);
    });
    assert_eq!(scene.published_revision(SHIP), Some(ship.version()));
    assert_eq!(scene.stats().compile_waves - edited.compile_waves, 3);
    assert_eq!(scene.stats().revision, edited.revision + 1);
    assert_eq!(scene.stats().faults, failed.faults);
}

use super::*;
use std::time::Duration;

const EXTRA_PAGES: i32 = 65;
const SOLID: Symbol = Symbol::new(1, 0);
const MAX_STEPS: usize = 32;

fn single_voxel() -> VoxelModel {
    let mut model = VoxelModel::empty();
    paint(&mut model, &[(I3::splat(1), SOLID)]);
    model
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

use super::*;
use crate::gpu::{scene_shared::mesh::CAPACITY_FAULT, test_support::headless::HeadlessContext};
use glam::DQuat;
use voxel::{I3, Symbol};

mod stream;

const SHIP: LogicalEntityId = LogicalEntityId(1);
const OTHER: LogicalEntityId = LogicalEntityId(2);

fn preparation(
    gpu: &HeadlessContext,
    scene: &mut GpuScene,
    entities: &[SceneEntity<'_>],
) -> Result<(), CompiledSceneError> {
    scene.prepare(
        &gpu.device,
        &gpu.queue,
        entities,
        DVec3::ZERO,
        DMat4::IDENTITY,
    )
}

fn paint(model: &mut VoxelModel, cells: &[(I3, Symbol)]) {
    let mut edit = model.begin_edit();
    for &(at, symbol) in cells {
        edit.set(at, symbol).unwrap();
    }
    edit.publish();
}

#[test]
fn glass_compilation_preserves_touching_solids_and_culls_matching_half_faces_across_pages() {
    use crate::gpu::material::Surface;
    use render_view::GeometryPass;
    use voxel::Shape;

    let gpu = HeadlessContext::create().unwrap();
    let glass = [0, 255].map(|slot| Material {
        slot,
        color: [0.2, 0.5, 0.7],
        surface: Surface::Glass,
    });
    let mut scene = GpuScene::with_materials(&gpu.device, &gpu.queue, &glass).unwrap();
    let mut model = VoxelModel::empty();
    let mut pair = |left: Symbol, right: Symbol, visible: bool| {
        paint(&mut model, &[(I3::NEG_Y, left), (I3::ZERO, right)]);
        preparation(
            &gpu,
            &mut scene,
            &[SceneEntity {
                id: SHIP,
                model: &model,
                pose: RigidPose::default(),
            }],
        )
        .unwrap();
        assert_eq!(scene.has_transparency(), visible);
        let stats = scene.stats();
        (stats.quads, stats.slopes)
    };
    let wall = Symbol::cube(91);
    let ramp = |shape: Shape, slot| Symbol::from_geometry(shape.as_u8(), slot);
    assert_eq!(pair(wall, wall, false), (10, 0));
    for m in glass {
        let pane = Symbol::cube(m.slot);
        assert_eq!(pair(wall, pane, true), (11, 0));
        assert_eq!(pair(pane, pane, true), (10, 0));
        let slope = ramp(Shape::RampUpXPos, m.slot);
        let mirror = ramp(Shape::RampUpXNeg, m.slot);
        assert_eq!(pair(pane, slope, true), (7, 4));
        assert_eq!(pair(slope, pane, true), (7, 4));
        assert_eq!(pair(slope, slope, true), (4, 6));
        assert_eq!(pair(slope, mirror, true), (4, 8));
        assert_eq!(pair(wall, wall, false), (10, 0));
    }
}

fn inputs<'a>(
    ship: &'a VoxelModel,
    other: &'a VoxelModel,
    pose: RigidPose,
) -> [SceneEntity<'a>; 2] {
    [
        SceneEntity {
            id: SHIP,
            model: ship,
            pose,
        },
        SceneEntity {
            id: OTHER,
            model: other,
            pose: RigidPose::default(),
        },
    ]
}

#[test]
fn cold_motion_cross_page_edit_rollback_and_removal() {
    let gpu = HeadlessContext::create().expect("GPU compiled-scene device");
    let mut scene = GpuScene::new(&gpu.device).unwrap();
    preparation(&gpu, &mut scene, &[]).unwrap();
    assert_eq!(scene.stats(), SceneStats::default());
    let mut ship = VoxelModel::empty();
    let mut other = VoxelModel::empty();
    let left = I3::new(127, 1, 1);
    let right = I3::new(128, 1, 1);
    let distant = I3::new(512, 1, 1);
    let full = Symbol::from_geometry(1, 0);
    paint(&mut ship, &[(left, full), (right, full), (distant, full)]);
    paint(&mut other, &[(I3::ZERO, full)]);
    let pose = RigidPose::default();
    preparation(&gpu, &mut scene, &inputs(&ship, &other, pose)).unwrap();
    let cold = scene.stats();
    assert_eq!((cold.entities, cold.pages, cold.chunks), (2, 4, 4));
    assert_eq!(
        (cold.quads, cold.slopes, cold.geometry_bytes),
        (22, 0, 22 * 16)
    );
    assert_eq!(cold.compile_waves, 1);
    assert_eq!(
        (cold.compile_batches, cold.compiled_chunks, cold.dispatches),
        (4, 4, 20)
    );
    assert_eq!(cold.gather_dispatches, 4);
    assert_eq!(cold.packed_payload_bytes, 6 * 32 * 4);
    assert_eq!(cold.input_bytes, 4 * ((260 + 64) * 4 + 16) + 6 * 32 * 4);
    assert_eq!(scene.published_revision(SHIP), Some(ship.version()));

    let moved = RigidPose::new(DVec3::new(0.25, -0.5, 0.0), DQuat::from_rotation_z(0.2)).unwrap();
    preparation(&gpu, &mut scene, &inputs(&ship, &other, moved)).unwrap();
    assert_eq!(scene.stats(), cold, "纯运动不能编译、读回或更换几何");

    let prior = ship.clone();
    paint(&mut ship, &[(left, Symbol::from_geometry(1, 93))]);
    scene.geometry_budget = cold.geometry_bytes + 9 * 16;
    let error = preparation(&gpu, &mut scene, &inputs(&ship, &other, pose)).unwrap_err();
    assert!(error.to_string().contains("geometry budget"));
    let failed = scene.stats();
    assert_eq!(scene.published_revision(SHIP), Some(prior.version()));
    assert_eq!(
        (failed.revision, failed.geometry_bytes, failed.quads),
        (cold.revision, cold.geometry_bytes, cold.quads)
    );
    assert_eq!(failed.compile_batches - cold.compile_batches, 1);
    assert_eq!(failed.compiled_chunks - cold.compiled_chunks, 2);
    assert_eq!(failed.compile_waves - cold.compile_waves, 1);
    assert_eq!(failed.faults, 1);

    // 失败后即使继续移动，同一快照也不会不断分配和等待。
    assert_eq!(
        preparation(&gpu, &mut scene, &inputs(&ship, &other, moved)),
        Err(error)
    );
    assert_eq!(scene.stats(), failed);
    scene.geometry_budget = GEOMETRY_BUDGET;
    scene.retry_failed();
    preparation(&gpu, &mut scene, &inputs(&ship, &other, moved)).unwrap();
    let edited = scene.stats();
    assert_eq!(edited.compile_batches - failed.compile_batches, 1);
    assert_eq!(edited.revision, cold.revision + 1);
    assert_eq!(scene.published_revision(SHIP), Some(ship.version()));
    assert_eq!(scene.published_revision(OTHER), Some(other.version()));
    assert!(preparation(&gpu, &mut scene, &inputs(&prior, &other, moved)).is_err());
    assert_eq!(scene.published_revision(SHIP), Some(ship.version()));

    paint(&mut ship, &[(left, Symbol::AIR)]);
    preparation(&gpu, &mut scene, &inputs(&ship, &other, pose)).unwrap();
    let removed = scene.stats();
    assert_eq!((removed.pages, removed.chunks, removed.quads), (3, 3, 18));
    assert_eq!(removed.compile_batches - edited.compile_batches, 1);

    let gbuffer = GBuffer::new(&gpu.device, 16, 16);
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    scene.draw(&mut encoder, &gbuffer);
    scene.set_wireframe(true);
    scene.draw(&mut encoder, &gbuffer);
    let index = gpu.submit([encoder.finish()]);
    gpu.device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(index),
            timeout: Some(std::time::Duration::from_secs(5)),
        })
        .unwrap();

    preparation(&gpu, &mut scene, &[]).unwrap();
    let empty = scene.stats();
    assert_eq!(
        (
            empty.entities,
            empty.pages,
            empty.chunks,
            empty.geometry_bytes
        ),
        (0, 0, 0, 0)
    );
    assert_eq!(empty.compile_batches, removed.compile_batches);
    assert_eq!(empty.compile_waves, removed.compile_waves);
    assert_eq!(scene.published_revision(SHIP), None);
}

#[test]
fn same_number_different_snapshot_does_not_alias_geometry() {
    let gpu = HeadlessContext::create().expect("GPU compiled-scene device");
    let mut scene = GpuScene::new(&gpu.device).unwrap();
    let mut first = VoxelModel::empty();
    let mut second = VoxelModel::empty();
    let empty = VoxelModel::empty();
    let full = Symbol::from_geometry(1, 1);
    paint(&mut first, &[(I3::ZERO, full)]);
    paint(&mut second, &[(I3::X * 512, full), (I3::X * 1024, full)]);
    assert_eq!(first.version(), second.version());
    preparation(
        &gpu,
        &mut scene,
        &inputs(&first, &empty, RigidPose::default()),
    )
    .unwrap();
    assert_eq!(scene.stats().chunks, 1);
    assert_eq!(scene.published_revision(OTHER), Some(0));
    preparation(
        &gpu,
        &mut scene,
        &inputs(&second, &empty, RigidPose::default()),
    )
    .unwrap();
    assert_eq!(scene.stats().chunks, 2);
    assert_eq!(scene.stats().compile_batches, 3);
}

#[test]
fn gpu_compiler_fault_preserves_published_geometry() {
    let gpu = HeadlessContext::create().expect("GPU compiled-scene device");
    let mut scene = GpuScene::new(&gpu.device).unwrap();
    let mut ship = VoxelModel::empty();
    let empty = VoxelModel::empty();
    let full = Symbol::from_geometry(1, 1);
    let pose = RigidPose::default();
    paint(&mut ship, &[(I3::ZERO, full)]);
    preparation(&gpu, &mut scene, &inputs(&ship, &empty, pose)).unwrap();
    let version = ship.version();
    let cold = scene.stats();

    paint(&mut ship, &[(I3::new(2, 3, 7), full)]);
    let edited = inputs(&ship, &empty, pose);
    scene.workspace.force_capacity_fault = true;
    let error = preparation(&gpu, &mut scene, &edited).unwrap_err();
    assert!(error.to_string().contains("compiler fault 0x1"));
    let failed = scene.stats();
    assert_eq!(failed.last_gpu_faults, CAPACITY_FAULT);
    assert_eq!(failed.faults, cold.faults + 1);
    assert_eq!(failed.output, cold.output);
    assert_eq!(scene.published_revision(SHIP), Some(version));
    assert_eq!(failed.revision, cold.revision);
    assert_eq!(failed.geometry_bytes, cold.geometry_bytes);
    assert_eq!(failed.quads, cold.quads);
    assert_eq!(failed.compile_waves, cold.compile_waves + 1);
    assert_eq!(failed.compile_batches, cold.compile_batches + 1);
    assert_eq!(failed.compiled_chunks, cold.compiled_chunks + 1);
    assert_eq!(failed.gather_dispatches, cold.gather_dispatches + 1);
    assert_eq!(failed.dispatches, cold.dispatches + 4);

    scene.workspace.force_capacity_fault = false;
    assert_eq!(preparation(&gpu, &mut scene, &edited), Err(error));
    assert_eq!(scene.stats(), failed);
    scene.retry_failed();
    preparation(&gpu, &mut scene, &edited).unwrap();
    assert_eq!(scene.stats().revision, cold.revision + 1);
    assert_eq!(scene.published_revision(SHIP), Some(ship.version()));
}

#[track_caller]
fn assert_compile_peak(stats: SceneStats, waves: u64) {
    assert_eq!(stats.last_compile_peak_waves_in_flight, waves, "{stats:?}");
    assert_eq!(stats.peak_compile_waves_in_flight, waves, "{stats:?}");
    assert!(stats.last_compile_peak_work_bytes > 0);
    assert!(stats.last_compile_peak_work_bytes <= stats.peak_work_bytes);
    assert!(stats.peak_work_bytes < (128 << 20), "{stats:?}");
}

#[test]
fn gpu_overlapping_compile_waves_roll_back_and_retry_later_wave() {
    let gpu = &HeadlessContext::create().expect("GPU compiled-scene device");
    let mut scene = GpuScene::new(&gpu.device).unwrap();
    let mut ship = VoxelModel::empty();
    let mut other = VoxelModel::empty();
    let left = I3::new(127, 1, 1);
    let right = I3::new(128, 1, 1);
    let full = Symbol::from_geometry(1, 0);
    let pose = RigidPose::default();
    paint(&mut ship, &[(left, full), (right, full)]);
    paint(&mut other, &[(I3::splat(1), full)]);
    preparation(gpu, &mut scene, &inputs(&ship, &other, pose)).unwrap();
    let cold = scene.stats();
    let old_ship = ship.version();
    let old_other = other.version();
    assert_eq!((cold.pages, cold.chunks, cold.quads), (3, 3, 16));
    assert_compile_peak(cold, 1);

    // 跳过一个权威版本使 SHIP 冷建；第三波保留 OTHER 的精确补丁。
    let sparse: Vec<_> = (2..66)
        .map(|page| (I3::new(128 * page + 1, 1, 1), full))
        .collect();
    paint(&mut ship, &sparse[..32]);
    paint(&mut ship, &sparse[32..]);
    paint(&mut other, &[(I3::new(4, 3, 7), full)]);
    let cube_bytes = 6 * draw::RECORD_BYTES;
    scene.geometry_budget = cold.geometry_bytes + 32 * cube_bytes - 2 * draw::RECORD_BYTES;
    let edited = inputs(&ship, &other, pose);
    let error = preparation(gpu, &mut scene, &edited).unwrap_err();
    assert!(error.to_string().contains("geometry budget"), "{error}");
    let failed = scene.stats();
    // 深度 2 消费 A 后补交 C，随后才在 FIFO 队首审批 B；无需猜测 GPU 是否已完成 C。
    assert_eq!(failed.compile_waves - cold.compile_waves, 3);
    assert_eq!(failed.compile_batches - cold.compile_batches, 67);
    assert_eq!(failed.compiled_chunks - cold.compiled_chunks, 67);
    assert_eq!(failed.compact_waves - cold.compact_waves, 1);
    // 首波通过校验即计入累计输出，拒绝波和只提交未消费的波不计入。
    assert_eq!(failed.output.batches - cold.output.batches, 32);
    assert_eq!(failed.output.quads - cold.output.quads, 32 * 6 - 2);
    assert_eq!(failed.output.slopes, cold.output.slopes);
    assert_eq!(failed.peak_geometry_bytes, scene.geometry_budget);
    assert_compile_peak(failed, 2);
    assert_eq!(failed.faults, cold.faults + 1);
    assert_eq!(failed.revision, cold.revision);
    assert_eq!(failed.geometry_bytes, cold.geometry_bytes);
    assert_eq!(failed.quads, cold.quads);
    assert_eq!(scene.published_revision(SHIP), Some(old_ship));
    assert_eq!(scene.published_revision(OTHER), Some(old_other));
    let ship_pages = &scene.entities[&SHIP.0].pages;
    assert_eq!(ship_pages.len(), 2, "不能发布首波页");
    assert!(
        ship_pages
            .values()
            .all(|page| page.quads == 5 && page.batches.len() == 1)
    );
    let other_page = &scene.entities[&OTHER.0].pages[&[0; 3]];
    assert_eq!((other_page.quads, other_page.batches.len()), (6, 1));

    // 即使预算恢复、姿态改变，也必须命中同快照的失败缓存。下一次构建没有
    // 外部 GPU 等待，并且预算只容纳旧版和一份候选，不容纳失败波的残留记录。
    let ship_records = sparse.len() as u64 * cube_bytes + 10 * draw::RECORD_BYTES;
    let other_patch_records = 2 * cube_bytes;
    scene.geometry_budget = cold.geometry_bytes + ship_records + 2 * other_patch_records;
    let moved = RigidPose::new(DVec3::new(1.0, 0.0, 0.0), DQuat::from_rotation_z(0.2)).unwrap();
    let edited = inputs(&ship, &other, moved);
    assert_eq!(preparation(gpu, &mut scene, &edited), Err(error));
    assert_eq!(scene.stats(), failed);
    scene.retry_failed();
    assert_eq!(scene.stats(), failed);
    preparation(gpu, &mut scene, &edited).unwrap();
    let retried = scene.stats();
    assert_eq!(retried.compile_waves - failed.compile_waves, 3);
    assert_eq!(retried.compile_batches - failed.compile_batches, 67);
    assert_eq!(retried.compact_waves - failed.compact_waves, 3);
    assert_eq!(retried.peak_geometry_bytes, scene.geometry_budget);
    assert_eq!(retried.faults, failed.faults);
    assert_compile_peak(retried, 2);
    assert_eq!(retried.revision, cold.revision + 1);
    assert_eq!(
        (retried.pages, retried.chunks, retried.quads),
        (67, 67, 406)
    );
    assert_eq!(retried.geometry_bytes, ship_records + other_patch_records);
    assert_eq!(scene.published_revision(SHIP), Some(ship.version()));
    assert_eq!(scene.published_revision(OTHER), Some(other.version()));

    preparation(gpu, &mut scene, &inputs(&ship, &other, pose)).unwrap();
    assert_eq!(scene.stats(), retried, "纯运动不能编译、读回或更换几何");
    paint(&mut ship, &[(left, Symbol::AIR)]);
    preparation(gpu, &mut scene, &inputs(&ship, &other, pose)).unwrap();
    let boundary = scene.stats();
    // 左页删除，右页必须重新编译以露出共享边界的面；远处页不重编。
    assert_eq!(boundary.compile_batches - retried.compile_batches, 1);
    assert_eq!(
        (boundary.pages, boundary.chunks, boundary.quads),
        (66, 66, 402)
    );
    assert_eq!(scene.published_revision(SHIP), Some(ship.version()));

    stream::device_wait(gpu);
    exercise_zero_output_wave(gpu, &mut scene);
}

fn exercise_zero_output_wave(gpu: &HeadlessContext, scene: &mut GpuScene) {
    // 只为 10³ 实心区域的中心 Chunk8 建一条编译批：源块非空，但六面完全被
    // halo 遮挡。直接走同一个 Workspace，以免构造整个无外表面的宏页。
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    edit.fill(I3::splat(-1), I3::splat(8), Symbol::from_geometry(1, 0))
        .unwrap();
    edit.publish();
    let key = [0; 3];
    let changes = BTreeMap::from([(
        SHIP.0,
        Change {
            source: model.snapshot(),
            replace: true,
            pages: BTreeMap::from([(
                key,
                PendingPage {
                    layout: None,
                    chunks: vec![I3::ZERO],
                    resident: ResidentPage::default(),
                },
            )]),
        },
    )]);
    let mut stats = SceneStats {
        geometry_bytes: scene.stats().geometry_bytes,
        ..SceneStats::default()
    };
    let geometry_budget = stats.geometry_bytes;
    let built = scene
        .workspace
        .compile(
            BuildContext {
                device: &gpu.device,
                queue: &gpu.queue,
                compiler: &scene.compiler,
                draw: &scene.draw,
                stats: &mut stats,
                geometry_budget,
            },
            &changes,
            &scene.entities,
        )
        .unwrap();
    let page = &built[&(SHIP.0, key)];
    assert_eq!(
        (page.chunks, page.quads, page.slopes, page.bytes),
        (1, 0, 0, 0)
    );
    assert!(page.batches.is_empty());
    assert_eq!(
        (
            stats.compile_waves,
            stats.compiled_chunks,
            stats.gather_dispatches,
            stats.compact_waves
        ),
        (1, 1, 1, 0)
    );
    assert_eq!((stats.output.batches, stats.output.empty_batches), (1, 1));
    assert_eq!((stats.output.quads, stats.output.slopes), (0, 0));
    assert!(stats.output.reserved_bytes >= 2 * 4, "{stats:?}");
    assert_compile_peak(stats, 1);
}

#[test]
fn gpu_bounded_patch_matches_cold_build_across_negative_boundary() {
    let gpu = HeadlessContext::create().expect("GPU compiled-scene device");
    let pose = RigidPose::default();
    let full = Symbol::from_geometry(1, 0);
    let ramp = Symbol::from_geometry(voxel::Shape::RampUpYPos.as_u8(), 47);
    let mut old_ship = VoxelModel::empty();
    let mut old_other = VoxelModel::empty();
    let edge = voxel::BLOCK_SIZE as i32;
    let mut checker = Vec::with_capacity(voxel::BLOCK_SIZE.pow(3));
    for z in 0..edge {
        for y in 0..edge {
            for x in 0..edge {
                let material = if (x + y + z) % 2 == 0 { 0 } else { 255 };
                checker.push((
                    I3::new(-128 - edge + x, y, z),
                    Symbol::from_geometry(1, material),
                ));
            }
        }
    }
    paint(&mut old_ship, &checker);
    paint(&mut old_other, &[(I3::splat(1), full)]);
    let mut ship = old_ship.clone();
    let mut other = old_other.clone();
    // 挖出内部空格；斜坡和实心格跨负 Slot32／宏页边界接触原 Chunk8。
    paint(
        &mut ship,
        &[
            (I3::new(-132, 3, 3), Symbol::AIR),
            (I3::new(-128, 3, 3), ramp),
            (I3::new(-127, 3, 3), full),
        ],
    );
    // 另一批同时包含同 Slot32 的多个 Chunk8 和不同槽的 Chunk8。
    paint(
        &mut other,
        &[(I3::new(9, 6, 6), full), (I3::new(33, 6, 6), full)],
    );
    let old = inputs(&old_ship, &old_other, pose);
    let edited = inputs(&ship, &other, pose);
    let resident_counts = |scene: &GpuScene| {
        scene
            .entities
            .iter()
            .flat_map(|(&id, entity)| {
                entity.pages.iter().map(move |(&key, page)| {
                    (id, key, page.chunks, page.quads, page.slopes, page.bytes)
                })
            })
            .collect::<Vec<_>>()
    };

    let mut live = GpuScene::new(&gpu.device).unwrap();
    preparation(&gpu, &mut live, &old).unwrap();
    let cold = live.stats();
    let old_pages = resident_counts(&live);
    assert_eq!((cold.quads, cold.slopes), (6 * (edge as u64).pow(2) + 6, 0));
    assert_eq!(
        (cold.output.batches, cold.output.quads, cold.output.slopes),
        (2, cold.quads, 0)
    );

    live.geometry_budget = cold.geometry_bytes + 1;
    let error = preparation(&gpu, &mut live, &edited).unwrap_err();
    assert!(error.to_string().contains("geometry budget"), "{error}");
    let failed = live.stats();
    assert_eq!(failed.compile_waves, cold.compile_waves + 1);
    assert_eq!(failed.compile_batches, cold.compile_batches + 1);
    assert_eq!(failed.compact_waves, cold.compact_waves);
    assert_eq!(failed.output, cold.output);
    assert_eq!(failed.revision, cold.revision);
    assert_eq!(resident_counts(&live), old_pages);
    assert_eq!(live.published_revision(SHIP), Some(old_ship.version()));
    assert_eq!(live.published_revision(OTHER), Some(old_other.version()));

    live.geometry_budget = GEOMETRY_BUDGET;
    assert_eq!(preparation(&gpu, &mut live, &edited), Err(error));
    assert_eq!(live.stats(), failed);
    live.retry_failed();
    preparation(&gpu, &mut live, &edited).unwrap();
    let patched = live.stats();
    let mut rebuilt = GpuScene::new(&gpu.device).unwrap();
    preparation(&gpu, &mut rebuilt, &edited).unwrap();
    assert!(rebuilt.entities[&SHIP.0].pages[&[-1, 0, 0]].slopes > 0);
    assert_eq!(patched.revision, cold.revision + 1);
    assert_eq!(resident_counts(&live), resident_counts(&rebuilt));
    assert_eq!(live.published_revision(SHIP), Some(ship.version()));
    assert_eq!(live.published_revision(OTHER), Some(other.version()));
    assert!(patched.compiled_chunks - failed.compiled_chunks < rebuilt.stats().compiled_chunks);
}

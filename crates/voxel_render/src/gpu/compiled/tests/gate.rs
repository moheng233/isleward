use super::*;

const SOLID: Symbol = Symbol::from_geometry(1, 0);
const AT: I3 = I3::new(1, 1, 1);

fn frame(
    gpu: &HeadlessContext,
    scene: &mut GpuScene,
    ship: &VoxelModel,
    other: &VoxelModel,
    stream: Option<&StreamPlan>,
) -> Result<bool, CompiledSceneError> {
    scene.prepare_gated(
        &gpu.device,
        &gpu.queue,
        &inputs(ship, other, RigidPose::default()),
        DVec3::ZERO,
        DMat4::IDENTITY,
        stream.map(|plan| (OTHER, plan)),
    )
}

// Test-only inspection of draw arguments, never pixels or generated geometry.
fn selected(gpu: &HeadlessContext, scene: &GpuScene) -> Vec<(u64, u32, u32)> {
    let draws = &scene.gate.as_ref().unwrap().draws;
    let (args, _) = draws[0].1.indirect_args();
    let bytes = gpu.read_back(args, draws.len() as u64 * 64).unwrap();
    let words: &[u32] = bytemuck::cast_slice(&bytes);
    let mut visible = Vec::new();
    for (i, (id, batch)) in draws.iter().enumerate() {
        assert_eq!(batch.indirect_args(), (args, i as u64 * 64));
        let a = &words[i * 16..][..16];
        let (q, s) = (a[1], a[5]);
        assert_eq!(
            a,
            &[6, q, 0, 0, 3, s, q * 8, 0, 12, q, 0, 0, 6, s, q * 8, 0]
        );
        if q + s != 0 {
            visible.push((*id, q, s));
        }
    }
    visible
}

#[test]
fn device_selects_whole_transaction_including_deleted_page_and_templates() {
    let gpu = HeadlessContext::create().unwrap();
    for mode in [InputMode::Packed, InputMode::Raw] {
        let mut scene = GpuScene::with_input_mode(&gpu.device, mode).unwrap();
        let (mut ship, mut other) = (VoxelModel::empty(), VoxelModel::empty());
        paint(&mut ship, &[(AT, SOLID)]);
        paint(&mut other, &[(AT, SOLID)]);
        frame(&gpu, &mut scene, &ship, &other, None).unwrap();
        let old = scene.stats();
        let (v1, v2) = (ship.version(), other.version());
        let ramp = Symbol::from_geometry(voxel::Shape::RampUpYPos.as_u8(), 47);
        paint(&mut ship, &[(I3::splat(4), ramp)]);
        paint(&mut other, &[(AT, Symbol::AIR)]);

        scene.workspace.force_capacity_fault = true;
        frame(&gpu, &mut scene, &ship, &other, None).unwrap();
        assert_eq!(scene.stats().compile_waits, old.compile_waits);
        assert_eq!(scene.draw_revision(SHIP), Some(ship.version()));
        assert_eq!(scene.published_revision(SHIP), Some(v1));
        assert_eq!(selected(&gpu, &scene), [(SHIP.0, 6, 0), (OTHER.0, 6, 0)]);
        let err = scene.finish_edits(&gpu.queue).unwrap_err();
        let failed = scene.stats();
        assert_eq!(failed.last_gpu_faults, CAPACITY_FAULT);
        assert_eq!(failed.gate_confirmed, 0);
        assert_eq!(failed.gate_geometry_bytes, 0);
        assert_eq!(failed.geometry_bytes, old.geometry_bytes);
        assert_eq!(failed.output, old.output);
        assert_eq!(scene.draw_revision(SHIP), Some(v1));
        assert_eq!(scene.published_revision(OTHER), Some(v2));
        scene.workspace.force_capacity_fault = false;
        assert_eq!(frame(&gpu, &mut scene, &ship, &other, None), Err(err));
        assert_eq!(scene.stats(), failed);
        scene.retry_failed();
        frame(&gpu, &mut scene, &ship, &other, None).unwrap();
        let chosen = selected(&gpu, &scene);
        assert_eq!(chosen.len(), 1);
        let (id, q, s) = chosen[0];
        assert!(id == SHIP.0 && q >= 6 && s > 0);
        assert_eq!(scene.published_revision(OTHER), Some(v2));
        assert_eq!(scene.draw_revision(OTHER), Some(other.version()));
        let candidate = scene.stats().gate_geometry_bytes;
        scene.finish_edits(&gpu.queue).unwrap();
        let confirmed = scene.stats();
        assert_eq!(confirmed.gate_confirmed, 1);
        assert_eq!(confirmed.revision, old.revision + 1);
        assert_eq!(confirmed.pages, 1);
        assert_eq!(confirmed.trim_geometry_bytes, candidate);
        assert_eq!(confirmed.geometry_bytes, u64::from(q + s) * 16);
        assert_eq!(
            confirmed.peak_geometry_bytes,
            old.geometry_bytes + candidate + confirmed.geometry_bytes
        );
        assert_eq!(scene.published_revision(OTHER), Some(other.version()));
        assert_eq!(scene.published_revision(SHIP), Some(ship.version()));
    }
}

#[test]
fn fault_remembers_unpublished_stream_target_until_retry() {
    let gpu = HeadlessContext::create().unwrap();
    let mut scene = GpuScene::new(&gpu.device).unwrap();
    let (mut ship, mut other) = (VoxelModel::empty(), VoxelModel::empty());
    paint(&mut ship, &[(AT, SOLID)]);
    paint(&mut other, &[(AT, SOLID)]);
    preparation(
        &gpu,
        &mut scene,
        &inputs(&ship, &other, RigidPose::default())[..1],
    )
    .unwrap();
    let plan = StreamPlan::new(&other);
    paint(&mut ship, &[(I3::splat(4), SOLID)]);
    scene.workspace.force_capacity_fault = true;
    assert!(!frame(&gpu, &mut scene, &ship, &other, Some(&plan)).unwrap());
    let err = scene.finish_edits(&gpu.queue).unwrap_err();
    let before = scene.stats();
    scene.workspace.force_capacity_fault = false;
    assert_eq!(
        frame(&gpu, &mut scene, &ship, &other, Some(&plan)),
        Err(err)
    );
    assert_eq!(scene.stats().gate_submitted, before.gate_submitted);
    assert_eq!(scene.published_revision(OTHER), None);
}

#[test]
fn low_budget_falls_back_before_submission_and_keeps_prior_on_failure() {
    let gpu = HeadlessContext::create().unwrap();
    let mut scene = GpuScene::new(&gpu.device).unwrap();
    let (mut ship, other) = (VoxelModel::empty(), VoxelModel::empty());
    paint(&mut ship, &[(AT, SOLID)]);
    frame(&gpu, &mut scene, &ship, &other, None).unwrap();
    let old = scene.stats();
    let v = ship.version();
    paint(&mut ship, &[(I3::splat(4), SOLID)]);
    scene.geometry_budget = old.geometry_bytes + 12 * 16 - 1;
    let error = frame(&gpu, &mut scene, &ship, &other, None).unwrap_err();
    assert!(error.to_string().contains("geometry budget"));
    assert_eq!(scene.draw_revision(SHIP), Some(v));
    assert_eq!(scene.stats().gate_submitted, 0);
    scene.retry_failed();
    scene.geometry_budget += 1;
    frame(&gpu, &mut scene, &ship, &other, None).unwrap();
    assert_eq!(scene.stats().gate_fallbacks, 2);
    assert_eq!(
        scene.stats().gate_fallback,
        Some(GateFallback::GeometryBudget)
    );
    assert_eq!(scene.stats().gate_submitted, 0);
    assert_eq!(scene.stats().peak_geometry_bytes, scene.geometry_budget);
    assert_eq!(scene.published_revision(SHIP), Some(ship.version()));
}

#[test]
fn consecutive_edits_confirm_prior_before_reusing_the_slot() {
    let gpu = HeadlessContext::create().unwrap();
    let mut scene = GpuScene::new(&gpu.device).unwrap();
    let (mut ship, other) = (VoxelModel::empty(), VoxelModel::empty());
    paint(&mut ship, &[(AT, SOLID)]);
    frame(&gpu, &mut scene, &ship, &other, None).unwrap();
    for i in 1..=4 {
        let old = ship.version();
        paint(&mut ship, &[(AT, Symbol::from_geometry(1, i))]);
        frame(&gpu, &mut scene, &ship, &other, None).unwrap();
        assert_eq!(scene.stats().gate_submitted, u64::from(i));
        assert_eq!(scene.stats().gate_confirmed, u64::from(i) - 1);
        assert_eq!(scene.published_revision(SHIP), Some(old));
        assert_eq!(scene.draw_revision(SHIP), Some(ship.version()));
    }
    preparation(&gpu, &mut scene, &[]).unwrap();
    assert_eq!(scene.stats().gate_confirmed, 4);
    assert_eq!(scene.stats().entities, 0);
    assert_eq!(scene.draw_revision(SHIP), None);
    scene.finish_edits(&gpu.queue).unwrap();
    assert_eq!(scene.stats().gate_confirmed, 4);
}

#[test]
fn thirty_three_pages_fall_back_as_one_publication() {
    let gpu = HeadlessContext::create().unwrap();
    let mut scene = GpuScene::new(&gpu.device).unwrap();
    let (mut ship, other) = (VoxelModel::empty(), VoxelModel::empty());
    paint(&mut ship, &[(AT, SOLID)]);
    frame(&gpu, &mut scene, &ship, &other, None).unwrap();
    let old = scene.stats();
    let cells: Vec<_> = (1..=33)
        .map(|i| (I3::new(128 * i + 4, 4, 4), SOLID))
        .collect();
    paint(&mut ship, &cells);
    frame(&gpu, &mut scene, &ship, &other, None).unwrap();
    let stats = scene.stats();
    assert_eq!((stats.gate_submitted, stats.gate_fallbacks), (0, 1));
    assert_eq!(stats.gate_fallback, Some(GateFallback::BatchLimit));
    assert_eq!(stats.compile_waves, old.compile_waves + 2);
    assert_eq!(stats.revision, old.revision + 1);
    assert_eq!(stats.quads, 34 * 6);
    assert_eq!(scene.published_revision(SHIP), Some(ship.version()));
    frame(&gpu, &mut scene, &ship, &other, None).unwrap();
    assert_eq!(scene.stats().gate_fallback, None);
    assert_eq!(scene.stats().gate_fallbacks, 1);
}

#[test]
fn stream_completion_charges_the_live_foreground_candidate() {
    let gpu = HeadlessContext::create().unwrap();
    let mut scene = GpuScene::new(&gpu.device).unwrap();
    let (mut ship, mut other) = (VoxelModel::empty(), VoxelModel::empty());
    paint(&mut ship, &[(AT, SOLID)]);
    paint(&mut other, &[(AT, SOLID)]);
    let plan = StreamPlan::new(&other);
    assert!(!frame(&gpu, &mut scene, &ship, &other, Some(&plan)).unwrap());
    gpu.device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(std::time::Duration::from_secs(5)),
        })
        .unwrap();
    paint(&mut ship, &[(I3::splat(4), SOLID)]);
    assert!(frame(&gpu, &mut scene, &ship, &other, Some(&plan)).unwrap());
    let stats = scene.stats();
    assert_eq!(stats.gate_submitted, 1);
    assert_eq!(stats.gate_confirmed, 0);
    assert_eq!((stats.stream_batches, stats.stream_chunks), (1, 1));
    assert_eq!((stats.compile_batches, stats.compiled_chunks), (3, 3));
    assert_eq!(stats.geometry_bytes, 12 * 16);
    assert_eq!(
        stats.peak_geometry_bytes,
        stats.geometry_bytes + stats.gate_geometry_bytes
    );
    scene.finish_edits(&gpu.queue).unwrap();
    assert_eq!(scene.stats().geometry_bytes, 18 * 16);
}

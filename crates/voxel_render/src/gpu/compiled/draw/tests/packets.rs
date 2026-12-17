use super::*;

const LAST: I3 = I3::new(2, 2, 2);

fn four_pages() -> VoxelModel {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    for (i, p) in [
        I3::new(-3, -3, 2),
        I3::new(-3, 2, 2),
        I3::new(-2, 2, 2),
        I3::new(2, -3, 2),
        LAST,
    ]
    .into_iter()
    .enumerate()
    {
        edit.set(p, Symbol::from_geometry(1, 20 + i as u8)).unwrap();
    }
    edit.publish();
    model
}

fn prepare(
    ctx: &HeadlessContext,
    scene: &mut GpuScene,
    model: &VoxelModel,
) -> Result<(), super::super::super::CompiledSceneError> {
    let entity = SceneEntity {
        id: LogicalEntityId(1),
        model,
        pose: RigidPose::default(),
    };
    scene.prepare(
        &ctx.device,
        &ctx.queue,
        &[entity],
        DVec3::Z,
        camera_relative_ortho(-DVec3::Z, DVec3::Y),
    )
}

fn attachments(ctx: &HeadlessContext, target: &GBuffer) -> [Vec<u8>; 3] {
    [
        texture(ctx, target, 0),
        texture(ctx, target, 1),
        depth(ctx, target),
    ]
}

#[test]
fn every_visibility_mask_preserves_gbuffer_and_only_joins_adjacent_ranges() {
    let ctx = HeadlessContext::create().unwrap();
    let mut scene = GpuScene::new(&ctx.device).unwrap();
    let model = four_pages();
    prepare(&ctx, &mut scene, &model).unwrap();
    let target = GBuffer::new(&ctx.device, 64, 64);
    let entity = &scene.entities[&1];
    let packed: Vec<_> = entity
        .pages
        .values()
        .flat_map(|p| &p.batches)
        .cloned()
        .collect();
    assert_eq!(packed.len(), 4);
    assert_ne!(packed[0].quads, packed[1].quads);
    let mut singles = packed.clone();
    for batch in &mut singles {
        batch.span = batch.span.isolated();
    }
    for wire in [false, true] {
        scene.draw.set_wireframe(wire);
        for mask in 0..16u32 {
            let capture = |batches: &[BatchDraw], expected| {
                let visible = batches.iter().enumerate().filter_map(|(i, batch)| {
                    (mask & (1 << i) != 0).then_some((&entity.draw, batch))
                });
                let mut enc = ctx.device.create_command_encoder(&Default::default());
                let counts = scene.draw.render(&mut enc, &target, visible, None);
                assert_eq!(counts, expected, "{wire} {mask:04b}");
                ctx.submit([enc.finish()]);
                attachments(&ctx, &target)
            };
            let n = mask.count_ones() as usize;
            let runs = (mask & !(mask << 1)).count_ones() as usize;
            let reference = capture(&singles, (n, n));
            let actual = capture(&packed, (runs, usize::from(mask != 0)));
            assert!(reference == actual, "{wire} {mask:04b}");
        }
    }
}

#[test]
fn packed_predecessor_survives_failed_compile_then_rebinds_on_replace_and_remove() {
    let ctx = HeadlessContext::create().unwrap();
    let mut scene = GpuScene::new(&ctx.device).unwrap();
    let mut model = four_pages();
    let target = GBuffer::new(&ctx.device, 64, 64);
    let capture = |scene: &GpuScene| {
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        scene.draw(&mut enc, &target);
        ctx.submit([enc.finish()]);
        attachments(&ctx, &target)
    };
    let has = |image: &[Vec<u8>; 3], mat| image[0].as_chunks::<4>().0.contains(&color(mat));
    prepare(&ctx, &mut scene, &model).unwrap();
    let original = capture(&scene);
    assert!((20..=24).all(|m| has(&original, m)));
    assert!(scene.entities[&1].pages[&[0, 0, 0]].batches[0].span.first > 0);
    let mut edit = model.begin_edit();
    edit.set(LAST, Symbol::from_geometry(1, 47)).unwrap();
    edit.publish();
    scene.workspace.force_capacity_fault = true;
    prepare(&ctx, &mut scene, &model).unwrap_err();
    assert_eq!(scene.stats().last_gpu_faults, CAPACITY_FAULT);
    assert!(capture(&scene) == original);
    scene.workspace.force_capacity_fault = false;
    scene.retry_failed();
    prepare(&ctx, &mut scene, &model).unwrap();
    let replaced = capture(&scene);
    assert!(has(&replaced, 47) && !has(&replaced, 24));
    assert!(replaced[1..] == original[1..]);
    let mut edit = model.begin_edit();
    edit.set(LAST, Symbol::AIR).unwrap();
    edit.publish();
    prepare(&ctx, &mut scene, &model).unwrap();
    let removed = capture(&scene);
    assert_eq!(scene.stats().pages, 3);
    assert!((20..=23).all(|m| has(&removed, m)));
    assert!(!has(&removed, 47) && !has(&removed, 24));
}

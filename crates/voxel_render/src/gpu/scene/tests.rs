use super::*;
use crate::gpu::test_support::headless::HeadlessContext;
use crate::scene::{
    CELL_EDGE, CellBatchTarget, CellCommitGroup, CommitGroupId, build_mesh_artifact,
};
use bootstarp_render::scene::{GeometryHandle, LogicalEntityId, RigidPose};
use glam::{DQuat, IVec3};
use voxel::{Shape, Symbol, VoxelModel};

fn wait_gpu(ctx: &HeadlessContext) {
    ctx.device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
}

fn submit_uploads(ctx: &HeadlessContext, renderer: &mut SceneRenderer) {
    ctx.submit([]);
    renderer.after_submit(&ctx.queue);
    wait_gpu(ctx);
}

fn prepare(
    ctx: &HeadlessContext,
    renderer: &mut SceneRenderer,
    scene: &VoxelScene,
    entities: &[RenderHandle],
) -> ResidencyStats {
    renderer
        .prepare(
            &ctx.device,
            &ctx.queue,
            scene,
            entities,
            DVec3::ZERO,
            DMat4::IDENTITY,
        )
        .unwrap();
    renderer.stats()
}

fn publish(scene: &mut VoxelScene, model: &VoxelModel, entity: RenderHandle) -> GeometryHandle {
    let input = scene.cell_input_batch(entity, model).unwrap();
    let result = scene.build_cells(&input).unwrap();
    scene.publish_cells(result).unwrap()
}

#[test]
fn rotated_rect_and_template_world_normals_and_meter_coverage() {
    let ctx = HeadlessContext::create().expect("D1 GPU acceptance requires a real adapter");
    println!(
        "D1 GPU {:?} viewport=64x64 features={:?} build=debug",
        ctx.info,
        ctx.device.features()
    );
    let mut renderer = SceneRenderer::new(&ctx.device);
    let target = GBuffer::new(&ctx.device, 64, 64);
    let camera = DVec3::new(1e9, -1e9, 1e9);
    let mut scene = VoxelScene::default();
    for shape in [Shape::Full, Shape::RampUpYPos] {
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        edit.set(IVec3::new(-1, 0, 0), Symbol::new(shape as u8, 2))
            .unwrap();
        edit.publish();
        let rotation = DQuat::from_rotation_x(std::f64::consts::FRAC_PI_2);
        let entity = scene
            .register(
                LogicalEntityId(1),
                RigidPose::new(camera, rotation).unwrap(),
            )
            .unwrap();
        let request = scene.cell_input_batch(entity, &model).unwrap();
        let geometry = scene.build_cells(&request).unwrap();
        if shape == Shape::RampUpYPos {
            assert!(!geometry.artifacts()[0].template.vertices.is_empty());
        }
        scene.publish_cells(geometry).unwrap();
        let local_view = DMat4::from_cols_array(&[
            8.0, 0.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.5, -0.5, 0.1, 1.0,
        ]);
        let view_projection = local_view * DMat4::from_quat(rotation.conjugate());
        renderer
            .prepare(
                &ctx.device,
                &ctx.queue,
                &scene,
                &[entity],
                camera,
                view_projection,
            )
            .unwrap();
        assert_eq!(renderer.visible_cells, 0);
        assert!(renderer.stats().uploaded_bytes_this_frame > 0);
        submit_uploads(&ctx, &mut renderer);
        renderer
            .prepare(
                &ctx.device,
                &ctx.queue,
                &scene,
                &[entity],
                camera,
                view_projection,
            )
            .unwrap();
        assert_eq!(renderer.visible_cells, 1);
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        renderer.draw(&mut encoder, &target);
        ctx.submit([encoder.finish()]);
        renderer.after_submit(&ctx.queue);
        let albedo = ctx
            .read_back_texture(target.color_textures()[0], target.size(), 4)
            .unwrap();
        let normals = ctx
            .read_back_texture(target.color_textures()[1], target.size(), 8)
            .unwrap();
        let pixels: Vec<_> = albedo
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
            .filter(|(_, pixel)| **pixel != [0, 0, 0, 255])
            .map(|(index, _)| index)
            .collect();
        assert_eq!(
            pixels.len(),
            32 * 32,
            "one 0.125m face must cover half of each image dimension"
        );
        let expected = match shape {
            Shape::Full => [0u16, 0xbc00, 0, 0],
            _ => [0u16, 0xb9a8, 0x39a8, 0],
        };
        for index in pixels {
            for (component, expected) in expected.iter().enumerate() {
                let offset = index * 8 + component * 2;
                let bits = u16::from_le_bytes([normals[offset], normals[offset + 1]]);
                if *expected == 0 {
                    assert_eq!(bits & 0x7fff, 0);
                } else {
                    assert_eq!(bits, *expected, "shape {shape:?}, component {component}");
                }
            }
        }
        let uploads = renderer.uploads;
        assert!(!renderer.wireframe_enabled());
        renderer.set_wireframe(&ctx.device, true);
        assert!(renderer.wireframe_enabled());
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        renderer.draw(&mut encoder, &target);
        ctx.submit([encoder.finish()]);
        renderer.after_submit(&ctx.queue);
        let outlined = ctx
            .read_back_texture(target.color_textures()[0], target.size(), 4)
            .unwrap();
        assert_ne!(outlined, albedo);
        assert!(
            outlined
                .as_chunks::<4>()
                .0
                .iter()
                .any(|pixel| { *pixel == [255, 255, 0, 255] || *pixel == [255, 0, 255, 255] })
        );
        renderer.set_wireframe(&ctx.device, false);
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        renderer.draw(&mut encoder, &target);
        ctx.submit([encoder.finish()]);
        renderer.after_submit(&ctx.queue);
        let restored = ctx
            .read_back_texture(target.color_textures()[0], target.size(), 4)
            .unwrap();
        assert_eq!(restored, albedo);
        assert_eq!(renderer.uploads, uploads);
        scene
            .instances
            .update_pose(entity, RigidPose::new(camera + DVec3::X, rotation).unwrap())
            .unwrap();
        renderer
            .prepare(
                &ctx.device,
                &ctx.queue,
                &scene,
                &[entity],
                camera,
                view_projection,
            )
            .unwrap();
        assert_eq!(renderer.uploads, uploads);
        assert_eq!(scene.instances.get(entity).unwrap().metrics.builds, 1);
        submit_uploads(&ctx, &mut renderer);
        let mut edit = model.begin_edit();
        edit.set(IVec3::new(-1, 0, 0), Symbol::AIR).unwrap();
        edit.publish();
        let inputs = scene.cell_input_batch(entity, &model).unwrap();
        let empty = scene.build_cells(&inputs).unwrap();
        assert!(empty.artifacts().iter().all(|artifact| artifact.is_empty()));
        scene.publish_cells(empty).unwrap();
        assert_eq!(scene.instances.handle(LogicalEntityId(1)), Some(entity));
        assert!(scene.instances.get(entity).unwrap().world_bounds.is_none());
        renderer
            .prepare(
                &ctx.device,
                &ctx.queue,
                &scene,
                &[entity],
                camera,
                view_projection,
            )
            .unwrap();
        assert_eq!(renderer.visible_cells, 0);
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        renderer.draw(&mut encoder, &target);
        ctx.submit([encoder.finish()]);
        renderer.after_submit(&ctx.queue);
        let cleared = ctx
            .read_back_texture(target.color_textures()[0], target.size(), 4)
            .unwrap();
        assert!(
            cleared
                .as_chunks::<4>()
                .0
                .iter()
                .all(|pixel| *pixel == [0, 0, 0, 255])
        );
        scene.remove(entity).unwrap();
    }

    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    edit.set(IVec3::splat(5), Symbol::new(1, 1)).unwrap();
    edit.publish();
    let entity = scene
        .register(LogicalEntityId(2), RigidPose::default())
        .unwrap();
    let opaque = scene.cell_input_batch(entity, &model).unwrap();
    let opaque = scene.build_cells(&opaque).unwrap();
    let source = &opaque.artifacts()[0];
    let mut keys = source.keys.clone();
    keys.keys[0].render_class = voxel::surface_ir::codec::RenderClass::Blend;
    let mut config = crate::scene::BuildConfig::default();
    config.materials.classes[1] = voxel::surface_ir::codec::RenderClass::Blend;
    scene.set_build_config(config).unwrap();
    let inputs = scene.cell_input_batch(entity, &model).unwrap();
    let artifact = crate::scene::MeshArtifact::from_mesh(
        &inputs.inputs().next().unwrap(),
        crate::scene::CellMesh {
            cell: source.cell,
            rects: source.rects.clone(),
            template: source.template.clone(),
            keys,
            local_bounds: source.local_bounds,
        },
    )
    .unwrap();
    let result = crate::scene::CellArtifactBatch::from_artifacts(
        inputs,
        vec![std::sync::Arc::new(artifact)],
    )
    .unwrap();
    scene.publish_cells(result).unwrap();
    let uploads = renderer.uploads;
    assert!(matches!(
        renderer.prepare(
            &ctx.device,
            &ctx.queue,
            &scene,
            &[entity],
            DVec3::ZERO,
            DMat4::IDENTITY
        ),
        Err(VoxelSceneError::UnsupportedMaterialInterface)
    ));
    assert_eq!(renderer.uploads, uploads);
}

#[test]
fn frozen_upload_is_atomic_budgeted_and_does_not_starve_when_cpu_keeps_publishing() {
    let ctx = HeadlessContext::create().expect("scene residency requires a real adapter");
    let mut renderer = SceneRenderer::with_limits(
        &ctx.device,
        ResidencyLimits {
            upload_bytes_per_frame: 16,
            ..ResidencyLimits::default()
        },
    );
    let mut scene = VoxelScene::default();
    let entity = scene
        .register(LogicalEntityId(1), RigidPose::default())
        .unwrap();
    let near = IVec3::splat(2);
    let far = near + IVec3::X * (2 * CELL_EDGE);
    let untouched = near + IVec3::X * (4 * CELL_EDGE);
    let near_cell = CellCoord(IVec3::ZERO);
    let far_cell = CellCoord(IVec3::X * 2);
    let untouched_cell = CellCoord(IVec3::X * 4);
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    for coord in [near, far, untouched] {
        edit.set(coord, Symbol::new(Shape::Full as u8, 1)).unwrap();
    }
    edit.publish();
    let initial = model.version();
    let handle = publish(&mut scene, &model, entity);
    let mut upload_frames = 0;
    for _ in 0..32 {
        let stats = prepare(&ctx, &mut renderer, &scene, &[entity, entity]);
        assert!(stats.uploaded_bytes_this_frame <= 16);
        upload_frames += u32::from(stats.uploaded_bytes_this_frame != 0);
        if stats.pending_entities == 0 {
            assert_eq!(stats.active_cells, 3);
            assert!(renderer.cell_is_visible(entity, near_cell));
            submit_uploads(&ctx, &mut renderer);
            break;
        }
        assert_eq!(stats.pending_entities, 1);
        assert_eq!(stats.active_cells, 0);
        assert_eq!(stats.visible_cells, 0);
        submit_uploads(&ctx, &mut renderer);
    }
    assert!(upload_frames > 1);
    assert_eq!(renderer.uploaded_cells, 3);
    let mut edit = model.begin_edit();
    edit.set(near, Symbol::AIR).unwrap();
    edit.set(far, Symbol::new(Shape::Full as u8, 2)).unwrap();
    edit.publish();
    let frozen = model.version();
    assert_eq!(publish(&mut scene, &model, entity), handle);
    assert_eq!(
        prepare(&ctx, &mut renderer, &scene, &[entity]).uploaded_bytes_this_frame,
        16
    );
    assert!(
        renderer.cell_is_visible(entity, near_cell),
        "old active bounds must keep near cell visible after CPU removal"
    );
    submit_uploads(&ctx, &mut renderer);

    for material in 3..24 {
        let mut edit = model.begin_edit();
        edit.set(far, Symbol::new(Shape::Full as u8, material))
            .unwrap();
        edit.publish();
        assert_eq!(publish(&mut scene, &model, entity), handle);
        let stats = prepare(&ctx, &mut renderer, &scene, &[entity]);
        assert!(stats.uploaded_bytes_this_frame <= 16);
        assert_eq!(
            renderer.active_cell_revision(entity, untouched_cell),
            Some(initial)
        );
        if renderer.active_cell_revision(entity, far_cell) == Some(frozen) {
            assert_eq!(renderer.active_cell_revision(entity, near_cell), None);
            assert!(!renderer.cell_is_visible(entity, near_cell));
            assert_eq!(stats.visible_cells, 0);
            assert_eq!(
                stats.pending_entities, 1,
                "newer CPU publication still pending"
            );
            assert_eq!(
                renderer.uploaded_cells, 4,
                "unaffected cell was not re-uploaded"
            );
            assert!(stats.retired_bytes > 0);
            submit_uploads(&ctx, &mut renderer);
            return;
        }
        assert_eq!(
            renderer.active_cell_revision(entity, near_cell),
            Some(initial)
        );
        assert_eq!(
            renderer.active_cell_revision(entity, far_cell),
            Some(initial)
        );
        assert!(renderer.cell_is_visible(entity, near_cell));
        submit_uploads(&ctx, &mut renderer);
    }
    panic!("frozen transaction did not become active during CPU churn");
}

#[test]
fn progressive_pages_of_same_handle_and_model_revision_reach_gpu() {
    let ctx = HeadlessContext::create().expect("scene residency requires a real adapter");
    let mut renderer = SceneRenderer::new(&ctx.device);
    let mut scene = VoxelScene::default();
    let entity = scene
        .register(LogicalEntityId(1), RigidPose::default())
        .unwrap();
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    for x in [5, 2 * CELL_EDGE + 5] {
        edit.set(IVec3::new(x, 5, 5), Symbol::new(Shape::Full as u8, 1))
            .unwrap();
    }
    edit.publish();
    let mut cursor = None;
    let mut handle = None;
    let mut revision = None;
    let mut loaded = 0;
    for sequence in 0..32 {
        let page = scene
            .cell_input_page(entity, &model, cursor.take(), 1)
            .unwrap();
        let frozen: Vec<_> = page.inputs().map(|input| input.into_frozen()).collect();
        let artifacts = frozen
            .iter()
            .map(|input| std::sync::Arc::new(build_mesh_artifact(input).unwrap()))
            .collect();
        let next = page.continuation().unwrap().clone();
        let target = CellBatchTarget::from(&page);
        let group = CellCommitGroup::from_frozen(
            CommitGroupId { entity, sequence },
            target.clone(),
            artifacts,
            frozen.iter(),
        )
        .unwrap();
        let current = scene.publish_commit_group(group, &model).unwrap();
        let geometry = scene.geometry(current).unwrap();
        assert_eq!(*handle.get_or_insert(current), current);
        assert_eq!(
            *revision.get_or_insert(geometry.revision),
            geometry.revision
        );
        assert_eq!(page.revision(), model.version());
        let count = geometry.cells.len();
        let started = prepare(&ctx, &mut renderer, &scene, &[entity]);
        if count > loaded {
            assert_eq!(count, loaded + 1);
            assert_eq!(started.active_cells, loaded);
            assert!(started.uploaded_bytes_this_frame > 0);
        } else {
            assert_eq!(started.uploaded_bytes_this_frame, 0);
        }
        submit_uploads(&ctx, &mut renderer);
        let ready = prepare(&ctx, &mut renderer, &scene, &[entity]);
        assert_eq!(ready.pending_entities, 0);
        assert_eq!(ready.active_cells, count);
        assert_eq!(renderer.uploaded_cells, count as u64);
        submit_uploads(&ctx, &mut renderer);
        // The final watermark promotes the entity-wide revision without
        // changing the cell store; observe the in-place publication first.
        scene.finish_input_page(&target, &next).unwrap();
        loaded = count;
        if next.is_done() {
            assert_eq!(loaded, 2);
            return;
        }
        cursor = Some(next);
    }
    panic!("progressive CPU pagination did not terminate");
}

#[test]
fn capacity_block_retains_active_then_real_completion_frees_range_for_reused_slot() {
    let ctx = HeadlessContext::create().expect("scene residency requires a real adapter");
    let mut scene = VoxelScene::default();
    let identity = LogicalEntityId(1);
    let old = scene.register(identity, RigidPose::default()).unwrap();
    let cell = CellCoord(IVec3::ZERO);
    let pos = IVec3::splat(2);
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    edit.set(pos, Symbol::new(Shape::Full as u8, 1)).unwrap();
    edit.publish();
    let old_revision = model.version();
    let handle = publish(&mut scene, &model, old);
    let sizes = upload::sizes(&scene.geometry(handle).unwrap().cells[0]);
    let align = u64::from(ctx.device.limits().min_storage_buffer_offset_alignment).max(4);
    assert!(sizes.rects > 0 && sizes.keys > 0 && sizes.indices == 0 && sizes.vertices == 0);
    let page_size = (sizes.rects.div_ceil(align) + sizes.keys.div_ceil(align)) * align;
    let mut renderer = SceneRenderer::with_limits(
        &ctx.device,
        ResidencyLimits {
            max_arena_pages: 1,
            max_arena_bytes: page_size,
            ..ResidencyLimits::default()
        },
    );
    assert_eq!(
        prepare(&ctx, &mut renderer, &scene, &[old]).building_bytes,
        page_size
    );
    submit_uploads(&ctx, &mut renderer);
    let ready = prepare(&ctx, &mut renderer, &scene, &[old]);
    assert_eq!(ready.active_bytes, page_size);
    assert_eq!(ready.visible_cells, 1);
    let target = GBuffer::new(&ctx.device, 32, 32);
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    renderer.draw(&mut encoder, &target);
    ctx.submit([encoder.finish()]);
    renderer.after_submit(&ctx.queue);

    let mut edit = model.begin_edit();
    edit.set(pos, Symbol::new(Shape::Full as u8, 2)).unwrap();
    edit.publish();
    assert_eq!(publish(&mut scene, &model, old), handle);
    let blocked = prepare(&ctx, &mut renderer, &scene, &[old]);
    assert_eq!(blocked.blocked_entities, 1);
    assert_eq!(
        renderer.last_block(old),
        Some(ResidencyBlock {
            cell,
            reason: ResidencyBlockReason::Capacity
        })
    );
    assert_eq!(blocked.building_bytes, 0);
    assert_eq!(blocked.uploaded_bytes_this_frame, 0);
    assert_eq!(renderer.active_cell_revision(old, cell), Some(old_revision));
    submit_uploads(&ctx, &mut renderer);

    scene.remove(old).unwrap();
    let new = scene.register(identity, RigidPose::default()).unwrap();
    assert_eq!(old.slot, new.slot);
    assert_ne!(old.generation, new.generation);
    publish(&mut scene, &model, new);
    let retired = prepare(&ctx, &mut renderer, &scene, &[old, new]);
    assert_eq!(retired.active_cells, 0);
    assert_eq!(retired.retired_bytes, page_size);
    assert_eq!(retired.blocked_entities, 1);
    assert_eq!(renderer.active_cell_revision(old, cell), None);
    assert_eq!(renderer.active_cell_revision(new, cell), None);
    // Completing queue work alone without the required hook does not provide
    // a fence for this retirement; a subsequent frame must not recycle it.
    ctx.submit([]);
    wait_gpu(&ctx);
    assert_eq!(
        prepare(&ctx, &mut renderer, &scene, &[new]).retired_bytes,
        page_size
    );
    submit_uploads(&ctx, &mut renderer);
    let loading = prepare(&ctx, &mut renderer, &scene, &[new]);
    assert_eq!(loading.retired_bytes, 0);
    assert_eq!(loading.building_bytes, page_size);
    assert_eq!(
        loading.arena_page_creations, 1,
        "completed range should be reused in the same buffer"
    );
    assert_eq!(loading.blocked_entities, 0);
    submit_uploads(&ctx, &mut renderer);
    let ready = prepare(&ctx, &mut renderer, &scene, &[new]);
    assert_eq!(ready.active_cells, 1);
    assert_eq!(
        renderer.active_cell_revision(new, cell),
        Some(model.version())
    );
    assert_eq!(renderer.active_cell_revision(old, cell), None);
    submit_uploads(&ctx, &mut renderer);

    let unloaded = prepare(&ctx, &mut renderer, &scene, &[]);
    assert_eq!(unloaded.active_cells, 0);
    assert_eq!(unloaded.visible_cells, 0);
    assert_eq!(unloaded.retired_bytes, page_size);
    submit_uploads(&ctx, &mut renderer);
    assert_eq!(prepare(&ctx, &mut renderer, &scene, &[]).retired_bytes, 0);
}

#[test]
fn uniforms_write_only_for_new_or_stale_visible_cells() {
    let ctx = HeadlessContext::create().expect("scene residency requires a real adapter");
    let mut renderer = SceneRenderer::new(&ctx.device);
    let mut scene = VoxelScene::default();
    let entity = scene
        .register(LogicalEntityId(1), RigidPose::default())
        .unwrap();
    let near_pos = IVec3::splat(2);
    let far_pos = near_pos + IVec3::X * (2 * CELL_EDGE);
    let near = CellCoord(IVec3::ZERO);
    let far = CellCoord(IVec3::X * 2);
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    for cell in [near_pos, far_pos] {
        edit.set(cell, Symbol::new(Shape::Full as u8, 1)).unwrap();
    }
    edit.publish();
    publish(&mut scene, &model, entity);

    let frame = |renderer: &mut SceneRenderer, scene: &VoxelScene, camera, projection| {
        renderer
            .prepare(
                &ctx.device,
                &ctx.queue,
                scene,
                &[entity],
                camera,
                projection,
            )
            .unwrap();
        let stats = renderer.stats();
        submit_uploads(&ctx, renderer);
        stats
    };
    let identity = DMat4::IDENTITY;
    assert_eq!(
        frame(&mut renderer, &scene, DVec3::ZERO, identity).uniform_bytes_this_frame,
        0
    );
    let first = frame(&mut renderer, &scene, DVec3::ZERO, identity);
    assert_eq!(first.active_cells, 2);
    assert_eq!(first.visible_cells, 1);
    assert_eq!(first.uniform_bytes_this_frame, UNIFORM_BYTES);
    assert!(renderer.cell_is_visible(entity, near));
    assert_eq!(
        frame(&mut renderer, &scene, DVec3::ZERO, identity).uniform_bytes_this_frame,
        0
    );

    let camera = DVec3::new(0., 0.01, 0.);
    let projection = DMat4::from_scale(DVec3::new(0.9, 0.9, 1.));
    assert_eq!(
        frame(&mut renderer, &scene, camera, identity).uniform_bytes_this_frame,
        UNIFORM_BYTES
    );
    assert_eq!(
        frame(&mut renderer, &scene, camera, projection).uniform_bytes_this_frame,
        UNIFORM_BYTES
    );
    let translation = DVec3::new(0., 0.02, 0.);
    scene
        .instances
        .update_pose(
            entity,
            RigidPose::new(translation, DQuat::IDENTITY).unwrap(),
        )
        .unwrap();
    assert_eq!(
        frame(&mut renderer, &scene, camera, projection).uniform_bytes_this_frame,
        UNIFORM_BYTES
    );
    scene
        .instances
        .update_pose(
            entity,
            RigidPose::new(translation, DQuat::from_rotation_x(0.01)).unwrap(),
        )
        .unwrap();
    assert_eq!(
        frame(&mut renderer, &scene, camera, projection).uniform_bytes_this_frame,
        UNIFORM_BYTES
    );
    assert_eq!(
        frame(&mut renderer, &scene, camera, projection).uniform_bytes_this_frame,
        0
    );

    let far_camera = camera + far.origin_meters();
    let first_far = frame(&mut renderer, &scene, far_camera, projection);
    assert_eq!(first_far.uniform_bytes_this_frame, UNIFORM_BYTES);
    assert_eq!(first_far.visible_cells, 1);
    assert!(renderer.cell_is_visible(entity, far));
    assert!(!renderer.cell_is_visible(entity, near));
    assert_eq!(
        frame(&mut renderer, &scene, far_camera, projection).uniform_bytes_this_frame,
        0
    );

    let revisited = frame(&mut renderer, &scene, camera, projection);
    assert_eq!(revisited.uniform_bytes_this_frame, UNIFORM_BYTES);
    assert!(renderer.cell_is_visible(entity, near));
    let mut edit = model.begin_edit();
    edit.set(near_pos, Symbol::new(Shape::Full as u8, 2))
        .unwrap();
    edit.publish();
    publish(&mut scene, &model, entity);
    let queued = frame(&mut renderer, &scene, camera, projection);
    assert_eq!(queued.uniform_bytes_this_frame, 0);
    assert_eq!(queued.pending_entities, 1);
    let activated = frame(&mut renderer, &scene, camera, projection);
    assert_eq!(activated.uniform_bytes_this_frame, UNIFORM_BYTES);
    assert_eq!(activated.pending_entities, 0);
    assert_eq!(
        renderer.active_cell_revision(entity, near),
        Some(model.version())
    );
    assert_eq!(
        frame(&mut renderer, &scene, camera, projection).uniform_bytes_this_frame,
        0
    );
}

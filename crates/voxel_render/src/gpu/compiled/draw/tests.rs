use super::*;
use crate::gpu::{
    compiled::{GpuScene, SceneEntity, StreamPlan},
    scene_shared::mesh::{
        CAPACITY_FAULT, Capacity, HALO_WORDS, MeshBuffers, MeshCompiler, cell_word, octant_word,
    },
    test_support::headless::HeadlessContext,
};
use bootstarp_render::scene::LogicalEntityId;
use glam::DQuat;
use voxel::{I3, Shape, Symbol, VoxelModel, surface_ir::codec::RenderClass};

#[path = "tests/material.rs"]
mod material;
#[path = "tests/packets.rs"]
mod packets;

#[test]
fn signed_grid_camera_preflight() {
    assert_eq!(Draw::chunk_origin([-1, 1, 2]).unwrap(), [-16, 0, 16, 0]);
    assert_eq!(
        Draw::chunk_origin([i32::MIN / 8, i32::MAX / 8 - 1, 0]).unwrap(),
        [i32::MIN, i32::MAX & !15, 0, 0]
    );
    assert!(Draw::chunk_origin([i32::MIN / 8 - 1, 0, 0]).is_err());
    assert!(Draw::chunk_origin([i32::MAX / 8, 0, 0]).is_err());

    let pose = RigidPose::default();
    let camera = DVec3::new(-0.25, 1.25, i32::MAX as f64 + 2.5) * METERS_PER_VOXEL;
    let transform = FrameTransform::new(pose, camera, DMat4::IDENTITY).unwrap();
    assert_eq!(transform.camera_grid, [-1, 1, i32::MAX, 0]);
    assert_eq!(transform.camera_residual, [0.75, 0.25, 2.5, 0.0]);
    assert!(FrameTransform::new(pose, DVec3::splat(f64::INFINITY), DMat4::IDENTITY).is_err());
}

#[test]
fn linear_dispatch_keeps_primitive_and_corner_order() {
    for stride in [6, 12] {
        let limit = u32::MAX / stride;
        for n in [0, 1, 2, 453_492, limit, limit + 1, u32::MAX - 23] {
            let mut next = 23;
            let end = next + n;
            let mut calls = 0;
            for (vertices, instances) in linear_draws(stride, next..end) {
                assert_eq!(instances, next..next + 1);
                assert_eq!(vertices.start, 0);
                let records = vertices.end / stride;
                assert!(records > 0);
                for corner in 0..stride {
                    let vi = (records - 1) * stride + corner;
                    assert_eq!(instances.start + vi / stride, next + records - 1);
                    assert_eq!(vi % stride, corner);
                }
                assert_eq!(vertices.end, records * stride);
                next += records;
                calls += 1;
            }
            assert_eq!(next, end);
            assert_eq!(calls, n.div_ceil(limit));
        }
    }
}

#[test]
fn compiled_draw_wgsl_validates() {
    let lighting =
        "fn shade_model(normal: vec3f, albedo: vec3f) -> vec4f { return vec4f(albedo, 1.0); }";
    for source in [
        &compact_shader_source(),
        &pull_shader_source(),
        &model::shader_source(lighting),
    ] {
        let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|e| {
            panic!("{}", e.emit_to_string(source));
        });
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
    }
}

#[test]
fn gpu_pulls_high_geometry_and_triangle_index_with_material_255() {
    let ctx = HeadlessContext::create().unwrap();
    let mut draw = Draw::new(&ctx.device).unwrap();
    let shape = Shape::InnerCornerPosYSpin3.as_u8();
    let (triangle, tri) = SHAPE_TEMPLATES[usize::from(shape)]
        .triangles
        .iter()
        .enumerate()
        .next_back()
        .unwrap();
    assert!(shape >= 32 && triangle >= 8);
    let record = [
        0u32,
        0,
        0,
        (u32::from(shape) << 12) | ((triangle as u32) << 18) | 0xff80_0000,
    ];
    let records =
        ctx.create_storage_buffer("high template draw record", bytemuck::cast_slice(&record));
    let batch = draw
        .bind_batch(
            records.as_entire_buffer_binding(),
            ChunkMeta {
                slopes: 1,
                ..Default::default()
            },
        )
        .unwrap();
    let normal = tri.normal_unscaled();
    let forward = -normal.as_dvec3().normalize();
    let up = if forward.z.abs() > 0.9 {
        DVec3::Y
    } else {
        DVec3::Z
    };
    let center = tri
        .vertices
        .into_iter()
        .map(|v| v.as_dvec3())
        .sum::<DVec3>()
        / 3.0;
    let eye = center * METERS_PER_VOXEL - forward;
    let mut entity = EntityDraw::default();
    let transform = FrameTransform::new(
        RigidPose::default(),
        eye,
        camera_relative_ortho(forward, up),
    )
    .unwrap();
    draw.upload_transforms(&ctx.queue, std::iter::once((&mut entity, &transform)));
    let target = GBuffer::new(&ctx.device, 64, 64);
    render(&ctx, &draw, &entity, &batch, &target);

    let center = 32 * 64 + 32;
    let albedo = texture(&ctx, &target, 0);
    assert_eq!(&albedo[center * 4..][..4], &color(255));
    let normals = texture(&ctx, &target, 1);
    let magnitude = match normal.length_squared() as u32 {
        1 => 0x3c00,
        2 => 0x39a8,
        3 => 0x389e,
        _ => unreachable!(),
    };
    for (axis, component) in normal.to_array().into_iter().enumerate() {
        let expected = if component == 0.0 {
            0
        } else {
            magnitude | if component < 0.0 { 0x8000 } else { 0 }
        };
        let base = center * 8 + axis * 2;
        let actual = u16::from_le_bytes([normals[base], normals[base + 1]]);
        assert_eq!(
            if component == 0.0 {
                actual & 0x7fff
            } else {
                actual
            },
            expected
        );
    }
}

fn texture(ctx: &HeadlessContext, target: &GBuffer, attachment: usize) -> Vec<u8> {
    ctx.read_back_texture(
        &target.color_textures()[attachment],
        target.size(),
        [4, 8][attachment],
    )
    .unwrap()
}

fn depth(ctx: &HeadlessContext, target: &GBuffer) -> Vec<u8> {
    ctx.read_back_texture(target.depth_view().texture(), target.size(), 4)
        .unwrap()
}

fn color(material: u8) -> [u8; 4] {
    let [r, g, b, _] = u32::from(material).wrapping_mul(2654435761).to_le_bytes();
    [r, g, b, material]
}

fn camera_relative_ortho(forward: DVec3, up: DVec3) -> DMat4 {
    let right = forward.cross(up).normalize();
    let up = right.cross(forward).normalize();
    // One meter across, reverse depth in [0,16] meters, no view translation.
    DMat4::from_rows(
        (2.0 * right).extend(0.0),
        (2.0 * up).extend(0.0),
        (-forward / 16.0).extend(1.0),
        DVec3::ZERO.extend(1.0),
    )
}

fn cube(material: u8) -> VoxelModel {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    edit.set(I3::ZERO, Symbol::from_geometry(1, material))
        .unwrap();
    edit.publish();
    model
}

fn pose(x: f64) -> RigidPose {
    RigidPose::new(DVec3::X * (x * METERS_PER_VOXEL), DQuat::IDENTITY).unwrap()
}

fn materials(ctx: &HeadlessContext, scene: &GpuScene) -> [u8; 4] {
    let target = GBuffer::new(&ctx.device, 64, 64);
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    scene.draw(&mut enc, &target);
    ctx.submit([enc.finish()]);
    let albedo = texture(ctx, &target, 0);
    [12, 28, 44, 60].map(|x| albedo[(32 * 64 + x) * 4 + 3])
}

#[test]
fn nearer_entity_occludes_later_draw_and_reveals_it_after_relocation() {
    let ctx = HeadlessContext::create().unwrap();
    let mut scene = GpuScene::new(&ctx.device).unwrap();
    let (front, back) = (cube(7), cube(47));
    let front_pose =
        |x| RigidPose::new(DVec3::new(x, 0.0, 2.0) * METERS_PER_VOXEL, DQuat::IDENTITY).unwrap();
    let mut entities = [
        SceneEntity {
            id: LogicalEntityId(1),
            model: &front,
            pose: front_pose(0.0),
        },
        SceneEntity {
            id: LogicalEntityId(2),
            model: &back,
            pose: RigidPose::default(),
        },
    ];
    let target = GBuffer::new(&ctx.device, 64, 64);
    let capture = |scene: &mut GpuScene, entities: &[SceneEntity<'_>]| {
        scene
            .prepare(
                &ctx.device,
                &ctx.queue,
                entities,
                DVec3::new(0.0, 0.0625, 1.0),
                camera_relative_ortho(-DVec3::Z, DVec3::Y),
            )
            .unwrap();
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        scene.draw(&mut enc, &target);
        ctx.submit([enc.finish()]);
        let (a, z) = (texture(&ctx, &target, 0), depth(&ctx, &target));
        [20, 36].map(|x| {
            let pixel = 32 * 64 + x;
            (
                a.as_chunks::<4>().0[pixel],
                f32::from_le_bytes(z.as_chunks::<4>().0[pixel]),
            )
        })
    };
    let [empty, near] = capture(&mut scene, &entities);
    assert_eq!(empty, ([0, 0, 0, 255], 0.0));
    assert_eq!(near.0, color(7));
    let cold = scene.stats();
    entities[0].pose = front_pose(-2.0);
    let [relocated, revealed] = capture(&mut scene, &entities);
    assert_eq!(relocated, near);
    assert_eq!(revealed.0, color(47));
    assert!(near.1 > revealed.1 && revealed.1 > 0.0);
    assert_eq!(scene.stats(), cold);
}

#[test]
fn transform_slots_follow_residents_across_banks_reordering_and_removal() {
    let ctx = HeadlessContext::create().unwrap();
    let mut scene = GpuScene::new(&ctx.device).unwrap();
    let capacity = scene.draw.transforms.capacity;
    let (shared, other, empty) = (cube(7), cube(47), VoxelModel::empty());
    let mut entities: Vec<_> = (0..=capacity)
        .map(|i| SceneEntity {
            id: LogicalEntityId(i as u64 + 1),
            model: &empty,
            pose: RigidPose::default(),
        })
        .collect();
    for (i, model, x) in [
        (0, &shared, -3.),
        (capacity - 1, &other, -1.),
        (capacity, &shared, 1.),
    ] {
        entities[i].model = model;
        entities[i].pose = pose(x);
    }
    let prepare = |scene: &mut GpuScene, entities: &[SceneEntity<'_>]| {
        scene.prepare(
            &ctx.device,
            &ctx.queue,
            entities,
            DVec3::new(0., 0.0625, 1.),
            camera_relative_ortho(-DVec3::Z, DVec3::Y),
        )
    };
    prepare(&mut scene, &entities).unwrap();
    assert_eq!(scene.draw.transforms.banks.len(), 2);
    assert_eq!(materials(&ctx, &scene), [7, 47, 7, 255]);
    let cold = scene.stats();
    entities.reverse();
    entities[0].pose = pose(3.);
    entities[1].pose = pose(1.);
    prepare(&mut scene, &entities).unwrap();
    assert_eq!(scene.stats(), cold);
    assert_eq!(materials(&ctx, &scene), [7, 255, 47, 7]);

    prepare(&mut scene, &entities[..capacity]).unwrap();
    assert_eq!(scene.draw.transforms.banks.len(), 1);
    assert_eq!(materials(&ctx, &scene), [255, 255, 47, 7]);
    entities[0].pose = pose(-1.);
    scene.geometry_budget = 0;
    assert!(
        prepare(&mut scene, &entities)
            .unwrap_err()
            .to_string()
            .contains("geometry budget")
    );
    assert_eq!(materials(&ctx, &scene), [255, 255, 47, 7]);
    scene.geometry_budget = super::super::GEOMETRY_BUDGET;
    scene.retry_failed();
    prepare(&mut scene, &entities).unwrap();
    assert_eq!(materials(&ctx, &scene), [7, 7, 47, 255]);
    prepare(&mut scene, &[]).unwrap();
    assert!(scene.draw.transforms.banks.is_empty());
    assert!(scene.draw.transforms.bindings.is_empty());
    assert_eq!(materials(&ctx, &scene), [255; 4]);
}

#[test]
fn failed_stream_keeps_old_geometry_at_current_pose_then_rebinds_on_publication() {
    let ctx = HeadlessContext::create().unwrap();
    let mut scene = GpuScene::new(&ctx.device).unwrap();
    let eye = DVec3::new(0., 0.0625, 1.);
    let projection = camera_relative_ortho(-DVec3::Z, DVec3::Y);
    let old = cube(7);
    let mut next = old.clone();
    let mut edit = next.begin_edit();
    edit.set(I3::ZERO, Symbol::from_geometry(1, 47)).unwrap();
    edit.publish();
    let id = LogicalEntityId(12);
    let mut entity = SceneEntity {
        id,
        model: &old,
        pose: pose(-3.),
    };
    scene
        .prepare(
            &ctx.device,
            &ctx.queue,
            std::slice::from_ref(&entity),
            eye,
            projection,
        )
        .unwrap();
    let plan = StreamPlan::new(&next);
    entity.model = &next;
    let step = |scene: &mut GpuScene, entity: &SceneEntity<'_>| {
        scene.prepare_streaming(
            &ctx.device,
            &ctx.queue,
            std::slice::from_ref(entity),
            eye,
            projection,
            (id, &plan),
        )
    };
    scene.workspace.force_capacity_fault = true;
    entity.pose = pose(-1.);
    assert!(!step(&mut scene, &entity).unwrap());
    assert_eq!(materials(&ctx, &scene), [255, 7, 255, 255]);
    entity.pose = pose(1.);
    let fault = step(&mut scene, &entity).unwrap_err();
    assert_eq!(scene.stats().last_gpu_faults, CAPACITY_FAULT);
    assert_eq!(materials(&ctx, &scene), [255, 255, 7, 255]);
    entity.pose = pose(3.);
    assert_eq!(step(&mut scene, &entity), Err(fault));
    assert_eq!(materials(&ctx, &scene), [255, 255, 255, 7]);
    scene.workspace.force_capacity_fault = false;
    scene.retry_failed();
    assert!(!step(&mut scene, &entity).unwrap());
    assert_eq!(materials(&ctx, &scene), [255, 255, 255, 7]);
    entity.pose = pose(-3.);
    assert!(step(&mut scene, &entity).unwrap());
    assert_eq!(materials(&ctx, &scene), [47, 255, 255, 255]);
}

fn storage(ctx: &HeadlessContext, label: &str, size: u64, extra: U) -> wgpu::Buffer {
    ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: U::STORAGE | extra,
        mapped_at_creation: false,
    })
}

fn render(
    ctx: &HeadlessContext,
    draw: &Draw,
    entity: &EntityDraw,
    batch: &BatchDraw,
    target: &GBuffer,
) {
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    draw.render(&mut enc, target, std::iter::once((entity, batch)), None);
    ctx.submit([enc.finish()]);
}

#[test]
fn gpu_compiler_to_gbuffer_far_material_seam_template_and_fault() {
    let ctx = HeadlessContext::create().expect("compiled draw acceptance requires a real adapter");
    eprintln!("compiled draw: {:?} {}", ctx.info.backend, ctx.info.name);
    let compiler = MeshCompiler::new(&ctx.device).unwrap();
    let mut draw = Draw::new(&ctx.device).unwrap();

    // A 4-voxel row straddles a Node16 boundary, well beyond the point where
    // absolute f32 voxel coordinates can distinguish consecutive vertices.
    const X: i32 = -(1 << 25);
    const CHUNKS: [[i32; 3]; 3] = [[X / 8 - 1, -1, 0], [X / 8, -1, 1], [X / 8, -1, 0]];
    let n = CHUNKS.len() as u32;
    let origins = CHUNKS.map(|key| Draw::chunk_origin(key).unwrap());
    let inputs = CHUNKS.map(|key| {
        let mut halo = [0; HALO_WORDS];
        halo[0] = octant_word(key);
        for z in 0..10 {
            for y in 0..10 {
                for x in 0..10 {
                    let [a, b, c] = key.map(|k| k * 8);
                    if b + y - 1 != -8 || c + z - 1 != 0 {
                        continue;
                    }
                    let symbol = match a + x - 1 - X {
                        -2 => Symbol::from_geometry(Shape::Full as u8, 7),
                        -1 => Symbol::from_geometry(Shape::Full as u8, 31),
                        0 => Symbol::from_geometry(Shape::Full as u8, 0),
                        1 => Symbol::from_geometry(Shape::RampUpXPos as u8, 47),
                        _ => continue,
                    };
                    halo[1 + (x + 10 * y + 100 * z) as usize] =
                        cell_word(symbol, RenderClass::Opaque);
                }
            }
        }
        halo
    });
    let cap = Capacity {
        quads: 64,
        slopes: 64,
    };
    let meta_bytes = size_of::<ChunkMeta>() as u64;
    let halo = ctx.create_storage_buffer("test voxel halo", bytemuck::cast_slice(&inputs));
    let origins = ctx.create_storage_buffer("test Node16 bases", bytemuck::cast_slice(&origins));
    let directory = storage(
        &ctx,
        "test compiler directory",
        (u64::from(n) + 1) * meta_bytes,
        U::COPY_SRC,
    );
    // No COPY_SRC on any geometry output: the test can only observe GBuffer.
    let quads = storage(&ctx, "test raw quads", u64::from(cap.quads) * 4, U::empty());
    let slopes = storage(
        &ctx,
        "test raw slopes",
        u64::from(cap.slopes) * 4,
        U::empty(),
    );
    let footer = storage(
        &ctx,
        "test compiler batch footer",
        meta_bytes,
        U::COPY_SRC | U::COPY_DST,
    );

    let run_compiler = |cap| -> ChunkMeta {
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        compiler
            .encode(
                &mut enc,
                n,
                cap,
                MeshBuffers::new(&halo, &directory, &quads, &slopes),
            )
            .unwrap();
        enc.copy_buffer_to_buffer(
            &directory,
            u64::from(n) * meta_bytes,
            &footer,
            0,
            meta_bytes,
        );
        ctx.submit([enc.finish()]);
        bytemuck::pod_read_unaligned(&ctx.read_back(&footer, meta_bytes).unwrap())
    };
    let total = run_compiler(cap);
    assert!(
        total.quads > 0 && total.slopes > 0 && total.faults == 0,
        "{total:?}"
    );
    let bytes = u64::from(total.quads + total.slopes) * RECORD_BYTES;
    let compact = |enc: &mut wgpu::CommandEncoder, draw: &Draw, records: &wgpu::Buffer, totals| {
        draw.encode_compact(
            enc,
            n,
            totals,
            CompactBuffers {
                origins: origins.as_entire_buffer_binding(),
                directory: directory.as_entire_buffer_binding(),
                quads: quads.as_entire_buffer_binding(),
                slopes: slopes.as_entire_buffer_binding(),
                records: records.as_entire_buffer_binding(),
            },
        )
    };
    let records = storage(&ctx, "test compact draw records", bytes, U::empty());
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    compact(&mut enc, &draw, &records, total).unwrap();
    ctx.submit([enc.finish()]);
    let batch = draw
        .bind_batch(records.as_entire_buffer_binding(), total)
        .unwrap();

    // The world pose is large and rotated independently of the local grid.
    // The supplied view projection has rotation but NO camera translation.
    let rotation = DQuat::from_rotation_z(std::f64::consts::FRAC_PI_2);
    let pose = RigidPose::new(DVec3::new(1e12, -1e12, 1e12), rotation).unwrap();
    let eye = pose.transform_point(DVec3::new(f64::from(X), -7.5, 5.25) * METERS_PER_VOXEL);
    let view_projection = camera_relative_ortho(-DVec3::Z, rotation * DVec3::Y);
    let mut entity = EntityDraw::default();
    let transform = FrameTransform::new(pose, eye, view_projection).unwrap();
    draw.upload_transforms(&ctx.queue, std::iter::once((&mut entity, &transform)));
    let mut target = GBuffer::new(&ctx.device, 64, 64);
    render(&ctx, &draw, &entity, &batch, &target);
    assert!(draw.surface.wire.get().is_none());

    let (a, b, top_depth) = (
        texture(&ctx, &target, 0),
        texture(&ctx, &target, 1),
        depth(&ctx, &target),
    );
    let z = |x: usize| f32::from_le_bytes(top_depth.as_chunks::<4>().0[32 * 64 + x]);
    assert_eq!(z(15), 0.0);
    assert_eq!(z(48), 0.0);
    assert!((0.0..1.0).contains(&z(16)) && z(16) > 0.0);
    assert!(z(39) > z(40) && z(40) > z(47) && z(47) > 0.0);
    for x in 16..48 {
        let pixel = 32 * 64 + x;
        let material = [7, 31, 0, 47][(x - 16) / 8];
        assert_eq!(
            a[pixel * 4..pixel * 4 + 4],
            color(material),
            "material at x={x}"
        );
        let normal = std::array::from_fn::<_, 4, _>(|i| {
            let base = pixel * 8 + i * 2;
            u16::from_le_bytes([b[base], b[base + 1]]) & 0x7fff
        });
        if x < 40 {
            assert_eq!(z(x), z(16));
            assert_eq!(normal, [0, 0, 0x3c00, 0], "top normal at x={x}");
        } else {
            // RampUpXPos: z=1−x on the asset; after Rz(π/2) the outward
            // slope normal is (0,+1,+1)/√2.
            assert_eq!(normal, [0, 0x39a8, 0x39a8, 0], "ramp normal at x={x}");
            assert_eq!(b[pixel * 8 + 3] & 0x80, 0, "ramp normal Y sign");
        }
    }

    // Looking horizontally at the negative-Y side exposes the half-face.
    // A high pixel in its low-X half is inside; the high-X half is empty there.
    let eye = pose.transform_point(DVec3::new(f64::from(X), -13.25, 0.5) * METERS_PER_VOXEL);
    let view_projection = camera_relative_ortho(rotation * DVec3::Y, DVec3::Z);
    let transform = FrameTransform::new(pose, eye, view_projection).unwrap();
    draw.upload_transforms(&ctx.queue, std::iter::once((&mut entity, &transform)));
    render(&ctx, &draw, &entity, &batch, &target);
    let a = texture(&ctx, &target, 0);
    let pixel = |x: usize, y: usize| &a[(y * 64 + x) * 4..][..4];
    assert_eq!(pixel(41, 30), color(47), "occupied half-face");
    assert_eq!(pixel(46, 29), [0, 0, 0, 255], "unoccupied half-face");

    target.resize(&ctx.device, 96, 80);
    render(&ctx, &draw, &entity, &batch, &target);
    let fill_depth = depth(&ctx, &target);
    draw.set_wireframe(true);
    render(&ctx, &draw, &entity, &batch, &target);
    assert!(depth(&ctx, &target) == fill_depth);
    assert!(draw.surface.wire.get().is_some());
    let overlay = texture(&ctx, &target, 0);
    assert!(
        overlay.as_chunks::<4>().0.contains(&[255, 255, 0, 255]),
        "quad edges"
    );
    assert!(
        overlay.as_chunks::<4>().0.contains(&[255, 0, 255, 255]),
        "template edges"
    );
    draw.set_wireframe(false);

    // Faulted compiler replay retains old, otherwise drawable raw words. Both
    // host admission and the GPU batch footer must reject their publication.
    let faulted = run_compiler(Capacity::default());
    assert_eq!(faulted.faults, CAPACITY_FAULT);
    let rejected = storage(&ctx, "test rejected draw records", bytes, U::empty());
    assert!(
        draw.bind_batch(rejected.as_entire_buffer_binding(), faulted)
            .is_err()
    );
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    assert!(compact(&mut enc, &draw, &rejected, faulted).is_err());
    compact(&mut enc, &draw, &rejected, total).unwrap(); // simulate stale host footer
    ctx.submit([enc.finish()]);
    let rejected = draw
        .bind_batch(rejected.as_entire_buffer_binding(), total)
        .unwrap();
    render(&ctx, &draw, &entity, &rejected, &target);
    assert!(
        texture(&ctx, &target, 0)
            .as_chunks::<4>()
            .0
            .iter()
            .all(|p| *p == [0, 0, 0, 255]),
        "GPU footer validation"
    );
}

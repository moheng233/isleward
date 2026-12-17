use super::*;
use crate::gpu::material::{Material, Surface, Tile};

const GRASS: Material = Material {
    slot: 217,
    color: [0.18, 0.43, 0.12],
    surface: Surface::Grass {
        height_voxels: 0.34,
    },
};
const SOIL: Material = Material {
    slot: 0,
    color: [0.27, 0.16, 0.08],
    surface: Surface::Tiled {
        tile: Tile::Soil,
        period_voxels: 16,
    },
};

#[test]
fn grass_has_texture_on_all_six_faces_without_changing_depth_or_normals() {
    let ctx = HeadlessContext::create().unwrap();
    let mut scene = GpuScene::with_materials(&ctx.device, &ctx.queue, &[GRASS]).unwrap();
    let mut reference = GpuScene::new(&ctx.device).unwrap();
    let model = cube(GRASS.slot);
    let target = GBuffer::new(&ctx.device, 256, 256);
    for forward in [
        DVec3::X,
        DVec3::Y,
        DVec3::Z,
        -DVec3::X,
        -DVec3::Y,
        -DVec3::Z,
    ] {
        let up = if forward.z == 0. { DVec3::Z } else { DVec3::Y };
        let capture = |scene: &mut GpuScene| {
            let entity = SceneEntity {
                id: LogicalEntityId(1),
                model: &model,
                pose: RigidPose::default(),
            };
            scene
                .prepare(
                    &ctx.device,
                    &ctx.queue,
                    &[entity],
                    DVec3::splat(0.0625) - forward,
                    camera_relative_ortho(forward, up),
                )
                .unwrap();
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            scene.draw(&mut enc, &target);
            ctx.submit([enc.finish()]);
            [
                texture(&ctx, &target, 0),
                texture(&ctx, &target, 1),
                depth(&ctx, &target),
            ]
        };
        let a = capture(&mut scene);
        let b = capture(&mut reference);
        assert!(a[1..] == b[1..], "{forward:?}");
        let mut greens = std::collections::BTreeSet::new();
        for (pixel, original) in a[0].as_chunks::<4>().0.iter().zip(b[0].as_chunks::<4>().0) {
            assert_eq!(pixel[3], original[3]);
            if pixel[3] == GRASS.slot {
                assert!(pixel[1] > pixel[0] && pixel[1] > pixel[2]);
                greens.insert(pixel[1]);
            }
        }
        assert!(greens.len() > 4, "{forward:?}: {greens:?}");
        assert_eq!(scene.stats().extended_records, 6);
    }
}

#[test]
fn grass_lawn_has_detail_without_a_repeating_brightness_grid() {
    const W: usize = 1024;
    const H: usize = 768;
    let ctx = HeadlessContext::create().unwrap();
    let mut scene = GpuScene::with_materials(&ctx.device, &ctx.queue, &[GRASS]).unwrap();
    let target = GBuffer::new(&ctx.device, W as u32, H as u32);
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    edit.fill(
        I3::new(-48, -32, -1),
        I3::new(47, 31, -1),
        Symbol::cube(GRASS.slot),
    )
    .unwrap();
    edit.publish();
    for px in [42., 12.] {
        let entity = SceneEntity {
            id: LogicalEntityId(1),
            model: &model,
            pose: RigidPose::default(),
        };
        let zoom = DMat4::from_scale(DVec3::new(8. * px / W as f64, 8. * px / H as f64, 1.));
        scene
            .prepare(
                &ctx.device,
                &ctx.queue,
                &[entity],
                DVec3::Z * 12.,
                zoom * camera_relative_ortho(-DVec3::Z, DVec3::Y),
            )
            .unwrap();
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        scene.draw(&mut enc, &target);
        ctx.submit([enc.finish()]);
        check_grass_brightness::<W, H>(&texture(&ctx, &target, 0), px);
    }
}

fn check_grass_brightness<const W: usize, const H: usize>(rgba: &[u8], px: f64) {
    let mut blocks = vec![vec![0.; W / 8]; H / 8];
    let mut detail = 0_u64;
    for (y, row) in rgba.as_chunks::<4>().0.chunks_exact(W).enumerate() {
        for (x, p) in row.iter().enumerate() {
            assert_eq!(p[3], GRASS.slot);
            blocks[y / 8][x / 8] += f64::from(p[1]);
        }
        detail += row
            .windows(2)
            .map(|p| u64::from(p[0][1].abs_diff(p[1][1])))
            .sum::<u64>();
    }
    assert!(
        detail > (W * H * 4) as u64,
        "lost grass detail at {px} px/voxel"
    );
    // Isolate spots from both individual blades and the broad meadow tint.
    let spot = |x: usize, y: usize| {
        4. * blocks[y][x]
            - blocks[y][x - 2]
            - blocks[y][x + 2]
            - blocks[y - 2][x]
            - blocks[y + 2][x]
    };
    for lag in 6..=48 {
        for (dx, dy) in [(lag, 0), (0, lag)] {
            let (mut dot, mut power) = (0., 0.);
            for y in 2..H / 8 - 2 - dy {
                for x in 2..W / 8 - 2 - dx {
                    let a = spot(x, y);
                    let b = spot(x + dx, y + dy);
                    dot += a * b;
                    power += a * a + b * b;
                }
            }
            let score = 2. * dot / power;
            assert!(
                score < 0.2,
                "{px} px/voxel: shift=({},{}) correlation={score}",
                dx * 8,
                dy * 8
            );
        }
    }
}

#[test]
fn grass_phase_survives_signed_page_edges_and_camera_rebasing() {
    let ctx = HeadlessContext::create().unwrap();
    let mut scene = GpuScene::with_materials(&ctx.device, &ctx.queue, &[GRASS]).unwrap();
    let target = GBuffer::new(&ctx.device, 256, 256);
    let mut capture = |at: I3| {
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        edit.fill(
            at - I3::new(4, 4, 1),
            at + I3::new(3, 3, -1),
            Symbol::cube(GRASS.slot),
        )
        .unwrap();
        edit.publish();
        let entity = SceneEntity {
            id: LogicalEntityId(1),
            model: &model,
            pose: RigidPose::default(),
        };
        scene
            .prepare(
                &ctx.device,
                &ctx.queue,
                &[entity],
                at.as_dvec3() * METERS_PER_VOXEL + DVec3::Z * 0.25,
                camera_relative_ortho(-DVec3::Z, DVec3::Y),
            )
            .unwrap();
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        scene.draw(&mut enc, &target);
        ctx.submit([enc.finish()]);
        let pixels = texture(&ctx, &target, 0);
        assert!(pixels.as_chunks::<4>().0.iter().all(|p| p[3] == GRASS.slot));
        pixels
    };
    let origin = capture(I3::ZERO);
    assert!(origin == capture(I3::new(1 << 26, -(1 << 26), 256)));
}

#[test]
fn mixed_page_splits_both_streams_by_complexity_not_material() {
    let ctx = HeadlessContext::create().unwrap();
    let mut scene = GpuScene::with_materials(&ctx.device, &ctx.queue, &[GRASS, SOIL]).unwrap();
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    for (x, slot) in [(29, 7), (31, SOIL.slot), (32, GRASS.slot), (34, 7)] {
        edit.set(I3::new(x, 1, 1), Symbol::cube(slot)).unwrap();
        edit.set(I3::new(x, 3, 1), Symbol::from_geometry(2, slot))
            .unwrap();
    }
    edit.publish();
    let entity = SceneEntity {
        id: LogicalEntityId(1),
        model: &model,
        pose: RigidPose::default(),
    };
    scene
        .prepare(
            &ctx.device,
            &ctx.queue,
            &[entity],
            DVec3::new(4., 0.25, 1.),
            camera_relative_ortho(-DVec3::Z, DVec3::Y),
        )
        .unwrap();
    let entity = &scene.entities[&1];
    let batches = &entity.pages[&[0, 0, 0]].batches;
    assert_eq!(batches.len(), 1);
    let mut merged = batches[0].clone();
    for template in [false, true] {
        assert_eq!(
            merged
                .ranges(template, false)
                .map(|r| r.bucket)
                .collect::<Vec<_>>(),
            [Bucket::Simple, Bucket::Extended]
        );
    }
    merged.runs = [const { Runs::Whole(Bucket::Extended) }; 2];
    let target = GBuffer::new(&ctx.device, 128, 128);
    let capture = |batch: &BatchDraw| {
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        let (draws, _) = scene.draw.render(
            &mut enc,
            &target,
            std::iter::once((&entity.draw, batch)),
            None,
        );
        ctx.submit([enc.finish()]);
        (
            draws,
            [
                texture(&ctx, &target, 0),
                texture(&ctx, &target, 1),
                depth(&ctx, &target),
            ],
        )
    };
    let (draws, split) = capture(&batches[0]);
    let (full_draws, full) = capture(&merged);
    assert_eq!((draws, full_draws), (4, 2));
    assert!(split == full);
    for slot in [GRASS.slot, SOIL.slot, 7] {
        assert!(split[0].as_chunks::<4>().0.iter().any(|p| p[3] == slot));
    }
}

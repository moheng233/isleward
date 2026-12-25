use super::*;
use crate::gpu::material::{Material, Surface, Tile, TileMapping, rgb_png};

const EXTENDED: Material = Material {
    slot: 217,
    color: [0.18, 0.43, 0.12],
    surface: Surface::Probe,
};
const TILED: Material = Material {
    slot: 0,
    color: [0.27, 0.16, 0.08],
    surface: Surface::Tiled {
        tile: Tile::Checker,
        period_voxels: 16,
        mapping: TileMapping::Repeat,
        sheen: 0.,
    },
};

#[test]
fn extended_surface_has_texture_on_all_six_faces_without_changing_depth_or_normals() {
    let ctx = HeadlessContext::create().unwrap();
    let mut scene = GpuScene::with_materials(&ctx.device, &ctx.queue, &[EXTENDED]).unwrap();
    let mut reference = GpuScene::new(&ctx.device).unwrap();
    let model = cube(EXTENDED.slot);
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
            if pixel[3] == EXTENDED.slot {
                assert!(pixel[1] > pixel[0] && pixel[1] > pixel[2]);
                greens.insert(pixel[1]);
            }
        }
        assert!(greens.len() > 4, "{forward:?}: {greens:?}");
        // The probe encodes V in red. The camera shows the center cell at 32 px.
        let v = |x: usize, y: usize| a[0][(y * 256 + x) * 4];
        assert_eq!(v(120, 120), v(136, 120), "{forward:?}");
        assert!(v(120, 120) > v(120, 136), "{forward:?}");
        assert_eq!(scene.stats().extended_records, 6);
    }
}

fn plane(ctx: &HeadlessContext, material: Material) -> impl FnMut(I3) -> Vec<u8> + '_ {
    let mut scene = GpuScene::with_materials(&ctx.device, &ctx.queue, &[material]).unwrap();
    let target = GBuffer::new(&ctx.device, 256, 256);
    move |at: I3| {
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        edit.fill(
            at - I3::new(4, 4, 1),
            at + I3::new(3, 3, -1),
            Symbol::cube(material.slot),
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
        let pixels = texture(ctx, &target, 0);
        assert!(
            pixels
                .as_chunks::<4>()
                .0
                .iter()
                .all(|p| p[3] == material.slot)
        );
        pixels
    }
}

#[test]
fn tiled_phase_survives_signed_page_edges_and_camera_rebasing() {
    let ctx = HeadlessContext::create().unwrap();
    let mut capture = plane(&ctx, TILED);
    let origin = capture(I3::ZERO);
    assert!(origin == capture(I3::new(1 << 26, -(1 << 26), 256)));
    assert!(origin == capture(I3::X * 16));
}

fn max_red_step(pixels: &[u8]) -> [u8; 2] {
    let mut step = [0, 0];
    for y in 1..256 {
        for x in 1..256 {
            let i = 4 * (y * 256 + x);
            step[0] = step[0].max(pixels[i].abs_diff(pixels[i - 4]));
            step[1] = step[1].max(pixels[i].abs_diff(pixels[i - 4 * 256]));
        }
    }
    step
}

#[test]
fn patches_are_continuous_at_wrap_and_do_not_repeat_at_the_tile_or_page_period() {
    let ctx = HeadlessContext::create().unwrap();
    for mapping in [TileMapping::MirrorPatchesU, TileMapping::QuarterTurnPatches] {
        let mut capture = plane(
            &ctx,
            Material {
                slot: 37,
                surface: Surface::Tiled {
                    tile: Tile::Checker,
                    period_voxels: 16,
                    mapping,
                    sheen: 0.,
                },
                ..TILED
            },
        );
        let origin = capture(I3::ZERO);
        assert!(origin != capture(16 * I3::X));
        assert!(origin != capture(256 * I3::Y));
        assert!(origin == capture(I3::new(1 << 26, -(1 << 26), 256)));
        for at in [I3::ZERO, I3::new(-2048, 2048, 0), I3::new(4, -4, 0)] {
            // A filtered two-texel checker varies slowly even across a triangle diagonal.
            let steps = max_red_step(&capture(at));
            assert!(
                steps.into_iter().all(|d| d <= 4),
                "{mapping:?} {at}: {steps:?}"
            );
        }
    }
}

#[test]
fn only_quarter_turn_patches_rotate_bands_and_constant_channels_stay_flat() {
    static BANDS: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
    let png = BANDS.get_or_init(|| {
        let pixels: Vec<_> = (0..512 * 512)
            .flat_map(|i| [if i / 512 / 16 % 2 == 0 { 80 } else { 212 }, 128, 32])
            .collect();
        rgb_png(512, 512, &pixels)
    });
    let ctx = HeadlessContext::create().unwrap();
    for mapping in [TileMapping::MirrorPatchesU, TileMapping::QuarterTurnPatches] {
        let mut capture = plane(
            &ctx,
            Material {
                slot: 59,
                color: [1.; 3],
                surface: Surface::Tiled {
                    tile: Tile::SrgbPng(png),
                    period_voxels: 4,
                    mapping,
                    sheen: 0.,
                },
            },
        );
        let pixels = capture(I3::ZERO);
        assert!(pixels.as_chunks::<4>().0.iter().all(|p| p[1] == 55));
        let [du, dv] = max_red_step(&pixels);
        assert!(dv > 60, "{mapping:?}: {du} {dv}");
        assert_eq!(
            du > 60,
            mapping == TileMapping::QuarterTurnPatches,
            "{mapping:?}: {du} {dv}"
        );
    }
}

#[test]
fn mixed_page_splits_both_streams_by_complexity_not_material() {
    let ctx = HeadlessContext::create().unwrap();
    let mut scene = GpuScene::with_materials(&ctx.device, &ctx.queue, &[EXTENDED, TILED]).unwrap();
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    for (x, slot) in [(29, 7), (31, TILED.slot), (32, EXTENDED.slot), (34, 7)] {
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
    for slot in [EXTENDED.slot, TILED.slot, 7] {
        assert!(split[0].as_chunks::<4>().0.iter().any(|p| p[3] == slot));
    }
}

use super::{AntiAliasing, VoxelView};
use crate::{
    camera::Camera,
    gpu::{
        compiled::{GpuScene, SceneEntity},
        test_support::headless::HeadlessContext,
    },
};
use bootstarp_render::{
    profile::GpuBatch,
    scene::{LogicalEntityId, RigidPose},
};
use voxel::{I3, Shape, Symbol, VoxelModel};

#[test]
fn transparent_voxels_follow_aa_resize_format_and_visibility_without_writing_depth() {
    use crate::gpu::material::{Material, Surface};
    use AntiAliasing::{Fxaa, Off, Smaa};
    use glam::{DQuat, DVec3};
    use render_view::GeometryPass;
    use wgpu::TextureFormat::{Bgra8UnormSrgb, Rgba8UnormSrgb};

    let gpu = HeadlessContext::create().unwrap();
    let d = &gpu.device;
    let pane = Material {
        slot: 255,
        color: [0.18, 0.58, 0.74],
        surface: Surface::Glass,
    };
    let mut scene = GpuScene::with_materials(d, &gpu.queue, &[pane]).unwrap();
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    edit.set(I3::ZERO, Symbol::cube(pane.slot)).unwrap();
    edit.publish();
    let center = DVec3::splat(0.0625);
    let mut camera = Camera::new(center);
    camera.position = center - DVec3::Y * 0.5;
    camera.look_at(center);
    for format in [Rgba8UnormSrgb, Bgra8UnormSrgb] {
        let mut view = VoxelView::new(d, format, 96, 80);
        for (aa, ao, w, h) in [
            (Smaa, true, 96, 80),
            (Fxaa, false, 83, 61),
            (Off, false, 64, 64),
        ] {
            view.set_anti_aliasing(d, aa);
            view.ao_enabled = ao;
            view.resize(d, w, h);
            camera.resize(w, h);
            let projection = camera.view_projection().unwrap();
            let size = view.gbuffer().size();
            let output = d.create_texture(&wgpu::TextureDescriptor {
                label: Some("glass over sky"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                texture_binding_view_dimension: None,
                view_formats: &[],
            });
            let target = output.create_view(&Default::default());
            let mut sample = |model: &VoxelModel, x: f64| {
                let entity = SceneEntity {
                    id: LogicalEntityId(1),
                    model,
                    pose: RigidPose::new(DVec3::X * x, DQuat::IDENTITY).unwrap(),
                };
                scene
                    .prepare(d, &gpu.queue, &[entity], camera.position, projection)
                    .unwrap();
                assert_eq!(scene.has_transparency(), x == 0.);
                let mut enc = d.create_command_encoder(&Default::default());
                view.encode(
                    &scene,
                    projection,
                    &gpu.queue,
                    &mut enc,
                    &target,
                    &mut GpuBatch::default(),
                    Default::default(),
                );
                gpu.submit([enc.finish()]);
                let color = gpu.read_back_texture(&output, size, 4).unwrap();
                let depth = gpu
                    .read_back_texture(view.gbuffer().depth_view().texture(), size, 4)
                    .unwrap();
                assert!(depth.iter().all(|&byte| byte == 0));
                [h / 2 - 3, h / 2 + 3].map(|y| {
                    let offset = ((y * w + w / 2) * 4) as usize;
                    <[u8; 4]>::try_from(&color[offset..offset + 4]).unwrap()
                })
            };
            let [empty, glass] = [128., 0.].map(|x| sample(&model, x));
            assert_ne!(empty, glass, "{format:?} {aa:?}");
            assert_eq!((empty[0][3], glass[0][3]), (255, 255));
            if format == Bgra8UnormSrgb && aa == Off {
                // 一条射线穿过前坡，另一条只穿过后窗，两者各应混合一次。
                for shape in [
                    Shape::RampUpXPos,
                    Shape::RampUpXNeg,
                    Shape::RampDownXPos,
                    Shape::RampDownXNeg,
                ] {
                    let mut edit = model.begin_edit();
                    edit.set(I3::NEG_Y, Symbol::from_geometry(shape.as_u8(), pane.slot))
                        .unwrap();
                    edit.publish();
                    assert_eq!(sample(&model, 0.), glass, "{shape:?}");
                }
            } else {
                assert_eq!(scene.stats().compiled_chunks, 1);
            }
        }
    }
}

#[test]
fn default_ao_and_resize_rebind_both_lighting_modes_without_recompilation() {
    use AntiAliasing::{Fxaa, Off, Smaa};

    let gpu = HeadlessContext::create().unwrap();
    let d = &gpu.device;
    let mut scene = GpuScene::new(d).unwrap();
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    edit.set(I3::ZERO, Symbol::from_geometry(1, 20)).unwrap();
    edit.publish();
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut view = VoxelView::new(d, format, 65, 47);
    let mut camera = Camera::new(glam::DVec3::ZERO);
    assert!(view.ao_enabled);
    assert_eq!(view.anti_aliasing(), AntiAliasing::default());
    for (w, h, ao, aa) in [
        (65, 47, true, Off),
        (65, 47, true, Smaa),
        (32, 21, false, Smaa),
        (1, 1, true, Smaa),
        (1, 1, false, Fxaa),
        (32, 21, true, Fxaa),
        (65, 47, false, Off),
    ] {
        camera.resize(w, h);
        view.set_anti_aliasing(d, aa);
        view.resize(d, w, h);
        view.ao_enabled = ao;
        let output = d
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("shared view smoke"),
                size: view.gbuffer().size(),
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                texture_binding_view_dimension: None,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let projection = camera.view_projection().unwrap();
        let entity = SceneEntity {
            id: LogicalEntityId(1),
            model: &model,
            pose: RigidPose::default(),
        };
        scene
            .prepare(d, &gpu.queue, &[entity], camera.position, projection)
            .unwrap();
        let mut enc = d.create_command_encoder(&Default::default());
        view.encode(
            &scene,
            projection,
            &gpu.queue,
            &mut enc,
            &output,
            &mut GpuBatch::default(),
            Default::default(),
        );
        let index = gpu.submit([enc.finish()]);
        d.poll(wgpu::PollType::Wait {
            submission_index: Some(index),
            timeout: Some(std::time::Duration::from_secs(10)),
        })
        .unwrap();
        assert_eq!(scene.stats().compiled_chunks, 1);
    }
}

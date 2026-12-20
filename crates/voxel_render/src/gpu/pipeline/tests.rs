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
use voxel::{I3, Symbol, VoxelModel};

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

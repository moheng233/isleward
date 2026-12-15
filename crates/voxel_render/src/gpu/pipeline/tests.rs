use super::*;
use crate::{
    camera::Camera,
    gpu::{compiled::SceneEntity, test_support::headless::HeadlessContext},
};
use bootstarp_render::scene::{LogicalEntityId, RigidPose};
use voxel::{I3, Symbol, VoxelModel};

#[test]
#[cfg(not(target_family = "wasm"))]
fn default_ao_and_resize_rebind_both_lighting_modes_without_recompilation() {
    let gpu = HeadlessContext::create().unwrap();
    let d = &gpu.device;
    let mut scene = GpuScene::new(d).unwrap();
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    edit.set(I3::ZERO, Symbol::from_geometry(1, 20)).unwrap();
    edit.publish();
    let mut camera = Camera::new(glam::DVec3::ZERO);
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut view = VoxelView::new(d, format, 65, 47);
    assert!(view.ao_enabled);
    for (w, h, ao) in [
        (65, 47, true),
        (32, 21, false),
        (32, 21, true),
        (1, 1, true),
        (65, 47, false),
    ] {
        camera.resize(w, h);
        view.resize(d, w, h);
        view.ao_enabled = ao;
        let guide = view.ao.output().texture();
        assert_eq!(
            (guide.width(), guide.height()),
            (w.div_ceil(2), h.div_ceil(2))
        );
        assert!(
            view.gbuffer()
                .depth_view()
                .texture()
                .usage()
                .contains(wgpu::TextureUsages::TEXTURE_BINDING)
        );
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

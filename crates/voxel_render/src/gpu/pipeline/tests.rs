use super::*;
use crate::{
    camera::Camera,
    gpu::{compiled::SceneEntity, test_support::headless::HeadlessContext},
};
use bootstarp_render::scene::{LogicalEntityId, RigidPose};
use voxel::{I3, Symbol, VoxelModel};
use wgpu::{TextureFormat, TextureUsages};

fn texture_desc(
    label: &str,
    size: wgpu::Extent3d,
    format: TextureFormat,
    usage: TextureUsages,
) -> wgpu::TextureDescriptor<'_> {
    wgpu::TextureDescriptor {
        label: Some(label),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        texture_binding_view_dimension: None,
        view_formats: &[],
    }
}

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
    let format = TextureFormat::Rgba8UnormSrgb;
    let view = VoxelView::new(d, format, 65, 47);
    assert!(view.ao_enabled);
    assert_eq!(view.anti_aliasing(), AntiAliasing::default());
    exercise_view(&gpu, &mut scene, &model, view, GBufferLayout::Surface);
    let uv = VoxelView::with_layout(d, format, 65, 47, AntiAliasing::Off, GBufferLayout::WithUv);
    exercise_view(&gpu, &mut scene, &model, uv, GBufferLayout::WithUv);
}

#[cfg(not(target_family = "wasm"))]
fn exercise_view(
    gpu: &HeadlessContext,
    scene: &mut GpuScene,
    model: &VoxelModel,
    mut view: VoxelView,
    layout: GBufferLayout,
) {
    use AntiAliasing::{Fxaa, Off, Smaa};
    let d = &gpu.device;
    let mut camera = Camera::new(glam::DVec3::ZERO);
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
        let target = view.gbuffer();
        assert_eq!(target.layout(), layout);
        match layout {
            GBufferLayout::Surface => {
                assert_eq!(target.color_textures().len(), 2);
                assert!(target.uv_view().is_none());
            }
            GBufferLayout::WithUv => {
                assert_eq!(target.color_textures().len(), 3);
                assert_eq!(target.uv_view().unwrap().texture().size(), target.size());
            }
        }
        view.ao_enabled = ao;
        assert_eq!(view.anti_aliasing(), aa);
        assert_eq!(view.aa.is_none(), aa == Off);
        if let Some(filter) = &view.aa {
            assert_eq!(filter.scene.texture().size(), view.gbuffer().size());
        }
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
                .contains(TextureUsages::TEXTURE_BINDING)
        );
        let output = d
            .create_texture(&texture_desc(
                "shared view smoke",
                view.gbuffer().size(),
                view.format,
                TextureUsages::RENDER_ATTACHMENT,
            ))
            .create_view(&Default::default());
        let projection = camera.view_projection().unwrap();
        let entity = SceneEntity {
            id: LogicalEntityId(1),
            model,
            pose: RigidPose::default(),
        };
        scene
            .prepare(d, &gpu.queue, &[entity], camera.position, projection)
            .unwrap();
        let mut enc = d.create_command_encoder(&Default::default());
        view.encode(
            scene,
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

#[cfg(not(target_family = "wasm"))]
#[test]
fn aa_smooths_equal_luma_stairs_in_linear_light_and_preserves_flat_surfaces() {
    let gpu = HeadlessContext::create().unwrap();
    let d = &gpu.device;
    let size = wgpu::Extent3d {
        width: 97,
        height: 65,
        depth_or_array_layers: 1,
    };
    let format = TextureFormat::Rgba8UnormSrgb;
    let pattern = Resolve::fullscreen(
        d,
        format,
        "equal luma stairs",
        r#"
        @fragment fn fs_main(@builtin(position) p: vec4f) -> @location(0) vec4f {
            let red = 4 * i32(p.y) - i32(p.x) >= 64;
            return select(vec4f(0., 0.072272, 0., 1.), vec4f(1., 0., 0., 1.), red);
        }"#,
    );
    let output = d.create_texture(&texture_desc(
        "AA readback",
        size,
        format,
        TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
    ));
    let linear = |v: u8| {
        let c = f32::from(v) / 255.;
        if c < 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    for mode in [AntiAliasing::Smaa, AntiAliasing::Fxaa] {
        let filter = aa::Filter::new(d, format, size, mode).unwrap();
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &filter.scene,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Default::default(),
                })],
                ..Default::default()
            });
            pass.set_pipeline(&pattern);
            pass.draw(0..3, 0..1);
        }
        filter.encode(
            &mut enc,
            &output.create_view(&Default::default()),
            &mut GpuBatch::default(),
            None,
        );
        gpu.submit([enc.finish()]);
        let pixels = gpu.read_back_texture(&output, size, 4).unwrap();
        let mut squared = 0.;
        let mut original = 0.;
        for (i, &[r, g, b, a]) in pixels.as_chunks::<4>().0.iter().enumerate() {
            let (x, y) = (i as i32 % 97, i as i32 / 97);
            let distance = 4 * y - x - 64;
            assert_eq!((b, a), (0, 255));
            assert!((linear(r) + linear(g) / linear(76) - 1.).abs() < 0.03);
            if distance.abs() > 8 {
                assert_eq!((r, g), if distance > 0 { (255, 0) } else { (0, 76) });
            }
            // A centre-sampled step lies halfway between the last green and first red pixel.
            let coverage = (0.5 + (distance as f32 + 0.5) / 4.).clamp(0., 1.);
            squared += (linear(r) - coverage).powi(2);
            original += (f32::from(distance >= 0) - coverage).powi(2);
        }
        assert!(squared < original, "{mode:?}: {squared} >= {original}");
    }
}

fn unit_depth_visibility(x: u32, y: u32, width: u32, guides: &[[u8; 4]]) -> f32 {
    let (mut sum, mut weights) = (0., 0.);
    for (j, &[ao, _, _, z]) in guides.iter().enumerate() {
        let (u, v) = (j as u32 % width, j as u32 / width);
        if z != 255 || u.abs_diff(x / 2) > 1 || v.abs_diff(y / 2) > 1 {
            continue;
        }
        let d2 = x.abs_diff(2 * u).pow(2) + y.abs_diff(2 * v).pow(2);
        let weight = 1. / (24 + d2) as f32;
        sum += weight * f32::from(ao) / 255.;
        weights += weight;
    }
    1. - (1.4 * sum / f32::max(0.001, weights)).min(0.58)
}

#[test]
#[cfg(not(target_family = "wasm"))]
fn ao_resolve_counts_only_in_bounds_matching_guides_once() {
    use wgpu::util::{BufferInitDescriptor, DeviceExt, TextureDataOrder};

    let gpu = HeadlessContext::create().unwrap();
    let d = &gpu.device;
    let shader = concat!(
        include_str!("ambient.wgsl"),
        r#"
        @fragment fn fs_main(@builtin(position) p: vec4f) -> @location(0) f32 {
            return visibility(vec2i(p.xy), vec3f(0., 0., 1.));
        }"#
    );
    let pipeline = Resolve::fullscreen(d, TextureFormat::R32Float, "AO resolve", shader);
    let camera = d.create_buffer_init(&BufferInitDescriptor {
        label: Some("unit eye depth"),
        contents: bytemuck::bytes_of(&glam::Mat4::IDENTITY.to_cols_array()),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    for (w, h) in [(9, 7), (8, 6), (1, 7), (8, 1), (2, 2), (1, 1)] {
        let target = GBuffer::with_sampled_depth(d, w, h);
        let half = wgpu::Extent3d {
            width: w.div_ceil(2),
            height: h.div_ceil(2),
            depth_or_array_layers: 1,
        };
        let guides: Vec<[u8; 4]> = (0..half.width * half.height)
            .map(|i| match i {
                0 if w == 2 => [64, 0, 0, 255],
                0 => [255, 255, 0, 0],
                2 => [255, 0, 0, 128],
                _ => [((i * 37) % 101) as u8, 0, 0, 255],
            })
            .collect();
        let guide = d.create_texture_with_data(
            &gpu.queue,
            &texture_desc(
                "AO guides",
                half,
                TextureFormat::Rgba8Unorm,
                TextureUsages::TEXTURE_BINDING,
            ),
            TextureDataOrder::LayerMajor,
            bytemuck::cast_slice(&guides),
        );
        let output = d.create_texture(&texture_desc(
            "AO visibility",
            target.size(),
            TextureFormat::R32Float,
            TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        ));
        let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                texture(2, target.depth_view()),
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: camera.as_entire_binding(),
                },
                texture(4, &guide.create_view(&Default::default())),
            ],
        });
        let resolve = Resolve {
            pipeline: pipeline.clone(),
            bind,
        };
        let mut enc = d.create_command_encoder(&Default::default());
        resolve.draw_with_timestamp_writes(
            &mut enc,
            &output.create_view(&Default::default()),
            None,
        );
        gpu.submit([enc.finish()]);
        let pixels = gpu.read_back_texture(&output, target.size(), 4).unwrap();
        for (i, bytes) in pixels.as_chunks::<4>().0.iter().enumerate() {
            let (x, y) = (i as u32 % w, i as u32 / w);
            let expected = unit_depth_visibility(x, y, half.width, &guides);
            let actual = f32::from_ne_bytes(*bytes);
            assert!(
                (actual - expected).abs() < 1e-5,
                "{w}x{h} ({x},{y}): {actual} != {expected}"
            );
        }
    }
}

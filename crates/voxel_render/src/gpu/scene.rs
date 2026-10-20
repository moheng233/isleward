use std::collections::{HashMap, HashSet};

use bootstarp_render::scene::RenderHandle;
use glam::{DMat4, DVec3, Mat4, Vec3};

use super::{GBuffer, GpuEntityBuffers, RectDrawPipeline, TemplateDrawPipeline};
use crate::{
    cpu::BuildToken,
    scene::{CellCoord, MeshArtifact, METERS_PER_VOXEL, VoxelScene, VoxelSceneError},
};

struct GpuCell {
    source: std::sync::Arc<MeshArtifact>,
    buffers: GpuEntityBuffers,
    uniform: wgpu::Buffer,
    rect_bind: wgpu::BindGroup,
    template_bind: wgpu::BindGroup,
    visible: bool,
}

pub struct SceneRenderer {
    rect: RectDrawPipeline,
    template: TemplateDrawPipeline,
    wireframe: Option<(RectDrawPipeline, TemplateDrawPipeline)>,
    wireframe_enabled: bool,
    geometries: HashMap<(RenderHandle, CellCoord), GpuCell>,
    pub uploaded_cells: u64,
    pub uploads: u64,
    pub visible_cells: usize,
}

impl SceneRenderer {
    pub fn new(device: &wgpu::Device) -> Self {
        Self {
            rect: RectDrawPipeline::new(device),
            template: TemplateDrawPipeline::new(device),
            wireframe: None,
            wireframe_enabled: false,
            geometries: HashMap::new(),
            uploaded_cells: 0,
            uploads: 0,
            visible_cells: 0,
        }
    }

    pub fn set_wireframe(&mut self, device: &wgpu::Device, enabled: bool) {
        if enabled && self.wireframe.is_none() {
            self.wireframe = Some((
                RectDrawPipeline::wireframe(device),
                TemplateDrawPipeline::wireframe(device),
            ));
        }
        self.wireframe_enabled = enabled;
    }

    pub fn wireframe_enabled(&self) -> bool {
        self.wireframe_enabled
    }

    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &VoxelScene,
        entities: &[RenderHandle],
        camera: DVec3,
        view_projection: DMat4,
    ) -> Result<(), VoxelSceneError> {
        let mut active = HashSet::new();
        self.visible_cells = 0;
        for &entity in entities {
            let instance = scene.instances.get(entity)?;
            let Some(handle) = instance.geometry else {
                continue;
            };
            let geometry = scene
                .geometry(handle)
                .expect("active geometry must be resident on CPU");
            if geometry.cells.iter().any(|cell| {
                cell.material_groups().iter().any(|group| {
                    group.key.render_class != voxel::surface_ir::codec::RenderClass::Opaque
                })
            }) {
                return Err(VoxelSceneError::UnsupportedMaterialInterface);
            }
            let visible: HashSet<_> = scene.visible_cells(entity, camera, view_projection)?.into_iter().collect();
            self.visible_cells += visible.len();
            let mut uploaded = false;
            for (index, cell) in geometry.cells.iter().enumerate() {
                let key = (entity, cell.cell);
                active.insert(key);
                if self.geometries.get(&key).is_none_or(|gpu| !std::sync::Arc::ptr_eq(&gpu.source, cell)) {
                        let buffers = GpuEntityBuffers::build(
                            device,
                            queue,
                            &cell.rects,
                            &cell.template,
                            &cell.keys,
                            BuildToken {
                                source_id: u64::from(entity.slot),
                                target_revision: geometry.revision,
                                dependency_revision: entity.generation,
                                build_epoch: handle.generation,
                            },
                        );
                        let uniform = RectDrawPipeline::create_frame_uniform_buffer(
                            device,
                            Mat4::IDENTITY.to_cols_array_2d(),
                            [0.0; 4],
                        );
                        let visible = RectDrawPipeline::create_identity_visible_buffer(
                            device,
                            queue,
                            buffers.rect_count,
                        );
                        let rect_bind = self
                            .rect
                            .create_bind_group(device, &uniform, &buffers, &visible);
                        let template_bind =
                            self.template.create_bind_group(device, &uniform, &buffers);
                        let gpu = GpuCell {
                            source: std::sync::Arc::clone(cell),
                            buffers,
                            uniform,
                            rect_bind,
                            template_bind,
                            visible: false,
                        };
                        self.geometries.insert(key, gpu);
                        self.uploaded_cells += 1;
                        uploaded = true;
                }
                let gpu = self.geometries.get_mut(&key).unwrap();
                gpu.visible = visible.contains(&index);
                if !gpu.visible {
                    continue;
                }
                let matrix = instance
                    .pose
                    .relative_matrix(camera, cell.cell.origin_meters())
                    * Mat4::from_scale(Vec3::splat(METERS_PER_VOXEL as f32));
                let data = RectDrawPipeline::instance_uniform_data(
                    view_projection.as_mat4().to_cols_array_2d(),
                    [0.0; 4],
                    matrix.to_cols_array_2d(),
                );
                queue.write_buffer(&gpu.uniform, 0, bytemuck::cast_slice(&data));
            }
            if uploaded {
                self.uploads += 1;
            }
        }
        self.geometries.retain(|handle, _| active.contains(handle));
        Ok(())
    }

    pub fn draw(&self, encoder: &mut wgpu::CommandEncoder, target: &GBuffer) {
        let colors = target.color_attachments(wgpu::Color::BLACK);
        let depth = target.depth_attachment();
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("D1 scene"),
            color_attachments: &colors,
            depth_stencil_attachment: Some(depth),
            occlusion_query_set: None,
            timestamp_writes: None,
            multiview_mask: None,
        });
        let mut handles: Vec<_> = self.geometries.keys().copied().collect();
        handles.sort_by_key(|(entity, cell)| (entity.slot, entity.generation, cell.0.to_array()));
        for &handle in &handles {
            let cell = &self.geometries[&handle];
                if !cell.visible {
                    continue;
                }
                self.rect.draw(&mut pass, &cell.rect_bind, &cell.buffers);
                self.template
                    .draw(&mut pass, &cell.template_bind, &cell.buffers);
        }
        if self.wireframe_enabled {
            let (rect, template) = self.wireframe.as_ref().unwrap();
            for handle in handles {
                let cell = &self.geometries[&handle];
                    if cell.visible {
                        rect.draw(&mut pass, &cell.rect_bind, &cell.buffers);
                        template.draw(&mut pass, &cell.template_bind, &cell.buffers);
                    }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::test_support::headless::HeadlessContext;
    use bootstarp_render::scene::{LogicalEntityId, RigidPose};
    use glam::{DQuat, IVec3};
    use voxel::{Shape, Symbol, VoxelModel};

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
            assert_eq!(renderer.visible_cells, 1);
            let mut encoder = ctx.device.create_command_encoder(&Default::default());
            renderer.draw(&mut encoder, &target);
            ctx.queue.submit([encoder.finish()]);
            let albedo = ctx
                .read_back_texture(target.color_textures()[0], target.size(), 4)
                .unwrap();
            let normals = ctx
                .read_back_texture(target.color_textures()[1], target.size(), 8)
                .unwrap();
            let pixels: Vec<_> = albedo
                .chunks_exact(4)
                .enumerate()
                .filter(|(_, pixel)| *pixel != [0, 0, 0, 255])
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
            ctx.queue.submit([encoder.finish()]);
            let outlined = ctx
                .read_back_texture(target.color_textures()[0], target.size(), 4)
                .unwrap();
            assert_ne!(outlined, albedo);
            assert!(
                outlined
                    .chunks_exact(4)
                    .any(|pixel| { pixel == [255, 255, 0, 255] || pixel == [255, 0, 255, 255] })
            );
            renderer.set_wireframe(&ctx.device, false);
            let mut encoder = ctx.device.create_command_encoder(&Default::default());
            renderer.draw(&mut encoder, &target);
            ctx.queue.submit([encoder.finish()]);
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
            ctx.queue.submit([encoder.finish()]);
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
}

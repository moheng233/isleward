use std::collections::{HashMap, HashSet};

use bootstarp_render::scene::{GeometryHandle, RenderHandle};
use glam::{DMat4, DVec3, Mat4, Vec3};

use super::{GBuffer, GpuEntityBuffers, RectDrawPipeline, TemplateDrawPipeline};
use crate::{
    cpu::BuildToken,
    scene::{METERS_PER_VOXEL, VoxelScene, VoxelSceneError},
};

struct GpuCell {
    buffers: GpuEntityBuffers,
    uniform: wgpu::Buffer,
    rect_bind: wgpu::BindGroup,
    template_bind: wgpu::BindGroup,
    visible: bool,
}

pub struct SceneRenderer {
    rect: RectDrawPipeline,
    template: TemplateDrawPipeline,
    geometries: HashMap<GeometryHandle, Vec<GpuCell>>,
    pub uploads: u64,
    pub visible_cells: usize,
}

impl SceneRenderer {
    pub fn new(device: &wgpu::Device) -> Self {
        Self {
            rect: RectDrawPipeline::new(device),
            template: TemplateDrawPipeline::new(device),
            geometries: HashMap::new(),
            uploads: 0,
            visible_cells: 0,
        }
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
            active.insert(handle);
            let geometry = scene
                .geometry(handle)
                .expect("active geometry must be resident on CPU");
            if !self.geometries.contains_key(&handle) {
                let cells = geometry
                    .cells
                    .iter()
                    .map(|cell| {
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
                        GpuCell {
                            buffers,
                            uniform,
                            rect_bind,
                            template_bind,
                            visible: false,
                        }
                    })
                    .collect();
                self.geometries.insert(handle, cells);
                self.uploads += 1;
            }
            let visible = scene.visible_cells(entity, camera, view_projection)?;
            self.visible_cells += visible.len();
            let gpu_cells = self.geometries.get_mut(&handle).unwrap();
            for (index, (gpu, cell)) in gpu_cells.iter_mut().zip(&geometry.cells).enumerate() {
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
        handles.sort_by_key(|handle| (handle.slot, handle.generation));
        for handle in handles {
            for cell in &self.geometries[&handle] {
                if !cell.visible {
                    continue;
                }
                self.rect.draw(&mut pass, &cell.rect_bind, &cell.buffers);
                self.template
                    .draw(&mut pass, &cell.template_bind, &cell.buffers);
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
            let request = scene
                .content_request(entity, model.snapshot())
                .unwrap()
                .unwrap();
            let geometry = scene.build(&request).unwrap();
            if shape == Shape::RampUpYPos {
                assert!(!geometry.cells[0].template.vertices.is_empty());
            }
            scene.publish(geometry).unwrap();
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
            scene.remove(entity).unwrap();
        }
    }
}

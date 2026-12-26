use voxel::{Shape, shape::SHAPE_TEMPLATES};
use wgpu::util::DeviceExt;

use super::{
    RasterMode, TEMPLATE_VERTEX, TEMPLATE_VERTICES, bind_group, packet, pipeline_factory,
    pull_shader_source, template_index,
};
use crate::gpu::{
    compiled::GpuScene,
    scene_shared::{material::summary_word, mesh::TEMPLATE_CELL_BITS},
};

pub struct VoxelModelPipeline {
    pipeline: wgpu::RenderPipeline,
    batch_layout: wgpu::BindGroupLayout,
    materials: wgpu::BindGroup,
}

pub struct VoxelModel {
    pipeline: wgpu::RenderPipeline,
    records: wgpu::BindGroup,
    materials: wgpu::BindGroup,
    triangles: u32,
}

pub(super) fn shader_source(lighting: &str) -> String {
    pull_shader_source() + "\n" + lighting + "\n" + include_str!("model.wgsl")
}

impl GpuScene {
    pub fn model_pipeline(
        &self,
        format: wgpu::TextureFormat,
        lighting: &str,
    ) -> VoxelModelPipeline {
        let shader = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Voxel model"),
                source: wgpu::ShaderSource::Wgsl(shader_source(lighting).into()),
            });
        let make = pipeline_factory(
            &self.device,
            &self.draw.render_layout,
            &shader,
            [format],
            RasterMode::Fill,
        );
        VoxelModelPipeline {
            pipeline: make("Voxel model", TEMPLATE_VERTEX, "fs_model"),
            batch_layout: self.draw.batch_layout.clone(),
            materials: self.draw.materials.bind.clone(),
        }
    }
}

fn model_records(shape: Shape, slot: u8) -> Result<Vec<[u32; 4]>, String> {
    let triangles = SHAPE_TEMPLATES[shape as usize].triangles.len();
    if triangles == 0 {
        return Err(format!("empty voxel model: {shape:?}"));
    }
    let material = summary_word(slot);
    Ok((0..triangles)
        .map(|triangle| {
            let index = template_index(shape as usize, triangle) as u32;
            [0, 0, 0, material | (index << TEMPLATE_CELL_BITS)]
        })
        .collect())
}

impl VoxelModelPipeline {
    pub fn model(
        &self,
        device: &wgpu::Device,
        shape: Shape,
        slot: u8,
    ) -> Result<VoxelModel, String> {
        let records = model_records(shape, slot)?;
        let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Voxel model triangles"),
            contents: bytemuck::cast_slice(&records),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let binding = bind_group(
            device,
            "Voxel model records",
            &self.batch_layout,
            std::array::from_fn::<_, { packet::WIDTH }, _>(|_| buffer.as_entire_buffer_binding()),
        );
        Ok(VoxelModel {
            pipeline: self.pipeline.clone(),
            records: binding,
            materials: self.materials.clone(),
            triangles: records.len() as u32,
        })
    }
}

impl VoxelModel {
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, parent: &wgpu::BindGroup) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, parent, &[]);
        pass.set_bind_group(1, &self.records, &[]);
        pass.set_bind_group(2, &self.materials, &[]);
        pass.draw(0..TEMPLATE_VERTICES, 0..self.triangles);
    }
}

#[test]
fn model_records_address_every_solid_template_and_raw_slot() {
    use crate::gpu::scene_shared::{
        material::{geometry, summary},
        mesh::TEMPLATE_SHAPE_BITS,
    };

    assert!(model_records(Shape::Air, 0).is_err());
    for shape in Shape::solids() {
        for slot in [0, 1, 127, 255] {
            let records = model_records(shape, slot).unwrap();
            assert_eq!(
                records.len(),
                SHAPE_TEMPLATES[shape as usize].triangles.len()
            );
            for (i, [x, y, z, word]) in records.into_iter().enumerate() {
                assert_eq!([x, y, z], [0; 3]);
                assert_eq!(summary(word), Some(slot));
                let index = (shape as u32) | ((i as u32) << TEMPLATE_SHAPE_BITS);
                assert_eq!(geometry(word), index << TEMPLATE_CELL_BITS);
            }
        }
    }
}

use super::{Arc, DVec3, PartPipeline, PartType, RenderScene, RigidPose};
use bootstarp_render::model::Model;
use isleward_logic::part::TreeConfig;
use render_view::METERS_PER_VOXEL;
use voxel::{Orientation, SHAPE_TEMPLATES, Shape};

const LIGHTING: &str = include_str!("model.wgsl");

impl RenderScene {
    pub fn voxel_model(&self, shape: Shape, material_slot: u8) -> Result<Model, String> {
        let pipeline = self
            .voxel_models
            .get_or_init(|| self.voxels.model_pipeline(Model::COLOR, LIGHTING));
        let voxel = pipeline.model(&self.device, shape, material_slot)?;
        let points = SHAPE_TEMPLATES[shape.as_u8() as usize]
            .triangles
            .iter()
            .flat_map(|t| t.vertices)
            .map(|p| p.as_dvec3() * METERS_PER_VOXEL)
            .collect::<Vec<_>>();
        Ok(self.model(points, move |pass, camera| voxel.draw(pass, camera)))
    }

    pub fn part_model(
        &self,
        kind: &PartType,
        orientation: Orientation,
        tree: Option<TreeConfig>,
    ) -> Result<Model, String> {
        let pipeline = self
            .part_models
            .get_or_init(|| {
                Arc::new(PartPipeline::for_model(
                    &self.device,
                    self.voxels.parent_layout(),
                    LIGHTING,
                ))
            })
            .clone();
        let (mesh, instances, points) =
            self.assets
                .model(&self.device, &pipeline, kind, orientation, tree)?;
        Ok(self.model(points, move |pass, camera| {
            pipeline.draw(pass, camera, &mesh, &instances)
        }))
    }

    fn model(
        &self,
        points: impl Into<Box<[DVec3]>>,
        draw: impl Fn(&mut wgpu::RenderPass<'_>, &wgpu::BindGroup) + Send + Sync + 'static,
    ) -> Model {
        let cameras = self.voxels.preview_cameras();
        let draw = Arc::new(draw);
        Model::instanced(points, move || {
            let parent = cameras();
            let draw = draw.clone();
            move |queue, pass, view| {
                let camera = parent
                    .update(queue, RigidPose::default(), view.eye, view.relative_to_clip)
                    .expect("finite model preview transform");
                draw(pass, camera);
            }
        })
    }
}

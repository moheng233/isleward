use bootstarp_render::{
    BootError, GameResult,
    profile::GpuTrack,
    scene::{LogicalEntityId, RigidPose},
};
use voxel::VoxelModel;
use voxel_render::{
    camera::Camera,
    gpu::{
        VoxelView,
        compiled::{GpuScene, SceneEntity},
    },
};

pub struct Renderer {
    pub scene: GpuScene,
    pub view: VoxelView,
    track: GpuTrack,
}

fn error(e: impl std::fmt::Debug) -> BootError {
    BootError::Generic(format!("Voxel example: {e:?}"))
}

impl Renderer {
    pub fn new(d: &wgpu::Device, format: wgpu::TextureFormat, c: &Camera) -> GameResult<Self> {
        let mut scene = GpuScene::new(d).map_err(error)?;
        scene.enable_precise_edits().map_err(error)?;
        Ok(Self {
            scene,
            view: VoxelView::new(d, format, c.width.max(1), c.height.max(1)),
            track: Default::default(),
        })
    }
    pub fn prepare(
        &mut self,
        d: &wgpu::Device,
        q: &wgpu::Queue,
        c: &Camera,
        model: &VoxelModel,
    ) -> GameResult {
        let id = LogicalEntityId(1);
        self.scene
            .prepare(
                d,
                q,
                &[SceneEntity {
                    id,
                    model,
                    pose: RigidPose::default(),
                }],
                c.position,
                c.view_projection().unwrap(),
            )
            .map_err(error)?;
        if self.scene.published_revision(id) != Some(model.version()) {
            return Err(error("failed to publish model"));
        }
        Ok(())
    }
    pub fn draw(
        &mut self,
        d: &wgpu::Device,
        q: &wgpu::Queue,
        c: &Camera,
        out: &wgpu::TextureView,
    ) -> GameResult {
        let mut enc = d.create_command_encoder(&Default::default());
        let mut batch = self.track.begin(d, q, "Voxel example");
        self.view.encode(
            &self.scene,
            c.view_projection().unwrap(),
            q,
            &mut enc,
            out,
            &mut batch,
            Default::default(),
        );
        self.track.collect(&mut enc);
        batch.seal(&mut enc);
        q.submit([enc.finish()])
            .ok_or_else(|| error("submission failed"))?;
        Ok(())
    }
    pub fn finish(&mut self, d: &wgpu::Device, q: &wgpu::Queue) {
        self.track.finish(d, q);
        self.scene.finish_profile(q);
    }
}

use super::RenderScene;
use crate::{
    AntiAliasing, Camera, SceneView, ViewTiming,
    compositor::Overlay,
    hud::Hud,
    parts::GhostView,
    preview::{PartPreview, VoxelPreview},
};
use bootstarp_render::{BootError, GameResult, profile::GpuTrack};

#[derive(Default)]
pub struct OverlayFrame<'a> {
    pub previews: &'a [VoxelPreview<'a>],
    pub part: Option<PartPreview<'a>>,
    pub hud: Option<Hud<'a>>,
}

pub struct RenderView {
    pub view: SceneView,
    overlay: Overlay,
    ghost: Option<GhostView>,
    format: wgpu::TextureFormat,
    track: GpuTrack,
}

impl RenderView {
    pub fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        w: u32,
        h: u32,
        aa: AntiAliasing,
    ) -> Self {
        Self {
            view: SceneView::new_with_aa(device, format, w, h, aa),
            overlay: Overlay::new(device, format),
            ghost: None,
            format,
            track: GpuTrack::default(),
        }
    }

    pub fn finish_profile(&self, device: &wgpu::Device, queue: &wgpu::Queue) {
        self.track.finish(device, queue);
    }

    pub fn submit(
        &mut self,
        scene: &RenderScene,
        camera: &Camera,
        output: &wgpu::TextureView,
        timing: ViewTiming<'_>,
        overlays: OverlayFrame<'_>,
    ) -> GameResult<wgpu::SubmissionIndex> {
        let (device, queue) = (&scene.device, &scene.queue);
        let projection = camera
            .view_projection()
            .ok_or_else(|| BootError::Generic("empty viewport".into()))?;
        let ghost = overlays
            .part
            .as_ref()
            .and_then(|p| p.model.as_ref())
            .and_then(|model| {
                let parent = scene.preview_parent_binding(model.parent)?;
                let source = scene.assets.ghost_source(model.placement)?;
                Some((parent, source))
            });
        {
            bootstarp_render::profile_zone!("RenderView.PrepareOverlay");
            self.overlay
                .upload(device, queue, camera, projection, overlays)?;
        }
        let mut gpu = if timing.begin.is_some() || timing.end.is_some() {
            Default::default()
        } else {
            self.track.begin(device, queue, "RenderView")
        };
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            bootstarp_render::profile_zone!("RenderView.EncodeScene");
            self.view.encode(
                scene,
                projection,
                queue,
                &mut encoder,
                output,
                &mut gpu,
                timing,
            );
        }
        if let Some((parent, source)) = ghost {
            bootstarp_render::profile_zone!("RenderView.PartPreview");
            self.ghost
                .get_or_insert_with(|| {
                    GhostView::new(device, self.format, scene.voxels.parent_layout())
                })
                .encode(
                    device,
                    &mut encoder,
                    output,
                    self.view.gbuffer(),
                    parent,
                    source,
                );
        } else if let Some(ghost) = &mut self.ghost {
            ghost.release_targets();
        }
        {
            bootstarp_render::profile_zone!("RenderView.Overlay");
            self.overlay
                .draw(&mut encoder, output, self.view.gbuffer(), &mut gpu);
        }
        self.track.collect(&mut encoder);
        gpu.seal(&mut encoder);
        bootstarp_render::profile_zone!("RenderView.Submit");
        queue
            .submit([encoder.finish()])
            .ok_or_else(|| BootError::Generic("render submission failed".into()))
    }
}

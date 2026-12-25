use super::RenderScene;
use crate::{
    AntiAliasing, Camera, SceneView, ViewTiming,
    compositor::Overlay,
    debug::{DebugDraw, GpuRenderer},
    hud::Hud,
    parts::{GhostView, ScanView},
    preview::{PartPreview, PlacementGrid, VoxelPreview},
};
use bootstarp_render::{BootError, GameResult, profile::GpuTrack, scene::RigidPose};
use voxel_render::gpu::compiled::PreviewParent;

#[derive(Default)]
pub struct OverlayFrame<'a> {
    pub grid: Option<PlacementGrid>,
    pub previews: &'a [VoxelPreview<'a>],
    pub part: Option<PartPreview<'a>>,
    pub hud: Option<Hud<'a>>,
}

pub struct RenderView {
    pub view: SceneView,
    overlay: Overlay,
    ghost: Option<GhostView>,
    ghost_parent: Option<PreviewParent>,
    scans: ScanView,
    format: wgpu::TextureFormat,
    track: GpuTrack,
    debug_renderer: Option<GpuRenderer>,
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
            ghost_parent: None,
            scans: ScanView::default(),
            format,
            track: GpuTrack::default(),
            debug_renderer: None,
        }
    }

    pub fn prepare_construction(&mut self, scene: &RenderScene) -> Result<(), String> {
        let device = &scene.device;
        let parent = scene.voxels.parent_layout();
        for encoding in scene.assets.encodings() {
            self.scans.prepare_pipeline(device, parent, encoding)?;
            self.ghost
                .get_or_insert_with(|| GhostView::new(device, self.format, parent))
                .prepare_pipeline(device, encoding)
                .ok_or("device limits do not support part previews")?;
        }
        Ok(())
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
        self.submit_debug(
            scene,
            camera,
            output,
            timing,
            overlays,
            &DebugDraw::default(),
        )
    }

    pub fn submit_debug(
        &mut self,
        scene: &RenderScene,
        camera: &Camera,
        output: &wgpu::TextureView,
        timing: ViewTiming<'_>,
        overlays: OverlayFrame<'_>,
        debug: &DebugDraw,
    ) -> GameResult<wgpu::SubmissionIndex> {
        let (device, queue) = (&scene.device, &scene.queue);
        let projection = camera
            .view_projection()
            .ok_or_else(|| BootError::Generic("empty viewport".into()))?;
        let ghosts = if let Some(p) = &overlays.part {
            // A replica shares the source's assets but not its published pose.
            let mut detached = None;
            if let Some((id, _)) = p.instances
                && let Some(parent) = scene.active.get(&id)
                && (parent.pose.translation() != p.pose.translation
                    || parent.pose.rotation() != p.pose.rotation)
            {
                let pose = RigidPose::new(p.pose.translation, p.pose.rotation)
                    .map_err(|_| BootError::Generic("invalid preview pose".into()))?;
                let binding = self
                    .ghost_parent
                    .get_or_insert_with(|| scene.voxels.preview_parent())
                    .update(queue, pose, camera.position, projection)
                    .map_err(|e| BootError::Generic(e.to_string()))?;
                detached = Some((id, binding));
            }
            scene.assets.ghosts(p, |id| match detached {
                Some((target, binding)) if target == id => Some(binding),
                _ => scene.preview_parent_binding(id),
            })
        } else {
            Default::default()
        };
        {
            bootstarp_render::profile_zone!("RenderView.PrepareOverlay");
            self.scans
                .update(
                    device,
                    queue,
                    scene.voxels.parent_layout(),
                    &scene.assets,
                    &scene.scans,
                )
                .map_err(BootError::Generic)?;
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
        if !debug.is_empty() {
            bootstarp_render::profile_zone!("RenderView.Debug");
            self.debug_renderer
                .get_or_insert_with(|| GpuRenderer::new(device, self.format))
                .draw(
                    queue,
                    &mut encoder,
                    output,
                    self.view.gbuffer().depth_view(),
                    camera,
                    debug,
                );
        }
        let composite = if !ghosts.is_empty() || !scene.scans.is_empty() {
            bootstarp_render::profile_zone!("RenderView.PartPreview");
            let preview = self.ghost.get_or_insert_with(|| {
                GhostView::new(device, self.format, scene.voxels.parent_layout())
            });
            preview
                .encode_geometry(device, &mut encoder, self.view.gbuffer(), ghosts, |pass| {
                    self.scans.draw(pass, &scene.assets, |id| {
                        scene
                            .preview_parent_binding(id)
                            .expect("published scan parent")
                    })
                })
                .map_err(BootError::Generic)?;
            Some(&*preview)
        } else {
            if let Some(ghost) = &mut self.ghost {
                ghost.release_targets();
            }
            None
        };
        {
            bootstarp_render::profile_zone!("RenderView.Overlay");
            self.overlay.draw(
                &mut encoder,
                output,
                self.view.gbuffer(),
                scene.voxels.material_bind_group(),
                composite,
                &mut gpu,
            );
        }
        self.track.collect(&mut encoder);
        gpu.seal(&mut encoder);
        bootstarp_render::profile_zone!("RenderView.Submit");
        queue
            .submit([encoder.finish()])
            .ok_or_else(|| BootError::Generic("render submission failed".into()))
    }
}

//! Budgeted GPU residency and scene draw submission.

mod residency;
#[cfg(test)]
mod tests;
mod upload;

use std::collections::HashSet;

use bootstarp_render::scene::{Frustum, RenderHandle, RigidPose};
use glam::{DMat4, DVec3, Mat4, Vec3};

use self::residency::{FrameEntity, Residency, UNIFORM_BYTES, entity_key};
use super::{GBuffer, RectDrawPipeline, TemplateDrawPipeline, arena::GeometryStream};
use crate::scene::{CellCoord, METERS_PER_VOXEL, VoxelScene, VoxelSceneError};

/// Hard geometry upload/capacity limits. Camera/instance uniforms are a
/// separate draw stream and their bytes are exposed independently in stats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResidencyLimits {
    pub upload_bytes_per_frame: u64,
    pub max_arena_pages: usize,
    pub max_arena_bytes: u64,
}

impl Default for ResidencyLimits {
    fn default() -> Self {
        Self {
            upload_bytes_per_frame: 4 * 1024 * 1024,
            max_arena_pages: 128,
            max_arena_bytes: 256 * 1024 * 1024,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResidencyStats {
    /// Actual `queue.write_buffer` geometry bytes enqueued by this prepare.
    /// These bytes are not draw-ready until their submission has completed.
    pub uploaded_bytes_this_frame: u64,
    pub uniform_bytes_this_frame: u64,
    /// Requested aligned arena ranges by owning state; no double-counting of reused Cells.
    pub active_bytes: u64,
    pub building_bytes: u64,
    pub retired_bytes: u64,
    /// Backing buffer capacity including all free space, not physical VRAM usage.
    pub arena_bytes: u64,
    pub arena_pages: usize,
    pub arena_page_creations: u64,
    /// Active and retired per-Cell uniforms; no uniforms are allocated while building.
    pub resident_uniform_bytes: u64,
    /// Supplied live entities whose current CPU publication is not active on GPU.
    pub pending_entities: usize,
    /// Subset of pending entities with a delta blocked by geometry limits/allocation.
    pub blocked_entities: usize,
    pub active_cells: usize,
    pub visible_cells: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidencyBlockReason {
    Capacity,
    TooLarge,
    DeviceAllocation,
    InvalidSizes,
    UploadBudgetTooSmall,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResidencyBlock {
    pub cell: CellCoord,
    pub reason: ResidencyBlockReason,
}

/// Pair this cache with one scene, device and queue. Handles are local to a scene.
/// Each successful frame follows `prepare → draw (optional) → queue.submit →
/// after_submit`. Do not submit command buffers encoded using this renderer
/// after the corresponding `after_submit` or after a later `prepare`.
pub struct SceneRenderer {
    rect: RectDrawPipeline,
    template: TemplateDrawPipeline,
    wireframe: Option<(RectDrawPipeline, TemplateDrawPipeline)>,
    wireframe_enabled: bool,
    limits: ResidencyLimits,
    residency: Residency,
    draw_list: Vec<(usize, RenderHandle, CellCoord)>,
    draw_cells: HashSet<(RenderHandle, CellCoord)>,
    uniform_view: Option<(DVec3, DMat4)>,
    uniform_view_generation: u64,
    stats: ResidencyStats,
    /// Cumulative cells enabled by completed non-reused uploads.
    pub uploaded_cells: u64,
    /// Cumulative entity/delta activations that needed actual geometry uploads.
    pub uploads: u64,
    pub visible_cells: usize,
}

impl SceneRenderer {
    pub fn new(device: &wgpu::Device) -> Self {
        Self::with_limits(device, ResidencyLimits::default())
    }

    pub fn with_limits(device: &wgpu::Device, limits: ResidencyLimits) -> Self {
        Self {
            rect: RectDrawPipeline::new_direct(device),
            template: TemplateDrawPipeline::new(device),
            wireframe: None,
            wireframe_enabled: false,
            limits,
            residency: Residency::new(device, limits),
            draw_list: Vec::new(),
            draw_cells: HashSet::new(),
            uniform_view: None,
            uniform_view_generation: 0,
            stats: ResidencyStats::default(),
            uploaded_cells: 0,
            uploads: 0,
            visible_cells: 0,
        }
    }

    pub fn stats(&self) -> ResidencyStats {
        self.stats
    }

    /// Most recent failed allocation for the entity, cleared when its delta
    /// is admitted or the entity unloads. Distinguishes capacity pressure from
    /// configuration, ABI and device failures.
    pub fn last_block(&self, entity: RenderHandle) -> Option<ResidencyBlock> {
        self.residency.last_block(entity)
    }

    pub fn active_cell_revision(&self, entity: RenderHandle, cell: CellCoord) -> Option<u64> {
        Some(
            self.residency
                .active
                .get(&entity)?
                .cells
                .get(&cell)?
                .revision,
        )
    }

    pub fn cell_is_visible(&self, entity: RenderHandle, cell: CellCoord) -> bool {
        self.draw_cells.contains(&(entity, cell))
    }

    pub fn set_wireframe(&mut self, device: &wgpu::Device, enabled: bool) {
        if enabled && self.wireframe.is_none() {
            self.wireframe = Some((
                RectDrawPipeline::wireframe_direct(device),
                TemplateDrawPipeline::wireframe(device),
            ));
        }
        self.wireframe_enabled = enabled;
    }

    pub fn wireframe_enabled(&self) -> bool {
        self.wireframe_enabled
    }

    /// Prepare a frame, enqueueing at most `upload_bytes_per_frame` geometry
    /// bytes. Non-blocking: draws can continue to use a previous complete
    /// publication, including its own bounds, until the replacement is ready.
    /// Passing no entity (or a dead generation) unloads its old GPU snapshot.
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &VoxelScene,
        entities: &[RenderHandle],
        camera: DVec3,
        view_projection: DMat4,
    ) -> Result<(), VoxelSceneError> {
        self.draw_list.clear();
        self.draw_cells.clear();
        self.visible_cells = 0;
        self.stats.visible_cells = 0;
        self.stats.uploaded_bytes_this_frame = 0;
        self.stats.uniform_bytes_this_frame = 0;
        let mut frames: Vec<_> = entities
            .iter()
            .copied()
            .filter_map(|entity| {
                let instance = scene.instances.get(entity).ok()?;
                let handle = instance.geometry?;
                scene
                    .geometry(handle)
                    .map(|geometry| FrameEntity::new(entity, instance.pose, handle, geometry))
            })
            .collect();
        frames.sort_unstable_by_key(|frame| entity_key(frame.handle));
        frames.dedup_by_key(|frame| frame.handle);

        let epoch = scene.render_config_epoch();
        let result = self.residency.prepare(
            device,
            queue,
            &self.rect,
            &self.template,
            &frames,
            epoch,
            scene.build_config(),
            self.limits.upload_bytes_per_frame,
        );
        let (active_bytes, building_bytes, retired_bytes, retired_uniforms) =
            self.residency.bytes();
        let active_cells = self
            .residency
            .active
            .values()
            .map(|active| active.cells.len())
            .sum::<usize>();
        let (pending_entities, blocked_entities) = self.residency.counts(&frames, epoch);
        self.stats = ResidencyStats {
            active_bytes,
            building_bytes,
            retired_bytes,
            arena_bytes: self.residency.arena.page_bytes(),
            arena_pages: self.residency.arena.page_count(),
            arena_page_creations: self.residency.arena.page_creations(),
            resident_uniform_bytes: active_cells as u64 * UNIFORM_BYTES + retired_uniforms,
            pending_entities,
            blocked_entities,
            active_cells,
            ..ResidencyStats::default()
        };
        let (uploaded_bytes, cells, batches) = result?;
        self.uploaded_cells += cells;
        self.uploads += batches;
        self.stats.uploaded_bytes_this_frame = uploaded_bytes;

        let uniform_view = (camera, view_projection);
        if self.uniform_view != Some(uniform_view) {
            self.uniform_view = Some(uniform_view);
            self.uniform_view_generation = self
                .uniform_view_generation
                .checked_add(1)
                .expect("view generation exhausted");
        }
        let frustum = Frustum::from_view_projection(view_projection);
        let view = view_projection.as_mat4().to_cols_array_2d();
        for frame in frames {
            let Some(active) = self.residency.active.get_mut(&frame.handle) else {
                continue;
            };
            let generation =
                active.observe_uniform_inputs(self.uniform_view_generation, frame.pose);
            let relative_pose =
                RigidPose::new(frame.pose.translation() - camera, frame.pose.rotation())?;
            if !active
                .bounds
                .is_some_and(|bounds| frustum.intersects(bounds.transformed(relative_pose)))
            {
                continue;
            }
            for (&coord, cell) in &mut active.cells {
                let cell_pose = RigidPose::new(
                    relative_pose.transform_point(coord.origin_meters()),
                    relative_pose.rotation(),
                )?;
                if !frustum.intersects(cell.local_bounds.transformed(cell_pose)) {
                    continue;
                }
                // Each cell records the last values actually written, not the
                // last frame in which its entity was visible. Culled cells can
                // lag until next used; new allocations start uninitialized.
                if cell.uniform_generation != generation {
                    let matrix = frame.pose.relative_matrix(camera, coord.origin_meters())
                        * Mat4::from_scale(Vec3::splat(METERS_PER_VOXEL as f32));
                    let data = RectDrawPipeline::instance_uniform_data(
                        view,
                        [0.0; 4],
                        matrix.to_cols_array_2d(),
                    );
                    queue.write_buffer(&cell.uniform, 0, bytemuck::cast_slice(&data));
                    cell.uniform_generation = generation;
                    self.stats.uniform_bytes_this_frame += UNIFORM_BYTES;
                }
                self.draw_list
                    .push((cell.allocation.page_id(), frame.handle, coord));
                self.draw_cells.insert((frame.handle, coord));
            }
        }
        self.draw_list
            .sort_unstable_by_key(|&(page, handle, coord)| {
                (page, entity_key(handle), coord.0.to_array())
            });
        self.visible_cells = self.draw_list.len();
        self.stats.visible_cells = self.visible_cells;
        Ok(())
    }

    /// Call immediately after a successful submission on the same queue (a
    /// submit with no command buffers also flushes `queue.write_buffer`). Never
    /// call this after a rejected submission: its callbacks would observe
    /// earlier work, not the uploads and draw ranges of the rejected frame.
    /// Without the hook, pending uploads cannot activate and retired ranges
    /// are deliberately not reused. The next prepare uses non-blocking poll.
    pub fn after_submit(&mut self, queue: &wgpu::Queue) {
        self.residency.after_submit(queue);
    }

    pub fn draw(&self, encoder: &mut wgpu::CommandEncoder, target: &GBuffer) {
        self.draw_timed(encoder, target, None);
    }

    pub fn draw_timed(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &GBuffer,
        timestamps: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        let colors = target.color_attachments(wgpu::Color::BLACK);
        let depth = target.depth_attachment();
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("D1 scene"),
            color_attachments: &colors,
            depth_stencil_attachment: Some(depth),
            occlusion_query_set: None,
            timestamp_writes: timestamps,
            multiview_mask: None,
        });
        self.draw_cells(&mut pass, &self.rect, &self.template);
        if self.wireframe_enabled {
            let (rect, template) = self
                .wireframe
                .as_ref()
                .expect("enabled wireframe pipelines");
            self.draw_cells(&mut pass, rect, template);
        }
    }

    fn draw_cells<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        rect: &'a RectDrawPipeline,
        template: &'a TemplateDrawPipeline,
    ) {
        for &(_, entity, coord) in &self.draw_list {
            let cell = &self.residency.active[&entity].cells[&coord];
            if let Some(bind) = &cell.rect_bind {
                rect.draw_count(pass, bind, cell.rect_count);
            }
            if let Some(bind) = &cell.template_bind {
                let arena = &self.residency.arena;
                let vbo = arena
                    .slice(&cell.allocation, GeometryStream::Vertices)
                    .expect("bound template has vertices");
                let ibo = arena
                    .slice(&cell.allocation, GeometryStream::Indices)
                    .expect("bound template has indices");
                template.draw_ranges(pass, bind, vbo, ibo, cell.index_count);
            }
        }
    }
}

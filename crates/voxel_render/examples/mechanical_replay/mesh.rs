//! MeshCell 前端：CPU 边界闭包和几何格式沿用产品路径，只适配本实验的四个 pass。
//! 每个非空 Cell 独占一份原生四流；不使用 SceneRenderer 的异步共享页 residency。
//! 替换时分配新版本、丢弃旧句柄（不 destroy、不复用旧范围），wgpu 保活已经录制或提交的引用。
//! 在主控最多两帧在途的约束下，不需要等待 GPU 即可在同一提交使用新 geometry；没有历史版本表。

#[path = "mesh/gpu.rs"]
mod gpu;

use std::{collections::BTreeMap, sync::Arc};

use bootstarp_render::{
    OffscreenDevice,
    scene::{Frustum, LogicalEntityId, RenderHandle, RigidPose},
};
use glam::{DMat4, Mat4, Vec3};
use voxel::VoxelModel;
use voxel_render::{
    cpu::BuildToken,
    gpu::abi::DrawUniform,
    scene::{
        BuildCancellation, CellBatchTarget, CellBuildPlan, CellCommitGroup, CellInvalidation,
        CellMesher, CommitGroupId, FullInvalidationReason, METERS_PER_VOXEL, VoxelScene,
        VoxelSceneError,
    },
};

use self::gpu::{Cell, Frames, Pipelines, Stream};
use crate::{Frontend, Result, Upload, View};

struct Entity {
    handle: RenderHandle,
    // 只存当前有可画几何的 Cell；固定遍历次序，不让 hash seed 决定共面片的绘制次序。
    cells: BTreeMap<[i32; 3], Cell>,
}

struct Mesh {
    scene: VoxelScene,
    entities: Vec<Entity>,
    revisions: Vec<u64>,
    pipelines: Pipelines,
    frames: Frames,
}

/// 不用全实体适配器：它会重建未变化的 Cell。历史缺口、预算超限、纪元不匹配一律报错。
fn publish_epoch(
    scene: &mut VoxelScene,
    handle: RenderHandle,
    model: &VoxelModel,
    from: Option<u64>,
) -> std::result::Result<CellBatchTarget, VoxelSceneError> {
    let request = match from {
        Some(version) => scene.cell_edit_input(handle, model, version, 512)?,
        None => scene.cell_input_batch(handle, model)?,
    };
    let expected_epoch = match (from, request.invalidation()) {
        (None, CellInvalidation::Full(FullInvalidationReason::Initial)) => true,
        (Some(version), CellInvalidation::Cells(_)) => {
            request.baseline().is_some_and(|b| b.revision == version)
        }
        _ => false,
    };
    if !expected_epoch {
        return Err(VoxelSceneError::BaselineMismatch);
    }
    let target = CellBatchTarget::from(&request);
    if !target.cells.is_empty() {
        let cancel = BuildCancellation::default();
        let mut inputs = Vec::with_capacity(target.cells.len());
        let mut artifacts = Vec::with_capacity(target.cells.len());
        for captured in request.inputs() {
            let input = captured.into_local();
            let plan = CellBuildPlan::for_input(&input)?;
            let artifact = CellMesher::default().build_bounded(&input, &plan, &cancel)?;
            artifacts.push(Arc::new(artifact));
            inputs.push(input);
        }
        let group = CellCommitGroup::from_frozen(
            CommitGroupId {
                entity: handle,
                sequence: target.revision,
            },
            target.clone(),
            artifacts,
            inputs.iter(),
        )?;
        scene.publish_commit_group(group, model)?;
        scene.instances.record_build(handle)?;
    }
    scene.finish_cell_epoch(&target)?;
    Ok(target)
}

pub(super) fn create(g: &OffscreenDevice, models: &[VoxelModel]) -> Result<Box<dyn Frontend>> {
    let mut mesh = Mesh {
        scene: VoxelScene::default(),
        entities: Vec::with_capacity(models.len()),
        revisions: vec![0; models.len()],
        pipelines: Pipelines::new(&g.device),
        frames: Frames::new(&g.device),
    };
    let mut initial = Upload::default();
    for (id, model) in models.iter().enumerate() {
        let handle = mesh
            .scene
            .register(LogicalEntityId(id as u64 + 1), RigidPose::default())
            .map_err(|e| format!("MeshCell register entity={id}: {e:?}"))?;
        mesh.entities.push(Entity {
            handle,
            cells: BTreeMap::new(),
        });
        let delta = mesh.rebuild(g, id, model, None)?;
        initial.units += delta.units;
        initial.bytes += delta.bytes;
    }
    mesh.sync_bindings(g)?;
    let cells = mesh.entities.iter().flat_map(|e| e.cells.values());
    let (mut resident, mut rects, mut template_triangles) = (0, 0u64, 0u64);
    for cell in cells {
        resident += 1;
        rects += u64::from(cell.rect_count());
        template_triangles += u64::from(cell.template_index_count() / 3);
    }
    println!(
        "geometry path=mesh phase=initial models={} built_cells={} resident_cells={resident} \
         rects={rects} template_triangles={template_triangles} upload_bytes={} \
         residency=per_cell_four_streams frustum=per_cell_per_view",
        models.len(),
        initial.units,
        initial.bytes
    );
    Ok(Box::new(mesh))
}

impl Mesh {
    fn rebuild(
        &mut self,
        g: &OffscreenDevice,
        id: usize,
        model: &VoxelModel,
        from: Option<u64>,
    ) -> Result<Upload> {
        let entity = &mut self.entities[id];
        let target = publish_epoch(&mut self.scene, entity.handle, model, from).map_err(|e| {
            format!(
                "MeshCell publish entity={id} from={from:?} to={}: {e:?}",
                model.version()
            )
        })?;
        let token = BuildToken {
            source_id: id as u64 + 1,
            target_revision: target.revision,
            dependency_revision: from.unwrap_or_default(),
            build_epoch: target.revision,
        };
        let mut delta = Upload {
            bytes: 0,
            units: u32::try_from(target.cells.len())?,
        };
        for coord in target.cells {
            let artifact = self
                .scene
                .active_cell(entity.handle, coord)
                .ok_or("missing committed MeshCell")?;
            if artifact.identity().revision != token.target_revision {
                return Err("MeshCell published a stale artifact".into());
            }
            let key = coord.0.to_array();
            match artifact.bounds() {
                Some(bounds) => {
                    let (new, bytes) = Cell::upload(g, artifact, bounds, token);
                    delta.bytes += bytes;
                    entity.cells.insert(key, new);
                }
                None => {
                    entity.cells.remove(&key);
                }
            }
        }
        self.revisions[id] = token.target_revision;
        Ok(delta)
    }

    fn sync_bindings(&mut self, g: &OffscreenDevice) -> Result<()> {
        let count = self.entities.iter().map(|e| e.cells.len()).sum();
        let new_uniform_buffer = self.frames.reserve(&g.device, count)?;
        for cell in self.entities.iter_mut().flat_map(|e| e.cells.values_mut()) {
            cell.ensure_bindings(&g.device, &self.pipelines, &self.frames, new_uniform_buffer);
        }
        Ok(())
    }
}

impl Frontend for Mesh {
    fn update(
        &mut self,
        g: &OffscreenDevice,
        models: &[VoxelModel],
        dirty: &[usize],
    ) -> Result<Upload> {
        if models.len() != self.entities.len() {
            return Err("MeshCell model count changed".into());
        }
        let mut total = Upload::default();
        for &id in dirty {
            let model = models.get(id).ok_or("invalid dirty MeshCell entity")?;
            let baseline = self.revisions[id];
            // 重复通知或无实际改动的通知不触发第二次构建与上传。
            if model.version() == baseline {
                continue;
            }
            let delta = self.rebuild(g, id, model, Some(baseline))?;
            total.bytes += delta.bytes;
            total.units += delta.units;
        }
        if total.units != 0 {
            self.sync_bindings(g)?;
        }
        Ok(total)
    }

    fn prepare(
        &mut self,
        g: &OffscreenDevice,
        poses: &[RigidPose],
        views: &[View; 4],
    ) -> Result<()> {
        if poses.len() != self.entities.len() {
            return Err("MeshCell pose count mismatch".into());
        }
        let frusta = views
            .each_ref()
            .map(|v| Frustum::from_view_projection(v.vp));
        // 公共 VP 是绝对世界米。先在 f64 将 eye 的平移抵消，再用相对 eye 的模型矩阵；
        // (VP_abs * T(eye)) * (T(-eye) * M_cell) = VP_abs * M_cell，不会减两次 eye。
        let vp = views.each_ref().map(|v| {
            (v.vp * DMat4::from_translation(v.eye))
                .as_mat4()
                .to_cols_array_2d()
        });
        let scale = Mat4::from_scale(Vec3::splat(METERS_PER_VOXEL as f32));
        self.frames.begin();
        for (id, (entity, &pose)) in self.entities.iter_mut().zip(poses).enumerate() {
            for cell in entity.cells.values_mut() {
                let world_bounds = cell.bounds.transformed(pose);
                for (v, view) in views.iter().enumerate() {
                    cell.offsets[v] = frusta[v].intersects(world_bounds).then(|| {
                        let matrix = pose.relative_matrix(view.eye, cell.origin) * scale;
                        self.frames.push(&DrawUniform {
                            view_proj: vp[v],
                            camera_pos: [0.0, 0.0, 0.0, (id + 1) as f32],
                            local_to_world: matrix.to_cols_array_2d(),
                        })
                    });
                }
            }
        }
        self.frames.flush(&g.queue);
        Ok(())
    }

    fn draw<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>, v: usize) -> u32 {
        let mut draws = 0;
        // 两种产品 VS 的正面绕序不同；按流排，最多换一次 pipeline。
        for stream in [Stream::Rect, Stream::Template] {
            self.pipelines.set(pass, stream, v != 0);
            for cell in self.entities.iter().flat_map(|e| e.cells.values()) {
                draws += cell.draw(pass, stream, v);
            }
        }
        draws
    }

    fn revisions(&self) -> &[u64] {
        &self.revisions
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::IVec3;
    use voxel::Symbol;
    use voxel_render::scene::CellCoord;

    #[test]
    fn boundary_edit_rebuilds_neighbor_but_retains_remote_cell() {
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        for x in [31, 32, 69] {
            edit.set(IVec3::new(x, 5, 5), Symbol::new(1, 4)).unwrap();
        }
        edit.publish();
        let mut scene = VoxelScene::default();
        let entity = scene
            .register(LogicalEntityId(1), RigidPose::default())
            .unwrap();
        let initial = publish_epoch(&mut scene, entity, &model, None).unwrap();
        let remote = CellCoord(IVec3::new(2, 0, 0));
        let kept = Arc::clone(scene.active_cell(entity, remote).unwrap());
        let mut edit = model.begin_edit();
        edit.set(IVec3::new(31, 5, 5), Symbol::AIR).unwrap();
        edit.publish();
        let delta = publish_epoch(&mut scene, entity, &model, Some(initial.revision)).unwrap();
        assert_eq!(delta.cells, [CellCoord(IVec3::ZERO), CellCoord(IVec3::X)]);
        assert!(
            scene
                .active_cell(entity, CellCoord(IVec3::ZERO))
                .unwrap()
                .is_empty()
        );
        let adjacent = scene.active_cell(entity, CellCoord(IVec3::X)).unwrap();
        assert_eq!(adjacent.rects.len(), 6); // 相邻格原先被挡住的一面真实重建。
        assert_eq!(adjacent.identity().revision, delta.revision);
        assert!(Arc::ptr_eq(
            &kept,
            scene.active_cell(entity, remote).unwrap()
        ));
    }
}

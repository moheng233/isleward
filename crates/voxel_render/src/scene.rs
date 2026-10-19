use std::{collections::HashMap, sync::Arc};

use bootstarp_render::scene::{
    Bounds, Frustum, GeometryHandle, LogicalEntityId, RenderHandle, RigidPose, Scene, SceneError,
};
use glam::{DMat4, DVec3, IVec3};
use voxel::surface_ir::{
    codec::{KeyTable, RecordWords},
    merge::MergeMode,
    region::CpuFaceGeometry,
};
use voxel::{MergeProfile, ModelVersion};

use crate::cpu::{CpuTemplateMesh, build_region_surface, build_template_mesh};

pub const METERS_PER_VOXEL: f64 = 0.125;
pub const CELL_EDGE: i32 = 32;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GridVertex(pub DVec3);

impl GridVertex {
    pub fn meters(self) -> DVec3 {
        self.0 * METERS_PER_VOXEL
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CellCoord(pub IVec3);

impl CellCoord {
    pub fn origin_meters(self) -> DVec3 {
        self.0.as_dvec3() * (CELL_EDGE as f64 * METERS_PER_VOXEL)
    }
    pub fn containing(voxel: IVec3) -> Self {
        Self(voxel.div_euclid(IVec3::splat(CELL_EDGE)))
    }
}

#[derive(Clone)]
pub struct ContentRequest {
    pub entity: RenderHandle,
    pub revision: u64,
    pub snapshot: Arc<ModelVersion>,
    pub cells: Vec<CellCoord>,
}

pub struct CellMesh {
    pub cell: CellCoord,
    pub rects: Vec<RecordWords>,
    pub template: CpuTemplateMesh,
    pub keys: KeyTable,
    /// Cell-local meters, excluding the Cell origin and entity pose.
    pub local_bounds: Bounds,
}

pub struct EntityGeometry {
    pub entity: RenderHandle,
    pub revision: u64,
    pub cells: Vec<CellMesh>,
    pub bounds: Option<Bounds>,
}

#[derive(Debug)]
pub enum VoxelSceneError {
    Scene(SceneError),
    Build(crate::cpu::oracle::OracleError),
    SnapshotRevision,
    GeometryCapacity,
    Encoding(String),
}

impl From<SceneError> for VoxelSceneError {
    fn from(value: SceneError) -> Self {
        Self::Scene(value)
    }
}

pub fn build_content(request: &ContentRequest) -> Result<EntityGeometry, VoxelSceneError> {
    if request.revision != request.snapshot.version() {
        return Err(VoxelSceneError::SnapshotRevision);
    }
    let mut cells = Vec::new();
    let mut bounds: Option<Bounds> = None;
    for &cell in &request.cells {
        let surface = build_region_surface(
            &request.snapshot,
            MergeProfile::Profile32,
            cell.0,
            MergeMode::CanonicalGreedy,
        )
        .map_err(VoxelSceneError::Build)?;
        let rects: Vec<_> = surface
            .faces
            .iter()
            .filter_map(|face| match &face.geometry {
                CpuFaceGeometry::FullRect(rect) => Some(rect.encode(MergeProfile::Profile32)),
                CpuFaceGeometry::Template(_) => None,
            })
            .collect::<Result<_, _>>()
            .map_err(|error| VoxelSceneError::Encoding(format!("{error:?}")))?;
        let mut templates = surface.templates.clone();
        for face in &surface.faces {
            if let CpuFaceGeometry::Template(template) = &face.geometry {
                templates.push(*template);
            }
        }
        templates.sort_by_key(|template| template.sort_key());
        templates.dedup();
        let template = build_template_mesh(&templates);
        if rects.is_empty() && template.vertices.is_empty() {
            continue;
        }
        let mut local_min = DVec3::splat(f64::INFINITY);
        let mut local_max = DVec3::splat(f64::NEG_INFINITY);
        let mut include = |point: DVec3| {
            local_min = local_min.min(point);
            local_max = local_max.max(point);
        };
        for face in &surface.faces {
            let CpuFaceGeometry::FullRect(rect) = &face.geometry else {
                continue;
            };
            let family = rect.family as u8;
            let normal = usize::from(family / 2);
            let tangents = match normal {
                0 => [1, 2],
                1 => [0, 2],
                _ => [0, 1],
            };
            for corner in 0..4 {
                let mut point = DVec3::ZERO;
                point[normal] = f64::from(rect.layer);
                point[tangents[0]] = f64::from(rect.start)
                    + if corner & 1 != 0 {
                        f64::from(rect.width)
                    } else {
                        0.0
                    };
                point[tangents[1]] = f64::from(rect.row)
                    + if corner & 2 != 0 {
                        f64::from(rect.height)
                    } else {
                        0.0
                    };
                include(GridVertex(point).meters());
            }
        }
        for vertex in &template.vertices {
            include(GridVertex(DVec3::from_array(vertex.position.map(f64::from))).meters());
        }
        let local_bounds = Bounds::new(local_min, local_max)?;
        let entity_bounds = Bounds::new(
            local_min + cell.origin_meters(),
            local_max + cell.origin_meters(),
        )?;
        bounds = Some(bounds.map_or(entity_bounds, |existing| existing.union(entity_bounds)));
        cells.push(CellMesh {
            cell,
            rects,
            template,
            keys: surface.key_table,
            local_bounds,
        });
    }
    Ok(EntityGeometry {
        entity: request.entity,
        revision: request.revision,
        cells,
        bounds,
    })
}

#[derive(Default)]
pub struct VoxelScene {
    pub instances: Scene,
    geometries: HashMap<GeometryHandle, EntityGeometry>,
    next_geometry: u64,
}

impl VoxelScene {
    pub fn build(&mut self, request: &ContentRequest) -> Result<EntityGeometry, VoxelSceneError> {
        let instance = self.instances.get(request.entity)?;
        if instance.revision != request.revision {
            return Err(SceneError::RevisionRegression.into());
        }
        self.instances.record_build(request.entity)?;
        build_content(request)
    }

    pub fn register(
        &mut self,
        identity: LogicalEntityId,
        pose: RigidPose,
    ) -> Result<RenderHandle, VoxelSceneError> {
        Ok(self.instances.register(identity, pose)?)
    }
    pub fn content_request(
        &mut self,
        entity: RenderHandle,
        snapshot: Arc<ModelVersion>,
    ) -> Result<Option<ContentRequest>, VoxelSceneError> {
        let revision = snapshot.version();
        self.instances.update_content(entity, revision)?;
        let active = self
            .instances
            .get(entity)?
            .geometry
            .and_then(|handle| self.geometries.get(&handle));
        if active.is_some_and(|geometry| geometry.revision == revision) {
            return Ok(None);
        }
        let mut cells = active.map_or_else(Vec::new, |geometry| {
            geometry.cells.iter().map(|cell| cell.cell).collect()
        });
        snapshot.for_each_block(|coordinate, _| cells.push(CellCoord(coordinate)));
        cells.sort_by_key(|coordinate| coordinate.0.to_array());
        cells.dedup();
        Ok(Some(ContentRequest {
            entity,
            revision,
            snapshot,
            cells,
        }))
    }
    pub fn publish(&mut self, geometry: EntityGeometry) -> Result<GeometryHandle, VoxelSceneError> {
        let instance = self.instances.get(geometry.entity)?;
        if instance.revision != geometry.revision {
            return Err(SceneError::RevisionRegression.into());
        }
        let old = instance.geometry;
        let generation = self
            .next_geometry
            .checked_add(1)
            .ok_or(VoxelSceneError::GeometryCapacity)?;
        let handle = GeometryHandle {
            slot: geometry.entity.slot,
            generation,
        };
        self.instances.publish_geometry(
            geometry.entity,
            geometry.revision,
            Some(handle),
            geometry.bounds,
        )?;
        self.next_geometry = generation;
        self.geometries.insert(handle, geometry);
        if let Some(old) = old {
            self.geometries.remove(&old);
        }
        Ok(handle)
    }
    pub fn geometry(&self, handle: GeometryHandle) -> Option<&EntityGeometry> {
        self.geometries.get(&handle)
    }
    pub fn remove(&mut self, entity: RenderHandle) -> Result<(), VoxelSceneError> {
        if let Some(handle) = self.instances.remove(entity)?.geometry {
            self.geometries.remove(&handle);
        }
        Ok(())
    }
    pub fn visible_cells(
        &self,
        entity: RenderHandle,
        camera: DVec3,
        view_projection: DMat4,
    ) -> Result<Vec<usize>, VoxelSceneError> {
        let instance = self.instances.get(entity)?;
        let Some(handle) = instance.geometry else {
            return Ok(Vec::new());
        };
        let geometry = &self.geometries[&handle];
        let relative_pose = RigidPose::new(
            instance.pose.translation() - camera,
            instance.pose.rotation(),
        )?;
        let frustum = Frustum::from_view_projection(view_projection);
        if !geometry
            .bounds
            .is_some_and(|bounds| frustum.intersects(bounds.transformed(relative_pose)))
        {
            return Ok(Vec::new());
        }
        Ok(geometry
            .cells
            .iter()
            .enumerate()
            .filter_map(|(index, cell)| {
                let cell_pose = RigidPose::new(
                    relative_pose.transform_point(cell.cell.origin_meters()),
                    relative_pose.rotation(),
                )
                .expect("finite Cell pose");
                frustum
                    .intersects(cell.local_bounds.transformed(cell_pose))
                    .then_some(index)
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DQuat;
    use voxel::{Symbol, VoxelModel};

    #[test]
    fn scale_negative_cells_and_motion_preserve_geometry() {
        assert_eq!(
            CellCoord::containing(IVec3::new(-1, -32, -33)).0,
            IVec3::new(-1, -1, -2)
        );
        assert_eq!(CellCoord(IVec3::ONE).origin_meters(), DVec3::splat(4.0));
        assert_eq!(GridVertex(DVec3::splat(0.5)).meters(), DVec3::splat(0.0625));
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        edit.set(IVec3::new(-1, 0, 0), Symbol::new(1, 2)).unwrap();
        edit.set(IVec3::new(0, 0, 0), Symbol::new(1, 2)).unwrap();
        edit.publish();
        let mut scene = VoxelScene::default();
        let entity = scene
            .register(LogicalEntityId(1), RigidPose::default())
            .unwrap();
        let request = scene
            .content_request(entity, model.snapshot())
            .unwrap()
            .unwrap();
        let geometry = scene.build(&request).unwrap();
        assert_eq!(geometry.cells.len(), 2);
        assert!(
            geometry
                .cells
                .iter()
                .all(|cell| cell.local_bounds.min.cmpge(DVec3::ZERO).all()
                    && cell.local_bounds.max.cmple(DVec3::splat(4.0)).all())
        );
        let bounds = geometry.bounds.unwrap();
        assert_eq!(bounds.min, DVec3::new(-0.125, 0.0, 0.0));
        assert_eq!(bounds.max, DVec3::new(0.125, 0.125, 0.125));
        let handle = scene.publish(geometry).unwrap();
        let original: Vec<_> = scene
            .geometry(handle)
            .unwrap()
            .cells
            .iter()
            .map(|cell| cell.rects.clone())
            .collect();
        for step in 0..120 {
            scene
                .instances
                .update_pose(
                    entity,
                    RigidPose::new(
                        DVec3::splat(1e9) + DVec3::X * step as f64,
                        DQuat::from_rotation_z(step as f64 * 0.01),
                    )
                    .unwrap(),
                )
                .unwrap();
            assert!(
                scene
                    .content_request(entity, model.snapshot())
                    .unwrap()
                    .is_none()
            );
        }
        assert_eq!(scene.instances.get(entity).unwrap().metrics.builds, 1);
        assert_eq!(
            scene
                .geometry(handle)
                .unwrap()
                .cells
                .iter()
                .map(|cell| cell.rects.clone())
                .collect::<Vec<_>>(),
            original
        );
        scene.remove(entity).unwrap();
        assert!(scene.geometry(handle).is_none());
        let replacement = scene
            .register(LogicalEntityId(1), RigidPose::default())
            .unwrap();
        assert_ne!(entity, replacement);
        assert!(scene.publish(build_content(&request).unwrap()).is_err());
    }

    #[test]
    fn overlapping_entities_keep_surfaces_and_empty_content_removes_bounds() {
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        edit.set(IVec3::ZERO, Symbol::new(1, 1)).unwrap();
        edit.publish();
        let mut scene = VoxelScene::default();
        for identity in 0..3 {
            let pose = RigidPose::new(if identity == 2 { DVec3::X * METERS_PER_VOXEL } else { DVec3::ZERO }, DQuat::IDENTITY).unwrap();
            let entity = scene
                .register(LogicalEntityId(identity), pose)
                .unwrap();
            let request = scene
                .content_request(entity, model.snapshot())
                .unwrap()
                .unwrap();
            let geometry = scene.build(&request).unwrap();
            assert_eq!(geometry.cells[0].rects.len(), 6);
            scene.publish(geometry).unwrap();
            assert_eq!(
                scene
                    .visible_cells(entity, DVec3::ZERO, DMat4::IDENTITY)
                    .unwrap(),
                vec![0]
            );
        }
        let entity = scene.instances.handle(LogicalEntityId(0)).unwrap();
        let mut edit = model.begin_edit();
        edit.set(IVec3::ZERO, Symbol::AIR).unwrap();
        edit.publish();
        let request = scene
            .content_request(entity, model.snapshot())
            .unwrap()
            .unwrap();
        let retry = scene
            .content_request(entity, model.snapshot())
            .unwrap()
            .unwrap();
        assert_eq!(retry.revision, request.revision);
        assert_eq!(retry.cells, request.cells);
        let geometry = scene.build(&request).unwrap();
        assert!(geometry.bounds.is_none());
        assert!(geometry.cells.is_empty());
        scene.publish(geometry).unwrap();
        assert!(scene.instances.get(entity).unwrap().world_bounds.is_none());
        assert!(
            scene
                .visible_cells(entity, DVec3::ZERO, DMat4::IDENTITY)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn content_replacement_keeps_identity_and_rejects_late_revision() {
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        edit.set(IVec3::ZERO, Symbol::new(1, 1)).unwrap();
        edit.publish();
        let mut scene = VoxelScene::default();
        let entity = scene.register(LogicalEntityId(1), RigidPose::default()).unwrap();
        let initial = scene.content_request(entity, model.snapshot()).unwrap().unwrap();
        let geometry = scene.build(&initial).unwrap();
        let original_handle = scene.publish(geometry).unwrap();
        let late_result = scene.build(&initial).unwrap();
        let mut edit = model.begin_edit();
        edit.set(IVec3::new(32, 0, 0), Symbol::new(1, 2)).unwrap();
        edit.publish();
        let current = scene.content_request(entity, model.snapshot()).unwrap().unwrap();
        assert_eq!(current.cells, vec![CellCoord(IVec3::ZERO), CellCoord(IVec3::X)]);
        assert!(scene.publish(late_result).is_err());
        assert_eq!(scene.instances.get(entity).unwrap().geometry, Some(original_handle));
        assert!(scene.geometry(original_handle).is_some());
        assert!(scene.content_request(entity, model.snapshot()).unwrap().is_some());
        let geometry = scene.build(&current).unwrap();
        let replacement = scene.publish(geometry).unwrap();
        assert_ne!(replacement, original_handle);
        assert!(scene.geometry(original_handle).is_none());
        assert_eq!(scene.instances.handle(LogicalEntityId(1)), Some(entity));
        assert_eq!(scene.instances.get(entity).unwrap().metrics.builds, 3);
        assert!(scene.content_request(entity, model.snapshot()).unwrap().is_none());
    }
}

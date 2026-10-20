//! Immutable LOD0 CPU output. MergeKey values are stable attribute identities;
//! u16 IDs are only compression indices into this Cell's private key table.
//! Exact contact differences and Cell-local merging come from the D2.3 kernel.

use super::{CellBuildInput, CellCoord, CellDependencies, CellMesh, VoxelSceneError};
use bootstarp_render::scene::{Bounds, RenderHandle};
use std::{
    mem::size_of,
    ops::{Deref, Range},
};
pub use voxel::surface_ir::codec::MergeKey;
use voxel::surface_ir::codec::SurfaceRecord;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArtifactIdentity {
    pub entity: RenderHandle,
    pub cell: CellCoord,
    pub lod: u8,
    pub revision: u64,
    pub config: super::BuildConfig,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MaterialGroup {
    pub key: MergeKey,
    pub rectangles: Range<usize>,
    pub triangle_indices: Range<usize>,
}

#[derive(Clone, Debug, PartialEq)]
/// One conservative Cell-bounded cluster per nonempty attribute group.
/// Spatial subdivision and a measured cluster size policy are not implemented yet.
pub struct GeometryCluster {
    pub material_group: usize,
    pub rectangles: Range<usize>,
    pub triangle_indices: Range<usize>,
    pub bounds: Bounds,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// CPU payload and requested owned capacity, not a physical allocation upper bound.
/// Arc headers, allocator rounding and transient worker scratch are excluded.
pub struct ArtifactMemory {
    pub payload_bytes: usize,
    pub owned_capacity_bytes: usize,
    pub measured_allocator_bytes: Option<usize>,
}

/// Complete immutable Cell output; owns no model snapshot or GPU resource.
pub struct MeshArtifact {
    identity: ArtifactIdentity,
    dependencies: CellDependencies,
    boundary: BoundarySamples,
    mesh: CellMesh,
    groups: Vec<MaterialGroup>,
    clusters: Vec<GeometryCluster>,
}

const FACE_SAMPLES: usize = (super::CELL_EDGE * super::CELL_EDGE) as usize;

#[derive(Clone, PartialEq, Eq)]
pub struct BoundarySamples {
    center: [[voxel::Symbol; FACE_SAMPLES]; 6],
    halo: [[voxel::Symbol; FACE_SAMPLES]; 6],
}

impl BoundarySamples {
    pub fn capture(input: &CellBuildInput) -> Self {
        Self::capture_source(input.dependencies().center.cell, |position| {
            input.symbol_at(position)
        })
    }

    pub fn capture_snapshot(cell: CellCoord, snapshot: &voxel::ModelVersion) -> Self {
        Self::capture_source(cell, |position| snapshot.symbol_at(position))
    }

    fn capture_source(
        cell: CellCoord,
        mut symbol_at: impl FnMut(glam::IVec3) -> voxel::Symbol,
    ) -> Self {
        let mut samples = Self {
            center: [[voxel::Symbol::AIR; FACE_SAMPLES]; 6],
            halo: [[voxel::Symbol::AIR; FACE_SAMPLES]; 6],
        };
        let origin = cell.0 * super::CELL_EDGE;
        for face in 0..6 {
            let axis = face / 2;
            let tangents = match axis {
                0 => [1, 2],
                1 => [0, 2],
                _ => [0, 1],
            };
            let positive = face % 2 == 0;
            for index in 0..FACE_SAMPLES {
                let mut position = origin;
                position[axis] += if positive { super::CELL_EDGE - 1 } else { 0 };
                position[tangents[0]] += index as i32 % super::CELL_EDGE;
                position[tangents[1]] += index as i32 / super::CELL_EDGE;
                samples.center[face][index] = symbol_at(position);
                position[axis] += if positive { 1 } else { -1 };
                samples.halo[face][index] = symbol_at(position);
            }
        }
        samples
    }

    pub fn same_face(&self, other: &Self, face: usize) -> bool {
        self.center[face] == other.center[face] && self.halo[face] == other.halo[face]
    }

    pub fn matches_neighbor(&self, neighbor: &Self, face: usize) -> bool {
        self.center[face] == neighbor.halo[face ^ 1] && self.halo[face] == neighbor.center[face ^ 1]
    }

    pub fn output_matches_neighbor(
        &self,
        neighbor: Option<&Self>,
        face: usize,
        rules: super::MaterialBuildRules,
    ) -> bool {
        (0..FACE_SAMPLES).all(|index| {
            let own = self.center[face][index];
            let adjacent = neighbor.map_or(voxel::Symbol::AIR, |samples| {
                samples.center[face ^ 1][index]
            });
            let output = super::kernel::contact_output;
            output(own, self.halo[face][index], face, rules) == output(own, adjacent, face, rules)
                && neighbor.is_none_or(|samples| {
                    output(adjacent, samples.halo[face ^ 1][index], face ^ 1, rules)
                        == output(adjacent, own, face ^ 1, rules)
                })
        })
    }

    pub fn same_output(&self, other: &Self, rules: super::MaterialBuildRules) -> bool {
        (0..6).all(|face| {
            (0..FACE_SAMPLES).all(|index| {
                let output = super::kernel::contact_output;
                output(
                    self.center[face][index],
                    self.halo[face][index],
                    face,
                    rules,
                ) == output(
                    other.center[face][index],
                    other.halo[face][index],
                    face,
                    rules,
                )
            })
        })
    }

    pub fn halo_is_air(&self, face: usize) -> bool {
        self.halo[face]
            .iter()
            .all(|symbol| *symbol == voxel::Symbol::AIR)
    }
}

impl Deref for MeshArtifact {
    type Target = CellMesh;
    fn deref(&self) -> &Self::Target {
        &self.mesh
    }
}

impl MeshArtifact {
    /// D2.3 kernel boundary: complete Cell-local geometry, no global key indices.
    /// Geometry semantics/coverage are the kernel's responsibility; encoding,
    /// bounds, material classification and ranges are checked before acceptance.
    pub fn from_mesh(input: &CellBuildInput, mesh: CellMesh) -> Result<Self, VoxelSceneError> {
        assemble(input, mesh)
    }
    pub fn identity(&self) -> &ArtifactIdentity {
        &self.identity
    }
    pub fn dependencies(&self) -> &CellDependencies {
        &self.dependencies
    }
    pub fn boundary(&self) -> &BoundarySamples {
        &self.boundary
    }
    pub fn material_groups(&self) -> &[MaterialGroup] {
        &self.groups
    }
    pub fn clusters(&self) -> &[GeometryCluster] {
        &self.clusters
    }
    pub fn is_empty(&self) -> bool {
        self.mesh.rects.is_empty() && self.mesh.template.indices.is_empty()
    }
    pub fn bounds(&self) -> Option<Bounds> {
        (!self.is_empty()).then_some(self.mesh.local_bounds)
    }
    pub fn stable_key(&self, local_index: u16) -> Option<MergeKey> {
        self.mesh.keys.keys.get(usize::from(local_index)).copied()
    }
    pub fn memory(&self) -> ArtifactMemory {
        let mesh = &self.mesh;
        let payload_bytes = mesh.rects.len() * size_of::<voxel::surface_ir::codec::RecordWords>()
            + mesh.template.vertices.len() * size_of::<crate::cpu::template_mesh::TemplateVertex>()
            + mesh.template.indices.len() * size_of::<u32>()
            + mesh.keys.keys.len() * size_of::<MergeKey>()
            + self.groups.len() * size_of::<MaterialGroup>()
            + self.clusters.len() * size_of::<GeometryCluster>();
        let owned_capacity_bytes = size_of::<Self>()
            + mesh.rects.capacity() * size_of::<voxel::surface_ir::codec::RecordWords>()
            + mesh.template.vertices.capacity()
                * size_of::<crate::cpu::template_mesh::TemplateVertex>()
            + mesh.template.indices.capacity() * size_of::<u32>()
            + mesh.keys.keys.capacity() * size_of::<MergeKey>()
            + self.groups.capacity() * size_of::<MaterialGroup>()
            + self.clusters.capacity() * size_of::<GeometryCluster>();
        ArtifactMemory {
            payload_bytes,
            owned_capacity_bytes,
            measured_allocator_bytes: None,
        }
    }
}

pub fn build_mesh_artifact(input: &CellBuildInput) -> Result<MeshArtifact, VoxelSceneError> {
    super::CellMesher::default().build(input)
}

#[cfg(test)]
fn build_cell_mesh(input: &CellBuildInput) -> Result<CellMesh, VoxelSceneError> {
    super::CellMesher::default().mesh(input)
}

fn assemble(input: &CellBuildInput, mesh: CellMesh) -> Result<MeshArtifact, VoxelSceneError> {
    assemble_controlled(input, mesh, &super::kernel::BuildCancellation::default())
}

pub(super) fn assemble_controlled(
    input: &CellBuildInput,
    mut mesh: CellMesh,
    cancellation: &super::kernel::BuildCancellation,
) -> Result<MeshArtifact, VoxelSceneError> {
    cancellation.check()?;
    let dependencies = input.dependencies().clone();
    dependencies.config.validate()?;
    if mesh.cell != dependencies.center.cell
        || mesh.keys.keys.len() > usize::from(u16::MAX)
        || mesh.keys.keys.windows(2).any(|pair| pair[0] >= pair[1])
        || mesh.template.indices.len() % 3 != 0
        || mesh.template.vertices.is_empty() != mesh.template.indices.is_empty()
    {
        return Err(VoxelSceneError::InvalidArtifact);
    }
    let cell_max = glam::DVec3::splat(f64::from(super::CELL_EDGE) * super::METERS_PER_VOXEL);
    let valid_point = |point: glam::DVec3| {
        point.is_finite()
            && point.cmpge(glam::DVec3::ZERO).all()
            && point.cmple(cell_max).all()
            && point.cmpge(mesh.local_bounds.min).all()
            && point.cmple(mesh.local_bounds.max).all()
    };
    if !valid_point(mesh.local_bounds.min) || !valid_point(mesh.local_bounds.max) {
        return Err(VoxelSceneError::InvalidArtifact);
    }
    for key in &mesh.keys.keys {
        if key.render_class != dependencies.config.materials.classes[usize::from(key.material)] {
            return Err(VoxelSceneError::InvalidArtifact);
        }
    }
    for words in &mesh.rects {
        cancellation.check()?;
        let record = SurfaceRecord::decode(*words, voxel::MergeProfile::Profile32)
            .map_err(|_| VoxelSceneError::InvalidArtifact)?;
        let normal = record.family as usize / 2;
        if normal >= 3 || usize::from(record.key.0) >= mesh.keys.keys.len() {
            return Err(VoxelSceneError::InvalidArtifact);
        }
        let tangents = match normal {
            0 => [1, 2],
            1 => [0, 2],
            _ => [0, 1],
        };
        for corner in 0..4 {
            let mut point = glam::DVec3::ZERO;
            point[normal] = f64::from(record.layer);
            point[tangents[0]] = f64::from(record.start)
                + if corner & 1 != 0 {
                    f64::from(record.width)
                } else {
                    0.0
                };
            point[tangents[1]] = f64::from(record.row)
                + if corner & 2 != 0 {
                    f64::from(record.height)
                } else {
                    0.0
                };
            if !valid_point(super::GridVertex(point).meters()) {
                return Err(VoxelSceneError::InvalidArtifact);
            }
        }
    }
    for vertex in &mesh.template.vertices {
        cancellation.check()?;
        if usize::from(vertex.material) >= mesh.keys.keys.len()
            || !valid_point(
                super::GridVertex(glam::DVec3::from_array(vertex.position.map(f64::from))).meters(),
            )
            || vertex
                .normal
                .iter()
                .chain(vertex.uv.iter())
                .any(|value| !value.is_finite())
        {
            return Err(VoxelSceneError::InvalidArtifact);
        }
    }
    for triangle in mesh.template.indices.as_chunks::<3>().0 {
        cancellation.check()?;
        let first = mesh
            .template
            .vertices
            .get(triangle[0] as usize)
            .ok_or(VoxelSceneError::InvalidArtifact)?;
        for &index in triangle {
            let vertex = mesh
                .template
                .vertices
                .get(index as usize)
                .ok_or(VoxelSceneError::InvalidArtifact)?;
            if vertex.material != first.material {
                return Err(VoxelSceneError::InvalidArtifact);
            }
        }
    }
    super::kernel::sort_controlled(
        &mut mesh.rects,
        |words| {
            SurfaceRecord::decode(*words, voxel::MergeProfile::Profile32)
                .expect("validated record")
                .key
                .0
        },
        cancellation,
    )?;
    let mut groups = Vec::with_capacity(mesh.keys.keys.len());
    let mut clusters = Vec::with_capacity(mesh.keys.keys.len());
    let triangles = mesh.template.indices.as_chunks_mut::<3>().0;
    super::kernel::sort_controlled(
        triangles,
        |triangle| mesh.template.vertices[triangle[0] as usize].material,
        cancellation,
    )?;
    cancellation.check()?;
    let mut rectangle_start = 0;
    let mut triangle_start = 0;
    for (key_index, &key) in mesh.keys.keys.iter().enumerate() {
        cancellation.check()?;
        let rectangle_end = rectangle_start
            + mesh.rects[rectangle_start..]
                .iter()
                .take_while(|words| {
                    SurfaceRecord::decode(**words, voxel::MergeProfile::Profile32)
                        .is_ok_and(|record| usize::from(record.key.0) == key_index)
                })
                .count();
        let triangle_end = triangle_start
            + mesh.template.indices[triangle_start..]
                .as_chunks::<3>()
                .0
                .iter()
                .take_while(|triangle| {
                    usize::from(mesh.template.vertices[triangle[0] as usize].material) == key_index
                })
                .count()
                * 3;
        if rectangle_end != rectangle_start || triangle_end != triangle_start {
            let group = MaterialGroup {
                key,
                rectangles: rectangle_start..rectangle_end,
                triangle_indices: triangle_start..triangle_end,
            };
            clusters.push(GeometryCluster {
                material_group: groups.len(),
                rectangles: group.rectangles.clone(),
                triangle_indices: group.triangle_indices.clone(),
                bounds: mesh.local_bounds,
            });
            groups.push(group);
        }
        rectangle_start = rectangle_end;
        triangle_start = triangle_end;
    }
    if rectangle_start != mesh.rects.len() || triangle_start != mesh.template.indices.len() {
        return Err(VoxelSceneError::InvalidArtifact);
    }
    Ok(MeshArtifact {
        identity: ArtifactIdentity {
            entity: dependencies.entity,
            cell: dependencies.center.cell,
            lod: dependencies.config.lod,
            revision: dependencies.center.revision,
            config: dependencies.config,
        },
        dependencies,
        boundary: BoundarySamples::capture(input),
        mesh,
        groups,
        clusters,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{CellArtifactBatch, VoxelScene, build_cell_artifacts};
    use bootstarp_render::scene::{LogicalEntityId, RigidPose};
    use glam::{DVec3, IVec3};
    use std::sync::Arc;
    use voxel::{Symbol, VoxelModel};

    #[test]
    fn partial_publish_preserves_bytes_stable_keys_identity_and_removes_empty() {
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        edit.set(IVec3::splat(5), Symbol::new(1, 200)).unwrap();
        edit.set(IVec3::new(69, 5, 5), Symbol::new(1, 200)).unwrap();
        edit.publish();
        let mut scene = VoxelScene::default();
        let entity = scene
            .register(LogicalEntityId(1), RigidPose::default())
            .unwrap();
        let initial = scene.cell_input_batch(entity, &model).unwrap();
        let result = scene.build_cells(&initial).unwrap();
        let handle = scene.publish_cells(result).unwrap();
        let untouched = scene.geometry(handle).unwrap().cells[1].clone();
        let original_rects = untouched.rects.clone();
        let original_template = untouched.template.clone();
        let original_keys = untouched.keys.clone();
        let stable = untouched.stable_key(0).unwrap();
        let mut edit = model.begin_edit();
        edit.set(IVec3::splat(6), Symbol::new(1, 1)).unwrap();
        edit.publish();
        let changed = scene.cell_input_batch(entity, &model).unwrap();
        assert_eq!(changed.cells(), &[CellCoord(IVec3::ZERO)]);
        let result = scene.build_cells(&changed).unwrap();
        let handle = scene.publish_cells(result).unwrap();
        let kept = &scene.geometry(handle).unwrap().cells[1];
        let changed_cell = &scene.geometry(handle).unwrap().cells[0];
        assert_eq!(changed_cell.stable_key(1), Some(stable));
        assert!(Arc::ptr_eq(&untouched, kept));
        assert_eq!(kept.rects, original_rects);
        assert_eq!(kept.template, original_template);
        assert_eq!(kept.keys, original_keys);
        assert_eq!(kept.stable_key(0), Some(stable));
        assert_eq!(scene.instances.handle(LogicalEntityId(1)), Some(entity));
        let mut edit = model.begin_edit();
        edit.set(IVec3::splat(5), Symbol::AIR).unwrap();
        edit.set(IVec3::splat(6), Symbol::AIR).unwrap();
        edit.publish();
        let deleted = scene.cell_input_batch(entity, &model).unwrap();
        let result = scene.build_cells(&deleted).unwrap();
        assert_eq!(result.artifacts().len(), 1);
        assert!(result.artifacts()[0].is_empty());
        assert_eq!(result.artifacts()[0].bounds(), None);
        assert!(result.artifacts()[0].clusters().is_empty());
        let handle = scene.publish_cells(result).unwrap();
        assert_eq!(scene.geometry(handle).unwrap().cells.len(), 1);
        assert!(Arc::ptr_eq(
            &scene.geometry(handle).unwrap().cells[0],
            &untouched
        ));
        assert!(
            scene
                .instances
                .get(entity)
                .unwrap()
                .local_bounds
                .unwrap()
                .min
                .x
                >= 8.0
        );
    }

    #[test]
    fn reject_incomplete_stale_config_generation_and_changed_baseline() {
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        edit.set(IVec3::splat(5), Symbol::new(1, 1)).unwrap();
        edit.publish();
        let mut scene = VoxelScene::default();
        let entity = scene
            .register(LogicalEntityId(1), RigidPose::default())
            .unwrap();
        let initial = scene.cell_input_batch(entity, &model).unwrap();
        assert!(CellArtifactBatch::from_artifacts(initial.clone(), Vec::new()).is_err());
        let stale = build_cell_artifacts(&initial).unwrap();
        scene.accept_cells(&stale).unwrap();
        let mut edit = model.begin_edit();
        edit.set(IVec3::splat(6), Symbol::new(1, 2)).unwrap();
        edit.publish();
        let current = scene.cell_input_batch(entity, &model).unwrap();
        assert!(scene.accept_cells(&stale).is_err());
        assert!(scene.publish_cells(stale).is_err());
        let old_cells = super::super::build_content(&super::super::ContentRequest {
            entity,
            revision: initial.revision(),
            cells: initial.cells().to_vec(),
            inputs: initial.clone(),
        })
        .unwrap();
        let rewrapped = super::super::EntityGeometry {
            revision: current.revision(),
            ..old_cells
        };
        assert!(matches!(
            scene.publish(rewrapped),
            Err(VoxelSceneError::InvalidArtifact)
        ));
        let result = build_cell_artifacts(&current).unwrap();
        let duplicate = build_cell_artifacts(&current).unwrap();
        scene.publish_cells(result).unwrap();
        assert!(matches!(
            scene.publish_cells(duplicate),
            Err(VoxelSceneError::BaselineMismatch)
        ));
        let inputs = scene.cell_input_batch(entity, &model).unwrap();
        let stale = build_cell_artifacts(&inputs).unwrap();
        scene
            .set_build_config(super::super::BuildConfig {
                revision: 1,
                ..Default::default()
            })
            .unwrap();
        assert!(matches!(
            scene.accept_cells(&stale),
            Err(VoxelSceneError::ConfigurationMismatch)
        ));
        assert!(scene.publish_cells(stale).is_err());
        let inputs = scene.cell_input_batch(entity, &model).unwrap();
        let stale = build_cell_artifacts(&inputs).unwrap();
        scene.remove(entity).unwrap();
        let replacement = scene
            .register(LogicalEntityId(1), RigidPose::default())
            .unwrap();
        assert_eq!(entity.slot, replacement.slot);
        assert_ne!(entity.generation, replacement.generation);
        assert!(scene.accept_cells(&stale).is_err());
        assert!(scene.publish_cells(stale).is_err());
    }

    #[test]
    fn artifact_metadata_groups_clusters_and_memory_are_complete() {
        fn pure_cpu<T: Send + Sync>() {}
        pure_cpu::<MeshArtifact>();
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        edit.set(IVec3::new(-1, 5, 5), Symbol::new(1, 1)).unwrap();
        edit.set(
            IVec3::new(-4, 5, 5),
            Symbol::new(voxel::Shape::RampUpXPos as u8, 2),
        )
        .unwrap();
        edit.publish();
        let entity = RenderHandle {
            slot: 7,
            generation: 9,
        };
        let inputs =
            super::super::CellInputBatch::capture(entity, &model, None, &[], Default::default())
                .unwrap();
        let input = inputs.inputs().next().unwrap();
        let artifact = build_mesh_artifact(&input).unwrap();
        assert_eq!(artifact.dependencies(), input.dependencies());
        assert_eq!(artifact.identity().entity, entity);
        assert_eq!(artifact.identity().cell, CellCoord(IVec3::new(-1, 0, 0)));
        assert_eq!(artifact.identity().lod, 0);
        assert_eq!(artifact.identity().revision, model.version());
        assert_eq!(artifact.identity().config, inputs.config());
        let bounds = artifact.bounds().unwrap();
        assert!(bounds.min.cmpge(DVec3::ZERO).all());
        assert!(bounds.max.cmple(DVec3::splat(4.0)).all());
        assert!(!artifact.rects.is_empty());
        assert!(!artifact.template.indices.is_empty());
        assert_eq!(
            artifact
                .material_groups()
                .iter()
                .map(|group| group.rectangles.len())
                .sum::<usize>(),
            artifact.rects.len()
        );
        assert_eq!(
            artifact
                .material_groups()
                .iter()
                .map(|group| group.triangle_indices.len())
                .sum::<usize>(),
            artifact.template.indices.len()
        );
        for (group, cluster) in artifact.material_groups().iter().zip(artifact.clusters()) {
            assert_eq!(group.rectangles, cluster.rectangles);
            assert_eq!(group.triangle_indices, cluster.triangle_indices);
            assert_eq!(cluster.bounds, bounds);
            assert_eq!(&artifact.material_groups()[cluster.material_group], group);
        }
        let memory = artifact.memory();
        assert_eq!(
            memory.payload_bytes,
            std::mem::size_of_val(artifact.rects.as_slice())
                + std::mem::size_of_val(artifact.template.vertices.as_slice())
                + std::mem::size_of_val(artifact.template.indices.as_slice())
                + std::mem::size_of_val(artifact.keys.keys.as_slice())
                + std::mem::size_of_val(artifact.material_groups())
                + std::mem::size_of_val(artifact.clusters())
        );
        assert!(memory.owned_capacity_bytes >= memory.payload_bytes + size_of::<MeshArtifact>());
        assert_eq!(memory.measured_allocator_bytes, None);
    }

    #[test]
    fn template_keys_above_255_and_material_classes_survive_local_encoding() {
        use voxel::surface_ir::{
            TemplateInstance,
            codec::{KeyTable, MergeKeyId, RenderClass},
        };
        let model = VoxelModel::empty();
        let mut config = super::super::BuildConfig::default();
        config.materials.classes[1] = RenderClass::Masked;
        config.materials.classes[2] = RenderClass::Blend;
        config.materials.interface = super::super::InterfaceRule::MaterialBoundaries;
        let batch = super::super::CellInputBatch::capture(
            RenderHandle {
                slot: 4,
                generation: 8,
            },
            &model,
            None,
            &[CellCoord(IVec3::ZERO)],
            config,
        )
        .unwrap();
        let input = batch.inputs().next().unwrap();
        assert!(build_mesh_artifact(&input).unwrap().is_empty());
        let keys = KeyTable::canonicalize((0..301).map(|index| MergeKey {
            material: (index % 3) as u8,
            render_class: config.materials.classes[index % 3],
            family_variant: 0,
            uv_mode: 0,
            uv_flags: index as u16,
            geometry_flags: 0,
            sample_flags: 0,
        }));
        let instances: Vec<_> = (0..301)
            .map(|index| TemplateInstance {
                template_id: 2,
                shape: 2,
                visible_face_mask: u16::MAX,
                position: [
                    (index % 10) as u16,
                    ((index / 10) % 10) as u16,
                    (index / 100) as u16,
                ],
                key: MergeKeyId(index as u16),
                flags: 0,
            })
            .collect();
        let mesh = CellMesh {
            cell: CellCoord(IVec3::ZERO),
            rects: Vec::new(),
            template: crate::cpu::build_template_mesh(&instances),
            keys: keys.clone(),
            local_bounds: Bounds::new(DVec3::ZERO, DVec3::splat(4.0)).unwrap(),
        };
        let artifact = MeshArtifact::from_mesh(&input, mesh).unwrap();
        assert_eq!(artifact.keys.len(), 301);
        for key_index in [0, 44, 255, 256, 300] {
            assert_eq!(
                artifact.stable_key(key_index),
                Some(keys.keys[usize::from(key_index)])
            );
            assert!(
                artifact
                    .template
                    .vertices
                    .iter()
                    .any(|vertex| vertex.material == key_index)
            );
        }
        assert_ne!(artifact.stable_key(44), artifact.stable_key(300));
        for class in [RenderClass::Opaque, RenderClass::Masked, RenderClass::Blend] {
            assert!(
                artifact
                    .material_groups()
                    .iter()
                    .any(|group| group.key.render_class == class)
            );
        }
        for group in artifact.material_groups() {
            for &index in &artifact.template.indices[group.triangle_indices.clone()] {
                assert_eq!(
                    artifact.stable_key(artifact.template.vertices[index as usize].material),
                    Some(group.key)
                );
            }
        }
    }

    #[test]
    fn cells_are_merge_hard_boundaries_and_results_do_not_retain_snapshots() {
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        edit.fill(IVec3::ZERO, IVec3::new(64, 2, 2), Symbol::new(1, 1))
            .unwrap();
        edit.publish();
        let batch = super::super::CellInputBatch::capture(
            RenderHandle {
                slot: 1,
                generation: 1,
            },
            &model,
            None,
            &[],
            Default::default(),
        )
        .unwrap();
        let snapshot = batch.inputs().next().unwrap().snapshot().clone();
        let references = Arc::strong_count(&snapshot);
        let results = build_cell_artifacts(&batch).unwrap();
        assert_eq!(Arc::strong_count(&snapshot), references);
        assert_eq!(results.artifacts().len(), 3);
        for (index, artifact) in results.artifacts().iter().enumerate() {
            assert_eq!(artifact.cell, CellCoord(IVec3::new(index as i32, 0, 0)));
            assert_eq!(artifact.rects.len(), if index == 1 { 4 } else { 5 });
            let bounds = artifact.bounds().unwrap();
            assert_eq!(bounds.min, DVec3::ZERO);
            assert_eq!(
                bounds.max,
                DVec3::new(if index == 2 { 0.125 } else { 4.0 }, 0.375, 0.375)
            );
            for words in &artifact.rects {
                let rect = SurfaceRecord::decode(*words, voxel::MergeProfile::Profile32).unwrap();
                assert!(rect.width <= super::super::CELL_EDGE as u16);
                assert!(rect.height <= super::super::CELL_EDGE as u16);
            }
        }
        let own_result_bytes = results.owned_metadata_bytes();
        assert!(own_result_bytes >= size_of::<CellArtifactBatch>());
    }

    #[test]
    fn malformed_geometry_and_mismatched_artifact_dependencies_are_rejected() {
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        edit.set(
            IVec3::splat(5),
            Symbol::new(voxel::Shape::RampUpXPos as u8, 2),
        )
        .unwrap();
        edit.publish();
        let batch = super::super::CellInputBatch::capture(
            RenderHandle {
                slot: 1,
                generation: 1,
            },
            &model,
            None,
            &[],
            Default::default(),
        )
        .unwrap();
        let input = batch.inputs().next().unwrap();
        let mut mesh = build_cell_mesh(&input).unwrap();
        mesh.keys.keys.push(mesh.keys.keys[0]);
        assert!(matches!(
            MeshArtifact::from_mesh(&input, mesh),
            Err(VoxelSceneError::InvalidArtifact)
        ));
        let mut mesh = build_cell_mesh(&input).unwrap();
        mesh.template.indices[0] = u32::MAX;
        assert!(matches!(
            MeshArtifact::from_mesh(&input, mesh),
            Err(VoxelSceneError::InvalidArtifact)
        ));
        let mut mesh = build_cell_mesh(&input).unwrap();
        mesh.template.vertices[0].material = u16::MAX;
        assert!(matches!(
            MeshArtifact::from_mesh(&input, mesh),
            Err(VoxelSceneError::InvalidArtifact)
        ));
        let mut mesh = build_cell_mesh(&input).unwrap();
        mesh.local_bounds = Bounds::new(DVec3::ZERO, DVec3::splat(0.1)).unwrap();
        assert!(matches!(
            MeshArtifact::from_mesh(&input, mesh),
            Err(VoxelSceneError::InvalidArtifact)
        ));
        let mut mesh = build_cell_mesh(&input).unwrap();
        mesh.template.vertices[0].position[0] = f32::NAN;
        assert!(matches!(
            MeshArtifact::from_mesh(&input, mesh),
            Err(VoxelSceneError::InvalidArtifact)
        ));
        let mut mesh = build_cell_mesh(&input).unwrap();
        mesh.cell = CellCoord(IVec3::ONE);
        assert!(matches!(
            MeshArtifact::from_mesh(&input, mesh),
            Err(VoxelSceneError::InvalidArtifact)
        ));
        let artifact = Arc::new(build_mesh_artifact(&input).unwrap());
        let other = super::super::CellInputBatch::capture(
            RenderHandle {
                slot: 1,
                generation: 2,
            },
            &model,
            None,
            &[],
            Default::default(),
        )
        .unwrap();
        assert!(CellArtifactBatch::from_artifacts(other, vec![artifact]).is_err());
    }
}

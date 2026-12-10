//! Cell-local kernel. Contact polygons use the exact arrangement of both square
//! diagonals: four disjoint quarter-square triangles in doubled integer units.
//! Boolean mask subtraction is polygon difference followed by triangulation,
//! not voxel occupancy clipping. This representation is specific to SHAPE_FACES.

use std::sync::{
    Arc, LazyLock,
    atomic::{AtomicBool, Ordering},
};

use bootstarp_render::scene::Bounds;
use glam::{DVec3, IVec3, Vec3};
use voxel::shape::{SHAPE_FACES, TemplateTriangle};
use voxel::surface_ir::codec::{KeyTable, MergeKey, MergeKeyId, RenderClass, SurfaceRecord};
use voxel::surface_ir::family::SurfaceFamily;
use voxel::{MergeProfile, Symbol};

use super::{
    CELL_EDGE, CellBuildInput, CellMesh, InterfaceRule, METERS_PER_VOXEL, MaterialBuildRules,
    MeshArtifact, VoxelSceneError,
};
use crate::cpu::{CpuTemplateMesh, template_mesh::TemplateVertex};

const EDGE: usize = CELL_EDGE as usize;
const PADDED: usize = EDGE + 2;
const VOLUME: usize = EDGE * EDGE * EDGE;
const _: () = assert!(EDGE == 32);

#[derive(Clone, Default)]
pub struct BuildCancellation {
    cancelled: Arc<AtomicBool>,
    #[cfg(test)]
    remaining: Option<Arc<std::sync::atomic::AtomicUsize>>,
    runtime: Option<bootstarp_tasks::Cancellation>,
}

impl BuildCancellation {
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    /// Combine domain invalidation with runtime shutdown without a watcher task.
    pub fn with_runtime(&self, runtime: bootstarp_tasks::Cancellation) -> Self {
        let mut combined = self.clone();
        combined.runtime = Some(runtime);
        combined
    }

    pub fn check(&self) -> Result<(), VoxelSceneError> {
        #[cfg(test)]
        if self
            .remaining
            .as_ref()
            .is_some_and(|remaining| remaining.fetch_sub(1, Ordering::AcqRel) <= 1)
        {
            self.cancel();
        }
        if self.cancelled.load(Ordering::Acquire)
            || self
                .runtime
                .as_ref()
                .is_some_and(|runtime| runtime.is_cancelled())
        {
            Err(VoxelSceneError::Cancelled)
        } else {
            Ok(())
        }
    }

    #[cfg(test)]
    pub(super) fn after_checks(checks: usize) -> Self {
        Self {
            remaining: Some(Arc::new(std::sync::atomic::AtomicUsize::new(checks))),
            ..Self::default()
        }
    }
}

/// Bounds on requested heap layouts, not allocator overhead or physical RSS.
/// Output arrays are reserved once; no geometric Vec growth is permitted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CellBuildPlan {
    pub scratch_bytes: usize,
    pub result_bytes: usize,
    pub rectangles: usize,
    pub triangles: usize,
    pub raw_keys: usize,
    provenance: Arc<()>,
    planned_bounds: [usize; 5],
}

impl CellBuildPlan {
    pub fn for_input(input: &CellBuildInput) -> Result<Self, VoxelSceneError> {
        Self::for_input_controlled(input, None)
    }

    /// Cancellable planning performs no per-cell heap allocation. The returned
    /// plan must be used with this immutable input; build never scans it again.
    pub fn for_input_controlled(
        input: &CellBuildInput,
        cancellation: Option<&BuildCancellation>,
    ) -> Result<Self, VoxelSceneError> {
        input.dependencies().config.validate()?;
        let mut rectangles = 0;
        let mut triangles = 0;
        let mut raw_keys = 0;
        let origin = input.dependencies().center.cell.0 * CELL_EDGE;
        let materials = input.dependencies().config.materials;
        for depth in 0..CELL_EDGE {
            for row in 0..CELL_EDGE {
                if let Some(cancellation) = cancellation {
                    cancellation.check()?;
                }
                for column in 0..CELL_EDGE {
                    let position = origin + IVec3::new(column, row, depth);
                    let symbol = input.symbol_at(position);
                    if symbol.shape() == 0 {
                        continue;
                    }
                    let faces = &SHAPE_FACES[usize::from(symbol.shape())];
                    raw_keys += 1 + usize::from(!faces.non_axis.is_empty());
                    triangles += faces
                        .non_axis
                        .iter()
                        .map(|face| face.triangles.len())
                        .sum::<usize>();
                    for direction in 0..6 {
                        let mut step = IVec3::ZERO;
                        step[direction / 2] = if direction % 2 == 0 { -1 } else { 1 };
                        let neighbor = input.symbol_at(position + step);
                        let covered = if subtract_neighbor(symbol, neighbor, materials) {
                            CONTACT_MASKS[usize::from(neighbor.shape())][direction ^ 1]
                        } else {
                            0
                        };
                        let visible =
                            CONTACT_MASKS[usize::from(symbol.shape())][direction] & !covered;
                        if visible == 15 {
                            rectangles += 1;
                        } else {
                            triangles += visible.count_ones() as usize;
                        }
                    }
                }
            }
        }
        let keys = raw_keys.min(usize::from(u16::MAX));
        // Standalone build_bounded captures boundary during assembly. Prepared
        // builds reuse their boundary; retaining this small workspace charge is
        // conservative for both paths, separate from retained result backing.
        let boundary_workspace = super::BoundarySamples::CAPTURE_WORKSPACE_BYTES;
        let scratch_bytes = boundary_workspace
            + std::mem::size_of::<CellMesher>()
            + PADDED.pow(3) * std::mem::size_of::<Symbol>()
            + VOLUME * std::mem::size_of::<[u16; 2]>()
            + raw_keys * std::mem::size_of::<MergeKey>();
        let result_bytes = std::mem::size_of::<MeshArtifact>()
            + MeshArtifact::PROVENANCE_RETAINED_BYTES
            + super::BoundarySamples::MAX_RETAINED_BYTES
            + 2 * std::mem::size_of::<usize>()
            + rectangles * std::mem::size_of::<voxel::surface_ir::codec::RecordWords>()
            + triangles * 3 * (std::mem::size_of::<TemplateVertex>() + std::mem::size_of::<u32>())
            + keys
                * (std::mem::size_of::<MergeKey>()
                    + std::mem::size_of::<super::MaterialGroup>()
                    + std::mem::size_of::<super::GeometryCluster>());
        Ok(Self {
            scratch_bytes,
            result_bytes,
            rectangles,
            triangles,
            raw_keys,
            provenance: input.provenance().clone(),
            planned_bounds: [scratch_bytes, result_bytes, rectangles, triangles, raw_keys],
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KernelStats {
    pub sampled_symbols: usize,
    pub plane_passes: usize,
    pub contact_tests: usize,
    pub visible_full_faces: usize,
    pub difference_triangles: usize,
    pub non_axis_triangles: usize,
    pub rectangles: usize,
}

/// Actual requested capacities, not allocator/RSS measurements or an upper bound.
/// Excludes output Vecs, artifact assembly/sorting, lazy shared shape tables and
/// retained input snapshots. Inline arrays are included exactly once in inline_bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScratchMemory {
    pub inline_bytes: usize,
    pub sample_capacity_bytes: usize,
    pub dense_key_capacity_bytes: usize,
    pub key_capacity_bytes: usize,
    pub owned_capacity_bytes: usize,
    pub measured_allocator_bytes: Option<usize>,
}

/// One instance per worker; build requires exclusive access, with no TLS/global
/// mutable workspace. Output owns its arrays and never borrows worker scratch.
pub struct CellMesher {
    samples: Vec<Symbol>,
    dense_keys: Vec<[u16; 2]>,
    keys: Vec<MergeKey>,
    visible_rows: [u32; EDGE],
    plane_keys: [u16; EDGE * EDGE],
    stats: KernelStats,
}

impl Default for CellMesher {
    fn default() -> Self {
        Self {
            samples: vec![Symbol::AIR; PADDED * PADDED * PADDED],
            dense_keys: vec![[u16::MAX; 2]; VOLUME],
            keys: Vec::new(),
            visible_rows: [0; EDGE],
            plane_keys: [u16::MAX; EDGE * EDGE],
            stats: KernelStats::default(),
        }
    }
}

impl CellMesher {
    pub(super) fn initialize_shared_shapes() {
        LazyLock::force(&SHAPE_FACES);
        LazyLock::force(&CONTACT_MASKS);
    }

    pub fn stats(&self) -> KernelStats {
        self.stats
    }

    pub fn scratch_memory(&self) -> ScratchMemory {
        let inline_bytes = std::mem::size_of::<Self>();
        let sample_capacity_bytes = self.samples.capacity() * std::mem::size_of::<Symbol>();
        let dense_key_capacity_bytes = self.dense_keys.capacity() * std::mem::size_of::<[u16; 2]>();
        let key_capacity_bytes = self.keys.capacity() * std::mem::size_of::<MergeKey>();
        ScratchMemory {
            inline_bytes,
            sample_capacity_bytes,
            dense_key_capacity_bytes,
            key_capacity_bytes,
            owned_capacity_bytes: inline_bytes
                + sample_capacity_bytes
                + dense_key_capacity_bytes
                + key_capacity_bytes,
            measured_allocator_bytes: None,
        }
    }

    pub fn build(&mut self, input: &CellBuildInput) -> Result<MeshArtifact, VoxelSceneError> {
        let mesh = self.mesh(input)?;
        MeshArtifact::from_mesh(input, mesh)
    }

    /// Scheduler entry; reservations must precede this call and worker creation.
    pub fn build_bounded(
        &mut self,
        input: &CellBuildInput,
        plan: &CellBuildPlan,
        cancellation: &BuildCancellation,
    ) -> Result<MeshArtifact, VoxelSceneError> {
        let mesh = self.mesh_bounded(input, plan, cancellation)?;
        super::artifact::assemble_controlled(input, mesh, cancellation)
    }

    /// Worker prepared path: consumes its cached exact boundary, never recaptures.
    pub(super) fn build_prepared_bounded(
        &mut self,
        input: &CellBuildInput,
        plan: &CellBuildPlan,
        boundary: super::BoundarySamples,
        cancellation: &BuildCancellation,
    ) -> Result<MeshArtifact, VoxelSceneError> {
        let mesh = self.mesh_bounded(input, plan, cancellation)?;
        super::artifact::assemble_prepared_controlled(input, mesh, boundary, cancellation)
    }

    fn mesh_bounded(
        &mut self,
        input: &CellBuildInput,
        plan: &CellBuildPlan,
        cancellation: &BuildCancellation,
    ) -> Result<CellMesh, VoxelSceneError> {
        cancellation.check()?;
        // Planning is a separate, cancellable admission stage. Replanning here
        // both doubles the symbol scan and invalidates preparation accounting.
        if self.keys.capacity() > plan.raw_keys
            || !Arc::ptr_eq(&plan.provenance, input.provenance())
            || plan.planned_bounds
                != [
                    plan.scratch_bytes,
                    plan.result_bytes,
                    plan.rectangles,
                    plan.triangles,
                    plan.raw_keys,
                ]
        {
            return Err(VoxelSceneError::InvalidArtifact);
        }
        self.mesh_controlled(input, Some(plan), cancellation)
    }

    pub(super) fn mesh(&mut self, input: &CellBuildInput) -> Result<CellMesh, VoxelSceneError> {
        self.mesh_controlled(input, None, &BuildCancellation::default())
    }

    fn mesh_controlled(
        &mut self,
        input: &CellBuildInput,
        plan: Option<&CellBuildPlan>,
        cancellation: &BuildCancellation,
    ) -> Result<CellMesh, VoxelSceneError> {
        input.dependencies().config.validate()?;
        self.stats = KernelStats::default();
        self.keys.clear();
        if let Some(plan) = plan {
            self.keys
                .try_reserve_exact(plan.raw_keys)
                .map_err(|_| VoxelSceneError::AllocationFailed)?;
        }
        let cell = input.dependencies().center.cell;
        let origin = cell.0 * CELL_EDGE;
        let materials = input.dependencies().config.materials;
        for depth in -1..=CELL_EDGE {
            for row in -1..=CELL_EDGE {
                cancellation.check()?;
                for column in -1..=CELL_EDGE {
                    let position = IVec3::new(column, row, depth);
                    let outside = position.cmplt(IVec3::ZERO).bitmask().count_ones()
                        + position
                            .cmpge(IVec3::splat(CELL_EDGE))
                            .bitmask()
                            .count_ones();
                    if outside > 1 {
                        continue;
                    }
                    let symbol = input.symbol_at(origin + position);
                    self.samples[sample_index(position)] = symbol;
                    self.stats.sampled_symbols += 1;
                    if outside == 0 && symbol.shape() != 0 {
                        self.keys.push(merge_key(symbol, materials, false));
                        if !SHAPE_FACES[usize::from(symbol.shape())].non_axis.is_empty() {
                            self.keys.push(merge_key(symbol, materials, true));
                        }
                    }
                }
            }
        }
        sort_controlled(&mut self.keys, |key| *key, cancellation)?;
        self.keys.dedup();
        if self.keys.len() > usize::from(u16::MAX) {
            return Err(VoxelSceneError::GeometryCapacity);
        }
        let mut template = CpuTemplateMesh::default();
        if let Some(plan) = plan {
            template
                .vertices
                .try_reserve_exact(plan.triangles * 3)
                .map_err(|_| VoxelSceneError::AllocationFailed)?;
            template
                .indices
                .try_reserve_exact(plan.triangles * 3)
                .map_err(|_| VoxelSceneError::AllocationFailed)?;
        }
        for depth in 0..EDGE {
            for row in 0..EDGE {
                cancellation.check()?;
                for column in 0..EDGE {
                    let position = IVec3::new(column as i32, row as i32, depth as i32);
                    let symbol = self.samples[sample_index(position)];
                    let dense_index = (depth * EDGE + row) * EDGE + column;
                    self.dense_keys[dense_index] = [u16::MAX; 2];
                    if symbol.shape() == 0 {
                        continue;
                    }
                    let axis_key = self
                        .keys
                        .binary_search(&merge_key(symbol, materials, false))
                        .expect("collected center key") as u16;
                    self.dense_keys[dense_index][0] = axis_key;
                    let faces = &SHAPE_FACES[usize::from(symbol.shape())];
                    if !faces.non_axis.is_empty() {
                        let key = self
                            .keys
                            .binary_search(&merge_key(symbol, materials, true))
                            .expect("collected template key")
                            as u16;
                        self.dense_keys[dense_index][1] = key;
                        for surface in &faces.non_axis {
                            for triangle in &surface.triangles {
                                emit_triangle(&mut template, triangle.vertices, position, key)?;
                                self.stats.non_axis_triangles += 1;
                            }
                        }
                    }
                }
            }
        }
        let mut rects = Vec::new();
        if let Some(plan) = plan {
            rects
                .try_reserve_exact(plan.rectangles)
                .map_err(|_| VoxelSceneError::AllocationFailed)?;
        }
        let mut minimum = DVec3::splat(f64::INFINITY);
        let mut maximum = DVec3::splat(f64::NEG_INFINITY);
        for direction in 0..6 {
            let axis = direction / 2;
            let axes = tangents(axis);
            let positive = direction % 2 == 1;
            let mut step = IVec3::ZERO;
            step[axis] = if positive { 1 } else { -1 };
            for layer in 0..EDGE {
                cancellation.check()?;
                self.stats.plane_passes += 1;
                self.visible_rows.fill(0);
                self.plane_keys.fill(u16::MAX);
                for row in 0..EDGE {
                    for column in 0..EDGE {
                        let mut position = IVec3::ZERO;
                        position[axis] = layer as i32;
                        position[axes[0]] = column as i32;
                        position[axes[1]] = row as i32;
                        let symbol = self.samples[sample_index(position)];
                        self.stats.contact_tests += 1;
                        let own = CONTACT_MASKS[usize::from(symbol.shape())][direction];
                        if own == 0 {
                            continue;
                        }
                        let neighbor = self.samples[sample_index(position + step)];
                        let covered = if subtract_neighbor(symbol, neighbor, materials) {
                            CONTACT_MASKS[usize::from(neighbor.shape())][direction ^ 1]
                        } else {
                            0
                        };
                        let visible = own & !covered;
                        let dense_index = (position.z as usize * EDGE + position.y as usize) * EDGE
                            + position.x as usize;
                        let key = self.dense_keys[dense_index][0];
                        if visible == 15 {
                            self.visible_rows[row] |= 1 << column;
                            self.plane_keys[row * EDGE + column] = key;
                            self.stats.visible_full_faces += 1;
                        } else {
                            for (sector, triangle) in CONTACT_TRIANGLES.iter().enumerate() {
                                if visible & (1 << sector) == 0 {
                                    continue;
                                }
                                let mut vertices = triangle.map(|index| {
                                    let mut point = Vec3::ZERO;
                                    point[axis] = if positive { 1.0 } else { 0.0 };
                                    point[axes[0]] = CONTACT_POINTS[index][0] as f32 * 0.5;
                                    point[axes[1]] = CONTACT_POINTS[index][1] as f32 * 0.5;
                                    point
                                });
                                if (axis == 1) == positive {
                                    vertices.swap(1, 2);
                                }
                                emit_triangle(&mut template, vertices, position, key)?;
                                self.stats.difference_triangles += 1;
                            }
                        }
                    }
                }
                for row in 0..EDGE {
                    while self.visible_rows[row] != 0 {
                        let start = self.visible_rows[row].trailing_zeros() as usize;
                        let key = self.plane_keys[row * EDGE + start];
                        let mut width = 1;
                        while start + width < EDGE
                            && self.visible_rows[row] & (1 << (start + width)) != 0
                            && self.plane_keys[row * EDGE + start + width] == key
                        {
                            width += 1;
                        }
                        let bits = (u32::MAX >> (EDGE - width)) << start;
                        let mut height = 1;
                        while row + height < EDGE
                            && self.visible_rows[row + height] & bits == bits
                            && (start..start + width).all(|column| {
                                self.plane_keys[(row + height) * EDGE + column] == key
                            })
                        {
                            height += 1;
                        }
                        for target in &mut self.visible_rows[row..row + height] {
                            *target &= !bits;
                        }
                        let record = SurfaceRecord {
                            family: SurfaceFamily::from_u8(direction as u8).expect("axis family"),
                            layer: (layer + usize::from(positive)) as i16,
                            row: row as u16,
                            start: start as u16,
                            width: width as u16,
                            height: height as u16,
                            key: MergeKeyId(key),
                        };
                        rects.push(
                            record
                                .encode(MergeProfile::Profile32)
                                .map_err(|error| VoxelSceneError::Encoding(format!("{error:?}")))?,
                        );
                        let mut lower = DVec3::ZERO;
                        lower[axis] = f64::from(record.layer);
                        lower[axes[0]] = start as f64;
                        lower[axes[1]] = row as f64;
                        let mut upper = lower;
                        upper[axes[0]] += width as f64;
                        upper[axes[1]] += height as f64;
                        minimum = minimum.min(lower);
                        maximum = maximum.max(upper);
                    }
                }
            }
        }
        self.stats.rectangles = rects.len();
        for vertex in &template.vertices {
            cancellation.check()?;
            let point = DVec3::from_array(vertex.position.map(f64::from));
            minimum = minimum.min(point);
            maximum = maximum.max(point);
        }
        let local_bounds = if rects.is_empty() && template.vertices.is_empty() {
            Bounds::new(DVec3::ZERO, DVec3::ZERO)?
        } else {
            Bounds::new(minimum * METERS_PER_VOXEL, maximum * METERS_PER_VOXEL)?
        };
        Ok(CellMesh {
            cell,
            rects,
            template,
            keys: KeyTable {
                keys: self.keys.clone(),
            },
            local_bounds,
        })
    }
}

/// In-place heapsort with bounded cancellation latency and no allocation.
pub(super) fn sort_controlled<Value, Key: Ord>(
    values: &mut [Value],
    key: impl Fn(&Value) -> Key,
    cancellation: &BuildCancellation,
) -> Result<(), VoxelSceneError> {
    let sift = |values: &mut [Value], mut root: usize| -> Result<(), VoxelSceneError> {
        loop {
            cancellation.check()?;
            let mut child = root * 2 + 1;
            if child >= values.len() {
                return Ok(());
            }
            if child + 1 < values.len() && key(&values[child]) < key(&values[child + 1]) {
                child += 1;
            }
            if key(&values[root]) >= key(&values[child]) {
                return Ok(());
            }
            values.swap(root, child);
            root = child;
        }
    };
    for root in (0..values.len() / 2).rev() {
        sift(values, root)?;
    }
    for end in (1..values.len()).rev() {
        cancellation.check()?;
        values.swap(0, end);
        sift(&mut values[..end], 0)?;
    }
    Ok(())
}

fn sample_index(position: IVec3) -> usize {
    ((position.z + 1) as usize * PADDED + (position.y + 1) as usize) * PADDED
        + (position.x + 1) as usize
}

fn merge_key(symbol: Symbol, materials: MaterialBuildRules, non_axis: bool) -> MergeKey {
    MergeKey {
        material: symbol.material(),
        render_class: materials.classes[usize::from(symbol.material())],
        family_variant: if non_axis { symbol.shape() } else { 0 },
        uv_mode: 0,
        uv_flags: 0,
        geometry_flags: 0,
        sample_flags: 0,
    }
}

pub(super) fn contact_output(
    own: Symbol,
    neighbor: Symbol,
    face: usize,
    rules: MaterialBuildRules,
) -> (u8, u8) {
    let direction = face ^ 1;
    let own_mask = CONTACT_MASKS[usize::from(own.shape())][direction];
    let neighbor_mask = CONTACT_MASKS[usize::from(neighbor.shape())][direction ^ 1];
    let visible = if subtract_neighbor(own, neighbor, rules) {
        own_mask & !neighbor_mask
    } else {
        own_mask
    };
    (visible, if visible == 0 { 0 } else { own.material() })
}

fn subtract_neighbor(own: Symbol, neighbor: Symbol, rules: MaterialBuildRules) -> bool {
    let own_class = rules.classes[usize::from(own.material())];
    let other_class = rules.classes[usize::from(neighbor.material())];
    match (own_class, other_class) {
        (RenderClass::Opaque, RenderClass::Opaque) => {
            rules.interface == InterfaceRule::OpaqueShapeCoverage
                || own.material() >= neighbor.material()
        }
        (_, RenderClass::Opaque) => true,
        (RenderClass::Blend, RenderClass::Blend) => own.material() >= neighbor.material(),
        _ => false,
    }
}

fn emit_triangle(
    mesh: &mut CpuTemplateMesh,
    vertices: [Vec3; 3],
    position: IVec3,
    key: u16,
) -> Result<(), VoxelSceneError> {
    let base = u32::try_from(mesh.vertices.len()).map_err(|_| VoxelSceneError::GeometryCapacity)?;
    if base > u32::MAX - 3 {
        return Err(VoxelSceneError::GeometryCapacity);
    }
    let normal = (vertices[1] - vertices[0])
        .cross(vertices[2] - vertices[0])
        .normalize();
    let absolute = normal.abs();
    let axis = if absolute.x >= absolute.y && absolute.x >= absolute.z {
        0
    } else if absolute.y >= absolute.z {
        1
    } else {
        2
    };
    let axes = tangents(axis);
    for point in vertices {
        mesh.vertices.push(TemplateVertex {
            position: (point + position.as_vec3()).to_array(),
            normal: normal.to_array(),
            uv: [point[axes[0]], point[axes[1]]],
            material: key,
        });
    }
    mesh.indices.extend_from_slice(&[base, base + 1, base + 2]);
    Ok(())
}

const CONTACT_POINTS: [[i32; 2]; 5] = [[0, 0], [2, 0], [2, 2], [0, 2], [1, 1]];
const CONTACT_TRIANGLES: [[usize; 3]; 4] = [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]];

fn tangents(axis: usize) -> [usize; 2] {
    match axis {
        0 => [1, 2],
        1 => [0, 2],
        _ => [0, 1],
    }
}

fn cross(first: [i32; 2], second: [i32; 2], point: [i32; 2]) -> i32 {
    (second[0] - first[0]) * (point[1] - first[1]) - (second[1] - first[1]) * (point[0] - first[0])
}

fn contact_mask(triangles: &[TemplateTriangle], axis: usize) -> u8 {
    let axes = tangents(axis);
    let mut mask = 0;
    for triangle in triangles {
        let points = triangle.vertices.map(|point| {
            let projected = [point[axes[0]], point[axes[1]]];
            assert!(projected.iter().all(|value| *value == 0.0 || *value == 1.0));
            projected.map(|value| (value * 2.0) as i32)
        });
        for (index, sector) in CONTACT_TRIANGLES.iter().enumerate() {
            let covered = sector.iter().all(|vertex| {
                let signs = std::array::from_fn::<_, 3, _>(|edge| {
                    cross(
                        points[edge],
                        points[(edge + 1) % 3],
                        CONTACT_POINTS[*vertex],
                    )
                });
                signs.iter().all(|sign| *sign >= 0) || signs.iter().all(|sign| *sign <= 0)
            });
            if covered {
                mask |= 1 << index;
            }
        }
    }
    mask
}

static CONTACT_MASKS: LazyLock<[[u8; 6]; 32]> = LazyLock::new(|| {
    std::array::from_fn(|shape| {
        std::array::from_fn(|direction| {
            contact_mask(&SHAPE_FACES[shape].axis[direction], direction / 2)
        })
    })
});

#[cfg(test)]
mod tests {
    use super::super::{BuildConfig, CellCoord, CellInputBatch};
    use super::*;
    use bootstarp_render::scene::RenderHandle;
    use std::collections::BTreeMap;
    use voxel::{VoxelModel, shape::ADJACENCY};

    type Point = [f64; 2];
    type Polygon = Vec<Point>;
    type ContactMap = BTreeMap<[i32; 4], Vec<[Point; 3]>>;

    fn input(model: &VoxelModel, config: BuildConfig, cell: CellCoord) -> CellBuildInput {
        CellInputBatch::capture(
            RenderHandle {
                slot: 9,
                generation: 3,
            },
            model,
            None,
            &[cell],
            config,
        )
        .unwrap()
        .input(cell)
    }

    fn signed_area(polygon: &[Point]) -> f64 {
        polygon
            .iter()
            .zip(polygon.iter().cycle().skip(1))
            .map(|(first, second)| first[0] * second[1] - first[1] * second[0])
            .sum::<f64>()
            * 0.5
    }

    fn clip(polygon: &[Point], distance: impl Fn(Point) -> f64) -> Polygon {
        let mut output = Vec::new();
        for (&first, &second) in polygon.iter().zip(polygon.iter().cycle().skip(1)) {
            let first_distance = distance(first);
            let second_distance = distance(second);
            if first_distance >= 0.0 {
                output.push(first);
            }
            if (first_distance >= 0.0) != (second_distance >= 0.0) {
                let fraction = first_distance / (first_distance - second_distance);
                output.push([
                    first[0] + fraction * (second[0] - first[0]),
                    first[1] + fraction * (second[1] - first[1]),
                ]);
            }
        }
        output
    }

    fn intersection(first: &[Point], second: &[Point]) -> Polygon {
        if signed_area(first).abs() == 0.0 || signed_area(second).abs() == 0.0 {
            return Vec::new();
        }
        let mut result = first.to_vec();
        let orientation = signed_area(second).signum();
        for (&start, &end) in second.iter().zip(second.iter().cycle().skip(1)) {
            result = clip(&result, |point| {
                orientation
                    * ((end[0] - start[0]) * (point[1] - start[1])
                        - (end[1] - start[1]) * (point[0] - start[0]))
            });
        }
        result
    }

    fn plane_point(direction: usize, point: Point) -> [f64; 3] {
        let axis = direction / 2;
        let axes = tangents(axis);
        let mut position = [0.0; 3];
        position[axis] = (direction % 2) as f64;
        position[axes[0]] = point[0];
        position[axes[1]] = point[1];
        position
    }

    fn height_constraints(shape: u8, position: [f64; 3]) -> Vec<f64> {
        if shape <= 1 {
            return vec![if shape == 1 { 1.0 } else { -1.0 }];
        }
        let (variant, down) = if shape < 10 {
            ((shape - 2) % 4, shape >= 6)
        } else if shape < 18 {
            ((shape - 10) % 4, shape >= 14)
        } else {
            ((shape - 18) % 4, shape >= 22)
        };
        let height = if down { 1.0 - position[2] } else { position[2] };
        if shape < 10 {
            let coordinate = position[usize::from(variant >= 2)];
            let ceiling = if variant % 2 == 0 {
                1.0 - coordinate
            } else {
                coordinate
            };
            vec![ceiling - height]
        } else {
            let ceiling_x = if variant & 1 == 0 {
                1.0 - position[0]
            } else {
                position[0]
            };
            let ceiling_y = if variant & 2 == 0 {
                1.0 - position[1]
            } else {
                position[1]
            };
            vec![ceiling_x - height, ceiling_y - height]
        }
    }

    fn analytic_contains(shape: u8, position: [f64; 3]) -> bool {
        if position
            .iter()
            .any(|coordinate| *coordinate < 0.0 || *coordinate > 1.0)
        {
            return false;
        }
        let distances = height_constraints(shape, position);
        if shape >= 18 {
            distances.iter().any(|value| *value >= 0.0)
        } else {
            distances.iter().all(|value| *value >= 0.0)
        }
    }

    fn reference_polygons(shape: u8, direction: usize) -> Vec<Polygon> {
        let square = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let count = height_constraints(shape, [0.0; 3]).len();
        let constraint =
            |index: usize, point| height_constraints(shape, plane_point(direction, point))[index];
        if shape >= 18 {
            (0..count)
                .map(|index| clip(&square, |point| constraint(index, point)))
                .collect()
        } else {
            vec![(0..count).fold(square, |polygon, index| {
                clip(&polygon, |point| constraint(index, point))
            })]
        }
    }

    fn reference_area(own: u8, neighbor: u8, direction: usize, subtract: bool) -> f64 {
        let own_polygons = reference_polygons(own, direction);
        let neighbor_polygons = reference_polygons(neighbor, direction ^ 1);
        let subsets = |polygons: &[Polygon]| -> Vec<(Polygon, f64)> {
            let mut terms = Vec::new();
            for subset in 1usize..(1 << polygons.len()) {
                let mut selected = polygons
                    .iter()
                    .enumerate()
                    .filter(|(index, _)| subset & (1 << index) != 0);
                let mut polygon = selected.next().unwrap().1.clone();
                for (_, next) in selected {
                    polygon = intersection(&polygon, next);
                }
                terms.push((
                    polygon,
                    if subset.count_ones() % 2 == 1 {
                        1.0
                    } else {
                        -1.0
                    },
                ));
            }
            terms
        };
        let mut area = 0.0;
        for (polygon, sign) in subsets(&own_polygons) {
            area += sign * signed_area(&polygon).abs();
            if subtract {
                for (other, other_sign) in subsets(&neighbor_polygons) {
                    area -= sign * other_sign * signed_area(&intersection(&polygon, &other)).abs();
                }
            }
        }
        area
    }

    #[test]
    fn publication_signature_matches_independent_shared_boundary_coverage() {
        for own in 0..26 {
            for neighbor in 0..26 {
                for face in 0..6 {
                    let direction = face ^ 1;
                    for interface in [
                        InterfaceRule::OpaqueShapeCoverage,
                        InterfaceRule::MaterialBoundaries,
                    ] {
                        for (material, adjacent_material) in [(1, 1), (1, 2), (2, 1)] {
                            let rules = MaterialBuildRules {
                                interface,
                                ..Default::default()
                            };
                            let subtract = interface == InterfaceRule::OpaqueShapeCoverage
                                || material >= adjacent_material;
                            let (mask, owner) = contact_output(
                                Symbol::new(own, material),
                                Symbol::new(neighbor, adjacent_material),
                                face,
                                rules,
                            );
                            let area = reference_area(own, neighbor, direction, subtract);
                            assert_eq!(
                                f64::from(mask.count_ones()) * 0.25,
                                area,
                                "own={own} neighbor={neighbor} face={face}"
                            );
                            assert_eq!(owner, if area == 0.0 { 0 } else { material });
                            for (sector, point) in
                                [[0.5, 0.125], [0.875, 0.5], [0.5, 0.875], [0.125, 0.5]]
                                    .into_iter()
                                    .enumerate()
                            {
                                let expected =
                                    analytic_contains(own, plane_point(direction, point))
                                        && !(subtract
                                            && analytic_contains(
                                                neighbor,
                                                plane_point(direction ^ 1, point),
                                            ));
                                assert_eq!(
                                    mask & (1 << sector) != 0,
                                    expected,
                                    "own={own} neighbor={neighbor} face={face} sector={sector}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    fn contacts(artifact: &MeshArtifact) -> ContactMap {
        let mut result = ContactMap::new();
        for words in &artifact.rects {
            let record = SurfaceRecord::decode(*words, MergeProfile::Profile32).unwrap();
            for row in record.row..record.row + record.height {
                for column in record.start..record.start + record.width {
                    result
                        .entry([
                            record.family as i32,
                            i32::from(record.layer),
                            i32::from(column),
                            i32::from(row),
                        ])
                        .or_default()
                        .extend([
                            [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]],
                            [[0.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
                        ]);
                }
            }
        }
        for triangle in artifact.template.indices.as_chunks::<3>().0 {
            let vertices = triangle.map(|index| artifact.template.vertices[index as usize]);
            let points = vertices.map(|vertex| Vec3::from_array(vertex.position));
            let normal = (points[1] - points[0])
                .cross(points[2] - points[0])
                .normalize();
            for vertex in vertices {
                assert!((Vec3::from_array(vertex.normal) - normal).length() < 1e-6);
                assert_eq!(vertex.material, vertices[0].material);
            }
            let Some(axis) = (0..3).find(|axis| normal[*axis].abs() == 1.0) else {
                continue;
            };
            let direction = axis * 2 + usize::from(normal[axis] > 0.0);
            let axes = tangents(axis);
            let minimum = points[0].min(points[1]).min(points[2]);
            let start = minimum[axes[0]].floor();
            let row = minimum[axes[1]].floor();
            let projected = points.map(|point| {
                [
                    f64::from(point[axes[0]] - start),
                    f64::from(point[axes[1]] - row),
                ]
            });
            assert!(signed_area(&projected).abs() > 0.0);
            result
                .entry([
                    direction as i32,
                    minimum[axis] as i32,
                    start as i32,
                    row as i32,
                ])
                .or_default()
                .push(projected);
        }
        result
    }

    fn check_contact(
        map: &ContactMap,
        position: IVec3,
        own: u8,
        neighbor: u8,
        direction: usize,
        subtract: bool,
    ) {
        let axis = direction / 2;
        let axes = tangents(axis);
        let triangles = map
            .get(&[
                direction as i32,
                position[axis] + (direction % 2) as i32,
                position[axes[0]],
                position[axes[1]],
            ])
            .map_or(&[][..], Vec::as_slice);
        let area = triangles
            .iter()
            .map(|triangle| signed_area(triangle).abs())
            .sum::<f64>();
        let expected = reference_area(own, neighbor, direction, subtract);
        assert!(
            (area - expected).abs() < 1e-9,
            "shape={own}/{neighbor} dir={direction} subtract={subtract} area={area}/{expected}"
        );
        for (index, triangle) in triangles.iter().enumerate() {
            for other in &triangles[index + 1..] {
                assert!(signed_area(&intersection(triangle, other)).abs() < 1e-9);
            }
        }
        for row in 0..7 {
            for column in 0..7 {
                let point = [
                    (f64::from(column) + 0.271) / 7.0,
                    (f64::from(row) + 0.619) / 7.0,
                ];
                let covered = triangles
                    .iter()
                    .filter(|triangle| {
                        let sign = signed_area(*triangle).signum();
                        triangle.iter().zip(triangle.iter().cycle().skip(1)).all(
                            |(first, second)| {
                                sign * ((second[0] - first[0]) * (point[1] - first[1])
                                    - (second[1] - first[1]) * (point[0] - first[0]))
                                    > 0.0
                            },
                        )
                    })
                    .count();
                let expected = analytic_contains(own, plane_point(direction, point))
                    && !(subtract
                        && analytic_contains(neighbor, plane_point(direction ^ 1, point)));
                assert_eq!(
                    covered,
                    usize::from(expected),
                    "coverage shape={own}/{neighbor} dir={direction} point={point:?}"
                );
            }
        }
    }

    #[test]
    fn exact_arrangement_covers_all_template_contacts() {
        for (shape, faces) in SHAPE_FACES.iter().enumerate() {
            for (direction, mask) in CONTACT_MASKS[shape].iter().enumerate() {
                assert_eq!(
                    mask.count_ones() as f32 * 0.25,
                    faces.axis_face_area(direction),
                    "shape={shape} direction={direction}"
                );
            }
        }
    }

    #[test]
    fn isolated_shapes_have_analytic_volume_and_outward_non_axis_geometry() {
        for shape in 1..26 {
            let mut model = VoxelModel::empty();
            let mut edit = model.begin_edit();
            edit.set(IVec3::ZERO, Symbol::new(shape, 1)).unwrap();
            edit.publish();
            let artifact = CellMesher::default()
                .build(&input(
                    &model,
                    BuildConfig::default(),
                    CellCoord(IVec3::ZERO),
                ))
                .unwrap();
            let mut volume = 0.0;
            for words in &artifact.rects {
                let record = SurfaceRecord::decode(*words, MergeProfile::Profile32).unwrap();
                let direction = record.family as usize;
                let sign = if direction % 2 == 1 { 1.0 } else { -1.0 };
                volume += sign
                    * f64::from(record.layer)
                    * f64::from(record.width)
                    * f64::from(record.height)
                    / 3.0;
            }
            for triangle in artifact.template.indices.as_chunks::<3>().0 {
                let vertices = triangle.map(|index| {
                    DVec3::from_array(
                        artifact.template.vertices[index as usize]
                            .position
                            .map(f64::from),
                    )
                });
                let cross = (vertices[1] - vertices[0]).cross(vertices[2] - vertices[0]);
                volume += vertices[0].dot(vertices[1].cross(vertices[2])) / 6.0;
                let normal = cross.normalize();
                let centroid = (vertices[0] + vertices[1] + vertices[2]) / 3.0;
                assert!(analytic_contains(
                    shape,
                    (centroid - normal / 1024.0).to_array()
                ));
                assert!(!analytic_contains(
                    shape,
                    (centroid + normal / 1024.0).to_array()
                ));
            }
            let expected = match shape {
                1 => 1.0,
                2..=9 => 0.5,
                10..=17 => 1.0 / 3.0,
                _ => 2.0 / 3.0,
            };
            assert!(
                (volume - expected).abs() < 1e-9,
                "shape={shape} volume={volume}/{expected}"
            );
            contacts(&artifact);
        }
    }

    #[test]
    fn high_symbol_cardinality_is_rejected_by_storage_not_silently_boxified() {
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        let mut first_failure = None;
        for index in 0..512 {
            let position = IVec3::new(index % 8 * 3, index / 8 % 8 * 3, index / 64 * 3);
            let symbol = Symbol::new(if index < 256 { 2 } else { 3 }, (index % 256) as u8);
            if let Err(error) = edit.set(position, symbol) {
                first_failure = Some((index, format!("{error:?}")));
                break;
            }
        }
        assert_eq!(
            first_failure,
            Some((
                32,
                "TableFull(TableFull(Symbol(shape=2, material=32)))".to_owned()
            ))
        );
    }

    #[test]
    fn exhaustive_shape_pairs_six_directions_match_independent_geometry() {
        let mut mesher = CellMesher::default();
        for direction in 0..6 {
            let mut model = VoxelModel::empty();
            let mut edit = model.begin_edit();
            let mut pairs = Vec::new();
            for own in 0..26 {
                for neighbor in 0..26 {
                    let index = usize::from(own) * 26 + usize::from(neighbor);
                    let base = IVec3::new(
                        (index % 10 * 3) as i32,
                        (index / 10 % 10 * 3) as i32,
                        (index / 100 * 3) as i32,
                    );
                    let mut step = IVec3::ZERO;
                    step[direction / 2] = 1;
                    let position = if direction % 2 == 1 {
                        base
                    } else {
                        base + step
                    };
                    let other = if direction % 2 == 1 {
                        base + step
                    } else {
                        base
                    };
                    edit.set(position, Symbol::new(own, 7)).unwrap();
                    edit.set(other, Symbol::new(neighbor, 7)).unwrap();
                    pairs.push((position, other, own, neighbor));
                }
            }
            edit.publish();
            let artifact = mesher
                .build(&input(
                    &model,
                    BuildConfig::default(),
                    CellCoord(IVec3::ZERO),
                ))
                .unwrap();
            let map = contacts(&artifact);
            for (position, other, own, neighbor) in pairs {
                check_contact(&map, position, own, neighbor, direction, true);
                check_contact(&map, other, neighbor, own, direction ^ 1, true);
                let hidden = CONTACT_MASKS[usize::from(own)][direction]
                    & !CONTACT_MASKS[usize::from(neighbor)][direction ^ 1]
                    == 0;
                if own != 0 && CONTACT_MASKS[usize::from(own)][direction] != 0 {
                    let adjacency_hidden = if direction % 2 == 1 {
                        ADJACENCY.occlusion(own, neighbor, direction / 2) != 0
                    } else {
                        ADJACENCY.occludes_neg(own, neighbor, direction / 2)
                    };
                    assert_eq!(hidden, adjacency_hidden);
                }
            }
            assert_eq!(mesher.stats().plane_passes, 6 * EDGE);
            assert_eq!(mesher.stats().contact_tests, 6 * VOLUME);
        }
    }

    #[test]
    fn material_interface_truth_table_and_cross_cell_ownership() {
        let classes = [RenderClass::Opaque, RenderClass::Masked, RenderClass::Blend];
        for rule in [
            InterfaceRule::OpaqueShapeCoverage,
            InterfaceRule::MaterialBoundaries,
        ] {
            for own_class in classes {
                for other_class in classes {
                    for same_material in [false, true] {
                        if same_material && own_class != other_class {
                            continue;
                        }
                        let mut config = BuildConfig::default();
                        config.materials.interface = rule;
                        config.materials.classes[3] = own_class;
                        let other_material = if same_material { 3 } else { 9 };
                        config.materials.classes[usize::from(other_material)] = other_class;
                        let subtract_own = match (own_class, other_class) {
                            (RenderClass::Opaque, RenderClass::Opaque) => {
                                same_material || rule == InterfaceRule::OpaqueShapeCoverage
                            }
                            (_, RenderClass::Opaque) => true,
                            (RenderClass::Blend, RenderClass::Blend) => same_material,
                            _ => false,
                        };
                        let subtract_other = matches!(
                            (other_class, own_class),
                            (_, RenderClass::Opaque) | (RenderClass::Blend, RenderClass::Blend)
                        );
                        for direction in 0..6 {
                            for cell_coordinate in [IVec3::ZERO, IVec3::splat(-1)] {
                                let axis = direction / 2;
                                let mut position = cell_coordinate * CELL_EDGE + IVec3::splat(7);
                                position[axis] = cell_coordinate[axis] * CELL_EDGE
                                    + if direction % 2 == 1 { CELL_EDGE - 1 } else { 0 };
                                let mut step = IVec3::ZERO;
                                step[axis] = if direction % 2 == 1 { 1 } else { -1 };
                                let other = position + step;
                                for (own_shape, other_shape) in [(1, 1), (1, 2), (4, 7), (18, 25)] {
                                    let mut model = VoxelModel::empty();
                                    let mut edit = model.begin_edit();
                                    edit.set(position, Symbol::new(own_shape, 3)).unwrap();
                                    edit.set(other, Symbol::new(other_shape, other_material))
                                        .unwrap();
                                    edit.publish();
                                    for (center, own, neighbor, face, subtract) in [
                                        (position, own_shape, other_shape, direction, subtract_own),
                                        (
                                            other,
                                            other_shape,
                                            own_shape,
                                            direction ^ 1,
                                            subtract_other,
                                        ),
                                    ] {
                                        let cell = CellCoord::containing(center);
                                        let artifact = CellMesher::default()
                                            .build(&input(&model, config, cell))
                                            .unwrap();
                                        check_contact(
                                            &contacts(&artifact),
                                            center - cell.0 * CELL_EDGE,
                                            own,
                                            neighbor,
                                            face,
                                            subtract,
                                        );
                                        for group in artifact.material_groups() {
                                            assert_eq!(
                                                group.key.render_class,
                                                config.materials.classes
                                                    [usize::from(group.key.material)]
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn exhaustive_shape_pairs_across_positive_and_negative_cell_boundaries() {
        let mut mesher = CellMesher::default();
        for direction in 0..6 {
            for offset in [0, -8] {
                let axis = direction / 2;
                let axes = tangents(axis);
                let mut model = VoxelModel::empty();
                let mut edit = model.begin_edit();
                let mut pairs = Vec::new();
                for own in 0..26 {
                    for neighbor in 0..26 {
                        let index = i32::from(own) * 26 + i32::from(neighbor);
                        let mut position = IVec3::ZERO;
                        position[axis] = (offset + index / 256 * 3) * CELL_EDGE
                            + if direction % 2 == 1 { CELL_EDGE - 1 } else { 0 };
                        position[axes[0]] = index % 16 * 2;
                        position[axes[1]] = index / 16 % 16 * 2;
                        let mut step = IVec3::ZERO;
                        step[axis] = if direction % 2 == 1 { 1 } else { -1 };
                        let other = position + step;
                        edit.set(position, Symbol::new(own, 7)).unwrap();
                        edit.set(other, Symbol::new(neighbor, 7)).unwrap();
                        pairs.push((position, other, own, neighbor));
                    }
                }
                edit.publish();
                let batch = CellInputBatch::capture(
                    RenderHandle {
                        slot: 9,
                        generation: 3,
                    },
                    &model,
                    None,
                    &[],
                    BuildConfig::default(),
                )
                .unwrap();
                let mut maps = BTreeMap::new();
                for input in batch.inputs() {
                    let artifact = mesher.build(&input).unwrap();
                    maps.insert(artifact.cell.0.to_array(), contacts(&artifact));
                }
                for (position, other, own, neighbor) in pairs {
                    for (center, first, second, face) in [
                        (position, own, neighbor, direction),
                        (other, neighbor, own, direction ^ 1),
                    ] {
                        let cell = CellCoord::containing(center);
                        check_contact(
                            &maps[&cell.0.to_array()],
                            center - cell.0 * CELL_EDGE,
                            first,
                            second,
                            face,
                            true,
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn worker_scratch_stats_are_real_and_repeatable() {
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        for index in 0..512 {
            let position = IVec3::new(index % 8 * 3, index / 8 % 8 * 3, index / 64 * 3);
            edit.set(
                position,
                Symbol::new(if index < 256 { 2 } else { 3 }, (index % 16) as u8),
            )
            .unwrap();
        }
        edit.publish();
        let input = input(&model, BuildConfig::default(), CellCoord(IVec3::ZERO));
        let mut mesher = CellMesher::default();
        let first = mesher.build(&input).unwrap();
        let memory = mesher.scratch_memory();
        let stats = mesher.stats();
        assert_eq!(stats.sampled_symbols, VOLUME + 6 * EDGE * EDGE);
        assert_eq!(stats.plane_passes, 192);
        assert_eq!(stats.contact_tests, 196_608);
        assert_eq!(
            stats.difference_triangles + stats.non_axis_triangles,
            first.template.indices.len() / 3
        );
        assert_eq!(stats.rectangles, first.rects.len());
        assert_eq!(first.keys.len(), 48);
        assert_eq!(
            memory.owned_capacity_bytes,
            std::mem::size_of::<CellMesher>()
                + mesher.samples.capacity() * std::mem::size_of::<Symbol>()
                + mesher.dense_keys.capacity() * std::mem::size_of::<[u16; 2]>()
                + mesher.keys.capacity() * std::mem::size_of::<MergeKey>()
        );
        assert_eq!(memory.measured_allocator_bytes, None);
        let second = mesher.build(&input).unwrap();
        assert_eq!(first.rects, second.rects);
        assert_eq!(first.template, second.template);
        assert_eq!(first.keys, second.keys);
        assert_eq!(mesher.scratch_memory(), memory);
        assert_eq!(mesher.stats(), stats);
        let empty = VoxelModel::empty();
        let empty_input =
            super::tests::input(&empty, BuildConfig::default(), CellCoord(IVec3::ZERO));
        assert!(mesher.build(&empty_input).unwrap().is_empty());
        assert_eq!(mesher.scratch_memory(), memory);
        println!("D2.3 worker stats={stats:?} scratch={memory:?}");
    }
}

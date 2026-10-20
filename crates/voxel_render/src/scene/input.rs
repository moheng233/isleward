//! D2.1 CPU-only frozen Cell inputs. The current layout is one Brick per Cell;
//! the sampling contract is LOD0, center plus six face neighbors (no AO).
//! Shapes currently come from immutable compiled tables. Material classification
//! and interface selection are captured by value; mutable registries are not read.
//! Wider sampling kernels must extend both dependency capture and invalidation.

use std::{mem::size_of, sync::Arc};

use bootstarp_render::scene::RenderHandle;
use glam::IVec3;
use voxel::surface_ir::codec::RenderClass;
use voxel::surface_ir::merge::MergeMode;
use voxel::{ModelVersion, VoxelModel};

use super::{CELL_EDGE, CellCoord, VoxelSceneError};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InterfaceRule {
    /// Opaque contacts remove overlap regardless of material. Non-opaque contacts
    /// use the same rules as MaterialBoundaries; they are never treated as solid.
    OpaqueShapeCoverage,
    /// Distinct opaque materials retain one interface (lower material ID owns it).
    /// Opaque hides Masked/Blend overlap; the opaque side remains. Masked coverage
    /// is unknown, so Masked/Masked and Masked/Blend retain both oriented surfaces.
    /// Equal Blend media remove overlap; different Blend media retain one surface
    /// owned by the lower material ID. Uncovered portions always remain.
    MaterialBoundaries,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaterialBuildRules {
    /// Frozen geometry-relevant classification, indexed by stable material identity.
    pub classes: [RenderClass; 256],
    pub interface: InterfaceRule,
}

impl Default for MaterialBuildRules {
    fn default() -> Self {
        Self {
            classes: [RenderClass::Opaque; 256],
            interface: InterfaceRule::OpaqueShapeCoverage,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BuildConfig {
    pub revision: u64,
    pub shape_revision: u64,
    pub material_geometry_revision: u64,
    pub interface_revision: u64,
    pub lod: u8,
    pub merge_mode: MergeMode,
    pub materials: MaterialBuildRules,
}

impl Default for BuildConfig {
    fn default() -> Self {
        Self {
            revision: 0,
            shape_revision: 0,
            material_geometry_revision: 0,
            interface_revision: 0,
            lod: 0,
            merge_mode: MergeMode::CanonicalGreedy,
            materials: MaterialBuildRules::default(),
        }
    }
}

impl BuildConfig {
    pub fn validate(self) -> Result<(), VoxelSceneError> {
        if self.lod != 0 || self.merge_mode != MergeMode::CanonicalGreedy {
            return Err(VoxelSceneError::UnsupportedConfiguration);
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContentBaseline {
    pub entity: RenderHandle,
    pub revision: u64,
    pub config: BuildConfig,
}

/// Content stamps deliberately use the model revision, including absent (air) Cells.
/// They are conservative snapshot stamps, not independently tracked Brick revisions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CellContentDependency {
    pub cell: CellCoord,
    pub revision: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CellDependencies {
    pub entity: RenderHandle,
    pub center: CellContentDependency,
    pub halo: [CellContentDependency; 6],
    pub config: BuildConfig,
}

/// One Arc retains the entire immutable model, not just the seven sampled Cells.
/// `measured_retained_bytes == None` means hard byte admission is NOT available.
/// The dense payload estimate excludes storage capacity, journals, palettes, masks,
/// Arc headers and allocator overhead; it is neither a measurement nor an upper bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SnapshotRetention {
    pub identity: usize,
    pub revision: u64,
    pub measured_retained_bytes: Option<usize>,
    pub estimated_dense_payload_bytes: usize,
}

#[derive(Clone, Debug)]
pub struct CellBuildInput {
    source: InputSource,
    dependencies: CellDependencies,
}

const LOCAL_EDGE: usize = CELL_EDGE as usize + 2;
pub const LOCAL_SAMPLE_COUNT: usize = LOCAL_EDGE * LOCAL_EDGE * LOCAL_EDGE;

#[derive(Clone, Debug)]
enum InputSource {
    Model(Arc<ModelVersion>),
    Local(Arc<[voxel::Symbol; LOCAL_SAMPLE_COUNT]>),
}

impl CellBuildInput {
    pub fn capture_local(
        entity: RenderHandle,
        model: &VoxelModel,
        cell: CellCoord,
        config: BuildConfig,
    ) -> Result<Self, VoxelSceneError> {
        config.validate()?;
        let snapshot = model.snapshot();
        let dependency = |cell| CellContentDependency {
            cell,
            revision: snapshot.version(),
        };
        let dependencies = CellDependencies {
            entity,
            center: dependency(cell),
            halo: [
                IVec3::X,
                -IVec3::X,
                IVec3::Y,
                -IVec3::Y,
                IVec3::Z,
                -IVec3::Z,
            ]
            .map(|offset| dependency(CellCoord(cell.0 + offset))),
            config,
        };
        Ok(Self {
            source: InputSource::Model(snapshot),
            dependencies,
        }
        .into_local())
    }

    pub fn snapshot(&self) -> &Arc<ModelVersion> {
        match &self.source {
            InputSource::Model(snapshot) => snapshot,
            InputSource::Local(_) => panic!("local Cell input does not retain a model"),
        }
    }

    /// Fixed requested allocation layout including the Arc counters; not RSS.
    pub const fn local_retained_bytes() -> usize {
        size_of::<[voxel::Symbol; LOCAL_SAMPLE_COUNT]>() + 2 * size_of::<usize>()
    }

    pub fn is_local(&self) -> bool {
        matches!(self.source, InputSource::Local(_))
    }

    pub fn symbol_at(&self, position: IVec3) -> voxel::Symbol {
        match &self.source {
            InputSource::Model(snapshot) => snapshot.symbol_at(position),
            InputSource::Local(samples) => {
                let local = position - self.dependencies.center.cell.0 * CELL_EDGE + IVec3::ONE;
                assert!(
                    local.cmpge(IVec3::ZERO).all()
                        && local.cmplt(IVec3::splat(LOCAL_EDGE as i32)).all()
                );
                samples[(local.z as usize * LOCAL_EDGE + local.y as usize) * LOCAL_EDGE
                    + local.x as usize]
            }
        }
    }

    /// Call only after reserving local_retained_bytes(). Copies from one frozen
    /// source revision and releases the entire model before returning.
    pub fn into_local(mut self) -> Self {
        if self.is_local() {
            return self;
        }
        let mut samples = [voxel::Symbol::AIR; LOCAL_SAMPLE_COUNT];
        let origin = self.dependencies.center.cell.0 * CELL_EDGE;
        for depth in -1..=CELL_EDGE {
            for row in -1..=CELL_EDGE {
                for column in -1..=CELL_EDGE {
                    let position = IVec3::new(column, row, depth);
                    let outside = position.cmplt(IVec3::ZERO).bitmask().count_ones()
                        + position
                            .cmpge(IVec3::splat(CELL_EDGE))
                            .bitmask()
                            .count_ones();
                    if outside <= 1 {
                        let local = position + IVec3::ONE;
                        samples[(local.z as usize * LOCAL_EDGE + local.y as usize) * LOCAL_EDGE
                            + local.x as usize] = self.symbol_at(origin + position);
                    }
                }
            }
        }
        self.source = InputSource::Local(Arc::new(samples));
        self
    }

    pub fn dependencies(&self) -> &CellDependencies {
        &self.dependencies
    }

    pub fn retention(&self) -> SnapshotRetention {
        match &self.source {
            InputSource::Model(snapshot) => snapshot_retention(snapshot),
            InputSource::Local(samples) => SnapshotRetention {
                identity: Arc::as_ptr(samples) as usize,
                revision: self.dependencies.center.revision,
                measured_retained_bytes: Some(Self::local_retained_bytes()),
                estimated_dense_payload_bytes: size_of::<[voxel::Symbol; LOCAL_SAMPLE_COUNT]>(),
            },
        }
    }

    /// Inline metadata only; the shared model allocation is reported separately.
    pub fn owned_metadata_bytes(&self) -> usize {
        size_of::<Self>()
    }
}

#[derive(Clone, Debug)]
pub struct CellInputBatch {
    entity: RenderHandle,
    snapshot: Arc<ModelVersion>,
    config: BuildConfig,
    invalidation: CellInvalidation,
    cells: Vec<CellCoord>,
    baseline: Option<ContentBaseline>,
    pub(super) continuation: Option<CellInvalidationCursor>,
}

#[derive(Clone, Debug)]
pub struct CellInvalidationCursor {
    entity: RenderHandle,
    config: BuildConfig,
    revision: u64,
    epoch_revision: u64,
    baseline: Option<ContentBaseline>,
    full: Option<FullInvalidationReason>,
    after: Option<[i32; 3]>,
    done: bool,
}

impl CellInvalidationCursor {
    pub fn new(
        entity: RenderHandle,
        model: &VoxelModel,
        baseline: Option<ContentBaseline>,
        config: BuildConfig,
    ) -> Self {
        let snapshot = model.snapshot();
        let full = match baseline {
            None => Some(FullInvalidationReason::Initial),
            Some(previous) if previous.entity != entity => {
                Some(FullInvalidationReason::EntityChanged)
            }
            Some(previous) if previous.config != config => {
                Some(FullInvalidationReason::ConfigurationChanged)
            }
            Some(previous)
                if previous.revision > snapshot.version()
                    || model
                        .any_dirty_between(previous.revision, &snapshot, |_| false)
                        .is_none() =>
            {
                Some(FullInvalidationReason::HistoryMissing)
            }
            _ => None,
        };
        Self {
            entity,
            config,
            revision: snapshot.version(),
            epoch_revision: snapshot.version(),
            baseline,
            full,
            after: None,
            done: false,
        }
    }

    pub fn is_done(&self) -> bool {
        self.done
    }

    pub fn revision(&self) -> u64 {
        self.revision
    }

    pub fn epoch_revision(&self) -> u64 {
        self.epoch_revision
    }

    pub(super) fn matches(&self, entity: RenderHandle, revision: u64, config: BuildConfig) -> bool {
        self.entity == entity && self.revision <= revision && self.config == config
    }

    pub(super) fn refresh(&mut self, model: &VoxelModel) {
        self.revision = model.version();
        if self.full.is_none()
            && self.baseline.is_some_and(|previous| {
                model
                    .any_dirty_between(previous.revision, &model.snapshot(), |_| false)
                    .is_none()
            })
        {
            self.full = Some(FullInvalidationReason::HistoryMissing);
        }
    }

    pub fn next_page(
        &mut self,
        model: &VoxelModel,
        previous_cells: impl Iterator<Item = CellCoord>,
        limit: usize,
    ) -> Result<Vec<CellCoord>, VoxelSceneError> {
        if model.version() != self.revision {
            return Err(VoxelSceneError::InvalidArtifact);
        }
        let mut page = Vec::new();
        if self.done {
            return Ok(page);
        }
        page.try_reserve_exact(limit)
            .map_err(|_| VoxelSceneError::AllocationFailed)?;
        let mut more = false;
        let mut visit = |cell: CellCoord| {
            let key = cell.0.to_array();
            if self.after.is_some_and(|after| key <= after) {
                return;
            }
            let Err(index) = page.binary_search_by_key(&key, |cell: &CellCoord| cell.0.to_array())
            else {
                return;
            };
            if page.len() == limit {
                more = true;
                if index == limit {
                    return;
                }
                page.pop();
            }
            page.insert(index, cell);
        };
        let snapshot = model.snapshot();
        if self.full.is_some() {
            snapshot.for_each_block(|cell, _| visit(CellCoord(cell)));
            previous_cells.for_each(&mut visit);
        } else if let Some(previous) = self.baseline
            && previous.revision != self.revision
        {
            if snapshot.journal().source_revision == previous.revision {
                for change in &snapshot.journal().changes {
                    visit(CellCoord(change.block));
                    for axis in 0..3 {
                        let mut offset = IVec3::ZERO;
                        offset[axis] = 1;
                        if change.whole_block || change.local_aabb.min[axis] == 0 {
                            visit(CellCoord(change.block - offset));
                        }
                        if change.whole_block || change.local_aabb.max[axis] == CELL_EDGE - 1 {
                            visit(CellCoord(change.block + offset));
                        }
                    }
                }
            } else if model
                .any_dirty_between(previous.revision, &snapshot, |block| {
                    visit(CellCoord(block));
                    for offset in super::FACE_OFFSETS {
                        visit(CellCoord(block + offset));
                    }
                    false
                })
                .is_none()
            {
                return Err(VoxelSceneError::InvalidArtifact);
            }
        }
        if more && limit == 0 {
            return Err(VoxelSceneError::BudgetBlocked(super::BudgetBlocked {
                kind: super::BudgetKind::Metadata,
                required: 1,
                limit,
            }));
        }
        self.after = page.last().map(|cell| cell.0.to_array());
        self.done = !more;
        Ok(page)
    }
}

impl CellInputBatch {
    pub(super) fn capture_page(
        model: &VoxelModel,
        mut cursor: CellInvalidationCursor,
        previous_cells: impl Iterator<Item = CellCoord>,
        limit: usize,
        active: impl Fn(CellCoord) -> Option<(super::BoundarySamples, BuildConfig)>,
        completed: impl Fn(CellCoord) -> bool,
        progressive_loading: bool,
    ) -> Result<Self, VoxelSceneError> {
        let entity = cursor.entity;
        let config = cursor.config;
        config.validate()?;
        let mut cells = cursor.next_page(model, previous_cells, limit.min(32))?;
        cells.retain(|&cell| !completed(cell));
        let snapshot = model.snapshot();
        Self::expand_boundaries(&mut cells, &snapshot, config, limit, active, progressive_loading)?;
        let invalidation = cursor.full.map_or_else(
            || CellInvalidation::Cells(cells.clone()),
            CellInvalidation::Full,
        );
        Ok(Self {
            entity,
            snapshot,
            config,
            invalidation,
            cells,
            baseline: cursor.baseline,
            continuation: Some(cursor),
        })
    }

    pub(super) fn capture_edit(
        entity: RenderHandle,
        model: &VoxelModel,
        source_revision: u64,
        config: BuildConfig,
        limit: usize,
        active: impl Fn(CellCoord) -> Option<(super::BoundarySamples, BuildConfig)>,
        progressive_loading: bool,
    ) -> Result<Self, VoxelSceneError> {
        let snapshot = model.snapshot();
        if source_revision > snapshot.version()
            || model.any_dirty_between(source_revision, &snapshot, |_| false).is_none()
        {
            return Err(VoxelSceneError::EditHistoryMissing);
        }
        let mut batch = Self::capture_bounded(
            entity,
            model,
            Some(ContentBaseline { entity, revision: source_revision, config }),
            std::iter::empty(),
            config,
            limit,
        )?;
        Self::expand_boundaries(&mut batch.cells, &snapshot, config, limit, active, progressive_loading)?;
        batch.invalidation = CellInvalidation::Cells(batch.cells.clone());
        Ok(batch)
    }

    fn expand_boundaries(
        cells: &mut Vec<CellCoord>,
        snapshot: &ModelVersion,
        config: BuildConfig,
        limit: usize,
        active: impl Fn(CellCoord) -> Option<(super::BoundarySamples, BuildConfig)>,
        progressive_loading: bool,
    ) -> Result<(), VoxelSceneError> {
        let mut index = 0;
        while index < cells.len() {
            let cell = cells[index];
            let boundary = super::BoundarySamples::capture_snapshot(cell, snapshot);
            for (face, offset) in super::FACE_OFFSETS.iter().enumerate() {
                let neighbor = CellCoord(cell.0 + *offset);
                if cells.contains(&neighbor) {
                    continue;
                }
                let adjacent = active(neighbor);
                if progressive_loading && adjacent.is_none() {
                    continue;
                }
                if adjacent
                    .as_ref()
                    .is_some_and(|(_, previous)| *previous != config)
                    || !boundary.output_matches_neighbor(
                        adjacent.as_ref().map(|(boundary, _)| boundary),
                        face,
                        config.materials,
                    )
                {
                    if cells.len() == limit {
                        return Err(VoxelSceneError::BudgetBlocked(super::BudgetBlocked {
                            kind: super::BudgetKind::Metadata,
                            required: limit.saturating_add(1),
                            limit,
                        }));
                    }
                    cells.push(neighbor);
                }
            }
            index += 1;
        }
        cells.sort_by_key(|cell| cell.0.to_array());
        Ok(())
    }

    pub fn continuation(&self) -> Option<&CellInvalidationCursor> {
        self.continuation.as_ref()
    }

    pub fn capture_bounded(
        entity: RenderHandle,
        model: &VoxelModel,
        baseline: Option<ContentBaseline>,
        previous_cells: impl Iterator<Item = CellCoord>,
        config: BuildConfig,
        limit: usize,
    ) -> Result<Self, VoxelSceneError> {
        config.validate()?;
        let mut cursor = CellInvalidationCursor::new(entity, model, baseline, config);
        let cells = cursor.next_page(model, previous_cells, limit)?;
        if !cursor.is_done() {
            return Err(VoxelSceneError::BudgetBlocked(super::BudgetBlocked {
                kind: super::BudgetKind::Metadata,
                required: limit.saturating_add(1),
                limit,
            }));
        }
        let invalidation = cursor.full.map_or_else(
            || CellInvalidation::Cells(cells.clone()),
            CellInvalidation::Full,
        );
        Ok(Self {
            entity,
            snapshot: model.snapshot(),
            config,
            invalidation,
            cells,
            baseline,
            continuation: None,
        })
    }

    pub fn capture(
        entity: RenderHandle,
        model: &VoxelModel,
        baseline: Option<ContentBaseline>,
        previous_cells: &[CellCoord],
        config: BuildConfig,
    ) -> Result<Self, VoxelSceneError> {
        Self::capture_bounded(
            entity,
            model,
            baseline,
            previous_cells.iter().copied(),
            config,
            512,
        )
    }

    pub(super) fn from_snapshot(
        entity: RenderHandle,
        snapshot: Arc<ModelVersion>,
        previous_cells: &[CellCoord],
        config: BuildConfig,
        invalidation: CellInvalidation,
    ) -> Self {
        let mut cells = match &invalidation {
            CellInvalidation::Full(_) => {
                let mut cells = previous_cells.to_vec();
                snapshot.for_each_block(|coordinate, _| cells.push(CellCoord(coordinate)));
                cells
            }
            CellInvalidation::Cells(cells) => cells.clone(),
        };
        cells.sort_by_key(|cell| cell.0.to_array());
        cells.dedup();
        Self {
            entity,
            snapshot,
            config,
            invalidation,
            cells,
            baseline: None,
            continuation: None,
        }
    }

    pub fn invalidation(&self) -> &CellInvalidation {
        &self.invalidation
    }

    pub fn baseline(&self) -> Option<ContentBaseline> {
        self.baseline
    }

    pub fn entity(&self) -> RenderHandle {
        self.entity
    }

    pub fn cells(&self) -> &[CellCoord] {
        &self.cells
    }

    pub fn revision(&self) -> u64 {
        self.snapshot.version()
    }

    pub fn config(&self) -> BuildConfig {
        self.config
    }

    pub fn inputs(&self) -> impl Iterator<Item = CellBuildInput> + '_ {
        self.cells.iter().map(|&cell| self.input(cell))
    }

    pub(super) fn input(&self, cell: CellCoord) -> CellBuildInput {
        let dependency = |cell| CellContentDependency {
            cell,
            revision: self.revision(),
        };
        CellBuildInput {
            source: InputSource::Model(Arc::clone(&self.snapshot)),
            dependencies: CellDependencies {
                entity: self.entity,
                center: dependency(cell),
                halo: [
                    IVec3::X,
                    -IVec3::X,
                    IVec3::Y,
                    -IVec3::Y,
                    IVec3::Z,
                    -IVec3::Z,
                ]
                .map(|offset| dependency(CellCoord(cell.0 + offset))),
                config: self.config,
            },
        }
    }

    pub fn retention(&self) -> SnapshotRetention {
        snapshot_retention(&self.snapshot)
    }

    /// Requested allocation sizes, excluding allocator overhead and the shared snapshot.
    pub fn owned_metadata_bytes(&self) -> usize {
        size_of::<Self>()
            + self.cells.capacity() * size_of::<CellCoord>()
            + match &self.invalidation {
                CellInvalidation::Cells(cells) => cells.capacity() * size_of::<CellCoord>(),
                CellInvalidation::Full(_) => 0,
            }
    }
}

fn snapshot_retention(snapshot: &Arc<ModelVersion>) -> SnapshotRetention {
    SnapshotRetention {
        identity: Arc::as_ptr(snapshot) as usize,
        revision: snapshot.version(),
        measured_retained_bytes: None,
        estimated_dense_payload_bytes: (snapshot.occupied_blocks() as usize)
            .saturating_mul((CELL_EDGE as usize).pow(3))
            .saturating_mul(size_of::<voxel::Symbol>()),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FullInvalidationReason {
    Initial,
    EntityChanged,
    HistoryMissing,
    ConfigurationChanged,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CellInvalidation {
    Full(FullInvalidationReason),
    Cells(Vec<CellCoord>),
}

pub fn invalidated_cells(
    model: &VoxelModel,
    snapshot: &ModelVersion,
    source_revision: Option<u64>,
) -> CellInvalidation {
    let Some(source) = source_revision else {
        return CellInvalidation::Full(FullInvalidationReason::Initial);
    };
    if source == snapshot.version() {
        return CellInvalidation::Cells(Vec::new());
    }
    if source > snapshot.version() {
        return CellInvalidation::Full(FullInvalidationReason::HistoryMissing);
    }
    let mut cells = Vec::new();
    if snapshot.journal().source_revision == source {
        for change in &snapshot.journal().changes {
            cells.push(CellCoord(change.block));
            for axis in 0..3 {
                let mut offset = IVec3::ZERO;
                offset[axis] = 1;
                if change.whole_block || change.local_aabb.min[axis] == 0 {
                    cells.push(CellCoord(change.block - offset));
                }
                if change.whole_block || change.local_aabb.max[axis] == CELL_EDGE - 1 {
                    cells.push(CellCoord(change.block + offset));
                }
            }
        }
    } else if let Some(blocks) = model.dirty_blocks_between(source, snapshot) {
        for block in blocks {
            cells.push(CellCoord(block));
            for offset in [IVec3::X, IVec3::Y, IVec3::Z] {
                cells.push(CellCoord(block - offset));
                cells.push(CellCoord(block + offset));
            }
        }
    } else {
        return CellInvalidation::Full(FullInvalidationReason::HistoryMissing);
    }
    cells.sort_by_key(|cell| cell.0.to_array());
    cells.dedup();
    CellInvalidation::Cells(cells)
}

#[cfg(test)]
mod tests {
    use super::*;
    use voxel::Symbol;

    fn entity() -> RenderHandle {
        RenderHandle {
            slot: 2,
            generation: 7,
        }
    }

    #[test]
    fn full_invalidation_pages_bound_metadata_and_keep_deleted_cells() {
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        for index in -515..515 {
            edit.set_block_uniform(IVec3::new(index, 0, 0), voxel::Symbol::new(1, 1))
                .unwrap();
        }
        edit.publish();
        let previous = [
            CellCoord(IVec3::new(-900, 0, 0)),
            CellCoord(IVec3::new(900, 0, 0)),
        ];
        let mut cursor =
            CellInvalidationCursor::new(entity(), &model, None, BuildConfig::default());
        let mut actual = Vec::new();
        while !cursor.is_done() {
            let page = cursor.next_page(&model, previous.into_iter(), 7).unwrap();
            assert!(page.len() <= 7 && page.capacity() == 7);
            actual.extend(page);
        }
        let mut expected = vec![previous[0]];
        expected.extend((-515..515).map(|index| CellCoord(IVec3::new(index, 0, 0))));
        expected.push(previous[1]);
        assert_eq!(actual, expected);
        assert!(matches!(
            CellInputBatch::capture_bounded(
                entity(),
                &model,
                None,
                previous.into_iter(),
                BuildConfig::default(),
                512
            ),
            Err(VoxelSceneError::BudgetBlocked(
                super::super::BudgetBlocked {
                    kind: super::super::BudgetKind::Metadata,
                    required: 513,
                    limit: 512
                }
            ))
        ));
        assert_eq!(actual.len(), 1032);
        write(&mut model, IVec3::ZERO, voxel::Symbol::AIR);
        assert!(cursor.next_page(&model, previous.into_iter(), 7).is_err());
    }

    #[test]
    fn incremental_pages_stream_history_and_match_unpaged_projection() {
        let mut model = VoxelModel::empty();
        write(&mut model, IVec3::ZERO, voxel::Symbol::new(1, 1));
        let previous = baseline(&model);
        for index in 1..8 {
            write(
                &mut model,
                IVec3::new(index * CELL_EDGE, 3, 3),
                voxel::Symbol::new(1, 1),
            );
        }
        let expected = invalidated_cells(&model, &model.snapshot(), Some(previous.revision));
        let mut cursor =
            CellInvalidationCursor::new(entity(), &model, Some(previous), BuildConfig::default());
        let mut actual = Vec::new();
        while !cursor.is_done() {
            actual.extend(cursor.next_page(&model, std::iter::empty(), 3).unwrap());
        }
        assert_eq!(CellInvalidation::Cells(actual), expected);
    }

    #[test]
    fn local_input_releases_model_and_preserves_frozen_geometry() {
        let mut model = VoxelModel::empty();
        write(&mut model, IVec3::new(31, 5, 5), Symbol::new(2, 1));
        write(&mut model, IVec3::new(32, 5, 5), Symbol::new(1, 2));
        let batch =
            CellInputBatch::capture(entity(), &model, None, &[], BuildConfig::default()).unwrap();
        let input = batch.input(CellCoord(IVec3::ZERO));
        let snapshot = Arc::downgrade(input.snapshot());
        let expected = super::super::build_mesh_artifact(&input).unwrap();
        let local = input.into_local();
        drop(batch);
        write(&mut model, IVec3::new(31, 5, 5), Symbol::AIR);
        assert!(snapshot.upgrade().is_none());
        let actual = super::super::build_mesh_artifact(&local).unwrap();
        assert_eq!(actual.rects, expected.rects);
        assert_eq!(actual.template, expected.template);
        assert_eq!(actual.dependencies(), expected.dependencies());
        assert!(local.is_local());
        assert_eq!(
            local.retention().measured_retained_bytes,
            Some(CellBuildInput::local_retained_bytes())
        );
    }

    fn write(model: &mut VoxelModel, coordinate: IVec3, symbol: Symbol) {
        let mut edit = model.begin_edit();
        edit.set(coordinate, symbol).unwrap();
        edit.publish();
    }

    fn baseline(model: &VoxelModel) -> ContentBaseline {
        ContentBaseline {
            entity: entity(),
            revision: model.version(),
            config: BuildConfig::default(),
        }
    }

    fn assert_cells(actual: CellInvalidation, expected: &[IVec3]) {
        let mut expected: Vec<_> = expected.iter().copied().map(CellCoord).collect();
        expected.sort_by_key(|cell| cell.0.to_array());
        assert_eq!(actual, CellInvalidation::Cells(expected));
    }

    #[test]
    fn positive_and_negative_boundary_edits_invalidate_face_neighbors() {
        for position in [
            IVec3::new(31, 5, 5),
            IVec3::new(32, 5, 5),
            IVec3::new(-1, 5, 5),
            IVec3::new(-32, 5, 5),
        ] {
            let mut model = VoxelModel::empty();
            let mut edit = model.begin_edit();
            edit.set(position, Symbol::new(1, 1)).unwrap();
            edit.publish();
            let CellInvalidation::Cells(cells) =
                invalidated_cells(&model, &model.snapshot(), Some(0))
            else {
                panic!("single-version journal must be available");
            };
            let center = CellCoord::containing(position);
            let neighbor = CellCoord(
                center.0
                    + if position.x.rem_euclid(CELL_EDGE) == 0 {
                        -IVec3::X
                    } else {
                        IVec3::X
                    },
            );
            assert!(cells.contains(&center));
            assert!(cells.contains(&neighbor));
            assert_eq!(cells.len(), 2);
        }
    }

    #[test]
    fn interior_corner_and_whole_block_project_only_affected_faces() {
        let mut model = VoxelModel::empty();
        write(&mut model, IVec3::splat(5), Symbol::new(1, 1));
        assert_cells(
            invalidated_cells(&model, &model.snapshot(), Some(0)),
            &[IVec3::ZERO],
        );
        let previous = model.version();
        write(&mut model, IVec3::splat(-1), Symbol::new(1, 1));
        assert_cells(
            invalidated_cells(&model, &model.snapshot(), Some(previous)),
            &[
                -IVec3::ONE,
                IVec3::new(0, -1, -1),
                IVec3::new(-1, 0, -1),
                IVec3::new(-1, -1, 0),
            ],
        );
        let previous = model.version();
        let mut edit = model.begin_edit();
        edit.fill(IVec3::ZERO, IVec3::splat(CELL_EDGE - 1), Symbol::new(1, 2))
            .unwrap();
        edit.publish();
        assert_cells(
            invalidated_cells(&model, &model.snapshot(), Some(previous)),
            &[
                IVec3::ZERO,
                IVec3::X,
                -IVec3::X,
                IVec3::Y,
                -IVec3::Y,
                IVec3::Z,
                -IVec3::Z,
            ],
        );
    }

    #[test]
    fn multi_version_block_history_is_bounded_and_conservative() {
        let mut model = VoxelModel::empty();
        write(&mut model, IVec3::splat(4), Symbol::new(1, 1));
        write(&mut model, IVec3::splat(5), Symbol::new(1, 1));
        assert_cells(
            invalidated_cells(&model, &model.snapshot(), Some(0)),
            &[
                IVec3::ZERO,
                IVec3::X,
                -IVec3::X,
                IVec3::Y,
                -IVec3::Y,
                IVec3::Z,
                -IVec3::Z,
            ],
        );
        assert_cells(
            invalidated_cells(&model, &model.snapshot(), Some(model.version())),
            &[],
        );
    }

    #[test]
    fn frozen_inputs_share_same_version_halo_and_ignore_later_edits() {
        fn assert_cpu_input<T: Send + Sync + 'static>() {}
        assert_cpu_input::<CellBuildInput>();
        assert_cpu_input::<CellInputBatch>();
        let mut model = VoxelModel::empty();
        let center = IVec3::new(-1, 5, 5);
        let neighbor = IVec3::new(0, 5, 5);
        let symbol = Symbol::new(1, 1);
        write(&mut model, center, symbol);
        write(&mut model, neighbor, symbol);
        let batch =
            CellInputBatch::capture(entity(), &model, None, &[], BuildConfig::default()).unwrap();
        let inputs: Vec<_> = batch.inputs().collect();
        assert_eq!(inputs.len(), 2);
        for input in &inputs {
            assert_eq!(input.dependencies().entity, entity());
            assert_eq!(input.dependencies().center.revision, batch.revision());
            assert!(
                input
                    .dependencies()
                    .halo
                    .iter()
                    .all(|dependency| dependency.revision == batch.revision())
            );
            assert!(Arc::ptr_eq(input.snapshot(), inputs[0].snapshot()));
            assert_eq!(input.retention(), batch.retention());
            assert_eq!(input.retention().measured_retained_bytes, None);
            assert!(input.owned_metadata_bytes() > 0);
        }
        assert!(
            inputs[0]
                .dependencies()
                .halo
                .iter()
                .any(|dependency| dependency.cell == inputs[1].dependencies().center.cell)
        );
        write(&mut model, neighbor, Symbol::AIR);
        write(&mut model, center, Symbol::new(1, 2));
        let input = &inputs[0];
        assert_eq!(input.snapshot().symbol_at(center), symbol);
        assert_eq!(input.snapshot().symbol_at(neighbor), symbol);
        let surface = crate::cpu::build_region_surface(
            input.snapshot(),
            voxel::MergeProfile::Profile32,
            input.dependencies().center.cell.0,
            input.dependencies().config.merge_mode,
        )
        .unwrap();
        assert_eq!(surface.faces.len(), 5);
        assert_eq!(surface.target_revision, batch.revision());
        assert!(model.version() > batch.revision());
        assert!(batch.owned_metadata_bytes() > size_of::<CellInputBatch>());
    }

    #[test]
    fn missing_history_full_capture_includes_deleted_previous_cells() {
        let mut model = VoxelModel::with_history_capacity(1);
        write(&mut model, IVec3::new(-1, 5, 5), Symbol::new(1, 1));
        let baseline = baseline(&model);
        write(&mut model, IVec3::new(-1, 5, 5), Symbol::AIR);
        write(&mut model, IVec3::splat(5), Symbol::new(1, 1));
        let batch = CellInputBatch::capture(
            entity(),
            &model,
            Some(baseline),
            &[CellCoord(-IVec3::X)],
            BuildConfig::default(),
        )
        .unwrap();
        assert_eq!(
            batch.invalidation(),
            &CellInvalidation::Full(FullInvalidationReason::HistoryMissing)
        );
        assert_eq!(
            batch.cells(),
            &[CellCoord(-IVec3::X), CellCoord(IVec3::ZERO)]
        );
    }

    #[test]
    fn generation_and_each_configuration_dependency_force_full_capture() {
        let mut model = VoxelModel::empty();
        write(&mut model, IVec3::splat(5), Symbol::new(1, 1));
        let previous = baseline(&model);
        let mut classified = BuildConfig::default();
        classified.materials.classes[1] = RenderClass::Masked;
        let mut interface = BuildConfig::default();
        interface.materials.interface = InterfaceRule::MaterialBoundaries;
        for config in [
            classified,
            interface,
            BuildConfig {
                revision: 1,
                ..BuildConfig::default()
            },
            BuildConfig {
                shape_revision: 1,
                ..BuildConfig::default()
            },
            BuildConfig {
                material_geometry_revision: 1,
                ..BuildConfig::default()
            },
            BuildConfig {
                interface_revision: 1,
                ..BuildConfig::default()
            },
        ] {
            let batch =
                CellInputBatch::capture(entity(), &model, Some(previous), &[], config).unwrap();
            assert_eq!(
                batch.invalidation(),
                &CellInvalidation::Full(FullInvalidationReason::ConfigurationChanged)
            );
            assert_eq!(batch.inputs().next().unwrap().dependencies().config, config);
        }
        let replacement = RenderHandle {
            generation: 8,
            ..entity()
        };
        let batch = CellInputBatch::capture(
            replacement,
            &model,
            Some(previous),
            &[],
            BuildConfig::default(),
        )
        .unwrap();
        assert_eq!(
            batch.invalidation(),
            &CellInvalidation::Full(FullInvalidationReason::EntityChanged)
        );
        assert_eq!(
            batch.inputs().next().unwrap().dependencies().entity,
            replacement
        );
        assert!(
            CellInputBatch::capture(
                entity(),
                &model,
                None,
                &[],
                BuildConfig {
                    lod: 1,
                    ..BuildConfig::default()
                }
            )
            .is_err()
        );
    }

    #[test]
    fn missing_history_is_explicit_full_invalidation() {
        let mut model = VoxelModel::with_history_capacity(1);
        for coordinate in 0..3 {
            let mut edit = model.begin_edit();
            edit.set(IVec3::splat(coordinate), Symbol::new(1, 1))
                .unwrap();
            edit.publish();
        }
        assert_eq!(
            invalidated_cells(&model, &model.snapshot(), Some(0)),
            CellInvalidation::Full(FullInvalidationReason::HistoryMissing)
        );
    }
}

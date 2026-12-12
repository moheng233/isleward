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
    // Identity of this exact immutable input, not a proof of kernel geometry.
    // Never replace on conversion, nor reuse when capturing another input/revision.
    provenance: Arc<()>,
}

/// Requested Arc<()> allocation layout (strong/weak counters, zero-sized payload).
/// Charged per input lease, even when clones share it. Source/local overlap may
/// conservatively charge it twice; conversions themselves allocate no new token.
pub const INPUT_PROVENANCE_RETAINED_BYTES: usize = 2 * size_of::<usize>();

const LOCAL_EDGE: usize = CELL_EDGE as usize + 2;
pub const LOCAL_SAMPLE_COUNT: usize = LOCAL_EDGE * LOCAL_EDGE * LOCAL_EDGE;

#[derive(Clone, Debug)]
enum InputSource {
    Model(Arc<ModelVersion>),
    Frozen(Arc<[voxel::Slot; 7]>),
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
            provenance: Arc::new(()),
        }
        .into_local())
    }

    pub fn snapshot(&self) -> &Arc<ModelVersion> {
        match &self.source {
            InputSource::Model(snapshot) => snapshot,
            InputSource::Frozen(_) | InputSource::Local(_) => {
                panic!("frozen/local Cell input does not retain a model")
            }
        }
    }

    /// Fixed requested allocation layout including the Arc counters; not RSS.
    pub const fn local_retained_bytes() -> usize {
        size_of::<[voxel::Symbol; LOCAL_SAMPLE_COUNT]>()
            + 2 * size_of::<usize>()
            + INPUT_PROVENANCE_RETAINED_BYTES
    }

    pub fn is_local(&self) -> bool {
        matches!(self.source, InputSource::Local(_))
    }

    /// Freeze only center and six face neighbors: exactly seven storage lookups,
    /// no voxel sampling. Releases this input's whole-model lease immediately.
    pub fn into_frozen(mut self) -> Self {
        if let InputSource::Model(snapshot) = &self.source {
            let center = self.dependencies.center.cell.0;
            let slots = std::array::from_fn(|index| {
                let block = if index == 0 {
                    center
                } else {
                    self.dependencies.halo[index - 1].cell.0
                };
                snapshot
                    .block_slot(block)
                    .cloned()
                    .unwrap_or(voxel::Slot::Empty)
            });
            self.source = InputSource::Frozen(Arc::new(slots));
        }
        self
    }

    pub fn freeze_blocks(&self) -> Self {
        self.clone().into_frozen()
    }

    pub fn is_frozen(&self) -> bool {
        matches!(self.source, InputSource::Frozen(_))
    }

    /// Conservative source lease, including the slot Arc and all pinned Chunk
    /// allocations. Repeated Chunk identities are intentionally overcharged.
    /// Actual layout upper bound for admission BEFORE freezing. Each of seven
    /// slots can pin a Chunk with both internal allocations and Arc counters.
    pub const fn frozen_retained_bytes_upper_bound() -> usize {
        size_of::<[voxel::Slot; 7]>()
            + 2 * size_of::<usize>()
            + 7 * (voxel::Chunk::MAX_REQUESTED_OWNED_BYTES + 2 * size_of::<usize>())
            + INPUT_PROVENANCE_RETAINED_BYTES
    }

    pub fn frozen_retained_bytes(&self) -> Option<usize> {
        let InputSource::Frozen(slots) = &self.source else {
            return None;
        };
        Some(
            size_of::<[voxel::Slot; 7]>()
                + 2 * size_of::<usize>()
                + slots
                    .iter()
                    .map(voxel::Slot::retained_chunk_bytes)
                    .sum::<usize>()
                + INPUT_PROVENANCE_RETAINED_BYTES,
        )
    }

    pub fn symbol_at(&self, position: IVec3) -> voxel::Symbol {
        match &self.source {
            InputSource::Model(snapshot) => snapshot.symbol_at(position),
            InputSource::Frozen(slots) => {
                let local = position - self.dependencies.center.cell.0 * CELL_EDGE;
                let block = local >> 5;
                let slot = if block == IVec3::ZERO {
                    Some(0)
                } else {
                    self.dependencies
                        .halo
                        .iter()
                        .position(|dependency| {
                            dependency.cell.0 - self.dependencies.center.cell.0 == block
                        })
                        .map(|index| index + 1)
                };
                slot.map_or(voxel::Symbol::AIR, |index| {
                    slots[index].read(local & IVec3::splat(CELL_EDGE - 1))
                })
            }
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
    pub fn into_local(self) -> Self {
        self.into_local_cancellable(|| false)
            .expect("non-cancelling localization")
    }

    /// Worker-only materialization. Checks cancellation once per sampled row;
    /// cancellation drops both scratch and source leases. Corners/edges stay AIR.
    /// Reserve local_retained_bytes plus the frozen source lease during conversion.
    pub fn into_local_cancellable(mut self, mut cancelled: impl FnMut() -> bool) -> Option<Self> {
        if cancelled() {
            return None;
        }
        if self.is_local() {
            return Some(self);
        }
        self = self.into_frozen();
        let InputSource::Frozen(slots) = &self.source else {
            unreachable!()
        };
        let mut samples = [voxel::Symbol::AIR; LOCAL_SAMPLE_COUNT];
        let mut store = |position: IVec3, symbol| {
            let local = position + IVec3::ONE;
            samples[(local.z as usize * LOCAL_EDGE + local.y as usize) * LOCAL_EDGE
                + local.x as usize] = symbol;
        };
        // Direct slot reads, not model/region lookup for each of the 38,912 samples.
        if !slots[0].is_empty() {
            for z in 0..CELL_EDGE {
                for y in 0..CELL_EDGE {
                    if cancelled() {
                        return None;
                    }
                    for x in 0..CELL_EDGE {
                        let local = IVec3::new(x, y, z);
                        store(local, slots[0].read(local));
                    }
                }
            }
        }
        for (face, dependency) in self.dependencies.halo.iter().enumerate() {
            let slot = &slots[face + 1];
            if slot.is_empty() {
                continue;
            }
            let offset = dependency.cell.0 - self.dependencies.center.cell.0;
            let axis = if offset.x != 0 {
                0
            } else if offset.y != 0 {
                1
            } else {
                2
            };
            for v in 0..CELL_EDGE {
                if cancelled() {
                    return None;
                }
                for u in 0..CELL_EDGE {
                    let mut position = IVec3::ZERO;
                    position[axis] = if offset[axis] < 0 { -1 } else { CELL_EDGE };
                    position[(axis + 1) % 3] = u;
                    position[(axis + 2) % 3] = v;
                    store(position, slot.read(position & IVec3::splat(CELL_EDGE - 1)));
                }
            }
        }
        if cancelled() {
            return None;
        }
        self.source = InputSource::Local(Arc::new(samples));
        Some(self)
    }

    /// Same-source identity for artifact publication (`Arc::ptr_eq`), not a proof
    /// of complete/correct geometry: the kernel remains responsible for that.
    /// Callers must retain a clone of the SAME input for validation. Recapturing
    /// equal dependencies/samples deliberately creates a different identity; old
    /// compatibility APIs may instead retain an exact-validation fallback.
    pub(super) fn provenance(&self) -> &Arc<()> {
        &self.provenance
    }

    pub fn dependencies(&self) -> &CellDependencies {
        &self.dependencies
    }

    pub fn retention(&self) -> SnapshotRetention {
        match &self.source {
            InputSource::Model(snapshot) => snapshot_retention(snapshot),
            InputSource::Frozen(slots) => SnapshotRetention {
                identity: Arc::as_ptr(slots) as usize,
                revision: self.dependencies.center.revision,
                measured_retained_bytes: self.frozen_retained_bytes(),
                estimated_dense_payload_bytes: 7
                    * (CELL_EDGE as usize).pow(3)
                    * size_of::<voxel::Symbol>(),
            },
            InputSource::Local(samples) => SnapshotRetention {
                identity: Arc::as_ptr(samples) as usize,
                revision: self.dependencies.center.revision,
                measured_retained_bytes: Some(Self::local_retained_bytes()),
                estimated_dense_payload_bytes: size_of::<[voxel::Symbol; LOCAL_SAMPLE_COUNT]>(),
            },
        }
    }

    /// Inline metadata plus the provenance allocation; excludes shared model
    /// storage. Frozen/local lease accounting also charges this token, so adding
    /// those leases to metadata is intentionally conservative, not deduplicated.
    pub fn owned_metadata_bytes(&self) -> usize {
        size_of::<Self>() + INPUT_PROVENANCE_RETAINED_BYTES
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

/// Entity-local camera priority in meters. Frustum planes point inward (`n.dot(p) + w >= 0`).
/// An absent frustum means distance-only; no camera means deterministic coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CellPriority {
    pub position: glam::Vec3,
    pub frustum: Option<[glam::Vec4; 6]>,
}

impl CellPriority {
    pub fn distance(position: glam::Vec3) -> Self {
        Self {
            position,
            frustum: None,
        }
    }

    fn key(self, cell: CellCoord) -> (bool, f32) {
        let min = cell.origin_meters().as_vec3();
        let max = min + glam::Vec3::splat((CELL_EDGE as f64 * super::METERS_PER_VOXEL) as f32);
        let visible = self.frustum.is_none_or(|planes| {
            planes.iter().all(|plane| {
                let n = plane.truncate();
                let support = glam::Vec3::new(
                    if n.x >= 0.0 { max.x } else { min.x },
                    if n.y >= 0.0 { max.y } else { min.y },
                    if n.z >= 0.0 { max.z } else { min.z },
                );
                n.dot(support) + plane.w >= 0.0
            })
        });
        (
            !visible,
            self.position
                .distance_squared(self.position.clamp(min, max)),
        )
    }
}

/// Default *whole-index* requested-byte budget, separate from each page's limit.
/// Includes room for a second vector during worker reprioritization/COW.
pub const DEFAULT_DISCOVERY_METADATA_BYTES: usize = 8 * 1024 * 1024;

#[derive(Clone, Debug)]
pub struct CellInvalidationCursor {
    entity: RenderHandle,
    config: BuildConfig,
    revision: u64,
    epoch_revision: u64,
    baseline: Option<ContentBaseline>,
    full: Option<FullInvalidationReason>,
    discovery_source: Option<Arc<ModelVersion>>,
    candidates: Option<Arc<Vec<CellCoord>>>,
    consumed: usize,
    pages: usize,
    priority: Option<CellPriority>,
    metadata_limit: usize,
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
            discovery_source: Some(snapshot),
            candidates: None,
            consumed: 0,
            pages: 0,
            priority: None,
            metadata_limit: DEFAULT_DISCOVERY_METADATA_BYTES,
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

    /// Refresh against an owned worker model from the SAME model lineage as
    /// `new`; revision numbers alone cannot establish lineage. Rejects revision
    /// rollback without mutating the cursor. Ordinary edits preserve the frozen
    /// discovery epoch, so the next epoch must use `epoch_revision()`, NOT
    /// `revision()`, as its baseline to revisit edits behind completed progress.
    /// Missing history explicitly restarts full discovery (including caller's
    /// previous cells). This checks history but never scans model storage or
    /// prepares/sorts an index; run subsequent discovery/reprioritization on the
    /// worker under its independent metadata budget.
    pub fn refresh_for_model(&mut self, model: &VoxelModel) -> Result<(), VoxelSceneError> {
        if model.version() < self.revision {
            return Err(VoxelSceneError::InvalidArtifact);
        }
        self.refresh(model);
        Ok(())
    }

    pub(super) fn refresh(&mut self, model: &VoxelModel) {
        self.revision = model.version();
        // Never advance epoch_revision for ordinary edits: a later epoch must
        // revisit even coordinates already completed by this frozen discovery.
        if self.full.is_none()
            && self.baseline.is_some_and(|previous| {
                model
                    .any_dirty_between(previous.revision, &model.snapshot(), |_| false)
                    .is_none()
            })
        {
            self.full = Some(FullInvalidationReason::HistoryMissing);
            self.discovery_source = Some(model.snapshot());
            self.epoch_revision = self.revision;
            self.candidates = None;
            self.consumed = 0;
            self.done = false;
        }
    }

    /// Requested owned/shared index bytes, separate from page metadata. Clones
    /// share immutable candidates; count this lease once by index_identity().
    pub fn owned_metadata_bytes(&self) -> usize {
        size_of::<Self>()
            + self.candidates.as_ref().map_or(0, |cells| {
                2 * size_of::<usize>()
                    + size_of::<Vec<CellCoord>>()
                    + cells.capacity() * size_of::<CellCoord>()
            })
    }

    pub fn index_identity(&self) -> Option<usize> {
        self.candidates
            .as_ref()
            .map(|cells| Arc::as_ptr(cells) as usize)
    }

    pub fn candidate_count(&self) -> usize {
        self.candidates.as_ref().map_or(0, |cells| cells.len())
    }

    pub fn remaining_candidates(&self) -> usize {
        self.candidate_count() - self.consumed
    }

    /// Before discovery, the cursor pins a whole-model source lease. It is
    /// deliberately not presented as a measured dense-byte upper bound.
    pub fn discovery_retention(&self) -> Option<SnapshotRetention> {
        self.discovery_source.as_ref().map(snapshot_retention)
    }

    fn index_capacity_limit(&self) -> usize {
        self.metadata_limit.saturating_sub(
            size_of::<Self>() + 2 * (size_of::<Vec<CellCoord>>() + 2 * size_of::<usize>()),
        ) / (2 * size_of::<CellCoord>())
    }

    fn metadata_blocked(&self, required: usize) -> VoxelSceneError {
        VoxelSceneError::BudgetBlocked(super::BudgetBlocked {
            kind: super::BudgetKind::Metadata,
            required,
            limit: self.metadata_limit,
        })
    }

    // A replacement limit takes effect even when admission fails. Retrying must
    // supply the real available envelope; no operation may fall back to the old
    // limit. Cached admission checks resident storage only, without rediscovery.
    fn apply_metadata_limit(&mut self, metadata_limit: usize) -> Result<(), VoxelSceneError> {
        self.metadata_limit = metadata_limit;
        let required = self.owned_metadata_bytes();
        if required > metadata_limit {
            return Err(self.metadata_blocked(required));
        }
        Ok(())
    }

    fn admit_reorder(&self) -> Result<(), VoxelSceneError> {
        // Keep the entire old backing, including consumed entries and spare
        // capacity, charged until replacement. Other pages may retain that Arc;
        // strong_count == 1 is not a prerequisite for this local peak bound.
        // try_reserve_exact requests the remaining backing; Arc::new also needs
        // a fresh Vec header and counters before the old Arc can be released.
        let required = self
            .remaining_candidates()
            .checked_mul(size_of::<CellCoord>())
            .and_then(|bytes| bytes.checked_add(size_of::<Vec<CellCoord>>()))
            .and_then(|bytes| bytes.checked_add(2 * size_of::<usize>()))
            .and_then(|bytes| bytes.checked_add(self.owned_metadata_bytes()))
            .ok_or_else(|| self.metadata_blocked(usize::MAX))?;
        if required > self.metadata_limit {
            return Err(self.metadata_blocked(required));
        }
        Ok(())
    }

    fn push_candidate(
        &self,
        cells: &mut Vec<CellCoord>,
        cell: CellCoord,
    ) -> Result<(), VoxelSceneError> {
        if cells.len() == cells.capacity() {
            let max = self.index_capacity_limit();
            if cells.len() >= max {
                return Err(self.metadata_blocked(self.metadata_limit.saturating_add(1)));
            }
            let extra = (max - cells.len()).min(256);
            cells
                .try_reserve_exact(extra)
                .map_err(|_| VoxelSceneError::AllocationFailed)?;
        }
        cells.push(cell);
        Ok(())
    }

    fn install_candidates(&mut self, mut cells: Vec<CellCoord>) -> Result<(), VoxelSceneError> {
        cells.sort_unstable_by_key(|cell| cell.0.to_array());
        cells.dedup();
        self.candidates = Some(Arc::new(cells));
        self.discovery_source = None;
        self.consumed = 0;
        self.done = self.candidate_count() == 0;
        self.reprioritize(self.priority)
    }

    /// Worker entry point for full discovery: only this cursor's frozen source
    /// is accessed, so the caller can move the cursor to an owned background job.
    /// `previous_cells` MUST include the previous generation, including deletions.
    /// Source is traversed exactly once. A failed admission installs no index.
    /// Cached calls apply the new limit and readmit resident storage without
    /// traversing the source/iterator. The new limit persists even on rejection;
    /// later reordering separately admits its old-plus-new allocation peak.
    pub fn prepare_full_index(
        &mut self,
        previous_cells: impl Iterator<Item = CellCoord>,
        metadata_limit: usize,
    ) -> Result<(), VoxelSceneError> {
        self.apply_metadata_limit(metadata_limit)?;
        if self.candidates.is_some() {
            return Ok(());
        }
        if self.full.is_none() {
            return Err(VoxelSceneError::InvalidArtifact);
        }
        if metadata_limit
            < size_of::<Self>() + 2 * (size_of::<Vec<CellCoord>>() + 2 * size_of::<usize>())
        {
            return Err(self.metadata_blocked(
                size_of::<Self>() + 2 * (size_of::<Vec<CellCoord>>() + 2 * size_of::<usize>()),
            ));
        }
        let source = self
            .discovery_source
            .as_ref()
            .ok_or(VoxelSceneError::InvalidArtifact)?;
        let mut cells = Vec::new();
        let mut result = Ok(());
        source.for_each_block(|cell, _| {
            if result.is_ok() {
                result = self.push_candidate(&mut cells, CellCoord(cell));
            }
        });
        result?;
        for cell in previous_cells {
            self.push_candidate(&mut cells, cell)?;
        }
        self.install_candidates(cells)
    }

    /// Explicit independent admission for the whole candidate index. May run on
    /// a worker borrowing the model, or use prepare_full_index without a model.
    /// Later pages never traverse model storage or previous_cells again. Cached
    /// calls still replace the limit (also on error) and readmit resident bytes;
    /// reprioritization must additionally fit its allocation peak in that limit.
    pub fn prepare_index(
        &mut self,
        model: &VoxelModel,
        previous_cells: impl Iterator<Item = CellCoord>,
        metadata_limit: usize,
    ) -> Result<(), VoxelSceneError> {
        self.apply_metadata_limit(metadata_limit)?;
        if self.candidates.is_some() {
            return Ok(());
        }
        if self.full.is_some() {
            return self.prepare_full_index(previous_cells, metadata_limit);
        }
        let minimum =
            size_of::<Self>() + 2 * (size_of::<Vec<CellCoord>>() + 2 * size_of::<usize>());
        if metadata_limit < minimum {
            return Err(self.metadata_blocked(minimum));
        }
        let snapshot = self
            .discovery_source
            .as_ref()
            .ok_or(VoxelSceneError::InvalidArtifact)?;
        let mut cells = Vec::new();
        if let Some(previous) = self.baseline
            && previous.revision != snapshot.version()
        {
            // Exact one-version projection, conservative block history otherwise.
            if snapshot.journal().source_revision == previous.revision {
                for change in &snapshot.journal().changes {
                    self.push_candidate(&mut cells, CellCoord(change.block))?;
                    for axis in 0..3 {
                        let mut offset = IVec3::ZERO;
                        offset[axis] = 1;
                        if change.whole_block || change.local_aabb.min[axis] == 0 {
                            self.push_candidate(&mut cells, CellCoord(change.block - offset))?;
                        }
                        if change.whole_block || change.local_aabb.max[axis] == CELL_EDGE - 1 {
                            self.push_candidate(&mut cells, CellCoord(change.block + offset))?;
                        }
                    }
                }
            } else {
                let mut result = Ok(());
                if model
                    .any_dirty_between(previous.revision, snapshot, |block| {
                        if result.is_ok() {
                            result = self.push_candidate(&mut cells, CellCoord(block));
                            for offset in super::FACE_OFFSETS {
                                if result.is_ok() {
                                    result =
                                        self.push_candidate(&mut cells, CellCoord(block + offset));
                                }
                            }
                        }
                        false
                    })
                    .is_none()
                {
                    // History disappeared before discovery: explicit full restart.
                    self.full = Some(FullInvalidationReason::HistoryMissing);
                    self.discovery_source = Some(model.snapshot());
                    self.epoch_revision = model.version();
                    return self.prepare_full_index(previous_cells, metadata_limit);
                }
                result?;
            }
        }
        self.install_candidates(cells)
    }

    /// Reorders ONLY uncompleted candidates; never rediscovers storage or clears
    /// progress. O(remaining log remaining), intended for a background job. The
    /// second vector's peak capacity is admitted against the latest independent
    /// index budget before allocating. Rejection preserves index/progress/priority.
    /// Every eighth page selects the oldest coordinate first, preventing repeated
    /// camera movements from starving off-screen candidates.
    pub fn reprioritize(&mut self, priority: Option<CellPriority>) -> Result<(), VoxelSceneError> {
        if priority.is_some_and(|camera| {
            !camera.position.is_finite()
                || camera
                    .frustum
                    .is_some_and(|planes| planes.iter().any(|plane| !plane.is_finite()))
        }) {
            return Err(VoxelSceneError::InvalidArtifact);
        }
        let Some(candidates) = &self.candidates else {
            self.priority = priority;
            return Ok(());
        };
        self.admit_reorder()?;
        let mut cells = Vec::new();
        cells
            .try_reserve_exact(candidates.len() - self.consumed)
            .map_err(|_| VoxelSceneError::AllocationFailed)?;
        cells.extend_from_slice(&candidates[self.consumed..]);
        if let Some(camera) = priority {
            cells.sort_unstable_by(|a, b| {
                let a_key = camera.key(*a);
                let b_key = camera.key(*b);
                a_key
                    .0
                    .cmp(&b_key.0)
                    .then_with(|| a_key.1.total_cmp(&b_key.1))
                    .then_with(|| a.0.to_array().cmp(&b.0.to_array()))
            });
        } else {
            cells.sort_unstable_by_key(|cell| cell.0.to_array());
        }
        self.candidates = Some(Arc::new(cells));
        self.consumed = 0;
        self.priority = priority;
        Ok(())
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
        if self.done {
            return Ok(Vec::new());
        }
        self.prepare_index(model, previous_cells, self.metadata_limit)?;
        if self.remaining_candidates() != 0 && limit == 0 {
            return Err(VoxelSceneError::BudgetBlocked(super::BudgetBlocked {
                kind: super::BudgetKind::Metadata,
                required: 1,
                limit,
            }));
        }
        let fairness_page = self.priority.is_some() && self.pages % 8 == 7;
        if fairness_page {
            self.admit_reorder()?;
        }
        // Page bytes have their own caller budget. Finish its fallible allocation
        // before changing the index, but reject a blocked fairness copy first.
        let mut page = Vec::new();
        page.try_reserve_exact(limit)
            .map_err(|_| VoxelSceneError::AllocationFailed)?;
        if fairness_page {
            // Copy only on fairness pages; ordinary pagination is O(page size)
            // and cloning the continuation remains O(1).
            self.reprioritize(self.priority)?;
            let cells = Arc::get_mut(self.candidates.as_mut().unwrap()).unwrap();
            if let Some((oldest, _)) = cells
                .iter()
                .enumerate()
                .min_by_key(|(_, cell)| cell.0.to_array())
            {
                cells.swap(0, oldest);
            }
        }
        let candidates = self.candidates.as_ref().unwrap();
        let count = limit.min(candidates.len() - self.consumed);
        page.extend_from_slice(&candidates[self.consumed..self.consumed + count]);
        page.sort_unstable_by_key(|cell| cell.0.to_array());
        self.consumed += count;
        self.pages += 1;
        self.done = self.consumed == candidates.len();
        Ok(page)
    }
}

impl CellInputBatch {
    /// Owned-worker paging entry point; move a `VoxelModel` clone, cursor,
    /// previous-generation Vec and active BoundarySamples/BuildConfig map into
    /// the background closure, then borrow those owned values here. No World or
    /// mutable registry access is needed. All arguments/closures MUST describe
    /// one caller-frozen entity/generation; `model` must be the cursor's model
    /// lineage and revision (call `refresh_for_model` after ordinary edits).
    /// `previous_cells` must include deleted previous cells; `active` must expose
    /// the frozen active boundary/config state and `completed` that generation's
    /// completed set. Do not fabricate missing active neighbors to bypass closure.
    ///
    /// `limit` bounds page cells INCLUDING boundary expansion; insufficient room
    /// returns BudgetBlocked, never weakens sampling/closure. Discovery uses the
    /// cursor's independent whole-index metadata budget; prepare_index beforehand
    /// for explicit admission. Discovery, boundary capture, camera sorting and
    /// fairness reprioritization are worker work, NOT a bounded host budget step.
    /// Retain the original cursor clone for retry on error. Success owns its
    /// snapshot and continuation; no argument borrow escapes. Snapshot retention
    /// still has unknown measured bytes, so this is not hard whole-model admission.
    pub fn capture_page(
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
        let mut cells = cursor.next_page(model, previous_cells, limit)?;
        cells.retain(|&cell| !completed(cell));
        let snapshot = model.snapshot();
        Self::expand_boundaries(
            &mut cells,
            &snapshot,
            config,
            limit,
            active,
            progressive_loading,
        )?;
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
            || model
                .any_dirty_between(source_revision, &snapshot, |_| false)
                .is_none()
        {
            return Err(VoxelSceneError::EditHistoryMissing);
        }
        let mut batch = Self::capture_bounded(
            entity,
            model,
            Some(ContentBaseline {
                entity,
                revision: source_revision,
                config,
            }),
            std::iter::empty(),
            config,
            limit,
        )?;
        Self::expand_boundaries(
            &mut batch.cells,
            &snapshot,
            config,
            limit,
            active,
            progressive_loading,
        )?;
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
            let mut boundary = None;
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
                    || !boundary
                        .get_or_insert_with(|| {
                            super::BoundarySamples::capture_snapshot(cell, snapshot)
                        })
                        .output_matches_neighbor(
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

    /// Main-thread-safe capture: seven slot lookups per Cell, no dense copies.
    pub fn frozen_inputs(&self) -> impl Iterator<Item = CellBuildInput> + '_ {
        self.inputs().map(CellBuildInput::into_frozen)
    }

    pub(super) fn input(&self, cell: CellCoord) -> CellBuildInput {
        let dependency = |cell| CellContentDependency {
            cell,
            revision: self.revision(),
        };
        CellBuildInput {
            source: InputSource::Model(Arc::clone(&self.snapshot)),
            provenance: Arc::new(()),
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
            + self.continuation.as_ref().map_or(0, |cursor| {
                cursor
                    .owned_metadata_bytes()
                    .saturating_sub(size_of::<CellInvalidationCursor>())
            })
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

    #[test]
    fn provenance_survives_clone_freeze_localize_but_not_recapture() {
        let mut model = VoxelModel::empty();
        write(&mut model, IVec3::splat(4), Symbol::new(1, 1));
        let batch =
            CellInputBatch::capture(entity(), &model, None, &[], BuildConfig::default()).unwrap();
        let input = batch.inputs().next().unwrap();
        let cloned = input.clone();
        let frozen = input.freeze_blocks();
        let local = frozen.clone().into_local_cancellable(|| false).unwrap();
        let local_again = local.clone().into_local();
        for converted in [&cloned, &frozen, &local, &local_again] {
            assert!(Arc::ptr_eq(input.provenance(), converted.provenance()));
            assert_eq!(input.dependencies(), converted.dependencies());
        }
        let recaptured = batch.inputs().next().unwrap();
        assert_eq!(input.dependencies(), recaptured.dependencies());
        assert!(!Arc::ptr_eq(input.provenance(), recaptured.provenance()));
        let captured_local = CellBuildInput::capture_local(
            entity(),
            &model,
            input.dependencies().center.cell,
            BuildConfig::default(),
        )
        .unwrap();
        assert!(!Arc::ptr_eq(
            input.provenance(),
            captured_local.provenance()
        ));
        assert_eq!(Arc::strong_count(input.provenance()), 5);
        assert_eq!(input.retention().measured_retained_bytes, None);
        assert_eq!(
            input.owned_metadata_bytes(),
            size_of::<CellBuildInput>() + INPUT_PROVENANCE_RETAINED_BYTES
        );
        assert!(
            frozen.frozen_retained_bytes().unwrap()
                <= CellBuildInput::frozen_retained_bytes_upper_bound()
        );
        write(&mut model, IVec3::splat(4), Symbol::AIR);
        let next = CellBuildInput::capture_local(
            entity(),
            &model,
            input.dependencies().center.cell,
            BuildConfig::default(),
        )
        .unwrap();
        assert!(!Arc::ptr_eq(input.provenance(), next.provenance()));
    }

    #[test]
    fn provenance_and_source_release_on_drop_and_cancellation() {
        for cancel_at in [1, 6, usize::MAX] {
            let mut model = VoxelModel::empty();
            write(&mut model, IVec3::splat(4), Symbol::new(1, 1));
            let batch =
                CellInputBatch::capture(entity(), &model, None, &[], BuildConfig::default())
                    .unwrap();
            let input = batch.inputs().next().unwrap();
            let source = Arc::downgrade(input.snapshot());
            let token = Arc::downgrade(input.provenance());
            drop(batch);
            drop(model);
            let mut checks = 0;
            let localized = input.into_local_cancellable(|| {
                checks += 1;
                checks >= cancel_at
            });
            assert!(source.upgrade().is_none());
            if cancel_at == usize::MAX {
                let localized = localized.unwrap();
                assert!(token.upgrade().is_some());
                let cloned = localized.clone();
                drop(localized);
                assert!(token.upgrade().is_some());
                drop(cloned);
            } else {
                assert!(localized.is_none());
            }
            assert!(token.upgrade().is_none());
        }
    }

    #[test]
    fn public_refresh_preserves_epoch_and_rejects_rollback() {
        let mut model = VoxelModel::empty();
        write(&mut model, IVec3::splat(4), Symbol::new(1, 1));
        let older = model.clone();
        let mut cursor =
            CellInvalidationCursor::new(entity(), &model, None, BuildConfig::default());
        let epoch = cursor.epoch_revision();
        write(&mut model, IVec3::new(100, 4, 4), Symbol::new(1, 1));
        cursor.refresh_for_model(&model).unwrap();
        assert_eq!(cursor.epoch_revision(), epoch);
        assert_eq!(cursor.revision(), model.version());
        assert!(cursor.refresh_for_model(&older).is_err());
        assert_eq!(cursor.revision(), model.version());
    }

    #[test]
    fn owned_worker_capture_page_matches_scene_path_with_active_map_and_deletion() {
        use bootstarp_render::scene::{LogicalEntityId, RigidPose};
        use std::collections::HashMap;
        let mut scene = super::super::VoxelScene::default();
        let entity = scene
            .instances
            .register(LogicalEntityId(42), RigidPose::default())
            .unwrap();
        let config = BuildConfig::default();
        let mut model = VoxelModel::empty();
        for x in [0, 3, 6, 9] {
            write(
                &mut model,
                IVec3::new(x * CELL_EDGE + 4, 4, 4),
                Symbol::new(1, 1),
            );
        }
        let old = CellInputBatch::capture(entity, &model, None, &[], config).unwrap();
        let previous = old.cells().to_vec();
        let mut active = HashMap::new();
        for input in old.inputs() {
            let cell = input.dependencies().center.cell;
            let artifact = Arc::new(super::super::build_mesh_artifact(&input).unwrap());
            active.insert(cell, (artifact.boundary().clone(), config));
            scene.committed_cells.insert((entity, cell), artifact);
        }
        write(&mut model, IVec3::new(9 * CELL_EDGE + 4, 4, 4), Symbol::AIR);
        write(
            &mut model,
            IVec3::new(-3 * CELL_EDGE + 4, 4, 4),
            Symbol::new(1, 2),
        );
        let worker_model = model.clone();
        let mut prepared = CellInvalidationCursor::new(entity, &worker_model, None, config);
        prepared
            .prepare_index(
                &worker_model,
                previous.iter().copied(),
                DEFAULT_DISCOVERY_METADATA_BYTES,
            )
            .unwrap();
        let actual = std::thread::spawn(move || {
            let mut cursor = prepared;
            let mut actual = Vec::new();
            while !cursor.is_done() {
                let batch = CellInputBatch::capture_page(
                    &worker_model,
                    cursor,
                    previous.iter().copied(),
                    2,
                    |cell| active.get(&cell).cloned(),
                    |_| false,
                    true,
                )
                .unwrap();
                assert!(batch.cells().len() <= 2);
                actual.extend_from_slice(batch.cells());
                cursor = batch.continuation().unwrap().clone();
            }
            actual
        })
        .join()
        .unwrap();
        let mut expected = Vec::new();
        let mut cursor = None;
        loop {
            let batch = scene.cell_input_page(entity, &model, cursor, 2).unwrap();
            expected.extend_from_slice(batch.cells());
            let next = batch.continuation().unwrap().clone();
            if next.is_done() {
                break;
            }
            cursor = Some(next);
        }
        let sort = |mut cells: Vec<CellCoord>| {
            cells.sort_unstable_by_key(|cell| cell.0.to_array());
            cells.dedup();
            cells
        };
        assert!(expected.contains(&CellCoord(IVec3::new(9, 0, 0))));
        assert_eq!(sort(actual), sort(expected));
    }

    #[test]
    fn worker_page_preserves_closed_boundary_expansion_and_budget_errors() {
        use std::collections::HashMap;
        let mut model = VoxelModel::empty();
        // The journal projects no neighbor for this interior edit. A frozen
        // active neighbor with another config still forces boundary closure.
        write(&mut model, IVec3::splat(4), Symbol::new(1, 1));
        let previous = baseline(&model);
        let neighbor = CellCoord(IVec3::X);
        let old_config = BuildConfig {
            revision: 5,
            ..BuildConfig::default()
        };
        let active = HashMap::from([(
            neighbor,
            (
                super::super::BoundarySamples::capture_snapshot(neighbor, &model.snapshot()),
                old_config,
            ),
        )]);
        write(&mut model, IVec3::splat(4), Symbol::new(1, 2));
        let cursor =
            CellInvalidationCursor::new(entity(), &model, Some(previous), BuildConfig::default());
        assert!(matches!(
            CellInputBatch::capture_page(
                &model,
                cursor.clone(),
                std::iter::empty(),
                1,
                |cell| active.get(&cell).cloned(),
                |_| false,
                false
            ),
            Err(VoxelSceneError::BudgetBlocked(_))
        ));
        assert!(
            CellInputBatch::capture_page(
                &model,
                cursor.clone(),
                std::iter::empty(),
                0,
                |cell| active.get(&cell).cloned(),
                |_| false,
                false
            )
            .is_err()
        );
        let old_path = CellInputBatch::capture_edit(
            entity(),
            &model,
            previous.revision,
            BuildConfig::default(),
            8,
            |cell| active.get(&cell).cloned(),
            false,
        )
        .unwrap();
        let worker_model = model.clone();
        let worker = std::thread::spawn(move || {
            CellInputBatch::capture_page(
                &worker_model,
                cursor,
                std::iter::empty(),
                8,
                |cell| active.get(&cell).cloned(),
                |_| false,
                false,
            )
            .unwrap()
        })
        .join()
        .unwrap();
        assert_eq!(worker.cells(), old_path.cells());
        assert!(worker.cells().contains(&neighbor));
        let invalid = CellInvalidationCursor::new(
            entity(),
            &model,
            None,
            BuildConfig {
                lod: 1,
                ..BuildConfig::default()
            },
        );
        assert!(matches!(
            CellInputBatch::capture_page(
                &model,
                invalid,
                std::iter::empty(),
                8,
                |_| None,
                |_| false,
                true
            ),
            Err(VoxelSceneError::UnsupportedConfiguration)
        ));
    }

    #[test]
    fn twenty_thousand_candidates_are_discovered_once_and_charged_separately() {
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        for x in -10_000..10_000 {
            edit.set_block_uniform(IVec3::new(x, 0, 0), Symbol::new(1, 1))
                .unwrap();
        }
        edit.publish();
        let deleted = CellCoord(IVec3::new(-20_000, 0, 0));
        let mut cursor =
            CellInvalidationCursor::new(entity(), &model, None, BuildConfig::default());
        // The detached cursor owns everything a full discovery worker needs.
        cursor = std::thread::spawn(move || {
            cursor
                .prepare_full_index(std::iter::once(deleted), 2 * 1024 * 1024)
                .unwrap();
            cursor
        })
        .join()
        .unwrap();
        assert_eq!(cursor.candidate_count(), 20_001);
        assert!(cursor.discovery_retention().is_none());
        assert!(cursor.owned_metadata_bytes() > 20_000 * size_of::<CellCoord>());
        let identity = cursor.index_identity();
        let mut count = 0;
        let mut previous = None;
        while !cursor.is_done() {
            // A second discovery (of either model or previous geometry) would
            // need the source that was released, or invoke this panic iterator.
            let page = cursor
                .next_page(
                    &model,
                    std::iter::from_fn(|| panic!("previous rescanned")),
                    512,
                )
                .unwrap();
            assert_eq!(cursor.index_identity(), identity);
            assert!(page.len() <= 512);
            for cell in page {
                if let Some(previous) = previous {
                    assert!(previous < cell.0.to_array());
                }
                previous = Some(cell.0.to_array());
                count += 1;
            }
        }
        assert_eq!(count, 20_001);
        let mut blocked =
            CellInvalidationCursor::new(entity(), &model, None, BuildConfig::default());
        assert!(matches!(
            blocked.prepare_full_index(std::iter::empty(), 512),
            Err(VoxelSceneError::BudgetBlocked(_))
        ));
        assert_eq!(blocked.candidate_count(), 0);
    }

    fn synthetic_cells(count: usize) -> impl Iterator<Item = CellCoord> {
        (0..count).map(|x| CellCoord(IVec3::new(x as i32, 0, 0)))
    }

    fn reorder_peak(cursor: &CellInvalidationCursor) -> usize {
        // Old backing capacity (even if another page pins it), the requested
        // exact remaining buffer, and both Arc<Vec> layouts; not allocator RSS.
        cursor.owned_metadata_bytes()
            + cursor.remaining_candidates() * size_of::<CellCoord>()
            + size_of::<Vec<CellCoord>>()
            + 2 * size_of::<usize>()
    }

    fn assert_metadata_blocked(result: Result<(), VoxelSceneError>, required: usize, limit: usize) {
        assert!(matches!(
            result,
            Err(VoxelSceneError::BudgetBlocked(super::super::BudgetBlocked {
                kind: super::super::BudgetKind::Metadata,
                required: actual_required,
                limit: actual_limit,
            })) if actual_required == required && actual_limit == limit
        ));
    }

    #[test]
    fn cached_prepare_applies_available_budget_before_reordering_two_resident_indexes() {
        let model = VoxelModel::empty();
        let config = BuildConfig::default();
        let count = 1024;
        let b_count = 512;
        // Probe the initial discovery capacity as well as the final exact Vec
        // capacity; neither capacity growth nor a fixed byte guess defines H.
        let first_admission = |count| {
            let probe = CellInvalidationCursor::new(entity(), &model, None, config);
            let mut discovery = Vec::new();
            for cell in synthetic_cells(count) {
                probe.push_candidate(&mut discovery, cell).unwrap();
            }
            let arc_layout = size_of::<Vec<CellCoord>>() + 2 * size_of::<usize>();
            let peak = size_of::<CellInvalidationCursor>()
                + 2 * arc_layout
                + (discovery.capacity() + count) * size_of::<CellCoord>();
            let admission = size_of::<CellInvalidationCursor>()
                + 2 * arc_layout
                + 2 * discovery.capacity() * size_of::<CellCoord>();
            (admission, peak)
        };
        let (a_limit, a_first_peak) = first_admission(count);
        let (b_limit, b_first_peak) = first_admission(b_count);
        let mut a = CellInvalidationCursor::new(entity(), &model, None, config);
        a.prepare_index(&model, synthetic_cells(count), a_limit)
            .unwrap();
        let a_bytes = a.owned_metadata_bytes();
        let h = a_bytes + b_limit;
        assert!(a_first_peak <= h && a_limit <= h);
        let mut b = CellInvalidationCursor::new(entity(), &model, None, config);
        b.prepare_index(&model, synthetic_cells(b_count), h - a_bytes)
            .unwrap();
        assert!(b_first_peak <= h - a_bytes);
        let available = h - b.owned_metadata_bytes();
        a.next_page(&model, std::iter::empty(), 1).unwrap();
        let peak = reorder_peak(&a);
        assert!(a.owned_metadata_bytes() <= available);
        assert!(peak + b.owned_metadata_bytes() > h);
        let retained_page = a.clone();
        let identity = a.index_identity();
        let progress = (a.consumed, a.pages, a.done);
        let priority = Some(CellPriority::distance(glam::Vec3::splat(50.0)));
        a.prepare_index(
            &model,
            std::iter::from_fn(|| panic!("cached prepare rescanned previous cells")),
            available,
        )
        .unwrap();
        assert_metadata_blocked(a.reprioritize(priority), peak, available);
        assert_eq!(a.index_identity(), identity);
        assert_eq!((a.consumed, a.pages, a.done), progress);
        assert_eq!(a.priority, None);
        assert_eq!(retained_page.index_identity(), identity);
        a.prepare_index(&model, std::iter::empty(), peak).unwrap();
        a.reprioritize(priority).unwrap();
        assert_ne!(a.index_identity(), identity);
        assert_eq!(a.remaining_candidates(), count - 1);
        assert_eq!(a.pages, progress.1);
        assert_eq!(a.priority, priority);
    }

    #[test]
    fn cached_full_prepare_and_eighth_fairness_page_obey_the_new_limit() {
        let mut model = VoxelModel::empty();
        let mut cursor =
            CellInvalidationCursor::new(entity(), &model, None, BuildConfig::default());
        let source = Arc::downgrade(cursor.discovery_source.as_ref().unwrap());
        cursor
            .prepare_full_index(synthetic_cells(65), DEFAULT_DISCOVERY_METADATA_BYTES)
            .unwrap();
        assert!(cursor.discovery_source.is_none());
        // Replacing the model drops the original source; cached prepare must not
        // need it, inspect the replacement storage, or consume previous_cells.
        write(&mut model, IVec3::new(1000, 0, 0), Symbol::new(1, 1));
        assert!(source.upgrade().is_none());
        cursor.refresh_for_model(&model).unwrap();
        let priority = Some(CellPriority::distance(glam::Vec3::splat(1000.0)));
        cursor.reprioritize(priority).unwrap();
        for _ in 0..7 {
            cursor.next_page(&model, std::iter::empty(), 1).unwrap();
        }
        let retained_page = cursor.clone();
        let identity = cursor.index_identity();
        let progress = (cursor.consumed, cursor.pages, cursor.done);
        let resident = cursor.owned_metadata_bytes();
        let peak = reorder_peak(&cursor);
        assert!(peak > resident);
        cursor
            .prepare_full_index(
                std::iter::from_fn(|| panic!("cached full prepare rescanned previous cells")),
                resident,
            )
            .unwrap();
        let result = cursor.next_page(&model, std::iter::empty(), 1).map(|_| ());
        assert_metadata_blocked(result, peak, resident);
        assert_eq!(cursor.index_identity(), identity);
        assert_eq!((cursor.consumed, cursor.pages, cursor.done), progress);
        assert_eq!(cursor.priority, priority);
        assert_eq!(retained_page.index_identity(), identity);
        // Even rejection installs the smaller limit, but changes no progress.
        assert_metadata_blocked(
            cursor.prepare_full_index(std::iter::empty(), resident - 1),
            resident,
            resident - 1,
        );
        assert_metadata_blocked(cursor.reprioritize(None), peak, resident - 1);
        assert_eq!(cursor.index_identity(), identity);
        assert_eq!((cursor.consumed, cursor.pages, cursor.done), progress);
        assert_eq!(cursor.priority, priority);
        cursor.prepare_full_index(std::iter::empty(), peak).unwrap();
        let page = cursor.next_page(&model, std::iter::empty(), 1).unwrap();
        assert_eq!(page, vec![CellCoord(IVec3::ZERO)]);
        assert_ne!(cursor.index_identity(), identity);
        assert_eq!(cursor.pages, 8);
        assert_eq!(cursor.remaining_candidates(), 57);
    }

    #[test]
    fn camera_selects_global_candidates_and_moves_without_restarting_progress() {
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        for x in -20..=20 {
            edit.set_block_uniform(IVec3::new(x, 0, 0), Symbol::new(1, 1))
                .unwrap();
        }
        edit.publish();
        let mut cursor =
            CellInvalidationCursor::new(entity(), &model, None, BuildConfig::default());
        cursor
            .reprioritize(Some(CellPriority::distance(glam::Vec3::new(
                20.5 * 4.0,
                2.0,
                2.0,
            ))))
            .unwrap();
        let right = cursor.next_page(&model, std::iter::empty(), 2).unwrap();
        assert_eq!(
            right,
            vec![
                CellCoord(IVec3::new(19, 0, 0)),
                CellCoord(IVec3::new(20, 0, 0))
            ]
        );
        cursor
            .reprioritize(Some(CellPriority::distance(glam::Vec3::new(
                -19.5 * 4.0,
                2.0,
                2.0,
            ))))
            .unwrap();
        assert_eq!(cursor.remaining_candidates(), 39);
        assert_eq!(
            cursor.next_page(&model, std::iter::empty(), 1).unwrap(),
            vec![CellCoord(IVec3::new(-20, 0, 0))]
        );
        let mut all = right;
        all.push(CellCoord(IVec3::new(-20, 0, 0)));
        while !cursor.is_done() {
            all.extend(cursor.next_page(&model, std::iter::empty(), 3).unwrap());
        }
        all.sort_unstable_by_key(|cell| cell.0.to_array());
        all.dedup();
        assert_eq!(all.len(), 41);
    }

    #[test]
    fn visibility_precedes_distance_and_camera_motion_cannot_starve_oldest() {
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        for x in -20..=20 {
            edit.set_block_uniform(IVec3::new(x, 0, 0), Symbol::new(1, 1))
                .unwrap();
        }
        edit.publish();
        let mut cursor =
            CellInvalidationCursor::new(entity(), &model, None, BuildConfig::default());
        let mut planes = [glam::Vec4::ZERO; 6];
        planes[0] = glam::Vec4::new(-1.0, 0.0, 0.0, -1.0);
        cursor
            .reprioritize(Some(CellPriority {
                position: glam::Vec3::new(82.0, 2.0, 2.0),
                frustum: Some(planes),
            }))
            .unwrap();
        assert_eq!(
            cursor.next_page(&model, std::iter::empty(), 1).unwrap(),
            vec![CellCoord(-IVec3::X)]
        );
        let mut selected = Vec::new();
        for step in 1..8 {
            cursor
                .reprioritize(Some(CellPriority::distance(glam::Vec3::new(
                    82.0 + step as f32,
                    2.0,
                    2.0,
                ))))
                .unwrap();
            selected.extend(cursor.next_page(&model, std::iter::empty(), 1).unwrap());
        }
        assert!(selected.contains(&CellCoord(IVec3::new(-20, 0, 0))));
    }

    #[test]
    fn refresh_keeps_epoch_and_next_epoch_catches_edits_behind_completed_progress() {
        let mut model = VoxelModel::empty();
        write(&mut model, IVec3::splat(4), Symbol::new(1, 1));
        write(&mut model, IVec3::new(100, 4, 4), Symbol::new(1, 1));
        let mut cursor =
            CellInvalidationCursor::new(entity(), &model, None, BuildConfig::default());
        let frozen_epoch = cursor.epoch_revision();
        assert_eq!(
            cursor.next_page(&model, std::iter::empty(), 1).unwrap(),
            vec![CellCoord(IVec3::ZERO)]
        );
        write(&mut model, IVec3::splat(4), Symbol::AIR);
        write(&mut model, IVec3::new(-100, 4, 4), Symbol::new(1, 1));
        cursor.refresh(&model);
        assert_eq!(cursor.epoch_revision(), frozen_epoch);
        assert_eq!(
            cursor.next_page(&model, std::iter::empty(), 1).unwrap(),
            vec![CellCoord(IVec3::new(3, 0, 0))]
        );
        assert!(cursor.is_done());
        let previous = ContentBaseline {
            entity: entity(),
            revision: frozen_epoch,
            config: BuildConfig::default(),
        };
        let mut next =
            CellInvalidationCursor::new(entity(), &model, Some(previous), BuildConfig::default());
        let cells = next.next_page(&model, std::iter::empty(), 32).unwrap();
        assert!(cells.contains(&CellCoord(IVec3::ZERO)));
        assert!(cells.contains(&CellCoord(IVec3::new(-4, 0, 0))));
    }

    #[test]
    fn missing_history_refresh_restarts_explicitly_and_keeps_deleted_previous_cells() {
        let mut model = VoxelModel::with_history_capacity(1);
        write(&mut model, IVec3::splat(4), Symbol::new(1, 1));
        let baseline = baseline(&model);
        write(&mut model, IVec3::new(36, 4, 4), Symbol::new(1, 1));
        let mut cursor =
            CellInvalidationCursor::new(entity(), &model, Some(baseline), BuildConfig::default());
        cursor.next_page(&model, std::iter::empty(), 1).unwrap();
        write(&mut model, IVec3::splat(4), Symbol::AIR);
        write(&mut model, IVec3::new(68, 4, 4), Symbol::new(1, 1));
        cursor.refresh(&model);
        assert_eq!(cursor.full, Some(FullInvalidationReason::HistoryMissing));
        let deleted = CellCoord(IVec3::ZERO);
        assert!(
            cursor
                .next_page(&model, std::iter::once(deleted), 16)
                .unwrap()
                .contains(&deleted)
        );
    }

    #[test]
    fn seven_frozen_slots_match_snapshot_and_local_with_negative_coordinates_and_air_corners() {
        let mut model = VoxelModel::empty();
        let center = CellCoord(IVec3::new(-2, -1, 1));
        let mut edit = model.begin_edit();
        edit.set_block_uniform(center.0, Symbol::new(1, 1)).unwrap();
        edit.set_block_uniform(center.0 + IVec3::X, Symbol::new(1, 2))
            .unwrap();
        edit.set(
            center.0 * CELL_EDGE - IVec3::X + IVec3::new(0, 7, 5),
            Symbol::new(2, 3),
        )
        .unwrap();
        edit.set_block_uniform(center.0 + IVec3::ONE, Symbol::new(1, 4))
            .unwrap();
        edit.publish();
        let batch =
            CellInputBatch::capture(entity(), &model, None, &[], BuildConfig::default()).unwrap();
        let input = batch.input(center);
        let snapshot = Arc::clone(input.snapshot());
        let weak = Arc::downgrade(&snapshot);
        let frozen = input.into_frozen();
        assert!(frozen.is_frozen());
        assert_eq!(
            frozen.retention().measured_retained_bytes,
            frozen.frozen_retained_bytes()
        );
        assert!(
            frozen.frozen_retained_bytes().unwrap()
                > (CELL_EDGE as usize).pow(3) * size_of::<Symbol>()
        );
        let local = frozen.clone().into_local();
        for z in -1..=CELL_EDGE {
            for y in -1..=CELL_EDGE {
                for x in -1..=CELL_EDGE {
                    let offset = IVec3::new(x, y, z);
                    let outside = offset.cmplt(IVec3::ZERO).bitmask().count_ones()
                        + offset.cmpge(IVec3::splat(CELL_EDGE)).bitmask().count_ones();
                    let position = center.0 * CELL_EDGE + offset;
                    let expected = if outside <= 1 {
                        snapshot.symbol_at(position)
                    } else {
                        Symbol::AIR
                    };
                    assert_eq!(frozen.symbol_at(position), expected, "{offset:?}");
                    assert_eq!(local.symbol_at(position), expected, "{offset:?}");
                }
            }
        }
        assert!(frozen.clone().into_local_cancellable(|| true).is_none());
        let mut checks = 0;
        assert!(
            frozen
                .clone()
                .into_local_cancellable(|| {
                    checks += 1;
                    checks > 5
                })
                .is_none()
        );
        drop(batch);
        drop(snapshot);
        write(&mut model, center.0 * CELL_EDGE, Symbol::AIR);
        assert!(weak.upgrade().is_none());
        assert_eq!(frozen.symbol_at(center.0 * CELL_EDGE), Symbol::new(1, 1));
    }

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

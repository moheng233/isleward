use super::super::{
    BoundarySamples, BuildCancellation, BuildConfig, CellCoord, CellInputBatch, CellInvalidation,
    EntityGeometry, MeshArtifact, VoxelScene, VoxelSceneError,
};
use super::store::EntityBucket;
use super::{CellCommitGroup, CellStore, FACE_OFFSETS};
use bootstarp_render::scene::{GeometryHandle, RenderHandle};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        Arc, Weak,
        atomic::{AtomicUsize, Ordering},
    },
};
use voxel::{ModelVersion, VoxelModel};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StagingEpochId {
    pub entity: RenderHandle,
    pub sequence: u64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StagingStatus {
    pub expected_cells: usize,
    pub staged_cells: usize,
    pub owned_cpu_bytes: usize,
}

// The reservation outlives all payload fields (Rust drops fields in declaration
// order). Moving a work/result out of Scene never removes it from accounting.
struct Reservation {
    ledger: Arc<AtomicUsize>,
    bytes: usize,
}
impl Reservation {
    fn new(ledger: &Arc<AtomicUsize>, bytes: usize) -> Self {
        ledger.fetch_add(bytes, Ordering::AcqRel);
        Self {
            ledger: Arc::clone(ledger),
            bytes,
        }
    }
    fn grow(&mut self, bytes: usize) {
        self.ledger.fetch_add(bytes, Ordering::AcqRel);
        self.bytes += bytes;
    }
}
impl Drop for Reservation {
    fn drop(&mut self) {
        self.ledger.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}
struct StagingData {
    expected: BTreeSet<[i32; 3]>,
    artifacts: BTreeMap<[i32; 3], Arc<MeshArtifact>>,
    artifact_bytes: usize,
    input_boundary_bytes: usize,
    reservation: Reservation,
}
pub(crate) struct StagingEpoch {
    id: StagingEpochId,
    revision: u64,
    config: BuildConfig,
    lifecycle: u64,
    source: Weak<ModelVersion>,
    expected_count: usize,
    // None means discovery or preparation is owned externally. An errored or
    // cancelled worker requires explicit cancellation/restart, not partial reuse.
    data: Option<StagingData>,
}

/// Send-owned discovery. Submit to the caller's shared runtime; no pool is made.
/// The immutable source Arc is a separate, UNMEASURED model/source lease. Hosts
/// must bound frozen model count and preserve lineage for all epoch calls.
/// If runtime submission fails, retain the returned work for retry or retire it
/// on a worker: dropping this value can reclaim a previous generation's payload.
pub struct StagingDiscoveryWork {
    snapshot: Arc<ModelVersion>,
    id: StagingEpochId,
    data: StagingData,
    previous: Option<StagingEpoch>,
}
pub struct PreparedStagingDiscovery {
    id: StagingEpochId,
    data: StagingData,
}
impl StagingDiscoveryWork {
    pub fn id(&self) -> StagingEpochId {
        self.id
    }
    pub fn run(
        mut self,
        cancellation: &BuildCancellation,
    ) -> Result<PreparedStagingDiscovery, VoxelSceneError> {
        cancellation.check()?;
        let mut cancelled = false;
        self.snapshot.for_each_block(|cell, _| {
            if cancellation.check().is_err() {
                cancelled = true;
                return;
            }
            self.data.expected.insert(cell.to_array());
        });
        if cancelled {
            return Err(VoxelSceneError::Cancelled);
        }
        // Previous metadata/artifacts are destroyed here, on the executing worker.
        drop(self.previous.take());
        Ok(PreparedStagingDiscovery {
            id: self.id,
            data: self.data,
        })
    }
}
/// Full immutable epoch payload, exclusively owned by the worker. Cancellation
/// checks occur per cell/face. Error/cancel leaves a token that must be cancelled
/// or restarted; active geometry and its config remain unchanged.
pub struct StagingPrepareWork {
    epoch: StagingEpoch,
    data: StagingData,
    input_lease: Arc<super::super::input_view::Lease>,
}
pub struct PreparedEpochCommit {
    epoch: StagingEpoch,
    geometry: EntityGeometry,
    empty: EntityBucket<Arc<MeshArtifact>>,
    input_root: super::super::input_view::InputRoot,
    reservation: Reservation,
}
impl PreparedEpochCommit {
    pub fn id(&self) -> StagingEpochId {
        self.epoch.id
    }
    pub fn revision(&self) -> u64 {
        self.epoch.revision
    }
}
impl StagingPrepareWork {
    pub fn id(&self) -> StagingEpochId {
        self.epoch.id
    }
    pub fn run(
        self,
        cancellation: &BuildCancellation,
    ) -> Result<PreparedEpochCommit, VoxelSceneError> {
        cancellation.check()?;
        for artifact in self.data.artifacts.values() {
            cancellation.check()?;
            for (face, offset) in FACE_OFFSETS.iter().enumerate() {
                cancellation.check()?;
                let adjacent = self
                    .data
                    .artifacts
                    .get(&(artifact.cell.0 + *offset).to_array());
                if !artifact.boundary().output_matches_neighbor(
                    adjacent.map(|a| a.boundary()),
                    face,
                    self.epoch.config.materials,
                ) {
                    return Err(VoxelSceneError::IncompatibleBoundary);
                }
            }
        }
        let input_root = super::super::input_view::InputRoot::build(
            self.data.artifacts.values().cloned(),
            self.input_lease,
        );
        let mut cells = CellStore::default();
        let mut empty = super::store::EntityCellMap::new();
        for artifact in self.data.artifacts.into_values() {
            cancellation.check()?;
            if artifact.is_empty() {
                empty.insert((self.epoch.id.entity, artifact.cell), artifact);
            } else {
                cells.insert(artifact);
            }
        }
        let bounds = cells.bounds();
        let geometry = EntityGeometry {
            entity: self.epoch.id.entity,
            revision: self.epoch.revision,
            config: self.epoch.config,
            cells,
            bounds,
        };
        Ok(PreparedEpochCommit {
            empty: empty.take_entity(self.epoch.id.entity),
            geometry,
            input_root,
            epoch: self.epoch,
            reservation: self.data.reservation,
        })
    }
}
/// Owned old-generation reclamation. Keep this value when submission fails;
/// `run` (or drop) must execute off-host to avoid a large destructor. Its ledger
/// charge is released only AFTER all payload destructors have finished.
pub struct StagingRetirementWork {
    geometry: Option<EntityGeometry>,
    committed: EntityBucket<Arc<MeshArtifact>>,
    empty: EntityBucket<Arc<MeshArtifact>>,
    watermarks: EntityBucket<super::super::ContentBaseline>,
    staging: Option<StagingEpoch>,
    input_root: Option<super::super::input_view::InputRoot>,
    reservation: Reservation,
}
impl StagingRetirementWork {
    pub fn run(self) {
        let Self {
            geometry,
            committed,
            empty,
            watermarks,
            staging,
            input_root,
            reservation,
        } = self;
        drop((geometry, committed, empty, watermarks, staging, input_root));
        drop(reservation);
    }
}

impl VoxelScene {
    fn staging_epoch(
        &self,
        id: StagingEpochId,
        model: &VoxelModel,
    ) -> Result<&StagingEpoch, VoxelSceneError> {
        self.instances.get(id.entity)?;
        let epoch = self
            .staging
            .get(&id.entity)
            .filter(|e| e.id == id && e.lifecycle == self.staging_lifecycle)
            .ok_or(VoxelSceneError::StaleStagingEpoch)?;
        if epoch.config != self.build_config {
            return Err(VoxelSceneError::ConfigurationMismatch);
        }
        if epoch.revision != model.version()
            || !Weak::ptr_eq(&epoch.source, &Arc::downgrade(&model.snapshot()))
        {
            return Err(VoxelSceneError::SnapshotRevision);
        }
        Ok(epoch)
    }
    /// O(1) count/identity/budget admission. No block enumeration or snapshot copy.
    /// The captured ModelVersion Arc is an unmeasured source lease, NOT requested
    /// staging bytes; callers separately cap its count and ensure model lineage.
    pub fn begin_staging_epoch_work(
        &mut self,
        entity: RenderHandle,
        model: &VoxelModel,
    ) -> Result<StagingDiscoveryWork, VoxelSceneError> {
        let instance = self.instances.get(entity)?;
        let revision = model.version();
        let active = instance.geometry.and_then(|h| self.geometry(h));
        if active.is_some_and(|g| g.config == self.build_config && g.revision > revision) {
            return Err(bootstarp_render::scene::SceneError::RevisionRegression.into());
        }
        let snapshot = model.snapshot();
        let count = snapshot.occupied_blocks() as usize;
        if count > self.metadata_limits.cells_per_entity {
            return Err(VoxelSceneError::BudgetBlocked(
                super::super::BudgetBlocked {
                    kind: super::super::BudgetKind::Metadata,
                    required: count,
                    limit: self.metadata_limits.cells_per_entity,
                },
            ));
        }
        let sequence = self
            .next_staging_epoch
            .checked_add(1)
            .ok_or(VoxelSceneError::GeometryCapacity)?;
        let id = StagingEpochId { entity, sequence };
        let bytes = std::mem::size_of::<StagingData>()
            .saturating_add(count.saturating_add(1).saturating_mul(256))
            .saturating_add(CellStore::metadata_bytes_for(0));
        let growth = Self::hash_growth_bytes(
            self.staging.capacity(),
            self.staging.len() + usize::from(!self.staging.contains_key(&entity)),
            2 * (std::mem::size_of::<(RenderHandle, StagingEpoch)>() + 16),
        );
        self.check_cpu_budget(
            self.cpu_owned_bytes()
                .saturating_add(bytes)
                .saturating_add(growth),
        )?;
        // Observing later same-config revisions must not forbid a valid frozen
        // older epoch. Never regress the scene's observed content revision.
        if instance.revision < revision {
            self.instances.update_content(entity, revision)?;
        }
        let data = StagingData {
            expected: BTreeSet::new(),
            artifacts: BTreeMap::new(),
            artifact_bytes: 0,
            input_boundary_bytes: 0,
            reservation: Reservation::new(&self.staging_ledger, bytes),
        };
        let previous = self.staging.insert(
            entity,
            StagingEpoch {
                id,
                revision,
                config: self.build_config,
                lifecycle: self.staging_lifecycle,
                source: Arc::downgrade(&snapshot),
                expected_count: count,
                data: None,
            },
        );
        self.next_staging_epoch = sequence;
        Ok(StagingDiscoveryWork {
            snapshot,
            id,
            data,
            previous,
        })
    }
    /// Failure retains ownership in `prepared` for retry or worker-side disposal.
    pub fn complete_staging_discovery(
        &mut self,
        prepared: &mut Option<PreparedStagingDiscovery>,
    ) -> Result<StagingEpochId, VoxelSceneError> {
        let p = prepared.as_ref().ok_or(VoxelSceneError::InvalidArtifact)?;
        self.instances.get(p.id.entity)?;
        let e = self
            .staging
            .get(&p.id.entity)
            .filter(|e| e.id == p.id && e.lifecycle == self.staging_lifecycle)
            .ok_or(VoxelSceneError::StaleStagingEpoch)?;
        if e.data.is_some() || p.data.expected.len() != e.expected_count {
            return Err(VoxelSceneError::InvalidArtifact);
        }
        self.check_cpu_budget(self.cpu_owned_bytes())?;
        let p = prepared.take().unwrap();
        self.staging.get_mut(&p.id.entity).unwrap().data = Some(p.data);
        Ok(p.id)
    }
    /// Explicitly BLOCKING compatibility wrapper: enumeration and retirement run
    /// on the calling thread. Interactive hosts should use the owned work API.
    pub fn begin_staging_epoch(
        &mut self,
        entity: RenderHandle,
        model: &VoxelModel,
    ) -> Result<StagingEpochId, VoxelSceneError> {
        let work = self.begin_staging_epoch_work(entity, model)?;
        let mut prepared = Some(work.run(&BuildCancellation::default())?);
        self.complete_staging_discovery(&mut prepared)
    }
    pub fn staging_status(&self, id: StagingEpochId) -> Result<StagingStatus, VoxelSceneError> {
        self.instances.get(id.entity)?;
        let e = self
            .staging
            .get(&id.entity)
            .filter(|e| e.id == id && e.lifecycle == self.staging_lifecycle)
            .ok_or(VoxelSceneError::StaleStagingEpoch)?;
        Ok(StagingStatus {
            expected_cells: e.expected_count,
            staged_cells: e.data.as_ref().map_or(0, |d| d.artifacts.len()),
            owned_cpu_bytes: e.data.as_ref().map_or(0, |d| d.reservation.bytes),
        })
    }
    pub fn staging_input_page(
        &self,
        id: StagingEpochId,
        model: &VoxelModel,
        limit: usize,
    ) -> Result<CellInputBatch, VoxelSceneError> {
        let epoch = self.staging_epoch(id, model)?;
        let data = epoch
            .data
            .as_ref()
            .ok_or(VoxelSceneError::IncompleteStagingEpoch)?;
        if limit == 0 {
            return Err(VoxelSceneError::InvalidArtifact);
        }
        let cells: Vec<_> = data
            .expected
            .iter()
            .take(limit)
            .map(|c| CellCoord(glam::IVec3::from_array(*c)))
            .collect();
        Ok(CellInputBatch::from_snapshot(
            id.entity,
            model.snapshot(),
            &cells,
            epoch.config,
            CellInvalidation::Cells(cells.clone()),
        ))
    }
    pub fn stage_commit_group(
        &mut self,
        id: StagingEpochId,
        group: CellCommitGroup,
        model: &VoxelModel,
    ) -> Result<(), VoxelSceneError> {
        let epoch = self.staging_epoch(id, model)?;
        let data = epoch
            .data
            .as_ref()
            .ok_or(VoxelSceneError::IncompleteStagingEpoch)?;
        if group.id().entity != id.entity || group.revision() != epoch.revision {
            return Err(VoxelSceneError::InvalidArtifact);
        }
        let snapshot = model.snapshot();
        let members: BTreeMap<_, _> = group
            .artifacts()
            .iter()
            .map(|a| (a.cell.0.to_array(), a))
            .collect();
        let mut additional = 0usize;
        for artifact in group.artifacts() {
            let key = artifact.cell.0.to_array();
            if (!data.expected.contains(&key) && !data.artifacts.contains_key(&key))
                || artifact.identity().config != epoch.config
            {
                return Err(VoxelSceneError::InvalidArtifact);
            }
            if !group.frozen
                && artifact.boundary()
                    != &BoundarySamples::capture_snapshot(artifact.cell, &snapshot)
            {
                return Err(VoxelSceneError::IncompatibleBoundary);
            }
            // Replacements overlap until their old Arc is actually released.
            additional = additional.saturating_add(artifact.memory().owned_capacity_bytes);
            if !data.artifacts.contains_key(&key) {
                additional = additional.saturating_add(4096);
            }
            for (face, offset) in FACE_OFFSETS.iter().enumerate() {
                let adjacent = members
                    .get(&(artifact.cell.0 + *offset).to_array())
                    .copied()
                    .or_else(|| data.artifacts.get(&(artifact.cell.0 + *offset).to_array()));
                if let Some(adjacent) = adjacent
                    && !artifact.boundary().output_matches_neighbor(
                        Some(adjacent.boundary()),
                        face,
                        epoch.config.materials,
                    )
                {
                    return Err(VoxelSceneError::IncompatibleBoundary);
                }
            }
        }
        self.check_cpu_budget(self.cpu_owned_bytes().saturating_add(additional))?;
        let data = self
            .staging
            .get_mut(&id.entity)
            .unwrap()
            .data
            .as_mut()
            .unwrap();
        data.reservation.grow(additional);
        for artifact in group.batch.artifacts {
            data.expected.remove(&artifact.cell.0.to_array());
            if let Some(old) = data
                .artifacts
                .insert(artifact.cell.0.to_array(), Arc::clone(&artifact))
            {
                data.artifact_bytes -= old.memory().owned_capacity_bytes;
                data.input_boundary_bytes -=
                    super::super::input_view::InputRoot::active_bytes(&old);
            }
            data.artifact_bytes += artifact.memory().owned_capacity_bytes;
            data.input_boundary_bytes +=
                super::super::input_view::InputRoot::active_bytes(&artifact);
        }
        Ok(())
    }
    /// O(1) detach after reserving old+new+temporary index peak. Source must be
    /// the original frozen epoch model, even if Scene observed newer edits.
    pub fn prepare_staging_epoch_work(
        &mut self,
        id: StagingEpochId,
        model: &VoxelModel,
    ) -> Result<StagingPrepareWork, VoxelSceneError> {
        let e = self.staging_epoch(id, model)?;
        let d = e
            .data
            .as_ref()
            .ok_or(VoxelSceneError::IncompleteStagingEpoch)?;
        if !d.expected.is_empty() {
            return Err(VoxelSceneError::IncompleteStagingEpoch);
        }
        // Worst case both visible index and empty hash table; reserve before
        // detaching, not after the worker has allocated them.
        let temporary = CellStore::metadata_bytes_for(e.expected_count)
            .saturating_add(
                e.expected_count
                    .saturating_add(1)
                    .saturating_mul(4)
                    .saturating_mul(Self::empty_slot_bytes()),
            )
            .saturating_add(std::mem::size_of::<CellStore>() + 4096);
        let input_bytes = super::super::input_view::InputRoot::build_upper_bound(
            e.expected_count,
            d.input_boundary_bytes,
        );
        self.check_cpu_budget(
            self.cpu_owned_bytes()
                .saturating_add(temporary)
                .saturating_add(input_bytes)
                .saturating_add(self.input_outer_growth(id.entity)),
        )?;
        // Prepaid independently of the staging reservation. Worker allocations
        // never increase Scene's counter: concurrent main work sees this entire
        // promise before the worker can allocate its first node or Entry.
        let input_lease = super::super::input_view::Lease::new(&self.input_ledger, input_bytes);
        let e = self.staging.get_mut(&id.entity).unwrap();
        let mut data = e.data.take().unwrap();
        data.reservation.grow(temporary);
        let epoch = StagingEpoch {
            id: e.id,
            revision: e.revision,
            config: e.config,
            lifecycle: e.lifecycle,
            source: e.source.clone(),
            expected_count: e.expected_count,
            data: None,
        };
        Ok(StagingPrepareWork {
            epoch,
            data,
            input_lease,
        })
    }
    /// Constant-cell-work host commit: private proof, token/generation/lifecycle,
    /// exact source revision and monotonic active revision are rechecked; no cell
    /// scan, adjacency validation, partition, bounds/index construction or payload
    /// destruction occurs here. Failure leaves `prepared` owned and retryable.
    /// Returned retirement MUST be retained on runtime submission failure.
    pub fn commit_prepared_staging_epoch(
        &mut self,
        prepared: &mut Option<PreparedEpochCommit>,
        model: &VoxelModel,
    ) -> Result<(GeometryHandle, StagingRetirementWork), VoxelSceneError> {
        let p = prepared.as_ref().ok_or(VoxelSceneError::InvalidArtifact)?;
        let id = p.epoch.id;
        let e = self.staging_epoch(id, model)?;
        if e.data.is_some()
            || e.revision != p.epoch.revision
            || e.config != p.epoch.config
            || e.lifecycle != p.epoch.lifecycle
        {
            return Err(VoxelSceneError::StaleStagingEpoch);
        }
        let instance = self.instances.get(id.entity)?;
        let old_handle = instance.geometry;
        if old_handle
            .and_then(|h| self.geometry(h))
            .is_some_and(|g| g.config == e.config && g.revision > e.revision)
        {
            return Err(bootstarp_render::scene::SceneError::RevisionRegression.into());
        }
        let empty_count = self.committed_cells.len() + self.loaded_empty_cells.len()
            - self.committed_cells.entity_len(id.entity)
            - self.loaded_empty_cells.entity_len(id.entity)
            + p.empty.len();
        if e.expected_count > self.metadata_limits.cells_per_entity
            || empty_count > self.metadata_limits.empty_cells
        {
            let (required, limit) = if e.expected_count > self.metadata_limits.cells_per_entity {
                (e.expected_count, self.metadata_limits.cells_per_entity)
            } else {
                (empty_count, self.metadata_limits.empty_cells)
            };
            return Err(VoxelSceneError::BudgetBlocked(
                super::super::BudgetBlocked {
                    kind: super::super::BudgetKind::Metadata,
                    required,
                    limit,
                },
            ));
        }
        let outer_growth = self.input_outer_growth(id.entity)
            + if p.empty.len() == 0 {
                0
            } else {
                self.loaded_empty_cells
                    .outer_growth_bytes(id.entity, Self::empty_slot_bytes())
            };
        let current = self.cpu_owned_bytes();
        // The prepared reservation covers all new cells/indexes. Moving old
        // active/cache into retirement transfers their charge, never frees it.
        // Also admit the host's outer-bucket allocation and the post-transfer
        // measured total before any mutation; unrelated entities cannot lend
        // their inner-table spare capacity to this entity.
        let transferred = current
            .saturating_sub(p.reservation.bytes)
            .saturating_add(p.geometry.cells.owned_capacity_bytes())
            .saturating_add(p.empty.payload_bytes)
            .saturating_add(p.empty.capacity().saturating_mul(Self::empty_slot_bytes()))
            .saturating_add(outer_growth);
        self.check_cpu_budget(current.saturating_add(outer_growth).max(transferred))?;
        let generation = self
            .next_geometry
            .checked_add(1)
            .ok_or(VoxelSceneError::GeometryCapacity)?;
        let handle = GeometryHandle {
            slot: id.entity.slot,
            generation,
        };
        let observed_revision = instance.revision;
        self.instances.publish_geometry(
            id.entity,
            observed_revision,
            Some(handle),
            p.geometry.bounds,
        )?;
        let p = prepared.take().unwrap();
        let old = old_handle.and_then(|h| self.geometries.remove(&h));
        let old_bytes = old.as_ref().map_or(0, |g| g.cells.owned_capacity_bytes());
        let committed = self.committed_cells.take_entity(id.entity);
        let empty = self.loaded_empty_cells.take_entity(id.entity);
        let watermarks = self.page_watermarks.take_entity(id.entity);
        let retiring = old_bytes
            + committed.payload_bytes
            + empty.payload_bytes
            + (committed.capacity() + empty.capacity()) * Self::empty_slot_bytes()
            + watermarks.capacity() * Self::watermark_slot_bytes();
        let reservation = Reservation::new(&self.staging_ledger, retiring);
        self.active_cpu_bytes =
            self.active_cpu_bytes - old_bytes + p.geometry.cells.owned_capacity_bytes();
        self.empty_cpu_bytes = self.empty_cpu_bytes - committed.payload_bytes - empty.payload_bytes
            + p.empty.payload_bytes;
        if p.empty.len() != 0 {
            self.loaded_empty_cells.put_entity(id.entity, p.empty);
        }
        let input_root = self.input_roots.insert(id.entity, p.input_root);
        self.geometries.insert(handle, p.geometry);
        self.next_geometry = generation;
        let staging = self.staging.remove(&id.entity);
        // New active owns all artifact/index bytes now; the detached reservation
        // was a conservative peak allowance, released without walking its cells.
        drop(p.reservation);
        Ok((
            handle,
            StagingRetirementWork {
                geometry: old,
                committed,
                empty,
                watermarks,
                staging,
                input_root,
                reservation,
            },
        ))
    }
    /// Explicitly BLOCKING legacy wrapper, including old-generation destruction.
    pub fn finish_staging_epoch(
        &mut self,
        id: StagingEpochId,
        model: &VoxelModel,
    ) -> Result<GeometryHandle, VoxelSceneError> {
        let work = self.prepare_staging_epoch_work(id, model)?;
        let mut prepared = Some(work.run(&BuildCancellation::default())?);
        let (handle, retirement) = self.commit_prepared_staging_epoch(&mut prepared, model)?;
        retirement.run();
        Ok(handle)
    }
    /// O(1) entity detach. Submission failure must retain the returned owned
    /// payload for retry; execute `run` off-host to reclaim large generations.
    /// Its measured charge survives removal and handle generation reuse.
    pub fn remove_work(
        &mut self,
        entity: RenderHandle,
    ) -> Result<StagingRetirementWork, VoxelSceneError> {
        let instance = self.instances.remove(entity)?;
        let geometry = instance
            .geometry
            .and_then(|handle| self.geometries.remove(&handle));
        let active_bytes = geometry
            .as_ref()
            .map_or(0, |g| g.cells.owned_capacity_bytes());
        let committed = self.committed_cells.take_entity(entity);
        let empty = self.loaded_empty_cells.take_entity(entity);
        let watermarks = self.page_watermarks.take_entity(entity);
        let bytes = active_bytes
            + committed.payload_bytes
            + empty.payload_bytes
            + (committed.capacity() + empty.capacity()) * Self::empty_slot_bytes()
            + watermarks.capacity() * Self::watermark_slot_bytes();
        let reservation = Reservation::new(&self.staging_ledger, bytes);
        self.active_cpu_bytes -= active_bytes;
        self.empty_cpu_bytes -= committed.payload_bytes + empty.payload_bytes;
        let staging = self.staging.remove(&entity);
        let input_root = self.input_roots.remove(&entity);
        Ok(StagingRetirementWork {
            geometry,
            committed,
            empty,
            watermarks,
            staging,
            input_root,
            reservation,
        })
    }
    /// Detach staging without destroying payload on the caller. The same ledger
    /// stays charged until this retirement is actually executed/dropped.
    pub fn cancel_staging_epoch_work(
        &mut self,
        id: StagingEpochId,
    ) -> Result<StagingRetirementWork, VoxelSceneError> {
        self.instances.get(id.entity)?;
        if self.staging.get(&id.entity).is_none_or(|e| e.id != id) {
            return Err(VoxelSceneError::StaleStagingEpoch);
        }
        let staging = self.staging.remove(&id.entity);
        Ok(StagingRetirementWork {
            geometry: None,
            committed: Default::default(),
            empty: Default::default(),
            watermarks: Default::default(),
            staging,
            input_root: None,
            reservation: Reservation::new(&self.staging_ledger, 0),
        })
    }
    /// BLOCKING cancellation compatibility wrapper.
    pub fn cancel_staging_epoch(&mut self, id: StagingEpochId) -> Result<(), VoxelSceneError> {
        self.cancel_staging_epoch_work(id)?.run();
        self.staging.shrink_to_fit();
        Ok(())
    }
    /// Measured staging/build/ready/retiring requested bytes, including work
    /// currently outside Scene. Does not include retained ModelVersion sources.
    pub fn staging_inflight_cpu_bytes(&self) -> usize {
        self.staging_ledger.load(Ordering::Acquire)
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::{CellBatchTarget, CommitGroupId, build_mesh_artifact};
    use super::*;
    use bootstarp_render::scene::{LogicalEntityId, RigidPose};
    use glam::IVec3;
    use voxel::Symbol;

    fn setup() -> (VoxelScene, VoxelModel, RenderHandle, GeometryHandle) {
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        edit.set(IVec3::splat(5), Symbol::new(1, 1)).unwrap();
        edit.publish();
        let mut scene = VoxelScene::default();
        let entity = scene
            .register(LogicalEntityId(23), RigidPose::default())
            .unwrap();
        let input = scene.cell_input_batch(entity, &model).unwrap();
        let batch = scene.build_cells(&input).unwrap();
        let handle = scene.publish_cells(batch).unwrap();
        (scene, model, entity, handle)
    }
    fn group(input: &CellInputBatch) -> CellCommitGroup {
        CellCommitGroup::new(
            CommitGroupId {
                entity: input.entity(),
                sequence: 1,
            },
            CellBatchTarget::from(input),
            input
                .inputs()
                .map(|input| Arc::new(build_mesh_artifact(&input).unwrap()))
                .collect(),
        )
        .unwrap()
    }
    fn config(revision: u64) -> BuildConfig {
        BuildConfig {
            revision,
            ..Default::default()
        }
    }

    fn prepare_owned(
        scene: &mut VoxelScene,
        model: &VoxelModel,
        entity: RenderHandle,
    ) -> (StagingEpochId, Option<PreparedEpochCommit>) {
        let discovery = scene.begin_staging_epoch_work(entity, model).unwrap();
        let id = discovery.id();
        let mut discovered = Some(
            std::thread::spawn(move || discovery.run(&BuildCancellation::default()).unwrap())
                .join()
                .unwrap(),
        );
        assert_eq!(
            scene.complete_staging_discovery(&mut discovered).unwrap(),
            id
        );
        assert!(discovered.is_none());
        loop {
            let page = scene.staging_input_page(id, model, 64).unwrap();
            if page.cells().is_empty() {
                break;
            }
            scene.stage_commit_group(id, group(&page), model).unwrap();
        }
        let work = scene.prepare_staging_epoch_work(id, model).unwrap();
        assert_eq!(work.id(), id);
        let prepared = std::thread::spawn(move || work.run(&BuildCancellation::default()).unwrap())
            .join()
            .unwrap();
        assert_eq!(prepared.id(), id);
        assert_eq!(prepared.revision(), model.version());
        (id, Some(prepared))
    }

    #[test]
    fn owned_discovery_cancel_retains_charge_until_external_payload_drops() {
        let (mut scene, model, entity, old) = setup();
        let work = scene.begin_staging_epoch_work(entity, &model).unwrap();
        let id = work.id();
        let charged = scene.staging_inflight_cpu_bytes();
        assert!(charged > 0);
        assert!(matches!(
            scene.staging_input_page(id, &model, 1),
            Err(VoxelSceneError::IncompleteStagingEpoch)
        ));
        // An unsubmitted owned work can be retained, then submitted without
        // recreating its source/token or releasing its admission.
        let mut prepared = Some(
            std::thread::spawn(move || work.run(&BuildCancellation::default()).unwrap())
                .join()
                .unwrap(),
        );
        assert_eq!(scene.staging_inflight_cpu_bytes(), charged);
        let retirement = scene.cancel_staging_epoch_work(id).unwrap();
        assert_eq!(scene.staging_inflight_cpu_bytes(), charged);
        assert!(matches!(
            scene.complete_staging_discovery(&mut prepared),
            Err(VoxelSceneError::StaleStagingEpoch)
        ));
        assert!(prepared.is_some());
        retirement.run();
        assert_eq!(scene.staging_inflight_cpu_bytes(), charged);
        std::thread::spawn(move || drop(prepared)).join().unwrap();
        assert_eq!(scene.staging_inflight_cpu_bytes(), 0);
        assert_eq!(scene.instances.get(entity).unwrap().geometry, Some(old));
    }

    #[test]
    fn cancelled_staged_payload_and_replaced_epoch_keep_their_admission() {
        let (mut scene, model, entity, old) = setup();
        let id = scene.begin_staging_epoch(entity, &model).unwrap();
        let page = scene.staging_input_page(id, &model, 64).unwrap();
        scene.stage_commit_group(id, group(&page), &model).unwrap();
        let charged = scene.staging_inflight_cpu_bytes();
        let retirement = scene.cancel_staging_epoch_work(id).unwrap();
        assert_eq!(scene.staging_inflight_cpu_bytes(), charged);
        assert_eq!(scene.instances.get(entity).unwrap().geometry, Some(old));
        std::thread::spawn(move || retirement.run()).join().unwrap();
        assert_eq!(scene.staging_inflight_cpu_bytes(), 0);
        let previous = scene.begin_staging_epoch(entity, &model).unwrap();
        let page = scene.staging_input_page(previous, &model, 64).unwrap();
        scene
            .stage_commit_group(previous, group(&page), &model)
            .unwrap();
        let old_charge = scene.staging_inflight_cpu_bytes();
        let replacement = scene.begin_staging_epoch_work(entity, &model).unwrap();
        let id = replacement.id();
        assert!(scene.staging_inflight_cpu_bytes() > old_charge);
        assert!(matches!(
            scene.staging_status(previous),
            Err(VoxelSceneError::StaleStagingEpoch)
        ));
        let cancellation = BuildCancellation::default();
        cancellation.cancel();
        assert!(matches!(
            std::thread::spawn(move || replacement.run(&cancellation))
                .join()
                .unwrap(),
            Err(VoxelSceneError::Cancelled)
        ));
        assert_eq!(scene.staging_inflight_cpu_bytes(), 0);
        scene.cancel_staging_epoch_work(id).unwrap().run();
    }

    #[test]
    fn owned_prepare_cancel_drops_worker_payload_without_touching_active() {
        let (mut scene, model, entity, old) = setup();
        let id = scene.begin_staging_epoch(entity, &model).unwrap();
        let page = scene.staging_input_page(id, &model, 64).unwrap();
        scene.stage_commit_group(id, group(&page), &model).unwrap();
        let work = scene.prepare_staging_epoch_work(id, &model).unwrap();
        assert!(scene.staging_inflight_cpu_bytes() > 0);
        let cancellation = BuildCancellation::default();
        cancellation.cancel();
        assert!(matches!(
            std::thread::spawn(move || work.run(&cancellation))
                .join()
                .unwrap(),
            Err(VoxelSceneError::Cancelled)
        ));
        assert_eq!(scene.staging_inflight_cpu_bytes(), 0);
        assert_eq!(scene.instances.get(entity).unwrap().geometry, Some(old));
        assert!(matches!(
            scene.prepare_staging_epoch_work(id, &model),
            Err(VoxelSceneError::IncompleteStagingEpoch)
        ));
        scene.cancel_staging_epoch_work(id).unwrap().run();
    }

    #[test]
    fn owned_commit_budget_retry_and_retirement_are_charged_until_release() {
        let (mut scene, model, entity, old) = setup();
        let old_artifact = Arc::downgrade(&scene.geometry(old).unwrap().cells[0]);
        let old_view = scene.cell_input_view(entity).unwrap();
        let old_cell = scene.geometry(old).unwrap().cells[0].cell;
        let old_boundary = old_view.active(old_cell).unwrap();
        let (_, mut prepared) = prepare_owned(&mut scene, &model, entity);
        let charged = scene.staging_inflight_cpu_bytes();
        scene.cpu_budget_bytes = scene.cpu_owned_bytes() - 1;
        assert!(matches!(
            scene.commit_prepared_staging_epoch(&mut prepared, &model),
            Err(VoxelSceneError::BudgetBlocked(_))
        ));
        assert!(prepared.is_some());
        assert_eq!(scene.staging_inflight_cpu_bytes(), charged);
        assert_eq!(scene.instances.get(entity).unwrap().geometry, Some(old));
        scene.cpu_budget_bytes = usize::MAX;
        let (current, retirement) = scene
            .commit_prepared_staging_epoch(&mut prepared, &model)
            .unwrap();
        assert!(prepared.is_none());
        assert_ne!(current, old);
        assert!(scene.geometry(old).is_none());
        assert!(old_artifact.upgrade().is_some());
        assert!(scene.staging_inflight_cpu_bytes() > 0);
        scene.cpu_budget_bytes = scene.cpu_owned_bytes();
        assert!(matches!(
            scene.begin_staging_epoch_work(entity, &model),
            Err(VoxelSceneError::BudgetBlocked(_))
        ));
        std::thread::spawn(move || retirement.run()).join().unwrap();
        assert!(old_artifact.upgrade().is_none());
        // Snapshot semantics require boundary/config stability, not geometry retention.
        assert!(old_view.active(old_cell).unwrap() == old_boundary);
        let with_old_view = scene.cpu_owned_bytes();
        drop(old_view);
        assert!(scene.cpu_owned_bytes() < with_old_view);
        assert_eq!(scene.staging_inflight_cpu_bytes(), 0);
        let work = scene.begin_staging_epoch_work(entity, &model).unwrap();
        let id = work.id();
        let retirement = scene.cancel_staging_epoch_work(id).unwrap();
        std::thread::spawn(move || {
            drop(work);
            retirement.run();
        })
        .join()
        .unwrap();
        assert_eq!(scene.staging_inflight_cpu_bytes(), 0);
    }

    #[test]
    fn frozen_epoch_commits_original_revision_after_newer_same_config_observation() {
        let (mut scene, frozen, entity, old) = setup();
        scene.set_build_config(config(1)).unwrap();
        let (id, mut prepared) = prepare_owned(&mut scene, &frozen, entity);
        let mut newer = VoxelModel::empty();
        for position in [IVec3::splat(5), IVec3::splat(6)] {
            let mut edit = newer.begin_edit();
            edit.set(position, Symbol::new(1, 1)).unwrap();
            edit.publish();
        }
        assert!(newer.version() > frozen.version());
        let _observed = scene.cell_input_batch(entity, &newer).unwrap();
        assert_eq!(
            scene.instances.get(entity).unwrap().revision,
            newer.version()
        );
        // The source identity is still exact: passing latest content is wrong.
        assert!(matches!(
            scene.commit_prepared_staging_epoch(&mut prepared, &newer),
            Err(VoxelSceneError::SnapshotRevision)
        ));
        assert!(prepared.is_some());
        let (handle, retirement) = scene
            .commit_prepared_staging_epoch(&mut prepared, &frozen)
            .unwrap();
        assert_ne!(handle, old);
        assert_eq!(scene.geometry(handle).unwrap().revision, frozen.version());
        assert_eq!(scene.geometry(handle).unwrap().config, config(1));
        assert_eq!(
            scene.instances.get(entity).unwrap().revision,
            newer.version()
        );
        assert!(scene.staging_status(id).is_err());
        retirement.run();
        assert_eq!(scene.staging_inflight_cpu_bytes(), 0);
    }

    #[test]
    fn prepared_config_aba_and_remove_generation_reject_without_consuming_payload() {
        let (mut scene, model, entity, old) = setup();
        let (id, mut prepared) = prepare_owned(&mut scene, &model, entity);
        scene.set_build_config(config(1)).unwrap();
        scene.set_build_config(BuildConfig::default()).unwrap();
        assert!(matches!(
            scene.commit_prepared_staging_epoch(&mut prepared, &model),
            Err(VoxelSceneError::StaleStagingEpoch)
        ));
        assert!(prepared.is_some());
        assert_eq!(scene.instances.get(entity).unwrap().geometry, Some(old));
        scene.cancel_staging_epoch_work(id).unwrap().run();
        let charged = scene.staging_inflight_cpu_bytes();
        assert!(charged > 0);
        std::thread::spawn(move || drop(prepared)).join().unwrap();
        assert_eq!(scene.staging_inflight_cpu_bytes(), 0);
        let (_, mut prepared) = prepare_owned(&mut scene, &model, entity);
        let before = scene.cpu_owned_bytes();
        let retirement = scene.remove_work(entity).unwrap();
        assert_eq!(scene.cpu_owned_bytes(), before);
        let replacement = scene
            .register(LogicalEntityId(23), RigidPose::default())
            .unwrap();
        assert_eq!(replacement.slot, entity.slot);
        assert_ne!(replacement.generation, entity.generation);
        assert!(
            scene
                .commit_prepared_staging_epoch(&mut prepared, &model)
                .is_err()
        );
        assert!(prepared.is_some());
        assert!(scene.instances.get(replacement).unwrap().geometry.is_none());
        retirement.run();
        assert!(scene.staging_inflight_cpu_bytes() > 0);
        std::thread::spawn(move || drop(prepared)).join().unwrap();
        assert_eq!(scene.staging_inflight_cpu_bytes(), 0);
    }

    #[test]
    fn owned_staging_keeps_occluded_nonair_empty_and_global_empty_budget() {
        let (mut scene, _, entity, old) = setup();
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        edit.fill(IVec3::splat(-1), IVec3::splat(32), Symbol::new(1, 1))
            .unwrap();
        edit.publish();
        let (_, mut prepared) = prepare_owned(&mut scene, &model, entity);
        assert_eq!(prepared.as_ref().unwrap().empty.len(), 1);
        // The ready payload is already charged, but the first host-side empty
        // bucket still needs its own outer-table growth admission.
        scene.cpu_budget_bytes = scene.cpu_owned_bytes();
        assert!(matches!(
            scene.commit_prepared_staging_epoch(&mut prepared, &model),
            Err(VoxelSceneError::BudgetBlocked(_))
        ));
        assert!(prepared.is_some());
        assert_eq!(scene.instances.get(entity).unwrap().geometry, Some(old));
        scene.cpu_budget_bytes = usize::MAX;
        // Another entity's non-air empty artifact counts toward the GLOBAL cap.
        let other = scene
            .register(LogicalEntityId(24), RigidPose::default())
            .unwrap();
        let center = CellCoord(IVec3::ZERO);
        let input = CellInputBatch::from_snapshot(
            other,
            model.snapshot(),
            &[center],
            scene.build_config(),
            CellInvalidation::Cells(vec![center]),
        );
        let artifact = Arc::new(build_mesh_artifact(&input.inputs().next().unwrap()).unwrap());
        assert!(artifact.is_empty());
        scene.empty_cpu_bytes += artifact.memory().owned_capacity_bytes;
        scene.loaded_empty_cells.insert((other, center), artifact);
        scene.metadata_limits.empty_cells = 1;
        assert!(matches!(
            scene.commit_prepared_staging_epoch(&mut prepared, &model),
            Err(VoxelSceneError::BudgetBlocked(
                super::super::super::BudgetBlocked {
                    kind: super::super::super::BudgetKind::Metadata,
                    required: 2,
                    limit: 1
                }
            ))
        ));
        assert!(prepared.is_some());
        assert_eq!(scene.instances.get(entity).unwrap().geometry, Some(old));
        scene.metadata_limits.empty_cells = 2;
        let (handle, retirement) = scene
            .commit_prepared_staging_epoch(&mut prepared, &model)
            .unwrap();
        let active = scene.active_cell(entity, center).unwrap();
        assert!(active.is_empty());
        assert!(!active.boundary().halo_is_air(0));
        assert!(!active.boundary().output_matches_neighbor(
            None,
            0,
            scene.build_config().materials
        ));
        assert!(
            scene
                .geometry(handle)
                .unwrap()
                .cells
                .lookup(center)
                .is_none()
        );
        let view = scene.cell_input_view(entity).unwrap();
        assert!(view.previous_cells().any(|cell| cell == center));
        let (boundary, config) = view.active(center).unwrap();
        assert!(boundary == *active.boundary());
        assert_eq!(config, active.identity().config);
        assert!(!boundary.halo_is_air(0));
        assert!(scene.active_cell(other, center).is_some());
        retirement.run();
        assert_eq!(scene.staging_inflight_cpu_bytes(), 0);
    }

    #[test]
    fn staging_connected_513_cells_progresses_without_old_config_closure() {
        let (mut scene, mut model, entity, old) = setup();
        let mut edit = model.begin_edit();
        edit.fill(IVec3::ZERO, IVec3::new(512 * 32, 0, 0), Symbol::new(1, 1))
            .unwrap();
        edit.publish();
        scene.set_build_config(config(1)).unwrap();
        let epoch = scene.begin_staging_epoch(entity, &model).unwrap();
        assert_eq!(scene.staging_status(epoch).unwrap().expected_cells, 513);
        assert!(matches!(
            scene.finish_staging_epoch(epoch, &model),
            Err(VoxelSceneError::IncompleteStagingEpoch)
        ));
        let old_cell = Arc::clone(&scene.geometry(old).unwrap().cells[0]);
        let mut pages = 0;
        loop {
            let page = scene.staging_input_page(epoch, &model, 64).unwrap();
            if page.cells().is_empty() {
                break;
            }
            assert!(page.cells().len() <= 64);
            scene
                .stage_commit_group(epoch, group(&page), &model)
                .unwrap();
            assert_eq!(scene.instances.get(entity).unwrap().geometry, Some(old));
            assert!(Arc::ptr_eq(
                &old_cell,
                &scene.geometry(old).unwrap().cells[0]
            ));
            pages += 1;
        }
        assert_eq!(pages, 9);
        let handle = scene.finish_staging_epoch(epoch, &model).unwrap();
        assert_ne!(handle, old);
        assert!(scene.geometry(old).is_none());
        assert_eq!(scene.geometry(handle).unwrap().cells.len(), 513);
        assert_eq!(scene.geometry(handle).unwrap().config, config(1));
        assert!(scene.cpu_owned_bytes() <= scene.cpu_budget_bytes);
    }

    #[test]
    fn staging_switch_again_cancel_revision_and_generation_invalidate_tokens() {
        let (mut scene, mut model, entity, old) = setup();
        scene.set_build_config(config(1)).unwrap();
        let first = scene.begin_staging_epoch(entity, &model).unwrap();
        let page = scene.staging_input_page(first, &model, 1).unwrap();
        scene
            .stage_commit_group(first, group(&page), &model)
            .unwrap();
        scene.set_build_config(config(2)).unwrap();
        assert!(matches!(
            scene.finish_staging_epoch(first, &model),
            Err(VoxelSceneError::StaleStagingEpoch)
        ));
        assert_eq!(scene.instances.get(entity).unwrap().geometry, Some(old));
        let second = scene.begin_staging_epoch(entity, &model).unwrap();
        let page = scene.staging_input_page(second, &model, 1).unwrap();
        scene
            .stage_commit_group(second, group(&page), &model)
            .unwrap();
        let current = scene.finish_staging_epoch(second, &model).unwrap();
        assert_eq!(scene.geometry(current).unwrap().config, config(2));
        let cancelled = scene.begin_staging_epoch(entity, &model).unwrap();
        scene.cancel_staging_epoch(cancelled).unwrap();
        assert!(matches!(
            scene.staging_input_page(cancelled, &model, 1),
            Err(VoxelSceneError::StaleStagingEpoch)
        ));
        let stale = scene.begin_staging_epoch(entity, &model).unwrap();
        let mut edit = model.begin_edit();
        edit.set(IVec3::splat(6), Symbol::new(1, 1)).unwrap();
        edit.publish();
        assert!(matches!(
            scene.staging_input_page(stale, &model, 1),
            Err(VoxelSceneError::SnapshotRevision)
        ));
        scene.remove(entity).unwrap();
        let replacement = scene
            .register(LogicalEntityId(23), RigidPose::default())
            .unwrap();
        assert_eq!(entity.slot, replacement.slot);
        assert_ne!(entity.generation, replacement.generation);
        assert!(scene.finish_staging_epoch(stale, &model).is_err());
    }

    #[test]
    fn staging_hard_budget_blocks_begin_stage_and_finish_without_touching_old() {
        let (mut scene, model, entity, old) = setup();
        scene.set_build_config(config(1)).unwrap();
        let baseline = scene.cpu_owned_bytes();
        scene.cpu_budget_bytes = baseline;
        assert!(matches!(
            scene.begin_staging_epoch(entity, &model),
            Err(VoxelSceneError::BudgetBlocked(_))
        ));
        assert_eq!(scene.instances.get(entity).unwrap().geometry, Some(old));
        scene.cpu_budget_bytes = usize::MAX;
        let epoch = scene.begin_staging_epoch(entity, &model).unwrap();
        let page = scene.staging_input_page(epoch, &model, 1).unwrap();
        scene.cpu_budget_bytes = scene.cpu_owned_bytes();
        assert!(matches!(
            scene.stage_commit_group(epoch, group(&page), &model),
            Err(VoxelSceneError::BudgetBlocked(_))
        ));
        assert_eq!(scene.staging_status(epoch).unwrap().staged_cells, 0);
        assert_eq!(scene.instances.get(entity).unwrap().geometry, Some(old));
        scene.cpu_budget_bytes = usize::MAX;
        scene
            .stage_commit_group(epoch, group(&page), &model)
            .unwrap();
        assert!(scene.cpu_owned_bytes() > baseline);
        scene.cpu_budget_bytes = scene.cpu_owned_bytes();
        assert!(matches!(
            scene.finish_staging_epoch(epoch, &model),
            Err(VoxelSceneError::BudgetBlocked(_))
        ));
        assert_eq!(scene.instances.get(entity).unwrap().geometry, Some(old));
        assert_eq!(scene.staging_status(epoch).unwrap().staged_cells, 1);
        scene.cancel_staging_epoch(epoch).unwrap();
        assert_eq!(scene.cpu_owned_bytes(), baseline);
    }
}

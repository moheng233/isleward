//! Owned publication state. No model/source token or mutable Scene is retained.
//!
//! Requested CPU accounting is deliberately conservative: each bounded update
//! prepays its maximum AVL allocation peak, then settles to the new live node
//! layouts, Entry/ActiveBoundary Arc layouts and exact retained boundary heaps.
//! Nodes, entries and active boundaries hold that settled lease until their last
//! snapshot disappears. Shared boundary backing is conservatively charged for
//! this owner, never mesh buffers. Stamp-only updates share the active Arc. This
//! is not RSS or ModelVersion source accounting. There is no weak registry and
//! capture/clone allocates nothing; distinct retained roots consume the fixed
//! Scene CPU budget rather than an unbounded snapshot registry.
use super::{
    BoundarySamples, BuildConfig, CellCoord, ContentBaseline, EntityGeometry, MeshArtifact,
    VoxelScene, VoxelSceneError, view_index::PersistentMap,
};
use bootstarp_render::scene::RenderHandle;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

pub(super) struct Lease {
    ledger: Arc<AtomicUsize>,
    bytes: AtomicUsize,
    nodes: Arc<AtomicUsize>,
}
impl Lease {
    pub(super) fn new(ledger: &Arc<AtomicUsize>, bytes: usize) -> Arc<Self> {
        ledger.fetch_add(bytes, Ordering::AcqRel);
        Arc::new(Self {
            ledger: ledger.clone(),
            bytes: AtomicUsize::new(bytes),
            nodes: Arc::default(),
        })
    }
    fn settle(&self, payload_and_entries: usize) {
        let actual = self
            .nodes
            .load(Ordering::Acquire)
            .saturating_add(payload_and_entries)
            .saturating_add(1024);
        let reserved = self.bytes.load(Ordering::Acquire);
        assert!(
            actual <= reserved,
            "input root allocation exceeded prepaid upper bound"
        );
        self.bytes.store(actual, Ordering::Release);
        self.ledger.fetch_sub(reserved - actual, Ordering::AcqRel);
    }
}
impl Drop for Lease {
    fn drop(&mut self) {
        self.ledger
            .fetch_sub(self.bytes.load(Ordering::Acquire), Ordering::AcqRel);
    }
}
struct ActiveBoundary {
    boundary: BoundarySamples,
    config: BuildConfig,
    _lease: Arc<Lease>,
}
#[derive(Clone)]
struct Entry {
    active: Option<Arc<ActiveBoundary>>,
    watermark: Option<(ContentBaseline, u64)>,
    _lease: Arc<Lease>,
}
#[derive(Clone, Default)]
pub(super) struct InputRoot {
    cells: PersistentMap<[i32; 3], Arc<Entry>>,
    sequence: u64,
    clean_sequence: u64,
    clean_revision: u64,
}
impl InputRoot {
    fn entry_bytes() -> usize {
        // Arc counters, value and worst-case alignment padding. Active boundary
        // layout and exact shared backing are reserved separately.
        std::mem::size_of::<Entry>() + 4 * std::mem::size_of::<usize>()
    }
    pub(super) fn active_bytes(artifact: &MeshArtifact) -> usize {
        std::mem::size_of::<ActiveBoundary>()
            + 4 * std::mem::size_of::<usize>()
            + artifact.boundary().retained_heap_bytes()
    }
    fn active(artifact: &MeshArtifact, lease: &Arc<Lease>) -> Arc<ActiveBoundary> {
        Arc::new(ActiveBoundary {
            boundary: artifact.boundary().clone(),
            config: artifact.identity().config,
            _lease: lease.clone(),
        })
    }
    pub(super) fn build_upper_bound(count: usize, payload: usize) -> usize {
        // A sorted temporary vector and linear balanced construction allocate
        // exactly count nodes. Four vector slots per item conservatively cover
        // collection growth and stable sorting's temporary storage.
        count
            .saturating_mul(
                PersistentMap::<[i32; 3], Arc<Entry>>::node_layout_bytes()
                    .saturating_add(Self::entry_bytes())
                    .saturating_add(4 * std::mem::size_of::<([i32; 3], Arc<Entry>)>()),
            )
            .saturating_add(payload)
            .saturating_add(1024)
    }
    pub(super) fn build(
        artifacts: impl IntoIterator<Item = Arc<MeshArtifact>>,
        lease: Arc<Lease>,
    ) -> Self {
        Self::build_with_stamps(artifacts, std::iter::empty(), lease)
    }
    fn build_with_stamps(
        artifacts: impl IntoIterator<Item = Arc<MeshArtifact>>,
        stamps: impl Iterator<Item = (CellCoord, ContentBaseline)>,
        lease: Arc<Lease>,
    ) -> Self {
        let mut root = Self::default();
        root.cells.set_lease(lease.clone());
        root.cells.set_allocation_ledger(lease.nodes.clone());
        let mut payload = 0usize;
        let mut entries = Vec::new();
        for artifact in artifacts {
            payload = payload.saturating_add(Self::active_bytes(&artifact));
            entries.push((
                artifact.cell.0.to_array(),
                Arc::new(Entry {
                    active: Some(Self::active(&artifact, &lease)),
                    watermark: None,
                    _lease: lease.clone(),
                }),
            ));
        }
        let mut count = entries.len();
        // Last supplied artifact has active_cell's committed/cache precedence.
        entries.reverse();
        entries.sort_by_key(|e| e.0);
        entries.dedup_by_key(|e| e.0);
        for (cell, stamp) in stamps {
            let key = cell.0.to_array();
            if let Ok(index) = entries.binary_search_by_key(&key, |e| e.0) {
                Arc::get_mut(&mut entries[index].1)
                    .expect("unshared bulk entry")
                    .watermark = Some((stamp, 1));
            } else {
                // Stamps normally have an artifact. In the legacy edge case,
                // keep the vector sorted for subsequent binary searches.
                let index = entries.partition_point(|e| e.0 < key);
                entries.insert(
                    index,
                    (
                        key,
                        Arc::new(Entry {
                            active: None,
                            watermark: Some((stamp, 1)),
                            _lease: lease.clone(),
                        }),
                    ),
                );
                count += 1;
            }
            root.sequence = 1;
        }
        root.cells.replace_sorted(entries.into_iter());
        lease.settle(payload.saturating_add(count * Self::entry_bytes()));
        root
    }
    fn put_artifact(&mut self, artifact: Arc<MeshArtifact>, lease: &Arc<Lease>) {
        let key = artifact.cell.0.to_array();
        let watermark = self.cells.get(&key).and_then(|e| e.watermark);
        self.cells.insert(
            key,
            Arc::new(Entry {
                active: Some(Self::active(&artifact, lease)),
                watermark,
                _lease: lease.clone(),
            }),
        );
    }
    fn update_bytes(&self, count: usize, payload: usize) -> usize {
        // Height may grow during a group; the complete-build bound supplies an
        // upper height for every intermediate tree, without traversing it.
        let n = self.cells.len().saturating_add(count);
        let height = 2 * (usize::BITS as usize - n.saturating_add(1).leading_zeros() as usize);
        let per = self.cells.update_allocation_upper_bound().max(
            8usize
                .saturating_mul(height + 2)
                .saturating_mul(PersistentMap::<[i32; 3], Arc<Entry>>::node_layout_bytes()),
        );
        count
            .saturating_mul(per.saturating_add(Self::entry_bytes()))
            .saturating_add(payload)
            .saturating_add(1024)
    }
}

/// Immutable, Send+Sync publication snapshot; cloning/capture is O(1).
#[derive(Clone)]
pub struct CellInputView {
    root: InputRoot,
    baseline: Option<ContentBaseline>,
}
impl CellInputView {
    pub fn baseline(&self) -> Option<ContentBaseline> {
        self.baseline
    }
    /// Sorted union of published geometry, exact known empties and page stamps.
    pub fn previous_cells(&self) -> impl Iterator<Item = CellCoord> + '_ {
        self.root
            .cells
            .iter()
            .map(|(key, _)| CellCoord(glam::IVec3::from_array(*key)))
    }
    /// Clone only the captured exact boundary; never sample a ModelVersion.
    pub fn active(&self, cell: CellCoord) -> Option<(BoundarySamples, BuildConfig)> {
        let active = self.root.cells.get(&cell.0.to_array())?.active.as_ref()?;
        Some((active.boundary.clone(), active.config))
    }
    /// Only explicit page publication stamps count, never observed content or
    /// even an entity-wide baseline (identical to cell_input_page's predicate).
    pub fn completed(&self, cell: CellCoord, revision: u64, config: BuildConfig) -> bool {
        self.root
            .cells
            .get(&cell.0.to_array())
            .and_then(|e| e.watermark)
            .is_some_and(|(stamp, sequence)| {
                stamp.revision >= revision
                    && stamp.config == config
                    && (sequence > self.root.clean_sequence
                        || stamp.revision > self.root.clean_revision)
            })
    }
}
impl VoxelScene {
    pub fn cell_input_view(&self, entity: RenderHandle) -> Result<CellInputView, VoxelSceneError> {
        let instance = self.instances.get(entity)?;
        let baseline = instance
            .geometry
            .and_then(|h| self.geometry(h))
            .map(|g| ContentBaseline {
                entity,
                revision: g.revision,
                config: g.config,
            });
        Ok(CellInputView {
            root: self
                .input_roots
                .get(&entity)
                .cloned()
                .unwrap_or_else(|| self.empty_input_root.clone()),
            baseline,
        })
    }
    pub(super) fn input_delta_root(
        &self,
        entity: RenderHandle,
        artifacts: &[Arc<MeshArtifact>],
    ) -> Result<InputRoot, VoxelSceneError> {
        let mut root = self
            .input_roots
            .get(&entity)
            .cloned()
            .unwrap_or_else(|| self.empty_input_root.clone());
        let bytes = root.update_bytes(
            artifacts.len(),
            artifacts.iter().map(|a| InputRoot::active_bytes(a)).sum(),
        );
        self.check_cpu_budget(
            self.cpu_owned_bytes()
                .saturating_add(bytes)
                .saturating_add(self.input_outer_growth(entity)),
        )?;
        let lease = Lease::new(&self.input_ledger, bytes);
        root.cells.set_lease(lease.clone());
        root.cells.set_allocation_ledger(lease.nodes.clone());
        for a in artifacts {
            root.put_artifact(a.clone(), &lease);
        }
        lease.settle(
            artifacts
                .iter()
                .map(|a| InputRoot::active_bytes(a))
                .sum::<usize>()
                .saturating_add(artifacts.len() * InputRoot::entry_bytes()),
        );
        Ok(root)
    }
    pub(super) fn input_page_root(
        &self,
        target: &super::CellBatchTarget,
        cleanup: Option<u64>,
    ) -> Result<InputRoot, VoxelSceneError> {
        let mut root = self
            .input_roots
            .get(&target.entity)
            .cloned()
            .unwrap_or_else(|| self.empty_input_root.clone());
        // Stamp-only entries share the existing immutable active payload.
        let bytes = root.update_bytes(target.cells.len(), 0);
        self.check_cpu_budget(
            self.cpu_owned_bytes()
                .saturating_add(bytes)
                .saturating_add(self.input_outer_growth(target.entity)),
        )?;
        let lease = Lease::new(&self.input_ledger, bytes);
        root.cells.set_lease(lease.clone());
        root.cells.set_allocation_ledger(lease.nodes.clone());
        root.sequence = root
            .sequence
            .checked_add(1)
            .ok_or(VoxelSceneError::GeometryCapacity)?;
        for cell in &target.cells {
            let key = cell.0.to_array();
            let active = root.cells.get(&key).and_then(|e| e.active.clone());
            root.cells.insert(
                key,
                Arc::new(Entry {
                    active,
                    watermark: Some((
                        ContentBaseline {
                            entity: target.entity,
                            revision: target.revision,
                            config: target.config,
                        },
                        root.sequence,
                    )),
                    _lease: lease.clone(),
                }),
            );
        }
        if let Some(revision) = cleanup {
            root.clean_sequence = root.sequence;
            root.clean_revision = revision;
        }
        lease.settle(target.cells.len() * InputRoot::entry_bytes());
        Ok(root)
    }
    pub(super) fn input_geometry_root(
        &self,
        geometry: &EntityGeometry,
    ) -> Result<InputRoot, VoxelSceneError> {
        let entity = geometry.entity;
        let count = geometry.cells.len()
            + self.committed_cells.entity_len(entity)
            + self.loaded_empty_cells.entity_len(entity)
            + self.page_watermarks.entity_len(entity);
        let payload = geometry
            .cells
            .iter()
            .map(|a| InputRoot::active_bytes(a))
            .sum::<usize>()
            + self
                .committed_cells
                .entity_iter(entity)
                .map(|(_, a)| InputRoot::active_bytes(a))
                .sum::<usize>()
            + self
                .loaded_empty_cells
                .entity_iter(entity)
                .map(|(_, a)| InputRoot::active_bytes(a))
                .sum::<usize>();
        let bytes = InputRoot::build_upper_bound(count, payload);
        self.check_cpu_budget(
            self.cpu_owned_bytes()
                .saturating_add(bytes)
                .saturating_add(self.input_outer_growth(entity)),
        )?;
        let lease = Lease::new(&self.input_ledger, bytes);
        let root = InputRoot::build_with_stamps(
            geometry
                .cells
                .iter()
                .cloned()
                .chain(
                    self.loaded_empty_cells
                        .entity_iter(entity)
                        .map(|(_, a)| a.clone()),
                )
                .chain(
                    self.committed_cells
                        .entity_iter(entity)
                        .map(|(_, a)| a.clone()),
                ),
            self.page_watermarks
                .entity_iter(entity)
                .map(|(&(_, cell), &stamp)| (cell, stamp)),
            lease,
        );
        Ok(root)
    }
    pub(super) fn input_outer_growth(&self, entity: RenderHandle) -> usize {
        Self::hash_growth_bytes(
            self.input_roots.capacity(),
            self.input_roots.len() + usize::from(!self.input_roots.contains_key(&entity)),
            Self::input_slot_bytes(),
        )
    }
    pub(super) fn input_slot_bytes() -> usize {
        2 * (std::mem::size_of::<(RenderHandle, InputRoot)>() + 16)
    }
}

#[cfg(test)]
mod tests {
    use super::super::{
        BuildCancellation, CellBatchTarget, CellCommitGroup, CellInputBatch,
        CellInvalidationCursor, CommitGroupId, build_cell_artifacts, build_mesh_artifact,
    };
    use super::*;
    use bootstarp_render::scene::{LogicalEntityId, RigidPose};
    use glam::IVec3;
    use voxel::{Symbol, VoxelModel};

    fn write(model: &mut VoxelModel, x: i32, symbol: Symbol) {
        let mut edit = model.begin_edit();
        edit.set(IVec3::new(x * super::super::CELL_EDGE + 4, 4, 4), symbol)
            .unwrap();
        edit.publish();
    }
    fn setup() -> (VoxelScene, VoxelModel, RenderHandle) {
        let mut scene = VoxelScene {
            progressive_loading: true,
            ..VoxelScene::default()
        };
        let entity = scene
            .register(LogicalEntityId(900), RigidPose::default())
            .unwrap();
        let mut model = VoxelModel::empty();
        for x in [0, 3, 6] {
            write(&mut model, x, Symbol::new(1, 1));
        }
        let input = scene.cell_input_batch(entity, &model).unwrap();
        scene
            .publish_cells(build_cell_artifacts(&input).unwrap())
            .unwrap();
        (scene, model, entity)
    }
    fn publish_page(scene: &mut VoxelScene, model: &VoxelModel, input: &CellInputBatch) {
        let batch = build_cell_artifacts(input).unwrap();
        let group = CellCommitGroup::new(
            CommitGroupId {
                entity: input.entity(),
                sequence: 1,
            },
            CellBatchTarget::from(input),
            batch.artifacts().to_vec(),
        )
        .unwrap();
        scene.publish_commit_group(group, model).unwrap();
    }
    fn assert_state(scene: &VoxelScene, entity: RenderHandle, view: &CellInputView, revision: u64) {
        let cells: Vec<_> = view.previous_cells().collect();
        assert!(
            cells
                .windows(2)
                .all(|p| p[0].0.to_array() < p[1].0.to_array())
        );
        for cell in cells {
            let expected = scene
                .active_cell(entity, cell)
                .map(|a| (a.boundary().clone(), a.identity().config));
            assert!(view.active(cell) == expected);
            assert_eq!(
                view.completed(cell, revision, scene.build_config()),
                scene
                    .page_watermarks
                    .get(&(entity, cell))
                    .is_some_and(|s| s.revision >= revision && s.config == scene.build_config())
            );
        }
    }

    #[test]
    fn large_meshes_small_boundaries_and_stamp_history_do_not_pin_geometry() {
        let (mut scene, mut model, entity) = setup();
        // Exercise an exact nonuniform contact plane, not just zero-heap air.
        let mut edit = model.begin_edit();
        for x in 0..24 {
            edit.set(
                IVec3::new(x * super::super::CELL_EDGE, 4, 4),
                Symbol::new(1, 2),
            )
            .unwrap();
        }
        edit.publish();
        let input = scene.cell_input_batch(entity, &model).unwrap();
        let artifacts: Vec<_> = input
            .inputs()
            .map(|i| {
                let mut artifact = build_mesh_artifact(&i).unwrap();
                artifact.reserve_test_geometry(256 * 1024);
                Arc::new(artifact)
            })
            .collect();
        assert!(artifacts.len() >= 24);
        let geometry: usize = artifacts
            .iter()
            .map(|a| a.memory().owned_capacity_bytes)
            .sum();
        let payload: usize = artifacts.iter().map(|a| InputRoot::active_bytes(a)).sum();
        assert!(payload > artifacts.len() * std::mem::size_of::<ActiveBoundary>());
        let weak: Vec<_> = artifacts.iter().map(Arc::downgrade).collect();
        let root = scene.input_delta_root(entity, &artifacts).unwrap();
        scene.input_roots.insert(entity, root);
        let old = scene.cell_input_view(entity).unwrap();
        let cell = artifacts[0].cell;
        let expected = old.active(cell).unwrap();
        let target = CellBatchTarget::from(&input);
        let first = scene.input_page_root(&target, None).unwrap();
        scene.input_roots.insert(entity, first);
        let settled = scene.input_ledger.load(Ordering::Acquire);
        for _ in 0..64 {
            let root = scene.input_page_root(&target, None).unwrap();
            scene.input_roots.insert(entity, root);
        }
        assert_eq!(scene.input_ledger.load(Ordering::Acquire), settled);
        for _ in 0..16 {
            let root = scene.input_delta_root(entity, &artifacts).unwrap();
            scene.input_roots.insert(entity, root);
        }
        let retained = scene.input_ledger.load(Ordering::Acquire);
        eprintln!(
            "input memory regression: cells={} geometry={} boundary_payload={} retained={} node={} entry={}",
            artifacts.len(),
            geometry,
            payload,
            retained,
            PersistentMap::<[i32; 3], Arc<Entry>>::node_layout_bytes(),
            InputRoot::entry_bytes()
        );
        assert!(retained < geometry / 8);
        drop(artifacts);
        // These are new artifacts held ONLY by the view in the old implementation.
        assert!(weak.iter().all(|w| w.upgrade().is_none()));
        scene.remove_work(entity).unwrap().run();
        assert!(old.active(cell).unwrap() == expected);
        assert!(scene.input_ledger.load(Ordering::Acquire) >= payload);
        drop(old);
        assert_eq!(scene.input_ledger.load(Ordering::Acquire), 0);
    }

    #[test]
    fn bulk_prepaid_bound_covers_duplicate_entries_and_boundary_backing() {
        let (scene, _, entity) = setup();
        let artifacts: Vec<_> = scene
            .cell_input_view(entity)
            .unwrap()
            .previous_cells()
            .map(|cell| scene.active_cell(entity, cell).unwrap().clone())
            .collect();
        assert_eq!(artifacts.len(), 3);
        let artifacts: Vec<_> = artifacts.iter().chain(&artifacts).cloned().collect();
        let payload: usize = artifacts.iter().map(|a| InputRoot::active_bytes(a)).sum();
        let ledger = Arc::new(AtomicUsize::new(0));
        let upper = InputRoot::build_upper_bound(artifacts.len(), payload);
        let lease = Lease::new(&ledger, upper);
        let root = InputRoot::build(artifacts, lease);
        assert!(ledger.load(Ordering::Acquire) <= upper);
        assert!(ledger.load(Ordering::Acquire) >= payload);
        drop(root);
        assert_eq!(ledger.load(Ordering::Acquire), 0);
    }

    #[test]
    fn capture_and_clone_are_constant_owned_and_send_sync() {
        fn send_sync<T: Send + Sync>() {}
        send_sync::<CellInputView>();
        let (scene, _, entity) = setup();
        let artifact = scene.active_cell(entity, CellCoord(IVec3::ZERO)).unwrap();
        let strong = Arc::strong_count(artifact);
        let charge = scene.cpu_owned_bytes();
        let view = scene.cell_input_view(entity).unwrap();
        let clones: Vec<_> = (0..1000).map(|_| view.clone()).collect();
        assert_eq!(scene.cpu_owned_bytes(), charge);
        assert_eq!(Arc::strong_count(artifact), strong);
        assert_eq!(clones.last().unwrap().root.cells.len(), 3);
        std::thread::spawn(move || assert_eq!(view.previous_cells().count(), 3))
            .join()
            .unwrap();
    }

    #[test]
    fn worker_view_matches_legacy_page_with_deletion_and_exact_stamps() {
        let (mut scene, mut model, entity) = setup();
        write(&mut model, 6, Symbol::AIR);
        write(&mut model, -3, Symbol::new(1, 2));
        let view = scene.cell_input_view(entity).unwrap();
        assert!(view.baseline().unwrap().revision < model.version());
        let worker_model = model.clone();
        let config = scene.build_config();
        let actual = std::thread::spawn(move || {
            let cursor =
                CellInvalidationCursor::new(entity, &worker_model, view.baseline(), config);
            CellInputBatch::capture_page(
                &worker_model,
                cursor,
                view.previous_cells(),
                2,
                |c| view.active(c),
                |c| view.completed(c, worker_model.version(), config),
                true,
            )
            .unwrap()
        })
        .join()
        .unwrap();
        let expected = scene.cell_input_page(entity, &model, None, 2).unwrap();
        assert_eq!(actual.cells(), expected.cells());
        assert_eq!(actual.baseline(), expected.baseline());
        for (a, b) in actual.inputs().zip(expected.inputs()) {
            assert_eq!(a.dependencies(), b.dependencies());
        }
        publish_page(&mut scene, &model, &expected);
        scene
            .finish_input_page(
                &CellBatchTarget::from(&expected),
                expected.continuation().unwrap(),
            )
            .unwrap();
        let stamped = scene.cell_input_view(entity).unwrap();
        assert_state(&scene, entity, &stamped, model.version());
        for &c in expected.cells() {
            assert_eq!(
                stamped.completed(c, model.version(), config),
                !expected.continuation().unwrap().is_done()
            );
        }
        let mut continuation = expected.continuation().unwrap().clone();
        while !continuation.is_done() {
            let page = scene
                .cell_input_page(entity, &model, Some(continuation), 2)
                .unwrap();
            publish_page(&mut scene, &model, &page);
            continuation = page.continuation().unwrap().clone();
            scene
                .finish_input_page(&CellBatchTarget::from(&page), &continuation)
                .unwrap();
        }
        let finished = scene.cell_input_view(entity).unwrap();
        assert_state(&scene, entity, &finished, model.version());
        for c in finished.previous_cells() {
            assert!(!finished.completed(c, model.version(), config));
        }
        // The old root must not observe the later lazy watermark cleanup.
        for &c in expected.cells() {
            assert_eq!(
                stamped.completed(c, model.version(), config),
                !expected.continuation().unwrap().is_done()
            );
        }
        // Observing a newer revision does not fabricate a published baseline.
        let baseline = finished.baseline();
        write(&mut model, 12, Symbol::new(1, 1));
        scene
            .instances
            .update_content(entity, model.version())
            .unwrap();
        assert_eq!(scene.cell_input_view(entity).unwrap().baseline(), baseline);
        assert_state(
            &scene,
            entity,
            &scene.cell_input_view(entity).unwrap(),
            model.version(),
        );
    }

    #[test]
    fn budget_failure_is_atomic_and_views_keep_payload_charged_after_retirement() {
        let (mut scene, mut model, entity) = setup();
        let old = scene.cell_input_view(entity).unwrap();
        let cell = CellCoord(IVec3::ZERO);
        let old_boundary = old.active(cell).unwrap();
        let old_baseline = old.baseline();
        write(&mut model, 0, Symbol::new(1, 2));
        let input = scene.cell_input_batch(entity, &model).unwrap();
        let batch = build_cell_artifacts(&input).unwrap();
        let artifact = scene.active_cell(entity, cell).unwrap().clone();
        let before = scene.cpu_owned_bytes();
        let handle = scene.instances.get(entity).unwrap().geometry;
        scene.cpu_budget_bytes = before;
        assert!(matches!(
            scene.publish_cells(batch),
            Err(VoxelSceneError::BudgetBlocked(_))
        ));
        assert_eq!(scene.cpu_owned_bytes(), before);
        assert_eq!(scene.instances.get(entity).unwrap().geometry, handle);
        assert!(Arc::ptr_eq(
            scene.active_cell(entity, cell).unwrap(),
            &artifact
        ));
        assert_eq!(
            scene.cell_input_view(entity).unwrap().baseline(),
            old_baseline
        );
        scene.cpu_budget_bytes = 512 * 1024 * 1024;
        scene
            .publish_cells(build_cell_artifacts(&input).unwrap())
            .unwrap();
        assert!(old.active(cell).unwrap() == old_boundary);
        let current = scene.cell_input_view(entity).unwrap();
        let retirement = scene.remove_work(entity).unwrap();
        std::thread::spawn(move || retirement.run()).join().unwrap();
        assert!(scene.input_ledger.load(Ordering::Acquire) > 0);
        assert!(old.active(cell).unwrap() == old_boundary);
        assert!(scene.cell_input_view(entity).is_err());
        drop(current);
        assert!(scene.input_ledger.load(Ordering::Acquire) > 0);
        drop(old);
        assert_eq!(scene.input_ledger.load(Ordering::Acquire), 0);
    }

    #[test]
    fn worker_builds_config_root_host_swaps_and_other_entities_stay_independent() {
        let (mut scene, model, entity) = setup();
        let other = scene
            .register(LogicalEntityId(901), RigidPose::default())
            .unwrap();
        let other_input = scene.cell_input_batch(other, &model).unwrap();
        scene
            .publish_cells(build_cell_artifacts(&other_input).unwrap())
            .unwrap();
        let old = scene.cell_input_view(entity).unwrap();
        let other_old = scene.cell_input_view(other).unwrap();
        let config = BuildConfig {
            revision: 7,
            ..scene.build_config()
        };
        scene.set_build_config(config).unwrap();
        let work = scene.begin_staging_epoch_work(entity, &model).unwrap();
        let id = work.id();
        let mut discovery = Some(work.run(&BuildCancellation::default()).unwrap());
        scene.complete_staging_discovery(&mut discovery).unwrap();
        loop {
            let input = scene.staging_input_page(id, &model, 8).unwrap();
            if input.cells().is_empty() {
                break;
            }
            let artifacts = input
                .inputs()
                .map(|i| Arc::new(build_mesh_artifact(&i).unwrap()))
                .collect();
            let group = CellCommitGroup::new(
                CommitGroupId {
                    entity,
                    sequence: 1,
                },
                CellBatchTarget::from(&input),
                artifacts,
            )
            .unwrap();
            scene.stage_commit_group(id, group, &model).unwrap();
        }
        let work = scene.prepare_staging_epoch_work(id, &model).unwrap();
        let promised = scene.cpu_owned_bytes();
        let mut ready = Some(
            std::thread::spawn(move || work.run(&BuildCancellation::default()).unwrap())
                .join()
                .unwrap(),
        );
        assert!(scene.cpu_owned_bytes() <= promised);
        assert_eq!(
            scene.cell_input_view(entity).unwrap().baseline(),
            old.baseline()
        );
        let (_, retirement) = scene
            .commit_prepared_staging_epoch(&mut ready, &model)
            .unwrap();
        retirement.run();
        let new = scene.cell_input_view(entity).unwrap();
        assert_eq!(new.baseline().unwrap().config, config);
        assert_ne!(old.baseline().unwrap().config, config);
        assert_eq!(
            scene.cell_input_view(other).unwrap().baseline(),
            other_old.baseline()
        );
        assert!(old.active(CellCoord(IVec3::ZERO)).unwrap().1 != config);
        assert_state(&scene, entity, &new, model.version());
    }
}

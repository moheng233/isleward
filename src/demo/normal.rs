//! Normal discovery owns its source only on Background; bytes are requested
//! frozen-slot accounting, not an RSS bound on persistent model snapshots.
use super::*;

#[cfg(test)]
mod tests;

const CAPTURE_SCRATCH: usize = voxel_render::scene::BoundarySamples::MAX_RETAINED_BYTES
    + voxel_render::scene::BoundarySamples::CAPTURE_WORKSPACE_BYTES;

pub(super) struct Waiting {
    pub cursor: Option<CellInvalidationCursor>,
    pub prefetch: bool,
    pub origin: (u64, Instant),
    pub config: voxel_render::scene::BuildConfig,
}
#[derive(Clone, Copy)]
pub(super) struct SnapshotWait {
    entity: RenderHandle,
    required: usize,
}
pub(super) struct NormalRetirement {
    pub reserve: usize,
    pub metadata: usize,
    pub metadata_identity: Option<usize>,
    pub origin: (u64, Instant),
    pub job: epoch::Background<()>,
}
pub(super) struct Discovery {
    pub entity: RenderHandle,
    pub config: voxel_render::scene::BuildConfig,
    pub revision: u64,
    pub reserve: usize,
    pub metadata: usize,
    pub metadata_identity: Option<usize>,
    pub origin: (u64, Instant),
    pub prefetch: bool,
    pub retry_cursor: Option<CellInvalidationCursor>,
    pub job: epoch::Background<PendingBuild>,
}
impl Demo {
    pub(super) fn remove_normal_wait(&mut self, entity: RenderHandle) {
        self.normal_wait.remove(&entity);
        if self
            .normal_snapshot_wait
            .is_some_and(|w| w.entity == entity)
        {
            self.normal_snapshot_wait = None;
        }
    }

    pub(super) fn normal_snapshot_hard_error(&self) -> Option<BudgetBlocked> {
        let required = self.normal_snapshot_wait?.required;
        (required > self.frozen_limit).then_some(BudgetBlocked {
            kind: BudgetKind::Snapshot,
            required,
            limit: self.frozen_limit,
        })
    }

    fn park_normal_snapshot(
        &mut self,
        entity: RenderHandle,
        required: usize,
    ) -> Result<(), VoxelSceneError> {
        self.normal_snapshot_wait = Some(SnapshotWait { entity, required });
        if let Some(blocked) = self.normal_snapshot_hard_error() {
            return Err(VoxelSceneError::BudgetBlocked(blocked));
        }
        Ok(())
    }

    pub(super) fn normal_metadata_available(
        &self,
        cursor: Option<&CellInvalidationCursor>,
    ) -> usize {
        let retained_identity = cursor.and_then(CellInvalidationCursor::index_identity);
        let promised_identities: HashSet<_> = self
            .normal
            .iter()
            .chain(&self.normal_cancelling)
            .filter_map(|d| d.metadata_identity)
            .chain(
                self.normal_retiring
                    .iter()
                    .filter_map(|d| d.metadata_identity),
            )
            .collect();
        let mut identities = HashSet::new();
        let mut retained_metadata = 0usize;
        for retained in self
            .pending
            .values()
            .chain(self.prefetch.values())
            .chain(self.retiring.iter())
            .filter_map(|p| p.continuation.as_ref())
            .chain(
                self.normal_wait
                    .values()
                    .filter_map(|waiting| waiting.cursor.as_ref()),
            )
        {
            if let Some(identity) = retained.index_identity()
                && Some(identity) != retained_identity
                && !promised_identities.contains(&identity)
                && identities.insert(identity)
            {
                retained_metadata =
                    retained_metadata.saturating_add(retained.owned_metadata_bytes());
            }
        }
        // One normal discovery job owns this independent available-index promise.
        // Shared prepared indexes are charged once, including retiring pages.
        let promised = self
            .normal
            .iter()
            .chain(&self.normal_cancelling)
            .map(|d| d.metadata)
            .sum::<usize>()
            + self
                .normal_retiring
                .iter()
                .map(|d| d.metadata)
                .sum::<usize>();
        self.metadata_limit
            .min(8 * 1024 * 1024)
            .saturating_sub(retained_metadata)
            .saturating_sub(promised)
    }

    pub(super) fn start_normal(
        &mut self,
        index: usize,
        cursor: Option<CellInvalidationCursor>,
        camera: Option<&Camera>,
        prefetch: bool,
    ) -> Result<(), VoxelSceneError> {
        let entity = self.handles[index];
        let config = self.render.build_config();
        if self
            .normal_wait
            .get(&entity)
            .is_some_and(|w| w.config != config)
        {
            self.remove_normal_wait(entity);
        }
        let waiting = self.normal_wait.entry(entity).or_insert_with(|| Waiting {
            cursor: cursor.clone(),
            prefetch,
            origin: self
                .pending
                .get(&entity)
                .filter(|p| p.target.config == config)
                .map_or_else(
                    || (self.clock, Instant::now()),
                    |p| (p.created_tick, p.created),
                ),
            config,
        });
        // Publishing the previous page promotes a parked prefetch in place.
        waiting.prefetch = prefetch;
        let origin = waiting.origin;
        if self.normal_lease_limit == 0 {
            return Err(VoxelSceneError::BudgetBlocked(BudgetBlocked {
                kind: BudgetKind::InFlight,
                required: 1,
                limit: 0,
            }));
        }
        if self.normal.len() + self.normal_cancelling.len() + self.normal_retiring.len()
            >= self.normal_lease_limit
        {
            return Ok(());
        }
        // Discovery reserves all remaining source bytes. Let the blocked page
        // claim the next reservation: admitting smaller pages ahead of it can
        // prevent the existing pages from ever draining enough for this one.
        let required = match self.normal_snapshot_wait {
            Some(wait) if wait.entity != entity => return Ok(()),
            Some(wait) => wait.required,
            None => 2 * CAPTURE_SCRATCH,
        };
        let reserve = self.frozen_limit.saturating_sub(self.frozen_bytes);
        if reserve < required {
            return self.park_normal_snapshot(entity, required);
        }
        self.normal_snapshot_wait = None;
        let view = self.render.cell_input_view(entity)?;
        let model = self.logic.entities[index].model.clone();
        let revision = model.version();
        let priority = Self::cell_priority(camera, self.logic.entities[index].pose);
        let limit = self.page_limit();
        let metadata_limit = self.normal_metadata_available(cursor.as_ref());
        // The input API admits the same old backing + replacement backing peak.
        // Reject before transferring the only progress-bearing cursor to work.
        if let Some(retained) = &cursor
            && retained.index_identity().is_some()
        {
            let peak = retained
                .owned_metadata_bytes()
                .saturating_add(
                    retained
                        .remaining_candidates()
                        .saturating_mul(size_of::<voxel_render::scene::CellCoord>()),
                )
                .saturating_add(
                    size_of::<Vec<voxel_render::scene::CellCoord>>() + 2 * size_of::<usize>(),
                );
            if peak > metadata_limit {
                self.normal_wait.insert(
                    entity,
                    Waiting {
                        cursor,
                        prefetch,
                        origin,
                        config,
                    },
                );
                return Err(VoxelSceneError::BudgetBlocked(BudgetBlocked {
                    kind: BudgetKind::Metadata,
                    required: peak,
                    limit: metadata_limit,
                }));
            }
        }
        self.normal_wait.remove(&entity);
        let progressive = self.render.is_progressive_loading();
        let (tick, created) = origin;
        #[cfg(test)]
        let trace = Arc::clone(&self.normal_trace);
        let cursor_identity = cursor
            .as_ref()
            .and_then(CellInvalidationCursor::index_identity);
        let retry_cursor = cursor
            .as_ref()
            .filter(|c| c.index_identity().is_some())
            .cloned();
        let job = epoch::Background::new(move |cancel| {
            cancel.check()?;
            let mut cursor = cursor.unwrap_or_else(|| {
                CellInvalidationCursor::new(entity, &model, view.baseline(), config)
            });
            cursor.refresh_for_model(&model)?;
            #[cfg(test)]
            if cursor.index_identity().is_none() {
                trace
                    .lock()
                    .unwrap()
                    .push(("discovery", std::thread::current().id()));
            }
            cursor.prepare_index(&model, view.previous_cells(), metadata_limit)?;
            #[cfg(test)]
            trace
                .lock()
                .unwrap()
                .push(("sort", std::thread::current().id()));
            cursor.reprioritize(priority)?;
            #[cfg(test)]
            trace
                .lock()
                .unwrap()
                .push(("closure", std::thread::current().id()));
            let page_metadata = limit.saturating_mul(
                size_of::<CellBuildInput>()
                    + 6 * size_of::<
                        Option<(
                            voxel_render::scene::BoundarySamples,
                            voxel_render::scene::BuildConfig,
                        )>,
                    >()
                    + 1024,
            );
            if page_metadata > metadata_limit {
                return Err(VoxelSceneError::BudgetBlocked(BudgetBlocked {
                    kind: BudgetKind::Metadata,
                    required: page_metadata,
                    limit: metadata_limit,
                }));
            }
            let request = CellInputBatch::capture_page(
                &model,
                cursor,
                std::iter::empty(),
                limit,
                |cell| view.active(cell),
                |cell| view.completed(cell, revision, config),
                progressive,
            )?;
            let target = CellBatchTarget::from(&request);
            // Reserve all page metadata before allocating frozen inputs/adjacency.
            let metadata = target.cells.len().saturating_mul(
                size_of::<CellBuildInput>()
                    + 6 * size_of::<
                        Option<(
                            voxel_render::scene::BoundarySamples,
                            voxel_render::scene::BuildConfig,
                        )>,
                    >()
                    + 1024,
            );
            if metadata > metadata_limit {
                return Err(VoxelSceneError::BudgetBlocked(BudgetBlocked {
                    kind: BudgetKind::Metadata,
                    required: metadata,
                    limit: metadata_limit,
                }));
            }
            #[cfg(test)]
            trace
                .lock()
                .unwrap()
                .push(("freeze", std::thread::current().id()));
            let mut inputs = Vec::new();
            let mut bytes = CAPTURE_SCRATCH;
            for input in request.inputs() {
                let dependencies = input.dependencies();
                let slots = std::iter::once(dependencies.center.cell)
                    .chain(dependencies.halo.iter().map(|d| d.cell));
                let retained = slots
                    .filter_map(|cell| {
                        model
                            .snapshot()
                            .block_slot(cell.0)
                            .map(voxel::Slot::retained_chunk_bytes)
                    })
                    .sum::<usize>();
                let required = bytes.saturating_add(
                    size_of::<[voxel::Slot; 7]>() + 4 * size_of::<usize>() + retained,
                );
                if required > reserve {
                    return Err(VoxelSceneError::BudgetBlocked(BudgetBlocked {
                        kind: BudgetKind::Snapshot,
                        required,
                        limit: reserve,
                    }));
                }
                let input = input.into_frozen();
                bytes += input.frozen_retained_bytes().unwrap_or(0);
                inputs.push(input);
            }
            let mut active = Vec::new();
            for cell in &target.cells {
                // BoundarySamples clones have owned backing; prepay the maximum
                // before cloning rather than discovering overrun on the host.
                let mut neighbors = std::array::from_fn(|_| None);
                for face in 0..6 {
                    let required = bytes.saturating_add(CAPTURE_SCRATCH);
                    if required > reserve {
                        return Err(VoxelSceneError::BudgetBlocked(BudgetBlocked {
                            kind: BudgetKind::Snapshot,
                            required,
                            limit: reserve,
                        }));
                    }
                    let neighbor =
                        view.active(voxel_render::scene::CellCoord(cell.0 + FACE_OFFSETS[face]));
                    bytes += neighbor
                        .as_ref()
                        .map_or(0, |(b, _)| b.retained_heap_bytes());
                    neighbors[face] = neighbor;
                }
                active.push(neighbors);
            }
            cancel.check()?;
            Ok(PendingBuild {
                artifacts: vec![None; target.cells.len()],
                blocked: vec![None; target.cells.len()],
                continuation: request.continuation().cloned(),
                target,
                inputs: inputs.clone(),
                groups: Vec::new(),
                member_group: Vec::new(),
                preparation: Some(coordinator::Preparation {
                    inputs,
                    active,
                    progressive,
                    independent: false,
                }),
                preparing: None,
                frozen_bytes: bytes,
                created_tick: tick,
                created,
                next: false,
                started: false,
            })
        });
        self.frozen_bytes += reserve;
        self.normal.push(Discovery {
            entity,
            config,
            revision,
            reserve,
            metadata: metadata_limit,
            metadata_identity: cursor_identity,
            origin,
            prefetch,
            retry_cursor,
            job,
        });
        Ok(())
    }

    /// Foreground consumes already-frozen normal pages through Render, never a
    /// Background preparation gate. Discovery takeover uses the same owned job.
    pub(super) fn normal_foreground(
        &mut self,
        camera: Option<&Camera>,
    ) -> Result<(), VoxelSceneError> {
        use voxel_render::scene::{BuildCancellation, CellBuildPlan, CellMesher};
        loop {
            self.pump_retiring();
            self.extract_with_camera(camera)?;
            self.pump_normal(true)?;
            if self.pending.is_empty() {
                if !self.normal_wait.is_empty() && self.epochs.is_empty() {
                    // A cancelled page can still own the bytes the next capture
                    // needs. At the blocking deadline, join only that retiring
                    // work instead of looping over discovery with no capacity.
                    while self.normal_snapshot_wait.is_some_and(|wait| {
                        self.frozen_limit.saturating_sub(self.frozen_bytes) < wait.required
                    }) && let Some(mut pending) = self.retiring.pop()
                    {
                        if let Some(task) = pending.preparing.take() {
                            let _ = task.wait();
                        }
                        for group in &mut pending.groups {
                            if let Some(task) = group.verifying.take() {
                                let _ = task.wait();
                            }
                        }
                        self.release_page(pending);
                    }
                    continue;
                }
                break;
            }
            let entities: Vec<_> = self.pending.keys().copied().collect();
            for entity in entities {
                if self.staging.contains_key(&entity) {
                    continue;
                }
                let pending = &self.pending[&entity];
                let inputs = pending.inputs.clone();
                if inputs.len() > self.foreground_limits.cells {
                    return Err(VoxelSceneError::BudgetBlocked(BudgetBlocked {
                        kind: BudgetKind::Metadata,
                        required: inputs.len(),
                        limit: self.foreground_limits.cells,
                    }));
                }
                let mut result_bytes = 0usize;
                for input in &inputs {
                    let plan = CellBuildPlan::for_input(input)?;
                    for (kind, required, limit) in [
                        (
                            BudgetKind::Scratch,
                            plan.scratch_bytes,
                            self.foreground_limits.scratch_bytes,
                        ),
                        (
                            BudgetKind::Snapshot,
                            CellBuildInput::local_retained_bytes(),
                            self.foreground_limits.snapshot_bytes,
                        ),
                    ] {
                        if required > limit {
                            return Err(VoxelSceneError::BudgetBlocked(BudgetBlocked {
                                kind,
                                required,
                                limit,
                            }));
                        }
                    }
                    result_bytes = result_bytes.saturating_add(plan.result_bytes);
                }
                if result_bytes > self.foreground_limits.result_bytes {
                    return Err(VoxelSceneError::BudgetBlocked(BudgetBlocked {
                        kind: BudgetKind::ResultBytes,
                        required: result_bytes,
                        limit: self.foreground_limits.result_bytes,
                    }));
                }
                let mut group = self
                    .tasks
                    .executor()
                    .group(bootstarp_tasks::TaskClass::Render);
                group
                    .submit(move |_| {
                        inputs
                            .iter()
                            .map(|input| {
                                let local = input.clone().into_local();
                                let plan = CellBuildPlan::for_input(&local)?;
                                CellMesher::default()
                                    .build_bounded(&local, &plan, &BuildCancellation::default())
                                    .map(Arc::new)
                            })
                            .collect::<Result<Vec<_>, VoxelSceneError>>()
                    })
                    .map_err(VoxelSceneError::TaskFailed)?;
                let artifacts = group
                    .wait()
                    .map_err(VoxelSceneError::TaskFailed)?
                    .pop()
                    .ok_or(VoxelSceneError::InvalidArtifact)??;
                let pending = &self.pending[&entity];
                let target = pending.target.clone();
                let continuation = pending.continuation.clone();
                self.next_group += 1;
                let commit = CellCommitGroup::from_frozen(
                    CommitGroupId {
                        entity,
                        sequence: self.next_group,
                    },
                    target.clone(),
                    artifacts,
                    pending.inputs.iter(),
                )?;
                let index = self
                    .handles
                    .iter()
                    .position(|&h| h == entity)
                    .ok_or(VoxelSceneError::InvalidArtifact)?;
                self.render
                    .publish_commit_group(commit, &self.logic.entities[index].model)?;
                if let Some(cursor) = &continuation {
                    self.render.finish_input_page(&target, cursor)?;
                } else {
                    self.render.finish_cell_epoch(&target)?;
                }
                self.publication.committed_groups += 1;
                self.withdraw_pages(entity);
                if let Some(cursor) = continuation.filter(|c| !c.is_done()) {
                    self.start_normal(index, Some(cursor), camera, false)?;
                }
            }
            self.pump_retiring();
        }
        Ok(())
    }

    /// Transfer shutdown payloads to the existing executor, retaining failed
    /// admission until a capacity notification. No detached thread or host drop
    /// of the final queued model owner is needed.
    pub(super) fn detach_normal(&mut self) {
        if self.normal.is_empty()
            && self.normal_cancelling.is_empty()
            && self.normal_retiring.is_empty()
        {
            return;
        }
        let normal = std::mem::take(&mut self.normal);
        let cancelling = std::mem::take(&mut self.normal_cancelling);
        let retiring = std::mem::take(&mut self.normal_retiring);
        for discovery in normal.iter().chain(&cancelling) {
            discovery.job.cancel();
        }
        struct Detached {
            job: Option<epoch::Background<()>>,
            wake: Option<bootstarp_tasks::CapacityWake>,
            initialized: bool,
        }
        let state = Arc::new(std::sync::Mutex::new(Detached {
            job: Some(epoch::Background::new(move |_| {
                drop(normal);
                drop(cancelling);
                drop(retiring);
                Ok(())
            })),
            wake: None,
            initialized: false,
        }));
        let owner = Arc::clone(&state);
        let executor = self.tasks.executor();
        let weak_executor = executor.downgrade();
        let wake = executor
            .on_capacity_available(move || {
                let mut state = owner.lock().unwrap();
                if !state.initialized {
                    return;
                }
                let terminal = match weak_executor.upgrade() {
                    Some(executor) => {
                        !matches!(state.job.as_mut().unwrap().pump(&executor), Ok(None))
                    }
                    None => true,
                };
                if terminal {
                    // This callback is itself on the shared pool, also on Closed.
                    state.job = None;
                    if let Some(wake) = state.wake.take() {
                        wake.close();
                    }
                }
            })
            .expect("live Demo runtime accepts capacity observers");
        let mut state = state.lock().unwrap();
        state.wake = Some(wake);
        state.initialized = true;
        state.wake.as_ref().unwrap().wake();
    }

    pub(super) fn cancel_normal(&mut self, entity: RenderHandle) {
        self.remove_normal_wait(entity);
        if let Some(i) = self.normal.iter().position(|d| d.entity == entity) {
            let discovery = self.normal.swap_remove(i);
            discovery.job.cancel();
            self.normal_cancelling.push(discovery);
        }
    }

    pub(super) fn pump_normal(&mut self, foreground: bool) -> Result<(), VoxelSceneError> {
        let executor = self.tasks.executor();
        let config = self.render.build_config();
        self.normal_wait.retain(|entity, waiting| {
            waiting.config == config && self.render.instances.get(*entity).is_ok()
        });
        if self
            .normal_snapshot_wait
            .is_some_and(|w| !self.normal_wait.contains_key(&w.entity))
        {
            self.normal_snapshot_wait = None;
        }
        let mut i = 0;
        while i < self.normal_cancelling.len() {
            let result = if foreground {
                self.normal_cancelling[i].job.run_foreground().map(Some)
            } else {
                self.normal_cancelling[i].job.pump(&executor)
            };
            match result {
                Ok(None) => i += 1,
                terminal => {
                    let discovery = self.normal_cancelling.swap_remove(i);
                    match terminal {
                        Ok(Some(pending)) => self.normal_retiring.push(NormalRetirement {
                            reserve: discovery.reserve,
                            metadata: discovery.metadata,
                            metadata_identity: discovery.metadata_identity,
                            origin: discovery.origin,
                            job: epoch::Background::new(move |_| {
                                drop(pending);
                                Ok(())
                            }),
                        }),
                        _ => self.frozen_bytes -= discovery.reserve,
                    }
                }
            }
        }
        let mut i = 0;
        while i < self.normal_retiring.len() {
            let result = if foreground {
                self.normal_retiring[i].job.run_foreground().map(Some)
            } else {
                self.normal_retiring[i].job.pump(&executor)
            };
            if result?.is_some() {
                let retired = self.normal_retiring.swap_remove(i);
                self.frozen_bytes -= retired.reserve;
            } else {
                i += 1;
            }
        }
        let mut i = 0;
        while i < self.normal.len() {
            if self.render.instances.get(self.normal[i].entity).is_err()
                || self.normal[i].config != config
            {
                let discovery = self.normal.swap_remove(i);
                discovery.job.cancel();
                self.normal_cancelling.push(discovery);
                continue;
            }
            let result = if foreground {
                self.normal[i].job.run_foreground().map(Some)
            } else {
                self.normal[i].job.pump(&executor)
            };
            match result {
                Ok(None) => i += 1,
                Ok(Some(pending)) => {
                    let discovery = self.normal.swap_remove(i);
                    self.frozen_bytes -= discovery.reserve;
                    self.frozen_bytes += pending.frozen_bytes;
                    self.host_stats.captures += 1;
                    if discovery.prefetch && self.pending.contains_key(&discovery.entity) {
                        if pending
                            .target
                            .cells
                            .iter()
                            .any(|c| self.pending[&discovery.entity].target.cells.contains(c))
                        {
                            self.retiring.push(pending);
                        } else {
                            self.prefetch.insert(discovery.entity, pending);
                        }
                    } else {
                        self.pending.insert(discovery.entity, pending);
                    }
                }
                Err(error) => {
                    let discovery = self.normal.swap_remove(i);
                    self.frozen_bytes -= discovery.reserve;
                    self.normal_wait.insert(
                        discovery.entity,
                        Waiting {
                            cursor: discovery.retry_cursor,
                            prefetch: discovery.prefetch,
                            origin: discovery.origin,
                            config: discovery.config,
                        },
                    );
                    if let VoxelSceneError::BudgetBlocked(blocked) = error
                        && blocked.kind == BudgetKind::Snapshot
                        && blocked.limit == discovery.reserve
                        && blocked.required > discovery.reserve
                    {
                        self.park_normal_snapshot(discovery.entity, blocked.required)?;
                        continue;
                    }
                    return Err(error);
                }
            }
        }
        Ok(())
    }
}

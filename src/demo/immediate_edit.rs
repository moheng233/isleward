use super::*;
use bootstarp_render::scene::{Instance, SceneError};
use bootstarp_tasks::TaskError;
use voxel_render::scene::EntityGeometry;

#[cfg(test)]
mod tests;

const MAX_IMMEDIATE_CELLS: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImmediateEditFallback {
    NoChange,
    MissingBaseline,
    SourceRevisionMismatch,
    TargetRevisionMismatch,
    ConfigMismatch,
    InFlight,
    MissingEditHistory,
    FrameBudget,
    Cancelled,
    StaleEntity,
    CellLimit(BudgetBlocked),
    BudgetBlocked(BudgetBlocked),
    TaskCapacity { required: usize, limit: usize },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImmediateEditOutcome {
    /// CPU publication only. GPU upload, activation and present remain independent.
    Published,
    Deferred(ImmediateEditFallback),
}

impl ImmediateEditOutcome {
    pub fn as_str(self) -> &'static str {
        use ImmediateEditFallback as Fallback;
        match self {
            Self::Published => "published",
            Self::Deferred(reason) => match reason {
                Fallback::NoChange => "no_change",
                Fallback::MissingBaseline => "missing_baseline",
                Fallback::SourceRevisionMismatch => "source_revision_mismatch",
                Fallback::TargetRevisionMismatch => "target_revision_mismatch",
                Fallback::ConfigMismatch => "config_mismatch",
                Fallback::InFlight => "in_flight",
                Fallback::MissingEditHistory => "missing_edit_history",
                Fallback::FrameBudget => "frame_budget",
                Fallback::Cancelled => "cancelled",
                Fallback::StaleEntity => "stale_entity",
                Fallback::CellLimit(_) => "cell_limit",
                Fallback::BudgetBlocked(_) => "budget_blocked",
                Fallback::TaskCapacity { .. } => "task_capacity",
            },
        }
    }
}

pub(super) fn edit_build_fallback(error: &VoxelSceneError) -> Option<ImmediateEditFallback> {
    use ImmediateEditFallback as Fallback;
    match *error {
        VoxelSceneError::BudgetBlocked(blocked) => Some(Fallback::BudgetBlocked(blocked)),
        VoxelSceneError::TaskFailed(TaskError::Capacity { required, limit }) => {
            Some(Fallback::TaskCapacity { required, limit })
        }
        _ => None,
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ImmediateEditReport {
    pub outcome: ImmediateEditOutcome,
    /// Cells in the admitted closed request (including empty output); zero if
    /// rejected before a complete request was captured. Not an upload count.
    pub touched_cells: usize,
    pub elapsed: Duration,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeferredEditPhase {
    Idle,
    QueuedDiscovery,
    Discovery,
    Preparation,
    BuildOrResult,
    WaitingDependency,
    ValidationOrPublication,
    ConfigEpoch,
}

impl DeferredEditPhase {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::QueuedDiscovery => "queued_discovery",
            Self::Discovery => "discovery",
            Self::Preparation => "preparation",
            Self::BuildOrResult => "build_or_result",
            Self::WaitingDependency => "waiting_dependency",
            Self::ValidationOrPublication => "validation_or_publication",
            Self::ConfigEpoch => "config_epoch",
        }
    }
}

/// A host observation, not a worker trace. Submitted work may be queued,
/// running or completed but not received. Counts cover this entity only.
#[derive(Clone, Copy, Debug)]
pub struct DeferredEditSnapshot {
    /// Current page (or configuration epoch); prefetched work can overlap it.
    pub phase: DeferredEditPhase,
    pub logical_revision: u64,
    pub published_revision: Option<u64>,
    /// Revision of the oldest current frozen work, not the newest demand.
    pub target_revision: Option<u64>,
    pub pending_next: bool,
    /// Age since the oldest retained demand began, not time doing work.
    pub oldest_demand_age: Option<Duration>,
    pub discovery_queued: bool,
    pub discovering: bool,
    pub preparing_pages: usize,
    pub waiting_build_or_result_groups: usize,
    pub waiting_dependency_groups: usize,
    pub validation_or_publication_groups: usize,
}

impl DeferredEditSnapshot {
    fn observe_page(&mut self, page: &PendingBuild) -> DeferredEditPhase {
        use DeferredEditPhase as Phase;
        if page.preparation.is_some() || page.preparing.is_some() {
            self.preparing_pages += 1;
            return Phase::Preparation;
        }
        let (mut build, mut dependency, mut ready) = (0, 0, 0);
        for group in page.groups.iter().filter(|g| !g.published) {
            if group.verifying.is_some() || group.verified.is_some() {
                ready += 1;
            } else if group.members.iter().any(|&i| page.artifacts[i].is_none()) {
                build += 1;
            } else if group.wait_for.iter().any(|&i| !page.published(i)) {
                dependency += 1;
            } else {
                ready += 1;
            }
        }
        self.waiting_build_or_result_groups += build;
        self.waiting_dependency_groups += dependency;
        self.validation_or_publication_groups += ready;
        if ready != 0 || build + dependency == 0 {
            // Includes a completed page awaiting its publication watermark.
            Phase::ValidationOrPublication
        } else if dependency != 0 {
            Phase::WaitingDependency
        } else {
            Phase::BuildOrResult
        }
    }
}

impl Demo {
    fn edit_entity(
        &self,
        index: usize,
    ) -> Result<
        (
            RenderHandle,
            &LogicEntity,
            &Instance,
            Option<&EntityGeometry>,
        ),
        VoxelSceneError,
    > {
        let Some((&handle, logic)) = self.handles.get(index).zip(self.logic.entities.get(index))
        else {
            return Err(VoxelSceneError::InvalidArtifact);
        };
        let instance = self.render.instances.get(handle)?;
        if instance.identity != logic.identity {
            return Err(VoxelSceneError::InvalidArtifact);
        }
        let geometry = instance
            .geometry
            .map(|id| {
                self.render
                    .geometry(id)
                    .filter(|g| g.entity == handle)
                    .ok_or(VoxelSceneError::InvalidArtifact)
            })
            .transpose()?;
        Ok((handle, logic, instance, geometry))
    }

    pub(super) fn capture_exact_cell_edit<T>(
        &mut self,
        entity_index: usize,
        source_revision: u64,
        target_revision: u64,
        capture: impl FnOnce(
            &mut VoxelScene,
            RenderHandle,
            &VoxelModel,
            u64,
            usize,
        ) -> Result<T, VoxelSceneError>,
    ) -> Result<Result<T, ImmediateEditFallback>, VoxelSceneError> {
        use ImmediateEditFallback as Fallback;
        let (entity, logic, instance, geometry) = self.edit_entity(entity_index)?;
        let snapshot = logic.model.snapshot();
        if instance.revision > snapshot.version() {
            return Err(SceneError::RevisionRegression.into());
        }
        if target_revision != snapshot.version() {
            return Ok(Err(Fallback::TargetRevisionMismatch));
        }
        if source_revision == target_revision {
            return Ok(Err(Fallback::NoChange));
        }
        let Some(geometry) = geometry else {
            return Ok(Err(Fallback::MissingBaseline));
        };
        if geometry.config != self.render.build_config() {
            return Ok(Err(Fallback::ConfigMismatch));
        }
        if self.owns_async_edit(entity)
            || self.pending.contains_key(&entity)
            || self.prefetch.contains_key(&entity)
            || self.staging.contains_key(&entity)
            || self.epochs.contains_key(&entity)
            || self.normal_wait.contains_key(&entity)
            || self.normal.iter().any(|d| d.entity == entity)
            || self.normal_cancelling.iter().any(|d| d.entity == entity)
        {
            return Ok(Err(Fallback::InFlight));
        }
        if geometry.revision != source_revision {
            return Ok(Err(Fallback::SourceRevisionMismatch));
        }
        let journal = snapshot.journal();
        if source_revision.checked_add(1) != Some(target_revision)
            || journal.source_revision != source_revision
        {
            // A candidate cannot reconstruct or silently skip older transactions.
            return Ok(Err(Fallback::MissingEditHistory));
        }
        let limit = MAX_IMMEDIATE_CELLS.min(self.page_limit());
        if journal.changes.len() > limit {
            // Bound D1 discovery before asking it to expand halos.
            return Ok(Err(Fallback::CellLimit(BudgetBlocked {
                kind: BudgetKind::Metadata,
                required: journal.changes.len(),
                limit,
            })));
        }
        match capture(
            &mut self.render,
            entity,
            &self.logic.entities[entity_index].model,
            source_revision,
            limit,
        ) {
            Ok(request) => Ok(Ok(request)),
            Err(VoxelSceneError::EditHistoryMissing) => Ok(Err(Fallback::MissingEditHistory)),
            Err(VoxelSceneError::BudgetBlocked(blocked)) => {
                Ok(Err(if blocked.kind == BudgetKind::Metadata {
                    Fallback::CellLimit(blocked)
                } else {
                    Fallback::BudgetBlocked(blocked)
                }))
            }
            Err(error) => Err(error),
        }
    }

    /// Optional render rendezvous after one committed logical edit and before
    /// ordinary extraction. Revisions belong to this entity's model lineage.
    /// Joins only the one bounded Render task; never pumps other pages or GPU.
    pub fn try_immediate_cell_edit(
        &mut self,
        entity_index: usize,
        source_revision: u64,
        target_revision: u64,
    ) -> Result<ImmediateEditReport, VoxelSceneError> {
        use ImmediateEditOutcome::{Deferred, Published};
        let start = Instant::now();
        let mut touched_cells = 0;
        let outcome = match self.capture_exact_cell_edit(
            entity_index,
            source_revision,
            target_revision,
            VoxelScene::cell_edit_input,
        )? {
            Err(reason) => Deferred(reason),
            Ok(request) => {
                touched_cells = request.cells().len();
                if touched_cells == 0 {
                    Deferred(ImmediateEditFallback::NoChange)
                } else {
                    match self.build_foreground_request(&request, Some(entity_index)) {
                        Ok(()) => Published,
                        Err(error) => Deferred(edit_build_fallback(&error).ok_or(error)?),
                    }
                }
            }
        };
        Ok(ImmediateEditReport {
            outcome,
            touched_cells,
            elapsed: start.elapsed(),
        })
    }

    /// Opt-in observation; no task polling, scheduling, or scene traversal.
    /// Reads the selected entity's current/prefetched pages and discovery lease.
    pub fn deferred_edit_snapshot(
        &self,
        entity_index: usize,
    ) -> Result<DeferredEditSnapshot, VoxelSceneError> {
        use DeferredEditPhase as Phase;
        let (entity, logic, _, geometry) = self.edit_entity(entity_index)?;
        let logical_revision = logic.model.version();
        let published_revision = geometry.map(|g| g.revision);
        let pending = self.pending.get(&entity);
        let prefetch = self.prefetch.get(&entity);
        let epoch = self.epochs.get(&entity);
        let discovery = self.normal.iter().find(|d| d.entity == entity);
        let waiting = self.normal_wait.get(&entity);
        let target_revision = epoch
            .map(|e| e.model.version())
            .or_else(|| pending.or(prefetch).map(|p| p.target.revision))
            .or_else(|| discovery.map(|d| d.revision));
        let oldest = [
            epoch.map(|e| e.origin.1),
            waiting.map(|w| w.origin.1),
            discovery.map(|d| d.origin.1),
            pending.map(|p| p.created),
            prefetch.map(|p| p.created),
        ]
        .into_iter()
        .flatten()
        .min();
        let mut snapshot = DeferredEditSnapshot {
            phase: Phase::Idle,
            logical_revision,
            published_revision,
            target_revision,
            pending_next: target_revision.is_some_and(|r| r < logical_revision)
                || pending.is_some_and(|p| p.next)
                || prefetch.is_some_and(|p| p.next),
            oldest_demand_age: oldest.map(|start| start.elapsed()),
            discovery_queued: waiting.is_some() || discovery.is_some_and(|d| d.job.queued()),
            discovering: discovery.is_some_and(|d| d.job.submitted()),
            preparing_pages: 0,
            waiting_build_or_result_groups: 0,
            waiting_dependency_groups: 0,
            validation_or_publication_groups: 0,
        };
        let current = pending.map(|p| snapshot.observe_page(p));
        let prefetched = prefetch.map(|p| snapshot.observe_page(p));
        snapshot.phase = if epoch.is_some() || self.staging.contains_key(&entity) {
            Phase::ConfigEpoch
        } else if let Some(phase) = current.or(prefetched) {
            phase
        } else if snapshot.discovering {
            Phase::Discovery
        } else if snapshot.discovery_queued
            || published_revision != Some(logical_revision)
            || geometry.is_some_and(|g| g.config != self.render.build_config())
        {
            Phase::QueuedDiscovery
        } else {
            Phase::Idle
        };
        Ok(snapshot)
    }
}

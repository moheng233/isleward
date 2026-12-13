use bootstarp_render::scene::{RenderHandle, SceneError};
use bootstarp_tasks::{TaskError, TaskHandle};
use voxel_render::scene::{FrozenCellEdit, VoxelSceneError};

use super::{
    Demo, Duration, ImmediateEditFallback, ImmediateEditOutcome, Instant, foreground_worker,
    immediate_edit::edit_build_fallback,
};
use ImmediateEditFallback as Fallback;
use ImmediateEditOutcome as Outcome;

#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AsyncEditSubmission {
    pub entity: RenderHandle,
    pub source_revision: u64,
    pub target_revision: u64,
    /// Complete closed Cell set, including empty output; not an upload count.
    pub touched_cells: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct AsyncEditReception {
    pub submission: AsyncEditSubmission,
    /// Publication is CPU-only and names `submission.target_revision` even if
    /// the observed logical revision has since advanced.
    pub outcome: ImmediateEditOutcome,
    /// Submit entry to worker start; includes submit overhead and queue delay.
    pub queue_wall: Option<Duration>,
    pub localize_wall: Option<Duration>,
    pub plan_wall: Option<Duration>,
    pub build_wall: Option<Duration>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct AsyncEditReport {
    pub submitted: Option<AsyncEditSubmission>,
    pub received: Option<AsyncEditReception>,
    /// Admission of this tick's input only; reception is reported separately.
    pub fallback: Option<ImmediateEditFallback>,
    /// Occupied async slot after the tick, including cancelled work retiring.
    pub in_flight_revision: Option<u64>,
    pub host_wall: Duration,
}

pub(super) struct Flight {
    entity_index: usize,
    submission: AsyncEditSubmission,
    edit: FrozenCellEdit,
    task: TaskHandle<foreground_worker::EditBuild>,
    invalidated: Option<ImmediateEditFallback>,
}

impl Flight {
    fn invalidate(&mut self, reason: ImmediateEditFallback) {
        if self.invalidated.is_none() {
            self.invalidated = Some(reason);
            // An active worker may still hold its inputs. Keep the slot until
            // the next terminal try_take; do not double the source/result cap.
            self.task.cancel();
        }
    }
}

impl Demo {
    /// Optional zero-wait handoff after logic and before ordinary extraction.
    /// Call once per measured tick, with only that tick's real edit or `None`.
    /// The old global slot is polled once and resolved before any new submit;
    /// `entity_index` addresses only the new edit, never the old result.
    pub fn tick_async_cell_edit(
        &mut self,
        entity_index: usize,
        edit: Option<(u64, u64)>,
    ) -> Result<AsyncEditReport, VoxelSceneError> {
        let started = Instant::now();
        self.retire_invalid_async_edit();
        let received = self.receive_async_edit()?;
        let mut report = AsyncEditReport {
            received,
            ..Default::default()
        };
        if let Some((source, target)) = edit {
            match self.submit_async_edit(entity_index, source, target)? {
                Ok(submission) => report.submitted = Some(submission),
                Err(reason) => report.fallback = Some(reason),
            }
        }
        report.in_flight_revision = self.async_edit_in_flight_revision();
        report.host_wall = started.elapsed();
        Ok(report)
    }

    /// The actual outstanding asynchronous target, not Deferred demand.
    pub fn async_edit_in_flight_revision(&self) -> Option<u64> {
        self.async_edit
            .as_ref()
            .map(|f| f.submission.target_revision)
    }

    pub(super) fn owns_async_edit(&self, entity: RenderHandle) -> bool {
        self.async_edit.as_ref().is_some_and(|flight| {
            flight.submission.entity == entity && flight.invalidated.is_none()
        })
    }

    pub(super) fn cancel_async_edit(&mut self, entity: RenderHandle) {
        if let Some(flight) = self.async_edit.as_mut()
            && flight.submission.entity == entity
        {
            flight.invalidate(Fallback::Cancelled);
        }
    }

    // Finite dispatch/commit budgets belong to the ordinary scheduler. Do not
    // spend a separate implicit allocation on this opt-in path.
    fn async_edit_has_frame_budget(&self) -> bool {
        self.frame_budget.dispatches == usize::MAX && self.frame_budget.commit_groups == usize::MAX
    }

    fn async_edit_invalidation(&self, flight: &Flight) -> Option<Fallback> {
        let entity = flight.submission.entity;
        let (Some(&current), Some(logic), Ok(instance)) = (
            self.handles.get(flight.entity_index),
            self.logic.entities.get(flight.entity_index),
            self.render.instances.get(entity),
        ) else {
            return Some(Fallback::StaleEntity);
        };
        if current != entity || instance.identity != logic.identity {
            return Some(Fallback::StaleEntity);
        }
        if !flight.edit.matches_configuration(&self.render) {
            return Some(Fallback::ConfigMismatch);
        }
        if !self.async_edit_has_frame_budget() {
            return Some(Fallback::FrameBudget);
        }
        (logic.model.version() < flight.submission.target_revision)
            .then_some(Fallback::TargetRevisionMismatch)
    }

    /// May release publication ownership, but never polls the worker. A stale
    /// handle/config cannot prevent normal discovery for an eligible entity.
    pub(super) fn retire_invalid_async_edit(&mut self) {
        let reason = self
            .async_edit
            .as_ref()
            .filter(|flight| flight.invalidated.is_none())
            .and_then(|flight| self.async_edit_invalidation(flight));
        if let Some(reason) = reason {
            self.async_edit
                .as_mut()
                .expect("checked async slot")
                .invalidate(reason);
        }
    }

    fn submit_async_edit(
        &mut self,
        entity_index: usize,
        source_revision: u64,
        target_revision: u64,
    ) -> Result<Result<AsyncEditSubmission, Fallback>, VoxelSceneError> {
        if self.async_edit.is_some() {
            return Ok(Err(Fallback::InFlight));
        }
        if !self.async_edit_has_frame_budget() {
            return Ok(Err(Fallback::FrameBudget));
        }
        let snapshot_limit = self.foreground_limits.snapshot_bytes;
        let edit = match self.capture_exact_cell_edit(
            entity_index,
            source_revision,
            target_revision,
            |scene, entity, model, source, limit| {
                scene.capture_frozen_cell_edit(entity, model, source, limit, snapshot_limit)
            },
        )? {
            Ok(edit) => edit,
            Err(reason) => return Ok(Err(reason)),
        };
        let touched_cells = edit.inputs().len();
        if touched_cells == 0 {
            return Ok(Err(Fallback::NoChange));
        }
        let submission = AsyncEditSubmission {
            entity: self.handles[entity_index],
            source_revision,
            target_revision,
            touched_cells,
        };
        let task = match foreground_worker::submit_edit(
            &self.tasks.executor(),
            edit.inputs().to_vec(),
            self.foreground_limits,
            #[cfg(test)]
            self.async_edit_test_gate.take(),
        ) {
            Ok(task) => task,
            Err(error) => return Ok(Err(edit_build_fallback(&error).ok_or(error)?)),
        };
        self.async_edit = Some(Flight {
            entity_index,
            submission,
            edit,
            task,
            invalidated: None,
        });
        Ok(Ok(submission))
    }

    fn receive_async_edit(&mut self) -> Result<Option<AsyncEditReception>, VoxelSceneError> {
        let Some(flight) = self.async_edit.as_ref() else {
            return Ok(None);
        };
        let result = match flight.task.try_take() {
            Ok(None) => return Ok(None),
            Ok(Some(result)) => Ok(result),
            Err(error) => Err(error),
        };
        let Flight {
            entity_index,
            submission,
            edit,
            task,
            invalidated,
        } = self.async_edit.take().expect("checked async slot");
        drop(task);
        let mut reception = AsyncEditReception {
            submission,
            outcome: Outcome::Deferred(Fallback::Cancelled),
            queue_wall: None,
            localize_wall: None,
            plan_wall: None,
            build_wall: None,
        };
        let artifacts = match result {
            Err(TaskError::Cancelled) => Err(VoxelSceneError::Cancelled),
            Err(error) => return Err(VoxelSceneError::TaskFailed(error)),
            Ok(result) => {
                reception.queue_wall = Some(result.queue_wall);
                reception.localize_wall = Some(result.localize_wall);
                reception.plan_wall = result.plan_wall;
                reception.build_wall = result.build_wall;
                result.artifacts
            }
        };

        reception.outcome = if let Some(reason) = invalidated {
            Outcome::Deferred(reason)
        } else {
            match artifacts {
                Ok(artifacts) => {
                    let sequence = self
                        .next_group
                        .checked_add(1)
                        .ok_or(VoxelSceneError::GeometryCapacity)?;
                    let model = &self.logic.entities[entity_index].model;
                    match self
                        .render
                        .publish_frozen_cell_edit(edit, sequence, artifacts, model)
                    {
                        Ok(_) => {
                            self.render.instances.record_build(submission.entity)?;
                            self.next_group = sequence;
                            self.publication.committed_groups += 1;
                            Outcome::Published
                        }
                        Err(VoxelSceneError::ConfigurationMismatch) => {
                            Outcome::Deferred(Fallback::ConfigMismatch)
                        }
                        Err(VoxelSceneError::BaselineMismatch) => {
                            Outcome::Deferred(Fallback::SourceRevisionMismatch)
                        }
                        Err(VoxelSceneError::SnapshotRevision) => {
                            Outcome::Deferred(Fallback::TargetRevisionMismatch)
                        }
                        Err(VoxelSceneError::Scene(SceneError::StaleHandle)) => {
                            Outcome::Deferred(Fallback::StaleEntity)
                        }
                        Err(error) => Outcome::Deferred(edit_build_fallback(&error).ok_or(error)?),
                    }
                }
                Err(VoxelSceneError::Cancelled) => Outcome::Deferred(Fallback::Cancelled),
                Err(error) => Outcome::Deferred(edit_build_fallback(&error).ok_or(error)?),
            }
        };
        Ok(Some(reception))
    }
}

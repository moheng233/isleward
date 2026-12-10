//! Host ownership for frozen configuration epochs and worker-side reclamation.
use super::*;
use std::sync::Mutex;
use voxel_render::scene::{
    BuildCancellation, BuildConfig, PreparedEpochCommit, PreparedStagingDiscovery, StagingEpochId,
};

type Work<T> = Box<dyn FnOnce(&BuildCancellation) -> Result<T, VoxelSceneError> + Send>;

/// Keep work on failed admission; never drop an owned payload in submit's closure.
pub(super) struct Background<T: Send + 'static> {
    queued: Option<Work<T>>,
    pub(super) task: Option<bootstarp_tasks::TaskHandle<Result<T, VoxelSceneError>>>,
    cancel: BuildCancellation,
    retained: Option<Arc<Mutex<Option<Work<T>>>>>,
}
impl<T: Send + 'static> Background<T> {
    pub fn new(
        work: impl FnOnce(&BuildCancellation) -> Result<T, VoxelSceneError> + Send + 'static,
    ) -> Self {
        Self {
            queued: Some(Box::new(work)),
            task: None,
            cancel: BuildCancellation::default(),
            retained: None,
        }
    }
    pub fn pump(
        &mut self,
        executor: &bootstarp_tasks::TaskExecutor,
    ) -> Result<Option<T>, VoxelSceneError> {
        if let Some(work) = self.queued.take() {
            let retained = Arc::new(Mutex::new(Some(work)));
            let worker = Arc::clone(&retained);
            let cancel = self.cancel.clone();
            match executor.submit(bootstarp_tasks::TaskClass::Background, move |runtime| {
                let work = worker
                    .lock()
                    .unwrap()
                    .take()
                    .ok_or(VoxelSceneError::Cancelled)?;
                work(&cancel.with_runtime(runtime))
            }) {
                Ok(task) => {
                    self.task = Some(task);
                    self.retained = Some(retained);
                }
                Err(bootstarp_tasks::TaskError::Capacity { .. }) => {
                    self.queued = retained.lock().unwrap().take();
                }
                Err(error) => {
                    self.queued = retained.lock().unwrap().take();
                    return Err(VoxelSceneError::TaskFailed(error));
                }
            }
        }
        let Some(task) = &self.task else {
            return Ok(None);
        };
        match task.try_take() {
            Ok(None) => Ok(None),
            Ok(Some(result)) => {
                self.task = None;
                self.retained = None;
                result.map(Some)
            }
            Err(error) => {
                self.task = None;
                // Runtime cancellation may have removed queued work without
                // taking our holder. Keep it for worker retirement/re-admission.
                self.queued = self
                    .retained
                    .take()
                    .and_then(|holder| holder.lock().unwrap().take());
                Err(VoxelSceneError::TaskFailed(error))
            }
        }
    }
    /// ThisFrame may steal owned work not yet started by Background. Once a
    /// worker has taken it, waiting is for this work alone, never queue capacity.
    pub fn run_foreground(&mut self) -> Result<T, VoxelSceneError> {
        let work = self.queued.take().or_else(|| {
            self.retained
                .as_ref()
                .and_then(|retained| retained.lock().unwrap().take())
        });
        if let Some(work) = work {
            if let Some(task) = self.task.take() {
                task.cancel();
            }
            self.retained = None;
            work(&self.cancel)
        } else {
            let task = self.task.take().ok_or(VoxelSceneError::InvalidArtifact)?;
            let result = task.wait().map_err(VoxelSceneError::TaskFailed)?;
            self.retained = None;
            result
        }
    }
    pub fn queued(&self) -> bool {
        self.queued.is_some()
    }
    pub fn submitted(&self) -> bool {
        self.task.is_some()
    }
    pub fn cancel(&self) {
        self.cancel.cancel();
    }
    fn cancel_runtime(&self) {
        self.cancel();
        if let Some(task) = &self.task {
            // `retained` still owns unstarted work if removing the runtime queue
            // entry drops its closure. Its large captures never die on this caller.
            task.cancel();
        }
    }

    fn shutdown_take(&mut self, output: &mut Option<T>) {
        if let Some(task) = self.task.take() {
            match task.wait() {
                Ok(Ok(value)) => *output = Some(value),
                Ok(Err(VoxelSceneError::Cancelled))
                | Err(bootstarp_tasks::TaskError::Cancelled) => (),
                Ok(Err(error)) => eprintln!("epoch shutdown work: {error:?}"),
                Err(error) => eprintln!("epoch shutdown task: {error:?}"),
            }
        }
    }

    fn settle_cancelled(&mut self, output: &mut Option<T>) -> Result<bool, VoxelSceneError> {
        let Some(task) = &self.task else {
            return Ok(true);
        };
        let result = match task.try_take() {
            Ok(None) => return Ok(false),
            other => other,
        };
        self.task = None;
        match result {
            Ok(Some(Ok(value))) => *output = Some(value),
            Ok(Some(Err(VoxelSceneError::Cancelled)))
            | Err(bootstarp_tasks::TaskError::Cancelled) => (),
            Ok(Some(Err(error))) => return Err(error),
            Err(error) => return Err(VoxelSceneError::TaskFailed(error)),
            Ok(None) => unreachable!(),
        }
        Ok(true)
    }
}

pub(super) struct Retirement {
    waiting: Option<(Epoch, Option<voxel_render::scene::StagingRetirementWork>)>,
    job: Option<Background<()>>,
    failed_terminal: bool,
    pub origin: (u64, Instant),
}
impl Retirement {
    fn new(epoch: Epoch, retirement: Option<voxel_render::scene::StagingRetirementWork>) -> Self {
        let origin = epoch.origin;
        Self {
            waiting: Some((epoch, retirement)),
            job: None,
            failed_terminal: false,
            origin,
        }
    }
    pub fn queued(&self) -> bool {
        self.waiting.is_some() || self.job.as_ref().is_some_and(Background::queued)
    }
    pub fn submitted(&self) -> bool {
        self.job.as_ref().is_some_and(Background::submitted)
            || self.waiting.as_ref().is_some_and(|(e, _)| {
                e.discovery.as_ref().is_some_and(Background::submitted)
                    || e.preparing.as_ref().is_some_and(Background::submitted)
            })
    }
    pub fn pump(
        &mut self,
        executor: &bootstarp_tasks::TaskExecutor,
    ) -> Result<Option<()>, VoxelSceneError> {
        if self.failed_terminal {
            return Ok(Some(()));
        }
        if let Some((epoch, _)) = &mut self.waiting {
            let discovery_done = match &mut epoch.discovery {
                Some(job) => job.settle_cancelled(&mut epoch.discovered)?,
                None => true,
            };
            let preparing_done = match &mut epoch.preparing {
                Some(job) => job.settle_cancelled(&mut epoch.prepared)?,
                None => true,
            };
            if !discovery_done || !preparing_done {
                return Ok(None);
            }
            let (epoch, retirement) = self.waiting.take().unwrap();
            self.job = Some(Background::new(move |_| {
                if let Some(retirement) = retirement {
                    retirement.run();
                }
                drop(epoch);
                Ok(())
            }));
        }
        let job = self.job.as_mut().unwrap();
        let result = job.pump(executor);
        if result.is_err() && !job.queued() && !job.submitted() {
            self.failed_terminal = true;
        }
        result
    }
}

#[cfg(test)]
pub(super) struct DropProbe(pub std::sync::mpsc::Sender<std::thread::ThreadId>);
#[cfg(test)]
impl Drop for DropProbe {
    fn drop(&mut self) {
        let _ = self.0.send(std::thread::current().id());
    }
}

pub(super) struct Epoch {
    pub id: StagingEpochId,
    pub model: VoxelModel,
    pub config: BuildConfig,
    pub discovery: Option<Background<PreparedStagingDiscovery>>,
    pub discovered: Option<PreparedStagingDiscovery>,
    pub preparing: Option<Background<PreparedEpochCommit>>,
    pub prepared: Option<PreparedEpochCommit>,
    pub ready: bool,
    pub origin: (u64, Instant),
    #[cfg(test)]
    pub drop_probe: Option<DropProbe>,
}

impl Demo {
    pub(super) fn detach_epochs(&mut self) {
        let entities: Vec<_> = self.epochs.keys().copied().collect();
        for entity in entities {
            self.cancel_host_epoch(entity);
        }
        if self.epoch_retiring.is_empty() {
            return;
        }
        struct Detached {
            jobs: Vec<Retirement>,
            wake: Option<bootstarp_tasks::CapacityWake>,
            initialized: bool,
        }
        let state = Arc::new(Mutex::new(Detached {
            jobs: std::mem::take(&mut self.epoch_retiring),
            wake: None,
            initialized: false,
        }));
        let owner = Arc::clone(&state);
        let executor = self.tasks.executor();
        let weak = executor.downgrade();
        let wake = executor.on_capacity_available(move || {
            let mut state = owner.lock().unwrap();
            if !state.initialized {
                return;
            }
            if let Some(executor) = weak.upgrade() {
                let mut i = 0;
                while i < state.jobs.len() {
                    match state.jobs[i].pump(&executor) {
                        Ok(None) => i += 1,
                        Ok(Some(())) => {
                            state.jobs.swap_remove(i);
                        }
                        Err(VoxelSceneError::TaskFailed(bootstarp_tasks::TaskError::Closed)) => {
                            // Original work was already observed terminal. Closed
                            // retirement admission falls back on this pool worker.
                            state.jobs.swap_remove(i);
                        }
                        Err(error) => {
                            eprintln!("epoch shutdown retirement: {error:?}");
                            // Terminal failures are consumed once. Retry on the
                            // observer, never by waiting/spinning on this worker.
                            if let Some(wake) = &state.wake {
                                wake.wake();
                            }
                            i += 1;
                        }
                    }
                }
            } else {
                state.jobs.clear();
            }
            if state.jobs.is_empty()
                && let Some(wake) = state.wake.take()
            {
                wake.close();
            }
        });
        match wake {
            Ok(wake) => {
                let mut state = state.lock().unwrap();
                state.wake = Some(wake);
                state.initialized = true;
                state.wake.as_ref().unwrap().wake();
            }
            Err(error) => {
                // Shutdown-only fallback. No observer can be installed anymore:
                // explicitly allow host blocking and synchronous destruction.
                eprintln!(
                    "epoch retirement unavailable ({error:?}); synchronous shutdown fallback"
                );
                let mut state = state.lock().unwrap();
                for retirement in &mut state.jobs {
                    if let Some((epoch, _)) = &mut retirement.waiting {
                        if let Some(job) = &mut epoch.discovery {
                            job.shutdown_take(&mut epoch.discovered);
                        }
                        if let Some(job) = &mut epoch.preparing {
                            job.shutdown_take(&mut epoch.prepared);
                        }
                    }
                    if let Some(job) = &mut retirement.job {
                        job.shutdown_take(&mut None);
                    }
                }
                state.jobs.clear();
            }
        }
    }

    pub(super) fn epoch_lease_count(&self) -> usize {
        self.epochs.len() + self.epoch_retiring.len()
    }

    pub(super) fn begin_host_epoch(
        &mut self,
        entity: RenderHandle,
        index: usize,
    ) -> Result<(), VoxelSceneError> {
        if self.epoch_lease_count() >= self.epoch_lease_limit {
            return Err(VoxelSceneError::BudgetBlocked(BudgetBlocked {
                kind: BudgetKind::InFlight,
                required: self.epoch_lease_count() + 1,
                limit: self.epoch_lease_limit,
            }));
        }
        let model = self.logic.entities[index].model.clone();
        let work = self.render.begin_staging_epoch_work(entity, &model)?;
        let id = work.id();
        self.staging.insert(entity, id);
        self.epochs.insert(
            entity,
            Epoch {
                id,
                model,
                config: self.render.build_config(),
                discovery: Some(Background::new(move |cancel| work.run(cancel))),
                discovered: None,
                preparing: None,
                prepared: None,
                ready: false,
                origin: (self.clock, Instant::now()),
                #[cfg(test)]
                drop_probe: None,
            },
        );
        Ok(())
    }

    pub(super) fn cancel_host_epoch(&mut self, entity: RenderHandle) {
        self.staging.remove(&entity);
        if let Some(epoch) = self.epochs.remove(&entity) {
            if let Some(job) = &epoch.discovery {
                job.cancel_runtime();
            }
            if let Some(job) = &epoch.preparing {
                job.cancel_runtime();
            }
            let retirement = match self.render.cancel_staging_epoch_work(epoch.id) {
                Ok(retirement) => Some(retirement),
                // Discovery can still be outside Scene, or remove already took
                // its staging bucket. The Epoch holder still owns all work.
                Err(VoxelSceneError::StaleStagingEpoch) => None,
                Err(VoxelSceneError::Scene(_)) if self.render.instances.get(entity).is_err() => {
                    None
                }
                Err(error) => {
                    eprintln!("epoch cancellation could not detach staging: {error:?}");
                    None
                }
            };
            self.epoch_retiring.push(Retirement::new(epoch, retirement));
        }
    }

    pub(super) fn pump_epochs(&mut self) -> Result<(), VoxelSceneError> {
        let executor = self.tasks.executor();
        let mut index = 0;
        while index < self.epoch_retiring.len() {
            if self.epoch_retiring[index].pump(&executor)?.is_some() {
                self.epoch_retiring.swap_remove(index);
            } else {
                index += 1;
            }
        }
        let entities: Vec<_> = self.epochs.keys().copied().collect();
        for entity in entities {
            let invalid = self.render.instances.get(entity).is_err()
                || self.epochs[&entity].config != self.render.build_config();
            if invalid {
                self.withdraw(entity);
                self.cancel_host_epoch(entity);
                continue;
            }
            let epoch = self.epochs.get_mut(&entity).unwrap();
            if let Some(job) = &mut epoch.discovery
                && let Some(prepared) = job.pump(&executor)?
            {
                epoch.discovered = Some(prepared);
                epoch.discovery = None;
            }
            if epoch.discovered.is_some() {
                match self
                    .render
                    .complete_staging_discovery(&mut epoch.discovered)
                {
                    Ok(_) => epoch.ready = true,
                    Err(VoxelSceneError::BudgetBlocked(blocked)) => {
                        self.budget_blocked = Some(blocked)
                    }
                    Err(error) => return Err(error),
                }
            }
            if let Some(job) = &mut epoch.preparing
                && let Some(prepared) = job.pump(&executor)?
            {
                epoch.prepared = Some(prepared);
                epoch.preparing = None;
            }
            if epoch.ready && !self.pending.contains_key(&entity) {
                let status = self.render.staging_status(epoch.id)?;
                if status.staged_cells == status.expected_cells {
                    let work = self
                        .render
                        .prepare_staging_epoch_work(epoch.id, &epoch.model)?;
                    epoch.ready = false;
                    epoch.preparing = Some(Background::new(move |cancel| work.run(cancel)));
                } else {
                    let request = self.render.staging_input_page(epoch.id, &epoch.model, 32)?;
                    self.schedule(&[request])?;
                    continue;
                }
            }
            let epoch = self.epochs.get_mut(&entity).unwrap();
            if epoch.prepared.is_some() {
                match self
                    .render
                    .commit_prepared_staging_epoch(&mut epoch.prepared, &epoch.model)
                {
                    Ok((_, retirement)) => {
                        let epoch = self.epochs.remove(&entity).unwrap();
                        self.staging.remove(&entity);
                        self.epoch_retiring
                            .push(Retirement::new(epoch, Some(retirement)));
                    }
                    Err(VoxelSceneError::BudgetBlocked(blocked)) => {
                        self.budget_blocked = Some(blocked)
                    }
                    Err(error) => return Err(error),
                }
            }
        }
        Ok(())
    }

    pub(super) fn build_epoch_foreground(
        &mut self,
        entity: RenderHandle,
    ) -> Result<(), VoxelSceneError> {
        self.withdraw(entity);
        {
            let epoch = self
                .epochs
                .get_mut(&entity)
                .ok_or(VoxelSceneError::StaleStagingEpoch)?;
            if let Some(mut discovery) = epoch.discovery.take() {
                match discovery.run_foreground() {
                    Ok(prepared) => epoch.discovered = Some(prepared),
                    Err(error) => {
                        epoch.discovery = Some(discovery);
                        return Err(error);
                    }
                }
            }
            if epoch.discovered.is_some() {
                self.render
                    .complete_staging_discovery(&mut epoch.discovered)?;
                epoch.ready = true;
            }
        }
        loop {
            let epoch = &self.epochs[&entity];
            if epoch.preparing.is_some() || epoch.prepared.is_some() {
                break;
            }
            let status = self.render.staging_status(epoch.id)?;
            if status.staged_cells == status.expected_cells {
                self.prepare_host_epoch(entity)?;
                break;
            }
            let request = self.render.staging_input_page(
                epoch.id,
                &epoch.model,
                self.foreground_limits.cells.clamp(1, 32),
            )?;
            self.build_foreground(&[request])?;
        }
        let epoch = self.epochs.get_mut(&entity).unwrap();
        if let Some(mut preparing) = epoch.preparing.take() {
            match preparing.run_foreground() {
                Ok(prepared) => epoch.prepared = Some(prepared),
                Err(error) => {
                    epoch.preparing = Some(preparing);
                    return Err(error);
                }
            }
        }
        let (_, retirement) = self
            .render
            .commit_prepared_staging_epoch(&mut epoch.prepared, &epoch.model)?;
        let epoch = self.epochs.remove(&entity).unwrap();
        self.staging.remove(&entity);
        self.epoch_retiring
            .push(Retirement::new(epoch, Some(retirement)));
        Ok(())
    }

    pub(super) fn prepare_host_epoch(
        &mut self,
        entity: RenderHandle,
    ) -> Result<(), VoxelSceneError> {
        let epoch = self
            .epochs
            .get_mut(&entity)
            .ok_or(VoxelSceneError::StaleStagingEpoch)?;
        let work = self
            .render
            .prepare_staging_epoch_work(epoch.id, &epoch.model)?;
        epoch.ready = false;
        epoch.preparing = Some(Background::new(move |cancel| work.run(cancel)));
        Ok(())
    }
}

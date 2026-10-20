//! Bounded CPU dispatch, explicitly driven by the host. Desired state contains
//! metadata only; a local immutable input is captured after snapshot admission.
//! Heap budgets cover requested layouts, not allocator overhead or process RSS.
//! Execution is delegated to the runtime-owned shared task scheduler.
//! Results retain their reservation until dropped or explicitly transferred.

use std::{
    collections::{HashMap, VecDeque},
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Arc, Weak,
        atomic::{AtomicUsize, Ordering},
        mpsc::{self, Receiver, TryRecvError},
    },
    time::Instant,
};

#[cfg(test)]
use std::thread;

use bootstarp_render::scene::RenderHandle;
use bootstarp_tasks::{TaskClass, TaskError, TaskExecutor, TaskHandle};

use super::{
    BuildCancellation, BuildConfig, CellBuildInput, CellBuildPlan, CellCoord, CellMesher,
    MeshArtifact, VoxelSceneError,
};

type TaskOrder = (u32, u64, [i32; 3], u8);
type PriorityOrder = (u64, std::cmp::Reverse<TaskOrder>);

#[derive(Clone, Copy, Debug)]
pub struct SchedulerLimits {
    pub desired_cells: usize,
    pub queued: usize,
    pub in_flight: usize,
    pub snapshot_bytes: usize,
    pub scratch_bytes: usize,
    pub result_bytes: usize,
    pub result_slots: usize,
}

impl Default for SchedulerLimits {
    fn default() -> Self {
        Self {
            desired_cells: 4096,
            queued: 8,
            in_flight: 2,
            snapshot_bytes: 2 * CellBuildInput::local_retained_bytes(),
            scratch_bytes: 4 * 1024 * 1024,
            result_bytes: 64 * 1024 * 1024,
            result_slots: 4,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CellTaskKey {
    pub entity: RenderHandle,
    pub cell: CellCoord,
    pub lod: u8,
}

impl CellTaskKey {
    fn order(self) -> TaskOrder {
        (
            self.entity.slot,
            self.entity.generation,
            self.cell.0.to_array(),
            self.lod,
        )
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct BuildPriority {
    pub visible: bool,
    /// Finite bonus; waiting age eventually exceeds all priority bonuses.
    pub urgency: u8,
}

#[derive(Clone, Copy, Debug)]
pub struct CellDemand {
    pub key: CellTaskKey,
    pub revision: u64,
    pub config: BuildConfig,
    pub priority: BuildPriority,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BudgetKind {
    Metadata,
    Snapshot,
    Scratch,
    ResultBytes,
    ResultSlots,
    Queue,
    GlobalTasks,
    InFlight,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BudgetBlocked {
    pub kind: BudgetKind,
    pub required: usize,
    pub limit: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkerFailure {
    Cancelled,
    Panicked,
    Disconnected,
    SpawnFailed,
    InvalidInput,
    BuildFailed,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SchedulerStats {
    pub rejected_metadata: u64,
    pub desired_cells: usize,
    pub dispatched: u64,
    pub completed: u64,
    pub cancelled: u64,
    pub failures: u64,
    pub rejected_lifecycle: u64,
    pub build_nanoseconds: u128,
    pub queued: usize,
    pub in_flight: usize,
    pub dirty: usize,
    pub snapshot_bytes: usize,
    pub scratch_bytes: usize,
    pub result_bytes: usize,
    pub result_slots: usize,
}

#[derive(Default)]
struct ResultUsage {
    bytes: AtomicUsize,
    slots: AtomicUsize,
}

struct ResultCredit {
    usage: Arc<ResultUsage>,
    bytes: usize,
}

impl Drop for ResultCredit {
    fn drop(&mut self) {
        self.usage.bytes.fetch_sub(self.bytes, Ordering::AcqRel);
        self.usage.slots.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Borrow for receive/publication validation. Transfer only at the receiving
/// owner's explicit budget boundary; cloning an uncharged Arc is not exposed.
pub struct CompletedCell {
    pub job: u64,
    pub key: CellTaskKey,
    pub metrics: TaskBuildMetrics,
    artifact: Arc<MeshArtifact>,
    alive: Arc<()>,
    _credit: ResultCredit,
}

#[derive(Clone, Copy, Debug)]
pub struct TaskBuildMetrics {
    pub wait_ticks: u64,
    pub build_nanoseconds: u128,
    pub snapshot_bytes: usize,
    pub scratch_bytes: usize,
    pub reserved_result_bytes: usize,
    pub owned_result_bytes: usize,
}

impl CompletedCell {
    pub fn artifact(&self) -> &MeshArtifact {
        &self.artifact
    }

    /// Receiver now owns retention/accounting (e.g. D2.5 building/upload budget).
    /// This releases the scheduler reservation, not the actual geometry memory.
    pub fn transfer(self) -> Arc<MeshArtifact> {
        self.artifact
    }
}

struct DemandState {
    desired: CellDemand,
    since: u64,
    completed: Option<u64>,
    active: Option<u64>,
    held: Option<(u64, Weak<()>)>,
    blocked: Option<BudgetBlocked>,
    failure: Option<WorkerFailure>,
}

impl DemandState {
    fn dirty(&self) -> bool {
        self.completed
            .is_none_or(|revision| revision < self.desired.revision)
    }
    fn available(&self) -> bool {
        self.dirty() && self.active.is_none() && self.held.is_none()
    }
}

struct Work {
    input: CellBuildInput,
    plan: CellBuildPlan,
    cancellation: BuildCancellation,
    credit: ResultCredit,
    #[cfg(test)]
    panic_before_build: bool,
}

struct WorkerOutput {
    result: Result<Arc<MeshArtifact>, WorkerFailure>,
    credit: ResultCredit,
    elapsed: u128,
    #[cfg(test)]
    worker_thread: std::thread::ThreadId,
    #[cfg(test)]
    rayon_index: Option<usize>,
}

fn execute(work: Work) -> WorkerOutput {
    let started = Instant::now();
    let result = catch_unwind(AssertUnwindSafe(|| {
        #[cfg(test)]
        if work.panic_before_build {
            panic!("injected worker panic");
        }
        work.cancellation.check()?;
        CellMesher::default().build_bounded(&work.input, work.plan, &work.cancellation)
    }));
    let result = match result {
        Ok(Ok(artifact)) => Ok(Arc::new(artifact)),
        Ok(Err(VoxelSceneError::Cancelled)) => Err(WorkerFailure::Cancelled),
        Ok(Err(_)) => Err(WorkerFailure::BuildFailed),
        Err(_) => Err(WorkerFailure::Panicked),
    };
    WorkerOutput {
        result,
        credit: work.credit,
        elapsed: started.elapsed().as_nanos(),
        #[cfg(test)]
        worker_thread: thread::current().id(),
        #[cfg(test)]
        rayon_index: rayon::current_thread_index(),
    }
}

struct Flight {
    job: u64,
    key: CellTaskKey,
    revision: u64,
    wait_ticks: u64,
    config: BuildConfig,
    cancellation: BuildCancellation,
    plan: CellBuildPlan,
    receiver: Receiver<WorkerOutput>,
    manual: Option<Work>,
    task: Option<TaskHandle<()>>,
}

impl Flight {
    fn cancel(&self) {
        self.cancellation.cancel();
        if let Some(task) = &self.task { task.cancel(); }
    }
}

pub struct MeshScheduler {
    limits: SchedulerLimits,
    desired: HashMap<CellTaskKey, DemandState>,
    queue: Vec<CellTaskKey>,
    flights: Vec<Flight>,
    ready: VecDeque<CompletedCell>,
    usage: Arc<ResultUsage>,
    clock: u64,
    next_job: u64,
    totals: SchedulerStats,
    manual: bool,
    executor: TaskExecutor,
    #[cfg(test)]
    runtime: Option<bootstarp_tasks::TaskScheduler>,
}

impl MeshScheduler {
    pub fn new(limits: SchedulerLimits, executor: TaskExecutor) -> Self {
        CellMesher::initialize_shared_shapes();
        Self {
            limits,
            desired: HashMap::new(),
            queue: Vec::new(),
            flights: Vec::new(),
            ready: VecDeque::new(),
            usage: Arc::default(),
            clock: 0,
            next_job: 0,
            totals: SchedulerStats::default(),
            manual: false,
            executor,
            #[cfg(test)]
            runtime: None,
        }
    }

    pub fn limits(&self) -> SchedulerLimits {
        self.limits
    }

    pub fn in_flight_for(&self, entity: RenderHandle) -> bool {
        self.flights
            .iter()
            .any(|flight| flight.key.entity == entity)
    }

    pub fn set_limits(&mut self, limits: SchedulerLimits) {
        self.limits = limits;
        self.queue.truncate(limits.queued);
        for state in self.desired.values_mut() {
            state.blocked = None;
        }
    }

    fn permanently_blocked(&self, blocked: BudgetBlocked) -> bool {
        let limit = match blocked.kind {
            BudgetKind::Snapshot => self.limits.snapshot_bytes,
            BudgetKind::Scratch => self.limits.scratch_bytes,
            BudgetKind::ResultBytes => self.limits.result_bytes,
            _ => return false,
        };
        blocked.required > limit
    }

    /// Repeated edits replace metadata, never append work or retain snapshots.
    /// Same-configuration in-flight work is deliberately NOT cancelled by edits.
    pub fn desire(&mut self, demand: CellDemand) -> bool {
        if !self.desired.contains_key(&demand.key)
            && self.desired.len() >= self.limits.desired_cells
        {
            self.totals.rejected_metadata = self.totals.rejected_metadata.saturating_add(1);
            return false;
        }
        let state = self.desired.entry(demand.key).or_insert(DemandState {
            desired: demand,
            since: self.clock,
            completed: None,
            active: None,
            held: None,
            blocked: None,
            failure: None,
        });
        if state.desired.config == demand.config && demand.revision < state.desired.revision {
            return true;
        }
        if state.desired.config != demand.config {
            for flight in &self.flights {
                if flight.key == demand.key {
                    flight.cancel();
                }
            }
            state.completed = None;
            state.held = None;
        }
        if state.desired.revision != demand.revision || state.desired.config != demand.config {
            if !state.dirty() {
                state.since = self.clock;
            }
            state.blocked = None;
            state.failure = None;
        }
        state.desired = demand;
        true
    }

    pub fn remove_entity(&mut self, entity: RenderHandle) {
        self.desired.retain(|key, _| key.entity != entity);
        self.queue.retain(|key| key.entity != entity);
        self.ready.retain(|result| result.key.entity != entity);
        for flight in &self.flights {
            if flight.key.entity == entity {
                flight.cancel();
            }
        }
    }

    pub fn remove_cell(&mut self, key: CellTaskKey) {
        self.desired.remove(&key);
        self.queue.retain(|queued| *queued != key);
        self.ready.retain(|result| result.key != key);
        for flight in &self.flights {
            if flight.key == key {
                flight.cancel();
            }
        }
    }

    pub fn blocked(&self, key: CellTaskKey) -> Option<BudgetBlocked> {
        self.desired.get(&key).and_then(|state| state.blocked)
    }

    pub fn park_oversized(&mut self, key: CellTaskKey) -> Option<BudgetBlocked> {
        let state = self.desired.get(&key)?;
        let blocked = state.blocked?;
        if !state.available() || !self.permanently_blocked(blocked) {
            return None;
        }
        self.remove_cell(key);
        Some(blocked)
    }

    pub fn failure(&self, key: CellTaskKey) -> Option<WorkerFailure> {
        self.desired.get(&key).and_then(|state| state.failure)
    }

    pub fn update_priority(&mut self, key: CellTaskKey, priority: BuildPriority) {
        if let Some(state) = self.desired.get_mut(&key) {
            state.desired.priority = priority;
        }
    }

    fn priority(&self, key: CellTaskKey) -> PriorityOrder {
        let state = &self.desired[&key];
        let bonus = u64::from(state.desired.priority.visible) * 32
            + u64::from(state.desired.priority.urgency.min(31));
        (
            self.clock.saturating_sub(state.since).saturating_add(bonus),
            std::cmp::Reverse(key.order()),
        )
    }

    /// Capture must return a local input from the requested revision/config.
    /// Source World/model lifetime is owned by the caller, not this scheduler.
    pub fn tick(
        &mut self,
        capture: impl FnMut(CellDemand) -> Result<CellBuildInput, VoxelSceneError>,
    ) {
        self.tick_budgeted(usize::MAX, capture);
    }

    pub fn tick_budgeted(
        &mut self,
        dispatches: usize,
        mut capture: impl FnMut(CellDemand) -> Result<CellBuildInput, VoxelSceneError>,
    ) {
        self.clock = self.clock.saturating_add(1);
        self.poll();
        for state in self.desired.values_mut() {
            if state
                .held
                .as_ref()
                .is_some_and(|(_, alive)| alive.upgrade().is_none())
            {
                state.held = None;
            }
        }
        self.queue.clear();
        while self.queue.len() < self.limits.queued {
            let next = self
                .desired
                .iter()
                .filter(|(key, state)| state.available() && !self.queue.contains(key))
                .filter(|(_, state)| {
                    !state
                        .blocked
                        .is_some_and(|blocked| self.permanently_blocked(blocked))
                })
                .map(|(&key, _)| key)
                .max_by_key(|key| self.priority(*key));
            let Some(key) = next else {
                break;
            };
            self.queue.push(key);
        }
        let mut index = 0;
        let started = self.totals.dispatched;
        while index < self.queue.len()
            && self.flights.len() < self.limits.in_flight
            && self.totals.dispatched - started < dispatches as u64
        {
            let key = self.queue[index];
            if self.dispatch(key, &mut capture) {
                self.queue.remove(index);
            } else {
                index += 1;
            }
        }
        for (&key, state) in &mut self.desired {
            if state.available() && state.blocked.is_none() {
                state.blocked = Some(if self.queue.contains(&key) {
                    BudgetBlocked {
                        kind: BudgetKind::InFlight,
                        required: self.flights.len() + 1,
                        limit: self.limits.in_flight,
                    }
                } else {
                    BudgetBlocked {
                        kind: BudgetKind::Queue,
                        required: self.queue.len() + 1,
                        limit: self.limits.queued,
                    }
                });
            }
        }
    }

    fn block(&mut self, key: CellTaskKey, kind: BudgetKind, required: usize, limit: usize) -> bool {
        self.desired.get_mut(&key).unwrap().blocked = Some(BudgetBlocked {
            kind,
            required,
            limit,
        });
        false
    }

    fn fail(&mut self, key: CellTaskKey, failure: WorkerFailure) -> bool {
        let state = self.desired.get_mut(&key).unwrap();
        state.failure = Some(failure);
        state.since = self.clock;
        self.totals.failures += 1;
        false
    }

    fn dispatch(
        &mut self,
        key: CellTaskKey,
        capture: &mut impl FnMut(CellDemand) -> Result<CellBuildInput, VoxelSceneError>,
    ) -> bool {
        let snapshot = CellBuildInput::local_retained_bytes();
        let snapshots = self.flights.len() * snapshot;
        if snapshots + snapshot > self.limits.snapshot_bytes {
            return self.block(
                key,
                BudgetKind::Snapshot,
                snapshot,
                self.limits.snapshot_bytes.saturating_sub(snapshots),
            );
        }
        let slots = self.usage.slots.load(Ordering::Acquire);
        if slots >= self.limits.result_slots {
            return self.block(
                key,
                BudgetKind::ResultSlots,
                slots + 1,
                self.limits.result_slots,
            );
        }
        let demand = self.desired[&key].desired;
        let input = match capture(demand) {
            Ok(input)
                if input.is_local()
                    && input.dependencies().entity == key.entity
                    && input.dependencies().center.cell == key.cell
                    && input.dependencies().center.revision == demand.revision
                    && input.dependencies().config == demand.config
                    && key.lod == demand.config.lod =>
            {
                input
            }
            _ => {
                return self.fail(key, WorkerFailure::InvalidInput);
            }
        };
        let plan = match CellBuildPlan::for_input(&input) {
            Ok(plan) => plan,
            Err(_) => {
                return self.fail(key, WorkerFailure::InvalidInput);
            }
        };
        let scratch = self
            .flights
            .iter()
            .map(|flight| flight.plan.scratch_bytes)
            .sum::<usize>();
        if scratch + plan.scratch_bytes > self.limits.scratch_bytes {
            return self.block(
                key,
                BudgetKind::Scratch,
                plan.scratch_bytes,
                self.limits.scratch_bytes.saturating_sub(scratch),
            );
        }
        let results = self.usage.bytes.load(Ordering::Acquire);
        if results + plan.result_bytes > self.limits.result_bytes {
            return self.block(
                key,
                BudgetKind::ResultBytes,
                plan.result_bytes,
                self.limits.result_bytes.saturating_sub(results),
            );
        }
        self.usage
            .bytes
            .fetch_add(plan.result_bytes, Ordering::AcqRel);
        self.usage.slots.fetch_add(1, Ordering::AcqRel);
        let credit = ResultCredit {
            usage: self.usage.clone(),
            bytes: plan.result_bytes,
        };
        let cancellation = BuildCancellation::default();
        let work = Work {
            input,
            plan,
            cancellation: cancellation.clone(),
            credit,
            #[cfg(test)]
            panic_before_build: false,
        };
        let (sender, receiver) = mpsc::sync_channel(1);
        let (manual, task) = if self.manual {
            (Some(work), None)
        } else {
            match self.executor.submit(TaskClass::Background, move |_| {
                let _ = sender.send(execute(work));
            }) {
                Ok(task) => (None, Some(task)),
                Err(TaskError::Capacity { required, limit }) => {
                    return self.block(key, BudgetKind::GlobalTasks, required, limit);
                }
                Err(_) => return self.fail(key, WorkerFailure::SpawnFailed),
            }
        };
        self.next_job = self
            .next_job
            .checked_add(1)
            .expect("mesh job identity exhausted");
        let state = self.desired.get_mut(&key).unwrap();
        state.active = Some(self.next_job);
        state.blocked = None;
        state.failure = None;
        self.flights.push(Flight {
            job: self.next_job,
            key,
            revision: demand.revision,
            wait_ticks: self.clock.saturating_sub(state.since),
            config: demand.config,
            cancellation,
            plan,
            receiver,
            manual,
            task,
        });
        self.totals.dispatched += 1;
        true
    }

    pub fn poll(&mut self) {
        let mut index = 0;
        while index < self.flights.len() {
            if self.flights[index].manual.is_some() {
                index += 1;
                continue;
            }
            let output = match self.flights[index].receiver.try_recv() {
                Ok(output) => Some(output),
                Err(TryRecvError::Empty) => {
                    index += 1;
                    continue;
                }
                Err(TryRecvError::Disconnected) => None,
            };
            let flight = self.flights.swap_remove(index);
            let Some(state) = self.desired.get_mut(&flight.key) else {
                self.totals.rejected_lifecycle += 1;
                continue;
            };
            if state.active != Some(flight.job) {
                self.totals.rejected_lifecycle += 1;
                continue;
            }
            state.active = None;
            let Some(output) = output else {
                state.failure = Some(WorkerFailure::Disconnected);
                state.since = self.clock;
                self.totals.failures += 1;
                continue;
            };
            self.totals.build_nanoseconds += output.elapsed;
            match output.result {
                Ok(artifact)
                    if state.desired.config == flight.config
                        && artifact.identity().revision == flight.revision =>
                {
                    let alive = Arc::new(());
                    state.held = Some((flight.job, Arc::downgrade(&alive)));
                    self.ready.push_back(CompletedCell {
                        job: flight.job,
                        key: flight.key,
                        metrics: TaskBuildMetrics {
                            wait_ticks: flight.wait_ticks,
                            build_nanoseconds: output.elapsed,
                            snapshot_bytes: CellBuildInput::local_retained_bytes(),
                            scratch_bytes: flight.plan.scratch_bytes,
                            reserved_result_bytes: flight.plan.result_bytes,
                            owned_result_bytes: artifact.memory().owned_capacity_bytes
                                + 2 * size_of::<usize>(),
                        },
                        artifact,
                        alive,
                        _credit: output.credit,
                    });
                    self.totals.completed += 1;
                }
                Ok(_) => {
                    self.totals.rejected_lifecycle += 1;
                }
                Err(failure) => {
                    state.failure = Some(failure);
                    state.since = self.clock;
                    if failure == WorkerFailure::Cancelled {
                        self.totals.cancelled += 1;
                    } else {
                        self.totals.failures += 1;
                    }
                }
            }
        }
    }

    /// Receive validation checks lifecycle/configuration, intentionally not latest
    /// revision equality. D2.5 must also validate compatibility before publication.
    pub fn take_ready(&mut self) -> Option<CompletedCell> {
        while let Some(result) = self.ready.pop_front() {
            if self
                .desired
                .get(&result.key)
                .is_some_and(|state| state.desired.config == result.artifact.identity().config)
            {
                return Some(result);
            }
            self.totals.rejected_lifecycle += 1;
        }
        None
    }

    /// Acknowledge only after the receiver accepts ownership/publication. A lagged
    /// compatible result advances monotonically while newer desired state stays dirty.
    pub fn acknowledge(&mut self, result: &CompletedCell) -> bool {
        let Some(state) = self.desired.get_mut(&result.key) else {
            return false;
        };
        if state.desired.config != result.artifact.identity().config
            || !state.held.as_ref().is_some_and(|(job, alive)| {
                *job == result.job
                    && alive
                        .upgrade()
                        .is_some_and(|alive| Arc::ptr_eq(&alive, &result.alive))
            })
        {
            return false;
        }
        state.completed = Some(
            state
                .completed
                .unwrap_or(0)
                .max(result.artifact.identity().revision),
        );
        state.held = None;
        state.blocked = None;
        state.since = self.clock;
        true
    }

    pub fn stats(&self) -> SchedulerStats {
        SchedulerStats {
            desired_cells: self.desired.len(),
            queued: self.queue.len(),
            in_flight: self.flights.len(),
            dirty: self.desired.values().filter(|state| state.dirty()).count(),
            snapshot_bytes: self.flights.len() * CellBuildInput::local_retained_bytes(),
            scratch_bytes: self
                .flights
                .iter()
                .map(|flight| flight.plan.scratch_bytes)
                .sum(),
            result_bytes: self.usage.bytes.load(Ordering::Acquire),
            result_slots: self.usage.slots.load(Ordering::Acquire),
            ..self.totals
        }
    }
}

impl Drop for MeshScheduler {
    fn drop(&mut self) {
        for flight in &self.flights {
            flight.cancel();
        }
        for flight in &mut self.flights {
            if let Some(task) = flight.task.take() {
                let _ = task.wait();
            }
            if flight.manual.is_none() {
                let _ = flight.receiver.recv();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::CellInputBatch;
    use super::*;
    use glam::IVec3;
    use voxel::{Symbol, VoxelModel};

    fn fixture() -> (VoxelModel, CellDemand) {
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        edit.set(IVec3::splat(5), Symbol::new(2, 1)).unwrap();
        edit.publish();
        let demand = CellDemand {
            key: CellTaskKey {
                entity: RenderHandle {
                    slot: 0,
                    generation: 1,
                },
                cell: CellCoord(IVec3::ZERO),
                lod: 0,
            },
            revision: model.version(),
            config: BuildConfig::default(),
            priority: BuildPriority::default(),
        };
        (model, demand)
    }

    #[test]
    fn reverse_completion_and_same_generation_resubscription_are_safe() {
        let (model, demand) = fixture();
        let other = CellDemand {
            key: CellTaskKey {
                cell: CellCoord(IVec3::X),
                ..demand.key
            },
            ..demand
        };
        let mut scheduler = manual(SchedulerLimits::default());
        scheduler.desire(demand);
        scheduler.desire(other);
        scheduler.tick(|demand| capture(&model, demand));
        assert_eq!(scheduler.stats().in_flight, 2);
        finish(&mut scheduler, 1);
        let empty = scheduler.take_ready().unwrap();
        assert_eq!(empty.key, other.key);
        assert!(empty.artifact().is_empty());
        assert!(scheduler.acknowledge(&empty));
        drop(empty);
        finish(&mut scheduler, 0);
        let result = scheduler.take_ready().unwrap();
        assert!(scheduler.acknowledge(&result));
        drop(result);
        assert_eq!(scheduler.stats().dirty, 0);
        scheduler.desire(CellDemand {
            revision: demand.revision + 1,
            ..demand
        });
        let mut newer = model;
        let mut edit = newer.begin_edit();
        edit.set(IVec3::splat(5), Symbol::AIR).unwrap();
        edit.publish();
        scheduler.tick(|demand| capture(&newer, demand));
        scheduler.remove_entity(demand.key.entity);
        scheduler.desire(CellDemand {
            revision: newer.version(),
            ..demand
        });
        finish(&mut scheduler, 0);
        assert!(scheduler.take_ready().is_none());
        assert_eq!(scheduler.stats().dirty, 1);
        scheduler.tick(|demand| capture(&newer, demand));
        finish(&mut scheduler, 0);
        let empty = scheduler.take_ready().unwrap();
        assert!(empty.artifact().is_empty());
        assert!(scheduler.acknowledge(&empty));
        assert_eq!(scheduler.stats().dirty, 0);
    }

    fn capture(model: &VoxelModel, demand: CellDemand) -> Result<CellBuildInput, VoxelSceneError> {
        Ok(
            CellInputBatch::capture(demand.key.entity, model, None, &[], demand.config)?
                .input(demand.key.cell)
                .into_local(),
        )
    }

    fn manual(limits: SchedulerLimits) -> MeshScheduler {
        let mut scheduler = scheduler(limits);
        scheduler.manual = true;
        scheduler
    }

    fn scheduler(limits: SchedulerLimits) -> MeshScheduler {
        let runtime = bootstarp_tasks::TaskScheduler::new(bootstarp_tasks::TaskLimits {
            workers: 3, background_workers: 2, outstanding: 64, background_outstanding: 32,
        }).unwrap();
        let mut scheduler = MeshScheduler::new(limits, runtime.executor());
        scheduler.runtime = Some(runtime);
        scheduler
    }

    fn finish(scheduler: &mut MeshScheduler, index: usize) {
        let flight = &mut scheduler.flights[index];
        let output = execute(flight.manual.take().unwrap());
        let (sender, receiver) = mpsc::sync_channel(1);
        sender.send(output).ok().unwrap();
        flight.receiver = receiver;
        scheduler.poll();
    }

    #[test]
    fn metadata_admission_preserves_existing_dirty_and_retries_new_keys() {
        let (_, demand) = fixture();
        let other = CellDemand {
            key: CellTaskKey {
                cell: CellCoord(IVec3::X),
                ..demand.key
            },
            ..demand
        };
        let mut scheduler = manual(SchedulerLimits {
            desired_cells: 1,
            ..Default::default()
        });
        assert!(scheduler.desire(demand));
        assert!(!scheduler.desire(other));
        assert_eq!(scheduler.stats().desired_cells, 1);
        assert_eq!(scheduler.stats().dirty, 1);
        assert_eq!(scheduler.stats().rejected_metadata, 1);
        scheduler.set_limits(SchedulerLimits {
            desired_cells: 0,
            ..Default::default()
        });
        assert!(scheduler.desire(CellDemand {
            revision: 9,
            ..demand
        }));
        assert_eq!(scheduler.desired[&demand.key].desired.revision, 9);
        assert!(!scheduler.desire(other));
        scheduler.remove_cell(demand.key);
        scheduler.set_limits(SchedulerLimits {
            desired_cells: 1,
            ..Default::default()
        });
        assert!(scheduler.desire(other));
        assert_eq!(scheduler.stats().dirty, 1);
    }

    #[test]
    fn failing_capture_does_not_starve_valid_work() {
        let (model, demand) = fixture();
        let valid = CellDemand {
            key: CellTaskKey {
                entity: RenderHandle {
                    slot: 1,
                    ..demand.key.entity
                },
                ..demand.key
            },
            ..demand
        };
        let mut scheduler = manual(SchedulerLimits {
            queued: 1,
            in_flight: 1,
            result_slots: 1,
            ..Default::default()
        });
        scheduler.desire(demand);
        scheduler.desire(valid);
        for _ in 0..4 {
            scheduler.tick(|requested| {
                if requested.key == demand.key {
                    Err(VoxelSceneError::InvalidArtifact)
                } else {
                    capture(&model, requested)
                }
            });
            if scheduler.stats().in_flight != 0 {
                finish(&mut scheduler, 0);
                let result = scheduler.take_ready().unwrap();
                assert_eq!(result.key, valid.key);
                assert!(scheduler.acknowledge(&result));
                drop(result);
                assert_eq!(scheduler.stats().dirty, 1);
                assert_eq!(scheduler.stats().snapshot_bytes, 0);
                assert_eq!(scheduler.stats().scratch_bytes, 0);
                assert_eq!(scheduler.stats().result_bytes, 0);
                return;
            }
        }
        panic!("failing capture monopolized the single queue slot");
    }

    #[test]
    fn bounded_build_plan_covers_actual_capacities_and_cancels() {
        let (model, demand) = fixture();
        let input = capture(&model, demand).unwrap();
        let plan = CellBuildPlan::for_input(&input).unwrap();
        let mut worker = CellMesher::default();
        let result = worker
            .build_bounded(&input, plan, &BuildCancellation::default())
            .unwrap();
        assert!(worker.scratch_memory().owned_capacity_bytes <= plan.scratch_bytes);
        assert!(result.memory().owned_capacity_bytes + 2 * size_of::<usize>() <= plan.result_bytes);
        let cancellation = BuildCancellation::default();
        cancellation.cancel();
        assert!(matches!(
            worker.build_bounded(&input, plan, &cancellation),
            Err(VoxelSceneError::Cancelled)
        ));
    }

    #[test]
    fn tiny_queue_result_lease_backpressure_and_convergence() {
        let (model, demand) = fixture();
        let mut scheduler = manual(SchedulerLimits {
            queued: 1,
            in_flight: 2,
            result_slots: 1,
            ..Default::default()
        });
        for slot in 0..5 {
            scheduler.desire(CellDemand {
                key: CellTaskKey {
                    entity: RenderHandle {
                        slot,
                        ..demand.key.entity
                    },
                    ..demand.key
                },
                ..demand
            });
        }
        let mut completed = 0;
        while scheduler.stats().dirty != 0 {
            scheduler.tick(|demand| capture(&model, demand));
            assert!(scheduler.stats().queued <= 1);
            assert_eq!(scheduler.stats().in_flight, 1);
            finish(&mut scheduler, 0);
            let result = scheduler.take_ready().unwrap();
            scheduler.tick(|demand| capture(&model, demand));
            assert_eq!(scheduler.stats().in_flight, 0);
            assert_eq!(scheduler.stats().result_slots, 1);
            assert!(scheduler.acknowledge(&result));
            drop(result);
            completed += 1;
        }
        assert_eq!(completed, 5);
        assert_eq!(scheduler.stats().result_bytes, 0);
    }

    #[test]
    fn oversize_task_remains_dirty_and_resumes_after_budget_change() {
        let (model, demand) = fixture();
        for kind in [
            BudgetKind::Snapshot,
            BudgetKind::Scratch,
            BudgetKind::ResultBytes,
            BudgetKind::Queue,
            BudgetKind::InFlight,
            BudgetKind::ResultSlots,
        ] {
            let mut limits = SchedulerLimits::default();
            match kind {
                BudgetKind::Metadata | BudgetKind::GlobalTasks => unreachable!("admission is tested separately"),
                BudgetKind::Snapshot => limits.snapshot_bytes = 1,
                BudgetKind::Scratch => limits.scratch_bytes = 1,
                BudgetKind::ResultBytes => limits.result_bytes = 1,
                BudgetKind::Queue => limits.queued = 0,
                BudgetKind::InFlight => limits.in_flight = 0,
                BudgetKind::ResultSlots => limits.result_slots = 0,
            }
            let mut scheduler = manual(limits);
            scheduler.desire(demand);
            let mut captures = 0;
            scheduler.tick(|demand| {
                captures += 1;
                capture(&model, demand)
            });
            if !matches!(kind, BudgetKind::Scratch | BudgetKind::ResultBytes) {
                assert_eq!(captures, 0, "{kind:?} must block before input capture");
            }
            assert_eq!(scheduler.blocked(demand.key).unwrap().kind, kind);
            assert_eq!(scheduler.stats().dirty, 1);
            assert_eq!(scheduler.stats().in_flight, 0);
            assert_eq!(scheduler.stats().snapshot_bytes, 0);
            assert_eq!(scheduler.stats().scratch_bytes, 0);
            assert_eq!(scheduler.stats().result_bytes, 0);
            assert_eq!(scheduler.stats().result_slots, 0);
            scheduler.set_limits(SchedulerLimits::default());
            scheduler.tick(|demand| capture(&model, demand));
            finish(&mut scheduler, 0);
            let result = scheduler.take_ready().unwrap();
            assert!(scheduler.acknowledge(&result));
            drop(result);
            assert_eq!(scheduler.stats().dirty, 0);
        }
    }

    #[test]
    fn continuous_edits_keep_lagged_results_and_eventually_converge() {
        let (mut model, mut demand) = fixture();
        let mut scheduler = manual(SchedulerLimits::default());
        let mut revisions = Vec::new();
        for iteration in 0..8 {
            demand.revision = model.version();
            scheduler.desire(demand);
            scheduler.tick(|demand| capture(&model, demand));
            let mut edit = model.begin_edit();
            edit.set(IVec3::splat(6), Symbol::new(1, iteration + 2))
                .unwrap();
            edit.publish();
            demand.revision = model.version();
            scheduler.desire(demand);
            finish(&mut scheduler, 0);
            let result = scheduler.take_ready().unwrap();
            revisions.push(result.artifact().identity().revision);
            assert!(scheduler.acknowledge(&result));
            drop(result);
            assert_eq!(scheduler.stats().dirty, 1);
        }
        assert!(revisions.windows(2).all(|pair| pair[0] < pair[1]));
        scheduler.tick(|demand| capture(&model, demand));
        finish(&mut scheduler, 0);
        let result = scheduler.take_ready().unwrap();
        assert_eq!(result.artifact().identity().revision, model.version());
        assert!(scheduler.acknowledge(&result));
        assert_eq!(scheduler.stats().dirty, 0);
    }

    #[test]
    fn invisible_work_progresses_under_continuous_visible_load() {
        let (model, demand) = fixture();
        let mut scheduler = manual(SchedulerLimits {
            queued: 1,
            in_flight: 1,
            result_slots: 1,
            ..Default::default()
        });
        scheduler.desire(demand);
        let mut invisible_completed = None;
        for tick in 0..100 {
            let visible = CellDemand {
                key: CellTaskKey {
                    entity: RenderHandle {
                        slot: tick + 1,
                        ..demand.key.entity
                    },
                    ..demand.key
                },
                priority: BuildPriority {
                    visible: true,
                    urgency: 255,
                },
                ..demand
            };
            scheduler.desire(visible);
            scheduler.tick(|demand| capture(&model, demand));
            finish(&mut scheduler, 0);
            let result = scheduler.take_ready().unwrap();
            if result.key == demand.key {
                invisible_completed = Some(tick);
            }
            assert!(scheduler.acknowledge(&result));
            drop(result);
            if invisible_completed.is_some() {
                break;
            }
        }
        assert!(invisible_completed.is_some_and(|tick| tick <= 64));
    }

    #[test]
    fn deletion_reuse_config_and_dropped_result_do_not_lose_dirty_state() {
        let (model, demand) = fixture();
        let mut scheduler = manual(SchedulerLimits::default());
        scheduler.desire(demand);
        scheduler.tick(|demand| capture(&model, demand));
        scheduler.remove_entity(demand.key.entity);
        let replacement = CellDemand {
            key: CellTaskKey {
                entity: RenderHandle {
                    generation: 2,
                    ..demand.key.entity
                },
                ..demand.key
            },
            ..demand
        };
        scheduler.desire(replacement);
        finish(&mut scheduler, 0);
        assert!(scheduler.take_ready().is_none());
        scheduler.tick(|demand| capture(&model, demand));
        finish(&mut scheduler, 0);
        drop(scheduler.take_ready().unwrap());
        scheduler.tick(|demand| capture(&model, demand));
        assert_eq!(scheduler.stats().in_flight, 1);
        finish(&mut scheduler, 0);
        let old = scheduler.take_ready().unwrap();
        scheduler.desire(CellDemand {
            config: BuildConfig {
                revision: 1,
                ..Default::default()
            },
            ..replacement
        });
        assert!(!scheduler.acknowledge(&old));
        drop(old);
        assert_eq!(scheduler.stats().dirty, 1);
    }

    #[test]
    fn temporary_byte_pressure_retries_after_credit_release() {
        let (model, demand) = fixture();
        let plan = CellBuildPlan::for_input(&capture(&model, demand).unwrap()).unwrap();
        for kind in [
            BudgetKind::Snapshot,
            BudgetKind::Scratch,
            BudgetKind::ResultBytes,
        ] {
            let mut limits = SchedulerLimits {
                queued: 2,
                in_flight: 2,
                ..Default::default()
            };
            match kind {
                BudgetKind::Snapshot => {
                    limits.snapshot_bytes = CellBuildInput::local_retained_bytes()
                }
                BudgetKind::Scratch => limits.scratch_bytes = plan.scratch_bytes,
                _ => limits.result_bytes = plan.result_bytes,
            }
            let mut scheduler = manual(limits);
            scheduler.desire(demand);
            scheduler.desire(CellDemand {
                key: CellTaskKey {
                    cell: CellCoord(IVec3::X),
                    ..demand.key
                },
                ..demand
            });
            scheduler.tick(|demand| capture(&model, demand));
            assert_eq!(scheduler.stats().in_flight, 1);
            finish(&mut scheduler, 0);
            let result = scheduler.take_ready().unwrap();
            assert!(scheduler.acknowledge(&result));
            drop(result);
            scheduler.tick(|demand| capture(&model, demand));
            assert_eq!(scheduler.stats().in_flight, 1, "{kind:?}");
        }
    }

    #[test]
    fn shared_rayon_workers_execute_batches_without_host_polling() {
        let (model, demand) = fixture();
        let mut scheduler = scheduler(SchedulerLimits {
            in_flight: 1,
            ..Default::default()
        });
        assert_eq!(scheduler.executor.stats().workers, 3);
        for coordinate in 0..3 {
            let demand = CellDemand {
                key: CellTaskKey { cell: CellCoord(IVec3::X * coordinate), ..demand.key },
                ..demand
            };
            scheduler.desire(demand);
            scheduler.tick(|demand| capture(&model, demand));
            let output = scheduler.flights[0].receiver
                .recv_timeout(std::time::Duration::from_secs(20)).unwrap();
            assert!(output.result.is_ok());
            assert!(output.rayon_index.is_some_and(|index| index < 3));
            assert_ne!(output.worker_thread, thread::current().id());
            let (sender, receiver) = mpsc::sync_channel(1);
            sender.send(output).ok().unwrap();
            scheduler.flights[0].receiver = receiver;
            scheduler.poll();
            let result = scheduler.take_ready().unwrap();
            assert!(scheduler.acknowledge(&result));
            drop(result);
            assert_eq!(scheduler.stats().in_flight, 0);
            assert_eq!(scheduler.executor.stats().workers, 3);
        }
        assert_eq!(scheduler.stats().completed, 3);
        assert_eq!(scheduler.stats().result_bytes, 0);
    }

    #[test]
    fn dropping_rayon_scheduler_cancels_and_releases_inflight_credit() {
        let (model, demand) = fixture();
        let mut scheduler = scheduler(SchedulerLimits::default());
        scheduler.desire(demand);
        scheduler.tick(|demand| capture(&model, demand));
        let usage = scheduler.usage.clone();
        assert_eq!(usage.slots.load(Ordering::Acquire), 1);
        drop(scheduler);
        assert_eq!(usage.slots.load(Ordering::Acquire), 0);
        assert_eq!(usage.bytes.load(Ordering::Acquire), 0);
    }

    #[test]
    fn global_capacity_and_paused_queue_preserve_mesh_lifecycle() {
        let runtime = bootstarp_tasks::TaskScheduler::new(bootstarp_tasks::TaskLimits {
            workers: 1, background_workers: 0, outstanding: 2, background_outstanding: 1,
        }).unwrap();
        let tasks = runtime.executor();
        let blocker = tasks.submit(TaskClass::Background, |_| ()).unwrap();
        let (model, demand) = fixture();
        let mut scheduler = MeshScheduler::new(SchedulerLimits::default(), tasks.clone());
        let usage = scheduler.usage.clone();
        scheduler.desire(demand);
        scheduler.tick(|demand| capture(&model, demand));
        let blocked = scheduler.blocked(demand.key).unwrap();
        assert_eq!(blocked.kind, BudgetKind::GlobalTasks);
        assert_eq!((blocked.required, blocked.limit), (2, 1));
        assert_eq!(scheduler.stats().dirty, 1);
        assert_eq!(usage.slots.load(Ordering::Acquire), 0);
        blocker.cancel();
        assert_eq!(blocker.wait(), Err(TaskError::Cancelled));
        scheduler.tick(|demand| capture(&model, demand));
        assert_eq!(scheduler.stats().in_flight, 1);
        drop(scheduler);
        assert_eq!(usage.slots.load(Ordering::Acquire), 0);
        assert_eq!(tasks.stats().outstanding, 0);
        assert_eq!(tasks.stats().queued, 0);
        assert_eq!(tasks.submit(TaskClass::Logic, |_| 42).unwrap().wait().unwrap(), 42);
    }

    #[test]
    fn real_worker_completes_and_releases_reservations() {
        let (model, demand) = fixture();
        let mut scheduler = scheduler(SchedulerLimits::default());
        scheduler.desire(demand);
        scheduler.tick(|demand| capture(&model, demand));
        let deadline = Instant::now() + std::time::Duration::from_secs(20);
        let result = loop {
            scheduler.poll();
            if let Some(result) = scheduler.take_ready() {
                break result;
            }
            assert!(Instant::now() < deadline);
            thread::yield_now();
        };
        assert!(scheduler.acknowledge(&result));
        assert_eq!(scheduler.stats().snapshot_bytes, 0);
        assert_eq!(scheduler.stats().scratch_bytes, 0);
        assert!(scheduler.stats().result_bytes > 0);
        drop(result);
        assert_eq!(scheduler.stats().result_bytes, 0);
        assert_eq!(scheduler.stats().dirty, 0);
    }

    #[test]
    fn disconnected_and_panicked_workers_do_not_occupy_inflight_forever() {
        let (model, demand) = fixture();
        for failure in [WorkerFailure::Disconnected, WorkerFailure::Panicked] {
            let mut scheduler = manual(SchedulerLimits::default());
            scheduler.desire(demand);
            scheduler.tick(|demand| capture(&model, demand));
            let flight = &mut scheduler.flights[0];
            let mut work = flight.manual.take().unwrap();
            let (sender, receiver) = mpsc::sync_channel(1);
            flight.receiver = receiver;
            let task = scheduler.executor.submit(TaskClass::Background, move |_| {
                        if failure == WorkerFailure::Disconnected {
                            drop(work);
                            drop(sender);
                        } else {
                            work.panic_before_build = true;
                            let _ = sender.send(execute(work));
                        }
                        }).unwrap();
                    scheduler.flights[0].task = Some(task);
            let deadline = Instant::now() + std::time::Duration::from_secs(20);
            while scheduler.stats().in_flight != 0 {
                scheduler.poll();
                assert!(Instant::now() < deadline);
                thread::yield_now();
            }
            assert_eq!(scheduler.failure(demand.key), Some(failure));
            assert_eq!(scheduler.stats().in_flight, 0);
            assert_eq!(scheduler.stats().snapshot_bytes, 0);
            assert_eq!(scheduler.stats().scratch_bytes, 0);
            assert_eq!(scheduler.stats().result_bytes, 0);
            assert_eq!(scheduler.stats().result_slots, 0);
            assert_eq!(scheduler.stats().dirty, 1);
            scheduler.tick(|demand| capture(&model, demand));
            assert_eq!(scheduler.stats().in_flight, 1);
        }
    }

    #[test]
    fn cancellation_is_observed_after_sampling_started_and_inside_sort() {
        let (model, demand) = fixture();
        let input = capture(&model, demand).unwrap();
        let plan = CellBuildPlan::for_input(&input).unwrap();
        let mut worker = CellMesher::default();
        let cancellation = BuildCancellation::after_checks(1100);
        assert!(matches!(
            worker.build_bounded(&input, plan, &cancellation),
            Err(VoxelSceneError::Cancelled)
        ));
        assert!(worker.stats().sampled_symbols > 0);
        assert!(worker.stats().sampled_symbols < 38912);
        let mut values: Vec<_> = (0..4096).rev().collect();
        assert!(matches!(
            super::super::kernel::sort_controlled(
                &mut values,
                |value| *value,
                &BuildCancellation::after_checks(20)
            ),
            Err(VoxelSceneError::Cancelled)
        ));
    }

    #[test]
    fn dense_shape_output_stays_within_pre_admitted_layouts() {
        let (mut model, demand) = fixture();
        let mut edit = model.begin_edit();
        for depth in 0..32 {
            for row in 0..32 {
                for column in 0..32 {
                    let symbol = if (column + row + depth) % 2 == 0 {
                        Symbol::new(2, 2)
                    } else {
                        Symbol::AIR
                    };
                    edit.set(IVec3::new(column, row, depth), symbol).unwrap();
                }
            }
        }
        edit.publish();
        let input = capture(&model, demand).unwrap();
        let plan = CellBuildPlan::for_input(&input).unwrap();
        let mut worker = CellMesher::default();
        let result = worker
            .build_bounded(&input, plan, &BuildCancellation::default())
            .unwrap();
        assert!(result.template.indices.len() > 100_000);
        assert!(result.rects.capacity() <= plan.rectangles);
        assert!(result.template.vertices.capacity() <= plan.triangles * 3);
        assert!(result.template.indices.capacity() <= plan.triangles * 3);
        assert!(result.memory().owned_capacity_bytes + 2 * size_of::<usize>() <= plan.result_bytes);
        assert!(worker.scratch_memory().owned_capacity_bytes <= plan.scratch_bytes);
        println!(
            "D2.4 dense plan={plan:?} actual_result={} actual_scratch={}",
            result.memory().owned_capacity_bytes,
            worker.scratch_memory().owned_capacity_bytes
        );
    }
}

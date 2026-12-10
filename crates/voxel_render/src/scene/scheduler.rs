//! Autonomous bounded cell preparation/build scheduling on the shared runtime.
//! Host admission freezes seven block leases; only worker stages sample symbols.
//! Budgets bound requested heap layouts, not allocator overhead or process RSS.
//! Running builds reserve their plan; completed results retain only their actual
//! requested layout until drop/explicit ownership transfer. Slots survive reception.

use super::{
    BoundarySamples, BuildCancellation, BuildConfig, CellBuildInput, CellBuildPlan, CellCoord,
    CellMesher, MeshArtifact, VoxelSceneError,
};
use bootstarp_render::scene::RenderHandle;
use bootstarp_tasks::{
    CapacityWake, TaskClass, TaskError, TaskExecutor, TaskHandle, WeakTaskExecutor,
};
use std::{
    collections::{HashMap, VecDeque},
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

type TaskOrder = (u32, u64, [i32; 3], u8);
type PriorityOrder = (u64, std::cmp::Reverse<TaskOrder>);

#[derive(Clone, Copy, Debug)]
pub struct SchedulerLimits {
    pub desired_cells: usize,
    pub queued: usize,
    /// Running stage limit; usize::MAX follows runtime background_workers.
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
            // Capacity, not a per-frame quota: two typical 16–32-cell host
            // batches can progress between 60 Hz result drains. These bounded
            // metadata/result windows do not scale with worker count; runtime
            // workers still limit running stages, and byte budgets may bind first.
            queued: 64,
            in_flight: usize::MAX,
            snapshot_bytes: 16 * 1024 * 1024,
            scratch_bytes: 4 * 1024 * 1024,
            result_bytes: 64 * 1024 * 1024,
            result_slots: 64,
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
    pub preparation_nanoseconds: u128,
    pub queue_wait_nanoseconds: u128,
    pub admitted: u64,
    pub worker_replenishments: u64,
    pub source_high_water_bytes: usize,
    pub prepared_high_water: usize,
    pub prepared_high_water_bytes: usize,
    pub prepared_bytes: usize,
    pub result_high_water_bytes: usize,
    pub snapshot_high_water_bytes: usize,
    pub scratch_high_water_bytes: usize,
    pub prepared: usize,
    pub source_bytes: usize,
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
    owner: Weak<Shared>,
    bytes: usize,
}
impl ResultCredit {
    /// Called only after the worker and all its temporary heap have finished.
    /// The kernel enforces the plan before allocation; this is a consistency
    /// check, not post-allocation admission. Never enlarge a reservation here.
    fn shrink_to(&mut self, owned_bytes: usize) -> Result<(), WorkerFailure> {
        if owned_bytes > self.bytes {
            return Err(WorkerFailure::BuildFailed);
        }
        let unused = self.bytes - owned_bytes;
        self.bytes = owned_bytes;
        if unused != 0 {
            self.usage.bytes.fetch_sub(unused, Ordering::AcqRel);
            if let Some(owner) = self.owner.upgrade() {
                owner.notify();
            }
        }
        Ok(())
    }
}
impl Drop for ResultCredit {
    fn drop(&mut self) {
        self.usage.bytes.fetch_sub(self.bytes, Ordering::AcqRel);
        self.usage.slots.fetch_sub(1, Ordering::AcqRel);
        if let Some(owner) = self.owner.upgrade() {
            owner.notify();
        }
    }
}

/// Borrow for lifecycle validation, then transfer at the receiver's budget boundary.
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
    pub queue_wait_nanoseconds: u128,
    pub preparation_nanoseconds: u128,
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
    /// Releases scheduler credit; the receiving owner now accounts the Arc.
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
struct Admission {
    job: u64,
    demand: CellDemand,
    input: CellBuildInput,
    cancellation: BuildCancellation,
    source_bytes: usize,
    admitted: Instant,
    wait_ticks: u64,
    #[cfg(test)]
    fault: Option<WorkerFailure>,
}
struct Prepared {
    boundary: BoundarySamples,
    admission: Admission,
    plan: CellBuildPlan,
    preparation_nanoseconds: u128,
    queue_wait_nanoseconds: u128,
    prepared_at: Instant,
}
// Keep the admitted inline result layout; boxing would introduce unaccounted allocations.
#[allow(clippy::large_enum_variant)]
enum StageOutput {
    Prepared {
        boundary: BoundarySamples,
        input: CellBuildInput,
        plan: CellBuildPlan,
        elapsed: u128,
        wait: u128,
        finished: Instant,
    },
    Failed {
        error: WorkerFailure,
        elapsed: u128,
        wait: u128,
    },
    Built {
        artifact: Arc<MeshArtifact>,
        elapsed: u128,
        wait: u128,
    },
}
enum Stage {
    Prepare {
        local_extra: usize,
        workspace: usize,
    },
    Build {
        plan: CellBuildPlan,
        preparation: u128,
        wait: u128,
        credit: ResultCredit,
    },
}
struct Flight {
    admission: Admission,
    stage: Stage,
    task: TaskHandle<Result<StageOutput, WorkerFailure>>,
}
struct Core {
    limits: SchedulerLimits,
    desired: HashMap<CellTaskKey, DemandState>,
    queue: VecDeque<Admission>,
    prepared: VecDeque<Prepared>,
    flights: Vec<Flight>,
    ready: VecDeque<CompletedCell>,
    usage: Arc<ResultUsage>,
    clock: u64,
    next_job: u64,
    snapshot_bytes: usize,
    source_bytes: usize,
    scratch_bytes: usize,
    totals: SchedulerStats,
    closed: bool,
}
struct Shared {
    core: Mutex<Core>,
    executor: WeakTaskExecutor,
    wake: Mutex<Option<CapacityWake>>,
}
fn failure(error: VoxelSceneError) -> WorkerFailure {
    if matches!(error, VoxelSceneError::Cancelled) {
        WorkerFailure::Cancelled
    } else {
        WorkerFailure::BuildFailed
    }
}
fn guarded(
    work: impl FnOnce() -> Result<StageOutput, WorkerFailure>,
) -> Result<StageOutput, WorkerFailure> {
    catch_unwind(AssertUnwindSafe(work)).unwrap_or(Err(WorkerFailure::Panicked))
}
fn measured(
    started: Instant,
    wait: u128,
    work: impl FnOnce() -> Result<StageOutput, WorkerFailure>,
) -> Result<StageOutput, WorkerFailure> {
    Ok(match guarded(work) {
        Ok(output) => output,
        Err(error) => StageOutput::Failed {
            error,
            elapsed: started.elapsed().as_nanos(),
            wait,
        },
    })
}
impl Core {
    fn blocked(&mut self, key: CellTaskKey, kind: BudgetKind, required: usize, limit: usize) {
        if let Some(state) = self.desired.get_mut(&key) {
            state.blocked = Some(BudgetBlocked {
                kind,
                required,
                limit,
            });
        }
    }
    fn fail(&mut self, admission: &Admission, error: WorkerFailure) {
        if let Some(state) = self.desired.get_mut(&admission.demand.key)
            && state.active == Some(admission.job)
        {
            state.active = None;
            state.failure = Some(error);
            state.since = self.clock;
        }
        if error == WorkerFailure::Cancelled {
            self.totals.cancelled += 1;
        } else {
            self.totals.failures += 1;
        }
    }
    fn valid(&self, admission: &Admission) -> bool {
        !self.closed
            // Config can return to its old value; cancellation of this frozen
            // admission is irreversible even if its output was already sent.
            && admission.cancellation.check().is_ok()
            && self
                .desired
                .get(&admission.demand.key)
                .is_some_and(|state| {
                    state.active == Some(admission.job)
                        && state.desired.config == admission.demand.config
                })
    }
    fn high_water(&mut self) {
        let prepared_bytes = self.prepared.iter().map(|p| p.admission.source_bytes).sum();
        self.totals.prepared_high_water_bytes =
            self.totals.prepared_high_water_bytes.max(prepared_bytes);
        self.totals.source_high_water_bytes =
            self.totals.source_high_water_bytes.max(self.source_bytes);
        self.totals.snapshot_high_water_bytes = self
            .totals
            .snapshot_high_water_bytes
            .max(self.snapshot_bytes);
        self.totals.scratch_high_water_bytes =
            self.totals.scratch_high_water_bytes.max(self.scratch_bytes);
        self.totals.prepared_high_water = self.totals.prepared_high_water.max(self.prepared.len());
        self.totals.result_high_water_bytes = self
            .totals
            .result_high_water_bytes
            .max(self.usage.bytes.load(Ordering::Acquire));
    }
    fn abandon_pending(&mut self) {
        while let Some(admission) = self.queue.pop_front() {
            self.snapshot_bytes -= admission.source_bytes;
            self.source_bytes -= admission.source_bytes;
            self.fail(&admission, WorkerFailure::Cancelled);
        }
        while let Some(prepared) = self.prepared.pop_front() {
            self.snapshot_bytes -= prepared.admission.source_bytes;
            self.fail(&prepared.admission, WorkerFailure::Cancelled);
        }
    }
    fn retained_jobs(&self) -> usize {
        self.queue.len() + self.prepared.len() + self.flights.len()
    }
    fn permanent(&self, blocked: BudgetBlocked) -> bool {
        blocked.required
            > match blocked.kind {
                BudgetKind::Snapshot => self.limits.snapshot_bytes,
                BudgetKind::Scratch => self.limits.scratch_bytes,
                BudgetKind::ResultBytes => self.limits.result_bytes,
                _ => return false,
            }
    }
}
impl Shared {
    // Notifications are asynchronous and coalesced by the runtime, never a
    // callback under the domain mutex (credit drops may happen under that mutex).
    fn notify(&self) {
        if let Some(wake) = self.wake.lock().unwrap().as_ref() {
            wake.wake();
        }
    }
    fn pump(self: &Arc<Self>, worker: bool) {
        let Some(executor) = self.executor.upgrade() else {
            return;
        };
        let mut core = self.core.lock().unwrap();
        if core.closed {
            return;
        }
        for state in core.desired.values_mut() {
            if state
                .held
                .as_ref()
                .is_some_and(|(_, alive)| alive.upgrade().is_none())
            {
                state.held = None;
            }
        }
        // Collect bounded stages. A completed handle is dropped in this pass,
        // returning the runtime's outstanding lease without a host poll.
        let mut index = 0;
        while index < core.flights.len() {
            let output = match core.flights[index].task.try_take() {
                Ok(None) => {
                    index += 1;
                    continue;
                }
                Ok(Some(result)) => result,
                Err(TaskError::Cancelled | TaskError::Closed) => Err(WorkerFailure::Cancelled),
                Err(TaskError::Panicked) => Err(WorkerFailure::Panicked),
                Err(_) => Err(WorkerFailure::Disconnected),
            };
            let flight = core.flights.swap_remove(index);
            let Flight {
                mut admission,
                stage,
                task,
            } = flight;
            drop(task);
            let output = match output {
                Ok(StageOutput::Failed {
                    error,
                    elapsed,
                    wait,
                }) => {
                    core.totals.queue_wait_nanoseconds += wait;
                    if matches!(&stage, Stage::Prepare { .. }) {
                        core.totals.preparation_nanoseconds += elapsed;
                    } else {
                        core.totals.build_nanoseconds += elapsed;
                    }
                    Err(error)
                }
                other => other,
            };
            let valid = core.valid(&admission);
            match stage {
                Stage::Prepare {
                    local_extra,
                    workspace,
                } => {
                    core.scratch_bytes -= workspace;
                    core.snapshot_bytes -= admission.source_bytes + local_extra;
                    core.source_bytes -= admission.source_bytes;
                    match output {
                        Ok(StageOutput::Prepared {
                            boundary,
                            input,
                            plan,
                            elapsed,
                            wait,
                            finished,
                        }) if valid => {
                            core.totals.preparation_nanoseconds += elapsed;
                            core.totals.queue_wait_nanoseconds += wait;
                            admission.input = input;
                            admission.source_bytes = CellBuildInput::local_retained_bytes()
                                + boundary.retained_heap_bytes();
                            core.snapshot_bytes += admission.source_bytes;
                            core.prepared.push_back(Prepared {
                                boundary,
                                admission,
                                plan,
                                preparation_nanoseconds: elapsed,
                                queue_wait_nanoseconds: wait,
                                prepared_at: finished,
                            });
                        }
                        Err(error) => core.fail(&admission, error),
                        _ => {
                            core.fail(&admission, WorkerFailure::Cancelled);
                            core.totals.rejected_lifecycle += 1;
                        }
                    }
                }
                Stage::Build {
                    plan,
                    preparation,
                    wait,
                    mut credit,
                } => {
                    core.snapshot_bytes -= admission.source_bytes;
                    core.scratch_bytes -= plan.scratch_bytes;
                    match output {
                        Ok(StageOutput::Built {
                            artifact,
                            elapsed,
                            wait: build_wait,
                        }) if valid
                            && artifact.identity().revision == admission.demand.revision
                            && artifact.identity().entity == admission.demand.key.entity
                            && artifact.identity().cell == admission.demand.key.cell
                            && artifact.identity().lod == admission.demand.key.lod
                            && artifact.identity().config == admission.demand.config =>
                        {
                            // memory() includes boundary backing/Arc headers and
                            // provenance token; add only the outer artifact Arc header.
                            // Boundary ownership moved snapshot -> result at dispatch;
                            // source leases and worker scratch are not result bytes.
                            let owned_result_bytes =
                                artifact.memory().owned_capacity_bytes + 2 * size_of::<usize>();
                            if let Err(error) = credit.shrink_to(owned_result_bytes) {
                                // Dispose of the invalid output before releasing its
                                // reservation. Do not publish an unaccounted artifact.
                                drop(artifact);
                                core.fail(&admission, error);
                                continue;
                            }
                            core.totals.build_nanoseconds += elapsed;
                            core.totals.queue_wait_nanoseconds += build_wait;
                            core.totals.completed += 1;
                            let alive = Arc::new(());
                            let state = core.desired.get_mut(&admission.demand.key).unwrap();
                            state.active = None;
                            state.held = Some((admission.job, Arc::downgrade(&alive)));
                            state.blocked = None;
                            core.ready.push_back(CompletedCell {
                                job: admission.job,
                                key: admission.demand.key,
                                metrics: TaskBuildMetrics {
                                    wait_ticks: admission.wait_ticks,
                                    queue_wait_nanoseconds: wait + build_wait,
                                    preparation_nanoseconds: preparation,
                                    build_nanoseconds: elapsed,
                                    snapshot_bytes: admission.source_bytes,
                                    scratch_bytes: plan.scratch_bytes,
                                    reserved_result_bytes: plan.result_bytes,
                                    owned_result_bytes,
                                },
                                artifact,
                                alive,
                                _credit: credit,
                            });
                        }
                        Err(error) => core.fail(&admission, error),
                        _ => {
                            core.fail(&admission, WorkerFailure::Cancelled);
                            core.totals.rejected_lifecycle += 1;
                        }
                    }
                }
            }
        }
        core.high_water();
        let running_limit = core
            .limits
            .in_flight
            .min(executor.limits().background_workers.max(1));
        // Each task does ONE prepare or ONE build, then returns to the runtime.
        // Exact plans wait here, never rescan on temporary result/scratch pressure.
        let mut index = 0;
        while index < core.prepared.len() && core.flights.len() < running_limit {
            let key = core.prepared[index].admission.demand.key;
            let plan = core.prepared[index].plan.clone();
            let bytes = core.usage.bytes.load(Ordering::Acquire);
            let slots = core.usage.slots.load(Ordering::Acquire);
            let blocked = if plan.scratch_bytes
                > core.limits.scratch_bytes.saturating_sub(core.scratch_bytes)
            {
                Some((
                    BudgetKind::Scratch,
                    plan.scratch_bytes,
                    core.limits.scratch_bytes,
                ))
            } else if slots >= core.limits.result_slots {
                Some((BudgetKind::ResultSlots, slots + 1, core.limits.result_slots))
            } else if plan.result_bytes > core.limits.result_bytes.saturating_sub(bytes) {
                Some((
                    BudgetKind::ResultBytes,
                    plan.result_bytes,
                    core.limits.result_bytes,
                ))
            } else {
                None
            };
            if let Some((kind, required, limit)) = blocked {
                core.blocked(key, kind, required, limit);
                index += 1;
                continue;
            }
            let mut prepared = core.prepared.remove(index).unwrap();
            let worker_plan = plan.clone();
            let boundary = prepared.boundary.clone();
            let boundary_bytes = boundary.retained_heap_bytes();
            let input = prepared.admission.input.clone();
            let cancel = prepared.admission.cancellation.clone();
            let submitted = Instant::now();
            let prepared_wait = submitted.duration_since(prepared.prepared_at).as_nanos();
            #[cfg(test)]
            let fault = prepared.admission.fault;
            core.usage
                .bytes
                .fetch_add(plan.result_bytes, Ordering::AcqRel);
            core.usage.slots.fetch_add(1, Ordering::AcqRel);
            // Record the full reservation even when submission later fails or a
            // tiny artifact immediately shrinks it; high water is historical.
            core.high_water();
            match executor.submit(TaskClass::Background, move |runtime| {
                let wait = prepared_wait + submitted.elapsed().as_nanos();
                let started = Instant::now();
                let cancel = cancel.with_runtime(runtime);
                measured(started, wait, || {
                    #[cfg(test)]
                    if let Some(fault) = fault {
                        if fault == WorkerFailure::Panicked {
                            panic!("injected build panic");
                        }
                        return Err(fault);
                    }
                    cancel.check().map_err(failure)?;
                    let artifact = CellMesher::default()
                        .build_prepared_bounded(&input, &worker_plan, boundary, &cancel)
                        .map_err(failure)?;
                    Ok(StageOutput::Built {
                        artifact: Arc::new(artifact),
                        elapsed: started.elapsed().as_nanos(),
                        wait,
                    })
                })
            }) {
                Ok(task) => {
                    let credit = ResultCredit {
                        usage: core.usage.clone(),
                        owner: Arc::downgrade(self),
                        bytes: plan.result_bytes,
                    };
                    core.snapshot_bytes -= boundary_bytes;
                    prepared.admission.source_bytes -= boundary_bytes;
                    core.scratch_bytes += plan.scratch_bytes;
                    core.flights.push(Flight {
                        admission: prepared.admission,
                        stage: Stage::Build {
                            plan,
                            preparation: prepared.preparation_nanoseconds,
                            wait: prepared.queue_wait_nanoseconds,
                            credit,
                        },
                        task,
                    });
                    core.totals.dispatched += 1;
                    if worker {
                        core.totals.worker_replenishments += 1;
                    }
                }
                Err(error) => {
                    core.usage
                        .bytes
                        .fetch_sub(plan.result_bytes, Ordering::AcqRel);
                    core.usage.slots.fetch_sub(1, Ordering::AcqRel);
                    core.prepared.insert(index, prepared);
                    match error {
                        TaskError::Capacity { required, limit } => {
                            core.blocked(key, BudgetKind::GlobalTasks, required, limit)
                        }
                        TaskError::Closed => core.abandon_pending(),
                        _ => {
                            core.blocked(key, BudgetKind::GlobalTasks, 1, 0);
                        }
                    }
                    break;
                }
            }
            core.high_water();
        }
        let mut index = 0;
        while index < core.queue.len() && core.flights.len() < running_limit {
            let extra = if core.queue[index].input.is_local() {
                0
            } else {
                CellBuildInput::local_retained_bytes()
            } + BoundarySamples::MAX_RETAINED_BYTES;
            let key = core.queue[index].demand.key;
            if extra
                > core
                    .limits
                    .snapshot_bytes
                    .saturating_sub(core.snapshot_bytes)
            {
                let required = core.queue[index].source_bytes + extra;
                let limit = core.limits.snapshot_bytes;
                core.blocked(key, BudgetKind::Snapshot, required, limit);
                index += 1;
                continue;
            }
            let workspace = BoundarySamples::CAPTURE_WORKSPACE_BYTES;
            if workspace > core.limits.scratch_bytes.saturating_sub(core.scratch_bytes) {
                let limit = core.limits.scratch_bytes;
                core.blocked(key, BudgetKind::Scratch, workspace, limit);
                index += 1;
                continue;
            }
            let admission = core.queue.remove(index).unwrap();
            let input = admission.input.clone();
            let cancel = admission.cancellation.clone();
            let admitted = admission.admitted;
            match executor.submit(TaskClass::Background, move |runtime| {
                let wait = admitted.elapsed().as_nanos();
                let started = Instant::now();
                let cancel = cancel.with_runtime(runtime);
                measured(started, wait, || {
                    let input = input
                        .into_local_cancellable(|| cancel.check().is_err())
                        .ok_or(WorkerFailure::Cancelled)?;
                    let boundary =
                        BoundarySamples::capture_controlled(&input, &cancel).map_err(failure)?;
                    let plan = CellBuildPlan::for_input_controlled(&input, Some(&cancel))
                        .map_err(failure)?;
                    Ok(StageOutput::Prepared {
                        boundary,
                        input,
                        plan,
                        elapsed: started.elapsed().as_nanos(),
                        wait,
                        finished: Instant::now(),
                    })
                })
            }) {
                Ok(task) => {
                    core.snapshot_bytes += extra;
                    core.scratch_bytes += workspace;
                    core.flights.push(Flight {
                        admission,
                        stage: Stage::Prepare {
                            local_extra: extra,
                            workspace,
                        },
                        task,
                    });
                    if worker {
                        core.totals.worker_replenishments += 1;
                    }
                }
                Err(error) => {
                    core.queue.insert(index, admission);
                    if let TaskError::Capacity { required, limit } = error {
                        core.blocked(key, BudgetKind::GlobalTasks, required, limit);
                    } else if error == TaskError::Closed {
                        core.abandon_pending();
                    }
                    break;
                }
            }
            core.high_water();
        }
    }
}

/// Host handle. Shared core retains only frozen/local inputs and bounded metadata,
/// never a World or model-wide snapshot. No strong callback ownership cycle.
pub struct MeshScheduler {
    shared: Arc<Shared>,
    _executor: TaskExecutor,
}
impl MeshScheduler {
    pub fn new(limits: SchedulerLimits, executor: TaskExecutor) -> Self {
        CellMesher::initialize_shared_shapes();
        let shared = Arc::new(Shared {
            executor: executor.downgrade(),
            wake: Mutex::new(None),
            core: Mutex::new(Core {
                limits,
                desired: HashMap::new(),
                queue: VecDeque::new(),
                prepared: VecDeque::new(),
                flights: Vec::new(),
                ready: VecDeque::new(),
                usage: Arc::default(),
                clock: 0,
                next_job: 0,
                snapshot_bytes: 0,
                source_bytes: 0,
                scratch_bytes: 0,
                totals: SchedulerStats::default(),
                closed: false,
            }),
        });
        let weak = Arc::downgrade(&shared);
        let wake = executor.on_capacity_available(move || {
            if let Some(shared) = weak.upgrade() {
                shared.pump(true);
            }
        });
        *shared.wake.lock().unwrap() = wake.ok();
        Self {
            shared,
            _executor: executor,
        }
    }
    pub fn limits(&self) -> SchedulerLimits {
        self.shared.core.lock().unwrap().limits
    }
    pub fn in_flight_for(&self, entity: RenderHandle) -> bool {
        let core = self.shared.core.lock().unwrap();
        core.desired
            .iter()
            .any(|(key, state)| key.entity == entity && state.active.is_some())
    }
    pub fn set_limits(&mut self, limits: SchedulerLimits) {
        let mut core = self.shared.core.lock().unwrap();
        core.limits = limits;
        for state in core.desired.values_mut() {
            state.blocked = None;
        }
        drop(core);
        self.shared.notify();
    }
    /// Same-configuration edits coalesce metadata, never cancel a frozen revision.
    pub fn desire(&mut self, demand: CellDemand) -> bool {
        let mut core = self.shared.core.lock().unwrap();
        if !core.desired.contains_key(&demand.key)
            && core.desired.len() >= core.limits.desired_cells
        {
            core.totals.rejected_metadata += 1;
            return false;
        }
        let clock = core.clock;
        let config_changed = core
            .desired
            .get(&demand.key)
            .is_some_and(|s| s.desired.config != demand.config);
        if config_changed {
            for flight in &core.flights {
                if flight.admission.demand.key == demand.key {
                    flight.admission.cancellation.cancel();
                    // Runtime cancellation only queues observer notifications; a
                    // cancelled queued task never invokes the domain closure.
                    flight.task.cancel();
                }
            }
            Self::discard_pending(&mut core, |key| key == demand.key);
        }
        let state = core.desired.entry(demand.key).or_insert(DemandState {
            desired: demand,
            since: clock,
            completed: None,
            active: None,
            held: None,
            blocked: None,
            failure: None,
        });
        if !config_changed && demand.revision < state.desired.revision {
            return true;
        }
        if config_changed {
            state.completed = None;
            state.held = None;
        }
        if !state.dirty() {
            state.since = clock;
        }
        state.desired = demand;
        state.blocked = None;
        state.failure = None;
        drop(core);
        self.shared.notify();
        true
    }
    fn discard_pending(core: &mut Core, matches: impl Fn(CellTaskKey) -> bool) {
        let mut index = 0;
        while index < core.queue.len() {
            if matches(core.queue[index].demand.key) {
                let a = core.queue.remove(index).unwrap();
                core.snapshot_bytes -= a.source_bytes;
                core.source_bytes -= a.source_bytes;
                if let Some(state) = core.desired.get_mut(&a.demand.key)
                    && state.active == Some(a.job)
                {
                    state.active = None;
                }
            } else {
                index += 1;
            }
        }
        let mut index = 0;
        while index < core.prepared.len() {
            if matches(core.prepared[index].admission.demand.key) {
                let a = core.prepared.remove(index).unwrap().admission;
                core.snapshot_bytes -= a.source_bytes;
                if let Some(state) = core.desired.get_mut(&a.demand.key)
                    && state.active == Some(a.job)
                {
                    state.active = None;
                }
            } else {
                index += 1;
            }
        }
        core.ready.retain(|result| !matches(result.key));
    }
    fn remove_matching(&mut self, matches: impl Fn(CellTaskKey) -> bool) {
        let mut core = self.shared.core.lock().unwrap();
        for flight in &core.flights {
            if matches(flight.admission.demand.key) {
                flight.admission.cancellation.cancel();
                flight.task.cancel();
            }
        }
        Self::discard_pending(&mut core, &matches);
        core.desired.retain(|key, _| !matches(*key));
        drop(core);
        self.shared.notify();
    }
    pub fn remove_entity(&mut self, entity: RenderHandle) {
        self.remove_matching(|key| key.entity == entity);
    }
    pub fn remove_cell(&mut self, key: CellTaskKey) {
        self.remove_matching(|other| other == key);
    }
    pub fn blocked(&self, key: CellTaskKey) -> Option<BudgetBlocked> {
        self.shared
            .core
            .lock()
            .unwrap()
            .desired
            .get(&key)
            .and_then(|state| state.blocked)
    }
    pub fn failure(&self, key: CellTaskKey) -> Option<WorkerFailure> {
        self.shared
            .core
            .lock()
            .unwrap()
            .desired
            .get(&key)
            .and_then(|state| state.failure)
    }
    pub fn park_oversized(&mut self, key: CellTaskKey) -> Option<BudgetBlocked> {
        let core = self.shared.core.lock().unwrap();
        let blocked = core.desired.get(&key)?.blocked?;
        if !core.permanent(blocked) || core.flights.iter().any(|f| f.admission.demand.key == key) {
            return None;
        }
        drop(core);
        self.remove_cell(key);
        Some(blocked)
    }
    pub fn update_priority(&mut self, key: CellTaskKey, priority: BuildPriority) {
        if let Some(state) = self.shared.core.lock().unwrap().desired.get_mut(&key) {
            state.desired.priority = priority;
        }
    }
    pub fn tick(
        &mut self,
        capture: impl FnMut(CellDemand) -> Result<CellBuildInput, VoxelSceneError>,
    ) {
        self.tick_budgeted(usize::MAX, capture);
    }
    /// Compatibility adapter: dispatches limits host captures, not worker builds.
    pub fn tick_budgeted(
        &mut self,
        dispatches: usize,
        capture: impl FnMut(CellDemand) -> Result<CellBuildInput, VoxelSceneError>,
    ) {
        self.admit_budgeted(dispatches, Duration::MAX, capture);
    }
    /// Time budget covers host metadata/capture only. An individual capture is
    /// non-preemptible and must freeze blocks, never localize or sample symbols.
    /// Once admitted, runtime notifications progress every stage without ticks.
    pub fn admit_budgeted(
        &mut self,
        captures: usize,
        time_budget: Duration,
        mut capture: impl FnMut(CellDemand) -> Result<CellBuildInput, VoxelSceneError>,
    ) -> usize {
        self.poll();
        let started = Instant::now();
        let mut attempted: Vec<CellTaskKey> = Vec::new();
        let mut admitted = 0;
        {
            let mut core = self.shared.core.lock().unwrap();
            core.clock = core.clock.saturating_add(1);
        }
        while attempted.len() < captures && started.elapsed() < time_budget {
            let mut core = self.shared.core.lock().unwrap();
            let candidate = core
                .desired
                .iter()
                .filter(|(key, state)| state.available() && !attempted.contains(*key))
                .map(|(&key, state)| {
                    let bonus = u64::from(state.desired.priority.visible) * 32
                        + u64::from(state.desired.priority.urgency.min(31));
                    let order: PriorityOrder = (
                        core.clock.saturating_sub(state.since).saturating_add(bonus),
                        std::cmp::Reverse(key.order()),
                    );
                    (key, order)
                })
                .max_by_key(|(_, order)| *order)
                .map(|(key, _)| key);
            let Some(key) = candidate else { break };
            attempted.push(key);
            if core.retained_jobs() >= core.limits.queued {
                let required = core.retained_jobs() + 1;
                let limit = core.limits.queued;
                core.blocked(key, BudgetKind::Queue, required, limit);
                continue;
            }
            if core.limits.in_flight == 0 {
                core.blocked(key, BudgetKind::InFlight, 1, 0);
                continue;
            }
            // Reserve the proven source upper bound BEFORE invoking capture.
            // Also leave room for one local conversion to avoid filling the entire
            // source budget with a queue that can never begin preparation.
            let reserve = CellBuildInput::frozen_retained_bytes_upper_bound();
            let required = reserve
                .saturating_add(CellBuildInput::local_retained_bytes())
                .saturating_add(BoundarySamples::MAX_RETAINED_BYTES);
            if required
                > core
                    .limits
                    .snapshot_bytes
                    .saturating_sub(core.snapshot_bytes)
            {
                let limit = core.limits.snapshot_bytes;
                core.blocked(key, BudgetKind::Snapshot, required, limit);
                continue;
            }
            core.snapshot_bytes += reserve;
            core.source_bytes += reserve;
            core.high_water();
            let demand = core.desired[&key].desired;
            drop(core);
            let input = catch_unwind(AssertUnwindSafe(|| {
                capture(demand).map(CellBuildInput::into_frozen)
            }));
            let mut core = self.shared.core.lock().unwrap();
            core.snapshot_bytes -= reserve;
            core.source_bytes -= reserve;
            let input = match input {
                Ok(Ok(input))
                    if (input.is_frozen() || input.is_local())
                        && input.dependencies().entity == key.entity
                        && input.dependencies().center.cell == key.cell
                        && input.dependencies().center.revision == demand.revision
                        && input.dependencies().config == demand.config
                        && key.lod == demand.config.lod =>
                {
                    input
                }
                invalid => {
                    let clock = core.clock;
                    let state = core.desired.get_mut(&key).unwrap();
                    state.failure = Some(if invalid.is_err() {
                        WorkerFailure::Panicked
                    } else {
                        WorkerFailure::InvalidInput
                    });
                    state.since = clock;
                    core.totals.failures += 1;
                    continue;
                }
            };
            let source_bytes = input
                .frozen_retained_bytes()
                .unwrap_or(CellBuildInput::local_retained_bytes());
            assert!(
                source_bytes <= reserve,
                "frozen source bound must cover every supported slot layout"
            );
            core.next_job = core
                .next_job
                .checked_add(1)
                .expect("mesh job identity exhausted");
            let job = core.next_job;
            let clock = core.clock;
            let state = core.desired.get_mut(&key).unwrap();
            state.active = Some(job);
            state.blocked = None;
            state.failure = None;
            let wait_ticks = clock.saturating_sub(state.since);
            core.queue.push_back(Admission {
                job,
                demand,
                input,
                cancellation: BuildCancellation::default(),
                source_bytes,
                admitted: Instant::now(),
                wait_ticks,
                #[cfg(test)]
                fault: None,
            });
            core.snapshot_bytes += source_bytes;
            core.source_bytes += source_bytes;
            core.totals.admitted += 1;
            core.high_water();
            admitted += 1;
        }
        self.shared.pump(false);
        admitted
    }
    pub fn poll(&mut self) {
        self.shared.pump(false);
    }
    pub fn take_ready(&mut self) -> Option<CompletedCell> {
        let mut core = self.shared.core.lock().unwrap();
        while let Some(result) = core.ready.pop_front() {
            if core
                .desired
                .get(&result.key)
                .is_some_and(|state| state.desired.config == result.artifact.identity().config)
            {
                return Some(result);
            }
            core.totals.rejected_lifecycle += 1;
        }
        None
    }
    /// Accept lagged same-configuration results monotonically; dirty newer demand
    /// remains available for the next host admission, never latest-wins cancelled.
    pub fn acknowledge(&mut self, result: &CompletedCell) -> bool {
        let mut core = self.shared.core.lock().unwrap();
        let clock = core.clock;
        let Some(state) = core.desired.get_mut(&result.key) else {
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
        state.since = clock;
        drop(core);
        self.shared.notify();
        true
    }
    pub fn stats(&self) -> SchedulerStats {
        let core = self.shared.core.lock().unwrap();
        SchedulerStats {
            desired_cells: core.desired.len(),
            queued: core.queue.len(),
            prepared: core.prepared.len(),
            prepared_bytes: core.prepared.iter().map(|p| p.admission.source_bytes).sum(),
            in_flight: core.flights.len(),
            dirty: core.desired.values().filter(|state| state.dirty()).count(),
            snapshot_bytes: core.snapshot_bytes,
            source_bytes: core.source_bytes,
            scratch_bytes: core.scratch_bytes,
            result_bytes: core.usage.bytes.load(Ordering::Acquire),
            result_slots: core.usage.slots.load(Ordering::Acquire),
            ..core.totals
        }
    }
}
impl Drop for MeshScheduler {
    fn drop(&mut self) {
        if let Some(wake) = self.shared.wake.lock().unwrap().take() {
            wake.close();
        }
        let mut core = self.shared.core.lock().unwrap();
        core.closed = true;
        let flights = std::mem::take(&mut core.flights);
        for flight in &flights {
            flight.admission.cancellation.cancel();
        }
        core.queue.clear();
        core.prepared.clear();
        core.ready.clear();
        core.snapshot_bytes = 0;
        core.source_bytes = 0;
        core.scratch_bytes = 0;
        drop(core);
        // Never call runtime cancellation/wait under the domain mutex.
        for flight in flights {
            flight.task.cancel();
            let _ = flight.task.wait();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::CellInputBatch;
    use super::*;
    use glam::IVec3;
    use std::thread;
    use voxel::{Symbol, VoxelModel};

    fn fixture() -> (VoxelModel, CellDemand) {
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        edit.set(IVec3::splat(5), Symbol::new(2, 1)).unwrap();
        edit.publish();
        let revision = model.version();
        (
            model,
            CellDemand {
                key: CellTaskKey {
                    entity: RenderHandle {
                        slot: 0,
                        generation: 1,
                    },
                    cell: CellCoord(IVec3::ZERO),
                    lod: 0,
                },
                revision,
                config: BuildConfig::default(),
                priority: BuildPriority::default(),
            },
        )
    }
    fn runtime() -> bootstarp_tasks::TaskScheduler {
        bootstarp_tasks::TaskScheduler::new(bootstarp_tasks::TaskLimits {
            workers: 3,
            background_workers: 2,
            outstanding: 32,
            background_outstanding: 16,
        })
        .unwrap()
    }
    fn capture(model: &VoxelModel, demand: CellDemand) -> Result<CellBuildInput, VoxelSceneError> {
        Ok(
            CellInputBatch::capture(demand.key.entity, model, None, &[], demand.config)?
                .input(demand.key.cell)
                .into_frozen(),
        )
    }
    fn demand_at(demand: CellDemand, index: i32) -> CellDemand {
        CellDemand {
            key: CellTaskKey {
                cell: CellCoord(IVec3::X * index),
                ..demand.key
            },
            ..demand
        }
    }
    fn wait(mut condition: impl FnMut() -> bool) {
        let deadline = Instant::now() + Duration::from_secs(20);
        while !condition() {
            assert!(Instant::now() < deadline, "autonomous scheduler timed out");
            thread::yield_now();
        }
    }
    fn ready(scheduler: &mut MeshScheduler) -> CompletedCell {
        let mut result = None;
        wait(|| {
            result = scheduler.take_ready();
            result.is_some()
        });
        result.unwrap()
    }
    fn sparse_cells(count: i32) -> (VoxelModel, CellDemand) {
        let (mut model, mut demand) = fixture();
        let mut edit = model.begin_edit();
        for index in 1..count {
            edit.set(IVec3::new(index * 32 + 5, 5, 5), Symbol::new(2, 1))
                .unwrap();
        }
        edit.publish();
        demand.revision = model.version();
        (model, demand)
    }
    // No observer: tests explicitly choose when completed runtime outputs are
    // collected, including the interval after send and before domain validation.
    fn manual_scheduler(executor: TaskExecutor) -> MeshScheduler {
        CellMesher::initialize_shared_shapes();
        MeshScheduler {
            shared: Arc::new(Shared {
                executor: executor.downgrade(),
                wake: Mutex::new(None),
                core: Mutex::new(Core {
                    limits: SchedulerLimits::default(),
                    desired: HashMap::new(),
                    queue: VecDeque::new(),
                    prepared: VecDeque::new(),
                    flights: Vec::new(),
                    ready: VecDeque::new(),
                    usage: Arc::default(),
                    clock: 0,
                    next_job: 0,
                    snapshot_bytes: 0,
                    source_bytes: 0,
                    scratch_bytes: 0,
                    totals: SchedulerStats::default(),
                    closed: false,
                }),
            }),
            _executor: executor,
        }
    }
    fn stage_sent(executor: &TaskExecutor) {
        // Runtime removes a running job only after its channel send. With no
        // observer and no queued/running jobs, its output cannot be collected.
        wait(|| {
            let stats = executor.stats();
            stats.queued == 0 && stats.running == 0
        });
    }
    fn config_round_trip(scheduler: &mut MeshScheduler, demand: CellDemand) {
        assert!(scheduler.desire(CellDemand {
            config: BuildConfig {
                revision: demand.config.revision + 1,
                ..demand.config
            },
            ..demand
        }));
        assert!(scheduler.desire(demand));
    }
    fn assert_no_credit(scheduler: &MeshScheduler) {
        let stats = scheduler.stats();
        assert_eq!(stats.source_bytes, 0);
        assert_eq!(stats.snapshot_bytes, 0);
        assert_eq!(stats.scratch_bytes, 0);
        assert_eq!(stats.result_bytes, 0);
        assert_eq!(stats.result_slots, 0);
    }
    fn manual_complete(scheduler: &mut MeshScheduler, tasks: &TaskExecutor) -> CompletedCell {
        stage_sent(tasks);
        scheduler.poll();
        stage_sent(tasks);
        scheduler.poll();
        scheduler.take_ready().expect("current admission completes")
    }
    #[test]
    fn cancelled_sent_prepare_output_cannot_revive_after_config_round_trip() {
        sent_output_cannot_revive_after_config_round_trip(false);
    }
    #[test]
    fn cancelled_sent_build_output_cannot_revive_after_config_round_trip() {
        sent_output_cannot_revive_after_config_round_trip(true);
    }
    fn sent_output_cannot_revive_after_config_round_trip(build: bool) {
        let runtime = runtime();
        let tasks = runtime.executor();
        let (model, demand) = fixture();
        let mut scheduler = manual_scheduler(tasks.clone());
        assert!(scheduler.desire(demand));
        scheduler.tick(|d| capture(&model, d));
        stage_sent(&tasks);
        if build {
            scheduler.poll();
            stage_sent(&tasks);
        }
        let old_job = {
            let core = scheduler.shared.core.lock().unwrap();
            assert_eq!(core.flights.len(), 1);
            assert_eq!(matches!(core.flights[0].stage, Stage::Build { .. }), build);
            assert!(core.ready.is_empty());
            core.flights[0].admission.job
        };
        config_round_trip(&mut scheduler, demand);
        {
            let core = scheduler.shared.core.lock().unwrap();
            assert!(core.flights[0].admission.cancellation.check().is_err());
            assert_eq!(core.desired[&demand.key].active, Some(old_job));
        }
        scheduler.poll();
        if !build {
            assert_eq!(
                scheduler.stats().dispatched,
                0,
                "cancelled prepare must not start a build"
            );
        }
        // Drain a wrongly accepted prepare too, exposing any revived old result
        // and whether acknowledge would incorrectly accept its identity.
        stage_sent(&tasks);
        scheduler.poll();
        let old = scheduler.take_ready();
        let old_acknowledged = old.as_ref().is_some_and(|r| scheduler.acknowledge(r));
        assert!(
            old.is_none(),
            "cancelled job {old_job} became visible; acknowledge={old_acknowledged}"
        );
        assert_eq!(scheduler.stats().completed, 0);
        assert_eq!(scheduler.stats().cancelled, 1);
        assert_eq!(scheduler.stats().rejected_lifecycle, 1);
        assert_eq!(scheduler.stats().dirty, 1);
        assert!(!scheduler.in_flight_for(demand.key.entity));
        assert_no_credit(&scheduler);
        assert_eq!(
            scheduler.admit_budgeted(1, Duration::MAX, |d| capture(&model, d)),
            1
        );
        let current = manual_complete(&mut scheduler, &tasks);
        assert_ne!(current.job, old_job);
        assert!(scheduler.acknowledge(&current));
        drop(current);
        assert_eq!(scheduler.stats().dirty, 0);
        assert_no_credit(&scheduler);
    }
    #[test]
    fn ready_and_receiver_held_results_do_not_revive_after_config_round_trip() {
        for receiver_holds in [false, true] {
            let runtime = runtime();
            let tasks = runtime.executor();
            let (model, demand) = fixture();
            let mut scheduler = manual_scheduler(tasks.clone());
            scheduler.desire(demand);
            scheduler.tick(|d| capture(&model, d));
            stage_sent(&tasks);
            scheduler.poll();
            stage_sent(&tasks);
            scheduler.poll();
            let old_job = scheduler.shared.core.lock().unwrap().ready[0].job;
            let held = receiver_holds.then(|| scheduler.take_ready().unwrap());
            let owned = scheduler.stats().result_bytes;
            assert!(owned > 0);
            config_round_trip(&mut scheduler, demand);
            assert!(scheduler.take_ready().is_none());
            if let Some(result) = held.as_ref() {
                assert!(!scheduler.acknowledge(result));
            }
            assert_eq!(
                scheduler.stats().result_bytes,
                usize::from(receiver_holds) * owned
            );
            assert_eq!(scheduler.stats().result_slots, usize::from(receiver_holds));
            assert_eq!(
                scheduler.admit_budgeted(1, Duration::MAX, |d| capture(&model, d)),
                1
            );
            let current = manual_complete(&mut scheduler, &tasks);
            assert_ne!(current.job, old_job);
            assert!(scheduler.acknowledge(&current));
            if let Some(result) = held.as_ref() {
                assert!(!scheduler.acknowledge(result));
            }
            drop(current);
            assert_eq!(
                scheduler.stats().result_bytes,
                usize::from(receiver_holds) * owned
            );
            assert_eq!(scheduler.stats().result_slots, usize::from(receiver_holds));
            drop(held);
            assert_eq!(scheduler.stats().dirty, 0);
            assert_no_credit(&scheduler);
        }
    }
    #[test]
    fn four_slot_window_stops_at_four_held_results_without_host_pump() {
        let runtime = runtime();
        let (model, demand) = sparse_cells(8);
        let mut scheduler = MeshScheduler::new(
            SchedulerLimits {
                queued: 8,
                result_slots: 4,
                ..Default::default()
            },
            runtime.executor(),
        );
        for index in 0..8 {
            assert!(scheduler.desire(demand_at(demand, index)));
        }
        assert_eq!(
            scheduler.admit_budgeted(8, Duration::MAX, |d| capture(&model, d)),
            8
        );
        wait(|| {
            let stats = scheduler.stats();
            stats.completed == 4 && stats.prepared == 4 && stats.in_flight == 0
        });
        let stats = scheduler.stats();
        assert_eq!(stats.result_slots, 4);
        assert_eq!(stats.queued, 0);
        let core = scheduler.shared.core.lock().unwrap();
        assert_eq!(core.ready.len(), 4);
        assert!(
            core.ready
                .iter()
                .all(|result| !result.artifact().is_empty())
        );
        assert!(core.prepared.iter().all(|prepared| {
            core.desired[&prepared.admission.demand.key]
                .blocked
                .is_some_and(|blocked| blocked.kind == BudgetKind::ResultSlots)
        }));
    }
    #[test]
    fn default_window_completes_32_real_sparse_cells_without_host_pump() {
        let runtime = runtime();
        let (model, demand) = sparse_cells(32);
        let limits = SchedulerLimits::default();
        assert_eq!(limits.queued, 64);
        assert_eq!(limits.result_slots, 64);
        assert_eq!(limits.in_flight, usize::MAX);
        assert_eq!(limits.snapshot_bytes, 16 * 1024 * 1024);
        assert_eq!(limits.scratch_bytes, 4 * 1024 * 1024);
        assert_eq!(limits.result_bytes, 64 * 1024 * 1024);
        let mut scheduler = MeshScheduler::new(limits, runtime.executor());
        for index in 0..32 {
            assert!(scheduler.desire(demand_at(demand, index)));
        }
        assert_eq!(
            scheduler.admit_budgeted(32, Duration::MAX, |d| capture(&model, d)),
            32
        );
        // stats() is read-only: no poll/tick/result drain until all 32 finish.
        wait(|| scheduler.stats().completed == 32);
        let stats = scheduler.stats();
        assert_eq!(stats.result_slots, 32);
        assert_eq!(stats.in_flight, 0);
        assert_eq!(stats.snapshot_bytes, 0);
        assert_eq!(stats.scratch_bytes, 0);
        assert!(stats.result_high_water_bytes <= limits.result_bytes);
        assert!(stats.snapshot_high_water_bytes <= limits.snapshot_bytes);
        assert!(stats.scratch_high_water_bytes <= limits.scratch_bytes);
        let core = scheduler.shared.core.lock().unwrap();
        assert_eq!(core.ready.len(), 32);
        assert!(
            core.ready
                .iter()
                .all(|result| !result.artifact().is_empty())
        );
        assert_eq!(
            stats.result_bytes,
            core.ready
                .iter()
                .map(|r| r.metrics.owned_result_bytes)
                .sum()
        );
        println!(
            "default window: admitted/completed=32, workers=2, result_peak={}, snapshot_peak={}, scratch_peak={}, metadata_record_sizes(admission/prepared/flight/completed)={}/{}/{}/{}",
            stats.result_high_water_bytes,
            stats.snapshot_high_water_bytes,
            stats.scratch_high_water_bytes,
            size_of::<Admission>(),
            size_of::<Prepared>(),
            size_of::<Flight>(),
            size_of::<CompletedCell>(),
        );
    }
    #[test]
    fn unused_result_bytes_allow_more_held_artifacts_than_worst_case_plans() {
        let runtime = runtime();
        let (model, demand) = sparse_cells(8);
        let (planned, owned) = {
            let input = capture(&model, demand).unwrap().into_local();
            let plan = CellBuildPlan::for_input(&input).unwrap();
            let artifact = CellMesher::default()
                .build_bounded(&input, &plan, &BuildCancellation::default())
                .unwrap();
            (
                plan.result_bytes,
                artifact.memory().owned_capacity_bytes + 2 * size_of::<usize>(),
            )
        };
        let limits = SchedulerLimits {
            result_bytes: planned * 2,
            ..Default::default()
        };
        assert!(8 * owned + planned <= limits.result_bytes);
        assert!(8 * planned > limits.result_bytes);
        let mut scheduler = MeshScheduler::new(limits, runtime.executor());
        for index in 0..8 {
            assert!(scheduler.desire(demand_at(demand, index)));
        }
        assert_eq!(
            scheduler.admit_budgeted(8, Duration::MAX, |d| capture(&model, d)),
            8
        );
        // No host result reads/drops/transfers: only unused byte credit can
        // enable builds 3..8; two worst-case plans fill the entire byte budget.
        wait(|| scheduler.stats().completed == 8);
        let stats = scheduler.stats();
        assert_eq!(stats.result_slots, 8);
        assert_eq!(stats.result_bytes, 8 * owned);
        assert!(stats.result_high_water_bytes >= planned);
        assert!(stats.result_high_water_bytes > stats.result_bytes);
        assert!(stats.result_high_water_bytes <= limits.result_bytes);
        assert_eq!(stats.snapshot_bytes, 0);
        assert_eq!(stats.scratch_bytes, 0);
        {
            let core = scheduler.shared.core.lock().unwrap();
            assert_eq!(core.ready.len(), 8);
            for result in &core.ready {
                assert!(!result.artifact().is_empty());
                assert_eq!(result.metrics.reserved_result_bytes, planned);
                assert_eq!(result.metrics.owned_result_bytes, owned);
            }
        }
        println!(
            "small byte window: plan={planned}, owned={owned}, cap={}, held={}, peak={}, slots={}",
            limits.result_bytes,
            stats.result_bytes,
            stats.result_high_water_bytes,
            stats.result_slots
        );
        // Drop and transfer release only the reduced credit exactly once.
        let mut transferred = Vec::new();
        for remaining in (0..8).rev() {
            let result = scheduler.take_ready().unwrap();
            assert!(scheduler.acknowledge(&result));
            assert_eq!(scheduler.stats().result_bytes, (remaining + 1) * owned);
            if remaining % 2 == 0 {
                transferred.push(result.transfer());
            } else {
                drop(result);
            }
            assert_eq!(scheduler.stats().result_bytes, remaining * owned);
            assert_eq!(scheduler.stats().result_slots, remaining);
        }
        // Transferred Arcs remain live under the receiver's budget, not ours.
        assert!(transferred.iter().all(|artifact| !artifact.is_empty()));
        drop(transferred);
        assert_eq!(scheduler.stats().result_bytes, 0);
        assert_eq!(scheduler.stats().result_slots, 0);
    }
    #[test]
    fn result_credit_rejects_growth_and_returns_each_byte_and_slot_once() {
        let usage = Arc::new(ResultUsage {
            bytes: AtomicUsize::new(100),
            slots: AtomicUsize::new(1),
        });
        let mut credit = ResultCredit {
            usage: usage.clone(),
            owner: Weak::new(),
            bytes: 100,
        };
        assert_eq!(credit.shrink_to(101), Err(WorkerFailure::BuildFailed));
        assert_eq!(usage.bytes.load(Ordering::Acquire), 100);
        credit.shrink_to(30).unwrap();
        assert_eq!(usage.bytes.load(Ordering::Acquire), 30);
        assert_eq!(usage.slots.load(Ordering::Acquire), 1);
        credit.shrink_to(30).unwrap();
        assert_eq!(usage.bytes.load(Ordering::Acquire), 30);
        assert_eq!(credit.shrink_to(31), Err(WorkerFailure::BuildFailed));
        assert_eq!(usage.bytes.load(Ordering::Acquire), 30);
        drop(credit);
        assert_eq!(usage.bytes.load(Ordering::Acquire), 0);
        assert_eq!(usage.slots.load(Ordering::Acquire), 0);
    }
    #[test]
    fn shrunk_ready_and_receiver_held_credit_survives_invalidation_and_shutdown() {
        for receiver_holds in [false, true] {
            let runtime = runtime();
            let (model, demand) = sparse_cells(3);
            let mut scheduler = MeshScheduler::new(Default::default(), runtime.executor());
            let usage = scheduler.shared.core.lock().unwrap().usage.clone();
            for index in 0..3 {
                scheduler.desire(demand_at(demand, index));
            }
            scheduler.tick(|d| capture(&model, d));
            wait(|| scheduler.stats().completed == 3);
            let result = scheduler.take_ready().unwrap();
            let owned = result.metrics.owned_result_bytes;
            assert!(owned < result.metrics.reserved_result_bytes);
            let held_key = result.key;
            // Invalidating a receiver-held result must not release its heap.
            scheduler.remove_cell(held_key);
            assert!(!scheduler.acknowledge(&result));
            assert_eq!(scheduler.stats().result_bytes, 3 * owned);
            assert_eq!(scheduler.stats().result_slots, 3);
            // Invalidating ready results drops their reduced credit immediately.
            for index in 0..3 {
                let key = demand_at(demand, index).key;
                if key != held_key {
                    scheduler.remove_cell(key);
                }
            }
            assert_eq!(scheduler.stats().result_bytes, owned);
            assert_eq!(scheduler.stats().result_slots, 1);
            let held = if receiver_holds {
                Some(result)
            } else {
                drop(result);
                None
            };
            drop(scheduler);
            assert_eq!(
                usage.bytes.load(Ordering::Acquire),
                usize::from(receiver_holds) * owned
            );
            assert_eq!(
                usage.slots.load(Ordering::Acquire),
                usize::from(receiver_holds)
            );
            drop(held);
            assert_eq!(usage.bytes.load(Ordering::Acquire), 0);
            assert_eq!(usage.slots.load(Ordering::Acquire), 0);
        }
    }
    #[test]
    fn queued_build_keeps_full_reservation_until_cancel_or_shutdown() {
        for shutdown in [false, true] {
            let runtime = bootstarp_tasks::TaskScheduler::new(bootstarp_tasks::TaskLimits {
                workers: 2,
                background_workers: 1,
                outstanding: 8,
                background_outstanding: 4,
            })
            .unwrap();
            let tasks = runtime.executor();
            let (model, demand) = fixture();
            let mut scheduler = MeshScheduler::new(
                SchedulerLimits {
                    result_slots: 0,
                    ..Default::default()
                },
                tasks.clone(),
            );
            scheduler.desire(demand);
            scheduler.tick(|d| capture(&model, d));
            wait(|| scheduler.stats().prepared == 1 && scheduler.stats().in_flight == 0);
            let planned = scheduler.shared.core.lock().unwrap().prepared[0]
                .plan
                .result_bytes;
            let usage = scheduler.shared.core.lock().unwrap().usage.clone();
            let (start, started) = std::sync::mpsc::channel();
            let (release, gate) = std::sync::mpsc::channel();
            let blocker = tasks
                .submit(TaskClass::Background, move |_| {
                    start.send(()).unwrap();
                    gate.recv_timeout(Duration::from_secs(20)).unwrap();
                })
                .unwrap();
            started.recv_timeout(Duration::from_secs(20)).unwrap();
            scheduler.set_limits(Default::default());
            wait(|| scheduler.stats().in_flight == 1 && scheduler.stats().result_slots == 1);
            assert_eq!(scheduler.stats().result_bytes, planned);
            assert_eq!(scheduler.stats().result_high_water_bytes, planned);
            assert_eq!(scheduler.stats().completed, 0);
            if !shutdown {
                scheduler.remove_cell(demand.key);
                wait(|| scheduler.stats().in_flight == 0);
                let stats = scheduler.stats();
                assert_eq!(stats.result_bytes, 0);
                assert_eq!(stats.result_slots, 0);
                assert_eq!(stats.snapshot_bytes, 0);
                assert_eq!(stats.scratch_bytes, 0);
                assert_eq!(stats.cancelled, 1);
            }
            // Shutdown must also remove a runtime-queued build without waiting
            // for the blocked worker, and release the full (unshrunk) credit.
            drop(scheduler);
            assert_eq!(usage.bytes.load(Ordering::Acquire), 0);
            assert_eq!(usage.slots.load(Ordering::Acquire), 0);
            release.send(()).unwrap();
            blocker.wait().unwrap();
        }
    }
    #[test]
    fn shutdown_drops_shrunk_ready_credit_but_not_receiver_held_heap() {
        let runtime = runtime();
        let (model, demand) = sparse_cells(3);
        let mut scheduler = MeshScheduler::new(Default::default(), runtime.executor());
        let usage = scheduler.shared.core.lock().unwrap().usage.clone();
        for index in 0..3 {
            scheduler.desire(demand_at(demand, index));
        }
        scheduler.tick(|d| capture(&model, d));
        wait(|| scheduler.stats().completed == 3);
        let held = scheduler.take_ready().unwrap();
        let owned = held.metrics.owned_result_bytes;
        assert!(owned < held.metrics.reserved_result_bytes);
        assert_eq!(scheduler.stats().result_bytes, 3 * owned);
        drop(scheduler);
        assert_eq!(usage.bytes.load(Ordering::Acquire), owned);
        assert_eq!(usage.slots.load(Ordering::Acquire), 1);
        let transferred = held.transfer();
        assert_eq!(usage.bytes.load(Ordering::Acquire), 0);
        assert_eq!(usage.slots.load(Ordering::Acquire), 0);
        assert!(!transferred.is_empty());
        drop(transferred);
        assert_eq!(usage.bytes.load(Ordering::Acquire), 0);
        assert_eq!(usage.slots.load(Ordering::Acquire), 0);
    }
    #[test]
    fn single_admission_autonomously_completes_more_than_two_cells() {
        let runtime = runtime();
        let (model, demand) = fixture();
        let mut scheduler = MeshScheduler::new(
            SchedulerLimits {
                result_slots: 8,
                ..Default::default()
            },
            runtime.executor(),
        );
        for i in 0..6 {
            assert!(scheduler.desire(demand_at(demand, i)));
        }
        assert_eq!(
            scheduler.admit_budgeted(6, Duration::MAX, |d| capture(&model, d)),
            6
        );
        // No poll/tick/take_ready between admission and six observed completions.
        wait(|| scheduler.stats().completed == 6);
        let stats = scheduler.stats();
        assert_eq!(stats.in_flight, 0);
        assert_eq!(stats.snapshot_bytes, 0);
        assert_eq!(stats.scratch_bytes, 0);
        assert!(stats.worker_replenishments >= 6);
        assert_eq!(stats.result_slots, 6);
        assert_eq!(stats.admitted, 6);
        assert!(stats.preparation_nanoseconds > 0);
        assert!(stats.build_nanoseconds > 0);
        for _ in 0..6 {
            let result = ready(&mut scheduler);
            assert!(scheduler.acknowledge(&result));
            drop(result);
        }
        assert_eq!(scheduler.stats().dirty, 0);
        assert_eq!(scheduler.stats().result_bytes, 0);
    }
    #[test]
    fn held_results_stop_and_drop_or_transfer_restarts_without_poll() {
        for transfer in [false, true] {
            let runtime = runtime();
            let (model, demand) = fixture();
            let mut scheduler = MeshScheduler::new(
                SchedulerLimits {
                    result_slots: 1,
                    ..Default::default()
                },
                runtime.executor(),
            );
            for i in 0..5 {
                scheduler.desire(demand_at(demand, i));
            }
            scheduler.tick(|d| capture(&model, d));
            let first = ready(&mut scheduler);
            wait(|| scheduler.stats().in_flight == 0 && scheduler.stats().prepared == 4);
            assert_eq!(scheduler.stats().completed, 1);
            assert_eq!(scheduler.stats().result_slots, 1);
            assert!(scheduler.acknowledge(&first));
            // acknowledge does not prematurely release a live artifact's credit.
            assert_eq!(scheduler.stats().result_slots, 1);
            if transfer {
                let owned = first.transfer();
                assert!(owned.memory().owned_capacity_bytes > 0);
                drop(owned);
            } else {
                drop(first);
            }
            wait(|| scheduler.stats().completed == 2);
            for completed in 3..=5 {
                let result = ready(&mut scheduler);
                assert!(scheduler.acknowledge(&result));
                drop(result);
                wait(|| scheduler.stats().completed == completed);
            }
            let result = ready(&mut scheduler);
            assert!(scheduler.acknowledge(&result));
            drop(result);
            assert_eq!(scheduler.stats().result_slots, 0);
        }
    }
    #[test]
    fn global_capacity_release_restarts_without_host_tick() {
        let runtime = bootstarp_tasks::TaskScheduler::new(bootstarp_tasks::TaskLimits {
            workers: 2,
            background_workers: 1,
            outstanding: 2,
            background_outstanding: 1,
        })
        .unwrap();
        let tasks = runtime.executor();
        let (start, started) = std::sync::mpsc::channel();
        let (release, gate) = std::sync::mpsc::channel();
        let blocker = tasks
            .submit(TaskClass::Background, move |_| {
                start.send(()).unwrap();
                gate.recv_timeout(Duration::from_secs(20)).unwrap();
            })
            .unwrap();
        started.recv_timeout(Duration::from_secs(20)).unwrap();
        let (model, demand) = fixture();
        let mut scheduler = MeshScheduler::new(Default::default(), tasks);
        scheduler.desire(demand);
        scheduler.tick(|d| capture(&model, d));
        assert_eq!(
            scheduler.blocked(demand.key).unwrap().kind,
            BudgetKind::GlobalTasks
        );
        assert_eq!(scheduler.stats().admitted, 1);
        release.send(()).unwrap();
        blocker.wait().unwrap();
        wait(|| scheduler.stats().completed == 1);
        let result = ready(&mut scheduler);
        assert!(scheduler.acknowledge(&result));
    }
    #[test]
    fn zero_budgets_are_recoverable_without_replanning() {
        for kind in [
            BudgetKind::Snapshot,
            BudgetKind::Scratch,
            BudgetKind::ResultBytes,
            BudgetKind::Queue,
            BudgetKind::InFlight,
            BudgetKind::ResultSlots,
        ] {
            let runtime = runtime();
            let (model, demand) = fixture();
            let mut limits = SchedulerLimits::default();
            match kind {
                BudgetKind::Snapshot => limits.snapshot_bytes = 0,
                BudgetKind::Scratch => limits.scratch_bytes = 0,
                BudgetKind::ResultBytes => limits.result_bytes = 0,
                BudgetKind::Queue => limits.queued = 0,
                BudgetKind::InFlight => limits.in_flight = 0,
                BudgetKind::ResultSlots => limits.result_slots = 0,
                _ => unreachable!(),
            }
            let mut scheduler = MeshScheduler::new(limits, runtime.executor());
            scheduler.desire(demand);
            scheduler.tick(|d| capture(&model, d));
            wait(|| {
                scheduler
                    .blocked(demand.key)
                    .is_some_and(|blocked| blocked.kind == kind)
            });
            assert_eq!(scheduler.stats().completed, 0);
            assert_eq!(scheduler.stats().dirty, 1);
            let admitted = scheduler.stats().admitted;
            scheduler.set_limits(Default::default());
            if admitted == 0 {
                scheduler.tick(|d| capture(&model, d));
            }
            wait(|| scheduler.stats().completed == 1);
            assert_eq!(
                scheduler.stats().admitted,
                1,
                "prepared input must not be recaptured"
            );
            let result = ready(&mut scheduler);
            assert!(scheduler.acknowledge(&result));
            drop(result);
            assert_eq!(scheduler.stats().dirty, 0);
        }
    }
    #[test]
    fn metadata_admission_preserves_existing_dirty_and_retries_new_keys() {
        let runtime = runtime();
        let (_, demand) = fixture();
        let mut scheduler = MeshScheduler::new(
            SchedulerLimits {
                desired_cells: 1,
                ..Default::default()
            },
            runtime.executor(),
        );
        assert!(scheduler.desire(demand));
        assert!(!scheduler.desire(demand_at(demand, 1)));
        scheduler.set_limits(SchedulerLimits {
            desired_cells: 0,
            ..Default::default()
        });
        assert!(scheduler.desire(CellDemand {
            revision: 9,
            ..demand
        }));
        assert_eq!(scheduler.stats().desired_cells, 1);
        assert_eq!(scheduler.stats().dirty, 1);
        scheduler.remove_cell(demand.key);
        scheduler.set_limits(Default::default());
        assert!(scheduler.desire(demand_at(demand, 1)));
    }
    #[test]
    fn continuous_same_configuration_edits_do_not_starve_frozen_revision() {
        let runtime = runtime();
        let (mut model, mut demand) = fixture();
        let mut scheduler = MeshScheduler::new(Default::default(), runtime.executor());
        let mut revisions = Vec::new();
        for iteration in 0..8 {
            demand.revision = model.version();
            scheduler.desire(demand);
            scheduler.tick(|d| capture(&model, d));
            let frozen = demand.revision;
            for material in 2..6 {
                let mut edit = model.begin_edit();
                edit.set(IVec3::splat(6), Symbol::new(1, material)).unwrap();
                edit.publish();
                demand.revision = model.version();
                assert!(scheduler.desire(demand));
            }
            let result = ready(&mut scheduler);
            assert_eq!(result.artifact().identity().revision, frozen);
            assert!(scheduler.acknowledge(&result));
            revisions.push(frozen);
            drop(result);
            assert_eq!(scheduler.stats().dirty, 1, "edit {iteration}");
        }
        assert!(revisions.windows(2).all(|r| r[0] < r[1]));
        scheduler.tick(|d| capture(&model, d));
        let result = ready(&mut scheduler);
        assert_eq!(result.artifact().identity().revision, model.version());
        assert!(scheduler.acknowledge(&result));
        assert_eq!(scheduler.stats().dirty, 0);
    }
    #[test]
    fn invalid_and_panicking_capture_do_not_starve_valid_work() {
        let runtime = runtime();
        let (model, demand) = fixture();
        let mut scheduler = MeshScheduler::new(Default::default(), runtime.executor());
        scheduler.desire(demand);
        scheduler.desire(demand_at(demand, 1));
        scheduler.tick(|d| {
            if d.key == demand.key {
                Err(VoxelSceneError::InvalidArtifact)
            } else {
                capture(&model, d)
            }
        });
        let result = ready(&mut scheduler);
        assert_eq!(result.key.cell, CellCoord(IVec3::X));
        assert_eq!(
            scheduler.failure(demand.key),
            Some(WorkerFailure::InvalidInput)
        );
        assert!(scheduler.acknowledge(&result));
    }
    #[test]
    fn deletion_generation_reuse_config_and_dropped_results_preserve_lifecycle() {
        let runtime = runtime();
        let (model, demand) = fixture();
        let mut scheduler = MeshScheduler::new(Default::default(), runtime.executor());
        scheduler.desire(demand);
        scheduler.tick(|d| capture(&model, d));
        scheduler.remove_entity(demand.key.entity);
        wait(|| scheduler.stats().in_flight == 0);
        assert!(scheduler.take_ready().is_none());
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
        scheduler.tick(|d| capture(&model, d));
        drop(ready(&mut scheduler));
        wait(|| {
            scheduler.shared.core.lock().unwrap().desired[&replacement.key]
                .held
                .is_none()
        });
        assert_eq!(scheduler.stats().dirty, 1);
        scheduler.tick(|d| capture(&model, d));
        let old = ready(&mut scheduler);
        scheduler.desire(CellDemand {
            config: BuildConfig {
                revision: 1,
                ..Default::default()
            },
            ..replacement
        });
        assert!(!scheduler.acknowledge(&old));
        drop(old);
        scheduler.tick(|d| capture(&model, d));
        let new = ready(&mut scheduler);
        assert_eq!(new.artifact().identity().config.revision, 1);
        assert!(scheduler.acknowledge(&new));
    }
    #[test]
    fn shutdown_unregisters_and_has_no_core_cycle_or_retained_credit() {
        let runtime = runtime();
        let (model, demand) = fixture();
        let mut scheduler = MeshScheduler::new(Default::default(), runtime.executor());
        let weak = Arc::downgrade(&scheduler.shared);
        let usage = scheduler.shared.core.lock().unwrap().usage.clone();
        for i in 0..8 {
            scheduler.desire(demand_at(demand, i));
        }
        scheduler.tick(|d| capture(&model, d));
        drop(scheduler);
        wait(|| weak.upgrade().is_none());
        assert_eq!(usage.slots.load(Ordering::Acquire), 0);
        assert_eq!(usage.bytes.load(Ordering::Acquire), 0);
    }
    #[test]
    fn runtime_cancellation_and_stage_panics_release_domain_credit() {
        let cancel = BuildCancellation::default();
        let cancellation = bootstarp_tasks::Cancellation::default();
        let combined = cancel.with_runtime(cancellation.clone());
        cancellation.cancel();
        assert!(combined.check().is_err());
        assert!(matches!(
            guarded(|| panic!("injected worker panic")),
            Err(WorkerFailure::Panicked)
        ));
        let runtime = runtime();
        let (model, demand) = fixture();
        let mut scheduler = MeshScheduler::new(Default::default(), runtime.executor());
        scheduler.desire(demand);
        scheduler.tick(|d| capture(&model, d));
        drop(runtime);
        scheduler.poll();
        assert_eq!(scheduler.stats().in_flight, 0);
        assert_eq!(scheduler.stats().scratch_bytes, 0);
    }
    #[test]
    fn host_time_budget_zero_does_no_capture_and_later_resumes() {
        let runtime = runtime();
        let (model, demand) = fixture();
        let mut scheduler = MeshScheduler::new(Default::default(), runtime.executor());
        scheduler.desire(demand);
        assert_eq!(
            scheduler.admit_budgeted(8, Duration::ZERO, |_| panic!("zero host budget")),
            0
        );
        assert_eq!(
            scheduler.admit_budgeted(8, Duration::MAX, |d| capture(&model, d)),
            1
        );
        wait(|| scheduler.stats().completed == 1);
    }
    #[test]
    fn requested_layout_peaks_stay_inside_all_budgets() {
        let runtime = runtime();
        let (model, demand) = fixture();
        let limits = SchedulerLimits {
            result_slots: 1,
            ..Default::default()
        };
        let mut scheduler = MeshScheduler::new(limits, runtime.executor());
        for i in 0..8 {
            scheduler.desire(demand_at(demand, i));
        }
        scheduler.tick(|d| capture(&model, d));
        for _ in 0..8 {
            let result = ready(&mut scheduler);
            assert!(scheduler.acknowledge(&result));
            drop(result);
        }
        let stats = scheduler.stats();
        assert!(stats.snapshot_high_water_bytes <= limits.snapshot_bytes);
        assert!(stats.source_high_water_bytes <= limits.snapshot_bytes);
        assert!(stats.scratch_high_water_bytes <= limits.scratch_bytes);
        assert!(stats.result_high_water_bytes <= limits.result_bytes);
        assert!(stats.prepared_high_water <= limits.queued);
        assert_eq!(stats.snapshot_bytes, 0);
        assert_eq!(stats.scratch_bytes, 0);
    }
    #[test]
    fn bounded_build_plan_covers_actual_capacities_and_cancels() {
        let (model, demand) = fixture();
        let input = capture(&model, demand).unwrap();
        let plan = CellBuildPlan::for_input(&input).unwrap();
        let mut worker = CellMesher::default();
        let result = worker
            .build_bounded(&input, &plan, &BuildCancellation::default())
            .unwrap();
        assert!(worker.scratch_memory().owned_capacity_bytes <= plan.scratch_bytes);
        assert!(result.memory().owned_capacity_bytes + 2 * size_of::<usize>() <= plan.result_bytes);
        let cancellation = BuildCancellation::default();
        cancellation.cancel();
        assert!(matches!(
            worker.build_bounded(&input, &plan, &cancellation),
            Err(VoxelSceneError::Cancelled)
        ));
    }

    #[test]
    fn cancellation_is_observed_after_sampling_started_and_inside_sort() {
        let (model, demand) = fixture();
        let input = capture(&model, demand).unwrap();
        let plan = CellBuildPlan::for_input(&input).unwrap();
        let mut worker = CellMesher::default();
        let cancellation = BuildCancellation::after_checks(1100);
        assert!(matches!(
            worker.build_bounded(&input, &plan, &cancellation),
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
            .build_bounded(&input, &plan, &BuildCancellation::default())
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
    #[test]
    fn worker_errors_panics_and_cancellation_return_credit_then_continue() {
        for fault in [
            WorkerFailure::BuildFailed,
            WorkerFailure::Panicked,
            WorkerFailure::Cancelled,
            WorkerFailure::Disconnected,
        ] {
            let runtime = runtime();
            let (model, demand) = fixture();
            let mut scheduler = MeshScheduler::new(
                SchedulerLimits {
                    result_slots: 0,
                    ..Default::default()
                },
                runtime.executor(),
            );
            for i in 0..3 {
                scheduler.desire(demand_at(demand, i));
            }
            scheduler.tick(|d| capture(&model, d));
            wait(|| scheduler.stats().prepared == 3 && scheduler.stats().in_flight == 0);
            {
                let mut core = scheduler.shared.core.lock().unwrap();
                let first = &mut core.prepared[0].admission;
                first.fault = Some(fault);
            }
            scheduler.set_limits(Default::default());
            wait(|| scheduler.stats().completed == 2 && scheduler.stats().in_flight == 0);
            let stats = scheduler.stats();
            assert_eq!(stats.snapshot_bytes, 0);
            assert_eq!(stats.scratch_bytes, 0);
            assert_eq!(stats.result_slots, 2);
            {
                let core = scheduler.shared.core.lock().unwrap();
                assert_eq!(
                    stats.result_bytes,
                    core.ready
                        .iter()
                        .map(|result| result.metrics.owned_result_bytes)
                        .sum()
                );
            }
            assert_eq!(stats.cancelled + stats.failures, 1);
            while let Some(result) = scheduler.take_ready() {
                assert!(scheduler.acknowledge(&result));
                drop(result);
            }
            assert_eq!(scheduler.stats().result_slots, 0);
            assert_eq!(scheduler.stats().result_bytes, 0);
        }
    }
    #[test]
    fn invisible_work_eventually_beats_continuous_visible_load() {
        let runtime = runtime();
        let (model, demand) = fixture();
        let mut scheduler = MeshScheduler::new(
            SchedulerLimits {
                queued: 1,
                in_flight: 1,
                result_slots: 1,
                ..Default::default()
            },
            runtime.executor(),
        );
        scheduler.desire(demand);
        let mut finished = None;
        for tick in 0..100 {
            let visible = CellDemand {
                priority: BuildPriority {
                    visible: true,
                    urgency: 255,
                },
                ..demand_at(demand, tick + 1)
            };
            scheduler.desire(visible);
            scheduler.tick(|d| capture(&model, d));
            let result = ready(&mut scheduler);
            if result.key == demand.key {
                finished = Some(tick);
            }
            assert!(scheduler.acknowledge(&result));
            drop(result);
            if finished.is_some() {
                break;
            }
        }
        assert!(finished.is_some_and(|tick| tick <= 64));
    }
    #[test]
    fn capture_panic_releases_the_pre_capture_source_reservation() {
        let runtime = runtime();
        let (_, demand) = fixture();
        let mut scheduler = MeshScheduler::new(Default::default(), runtime.executor());
        scheduler.desire(demand);
        scheduler.tick(|_| panic!("injected capture panic"));
        assert_eq!(scheduler.failure(demand.key), Some(WorkerFailure::Panicked));
        assert_eq!(scheduler.stats().snapshot_bytes, 0);
        assert_eq!(scheduler.stats().source_bytes, 0);
    }
    #[test]
    fn reverse_cell_completion_keeps_independent_lifecycle_tokens() {
        let runtime = runtime();
        let (model, demand) = fixture();
        let mut scheduler = MeshScheduler::new(
            SchedulerLimits {
                result_slots: 0,
                ..Default::default()
            },
            runtime.executor(),
        );
        for i in 0..3 {
            scheduler.desire(demand_at(demand, i));
        }
        scheduler.tick(|d| capture(&model, d));
        wait(|| scheduler.stats().prepared == 3 && scheduler.stats().in_flight == 0);
        scheduler
            .shared
            .core
            .lock()
            .unwrap()
            .prepared
            .make_contiguous()
            .sort_by_key(|p| std::cmp::Reverse(p.admission.demand.key.cell.0.x));
        scheduler.set_limits(SchedulerLimits {
            in_flight: 1,
            ..Default::default()
        });
        for i in (0..3).rev() {
            let result = ready(&mut scheduler);
            assert_eq!(result.key, demand_at(demand, i).key);
            assert!(scheduler.acknowledge(&result));
            assert!(!scheduler.acknowledge(&result));
            drop(result);
        }
        assert_eq!(scheduler.stats().dirty, 0);
    }
    #[test]
    fn permanent_oversize_parks_and_releases_prepared_source() {
        let runtime = runtime();
        let (model, demand) = fixture();
        let mut scheduler = MeshScheduler::new(
            SchedulerLimits {
                result_bytes: 1,
                ..Default::default()
            },
            runtime.executor(),
        );
        scheduler.desire(demand);
        scheduler.tick(|d| capture(&model, d));
        wait(|| {
            scheduler
                .blocked(demand.key)
                .is_some_and(|b| b.kind == BudgetKind::ResultBytes)
        });
        let blocked = scheduler
            .park_oversized(demand.key)
            .expect("exact oversized plan can be parked");
        assert!(blocked.required > blocked.limit);
        assert_eq!(scheduler.stats().desired_cells, 0);
        assert_eq!(scheduler.stats().snapshot_bytes, 0);
        assert_eq!(scheduler.stats().prepared, 0);
        scheduler.set_limits(Default::default());
        scheduler.desire(demand);
        scheduler.tick(|d| capture(&model, d));
        let result = ready(&mut scheduler);
        assert!(scheduler.acknowledge(&result));
    }
    #[test]
    fn cached_plan_rejects_foreign_input_and_mutated_bounds_without_rescanning() {
        let (model, demand) = fixture();
        let input = capture(&model, demand).unwrap().into_local();
        let other = capture(&model, demand).unwrap().into_local();
        let plan = CellBuildPlan::for_input(&input).unwrap();
        assert!(matches!(
            CellMesher::default().build_bounded(&other, &plan, &BuildCancellation::default()),
            Err(VoxelSceneError::InvalidArtifact)
        ));
        let mut tampered = plan.clone();
        tampered.triangles = 0;
        assert!(matches!(
            CellMesher::default().build_bounded(&input, &tampered, &BuildCancellation::default()),
            Err(VoxelSceneError::InvalidArtifact)
        ));
        CellMesher::default()
            .build_bounded(&input.clone(), &plan, &BuildCancellation::default())
            .unwrap();
    }
    #[test]
    fn cancellation_removes_runtime_queued_prepare_before_worker_is_released() {
        let runtime = bootstarp_tasks::TaskScheduler::new(bootstarp_tasks::TaskLimits {
            workers: 2,
            background_workers: 1,
            outstanding: 8,
            background_outstanding: 4,
        })
        .unwrap();
        let tasks = runtime.executor();
        let (start, started) = std::sync::mpsc::channel();
        let (release, gate) = std::sync::mpsc::channel();
        let blocker = tasks
            .submit(TaskClass::Background, move |_| {
                start.send(()).unwrap();
                gate.recv_timeout(Duration::from_secs(20)).unwrap();
            })
            .unwrap();
        started.recv_timeout(Duration::from_secs(20)).unwrap();
        let (model, demand) = fixture();
        let mut scheduler = MeshScheduler::new(Default::default(), tasks);
        scheduler.desire(demand);
        scheduler.tick(|d| capture(&model, d));
        assert_eq!(scheduler.stats().in_flight, 1);
        scheduler.remove_entity(demand.key.entity);
        wait(|| scheduler.stats().in_flight == 0);
        assert_eq!(scheduler.stats().snapshot_bytes, 0);
        assert_eq!(scheduler.stats().scratch_bytes, 0);
        assert_eq!(scheduler.stats().completed, 0);
        assert_eq!(scheduler.stats().cancelled, 1);
        release.send(()).unwrap();
        blocker.wait().unwrap();
    }
}

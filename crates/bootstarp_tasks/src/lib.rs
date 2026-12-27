//! Runtime-owned execution shared by logic ticks, render frames and background work.
//!
//! The host keeps one `TaskScheduler` and distributes cloneable `TaskExecutor`s.
//! Logic and render jobs share FIFO dispatch priority over queued background work.
//! Rayon does not guarantee execution-start or completion order after dispatch.
//! Background admission leaves both worker and outstanding-task capacity for ticks.
//! Completion dispatches queued jobs without a host tick. Running jobs are not
//! preempted: keep work bounded and observe the supplied cancellation token.
//!
//! A typed `TaskGroup` joins only its jobs, in submission order, including after
//! failure. Dropping a group cancels its jobs. Join on a host thread, not on this
//! pool's workers (`WorkerWait` prevents blocking the pool on itself). Inputs must
//! be owned or immutable; apply returned results at the world's owning boundary.
//!
//! Outstanding slots cover queued/running work and retained completion handles.
//! A slot is returned after both work and handle release their lease. `try_take`
//! does not drop the handle. Dropping an individual handle detaches its work;
//! cancel explicitly to remove queued work. Received values become caller-owned.
//! Slots do not bound payload bytes or RSS; domain owners must budget those.
//!
//! Dropping the host-only scheduler closes admission, cancels queued work, signals
//! running work, and waits for it. Non-cooperative tasks can delay shutdown.
//! Panic recovery requires unwinding; process abort and OOM are not recoverable.

use std::{
    collections::VecDeque,
    marker::PhantomData,
    panic::{AssertUnwindSafe, catch_unwind},
    rc::Rc,
    sync::{
        Arc, Condvar, Mutex, Weak,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, TryRecvError},
    },
};

pub const WORKER_STACK_BYTES: usize = 2 * 1024 * 1024;

#[derive(Clone, Copy, Debug)]
pub struct TaskLimits {
    pub workers: usize,
    pub background_workers: usize,
    pub outstanding: usize,
    pub background_outstanding: usize,
}

impl Default for TaskLimits {
    fn default() -> Self {
        Self {
            workers: 4,
            background_workers: 2,
            outstanding: 1024,
            background_outstanding: 512,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TaskClass {
    Logic,
    Render,
    Background,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkerScope {
    Shared,
    All,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TaskError {
    Capacity { required: usize, limit: usize },
    Closed,
    Cancelled,
    Panicked,
    Disconnected,
    WorkerWait,
}

#[derive(Clone, Default)]
pub struct Cancellation(Arc<AtomicBool>);

impl Cancellation {
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Release);
    }

    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

struct Job {
    class: TaskClass,
    cancellation: Cancellation,
    run: Box<dyn FnOnce() + Send>,
    // Keep the work's credit until runtime running accounting has been returned.
    _lease: Arc<Lease>,
}

#[derive(Default)]
struct State {
    queue: VecDeque<Job>,
    active: Vec<Cancellation>,
    exclusive: bool,
    finishing: usize,
    background: usize,
    outstanding: usize,
    background_outstanding: usize,
    closed: bool,
}

struct Shared {
    pool: rayon::ThreadPool,
    limits: TaskLimits,
    state: Mutex<State>,
    idle: Condvar,
    observers: Mutex<Vec<Weak<WakeObserver>>>,
}

#[derive(Default)]
struct WakeState {
    callback: Option<Arc<dyn Fn() + Send + Sync>>,
    pending: bool,
    scheduled: bool,
}

struct WakeObserver {
    runtime: Weak<Shared>,
    state: Mutex<WakeState>,
}

impl WakeObserver {
    fn notify(self: &Arc<Self>) {
        let mut state = self.state.lock().unwrap();
        if state.callback.is_none() {
            return;
        }
        state.pending = true;
        if state.scheduled {
            return;
        }
        state.scheduled = true;
        drop(state);
        self.schedule();
    }

    fn schedule(self: &Arc<Self>) {
        if let Some(runtime) = self.runtime.upgrade() {
            let observer = Arc::downgrade(self);
            runtime.pool.spawn(move || {
                if let Some(observer) = observer.upgrade() {
                    observer.run();
                }
            });
        }
    }

    fn run(self: &Arc<Self>) {
        let callback = {
            let mut state = self.state.lock().unwrap();
            state.pending = false;
            state.callback.clone()
        };
        if let Some(callback) = callback {
            // User panics must not poison runtime/observer state or kill dispatch.
            let _ = catch_unwind(AssertUnwindSafe(|| callback()));
        }
        let mut state = self.state.lock().unwrap();
        if state.pending && state.callback.is_some() {
            // Yield to the pool after exactly one call: never recurse or spin.
            drop(state);
            self.schedule();
        } else {
            state.scheduled = false;
        }
    }
}

/// RAII registration for advisory completion/capacity/closure notifications.
///
/// Callbacks run asynchronously on the existing runtime pool, without runtime or
/// observer locks, and must be short and nonblocking (never wait for pool work).
/// Calls for one registration are serialized; concurrent events are coalesced.
/// A notification is not a reservation: retry `submit`, stopping on `Capacity`
/// or `Closed`. Registration includes an initial notification, so registering
/// before **or after** a failed admission cannot lose an earlier credit return.
/// Every bounded domain job must still be submitted through the executor.
///
/// Dropping/closing prevents future calls; a callback already acquired by a
/// worker may finish after close. Close never waits, including from a callback.
/// The runtime holds only a weak reference to the registration. Prefer capturing
/// a `WeakTaskExecutor` and weak domain owner to avoid application-owned cycles.
/// Shutdown emits a final advisory wake; close registrations when no longer used.
#[must_use = "keep the registration alive to receive capacity notifications"]
pub struct CapacityWake(Arc<WakeObserver>);

impl CapacityWake {
    /// Request an advisory retry, for example after returning a domain-owned credit.
    ///
    /// Notifications are coalesced with runtime events and other calls to `wake`.
    /// The callback runs asynchronously and serially on the existing runtime pool,
    /// never inline or under runtime/observer locks. Calling this from the callback
    /// requests a later invocation rather than recursing. This reserves no capacity
    /// and is a no-op after `close`; an already acquired callback may still finish.
    pub fn wake(&self) {
        self.0.notify();
    }

    pub fn close(&self) {
        let callback = {
            let mut state = self.0.state.lock().unwrap();
            state.pending = false;
            state.callback.take()
        };
        if let Some(runtime) = self.0.runtime.upgrade() {
            let observer = Arc::downgrade(&self.0);
            runtime.observers.lock().unwrap().retain(|registered| {
                !Weak::ptr_eq(registered, &observer) && registered.strong_count() != 0
            });
        }
        // Captured objects may release leases or unregister other observers.
        drop(callback);
    }
}

impl Drop for CapacityWake {
    fn drop(&mut self) {
        self.close();
    }
}

struct Lease(Arc<Shared>, TaskClass);

impl Drop for Lease {
    fn drop(&mut self) {
        let mut state = self.0.state.lock().unwrap();
        state.outstanding -= 1;
        state.background_outstanding -= usize::from(self.1 == TaskClass::Background);
        drop(state);
        self.0.notify_capacity();
    }
}

pub struct TaskHandle<Value> {
    receiver: Receiver<Result<Value, TaskError>>,
    cancellation: Cancellation,
    _lease: Arc<Lease>,
}

impl<Value> TaskHandle<Value> {
    pub fn cancel(&self) {
        self.cancellation.cancel();
        self._lease.0.cancel_pending(&self.cancellation);
    }

    pub fn wait(self) -> Result<Value, TaskError> {
        if self._lease.0.pool.current_thread_index().is_some() {
            return Err(TaskError::WorkerWait);
        }
        self.receiver.recv().unwrap_or(Err(TaskError::Disconnected))
    }

    pub fn try_take(&self) -> Result<Option<Value>, TaskError> {
        match self.receiver.try_recv() {
            Ok(result) => result.map(Some),
            Err(TryRecvError::Empty) => Ok(None),
            Err(TryRecvError::Disconnected) => Err(TaskError::Disconnected),
        }
    }
}

pub struct TaskGroup<Value> {
    executor: TaskExecutor,
    class: TaskClass,
    handles: Vec<TaskHandle<Value>>,
}

impl<Value: Send + 'static> TaskGroup<Value> {
    pub fn submit(
        &mut self,
        task: impl FnOnce(Cancellation) -> Value + Send + 'static,
    ) -> Result<(), TaskError> {
        self.handles.push(self.executor.submit(self.class, task)?);
        Ok(())
    }

    pub fn wait(mut self) -> Result<Vec<Value>, TaskError> {
        let mut values = Vec::with_capacity(self.handles.len());
        let mut failure = None;
        for handle in self.handles.drain(..) {
            match handle.wait() {
                Ok(value) => values.push(value),
                Err(error) => {
                    failure.get_or_insert(error);
                }
            }
        }
        failure.map_or(Ok(values), Err)
    }

    pub fn cancel(&self) {
        for handle in &self.handles {
            handle.cancel();
        }
    }
}

impl<Value> Drop for TaskGroup<Value> {
    fn drop(&mut self) {
        for handle in &self.handles {
            handle.cancel();
        }
    }
}

#[derive(Clone)]
pub struct TaskExecutor(Arc<Shared>);

/// Non-owning executor reference suitable for continuation captures.
#[derive(Clone)]
pub struct WeakTaskExecutor(Weak<Shared>);

impl WeakTaskExecutor {
    pub fn upgrade(&self) -> Option<TaskExecutor> {
        self.0.upgrade().map(TaskExecutor)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct TaskStats {
    pub workers: usize,
    pub queued: usize,
    pub running: usize,
    pub background_running: usize,
    pub outstanding: usize,
    pub background_outstanding: usize,
}

impl TaskExecutor {
    pub fn downgrade(&self) -> WeakTaskExecutor {
        WeakTaskExecutor(Arc::downgrade(&self.0))
    }

    /// Register a serialized, nonblocking continuation; see `CapacityWake`.
    pub fn on_capacity_available(
        &self,
        callback: impl Fn() + Send + Sync + 'static,
    ) -> Result<CapacityWake, TaskError> {
        let observer = Arc::new(WakeObserver {
            runtime: Arc::downgrade(&self.0),
            state: Mutex::new(WakeState {
                callback: Some(Arc::new(callback)),
                ..WakeState::default()
            }),
        });
        let state = self.0.state.lock().unwrap();
        if state.closed {
            return Err(TaskError::Closed);
        }
        self.0
            .observers
            .lock()
            .unwrap()
            .push(Arc::downgrade(&observer));
        drop(state);
        // Insertion precedes the initial wake. A racing release either sees the
        // observer or is covered by this wake; pending/scheduled closes the
        // callback-return race without polling.
        observer.notify();
        Ok(CapacityWake(observer))
    }

    pub fn group<Value>(&self, class: TaskClass) -> TaskGroup<Value> {
        TaskGroup {
            executor: self.clone(),
            class,
            handles: Vec::new(),
        }
    }

    pub fn limits(&self) -> TaskLimits {
        self.0.limits
    }

    pub fn try_install_logic<Value: Send>(
        &self,
        scope: WorkerScope,
        task: impl FnOnce() -> Value + Send,
    ) -> Result<Value, TaskError> {
        let mut state = self.0.state.lock().unwrap();
        if state.closed {
            return Err(TaskError::Closed);
        }
        let exclusive = scope == WorkerScope::All;
        let nested = self.0.pool.current_thread_index().is_some();
        if nested && (!exclusive || state.exclusive) {
            drop(state);
            return catch_unwind(AssertUnwindSafe(task)).map_err(|_| TaskError::Panicked);
        }
        // 借用的任务不能排入 'static 队列，要求全池的任务也不能等待其他任务退出。
        let limit = self.0.limits.workers;
        let busy = if state.exclusive {
            limit
        } else {
            state.active.len()
        };
        let ahead = state
            .queue
            .iter()
            .filter(|j| j.class != TaskClass::Background)
            .count();
        let required = busy + ahead + if exclusive { limit } else { 1 };
        if required > limit {
            return Err(TaskError::Capacity { required, limit });
        }
        let lease = self.0.reserve(&mut state, TaskClass::Logic)?;
        let cancellation = Cancellation::default();
        state.exclusive = exclusive;
        state.active.push(cancellation.clone());
        drop(state);
        let result = catch_unwind(AssertUnwindSafe(|| {
            self.0.pool.install(|| {
                #[cfg(feature = "tracy")]
                let _zone = tracy_client::span!("Task.Logic");
                task()
            })
        }));
        self.0.finish(&cancellation, lease);
        result.map_err(|_| TaskError::Panicked)
    }

    pub fn submit<Value: Send + 'static>(
        &self,
        class: TaskClass,
        task: impl FnOnce(Cancellation) -> Value + Send + 'static,
    ) -> Result<TaskHandle<Value>, TaskError> {
        let mut state = self.0.state.lock().unwrap();
        let lease = self.0.reserve(&mut state, class)?;
        let task_lease = lease.clone();
        let cancellation = Cancellation::default();
        let task_cancellation = cancellation.clone();
        let (sender, receiver) = mpsc::sync_channel(1);
        state.queue.push_back(Job {
            class,
            cancellation: cancellation.clone(),
            run: Box::new(move || {
                let result = if task_cancellation.is_cancelled() {
                    // A terminal result must not precede destruction of unused
                    // client captures; isolate their panics just like execution.
                    catch_unwind(AssertUnwindSafe(|| drop(task)))
                        .map(|()| Err(TaskError::Cancelled))
                        .unwrap_or(Err(TaskError::Panicked))
                } else {
                    catch_unwind(AssertUnwindSafe(|| task(task_cancellation)))
                        .map_err(|_| TaskError::Panicked)
                };
                let _ = sender.send(result);
            }),
            _lease: task_lease,
        });
        drop(state);
        self.0.dispatch();
        Ok(TaskHandle {
            receiver,
            cancellation,
            _lease: lease,
        })
    }

    pub fn stats(&self) -> TaskStats {
        let state = self.0.state.lock().unwrap();
        TaskStats {
            workers: self.0.limits.workers,
            queued: state.queue.len(),
            running: state.active.len(),
            background_running: state.background,
            outstanding: state.outstanding,
            background_outstanding: state.background_outstanding,
        }
    }
}

impl Shared {
    fn reserve(
        self: &Arc<Self>,
        state: &mut State,
        class: TaskClass,
    ) -> Result<Arc<Lease>, TaskError> {
        if state.closed {
            return Err(TaskError::Closed);
        }
        if state.outstanding >= self.limits.outstanding {
            return Err(TaskError::Capacity {
                required: state.outstanding + 1,
                limit: self.limits.outstanding,
            });
        }
        if class == TaskClass::Background
            && state.background_outstanding >= self.limits.background_outstanding
        {
            return Err(TaskError::Capacity {
                required: state.background_outstanding + 1,
                limit: self.limits.background_outstanding,
            });
        }
        state.outstanding += 1;
        state.background_outstanding += usize::from(class == TaskClass::Background);
        Ok(Arc::new(Lease(self.clone(), class)))
    }

    fn finish(self: &Arc<Self>, cancellation: &Cancellation, lease: Arc<Lease>) {
        let mut state = self.state.lock().unwrap();
        state.exclusive = false;
        state
            .active
            .retain(|active| !Arc::ptr_eq(&active.0, &cancellation.0));
        state.background -= usize::from(lease.1 == TaskClass::Background);
        state.finishing += 1;
        drop(state);
        drop(lease);
        let mut state = self.state.lock().unwrap();
        state.finishing -= 1;
        self.idle.notify_all();
        drop(state);
        self.dispatch();
        self.notify_capacity();
    }

    fn notify_capacity(&self) {
        let observers = {
            let mut observers = self.observers.lock().unwrap();
            let live: Vec<_> = observers.iter().filter_map(Weak::upgrade).collect();
            observers.retain(|observer| observer.strong_count() != 0);
            live
        };
        for observer in observers {
            observer.notify();
        }
    }

    fn cancel_pending(&self, cancellation: &Cancellation) {
        let mut state = self.state.lock().unwrap();
        let job = state
            .queue
            .iter()
            .position(|job| Arc::ptr_eq(&job.cancellation.0, &cancellation.0))
            .and_then(|index| state.queue.remove(index));
        drop(state);
        if let Some(job) = job {
            (job.run)();
            drop(job._lease);
            self.notify_capacity();
        }
    }

    fn dispatch(self: &Arc<Self>) {
        let mut state = self.state.lock().unwrap();
        while !state.closed && !state.exclusive && state.active.len() < self.limits.workers {
            let next = state
                .queue
                .iter()
                .position(|job| job.class != TaskClass::Background)
                .or_else(|| {
                    (state.background < self.limits.background_workers)
                        .then(|| {
                            state
                                .queue
                                .iter()
                                .position(|job| job.class == TaskClass::Background)
                        })
                        .flatten()
                });
            let Some(index) = next else { break };
            let job = state.queue.remove(index).unwrap();
            state.background += usize::from(job.class == TaskClass::Background);
            state.active.push(job.cancellation.clone());
            let shared = self.clone();
            self.pool.spawn(move || {
                {
                    #[cfg(feature = "tracy")]
                    let _zone = match job.class {
                        TaskClass::Logic => tracy_client::span!("Task.Logic"),
                        TaskClass::Render => tracy_client::span!("Task.Render"),
                        TaskClass::Background => tracy_client::span!("Task.Background"),
                    };
                    (job.run)();
                }
                shared.finish(&job.cancellation, job._lease);
            });
        }
    }
}

pub struct TaskScheduler {
    executor: TaskExecutor,
    _host_thread: PhantomData<Rc<()>>,
}

impl TaskScheduler {
    pub fn new(limits: TaskLimits) -> Result<Self, String> {
        if limits.workers == 0
            || limits.background_workers >= limits.workers
            || limits.outstanding == 0
            || limits.background_outstanding >= limits.outstanding
        {
            return Err("workers and outstanding must be positive; background must leave worker and outstanding capacity for tick tasks".into());
        }
        let pool = rayon::ThreadPoolBuilder::new();
        #[cfg(feature = "tracy")]
        let pool = pool.start_handler(|i| {
            tracy_client::Client::start().set_thread_name(&format!("game-worker-{i}"));
        });
        let pool = pool
            .num_threads(limits.workers)
            .stack_size(WORKER_STACK_BYTES)
            .thread_name(|index| format!("game-worker-{index}"))
            .build()
            .map_err(|error| error.to_string())?;
        Ok(Self {
            _host_thread: PhantomData,
            executor: TaskExecutor(Arc::new(Shared {
                pool,
                limits,
                state: Mutex::default(),
                idle: Condvar::new(),
                observers: Mutex::default(),
            })),
        })
    }

    pub fn executor(&self) -> TaskExecutor {
        self.executor.clone()
    }
}

impl Drop for TaskScheduler {
    fn drop(&mut self) {
        let shared = &self.executor.0;
        let mut state = shared.state.lock().unwrap();
        state.closed = true;
        for cancellation in &state.active {
            cancellation.cancel();
        }
        let queued = std::mem::take(&mut state.queue);
        drop(state);
        for job in queued {
            job.cancellation.cancel();
            (job.run)();
            drop(job._lease);
        }
        shared.notify_capacity();
        let mut state = shared.state.lock().unwrap();
        while !state.active.is_empty() || state.finishing != 0 {
            state = shared.idle.wait(state).unwrap();
        }
    }
}

#[cfg(test)]
mod wake_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn whole_pool_logic_defers_new_jobs_until_the_borrow_ends() {
        let scheduler = TaskScheduler::new(TaskLimits {
            workers: 2,
            background_workers: 1,
            ..TaskLimits::default()
        })
        .unwrap();
        let tasks = scheduler.executor();
        let pending = tasks
            .try_install_logic(WorkerScope::All, || {
                let job = tasks.submit(TaskClass::Render, |_| 9).unwrap();
                assert_eq!(tasks.stats().queued, 1);
                assert_eq!(tasks.stats().running, 1);
                assert_eq!(tasks.stats().outstanding, 2);
                job
            })
            .unwrap();
        assert_eq!(pending.wait().unwrap(), 9);
    }

    #[test]
    fn scoped_logic_reuses_workers_and_releases_admission_after_unwinding() {
        let runtime = TaskScheduler::new(TaskLimits {
            workers: 1,
            background_workers: 0,
            outstanding: 1,
            background_outstanding: 0,
        })
        .unwrap();
        let tasks = runtime.executor();
        let mut value = 0;
        tasks
            .try_install_logic(WorkerScope::All, || {
                assert_eq!(tasks.0.pool.current_thread_index(), Some(0));
                assert_eq!(tasks.stats().running, 1);
                tasks
                    .try_install_logic(WorkerScope::All, || value += 1)
                    .unwrap();
                assert_eq!(tasks.stats().outstanding, 1);
            })
            .unwrap();
        assert_eq!(value, 1);
        assert_eq!(
            tasks.try_install_logic(WorkerScope::All, || panic!("failed tick")),
            Err(TaskError::Panicked)
        );
        assert_eq!(tasks.stats().running, 0);
        assert_eq!(tasks.stats().outstanding, 0);
        let retained = tasks.submit(TaskClass::Render, |_| 42).unwrap();
        assert!(matches!(
            tasks.try_install_logic(WorkerScope::Shared, || value += 1),
            Err(TaskError::Capacity { .. })
        ));
        assert_eq!(retained.wait().unwrap(), 42);
        drop(runtime);
        assert_eq!(
            tasks.try_install_logic(WorkerScope::Shared, || value += 1),
            Err(TaskError::Closed)
        );
        assert_eq!(value, 1);
    }

    #[test]
    fn shared_pool_reserves_tick_capacity_and_drains_without_ticks() {
        let runtime = TaskScheduler::new(TaskLimits {
            workers: 2,
            background_workers: 1,
            outstanding: 8,
            background_outstanding: 5,
        })
        .unwrap();
        let tasks = runtime.executor();
        let (started, running) = mpsc::channel();
        let (release, gate) = mpsc::channel();
        let first = tasks
            .submit(TaskClass::Background, move |_| {
                started.send(()).unwrap();
                gate.recv_timeout(Duration::from_secs(10)).unwrap();
            })
            .unwrap();
        running.recv_timeout(Duration::from_secs(10)).unwrap();
        let (finished, results) = mpsc::channel();
        let mut handles = Vec::new();
        for index in 0..4 {
            let finished = finished.clone();
            handles.push(
                tasks
                    .submit(TaskClass::Background, move |_| {
                        finished.send(index).unwrap()
                    })
                    .unwrap(),
            );
        }
        assert!(matches!(
            tasks.submit(TaskClass::Background, |_| ()),
            Err(TaskError::Capacity {
                required: 6,
                limit: 5
            })
        ));
        let (logic_done, logic_result) = mpsc::channel();
        let logic = tasks
            .submit(TaskClass::Logic, move |_| {
                logic_done.send(rayon::current_thread_index()).unwrap()
            })
            .unwrap();
        assert!(
            logic_result
                .recv_timeout(Duration::from_secs(10))
                .unwrap()
                .is_some()
        );
        logic.wait().unwrap();
        assert_eq!(tasks.stats().background_running, 1);
        release.send(()).unwrap();
        first.wait().unwrap();
        for index in 0..4 {
            assert_eq!(
                results.recv_timeout(Duration::from_secs(10)).unwrap(),
                index
            );
        }
        for handle in handles {
            handle.wait().unwrap();
        }
        let render = tasks.submit(TaskClass::Render, |_| 42).unwrap();
        assert_eq!(render.wait().unwrap(), 42);
    }

    #[test]
    fn result_handles_apply_backpressure_and_shutdown_rejects_submissions() {
        let runtime = TaskScheduler::new(TaskLimits {
            workers: 2,
            background_workers: 1,
            outstanding: 1,
            background_outstanding: 0,
        })
        .unwrap();
        let tasks = runtime.executor();
        let handle = tasks.submit(TaskClass::Render, |_| 7).unwrap();
        assert!(matches!(
            tasks.submit(TaskClass::Logic, |_| ()),
            Err(TaskError::Capacity {
                required: 2,
                limit: 1
            })
        ));
        assert_eq!(handle.wait().unwrap(), 7);
        drop(runtime);
        assert!(matches!(
            tasks.submit(TaskClass::Logic, |_| ()),
            Err(TaskError::Closed)
        ));
    }

    #[test]
    fn groups_join_only_their_work_and_panics_release_running_slots() {
        let runtime = TaskScheduler::new(Default::default()).unwrap();
        let tasks = runtime.executor();
        let mut group = tasks.group(TaskClass::Logic);
        group
            .submit(|_| panic!("injected global task panic"))
            .unwrap();
        let (finished, result) = mpsc::channel();
        group.submit(move |_| finished.send(42).unwrap()).unwrap();
        assert_eq!(group.wait(), Err(TaskError::Panicked));
        assert_eq!(result.recv_timeout(Duration::from_secs(10)).unwrap(), 42);
        let mut frame = tasks.group(TaskClass::Render);
        frame.submit(|_| 7).unwrap();
        frame.submit(|_| 9).unwrap();
        assert_eq!(frame.wait().unwrap(), vec![7, 9]);
        drop(runtime);
        assert_eq!(tasks.stats().running, 0);
        assert_eq!(tasks.stats().outstanding, 0);
    }

    #[test]
    fn shutdown_cancels_running_and_queued_tasks_and_returns_credit() {
        let runtime = TaskScheduler::new(TaskLimits {
            workers: 2,
            background_workers: 1,
            outstanding: 4,
            background_outstanding: 3,
        })
        .unwrap();
        let tasks = runtime.executor();
        let (started, running) = mpsc::channel();
        let active = tasks
            .submit(TaskClass::Background, move |cancel| {
                started.send(()).unwrap();
                let deadline = std::time::Instant::now() + Duration::from_secs(10);
                while !cancel.is_cancelled() {
                    assert!(std::time::Instant::now() < deadline);
                    std::thread::yield_now();
                }
            })
            .unwrap();
        running.recv_timeout(Duration::from_secs(10)).unwrap();
        let queued = tasks
            .submit(TaskClass::Background, |_| {
                panic!("queued task must not execute")
            })
            .unwrap();
        drop(runtime);
        active.wait().unwrap();
        assert_eq!(queued.wait(), Err(TaskError::Cancelled));
        assert_eq!(tasks.stats().outstanding, 0);
        assert_eq!(tasks.stats().background_outstanding, 0);
        assert_eq!(tasks.stats().running, 0);
    }

    #[test]
    fn worker_cannot_block_join_its_own_pool() {
        let runtime = TaskScheduler::new(Default::default()).unwrap();
        let tasks = runtime.executor();
        let nested = tasks.clone();
        let outer = tasks
            .submit(TaskClass::Logic, move |_| {
                nested.submit(TaskClass::Render, |_| ()).unwrap().wait()
            })
            .unwrap();
        assert_eq!(outer.wait().unwrap(), Err(TaskError::WorkerWait));
    }

    struct CancelledCaptureDropGate {
        entered: mpsc::Sender<std::thread::ThreadId>,
        release: Receiver<()>,
        panic_on_drop: bool,
    }

    impl Drop for CancelledCaptureDropGate {
        fn drop(&mut self) {
            self.entered.send(std::thread::current().id()).unwrap();
            self.release.recv_timeout(Duration::from_secs(10)).unwrap();
            assert!(!self.panic_on_drop, "injected cancelled capture drop panic");
        }
    }

    fn assert_cancelled_capture_finishes_before_result(panic_on_drop: bool) {
        let runtime = TaskScheduler::new(TaskLimits {
            workers: 1,
            background_workers: 0,
            outstanding: 2,
            background_outstanding: 1,
        })
        .unwrap();
        let tasks = runtime.executor();
        let (entered, dropping) = mpsc::channel();
        let (release, gate) = mpsc::channel();
        let capture = CancelledCaptureDropGate {
            entered,
            release: gate,
            panic_on_drop,
        };
        let executed = Arc::new(AtomicBool::new(false));
        let task_executed = executed.clone();
        let handle = tasks
            .submit(TaskClass::Background, move |_| {
                task_executed.store(true, Ordering::Release);
                drop(capture);
            })
            .unwrap();
        // Remove the queued job to model dispatch followed by cancellation before
        // the worker invokes it, without relying on worker scheduling races.
        let job = tasks.0.state.lock().unwrap().queue.pop_front().unwrap();
        handle.cancel();
        let worker = std::thread::spawn(move || {
            (job.run)();
            drop(job._lease);
        });
        let worker_id = worker.thread().id();
        let drop_thread = dropping.recv_timeout(Duration::from_secs(10));
        let while_dropping = handle.try_take();
        let outstanding_while_dropping = tasks.stats().outstanding;
        // Always release and join before asserting, including on the red path.
        let released = release.send(());
        let joined = worker.join();
        let terminal = handle.try_take();
        let retained = tasks.stats();
        drop(handle);
        let released_credit = tasks.stats();
        let follow_up = tasks.submit(TaskClass::Logic, |_| 42).unwrap().wait();
        drop(runtime);

        assert_eq!(drop_thread.unwrap(), worker_id);
        assert!(released.is_ok());
        assert_eq!(while_dropping, Ok(None));
        assert_eq!(outstanding_while_dropping, 1);
        assert!(
            joined.is_ok(),
            "capture destructor panic escaped job isolation"
        );
        assert_eq!(
            terminal,
            Err(if panic_on_drop {
                TaskError::Panicked
            } else {
                TaskError::Cancelled
            })
        );
        assert!(!executed.load(Ordering::Acquire));
        assert_eq!(retained.outstanding, 1);
        assert_eq!(retained.background_outstanding, 1);
        assert_eq!(released_credit.outstanding, 0);
        assert_eq!(released_credit.background_outstanding, 0);
        assert_eq!(released_credit.queued, 0);
        assert_eq!(released_credit.running, 0);
        assert_eq!(follow_up, Ok(42));
        assert_eq!(tasks.stats().outstanding, 0);
    }

    #[test]
    fn cancelled_capture_is_dropped_before_terminal_result() {
        assert_cancelled_capture_finishes_before_result(false);
    }

    #[test]
    fn cancelled_capture_drop_panic_is_isolated_before_terminal_result() {
        assert_cancelled_capture_finishes_before_result(true);
    }

    #[test]
    fn cancelling_paused_background_work_returns_without_a_worker() {
        let runtime = TaskScheduler::new(TaskLimits {
            workers: 1,
            background_workers: 0,
            outstanding: 2,
            background_outstanding: 1,
        })
        .unwrap();
        let tasks = runtime.executor();
        let handle = tasks
            .submit(TaskClass::Background, |_| panic!("cancelled task executed"))
            .unwrap();
        handle.cancel();
        assert_eq!(handle.wait(), Err(TaskError::Cancelled));
        assert_eq!(tasks.stats().outstanding, 0);
        assert_eq!(tasks.stats().queued, 0);
    }
}

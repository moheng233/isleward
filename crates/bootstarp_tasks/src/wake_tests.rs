use super::*;
use std::{
    sync::{Barrier, atomic::AtomicUsize},
    time::Duration,
};

const TIMEOUT: Duration = Duration::from_secs(10);

// Runtime task idleness does not include observer drivers. Wait for the initial
// advisory callback to fully retire before testing an independent explicit wake.
fn observer_idle(wake: &CapacityWake) {
    let deadline = std::time::Instant::now() + TIMEOUT;
    while wake.0.state.lock().unwrap().scheduled {
        assert!(
            std::time::Instant::now() < deadline,
            "observer did not become idle"
        );
        std::thread::yield_now();
    }
}

#[test]
fn explicit_wake_pumps_without_runtime_task_events() {
    let runtime = runtime();
    let executor = runtime.executor();
    let pending = Arc::new(AtomicBool::new(false));
    let callback_pending = pending.clone();
    let weak = executor.downgrade();
    let (sent, received) = mpsc::channel();
    let wake = executor
        .on_capacity_available(move || {
            // Taking the runtime lock here also checks callbacks run outside it.
            assert_eq!(weak.upgrade().unwrap().stats().outstanding, 0);
            sent.send((
                callback_pending.swap(false, Ordering::AcqRel),
                std::thread::current().id(),
            ))
            .unwrap();
        })
        .unwrap();
    assert!(!received.recv_timeout(TIMEOUT).unwrap().0);
    observer_idle(&wake);
    pending.store(true, Ordering::Release);
    wake.wake(); // No submit, completion, lease release or host tick occurs.
    let (pumped, callback_thread) = received.recv_timeout(TIMEOUT).unwrap();
    assert!(pumped);
    assert_ne!(callback_thread, std::thread::current().id());
    observer_idle(&wake);
    wake.close();
}

#[test]
fn concurrent_explicit_wakes_coalesce_without_callback_reentry() {
    let runtime = runtime();
    let executor = runtime.executor();
    let active = Arc::new(AtomicUsize::new(0));
    let callback_active = active.clone();
    let calls = Arc::new(AtomicUsize::new(0));
    let callback_calls = calls.clone();
    let (entered, entries) = mpsc::channel();
    let (release, gate) = mpsc::channel();
    let gate = Mutex::new(gate);
    let wake = Arc::new(
        executor
            .on_capacity_available(move || {
                assert_eq!(callback_active.fetch_add(1, Ordering::AcqRel), 0);
                let call = callback_calls.fetch_add(1, Ordering::AcqRel);
                entered.send(call).unwrap();
                if call == 0 {
                    gate.lock().unwrap().recv_timeout(TIMEOUT).unwrap();
                }
                assert_eq!(callback_active.fetch_sub(1, Ordering::AcqRel), 1);
            })
            .unwrap(),
    );
    assert_eq!(entries.recv_timeout(TIMEOUT).unwrap(), 0);
    std::thread::scope(|scope| {
        for _ in 0..8 {
            let wake = wake.clone();
            scope.spawn(move || {
                for _ in 0..128 {
                    wake.wake();
                }
            });
        }
    });
    assert_eq!(calls.load(Ordering::Acquire), 1);
    release.send(()).unwrap();
    assert_eq!(entries.recv_timeout(TIMEOUT).unwrap(), 1);
    observer_idle(&wake);
    assert_eq!(calls.load(Ordering::Acquire), 2);
    assert_eq!(active.load(Ordering::Acquire), 0);
    wake.close();
}

#[test]
fn explicit_wake_after_close_is_a_noop() {
    let runtime = runtime();
    let executor = runtime.executor();
    let (sent, received) = mpsc::channel();
    let wake = executor
        .on_capacity_available(move || sent.send(()).unwrap())
        .unwrap();
    received.recv_timeout(TIMEOUT).unwrap();
    observer_idle(&wake);
    wake.close();
    for _ in 0..100 {
        wake.wake();
    }
    {
        let state = wake.0.state.lock().unwrap();
        assert!(state.callback.is_none());
        assert!(!state.pending);
        assert!(!state.scheduled);
    }
    assert!(matches!(
        received.try_recv(),
        Err(TryRecvError::Disconnected)
    ));
    drop(runtime);
    drop(executor);
    wake.wake(); // Closed registration is also safe after runtime destruction.
}

#[test]
fn callback_explicit_wake_requests_later_calls_without_recursion() {
    let runtime = runtime();
    let executor = runtime.executor();
    let slot = Arc::new(Mutex::new(None::<Weak<CapacityWake>>));
    let callback_slot = slot.clone();
    let depth = Arc::new(AtomicUsize::new(0));
    let callback_depth = depth.clone();
    let calls = Arc::new(AtomicUsize::new(0));
    let callback_calls = calls.clone();
    let (sent, received) = mpsc::channel();
    let mut published = slot.lock().unwrap();
    let wake = Arc::new(
        executor
            .on_capacity_available(move || {
                let wake = callback_slot
                    .lock()
                    .unwrap()
                    .as_ref()
                    .unwrap()
                    .upgrade()
                    .unwrap();
                assert_eq!(callback_depth.fetch_add(1, Ordering::AcqRel), 0);
                let call = callback_calls.fetch_add(1, Ordering::AcqRel) + 1;
                if call < 4 {
                    wake.wake();
                    wake.wake(); // Both requests must coalesce into one later call.
                    assert_eq!(callback_calls.load(Ordering::Acquire), call);
                }
                assert_eq!(callback_depth.fetch_sub(1, Ordering::AcqRel), 1);
                sent.send(call).unwrap();
            })
            .unwrap(),
    );
    *published = Some(Arc::downgrade(&wake));
    drop(published);
    for call in 1..=4 {
        assert_eq!(received.recv_timeout(TIMEOUT).unwrap(), call);
    }
    observer_idle(&wake);
    assert_eq!(calls.load(Ordering::Acquire), 4);
    assert_eq!(depth.load(Ordering::Acquire), 0);
    wake.close();
}

#[test]
fn domain_result_credit_drop_explicitly_wakes_pump() {
    struct ResultCredit {
        available: Arc<AtomicBool>,
        wake: Arc<CapacityWake>,
    }
    impl Drop for ResultCredit {
        fn drop(&mut self) {
            self.available.store(true, Ordering::Release);
            self.wake.wake();
        }
    }
    let runtime = runtime();
    let executor = runtime.executor();
    let available = Arc::new(AtomicBool::new(false));
    let callback_available = available.clone();
    let (sent, received) = mpsc::channel();
    let wake = Arc::new(
        executor
            .on_capacity_available(move || {
                sent.send(callback_available.swap(false, Ordering::AcqRel))
                    .unwrap();
            })
            .unwrap(),
    );
    let credit = ResultCredit {
        available,
        wake: wake.clone(),
    };
    assert!(!received.recv_timeout(TIMEOUT).unwrap());
    observer_idle(&wake);
    assert_eq!(executor.stats().outstanding, 0);
    drop(credit); // Domain-only credit: no runtime lease or task event to wake us.
    assert!(received.recv_timeout(TIMEOUT).unwrap());
    observer_idle(&wake);
    assert_eq!(executor.stats().outstanding, 0);
    wake.close();
}

fn runtime() -> TaskScheduler {
    TaskScheduler::new(TaskLimits {
        workers: 2,
        background_workers: 1,
        outstanding: 2,
        background_outstanding: 1,
    })
    .unwrap()
}

fn idle(executor: &TaskExecutor) {
    let mut state = executor.0.state.lock().unwrap();
    while !state.active.is_empty() || state.finishing != 0 {
        let (next, timeout) = executor.0.idle.wait_timeout(state, TIMEOUT).unwrap();
        assert!(!timeout.timed_out(), "runtime did not become idle");
        state = next;
    }
}

#[test]
fn last_handle_release_automatically_retries_admission() {
    let runtime = runtime();
    let executor = runtime.executor();
    let retained = executor.submit(TaskClass::Background, |_| 7).unwrap();
    idle(&executor);
    assert_eq!(retained.try_take(), Ok(Some(7)));
    let weak = executor.downgrade();
    let (sent, received) = mpsc::channel();
    let admitted = Arc::new(AtomicBool::new(false));
    let admitted_callback = admitted.clone();
    let wake = executor
        .on_capacity_available(move || {
            if admitted_callback.load(Ordering::Acquire) {
                return;
            }
            let executor = weak.upgrade().unwrap();
            let result = executor.submit(TaskClass::Background, |_| 42);
            if result.is_ok() {
                admitted_callback.store(true, Ordering::Release);
            }
            sent.send(result).unwrap();
        })
        .unwrap();
    assert!(matches!(
        received.recv_timeout(TIMEOUT).unwrap(),
        Err(TaskError::Capacity { .. })
    ));
    drop(retained); // No task completion or host tick follows this release.
    let handle = received.recv_timeout(TIMEOUT).unwrap().unwrap();
    assert_eq!(handle.wait(), Ok(42));
    wake.close();
}

#[test]
fn completion_pumps_domain_backlog_without_host_tick() {
    let runtime = runtime();
    let executor = runtime.executor();
    let (release, gate) = mpsc::channel();
    let first = executor
        .submit(TaskClass::Background, move |_| {
            gate.recv_timeout(TIMEOUT).unwrap()
        })
        .unwrap();
    let backlog = Arc::new(Mutex::new(VecDeque::from([1, 2, 3, 4])));
    let weak = executor.downgrade();
    let (sent, results) = mpsc::channel();
    let (attempted, attempts) = mpsc::channel();
    let wake = executor
        .on_capacity_available(move || {
            let executor = weak.upgrade().unwrap();
            let mut backlog = backlog.lock().unwrap();
            while let Some(value) = backlog.front().copied() {
                let sent = sent.clone();
                match executor.submit(TaskClass::Background, move |_| sent.send(value).unwrap()) {
                    Ok(handle) => {
                        backlog.pop_front();
                        drop(handle);
                    }
                    Err(TaskError::Capacity { .. }) => break,
                    Err(error) => panic!("unexpected pump error: {error:?}"),
                }
            }
            let _ = attempted.send(());
        })
        .unwrap();
    attempts.recv_timeout(TIMEOUT).unwrap();
    drop(first);
    release.send(()).unwrap();
    for value in 1..=4 {
        assert_eq!(results.recv_timeout(TIMEOUT).unwrap(), value);
    }
    wake.close();
}

#[test]
fn registration_racing_last_lease_release_never_loses_wake() {
    let runtime = runtime();
    let executor = runtime.executor();
    for _ in 0..64 {
        let retained = executor.submit(TaskClass::Background, |_| ()).unwrap();
        idle(&executor);
        let barrier = Arc::new(Barrier::new(2));
        let release_barrier = barrier.clone();
        let releaser = std::thread::spawn(move || {
            release_barrier.wait();
            drop(retained);
        });
        let (sent, received) = mpsc::channel();
        let weak = executor.downgrade();
        let succeeded = Arc::new(AtomicBool::new(false));
        let success = succeeded.clone();
        barrier.wait();
        let wake = executor
            .on_capacity_available(move || {
                if success.load(Ordering::Acquire) {
                    return;
                }
                let executor = weak.upgrade().unwrap();
                if let Ok(handle) = executor.submit(TaskClass::Background, |_| ()) {
                    success.store(true, Ordering::Release);
                    let _ = sent.send(handle);
                }
            })
            .unwrap();
        received.recv_timeout(TIMEOUT).unwrap().wait().unwrap();
        wake.close();
        releaser.join().unwrap();
        idle(&executor);
    }
}

#[test]
fn events_during_callback_are_coalesced_without_reentry_or_lost_wake() {
    let runtime = runtime();
    let executor = runtime.executor();
    let (entered, entries) = mpsc::channel();
    let gate = Arc::new(Barrier::new(2));
    let callback_gate = gate.clone();
    let calls = Arc::new(AtomicUsize::new(0));
    let callback_calls = calls.clone();
    let wake = executor
        .on_capacity_available(move || {
            let call = callback_calls.fetch_add(1, Ordering::AcqRel);
            entered.send(call).unwrap();
            if call == 0 {
                // Test-only gate: force events into the callback-return window.
                callback_gate.wait();
            }
        })
        .unwrap();
    assert_eq!(entries.recv_timeout(TIMEOUT).unwrap(), 0);
    for _ in 0..100 {
        executor.0.notify_capacity();
    }
    assert_eq!(calls.load(Ordering::Acquire), 1);
    gate.wait();
    assert_eq!(entries.recv_timeout(TIMEOUT).unwrap(), 1);
    wake.close();
    assert_eq!(calls.load(Ordering::Acquire), 2);
}

#[test]
fn callback_can_submit_cancel_and_unregister_itself() {
    let runtime = TaskScheduler::new(TaskLimits {
        workers: 1,
        background_workers: 0,
        outstanding: 2,
        background_outstanding: 1,
    })
    .unwrap();
    let executor = runtime.executor();
    let slot = Arc::new(Mutex::new(None::<CapacityWake>));
    let callback_slot = slot.clone();
    let weak = executor.downgrade();
    let (done, result) = mpsc::channel();
    // Hold this application lock until publication, so initial wake cannot run
    // past publication before the RAII guard has been stored.
    let mut slot_guard = slot.lock().unwrap();
    let wake = executor
        .on_capacity_available(move || {
            let mut slot = callback_slot.lock().unwrap();
            let executor = weak.upgrade().unwrap();
            let handle = executor
                .submit(TaskClass::Background, |_| panic!("cancelled job ran"))
                .unwrap();
            handle.cancel();
            assert_eq!(handle.try_take(), Err(TaskError::Cancelled));
            drop(handle);
            let registration = slot.take().unwrap();
            registration.close();
            drop(registration);
            done.send(()).unwrap();
        })
        .unwrap();
    *slot_guard = Some(wake);
    drop(slot_guard);
    result.recv_timeout(TIMEOUT).unwrap();
    assert_eq!(executor.stats().outstanding, 0);
    assert_eq!(executor.stats().queued, 0);
}

#[test]
fn queued_cancel_notifies_even_while_handle_keeps_outstanding_credit() {
    let runtime = TaskScheduler::new(TaskLimits {
        workers: 1,
        background_workers: 0,
        outstanding: 2,
        background_outstanding: 1,
    })
    .unwrap();
    let executor = runtime.executor();
    let queued = executor.submit(TaskClass::Background, |_| ()).unwrap();
    let (sent, received) = mpsc::channel();
    let weak = executor.downgrade();
    let wake = executor
        .on_capacity_available(move || {
            let stats = weak.upgrade().unwrap().stats();
            let _ = sent.send((stats.queued, stats.outstanding));
        })
        .unwrap();
    assert_eq!(received.recv_timeout(TIMEOUT).unwrap(), (1, 1));
    queued.cancel();
    assert_eq!(received.recv_timeout(TIMEOUT).unwrap(), (0, 1));
    wake.close();
    assert_eq!(queued.wait(), Err(TaskError::Cancelled));
}

#[test]
fn shutdown_notifies_closed_and_registration_is_safe_after_runtime_drops() {
    let runtime = runtime();
    let executor = runtime.executor();
    let weak = executor.downgrade();
    let (sent, received) = mpsc::channel();
    let wake = executor
        .on_capacity_available(move || {
            let executor = weak.upgrade().unwrap();
            let closed = executor.0.state.lock().unwrap().closed;
            if closed {
                assert!(matches!(
                    executor.submit(TaskClass::Logic, |_| ()),
                    Err(TaskError::Closed)
                ));
            }
            let _ = sent.send(closed);
        })
        .unwrap();
    // Only the initial notification can precede the closure notification.
    drop(runtime);
    while !received.recv_timeout(TIMEOUT).unwrap() {}
    assert!(matches!(
        executor.on_capacity_available(|| {}),
        Err(TaskError::Closed)
    ));
    wake.close();
    drop(executor);
    drop(wake);
}

#[test]
fn panic_callback_does_not_break_dispatch_or_other_observers() {
    let runtime = runtime();
    let executor = runtime.executor();
    let (panicked, panic_event) = mpsc::channel();
    let bad = executor
        .on_capacity_available(move || {
            let _ = panicked.send(());
            panic!("injected capacity callback panic");
        })
        .unwrap();
    panic_event.recv_timeout(TIMEOUT).unwrap();
    let (sent, received) = mpsc::channel();
    let good = executor
        .on_capacity_available(move || {
            let _ = sent.send(());
        })
        .unwrap();
    received.recv_timeout(TIMEOUT).unwrap();
    let handle = executor.submit(TaskClass::Logic, |_| 9).unwrap();
    assert_eq!(handle.wait(), Ok(9));
    received.recv_timeout(TIMEOUT).unwrap();
    bad.close();
    good.close();
}

#[test]
fn close_during_callback_discards_pending_without_waiting() {
    let runtime = runtime();
    let executor = runtime.executor();
    let gate = Arc::new(Barrier::new(2));
    let callback_gate = gate.clone();
    let (entered, entry) = mpsc::channel();
    let (finished, finish) = mpsc::channel();
    let calls = Arc::new(AtomicUsize::new(0));
    let callback_calls = calls.clone();
    let wake = executor
        .on_capacity_available(move || {
            callback_calls.fetch_add(1, Ordering::AcqRel);
            entered.send(()).unwrap();
            callback_gate.wait();
            finished.send(()).unwrap();
        })
        .unwrap();
    entry.recv_timeout(TIMEOUT).unwrap();
    executor.0.notify_capacity();
    wake.close(); // Must return before the callback's gate is released.
    gate.wait();
    finish.recv_timeout(TIMEOUT).unwrap();
    executor.0.notify_capacity();
    assert_eq!(calls.load(Ordering::Acquire), 1);
    assert!(wake.0.state.lock().unwrap().callback.is_none());
    assert!(executor.0.observers.lock().unwrap().is_empty());
}

#[test]
fn close_releases_callback_captures_outside_all_locks() {
    struct Probe {
        executor: WeakTaskExecutor,
        observer: Arc<Mutex<Option<Weak<WakeObserver>>>>,
        dropped: mpsc::Sender<()>,
    }
    impl Drop for Probe {
        fn drop(&mut self) {
            let executor = self.executor.upgrade().unwrap();
            let _ = executor.stats();
            let observer = self
                .observer
                .lock()
                .unwrap()
                .as_ref()
                .unwrap()
                .upgrade()
                .unwrap();
            assert!(observer.state.lock().unwrap().callback.is_none());
            assert!(executor.0.observers.lock().unwrap().is_empty());
            self.dropped.send(()).unwrap();
        }
    }
    let runtime = runtime();
    let executor = runtime.executor();
    let observer = Arc::new(Mutex::new(None));
    let (dropped, drop_event) = mpsc::channel();
    let probe = Probe {
        executor: executor.downgrade(),
        observer: observer.clone(),
        dropped,
    };
    let wake = executor
        .on_capacity_available(move || {
            let _ = &probe;
        })
        .unwrap();
    *observer.lock().unwrap() = Some(Arc::downgrade(&wake.0));
    wake.close();
    drop_event.recv_timeout(TIMEOUT).unwrap();
}

#[test]
fn registration_does_not_own_runtime_and_close_drops_callback_outside_lock() {
    let runtime = runtime();
    let executor = runtime.executor();
    let weak = executor.downgrade();
    let wake = executor.on_capacity_available(|| {}).unwrap();
    assert_eq!(Arc::strong_count(&executor.0), 2); // Scheduler + executor only.
    wake.close(); // Prevent shutdown scheduling transient driver references.
    drop(runtime);
    drop(executor);
    // Keeping the RAII guard alive does not keep the runtime alive.
    assert_eq!(wake.0.runtime.strong_count(), 0);
    assert!(weak.upgrade().is_none());
}

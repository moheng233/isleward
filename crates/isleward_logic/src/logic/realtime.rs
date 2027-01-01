use super::debug::Sampling;
use super::{
    Command, Control, Health, HealthCheck, LogicWorld, Outcome, PilotInput, SpatialId,
    SpatialSnapshot, TractorInput, TransactionId, WorkshopControl,
};
use bootstarp_tasks::{TaskLimits, TaskScheduler};
use isleward_physics::HZ;
use std::{
    collections::VecDeque,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU8, Ordering},
        mpsc::{self, SyncSender, TryRecvError, TrySendError},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

const CAPACITY: usize = 32;

fn boundary(tick: u64) -> Duration {
    Duration::new(tick / HZ, ((tick % HZ * 1_000_000_000).div_ceil(HZ)) as u32)
}

pub struct Publication<S = SpatialSnapshot> {
    pub snapshot: S,
    pub receipts: Vec<Receipt>,
    pub outcomes: Vec<Outcome>,
    pub health_checks: Vec<(HealthCheck, Health)>,
}

pub struct Receipt {
    pub tick: u64,
    pub accepted: Result<usize, String>,
    pub transaction: Option<TransactionId>,
}

type Inbox = SyncSender<(Instant, Command)>;
type Mailbox<S> = Arc<Mutex<Option<Publication<S>>>>;

#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct Movement {
    input: WorkshopControl,
    flight: Option<(SpatialId, PilotInput)>,
    workshop: bool,
    reset: bool,
}

impl From<Control> for Movement {
    fn from(movement: Control) -> Self {
        let input = WorkshopControl {
            movement,
            ..WorkshopControl::default()
        };
        Self {
            input,
            ..Self::default()
        }
    }
}

impl From<WorkshopControl> for Movement {
    fn from(input: WorkshopControl) -> Self {
        Self {
            input,
            workshop: true,
            ..Self::default()
        }
    }
}

#[derive(Default)]
struct Controls {
    next: u64,
    delay: Duration,
    movement: VecDeque<(u64, Movement)>,
    tractor: VecDeque<(u64, TractorInput)>,
}

impl Controls {
    fn live_time(&self, elapsed: Duration) -> Duration {
        // 当前截止线已过时，下一条线会随派发推迟，不能把新输入排进墙钟欠下的每一刻。
        elapsed
            .saturating_sub(self.delay)
            .min(boundary(self.next + 1))
    }

    fn dispatch(&mut self, tick: u64, world: &mut LogicWorld, elapsed: Duration) -> Duration {
        self.deliver(tick, world);
        let next = boundary(self.next);
        self.delay = self.delay.max(elapsed.saturating_sub(next));
        next + self.delay
    }

    fn release(&mut self, elapsed: Duration) -> Result<(), String> {
        self.tool(elapsed, TractorInput::Release)?;
        self.record(
            elapsed,
            Movement {
                reset: true,
                ..Movement::default()
            },
        )
    }

    fn target_tick(&self, elapsed: Duration) -> u64 {
        let floor = (elapsed.as_nanos() * HZ as u128 / 1_000_000_000) as u64;
        self.next.max(floor + u64::from(elapsed > boundary(floor)))
    }

    fn record(&mut self, elapsed: Duration, intent: impl Into<Movement>) -> Result<(), String> {
        let mut intent = intent.into();
        let tick = self.target_tick(elapsed);
        if let Some((last, previous)) = self.movement.back_mut() {
            if *last == tick {
                if !intent.reset {
                    intent.input.movement.jump |= previous.input.movement.jump;
                    if let (Some((ship, input)), Some((last_ship, last_input))) =
                        (&mut intent.flight, previous.flight)
                        && *ship == last_ship
                    {
                        input.level |= last_input.level;
                    }
                    intent.reset = previous.reset;
                }
                *previous = intent;
                return Ok(());
            }
            let mut held = *previous;
            held.input.movement.jump = false;
            held.reset = false;
            if intent == held {
                return Ok(());
            }
        }
        if self.movement.len() == CAPACITY {
            return Err("player input backlog exceeded".into());
        }
        self.movement.push_back((tick, intent));
        Ok(())
    }

    fn tool(&mut self, elapsed: Duration, input: TractorInput) -> Result<u64, String> {
        let tick = self.target_tick(elapsed);
        if let Some((last, previous)) = self.tractor.back_mut()
            && *last == tick
            && matches!(
                (*previous, input),
                (TractorInput::Aim { .. }, TractorInput::Aim { .. })
                    | (TractorInput::Release, TractorInput::Release)
            )
        {
            *previous = input;
            return Ok(tick);
        }
        if self.tractor.len() == CAPACITY {
            return Err("tractor input backlog exceeded".into());
        }
        self.tractor.push_back((tick, input));
        Ok(tick)
    }

    fn consume(&mut self, tick: u64) -> Option<Movement> {
        self.movement
            .pop_front_if(|(at, _)| *at <= tick)
            .map(|(_, input)| input)
    }

    fn deliver(&mut self, tick: u64, world: &mut LogicWorld) {
        self.next = tick + 1;
        if let Some(sample) = self.consume(tick) {
            if sample.reset {
                world.release_workshop_control();
            }
            if let Some((ship, input)) = sample.flight {
                world.pilot_control(ship, input);
            } else if sample.workshop {
                world.workshop_control(sample.input);
            } else {
                world.control(sample.input.movement);
            }
        }
        while let Some((_, input)) = self.tractor.pop_front_if(|(at, _)| *at <= tick) {
            world.tractor(input);
        }
    }
}

pub struct Realtime<S = SpatialSnapshot> {
    inbox: Option<Inbox>,
    epoch: Instant,
    first: u64,
    controls: Arc<Mutex<Controls>>,
    contact_debug: Arc<AtomicU8>,
    outstanding: usize,
    latest: Mailbox<S>,
    worker: Option<JoinHandle<Result<(), String>>>,
    failure: Option<String>,
}

impl Realtime {
    pub fn start(world: LogicWorld, target: SpatialId) -> Self {
        Self::spawn(world, move |world| {
            world.snapshot(target).ok_or("missing projection target")
        })
    }
}

impl Realtime<Vec<SpatialSnapshot>> {
    pub fn start_scene(world: LogicWorld) -> Self {
        Self::spawn(world, |world| Ok(world.snapshots()))
    }
}

impl<S> Realtime<S> {
    fn spawn(
        mut world: LogicWorld,
        project: impl Fn(&LogicWorld) -> Result<S, &'static str> + Send + 'static,
    ) -> Self
    where
        S: Send + 'static,
    {
        let (tx, rx) = mpsc::sync_channel(CAPACITY);
        let controls = Arc::new(Mutex::new(Controls::default()));
        let inputs = controls.clone();
        let contact_debug = Arc::new(AtomicU8::new(Sampling::Off as u8));
        let debug_enabled = contact_debug.clone();
        let latest = Mailbox::<S>::default();
        let output = latest.clone();
        let epoch = Instant::now();
        let first = world.next_tick();
        let worker = thread::spawn(move || {
            let _scheduler = if world.has_task_executor() {
                None
            } else {
                let scheduler = TaskScheduler::new(TaskLimits::default())?;
                world.set_task_executor(scheduler.executor());
                Some(scheduler)
            };
            let mut deferred = None;
            let mut commands = Vec::new();
            let mut deadline = epoch;
            loop {
                while let Some(wait) = deadline.checked_duration_since(Instant::now()) {
                    thread::park_timeout(wait);
                }
                // Never backdate new input into a tick that was late to run.
                while commands.len() < CAPACITY {
                    let (sent, command) =
                        match deferred.take().map(Ok).unwrap_or_else(|| rx.try_recv()) {
                            Ok(item) => item,
                            Err(TryRecvError::Empty) => break,
                            Err(TryRecvError::Disconnected) => return Ok(()),
                        };
                    if sent > deadline {
                        deferred = Some((sent, command));
                        break;
                    }
                    commands.push(command);
                }
                deadline = epoch
                    + inputs.lock().unwrap().dispatch(
                        world.next_tick() - first,
                        &mut world,
                        epoch.elapsed(),
                    );
                world.set_physics_debug(match debug_enabled.load(Ordering::Relaxed) {
                    value if value == Sampling::Solver as u8 => Sampling::Solver,
                    value if value == Sampling::Contacts as u8 => Sampling::Contacts,
                    _ => Sampling::Off,
                });
                let report = world.step_commands(commands.drain(..))?;
                let snapshot = project(&world)?;
                let mut slot = output.lock().unwrap();
                if world.physics.last_travel_tick == Some(report.tick) {
                    // 到达回执发布前排队的输入仍然来自出发地视角。
                    let mut pending = inputs.lock().unwrap();
                    pending.movement.clear();
                    pending.tractor.clear();
                }
                let mut receipts = slot
                    .as_mut()
                    .map(|old| std::mem::take(&mut old.receipts))
                    .unwrap_or_default();
                receipts.extend(report.accepted.into_iter().map(|accepted| Receipt {
                    tick: report.tick,
                    transaction: accepted.as_ref().ok().and_then(|a| a.transaction),
                    accepted: accepted.map(|a| a.count),
                }));
                let mut outcomes = slot
                    .as_mut()
                    .map(|old| std::mem::take(&mut old.outcomes))
                    .unwrap_or_default();
                outcomes.extend(report.outcomes);
                let mut health_checks = slot
                    .as_mut()
                    .map(|old| std::mem::take(&mut old.health_checks))
                    .unwrap_or_default();
                health_checks.extend(report.health_checks);
                let old = slot.replace(Publication {
                    snapshot,
                    receipts,
                    outcomes,
                    health_checks,
                });
                drop(slot);
                drop(old);
            }
        });
        Self {
            inbox: Some(tx),
            epoch,
            first,
            controls,
            contact_debug,
            outstanding: 0,
            latest,
            worker: Some(worker),
            failure: None,
        }
    }

    pub fn control(&self, input: Control) -> Result<(), String> {
        self.movement(input.into())
    }

    pub fn workshop_control(&self, input: WorkshopControl) -> Result<(), String> {
        self.movement(input.into())
    }

    pub fn pilot_control(&self, ship: SpatialId, input: PilotInput) -> Result<(), String> {
        self.movement(Movement {
            flight: Some((ship, input)),
            ..Movement::default()
        })
    }

    fn movement(&self, input: Movement) -> Result<(), String> {
        if !input.input.movement.direction.is_finite() {
            return Err("invalid movement direction".into());
        }
        let mut controls = self.controls.lock().unwrap();
        let at = controls.live_time(self.epoch.elapsed());
        controls.record(at, input)
    }

    pub fn set_contact_debug(&self, enabled: bool) {
        self.set_physics_debug(Sampling::contacts(enabled));
    }

    pub fn set_physics_debug(&self, sampling: Sampling) {
        self.contact_debug.store(sampling as u8, Ordering::Relaxed);
    }

    pub fn release_control(&self) -> Result<(), String> {
        let mut controls = self.controls.lock().unwrap();
        let at = controls.live_time(self.epoch.elapsed());
        controls.release(at)
    }

    pub fn tractor(&self, input: TractorInput) -> Result<u64, String> {
        let mut controls = self.controls.lock().unwrap();
        let at = controls.live_time(self.epoch.elapsed());
        let tick = controls.tool(at, input)?;
        Ok(self.first + tick)
    }

    pub fn submit(&mut self, command: impl Into<Command>) -> Result<bool, String> {
        let inbox = self.inbox.as_ref().ok_or("logic thread stopped")?;
        if self.outstanding == CAPACITY {
            return Ok(false);
        }
        match inbox.try_send((Instant::now(), command.into())) {
            Ok(()) => {
                self.outstanding += 1;
                Ok(true)
            }
            Err(TrySendError::Full(_)) => Ok(false),
            Err(TrySendError::Disconnected(_)) => {
                self.join()?;
                Err("logic thread stopped".into())
            }
        }
    }

    pub fn poll(&mut self) -> Result<Option<Publication<S>>, String> {
        if self.worker.as_ref().is_none_or(JoinHandle::is_finished) {
            self.join()?;
            return Err("logic thread stopped".into());
        }
        let publication = self.latest.lock().unwrap().take();
        if let Some(update) = &publication {
            self.outstanding -= update.receipts.len();
        }
        Ok(publication)
    }

    pub fn take_failure(&mut self) -> Option<(String, Option<S>)> {
        let reason = self.failure.take()?;
        let last = self.latest.lock().unwrap().take().map(|p| p.snapshot);
        Some((reason, last))
    }

    fn join(&mut self) -> Result<(), String> {
        self.inbox.take();
        if let Some(worker) = self.worker.take() {
            worker
                .join()
                .map_err(|_| "logic thread panicked")?
                .inspect_err(|reason| self.failure = Some(reason.clone()))?;
        }
        Ok(())
    }
}

impl<S> Drop for Realtime<S> {
    fn drop(&mut self) {
        if let Err(error) = self.join() {
            eprintln!("{error}");
        }
    }
}

#[cfg(test)]
#[path = "tests/multi_entity.rs"]
mod multi_entity_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        logic::{EditCommand, Pose},
        placement::Action,
    };
    use glam::IVec3;
    use voxel::{Symbol, VoxelModel};

    #[test]
    fn realtime_physics_uses_the_default_or_injected_worker_pool() {
        let scheduler = TaskScheduler::new(TaskLimits {
            workers: 2,
            background_workers: 1,
            ..TaskLimits::default()
        })
        .unwrap();
        for executor in [None, Some(scheduler.executor())] {
            let mut world = LogicWorld::default();
            let workers = executor.as_ref().map_or_else(
                || TaskLimits::default().workers,
                |executor| executor.limits().workers,
            );
            if let Some(executor) = executor {
                world.set_task_executor(executor);
            }
            let mut model = VoxelModel::empty();
            let mut edit = model.begin_edit();
            edit.set(IVec3::ZERO, Symbol::cube(31)).unwrap();
            edit.publish();
            world
                .spawn_rigid(model, Pose::IDENTITY, glam::DVec3::X)
                .unwrap();
            let (send, receive) = mpsc::channel();
            let mut host = Realtime::spawn(world, move |w| {
                send.send(w.small_step_stats().unwrap()).unwrap();
                Ok(())
            });
            let stats = receive.recv_timeout(Duration::from_secs(5)).unwrap();
            host.join().unwrap();
            assert_eq!(stats.pool_threads, workers);
            assert_eq!(
                stats.boundaries,
                crate::logic::SmallStepConfig::default().substeps
            );
            assert_eq!(scheduler.executor().stats().outstanding, 0);
        }
    }

    #[test]
    fn invalid_input_and_normal_shutdown_are_not_worker_failures() {
        let mut host = Realtime::start_scene(LogicWorld::default());
        let invalid = Control {
            direction: glam::DVec3::NAN,
            ..Control::default()
        };
        assert!(host.control(invalid).is_err());
        assert!(host.take_failure().is_none());
        host.join().unwrap();
        assert!(host.poll().is_err());
        assert!(host.take_failure().is_none());
    }

    #[test]
    fn worker_failure_keeps_the_last_snapshot_for_poll_and_submit() {
        for (submit, publish) in [(false, true), (true, true), (false, false)] {
            let mut world = LogicWorld::default();
            let id = world.spawn(VoxelModel::empty(), Pose::IDENTITY).unwrap();
            let first = world.next_tick();
            let mut host = Realtime::spawn(world, move |world| {
                if publish && world.next_tick() == first + 1 {
                    return Ok(world.next_tick());
                }
                Err("projection failed")
            });
            let timeout = Instant::now() + Duration::from_secs(5);
            while !host.worker.as_ref().unwrap().is_finished() {
                assert!(Instant::now() < timeout);
                thread::park_timeout(Duration::from_millis(1));
            }
            let edit = || EditCommand {
                target: id,
                action: Action::Place,
                material: Symbol::cube(31),
                cells: vec![IVec3::ZERO],
            };
            let error = if submit {
                host.submit(edit()).unwrap_err()
            } else {
                host.poll().err().unwrap()
            };
            assert_eq!(error, "projection failed");
            assert_eq!(
                host.take_failure(),
                Some((error, publish.then_some(first + 1)))
            );
            assert!(host.submit(edit()).is_err());
            assert!(host.take_failure().is_none());
        }
    }

    #[test]
    fn boundaries_do_not_drift() {
        assert_eq!(boundary(1), Duration::from_nanos(16_666_667));
        assert_eq!(boundary(60), Duration::from_secs(1));
        assert_eq!(boundary(5_184_000), Duration::from_secs(86_400));
    }

    #[test]
    fn catch_up_preserves_tick_of_turn_stop_and_single_jump() {
        let mut pending = Controls::default();
        let jump = Control {
            direction: glam::DVec3::X,
            run: false,
            jump: true,
        };
        let turn = Control {
            direction: glam::DVec3::Y,
            run: true,
            jump: false,
        };
        pending.record(Duration::from_nanos(1), jump).unwrap();
        pending.record(boundary(1), turn).unwrap();
        pending
            .record(boundary(1) + Duration::from_nanos(1), Control::default())
            .unwrap();
        assert_eq!(pending.consume(0), None);
        assert_eq!(
            pending.consume(1),
            Some(Control { jump: true, ..turn }.into())
        );
        assert_eq!(pending.consume(2), Some(Control::default().into()));
        assert_eq!(pending.consume(3), None);
    }

    #[test]
    fn releasing_input_stops_motion_without_a_render_frame_and_drops_only_unissued_jump() {
        let moving = Control {
            direction: glam::DVec3::X,
            run: true,
            jump: true,
        };
        let mut pending = Controls::default();
        pending.record(boundary(1), moving).unwrap();
        pending.record(boundary(2), moving).unwrap();
        pending.release(boundary(2)).unwrap();
        assert_eq!(pending.consume(1), Some(moving.into()));
        assert_eq!(
            pending.consume(2),
            Some(Movement {
                reset: true,
                ..Movement::default()
            })
        );
        assert_eq!(pending.consume(3), None);
    }

    #[test]
    fn quick_level_tap_survives_same_tick_steering_for_its_ship_only() {
        let mut world = LogicWorld::default();
        let mut spawn = || world.spawn(VoxelModel::empty(), Pose::IDENTITY).unwrap();
        let ship = spawn();
        let other = spawn();
        let order = |target, level, steer| Movement {
            flight: Some((
                target,
                PilotInput {
                    level,
                    steer,
                    ..PilotInput::default()
                },
            )),
            ..Movement::default()
        };
        let mut controls = Controls::default();
        controls.record(boundary(1), order(ship, true, 0)).unwrap();
        controls
            .record(boundary(1), order(ship, false, 31))
            .unwrap();
        controls
            .record(boundary(2), order(ship, false, 31))
            .unwrap();
        controls.record(boundary(3), order(ship, true, 0)).unwrap();
        controls
            .record(boundary(3), order(other, false, 7))
            .unwrap();
        assert_eq!(controls.consume(1), Some(order(ship, true, 31)));
        assert_eq!(controls.consume(2), Some(order(ship, false, 31)));
        assert_eq!(controls.consume(3), Some(order(other, false, 7)));
    }

    #[test]
    fn workshop_taps_merge_once_per_tick_and_release_clears_double_tap_history() {
        let tap = WorkshopControl {
            movement: Control {
                jump: true,
                ..Control::default()
            },
            ..WorkshopControl::default()
        };
        let mut controls = Controls::default();
        let mut world = LogicWorld::default();
        world.spawn_player(glam::DVec3::ZERO).unwrap();
        for _ in 0..4 {
            controls.record(boundary(0), tap).unwrap();
            controls
                .record(boundary(0), WorkshopControl::default())
                .unwrap();
        }
        assert_eq!(controls.movement.len(), 1);
        controls.deliver(0, &mut world);
        world.step([]).unwrap();
        assert!(!world.player().unwrap().flying());
        controls.release(boundary(1)).unwrap();
        controls.record(boundary(1), tap).unwrap();
        controls.deliver(1, &mut world);
        world.step([]).unwrap();
        assert!(!world.player().unwrap().flying());
        controls.record(boundary(2), tap).unwrap();
        controls
            .record(
                boundary(2),
                WorkshopControl {
                    jump_held: true,
                    ..WorkshopControl::default()
                },
            )
            .unwrap();
        controls.deliver(2, &mut world);
        world.step([]).unwrap();
        let ascending = world.player().unwrap();
        assert!(ascending.flying());
        assert_eq!(ascending.velocity.z, 3.5);
        controls.release(boundary(3)).unwrap();
        controls.deliver(3, &mut world);
        world.step([]).unwrap();
        let stopped = world.player().unwrap();
        assert!(stopped.flying());
        assert_eq!(stopped.feet, ascending.feet);
        assert_eq!(stopped.velocity, glam::DVec3::ZERO);
    }

    #[test]
    fn tool_events_keep_their_tick_and_edges_while_aim_samples_coalesce() {
        use glam::{DQuat, DVec3};
        let mut controls = Controls::default();
        let aim = |distance| TractorInput::Aim {
            direction: DVec3::Y,
            distance,
            turn: DQuat::IDENTITY,
        };
        for sample in 0..100 {
            assert_eq!(controls.tool(boundary(1), aim(sample as f64)), Ok(1));
        }
        let shot = TractorInput::Launch {
            direction: DVec3::X,
        };
        controls.tool(boundary(1), shot).unwrap();
        controls.tool(boundary(1), aim(2.)).unwrap();
        controls.tool(boundary(2), aim(3.)).unwrap();
        controls.release(boundary(2)).unwrap();
        assert_eq!(
            controls.tractor,
            [
                (1, aim(99.)),
                (1, shot),
                (1, aim(2.)),
                (2, aim(3.)),
                (2, TractorInput::Release)
            ]
        );
    }

    #[test]
    fn a_press_at_an_already_dispatched_boundary_waits_for_the_next_snapshot() {
        let mut controls = Controls::default();
        let mut world = LogicWorld::default();
        controls.deliver(5, &mut world);
        assert_eq!(controls.tool(boundary(5), TractorInput::Release), Ok(6));
        assert_eq!(
            controls.tractor.pop_front(),
            Some((6, TractorInput::Release))
        );
    }

    #[test]
    fn sustained_overload_preserves_the_cutoff_and_recovers_fixed_cadence() {
        let mut controls = Controls::default();
        let mut world = LogicWorld::default();
        let mut deadline = Duration::ZERO;
        for tick in 0..120 {
            let late = deadline + Duration::from_millis(50);
            assert_eq!(controls.target_tick(controls.live_time(deadline)), tick);
            let at = controls.live_time(late);
            assert_eq!(controls.tool(at, TractorInput::Release), Ok(tick + 1));
            controls.release(at).unwrap();
            deadline = controls.dispatch(tick, &mut world, late);
            assert_eq!(deadline, late);
            assert_eq!(controls.movement.len(), 1);
            assert_eq!(controls.tractor.len(), 1);
        }
        let resumed = deadline;
        for tick in 120..180 {
            deadline = controls.dispatch(tick, &mut world, deadline);
        }
        assert_eq!(deadline - resumed, Duration::from_secs(1));
        assert!(controls.movement.is_empty() && controls.tractor.is_empty());
    }

    #[test]
    fn a_slow_tick_does_not_queue_live_actions_behind_wall_time() {
        use super::super::{ObjectCommand, ObjectCopy};
        use glam::DVec3;

        let mut world = LogicWorld::default();
        world.spawn_player(DVec3::ZERO).unwrap();
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        edit.set(IVec3::ZERO, Symbol::cube(31)).unwrap();
        edit.publish();
        let mut pose = Pose::IDENTITY;
        pose.translation = world.player().unwrap().eye() + 3. * DVec3::Y - DVec3::splat(0.0625);
        world.spawn_rigid(model, pose, DVec3::ZERO).unwrap();
        let tap = WorkshopControl {
            movement: Control {
                jump: true,
                ..Control::default()
            },
            ..WorkshopControl::default()
        };
        for _ in 0..2 {
            world.workshop_control(tap);
            world.step([]).unwrap();
        }
        let sample = ObjectCopy::pick(&world.snapshots(), DVec3::Y).unwrap();
        let first = world.next_tick();
        let (sent, seen) = mpsc::channel();
        let (resume, gate) = mpsc::channel();
        let timeout = Duration::from_secs(5);
        let mut host = Realtime::spawn(world, move |w| {
            let tick = w.next_tick() - 1;
            let state = (tick, w.player().unwrap().velocity.x, w.snapshots().len());
            sent.send(state).unwrap();
            if tick == first {
                gate.recv_timeout(timeout).unwrap();
            }
            Ok(state)
        });
        assert_eq!(seen.recv_timeout(timeout).unwrap(), (first, 0., 1));
        thread::sleep(boundary(8));
        host.workshop_control(WorkshopControl {
            movement: Control {
                direction: DVec3::X,
                ..Control::default()
            },
            ..WorkshopControl::default()
        })
        .unwrap();
        pose.translation += DVec3::X;
        assert!(host.submit(ObjectCommand::Copy { sample, pose }).unwrap());
        let issued = host.tractor(TractorInput::Release).unwrap();
        resume.send(()).unwrap();
        assert_eq!(seen.recv_timeout(timeout).unwrap(), (first + 1, 0., 1));
        assert_eq!(seen.recv_timeout(timeout).unwrap(), (first + 2, 3.5, 2));
        assert_eq!(issued, first + 2);
        seen.recv_timeout(timeout).unwrap();
        let update = host.poll().unwrap().unwrap();
        assert_eq!(update.receipts.len(), 1);
        assert_eq!(update.receipts[0].tick, issued);
        assert_eq!(update.receipts[0].accepted, Ok(1));
    }

    #[test]
    fn live_grab_release_and_lock_are_acknowledged_on_the_world_clock() {
        use glam::DVec3;

        let mut world = LogicWorld::default();
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        edit.set(IVec3::ZERO, Symbol::cube(31)).unwrap();
        edit.publish();
        world.spawn_player(DVec3::ZERO).unwrap();
        let mut pose = Pose::IDENTITY;
        pose.translation = world.player().unwrap().eye() + 3. * DVec3::Y - DVec3::splat(0.0625);
        let id = world.spawn_rigid(model, pose, DVec3::ZERO).unwrap();
        world.advance_before(100).unwrap();
        let mut host = Realtime::start(world, id);
        let grab = TractorInput::Grab {
            target: id,
            revision: 0,
            direction: DVec3::Y,
        };
        let mut latest = 99;
        let timeout = Instant::now() + Duration::from_secs(5);
        let unlock = TractorInput::SetLocked {
            target: id,
            revision: 0,
            direction: DVec3::Y,
            locked: false,
        };
        for (input, held, locked) in [
            (grab, true, false),
            (TractorInput::Release, false, false),
            (grab, true, false),
            (TractorInput::LockHeld, false, true),
            (TractorInput::Release, false, true),
            (grab, false, true),
            (unlock, false, false),
            (grab, true, false),
        ] {
            let issued_for = host.tractor(input).unwrap();
            assert!(issued_for > latest);
            loop {
                assert!(Instant::now() < timeout, "no snapshot for {issued_for}");
                if let Some(update) = host.poll().unwrap() {
                    latest = update.snapshot.tick;
                    if latest >= issued_for {
                        assert_eq!(update.snapshot.grip.is_some(), held);
                        assert_eq!(update.snapshot.position_locked, locked);
                        break;
                    }
                }
                thread::park_timeout(Duration::from_millis(1));
            }
        }
    }

    #[test]
    fn stalled_scene_still_splits_falls_and_publishes_the_whole_family() {
        let mut world = LogicWorld::default();
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        for z in 0..3 {
            edit.set(IVec3::Z * z, Symbol::cube(31)).unwrap();
        }
        edit.publish();
        let id = world.spawn(model, Pose::IDENTITY).unwrap();
        world
            .enable_island(id, IVec3::ZERO, glam::DVec3::ZERO)
            .unwrap();
        let mut host = Realtime::start_scene(world);
        assert!(
            host.submit(EditCommand {
                target: id,
                action: Action::Dismantle,
                material: Symbol::cube(31),
                cells: vec![IVec3::Z],
            })
            .unwrap()
        );
        let timeout = Instant::now() + Duration::from_secs(5);
        while !host
            .latest
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|p| p.snapshot.len() == 2 && p.snapshot[1].sleeping)
        {
            assert!(
                Instant::now() < timeout,
                "fall did not settle without a consumer"
            );
            thread::park_timeout(Duration::from_millis(10));
        }
        let publication = host.poll().unwrap().unwrap();
        assert_eq!(publication.receipts.len(), 1);
        let receipt = &publication.receipts[0];
        assert_eq!(
            publication.outcomes,
            [Outcome::Committed(receipt.transaction.unwrap(), 1)]
        );
        let [island, platform] = publication.snapshot.as_slice() else {
            panic!("incomplete group")
        };
        assert_eq!(island.tick, platform.tick);
        assert_eq!(island.family_size(), 2);
        assert_eq!(platform.family, id);
        assert!(platform.tick > receipt.tick + Action::Dismantle.duration());
        assert!((platform.pose.translation.z + isleward_physics::CELL).abs() < 1e-4);
    }

    #[test]
    fn stalled_consumer_keeps_all_receipts_and_does_not_block_commits() {
        let mut world = LogicWorld::default();
        let id = world.spawn(VoxelModel::empty(), Pose::IDENTITY).unwrap();
        let mut host = Realtime::start(world, id);
        let place = || EditCommand {
            target: id,
            action: Action::Place,
            material: Symbol::cube(31),
            cells: vec![IVec3::X],
        };
        for _ in 0..CAPACITY {
            assert!(host.submit(place()).unwrap());
        }
        let limit = Instant::now() + Duration::from_secs(5);
        while !host
            .latest
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|p| p.snapshot.structure_revision == 1 && p.receipts.len() == CAPACITY)
        {
            assert!(
                Instant::now() < limit,
                "authority did not advance independently"
            );
            thread::park_timeout(Duration::from_millis(10));
        }
        assert!(!host.submit(place()).unwrap());
        let update = host.poll().unwrap().unwrap();
        let first = &update.receipts[0];
        assert_eq!(first.accepted, Ok(1));
        assert!(update.receipts[1..].iter().all(|r| r.accepted == Ok(0)));
        assert!(update.snapshot.tick >= first.tick + Action::Place.duration());
        assert_eq!(update.snapshot.voxels.symbol_at(IVec3::X), Symbol::cube(31));
        assert!(host.submit(place()).unwrap());
    }
}

use super::{
    Command, Health, HealthCheck, LogicWorld, Outcome, SpatialId, SpatialSnapshot, TransactionId,
};
use std::{
    sync::{
        Arc, Mutex,
        mpsc::{self, SyncSender, TryRecvError, TrySendError},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

const HZ: u64 = 60;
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

pub struct Realtime<S = SpatialSnapshot> {
    inbox: Option<Inbox>,
    outstanding: usize,
    latest: Mailbox<S>,
    worker: Option<JoinHandle<Result<(), String>>>,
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
        let latest = Mailbox::<S>::default();
        let output = latest.clone();
        let worker = thread::spawn(move || {
            let epoch = Instant::now();
            let first = world.next_tick();
            let mut deferred = None;
            let mut commands = Vec::new();
            loop {
                let deadline = epoch + boundary(world.next_tick() - first);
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
                let report = world.step_commands(commands.drain(..))?;
                let snapshot = project(&world)?;
                let mut slot = output.lock().unwrap();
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
            outstanding: 0,
            latest,
            worker: Some(worker),
        }
    }

    pub fn submit(&mut self, command: impl Into<Command>) -> Result<bool, String> {
        if self.outstanding == CAPACITY {
            return Ok(false);
        }
        match self
            .inbox
            .as_ref()
            .unwrap()
            .try_send((Instant::now(), command.into()))
        {
            Ok(()) => {
                self.outstanding += 1;
                Ok(true)
            }
            Err(TrySendError::Full(_)) => Ok(false),
            Err(TrySendError::Disconnected(_)) => Err("logic thread stopped".into()),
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

    fn join(&mut self) -> Result<(), String> {
        self.inbox.take();
        if let Some(worker) = self.worker.take() {
            worker.join().map_err(|_| "logic thread panicked")??;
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
    fn boundaries_do_not_drift() {
        assert_eq!(boundary(1), Duration::from_nanos(16_666_667));
        assert_eq!(boundary(60), Duration::from_secs(1));
        assert_eq!(boundary(5_184_000), Duration::from_secs(86_400));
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

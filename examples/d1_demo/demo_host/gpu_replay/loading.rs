//! One large build at a time. The waiting slot holds an ID, never a second model.
mod residency;
use super::{
    DEFAULT_SEED, DVec3, GameResult, ISLAND_ID, ISLAND_OFFSET, Island, IslandMode, LogicalEntityId,
    RigidPose, SceneEntity, StreamPlan, fail, island,
};
use super::{roam, tour};
use bootstarp_tasks::{TaskClass, TaskError, TaskHandle, TaskScheduler};
use std::time::Instant;

pub(super) const SECOND: LogicalEntityId = LogicalEntityId(10_001);
const CANCEL_CPU: LogicalEntityId = LogicalEntityId(10_002);
const CANCEL_GPU: LogicalEntityId = LogicalEntityId(10_003);

enum Slot {
    Idle,
    Generating {
        id: LogicalEntityId,
        task: TaskHandle<Result<Option<Island>, &'static str>>,
        cancelled: bool,
    },
    Compiling(Island),
    // Keep the last strong reference until the renderer has discarded its candidate.
    Detached(Island),
    Retiring(LogicalEntityId, TaskHandle<()>),
    Evicting(residency::Exit),
}

struct Resident {
    id: LogicalEntityId,
    model: voxel::VoxelModel,
    pose: RigidPose,
}

#[derive(Default, Clone, Copy)]
pub(super) struct Sample {
    pub request: Option<u64>,
    pub started: Option<u64>,
    pub cancelled: Option<u64>,
    pub retired: Option<u64>,
    pub ready: Option<u64>,
    pub compiling: Option<u64>,
    pub queued: Option<u64>,
    pub rejected: bool,
    pub source: Option<(u64, u128, u128)>,
    pub tour: residency::Metrics,
    pub demand: roam::Demand,
}

pub(super) struct Loader {
    origin: DVec3,
    slot: Slot,
    pending: Option<LogicalEntityId>,
    resident: Vec<Resident>,
    tour: Option<residency::State>,
    policy: Option<roam::Policy>,
    pool: TaskScheduler,
}

impl Loader {
    pub fn new(origin: DVec3, mode: IslandMode) -> GameResult<Self> {
        let mut loader = Self {
            origin,
            slot: Slot::Idle,
            pending: None,
            resident: Vec::new(),
            tour: mode.has_catalogue().then(residency::State::default),
            policy: (mode == IslandMode::Roam).then(roam::Policy::default),
            pool: TaskScheduler::new(Default::default()).map_err(fail)?,
        };
        if mode == IslandMode::Preload {
            loader.start(ISLAND_ID)?;
        }
        Ok(loader)
    }

    fn start(&mut self, id: LogicalEntityId) -> GameResult {
        debug_assert!(matches!(self.slot, Slot::Idle));
        if self.resident.len() >= 2 {
            return Err(fail("no free island slot"));
        }
        let (offset, seed) = if self.tour.is_some() {
            tour::location(id)
        } else if id == SECOND {
            (ISLAND_OFFSET + DVec3::new(-350.0, 600.0, 0.0), DEFAULT_SEED)
        } else {
            (ISLAND_OFFSET, DEFAULT_SEED)
        };
        let journal = self
            .tour
            .as_ref()
            .filter(|_| id == ISLAND_ID)
            .map(|s| s.journal.clone());
        let reservation = self.policy.as_ref().map(|p| p.costs[roam::index(id)]);
        let pose = RigidPose::new(self.origin + offset, glam::DQuat::IDENTITY)
            .map_err(|e| fail(format_args!("island pose: {e:?}")))?;
        let task = self
            .pool
            .executor()
            .submit(TaskClass::Background, move |cancel| {
                let start = Instant::now();
                let Some(mut model) = ({
                    bootstarp_render::profile_zone!("Island.Generate");
                    island::terrain_until(seed, || cancel.is_cancelled())
                }) else {
                    return Ok(None);
                };
                if let Some(journal) = journal {
                    bootstarp_render::profile_zone!("Island.Restore");
                    journal.restore(&mut model)?;
                }
                let mut source_bytes = 0;
                if let Some(bound) = reservation {
                    model.for_each_block(|_, block| {
                        source_bytes += block.retained_chunk_bytes() as u64
                    });
                    if source_bytes > bound {
                        return Err("source lease exceeded its reservation");
                    }
                }
                let generation_ns = start.elapsed().as_nanos();
                if cancel.is_cancelled() {
                    return Ok(None);
                }
                let start = Instant::now();
                let plan = {
                    bootstarp_render::profile_zone!("Island.Plan");
                    StreamPlan::new(&model)
                };
                let voxels = model.occupied_voxels();
                let plan_ns = start.elapsed().as_nanos();
                Ok((!cancel.is_cancelled()).then_some(Island {
                    id,
                    source_bytes,
                    voxels,
                    model,
                    plan,
                    pose,
                    generation_ns,
                    plan_ns,
                }))
            })
            .map_err(|e| fail(format_args!("island job: {e:?}")))?;
        self.slot = Slot::Generating {
            id,
            task,
            cancelled: false,
        };
        Ok(())
    }

    fn enqueue(&mut self, id: LogicalEntityId) -> bool {
        if self.pending.is_some()
            || self.resident.iter().any(|i| i.id == id)
            || matches!(&self.slot, Slot::Generating { id: active, .. } if *active == id)
            || self.candidate().is_some_and(|i| i.id == id)
        {
            return false;
        }
        self.pending = Some(id);
        true
    }

    fn cancel(&mut self, target: LogicalEntityId) -> GameResult {
        if self.pending == Some(target) {
            self.pending = None;
            return Ok(());
        }
        match &mut self.slot {
            Slot::Generating {
                id,
                task,
                cancelled,
            } if *id == target => {
                *cancelled = true;
                task.cancel();
            }
            Slot::Compiling(i) if i.id == target => {
                let Slot::Compiling(old) = std::mem::replace(&mut self.slot, Slot::Idle) else {
                    unreachable!()
                };
                self.slot = Slot::Detached(old);
            }
            _ => return Err(fail("island cancellation missed its target")),
        }
        Ok(())
    }

    fn poll(&mut self, sample: &mut Sample) -> GameResult {
        match &self.slot {
            Slot::Generating {
                id,
                task,
                cancelled,
            } => {
                let result = match task.try_take() {
                    Ok(None) => return Ok(()),
                    Ok(Some(value)) => value.map_err(fail)?,
                    Err(TaskError::Cancelled) if *cancelled => None,
                    Err(e) => return Err(fail(format_args!("island generation: {e:?}"))),
                };
                self.slot = match (cancelled, result) {
                    (true, Some(stale)) => Slot::Detached(stale),
                    (true, None) => {
                        sample.retired = Some(id.0);
                        Slot::Idle
                    }
                    (false, Some(island)) if island.id == *id => {
                        sample.ready = Some(id.0);
                        Slot::Compiling(island)
                    }
                    _ => return Err(fail("missing or mismatched island plan")),
                };
            }
            Slot::Retiring(id, task) => {
                let Some(()) = task
                    .try_take()
                    .map_err(|e| fail(format_args!("island retirement: {e:?}")))?
                else {
                    return Ok(());
                };
                sample.retired = Some(id.0);
                self.slot = Slot::Idle;
            }
            _ => {}
        }
        Ok(())
    }

    pub fn preload_ready(&mut self) -> GameResult<bool> {
        self.poll(&mut Sample::default())?;
        Ok(self.candidate().is_some())
    }

    pub fn step(&mut self, mode: IslandMode, tick: u64, waves: u64) -> GameResult<Sample> {
        let mut sample = Sample::default();
        let request = match (mode, tick) {
            (IslandMode::Live, 30) => Some(ISLAND_ID),
            (IslandMode::Tour, _) => tour::request(tick),
            (IslandMode::Stress, 8) => Some(CANCEL_CPU),
            (IslandMode::Stress, 12) => {
                self.cancel(CANCEL_CPU)?;
                sample.cancelled = Some(CANCEL_CPU.0);
                None
            }
            (IslandMode::Stress, 14) => Some(CANCEL_GPU),
            (IslandMode::Stress, _)
                if waves >= 8 && self.candidate().is_some_and(|i| i.id == CANCEL_GPU) =>
            {
                self.cancel(CANCEL_GPU)?;
                sample.cancelled = Some(CANCEL_GPU.0);
                Some(ISLAND_ID)
            }
            (IslandMode::Stress, _)
                if matches!(self.slot, Slot::Generating { id: ISLAND_ID, .. })
                    && self.pending.is_none() =>
            {
                Some(SECOND)
            }
            _ => None,
        };
        if let Some(id) = request {
            if !self.enqueue(id) {
                return Err(fail("unexpected island queue saturation"));
            }
            sample.request = Some(id.0);
            if id == SECOND && mode == IslandMode::Stress {
                sample.rejected = !self.enqueue(LogicalEntityId(10_004));
                if !sample.rejected {
                    return Err(fail("island request bound violated"));
                }
            }
        }
        self.poll(&mut sample)?;
        if matches!(self.slot, Slot::Idle)
            && self.resident.len() < 2
            && let Some(id) = self.pending.take()
        {
            self.start(id)?;
            sample.started = Some(id.0);
        }
        sample.queued = self.pending.map(|id| id.0);
        self.describe_candidate(&mut sample, tick == 0);
        Ok(sample)
    }

    fn describe_candidate(&self, sample: &mut Sample, preload: bool) {
        if let Some(i) = self.candidate() {
            sample.compiling = Some(i.id.0);
            if sample.ready.is_some() || preload {
                sample.source = Some((i.voxels, i.generation_ns, i.plan_ns));
            }
        }
    }

    pub fn candidate(&self) -> Option<&Island> {
        match &self.slot {
            Slot::Compiling(i) => Some(i),
            _ => None,
        }
    }

    pub fn append<'a>(&'a self, entities: &mut Vec<SceneEntity<'a>>) {
        for i in &self.resident {
            entities.push(SceneEntity {
                id: i.id,
                model: &i.model,
                pose: i.pose,
            });
        }
        if let Some(i) = self.candidate() {
            entities.push(SceneEntity {
                id: i.id,
                model: &i.model,
                pose: i.pose,
            });
        }
    }

    fn after_prepare(&mut self, published: bool) -> GameResult {
        if published {
            let Slot::Compiling(i) = std::mem::replace(&mut self.slot, Slot::Idle) else {
                return Err(fail("unexpected island publication"));
            };
            self.resident.push(Resident {
                id: i.id,
                model: i.model,
                pose: i.pose,
            });
        } else if matches!(self.slot, Slot::Detached(_)) {
            let Slot::Detached(old) = std::mem::replace(&mut self.slot, Slot::Idle) else {
                unreachable!()
            };
            let id = old.id;
            let task = self
                .pool
                .executor()
                .submit(TaskClass::Background, move |_| drop(old))
                .map_err(|e| fail(format_args!("island release: {e:?}")))?;
            self.slot = Slot::Retiring(id, task);
        }
        Ok(())
    }

    pub fn prepared(&mut self, scene: &super::GpuScene, published: bool) -> GameResult {
        self.after_prepare(published)?;
        for id in [ISLAND_ID, SECOND, CANCEL_CPU, CANCEL_GPU, tour::THIRD] {
            let expected = self
                .resident
                .iter()
                .find(|i| i.id == id)
                .map(|i| i.model.version());
            if scene.draw_revision(id) != expected {
                return Err(fail("island publication mismatch"));
            }
        }
        Ok(())
    }

    pub fn complete(&self, mode: IslandMode) -> bool {
        matches!(self.slot, Slot::Idle)
            && self.pending.is_none()
            && self.resident.len() == if mode == IslandMode::Stress { 2 } else { 1 }
            && self.resident[0].id == ISLAND_ID
            && self.tour.as_ref().is_none_or(|s| {
                let (released, version) = if mode == IslandMode::Roam {
                    (2, 4)
                } else {
                    (6, 3)
                };
                s.released == released
                    && s.journal.revision() == version
                    && self.resident[0].model.version() == version
            })
            && (mode != IslandMode::Stress || self.resident[1].id == SECOND)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, mpsc};
    use std::time::Duration;

    #[test]
    fn cancellation_between_tiles_discards_the_unpublished_edit() {
        let polls = std::cell::Cell::new(0);
        let model = island::terrain_until(DEFAULT_SEED, || {
            polls.set(polls.get() + 1);
            polls.get() == 256
        });
        assert!(model.is_none());
        assert_eq!(polls.get(), 256);
    }

    #[test]
    fn late_success_after_cancel_is_never_handed_to_gpu_and_releases_snapshot() {
        let mut loader = Loader::new(DVec3::ZERO, IslandMode::Live).unwrap();
        let (ready, started) = mpsc::channel();
        let (release, resume) = mpsc::channel();
        let timeout = Duration::from_secs(5);
        let task = loader
            .pool
            .executor()
            .submit(TaskClass::Background, move |_| {
                let model = voxel::VoxelModel::empty();
                let plan = StreamPlan::new(&model);
                ready.send(Arc::downgrade(&model.snapshot())).unwrap();
                resume.recv_timeout(timeout).unwrap();
                Ok(Some(Island {
                    id: CANCEL_CPU,
                    source_bytes: 0,
                    model,
                    plan,
                    voxels: 0,
                    pose: RigidPose::new(DVec3::ZERO, glam::DQuat::IDENTITY).unwrap(),
                    generation_ns: 0,
                    plan_ns: 0,
                }))
            })
            .unwrap();
        loader.slot = Slot::Generating {
            id: CANCEL_CPU,
            task,
            cancelled: false,
        };
        let snapshot = started.recv_timeout(timeout).unwrap();
        loader.cancel(CANCEL_CPU).unwrap();
        assert!(loader.enqueue(ISLAND_ID));
        assert!(!loader.enqueue(SECOND));
        let mut sample = Sample::default();
        loader.poll(&mut sample).unwrap();
        assert!(matches!(
            loader.slot,
            Slot::Generating {
                cancelled: true,
                ..
            }
        ));
        release.send(()).unwrap();
        let deadline = Instant::now() + timeout;
        while !matches!(loader.slot, Slot::Idle) {
            assert!(Instant::now() < deadline);
            loader.poll(&mut sample).unwrap();
            assert!(loader.candidate().is_none());
            loader.after_prepare(false).unwrap();
            std::thread::yield_now();
        }
        assert_eq!(sample.ready, None);
        assert_eq!(sample.retired, Some(CANCEL_CPU.0));
        assert!(snapshot.upgrade().is_none());
        assert_eq!(loader.pending, Some(ISLAND_ID));
        loader.cancel(ISLAND_ID).unwrap();
        assert!(loader.enqueue(SECOND));
    }
}

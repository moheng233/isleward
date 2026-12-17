//! Large-slot accounting includes both detached models and their last GPU submission.
use super::{GameResult, ISLAND_ID, Loader, Sample, Slot, TaskClass, TaskHandle, fail, roam, tour};
use crate::demo::Camera;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

#[derive(Default)]
pub(super) struct State {
    pub journal: tour::Journal,
    pub released: u8,
    cancel_fence: Option<(u64, Arc<AtomicBool>)>,
}

pub(super) struct Exit {
    id: u64,
    cpu: Option<TaskHandle<bool>>,
    gpu: Arc<AtomicBool>,
    bytes: u64,
}

#[derive(Default, Clone, Copy)]
pub(crate) struct Metrics {
    pub third: Option<u64>,
    pub edit: Option<u64>,
    pub exit: Option<u64>,
    pub cpu_done: Option<u64>,
    pub gpu_done: Option<u64>,
    pub released: Option<u64>,
    pub bytes: u64,
    pub slots: usize,
    pub visible: u8,
}

impl Exit {
    fn poll(&mut self, metrics: &mut Metrics) -> GameResult<bool> {
        if let Some(task) = &self.cpu
            && let Some(released) = task
                .try_take()
                .map_err(|e| fail(format_args!("model retirement: {e:?}")))?
        {
            if !released {
                return Err(fail("island snapshot still referenced after eviction"));
            }
            self.cpu = None;
        }
        metrics.cpu_done = self.cpu.is_none().then_some(self.id);
        metrics.gpu_done = self.gpu.load(Ordering::Acquire).then_some(self.id);
        Ok(metrics.cpu_done == Some(self.id) && metrics.gpu_done == Some(self.id))
    }
}

impl Loader {
    /// Evaluate fresh spatial demand even while busy; never retain a stale queued ID.
    pub fn roam_step(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ship: glam::DVec3,
        camera: &Camera,
    ) -> GameResult<Sample> {
        let mut sample = Sample::default();
        let mut resident = 0;
        for r in &self.resident {
            resident |= 1 << roam::index(r.id);
        }
        let visible = visible_mask(camera, self.origin);
        sample.tour.visible = visible;
        let policy = self.policy.as_mut().expect("roam policy");
        let mut demand = policy.observe(ship - self.origin, visible, resident);
        let costs = policy.costs;
        let state = self.tour.as_mut().expect("roam state");
        if let Some((id, fence)) = &state.cancel_fence {
            device.poll(wgpu::PollType::Poll).map_err(fail)?;
            if fence.load(Ordering::Acquire) {
                demand.cancelled_gpu_done = Some(*id);
                state.cancel_fence = None;
            }
        }
        let active = match &self.slot {
            Slot::Generating {
                id,
                cancelled: false,
                ..
            } => Some(*id),
            Slot::Compiling(i) => Some(i.id),
            _ => None,
        };
        if let Some(id) = active
            && demand.keep & (1 << roam::index(id)) == 0
        {
            if matches!(self.slot, Slot::Compiling(_)) {
                let done = Arc::new(AtomicBool::new(false));
                state.cancel_fence = Some((id.0, done.clone()));
                queue.on_submitted_work_done(move || done.store(true, Ordering::Release));
            }
            self.cancel(id)?;
            sample.cancelled = Some(id.0);
        }
        if self.tour.as_ref().unwrap().cancel_fence.is_none() {
            self.poll(&mut sample)?;
        }
        if matches!(self.slot, Slot::Idle)
            && sample.retired.is_none()
            && let Some(target) = demand.target
        {
            let id = super::LogicalEntityId(target);
            if self.resident.len() < 2 && roam::fits(costs, resident, id, roam::LIMIT) {
                self.start(id)?;
                sample.request = Some(target);
                sample.started = Some(target);
            } else {
                sample.rejected = true;
            }
        }
        self.describe_candidate(&mut sample, false);
        if let Some(i) = self.candidate().filter(|_| sample.ready.is_some()) {
            demand.source = i.source_bytes;
        }
        sample.demand = demand;
        Ok(sample)
    }

    pub fn tour_logic(&mut self, tick: u64) -> GameResult<Option<u64>> {
        let state = self.tour.as_mut().expect("tour mode");
        let roam = self.policy.is_some();
        let due = if roam {
            matches!(tick, 1190 | 1200 | 4112)
        } else {
            state.journal.due(tick)
        };
        if !due {
            return Ok(None);
        }
        let a = self
            .resident
            .iter_mut()
            .find(|i| i.id == ISLAND_ID)
            .ok_or_else(|| fail("island missing at edit"))?;
        if roam && tick == 4112 {
            state
                .journal
                .cut(
                    &mut a.model,
                    glam::IVec3::new(-8, -8, 20),
                    glam::IVec3::new(7, 7, 23),
                )
                .map_err(fail)?;
        } else {
            state.journal.excavate(&mut a.model).map_err(fail)?;
        }
        Ok(Some(a.model.version()))
    }

    pub fn tour_step(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &Camera,
        sample: &mut Sample,
    ) -> GameResult {
        let Some(state) = &mut self.tour else {
            return Ok(());
        };
        let m = &mut sample.tour;
        if let Slot::Evicting(exit) = &mut self.slot {
            device.poll(wgpu::PollType::Poll).map_err(fail)?;
            if exit.poll(m)? {
                m.released = Some(exit.id);
                state.released += 1;
                self.slot = Slot::Idle;
            }
        }
        if self.policy.is_none() {
            m.visible = visible_mask(camera, self.origin);
        }
        if !matches!(self.slot, Slot::Idle) || m.released.is_some() {
            return Ok(());
        }
        let index = if self.policy.is_some() {
            let Some(index) = self
                .resident
                .iter()
                .position(|r| sample.demand.exit & (1 << roam::index(r.id)) != 0)
            else {
                return Ok(());
            };
            index
        } else if self.resident.len() == 2 {
            0
        } else {
            return Ok(());
        };
        let old = &self.resident[index];
        let anchor = old.pose.translation();
        if camera.position.distance(anchor) < 490. || !tour::outside(camera, anchor) {
            return Ok(());
        }
        // All draws through the previous frame have actually been submitted to this queue.
        // This frame's complete directory will omit `old`. wgpu retains in-flight handles;
        // the host additionally keeps the logical slot charged until both fences pass.
        let old = self.resident.remove(index);
        let id = old.id.0;
        let gpu = Arc::new(AtomicBool::new(false));
        let done = Arc::clone(&gpu);
        queue.on_submitted_work_done(move || done.store(true, Ordering::Release));
        let snapshot = Arc::downgrade(&old.model.snapshot());
        let task = self
            .pool
            .executor()
            .submit(TaskClass::Background, move |_| {
                drop(old);
                snapshot.upgrade().is_none()
            })
            .map_err(|e| fail(format_args!("unload: {e:?}")))?;
        self.slot = Slot::Evicting(Exit {
            id,
            cpu: Some(task),
            gpu,
            bytes: 0,
        });
        m.exit = Some(id);
        Ok(())
    }

    pub fn tour_prepared(
        &mut self,
        tick: u64,
        sample: &mut Sample,
        before: u64,
        after: u64,
    ) -> GameResult {
        let m = &mut sample.tour;
        m.slots = self.resident.len() + usize::from(!matches!(self.slot, Slot::Idle));
        if m.slots > 2 {
            return Err(fail("residency limit exceeded"));
        }
        if let Some(policy) = &self.policy {
            let extra = match &self.slot {
                Slot::Idle => None,
                Slot::Generating { id, .. } | Slot::Retiring(id, _) => Some(*id),
                Slot::Compiling(i) | Slot::Detached(i) => Some(i.id),
                Slot::Evicting(e) => Some(super::LogicalEntityId(e.id)),
            };
            sample.demand.reserved = self
                .resident
                .iter()
                .map(|i| i.id)
                .chain(extra)
                .map(|id| policy.costs[roam::index(id)])
                .sum();
            if sample.demand.reserved > roam::LIMIT {
                return Err(fail("source budget exceeded"));
            }
        }
        if let Slot::Evicting(exit) = &mut self.slot {
            if m.exit.is_some() {
                exit.bytes = before
                    .checked_sub(after)
                    .filter(|b| *b > 0)
                    .ok_or_else(|| fail("missing detached geometry"))?;
            }
            m.bytes = exit.bytes;
            if after + m.bytes > 256 * 1024 * 1024 {
                return Err(fail("exit geometry exceeded budget"));
            }
        }
        // During the circuit every island intersecting the conservative frustum must be resident.
        if tick >= 420 {
            for (i, id) in tour::IDS.iter().enumerate() {
                if m.visible & (1 << i) != 0 && !self.resident.iter().any(|r| r.id == *id) {
                    return Err(fail(format_args!("tour coverage missing {id:?} at {tick}")));
                }
            }
        }
        Ok(())
    }
}

fn visible_mask(camera: &Camera, origin: glam::DVec3) -> u8 {
    let mut visible = 0;
    for (index, id) in tour::IDS.iter().enumerate() {
        if !tour::outside(camera, origin + tour::location(*id).0) {
            visible |= 1 << index;
        }
    }
    visible
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demo_host::options::IslandMode;
    use std::{
        sync::mpsc,
        time::{Duration, Instant},
    };

    #[test]
    fn neither_fence_alone_releases_a_slot_or_a_later_incarnation() {
        let mut loader = Loader::new(glam::DVec3::ZERO, IslandMode::Tour).unwrap();
        let mut previous = None::<Arc<AtomicBool>>;
        for gpu_first in [false, true] {
            let (tx, rx) = mpsc::channel();
            let cpu = loader
                .pool
                .executor()
                .submit(TaskClass::Background, move |_| {
                    rx.recv_timeout(Duration::from_secs(5)).is_ok()
                })
                .unwrap();
            let gpu = Arc::new(AtomicBool::new(false));
            let mut exit = Exit {
                id: ISLAND_ID.0,
                cpu: Some(cpu),
                gpu: gpu.clone(),
                bytes: 1024,
            };
            if let Some(stale) = previous.take() {
                stale.store(true, Ordering::Release);
            }
            let mut m = Metrics::default();
            assert!(!exit.poll(&mut m).unwrap());
            assert_eq!(m.gpu_done, None);
            if gpu_first {
                gpu.store(true, Ordering::Release);
                assert!(!exit.poll(&mut m).unwrap());
                assert_eq!(m.cpu_done, None);
            }
            loader.slot = Slot::Evicting(exit);
            assert!(loader.enqueue(ISLAND_ID));
            let sample = loader.step(IslandMode::Tour, 1, 0).unwrap();
            assert_eq!((sample.queued, sample.started), (Some(ISLAND_ID.0), None));
            loader.cancel(ISLAND_ID).unwrap();
            let Slot::Evicting(mut exit) = std::mem::replace(&mut loader.slot, Slot::Idle) else {
                panic!()
            };
            tx.send(()).unwrap();
            let deadline = Instant::now() + Duration::from_secs(5);
            while m.cpu_done.is_none() {
                assert!(Instant::now() < deadline);
                let released = exit.poll(&mut m).unwrap();
                assert_eq!(released, gpu_first && m.cpu_done.is_some());
                std::thread::yield_now();
            }
            gpu.store(true, Ordering::Release);
            assert!(exit.poll(&mut m).unwrap());
            previous = Some(gpu);
        }
    }
}

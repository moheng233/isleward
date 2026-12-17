use super::*;
use placement::{
    Order, Patch,
    fleet::{COUNT, Fleet, index},
};

struct Candidate {
    id: LogicalEntityId,
    patch: Patch,
    due: u64,
    source: Arc<voxel::ModelVersion>,
    plan: StreamPlan,
}

pub(super) struct ReplayOrders {
    pub logic: Fleet,
    pub mode: OrderMode,
    pending: [Option<Candidate>; COUNT],
}

pub(super) struct Sample {
    pub instances: usize,
    pub rows: Vec<[u64; 7]>,
}

fn code(action: Option<Action>) -> u64 {
    match action {
        None => 0,
        Some(Action::Place) => 1,
        Some(Action::Dismantle) => 2,
        Some(Action::Destroy) => 3,
    }
}

impl ReplayOrders {
    pub fn new(mode: OrderMode) -> Box<Self> {
        Box::new(Self {
            logic: Fleet::default(),
            mode,
            pending: std::array::from_fn(|_| None),
        })
    }

    pub fn reconcile(&mut self, world: &DemoWorld) -> GameResult {
        if self.mode == OrderMode::Sync {
            return Ok(());
        }
        for (i, slot) in self.pending.iter_mut().enumerate() {
            let entity = &world.entities[index(i)];
            let order = self.logic.orders[i].as_ref();
            let current = entity.model.snapshot();
            if let Some(c) = slot {
                if c.id != entity.identity {
                    return Err(fail("fleet entity replaced"));
                }
                if Arc::ptr_eq(&current, &c.source)
                    || order.is_some_and(|o| Arc::ptr_eq(o.prepared().candidate(), &c.source))
                {
                    continue;
                }
                // A superseded dismantle and its destructive replacement have
                // equal version numbers. Never carry the old ready bit across.
                *slot = None;
            }
            if self.logic.committed[i].is_some() {
                return Err(fail("missing committed fleet plan"));
            }
            if let Some(o) = order {
                *slot = Some(Candidate {
                    id: entity.identity,
                    patch: o.patch(),
                    due: o.deadline(),
                    source: o.prepared().candidate().clone(),
                    plan: StreamPlan::for_edit(entity.identity, o.prepared()),
                });
            }
        }
        Ok(())
    }

    pub fn targets(&self) -> impl Iterator<Item = (LogicalEntityId, u64, &StreamPlan)> {
        self.pending
            .iter()
            .flatten()
            .map(|c| (c.id, c.due, &c.plan))
    }

    pub fn acknowledge(&mut self, world: &DemoWorld, scene: &GpuScene) -> GameResult {
        for (i, slot) in self.pending.iter_mut().enumerate() {
            if let Some(c) = slot
                && scene.published_revision(c.id) == Some(c.source.version())
            {
                if !Arc::ptr_eq(&c.source, &world.entities[index(i)].model.snapshot()) {
                    return Err(fail("fleet candidate published before authorization"));
                }
                *slot = None;
            }
        }
        Ok(())
    }

    pub fn previews<'a>(
        &'a self,
        world: &'a DemoWorld,
    ) -> impl Iterator<Item = (RigidPose, Patch, Option<&'a Order>)> + 'a {
        self.logic
            .orders
            .iter()
            .enumerate()
            .filter_map(|(i, order)| {
                let pose = world.entities[index(i)].pose;
                if let Some(o) = order {
                    Some((pose, o.patch(), Some(o)))
                } else {
                    self.pending[i].as_ref().map(|c| (pose, c.patch, None))
                }
            })
    }

    pub fn sample(
        &self,
        world: &DemoWorld,
        scene: &GpuScene,
        instances: usize,
    ) -> GameResult<Sample> {
        let dock = &world.entities[crate::demo::gs0::DOCK_INDEX];
        if scene.draw_revision(dock.identity) != Some(dock.model.version()) {
            return Err(fail("dock changed during fleet replay"));
        }
        let mut rows = Vec::with_capacity(COUNT);
        for (i, order) in self.logic.orders.iter().enumerate() {
            let e = &world.entities[index(i)];
            let cpu = e.model.version();
            let gpu = scene
                .draw_revision(e.identity)
                .ok_or_else(|| fail("missing fleet entity"))?;
            let held = scene.awaiting_commit(e.identity);
            if gpu != cpu
                && !(gpu + 1 == cpu
                    && self.pending[i]
                        .as_ref()
                        .is_some_and(|c| Arc::ptr_eq(&c.source, &e.model.snapshot())))
            {
                return Err(fail(format!(
                    "unexpected revision on craft {i}: CPU {cpu}, GPU {gpu}"
                )));
            }
            rows.push([
                e.identity.0,
                cpu,
                gpu,
                code(order.as_ref().map(Order::action)),
                order.as_ref().map_or(0, Order::deadline),
                u64::from(held),
                code(self.logic.committed[i]),
            ]);
        }
        Ok(Sample { instances, rows })
    }

    pub fn complete(&self, world: &DemoWorld) -> bool {
        (0..COUNT).all(|i| {
            self.pending[i].is_none()
                && self.logic.orders[i].is_none()
                && world.entities[index(i)].model.version() == 5
        })
    }
}

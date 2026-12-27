use super::{Body, BroadPhase, Constraint, REPORT_IMPULSE_NS, Report, SmallStepStats, SmallSteps};
use bootstarp_tasks::TaskClass;

struct Batch {
    slots: Vec<usize>,
    bodies: Vec<Body>,
    balanced: Vec<bool>,
    indices: Vec<usize>,
    rows: Vec<Constraint>,
    stats: SmallStepStats,
}

impl Batch {
    fn gather(
        groups: &[Vec<usize>],
        bodies: &[Body],
        rows: &[Constraint],
        broad: &BroadPhase,
    ) -> (Self, BroadPhase) {
        let mut indices: Vec<_> = groups.iter().flatten().copied().collect();
        indices.sort_unstable();
        let mut slots: Vec<_> = indices
            .iter()
            .flat_map(|&i| {
                let pair = rows[i].pair;
                [pair.a, pair.b]
            })
            .collect();
        slots.sort_unstable();
        slots.dedup();
        let mut local = BroadPhase::default();
        local.substep_dt = broad.substep_dt;
        for &i in &slots {
            local.set_local(bodies[i].id, Some(broad.local(i).clone()));
        }
        let rows = indices
            .iter()
            .map(|&i| {
                let mut row = rows[i];
                row.pair.a = slots.binary_search(&row.pair.a).unwrap();
                row.pair.b = slots.binary_search(&row.pair.b).unwrap();
                row
            })
            .collect();
        let bodies = slots.iter().map(|&i| bodies[i].clone()).collect();
        (
            Self {
                slots,
                bodies,
                balanced: Vec::new(),
                indices,
                rows,
                stats: SmallStepStats::default(),
            },
            local,
        )
    }

    fn commit(self, solver: &mut SmallSteps, bodies: &mut [Body]) {
        for ((i, b), balanced) in self.slots.into_iter().zip(self.bodies).zip(self.balanced) {
            if !b.prescribed {
                solver.balanced[i] = balanced;
                bodies[i].linear = b.linear;
                bodies[i].angular = b.angular;
                bodies[i].sleeping = b.sleeping;
            }
        }
        for (i, row) in self.indices.into_iter().zip(self.rows) {
            solver.rows[i].j = row.j;
            solver.rows[i].friction = row.friction;
        }
        let stats = &mut solver.stats;
        stats.warm_rows += self.stats.warm_rows;
        stats.sweeps += self.stats.sweeps;
        stats.refined_groups += self.stats.refined_groups;
        stats.residual_groups += self.stats.residual_groups;
        stats.max_penetration_m = stats.max_penetration_m.max(self.stats.max_penetration_m);
        stats.max_normal_error_mps = stats
            .max_normal_error_mps
            .max(self.stats.max_normal_error_mps);
    }
}

impl SmallSteps {
    pub(super) fn try_parallel(
        &mut self,
        bodies: &mut [Body],
        time: f64,
        broad: &mut BroadPhase,
        initial: bool,
        groups: &[Vec<usize>],
    ) -> bool {
        if !initial {
            broad.islands.groups += groups.len();
            let mut counted = vec![false; bodies.len()];
            for c in &self.rows {
                for i in [c.pair.a, c.pair.b] {
                    if !bodies[i].prescribed && !counted[i] {
                        counted[i] = true;
                        broad.islands.local_body_steps += 1;
                    }
                }
            }
        }
        let Some(executor) = &broad.executor else {
            return false;
        };
        let workers = executor.limits().workers;
        if groups.len() < 2 || workers < 2 || broad.islands.retries != 0 {
            return false;
        }
        // 初始支撑与少量着地行通常很快收敛，派发成本高于顺序求解。
        if self.rows.len() <= workers * 32
            && (initial
                || groups.len() < 6
                || self
                    .rows
                    .iter()
                    .all(|c| bodies[c.pair.a].prescribed || bodies[c.pair.b].prescribed))
        {
            return false;
        }
        let config = self.config;
        let mut tasks = executor.group(TaskClass::Logic);
        for chunk in groups.chunks(groups.len().div_ceil(workers)) {
            let (mut batch, mut local) = Batch::gather(chunk, bodies, &self.rows, broad);
            if tasks
                .submit(move |cancel| {
                    if cancel.is_cancelled() {
                        return None;
                    }
                    let mut solver = SmallSteps::new(config).ok()?;
                    solver.rows = batch.rows;
                    local.sync(&batch.bodies, 0.);
                    solver.solve(
                        &mut batch.bodies,
                        time,
                        &mut local,
                        initial,
                        &mut Report::Off,
                    );
                    batch.rows = solver.rows;
                    batch.balanced = solver.balanced;
                    batch.stats = solver.stats;
                    Some(batch)
                })
                .is_err()
            {
                broad.islands.retries += 1;
                return false;
            }
        }
        // 全部组均成功后才发布。提交失败或取消时，串行求解仍从同一边界和同一冲量初值开始。
        let Some(batches) = tasks
            .wait()
            .ok()
            .and_then(|v| v.into_iter().collect::<Option<Vec<_>>>())
        else {
            broad.islands.retries += 1;
            return false;
        };
        broad.islands.tasks += batches.len();
        for batch in batches {
            batch.commit(self, bodies);
        }
        for c in &self.rows {
            if c.j > REPORT_IMPULSE_NS {
                self.impulses.push(c.diagnostic(bodies, time));
                self.steady_pairs
                    .push((initial && c.steady).then_some(c.pair));
            }
        }
        true
    }
}

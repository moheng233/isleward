use super::{Body, BroadPhase, Events, Report};
use crate::{
    CELL, DT,
    solver::{settling::Loads, solve_active},
};

struct Island {
    indices: Vec<usize>,
    bodies: Vec<Body>,
    events: Events,
    loads: Loads,
    times: Vec<f64>,
    extra_queries: usize,
}

impl Island {
    fn run(&mut self, world: &BroadPhase, end: f64) -> bool {
        // 与 Roll::from_pivots 的路径上界一致，试算的纠位也不得越过组间隔离带。
        let roll = self
            .bodies
            .iter()
            .filter(|b| !b.prescribed)
            .map(|b| 0.5 * b.gravity.length() * end * end)
            .fold(0., f64::max);
        if roll >= CELL {
            return false;
        }
        let mut local = world.restricted(&self.indices, CELL - roll);
        local.supports.begin(end);
        let mut time = self
            .events
            .pending
            .iter()
            .map(|&(_, t)| t)
            .fold(end, f64::min);
        self.events
            .project(&mut self.bodies, 0., time, end, &mut Report::Off);
        while time < end {
            self.times.push(time);
            solve_active(
                &mut local,
                &mut self.bodies,
                time,
                &mut Report::Off,
                None,
                &mut self.loads,
                &mut self.events,
            );
            let Ok(next) =
                self.events
                    .advance(&mut local, &mut self.bodies, time, end, &mut Report::Off)
            else {
                return false;
            };
            if local.escaped {
                return false;
            }
            time = next;
        }
        self.extra_queries = local.step_stats.contact_queries;
        true
    }
}

impl Events {
    pub(in crate::solver) fn try_local(
        &mut self,
        broad: &mut BroadPhase,
        bodies: &mut [Body],
        loads: &mut Loads,
        dt: f64,
    ) -> bool {
        if bodies.len() < 8 || dt > DT {
            return false;
        }
        // 只沿首次扫掠的可写邻居扩展。两侧各保留一格，容纳改轨和滚动纠位。
        let mut owner = vec![usize::MAX; bodies.len()];
        let mut islands = Vec::new();
        let mut queue = Vec::new();
        for &(p, _) in &self.pending {
            let root = if bodies[p.a].prescribed { p.b } else { p.a };
            if owner[root] != usize::MAX {
                continue;
            }
            let index = islands.len();
            let mut indices = Vec::new();
            owner[root] = index;
            queue.push(root);
            while let Some(i) = queue.pop() {
                indices.push(i);
                broad.any(broad.sweep_bounds(i).expanded(2. * CELL), |j| {
                    if bodies[j].prescribed {
                        indices.push(j);
                    } else if owner[j] == usize::MAX {
                        owner[j] = index;
                        queue.push(j);
                    }
                    false
                });
            }
            indices.sort_unstable();
            indices.dedup();
            if indices.len() * 4 >= bodies.len() * 3 {
                return false;
            }
            islands.push(Island {
                bodies: indices.iter().map(|&i| bodies[i].clone()).collect(),
                events: Events {
                    origins: indices.iter().map(|&i| self.origins[i]).collect(),
                    ..Events::default()
                },
                loads: Loads::default(),
                indices,
                times: Vec::new(),
                extra_queries: 0,
            });
        }
        if !loads.distribute(&owner, &mut islands, |g| (&g.indices, &mut g.loads)) {
            return false;
        }
        for &(mut p, t) in &self.pending {
            let group = &mut islands[owner[p.a].min(owner[p.b])];
            let (Ok(a), Ok(b)) = (
                group.indices.binary_search(&p.a),
                group.indices.binary_search(&p.b),
            ) else {
                return false;
            };
            p.a = a;
            p.b = b;
            group.events.pending.push((p, t));
        }
        // 全场仍停在首个共同边界，任何一次改轨越界都可无损回到原事件队列。
        if !islands.iter_mut().all(|g| g.run(broad, dt)) {
            broad.islands.retries += 1;
            return false;
        }
        self.pending.clear();
        self.active.clear();
        self.project(bodies, 0., dt, dt, &mut Report::Off);
        let mut times = Vec::new();
        broad.islands.groups = islands.len();
        for mut group in islands {
            broad.islands.local_body_steps += group.indices.len() * group.times.len();
            broad.step_stats.contact_queries += group.extra_queries;
            times.append(&mut group.times);
            for (k, &i) in group.indices.iter().enumerate() {
                if !bodies[i].prescribed {
                    bodies[i].clone_from(&group.bodies[k]);
                    self.origins[i] = group.events.origins[k];
                }
            }
            loads.append_local(&group.indices, group.loads);
        }
        loads.merge();
        // 同刻并发事件在公共时间线上只推进一次，保留与完整审计一致的边界计数。
        times.sort_unstable_by(f64::total_cmp);
        times.dedup();
        broad.step_stats.sweep_queries += times.len();
        broad.step_stats.contact_queries += times.len();
        true
    }
}

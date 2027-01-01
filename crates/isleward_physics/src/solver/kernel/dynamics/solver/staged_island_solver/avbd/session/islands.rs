use super::{Batch, Body, Contact, Settings};
use rayon::prelude::*;

const MIN_ADAPTIVE_BODIES: usize = 16;

#[derive(Default)]
pub(super) struct Shards {
    lanes: Vec<Lane>,
    owner: Vec<(usize, usize)>,
    pending: Vec<usize>,
    used: usize,
}

#[derive(Default)]
struct Lane {
    global: Batch,
    groups: Vec<Batch>,
    large: usize,
    weight: usize,
    index: Vec<usize>,
    nodes: Vec<Body>,
    contacts: Vec<Contact>,
}

impl Shards {
    pub(super) fn active(&self) -> bool {
        self.used > 1 || self.used == 1 && self.lanes[0].large > 0
    }

    pub(super) fn assign(
        &mut self,
        batch: &Batch,
        nodes: &[Body],
        rows: &[Contact],
        workers: usize,
        adaptive: bool,
    ) {
        self.used = 0;
        if workers < 2 && (!adaptive || batch.slots.len() < MIN_ADAPTIVE_BODIES) {
            return;
        }
        let workers = workers.max(1);
        self.owner.resize(nodes.len(), (usize::MAX, 0));
        for &i in &batch.slots {
            self.owner[i] = (usize::MAX, 0);
        }
        if self.lanes.len() < workers {
            self.lanes.resize_with(workers, Lane::default);
        }
        let lanes = &mut self.lanes[..workers];
        for lane in &mut *lanes {
            lane.weight = 0;
            lane.large = 0;
            lane.global.slots.clear();
            lane.global.rows.clear();
            if lane.groups.is_empty() {
                lane.groups.push(Batch::default());
            }
            for group in &mut lane.groups {
                group.slots.clear();
                group.rows.clear();
            }
        }
        for &root in &batch.slots {
            if self.owner[root].0 != usize::MAX {
                continue;
            }
            let k = lanes
                .iter()
                .enumerate()
                .min_by_key(|(_, l)| l.weight)
                .unwrap()
                .0;
            self.used = self.used.max(k + 1);
            self.owner[root].0 = k;
            self.pending.clear();
            self.pending.push(root);
            let mut cursor = 0;
            while cursor < self.pending.len() {
                let i = self.pending[cursor];
                cursor += 1;
                lanes[k].weight += nodes[i].rows.len();
                for &(j, side) in &nodes[i].rows {
                    let other = rows[j].ends[1 - side];
                    if nodes[other].inertia.is_some() && self.owner[other].0 == usize::MAX {
                        self.owner[other].0 = k;
                        self.pending.push(other);
                    }
                }
            }
            // 小岛共用全预算。大岛独立停轮，避免调度分片改变收敛结果。
            if adaptive && self.pending.len() >= MIN_ADAPTIVE_BODIES {
                let lane = &mut lanes[k];
                lane.large += 1;
                if lane.large == lane.groups.len() {
                    lane.groups.push(Batch::default());
                }
                for &i in &self.pending {
                    self.owner[i].1 = lane.large;
                }
            }
        }
        if !self.active() {
            return;
        }
        // 只按连通性分配任务，不能用遍历顺序替代原刚体和力的累加顺序。
        for &i in &batch.slots {
            let (k, group) = self.owner[i];
            let lane = &mut self.lanes[k];
            let local = lane.global.slots.len();
            lane.groups[group]
                .slots
                .push(if self.used == 1 { i } else { local });
            lane.global.slots.push(i);
        }
        for &j in &batch.rows {
            let [a, b] = rows[j].ends;
            let dynamic = if nodes[a].inertia.is_some() { a } else { b };
            let (k, group) = self.owner[dynamic];
            let lane = &mut self.lanes[k];
            let local = lane.global.rows.len();
            lane.groups[group]
                .rows
                .push(if self.used == 1 { j } else { local });
            lane.global.rows.push(j);
        }
    }

    pub(super) fn run(
        &mut self,
        nodes: &mut [Body],
        rows: &mut [Contact],
        p: &Settings,
        h: f64,
        count: usize,
        correcting: bool,
    ) -> usize {
        let solve = |groups: &[Batch], bodies: &mut [Body], contacts: &mut [Contact]| {
            groups
                .iter()
                .enumerate()
                .filter(|(_, batch)| !batch.rows.is_empty())
                .map(|(index, batch)| {
                    batch.solve(bodies, contacts, p, h, count, !correcting && index > 0)
                })
                .max()
                .unwrap_or(0)
        };
        let lanes = &mut self.lanes[..self.used];
        if let [lane] = lanes {
            return solve(&lane.groups[..=lane.large], nodes, rows);
        }
        let rounds = lanes
            .par_iter_mut()
            .map(|lane| {
                lane.gather(nodes, rows);
                solve(
                    &lane.groups[..=lane.large],
                    &mut lane.nodes,
                    &mut lane.contacts,
                )
            })
            .max()
            .unwrap_or(0);
        for lane in lanes {
            for (&i, node) in lane.global.slots.iter().zip(&lane.nodes) {
                nodes[i].velocity = node.velocity;
                nodes[i].delta = node.delta;
            }
            for (&j, row) in lane.global.rows.iter().zip(&lane.contacts) {
                rows[j].impulse = row.impulse;
                rows[j].rho = row.rho;
                rows[j].stick = row.stick;
            }
        }
        rounds
    }
}

impl Lane {
    fn gather(&mut self, nodes: &[Body], rows: &[Contact]) {
        self.index.clear();
        self.index.resize(nodes.len(), usize::MAX);
        let mut len = self.global.slots.len();
        if self.nodes.len() < len {
            self.nodes.resize_with(len, Body::default);
        }
        for (local, &i) in self.global.slots.iter().enumerate() {
            self.index[i] = local;
            let out = &mut self.nodes[local];
            out.velocity = nodes[i].velocity;
            out.free = nodes[i].free;
            out.inertia = nodes[i].inertia;
            out.rows.clear();
        }
        self.contacts.clear();
        for &j in &self.global.rows {
            let mut row = rows[j];
            for (side, end) in row.ends.iter_mut().enumerate() {
                let src = &nodes[*end];
                let id = &mut self.index[*end];
                if *id == usize::MAX {
                    assert!(src.inertia.is_none());
                    *id = len;
                    if self.nodes.len() == len {
                        self.nodes.push(Body::default());
                    }
                    self.nodes[len].velocity = src.velocity;
                    self.nodes[len].delta = src.delta;
                    len += 1;
                } else if src.inertia.is_some() {
                    self.nodes[*id].rows.push((self.contacts.len(), side));
                }
                *end = *id;
            }
            self.contacts.push(row);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Inertia, PARAMS, Session, Vector, tests::point};
    use super::*;

    fn stacks(count: usize) -> Session {
        let mut s = Session::default();
        s.nodes.resize_with(2 * count + 1, Body::default);
        s.nodes[0].velocity.linvel = Vector::new(0.2, 0.1, 0.3);
        s.slots.extend(0..s.nodes.len());
        for node in &mut s.nodes[1..] {
            node.inertia = Some(Inertia {
                mass: 1.,
                columns: [Vector::X, Vector::Y, Vector::Z],
            });
            node.free.linvel = -Vector::Z;
            node.velocity = node.free;
        }
        for i in 1..=count {
            for ends in [[i, 0], [i + count, i], [0, i]] {
                for (side, id) in ends.into_iter().enumerate() {
                    if id != 0 {
                        s.nodes[id].rows.push((s.contacts.len(), side));
                    }
                }
                s.contacts.push(Contact {
                    ends,
                    correction: -0.05,
                    arms: [0.1 * Vector::X, 0.2 * Vector::Y],
                    ..point()
                });
            }
        }
        s
    }

    fn columns(speeds: &[f64], height: usize) -> Session {
        let mut s = Session::default();
        s.nodes.push(Body::default());
        for &speed in speeds {
            let mut lower = 0;
            for _ in 0..height {
                let id = s.nodes.len();
                let mut node = Body {
                    inertia: Some(Inertia {
                        mass: 1.,
                        columns: [Vector::X, Vector::Y, Vector::Z],
                    }),
                    ..Body::default()
                };
                node.free.linvel = -speed * Vector::Z;
                node.velocity = node.free;
                node.rows.push((s.contacts.len(), 0));
                if lower != 0 {
                    s.nodes[lower].rows.push((s.contacts.len(), 1));
                }
                s.nodes.push(node);
                s.contacts.push(Contact {
                    ends: [id, lower],
                    ..point()
                });
                lower = id;
            }
        }
        s.slots.extend(0..s.nodes.len());
        s.partition(&PARAMS);
        s
    }

    #[test]
    fn cached_rate_is_valid_only_for_the_first_endpoint_of_each_sweep() {
        let mut cached = stacks(2);
        let mut fresh = stacks(2);
        for s in [&mut cached, &mut fresh] {
            s.partition(&PARAMS);
        }
        let h = 1. / 240.;
        for round in 0..12 {
            for row in &mut fresh.contacts {
                row.first_rate = None;
            }
            for s in [&mut cached, &mut fresh] {
                if round == 6 {
                    s.batches[0].slots.reverse();
                }
                s.batches[0].iterate(&mut s.nodes, &mut s.contacts, &PARAMS, h, None);
            }
            for (x, y) in cached.nodes.iter().zip(&fresh.nodes) {
                assert_eq!(x.velocity, y.velocity);
            }
            for (x, y) in cached.contacts.iter().zip(&fresh.contacts) {
                assert_eq!(x.impulse, y.impulse);
                assert_eq!(x.first_rate, Some(x.rate(&cached.nodes)));
            }
        }
        for row in &mut fresh.contacts {
            row.first_rate = None;
        }
        cached.repair(&PARAMS, h);
        fresh.repair(&PARAMS, h);
        for (x, y) in cached.nodes.iter().zip(&fresh.nodes) {
            assert_eq!(x.velocity, y.velocity);
        }
    }

    #[test]
    fn stop_is_local_even_when_components_share_a_lane_and_ground() {
        let h = 0.;
        let mut light = columns(&[0.0001], 32);
        assert_eq!(light.run(&PARAMS, h, false), 24);
        let mut pressed = columns(&[0.0001], 32);
        assert_eq!(pressed.run(&PARAMS, 1. / 240., false), PARAMS.regular);
        let mut small = columns(&[0.0001; 8], 8);
        assert_eq!(small.run(&PARAMS, h, false), PARAMS.instant);
        let mut single = columns(&[0.0001, 1., 1., 1.], 32);
        let mut parallel = columns(&[0.0001, 1., 1., 1.], 32);
        let config = Settings {
            parallel: false,
            ..PARAMS
        };
        assert_eq!(single.run(&config, h, false), PARAMS.instant);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        assert_eq!(
            pool.install(|| parallel.run(&PARAMS, h, false)),
            PARAMS.instant
        );
        assert_eq!(parallel.shards[0].used, 4);
        for (a, b) in single.contacts.iter().zip(&parallel.contacts) {
            assert_eq!(a.impulse, b.impulse);
            assert_eq!(a.rho, b.rho);
        }
        for (a, b) in single.nodes.iter().zip(&light.nodes) {
            assert_eq!(a.velocity, b.velocity);
        }
        for (a, b) in single.nodes.iter().zip(&parallel.nodes) {
            assert_eq!(a.velocity, b.velocity);
        }
    }

    #[test]
    fn independent_stacks_match_serial_with_a_shared_moving_boundary() {
        let mut a = stacks(128);
        let mut b = stacks(128);
        let serial = Settings {
            regular: 9,
            correction: 7,
            parallel: false,
            ..PARAMS
        };
        let parallel = Settings {
            parallel: true,
            ..serial
        };
        let h = 1. / 240.;
        a.partition(&serial);
        b.partition(&parallel);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        for correction in [false, true] {
            let execute = |s: &mut Session, p| {
                if correction {
                    s.repair(p, h)
                } else {
                    s.run(p, h, false)
                }
            };
            assert_eq!(
                execute(&mut a, &serial),
                pool.install(|| execute(&mut b, &parallel))
            );
            assert_eq!(b.shards[0].used, 4);
            for (x, y) in a.nodes.iter().zip(&b.nodes) {
                assert_eq!(x.velocity, y.velocity);
                assert_eq!(x.delta, y.delta);
            }
            for (x, y) in a.contacts.iter().zip(&b.contacts) {
                assert_eq!(x.impulse, y.impulse);
                assert_eq!(x.rho, y.rho);
                assert_eq!(x.stick, y.stick);
            }
        }
    }
}

use super::{Batch, Body, Contact, Settings};
use rayon::prelude::*;

#[derive(Default)]
pub(super) struct Shards {
    lanes: Vec<Lane>,
    owner: Vec<usize>,
    pending: Vec<usize>,
    used: usize,
}

#[derive(Default)]
struct Lane {
    global: Batch,
    local: Batch,
    weight: usize,
    index: Vec<usize>,
    nodes: Vec<Body>,
    contacts: Vec<Contact>,
}

impl Shards {
    pub(super) fn active(&self) -> bool {
        self.used > 1
    }

    pub(super) fn assign(
        &mut self,
        batch: &Batch,
        nodes: &[Body],
        rows: &[Contact],
        workers: usize,
    ) {
        self.used = 0;
        if workers < 2 {
            return;
        }
        self.owner.resize(nodes.len(), usize::MAX);
        for &i in &batch.slots {
            self.owner[i] = usize::MAX;
        }
        if self.lanes.len() < workers {
            self.lanes.resize_with(workers, Lane::default);
        }
        let lanes = &mut self.lanes[..workers];
        for lane in &mut *lanes {
            lane.weight = 0;
            lane.global.slots.clear();
            lane.global.rows.clear();
        }
        for &root in &batch.slots {
            if self.owner[root] != usize::MAX {
                continue;
            }
            let k = lanes
                .iter()
                .enumerate()
                .min_by_key(|(_, l)| l.weight)
                .unwrap()
                .0;
            self.used = self.used.max(k + 1);
            self.owner[root] = k;
            self.pending.push(root);
            while let Some(i) = self.pending.pop() {
                lanes[k].weight += nodes[i].rows.len();
                for &(j, side) in &nodes[i].rows {
                    let other = rows[j].ends[1 - side];
                    if nodes[other].inertia.is_some() && self.owner[other] == usize::MAX {
                        self.owner[other] = k;
                        self.pending.push(other);
                    }
                }
            }
        }
        if !self.active() {
            return;
        }
        // 只按连通性分配任务，不能用遍历顺序替代原刚体和力的累加顺序。
        for &i in &batch.slots {
            self.lanes[self.owner[i]].global.slots.push(i);
        }
        for &j in &batch.rows {
            let [a, b] = rows[j].ends;
            let dynamic = if nodes[a].inertia.is_some() { a } else { b };
            self.lanes[self.owner[dynamic]].global.rows.push(j);
        }
    }

    pub(super) fn run(
        &mut self,
        nodes: &mut [Body],
        rows: &mut [Contact],
        p: &Settings,
        h: f64,
        count: usize,
    ) {
        let lanes = &mut self.lanes[..self.used];
        lanes.par_iter_mut().for_each(|lane| {
            lane.gather(nodes, rows);
            for _ in 0..count {
                lane.local
                    .iterate(&mut lane.nodes, &mut lane.contacts, p, h);
            }
        });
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
        self.local.slots.clear();
        self.local.slots.extend(0..len);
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
                    len += 1;
                } else if src.inertia.is_some() {
                    self.nodes[*id].rows.push((self.contacts.len(), side));
                }
                *end = *id;
            }
            self.contacts.push(row);
        }
        self.local.rows.clear();
        self.local.rows.extend(0..self.contacts.len());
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

    #[test]
    fn independent_stacks_match_serial_with_a_shared_moving_boundary() {
        let mut a = stacks(128);
        let mut b = stacks(128);
        let serial = Settings {
            regular: 9,
            correction: 7,
            parallel: false,
            ..*PARAMS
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

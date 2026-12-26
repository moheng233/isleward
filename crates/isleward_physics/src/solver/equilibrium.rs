use super::{Body, Constraint, DVec3, Pair, SupportCache, block, settling::Loads};
use std::sync::Arc;

#[derive(Clone, Default)]
struct Group {
    pairs: Vec<Pair>,
    rows: Vec<Constraint>,
    fixed: bool,
    moving: bool,
    end_clear: bool,
    matched: usize,
    changed: bool,
}

#[derive(Clone, Default)]
pub(crate) struct Equilibrium {
    dt: f64,
    before: Vec<Body>,
    same: Vec<bool>,
    owner: Vec<usize>,
    groups: Vec<Group>,
    pub(super) active: Vec<Pair>,
    pub(super) restored: Vec<Constraint>,
}

fn unchanged(a: &Body, b: &Body, dt: f64) -> bool {
    a.id == b.id
        && a.prescribed == b.prescribed
        && a.pose.rotation == b.pose.rotation
        && a.pose.translation + dt * a.linear == b.pose.translation
        && a.linear == b.linear
        && a.angular == b.angular
        && a.gravity == b.gravity
        && a.mass == b.mass
        && Arc::ptr_eq(&a.colliders, &b.colliders)
}

impl Group {
    fn translate(&mut self, before: &[Body], bodies: &[Body], dt: f64) -> bool {
        for c in &mut self.rows {
            let point = c.point + dt * before[c.pair.a].linear;
            for i in [c.pair.a, c.pair.b] {
                if point - bodies[i].center() != c.point - before[i].center()
                    || point - bodies[i].pose.translation != c.point - before[i].pose.translation
                {
                    return false;
                }
            }
            c.point = point;
        }
        true
    }
}

fn writable(p: Pair, bodies: &[Body]) -> usize {
    if bodies[p.a].prescribed { p.b } else { p.a }
}

impl Equilibrium {
    pub(super) fn enabled(&self) -> bool {
        !self.before.is_empty()
    }

    pub(super) fn begin(&mut self, bodies: &[Body], dt: f64) {
        self.same.clear();
        self.same.extend(bodies.iter().enumerate().map(|(i, b)| {
            self.dt == dt && self.before.get(i).is_some_and(|old| unchanged(old, b, dt))
        }));
        for g in &mut self.groups {
            if g.moving
                && (g.pairs.iter().any(|p| p.b >= bodies.len())
                    || !g.translate(&self.before, bodies, dt))
            {
                *g = Group::default();
            }
        }
        bodies.clone_into(&mut self.before);
        self.dt = dt;
    }

    pub(super) fn select(&mut self, pairs: &[Pair], bodies: &[Body]) {
        self.active.clear();
        self.restored.clear();
        let mut old = std::mem::take(&mut self.groups);
        let mut owner = vec![usize::MAX; bodies.len()];
        // 用完整候选集做保守失效。规定平台可属于多个组，移走旧支撑也必须使原组失效。
        for indices in block::groups(pairs.iter().copied(), bodies) {
            let key = writable(pairs[indices[0]], bodies);
            let velocity = self.before[key].linear;
            let steady = indices.iter().all(|&i| {
                [pairs[i].a, pairs[i].b].into_iter().all(|k| {
                    let b = &self.before[k];
                    (b.prescribed || b.sleeping) && b.angular == DVec3::ZERO && b.linear == velocity
                })
            });
            if !steady {
                continue;
            }
            let prev = self.owner.get(key).and_then(|&i| old.get_mut(i));
            let mut group = match prev {
                Some(g)
                    if g.pairs
                        .iter()
                        .copied()
                        .eq(indices.iter().map(|&i| pairs[i]))
                        && g.pairs.iter().all(|p| self.same[p.a] && self.same[p.b]) =>
                {
                    std::mem::take(g)
                }
                _ => Group {
                    pairs: indices.iter().map(|&i| pairs[i]).collect(),
                    moving: velocity != DVec3::ZERO,
                    ..Group::default()
                },
            };
            group.matched = 0;
            group.changed = false;
            for p in &group.pairs {
                for k in [p.a, p.b] {
                    if !bodies[k].prescribed {
                        owner[k] = self.groups.len();
                    }
                }
            }
            self.groups.push(group);
        }
        self.owner = owner;
        self.active.extend(pairs.iter().copied().filter(|&p| {
            let i = self.owner[writable(p, bodies)];
            i == usize::MAX || self.groups[i].moving || self.groups[i].rows.is_empty()
        }));
    }

    // 刻末没有重力初速，临界棱的选轴可能与刻首不同。只沿用曾在同一末态验证过的无穿透组。
    pub(super) fn select_end(&mut self, pairs: &[Pair], bodies: &[Body]) -> usize {
        self.active.clear();
        self.same.fill(false);
        for indices in block::groups(pairs.iter().copied(), bodies) {
            let key = writable(pairs[indices[0]], bodies);
            let Some(g) = self.groups.get_mut(self.owner[key]) else {
                continue;
            };
            if !g.fixed
                || g.moving
                || !g
                    .pairs
                    .iter()
                    .copied()
                    .eq(indices.iter().map(|&i| pairs[i]))
            {
                continue;
            }
            if !g.pairs.iter().all(|p| {
                [p.a, p.b].into_iter().all(|k| {
                    let b = &bodies[k];
                    b.pose == self.before[k].pose
                        && b.linear == DVec3::ZERO
                        && b.angular == DVec3::ZERO
                })
            }) {
                continue;
            }
            for p in &g.pairs {
                self.same[writable(*p, bodies)] = g.end_clear;
            }
            g.end_clear = true;
        }
        self.active.extend(
            pairs
                .iter()
                .copied()
                .filter(|&p| !self.same[writable(p, bodies)]),
        );
        pairs.len() - self.active.len()
    }

    pub(super) fn check_end(&mut self, contacts: &[Constraint]) {
        for c in contacts.iter().filter(|c| c.depth > super::PENETRATION_M) {
            for k in [c.pair.a, c.pair.b] {
                if let Some(g) = self.groups.get_mut(self.owner[k]) {
                    g.end_clear = false;
                }
            }
        }
    }

    // 共移会改变世界坐标裁剪中的舍入。重建后逐行核对接触特征与点序再跳过求解。
    fn check_translation(&mut self, bodies: &[Body], contacts: &mut Vec<Constraint>) {
        for c in contacts.iter() {
            let Some(g) = self.groups.get_mut(self.owner[writable(c.pair, bodies)]) else {
                continue;
            };
            if g.moving && g.fixed {
                g.fixed = g.rows.get(g.matched).is_some_and(|r| {
                    *r == Constraint {
                        j: r.j,
                        friction: r.friction,
                        ..*c
                    }
                });
                g.matched += 1;
            }
        }
        for g in &mut self.groups {
            if g.moving {
                g.fixed &= g.matched == g.rows.len();
                g.matched = 0;
            }
        }
        contacts.retain(|c| {
            !self
                .groups
                .get(self.owner[writable(c.pair, bodies)])
                .is_some_and(|g| g.fixed)
        });
    }

    pub(super) fn restore(
        &mut self,
        bodies: &mut [Body],
        loads: &mut Loads,
        contacts: &mut Vec<Constraint>,
    ) -> usize {
        if self.groups.iter().any(|g| g.moving && g.fixed) {
            self.check_translation(bodies, contacts);
        }
        let fresh = contacts.len();
        for (k, &i) in self.owner.iter().enumerate() {
            if i != usize::MAX && self.groups[i].fixed {
                bodies[k].linear = self.before[k].linear;
                bodies[k].sleeping = true;
            }
        }
        for g in &self.groups {
            if g.fixed {
                self.restored.extend_from_slice(&g.rows);
            } else if !g.moving {
                // 静止位姿也可能对应持续变化的冗余反力，仅复用几何，仍按原行序验证热启动并迭代。
                contacts.extend(g.rows.iter().map(|&c| Constraint {
                    j: 0.,
                    friction: DVec3::ZERO,
                    ..c
                }));
            }
        }
        if contacts.len() > fresh {
            contacts.sort_by_key(|c| c.pair);
        }
        loads.record(&self.restored, 0.);
        if !self.restored.is_empty() {
            loads.merge();
        }
        self.restored.len() + contacts.len() - fresh
    }

    pub(super) fn confirm(
        &mut self,
        contacts: &[Constraint],
        bodies: &[Body],
        supports: &SupportCache,
    ) {
        // 连续两次完整解必须产生相同的全部锚点和冲量，保证下刻热启动也处于同一不动点。
        for c in contacts {
            let Some(g) = self.groups.get_mut(self.owner[writable(c.pair, bodies)]) else {
                continue;
            };
            if !supports.contains(c, bodies) {
                g.matched = usize::MAX;
            }
            if g.matched == usize::MAX {
                continue;
            }
            if g.rows.get(g.matched) != Some(c) {
                g.changed = true;
                g.rows.truncate(g.matched);
                g.rows.push(*c);
            }
            g.matched += 1;
        }
        for g in &mut self.groups {
            if g.fixed {
                continue;
            }
            if g.matched == usize::MAX
                || !g.pairs.iter().all(|p| {
                    [p.a, p.b].into_iter().all(|i| {
                        let b = &bodies[i];
                        b.prescribed || (b.sleeping && b.linear == self.before[i].linear)
                    })
                })
            {
                g.rows.clear();
                continue;
            }
            g.fixed = !g.changed && g.matched != 0 && g.matched == g.rows.len();
            g.rows.truncate(g.matched);
        }
    }
}

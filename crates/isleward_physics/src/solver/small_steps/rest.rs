use super::{
    Body, BroadPhase, Constraint, ContactDiagnostic, DVec3, PENETRATION_M, REPORT_IMPULSE_NS,
    SmallSteps,
};
use crate::{
    Pose,
    solver::{
        Pair, Report,
        audit::{Attempt, AttemptKind, ContactRow},
    },
};

#[derive(Clone, Default)]
pub(super) struct Resting {
    before: Vec<Option<(Pose, DVec3)>>,
    pub(super) fixed: Vec<bool>,
    pub(super) reactions: Vec<(Pair, ContactDiagnostic)>,
    queue: Vec<usize>,
}

impl Resting {
    pub(super) fn invalidate(&mut self, valid: impl Fn(usize) -> bool) {
        for (i, stamp) in self.before.iter_mut().enumerate() {
            if !valid(i) {
                *stamp = None;
            }
        }
    }

    pub(super) fn begin(&mut self, bodies: &[Body], enabled: bool) -> bool {
        let same_size = self.before.len() == bodies.len();
        self.before.resize(bodies.len(), None);
        self.fixed.clear();
        self.fixed
            .extend(self.before.iter_mut().zip(bodies).map(|(old, b)| {
                let stamp = (enabled
                    && (b.prescribed || b.sleeping)
                    && b.linear == DVec3::ZERO
                    && b.angular == DVec3::ZERO)
                    .then_some((b.pose, b.gravity));
                let same = stamp.is_some() && *old == stamp;
                *old = stamp;
                same
            }));
        same_size && self.fixed.iter().all(|&x| x)
    }

    pub(super) fn wake_neighbours(
        &mut self,
        bodies: &[Body],
        previous: &[(Pair, DVec3)],
        pairs: &[Pair],
        incident: &[Vec<usize>],
    ) {
        // 被拆走的支撑只在旧候选中可见，新加入的载荷只在新候选中可见。
        for p in previous.iter().map(|x| &x.0).chain(pairs) {
            for (i, j) in [(p.a, p.b), (p.b, p.a)] {
                if self.fixed.get(i) == Some(&true)
                    && !bodies[i].prescribed
                    && self.fixed.get(j) != Some(&true)
                {
                    self.fixed[i] = false;
                    self.queue.push(i);
                }
            }
        }
        while let Some(i) = self.queue.pop() {
            for &slot in &incident[i] {
                let p = pairs[slot];
                let j = if i == p.a { p.b } else { p.a };
                if self.fixed[j] && !bodies[j].prescribed {
                    self.fixed[j] = false;
                    self.queue.push(j);
                }
            }
        }
        self.reactions.retain(|(p, _)| {
            self.fixed.get(p.a) == Some(&true) && self.fixed.get(p.b) == Some(&true)
        });
    }

    pub(super) fn capture(&mut self, rows: &[Constraint], bodies: &[Body]) {
        for (stamp, b) in self.before.iter_mut().zip(bodies) {
            if !b.prescribed && !b.sleeping {
                *stamp = None;
            }
        }
        for c in rows {
            let p = c.pair;
            if !c.steady || c.depth > PENETRATION_M {
                for i in [p.a, p.b] {
                    if !bodies[i].prescribed {
                        self.before[i] = None;
                    }
                }
            } else if self.before[p.a].is_some() && self.before[p.b].is_some() && c.j > 0. {
                self.reactions.push((p, c.diagnostic(bodies, 0.)));
            }
        }
    }
}

impl SmallSteps {
    pub(super) fn restore(
        &mut self,
        broad: &mut BroadPhase,
        time: f64,
        bodies: &[Body],
        report: &mut Report<'_>,
    ) {
        let count = self.rest.reactions.len();
        if count == 0 {
            return;
        }
        broad.islands.restored_rows += count;
        if let Some(s) = report.sample() {
            s.attempts.push(Attempt {
                kind: AttemptKind::Warm,
                accepted: true,
                rows: (0..count).collect(),
            });
            s.rows
                .extend(self.rest.reactions.iter().map(|&(p, c)| ContactRow {
                    leaves: [p.ca, p.cb],
                    centers: [bodies[p.a].center(), bodies[p.b].center()],
                    seed_normal: c.normal_impulse,
                    seed_friction: c.friction_impulse,
                    net: ContactDiagnostic { time, ..c },
                }));
        }
        self.stats.cached_rows += count;
        self.stats.warm_rows += count;
        for &(pair, c) in &self.rest.reactions {
            if c.normal_impulse <= REPORT_IMPULSE_NS {
                continue;
            }
            self.impulses.push(ContactDiagnostic { time, ..c });
            self.steady_pairs.push(Some(pair));
        }
    }
}

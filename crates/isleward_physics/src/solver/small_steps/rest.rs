use super::{
    Body, BroadPhase, Constraint, ContactDiagnostic, DVec3, PENETRATION_M, REPORT_IMPULSE_NS,
    SmallSteps, activation::Activation,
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
    frozen_rows: usize,
    response: Vec<(DVec3, DVec3)>,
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

    pub(super) fn begin(&mut self, bodies: &[Body], balanced: &[bool], enabled: bool) -> bool {
        let same_size = self.before.len() == bodies.len();
        self.before.resize(bodies.len(), None);
        self.fixed.clear();
        self.fixed.extend(
            self.before
                .iter_mut()
                .zip(bodies)
                .enumerate()
                .map(|(i, (old, b))| {
                    let stamp = (enabled
                        && (b.prescribed || b.sleeping || balanced.get(i) == Some(&true))
                        && b.linear == DVec3::ZERO
                        && b.angular == DVec3::ZERO)
                        .then_some((b.pose, b.gravity));
                    let same = stamp.is_some() && *old == stamp;
                    *old = stamp;
                    same
                }),
        );
        same_size && self.fixed.iter().all(|&x| x)
    }

    pub(super) fn pending_reactions(&self) -> impl Iterator<Item = Pair> + '_ {
        self.reactions[self.frozen_rows..].iter().map(|&(p, _)| p)
    }

    pub(super) fn wake_neighbours(
        &mut self,
        bodies: &[Body],
        pairs: &[(Pair, DVec3)],
        incident: &[Vec<usize>],
        isolated: bool,
        touching: impl Fn(Pair) -> bool,
    ) {
        // 活动体可能仅在扫掠包围盒内，不能隔空使整座休眠堆的反力失效。
        let dependent = |i: usize, j: usize, pair: Pair| {
            !bodies[i].sleeping || bodies[j].sleeping || bodies[j].prescribed || touching(pair)
        };
        // 已移除的基座可能只在上一次的反力账本中出现。
        if !isolated {
            self.frozen_rows = 0;
        }
        let previous = self.reactions[self.frozen_rows..]
            .iter()
            .map(|(p, _)| (*p, false));
        for (p, current) in previous.chain(pairs.iter().map(|(p, _)| (*p, true))) {
            for (i, j) in [(p.a, p.b), (p.b, p.a)] {
                if self.fixed.get(i) == Some(&true)
                    && !bodies[i].prescribed
                    && self.fixed.get(j) != Some(&true)
                    && (!current || dependent(i, j, p))
                {
                    self.fixed[i] = false;
                    self.queue.push(i);
                }
            }
        }
        while let Some(i) = self.queue.pop() {
            for &slot in &incident[i] {
                let p = pairs[slot].0;
                let j = if i == p.a { p.b } else { p.a };
                if self.fixed[j] && !bodies[j].prescribed && dependent(j, i, p) {
                    self.fixed[j] = false;
                    self.queue.push(j);
                }
            }
        }
        // 仅在隔离成立时复用已验证的静载前缀。保留原顺序，仍逐子步发布全部反力。
        self.reactions
            .extract_if(self.frozen_rows.., |(p, _)| {
                self.fixed.get(p.a) != Some(&true) || self.fixed.get(p.b) != Some(&true)
            })
            .for_each(drop);
        let frozen = |i: usize| bodies[i].sleeping || bodies[i].prescribed;
        while let Some((p, _)) = self.reactions.get(self.frozen_rows) {
            if !frozen(p.a) || !frozen(p.b) {
                break;
            }
            self.frozen_rows += 1;
        }
    }

    pub(super) fn audit_cached(&self, report: &mut Report<'_>) {
        if let Some(s) = report.sample() {
            for (i, v) in s.solved.iter_mut().enumerate() {
                if self.fixed[i] && v.sleeping {
                    (v.linear, v.angular) = self.response[i];
                }
            }
        }
    }

    pub(super) fn capture(
        &mut self,
        rows: &[Constraint],
        bodies: &mut [Body],
        activation: &Activation,
        balanced: &[bool],
    ) {
        self.response
            .resize(bodies.len(), (DVec3::ZERO, DVec3::ZERO));
        for (i, (stamp, b)) in self.before.iter_mut().zip(&mut *bodies).enumerate() {
            if b.prescribed {
                continue;
            }
            if !activation.asleep(i) {
                self.response[i] = (DVec3::ZERO, DVec3::ZERO);
                if !balanced[i] {
                    *stamp = None;
                }
                continue;
            }
            if !self.fixed[i] {
                // 静载反力由冻结姿态上的重力试算得到，不能复用最后一次运动中的碰撞冲量。
                self.response[i] = (b.linear, b.angular);
            }
            b.sleeping = true;
            b.linear = DVec3::ZERO;
            b.angular = DVec3::ZERO;
        }
        for c in rows {
            let p = c.pair;
            if !c.steady || c.depth > PENETRATION_M {
                for i in [p.a, p.b] {
                    if !bodies[i].prescribed && !activation.asleep(i) {
                        self.before[i] = None;
                    }
                }
            }
            if self.before[p.a].is_some() && self.before[p.b].is_some() && c.j > 0. {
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

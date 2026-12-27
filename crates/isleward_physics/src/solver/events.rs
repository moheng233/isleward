use super::{
    Aabb, Body, BroadPhase, Collider, LocalTree, Pair, Pose, Report, Shape, integrate, separation,
};
use glam::DVec3;

#[derive(Default)]
pub(super) struct Events {
    pub active: Vec<bool>,
    pub changed: Vec<usize>,
    pub paths: Vec<Option<Aabb>>,
    pending: Vec<(Pair, f64)>,
    origins: Vec<Origin>,
    moving: Vec<usize>,
    arrivals: Vec<(usize, f64, usize)>,
}

struct Origin {
    pose: Pose,
    time: f64,
    tracked: bool,
}

// 只有相对平移时，当前分离轴在后续任意时刻的间隙才是这条直线。
fn separated_until(broad: &BroadPhase, bodies: &[Body], p: Pair, start: f64, ready: f64) -> f64 {
    let (a, b) = (&bodies[p.a], &bodies[p.b]);
    // 扫掠叶号属于合并后的表面，不能反查原始体素盒。
    let ca = &broad.local(p.a).surface().colliders()[p.ca];
    let cb = &broad.local(p.b).surface().colliders()[p.cb];
    let v = b.linear - a.linear;
    let offset = b.pose.translation - a.pose.translation;
    let left = Shape::new(
        Pose {
            translation: DVec3::ZERO,
            ..a.pose
        },
        ca,
    );
    let right = Shape::new(
        Pose {
            translation: offset + v * (ready - start),
            ..b.pose
        },
        cb,
    );
    let plane = separation(&left, &right);
    let speed = -v.dot(plane.normal);
    let scale = offset.abs()
        + v.abs() * (ready - start)
        + ca.min.abs().max(ca.max.abs())
        + cb.min.abs().max(cb.max.abs());
    let margin = 32. * f64::EPSILON * scale.element_sum();
    if speed > 0. && plane.gap > margin {
        ready + (plane.gap - margin) / speed
    } else {
        ready
    }
}

impl Events {
    pub(super) fn restart_substep(&mut self) {
        // 保留整刻扫掠范围供机构合组，子步内的改轨与到达时刻不能跨步复用。
        self.active.clear();
        self.changed.clear();
        self.pending.clear();
        self.origins.clear();
        self.moving.clear();
        self.arrivals.clear();
    }

    pub(super) fn record(&mut self, broad: &BroadPhase, bodies: &[Body], dt: f64) {
        if self.paths.is_empty() {
            return;
        }
        for (i, (path, b)) in self.paths.iter_mut().zip(bodies).enumerate() {
            if !b.prescribed
                && let Some(next) = broad.segment_bounds(i, b, dt)
            {
                *path = Some(path.map_or(next, |old| old.union(next)));
            }
        }
    }

    // 固定距离预留会令异速来件分批给同一刚体施力。只延后到另一份已有的安全期限，
    // 且不得跨过任何真实相交。按端点查找，不跨只读基座、不改变叶对顺序。
    fn align_arrivals(&mut self, broad: &BroadPhase, bodies: &[Body], start: f64, retained: usize) {
        if self.pending.len() < 2 {
            return;
        }
        self.arrivals.clear();
        for (i, &(p, t)) in self.pending.iter().enumerate() {
            if bodies[p.a].angular != DVec3::ZERO || bodies[p.b].angular != DVec3::ZERO {
                continue;
            }
            for k in [p.a, p.b] {
                if !bodies[k].prescribed {
                    self.arrivals.push((k, t, i));
                }
            }
        }
        self.arrivals
            .sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
        for group in self.arrivals.chunk_by(|a, b| a.0 == b.0) {
            if group.len() == 1 || group.iter().all(|a| a.2 < retained) {
                continue;
            }
            let last = group.last().unwrap().1;
            for &(_, t, i) in group {
                if t == last {
                    break;
                }
                let (pair, deadline) = &mut self.pending[i];
                let until = separated_until(broad, bodies, *pair, start, t);
                let end = group.partition_point(|a| a.1 <= until);
                *deadline = deadline.max(group[end - 1].1);
            }
        }
    }

    pub(super) fn arrivals_at(&self, time: f64) -> impl Iterator<Item = Pair> {
        self.pending
            .iter()
            .filter_map(move |&(p, t)| (t == time).then_some(p))
    }

    pub(super) fn active_since(&self, i: usize, last: bool) -> Option<f64> {
        (last || self.active[i]).then(|| self.origins.get(i).map_or(0., |origin| origin.time))
    }

    pub(super) fn moving(&self) -> Option<&[usize]> {
        (!self.origins.is_empty()).then_some(&self.moving)
    }

    pub(super) fn mark(&mut self, i: usize) {
        if !self.active[i] {
            self.active[i] = true;
            self.changed.push(i);
        }
    }

    pub(super) fn mark_pair(&mut self, p: Pair, bodies: &[Body]) {
        for i in [p.a, p.b] {
            if !bodies[i].prescribed {
                self.mark(i);
            }
        }
    }

    pub(super) fn redirect(&mut self, paths: &mut [Body], bodies: &[Body]) {
        if self.active.is_empty() {
            for (path, b) in paths.iter_mut().zip(bodies) {
                path.linear = b.linear;
                path.angular = b.angular;
            }
            return;
        }
        for &i in &self.changed {
            paths[i].linear = bodies[i].linear;
            paths[i].angular = bodies[i].angular;
            if !self.origins[i].tracked {
                self.origins[i].tracked = true;
                self.moving.push(i);
            }
        }
    }

    pub(super) fn advance_with(
        &mut self,
        broad: &mut BroadPhase,
        bodies: &mut [Body],
        span: std::ops::Range<f64>,
        report: &mut Report<'_>,
        candidates: Option<&[(Pair, DVec3)]>,
        mut interval: impl FnMut(Pair, &Body, &Collider, &Body, &Collider, f64, DVec3) -> f64,
    ) -> Result<f64, String> {
        let (time, end) = (span.start, span.end);
        if time == 0.
            && bodies
                .iter()
                .all(|b| b.angular == DVec3::ZERO && b.linear == bodies[0].linear)
        {
            self.record(broad, bodies, end);
            broad.translate_index(bodies[0].linear * end);
            self.project(bodies, time, end, end, report);
            return Ok(end);
        }
        // 没有改轨的两端仍受上次整段扫掠的保证。远处的时间切分不续期、不提前重解。
        let changed = |p: Pair| self.active.is_empty() || self.active[p.a] || self.active[p.b];
        self.pending.retain(|&(p, _)| !changed(p));
        let remaining = end - time;
        let mut valid = true;
        let retained = self.pending.len();
        let mut sweep = |p: Pair, left: &LocalTree, right: &LocalTree, axis| {
            let safe = interval(
                p,
                &bodies[p.a],
                &left.colliders()[p.ca],
                &bodies[p.b],
                &right.colliders()[p.cb],
                remaining,
                axis,
            );
            if !safe.is_finite() || time + safe <= time {
                valid = false;
            } else if safe < remaining && time + safe < end {
                self.pending.push((p, time + safe));
            }
        };
        if let Some(pairs) = candidates {
            for &(p, axis) in pairs {
                if changed(p) {
                    sweep(
                        p,
                        broad.local(p.a).surface(),
                        broad.local(p.b).surface(),
                        axis,
                    );
                }
            }
        } else if self.active.is_empty() {
            broad.for_each_contact_pair(bodies, remaining, |p, l, r| sweep(p, l, r, DVec3::ZERO));
        } else {
            broad.sync(bodies, remaining);
            broad.visit_active(&mut self.active, |p, left, right| {
                sweep(p, left, right, DVec3::ZERO);
                false
            });
            self.pending[retained..].sort_unstable_by_key(|&(pair, _)| pair);
        }
        if retained < self.pending.len() {
            self.align_arrivals(broad, bodies, time, retained);
        }
        let next = self.pending.iter().map(|&(_, t)| t).fold(end, f64::min);
        if !valid || next <= time {
            return Err("invalid continuous collision step".into());
        }
        self.record(broad, bodies, next - time);
        self.project(bodies, time, next, end, report);
        Ok(next)
    }

    fn project(
        &mut self,
        bodies: &mut [Body],
        time: f64,
        next: f64,
        end: f64,
        report: &mut Report<'_>,
    ) {
        if self.origins.is_empty() {
            if next < end {
                // 首段记录所有起点。静止体只有在接触传播到它时才可能改轨，此后一直跟踪到子步末尾。
                self.origins.extend(bodies.iter().enumerate().map(|(i, b)| {
                    let tracked = b.linear != DVec3::ZERO || b.angular != DVec3::ZERO;
                    if tracked {
                        self.moving.push(i);
                    }
                    Origin {
                        pose: b.pose,
                        time,
                        tracked,
                    }
                }));
            }
            for b in &mut *bodies {
                integrate(b, next - time);
            }
        } else {
            for &i in &self.moving {
                let b = &mut bodies[i];
                let origin = &mut self.origins[i];
                if self.active[i] {
                    origin.pose = b.pose;
                    origin.time = time;
                }
                b.pose = origin.pose;
                integrate(b, next - origin.time);
            }
        }
        self.active.clear();
        self.changed.clear();
        if next < end {
            self.active.resize(bodies.len(), false);
            for k in 0..self.pending.len() {
                let (p, t) = self.pending[k];
                if t != next {
                    continue;
                }
                self.mark_pair(p, bodies);
                if let Report::Audit(log) = report {
                    let step = log.substeps.last_mut().unwrap();
                    let ids = [bodies[p.a].id, bodies[p.b].id];
                    step.sweep_limit.get_or_insert(ids);
                    step.sweep_pairs.push([(ids[0], p.ca), (ids[1], p.cb)]);
                }
            }
        }
    }
}

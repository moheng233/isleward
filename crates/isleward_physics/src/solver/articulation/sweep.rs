use super::{
    Articulation, DQuat, DT, DVec3, Error, LocalTree, Motion, Pose, System,
    impact::{Events, Row},
};
use crate::{
    Collider,
    broad_phase::{Aabb, Pair},
    solver::{
        PENETRATION_M, RIGID_CONTACT_M,
        contact::{self, Plane, Shape},
    },
};

mod slide;

pub(super) struct Bend(Vec<f64>);

impl Bend {
    pub(super) const LINEAR: Self = Self(Vec::new());

    pub(super) fn at(&self, index: usize) -> f64 {
        self.0.get(index).copied().unwrap_or(0.)
    }

    fn within_limits(&self, rig: &Articulation, start: &Motion, end: &Motion) -> bool {
        rig.nodes.iter().enumerate().all(|(i, node)| {
            let Some([lo, hi]) = node.joint.mount.limits else {
                return true;
            };
            let a = start.angles[i];
            let delta = end.angles[i] - a;
            let bend = self.at(i);
            if bend.abs() <= delta.abs() {
                return true;
            }
            let t = 0.5 * (1. + delta / bend);
            (lo..=hi).contains(&(a + t * (delta + (1. - t) * bend)))
        })
    }
}

pub(super) struct Segment {
    pub dt: f64,
    pub end: Motion,
    pub support: Vec<Row>,
    pub bend: Bend,
}

impl Segment {
    fn linear(dt: f64, end: Motion, support: Vec<Row>) -> Self {
        Self {
            dt,
            end,
            support,
            bend: Bend::LINEAR,
        }
    }
}

struct Turn {
    origin: DVec3,
    local: DVec3,
    rest: DQuat,
    axis: DVec3,
    start: f64,
    delta: f64,
    bend: f64,
}

pub(super) struct Path<'a> {
    turns: Vec<Turn>,
    left: &'a [Collider],
    right: &'a [Collider],
}

impl Path<'_> {
    fn pose(&self, t: f64) -> Pose {
        let mut pose = Pose::IDENTITY;
        for turn in &self.turns {
            let angle = turn.start + t * turn.delta + t * (1. - t) * turn.bend;
            let q = DQuat::from_axis_angle(turn.axis, angle);
            let rotation = (pose.rotation * q * turn.rest).normalize();
            pose = Pose {
                translation: pose.point(turn.origin) - rotation * turn.local,
                rotation,
            };
        }
        pose
    }

    pub(super) fn plane(&self, p: Pair, t: f64) -> Plane {
        contact::separation(
            &Shape::new(Pose::IDENTITY, &self.left[p.ca]),
            &Shape::new(self.pose(t), &self.right[p.cb]),
        )
    }

    pub(super) fn roundoff(&self, p: Pair) -> f64 {
        let reach = self
            .turns
            .iter()
            .map(|t| t.local.length() + t.origin.length())
            .sum::<f64>();
        let radius = |c: &Collider| Aabb::from(c).radius(DVec3::ZERO);
        (32. * f64::EPSILON * (reach + radius(&self.left[p.ca]) + radius(&self.right[p.cb])))
            .min(PENETRATION_M * 0.25)
    }

    // 从根到末端逐一替换各轴转角。单轴对投影的全行程影响不超过轴外半径的两倍乘夹角正弦。
    fn axially_clear(&self, p: Pair, pose: Pose) -> bool {
        let left = Shape::new(Pose::IDENTITY, &self.left[p.ca]);
        let right = Shape::new(pose, &self.right[p.cb]);
        let mut n = self.turns[0].axis;
        let gap = left.gap_on(&right, n).max(left.gap_on(&right, -n));
        let roundoff = self.roundoff(p);
        if gap < -PENETRATION_M {
            return false;
        }
        let mut bound = 0.;
        let mut sines = 0.;
        for (i, t) in self.turns.iter().enumerate() {
            sines += n.cross(t.axis).length();
            let arm = if let Some(next) = self.turns.get(i + 1) {
                (next.origin - t.local).length()
            } else {
                Aabb::from(&self.right[p.cb]).radius(t.local)
            };
            bound += 2. * sines * arm;
            n = t.rest.conjugate() * (DQuat::from_axis_angle(t.axis, -t.start) * n);
        }
        // 复装时已贴合的承压面若轴向投影恒定，既有深度给出了全程穿入上界。
        bound <= gap + roundoff || (bound == 0. && contact::separation(&left, &right).gap <= 0.)
    }

    // 先证实会穿面，再回到零间隙。把舍入带边缘直接当成碰点会放大近切冲量。
    fn crossing(&self, p: Pair, mut lo: f64, mut hi: f64, floor: f64) -> f64 {
        loop {
            let mid = 0.5 * (lo + hi);
            if mid == lo || mid == hi {
                return lo;
            }
            if self.plane(p, mid).gap > floor {
                lo = mid;
            } else {
                hi = mid;
            }
        }
    }

    // 逐段对旋转乘积求两次导数。二次角轨迹还须计入角加速度，不能只用端点角差。
    fn curvature(&self, bounds: Aabb, normal: Option<DVec3>) -> f64 {
        let mut speed = 0.;
        let mut acceleration = 0.;
        let mut result = 0.;
        let mut n = normal;
        for (i, turn) in self.turns.iter().enumerate() {
            if let Some(axis) = n {
                if (turn.delta == 0. && turn.bend == 0.) || axis.cross(turn.axis) == DVec3::ZERO {
                    n = Some(
                        turn.rest.conjugate()
                            * (DQuat::from_axis_angle(turn.axis, -turn.start) * axis),
                    );
                    continue;
                }
                n = None;
            }
            speed += turn.delta.abs() + turn.bend.abs();
            acceleration += 2. * turn.bend.abs();
            let length = if let Some(next) = self.turns.get(i + 1) {
                (next.origin - turn.local).length()
            } else {
                bounds.radius(turn.local)
            };
            result += (speed * speed + acceleration) * length;
        }
        result
    }

    fn first(&self, p: Pair, until: f64) -> Result<Option<Crossing>, Error> {
        let left = Shape::new(Pose::IDENTITY, &self.left[p.ca]);
        let right = &self.right[p.cb];
        let bounds = Aabb::from(right);
        let roundoff = self.roundoff(p);
        // 段初接触已通过穿入检查。仅在尚未分离时以原深度为界，避免把零时刻本身报成再撞。
        let mut floor = self.plane(p, 0.).gap.min(0.);
        if floor < -PENETRATION_M {
            return Err(Error::Interference);
        }
        let mut work = vec![(0., until)];
        let mut separated = 0.;
        let mut witness = None;
        let mut visits = 0;
        while let Some((lo, hi)) = work.pop() {
            visits += 1;
            if visits > 16384 {
                return Err(Error::UnsafeStep);
            }
            let a = Shape::new(self.pose(lo), right);
            let b = Shape::new(self.pose(hi), right);
            let pa = contact::separation(&left, &a);
            let pb = contact::separation(&left, &b);
            if pa.gap > 0. {
                separated = lo;
                floor = 0.;
                if pa.gap > roundoff {
                    witness.get_or_insert(lo);
                }
            }
            let tol = (roundoff - floor).min(PENETRATION_M);
            // 同一固定轴两端间隙的线性插值，减 A t(Δt−t)/2，给出区间内所有点的下界。
            let safe = |axis| {
                let x = left.gap_on(&a, axis) + tol;
                let y = left.gap_on(&b, axis) + tol;
                x >= 0.
                    && y >= 0.
                    && (x.sqrt() + y.sqrt()).powi(2)
                        >= 0.5 * self.curvature(bounds, Some(axis)) * (hi - lo).powi(2)
            };
            if safe(pa.normal) || safe(pb.normal) {
                continue;
            }
            let mid = 0.5 * (lo + hi);
            let exhausted = mid == lo || mid == hi;
            let close = pb.gap < -tol
                && pa.gap <= tol
                && pa.gap >= -tol
                && (hi - lo) * self.curvature(bounds, None).sqrt() <= tol;
            if close || (exhausted && pb.gap.min(pa.gap) < -tol) {
                return Ok(Some(Crossing {
                    pair: p,
                    fraction: self.crossing(p, separated, hi, floor),
                    witness,
                }));
            }
            if exhausted {
                return Err(Error::UnsafeStep);
            }
            work.push((mid, hi));
            work.push((lo, mid));
        }
        Ok(None)
    }
}

impl Articulation {
    pub(super) fn axially_clear(&self, pair: Pair, angles: &[f64]) -> bool {
        let path = self.relative(pair.a, pair.b, angles, angles, &Bend::LINEAR);
        path.axially_clear(pair, path.pose(0.))
    }

    pub(super) fn tree(&self, slot: usize) -> &LocalTree {
        if slot == 0 {
            self.base_tree.surface()
        } else {
            self.nodes[slot - 1].tree.surface()
        }
    }

    fn relative(&self, a: usize, b: usize, start: &[f64], end: &[f64], bend: &Bend) -> Path<'_> {
        let left = if a == 0 {
            &[][..]
        } else {
            self.nodes[a - 1].path.as_slice()
        };
        let right = &self.nodes[b - 1].path;
        let shared = left.iter().zip(right).take_while(|(x, y)| x == y).count();
        let mut turns = Vec::new();
        for &i in left[shared..].iter().rev() {
            let node = &self.nodes[i];
            let m = node.joint.mount;
            let rest = node.joint.link.rest.rotation.conjugate();
            turns.push(Turn {
                origin: node.pivot,
                local: m.pivot,
                rest,
                axis: rest * m.axis,
                start: -start[i],
                delta: start[i] - end[i],
                bend: -bend.at(i),
            });
        }
        for &i in &right[shared..] {
            let node = &self.nodes[i];
            let m = node.joint.mount;
            turns.push(Turn {
                origin: m.pivot,
                local: node.pivot,
                rest: node.joint.link.rest.rotation,
                axis: m.axis,
                start: start[i],
                delta: end[i] - start[i],
                bend: bend.at(i),
            });
        }
        Path {
            turns,
            left: self.tree(a).colliders(),
            right: self.tree(b).colliders(),
        }
    }

    pub(super) fn visit_pairs(
        &self,
        start: &[f64],
        end: &[f64],
        bend: &Bend,
        mut visitor: impl FnMut(&Path<'_>, Pair) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let mut indices = Vec::new();
        for b in 1..=self.nodes.len() {
            for a in 0..b {
                let left = self.tree(a);
                let Some(bound) = left.bounds() else { continue };
                let path = self.relative(a, b, start, end, bend);
                let first = path.pose(0.);
                let last = path.pose(1.);
                let swept = |box_: Aabb| {
                    box_.world(first)
                        .union(box_.world(last))
                        .expanded(RIGID_CONTACT_M + path.curvature(box_, None) / 8.)
                };
                let total = swept(self.tree(b).bounds().ok_or(Error::Link)?);
                if !total.min.is_finite() || !total.max.is_finite() {
                    return Err(Error::UnsafeStep);
                }
                if !total.intersects(bound) {
                    continue;
                }
                for (cb, leaf) in path.right.iter().enumerate() {
                    left.ordered(swept(Aabb::from(leaf)), 0, &mut indices);
                    while let Some(ca) = indices.pop() {
                        let pair = Pair { a, b, ca, cb };
                        if !path.axially_clear(pair, first) {
                            visitor(&path, pair)?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn interval(
        &self,
        start: &Motion,
        end: &Motion,
        bend: &Bend,
        supported: Option<slide::Support>,
    ) -> Result<(f64, Option<Crossing>), Error> {
        let mut fraction: f64 = 1.;
        let mut hit = None;
        for (i, node) in self.nodes.iter().enumerate() {
            if let Some([lo, hi]) = node.joint.mount.limits {
                let angle = end.angles[i];
                if angle < lo || angle > hi {
                    let t = (angle.clamp(lo, hi) - start.angles[i]) / (angle - start.angles[i]);
                    fraction = fraction.min(t).min(1f64.next_down());
                }
            }
        }
        self.visit_pairs(&start.angles, &end.angles, bend, |path, p| {
            if !supported.is_some_and(|s| s.contains(p))
                && let Some(crossing) = path.first(p, fraction)?
                && crossing.fraction < fraction
            {
                fraction = crossing.fraction;
                hit = Some(crossing);
            }
            Ok(())
        })?;
        Ok((fraction, hit))
    }
}

#[derive(Clone, Copy)]
struct Crossing {
    pair: Pair,
    fraction: f64,
    witness: Option<f64>,
}

enum Boundary {
    Crossed(Vec<f64>, Option<Crossing>),
    Reversed(Motion, Vec<Row>),
}

impl Motion {
    pub(super) fn reversal(&self, end: &Self) -> Option<f64> {
        self.rates
            .iter()
            .zip(&end.rates)
            .filter(|&(&a, &b)| a * b < 0.)
            .map(|(&a, &b)| a / (a - b))
            .reduce(f64::min)
    }
}

impl System<'_> {
    // 角行程比例只能预测时刻。惯性会在试算中改变速度，所有候选都要从同一边界重新积分与扫掠。
    pub(super) fn segment(
        &self,
        motion: &Motion,
        anchors: &[Row],
        remaining: f64,
        incoming: &[f64],
    ) -> Result<Segment, Error> {
        let mut safe = None;
        let mut lo = 0.;
        let mut hi = remaining;
        let mut dt = hi;
        let mut boundary = None;
        loop {
            let mut guess = None;
            if let Some((next, supporting)) = self.drift(motion, dt, anchors) {
                // 转运后的初速随试算时长变化。保留漂移段的换向弧，避免每次重算都把零点按比例推回段首。
                if dt == remaining && motion.rates != incoming && motion.reversal(&next).is_some() {
                    let bend = Bend(
                        motion
                            .rates
                            .iter()
                            .zip(&next.rates)
                            .map(|(a, b)| 0.5 * dt * (a - b))
                            .collect(),
                    );
                    if bend.within_limits(self.rig, motion, &next)
                        && self.rig.interval(motion, &next, &bend, None)?.0 == 1.
                    {
                        return Ok(Segment {
                            dt,
                            end: next,
                            support: supporting,
                            bend,
                        });
                    }
                }
                let (fraction, hit) = self.rig.interval(motion, &next, &Bend::LINEAR, None)?;
                if boundary.is_none()
                    && anchors.is_empty()
                    && let Some(c) = hit
                    && c.witness.is_none()
                    && let Some(slide) = self.slide(motion, &next, c.pair, dt)
                {
                    return Ok(slide);
                }
                // 重新积分会改变整条路径，必须在新路径上复验起点或中途的分离，才能按符号夹逼零间隙。
                let witness = match &boundary {
                    Some(Boundary::Crossed(_, Some(c))) if hit.is_none() => {
                        let p = c.pair;
                        let path = self.rig.relative(
                            p.a,
                            p.b,
                            &motion.angles,
                            &next.angles,
                            &Bend::LINEAR,
                        );
                        c.witness
                            .filter(|&t| {
                                path.plane(p, t).gap > path.roundoff(p)
                                    && path.plane(p, 1.).gap < 0.
                            })
                            .map(|_| *c)
                    }
                    _ => None,
                };
                if fraction < 1. || witness.is_some() {
                    hi = dt;
                    boundary = Some(Boundary::Crossed(next.angles, hit.or(witness)));
                    guess = Some(fraction * dt);
                } else if let Some(t) = motion.reversal(&next) {
                    // 去程与回程的端点可能落在同一侧，必须先查到第一个角速度过零点。
                    hi = dt;
                    boundary = Some(Boundary::Reversed(next, supporting));
                    guess = Some(t * dt);
                } else {
                    if boundary.is_none() {
                        return Ok(Segment::linear(dt, next, supporting));
                    }
                    lo = dt;
                    safe = Some((next, supporting));
                }
            } else {
                hi = dt;
                boundary = None;
            }
            let mid = 0.5 * (hi + lo);
            if mid == lo || mid == hi {
                if let Some(Boundary::Reversed(next, supporting)) = boundary {
                    return Ok(Segment::linear(hi, next, supporting));
                }
                let (mut next, supporting) = safe.ok_or(Error::UnsafeStep)?;
                if let Some(Boundary::Crossed(angles, _)) = boundary {
                    for (i, node) in self.rig.nodes.iter().enumerate() {
                        if let Some([a, b]) = node.joint.mount.limits
                            && (angles[i] < a || angles[i] > b)
                        {
                            let limit = angles[i].clamp(a, b);
                            let scale = 1. + limit.abs() + motion.angles[i].abs();
                            if (next.angles[i] - limit).abs() > 32. * f64::EPSILON * scale {
                                return Err(Error::UnsafeStep);
                            }
                            next.angles[i] = limit;
                        }
                    }
                }
                return Ok(Segment::linear(lo, next, supporting));
            }
            dt = guess
                .filter(|t| *t > lo && *t < (mid + hi) * 0.5)
                .unwrap_or(mid);
        }
    }

    pub(super) fn advance(
        &self,
        motion: &mut Motion,
        events: &mut Events,
        mut anchors: Vec<Row>,
    ) -> Result<(), Error> {
        let mut time = 0.;
        let rotating = self.carrier.as_ref().is_some_and(|c| c.spin != DVec3::ZERO);
        // 每次改速都从确认边界重算构型、扫掠和关节响应。无法证明余程安全就拒绝整个试算。
        for _ in 0..1024 {
            if time >= DT || (!rotating && motion.rates.iter().all(|w| *w == 0.)) {
                return Ok(());
            }
            let Segment {
                dt,
                end: mut next,
                support,
                ..
            } = self.segment(motion, &anchors, DT - time, &motion.rates)?;
            if time + dt <= time {
                return Err(Error::UnsafeStep);
            }
            self.record(&motion.angles, &support, time, events)?;
            time += dt;
            anchors = self.resolve(&next.angles, &mut next.rates, time, events)?;
            *motion = next;
        }
        Err(Error::UnsafeStep)
    }
}

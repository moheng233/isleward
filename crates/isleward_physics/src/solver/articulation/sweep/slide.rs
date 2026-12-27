use super::{
    Aabb, Bend, DVec3, LocalTree, Motion, PENETRATION_M, Pair, Path, Segment, System, contact,
};
use crate::{
    precision::CONTACT_ARC_M,
    solver::{SOLVER_DELTA_MPS, articulation::dynamics, contact::AxisSource},
};

#[derive(Clone, Copy)]
pub(super) struct Support {
    first: Pair,
    next: Option<Pair>,
}

impl Support {
    pub(super) fn contains(self, p: Pair) -> bool {
        p == self.first || Some(p) == self.next
    }
}

impl Path<'_> {
    // 三阶导数界 S³ + 3 S A ≤ 3 S (S² + A)。S、A 分别为累计角速度、角加速度上界。
    fn jerk(&self, curvature: f64) -> f64 {
        let speed = self
            .turns
            .iter()
            .map(|t| t.delta.abs() + t.bend.abs())
            .sum::<f64>();
        3. * speed * curvature
    }

    fn fit(&mut self, p: Pair, n: DVec3, local: DVec3) -> Option<f64> {
        let bounds = Aabb::from(&self.right[p.cb]);
        let (a, b) = (self.pose(0.).point(local), self.pose(1.).point(local));
        let tol = self.roundoff(p);
        let pivot = self.turns[0].origin;
        let axis = self.turns[0].axis;
        for _ in 0..3 {
            let mid = self.pose(0.5).point(local);
            let second = 4. * n.dot((a - mid) + (b - mid));
            let jerk = self.jerk(self.curvature(bounds, None));
            if second <= jerk + 16. * tol {
                return None;
            }
            if second + jerk + 32. * tol <= 8. * PENETRATION_M {
                break;
            }
            let lever = n.dot(axis.cross(mid - pivot));
            self.turns[0].bend += (second - jerk - 32. * tol) / (2. * lever);
        }
        let q = &self.turns[0];
        // 单调段的限位只需查端点，内部换向必须先另行分段。
        (q.bend.abs() < q.delta.abs()).then_some(q.bend)
    }

    // 端点间隙和弦差给出穿入上界。还须证明同一支点全程在面内，未分离后再撞，也没有新棱接手。
    fn support(&self, p: Pair, n: DVec3, tree: &LocalTree) -> Option<Support> {
        let base = &self.left[p.ca];
        let leaf = &self.right[p.cb];
        let axis = n.abs().max_position();
        let plane = base.max.dot(n).max(base.min.dot(n));
        let curvature = self.curvature(Aabb::from(leaf), None);
        let tol = self.roundoff(p);
        let sag = curvature / 8. + tol;
        let error = self.jerk(curvature) + 16. * tol;
        let [first, mid, last] = [0., 0.5, 1.].map(|t| self.pose(t));
        let mut footprint: Option<Aabb> = None;
        let mut clear = true;
        contact::vertices(leaf, |v| {
            let a = first.point(v);
            let b = last.point(v);
            let x = n.dot(a) - plane;
            let y = n.dot(b) - plane;
            if x.min(y) > sag {
                return;
            }
            // 四倍二阶中心差是区间内某处的二阶导数。扣除三阶导数界后仍非负，支点就不会向外拱起。
            let second = 4. * (x + y - 2. * (mid.point(v).dot(n) - plane));
            clear &= x.min(y) - (second + error) / 8. - tol >= -PENETRATION_M
                && x.max(y) <= tol
                && second > error;
            let span = Aabb {
                min: a.min(b),
                max: a.max(b),
            };
            footprint = Some(footprint.map_or(span, |f| f.union(span)));
        });
        if !clear {
            return None;
        }
        let mut span = footprint?.expanded(sag);
        span.min[axis] = plane * n[axis];
        span.max[axis] = span.min[axis];
        let mut support = Support {
            first: p,
            next: None,
        };
        let mut overhang =
            (0..3).filter(|&i| span.min[i] < base.min[i] || span.max[i] > base.max[i]);
        let Some(i) = overhang.next() else {
            return Some(support);
        };
        if overhang.next().is_some() || i == axis {
            return None;
        }
        // 跨缝须由两个严格共面的实心面覆盖整个包络；盒并集本身不能证明没有缺口。
        let j = 3 - axis - i;
        tree.any(span, |ca| {
            let other = &self.left[ca];
            if ca == p.ca
                || other.hull.is_some()
                || other.max.dot(n).max(other.min.dot(n)) != plane
                || other.min[j] > span.min[j]
                || other.max[j] < span.max[j]
                || other.min[i] > base.max[i]
                || other.max[i] < base.min[i]
                || base.min[i].min(other.min[i]) > span.min[i]
                || base.max[i].max(other.max[i]) < span.max[i]
            {
                return false;
            }
            support.next = Some(Pair { ca, ..p });
            true
        })
        .then_some(support)
    }
}

impl System<'_> {
    pub(super) fn slide(
        &self,
        start: &Motion,
        trial: &Motion,
        p: Pair,
        dt: f64,
    ) -> Option<Segment> {
        if self.carrier.is_some() || p.a != 0 {
            return None;
        }
        let path = self
            .rig
            .relative(0, p.b, &start.angles, &trial.angles, &Bend::LINEAR);
        let first = path.plane(p, 0.);
        if first.source != AxisSource::FirstFace
            || path.left[p.ca].hull.is_some()
            || first.gap > path.roundoff(p)
        {
            return None;
        }
        let n = first.normal;
        let leaf = &path.right[p.cb];
        let frame = self.rig.frame(&start.angles);
        let chain = &self.rig.nodes[p.b - 1].path;
        let mut point: Option<(DVec3, DVec3)> = None;
        contact::vertices(leaf, |v| {
            let x = frame.poses[p.b].point(v);
            if point.is_none_or(|(_, y)| x.dot(n) < y.dot(n)) {
                point = Some((v, x));
            }
        });
        let (local, point) = point?;
        let velocity = frame.velocity(chain, point, &start.rates).0;
        if velocity.dot(n).abs() > SOLVER_DELTA_MPS || velocity.length() <= SOLVER_DELTA_MPS {
            return None;
        }
        let mut normal = vec![0.; start.angles.len()];
        for &i in chain {
            normal[i] = frame.axes[i].cross(point - frame.pivots[i]).dot(n);
        }
        let mass = self.rig.mass(&frame);
        let energy = dynamics::energy(&mass, &start.rates);
        let direction = dynamics::solve(&dynamics::cholesky(mass).ok()?, normal.clone());
        let mobility = dynamics::dot(&normal, &direction);
        if mobility <= 0. {
            return None;
        }
        let bound = path.curvature(Aabb::from(leaf), None);
        let root = chain[0];
        let linear = dt * (4. * PENETRATION_M / bound).sqrt().min(1.);
        let mut h = dt * (PENETRATION_M / path.jerk(bound)).cbrt().min(1.);
        h = h.max(linear);
        // 只修正构型，保留惯性积分的广义动量。末端法向反力和滑动摩擦仍由联合接触解结算。
        while h > 0. {
            let (mut end, _) = self.drift(start, h, &[])?;
            let free = self
                .rig
                .relative(0, p.b, &start.angles, &end.angles, &Bend::LINEAR);
            // 越过有限面后最大分离轴会改变。沿原支点的法向试算，再用真实面界裁短区间。
            let gap = n.dot(free.pose(1.).point(local) - point) + first.gap;
            if gap >= first.gap.min(0.) - free.roundoff(p) {
                return None;
            }
            let before = self.rig.mass(&self.rig.frame(&end.angles));
            let momentum = dynamics::apply(&before, &end.rates);
            let bend = if h > linear {
                // 规定根的首轴整体转动不改变质量矩阵。只沿该循环坐标贴面，避免改变相对角和自由动能。
                let arm = point.distance(frame.pivots[root]);
                let mut error = gap;
                let mut lever = normal[root];
                for _ in 0..3 {
                    if lever == 0. || arm * (error / lever).abs() > CONTACT_ARC_M {
                        break;
                    }
                    end.angles[root] -= error / lever;
                    let x = self.rig.frame(&end.angles).poses[p.b].point(local);
                    error = n.dot(x - point) + first.gap;
                    if error.abs() <= free.roundoff(p) {
                        break;
                    }
                    lever = n.dot(frame.axes[root].cross(x - frame.pivots[root]));
                }
                let mut path = self
                    .rig
                    .relative(0, p.b, &start.angles, &end.angles, &Bend::LINEAR);
                let Some(coefficient) = path.fit(p, n, local) else {
                    h = (h * 0.5).max(linear);
                    continue;
                };
                let mut bend = Bend(vec![0.; root + 1]);
                bend.0[root] = coefficient;
                bend
            } else {
                for (q, &d) in end.angles.iter_mut().zip(&direction) {
                    *q -= d * gap / mobility;
                }
                Bend::LINEAR
            };
            let corrected = self.rig.relative(0, p.b, &start.angles, &end.angles, &bend);
            let final_frame = self.rig.frame(&end.angles);
            let after = self.rig.mass(&final_frame);
            end.rates = dynamics::solve(&dynamics::cholesky(after.clone()).ok()?, momentum);
            let v = final_frame
                .velocity(chain, final_frame.poses[p.b].point(local), &end.rates)
                .0;
            if (dynamics::energy(&after, &end.rates) - energy).abs()
                <= 128. * f64::EPSILON * (1. + energy)
                && v.dot(n) < 0.
                && start.reversal(&end).is_none()
                && let Some(support) = corrected.support(p, n, self.rig.tree(0))
                && self.rig.interval(start, &end, &bend, Some(support)).ok()?.0 == 1.
            {
                return Some(Segment {
                    dt: h,
                    end,
                    support: Vec::new(),
                    bend,
                });
            }
            h = if h > linear {
                (h * 0.5).max(linear)
            } else {
                h * 0.5
            };
        }
        None
    }
}

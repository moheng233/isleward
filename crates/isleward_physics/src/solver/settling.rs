use super::{
    Body, BroadPhase, Collider, Constraint, DVec3, PENETRATION_M, Pair, REST_SLIP_MPS,
    RIGID_CONTACT_M, SUPPORT_IMPULSE_NS, Shape, block, contact, orbital_speed, pair_contacts,
    pose_at, safe_interval, separation,
};
use crate::{CELL, DT};
use glam::DQuat;

fn radius(broad: &BroadPhase, i: usize, b: &Body) -> f64 {
    broad.local(i).bounds().unwrap().radius(b.mass.center)
}

fn turn_bound(broad: &BroadPhase, i: usize, b: &Body, turn: DVec3) -> f64 {
    let bounds = broad.local(i).bounds().unwrap();
    let bound = turn.length() * bounds.radius(b.mass.center);
    if bound <= RIGID_CONTACT_M {
        return bound;
    }
    // 沿转轴延伸的尺寸不贡献弧长。叉积长度是凸函数，局部包围盒八角即可给出上界。
    let axis = b.pose.rotation.conjugate() * turn;
    let mut max_sq = 0_f64;
    for x in [bounds.min.x, bounds.max.x] {
        for y in [bounds.min.y, bounds.max.y] {
            for z in [bounds.min.z, bounds.max.z] {
                let arm = DVec3::new(x, y, z) - b.mass.center;
                max_sq = max_sq.max(axis.cross(arm).length_squared());
            }
        }
    }
    max_sq.sqrt()
}

#[derive(Clone, Copy)]
struct Load {
    pair: Pair,
    time: f64,
    point: DVec3,
    other: Option<DVec3>,
    normal: DVec3,
    rolled: bool,
}

impl Load {
    fn slip(&self, a: &Body, b: &Body, elapsed: f64) -> DVec3 {
        let at = |body: &Body| body.velocity_at(self.point + body.linear * elapsed);
        at(b) - at(a)
    }

    fn needs_fit(&self, broad: &BroadPhase, bodies: &[Body], balanced: &[bool]) -> bool {
        let p = self.pair;
        [(p.a, p.ca, p.b, p.cb), (p.b, p.cb, p.a, p.ca)]
            .into_iter()
            .any(|(i, leaf, k, base_leaf)| {
                let body = &bodies[i];
                if body.prescribed {
                    return false;
                }
                if body.angular != DVec3::ZERO {
                    return body.angular.length() * radius(broad, i, body) > REST_SLIP_MPS;
                }
                if !(body.sleeping || balanced.get(i) == Some(&true))
                    || !bodies[k].prescribed
                    || body.linear != bodies[k].linear
                {
                    return false;
                }
                // 等深时分离轴可能来自载荷本身。必须比较两侧的面，不能用接触法线代替支座面。
                let c = &broad.local(i).surface().colliders()[leaf];
                let axis = Shape::new(body.pose, c).nearest_axis(self.normal);
                let base = &broad.local(k).surface().colliders()[base_leaf];
                let support = Shape::new(bodies[k].pose, base).nearest_axis(self.normal);
                let tilt = turn_bound(broad, i, body, axis.cross(support));
                tilt > PENETRATION_M && tilt <= RIGID_CONTACT_M
            })
    }
}

#[derive(Default)]
pub(super) struct Loads {
    patches: Vec<Load>,
    balanced: Vec<bool>,
}

struct Roll {
    body: usize,
    base: usize,
    anchor: (Pair, DVec3),
    shift: DVec3,
    leaves: [(usize, usize); 2],
    across: bool,
    held: [bool; 2],
    blocked: bool,
}

impl Roll {
    fn from_pivots(
        patches: &[Load],
        bodies: &[Body],
        balanced: &[bool],
        time: f64,
        tick_end: bool,
        active_since: &impl Fn(usize) -> Option<f64>,
    ) -> Option<Self> {
        let Pair { a, b, .. } = patches[0].pair;
        let supported =
            |i: usize| bodies[i].prescribed || bodies[i].sleeping || balanced.get(i) == Some(&true);
        let (i, k) = match (supported(a), supported(b)) {
            (true, false) => (b, a),
            (false, true) => (a, b),
            _ => return None,
        };
        let start = active_since(i)?;
        let dt = time - start;
        let body = &bodies[i];
        let base = &bodies[k];
        if body.angular == DVec3::ZERO || dt <= 0. || dt > DT {
            return None;
        }
        if !base.prescribed && (base.angular != DVec3::ZERO || active_since(k)? > start) {
            return None;
        }
        let force = if i == b { -body.gravity } else { body.gravity };
        let n = patches.iter().find(|l| l.time == start)?.normal;
        let parallel = patches
            .iter()
            .filter(|l| l.time == start)
            .all(|l| l.normal.dot(n) >= 1. - 8. * f64::EPSILON);
        let steep = parallel && force.cross(n).length() > super::FRICTION * force.dot(n);
        let mut pivots = patches
            .iter()
            .filter(|l| l.time == start && l.normal.dot(force) > 0.)
            .flat_map(|l| {
                std::iter::once(l.point)
                    .chain(l.other)
                    .map(move |point| (l, point))
            })
            .filter(|(_, point)| {
                let v = body.velocity_at(*point + body.linear * dt) - base.linear;
                if steep {
                    v.dot(n).abs() <= super::REST_SURFACE_MPS
                } else {
                    v.length() <= REST_SLIP_MPS
                }
            });
        let (first, point) = pivots.next()?;
        // 单支点不能确定转轴，只能在子步末补偿法向圆弧误差，以免改写中途换棱的时刻。
        let mut pivots = pivots.peekable();
        let single = pivots.peek().is_none();
        let (second, end) = if single && tick_end && parallel {
            (first, point)
        } else {
            pivots.find(|(_, p)| p.distance(point) > RIGID_CONTACT_M)?
        };
        let across = tick_end
            && (first.normal.dot(second.normal) < 1. - 8. * f64::EPSILON
                || (end - point).dot(first.normal).abs() > RIGID_CONTACT_M);
        // 双粘着支点确定瞬时转轴。质心沿切线而非圆弧走到换棱事件会让旧支点虚假离地。
        let rotation = DQuat::from_scaled_axis(body.angular * dt);
        let shift_at = |p| {
            let r = p + body.linear * dt - body.center();
            r - rotation * r + (base.linear - body.linear) * dt
        };
        let shift = shift_at(point);
        // 陡坡可持续滚动但不能静止。只补偿法向的圆弧误差，保留滑动距离。
        let normal_only = steep || single;
        let shift = if normal_only {
            let up = if i == b { n } else { -n };
            up * shift.dot(up).max(shift_at(end).dot(up))
        } else {
            shift
        };
        let distance = shift.length();
        if distance < PENETRATION_M
            || distance
                > 0.5
                    * (if normal_only {
                        force.dot(n)
                    } else {
                        body.gravity.length()
                    })
                    * dt
                    * dt
            || shift.dot(body.gravity) <= 0.
        {
            return None;
        }
        let leaves =
            [first.pair, second.pair].map(|p| if i == a { (p.ca, p.cb) } else { (p.cb, p.ca) });
        Some(Self {
            body: i,
            base: k,
            anchor: (first.pair, point),
            shift,
            leaves,
            across,
            held: [false; 2],
            blocked: false,
        })
    }

    fn check_support(&mut self, broad: &BroadPhase, bodies: &[Body], p: Pair) {
        let mut pose = bodies[p.a].pose;
        pose.translation += self.shift;
        let x = Shape::new(pose, &broad.local(p.a).surface().colliders()[p.ca]);
        let y = Shape::new(
            bodies[p.b].pose,
            &broad.local(p.b).surface().colliders()[p.cb],
        );
        let end = separation(&x, &y);
        if end.gap <= RIGID_CONTACT_M {
            // 跨面转轴必须由这两片独立承载。第三片进入接触带时重新判定支撑。
            self.blocked |= self.across && !self.leaves.contains(&(p.ca, p.cb));
            for (found, leaf) in self.held.iter_mut().zip(self.leaves) {
                *found |= (p.ca, p.cb) == leaf;
            }
        }
        // 纯平移时固定分离轴的间隙为线性函数，两端同时满足才允许校正。
        self.blocked |= end.gap + self.shift.dot(end.normal).min(0.) < -PENETRATION_M;
    }
}

impl Loads {
    pub(super) fn merge(&mut self) {
        self.patches
            .sort_unstable_by(|a, b| a.pair.cmp(&b.pair).then_with(|| b.time.total_cmp(&a.time)));
        self.patches.dedup_by_key(|load| load.pair);
    }

    #[cfg(test)]
    pub(super) fn record(&mut self, contacts: &[Constraint], time: f64) {
        self.record_active(contacts, time, &[], |_| false);
    }

    pub(super) fn record_active(
        &mut self,
        contacts: &[Constraint],
        time: f64,
        balanced: &[bool],
        asleep: impl Fn(usize) -> bool,
    ) {
        self.balanced.clear();
        self.balanced.extend_from_slice(balanced);
        let start = self.patches.len();
        for patch in contacts.chunk_by(|a, b| a.pair == b.pair) {
            let p = patch[0].pair;
            if asleep(p.a) || asleep(p.b) {
                continue;
            }
            let mut loaded = patch.iter().filter(|c| c.j > SUPPORT_IMPULSE_NS);
            if let Some(c) = loaded.next() {
                self.patches.push(Load {
                    pair: c.pair,
                    time,
                    point: c.point,
                    other: loaded
                        .find(|r| r.point.distance(c.point) > RIGID_CONTACT_M)
                        .map(|r| r.point),
                    normal: c.normal,
                    rolled: false,
                });
            }
        }
        if start != 0 && self.patches.len() != start {
            self.merge();
        }
    }

    pub(super) fn needs_alignment(&self, broad: &BroadPhase, bodies: &[Body]) -> bool {
        self.patches
            .iter()
            .any(|load| load.needs_fit(broad, bodies, &self.balanced))
    }

    #[cfg(test)]
    pub(super) fn fit(&self, broad: &BroadPhase, bodies: &mut [Body]) -> bool {
        self.fit_observed(broad, bodies, None)
    }

    pub(super) fn roll(
        &mut self,
        broad: &mut BroadPhase,
        bodies: &mut [Body],
        time: f64,
        active_since: impl Fn(usize) -> Option<f64>,
        mut sample: Option<&mut super::audit::Substep>,
    ) -> bool {
        let mut rolls: Vec<_> = self
            .patches
            .chunk_by(|l, r| (l.pair.a, l.pair.b) == (r.pair.a, r.pair.b))
            .filter_map(|patches| {
                Roll::from_pivots(
                    patches,
                    bodies,
                    &self.balanced,
                    time,
                    time >= broad.substep_dt,
                    &active_since,
                )
            })
            .collect();
        if rolls.is_empty() {
            return false;
        }
        broad.sync_corrections(bodies);
        // 两个单独可行的修正可能耗用同一间隙。先联查路径，再提交互不干涉的候选。
        rolls.sort_unstable_by_key(|r| r.body);
        rolls.dedup_by(|r, previous| {
            let shared = r.body == previous.body;
            previous.blocked |= shared;
            shared
        });
        let indices: Vec<_> = rolls.iter().map(|r| r.body).collect();
        let paths: Vec<_> = rolls
            .iter()
            .map(|r| Body {
                linear: r.shift,
                angular: DVec3::ZERO,
                ..bodies[r.body].clone()
            })
            .collect();
        let reach = rolls.iter().map(|r| r.shift.length()).fold(0., f64::max);
        for p in broad.correction_pairs(bodies, &indices, &paths, reach) {
            let r = &mut rolls[indices.binary_search(&p.a).unwrap()];
            if p.b == r.base {
                r.check_support(broad, bodies, p);
            } else {
                r.blocked = true;
                if let Ok(other) = indices.binary_search(&p.b) {
                    rolls[other].blocked = true;
                }
            }
        }
        let mut changed = false;
        for r in rolls {
            let accepted = !r.blocked && r.held == [true; 2];
            if let Some(s) = &mut sample {
                s.pose_trials.push(super::audit::PoseTrial {
                    ids: vec![bodies[r.body].id, bodies[r.base].id],
                    accepted,
                });
                if accepted && !changed {
                    s.fit_from = super::audit::Motion::snapshot(bodies);
                }
            }
            if accepted {
                // 质心移到圆弧上后不能再按直线回推力臂。只保留本次确证的末刻粘着轴点。
                if time >= broad.substep_dt {
                    let (pair, point) = r.anchor;
                    let k = self
                        .patches
                        .binary_search_by_key(&pair, |l| l.pair)
                        .unwrap();
                    self.patches[k].point = point;
                    self.patches[k].rolled = true;
                }
                bodies[r.body].pose.translation += r.shift;
                changed = true;
            }
        }
        changed
    }

    pub(super) fn fit_observed(
        &self,
        broad: &BroadPhase,
        bodies: &mut [Body],
        mut sample: Option<&mut super::audit::Substep>,
    ) -> bool {
        if !self.needs_alignment(broad, bodies) {
            return false;
        }
        let mut prior_motion = 0_f64;
        for group in block::groups(self.patches.iter().map(|load| load.pair), bodies) {
            if !group
                .iter()
                .any(|&i| self.patches[i].needs_fit(broad, bodies, &self.balanced))
            {
                continue;
            }
            let mut loads: Vec<_> = group.into_iter().map(|i| self.patches[i]).collect();
            let mut indices: Vec<_> = loads.iter().flat_map(|l| [l.pair.a, l.pair.b]).collect();
            indices.sort_unstable();
            indices.dedup();
            for Load { pair: p, .. } in &mut loads {
                p.a = indices.binary_search(&p.a).unwrap();
                p.b = indices.binary_search(&p.b).unwrap();
            }
            let island = Island {
                broad,
                balanced: &self.balanced,
                indices: &indices,
                loads: &loads,
            };
            let before = sample
                .as_ref()
                .filter(|s| s.fit_from.is_empty())
                .map(|_| super::audit::Motion::snapshot(bodies));
            let fit = island.fit(bodies, prior_motion);
            if let Some(s) = &mut sample {
                if fit.is_some()
                    && let Some(before) = before
                {
                    s.fit_from = before;
                }
                s.pose_trials.push(super::audit::PoseTrial {
                    ids: indices.iter().map(|&i| bodies[i].id).collect(),
                    accepted: fit.is_some(),
                });
            }
            if let Some(distance) = fit {
                prior_motion = prior_motion.max(distance);
            }
        }
        prior_motion > 0.
    }
}

struct Island<'a> {
    broad: &'a BroadPhase,
    balanced: &'a [bool],
    indices: &'a [usize],
    loads: &'a [Load],
}

struct Patches {
    pairs: Vec<Pair>,
    pivot: Option<(Pair, DVec3, DVec3)>,
    plane: Option<DVec3>,
}

// 质心沿切线走、力臂随刚体转，静止支点在刻末也可能出现二阶开缝。
// 只在没有其他受力对时回推同一点，不能把真实抬离当作数值残差。
fn pivot_at_load(
    a: &Body,
    b: &Body,
    normal: DVec3,
    c: &contact::ContactPoint,
    elapsed: f64,
) -> bool {
    let (body, base, n) = if a.prescribed {
        (b, a, normal)
    } else {
        (a, b, -normal)
    };
    let arm = c.point - 0.5 * c.depth * n - body.center();
    let initial = DQuat::from_scaled_axis(-body.angular * elapsed) * arm;
    let velocity = body.linear - base.linear;
    let normal_speed = (velocity + body.angular.cross(initial)).dot(n);
    let gap = -c.depth - (velocity * elapsed + (arm - initial)).dot(n);
    normal_speed.abs() <= REST_SLIP_MPS && gap.abs() <= RIGID_CONTACT_M
}

// 棱对棱时分离轴也随姿态转动。任意点对在插值轴上的间距不低于端点连线减 K·t·(1−t)/2。
pub(super) fn closes_without_crossing(a: &Body, ca: &Collider, b: &Body, cb: &Collider) -> bool {
    let start = separation(&Shape::new(a.pose, ca), &Shape::new(b.pose, cb));
    let end = separation(
        &Shape::new(pose_at(a, 1.), ca),
        &Shape::new(pose_at(b, 1.), cb),
    );
    let delta = end.normal - start.normal;
    let spin_a = orbital_speed(a, ca);
    let spin_b = orbital_speed(b, cb);
    let curvature =
        |n: DVec3| n.cross(a.angular).length() * spin_a + n.cross(b.angular).length() * spin_b;
    let bending = curvature(start.normal).max(curvature(end.normal)) * 0.5;
    let turning = delta.dot(a.linear - b.linear).abs() + delta.length() * (spin_a + spin_b);
    let tolerance = PENETRATION_M * (start.normal + end.normal).length() * 0.5;
    tolerance > 0. && end.gap >= -tolerance && start.gap + tolerance >= bending + turning
}

// 固定支面上 h'' = (n·ω)(r·ω) − h|ω|²。用最底点高度和一段转动弧长界定 h，
// 不能把沿面延伸的尺寸直接当作法向力臂。端点连线与路径的最大偏差为 K·t(1−t)/2。
pub(super) fn clears_plane(a: &Body, ca: &Collider, b: &Body, cb: &Collider, n: DVec3) -> bool {
    let curvature = |body: &Body, leaf: &Collider, axis: DVec3| {
        let w = body.angular;
        if w == DVec3::ZERO {
            return 0.;
        }
        let arc = orbital_speed(body, leaf);
        let h = Shape::new(body.pose, leaf).project(axis, body.center()).0;
        arc * w.dot(axis).abs() + w.length_squared() * (arc - h).max(0.)
    };
    let gap = |t| Shape::new(pose_at(a, t), ca).gap_on(&Shape::new(pose_at(b, t), cb), n);
    let start = gap(0.);
    let end = gap(1.);
    start.min(end) >= -PENETRATION_M
        && start.max(end) + PENETRATION_M >= 0.5 * (curvature(a, ca, -n) + curvature(b, cb, n))
}

impl Island<'_> {
    fn loaded(&self, pair: Pair) -> bool {
        self.loads.binary_search_by_key(&pair, |l| l.pair).is_ok()
    }

    fn sticking_axis(&self, bodies: &[Body]) -> bool {
        let &[a, b] = self.indices else { return false };
        let (a, b) = (&bodies[a], &bodies[b]);
        let load = if a.prescribed { -b.gravity } else { a.gravity };
        let last = self.loads.iter().map(|l| l.time).fold(0., f64::max);
        let elapsed = self.broad.substep_dt - last;
        let mut held = self.loads.iter().filter(|l| {
            l.time == last
                && l.normal.dot(load) > 0.
                && l.slip(a, b, elapsed).length() <= REST_SLIP_MPS
        });
        let Some(pivot) = held.next() else {
            return false;
        };
        held.any(|l| {
            l.point.distance(pivot.point) > RIGID_CONTACT_M
                && l.normal.dot(pivot.normal) < 1. - 8. * f64::EPSILON
        })
    }

    fn fit(&self, bodies: &mut [Body], prior_motion: f64) -> Option<f64> {
        let dt = self.broad.substep_dt.min(DT);
        let base = self
            .indices
            .iter()
            .map(|&i| &bodies[i])
            .find(|b| b.prescribed)?
            .linear;
        // 整列共摆或跨面转轴的速度按整刻重力限幅，位姿只允许走一个子步。
        let stack = self.loads.iter().any(|l| {
            !bodies[self.indices[l.pair.a]].prescribed && !bodies[self.indices[l.pair.b]].prescribed
        });
        let axis = self.sticking_axis(bodies);
        let rocking = stack
            || axis
            || (self.indices.len() == 2
                && self.loads.iter().find(|l| l.rolled).is_some_and(|pivot| {
                    self.loads.iter().any(|l| {
                        l.time == pivot.time && l.normal.dot(pivot.normal) < 1. - 8. * f64::EPSILON
                    })
                }));
        let mut limit = CELL / 32.;
        for &i in self.indices {
            let b = &bodies[i];
            if b.prescribed {
                if b.linear != base {
                    return None;
                }
                continue;
            }
            let gravity_step = b.gravity.length() * if rocking { DT } else { dt };
            let spin = b.angular.length() * radius(self.broad, i, b);
            let speed = b.linear.distance(base);
            if gravity_step == 0. || speed > gravity_step {
                return None;
            }
            if speed + spin > gravity_step {
                // 绕两处粘着点共轴摆动时，质心速度与转速耦合，分别限制平动与转动的均方根速度。
                let w = b.pose.rotation.conjugate() * b.angular;
                if !axis
                    || spin * dt > CELL / 32.
                    || w.dot(b.mass.inertia * w) > b.mass.kg * gravity_step * gravity_step
                {
                    return None;
                }
            }
            limit = limit.min(gravity_step * dt);
        }
        let mut patches = Patches {
            pairs: self.loads.iter().map(|l| l.pair).collect(),
            pivot: None,
            plane: None,
        };
        if let Some(distance) = self.try_fit(
            bodies,
            prior_motion,
            if stack { DT } else { dt },
            limit,
            &patches,
        ) {
            return Some(distance);
        }

        let &[a, b] = self.indices else { return None };
        let last = self.loads.iter().map(|l| l.time).fold(0., f64::max);
        let elapsed = self.broad.substep_dt - last;
        let left = self.broad.local(a).surface().colliders();
        let right = self.broad.local(b).surface().colliders();
        if let Some(flat) = self.plane_support(bodies, last, limit)
            && let Some(distance) = self.try_fit(bodies, prior_motion, dt, limit, &flat)
        {
            return Some(distance);
        }
        // 非共面的邻片只允许绕最后的真实粘着点闭合。
        let pivot = self.loads.iter().find(|l| {
            l.time == last
                && (l.rolled || l.slip(&bodies[a], &bodies[b], elapsed).length() <= REST_SLIP_MPS)
        })?;
        patches.pivot = Some((pivot.pair, pivot.point + base * elapsed, pivot.normal));
        let gravity = if bodies[a].prescribed {
            -bodies[b].gravity
        } else {
            bodies[a].gravity
        };
        for p in self.broad.support_pairs(bodies, [a, b], limit) {
            if self.loaded(p) {
                continue;
            }
            let x = Shape::new(bodies[a].pose, &left[p.ca]);
            let y = Shape::new(bodies[b].pose, &right[p.cb]);
            let plane = separation(&x, &y);
            if plane.gap <= limit && plane.normal.dot(gravity) > 0. {
                patches.pairs.push(p);
            }
        }
        if !patches
            .pairs
            .iter()
            .any(|p| left[p.ca].hull.is_some() || right[p.cb].hull.is_some())
        {
            return None;
        }
        patches.pairs.sort_unstable();
        self.try_fit(bodies, prior_motion, dt, limit, &patches)
    }

    // 滑动接触不固定切向坐标。只在末次承压时没有抬离、且下方确有同一支面时对齐。
    fn plane_support(&self, bodies: &[Body], last: f64, limit: f64) -> Option<Patches> {
        let &[a, b] = self.indices else { return None };
        let elapsed = self.broad.substep_dt - last;
        let l = self.loads.iter().find(|l| {
            l.time == last
                && (l.rolled
                    || l.slip(&bodies[a], &bodies[b], elapsed).dot(l.normal).abs() <= REST_SLIP_MPS)
        })?;
        let n = l.normal;
        let left = self.broad.local(a).surface().colliders();
        let right = self.broad.local(b).surface().colliders();
        let mut pairs = Vec::new();
        let mut hull = false;
        for load in self.loads {
            if load.normal.dot(n) < 1. - 8. * f64::EPSILON {
                return None;
            }
            let p = load.pair;
            hull |= left[p.ca].hull.is_some() || right[p.cb].hull.is_some();
            pairs.push(p);
        }
        if !hull {
            return None;
        }
        for p in self.broad.support_pairs(bodies, [a, b], limit) {
            if self.loaded(p) {
                continue;
            }
            let x = Shape::new(bodies[a].pose, &left[p.ca]);
            let y = Shape::new(bodies[b].pose, &right[p.cb]);
            if separation(&x, &y).gap <= limit && !contact::face_gaps(&x, &y, n, limit).is_empty() {
                pairs.push(p);
            }
        }
        pairs.sort_unstable();
        Some(Patches {
            pairs,
            pivot: None,
            plane: Some(n),
        })
    }

    fn align_plane(&self, trial: &mut [Body], pairs: &[Pair], normal: DVec3) -> bool {
        let (i, k, n) = if trial[0].prescribed {
            (0, 1, normal)
        } else {
            (1, 0, -normal)
        };
        let base = self.broad.local(self.indices[i]).surface().colliders();
        let load = self.broad.local(self.indices[k]).surface().colliders();
        let indices = |p: Pair| if i == 0 { (p.ca, p.cb) } else { (p.cb, p.ca) };
        let (l, r) = indices(pairs[0]);
        let axis = Shape::new(trial[k].pose, &load[r])
            .nearest_axis(n)
            .normalize();
        let center = trial[k].center();
        let body = &mut trial[k];
        body.pose.rotation = (DQuat::from_rotation_arc(axis, n) * body.pose.rotation).normalize();
        body.pose.translation = center - body.pose.rotation * body.mass.center;
        let deck = Shape::new(trial[i].pose, &base[l]);
        let gap = deck.gap_on(&Shape::new(trial[k].pose, &load[r]), n);
        trial[k].pose.translation -= n * gap;
        let origin = trial[i].pose.translation;
        let height = deck.project(n, origin).1;
        pairs.iter().all(|&p| {
            let (l, r) = indices(p);
            let x = Shape::new(trial[i].pose, &base[l]);
            let y = Shape::new(trial[k].pose, &load[r]);
            (x.project(n, origin).1 - height).abs() <= PENETRATION_M
                && x.has_face(n)
                && y.has_face(-n)
                && x.gap_on(&y, n).abs() <= PENETRATION_M
        })
    }

    fn try_fit(
        &self,
        bodies: &mut [Body],
        prior_motion: f64,
        dt: f64,
        limit: f64,
        patches: &Patches,
    ) -> Option<f64> {
        let mut trial: Vec<_> = self.indices.iter().map(|&i| bodies[i].clone()).collect();
        let ok = match patches.plane {
            Some(n) => self.align_plane(&mut trial, &patches.pairs, n),
            None => self.align(&mut trial, limit, dt, patches),
        };
        if !ok {
            return None;
        }
        let mut paths = Vec::with_capacity(trial.len());
        let mut rise = 0.;
        let mut max_motion = 0_f64;
        let sleeping = self.indices.iter().all(|&i| {
            bodies[i].prescribed || bodies[i].sleeping || self.balanced.get(i) == Some(&true)
        });
        for (&i, t) in self.indices.iter().zip(&trial) {
            let b = &bodies[i];
            let mut path = b.clone();
            path.linear = t.center() - b.center();
            path.angular = (t.pose.rotation * b.pose.rotation.conjugate()).to_scaled_axis();
            let spin = if sleeping {
                turn_bound(self.broad, i, b, path.angular)
            } else {
                radius(self.broad, i, b) * path.angular.length()
            };
            if sleeping && spin.max(path.linear.length()) > RIGID_CONTACT_M {
                return None;
            }
            let motion = path.linear.length() + spin;
            if !motion.is_finite() || motion > limit {
                return None;
            }
            max_motion = max_motion.max(motion);
            rise -= b.mass.kg * path.linear.dot(b.gravity);
            paths.push(path);
        }
        let resolution = if sleeping {
            PENETRATION_M
        } else {
            RIGID_CONTACT_M
        };
        if rise > 0.
            || max_motion <= resolution
            || !self.balanced(&mut trial, dt, &patches.pairs)
            || !self.clear(bodies, &paths, prior_motion.max(max_motion), patches)
        {
            return None;
        }
        // 试算的重力冲量和速度均丢弃；真实末解仍从碰撞后的速度出发。
        for (&i, t) in self.indices.iter().zip(trial) {
            bodies[i].pose = t.pose;
        }
        Some(max_motion)
    }

    // 跨片换棱时，一片可整面抬起。仅用末次实际承压点和当时的质心验证两体仍绕同一支点转动。
    fn shared_pivot(&self, trial: &[Body], pair: Pair, normal: DVec3, last: f64) -> bool {
        let (a, b) = (pair.a, pair.b);
        let mut support = self
            .loads
            .iter()
            .filter(|l| (l.pair.a, l.pair.b) == (a, b) && l.normal.dot(normal) > 0.);
        if !support.clone().any(|l| l.pair != pair) {
            return false;
        }
        let elapsed = self.broad.substep_dt - last;
        support.any(|l| {
            l.time == last
                && (l.rolled || l.slip(&trial[a], &trial[b], elapsed).length() <= REST_SLIP_MPS)
        })
    }

    fn align(&self, trial: &mut [Body], limit: f64, dt: f64, patches: &Patches) -> bool {
        let mut rows = Vec::new();
        let last = self.loads.iter().map(|l| l.time).fold(0., f64::max);
        for pass in 0..6 {
            rows.clear();
            for &pair in &patches.pairs {
                let Pair { a, b, ca, cb } = pair;
                let left = self.broad.local(self.indices[a]).surface();
                let right = self.broad.local(self.indices[b]).surface();
                let x = Shape::new(trial[a].pose, &left.colliders()[ca]);
                let y = Shape::new(trial[b].pose, &right.colliders()[cb]);
                let plane = separation(&x, &y);
                let normal = plane.normal;
                let gaps = contact::face_gaps(&x, &y, normal, limit);
                // 本刻早先的压力不能把已经离开且整面远离的物体拉回来。
                if pass == 0
                    && plane.gap > RIGID_CONTACT_M
                    && gaps.iter().all(|c| {
                        let v = trial[b].velocity_at(c.point) - trial[a].velocity_at(c.point);
                        v.dot(normal) > REST_SLIP_MPS
                            && !(patches.pairs.len() == 1
                                && pivot_at_load(
                                    &trial[a],
                                    &trial[b],
                                    normal,
                                    c,
                                    self.broad.substep_dt - last,
                                ))
                    })
                    && !patches
                        .pivot
                        .is_some_and(|(_, _, axis)| axis.dot(normal) > 0.)
                    && !self.shared_pivot(trial, pair, normal, last)
                {
                    return false;
                }
                let start = rows.len();
                for contact::ContactPoint { point, depth } in gaps {
                    if depth >= -limit {
                        rows.push(Constraint {
                            pair,
                            point,
                            normal,
                            depth,
                            j: 0.,
                            friction: DVec3::ZERO,
                            steady: false,
                        });
                    }
                }
                if rows.len() == start {
                    return false;
                }
            }
            if let Some((pair, point, n)) = patches.pivot {
                let u = n.any_orthonormal_vector();
                for normal in [u, n.cross(u)] {
                    rows.push(Constraint {
                        pair,
                        point,
                        normal,
                        depth: 0.,
                        j: 0.,
                        friction: DVec3::ZERO,
                        steady: false,
                    });
                }
            }
            match block::fit_pose(&rows, trial, patches.pivot.is_none().then_some(dt)) {
                block::Fit::Aligned => return true,
                block::Fit::Adjusted => (),
                block::Fit::Rejected => return false,
            }
        }
        false
    }

    fn balanced(&self, trial: &mut [Body], dt: f64, pairs: &[Pair]) -> bool {
        let mut rows = Vec::new();
        for &p in pairs {
            let left = self.broad.local(self.indices[p.a]).surface();
            let right = self.broad.local(self.indices[p.b]).surface();
            let start = rows.len();
            pair_contacts(trial, p, left, right, None, &mut rows);
            if rows.len() == start || rows[start..].iter().any(|c| c.depth > PENETRATION_M) {
                return false;
            }
        }
        contact::merge_supports(
            &mut rows,
            trial,
            |i| self.broad.local(self.indices[i]).surface(),
            None,
        );
        for b in &mut *trial {
            b.linear = if b.prescribed {
                DVec3::ZERO
            } else {
                b.gravity * dt
            };
            b.angular = DVec3::ZERO;
        }
        let mut local = BroadPhase::default();
        local.substep_dt = dt;
        for (b, &i) in trial.iter().zip(self.indices) {
            local.set_local(b.id, Some(self.broad.local(i).clone()));
        }
        local.sync(trial, 0.);
        let mut solver = super::SmallSteps::default();
        solver.rows = rows;
        solver.solve(trial, 0., &mut local, false, &mut super::Report::Off);
        trial.iter().zip(self.indices).all(|(b, &i)| {
            b.linear.length()
                + b.angular.length() * radius(self.broad, i, b).max(super::REST_MIN_ARM_M)
                <= REST_SLIP_MPS
        })
    }

    fn clear(&self, bodies: &[Body], paths: &[Body], other_motion: f64, patches: &Patches) -> bool {
        for Pair { a, b, ca, cb } in
            self.broad
                .correction_pairs(bodies, self.indices, paths, other_motion)
        {
            let i = self.indices.binary_search(&a).unwrap();
            let x = &paths[i];
            let left = &self.broad.local(a).surface().colliders()[ca];
            let right = &self.broad.local(b).surface().colliders()[cb];
            let other;
            let y = if let Ok(j) = self.indices.binary_search(&b) {
                let p = if i < j {
                    Pair { a: i, b: j, ca, cb }
                } else {
                    Pair {
                        a: j,
                        b: i,
                        ca: cb,
                        cb: ca,
                    }
                };
                if patches.pairs.binary_search(&p).is_ok() {
                    let ok = match patches.plane {
                        Some(n) => {
                            clears_plane(x, left, &paths[j], right, if i < j { n } else { -n })
                        }
                        None => {
                            self.loaded(p) || closes_without_crossing(x, left, &paths[j], right)
                        }
                    };
                    if !ok {
                        return false;
                    }
                    continue;
                }
                &paths[j]
            } else {
                other = Body {
                    linear: DVec3::ZERO,
                    angular: DVec3::ZERO,
                    ..bodies[b].clone()
                };
                &other
            };
            if separation(&Shape::new(x.pose, left), &Shape::new(y.pose, right)).gap
                <= RIGID_CONTACT_M
                || safe_interval(x, left, y, right, 1.) < 1.
            {
                return false;
            }
        }
        true
    }
}

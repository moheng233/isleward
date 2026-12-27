use crate::{
    Body, Collider, Pose,
    broad_phase::{Aabb, BroadPhase, LocalTree, Pair},
    character::{Character, Landing},
    precision::{
        CCD_ORBITAL_MPS, CCD_RESERVE_M, CORRECTION_RESIDUAL_M, MANIFOLD_MARGIN_M, OVERLAP_M,
        PENETRATION_M, REPORT_IMPULSE_NS, REST_MIN_ARM_M, REST_SLIP_MPS, REST_SURFACE_MPS,
        RIGID_CONTACT_M, SEAM_NORMAL_COMPONENT, SEAM_PROBE_M, SOLVER_DELTA_MPS, SUPPORT_IMPULSE_NS,
        TANGENT_MPS,
    },
};
use glam::{DMat3, DVec3};

pub mod articulation;
pub mod audit;
mod block;
mod contact;
mod debug;
mod equilibrium;
mod events;
mod friction;
pub mod revolute;
mod settling;
#[cfg(any(test, feature = "small-steps"))]
pub mod small_steps;
mod support;
#[cfg(test)]
mod tests;

use contact::{AxisSource, Shape, manifold, separation};
pub(crate) use equilibrium::Equilibrium;
pub(crate) use support::SupportCache;

const FRICTION: f64 = 0.65;
const REST_FRICTION_LIMIT: f64 = FRICTION * (1. - 4. * f64::EPSILON);
const SOLVER_ITERATIONS: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactDiagnostic {
    pub first: u64,
    pub second: u64,
    pub time: f64,
    pub point: DVec3,
    pub normal: DVec3,
    pub penetration: f64,
    pub normal_impulse: f64,
    pub friction_impulse: DVec3,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactSample {
    pub first: u64,
    pub second: u64,
    pub time: f64,
    pub point: DVec3,
    pub normal: DVec3,
    pub penetration: f64,
    pub normal_impulse: f64,
    pub friction_impulse: DVec3,
    pub supporting: bool,
}

#[derive(Default)]
pub struct ContactStep {
    pub events: Vec<ContactSample>,
    pub final_contacts: Vec<ContactSample>,
    pub truncated: bool,
}

const CONTACT_DEBUG_LIMIT: usize = 1024;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolveDiagnostic {
    pub time: f64,
    pub constraints: usize,
    pub warm_rows: usize,
    pub iterations: usize,
    pub stopped_by_delta: bool,
    pub last_delta_mps: f64,
    pub max_normal_error_mps: f64,
}

enum Report<'a> {
    Off,
    Audit(&'a mut audit::StepAudit),
    Contacts(&'a mut Vec<ContactDiagnostic>),
    ContactDebug(&'a mut debug::Trace),
    Convergence(&'a mut Vec<SolveDiagnostic>),
}

pub fn overlaps(a: Pose, ca: &Collider, b: Pose, cb: &Collider) -> bool {
    separation(&Shape::new(a, ca), &Shape::new(b, cb)).gap < -OVERLAP_M
}

fn pose_at(body: &Body, dt: f64) -> Pose {
    body.project(body.linear, dt)
}

fn integrate(body: &mut Body, dt: f64) {
    body.pose = pose_at(body, dt);
}

fn orbital_speed(body: &Body, c: &Collider) -> f64 {
    if body.prescribed || body.angular == DVec3::ZERO {
        return 0.;
    }
    body.angular.length() * Aabb::from(c).radius(body.mass.center)
}

// 同一凸片内另一条棱落地不会生成新叶对；边在当前分离轴上的投影过零时重查。
fn edge_transition(
    b: &Body,
    c: &Collider,
    other: &Body,
    normal: DVec3,
    crossing: Option<(DVec3, DVec3)>,
    horizon: f64,
) -> f64 {
    let relative = b.angular - other.angular;
    if relative == DVec3::ZERO {
        return horizon;
    }
    let speed = relative.length();
    let axis = relative / speed;
    let rotation = DMat3::from_quat(b.pose.rotation);
    let side = c.max - c.min;
    let mut limit = horizon;
    for i in 0..c.hull.as_ref().map_or(3, |h| h.edges.len()) {
        let (edge, length) = if let Some(h) = &c.hull {
            let (x, y) = h.edges[i];
            let v = h.vertices[y] - h.vertices[x];
            let length = v.length();
            (rotation * (v / length), length)
        } else {
            (rotation.col(i), side[i])
        };
        if normal.dot(edge).abs() * length <= MANIFOLD_MARGIN_M {
            continue;
        }
        // 棱轴换向取混合积的零点：(a×b)·e = b·(e×a)，避免冻结或微分归一化的叉积。
        let (normal, edge) = match crossing {
            Some((own, opposite)) => (opposite, edge.cross(own)),
            None => (normal, edge),
        };
        let height = normal.dot(edge);
        let rate = normal.dot(axis.cross(edge));
        if height == 0. || height.abs() > speed * limit {
            continue;
        }
        if other.angular != DVec3::ZERO && b.angular != DVec3::ZERO {
            // h = n·e，h' = n·(Δω × e)。两侧异轴转动时用二阶下界，不能把法线冻结在世界系。
            let curve = speed * (other.angular.length() + b.angular.length());
            let closing = -rate * speed * height.signum();
            let distance = height.abs();
            if distance <= (closing + 0.5 * curve * limit) * limit {
                let root = (closing * closing + 2. * curve * distance).sqrt();
                let t = if closing >= 0. {
                    2. * distance / (root + closing)
                } else {
                    (root - closing) / curve
                };
                limit = limit.min(t);
            }
            continue;
        }
        // Rodrigues 投影以 tan(θ/2) 为变量，取首次过零的正根。
        let quadratic = 2. * axis.dot(edge) * axis.dot(normal) - height;
        let disc = rate * rate - quadratic * height;
        if disc <= 0. {
            continue;
        }
        let denominator = -rate - disc.sqrt().copysign(rate);
        for root in [height / denominator, denominator / quadratic] {
            if root > 0. {
                limit = limit.min(2. * root.atan() / speed);
            }
        }
    }
    limit
}

struct Sweep<'a> {
    body: &'a Body,
    leaf: &'a Collider,
    start: DVec3,
    linear: DVec3,
}

impl<'a> Sweep<'a> {
    fn at(&self, t: f64) -> Shape<'a> {
        Shape::new(
            self.body.project_from(self.start, self.linear, t),
            self.leaf,
        )
    }
}

// 同一叶对内，原支点尚未换棱时，别的顶点也可能先进入规定面的接受带。
fn vertex_transition(
    floor: &Sweep<'_>,
    base: &Shape<'_>,
    load: &Sweep<'_>,
    axis: DVec3,
    mut limit: f64,
) -> f64 {
    let n = base.nearest_axis(axis).normalize();
    let h = base.project(n, floor.start).1;
    let body = load.body;
    let spin = n.cross(body.angular).length() * body.angular.length();
    let relative = load.linear - floor.linear;
    contact::vertices(load.leaf, |x| {
        let p = load.start - floor.start + body.pose.rotation * x;
        let gap = p.dot(n) - h;
        if gap <= RIGID_CONTACT_M {
            return;
        }
        let arm = body.pose.rotation * (x - body.mass.center);
        let speed = -(relative + body.angular.cross(arm)).dot(n);
        let curve = spin * arm.length();
        if (speed + 0.5 * curve * limit) * limit < gap {
            return;
        }
        let end = body
            .project_from(load.start - floor.start, relative, limit)
            .point(x);
        let bend = curve * limit * limit * 0.125;
        if gap > bend && end.dot(n) - h > bend {
            return;
        }
        // 顶点穿过支面的无限延长线不等于碰到这片有限几何。只在整段弦包络都在盒外时排除。
        let local = floor.body.pose.rotation.conjugate();
        let from = local * p;
        let to = local * end;
        let margin =
            RIGID_CONTACT_M + body.angular.length_squared() * arm.length() * limit * limit * 0.125;
        if from.min(to).cmpgt(floor.leaf.max + margin).any()
            || from.max(to).cmplt(floor.leaf.min - margin).any()
        {
            return;
        }
        let d = gap - CCD_RESERVE_M;
        let root = (speed * speed + 2. * curve * d).sqrt();
        let t = if speed > 0. {
            2. * d / (speed + root)
        } else {
            (root - speed) / curve
        };
        limit = limit.min(t);
    });
    limit
}

// 二分试探点不是撞击时刻。沿固定轴安全逼近原预留量，避免同一条棱因余程不同拆成两次撞击。
fn refine_arrival(
    left: &Sweep<'_>,
    right: &Sweep<'_>,
    plane: &contact::Plane,
    accel: f64,
    time: f64,
    horizon: f64,
) -> f64 {
    let d = plane.gap - CCD_RESERVE_M;
    if d <= 0. || time >= horizon {
        return time;
    }
    // 绕法向自转时法向间隙仍按线性变化，不能把保守试探时刻当成交时。
    let h = if accel == 0. {
        horizon - time
    } else {
        (2. * d / accel).sqrt().min(horizon - time)
    };
    let end = left.at(time + h).gap_on(&right.at(time + h), plane.normal);
    if end >= plane.gap {
        return time;
    }
    // 每对顶点在 [0,h] 的间距都不低于端点连线减去 A·s(h−s)/2。
    let speed = (plane.gap - end) / h + 0.5 * accel * h;
    let refined = (time + (d / speed).min(h)).min(horizon);
    if separation(&left.at(refined), &right.at(refined)).gap <= RIGID_CONTACT_M {
        refined
    } else {
        time
    }
}

// 有限支面相交的边界会移动，原来受压的点已经解开，不代表新进入支面的棱也已经解开。
fn patch_transition(
    left: &Sweep<'_>,
    right: &Sweep<'_>,
    start: contact::Plane,
    mut end: f64,
    spin: f64,
    curvature: impl Fn(DVec3) -> f64,
    budget: f64,
) -> f64 {
    let n = start.normal;
    let accel = curvature(n);
    // 同角速度时，随体轴上的局部投影不变，只需界定两质心之差在转轴上的投影。
    let w = left.body.angular;
    if w == right.body.angular {
        let d = right.body.center() - left.body.center();
        let v = right.linear - left.linear;
        let rate = w.cross(n);
        let slope = v.dot(n) + d.dot(rate);
        let bend =
            rate.length() * (2. * v.length() + w.length() * d.length().max((d + v * end).length()));
        if start.gap.min(start.gap + end * (slope - 0.5 * end * bend)) >= -budget {
            return end;
        }
    }
    loop {
        let a = left.at(end);
        let b = right.at(end);
        // 各对顶点在插值轴上的间距不低于 (1-u)g₀+u g₁-K u(1-u)。
        // 全窗非负等价于 K ≤ (√g₀+√g₁)²，轴长下界用于换算距离。
        let clears = |gap: f64, margin: f64, k: f64| {
            let x = start.gap + margin;
            let y = gap + margin;
            x >= 0. && y >= 0. && k <= (x.sqrt() + y.sqrt()).powi(2)
        };
        if clears(a.gap_on(&b, n), budget, 0.5 * accel * end * end) {
            return end;
        }
        let last = separation(&a, &b);
        let delta = last.normal - n;
        let arc = 0.5 * accel.max(curvature(last.normal)) * end;
        let rate = delta.dot(right.linear).abs() + delta.length() * spin;
        let margin = 0.5 * (n + last.normal).length() * budget;
        if margin > 0. && clears(last.gap, margin, (arc + rate) * end) {
            return end;
        }
        end *= 0.5;
        if end == 0. {
            return end;
        }
    }
}

// 既有接触已解法向速度，转动会改变支撑面，不能沿用到整个余程。
fn feature_transition(
    left: &Sweep<'_>,
    right: &Sweep<'_>,
    plane: &contact::Plane,
    spin: f64,
    horizon: f64,
) -> f64 {
    if spin <= CCD_ORBITAL_MPS {
        return horizon;
    }
    let (a, ca, b, cb) = (left.body, left.leaf, right.body, right.leaf);
    let feature = (ca.max - ca.min).min(cb.max - cb.min).min_element();
    let limit = horizon.min(feature * 0.125 / spin);
    let n = plane.normal;
    let limit = match plane.source {
        AxisSource::FirstFace => edge_transition(b, cb, a, n, None, limit),
        AxisSource::SecondFace => edge_transition(a, ca, b, n, None, limit),
        AxisSource::Edges(ea, eb) => {
            let limit = edge_transition(a, ca, b, n, Some((ea, eb)), limit);
            edge_transition(b, cb, a, n, Some((eb, ea)), limit)
        }
    };
    if a.prescribed {
        vertex_transition(left, &left.at(0.), right, n, limit)
    } else if b.prescribed {
        vertex_transition(right, &right.at(0.), left, -n, limit)
    } else {
        limit
    }
}

fn safe_interval(a: &Body, ca: &Collider, b: &Body, cb: &Collider, horizon: f64) -> f64 {
    if a.angular == DVec3::ZERO && b.angular == DVec3::ZERO && a.linear == b.linear {
        return horizon;
    }
    // 先消去共同位移和航速，再预测间隙；先推两个世界坐标再相减会把舍入误差带进碰撞时钟。
    let left = Sweep {
        body: a,
        leaf: ca,
        start: DVec3::ZERO,
        linear: DVec3::ZERO,
    };
    let right = Sweep {
        body: b,
        leaf: cb,
        start: b.pose.translation - a.pose.translation,
        linear: b.linear - a.linear,
    };
    let spin_a = orbital_speed(a, ca);
    let spin_b = orbital_speed(b, cb);
    let spin = spin_a + spin_b;
    let relative = -right.linear;
    let curvature = |axis: DVec3| {
        axis.cross(a.angular).length() * spin_a + axis.cross(b.angular).length() * spin_b
    };
    let mut time = 0.;
    let mut hit = f64::INFINITY;
    let mut arrival = None;
    for _ in 0..64 {
        let plane = arrival
            .take()
            .unwrap_or_else(|| separation(&left.at(time), &right.at(time)));
        if plane.gap <= RIGID_CONTACT_M {
            if time > 0. {
                return refine_arrival(
                    &left,
                    &right,
                    &plane,
                    curvature(plane.normal),
                    time,
                    horizon,
                );
            }
            if spin <= CCD_ORBITAL_MPS {
                return horizon;
            }
            let limit = feature_transition(&left, &right, &plane, spin, horizon);
            return patch_transition(
                &left,
                &right,
                plane,
                limit,
                spin,
                curvature,
                crate::precision::CONTACT_ARC_M,
            );
        }
        let closing = relative.dot(plane.normal) + spin;
        if closing <= 0. {
            return horizon;
        }
        let mut advance = (plane.gap - CCD_RESERVE_M) / closing;
        if time + advance >= horizon {
            return horizon;
        }
        if spin > 0. {
            let n = plane.normal;
            let accel = curvature(n);
            // 固定轴上任意两点的间距偏离端点连线至多 M·h²/8；两端可由不同顶点支撑。
            let mut h = horizon - time;
            // 同一段改速前的扫掠中，覆盖已证实相交时刻的窗都不安全。保留原二分序列。
            while h > advance && time + h >= hit {
                h *= 0.5;
            }
            while h > advance {
                let threshold = CCD_RESERVE_M + accel * h * h * 0.125;
                if plane.gap > threshold {
                    let end_a = left.at(time + h);
                    let end_b = right.at(time + h);
                    if end_a.gap_on(&end_b, n) > threshold {
                        advance = h;
                        break;
                    }
                    // 棱边擦过时，分离轴本身也在转动。线性插值两端法线，二阶界须再计 2n'·v。
                    let end = separation(&end_a, &end_b);
                    if end.gap < 0. {
                        hit = time + h;
                    } else if end.gap > threshold {
                        let delta = end.normal - n;
                        let bending = accel.max(curvature(end.normal)) * h * h * 0.125;
                        let turning =
                            (delta.dot(relative).abs() + delta.length() * spin) * h * 0.25;
                        if plane.gap.min(end.gap) > CCD_RESERVE_M + bending + turning {
                            advance = h;
                            arrival = Some(end);
                            break;
                        }
                    }
                }
                h *= 0.5;
            }
        }
        time += advance;
        if time == horizon {
            return horizon;
        }
    }
    // 只推进已证明无碰撞的部分，下一轮重新建立候选。
    time
}

enum Rest {
    Unloaded,
    Supported(usize),
    Chain(usize),
    Moving,
}

struct SolverBody {
    inv_mass: f64,
    inv_inertia: DMat3,
    rest: Rest,
}

impl SolverBody {
    fn of(b: &Body) -> Self {
        if b.prescribed {
            return Self {
                inv_mass: 0.,
                inv_inertia: DMat3::ZERO,
                rest: Rest::Unloaded,
            };
        }
        let rot = DMat3::from_quat(b.pose.rotation);
        Self {
            inv_mass: 1. / b.mass.kg,
            inv_inertia: rot * b.mass.inertia.inverse() * rot.transpose(),
            rest: Rest::Unloaded,
        }
    }

    fn response(&self, r: DVec3, direction: DVec3) -> f64 {
        let torque = r.cross(direction);
        self.inv_mass + torque.dot(self.inv_inertia * torque)
    }

    fn apply(&self, b: &mut Body, r: DVec3, j: DVec3) {
        if j != DVec3::ZERO {
            b.sleeping = false;
        }
        b.linear += j * self.inv_mass;
        b.angular += self.inv_inertia * r.cross(j);
    }
}

#[derive(Clone, Copy, PartialEq)]
struct Constraint {
    pair: Pair,
    point: DVec3,
    normal: DVec3,
    depth: f64,
    j: f64,
    friction: DVec3,
    steady: bool,
}

struct ContactResponse {
    ra: DVec3,
    rb: DVec3,
    normal: f64,
}

impl ContactResponse {
    fn new(c: &Constraint, bodies: &[Body], inv: &[SolverBody]) -> Self {
        let Pair { a, b, .. } = c.pair;
        let ra = c.point - bodies[a].center();
        let rb = c.point - bodies[b].center();
        let normal = inv[a].response(ra, c.normal) + inv[b].response(rb, c.normal);
        Self { ra, rb, normal }
    }

    fn relative(&self, a: &Body, b: &Body) -> DVec3 {
        (b.linear + b.angular.cross(self.rb)) - (a.linear + a.angular.cross(self.ra))
    }
}

impl Constraint {
    fn diagnostic(&self, bodies: &[Body], time: f64) -> ContactDiagnostic {
        ContactDiagnostic {
            first: bodies[self.pair.a].id,
            second: bodies[self.pair.b].id,
            time,
            point: self.point,
            normal: self.normal,
            penetration: self.depth,
            normal_impulse: self.j,
            friction_impulse: self.friction,
        }
    }

    fn internal(&self, bodies: &[Body], left: &LocalTree, right: &LocalTree) -> bool {
        let Pair { a, b, ca, cb } = self.pair;
        [(a, left, ca, self.normal), (b, right, cb, -self.normal)]
            .into_iter()
            .any(|(i, tree, leaf, outward)| {
                let body = &bodies[i];
                if tree.colliders().len() == 1 || tree.colliders()[leaf].hull.is_some() {
                    return false;
                }
                let point = body.pose.local(self.point + outward * (0.5 * self.depth));
                let normal = body.pose.rotation.conjugate() * outward;
                internal_face(tree, leaf, point, normal)
            })
    }

    fn solve(&mut self, bodies: &mut [Body], inv: &[SolverBody], row: &ContactResponse) -> f64 {
        let Pair { a: i, b: k, .. } = self.pair;
        let (left, right) = bodies.split_at_mut(k);
        let a = &mut left[i];
        let b = &mut right[0];
        let (ra, rb) = (row.ra, row.rb);
        let response = |dir| inv[i].response(ra, dir) + inv[k].response(rb, dir);
        let apply = |a: &mut Body, b: &mut Body, j| {
            inv[i].apply(a, ra, -j);
            inv[k].apply(b, rb, j);
        };
        let next = (self.j - row.relative(a, b).dot(self.normal) / row.normal).max(0.);
        let dj = next - self.j;
        if next == 0. && dj == 0. && self.friction == DVec3::ZERO {
            return 0.;
        }
        self.j = next;
        apply(a, b, self.normal * dj);
        let v = row.relative(a, b);
        let tangent = v - self.normal * v.dot(self.normal);
        let mut candidate = self.friction;
        if tangent.length_squared() > TANGENT_MPS * TANGENT_MPS {
            candidate -= tangent / response(tangent.normalize());
        }
        let friction = candidate.clamp_length_max(FRICTION * self.j);
        let df = friction - self.friction;
        self.friction = friction;
        apply(a, b, df);
        (dj.abs() + df.length()) * row.normal
    }

    fn normal_error_mps(&self, bodies: &[Body]) -> f64 {
        let Pair { a, b, .. } = self.pair;
        let dv = bodies[b].velocity_at(self.point) - bodies[a].velocity_at(self.point);
        let speed = dv.dot(self.normal);
        // 无可报告压力时允许分离，只计仍在闭合的速度。
        if self.j > REPORT_IMPULSE_NS {
            speed.abs()
        } else {
            (-speed).max(0.)
        }
    }

    fn collect_rest(&self, bodies: &[Body], state: &mut [SolverBody]) {
        if self.j <= SUPPORT_IMPULSE_NS {
            return;
        }
        let Pair { a, b, .. } = self.pair;
        // 多点静摩擦可以只有个别行饱和；须用整轮求解后的相对点速复核滑移。
        if self.friction.length() >= REST_FRICTION_LIMIT * self.j {
            let v = bodies[b].velocity_at(self.point) - bodies[a].velocity_at(self.point);
            let tangent = v - self.normal * v.dot(self.normal);
            if tangent.length_squared() > REST_SLIP_MPS * REST_SLIP_MPS {
                state[a].rest = Rest::Moving;
                state[b].rest = Rest::Moving;
                return;
            }
        }
        for (i, k, n) in [(a, b, -self.normal), (b, a, self.normal)] {
            if !bodies[k].prescribed || n.dot(bodies[i].gravity) >= 0. {
                continue;
            }
            match state[i].rest {
                Rest::Unloaded => state[i].rest = Rest::Supported(k),
                Rest::Supported(prev) if bodies[prev].linear != bodies[k].linear => {
                    state[i].rest = Rest::Moving;
                }
                _ => {}
            }
        }
    }
}

fn internal_face(tree: &LocalTree, leaf: usize, point: DVec3, normal: DVec3) -> bool {
    let shape = &tree.colliders()[leaf];
    let probe = Aabb {
        min: point,
        max: point,
    }
    .expanded(SEAM_PROBE_M);
    let lo = probe.min.max(shape.min);
    let hi = probe.max.min(shape.max);
    if !lo.cmplt(hi).all() {
        return false;
    }
    // 相邻实心盒必须覆盖接触点处的一小片共面区域。只共棱、留缝或露出的台阶仍可承载。
    tree.any(probe, |index| {
        let other = &tree.colliders()[index];
        if index == leaf || other.hull.is_some() {
            return false;
        }
        (0..3).any(|axis| {
            let shared = (normal[axis] > SEAM_NORMAL_COMPONENT
                && hi[axis] == shape.max[axis]
                && other.min[axis] == hi[axis])
                || (normal[axis] < -SEAM_NORMAL_COMPONENT
                    && lo[axis] == shape.min[axis]
                    && other.max[axis] == lo[axis]);
            shared && (0..3).all(|j| j == axis || (other.min[j] <= lo[j] && other.max[j] >= hi[j]))
        })
    })
}

pub(crate) fn settle_character(
    broad: &mut BroadPhase,
    bodies: &mut [Body],
    player: &mut Character,
    landings: &mut [Landing],
) {
    solve_contacts(
        broad,
        bodies,
        0.,
        &mut Report::Off,
        Some((player, landings)),
        &mut settling::Loads::default(),
    );
}

fn pair_contacts(
    bodies: &[Body],
    pair: Pair,
    left: &LocalTree,
    right: &LocalTree,
    initial_dt: Option<f64>,
    contacts: &mut Vec<Constraint>,
) {
    collect_patch(bodies, pair, left, right, initial_dt, contacts, manifold);
}

fn collect_patch(
    bodies: &[Body],
    pair: Pair,
    left: &LocalTree,
    right: &LocalTree,
    initial_dt: Option<f64>,
    contacts: &mut Vec<Constraint>,
    patch: impl FnOnce(&Shape<'_>, &Shape<'_>, &contact::Plane) -> Vec<contact::ContactPoint>,
) -> Option<Constraint> {
    let a = &bodies[pair.a];
    let b = &bodies[pair.b];
    let sa = Shape::new(a.pose, &left.colliders()[pair.ca]);
    let sb = Shape::new(b.pose, &right.colliders()[pair.cb]);
    let plane = contact::contact_plane(&sa, &sb, a.linear - b.linear);
    if plane.gap > RIGID_CONTACT_M {
        return None;
    }
    let start = contacts.len();
    let mut buried = None;
    for contact::ContactPoint { point, depth } in patch(&sa, &sb, &plane) {
        let c = Constraint {
            pair,
            point,
            normal: plane.normal,
            depth,
            j: 0.,
            friction: DVec3::ZERO,
            steady: initial_dt.is_some_and(|dt| support::was_still(a, b, point, dt)),
        };
        if c.internal(bodies, left, right) {
            buried = Some(c);
        } else {
            contacts.push(c);
        }
    }
    if contacts.len() == start {
        return buried;
    }
    // 同面冗余压力下，优先解滑速最大的点；不能让裁剪平面的世界坐标基决定摩擦分配。
    if (a.angular - b.angular).dot(plane.normal).abs() > 0. {
        let slip = |c: &Constraint| {
            let v = b.velocity_at(c.point) - a.velocity_at(c.point);
            v.reject_from_normalized(c.normal).length_squared()
        };
        contacts[start..].sort_by(|x, y| slip(y).total_cmp(&slip(x)));
    }
    None
}

#[derive(Clone, Copy, PartialEq)]
enum ContactPass {
    Initial,
    End,
    Refresh,
}

fn collect_contacts(
    broad: &mut BroadPhase,
    bodies: &[Body],
    contacts: &mut Vec<Constraint>,
    pass: ContactPass,
) {
    let initial_dt = (pass == ContactPass::Initial).then_some(broad.supports.duration);
    contacts.clear();
    if pass != ContactPass::Refresh && broad.equilibrium.enabled() {
        let mut cache = std::mem::take(&mut broad.equilibrium);
        let pairs = broad.contact_pairs(bodies, 0.);
        if pass == ContactPass::Initial {
            cache.select(pairs, bodies);
        } else {
            broad.islands.cached_end_pairs = cache.select_end(pairs, bodies);
        }
        for &pair in &cache.active {
            let left = broad.local(pair.a).surface();
            let right = broad.local(pair.b).surface();
            pair_contacts(bodies, pair, left, right, initial_dt, contacts);
        }
        broad.equilibrium = cache;
    } else {
        broad.for_each_contact_pair(bodies, 0., |pair, left, right| {
            pair_contacts(bodies, pair, left, right, initial_dt, contacts);
        });
    }
    contact::merge_supports(contacts, bodies, |i| broad.local(i).surface(), initial_dt);
    if pass == ContactPass::End && broad.equilibrium.enabled() {
        broad.equilibrium.check_end(contacts);
    }
}

fn collect_connected(
    broad: &mut BroadPhase,
    bodies: &[Body],
    active: &mut [bool],
    contacts: &mut Vec<Constraint>,
) {
    collect_connected_with(broad, bodies, active, contacts, pair_contacts);
}

fn collect_connected_with(
    broad: &mut BroadPhase,
    bodies: &[Body],
    active: &mut [bool],
    contacts: &mut Vec<Constraint>,
    collect: impl Fn(&[Body], Pair, &LocalTree, &LocalTree, Option<f64>, &mut Vec<Constraint>),
) {
    contacts.clear();
    broad.visit_active(active, |pair, left, right| {
        let before = contacts.len();
        collect(bodies, pair, left, right, None, contacts);
        contacts.len() != before
    });
    // 同一叶对内部仍按滑速排序，联立求解保持全场收集时的行序。
    contacts.sort_by_key(|c| c.pair);
    contact::merge_supports(contacts, bodies, |i| broad.local(i).surface(), None);
}

fn solve_contacts(
    broad: &mut BroadPhase,
    bodies: &mut [Body],
    time: f64,
    report: &mut Report<'_>,
    actor: Option<(&mut Character, &mut [Landing])>,
    loads: &mut settling::Loads,
) {
    solve_active(
        broad,
        bodies,
        time,
        report,
        actor,
        loads,
        &mut events::Events::default(),
    );
}

fn solve_active(
    broad: &mut BroadPhase,
    bodies: &mut [Body],
    time: f64,
    report: &mut Report<'_>,
    mut actor: Option<(&mut Character, &mut [Landing])>,
    loads: &mut settling::Loads,
    events: &mut events::Events,
) {
    let initial = actor.is_none() && time == 0.;
    let last = time >= broad.supports.duration;
    let plain_end = last && actor.is_none() && matches!(report, Report::Off);
    let mut contacts = Vec::new();
    if events.active.is_empty() {
        let pass = match (initial, plain_end) {
            (true, _) => ContactPass::Initial,
            (_, true) => ContactPass::End,
            _ => ContactPass::Refresh,
        };
        collect_contacts(broad, bodies, &mut contacts, pass);
        if initial && broad.equilibrium.enabled() {
            broad.islands.restored_rows = broad.equilibrium.restore(bodies, loads, &mut contacts);
            broad.islands.fixed_rows = broad.equilibrium.restored.len();
        }
    } else {
        broad.sync(bodies, 0.);
    }
    let mut sample = match report {
        Report::Audit(log) => Some(log.substeps.last_mut().unwrap()),
        _ => None,
    };
    let mut fitted = (last || !events.active.is_empty())
        && loads.roll(
            broad,
            bodies,
            time,
            |i| events.active_since(i, last),
            sample.as_deref_mut(),
        );
    if last {
        if fitted {
            broad.sync(bodies, 0.);
        }
        fitted |= if let Some(s) = &mut sample {
            if !fitted {
                s.fit_from = audit::Motion::snapshot(bodies);
            }
            loads.fit_observed(broad, bodies, Some(s))
        } else {
            loads.fit(broad, bodies)
        };
    }
    if fitted {
        broad.step_stats.contact_queries += 1;
        if events.active.is_empty() {
            collect_contacts(broad, bodies, &mut contacts, ContactPass::Refresh);
        } else {
            broad.sync(bodies, 0.);
        }
    }
    let active = &mut events.active;
    if !active.is_empty() {
        collect_connected(broad, bodies, active, &mut contacts);
    }
    if let Some(s) = &mut sample {
        s.before = audit::Motion::snapshot(bodies);
    }
    // 末次纠位已完成，同速且无角运动的接触行从零冲量起步，整组没有驱动项。
    if plain_end
        && contacts.iter().all(|c| {
            let a = &bodies[c.pair.a];
            let b = &bodies[c.pair.b];
            c.depth <= PENETRATION_M
                && a.linear == b.linear
                && a.angular == DVec3::ZERO
                && b.angular == DVec3::ZERO
        })
    {
        return;
    }
    if contacts.is_empty() && actor.is_none() {
        if let Some(s) = sample {
            s.solved.clone_from(&s.before);
        }
        if initial {
            broad.supports.capture(&broad.equilibrium.restored, bodies);
            if broad.equilibrium.enabled() {
                broad
                    .equilibrium
                    .confirm(&contacts, bodies, &broad.supports);
            }
        }
        return;
    }
    let mut state: Vec<_> = bodies.iter().map(SolverBody::of).collect();
    let mut chains = support::Chains::default();
    let (warm_rows, groups) = block::seed(
        &mut contacts,
        bodies,
        &state,
        initial.then_some(&mut *broad),
        &mut chains,
        sample.as_deref_mut(),
    );
    if let Some(s) = &mut sample {
        s.seeded(&contacts, bodies);
    }
    let responses: Vec<_> = contacts
        .iter()
        .map(|c| ContactResponse::new(c, bodies, &state))
        .collect();
    let mut work = friction::Iterations::new(groups);
    for iteration in 1..=SOLVER_ITERATIONS {
        let mut max_delta_mps: f64 = 0.;
        if let Some((player, landings)) = &mut actor {
            for c in landings.iter_mut() {
                max_delta_mps = max_delta_mps.max(c.solve(player, bodies));
            }
            for (c, row) in contacts.iter_mut().zip(&responses) {
                max_delta_mps = max_delta_mps.max(c.solve(bodies, &state, row));
            }
        } else {
            max_delta_mps = friction::sweep(
                &mut work,
                &mut contacts,
                &responses,
                bodies,
                &state,
                iteration,
                sample.as_deref_mut(),
            );
        }
        let stopped_by_delta = max_delta_mps < SOLVER_DELTA_MPS;
        if !stopped_by_delta && iteration != SOLVER_ITERATIONS {
            continue;
        }
        if let Report::Convergence(buffer) = report {
            buffer.push(SolveDiagnostic {
                time,
                constraints: contacts.len(),
                warm_rows,
                iterations: iteration,
                stopped_by_delta,
                last_delta_mps: max_delta_mps,
                max_normal_error_mps: contacts
                    .iter()
                    .map(|c| c.normal_error_mps(bodies))
                    .fold(0., f64::max),
            });
        }
        if initial {
            broad.supports.capture(&contacts, bodies);
            broad.supports.extend(&broad.equilibrium.restored, bodies);
        }
        if !stopped_by_delta {
            chains.discard_unconverged(&work.groups);
        }
        break;
    }
    if let Report::Audit(log) = report {
        log.substeps
            .last_mut()
            .unwrap()
            .finish_solve(&contacts, bodies);
    }
    if !last && actor.is_none() {
        loads.record(&contacts, time);
    }
    for c in &contacts {
        if c.j > REPORT_IMPULSE_NS
            && let Report::Contacts(buffer) = report
        {
            buffer.push(c.diagnostic(bodies, time));
        }
        c.collect_rest(bodies, &mut state);
    }
    if let Report::ContactDebug(trace) = report {
        trace.capture(&contacts, bodies, time, broad.supports.duration);
    }
    chains.certify(&contacts, bodies, &mut state, broad);
    for (i, solved) in state.iter().enumerate() {
        let (k, threshold) = match solved.rest {
            Rest::Supported(k) => (k, REST_SURFACE_MPS),
            Rest::Chain(k) => (k, SOLVER_DELTA_MPS),
            _ => continue,
        };
        let base = bodies[k].linear;
        let body = &mut bodies[i];
        if support::still_relative_to(body, broad, i, base, threshold) {
            body.linear = base;
            body.sleeping = true;
            body.angular = DVec3::ZERO;
        }
    }
    if initial && broad.equilibrium.enabled() {
        broad
            .equilibrium
            .confirm(&contacts, bodies, &broad.supports);
    }
    for _ in 0..SOLVER_ITERATIONS {
        if !contacts.iter().any(|c| c.depth > PENETRATION_M) {
            break;
        }
        block::correct_pose(&contacts, bodies, &state);
        broad.step_stats.contact_queries += 1;
        if active.is_empty() {
            collect_contacts(broad, bodies, &mut contacts, ContactPass::Refresh);
        } else {
            broad.sync(bodies, 0.);
            collect_connected(broad, bodies, active, &mut contacts);
        }
    }
}

fn advance(
    broad: &mut BroadPhase,
    bodies: &mut [Body],
    dt: f64,
    report: Report<'_>,
) -> Result<(), String> {
    advance_tracking(broad, bodies, dt, report, &mut events::Events::default())
}

fn validate_step(bodies: &[Body], dt: f64) -> Result<(), String> {
    if !dt.is_finite() || dt < 0. {
        return Err("invalid physics step duration".into());
    }
    for b in bodies.iter() {
        if !b.linear.is_finite()
            || !b.angular.is_finite()
            || !b.gravity.is_finite()
            || !b.pose.translation.is_finite()
            || !b.pose.rotation.is_normalized()
            || !b.mass.center.is_finite()
            || !b.mass.kg.is_finite()
            || b.mass.kg < 0.
            || (b.prescribed && b.angular != DVec3::ZERO)
            || (!b.prescribed
                && (b.mass.kg <= 0.
                    || !b.mass.inertia.is_finite()
                    || b.mass.inertia.determinant() <= 0.))
        {
            return Err(format!("invalid rigid body {}", b.id));
        }
    }
    Ok(())
}

fn advance_tracking(
    broad: &mut BroadPhase,
    bodies: &mut [Body],
    dt: f64,
    mut report: Report<'_>,
    events: &mut events::Events,
) -> Result<(), String> {
    broad.step_stats = Default::default();
    broad.islands = Default::default();
    validate_step(bodies, dt)?;
    if dt == 0. {
        return Ok(());
    }
    if bodies.iter().all(|b| b.prescribed) {
        broad.supports.clear();
        broad.equilibrium = Equilibrium::default();
        for b in bodies {
            integrate(b, dt);
        }
        return Ok(());
    }
    broad.supports.begin(dt);
    if matches!(report, Report::Off) && bodies.iter().any(|b| b.sleeping && !b.prescribed) {
        broad.equilibrium.begin(bodies, dt);
    } else {
        broad.equilibrium = Equilibrium::default();
    }
    for body in bodies.iter_mut() {
        if let Report::Audit(log) = &mut report {
            let j = if body.prescribed {
                DVec3::ZERO
            } else {
                body.mass.kg * body.gravity * dt
            };
            log.external.push((body.id, j));
        }
        body.sleeping = false;
        body.linear = body.linear_after_gravity(dt);
    }
    let mut loads = settling::Loads::default();
    let mut time = 0.;
    loop {
        if let Report::Audit(log) = &mut report {
            log.substeps.push(audit::Substep {
                time,
                ..Default::default()
            });
        }
        broad.step_stats.contact_queries += 1;
        solve_active(broad, bodies, time, &mut report, None, &mut loads, events);
        if let Report::Audit(log) = &mut report {
            log.substeps.last_mut().unwrap().after = audit::Motion::snapshot(bodies);
        }
        if time >= dt {
            events.record(broad, bodies, 0.);
            return Ok(());
        }
        broad.step_stats.sweep_queries += 1;
        let next = events.advance(broad, bodies, time, dt, &mut report)?;
        time = if time == 0.
            && next < dt
            && matches!(report, Report::Off)
            && events.try_local(broad, bodies, &mut loads, dt)
        {
            dt
        } else {
            next
        };
    }
}

pub fn step_with_diagnostics(
    bodies: &mut [Body],
    dt: f64,
) -> Result<Vec<ContactDiagnostic>, String> {
    BroadPhase::default().step_with_diagnostics(bodies, dt)
}

pub fn step(bodies: &mut [Body], dt: f64) -> Result<(), String> {
    BroadPhase::default().step(bodies, dt)
}

impl BroadPhase {
    pub fn step(&mut self, bodies: &mut [Body], dt: f64) -> Result<(), String> {
        advance(self, bodies, dt, Report::Off)
    }

    pub fn step_with_diagnostics(
        &mut self,
        bodies: &mut [Body],
        dt: f64,
    ) -> Result<Vec<ContactDiagnostic>, String> {
        let mut report = Vec::new();
        advance(self, bodies, dt, Report::Contacts(&mut report))?;
        Ok(report)
    }

    pub fn step_with_contact_debug(
        &mut self,
        bodies: &mut [Body],
        dt: f64,
    ) -> Result<ContactStep, String> {
        let mut report = debug::Trace::default();
        advance(self, bodies, dt, Report::ContactDebug(&mut report))?;
        Ok(report.finish())
    }

    pub fn step_with_convergence(
        &mut self,
        bodies: &mut [Body],
        dt: f64,
    ) -> Result<Vec<SolveDiagnostic>, String> {
        let mut report = Vec::new();
        advance(self, bodies, dt, Report::Convergence(&mut report))?;
        Ok(report)
    }
}

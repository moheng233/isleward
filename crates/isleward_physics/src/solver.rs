use crate::{
    Body, Collider, Pose,
    broad_phase::{Aabb, BroadPhase, LocalTree, Pair, SKIN},
    character::{Character, Landing},
};
use glam::{DMat3, DVec3};

mod contact;
#[cfg(test)]
mod tests;

use contact::{Shape, manifold, separation};

const EPS: f64 = 1e-10;
const SPEED_EPS: f64 = 1e-13;
const FRICTION: f64 = 0.65;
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

pub fn overlaps(a: Pose, ca: &Collider, b: Pose, cb: &Collider) -> bool {
    separation(&Shape::new(a, ca), &Shape::new(b, cb)).gap < -EPS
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

fn safe_interval(bodies: &[Body], pair: Pair, horizon: f64) -> f64 {
    let a = &bodies[pair.a];
    let b = &bodies[pair.b];
    let ca = &a.colliders[pair.ca];
    let cb = &b.colliders[pair.cb];
    let spin_a = orbital_speed(a, ca);
    let spin_b = orbital_speed(b, cb);
    let spin = spin_a + spin_b;
    let relative = a.linear - b.linear;
    let mut time = 0.;
    for _ in 0..64 {
        let sa = Shape::new(pose_at(a, time), ca);
        let sb = Shape::new(pose_at(b, time), cb);
        let plane = separation(&sa, &sb);
        if plane.gap <= SKIN {
            if time > 0. {
                return time;
            }
            if spin <= EPS {
                return horizon;
            }
            // 既有接触已解法向速度，转动会改变支撑面，不能沿用到整个余程。
            let feature = (ca.max - ca.min).min(cb.max - cb.min).min_element();
            return horizon.min(feature * 0.125 / spin);
        }
        let closing = relative.dot(plane.normal) + spin;
        if closing <= 0. {
            return horizon;
        }
        let reserve = SKIN * 0.25;
        let mut advance = (plane.gap - reserve) / closing;
        if time + advance >= horizon {
            return horizon;
        }
        if spin > 0. {
            let n = plane.normal;
            let curvature = |axis: DVec3| {
                axis.cross(a.angular).length() * spin_a + axis.cross(b.angular).length() * spin_b
            };
            let accel = curvature(n);
            // 固定轴上任意两点的间距偏离端点连线至多 M·h²/8；两端可由不同顶点支撑。
            let mut h = horizon - time;
            while h > advance {
                let threshold = reserve + accel * h * h * 0.125;
                if plane.gap > threshold {
                    let end_a = Shape::new(pose_at(a, time + h), ca);
                    let end_b = Shape::new(pose_at(b, time + h), cb);
                    if end_a.gap_on(&end_b, n) > threshold {
                        advance = h;
                        break;
                    }
                    // 棱边擦过时，分离轴本身也在转动。线性插值两端法线，二阶界须再计 2n'·v。
                    let end = separation(&end_a, &end_b);
                    let delta = end.normal - n;
                    let bending = accel.max(curvature(end.normal)) * h * h * 0.125;
                    let turning = (delta.dot(relative).abs() + delta.length() * spin) * h * 0.25;
                    if plane.gap.min(end.gap) > reserve + bending + turning {
                        advance = h;
                        break;
                    }
                }
                h *= 0.5;
            }
        }
        time += advance;
    }
    // 只推进已证明无碰撞的部分，下一轮重新建立候选。
    time
}

#[derive(Clone, Copy)]
struct Inverse {
    linear: f64,
    angular: DMat3,
}

impl Inverse {
    fn of(b: &Body) -> Self {
        if b.prescribed {
            return Self {
                linear: 0.,
                angular: DMat3::ZERO,
            };
        }
        let rot = DMat3::from_quat(b.pose.rotation);
        Self {
            linear: 1. / b.mass.kg,
            angular: rot * b.mass.inertia.inverse() * rot.transpose(),
        }
    }

    fn response(self, r: DVec3, direction: DVec3) -> f64 {
        let torque = r.cross(direction);
        self.linear + torque.dot(self.angular * torque)
    }

    fn apply(self, b: &mut Body, r: DVec3, j: DVec3) {
        if j != DVec3::ZERO {
            b.sleeping = false;
        }
        b.linear += j * self.linear;
        b.angular += self.angular * r.cross(j);
    }
}

struct Constraint {
    pair: Pair,
    point: DVec3,
    normal: DVec3,
    depth: f64,
    j: f64,
    friction: DVec3,
}

impl Constraint {
    fn internal(&self, broad: &BroadPhase, bodies: &[Body]) -> bool {
        let Pair { a, b, ca, cb } = self.pair;
        [(a, ca, self.normal), (b, cb, -self.normal)]
            .into_iter()
            .any(|(i, leaf, outward)| {
                let body = &bodies[i];
                if body.colliders.len() == 1 || body.colliders[leaf].hull.is_some() {
                    return false;
                }
                let point = body.pose.local(self.point + outward * (0.5 * self.depth));
                let normal = body.pose.rotation.conjugate() * outward;
                internal_face(broad.local(i), leaf, point, normal)
            })
    }

    fn solve(&mut self, bodies: &mut [Body], inv: &[Inverse]) -> f64 {
        let Pair { a: i, b: k, .. } = self.pair;
        let (left, right) = bodies.split_at_mut(k);
        let a = &mut left[i];
        let b = &mut right[0];
        let ra = self.point - a.center();
        let rb = self.point - b.center();
        let response = |dir| inv[i].response(ra, dir) + inv[k].response(rb, dir);
        let apply = |a: &mut Body, b: &mut Body, j| {
            inv[i].apply(a, ra, -j);
            inv[k].apply(b, rb, j);
        };
        let relative = |a: &Body, b: &Body| b.velocity_at(self.point) - a.velocity_at(self.point);
        let normal_mass_inv = response(self.normal);
        let next = (self.j - relative(a, b).dot(self.normal) / normal_mass_inv).max(0.);
        let dj = next - self.j;
        self.j = next;
        apply(a, b, self.normal * dj);
        let v = relative(a, b);
        let tangent = v - self.normal * v.dot(self.normal);
        let mut candidate = self.friction;
        if tangent.length_squared() > SPEED_EPS * SPEED_EPS {
            candidate -= tangent / response(tangent.normalize());
        }
        let friction = candidate.clamp_length_max(FRICTION * self.j);
        let df = friction - self.friction;
        self.friction = friction;
        apply(a, b, df);
        (dj.abs() + df.length()) * normal_mass_inv
    }
}

fn internal_face(tree: &LocalTree, leaf: usize, point: DVec3, normal: DVec3) -> bool {
    let shape = &tree.colliders()[leaf];
    let probe = Aabb {
        min: point,
        max: point,
    }
    .expanded(SKIN);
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
            let shared =
                (normal[axis] > EPS && hi[axis] == shape.max[axis] && other.min[axis] == hi[axis])
                    || (normal[axis] < -EPS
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
    solve_contacts(broad, bodies, 0., None, Some((player, landings)));
}

fn solve_contacts(
    broad: &mut BroadPhase,
    bodies: &mut [Body],
    time: f64,
    mut report: Option<&mut Vec<ContactDiagnostic>>,
    mut actor: Option<(&mut Character, &mut [Landing])>,
) {
    let mut contacts = Vec::new();
    for &pair in broad.pairs(bodies, 0.) {
        let a = &bodies[pair.a];
        let b = &bodies[pair.b];
        let sa = Shape::new(a.pose, &a.colliders[pair.ca]);
        let sb = Shape::new(b.pose, &b.colliders[pair.cb]);
        let plane = contact::contact_plane(&sa, &sb, a.linear - b.linear);
        if plane.gap > SKIN {
            continue;
        }
        for point in manifold(&sa, &sb, &plane) {
            contacts.push(Constraint {
                pair,
                point,
                normal: plane.normal,
                depth: (-plane.gap).max(0.),
                j: 0.,
                friction: DVec3::ZERO,
            });
        }
    }
    contacts.retain(|c| !c.internal(broad, bodies));
    if contacts.is_empty() && actor.is_none() {
        return;
    }
    let inv: Vec<_> = bodies.iter().map(Inverse::of).collect();
    for _ in 0..SOLVER_ITERATIONS {
        let mut change: f64 = 0.;
        if let Some((player, landings)) = &mut actor {
            for c in landings.iter_mut() {
                change = change.max(c.solve(player, bodies));
            }
        }
        for c in &mut contacts {
            change = change.max(c.solve(bodies, &inv));
        }
        if change < SPEED_EPS {
            break;
        }
    }
    for c in &contacts {
        if c.j <= EPS {
            continue;
        }
        let Pair { a, b, .. } = c.pair;
        if let Some(buffer) = &mut report {
            buffer.push(ContactDiagnostic {
                first: bodies[a].id,
                second: bodies[b].id,
                time,
                point: c.point,
                normal: c.normal,
                penetration: c.depth,
                normal_impulse: c.j,
                friction_impulse: c.friction,
            });
        }
        for (i, k, n) in [(a, b, -c.normal), (b, a, c.normal)] {
            let base = bodies[k].linear;
            let body = &bodies[i];
            if !body.prescribed
                && bodies[k].prescribed
                && n.dot(body.gravity) < 0.
                && body.linear.distance_squared(base) < 1e-16
                && body.angular.length_squared() < 1e-16
            {
                bodies[i].sleeping = true;
                bodies[i].linear = base;
                bodies[i].angular = DVec3::ZERO;
            }
        }
    }
    if contacts.iter().all(|c| c.depth <= EPS) {
        return;
    }
    let mut shift = vec![DVec3::ZERO; bodies.len()];
    for _ in 0..SOLVER_ITERATIONS {
        let mut changed = false;
        for c in &contacts {
            let Pair { a, b, .. } = c.pair;
            let remaining = c.depth - (shift[b] - shift[a]).dot(c.normal);
            if remaining <= EPS * 0.25 {
                continue;
            }
            let d = c.normal * (remaining / (inv[a].linear + inv[b].linear));
            shift[a] -= d * inv[a].linear;
            shift[b] += d * inv[b].linear;
            changed = true;
        }
        if !changed {
            break;
        }
    }
    for (b, ds) in bodies.iter_mut().zip(shift) {
        b.pose.translation += ds;
    }
}

fn advance(
    broad: &mut BroadPhase,
    bodies: &mut [Body],
    dt: f64,
    mut report: Option<&mut Vec<ContactDiagnostic>>,
) -> Result<(), String> {
    broad.step_stats = Default::default();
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
    if dt == 0. {
        return Ok(());
    }
    if bodies.iter().all(|b| b.prescribed) {
        for b in bodies {
            integrate(b, dt);
        }
        return Ok(());
    }
    for body in bodies.iter_mut() {
        body.sleeping = false;
        body.linear = body.linear_after_gravity(dt);
    }
    let mut time = 0.;
    loop {
        broad.step_stats.contact_queries += 1;
        solve_contacts(broad, bodies, time, report.as_deref_mut(), None);
        if time >= dt {
            return Ok(());
        }
        let mut interval = dt - time;
        broad.step_stats.sweep_queries += 1;
        for &pair in broad.pairs(bodies, interval) {
            interval = safe_interval(bodies, pair, interval);
        }
        if !interval.is_finite() || time + interval <= time {
            return Err("invalid continuous collision step".into());
        }
        for b in bodies.iter_mut() {
            integrate(b, interval);
        }
        time += interval;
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
        advance(self, bodies, dt, None)
    }

    pub fn step_with_diagnostics(
        &mut self,
        bodies: &mut [Body],
        dt: f64,
    ) -> Result<Vec<ContactDiagnostic>, String> {
        let mut report = Vec::new();
        advance(self, bodies, dt, Some(&mut report))?;
        Ok(report)
    }
}

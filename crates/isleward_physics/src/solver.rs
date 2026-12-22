use crate::{
    Body, Collider, Pose,
    character::{Character, Landing},
};
use glam::{DMat3, DVec3};

mod contact;
#[cfg(test)]
mod tests;

use contact::{Shape, manifold, separation};

const EPS: f64 = 1e-10;
const SPEED_EPS: f64 = 1e-13;
const SKIN: f64 = 1e-8;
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
    let radius = (c.min - body.mass.center)
        .abs()
        .max((c.max - body.mass.center).abs())
        .length();
    body.angular.length() * radius
}

#[derive(Clone, Copy)]
struct Bounds {
    min: DVec3,
    max: DVec3,
}

impl Bounds {
    fn swept(body: &Body, c: &Collider, dt: f64) -> Self {
        let center = body.pose.point((c.min + c.max) * 0.5);
        let extent = DMat3::from_quat(body.pose.rotation).abs() * ((c.max - c.min) * 0.5)
            + DVec3::splat(SKIN + orbital_speed(body, c) * dt);
        let end = center + body.linear * dt;
        Self {
            min: center.min(end) - extent,
            max: center.max(end) + extent,
        }
    }

    fn intersects(self, other: Self) -> bool {
        self.min.cmple(other.max).all() && self.max.cmpge(other.min).all()
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Pair {
    a: usize,
    b: usize,
    ca: usize,
    cb: usize,
}

fn candidates(bodies: &[Body], dt: f64) -> Vec<Pair> {
    let mut leaves = Vec::new();
    let mut active_min = DVec3::INFINITY;
    let mut active_max = DVec3::NEG_INFINITY;
    for (i, b) in bodies.iter().enumerate().filter(|(_, b)| !b.prescribed) {
        for (j, c) in b.colliders.iter().enumerate() {
            let bounds = Bounds::swept(b, c, dt);
            active_min = active_min.min(bounds.min);
            active_max = active_max.max(bounds.max);
            leaves.push((i, j, bounds));
        }
    }
    let dynamic = leaves.len();
    let active = Bounds {
        min: active_min,
        max: active_max,
    };
    for (i, b) in bodies.iter().enumerate().filter(|(_, b)| b.prescribed) {
        for (j, c) in b.colliders.iter().enumerate() {
            let bounds = Bounds::swept(b, c, dt);
            if active.intersects(bounds) {
                leaves.push((i, j, bounds));
            }
        }
    }
    let mut pairs = Vec::new();
    for (k, &(i, ci, bi)) in leaves[..dynamic].iter().enumerate() {
        for &(j, cj, bj) in &leaves[k + 1..] {
            if i == j || !bi.intersects(bj) {
                continue;
            }
            pairs.push(if i < j {
                Pair {
                    a: i,
                    b: j,
                    ca: ci,
                    cb: cj,
                }
            } else {
                Pair {
                    a: j,
                    b: i,
                    ca: cj,
                    cb: ci,
                }
            });
        }
    }
    pairs.sort_unstable();
    pairs
}

fn safe_interval(bodies: &[Body], pair: Pair, horizon: f64) -> f64 {
    let a = &bodies[pair.a];
    let b = &bodies[pair.b];
    let ca = &a.colliders[pair.ca];
    let cb = &b.colliders[pair.cb];
    let spin = orbital_speed(a, ca) + orbital_speed(b, cb);
    let relative = a.linear - b.linear;
    let mut time = 0.;
    for _ in 0..64 {
        let plane = separation(
            &Shape::new(pose_at(a, time), ca),
            &Shape::new(pose_at(b, time), cb),
        );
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
        let advance = (plane.gap - SKIN * 0.25) / closing;
        if time + advance >= horizon {
            return horizon;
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

pub(crate) fn settle_character(
    bodies: &mut [Body],
    player: &mut Character,
    landings: &mut [Landing],
) {
    solve_contacts(bodies, 0., None, Some((player, landings)));
}

fn solve_contacts(
    bodies: &mut [Body],
    time: f64,
    mut report: Option<&mut Vec<ContactDiagnostic>>,
    mut actor: Option<(&mut Character, &mut [Landing])>,
) {
    let mut contacts = Vec::new();
    for pair in candidates(bodies, 0.) {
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
    bodies: &mut [Body],
    dt: f64,
    mut report: Option<&mut Vec<ContactDiagnostic>>,
) -> Result<(), String> {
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
        solve_contacts(bodies, time, report.as_deref_mut(), None);
        if time >= dt {
            return Ok(());
        }
        let mut interval = dt - time;
        for pair in candidates(bodies, interval) {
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
    let mut report = Vec::new();
    advance(bodies, dt, Some(&mut report))?;
    Ok(report)
}

pub fn step(bodies: &mut [Body], dt: f64) -> Result<(), String> {
    advance(bodies, dt, None)
}

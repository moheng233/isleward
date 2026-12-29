use crate::{
    Case, Checks, Tier,
    ledger::{PhaseKind, phases},
    world::{Frame, SUBSTEP_DT, SUBSTEPS, World, cube, cuboid, once},
};
use glam::{DMat3, DQuat, DVec3};
use isleward_physics::{Body, Collider, DT, solver::audit::Motion};
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_4};

const X: DVec3 = DVec3::X;
const Y: DVec3 = DVec3::Y;
const Z: DVec3 = DVec3::Z;
const ZERO: DVec3 = DVec3::ZERO;
const MU: f64 = 0.65;
const BAND_M: f64 = 1e-8;
const SPEED_MPS: f64 = 1e-8;
const SPIN_RAD_S: f64 = 1e-8;
const IMPULSE_NS: f64 = 1e-6;

#[cfg(test)]
mod phase_tests;

fn angle(a: DQuat, b: DQuat) -> f64 {
    let q = a * b.conjugate();
    2. * q.xyz().length().atan2(q.w.abs())
}

fn spin_momentum(b: &Body) -> DVec3 {
    let q = b.pose.rotation;
    q * (b.mass.inertia * (q.conjugate() * b.angular))
}

fn energy(b: &Body) -> f64 {
    0.5 * (b.mass.kg * b.linear.length_squared() + b.angular.dot(spin_momentum(b)))
}

fn point_speed(b: Motion, p: DVec3) -> DVec3 {
    b.linear + b.angular.cross(p - b.center)
}

fn translation(c: &mut Checks, start: DVec3, v: DVec3, force: DVec3, ticks: usize, thrust: bool) {
    let kg = 100.;
    let a = force / kg;
    let mut b = cube(1, kg, start, v);
    b.gravity = a;
    let mut world = World::default();
    for k in 1..=ticks {
        if thrust {
            world.keep_awake(b.id);
        }
        let f = world.step(c, std::slice::from_mut(&mut b));
        c.require("free-flight", b.id, f.contacts.is_empty() && !b.sleeping);
        let t = k as f64 * DT;
        let expected = v + t * a;
        let continuous = start + t * v + 0.5 * t * t * a;
        let bias = 0.5 * t * SUBSTEP_DT * a;
        let roundoff = (k + 4) as f64 * 8. * f64::EPSILON;
        let speed_scale = v.length() + t * a.length();
        let x_tol = roundoff * (start.length() + t * speed_scale);
        c.vector("v[m/s]", b.id, b.linear, expected, roundoff * speed_scale);
        c.vector(
            "semi-implicit-x[m]",
            b.id,
            b.center(),
            continuous + bias,
            x_tol,
        );
        c.vector(
            "x-minus-continuous[m]",
            b.id,
            b.center() - continuous,
            bias,
            x_tol,
        );
        c.vector(
            "external-J[Ns]",
            b.id,
            kg * (b.linear - f.before[0].linear),
            force * DT,
            8. * f64::EPSILON * kg * speed_scale,
        );
        c.scalar(
            "work[J]",
            b.id,
            energy(&b) - 0.5 * kg * v.length_squared(),
            force.dot(t * (v + expected) * 0.5),
            2. * roundoff * kg * speed_scale.powi(2),
        );
        c.vector("omega[rad/s]", b.id, b.angular, ZERO, 0.);
        c.scalar(
            "angle[rad]",
            b.id,
            angle(b.pose.rotation, DQuat::IDENTITY),
            0.,
            0.,
        );
    }
}

fn rotation(c: &mut Checks, transverse: f64) {
    let half = DVec3::new(0.5, 0.5, 1.5);
    let offset = DVec3::new(0.25, -0.5, 0.125);
    let q0 = DQuat::from_rotation_y(0.4) * DQuat::from_rotation_x(-0.6);
    let center = DVec3::new(2., -1., 4.);
    let w0 = q0 * (transverse * X + 1.5 * Z);
    let mut b = cuboid(1, half, 12., center - q0 * offset, ZERO);
    b.pose.rotation = q0;
    b.angular = w0;
    b.mass.center = offset;
    b.colliders = [Collider::cuboid(offset - half, offset + half)].into();

    // 1 × 1 × 3 m、12 kg 对称陀螺：空间进动 L/I⊥ 与本体自旋 (1−I∥/I⊥)ω₃ 可分解。
    let (i_perp, i_axis) = (10., 2.);
    let l0 = q0 * (i_perp * transverse * X + i_axis * 1.5 * Z);
    let precession = l0 / i_perp;
    let intrinsic = (1. - i_axis / i_perp) * 1.5;
    let mut world = World::default();
    for k in 1..=120 {
        let f = world.step(c, std::slice::from_mut(&mut b));
        c.require("torque-free", b.id, f.contacts.is_empty() && !b.sleeping);
        let t = k as f64 * DT;
        let delta = DQuat::from_axis_angle(w0.normalize(), w0.length() * t);
        let model = delta * q0;
        let top =
            DQuat::from_scaled_axis(precession * t) * q0 * DQuat::from_rotation_z(intrinsic * t);
        let axis = top * Z;
        let top_w = precession + intrinsic * axis;
        let top_l = i_perp * top_w + (i_axis - i_perp) * axis.dot(top_w) * axis;
        c.vector("reference-L[Nms]", b.id, top_l, l0, 1e-12);
        c.scalar(
            "reference-K[J]",
            b.id,
            0.5 * top_w.dot(top_l),
            0.5 * w0.dot(l0),
            1e-12,
        );
        let l = spin_momentum(&b);
        c.vector("center[m]", b.id, b.center(), center, 1e-12);
        c.vector("v[m/s]", b.id, b.linear, ZERO, 1e-12);
        c.vector("model-omega[rad/s]", b.id, b.angular, w0, 1e-12);
        c.scalar(
            "model-angle[rad]",
            b.id,
            angle(b.pose.rotation, model),
            0.,
            1e-12,
        );
        c.vector("model-L[Nms]", b.id, l, delta * l0, 1e-11);
        c.scalar("K[J]", b.id, energy(&b), 0.5 * w0.dot(l0), 1e-11);

        // 对真实无外力矩解单列偏差；允许量仅为两条解析轨迹间的差加浮点误差。
        c.vector(
            "top-omega[rad/s]",
            b.id,
            b.angular,
            top_w,
            w0.distance(top_w) + 1e-12,
        );
        c.scalar(
            "top-angle[rad]",
            b.id,
            angle(b.pose.rotation, top),
            0.,
            angle(model, top) + 1e-12,
        );
        c.vector("top-L[Nms]", b.id, l, l0, (delta * l0).distance(l0) + 1e-11);
    }
}

fn transfer(c: &mut Checks, f: &Frame, a: u64, b: u64, n: DVec3, active: bool) -> (DVec3, f64) {
    let mut j = ZERO;
    let mut first = f64::INFINITY;
    for row in &f.contacts {
        let sign = match (row.first, row.second) {
            pair if pair == (a, b) => 1.,
            pair if pair == (b, a) => -1.,
            _ => continue,
        };
        c.require(
            "positive-pressure",
            b,
            row.normal_impulse > 0. && (0.0..=DT).contains(&row.time),
        );
        c.vector("contact-normal", b, sign * row.normal, n, 1e-10);
        c.scalar("Jt-dot-n[Ns]", b, row.friction_impulse.dot(n), 0., 1e-10);
        c.require(
            "friction-cone",
            b,
            row.friction_impulse.length() <= MU * row.normal_impulse + 1e-11,
        );
        j += sign * (row.normal_impulse * row.normal + row.friction_impulse);
        first = first.min(row.time);
    }
    c.require(
        "active-set",
        format_args!("{a}:{b}"),
        first.is_finite() == active,
    );
    (j, first)
}

// 规定基座静止；本组夹具的外冲量作用线过参考点，或两侧力矩相消。
fn balance(c: &mut Checks, f: &Frame, origin: DVec3, external: DVec3, loss: f64) {
    let mut dp = -external;
    let mut dl = ZERO;
    let mut dk = 0.;
    let mut p_scale = 0.;
    let mut l_scale = 0.;
    for (a, b) in f.before.iter().zip(&f.after).filter(|(a, _)| !a.prescribed) {
        let p = a.mass.kg * a.linear;
        let q = b.mass.kg * b.linear;
        let r = a.center() - origin;
        dp += q - p;
        dl += (b.center() - origin).cross(q) - r.cross(p) + spin_momentum(b) - spin_momentum(a);
        dk += energy(b) - energy(a);
        p_scale += p.length();
        l_scale += r.length() * p.length();
    }
    let roundoff = 4. * f64::EPSILON * origin.length() * p_scale;
    c.vector("system-dP[Ns]", "dynamic", dp, ZERO, 1e-9 + 1e-10 * p_scale);
    c.vector(
        "system-dL[Nms]",
        "dynamic",
        dl,
        ZERO,
        1e-9 + 1e-10 * l_scale + roundoff,
    );
    c.require("dissipative", "dynamic", loss >= 0. && dk <= 1e-9);
    c.scalar("K-loss[J]", "dynamic", -dk, loss, 1e-6);
}

#[derive(Clone, Copy, Debug)]
enum Patch {
    Face,
    Edge,
    CrossedEdges,
    Point,
}

#[derive(Clone, Copy)]
struct Hit {
    patch: Patch,
    kg: [f64; 2],
    vx: [f64; 2],
    tangent: f64,
    gap: f64,
    arm: f64,
    half_y: f64,
    fixed_a: bool,
    origin: DVec3,
}

impl Hit {
    fn run(self, c: &mut Checks) {
        let identity = DQuat::IDENTITY;
        let (qa, qb, da, db) = match self.patch {
            Patch::Face => (identity, identity, 0.5, 0.5),
            Patch::Edge => (
                DQuat::from_rotation_z(FRAC_PI_4),
                identity,
                FRAC_1_SQRT_2,
                0.5,
            ),
            Patch::CrossedEdges => (
                DQuat::from_rotation_z(FRAC_PI_4),
                DQuat::from_rotation_y(FRAC_PI_4),
                FRAC_1_SQRT_2,
                FRAC_1_SQRT_2,
            ),
            Patch::Point => (
                DQuat::from_rotation_arc(DVec3::ONE.normalize(), X),
                identity,
                3_f64.sqrt() / 2.,
                0.5,
            ),
        };
        let r = [da * X, self.arm * Y - db * X];
        let v = [self.vx[0] * X + self.tangent * Y, self.vx[1] * X];
        let mut a = cube(1, self.kg[0], self.origin - r[0] - self.gap * X, v[0]);
        let mut b = cuboid(
            2,
            DVec3::new(0.5, self.half_y, 0.5),
            self.kg[1],
            self.origin - r[1],
            v[1],
        );
        a.pose.rotation = qa;
        b.pose.rotation = qb;
        a.prescribed = self.fixed_a;
        let inv_m = [
            if self.fixed_a { 0. } else { 1. / self.kg[0] },
            1. / self.kg[1],
        ];
        let inv_iz = [
            6. * inv_m[0],
            12. * inv_m[1] / (1. + 4. * self.half_y.powi(2)),
        ];
        let u = v[0] - v[1];
        let active = u.x > 0. && self.gap <= u.x * DT;
        let toi = if active { self.gap / u.x } else { DT };
        let j = if active {
            impulse(u, r, inv_m, inv_iz)
        } else {
            ZERO
        };
        let f = once(c, vec![a, b]);
        let (actual_j, first) = transfer(c, &f, 1, 2, X, active);
        if active {
            c.scalar("first-pressure[s]", 2, first, toi, BAND_M / u.x + 1e-13);
            c.require("no-late-hit", 2, first <= toi + 1e-13);
        }
        c.vector("resultant-J[Ns]", 2, actual_j, j, IMPULSE_NS);
        let after = [v[0] - inv_m[0] * j, v[1] + inv_m[1] * j];
        let w = [-inv_iz[0] * r[0].cross(j), inv_iz[1] * r[1].cross(j)];
        for row in &f.contacts {
            let p = row.point - self.origin;
            let x = v[1].x * toi + after[1].x * (row.time - toi);
            c.scalar("patch-plane[m]", 2, p.x, x, 2. * BAND_M);
            let y = if matches!(self.patch, Patch::Face) {
                0.5
            } else {
                0.
            };
            let z = if matches!(self.patch, Patch::Face | Patch::Edge) {
                0.5
            } else {
                0.
            };
            c.require(
                "contact-patch",
                2,
                p.y.abs() <= y + BAND_M && p.z.abs() <= z + BAND_M,
            );
        }
        let n = (f.after[1].pose.rotation * qb.conjugate()) * X;
        let radius =
            |i: usize, half: DVec3| (f.after[i].pose.rotation.conjugate() * n).abs().dot(half);
        let separation = (f.after[1].center() - f.after[0].center()).dot(n)
            - radius(0, DVec3::splat(0.5))
            - radius(1, DVec3::new(0.5, self.half_y, 0.5));
        c.scalar(
            "overlap[m]",
            2,
            (-separation).max(0.),
            0.,
            1e-10 + 4. * f64::EPSILON * self.origin.length(),
        );
        for i in 0..2 {
            let start = &f.before[i];
            let end = &f.after[i];
            let id = start.id;
            let delta = DQuat::from_scaled_axis(w[i] * (DT - toi));
            let x = start.center() + v[i] * toi + after[i] * (DT - toi);
            c.vector("v[m/s]", id, end.linear, after[i], SPEED_MPS);
            c.vector("omega[rad/s]", id, end.angular, w[i], SPIN_RAD_S);
            c.vector("center[m]", id, end.center(), x, BAND_M + DT * SPEED_MPS);
            c.scalar(
                "angle[rad]",
                id,
                angle(end.pose.rotation, delta * start.pose.rotation),
                0.,
                2e-10,
            );
            if !start.prescribed {
                let moment = r[i].cross(if i == 0 { -j } else { j });
                c.vector(
                    "spin-change[Nms]",
                    id,
                    spin_momentum(end) - spin_momentum(start),
                    moment,
                    1e-9 + 1e-10 * moment.length(),
                );
            }
            let p = end.center() + (end.pose.rotation * start.pose.rotation.conjugate()) * r[i];
            c.vector(
                "point-end[m/s]",
                id,
                end.velocity_at(p),
                after[i] + w[i].cross(delta * r[i]),
                SPEED_MPS,
            );
        }
        let post = after[0] + w[0].cross(r[0]) - after[1] - w[1].cross(r[1]);
        let steps = &f.audit.substeps;
        if let Some(index) = steps.iter().position(|s| s.time == first) {
            let view = phases(steps, index).expect("incomplete first pressure");
            let outgoing = [after[0] + w[0].cross(r[0]), after[1] + w[1].cross(r[1])];
            let check_post = |c: &mut Checks, solved: &[Motion], p| {
                let mut point = [ZERO; 2];
                for i in 0..2 {
                    point[i] = point_speed(solved[i], p);
                    c.vector(
                        "point-post-impact[m/s]",
                        solved[i].id,
                        point[i],
                        outgoing[i],
                        SPEED_MPS,
                    );
                }
                let relative = point[0] - point[1];
                c.scalar("contact-vn[m/s]", 2, relative.x, 0., SPEED_MPS);
                if post.y.abs() > 1e-12 {
                    c.require("sliding", 2, relative.y * actual_j.y > 0.);
                    c.scalar(
                        "sliding-Jt[Ns]",
                        2,
                        actual_j.y.abs(),
                        MU * actual_j.x,
                        IMPULSE_NS,
                    );
                } else {
                    c.vector("sticking[m/s]", 2, relative, ZERO, SPEED_MPS);
                }
            };
            for phase in view.iter() {
                let expected = if phase.kind == PhaseKind::Kick && view.impact.is_some() {
                    outgoing
                } else {
                    v
                };
                for row in phase.rows {
                    let p = row.net.point;
                    for (&m, velocity) in phase.before.iter().zip(expected) {
                        c.vector(
                            "point-before[m/s]",
                            m.id,
                            point_speed(m, p),
                            velocity,
                            SPEED_MPS,
                        );
                    }
                    check_post(c, phase.solved, p);
                    if phase.kind == PhaseKind::Impact && view.kick.is_some() {
                        check_post(c, &view.step.solved, p);
                    }
                }
            }
        }
        balance(
            c,
            &f,
            self.origin,
            if self.fixed_a { j } else { ZERO },
            0.5 * j.dot(u + post),
        );
    }
}

// 平面碰撞的 2×2 有效逆质量；先解粘着，越过摩擦锥则沿对应母线重解法向。
fn impulse(u: DVec3, r: [DVec3; 2], inv_m: [f64; 2], inv_iz: [f64; 2]) -> DVec3 {
    let mut xx = inv_m[0] + inv_m[1];
    let mut yy = xx;
    let mut xy = 0.;
    for i in 0..2 {
        xx += inv_iz[i] * r[i].y.powi(2);
        yy += inv_iz[i] * r[i].x.powi(2);
        xy -= inv_iz[i] * r[i].x * r[i].y;
    }
    let sticking = DVec3::new(yy * u.x - xy * u.y, xx * u.y - xy * u.x, 0.) / (xx * yy - xy * xy);
    if sticking.y.abs() <= MU * sticking.x {
        return sticking;
    }
    let slope = MU.copysign(sticking.y);
    (X + slope * Y) * (u.x / (xx + slope * xy))
}

fn friction_cycle(c: &mut Checks) {
    let mut ground = cuboid(1, DVec3::new(3., 0.5, 3.), 100., ZERO, ZERO);
    ground.prescribed = true;
    let mut bodies = [ground, cube(2, 100., Y, ZERO)];
    let mut world = World::default();
    let g = 9.81;
    let limit = MU * g * SUBSTEP_DT;
    let mut v = 0.;
    let mut x = 0.;
    for ratio in [0., 0.5, 1.5, 1.5, 1.5, 0., 0., -1.5, -1.5, -1.5, 0., 0.] {
        bodies[1].gravity = ratio * MU * g * X - g * Y;
        let f = world.step(c, &mut bodies);
        let (j, first) = transfer(c, &f, 1, 2, Y, true);
        c.scalar("first-pressure[s]", 2, first, 0., 1e-13);
        let mut total_dv = 0.;
        for k in 0..SUBSTEPS {
            let time = k as f64 * SUBSTEP_DT;
            let steps = &f.audit.substeps;
            let index = steps.iter().position(|s| s.time == time).unwrap();
            let view = phases(steps, index).expect("incomplete friction cycle");
            let incident = v * X;
            let free = v + ratio * limit;
            let dv = -free.clamp(-limit, limit);
            v = free + dv;
            x += v * SUBSTEP_DT;
            total_dv += dv;
            let mut load_moment = 0.;
            let mut impulse = ZERO;
            for phase in view.iter() {
                let (before, solved) = match phase.kind {
                    PhaseKind::Impact => (incident, incident),
                    PhaseKind::Kick => (free * X - g * SUBSTEP_DT * Y, v * X),
                };
                for row in phase.rows {
                    let p = row.net.point;
                    c.vector(
                        "point-before[m/s]",
                        time,
                        point_speed(phase.before[1], p),
                        before,
                        SPEED_MPS,
                    );
                    c.vector(
                        "point-post-impact[m/s]",
                        time,
                        point_speed(phase.solved[1], p),
                        solved,
                        SPEED_MPS,
                    );
                    if phase.kind == PhaseKind::Impact {
                        c.vector(
                            "point-net[m/s]",
                            time,
                            point_speed(view.step.solved[1], p),
                            v * X,
                            SPEED_MPS,
                        );
                    }
                    load_moment += (p.x - phase.before[1].center.x) * row.net.normal_impulse;
                    let sign = if row.net.second == 2 { 1. } else { -1. };
                    impulse +=
                        sign * (row.net.normal * row.net.normal_impulse + row.net.friction_impulse);
                }
            }
            c.scalar(
                "pressure-moment[Nms]",
                time,
                load_moment,
                -0.5 * 100. * dv,
                1e-8,
            );
            c.vector(
                "slice-J[Ns]",
                time,
                impulse,
                100. * (g * SUBSTEP_DT * Y + dv * X),
                IMPULSE_NS,
            );
        }
        c.vector(
            "resultant-J[Ns]",
            2,
            j,
            100. * (g * DT * Y + total_dv * X),
            IMPULSE_NS,
        );
        let b = &f.after[1];
        c.vector("center[m]", 2, b.center(), x * X + Y, 1e-9);
        c.vector("v[m/s]", 2, b.linear, v * X, SPEED_MPS);
        c.vector("omega[rad/s]", 2, b.angular, ZERO, SPIN_RAD_S);
        c.scalar("K[J]", 2, energy(b), 50. * v * v, 1e-8);
        if v == 0. {
            c.vector(
                "sticking[m/s]",
                2,
                b.velocity_at(b.center() - 0.5 * Y),
                ZERO,
                SPEED_MPS,
            );
        } else {
            c.require("friction-opposes-slip", 2, j.x * b.linear.x < 0.);
            c.scalar("sliding-Jt[Ns]", 2, j.x, -v.signum() * MU * j.y, IMPULSE_NS);
        }
    }
}

fn deck(c: &mut Checks, fixed: bool, fall: [f64; 2], speed: f64) {
    let mut deck = cuboid(1, DVec3::new(2.5, 0.5, 1.), 100., ZERO, ZERO);
    deck.prescribed = fixed;
    let mut a = cube(2, 100., Y - X, -fall[0] * Y);
    let mut b = cube(3, 100., Y + X, -fall[1] * Y);
    if fall[0] != fall[1] {
        // 异速时两条作用线均须穿过船心：对称双足刚体包围中间的单箱，不锁船的转动自由度。
        a.pose.translation = Y;
        b.pose.translation = Y;
        let h = DVec3::splat(0.5);
        a.colliders = [-1.5, 1.5]
            .map(|x| Collider::cuboid(x * X - h, x * X + h))
            .into();
        a.mass.inertia += DMat3::from_diagonal(100. * 1.5_f64.powi(2) * (Y + Z));
    }
    let mut bodies = [deck, a, b];
    let mut world = World::default();
    let f = world.step(c, &mut bodies);
    let landing = phases(&f.audit.substeps, 0).expect("incomplete deck landing");
    let mut loss = 0.;
    let mut reaction = ZERO;
    c.require(
        "no-box-box-contact",
        1,
        f.contacts.iter().all(|r| r.first == 1 || r.second == 1),
    );
    for (i, u) in fall.into_iter().enumerate() {
        let id = i as u64 + 2;
        let j = 100. * (u - speed).max(0.);
        let (actual, first) = transfer(c, &f, 1, id, Y, j > 0.);
        if j > 0. {
            c.scalar("first-pressure[s]", id, first, 0., 1e-13);
        }
        c.vector("box-J[Ns]", id, actual, j * Y, IMPULSE_NS);
        for leaf in f.before[i + 1].colliders.iter() {
            let p = f.before[i + 1].center() + (leaf.min + leaf.max) * 0.5 - 0.5 * Y;
            let relative = |b: &[Motion]| point_speed(b[i + 1], p) - point_speed(b[0], p);
            let outgoing = (speed - u).max(0.) * Y;
            for phase in landing.iter() {
                let incident = if phase.kind == PhaseKind::Kick && landing.impact.is_some() {
                    outgoing
                } else {
                    -u * Y
                };
                c.vector(
                    "point-before[m/s]",
                    id,
                    relative(phase.before),
                    incident,
                    SPEED_MPS,
                );
                c.vector(
                    "point-post-impact[m/s]",
                    id,
                    relative(phase.solved),
                    outgoing,
                    1e-6,
                );
            }
        }
        loss += 0.5 * j * u;
        reaction += j * Y;
    }
    balance(c, &f, ZERO, if fixed { reaction } else { ZERO }, loss);
    let check_motion = |c: &mut Checks, frame: &Frame| {
        for (i, u) in [speed, fall[0].min(speed), fall[1].min(speed)]
            .into_iter()
            .enumerate()
        {
            let b = &frame.after[i];
            let v = -u * Y;
            c.vector("v[m/s]", b.id, b.linear, v, 1e-6);
            c.vector("omega[rad/s]", b.id, b.angular, ZERO, 1e-6);
            c.vector(
                "center[m]",
                b.id,
                b.center(),
                f.before[i].center() + (c.tick as f64 * DT) * v,
                1e-7,
            );
        }
    };
    check_motion(c, &f);
    let next = world.step(c, &mut bodies);
    c.scalar(
        "no-replay-J[Ns]",
        1,
        next.contacts.iter().map(|r| r.normal_impulse).sum(),
        0.,
        IMPULSE_NS,
    );
    check_motion(c, &next);
}

pub(crate) fn register(out: &mut Vec<Case>) {
    for (name, start, v, force, ticks, thrust) in [
        ("free", X + 2. * Y, 3. * X - Y + 0.25 * Z, ZERO, 120, false),
        ("constant", X, 2. * Y - Z, -981. * Y, 120, false),
        ("micro", ZERO, ZERO, 3e-9 * X, 3600, true),
    ] {
        out.push(Case::new(
            "PVS-BODY-001",
            format!(
                "motion={name},ticks={ticks},input=gravity,kg=100,Fx={},Fy={},ax={},ay={}",
                force.x,
                force.y,
                force.x / 100.,
                force.y / 100.
            ),
            Tier::Quick,
            move |c| translation(c, start, v, force, ticks, thrust),
        ));
    }
    for transverse in [0., 0.8] {
        out.push(Case::new(
            "PVS-ROTATION-001",
            format!("model=world-omega,reference=symmetric-top,wx={transverse},wz=1.5,ticks=120"),
            Tier::Quick,
            move |c| rotation(c, transverse),
        ));
    }
    let center = Hit {
        patch: Patch::Face,
        kg: [100., 100.],
        vx: [3., 0.],
        tangent: 0.,
        gap: 0.,
        arm: 0.,
        half_y: 0.5,
        fixed_a: false,
        origin: ZERO,
    };
    let mut add = |name: &str, h: Hit| {
        let params = format!(
            "motion={name},patch={:?},ma={},mb={},va={},vb={},vt={},gap={},arm={},half_y={},fixed_a={},far={}",
            h.patch,
            h.kg[0],
            h.kg[1],
            h.vx[0],
            h.vx[1],
            h.tangent,
            h.gap,
            h.arm,
            h.half_y,
            h.fixed_a,
            h.origin != ZERO
        );
        out.push(Case::new("PVS-IMPACT-001", params, Tier::Quick, move |c| {
            h.run(c)
        }));
    };
    for patch in [Patch::Face, Patch::Edge, Patch::CrossedEdges, Patch::Point] {
        add("head-on", Hit { patch, ..center });
    }
    let unequal = Hit {
        kg: [75., 225.],
        ..center
    };
    add("unequal", unequal);
    add(
        "chase",
        Hit {
            vx: [4., 1.],
            ..unequal
        },
    );
    add(
        "opposing",
        Hit {
            vx: [2., -1.],
            ..unequal
        },
    );
    add(
        "separating",
        Hit {
            vx: [-1., 1.],
            ..center
        },
    );
    add(
        "co-moving",
        Hit {
            vx: [2., 2.],
            ..center
        },
    );
    for gap in [5e-9, 2e-8, 1e-6, 0.025, 0.06] {
        add("gap", Hit { gap, ..center });
    }
    let tip = Hit {
        patch: Patch::Point,
        ..center
    };
    for arm in [-0.25, 0.25] {
        add("eccentric", Hit { arm, ..tip });
        add(
            "eccentric-slide",
            Hit {
                arm,
                tangent: 4. * arm.signum(),
                vx: [1., 0.],
                ..tip
            },
        );
    }
    // 等质量、点在面心：Kt/Kn = 4，临界入射切速为 4μu。
    for tangent in [4. * MU - 0.05, 4. * MU + 0.05] {
        for sign in [-1., 1.] {
            add(
                "oblique",
                Hit {
                    vx: [1., 0.],
                    tangent: sign * tangent,
                    ..tip
                },
            );
        }
    }
    for (arm, half_y) in [(0., 0.5), (0.25, 0.5), (120., 128.)] {
        for origin in [ZERO, 1_048_576. * (X - Y + Z)] {
            add(
                "fixed-tip",
                Hit {
                    vx: [0., -3.],
                    fixed_a: true,
                    origin,
                    arm,
                    half_y,
                    ..tip
                },
            );
        }
    }
    out.push(Case::new(
        "PVS-IMPACT-001",
        "motion=stick-slip-cycle,ticks=12",
        Tier::Quick,
        friction_cycle,
    ));
    for (fixed, fall, speed) in [
        (false, [3., 3.], 2.),
        (true, [3., 3.], 0.),
        (false, [3., 1.], 1.5),
        (false, [1., 3.], 1.5),
    ] {
        out.push(Case::new(
            "PVS-DECK-001",
            format!("fixed={fixed},u1={},u2={}", fall[0], fall[1]),
            Tier::Quick,
            move |c| deck(c, fixed, fall, speed),
        ));
    }
}

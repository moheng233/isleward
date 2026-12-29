use super::{Checks, Frame, MU, Result, normal};
use crate::ledger::{ContactPhase, phases};
use glam::{DMat3, DVec3};
use isleward_physics::{Body, solver::audit::Motion};

const POINT_MPS: f64 = 1e-8;
const REF_MPS: f64 = 1e-11;
const MAX_ROWS: usize = 32;

#[cfg(test)]
mod phase_tests;

#[derive(Clone, Copy, PartialEq)]
struct Contact {
    a: usize,
    b: usize,
    p: DVec3,
    n: DVec3,
}

impl Contact {
    fn relative(self, states: &[Motion]) -> DVec3 {
        point_speed(states[self.b], self.p) - point_speed(states[self.a], self.p)
    }
}

struct Inverse {
    mass: f64,
    inertia: DMat3,
}

struct Problem<'a> {
    before: &'a [Motion],
    inv: Vec<Inverse>,
    rows: Vec<Contact>,
}

struct Solution {
    impulses: Vec<DVec3>,
    after: Vec<Motion>,
    residual: f64,
}

impl<'a> Problem<'a> {
    fn new(bodies: &[Body], before: &'a [Motion], rows: Vec<Contact>) -> Result<Self> {
        if !(2..=16).contains(&before.len()) || !(1..=MAX_ROWS).contains(&rows.len()) {
            return Err("friction reference size");
        }
        let mut inv = Vec::new();
        for (b, m) in bodies.iter().zip(before) {
            assert_eq!(b.id, m.id);
            let r = DMat3::from_quat(m.pose.rotation);
            let (mass, inertia) = if b.prescribed {
                (0., DMat3::ZERO)
            } else {
                (1. / b.mass.kg, r * b.mass.inertia.inverse() * r.transpose())
            };
            inv.push(Inverse { mass, inertia });
        }
        if rows.iter().any(|r| {
            !r.n.is_normalized()
                || !r.p.is_finite()
                || r.a == r.b
                || inv[r.a].mass + inv[r.b].mass <= 0.
        }) {
            return Err("invalid contact geometry");
        }
        Ok(Self { before, inv, rows })
    }

    fn response(&self, impulse: &[DVec3], free: bool) -> Vec<Motion> {
        assert_eq!(impulse.len(), self.rows.len());
        let mut states = self.before.to_vec();
        if !free {
            for m in &mut states {
                m.linear = DVec3::ZERO;
                m.angular = DVec3::ZERO;
            }
        }
        for (row, &j) in self.rows.iter().zip(impulse) {
            for (k, load) in [(row.a, -j), (row.b, j)] {
                let m = &mut states[k];
                m.linear += self.inv[k].mass * load;
                m.angular += self.inv[k].inertia * (row.p - m.center).cross(load);
            }
        }
        states
    }

    fn delassus(&self) -> Vec<Vec<f64>> {
        let n = self.rows.len();
        let mut matrix = vec![vec![0.; 3 * n]; 3 * n];
        let mut unit = vec![DVec3::ZERO; n];
        for col in 0..3 * n {
            unit[col / 3][col % 3] = 1.;
            let dv = self.response(&unit, false);
            for (i, r) in self.rows.iter().enumerate() {
                let v = r.relative(&dv);
                for k in 0..3 {
                    matrix[3 * i + k][col] = v[k];
                }
            }
            unit[col / 3][col % 3] = 0.;
        }
        matrix
    }

    fn certify(&self, impulses: &[DVec3]) -> Option<Solution> {
        self.certify_response(impulses, None)
    }

    fn certify_response(
        &self,
        impulses: &[DVec3],
        parts: Option<(&[Motion], &[Motion])>,
    ) -> Option<Solution> {
        let after = self.response(impulses, true);
        let mut residual = 0_f64;
        for (r, &load) in self.rows.iter().zip(impulses) {
            let v = r.relative(&after);
            let vn = v.dot(r.n);
            let mut vt = tangent(v, r.n);
            if let Some((base, delta)) = parts {
                let accurate = r.relative(base) + r.relative(delta);
                if !accurate.is_finite() || v.distance(accurate) > REF_MPS {
                    return None;
                }
                let speed = accurate.dot(r.n);
                residual = residual.max(if load.dot(r.n) > 0. {
                    speed.abs()
                } else {
                    (-speed).max(0.)
                });
                vt = tangent(accurate, r.n);
            }
            let j = load.dot(r.n);
            let t = tangent(load, r.n);
            if !v.is_finite() || !load.is_finite() || j < 0. || t.length() > MU * j + 1e-11 {
                return None;
            }
            residual = residual.max(if j > 0. { vn.abs() } else { (-vn).max(0.) });
            if vt.length() > REF_MPS && (t + MU * j * vt.normalize()).length() > 1e-10 {
                return None;
            }
        }
        (residual <= REF_MPS).then(|| Solution {
            impulses: impulses.to_vec(),
            after,
            residual,
        })
    }

    fn solve(&self, scale: f64) -> Result<Solution> {
        self.split(scale, None).or_else(|_| {
            self.single()
                .or_else(|| self.alternative(&[scale], None))
                .ok_or("friction reference unresolved")
        })
    }

    fn split(&self, scale: f64, start: Option<usize>) -> Result<Solution> {
        let mut z = vec![DVec3::ZERO; self.rows.len()];
        if let Some(exact) = self.certify(&z) {
            return Ok(exact);
        }
        let mut a = self.delassus();
        let rho = scale * a.iter().enumerate().map(|(i, row)| row[i]).sum::<f64>() / a.len() as f64;
        for (i, row) in a.iter_mut().enumerate() {
            row[i] += rho;
        }
        // ρ 仅分裂全局速度响应和局部接触律；验算使用未正则化的原始刚体方程。
        let inv = normal::inverse(&a)?;
        let mut dual = z.clone();
        let mut rhs = vec![0.; inv.len()];
        let free: Vec<_> = self.rows.iter().map(|r| r.relative(self.before)).collect();
        if let Some(i) = start {
            let n = self.rows[i].n;
            z[i] = n * (-free[i].dot(n)).max(0.) / rho;
        }
        let (blocks, rest) = inv.as_chunks::<3>();
        assert!(rest.is_empty());
        const BATCH: usize = 4096;
        for iteration in 1..=2 * BATCH {
            for (i, values) in rhs.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                values.copy_from_slice(&(rho * (z[i] - dual[i]) - free[i]).to_array());
            }
            for (i, block) in blocks.iter().enumerate() {
                let x = DVec3::from_array(std::array::from_fn(|k| {
                    block[k].iter().zip(&rhs).map(|(a, b)| a * b).sum()
                }));
                let trial = x + dual[i];
                let n = self.rows[i].n;
                let j = trial.dot(n).max(0.);
                let t = tangent(trial, n);
                let mag = t.length();
                z[i] = j * n + if mag > MU * j { t * (MU * j / mag) } else { t };
                dual[i] = trial - z[i];
            }
            if let Some(s) = self.certify(&z) {
                return Ok(s);
            }
            // 近共线接触的牛顿系统可能病态，保留当前分裂状态继续消除残差。
            if iteration % BATCH == 0
                && let Some(s) = self.refine_slip(&z)
            {
                return Ok(s);
            }
        }
        Err("friction reference unresolved")
    }

    // 微滑是两个大点速之差。联立精化 v + λ P_t J = 0 和 |P_t J| = μ Jn，
    // 将增量单独传播到点速，再用全部原始行和完整刚体响应交叉验算。
    fn refine_slip(&self, estimate: &[DVec3]) -> Option<Solution> {
        let mut active: Vec<usize> = Vec::new();
        let mut loads = vec![DVec3::ZERO; estimate.len()];
        for (i, &load) in estimate.iter().enumerate() {
            if load == DVec3::ZERO {
                continue;
            }
            if let Some(&k) = active.iter().find(|&&k| self.rows[k] == self.rows[i]) {
                loads[k] += load;
            } else {
                active.push(i);
                loads[i] = load;
            }
        }
        if active.is_empty() {
            return None;
        }
        let w = self.delassus();
        for _ in 0..8 {
            let base = self.response(&loads, true);
            let corrections = self.slip_step(&w, &active, &loads, &base)?;
            for &k in &active {
                loads[k] += corrections[k];
            }
            let delta = self.response(&corrections, false);
            if let Some(solution) = self.certify_response(&loads, Some((&base, &delta))) {
                return Some(solution);
            }
        }
        None
    }

    fn slip_step(
        &self,
        w: &[Vec<f64>],
        active: &[usize],
        loads: &[DVec3],
        base: &[Motion],
    ) -> Option<Vec<DVec3>> {
        let size = 4 * active.len();
        let mut a = vec![vec![0.; size]; size];
        let mut rhs = vec![0.; size];
        for (i, &k) in active.iter().enumerate() {
            let r = self.rows[k];
            let t = tangent(loads[k], r.n);
            let u = t.try_normalize()?;
            let v = r.relative(base);
            // 牛顿中间点可跨过零滑速，最终的反向射线仍由 certify_response 检查。
            let lambda = -v.dot(u) / t.length();
            let scale = block(w, k, k).x_axis.x;
            for (l, &other) in active.iter().enumerate() {
                let mut d = block(w, k, other);
                if k == other {
                    d += lambda * (DMat3::IDENTITY - axis(r.n));
                }
                for j in 0..3 {
                    a[4 * i + j][4 * l..4 * l + 3].copy_from_slice(&d.row(j).to_array());
                }
            }
            for j in 0..3 {
                a[4 * i + j][4 * i + 3] = scale * u[j];
                a[4 * i + 3][4 * i + j] = scale * (u[j] - MU * r.n[j]);
                rhs[4 * i + j] = -(v[j] + lambda * t[j]);
            }
            rhs[4 * i + 3] = scale * (MU * loads[k].dot(r.n) - t.length());
        }
        let inv = normal::inverse(&a).ok()?;
        let mut corrections = vec![DVec3::ZERO; loads.len()];
        for (i, &k) in active.iter().enumerate() {
            corrections[k] = DVec3::from_array(std::array::from_fn(|j| {
                inv[4 * i + j].iter().zip(&rhs).map(|(x, y)| x * y).sum()
            }));
        }
        Some(corrections)
    }

    // 单点受压时 v_t = -λ J_t，故 (W + λ P_t) J = -v_free。仍需通过其余所有行的互补检查。
    fn single(&self) -> Option<Solution> {
        let w = self.delassus();
        let mut load = vec![DVec3::ZERO; self.rows.len()];
        for (i, r) in self.rows.iter().enumerate() {
            let block = block(&w, i, i);
            let proj = DMat3::IDENTITY - axis(r.n);
            let free = r.relative(self.before);
            let mut lo = 0.;
            let mut hi = f64::INFINITY;
            let mut lambda = 0.;
            for iteration in 1..=96 {
                let inverse = (block + lambda * proj).inverse();
                let j = -inverse * free;
                let gap = tangent(j, r.n).length() - MU * j.dot(r.n);
                if gap <= 0. {
                    hi = lambda;
                } else {
                    lo = lambda;
                }
                let next = if hi.is_finite() {
                    lo.midpoint(hi)
                } else {
                    (2. * lo).max(block.x_axis.x)
                };
                if next != lambda && gap != 0. && iteration < 96 {
                    lambda = next;
                    continue;
                }
                load[i] = j;
                if let Some(s) = self.certify(&load).or_else(|| self.refine_slip(&load)) {
                    return Some(s);
                }
                break;
            }
            load[i] = DVec3::ZERO;
        }
        None
    }

    fn alternative(&self, scales: &[f64], first: Option<&Solution>) -> Option<Solution> {
        if self.rows.len() >= 2
            && let Some(s) = self.pivot(first)
        {
            return Some(s);
        }
        scales.iter().find_map(|&scale| {
            (0..self.rows.len())
                .filter_map(|i| self.split(scale, Some(i)).ok())
                .find(|s| first.is_none_or(|a| distinct(&a.after, &s.after)))
        })
    }

    fn pivot(&self, first: Option<&Solution>) -> Option<Solution> {
        let w = self.delassus();
        for (i, a) in self.rows.iter().enumerate() {
            let inv = block(&w, i, i).inverse();
            let anchor = -inv * a.relative(self.before);
            for (k, b) in self.rows.iter().enumerate() {
                if (a.a, a.b) != (b.a, b.b) {
                    continue;
                }
                let Some(d) = (b.p - a.p).try_normalize() else {
                    continue;
                };
                let transfer = inv * block(&w, i, k);
                let v = b.relative(self.before) + block(&w, k, i) * anchor;
                let reduced = block(&w, k, k) - block(&w, k, i) * transfer;
                let test = |j: DVec3| {
                    let mut loads = vec![DVec3::ZERO; self.rows.len()];
                    loads[i] = anchor - transfer * j;
                    loads[k] = j;
                    self.certify(&loads)
                        .filter(|s| first.is_none_or(|f| distinct(&s.after, &f.after)))
                };
                // 一点粘着时另一点只能沿 d×n 滑动。双粘着时沿 d 的内力不改变运动。
                if let Some(u) = d.cross(b.n).try_normalize() {
                    for dir in [b.n + MU * u, b.n - MU * u] {
                        let response = (reduced * dir).dot(b.n);
                        if response != 0.
                            && let Some(s) = test(dir * (-v.dot(b.n) / response))
                        {
                            return Some(s);
                        }
                    }
                }
                let fixed =
                    reduced + axis(d) * (reduced.x_axis.x + reduced.y_axis.y + reduced.z_axis.z);
                if fixed.determinant() == 0. {
                    continue;
                }
                let j = -fixed.inverse() * v;
                if let Some(s) = test(j) {
                    return Some(s);
                }
                // ||j+λd||² = (1+μ²)((j+λd)·n)²；交换支点枚举另一端的锥边界。
                let m = 1. + MU * MU;
                let (x, y) = (b.n.dot(d), b.n.dot(j));
                let (q, h, c) = (
                    1. - m * x * x,
                    d.dot(j) - m * x * y,
                    j.length_squared() - m * y * y,
                );
                let det = h * h - q * c;
                if det < 0. {
                    continue;
                }
                if q == 0. {
                    if h != 0.
                        && let Some(s) = test(j - c / (2. * h) * d)
                    {
                        return Some(s);
                    }
                    continue;
                }
                let root = det.sqrt();
                for t in [(-h + root) / q, (-h - root) / q] {
                    if let Some(s) = test(j + t * d) {
                        return Some(s);
                    }
                }
            }
        }
        None
    }

    fn compare(&self, c: &mut Checks, step: ContactPhase<'_>) -> Result<()> {
        let actual: Vec<_> = step
            .rows
            .iter()
            .map(|r| r.net.normal * r.net.normal_impulse + r.net.friction_impulse)
            .collect();
        let rebuilt = self.response(&actual, true);
        for (i, m) in rebuilt.iter().enumerate() {
            let at = format_args!("t={}:{:?}:id={}", step.time, step.kind, m.id);
            c.vector("rebuild-v[m/s]", at, step.solved[i].linear, m.linear, 1e-10);
            c.vector(
                "rebuild-w[rad/s]",
                at,
                step.solved[i].angular,
                m.angular,
                1e-10,
            );
        }
        for (i, (r, j)) in self.rows.iter().zip(&actual).enumerate() {
            let at = format_args!(
                "rebuilt:t={}:{:?}:{}:{}:row={}",
                step.time,
                step.kind,
                rebuilt[r.a].id,
                rebuilt[r.b].id,
                step.row_start + i
            );
            let d = step.rows[i].net;
            check_point(
                c,
                at,
                r.relative(&rebuilt),
                r.n,
                d.normal_impulse,
                *j - r.n * d.normal_impulse,
            );
        }
        let a = self.solve(0.25)?;
        let b = self.solve(0.5)?;
        for s in [&a, &b] {
            c.scalar("ref-normal[m/s]", step.time, s.residual, 0., REF_MPS);
            c.require("ref-rows", step.time, s.impulses.len() == step.rows.len());
        }
        // 共线支点可同时有粘着解与滑动解。重建速度的分歧只触发独立枚举，不给参考求解提供初值。
        let other = if distinct(&a.after, &b.after) {
            Some(b)
        } else if self.rows.len() > 1
            && (distinct(&a.after, &rebuilt)
                || self.rows.iter().zip(&a.impulses).any(|(r, j)| {
                    j.dot(r.n) > 0. && tangent(r.relative(&a.after), r.n).length() > REF_MPS
                }))
        {
            self.alternative(&[0.25, 0.5], Some(&a))
        } else {
            None
        };
        if let Some(other) = other {
            c.require(
                "multiple-responses-certified",
                step.time,
                a.impulses != other.impulses,
            );
            return Ok(());
        }
        for (m, expected) in step.solved.iter().zip(&a.after) {
            let at = format_args!("t={}:{:?}:id={}", step.time, step.kind, m.id);
            c.vector("reference-v[m/s]", at, m.linear, expected.linear, 1e-6);
            c.vector("reference-w[rad/s]", at, m.angular, expected.angular, 1e-6);
        }
        Ok(())
    }
}

fn block(w: &[Vec<f64>], i: usize, k: usize) -> DMat3 {
    let col = |s: usize| DVec3::from_array(std::array::from_fn(|r| w[3 * i + r][3 * k + s]));
    DMat3::from_cols(col(0), col(1), col(2))
}

fn axis(n: DVec3) -> DMat3 {
    DMat3::from_cols(n * n.x, n * n.y, n * n.z)
}

fn distinct(a: &[Motion], b: &[Motion]) -> bool {
    a.iter()
        .zip(b)
        .any(|(x, y)| x.linear.distance(y.linear) > 1e-8 || x.angular.distance(y.angular) > 1e-8)
}

fn point_speed(m: Motion, p: DVec3) -> DVec3 {
    m.linear + m.angular.cross(p - m.center)
}

fn tangent(v: DVec3, n: DVec3) -> DVec3 {
    v - n * n.dot(v)
}

fn check_point(
    c: &mut Checks,
    at: impl std::fmt::Display + Copy,
    v: DVec3,
    n: DVec3,
    j: f64,
    t: DVec3,
) {
    let vn = v.dot(n);
    let vt = tangent(v, n);
    let radius = MU * j;
    let budget = 1e-9 + 1e-10 * radius;
    c.scalar("closure[m/s]", at, (-vn).max(0.), 0., POINT_MPS);
    c.require("compressive", at, j >= 0. && j.is_finite());
    c.scalar("disk[Ns]", at, (t.length() - radius).max(0.), 0., budget);
    c.scalar("orthogonal[Ns]", at, n.dot(t), 0., budget);
    if j == 0. {
        return;
    }
    c.scalar("loaded-vn[m/s]", at, vn, 0., POINT_MPS);
    if t.length() < radius - budget || t == DVec3::ZERO {
        c.scalar("stick[m/s]", at, vt.length(), 0., POINT_MPS);
    } else {
        let backwards = -t.normalize();
        let slip = backwards * backwards.dot(vt).max(0.);
        c.vector("slip-ray[m/s]", at, vt, slip, POINT_MPS);
    }
}

fn contacts(c: &mut Checks, step: ContactPhase<'_>) -> Vec<Contact> {
    let index = |id| step.before.iter().position(|m| m.id == id).unwrap();
    let mut rows = Vec::with_capacity(step.rows.len());
    for (i, row) in step.rows.iter().enumerate() {
        let d = row.net;
        let contact = Contact {
            a: index(d.first),
            b: index(d.second),
            p: d.point,
            n: d.normal,
        };
        let v = contact.relative(step.solved);
        let at = format_args!(
            "t={}:{:?}:{}:{}:row={}",
            step.time,
            step.kind,
            d.first,
            d.second,
            step.row_start + i
        );
        check_point(c, at, v, d.normal, d.normal_impulse, d.friction_impulse);
        rows.push(contact);
    }
    rows
}

pub(crate) fn check_law(c: &mut Checks, phase: ContactPhase<'_>) {
    contacts(c, phase);
}

pub(crate) fn check(c: &mut Checks, f: &Frame) {
    let steps = &f.audit.substeps;
    for (index, step) in steps.iter().enumerate() {
        if step.rows.is_empty() {
            continue;
        }
        let view = phases(steps, index).expect("incomplete friction boundary");
        let checked: Vec<_> = view
            .iter()
            .filter(|p| !p.rows.is_empty())
            .map(|p| (p, contacts(c, p)))
            .collect();
        if step.rows.len() > MAX_ROWS {
            c.undecided(format_args!("t={}: friction reference size", step.time));
            continue;
        }
        for (phase, rows) in checked {
            if let Err(reason) =
                Problem::new(&f.before, phase.before, rows).and_then(|p| p.compare(c, phase))
            {
                c.undecided(format_args!("t={}:{:?}: {reason}", phase.time, phase.kind));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::cube;
    const X: DVec3 = DVec3::X;
    const Y: DVec3 = DVec3::Y;
    const Z: DVec3 = DVec3::Z;
    const O: DVec3 = DVec3::ZERO;

    fn narrow_slide<const N: usize>(points: [DVec3; N], pressure: [f64; N]) -> [Solution; 2] {
        let mut bodies = [cube(1, 0., -Z, O), cube(2, 6., O, O)];
        bodies[0].prescribed = true;
        let rows = points.map(|p| Contact {
            a: 0,
            b: 1,
            p: p - 0.5 * Z,
            n: Z,
        });
        let loads = pressure.map(|j| j * (Z - MU * X));
        let moment = |j: &[DVec3]| {
            rows.iter()
                .zip(j)
                .map(|(r, j)| r.p.cross(*j))
                .sum::<DVec3>()
        };
        bodies[1].linear = X - loads.iter().sum::<DVec3>() / 6.;
        bodies[1].angular = -moment(&loads);
        let before = bodies.each_ref().map(|b| Motion {
            id: b.id,
            center: b.center(),
            pose: b.pose,
            linear: b.linear,
            angular: b.angular,
            sleeping: false,
        });
        let p = Problem::new(&bodies, &before, rows.to_vec()).unwrap();
        [0.25, 0.5].map(|scale| {
            let s = p.split(scale, None).unwrap();
            assert!(s.residual <= REF_MPS);
            assert!(
                s.impulses
                    .iter()
                    .sum::<DVec3>()
                    .distance(loads.iter().sum())
                    < 1e-9
            );
            assert!(moment(&s.impulses).distance(moment(&loads)) < 1e-9);
            for row in &rows {
                let v = row.relative(&s.after);
                assert!(v.z.abs() <= REF_MPS);
                assert!(v.distance(X) < POINT_MPS);
            }
            s
        })
    }

    #[test]
    fn narrow_sliding_triangle_balances_the_roll_moment() {
        let pressure = [3., 2., 1.];
        for s in narrow_slide([-0.5 * X, 0.5 * X - 0.02 * Y, 0.5 * X + 0.02 * Y], pressure) {
            assert!(s.after[1].linear.distance(X) < REF_MPS);
            assert!(s.after[1].angular.length() < REF_MPS);
            for (actual, j) in s.impulses.iter().zip(pressure) {
                assert!(actual.distance(j * (Z - MU * X)) < 1e-10);
            }
        }
    }

    #[test]
    fn redundant_sliding_rectangle_balances_the_roll_moment() {
        let a = 0.5 * X;
        let b = 0.015 * Y;
        // 四点分载不唯一，短臂两端的法向速度差约束滚转速度。
        for s in narrow_slide([-a - b, -a + b, a - b, a + b], [2., 1., 2., 1.]) {
            assert!(s.after[1].angular.x.abs() * b.y <= REF_MPS);
        }
    }

    #[test]
    fn two_sliding_contacts_recover_a_known_twist_even_with_a_repeated_row() {
        let mut bodies = [cube(1, 0., -Z, O), cube(2, 6., O, O)];
        bodies[0].prescribed = true;
        let [a, b] = [-X, X].map(|dir| Contact {
            a: 0,
            b: 1,
            p: 0.5 * (dir - Z),
            n: Z,
        });
        let spin = 2e-4 * Z;
        let v = 7e-8 * X + (1e-4 + 4e-8) * Y;
        let [ja, jb] = [a, b].map(|row| 3. * Z - 1.95 * (v + spin.cross(row.p)).normalize());
        bodies[1].linear = v - (ja + jb) / 6.;
        bodies[1].angular = spin - a.p.cross(ja) - b.p.cross(jb);
        let before = bodies.each_ref().map(|b| Motion {
            id: b.id,
            center: b.center(),
            pose: b.pose,
            linear: b.linear,
            angular: b.angular,
            sleeping: false,
        });
        for rows in [vec![a, b], vec![a, b, a], vec![b, a, a]] {
            let problem = Problem::new(&bodies, &before, rows).unwrap();
            for scale in [0.25, 0.5] {
                let result = problem.solve(scale).unwrap();
                assert!(result.after[1].linear.distance(v) < REF_MPS);
                assert!(result.after[1].angular.distance(spin) < REF_MPS);
                assert!(result.impulses.iter().sum::<DVec3>().distance(ja + jb) < 1e-10);
            }
        }
    }

    #[test]
    fn single_contact_resolves_oblique_slip_just_beyond_sticking() {
        let mut bodies = [cube(1, 0., -Z, O), cube(2, 6., O, O)];
        bodies[0].prescribed = true;
        let row = Contact {
            a: 0,
            b: 1,
            p: -0.5 * Z,
            n: Z,
        };
        for direction in [(3. * X + 4. * Y) / 5., (5. * X - 12. * Y) / 13.] {
            for slip in [1.75e-7, 1e-8, 1e-9] {
                // m=6, I=1, r=1/2：切向响应 5/12，饱和冲量 3.9，临界入射速度 1.625。
                bodies[1].linear = (1.625 + slip) * direction - Z;
                let before = bodies.each_ref().map(|b| Motion {
                    id: b.id,
                    center: b.center(),
                    pose: b.pose,
                    linear: b.linear,
                    angular: O,
                    sleeping: false,
                });
                let problem = Problem::new(&bodies, &before, vec![row]).unwrap();
                let expected = 6. * Z - 3.9 * direction;
                for scale in [0.25, 0.5] {
                    let s = problem.solve(scale).unwrap();
                    assert!(s.impulses[0].distance(expected) < 1e-10);
                    assert!(row.relative(&s.after).distance(slip * direction) < REF_MPS);
                }
            }
        }
    }

    #[test]
    fn calibrated_off_center_stick_slip_and_redundant_contact() {
        let mut bodies = [cube(1, 0., -Z, O), cube(2, 6., O, O)];
        bodies[0].prescribed = true;
        let contact = Contact {
            a: 0,
            b: 1,
            p: -0.5 * Z,
            n: Z,
        };
        let axis = 0.6 * X + 0.8 * Y;
        for (speed, shear) in [(0., 0.), (1., 2.4), (3., 3.9)] {
            bodies[1].linear = speed * axis - Z;
            let before = bodies.each_ref().map(|b| Motion {
                id: b.id,
                center: b.center(),
                pose: b.pose,
                linear: b.linear,
                angular: O,
                sleeping: false,
            });
            for count in [1, 2] {
                let p = Problem::new(&bodies, &before, vec![contact; count]).unwrap();
                let j = 6. * Z - shear * axis;
                assert!(
                    p.single()
                        .unwrap()
                        .impulses
                        .iter()
                        .sum::<DVec3>()
                        .distance(j)
                        < 1e-9
                );
                for scale in [0.25, 0.5] {
                    let s = p.solve(scale).unwrap();
                    assert!(s.impulses.iter().sum::<DVec3>().distance(j) < 1e-9);
                    assert!(s.after[1].angular.distance(contact.p.cross(j)) < 1e-10);
                    assert!(s.after[1].linear.distance((speed - shear / 6.) * axis) < 1e-10);
                }
            }
            if speed == 0. {
                let pair = [X, -X].map(|d| Contact {
                    p: contact.p + 0.5 * d,
                    ..contact
                });
                let p = Problem::new(&bodies, &before, pair.to_vec()).unwrap();
                assert!(p.single().is_none());
                let both = p.pivot(None).unwrap();
                assert!(both.impulses.iter().all(|j| (j.z - 3.).abs() < 1e-10));
                assert!(
                    both.after[1].linear.length() < REF_MPS
                        && both.after[1].angular.length() < REF_MPS
                );
            }
            assert!(Problem::new(&bodies, &before, vec![contact; 33]).is_err());
        }
    }

    fn sliding_branches(v: DVec3, w: DVec3) -> ([Contact; 4], [Solution; 2]) {
        let mut bodies = [cube(1, 0., -Z, O), cube(2, 6., O, v)];
        bodies[0].prescribed = true;
        bodies[1].angular = w;
        let before = bodies.each_ref().map(|b| Motion {
            id: b.id,
            center: b.center(),
            pose: b.pose,
            linear: b.linear,
            angular: b.angular,
            sleeping: false,
        });
        let rows = [X + Y, X - Y, Y - X, -X - Y].map(|d| Contact {
            a: 0,
            b: 1,
            p: 0.5 * (d - Z),
            n: Z,
        });
        let p = Problem::new(&bodies, &before, rows.to_vec()).unwrap();
        let first = p.solve(0.25).unwrap();
        let other = p.alternative(&[0.25, 0.5], Some(&first)).unwrap();
        assert!(p.certify(&first.impulses).is_some());
        assert!(p.certify(&other.impulses).is_some());
        assert!(first.after[1].linear.distance(other.after[1].linear) > 1e-6);
        assert!(p.single().is_none());
        (rows, [first, other])
    }

    #[test]
    fn asymmetric_pressure_proves_nonunique_sliding_and_single_must_check_all_rows() {
        sliding_branches(0.125 * X - Y - Z, 0.5 * Z);
    }

    #[test]
    fn a_second_scale_exposes_distinct_four_corner_sliding_responses() {
        let (rows, [a, b]) = sliding_branches(2.5 * X - 0.25 * Y - Z, 1.5 * X - Y - 2. * Z);
        assert!(a.after[1].angular.distance(b.after[1].angular) > 1e-6);
        for s in [a, b] {
            for (r, j) in rows.iter().zip(s.impulses) {
                let vt = tangent(r.relative(&s.after), Z);
                assert!(vt.length() > POINT_MPS);
                assert!((tangent(j, Z) + MU * j.z * vt.normalize()).length() <= 1e-10);
            }
        }
    }

    #[test]
    fn rejects_closure_liftoff_and_wrong_friction_including_inside_cone() {
        for (v, j, t) in [
            (-Z, 0., O),
            (Z, 1., O),
            (X, 1., -0.2 * X),
            (X, 1., MU * X),
            (X, 1., MU * Y),
            (O, 1., Y),
        ] {
            let mut c = Checks::default();
            check_point(&mut c, 0, v, Z, j, t);
            assert!(c.failed());
        }
        for (v, j, t) in [(Z, 0., O), (O, 1., -0.3 * X), (X, 1., -MU * X)] {
            let mut c = Checks::default();
            check_point(&mut c, 0, v, Z, j, t);
            assert!(!c.failed());
        }
    }
}

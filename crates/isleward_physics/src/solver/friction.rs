use super::{
    Body, Constraint, ContactResponse, DMat3, DVec3, FRICTION, SOLVER_DELTA_MPS, SOLVER_ITERATIONS,
    SolverBody,
    audit::{Attempt, AttemptKind, Substep},
};

// 稠密消元只用于仍未收敛的小岛，预留普通扫掠复核切换后的受压集。
const MAX_POINTS: usize = u32::BITS as usize;

fn window(iteration: usize) -> bool {
    iteration > SOLVER_ITERATIONS / 2 && iteration <= SOLVER_ITERATIONS * 5 / 8
}

#[derive(Default)]
pub(super) struct Iterations {
    pub groups: Vec<Vec<usize>>,
    points: Vec<Point>,
    coupling: Vec<DMat3>,
    first: Option<usize>,
    system: Vec<Vec<f64>>,
}

impl Iterations {
    pub(super) fn new(groups: Vec<Vec<usize>>) -> Self {
        Self {
            groups,
            ..Self::default()
        }
    }
}

pub(super) fn sweep(
    work: &mut Iterations,
    contacts: &mut [Constraint],
    responses: &[ContactResponse],
    bodies: &mut [Body],
    state: &[SolverBody],
    iteration: usize,
    mut sample: Option<&mut Substep>,
) -> f64 {
    let Iterations {
        groups,
        points,
        coupling,
        first,
        system,
    } = work;
    let mut max_delta: f64 = 0.;
    if !window(iteration) && groups.len() == 1 && groups[0].len() == contacts.len() {
        for (c, row) in contacts.iter_mut().zip(responses) {
            max_delta = max_delta.max(c.solve(bodies, state, row));
        }
        return max_delta;
    }
    // 每组只共享只读基座，保留组内行序和与单独运行时相同的退出点。
    groups.retain(|group| {
        points.clear();
        if window(iteration) && group.len() <= MAX_POINTS {
            // 同一刚体对的拼缝可能重复给出同一条摩擦锥。相同力臂上只有总冲量影响速度。
            let mut used = 0_u32;
            for (k, &i) in group.iter().enumerate() {
                if used & (1 << k) != 0 {
                    continue;
                }
                let c = &contacts[i];
                let mut rows = 1_u32 << k;
                let mut load = c.j * c.normal + c.friction;
                for (l, &j) in group.iter().enumerate().skip(k + 1) {
                    let other = &contacts[j];
                    if c.pair.a == other.pair.a
                        && c.pair.b == other.pair.b
                        && c.point == other.point
                        && c.normal == other.normal
                    {
                        rows |= 1 << l;
                        load += other.j * other.normal + other.friction;
                    }
                }
                used |= rows;
                points.push(Point::new(c, bodies, &responses[i], load, rows));
            }
        }
        let needs_refinement = points
            .iter()
            .any(|p| p.rhs.length_squared() > SOLVER_DELTA_MPS.powi(2));
        let correction = needs_refinement
            .then(|| {
                // 单次定姿求解中只删整组，组首行唯一，力臂与世界逆惯量不随冲量改变。
                if *first != Some(group[0]) {
                    *first = Some(group[0]);
                    coupling.clear();
                    coupling.reserve(points.len() * points.len());
                    for p in points.iter() {
                        coupling.extend(points.iter().map(|q| p.coupling(q, state)));
                    }
                }
                refine(points, coupling, system)
            })
            .flatten();
        if needs_refinement && let Some(s) = &mut sample {
            s.attempts.push(Attempt {
                kind: AttemptKind::Friction { iteration },
                rows: group.clone(),
                accepted: correction.is_some(),
            });
        }
        let delta = if let Some((delta, impulses)) = correction {
            for (p, impulse) in points.iter().zip(impulses) {
                p.commit(impulse, group, contacts, bodies, state);
            }
            delta
        } else {
            let mut delta = 0_f64;
            for &i in group {
                delta = delta.max(contacts[i].solve(bodies, state, &responses[i]));
            }
            delta
        };
        max_delta = max_delta.max(delta);
        delta >= SOLVER_DELTA_MPS
    });
    max_delta
}

fn outer(a: DVec3, b: DVec3) -> DMat3 {
    DMat3::from_cols(a * b.x, a * b.y, a * b.z)
}

fn cross(r: DVec3) -> DMat3 {
    DMat3::from_cols(r.cross(DVec3::X), r.cross(DVec3::Y), r.cross(DVec3::Z))
}

#[derive(Clone, Copy)]
struct Impulse {
    pressure: f64,
    shear: DVec3,
}

impl Impulse {
    fn vector(self, normal: DVec3) -> DVec3 {
        normal * self.pressure + self.shear
    }
}

// 法向先单边投影，切向再投影到对应压力的圆盘；整体投影到二阶锥会引入虚假的法向分离速度。
fn project(y: DVec3, n: DVec3) -> (Impulse, DMat3) {
    let pressure = y.dot(n).max(0.);
    if pressure == 0. {
        return (
            Impulse {
                pressure,
                shear: DVec3::ZERO,
            },
            DMat3::ZERO,
        );
    }
    let t = y - n * pressure;
    let radius = FRICTION * pressure;
    let length = t.length();
    if length <= radius {
        return (Impulse { pressure, shear: t }, DMat3::IDENTITY);
    }
    let u = t / length;
    let jacobian = outer(n + FRICTION * u, n)
        + (DMat3::IDENTITY - outer(n, n) - outer(u, u)) * (radius / length);
    (
        Impulse {
            pressure,
            shear: u * radius,
        },
        jacobian,
    )
}

fn residual(j: DVec3, v: DVec3, n: DVec3, response: f64) -> (DVec3, DMat3) {
    let (projected, derivative) = project(j - v / response, n);
    ((projected.vector(n) - j) * response, derivative)
}

struct Point {
    rows: u32,
    arms: [(usize, DVec3, f64); 2],
    n: DVec3,
    velocity: DVec3,
    load: DVec3,
    response: f64,
    rhs: DVec3,
    derivative: DMat3,
}

impl Point {
    fn new(c: &Constraint, bodies: &[Body], row: &ContactResponse, load: DVec3, rows: u32) -> Self {
        let (a, b) = (c.pair.a, c.pair.b);
        let velocity = row.relative(&bodies[a], &bodies[b]);
        let response = row.normal;
        let (rhs, derivative) = residual(load, velocity, c.normal, response);
        Self {
            rows,
            arms: [(a, row.ra, -1.), (b, row.rb, 1.)],
            n: c.normal,
            velocity,
            load,
            response,
            rhs,
            derivative,
        }
    }

    fn coupling(&self, other: &Self, state: &[SolverBody]) -> DMat3 {
        let mut w = DMat3::ZERO;
        for (i, ri, si) in self.arms {
            for (j, rj, sj) in other.arms {
                if i == j {
                    w += (DMat3::IDENTITY * state[i].inv_mass
                        - cross(ri) * state[i].inv_inertia * cross(rj))
                        * (si * sj);
                }
            }
        }
        w
    }

    fn commit(
        &self,
        impulse: Impulse,
        group: &[usize],
        contacts: &mut [Constraint],
        bodies: &mut [Body],
        state: &[SolverBody],
    ) {
        let count = f64::from(self.rows.count_ones());
        let mut rows = self.rows;
        while rows != 0 {
            let row = &mut contacts[group[rows.trailing_zeros() as usize]];
            row.j = impulse.pressure / count;
            row.friction = impulse.shear / count;
            rows &= rows - 1;
        }
        let delta = impulse.vector(self.n) - self.load;
        for (k, r, sign) in self.arms {
            if !bodies[k].prescribed {
                state[k].apply(&mut bodies[k], r, sign * delta);
            }
        }
    }
}

fn refine(
    points: &[Point],
    coupling: &[DMat3],
    system: &mut Vec<Vec<f64>>,
) -> Option<(f64, Vec<Impulse>)> {
    let merit = points.iter().map(|p| p.rhs.length_squared()).sum::<f64>();
    if !merit.is_finite() {
        return None;
    }
    let size = points.len() * 3;
    if system.len() != size {
        system.resize_with(size, Vec::new);
        for row in system.iter_mut() {
            row.resize(size + 1, 0.);
        }
    }
    for (i, (p, row)) in points
        .iter()
        .zip(coupling.chunks_exact(points.len()))
        .enumerate()
    {
        let d = p.derivative;
        for (j, &w) in row.iter().enumerate() {
            let mut block = d * w;
            if i == j {
                block += (DMat3::IDENTITY - d) * p.response;
            }
            for k in 0..3 {
                system[3 * i + k][3 * j..3 * j + 3].copy_from_slice(&block.row(k).to_array());
            }
        }
        for k in 0..3 {
            system[3 * i + k][size] = p.rhs[k];
        }
    }
    let direction = eliminate(system)?;
    let mut next = Vec::with_capacity(points.len());
    let mut delta = Vec::with_capacity(points.len());
    let mut step = 1.;
    for _ in 0..4 {
        next.clear();
        delta.clear();
        let mut change = 0_f64;
        let mut boundary = step;
        for (i, p) in points.iter().enumerate() {
            let dir = DVec3::from_slice(&direction[i * 3..]);
            let trial = p.load + step * dir;
            let pressure = p.load.dot(p.n);
            let drop = -dir.dot(p.n);
            if pressure > 0. && drop * boundary > pressure {
                boundary = pressure / drop;
            }
            let impulse = project(trial, p.n).0;
            let diff = impulse.vector(p.n) - p.load;
            change = change.max(diff.length() * p.response);
            next.push(impulse);
            delta.push(diff);
        }
        let mut score = 0.;
        for ((p, w), impulse) in points
            .iter()
            .zip(coupling.chunks_exact(points.len()))
            .zip(&next)
        {
            let dv: DVec3 = w.iter().zip(&delta).map(|(&w, &dj)| w * dj).sum();
            let j = impulse.vector(p.n);
            score += residual(j, p.velocity + dv, p.n, p.response)
                .0
                .length_squared();
        }
        if score < merit && change >= SOLVER_DELTA_MPS {
            return Some((change, next));
        }
        // 近邻棱点可能交换远大于现有压力的冲量。先试首个卸载边界，否则按投影后的残差范数回溯。
        step = if boundary < step {
            boundary
        } else {
            step * (merit / score).sqrt().min(0.5)
        };
    }
    None
}

// 共面接触的压力分摊有零空间。全选主元，只修正可独立确定的方向。
fn eliminate(a: &mut [Vec<f64>]) -> Option<Vec<f64>> {
    let n = a.len();
    let mut order: Vec<_> = (0..n).collect();
    let peak = |row: &[f64]| row.iter().map(|x| x.abs()).fold(0., f64::max);
    let mut peaks: Vec<_> = a.iter().map(|row| peak(&row[..n])).collect();
    let mut rank = 0;
    let mut threshold = 0.;
    for k in 0..n {
        let (mut i, mut max) = (k, 0.);
        for (r, &v) in peaks.iter().enumerate().skip(k) {
            if v > max {
                (i, max) = (r, v);
            }
        }
        if k == 0 {
            threshold = f64::EPSILON * n as f64 * max;
        }
        if max <= threshold {
            break;
        }
        // 换列可能改变并列主元的先后，只缓存行峰值，仍按当前列序选首项。
        let j = k + a[i][k..n].iter().position(|v| v.abs() == max)?;
        a.swap(i, k);
        peaks.swap(i, k);
        order.swap(j, k);
        for row in a.iter_mut() {
            row.swap(j, k);
        }
        let (top, bottom) = a.split_at_mut(k + 1);
        let pivot = &top[k];
        for (row, maximum) in bottom.iter_mut().zip(&mut peaks[k + 1..]) {
            if row[k] == 0. {
                continue;
            }
            let f = row[k] / pivot[k];
            for (v, &p) in row[k + 1..].iter_mut().zip(&pivot[k + 1..]) {
                *v -= f * p;
            }
            *maximum = peak(&row[k + 1..n]);
        }
        rank += 1;
    }
    let mut x = vec![0.; n];
    for k in (0..rank).rev() {
        let mut rhs = a[k][n];
        for j in k + 1..rank {
            rhs -= a[k][j] * x[order[j]];
        }
        x[order[k]] = rhs / a[k][k];
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detached_sticking_and_sliding_derivatives_match_centered_differences() {
        let n = DVec3::new(2., -1., 3.).normalize();
        let t = DVec3::new(1., 2., 0.).normalize();
        let h = 1e-5;
        for y in [t - n, n + 0.25 * t, n + 2. * t] {
            let (_, derivative) = project(y, n);
            for axis in [DVec3::X, DVec3::Y, DVec3::Z] {
                let sample = |x| project(y + axis * x, n).0.vector(n);
                let difference = (sample(h) - sample(-h)) / (2. * h);
                assert!(difference.distance(derivative * axis) < 1e-9);
            }
        }
    }

    #[test]
    fn tied_peak_in_unchanged_row_follows_current_column_order() {
        let x = eliminate(&mut [
            vec![1., -1., 0., 2.],
            vec![0., 0., 4., 12.],
            vec![2., -2., 0., 4.],
        ])
        .unwrap();
        assert_eq!(x, [0., -2., 3.]);
    }

    #[test]
    fn redundant_rows_leave_free_corrections_zero_after_column_pivoting() {
        let x = eliminate(&mut [
            vec![0., 2., 4., 6.],
            vec![0., 1., 2., 3.],
            vec![1., 0., 0., 1.],
        ])
        .unwrap();
        assert_eq!(x, [1., 0., 1.5]);
    }
}

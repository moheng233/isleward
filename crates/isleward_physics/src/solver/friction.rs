use super::{
    Body, Constraint, ContactResponse, DMat3, DVec3, FRICTION, SOLVER_DELTA_MPS, SOLVER_ITERATIONS,
    SolverBody,
    audit::{Attempt, AttemptKind, Substep},
};
use std::collections::BTreeMap;

mod continuation;
mod normal_map;

type Rows = u128;
const DIRECT_LIMIT: usize = 32;

#[derive(Clone, Copy, PartialEq)]
enum Method {
    Sweep,
    Direct,
    Continuation,
}

fn method(group: &[usize], contacts: &[Constraint], bodies: &[Body], iteration: usize) -> Method {
    // 稠密修正有固定的空间上界；超出时仍逐行解完整接触组。末尾保留四轮原约束复核。
    if iteration <= SOLVER_ITERATIONS / 4
        || iteration > SOLVER_ITERATIONS - 4
        || group.len() > Rows::BITS as usize
    {
        return Method::Sweep;
    }
    // 点、棱的受压集容易切换，可写体之间的冲量还会沿整条支撑链传播。
    let coupled = group.len() < 3
        || group.iter().any(|&i| {
            let p = contacts[i].pair;
            !bodies[p.a].prescribed && !bodies[p.b].prescribed
        });
    // 规定基座不会被反推，但悬伸时分布在不同凸片上的压力和滑移仍共享同一载荷。
    if (coupled && iteration > SOLVER_ITERATIONS * 3 / 8) || iteration > SOLVER_ITERATIONS * 5 / 8 {
        return Method::Continuation;
    }
    if group.len() <= DIRECT_LIMIT && (coupled || iteration > SOLVER_ITERATIONS / 2) {
        return Method::Direct;
    }
    Method::Sweep
}

#[derive(Default)]
pub(super) struct Iterations {
    pub groups: Vec<Vec<usize>>,
    points: Vec<Point>,
    coupling: Coupling,
    first: Option<usize>,
    system: Vec<Vec<f64>>,
    paths: BTreeMap<usize, continuation::Path>,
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
        paths,
    } = work;
    let mut max_delta: f64 = 0.;
    if groups.len() == 1
        && groups[0].len() == contacts.len()
        && method(&groups[0], contacts, bodies, iteration) == Method::Sweep
    {
        for (c, row) in contacts.iter_mut().zip(responses) {
            max_delta = max_delta.max(c.solve(bodies, state, row));
        }
        return max_delta;
    }
    // 每组只共享只读基座，保留组内行序和与单独运行时相同的退出点。
    groups.retain(|group| {
        let mode = method(group, contacts, bodies, iteration);
        if mode != Method::Sweep && *first != Some(group[0]) {
            points.clear();
            // 同一刚体对的拼缝可能重复给出同一条摩擦锥。相同力臂上只有总冲量影响速度。
            let mut used: Rows = 0;
            for (k, &i) in group.iter().enumerate() {
                if used & (1 << k) != 0 {
                    continue;
                }
                let c = &contacts[i];
                let mut rows: Rows = 1 << k;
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
            // 单次定姿求解中只删整组，组首行唯一，力臂与世界逆惯量不随冲量改变。
            *first = Some(group[0]);
            coupling.rows.clear();
        } else if mode != Method::Sweep {
            for p in points.iter_mut() {
                p.refresh(group, contacts, responses, bodies);
            }
        }
        let needs_refinement = mode != Method::Sweep
            && points
                .iter()
                .any(|p| p.rhs.length_squared() > SOLVER_DELTA_MPS.powi(2));
        let correction = needs_refinement
            .then(|| {
                if coupling.rows.is_empty() {
                    coupling.build(points, state);
                }
                prepare(system, 3 * points.len());
                if mode == Method::Continuation {
                    paths
                        .entry(group[0])
                        .or_insert_with(|| continuation::Path::new(points))
                        .next(points, coupling, system)
                } else {
                    refine(points, coupling, system)
                }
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
pub(super) struct Impulse {
    pub pressure: f64,
    pub shear: DVec3,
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
    rows: Rows,
    arms: [(usize, DVec3, f64); 2],
    n: DVec3,
    velocity: DVec3,
    load: DVec3,
    response: f64,
    rhs: DVec3,
    derivative: DMat3,
}

impl Point {
    fn new(
        c: &Constraint,
        bodies: &[Body],
        row: &ContactResponse,
        load: DVec3,
        rows: Rows,
    ) -> Self {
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

    fn refresh(
        &mut self,
        group: &[usize],
        contacts: &[Constraint],
        responses: &[ContactResponse],
        bodies: &[Body],
    ) {
        let mut rows = self.rows;
        let first = group[rows.trailing_zeros() as usize];
        let p = contacts[first].pair;
        self.velocity = responses[first].relative(&bodies[p.a], &bodies[p.b]);
        self.load = DVec3::ZERO;
        while rows != 0 {
            let c = &contacts[group[rows.trailing_zeros() as usize]];
            self.load += c.j * c.normal + c.friction;
            rows &= rows - 1;
        }
        (self.rhs, self.derivative) = residual(self.load, self.velocity, self.n, self.response);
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

#[derive(Default)]
struct Coupling {
    rows: Vec<(usize, usize)>,
    blocks: Vec<DMat3>,
}

#[derive(Clone, Copy)]
struct Band<'a> {
    first: usize,
    blocks: &'a [DMat3],
}

impl Coupling {
    // 未共享刚体的两行没有直接响应。只裁掉两侧的结构零，保留行内求和顺序及消元填充。
    fn build(&mut self, points: &[Point], state: &[SolverBody]) {
        self.rows.clear();
        self.blocks.clear();
        for p in points {
            let [a, b] = p.arms;
            let shares = |q: &Point| q.arms.iter().any(|r| r.0 == a.0 || r.0 == b.0);
            let first = points.iter().position(shares).unwrap();
            let last = points.iter().rposition(shares).unwrap();
            self.blocks
                .extend(points[first..=last].iter().map(|q| p.coupling(q, state)));
            self.rows.push((first, self.blocks.len()));
        }
    }

    fn iter(&self) -> impl Iterator<Item = Band<'_>> {
        let mut start = 0;
        self.rows.iter().map(move |&(first, end)| {
            let blocks = &self.blocks[start..end];
            start = end;
            Band { first, blocks }
        })
    }
}

pub(super) struct Coupled {
    coupling: Coupling,
    points: Vec<Point>,
    system: Vec<Vec<f64>>,
    path: Option<continuation::Path>,
}

impl Coupled {
    pub fn new(
        contacts: impl ExactSizeIterator<Item = (Constraint, f64)>,
        response: impl Fn(usize, usize) -> DMat3,
    ) -> Option<Self> {
        let count = contacts.len();
        if count > Rows::BITS as usize {
            return None;
        }
        let mut coupling = Coupling::default();
        let mut points = Vec::with_capacity(count);
        for (i, (c, scale)) in contacts.enumerate() {
            coupling.blocks.extend((0..count).map(|j| response(i, j)));
            coupling.rows.push((0, coupling.blocks.len()));
            points.push(Point {
                rows: 1 << i,
                arms: [(c.pair.a, c.point, -1.), (c.pair.b, c.point, 1.)],
                n: c.normal,
                velocity: DVec3::ZERO,
                load: DVec3::ZERO,
                response: scale,
                rhs: DVec3::ZERO,
                derivative: DMat3::ZERO,
            });
        }
        let mut system = Vec::new();
        prepare(&mut system, 3 * count);
        Some(Self {
            coupling,
            points,
            system,
            path: None,
        })
    }

    pub fn correct(
        &mut self,
        states: impl Iterator<Item = (DVec3, DVec3)>,
    ) -> Option<Vec<Impulse>> {
        for (p, (v, impulse)) in self.points.iter_mut().zip(states) {
            p.velocity = v;
            p.load = impulse;
            (p.rhs, p.derivative) = residual(impulse, v, p.n, p.response);
        }
        let p = &self.points;
        let (_, changes) = refine(p, &self.coupling, &mut self.system).or_else(|| {
            self.path
                .get_or_insert_with(|| continuation::Path::new(p))
                .next(p, &self.coupling, &mut self.system)
        })?;
        Some(changes)
    }
}

fn prepare(system: &mut Vec<Vec<f64>>, size: usize) {
    if system.len() != size {
        system.resize_with(size, Vec::new);
        for row in system.iter_mut() {
            row.resize(size + 1, 0.);
        }
    }
}

fn linearize(
    system: &mut [Vec<f64>],
    i: usize,
    row: Band<'_>,
    d: DMat3,
    response: f64,
    rhs: DVec3,
) {
    let size = system.len();
    let rows = &mut system[3 * i..3 * i + 3];
    for r in rows.iter_mut() {
        r[..3 * row.first].fill(0.);
        r[3 * (row.first + row.blocks.len())..size].fill(0.);
    }
    for (j, &w) in (row.first..).zip(row.blocks) {
        let mut block = d * w;
        if i == j {
            block += (DMat3::IDENTITY - d) * response;
        }
        for (k, r) in rows.iter_mut().enumerate() {
            r[3 * j..3 * j + 3].copy_from_slice(&block.row(k).to_array());
        }
    }
    for (k, r) in rows.iter_mut().enumerate() {
        r[size] = rhs[k];
    }
}

fn apply(row: Band<'_>, delta: &[DVec3]) -> DVec3 {
    row.blocks
        .iter()
        .zip(&delta[row.first..])
        .map(|(&w, &dj)| w * dj)
        .sum()
}

fn score(points: &[Point], coupling: &Coupling, next: &[Impulse], delta: &[DVec3]) -> f64 {
    let mut sum = 0.;
    for ((p, w), impulse) in points.iter().zip(coupling.iter()).zip(next) {
        let v = p.velocity + apply(w, delta);
        sum += residual(impulse.vector(p.n), v, p.n, p.response)
            .0
            .length_squared();
    }
    sum
}

fn refine(
    points: &[Point],
    coupling: &Coupling,
    system: &mut [Vec<f64>],
) -> Option<(f64, Vec<Impulse>)> {
    let merit = points.iter().map(|p| p.rhs.length_squared()).sum::<f64>();
    if !merit.is_finite() {
        return None;
    }
    for (i, (p, row)) in points.iter().zip(coupling.iter()).enumerate() {
        linearize(system, i, row, p.derivative, p.response, p.rhs);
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
        let score = score(points, coupling, &next, &delta);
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
pub(super) fn eliminate(a: &mut [Vec<f64>]) -> Option<Vec<f64>> {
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
    fn interleaved_groups_rebuild_the_same_response_and_jacobian_as_dense_rows() {
        let state = [0., 1., 0.5, 2., 0.25].map(|inv_mass| SolverBody {
            inv_mass,
            inv_inertia: DMat3::IDENTITY * inv_mass,
            rest: super::super::Rest::Unloaded,
        });
        let mut coupling = Coupling::default();
        let mut system = vec![vec![f64::NAN; 13]; 12];
        let delta = [DVec3::X, DVec3::Y, DVec3::Z, DVec3::ONE];
        for order in [[1, 2, 3, 4], [3, 1, 4, 2]] {
            let points = order.map(|i| Point {
                rows: 1 << i,
                arms: [(i - 1, DVec3::X, -1.), (i, DVec3::Y, 1.)],
                n: DVec3::Z,
                velocity: DVec3::ZERO,
                load: DVec3::Z,
                response: i as f64,
                rhs: delta[i - 1],
                derivative: project(DVec3::new(2., 1., 1.), DVec3::Z).1,
            });
            coupling.build(&points, &state);
            assert_eq!(coupling.rows.len(), points.len());
            assert!(coupling.blocks.len() < points.len().pow(2));
            for (i, row) in coupling.iter().enumerate() {
                let p = &points[i];
                let dense = points.each_ref().map(|q| p.coupling(q, &state));
                let dv: DVec3 = dense.iter().zip(delta).map(|(&w, d)| w * d).sum();
                assert_eq!(apply(row, &delta), dv);
                linearize(&mut system, i, row, p.derivative, p.response, p.rhs);
                for (k, r) in system[3 * i..3 * i + 3].iter().enumerate() {
                    assert_eq!(r[12], p.rhs[k]);
                    for (j, w) in dense.iter().enumerate() {
                        let mut expected = p.derivative * *w;
                        if j == i {
                            expected += (DMat3::IDENTITY - p.derivative) * p.response;
                        }
                        assert_eq!(r[3 * j..3 * j + 3], expected.row(k).to_array());
                    }
                }
            }
        }
    }

    #[test]
    fn oversized_groups_and_final_sweeps_never_enter_the_dense_solver() {
        let large: Vec<_> = (0..=Rows::BITS as usize).collect();
        for k in 1..=SOLVER_ITERATIONS {
            assert!(method(&large, &[], &[], k) == Method::Sweep);
        }
        let edge = [0, 1];
        assert!(method(&edge, &[], &[], SOLVER_ITERATIONS / 2) == Method::Continuation);
        for k in SOLVER_ITERATIONS - 3..=SOLVER_ITERATIONS {
            assert!(method(&edge, &[], &[], k) == Method::Sweep);
        }
    }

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

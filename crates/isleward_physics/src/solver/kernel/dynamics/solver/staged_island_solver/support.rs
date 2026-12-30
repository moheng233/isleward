use super::{ContactWithCoulombFriction, Real, SIMD_WIDTH, SimdReal, SolverBodies};
use crate::solver::kernel::math::Vector;
use arrayvec::ArrayVec;
use nalgebra::{SMatrix, SVector, Vector3};
use simba::simd::SimdValue;
use std::collections::BTreeMap;

type Chunk = ContactWithCoulombFriction<SimdReal>;
const MASS_RATIO: Real = 32.;
const OPPOSING_COS: Real = 0.9;
const MAX_ROWS: usize = 12;
type Rows = ArrayVec<Row, MAX_ROWS>;
type Matrix = SMatrix<Real, MAX_ROWS, MAX_ROWS>;
type Values = SVector<Real, MAX_ROWS>;

fn vector(v: Vector3<SimdReal>, lane: usize) -> Vector {
    Vector::new(v.x.extract(lane), v.y.extract(lane), v.z.extract(lane))
}

#[derive(Clone, Copy)]
struct Row {
    chunk: usize,
    lane: usize,
    point: usize,
}

impl Row {
    fn ids(self, c: &Chunk) -> [u32; 2] {
        [c.solver_vel1[self.lane], c.solver_vel2[self.lane]]
    }

    fn velocity(self, c: &Chunk, bodies: &SolverBodies) -> Real {
        let n = &c.normal_part[self.point];
        let i = self.lane;
        let [a, b] = self.ids(c).map(|id| bodies.get_vel(id));
        vector(c.dir1, i).dot(a.linear - b.linear)
            + vector(n.torque_dir1, i).dot(a.angular)
            + vector(n.torque_dir2, i).dot(b.angular)
            + n.rhs.extract(i)
    }

    fn apply(self, c: &mut Chunk, bodies: &SolverBodies, impulse: Real) {
        let ids = self.ids(c);
        let i = self.lane;
        let n = &mut c.normal_part[self.point];
        let delta = impulse - n.impulse.extract(i);
        if delta == 0. {
            return;
        }
        n.impulse.replace(i, impulse);
        let normal = vector(c.dir1, i);
        let mut linear = normal * delta;
        let mut angular = [n.ii_torque_dir1, n.ii_torque_dir2].map(|v| vector(v, i) * delta);
        if delta < 0. {
            let t = &mut c.tangent_part[self.point];
            let old = t.impulse.extract(i);
            let bound = c.limit.extract(i) * impulse;
            if old.norm_squared() > bound * bound {
                let new = old * (bound / old.norm());
                t.impulse.replace(i, new);
                let change = new - old;
                let tangent = vector(c.tangent1, i);
                linear += tangent * change.x + normal.cross(tangent) * change.y;
                for (a, torque) in angular.iter_mut().zip([t.ii_torque_dir1, t.ii_torque_dir2]) {
                    *a += vector(torque[0], i) * change.x + vector(torque[1], i) * change.y;
                }
            }
        }
        for ((id, dv), dw) in ids
            .into_iter()
            .zip([vector(c.im1, i) * linear, -vector(c.im2, i) * linear])
            .zip(angular)
        {
            let mut v = bodies.get_vel(id);
            v.linear += dv;
            v.angular += dw;
            bodies.set_vel(id, v);
        }
    }

    fn response(self, other: Row, chunks: &[Chunk]) -> Real {
        let (a, b) = (&chunks[self.chunk], &chunks[other.chunk]);
        let (na, nb) = (&a.normal_part[self.point], &b.normal_part[other.point]);
        let mut k = 0.;
        for (i, id) in self.ids(a).into_iter().enumerate() {
            if id == u32::MAX {
                continue;
            }
            for (j, rhs) in other.ids(b).into_iter().enumerate() {
                if id != rhs {
                    continue;
                }
                let sign = if i == j { 1. } else { -1. };
                let im = vector([b.im1, b.im2][j], other.lane);
                let angular = vector([na.torque_dir1, na.torque_dir2][i], self.lane);
                let spin = vector([nb.ii_torque_dir1, nb.ii_torque_dir2][j], other.lane);
                k += sign * vector(a.dir1, self.lane).dot(im * vector(b.dir1, other.lane))
                    + angular.dot(spin);
            }
        }
        k
    }
}

struct Support {
    rows: Rows,
    response: Matrix,
}

impl Support {
    fn new(rows: Rows, chunks: &[Chunk]) -> Self {
        let mut response = Matrix::zeros();
        for (i, &a) in rows.iter().enumerate() {
            for (j, &b) in rows[..=i].iter().enumerate() {
                let k = a.response(b, chunks);
                response[(i, j)] = k;
                response[(j, i)] = k;
            }
        }
        Self { rows, response }
    }

    fn solve(&self, chunks: &mut [Chunk], bodies: &SolverBodies) {
        let mut k = self.response;
        let mut speed = Values::zeros();
        let mut impulse = Values::zeros();
        for (i, &row) in self.rows.iter().enumerate() {
            let c = &chunks[row.chunk];
            let n = &c.normal_part[row.point];
            speed[i] = row.velocity(c, bodies);
            impulse[i] = n.impulse.extract(row.lane);
            let compliance = 1. / n.cfm_factor.extract(row.lane) - 1.;
            speed[i] += k[(i, i)] * compliance * impulse[i];
            // 共面的多点支撑可能线性相关。只对增量正则化，保持已收敛的冲量分布。
            k[(i, i)] *= 1. + compliance + 1e-10;
        }
        let next = project(k, speed, impulse, self.rows.len());
        for (&r, &value) in self.rows.iter().zip(next.iter()) {
            r.apply(&mut chunks[r.chunk], bodies, value);
        }
    }
}

// 同一轻体的两侧法向行近乎线性相关，逐行迭代很难传递载荷。局部求解只沿非负冲量的可行方向前进。
fn project(k: Matrix, mut speed: Values, mut impulse: Values, n: usize) -> Values {
    let mut free = [false; MAX_ROWS];
    for i in 0..n {
        free[i] = impulse[i] > 0. || speed[i] < 0.;
    }
    for _ in 0..2 * n {
        let mut a = k;
        let mut b = -speed;
        for (i, &active) in free.iter().enumerate() {
            if !active {
                a.row_mut(i).fill(0.);
                a.column_mut(i).fill(0.);
                a[(i, i)] = 1.;
                b[i] = 0.;
            }
        }
        let Some(factor) = a.cholesky() else { break };
        let step = factor.solve(&b);
        let mut scale = 1.;
        let mut bound = None;
        for i in 0..n {
            if step[i] * scale < -impulse[i] {
                scale = -impulse[i] / step[i];
                bound = Some(i);
            }
        }
        let delta = step * scale;
        speed += k * delta;
        impulse += delta;
        if let Some(i) = bound {
            impulse[i] = 0.;
            free[i] = false;
            continue;
        }
        let next = (0..n)
            .filter(|&i| !free[i] && speed[i] < -1e-12)
            .min_by(|&i, &j| speed[i].total_cmp(&speed[j]));
        let Some(i) = next else { break };
        free[i] = true;
    }
    impulse.map(|x| x.max(0.))
}

struct Load {
    heavy: u32,
    normal: Vector,
    loaded: bool,
    supported: bool,
    rows: Rows,
}

#[derive(Default)]
pub(super) struct Supports(Option<Vec<Support>>);

impl Supports {
    pub(super) fn solve(&mut self, chunks: &mut [Chunk], bodies: &SolverBodies) {
        for block in self.0.get_or_insert_with(|| Self::build(chunks)) {
            block.solve(chunks, bodies);
        }
    }

    fn build(chunks: &[Chunk]) -> Vec<Support> {
        let mut loads = BTreeMap::new();
        for c in chunks {
            for lane in 0..SIMD_WIDTH {
                let im = [c.im1, c.im2].map(|v| vector(v, lane).max_element());
                let light = usize::from(im[1] > im[0]);
                if im[1 - light] <= 0. || im[light] < MASS_RATIO * im[1 - light] {
                    continue;
                }
                let ids = [c.solver_vel1[lane], c.solver_vel2[lane]];
                if ids[light] == u32::MAX {
                    continue;
                }
                let dir = vector(c.dir1, lane) * if light == 0 { 1. } else { -1. };
                loads.entry(ids[light]).or_insert_with(|| Load {
                    heavy: ids[1 - light],
                    normal: dir,
                    loaded: false,
                    supported: false,
                    rows: Rows::new(),
                });
            }
        }
        if loads.is_empty() {
            return Vec::new();
        }
        for (chunk, c) in chunks.iter().enumerate() {
            for lane in 0..SIMD_WIDTH {
                let ids = [c.solver_vel1[lane], c.solver_vel2[lane]];
                for side in 0..2 {
                    let Some(load) = loads.get_mut(&ids[side]) else {
                        continue;
                    };
                    let dir = vector(c.dir1, lane) * if side == 0 { 1. } else { -1. };
                    let loaded = ids[1 - side] == load.heavy;
                    if load.normal.dot(dir) * (if loaded { 1. } else { -1. }) < OPPOSING_COS {
                        continue;
                    }
                    // 未选入局部块的行仍由常规 PGS 求解。为对侧至少保留一整片。
                    let opposite = if loaded { load.supported } else { load.loaded };
                    let capacity = if opposite {
                        MAX_ROWS
                    } else {
                        MAX_ROWS - c.normal_part.len()
                    };
                    for point in 0..c.num_contacts as usize {
                        if c.manifold_contact_id[point][lane] == u8::MAX
                            || load.rows.len() >= capacity
                        {
                            break;
                        }
                        load.rows.push(Row { chunk, lane, point });
                        load.supported |= !loaded;
                        load.loaded |= loaded;
                    }
                }
            }
        }
        loads
            .into_values()
            .filter(|load| load.loaded && load.supported)
            .map(|load| Support::new(load.rows, chunks))
            .collect()
    }
}

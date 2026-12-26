use super::{
    Coupling, DMat3, DVec3, Impulse, Point, SOLVER_DELTA_MPS, apply, continuation::smooth,
    eliminate, project, score,
};

pub(super) struct Path {
    y: Vec<DVec3>,
    epsilon: f64,
    restart: Option<f64>,
    stalled: usize,
}

impl Path {
    pub(super) fn new(points: &[Point], coupling: &Coupling, peak: f64, scale: f64) -> Self {
        // 全部受压仍停滞时，从无接触自由速度重建活动集，避免被旧的正压力锁住。
        if points.iter().all(|p| p.load.dot(p.n) > 0.) {
            let previous: Vec<_> = points.iter().map(|p| p.load).collect();
            let y = points
                .iter()
                .zip(coupling.iter())
                .map(|(p, row)| apply(row, &previous) - p.velocity)
                .collect();
            return Self {
                y,
                epsilon: 0.,
                restart: None,
                stalled: 0,
            };
        }
        let y = points
            .iter()
            .map(|p| p.response * p.load - p.velocity)
            .collect();
        Self {
            y,
            epsilon: peak,
            restart: Some(scale.max(peak)),
            stalled: 0,
        }
    }

    fn assemble(
        &self,
        points: &[Point],
        coupling: &Coupling,
        system: &mut [Vec<f64>],
        diff: &mut [DVec3],
    ) -> f64 {
        let mut d = Vec::with_capacity(points.len());
        for (i, p) in points.iter().enumerate() {
            let (imp, der) = smooth(self.y[i], p.n, self.epsilon);
            d.push(der / p.response);
            diff[i] = imp / p.response - p.load;
        }
        // y=Rj−v，j=P(y)/R。保留投影外的滑动与开离速度，不把它们截回锥边界。
        let n = system.len();
        let mut error = 0.;
        for (i, (p, row)) in points.iter().zip(coupling.iter()).enumerate() {
            let rhs = p.response * (p.load + diff[i]) - (p.velocity + apply(row, diff)) - self.y[i];
            error += rhs.length_squared();
            for k in 0..3 {
                let r = &mut system[3 * i + k];
                r[..3 * row.first].fill(0.);
                r[3 * (row.first + row.blocks.len())..n].fill(0.);
                r[n] = rhs[k];
            }
            for (j, w) in (row.first..).zip(row.blocks) {
                let mut a = *w * d[j];
                if i == j {
                    a += DMat3::IDENTITY - d[i] * p.response;
                }
                for k in 0..3 {
                    system[3 * i + k][3 * j..3 * j + 3].copy_from_slice(&a.row(k).to_array());
                }
            }
        }
        error
    }

    pub(super) fn next(
        &mut self,
        points: &[Point],
        coupling: &Coupling,
        system: &mut [Vec<f64>],
    ) -> Option<(f64, Vec<Impulse>)> {
        if self.stalled >= super::continuation::STALLED_STEPS
            && let Some(scale) = self.restart.take()
        {
            // 局部微滑仍停滞时，按整组压力的速度尺度跨越旧活动集。
            for (y, p) in self.y.iter_mut().zip(points) {
                *y = p.response * p.load - p.velocity;
            }
            self.epsilon = scale;
        }
        self.stalled += 1;
        let mut diff = vec![DVec3::ZERO; points.len()];
        let error = self.assemble(points, coupling, system, &mut diff);
        let step = eliminate(system)?;
        let mut trial = self.y.clone();
        let mut alpha = 1.;
        // 给试算保留跨越摩擦锥分支的有限步长；提交前另验未平滑的原方程。
        let backtracks = if self.epsilon > 0. { 2 } else { 0 };
        for _ in 0..=backtracks {
            for (i, p) in points.iter().enumerate() {
                trial[i] = self.y[i] + alpha * DVec3::from_slice(&step[i * 3..]);
                diff[i] = smooth(trial[i], p.n, self.epsilon).0 / p.response - p.load;
            }
            let mut merit = 0.;
            for (i, (p, row)) in points.iter().zip(coupling.iter()).enumerate() {
                let v = p.velocity + apply(row, &diff);
                merit += (p.response * (p.load + diff[i]) - v - trial[i]).length_squared();
            }
            if merit.sqrt() <= self.epsilon {
                self.stalled = 0;
                self.epsilon *= 0.0625;
                if self.epsilon < SOLVER_DELTA_MPS {
                    self.epsilon = 0.;
                }
                break;
            }
            if merit < error {
                break;
            }
            alpha *= 0.5;
        }
        self.y = trial;
        let mut change = 0_f64;
        let mut merit = 0.;
        let mut next = Vec::with_capacity(points.len());
        for (i, p) in points.iter().enumerate() {
            let impulse = project(self.y[i] / p.response, p.n).0;
            diff[i] = impulse.vector(p.n) - p.load;
            change = change.max(diff[i].length() * p.response);
            merit += p.rhs.length_squared();
            next.push(impulse);
        }
        (score(points, coupling, &next, &diff) < merit && change >= SOLVER_DELTA_MPS)
            .then_some((change, next))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::{Rest, SolverBody};

    #[test]
    fn projected_velocity_jacobian_matches_dense_differences() {
        let bodies = [0., 1., 2., 1., 0.5].map(|inv_mass| SolverBody {
            inv_mass,
            inv_inertia: DMat3::IDENTITY * inv_mass,
            rest: Rest::Unloaded,
        });
        let points = [2, 4, 1, 3].map(|i| Point {
            arms: [(i - 1, DVec3::X, -1.), (i, DVec3::Y, 1.)],
            rows: 1 << i,
            n: DVec3::Z,
            velocity: DVec3::Y,
            load: DVec3::Z,
            response: i as f64,
            rhs: DVec3::ZERO,
            derivative: DMat3::ZERO,
        });
        let mut coupling = Coupling::default();
        coupling.build(&points, &bodies);
        let mut system = vec![vec![f64::NAN; 13]; 12];
        for epsilon in [0.125, 0.] {
            let path = Path {
                y: vec![DVec3::Z, DVec3::NEG_Z, DVec3::ONE, 2. * DVec3::ONE],
                epsilon,
                restart: None,
                stalled: 0,
            };
            path.assemble(&points, &coupling, &mut system, &mut [DVec3::ZERO; 4]);
            for (i, p) in points.iter().enumerate() {
                for (j, q) in points.iter().enumerate() {
                    for (k, axis) in DVec3::AXES.into_iter().enumerate() {
                        let evaluate = |h: f64| {
                            let y = path.y[j] + h * axis;
                            let projected = smooth(y, q.n, epsilon).0;
                            let response = p.coupling(q, &bodies) * (projected / q.response);
                            if i == j {
                                response + y - projected
                            } else {
                                response
                            }
                        };
                        // 零切速处含 t·|t|，中心差分仍有一阶偏差。
                        let slope = |h: f64| (evaluate(h) - evaluate(-h)) / (2. * h);
                        let fd = 2. * slope(5e-6) - slope(1e-5);
                        let actual = DVec3::from_array(std::array::from_fn(|r| {
                            system[3 * i + r][3 * j + k]
                        }));
                        assert!(actual.distance(fd) < 1e-9, "{i} {j} {k}: {actual} vs {fd}");
                    }
                }
            }
        }
    }
}

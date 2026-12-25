use super::{Site, Verdict};
use glam::DVec3;
use isleward_physics::Body;

const MU: f64 = 0.65;
const RESIDUAL: f64 = 1e-11;
const MARGIN: f64 = 1e-7;
const MAX_STEPS: usize = 2048;

#[derive(Debug)]
pub(super) struct Proof {
    pub verdict: Verdict,
    pub margin: f64,
    pub residual: f64,
}

struct Equation {
    q: Vec<DVec3>,
    mix: Vec<f64>,
    rhs: f64,
}

struct System<'a> {
    sites: &'a [Site],
    rows: Vec<Vec<DVec3>>,
    rhs: Vec<f64>,
}

fn dot(a: &[DVec3], b: &[DVec3]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| x.dot(y)).sum()
}

fn add(out: &mut [DVec3], k: f64, v: &[DVec3]) {
    for (y, &x) in out.iter_mut().zip(v) {
        *y += k * x;
    }
}

fn project(f: DVec3, n: DVec3, mu: f64) -> DVec3 {
    let z = f.dot(n);
    let t = f - z * n;
    let r = t.length();
    if r <= mu * z {
        return f;
    }
    if z + mu * r <= 0. {
        return DVec3::ZERO;
    }
    (n + mu * t / r) * ((z + mu * r) / (1. + mu * mu))
}

impl<'a> System<'a> {
    fn new(bodies: &[Body], sites: &'a [Site]) -> Result<Self, &'static str> {
        let moving: Vec<_> = bodies
            .iter()
            .enumerate()
            .filter(|(_, b)| !b.prescribed)
            .collect();
        if !(1..=8).contains(&moving.len()) || sites.len() > 256 {
            return Err("static reference size");
        }
        let mut arm = 0.125_f64;
        for s in sites {
            if s.a >= s.b
                || s.b >= bodies.len()
                || !s.p.is_finite()
                || !s.n.is_finite()
                || (s.n != DVec3::ZERO && !s.n.is_normalized())
            {
                return Err("invalid static site");
            }
            for i in [s.a, s.b] {
                if !bodies[i].prescribed {
                    arm = arm.max(s.p.distance(bodies[i].center()));
                }
            }
        }
        let weight: f64 = moving
            .iter()
            .map(|(_, b)| b.mass.kg * b.gravity.length())
            .sum();
        if !weight.is_finite() || weight <= 0. || !arm.is_finite() {
            return Err("invalid weight or moment scale");
        }
        let mut rows = Vec::new();
        let mut rhs = Vec::new();
        for (i, b) in moving {
            if !b.center().is_finite() || !b.mass.kg.is_finite() || b.mass.kg <= 0. {
                return Err("invalid static mass");
            }
            for axis in DVec3::AXES {
                for torque in [false, true] {
                    rows.push(
                        sites
                            .iter()
                            .map(|s| {
                                let sign = if s.a == i {
                                    -1.
                                } else if s.b == i {
                                    1.
                                } else {
                                    0.
                                };
                                if torque {
                                    sign * axis.cross(s.p - b.center()) / arm
                                } else {
                                    sign * axis
                                }
                            })
                            .collect(),
                    );
                    rhs.push(if torque {
                        0.
                    } else {
                        -axis.dot(b.gravity) * b.mass.kg / weight
                    });
                }
            }
        }
        Ok(Self { sites, rows, rhs })
    }

    fn balance(&self, forces: &[DVec3]) -> Option<Proof> {
        if forces.len() != self.sites.len() || forces.iter().any(|f| !f.is_finite()) {
            return None;
        }
        let mut margin = f64::INFINITY;
        for (s, &f) in self.sites.iter().zip(forces) {
            let pressure = f.dot(s.n);
            margin = margin.min(MU * pressure - (f - pressure * s.n).length());
        }
        let residual = self
            .rows
            .iter()
            .zip(&self.rhs)
            .map(|(r, &b)| (dot(r, forces) - b).abs())
            .fold(0., f64::max);
        (margin >= MARGIN && residual <= RESIDUAL).then_some(Proof {
            verdict: Verdict::Stable,
            margin,
            residual,
        })
    }

    // J v 属于每点摩擦锥的对偶锥时，任意许可接触力的虚功均非负；重力正功即为矛盾。
    fn release(&self, twist: &[f64]) -> Option<Proof> {
        let norm = twist.iter().map(|x| x * x).sum::<f64>().sqrt();
        if !norm.is_finite() || norm == 0. {
            return None;
        }
        let mut velocities = vec![DVec3::ZERO; self.sites.len()];
        let mut power = 0.;
        for ((r, &b), &u) in self.rows.iter().zip(&self.rhs).zip(twist) {
            power -= b * (u / norm);
            add(&mut velocities, u / norm, r);
        }
        let mut residual = 0_f64;
        for (s, v) in self.sites.iter().zip(velocities) {
            let opening = v.dot(s.n);
            let violation = if s.n == DVec3::ZERO {
                v.length()
            } else {
                MU * (v - s.n * opening).length() - opening
            };
            residual = residual.max(violation);
        }
        (power >= MARGIN && residual <= RESIDUAL).then_some(Proof {
            verdict: Verdict::Unstable,
            margin: power,
            residual,
        })
    }

    fn solve(&self, steps: usize) -> Result<Proof, &'static str> {
        let mut basis: Vec<Equation> = Vec::new();
        for (i, row) in self.rows.iter().enumerate() {
            let mut q = row.clone();
            let mut mix = vec![0.; self.rows.len()];
            mix[i] = 1.;
            for _ in 0..2 {
                for e in &basis {
                    let k = dot(&q, &e.q);
                    add(&mut q, -k, &e.q);
                    for (x, y) in mix.iter_mut().zip(&e.mix) {
                        *x -= k * y;
                    }
                }
            }
            let norm = dot(&q, &q).sqrt();
            let rhs = mix.iter().zip(&self.rhs).map(|(x, y)| x * y).sum::<f64>();
            if norm <= 1e-12 {
                if rhs > 0. {
                    for x in &mut mix {
                        *x = -*x;
                    }
                }
                if let Some(proof) = self.release(&mix) {
                    return Ok(proof);
                }
                if rhs.abs() > RESIDUAL {
                    return Err("near neutral support");
                }
                continue;
            }
            if norm < 1e-7 {
                return Err("ill-conditioned support");
            }
            for x in &mut q {
                *x /= norm;
            }
            for x in &mut mix {
                *x /= norm;
            }
            basis.push(Equation {
                q,
                mix,
                rhs: rhs / norm,
            });
        }
        if self.sites.iter().any(|s| s.n == DVec3::ZERO) {
            return Err("ambiguous normal");
        }
        let full_rank = basis.len() == self.rows.len();
        let mut solver = Search::new(self.sites.len());
        let mut dual = Search::new(self.sites.len());
        let scale = basis.iter().map(|e| e.rhs * e.rhs).sum::<f64>();
        if scale < RESIDUAL {
            return Err("degenerate gravity");
        }
        for _ in 0..steps {
            if full_rank {
                solver.reflect(self.sites, MU);
                for e in &basis {
                    let correction = e.rhs - dot(&solver.trial, &e.q);
                    add(&mut solver.trial, correction, &e.q);
                }
                if let Some(proof) = self.balance(&solver.trial) {
                    return Ok(proof);
                }
                solver.advance();
            }

            // Q = U A, d = U b；投影到 Qᵀ y 且 dᵀ y = −1，最后按原逐体方程验算。
            dual.reflect(self.sites, 1. / MU);
            let mut y: Vec<_> = basis.iter().map(|e| dot(&dual.trial, &e.q)).collect();
            let k = (1. + y.iter().zip(&basis).map(|(v, e)| v * e.rhs).sum::<f64>()) / scale;
            dual.trial.fill(DVec3::ZERO);
            let mut twist = vec![0.; self.rows.len()];
            for (v, e) in y.iter_mut().zip(&basis) {
                *v -= k * e.rhs;
                add(&mut dual.trial, *v, &e.q);
                for (u, a) in twist.iter_mut().zip(&e.mix) {
                    *u += *v * a;
                }
            }
            if let Some(proof) = self.release(&twist) {
                return Ok(proof);
            }
            dual.advance();
        }
        Err(if full_rank {
            "critical cone or search exhausted"
        } else {
            "neutral motion"
        })
    }
}

struct Search {
    input: Vec<DVec3>,
    cone: Vec<DVec3>,
    trial: Vec<DVec3>,
}

impl Search {
    fn new(n: usize) -> Self {
        Self {
            input: vec![DVec3::ZERO; n],
            cone: vec![DVec3::ZERO; n],
            trial: vec![DVec3::ZERO; n],
        }
    }

    fn reflect(&mut self, sites: &[Site], mu: f64) {
        for (i, s) in sites.iter().enumerate() {
            let bias = 4. * MARGIN * s.n;
            self.cone[i] = project(self.input[i] - bias, s.n, mu) + bias;
            self.trial[i] = 2. * self.cone[i] - self.input[i];
        }
    }

    fn advance(&mut self) {
        for i in 0..self.input.len() {
            self.input[i] += self.trial[i] - self.cone[i];
        }
    }
}

pub(super) fn certify(bodies: &[Body], sites: &[Site]) -> Result<Proof, &'static str> {
    System::new(bodies, sites)?.solve(MAX_STEPS)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::cube;

    fn support(x: f64, slope: f64) -> ([Body; 2], [Site; 4]) {
        let mut floor = cube(1, 1., -DVec3::Z * 0.5, DVec3::ZERO);
        floor.prescribed = true;
        let mut load = cube(2, 1., DVec3::new(x, 0., 0.5), DVec3::ZERO);
        load.gravity = DVec3::new(slope, 0., -1.);
        let pad = std::array::from_fn(|i| Site {
            a: 0,
            b: 1,
            n: DVec3::Z,
            dims: [2, 2],
            p: DVec3::new(
                if i & 1 == 0 { -0.5 } else { 0.5 },
                if i & 2 == 0 { -0.5 } else { 0.5 },
                0.,
            ),
        });
        ([floor, load], pad)
    }

    #[test]
    fn friction_and_overturning_have_separate_boundaries() {
        for (x, slope, expected) in [
            (0., 0.6, Some(Verdict::Stable)),
            (0., MU, None),
            (0., 0.7, Some(Verdict::Unstable)),
            (0.19, 0.6, Some(Verdict::Stable)),
            (0.2, 0.6, None),
            (0.21, 0.6, Some(Verdict::Unstable)),
            (-0.5, 0., None),
        ] {
            let (b, sites) = support(x, slope);
            let proof = certify(&b, &sites);
            assert_eq!(
                proof.as_ref().ok().map(|p| p.verdict),
                expected,
                "{x} {slope}: {proof:?}"
            );
        }
    }

    #[test]
    fn neutral_axis_is_not_a_certificate_of_rest() {
        let (mut b, sites) = support(0., 0.);
        let line = [sites[0], sites[3]];
        assert!(certify(&b, &line).is_err());
        b[1].pose.translation.x += 0.05;
        assert_eq!(certify(&b, &line).unwrap().verdict, Verdict::Unstable);
        assert_eq!(certify(&b, &[]).unwrap().verdict, Verdict::Unstable);
        assert!(System::new(&b, &sites).unwrap().solve(0).is_err());
    }

    #[test]
    fn reject_false_pressure_moment_friction_and_release() {
        let (b, sites) = support(0., 0.);
        let system = System::new(&b, &sites).unwrap();
        let mut f = [DVec3::Z * 0.25; 4];
        assert!(system.balance(&f).is_some());
        assert!(system.release(&[0., 0., 0., 0., -1., 0.]).is_none());
        f[0].z -= 0.05;
        f[1].z += 0.05;
        assert!(system.balance(&f).is_none());
        f = [DVec3::Z * 0.25; 4];
        f[0].x = 0.17;
        f[1].x = -0.17;
        assert!(system.balance(&f).is_none());
        f = [-0.1, 0.6, 0.6, -0.1].map(|p| p * DVec3::Z);
        assert!(system.balance(&f).is_none());
    }
}

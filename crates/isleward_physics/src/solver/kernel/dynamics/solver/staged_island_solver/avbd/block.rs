use super::{Twist, Vector};
use nalgebra::{SMatrix, SVector};

type Six = SVector<f64, 6>;

fn column(linear: Vector, angular: Vector) -> Six {
    Six::new(
        linear.x, linear.y, linear.z, angular.x, angular.y, angular.z,
    )
}

#[derive(Clone, Copy)]
pub(super) struct Inertia {
    pub mass: f64,
    pub columns: [Vector; 3],
}

pub(super) struct Block {
    lhs: SMatrix<f64, 6, 6>,
    rhs: Six,
}

impl Block {
    pub fn new(inertia: Inertia, free_delta: Twist) -> Self {
        let mut lhs = SMatrix::zeros();
        for i in 0..3 {
            lhs[(i, i)] = inertia.mass;
            for j in 0..3 {
                lhs[(i + 3, j + 3)] = inertia.columns[j][i];
            }
        }
        let rhs = lhs * column(free_delta.linvel, free_delta.angvel);
        Self { lhs, rhs }
    }

    #[inline]
    pub fn add(&mut self, direction: Vector, arm: Vector, impulse: f64, penalty: f64) {
        self.add_jacobian(direction, arm.cross(direction), impulse, penalty);
    }

    #[inline]
    pub fn add_jacobian(&mut self, linear: Vector, angular: Vector, impulse: f64, penalty: f64) {
        let jac = column(linear, angular);
        self.rhs += jac * impulse;
        // Cholesky 只读下三角，保留每个系数原有的乘加顺序。
        for j in 0..6 {
            let weight = penalty * jac[j];
            for i in j..6 {
                self.lhs[(i, j)] += weight * jac[i];
            }
        }
    }

    pub fn solve(self) -> Option<Twist> {
        let x = self.lhs.cholesky()?.solve(&self.rhs);
        let delta = Twist {
            linvel: Vector::new(x[0], x[1], x[2]),
            angvel: Vector::new(x[3], x[4], x[5]),
        };
        delta.is_finite().then_some(delta)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inertia(mass: f64) -> Inertia {
        Inertia {
            mass,
            columns: [
                Vector::new(3., 1., 0.),
                Vector::new(1., 3., 0.),
                Vector::Z * 4.,
            ]
            .map(|c| c * mass),
        }
    }

    #[test]
    fn off_center_contact_matches_the_reduced_mass_solution() {
        let mut b = Block::new(inertia(2.), Twist::zero());
        b.add(Vector::Z, Vector::Y, 5., 20.);
        let x = b.solve().unwrap();
        let impulse = 5. / (1. + 20. * (0.5 + 3. / 16.));
        assert!(x.linvel.abs_diff_eq(Vector::Z * (impulse / 2.), 1e-14));
        assert!(
            x.angvel
                .abs_diff_eq(Vector::new(3., -1., 0.) * (impulse / 16.), 1e-14)
        );
    }

    #[test]
    fn full_rank_force_and_torque_are_scale_independent() {
        let target = Twist {
            linvel: Vector::new(2., -3., 0.7),
            angvel: Vector::new(-1.5, 0.4, 1.),
        };
        for m in [1e-8, 1., 1e9] {
            let mut b = Block::new(inertia(m), target);
            for i in 1..=12 {
                let n = Vector::new((i as f64).sin(), (i as f64).cos(), 0.5).normalize();
                let arm = Vector::new(0.5, 0.1 * i as f64, -0.6);
                let penalty = m * (i * i) as f64;
                b.add(
                    n,
                    arm,
                    penalty * n.dot(target.linvel + target.angvel.cross(arm)),
                    penalty,
                );
            }
            let x = b.solve().unwrap();
            assert!(x.linvel.abs_diff_eq(target.linvel, 1e-12));
            assert!(x.angvel.abs_diff_eq(target.angvel, 1e-12));
        }
    }

    #[test]
    fn rejects_singular_inertia_and_non_finite_steps() {
        assert!(Block::new(inertia(0.), Twist::zero()).solve().is_none());
        let mut b = Block::new(inertia(1.), Twist::zero());
        b.add(Vector::Z, Vector::Y, f64::NAN, 1.);
        assert!(b.solve().is_none());
    }
}

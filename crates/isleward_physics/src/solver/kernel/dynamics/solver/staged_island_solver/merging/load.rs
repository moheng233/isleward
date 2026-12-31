use crate::precision::SUPPORT_IMPULSE_NS;
use crate::solver::kernel::math::{Matrix as DMat3, Vector};

#[derive(Clone, Copy, Default, Debug)]
pub(super) struct Wrench {
    pub linear: Vector,
    pub angular: Vector,
}

#[derive(Debug, PartialEq)]
pub(super) enum Balance {
    Reused,
    Computed,
}

impl Wrench {
    pub fn add(&mut self, arm: Vector, impulse: Vector) {
        self.linear += impulse;
        self.angular += arm.cross(impulse);
    }

    pub fn distribute(
        self,
        normal: Vector,
        friction: f64,
        arms: &[Vector],
        forces: &mut [Vector],
    ) -> Option<Balance> {
        if arms.len() < 3 || arms.len() != forces.len() || self.linear.dot(normal) <= 0. {
            return None;
        }
        let count = arms.len() as f64;
        let center = arms.iter().copied().sum::<Vector>() / count;
        let mut polar = DMat3::ZERO;
        for arm in arms {
            let r = *arm - center;
            polar += DMat3::from_diagonal(Vector::splat(r.length_squared()))
                - DMat3::from_cols(r * r.x, r * r.y, r * r.z);
        }
        let scale = polar.x_axis.x + polar.y_axis.y + polar.z_axis.z;
        if polar.determinant() <= 1e-10 * scale.powi(3) {
            return None;
        }
        if self.balanced(normal, friction, arms, forces) {
            return Some(Balance::Reused);
        }
        // 质心处的合力不产生内力矩，剩余力矩以零合力的点冲量传递。
        let twist = polar.inverse() * (self.angular - center.cross(self.linear));
        for (arm, out) in arms.iter().zip(forces.iter_mut()) {
            *out = self.linear / count + twist.cross(*arm - center);
        }
        self.balanced(normal, friction, arms, forces)
            .then_some(Balance::Computed)
    }

    fn balanced(self, normal: Vector, friction: f64, arms: &[Vector], forces: &[Vector]) -> bool {
        let mut actual = Self::default();
        let mut radius: f64 = 0.;
        for (arm, &f) in arms.iter().zip(forces) {
            let n = f.dot(normal);
            if n <= SUPPORT_IMPULSE_NS || (f - normal * n).length_squared() > (friction * n).powi(2)
            {
                return false;
            }
            actual.add(*arm, f);
            radius = radius.max(arm.length());
        }
        let tolerance = self.linear.length() * f64::EPSILON * 128.;
        (actual.linear - self.linear).length() <= tolerance
            && (actual.angular - self.angular).length() <= tolerance * radius
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: [Vector; 4] = [
        Vector::new(-0.5, -0.5, -0.5),
        Vector::new(0.5, -0.5, -0.5),
        Vector::new(0.5, 0.5, -0.5),
        Vector::new(-0.5, 0.5, -0.5),
    ];

    #[test]
    fn off_center_load_and_torsion_balance_at_the_original_points() {
        let load = Wrench {
            linear: Vector::new(0.2, -0.1, 4.),
            angular: Vector::new(0.25, 0.4, 0.3),
        };
        let mut forces = [Vector::ZERO; 4];
        assert_eq!(
            load.distribute(Vector::Z, 0.65, &BASE, &mut forces),
            Some(Balance::Computed)
        );
        let mut received = Wrench::default();
        for (arm, impulse) in BASE.into_iter().zip(forces) {
            assert!(impulse.z > 0. && impulse.truncate().length() <= impulse.z * 0.65);
            received.add(arm, impulse);
        }
        assert!(received.linear.distance(load.linear) < 1e-14);
        assert!(received.angular.distance(load.angular) < 1e-14);
    }

    #[test]
    fn reuse_depends_on_current_load_arms_and_friction_cone() {
        let load = Wrench {
            linear: 4. * Vector::Z,
            angular: Vector::ZERO,
        };
        let mut out = [1.25, 0.75, 1.25, 0.75].map(|n| Vector::Z * n);
        assert_eq!(
            load.distribute(Vector::Z, 0.65, &BASE, &mut out),
            Some(Balance::Reused)
        );
        assert_eq!(out[0].z, 1.25);
        let moved = BASE.map(|p| p + Vector::X * 0.1);
        assert_eq!(
            load.distribute(Vector::Z, 0.65, &moved, &mut out),
            Some(Balance::Computed)
        );
        let mut slip = [1., -1., 1., -1.].map(|t| Vector::Z + Vector::X * t);
        assert_eq!(
            load.distribute(Vector::Z, 0.65, &BASE, &mut slip),
            Some(Balance::Computed)
        );
        assert_eq!(slip, [Vector::Z; 4]);
        let heavier = Wrench {
            linear: 8. * Vector::Z,
            ..load
        };
        assert_eq!(
            heavier.distribute(Vector::Z, 0.65, &BASE, &mut slip),
            Some(Balance::Computed)
        );
        assert_eq!(slip, [2. * Vector::Z; 4]);
    }

    #[test]
    fn tensile_sliding_tipping_and_line_contacts_require_the_full_solver() {
        let mut out = [Vector::ZERO; 4];
        for (linear, angular) in [
            (-Vector::Z, Vector::ZERO),
            (Vector::Z + 0.66 * Vector::X, -0.33 * Vector::Y),
            (Vector::Z, 0.51 * Vector::Y),
            (Vector::Z, Vector::Z),
        ] {
            assert!(
                Wrench { linear, angular }
                    .distribute(Vector::Z, 0.65, &BASE, &mut out)
                    .is_none()
            );
        }
        let line = [BASE[0], BASE[1], BASE[0], BASE[1]];
        let load = Wrench {
            linear: Vector::Z,
            angular: Vector::ZERO,
        };
        assert!(load.distribute(Vector::Z, 0.65, &line, &mut out).is_none());
    }
}

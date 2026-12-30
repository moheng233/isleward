// Adapted by Isleward from Rapier b0f27467, src/dynamics/integration_parameters.rs (Apache-2.0, see LICENSE-RAPIER).
use crate::solver::kernel::math::Real;
use simba::simd::SimdRealField;

// NOTE: the 2x2 block solver (`block-solver` feature) runs in BOTH passes and solves the COMPLIANT
//       LCP `(K + C, b)`, `C = diag((1/ms_i - 1) k_ii)` — the coupled soft step — so it shares
//       the sequential sweep's fixed points; a rigid-LCP-then-cfm-scale variant left piles micro-jiggling.

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SpringCoefficients<N> {
    pub natural_frequency: N,
    pub damping_ratio: N,
}

impl<N: SimdRealField<Element = Real> + Copy> SpringCoefficients<N> {
    pub fn contact_defaults() -> Self {
        Self {
            natural_frequency: N::splat(30.0),
            damping_ratio: N::splat(10.0),
        }
    }

    pub fn contact_static_defaults() -> Self {
        Self {
            natural_frequency: N::splat(60.0),
            damping_ratio: N::splat(10.0),
        }
    }

    pub fn joint_defaults() -> Self {
        Self {
            natural_frequency: N::splat(1.0e6),
            damping_ratio: N::splat(1.0),
        }
    }

    pub fn angular_frequency(&self) -> N {
        self.natural_frequency * N::simd_two_pi()
    }

    pub fn erp_inv_dt(&self, dt: N) -> N {
        let ang_freq = self.angular_frequency();
        ang_freq / (dt * ang_freq + N::splat(2.0) * self.damping_ratio)
    }

    pub fn erp(&self, dt: N) -> N {
        dt * self.erp_inv_dt(dt)
    }

    pub fn cfm_coeff(&self, dt: N) -> N {
        let one = N::one();
        let erp = self.erp(dt);
        let erp_is_not_zero = erp.simd_ne(N::zero());

        let damped = {
            let inv_erp_minus_one = one / erp - one;

            // let stiffness = 4.0 * damping_ratio * damping_ratio * projected_mass
            //     / (dt * dt * inv_erp_minus_one * inv_erp_minus_one);
            // let damping = 4.0 * damping_ratio * damping_ratio * projected_mass
            //     / (dt * inv_erp_minus_one);
            // let cfm = 1.0 / (dt * dt * stiffness + dt * damping);
            // NOTE: This simplifies to cfm = cfm_coeff / projected_mass:
            inv_erp_minus_one * inv_erp_minus_one
                / ((one + inv_erp_minus_one)
                    * N::splat(4.0)
                    * self.damping_ratio
                    * self.damping_ratio)
        };
        let undamped = {
            // Undamped version if the damping ratio is zero.
            let dt_omega = dt * self.angular_frequency();
            one / (dt_omega * (dt_omega + N::splat(2.0) * self.damping_ratio))
        };

        let damping_is_zero = self.damping_ratio.simd_eq(N::zero());
        let result = undamped.select(damping_is_zero, damped);
        result.select(erp_is_not_zero, N::zero())
    }

    pub fn cfm_factor(&self, dt: N) -> N {
        let one = N::one();
        let cfm_coeff = self.cfm_coeff(dt);

        // We use this coefficient inside the impulse resolution.
        // Surprisingly, several simplifications happen there.
        // Let `m` the projected mass of the constraint.
        // Let `m’` the projected mass that includes CFM: `m’ = 1 / (1 / m + cfm_coeff / m) = m / (1 + cfm_coeff)`
        // We have:
        // new_impulse = old_impulse - m’ (delta_vel - cfm * old_impulse)
        //             = old_impulse - m / (1 + cfm_coeff) * (delta_vel - cfm_coeff / m * old_impulse)
        //             = old_impulse * (1 - cfm_coeff / (1 + cfm_coeff)) - m / (1 + cfm_coeff) * delta_vel
        //             = old_impulse / (1 + cfm_coeff) - m * delta_vel / (1 + cfm_coeff)
        //             = 1 / (1 + cfm_coeff) * (old_impulse - m * delta_vel)
        // So, setting cfm_factor = 1 / (1 + cfm_coeff).
        // We obtain:
        // new_impulse = cfm_factor * (old_impulse - m * delta_vel)
        //
        // The value returned by this function is this cfm_factor that can be used directly
        // in the constraint solver.
        one / (one + cfm_coeff)
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct IntegrationParameters {
    pub dt: Real,

    pub contact_softness: SpringCoefficients<Real>,

    pub static_contact_softness: SpringCoefficients<Real>,

    pub warmstart_coefficient: Real,

    pub length_unit: Real,

    pub normalized_allowed_linear_error: Real,
    pub normalized_max_corrective_velocity: Real,
    pub normalized_prediction_distance: Real,
    pub normalized_contact_retention: Real,
    pub contact_recovery_per_tick: Option<Real>,
    pub normalized_max_linear_velocity: Real,
    pub num_solver_iterations: usize,
    pub num_internal_pgs_iterations: usize,
    pub num_internal_stabilization_iterations: usize,
    pub contact_clustering: bool,
    pub contact_recycling: bool,
    pub normalized_contact_recycle_distance: Real,
    pub friction_in_bias_pass: bool,
    pub warmstart_joints: bool,
}

impl IntegrationParameters {
    #[inline]
    pub fn inv_dt(&self) -> Real {
        if self.dt == 0.0 { 0.0 } else { 1.0 / self.dt }
    }

    pub fn allowed_linear_error(&self) -> Real {
        self.normalized_allowed_linear_error * self.length_unit
    }

    pub fn contact_erp_inv_dt(&self) -> [Real; 2] {
        match self.contact_recovery_per_tick {
            Some(rate) => {
                let fraction = 1. - (1. - rate).powf(self.dt * crate::HZ as Real);
                [fraction * self.inv_dt(); 2]
            }
            None => [
                self.contact_softness.erp_inv_dt(self.dt),
                self.static_contact_softness.erp_inv_dt(self.dt),
            ],
        }
    }

    pub fn max_corrective_velocity(&self) -> Real {
        if self.normalized_max_corrective_velocity != Real::MAX {
            self.normalized_max_corrective_velocity * self.length_unit
        } else {
            Real::MAX
        }
    }

    pub fn prediction_distance(&self) -> Real {
        self.normalized_prediction_distance * self.length_unit
    }

    pub fn max_linear_velocity(&self) -> Real {
        if self.normalized_max_linear_velocity != Real::MAX {
            self.normalized_max_linear_velocity * self.length_unit
        } else {
            Real::MAX
        }
    }

    pub fn contact_recycle_distance(&self) -> Real {
        self.normalized_contact_recycle_distance * self.length_unit
    }
}

impl Default for IntegrationParameters {
    fn default() -> Self {
        Self {
            dt: 1.0 / 60.0,
            contact_softness: SpringCoefficients::contact_defaults(),
            static_contact_softness: SpringCoefficients::contact_static_defaults(),
            warmstart_coefficient: 1.0,
            num_internal_pgs_iterations: 1,
            num_internal_stabilization_iterations: 1,
            num_solver_iterations: 4,
            normalized_allowed_linear_error: 0.005,
            normalized_max_corrective_velocity: 3.0,
            // Four times the linear slop. A larger speculative
            // margin generates contacts earlier, which (together with oriented/one-sided static
            // geometry) keeps fast/piled bodies from tunneling through thin walls.
            normalized_prediction_distance: 0.02,
            normalized_contact_retention: 0.,
            contact_recovery_per_tick: None,
            normalized_max_linear_velocity: 400.0,
            contact_clustering: true,
            contact_recycling: true,
            normalized_contact_recycle_distance: 0.05,
            friction_in_bias_pass: false,
            warmstart_joints: false,
            length_unit: 1.0,
        }
    }
}

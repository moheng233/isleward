// Adapted by Isleward from Rapier b0f27467, src/dynamics/solver/velocity_solver.rs (Apache-2.0, see LICENSE-RAPIER).
use crate::solver::kernel::dynamics::solver::SolverVel;
use crate::solver::kernel::dynamics::solver::solver_body::SolverPose;

use crate::solver::kernel::math::Real;
use crate::solver::kernel::math::{AngVector, Rotation};

#[derive(Copy, Clone)]
pub(crate) struct GyroParams {
    pub principal_inertia: AngVector,
    pub inv_principal_inertia: AngVector,
    pub principal_frame: Rotation,
    pub enabled: bool,
}

impl Default for GyroParams {
    fn default() -> Self {
        Self {
            principal_inertia: AngVector::ZERO,
            inv_principal_inertia: AngVector::ZERO,
            principal_frame: Rotation::IDENTITY,
            enabled: false,
        }
    }
}

pub(crate) struct VelocitySolver {
    pub vels: Vec<SolverVel<Real>>,
    pub poses: Vec<SolverPose<Real>>,
    pub flags: Vec<u8>,
    pub solver_vels_increment: Vec<SolverVel<Real>>,
    pub solver_gyro: Vec<GyroParams>,
}

impl VelocitySolver {
    pub fn new() -> Self {
        Self {
            vels: Vec::new(),
            poses: Vec::new(),
            flags: Vec::new(),
            solver_vels_increment: Vec::new(),
            solver_gyro: Vec::new(),
        }
    }
}

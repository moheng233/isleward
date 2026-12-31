// Adapted by Isleward from Rapier b0f27467, src/dynamics/solver/staged_island_solver/helpers.rs (Apache-2.0, see LICENSE-RAPIER).
use crate::solver::kernel::dynamics::solver::SolverVel;
use crate::solver::kernel::dynamics::solver::VelocitySolver;
use crate::solver::kernel::dynamics::solver::velocity_solver::GyroParams;
use parry3d_f64::math::SIMD_WIDTH;

impl VelocitySolver {
    pub(super) fn init_solver_buffers(&mut self, num_bodies: usize, advance: bool) {
        let aligned_solver_bodies_len = num_bodies.div_ceil(SIMD_WIDTH) * SIMD_WIDTH;
        self.vels
            .resize(aligned_solver_bodies_len, Default::default());
        self.poses
            .resize(aligned_solver_bodies_len, Default::default());
        self.flags.resize(aligned_solver_bodies_len, 0);
        self.vels[num_bodies..].fill(Default::default());
        self.poses[num_bodies..].fill(Default::default());
        self.flags[num_bodies..].fill(0);
        if !advance {
            return;
        }

        self.solver_vels_increment.clear();
        self.solver_vels_increment
            .resize(aligned_solver_bodies_len, SolverVel::zero());

        // Padding slots must remain gyro-disabled.
        self.solver_gyro.clear();
        self.solver_gyro
            .resize(aligned_solver_bodies_len, GyroParams::default());
    }
}

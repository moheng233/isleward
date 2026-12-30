// Adapted by Isleward from Rapier b0f27467, src/dynamics/solver/mod.rs (Apache-2.0, see LICENSE-RAPIER).
use self::velocity_solver::VelocitySolver;

use contact_constraint::*;
pub(crate) use joint_constraint::MotorParameters;
pub use joint_constraint::*;
use solver_body::SolverVel;

mod contact_constraint;
mod interaction_groups;
mod joint_constraint;
pub(crate) mod manifold_store;

mod solver_body;
pub(crate) mod solver_contact_graph;
mod staged_island_solver;
pub(crate) use staged_island_solver::{StagedIslandSolver, SweepProjection};
mod velocity_solver;

// SAFETY: every field of T must admit an all-zero representation.
unsafe fn reset_buffer<T>(buffer: &mut Vec<T>, len: usize) {
    const { assert!(!core::mem::needs_drop::<T>()) }
    buffer.clear();
    buffer.reserve(len);

    unsafe {
        // NOTE: writing zeros is faster than u8::MAX.
        buffer.as_mut_ptr().write_bytes(0, len);
        buffer.set_len(len);
    }
}

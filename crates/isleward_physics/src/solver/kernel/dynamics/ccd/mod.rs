// Adapted by Isleward from Rapier b0f27467, src/dynamics/ccd/mod.rs (Apache-2.0, see LICENSE-RAPIER).
pub use self::ccd_solver::CCDSolver;
pub(crate) use self::sweeps::shape_never_ccd_swept;

mod ccd_solver;
mod sweeps;

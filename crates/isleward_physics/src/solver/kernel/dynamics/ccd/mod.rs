// Adapted by Isleward from Rapier b0f27467, src/dynamics/ccd/mod.rs (Apache-2.0, see LICENSE-RAPIER).
pub use self::ccd_solver::CCDSolver;
pub(crate) use self::sweeps::shape_never_ccd_swept;

pub(crate) mod ccd_solver;
#[cfg(test)]
mod reference;
mod sweeps;

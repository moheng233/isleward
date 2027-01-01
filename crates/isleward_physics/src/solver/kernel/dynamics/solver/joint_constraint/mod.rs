// Adapted by Isleward from Rapier b0f27467, src/dynamics/solver/joint_constraint/mod.rs (Apache-2.0, see LICENSE-RAPIER).
pub(super) use joint_velocity_constraint::JointConstraint;
#[cfg(feature = "avbd")]
pub(super) use joint_velocity_constraint::WritebackId;
pub use joint_velocity_constraint::{JointSolverBody, MotorParameters};

pub(crate) use joint_constraint_builder::JointConstraintBuilder;
pub(crate) use joint_constraint_builder::JointConstraintBuilderSimd;
pub use joint_constraint_helper::{AngularLimitParams, JointConstraintHelper};
pub use joint_constraints_set::JointConstraintsSet;

mod joint_constraint_builder;
mod joint_constraint_helper;
mod joint_constraints_set;
mod joint_velocity_constraint;

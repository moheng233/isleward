// Adapted by Isleward from Rapier b0f27467, src/dynamics/solver/joint_constraint/joint_constraints_set.rs (Apache-2.0, see LICENSE-RAPIER).
use parry3d_f64::math::Real;

use crate::solver::kernel::dynamics::solver::joint_constraint::joint_constraint_builder::JointConstraintBuilder;
use crate::solver::kernel::dynamics::solver::joint_constraint::joint_velocity_constraint::JointConstraint;
use {
    crate::solver::kernel::dynamics::solver::joint_constraint::joint_constraint_builder::JointConstraintBuilderSimd,
    crate::solver::kernel::math::{SIMD_WIDTH, SimdReal},
};

pub struct JointConstraintsSet {
    pub velocity_constraints: Vec<JointConstraint<Real, 1>>,
    pub simd_velocity_constraints: Vec<JointConstraint<SimdReal, SIMD_WIDTH>>,

    pub velocity_constraints_builder: Vec<JointConstraintBuilder>,
    pub simd_velocity_constraints_builder: Vec<JointConstraintBuilderSimd>,
}

impl JointConstraintsSet {
    pub fn new() -> Self {
        Self {
            velocity_constraints: vec![],
            simd_velocity_constraints: vec![],
            velocity_constraints_builder: vec![],
            simd_velocity_constraints_builder: vec![],
        }
    }
}

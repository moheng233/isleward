// Adapted by Isleward from Rapier b0f27467, src/dynamics/solver/contact_constraint/contact_constraints_set.rs (Apache-2.0, see LICENSE-RAPIER).
use crate::solver::kernel::dynamics::solver::contact_constraint::{
    ContactWithCoulombFriction, ContactWithCoulombFrictionBuilder,
};
use crate::solver::kernel::dynamics::solver::interaction_groups::InteractionGroups;
use crate::solver::kernel::dynamics::{ImpulseJoint, JointAxesMask};
use parry3d_f64::math::SimdReal;

// NOTE: the constraints count from contacts is always 1 since the max number of solver contacts
//       matches the max number of contacts per constraint.
pub fn joint_num_constraints(joint: &ImpulseJoint) -> usize {
    joint_data_num_constraints(&joint.data)
}

pub fn joint_data_num_constraints(joint: &crate::solver::kernel::dynamics::GenericJoint) -> usize {
    let locked_axes = joint.locked_axes.bits();
    let motor_axes = joint.motor_axes.bits() & !locked_axes;
    let limit_axes = joint.limit_axes.bits() & !locked_axes;
    let coupled_axes = joint.coupled_axes.bits();

    (motor_axes & !coupled_axes).count_ones() as usize
        + ((motor_axes & coupled_axes) & JointAxesMask::ANG_AXES.bits() != 0) as usize
        + ((motor_axes & coupled_axes) & JointAxesMask::LIN_AXES.bits() != 0) as usize
        + locked_axes.count_ones() as usize
        + (limit_axes & !coupled_axes).count_ones() as usize
        + ((limit_axes & coupled_axes) & JointAxesMask::ANG_AXES.bits() != 0) as usize
        + ((limit_axes & coupled_axes) & JointAxesMask::LIN_AXES.bits() != 0) as usize
}

pub(crate) struct ContactConstraintsSet {
    pub interaction_groups: InteractionGroups,

    pub simd_velocity_coulomb_constraints: Vec<ContactWithCoulombFriction<SimdReal>>,

    pub simd_velocity_coulomb_constraints_builder: Vec<ContactWithCoulombFrictionBuilder>,
}

impl ContactConstraintsSet {
    pub fn new() -> Self {
        Self {
            interaction_groups: InteractionGroups::new(),
            simd_velocity_coulomb_constraints: vec![],
            simd_velocity_coulomb_constraints_builder: vec![],
        }
    }
}

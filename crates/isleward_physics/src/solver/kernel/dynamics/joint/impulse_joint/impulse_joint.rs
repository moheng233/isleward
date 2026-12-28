// Adapted by Isleward from Rapier b0f27467, src/dynamics/joint/impulse_joint/impulse_joint.rs (Apache-2.0, see LICENSE-RAPIER).
use crate::solver::kernel::dynamics::{GenericJoint, ImpulseJointHandle, RigidBodyHandle};
use crate::solver::kernel::math::SpatialVector;

#[derive(Clone, Debug, PartialEq)]
pub struct ImpulseJoint {
    pub(crate) body1: RigidBodyHandle,
    pub(crate) body2: RigidBodyHandle,

    pub data: GenericJoint,

    pub impulses: SpatialVector,

    // A joint needs to know its handle to simplify its removal.
    pub(crate) handle: ImpulseJointHandle,

    pub(crate) solver_body_ids: [u32; 2],

    pub(crate) solver_color: u8,
}

impl ImpulseJoint {
    #[inline]
    pub fn body1(&self) -> RigidBodyHandle {
        self.body1
    }

    #[inline]
    pub fn body2(&self) -> RigidBodyHandle {
        self.body2
    }
}

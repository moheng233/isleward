// Adapted by Isleward from Rapier b0f27467, src/dynamics/joint/impulse_joint/impulse_joint_handle.rs (Apache-2.0, see LICENSE-RAPIER).
use crate::solver::kernel::data::Key;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct ImpulseJointHandle(pub Key);

impl ImpulseJointHandle {
    pub fn invalid() -> Self {
        Self(Key::INVALID)
    }
}

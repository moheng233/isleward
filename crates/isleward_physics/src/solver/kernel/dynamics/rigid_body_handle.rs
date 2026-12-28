// Adapted by Isleward from Rapier b0f27467, src/dynamics/rigid_body_handle.rs (Apache-2.0, see LICENSE-RAPIER).
use crate::solver::kernel::data::Key;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default)]
#[repr(transparent)]
pub struct RigidBodyHandle(pub Key);

impl RigidBodyHandle {
    pub fn into_raw_parts(self) -> (u32, u32) {
        self.0.into_raw_parts()
    }

    pub fn invalid() -> Self {
        Self(Key::INVALID)
    }
}

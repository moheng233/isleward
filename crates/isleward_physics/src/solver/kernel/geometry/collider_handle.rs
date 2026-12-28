// Adapted by Isleward from Rapier b0f27467, src/geometry/collider_handle.rs (Apache-2.0, see LICENSE-RAPIER).
use crate::solver::kernel::data::Key;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default)]
#[repr(transparent)]
pub struct ColliderHandle(pub Key);

impl ColliderHandle {
    pub fn into_raw_parts(self) -> (u32, u32) {
        self.0.into_raw_parts()
    }

    pub fn from_raw_parts(id: u32, generation: u32) -> Self {
        Self(Key::from_raw_parts(id, generation))
    }

    pub fn invalid() -> Self {
        Self(Key::INVALID)
    }
}

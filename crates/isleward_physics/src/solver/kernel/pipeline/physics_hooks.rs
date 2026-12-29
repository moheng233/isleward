// Adapted by Isleward from Rapier b0f27467, src/pipeline/physics_hooks.rs (Apache-2.0, see LICENSE-RAPIER).
use crate::geometry::contact::Exclusion;

pub trait PhysicsHooks: Sync {
    fn exclusion(&self, slots: [usize; 2]) -> Option<Exclusion>;
}

impl PhysicsHooks for () {
    fn exclusion(&self, _: [usize; 2]) -> Option<Exclusion> {
        None
    }
}

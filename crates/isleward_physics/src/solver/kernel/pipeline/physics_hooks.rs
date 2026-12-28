// Adapted by Isleward from Rapier b0f27467, src/pipeline/physics_hooks.rs (Apache-2.0, see LICENSE-RAPIER).
use crate::solver::kernel::geometry::{Contact, SolverContacts};

pub struct ContactModificationContext<'a> {
    pub slots: [usize; 2],
    pub subshapes: [u32; 2],
    pub points: &'a [Contact],
    pub solver_contacts: &'a mut SolverContacts,
}

pub trait PhysicsHooks: Sync {
    fn modify_solver_contacts(&self, context: &mut ContactModificationContext<'_>);
}

impl PhysicsHooks for () {
    fn modify_solver_contacts(&self, _: &mut ContactModificationContext<'_>) {}
}

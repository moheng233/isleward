// Adapted by Isleward from Rapier b0f27467, src/pipeline/event_handler.rs (Apache-2.0, see LICENSE-RAPIER).
use crate::solver::kernel::dynamics::RigidBodySet;
use crate::solver::kernel::geometry::{ColliderSet, CollisionEvent, ContactPair};

use crate::solver::kernel::math::Real;

bitflags::bitflags! {

    #[derive(Copy, Clone, PartialEq, Eq, Debug, Hash)]
    pub struct ActiveEvents: u32 {
        const COLLISION_EVENTS = 0b0001;

        const CONTACT_FORCE_EVENTS = 0b0010;
    }
}

impl Default for ActiveEvents {
    fn default() -> Self {
        ActiveEvents::empty()
    }
}

pub trait EventHandler: Sync {
    fn handle_collision_event(
        &self,
        bodies: &RigidBodySet,
        colliders: &ColliderSet,
        event: CollisionEvent,
        contact_pair: Option<&ContactPair>,
    );

    fn handle_contact_force_event(
        &self,
        dt: Real,
        bodies: &RigidBodySet,
        colliders: &ColliderSet,
        contact_pair: &ContactPair,
        total_force_magnitude: Real,
    );
}

impl EventHandler for () {
    fn handle_collision_event(
        &self,
        _bodies: &RigidBodySet,
        _colliders: &ColliderSet,
        _event: CollisionEvent,
        _contact_pair: Option<&ContactPair>,
    ) {
    }

    fn handle_contact_force_event(
        &self,
        _dt: Real,
        _bodies: &RigidBodySet,
        _colliders: &ColliderSet,
        _contact_pair: &ContactPair,
        _total_force_magnitude: Real,
    ) {
    }
}

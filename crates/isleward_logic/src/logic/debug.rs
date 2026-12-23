use glam::DVec3;
pub use isleward_physics::Collider;
use isleward_physics::broad_phase::LocalTree;

pub use isleward_physics::character::{EYE_HEIGHT, HEIGHT, RADIUS, STEP_HEIGHT};

pub struct BodyView<'a> {
    pub center: DVec3,
    pub mass: f64,
    pub gravity: DVec3,
    pub prescribed: bool,
    pub raw: &'a [Collider],
    pub parts_start: usize,
    local: &'a LocalTree,
}

impl<'a> BodyView<'a> {
    pub(crate) fn new(
        center: DVec3,
        mass: f64,
        gravity: DVec3,
        prescribed: bool,
        raw: &'a [Collider],
        local: &'a LocalTree,
        parts_start: usize,
    ) -> Self {
        Self {
            center,
            mass,
            gravity,
            prescribed,
            raw,
            parts_start,
            local,
        }
    }

    pub fn solved(&self) -> impl Iterator<Item = (&Collider, bool)> {
        self.local.debug_colliders(self.parts_start)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Contact {
    pub first: super::SpatialId,
    pub second: super::SpatialId,
    pub point: DVec3,
    pub normal: DVec3,
    pub normal_impulse: f64,
    pub friction_impulse: DVec3,
    pub penetration: f64,
    pub time: f64,
    pub supporting: bool,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ContactFrame {
    pub tick: u64,
    pub source_tick: u64,
    pub events: Vec<Contact>,
    pub final_contacts: Vec<Contact>,
    pub truncated: bool,
}

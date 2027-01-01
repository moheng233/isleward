use glam::DVec3;
pub use isleward_physics::Collider;
use isleward_physics::{
    TreeBody,
    broad_phase::{Aabb, LocalTree},
};

pub use isleward_physics::character::{EYE_HEIGHT, HEIGHT, RADIUS, STEP_HEIGHT};
pub use isleward_physics::solver::layout::{ConstraintKind, SolverBackend, SolverLayout};

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[repr(u8)]
pub enum Sampling {
    #[default]
    Off,
    Contacts,
    Solver,
}

impl Sampling {
    pub fn contacts(enabled: bool) -> Self {
        if enabled { Self::Contacts } else { Self::Off }
    }

    pub fn enabled(self) -> bool {
        self != Self::Off
    }
}

#[cfg(test)]
thread_local! {
    pub(super) static RAW_REQUESTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub struct BodyState<'a> {
    pub(super) body: &'a TreeBody,
    pub(super) parts_start: usize,
}

impl<'a> BodyState<'a> {
    pub fn center(&self) -> DVec3 {
        self.body.center()
    }

    pub fn mass(&self) -> f64 {
        self.body.mass.kg
    }

    pub fn gravity(&self) -> DVec3 {
        self.body.gravity
    }

    pub fn prescribed(&self) -> bool {
        self.body.prescribed
    }

    pub fn near_raw_bounds(&self, local: DVec3, radius: f64) -> bool {
        let tree = &self.body.colliders;
        let bounds = Aabb {
            min: local,
            max: local,
        }
        .expanded(radius.next_up());
        tree.visit_raw(bounds, |i| {
            let c = tree.raw(i);
            local.distance_squared(local.clamp(c.min, c.max)) <= radius * radius
        })
    }

    pub fn solved(&self) -> impl Iterator<Item = (&Collider, bool)> {
        self.body.colliders.debug_colliders(self.parts_start)
    }

    pub fn with_raw(&self) -> BodyView<'a> {
        #[cfg(test)]
        RAW_REQUESTS.set(RAW_REQUESTS.get() + 1);
        let local = &self.body.colliders;
        BodyView {
            center: self.center(),
            mass: self.mass(),
            gravity: self.gravity(),
            prescribed: self.prescribed(),
            raw: local.export_colliders(),
            parts_start: self.parts_start,
            local,
        }
    }
}

pub struct BodyView<'a> {
    pub center: DVec3,
    pub mass: f64,
    pub gravity: DVec3,
    pub prescribed: bool,
    pub raw: &'a [Collider],
    pub parts_start: usize,
    local: &'a LocalTree,
}

impl BodyView<'_> {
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
    pub layout: Option<SolverLayout<super::SpatialId>>,
    pub truncated: bool,
}

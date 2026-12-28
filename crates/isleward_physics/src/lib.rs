use glam::{DMat3, DQuat, DVec3};
use std::sync::Arc;

pub mod broad_phase;
pub mod character;
pub mod geometry;
mod precision;
pub mod solver;
pub mod topology;
pub mod traction;

pub use solver::{SolveDiagnostic, SolvePhase, SolveStop};

pub const CELL: f64 = 0.125;
pub const HZ: u64 = 60;
pub const DT: f64 = 1.0 / HZ as f64;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    pub translation: DVec3,
    pub rotation: DQuat,
}

impl Pose {
    pub const IDENTITY: Self = Self {
        translation: DVec3::ZERO,
        rotation: DQuat::IDENTITY,
    };

    pub fn point(self, local: DVec3) -> DVec3 {
        self.translation + self.rotation * local
    }

    pub fn local(self, world: DVec3) -> DVec3 {
        self.rotation.conjugate() * (world - self.translation)
    }

    pub fn local_ray(self, origin: DVec3, direction: DVec3) -> (DVec3, DVec3) {
        (self.local(origin), self.rotation.conjugate() * direction)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mass {
    pub kg: f64,
    pub center: DVec3,
    pub inertia: DMat3,
}

impl Default for Mass {
    fn default() -> Self {
        Self {
            kg: 0.,
            center: DVec3::ZERO,
            inertia: DMat3::ZERO,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Hull {
    pub vertices: Box<[DVec3]>,
    pub normals: Box<[DVec3]>,
    pub edges: Box<[(usize, usize)]>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Collider {
    pub min: DVec3,
    pub max: DVec3,
    pub hull: Option<Arc<Hull>>,
}

impl Collider {
    pub fn cuboid(min: DVec3, max: DVec3) -> Self {
        assert!(min.cmplt(max).all() && min.is_finite() && max.is_finite());
        Self {
            min,
            max,
            hull: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Body {
    pub id: u64,
    pub pose: Pose,
    pub linear: DVec3,
    pub angular: DVec3,
    pub mass: Mass,
    pub colliders: Arc<[Collider]>,
    pub prescribed: bool,
    pub sleeping: bool,
    pub gravity: DVec3,
}

impl Body {
    pub fn center(&self) -> DVec3 {
        self.pose.point(self.mass.center)
    }

    pub fn velocity_at(&self, point: DVec3) -> DVec3 {
        self.linear + self.angular.cross(point - self.center())
    }

    fn linear_after_gravity(&self, dt: f64) -> DVec3 {
        if self.prescribed {
            self.linear
        } else {
            self.linear + self.gravity * dt
        }
    }

    fn project(&self, linear: DVec3, t: f64) -> Pose {
        self.project_from(self.pose.translation, linear, t)
    }

    fn project_from(&self, start: DVec3, linear: DVec3, t: f64) -> Pose {
        if self.angular == DVec3::ZERO {
            return Pose {
                translation: start + linear * t,
                ..self.pose
            };
        }
        let center = start + self.pose.rotation * self.mass.center;
        let rotation = (DQuat::from_scaled_axis(self.angular * t) * self.pose.rotation).normalize();
        Pose {
            translation: center + linear * t - rotation * self.mass.center,
            rotation,
        }
    }
}

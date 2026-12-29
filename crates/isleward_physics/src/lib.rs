use glam::{DMat3, DQuat, DVec3};
use std::sync::Arc;

use broad_phase::LocalTree;
use geometry::boundary::Raw;

pub mod broad_phase;
pub mod character;
pub mod geometry;
mod precision;
pub mod solver;
pub mod topology;
pub mod traction;

pub use solver::{SolveDiagnostic, SolvePass, SolvePhase, SolveStop};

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

mod sealed {
    pub trait Geometry {}
    impl Geometry for super::LocalTree {}
    impl Geometry for std::sync::Arc<[super::Collider]> {}
}

pub trait BodyGeometry: sealed::Geometry + Clone + Send + Sync + std::fmt::Debug {
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool;
    fn raw(&self, index: Raw) -> &Collider;
    fn local_tree(&self) -> Option<&LocalTree>;
    fn raw_arc(&self) -> Option<&Arc<[Collider]>>;
    fn same(&self, other: &Self) -> bool;
}

impl BodyGeometry for Arc<[Collider]> {
    fn len(&self) -> usize {
        self.as_ref().len()
    }
    fn is_empty(&self) -> bool {
        self.as_ref().is_empty()
    }
    fn raw(&self, Raw(index): Raw) -> &Collider {
        &self[index]
    }
    fn local_tree(&self) -> Option<&LocalTree> {
        None
    }
    fn raw_arc(&self) -> Option<&Arc<[Collider]>> {
        Some(self)
    }
    fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(self, other)
    }
}

impl BodyGeometry for LocalTree {
    fn len(&self) -> usize {
        self.len()
    }
    fn is_empty(&self) -> bool {
        self.is_empty()
    }
    fn raw(&self, index: Raw) -> &Collider {
        self.raw(index)
    }
    fn local_tree(&self) -> Option<&LocalTree> {
        Some(self)
    }
    fn raw_arc(&self) -> Option<&Arc<[Collider]>> {
        None
    }
    fn same(&self, other: &Self) -> bool {
        self.same(other)
    }
}

pub type Body = BodyOf<Arc<[Collider]>>;
pub type TreeBody = BodyOf<LocalTree>;

#[derive(Clone, Debug)]
pub struct BodyOf<G> {
    pub id: u64,
    pub pose: Pose,
    pub linear: DVec3,
    pub angular: DVec3,
    pub mass: Mass,
    pub colliders: G,
    pub prescribed: bool,
    pub sleeping: bool,
    pub gravity: DVec3,
}

impl<G> BodyOf<G> {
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

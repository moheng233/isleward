use crate::{Body, Collider, Pose, precision::RIGID_CONTACT_M};
use glam::{DMat3, DVec3};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb {
    pub min: DVec3,
    pub max: DVec3,
}

impl From<&Collider> for Aabb {
    fn from(c: &Collider) -> Self {
        Self {
            min: c.min,
            max: c.max,
        }
    }
}

impl Aabb {
    pub fn union(self, other: Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    pub fn expanded(self, margin: f64) -> Self {
        Self {
            min: self.min - margin,
            max: self.max + margin,
        }
    }

    pub fn intersects(self, other: Self) -> bool {
        self.min.cmple(other.max).all() && self.max.cmpge(other.min).all()
    }

    pub fn world(self, pose: Pose) -> Self {
        let center = pose.point(self.center());
        let extent = DMat3::from_quat(pose.rotation).abs() * self.half();
        Self {
            min: center - extent,
            max: center + extent,
        }
        .expanded(self.roundoff(pose, DVec3::ZERO))
    }

    pub(super) fn contains(self, other: Self) -> bool {
        self.min.cmple(other.min).all() && self.max.cmpge(other.max).all()
    }

    pub(super) fn center(self) -> DVec3 {
        (self.min + self.max) * 0.5
    }

    fn half(self) -> DVec3 {
        (self.max - self.min) * 0.5
    }

    pub(super) fn area(self) -> f64 {
        let d = self.max - self.min;
        d.x * d.y + d.y * d.z + d.z * d.x
    }

    pub(crate) fn radius(self, center: DVec3) -> f64 {
        (self.min - center)
            .abs()
            .max((self.max - center).abs())
            .length()
    }

    fn roundoff(self, pose: Pose, delta: DVec3) -> f64 {
        // 大坐标下局部中心与平移可相消，不能只按结果坐标留 ULP。
        let local = self.min.abs().max(self.max.abs());
        let scale = (local + pose.translation.abs() + delta.abs())
            .max_element()
            .max(1.);
        scale * (64. * f64::EPSILON + 4. * (pose.rotation.length_squared() - 1.).abs())
    }
}

#[derive(Clone, Copy)]
pub(super) struct Sweep {
    pose: Pose,
    axes: DMat3,
    center: DVec3,
    delta: DVec3,
    spin: f64,
    dt: f64,
    margin: f64,
}

impl Sweep {
    pub fn prediction(body: &Body, dt: f64) -> Self {
        let mut sweep = Self::new(body, body.linear_after_gravity(dt), dt);
        sweep.spin = body.angular.length();
        sweep
    }

    pub fn new(body: &Body, linear: DVec3, dt: f64) -> Self {
        Self {
            pose: body.pose,
            axes: DMat3::from_quat(body.pose.rotation).abs(),
            center: body.mass.center,
            delta: linear * dt,
            spin: if body.prescribed {
                0.
            } else {
                body.angular.length()
            },
            dt,
            margin: RIGID_CONTACT_M,
        }
    }

    pub fn neighbourhood(body: &Body, margin: f64) -> Self {
        Self {
            margin,
            ..Self::new(body, DVec3::ZERO, 0.)
        }
    }

    pub fn node(&self, bounds: Aabb) -> Aabb {
        let swept = self.leaf(bounds);
        let scale = swept
            .min
            .abs()
            .max(swept.max.abs())
            .max(self.center.abs())
            .max_element();
        swept.expanded(bounds.roundoff(self.pose, self.delta) + scale * 16. * f64::EPSILON)
    }

    pub fn leaf(&self, bounds: Aabb) -> Aabb {
        let center = self.pose.point(bounds.center());
        let speed = if self.spin == 0. {
            0.
        } else {
            self.spin * bounds.radius(self.center)
        };
        let extent = self.axes * bounds.half() + DVec3::splat(self.margin + speed * self.dt);
        let end = center + self.delta;
        Aabb {
            min: center.min(end) - extent,
            max: center.max(end) + extent,
        }
    }
}

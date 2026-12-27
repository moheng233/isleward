use crate::{Body, Collider, Pose, precision::RIGID_CONTACT_M};
use glam::{DMat3, DQuat, DVec3};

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
    turn: DVec3,
    spin: f64,
    dt: f64,
    margin: f64,
}

impl Sweep {
    pub fn prediction(body: &Body, dt: f64) -> Self {
        let mut sweep = Self::new(body, body.linear_after_gravity(dt), dt);
        sweep.spin = body.angular.length();
        sweep.turn = body.angular * dt;
        sweep
    }

    pub fn new(body: &Body, linear: DVec3, dt: f64) -> Self {
        Self {
            pose: body.pose,
            axes: DMat3::from_quat(body.pose.rotation).abs(),
            center: body.mass.center,
            delta: linear * dt,
            turn: if body.prescribed {
                DVec3::ZERO
            } else {
                body.angular * dt
            },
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

    pub fn covers_pose(&self, body: &Body) -> bool {
        self.pose == body.pose && self.margin >= RIGID_CONTACT_M
    }

    pub fn same_neighbourhood(&self, body: &Body, margin: f64) -> bool {
        self.dt == 0. && self.margin == margin && self.pose == body.pose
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

    fn endpoints(&self, local: Aabb, swept: Aabb) -> [Aabb; 2] {
        let slack = local.roundoff(self.pose, self.delta);
        if self.spin == 0. {
            let lo = self.delta.min(DVec3::ZERO);
            let hi = self.delta.max(DVec3::ZERO);
            let b = swept.expanded(slack);
            return [
                Aabb {
                    min: b.min - lo,
                    max: b.max - hi,
                },
                Aabb {
                    min: b.min + hi,
                    max: b.max + lo,
                },
            ];
        }
        let radius = local.radius(self.center);
        // 同一顶点的弧线与端点弦偏差 ≤ r·θ²/8。两端取极值的顶点可以不同。
        let bend = radius * self.turn.length_squared() * 0.125;
        let offset = (DQuat::from_scaled_axis(self.turn) * self.pose.rotation).normalize();
        let end = Pose {
            translation: self.pose.point(self.center) + self.delta - offset * self.center,
            rotation: offset,
        };
        let margin =
            self.margin + bend + slack + 64. * f64::EPSILON * self.center.abs().max_element();
        [
            local.world(self.pose).expanded(margin),
            local.world(end).expanded(margin),
        ]
    }
}

#[derive(Clone, Copy)]
pub(super) enum Window {
    Spatial,
    CoMoving,
    Segment { enter: f64, exit: f64 },
}

impl Window {
    pub fn root(timed: bool, a: &Sweep, b: &Sweep) -> Self {
        if !timed || a.dt == 0. {
            return Self::Spatial;
        }
        if a.spin == 0. && b.spin == 0. && a.delta == b.delta {
            return if a.delta == DVec3::ZERO {
                Self::Spatial
            } else {
                Self::CoMoving
            };
        }
        Self::Segment {
            enter: 0.,
            exit: 1.,
        }
    }

    pub fn intersect(
        self,
        [a, b]: [&Sweep; 2],
        [x, y]: [Aabb; 2],
        [left, right]: [Aabb; 2],
    ) -> Option<Self> {
        let (mut enter, mut exit) = match self {
            Self::Spatial => return Some(self),
            Self::CoMoving => {
                // 同速扫掠将两种方向的有符号间隙都缩小了 |Δx|，恢复后整段恒定。
                let slack = x.roundoff(a.pose, a.delta) + y.roundoff(b.pose, b.delta);
                let gap = (left.min - right.max).max(right.min - left.max) + a.delta.abs();
                return (gap.max_element() <= slack).then_some(self);
            }
            Self::Segment { enter, exit } => (enter, exit),
        };
        let [a0, a1] = a.endpoints(x, left);
        let [b0, b1] = b.endpoints(y, right);
        // 归一到本次扫掠的 [0,1]。六个线性间隙须同时非正；恰好相切也保留。
        for (start, end) in [
            (a0.min - b0.max, a1.min - b1.max),
            (b0.min - a0.max, b1.min - a1.max),
        ] {
            if (start.min(end)).max_element() > 0. {
                return None;
            }
            for k in 0..3 {
                if start[k] > 0. {
                    enter = enter.max((start[k] / (start[k] - end[k])).next_down());
                } else if end[k] > 0. {
                    exit = exit.min((start[k] / (start[k] - end[k])).next_up());
                }
            }
        }
        (enter <= exit).then_some(Self::Segment { enter, exit })
    }
}

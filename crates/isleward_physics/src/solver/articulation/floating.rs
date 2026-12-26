use super::{
    Articulation, Body, DMat3, DQuat, DT, DVec3, Error, Frame, Kinematics, Pose, System,
    dynamics::{Matrix, apply, cholesky, dot, solve},
};
use crate::Mass;

pub(super) struct Carrier {
    pub hull: Mass,
    pub kg: f64,
    pub center: DVec3,
    pub spin: DVec3,
    pub rates: Vec<f64>,
    pub translation: DVec3,
    angular: DVec3,
    pub transport: DVec3,
}

pub(super) struct Metric {
    pub reduced: Matrix,
    inverse: DMat3,
    linear: Vec<DVec3>,
    angular: Vec<DVec3>,
    mass: Mass,
}

fn product(columns: &[DVec3], v: &[f64]) -> DVec3 {
    columns.iter().zip(v).map(|(&x, &w)| x * w).sum()
}

impl Articulation {
    pub(super) fn assembled(&self, hull: Mass, frame: &Frame) -> Mass {
        let mut mass = hull;
        for (i, node) in self.nodes.iter().enumerate() {
            let m = node.joint.link.mass;
            let pose = frame.poses[i + 1];
            let r = DMat3::from_quat(pose.rotation);
            mass = mass.combined(Mass {
                kg: m.kg,
                center: pose.point(m.center),
                inertia: r * m.inertia * r.transpose(),
            });
        }
        mass
    }

    fn metric(&self, hull: Mass, frame: &Frame) -> Metric {
        let mass = self.assembled(hull, frame);
        let inverse = mass.inertia.inverse();
        let mut reduced = self.mass(frame);
        let mut linear = vec![DVec3::ZERO; self.nodes.len()];
        let mut angular = linear.clone();
        for (k, node) in self.nodes.iter().enumerate() {
            let m = node.joint.link.mass;
            let pose = frame.poses[k + 1];
            let p = pose.point(m.center);
            let r = DMat3::from_quat(pose.rotation);
            let inertia = r * m.inertia * r.transpose();
            for &i in &node.path {
                let a = frame.axes[i];
                let j = a.cross(p - frame.pivots[i]) * m.kg;
                linear[i] += j;
                angular[i] += inertia * a + (p - mass.center).cross(j);
            }
        }
        // 消去整组平移和转动的公共未知量。两条不同分支也经同一船体耦合。
        for i in 0..reduced.len() {
            let w = inverse * angular[i];
            for j in 0..=i {
                reduced[i][j] -= linear[i].dot(linear[j]) / mass.kg + w.dot(angular[j]);
                reduced[j][i] = reduced[i][j];
            }
        }
        Metric {
            reduced,
            inverse,
            linear,
            angular,
            mass,
        }
    }
}

impl Metric {
    fn omega(&self, spin: DVec3, rates: &[f64]) -> DVec3 {
        self.inverse * (spin - product(&self.angular, rates))
    }

    fn bias(&self, spin: DVec3) -> Vec<f64> {
        let w = self.inverse * spin;
        self.angular.iter().map(|b| b.dot(w)).collect()
    }

    pub fn phase(self, spin: DVec3, rates: &[f64]) -> (Matrix, Vec<f64>, DVec3, f64) {
        let bias = self.bias(spin);
        let omega = self.omega(spin, rates);
        let energy = 0.5 * spin.dot(self.inverse * spin);
        (self.reduced, bias, omega, energy)
    }

    // 固定轴位，保持各轴广义动量。以首末角速度的中点为转轴，世界角动量和动能同时不变。
    fn transport(
        &self,
        spin: DVec3,
        rates: &[f64],
        dt: f64,
    ) -> Result<(DVec3, DVec3, Vec<f64>), Error> {
        let start = self.omega(spin, rates);
        let mut rotation = start;
        let factor = cholesky(self.reduced.clone())?;
        let kinetic = dot(rates, &apply(&self.reduced, rates)) + spin.dot(self.inverse * spin);
        if !kinetic.is_finite() {
            return Err(Error::Input);
        }
        for _ in 0..64 {
            let end = DMat3::from_quat(DQuat::from_scaled_axis(-rotation * dt)) * spin;
            let delta = solve(&factor, self.bias(spin - end));
            let v: Vec<_> = rates.iter().zip(delta).map(|(x, y)| x + y).collect();
            let next = (start + self.omega(end, &v)) * 0.5;
            if next.distance(rotation) <= 32. * f64::EPSILON * (1. + rotation.length()) {
                let k = dot(&v, &apply(&self.reduced, &v)) + end.dot(self.inverse * end);
                if (k - kinetic).abs() <= 128. * f64::EPSILON * (1. + kinetic) {
                    return Ok((rotation, end, v));
                }
            }
            rotation = next;
        }
        Err(Error::UnsafeStep)
    }
}

impl Carrier {
    // 松散刚体只在冲量发生时改速。扫掠并组不能将其从恒世界角速度切换为船体的陀螺积分。
    pub fn loose(hull: &Body) -> Self {
        let angular = hull.pose.rotation.conjugate() * hull.angular;
        Self {
            hull: hull.mass,
            kg: hull.mass.kg,
            center: hull.mass.center,
            spin: hull.mass.inertia * angular,
            rates: Vec::new(),
            angular,
            translation: DVec3::ZERO,
            transport: angular,
        }
    }

    pub fn new(
        rig: &Articulation,
        hull: &Body,
        frame: &Frame,
        rates: &[f64],
    ) -> Result<Self, Error> {
        Self::during(rig, hull, frame, rates, DT)
    }

    pub fn during(
        rig: &Articulation,
        hull: &Body,
        frame: &Frame,
        rates: &[f64],
        dt: f64,
    ) -> Result<Self, Error> {
        let metric = rig.metric(hull.mass, frame);
        let kg = metric.mass.kg;
        let center = metric.mass.center;
        let angular = hull.pose.rotation.conjugate() * hull.angular;
        let spin = metric.mass.inertia * angular + product(&metric.angular, rates);
        let translation =
            angular.cross(center - hull.mass.center) + product(&metric.linear, rates) / kg;
        let (transport, spin, rates) = metric.transport(spin, rates, dt)?;
        Ok(Self {
            hull: hull.mass,
            kg,
            center,
            spin,
            rates,
            angular,
            translation,
            transport,
        })
    }

    pub fn metric(&self, rig: &Articulation, frame: &Frame) -> Metric {
        rig.metric(self.hull, frame)
    }

    fn origin(&self, center: DVec3, time: f64) -> Pose {
        let rotation = DQuat::from_scaled_axis(self.transport * time);
        Pose {
            rotation,
            translation: self.center - rotation * center,
        }
    }

    pub fn base(&self, rig: &Articulation, frame: &Frame, rates: &[f64]) -> Kinematics {
        self.at(rig, frame, rates, DT)
    }

    pub fn at(&self, rig: &Articulation, frame: &Frame, rates: &[f64], time: f64) -> Kinematics {
        let m = self.metric(rig, frame);
        let pose = self.origin(m.mass.center, time);
        let w = m.omega(self.spin, rates);
        let v = w.cross(self.hull.center - m.mass.center) - product(&m.linear, rates) / self.kg;
        Kinematics {
            pose,
            angular: pose.rotation * w,
            linear: pose.rotation * v,
        }
    }
}

impl System<'_> {
    pub(super) fn origin(&self, frame: &Frame, time: f64) -> Pose {
        let Some(c) = &self.carrier else {
            return Pose::IDENTITY;
        };
        c.origin(self.rig.assembled(c.hull, frame).center, time)
    }

    pub(super) fn members(&self, frame: &Frame, rates: &[f64], end: bool) -> Vec<Kinematics> {
        let mut root = Kinematics {
            pose: Pose::IDENTITY,
            angular: DVec3::ZERO,
            linear: DVec3::ZERO,
        };
        let mut center = DVec3::ZERO;
        if let Some(c) = &self.carrier {
            if end {
                root = c.base(self.rig, frame, rates);
            } else {
                root.linear = -c.translation;
                root.angular = c.angular;
            }
            center = root.pose.point(c.hull.center);
        }
        let r = root.pose.rotation;
        self.rig
            .nodes
            .iter()
            .enumerate()
            .map(|(i, node)| {
                let pose = frame.poses[i + 1];
                let p = pose.point(node.joint.link.mass.center);
                let (v, w) = frame.velocity(&node.path, p, rates);
                Kinematics {
                    pose: Pose {
                        translation: root.pose.point(pose.translation),
                        rotation: (r * pose.rotation).normalize(),
                    },
                    linear: root.linear + root.angular.cross(root.pose.point(p) - center) + r * v,
                    angular: root.angular + r * w,
                }
            })
            .collect()
    }
}

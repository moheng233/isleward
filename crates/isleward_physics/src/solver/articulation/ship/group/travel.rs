use super::{
    DT, DVec3, Error, Events, GroupStep, Motion, Pose, Row, System, Unit, collision, dynamics,
};
use crate::{
    Collider,
    broad_phase::Aabb,
    solver::{
        PENETRATION_M, RIGID_CONTACT_M, SOLVER_DELTA_MPS,
        contact::{Shape, separation},
    },
};

struct Flight<'a> {
    system: System<'a>,
    start: Motion,
    end: Motion,
    support: Vec<Row>,
    base: Pose,
    velocity: DVec3,
    dt: f64,
}

impl<'a> Flight<'a> {
    fn predict(unit: &Unit<'a>, dt: f64) -> Result<Self, Error> {
        let system = unit.system(dt)?;
        let mut start = unit.motion.clone();
        let mut velocity = unit.hull.linear;
        if let Some(c) = &system.carrier {
            start.rates.clone_from(&c.rates);
            velocity += unit.hull.pose.rotation * c.translation;
        }
        let rig = system.rig;
        let f = rig.frame(&start.angles);
        let mut held = rig.rows(
            &start.angles,
            &f,
            &rig.bodies(&f, &start.rates),
            &dynamics::inverse(system.mass(&f))?,
        )?;
        held.retain(|r| r.velocity(&unit.motion.rates).length() <= SOLVER_DELTA_MPS);
        let (dt, end, support) = system.segment(&start, &held, dt)?;
        Ok(Self {
            system,
            start,
            end,
            support,
            base: unit.hull.pose,
            velocity,
            dt,
        })
    }

    fn pose(&self, slot: usize, t: f64) -> Pose {
        let angles: Vec<_> = self
            .start
            .angles
            .iter()
            .zip(&self.end.angles)
            .map(|(a, b)| a + t * (b - a))
            .collect();
        let frame = self.system.rig.frame(&angles);
        let root = self.system.origin(&frame, self.dt * t);
        let pose = frame.poses[slot];
        Pose {
            translation: self.base.point(root.point(pose.translation))
                + self.velocity * (t * self.dt),
            rotation: (self.base.rotation * root.rotation * pose.rotation).normalize(),
        }
    }

    // 每个坐标是若干段转动向量之和。自由根还要减去同一构型下所有质心的质量加权位移。
    fn curvature(&self, slot: usize, shape: Aabb, axis: Option<DVec3>) -> f64 {
        let rig = self.system.rig;
        let root = self
            .system
            .carrier
            .as_ref()
            .map_or(DVec3::ZERO, |c| c.transport * self.dt);
        let local = axis.map(|n| self.base.rotation.conjugate() * n);
        let project = |n: DVec3, w: DVec3| {
            if w == DVec3::ZERO {
                0.
            } else {
                n.cross(w).length() / w.length()
            }
        };
        let arm = |index: usize, b: Aabb| {
            let mut speed = root.length();
            let mut factor = local.map_or(1., |n| project(n, root));
            let mut direction = local;
            let mut previous = DVec3::ZERO;
            let mut bound = 0.;
            if index != 0 {
                for &i in &rig.nodes[index - 1].path {
                    let node = &rig.nodes[i];
                    let mount = node.joint.mount;
                    bound += factor * speed * speed * previous.distance(mount.pivot);
                    let delta = self.end.angles[i] - self.start.angles[i];
                    if let Some(n) = direction {
                        if delta != 0. {
                            factor = if factor * speed == 0. {
                                n.cross(mount.axis).length()
                            } else {
                                1.
                            };
                        }
                        let initial =
                            glam::DQuat::from_axis_angle(mount.axis, -self.start.angles[i]);
                        direction = Some(node.joint.link.rest.rotation.conjugate() * (initial * n));
                    }
                    speed += delta.abs();
                    previous = node.pivot;
                }
            }
            bound + factor * speed * speed * b.radius(previous)
        };
        let mut bound = arm(slot, shape);
        if let Some(c) = &self.system.carrier {
            let point = |p| Aabb { min: p, max: p };
            bound += arm(0, point(c.hull.center)) * c.hull.kg / c.kg;
            for (i, node) in rig.nodes.iter().enumerate() {
                let m = node.joint.link.mass;
                bound += arm(i + 1, point(m.center)) * m.kg / c.kg;
            }
        }
        bound
    }

    fn commit(self, unit: &mut Unit<'a>, time: f64, out: &mut GroupStep) -> Result<(), Error> {
        let mut events = Events::new(unit.commands.len());
        self.system
            .record(&self.start.angles, &self.support, 0., &mut events)?;
        let q = self.base.rotation;
        for (slot, load) in events.loads.into_iter().enumerate() {
            unit.loads[slot] = unit.loads[slot].plus(
                load.rotated(q)
                    .shifted(self.base.translation - unit.reference(time)),
            );
        }
        for mut c in events.contacts {
            c.point = self.base.point(c.point);
            c.normal = q * c.normal;
            c.friction_impulse = q * c.friction_impulse;
            c.time = time;
            out.contacts.push(c);
        }
        for mut l in events.limits {
            l.time = time;
            out.limits.push(l);
        }
        let mut hull = unit.hull.clone();
        hull.pose = self.pose(0, 1.);
        if let Some(c) = &self.system.carrier {
            let f = unit.rig().frame(&self.end.angles);
            let v = c.at(unit.rig(), &f, &self.end.rates, self.dt);
            hull.linear = self.velocity + q * v.linear;
            hull.angular = q * v.angular;
        }
        unit.mechanical(hull);
        unit.motion = self.end;
        Ok(())
    }
}

struct Leaf<'a> {
    moving: &'a Flight<'a>,
    slot: usize,
    collider: &'a Collider,
}

impl Leaf<'_> {
    fn at(&self, t: f64) -> Shape<'_> {
        Shape::new(self.moving.pose(self.slot, t), self.collider)
    }

    fn curvature(&self, n: Option<DVec3>) -> f64 {
        self.moving
            .curvature(self.slot, Aabb::from(self.collider), n)
    }

    fn crossing(&self, other: &Self, until: f64) -> Result<f64, Error> {
        let scale = |x: &Self| {
            x.moving.base.translation.abs().max_element()
                + Aabb::from(x.collider).radius(DVec3::ZERO)
        };
        let tol =
            (32. * f64::EPSILON * (1. + scale(self) + scale(other))).min(PENETRATION_M * 0.25);
        let mut intervals = vec![(0., until)];
        let mut separated = 0.;
        let mut visits = 0;
        while let Some((lo, hi)) = intervals.pop() {
            visits += 1;
            if visits > 16384 {
                return Err(Error::UnsafeStep);
            }
            let (a, b) = (self.at(lo), other.at(lo));
            let (c, d) = (self.at(hi), other.at(hi));
            let start = separation(&a, &b);
            let end = separation(&c, &d);
            if start.gap > 0. {
                separated = lo;
            }
            let safe = |axis| {
                let x = a.gap_on(&b, axis) + tol;
                let y = c.gap_on(&d, axis) + tol;
                x >= 0.
                    && y >= 0.
                    && (x.sqrt() + y.sqrt()).powi(2)
                        >= 0.5
                            * (self.curvature(Some(axis)) + other.curvature(Some(axis)))
                            * (hi - lo).powi(2)
            };
            if safe(start.normal) || safe(end.normal) {
                continue;
            }
            let mid = (lo + hi) * 0.5;
            if end.gap < -tol && start.gap <= tol && (hi - lo) <= f64::EPSILON.sqrt() {
                let mut a = separated;
                let mut b = hi;
                loop {
                    let t = (a + b) * 0.5;
                    if t == a || t == b {
                        return Ok(a);
                    }
                    if separation(&self.at(t), &other.at(t)).gap > 0. {
                        a = t;
                    } else {
                        b = t;
                    }
                }
            }
            if mid == lo || mid == hi {
                return Err(Error::UnsafeStep);
            }
            intervals.push((mid, hi));
            intervals.push((lo, mid));
        }
        Ok(until)
    }
}

fn first(flights: &[Flight<'_>]) -> Result<f64, Error> {
    let mut leaves = Vec::new();
    let mut until = 1.;
    for (i, moving) in flights.iter().enumerate() {
        for slot in 0..=moving.system.rig.nodes.len() {
            let a = moving.pose(slot, 0.);
            let b = moving.pose(slot, 1.);
            for collider in moving.system.rig.tree(slot).colliders().iter() {
                let leaf = Leaf {
                    moving,
                    slot,
                    collider,
                };
                let bounds = Aabb::from(collider);
                let envelope = bounds
                    .world(a)
                    .union(bounds.world(b))
                    .expanded(RIGID_CONTACT_M + leaf.curvature(None) / 8.);
                if !envelope.min.is_finite() || !envelope.max.is_finite() {
                    return Err(Error::UnsafeStep);
                }
                leaves.push((i, envelope, leaf));
            }
        }
    }
    leaves.sort_by(|a, b| a.1.min.x.total_cmp(&b.1.min.x));
    for (index, (i, a, left)) in leaves.iter().enumerate() {
        for (j, b, right) in &leaves[index + 1..] {
            if b.min.x > a.max.x {
                break;
            }
            if i == j || !b.intersects(*a) {
                continue;
            }
            if left.slot == 0
                && right.slot == 0
                && left.moving.system.carrier.is_none()
                && right.moving.system.carrier.is_none()
            {
                continue;
            }
            until = left.crossing(right, until)?;
        }
    }
    Ok(until)
}

pub(super) fn advance(units: &mut [Unit<'_>], out: &mut GroupStep) -> Result<(), Error> {
    let mut time = 0.;
    collision::resolve(units, time, out)?;
    for _ in 0..1024 {
        if time >= DT {
            return Ok(());
        }
        let mut dt = DT - time;
        let mut attempts = 0;
        let flights = loop {
            attempts += 1;
            if attempts > 128 || time + dt <= time {
                return Err(Error::UnsafeStep);
            }
            let flights = units
                .iter()
                .map(|u| Flight::predict(u, dt))
                .collect::<Result<Vec<_>, _>>()?;
            let common = flights.iter().map(|f| f.dt).fold(dt, f64::min);
            if common < dt {
                dt = common;
                continue;
            }
            let t = first(&flights)?;
            if t >= 1. {
                break flights;
            }
            dt = (t * dt).min(dt.next_down());
        };
        for (u, f) in units.iter_mut().zip(flights) {
            f.commit(u, time, out)?;
        }
        time += dt;
        collision::resolve(units, time, out)?;
    }
    Err(Error::UnsafeStep)
}

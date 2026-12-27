use super::{
    Body, DT, DVec3, Error, Events, GroupStep, Motion, Pose, Row, System, Unit, collision, dynamics,
};
use crate::{
    Collider,
    broad_phase::Aabb,
    precision::CONTACT_ARC_M,
    solver::{
        PENETRATION_M, RIGID_CONTACT_M, SOLVER_DELTA_MPS,
        articulation::sweep::{Bend, Segment},
        contact::{self, Plane, Shape, separation},
    },
};

const SUPPORT_FRACTION: f64 = 1. / 1024.;

#[derive(Clone, Copy, Default, PartialEq)]
struct Correction {
    end: DVec3,
    arc: DVec3,
}

impl Correction {
    fn at(self, t: f64) -> DVec3 {
        t * (self.end + (1. - t) * self.arc)
    }

    fn bound(self) -> f64 {
        self.end.length() + 0.25 * self.arc.length()
    }

    fn add(&mut self, delta: Self, weight: f64) {
        self.end += weight * delta.end;
        self.arc += weight * delta.arc;
    }
}

struct Flight<'a> {
    system: System<'a>,
    start: Motion,
    end: Motion,
    bend: Bend,
    support: Vec<Row>,
    base: Pose,
    velocity: DVec3,
    correction: Correction,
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
        let Segment {
            dt,
            end,
            support,
            bend,
        } = system.segment(&start, &held, dt, &unit.motion.rates)?;
        Ok(Self {
            system,
            start,
            end,
            bend,
            support,
            base: unit.hull.pose,
            velocity,
            correction: Correction::default(),
            dt,
        })
    }

    fn pose(&self, slot: usize, t: f64) -> Pose {
        if slot == 0 && self.system.carrier.is_none() {
            return Pose {
                translation: self.base.translation + self.velocity * (t * self.dt),
                rotation: self.base.rotation.normalize(),
            };
        }
        let angles: Vec<_> = self
            .start
            .angles
            .iter()
            .zip(&self.end.angles)
            .enumerate()
            .map(|(i, (a, b))| a + t * (b - a) + t * (1. - t) * self.bend.at(i))
            .collect();
        let frame = self.system.rig.frame(&angles);
        let root = self.system.origin(&frame, self.dt * t);
        let pose = frame.poses[slot];
        Pose {
            translation: self.base.point(root.point(pose.translation))
                + self.velocity * (t * self.dt)
                + self.correction.at(t),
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
            let mut acceleration = 0.;
            let mut factor = local.map_or(1., |n| project(n, root));
            let mut direction = local;
            let mut previous = DVec3::ZERO;
            let mut bound = 0.;
            let mut previous_axis = DVec3::ZERO;
            let mut prefix = (speed, acceleration);
            let mut turn = 0.0_f64;
            let mut curve = 0.0_f64;
            if index != 0 {
                for &i in &rig.nodes[index - 1].path {
                    let node = &rig.nodes[i];
                    let mount = node.joint.mount;
                    bound +=
                        (factor * speed * speed + acceleration) * previous.distance(mount.pivot);
                    let delta = self.end.angles[i] - self.start.angles[i];
                    let bend = self.bend.at(i);
                    if let Some(n) = direction {
                        if delta != 0. || bend != 0. {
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
                    // 相邻平行轴的转角可相加。先合成角行程再取界，避免折叠长链放大弦差。
                    if previous_axis == -mount.axis {
                        turn = -turn;
                        curve = -curve;
                    } else if previous_axis != mount.axis {
                        prefix = (speed, acceleration);
                        turn = 0.;
                        curve = 0.;
                    }
                    turn += delta;
                    curve += bend;
                    speed = prefix.0 + turn.abs() + curve.abs();
                    acceleration = prefix.1 + 2. * curve.abs();
                    previous_axis = node.joint.link.rest.rotation.conjugate() * mount.axis;
                    previous = node.pivot;
                }
            }
            bound + (factor * speed * speed + acceleration) * b.radius(previous)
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
        // 沿外法线只需约束向外的弦差。二次校正在任意子区间的弦差系数恰为 arc。
        bound
            + 2. * axis.map_or_else(
                || self.correction.arc.length(),
                |n| self.correction.arc.dot(n),
            )
    }

    fn commit(&self, unit: &mut Unit<'a>, time: f64, out: &mut GroupStep) -> Result<(), Error> {
        for (slot, swept) in unit.paths.iter_mut().enumerate() {
            if slot == 0 && unit.hull.prescribed {
                continue;
            }
            if let Some(bounds) = self.system.rig.tree(slot).bounds() {
                let segment = bounds
                    .world(self.pose(slot, 0.))
                    .union(bounds.world(self.pose(slot, 1.)))
                    .expanded(RIGID_CONTACT_M + self.curvature(slot, bounds, None) / 8.);
                *swept = Some(swept.map_or(segment, |old| old.union(segment)));
            }
        }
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
        unit.mechanical(self.end_hull(unit));
        unit.motion = self.end.clone();
        Ok(())
    }

    fn end_hull(&self, unit: &Unit<'_>) -> Body {
        let mut hull = unit.hull.clone();
        hull.pose = self.pose(0, 1.);
        if let Some(c) = &self.system.carrier {
            let q = self.base.rotation;
            let f = unit.rig().frame(&self.end.angles);
            let v = c.at(unit.rig(), &f, &self.end.rates, self.dt);
            hull.linear = self.velocity + q * v.linear;
            hull.angular = q * v.angular;
        }
        hull
    }
}

struct Leaf<'a> {
    moving: &'a Flight<'a>,
    slot: usize,
    collider: &'a Collider,
    start: f64,
    span: f64,
}

impl Leaf<'_> {
    fn at(&self, t: f64) -> Shape<'_> {
        Shape::new(
            self.moving.pose(self.slot, self.start + t * self.span),
            self.collider,
        )
    }

    fn sag(&self, other: &Self, axis: DVec3) -> f64 {
        let outward = |leaf: &Self, n| {
            leaf.moving
                .curvature(leaf.slot, Aabb::from(leaf.collider), Some(n))
                * leaf.span.powi(2)
        };
        0.5 * (outward(self, axis) + outward(other, -axis))
    }

    fn chord(&self, lo: f64, hi: f64) -> (DVec3, f64) {
        let a = self.moving.pose(self.slot, self.start + lo * self.span);
        let b = self.moving.pose(self.slot, self.start + hi * self.span);
        let center = (self.collider.min + self.collider.max) * 0.5;
        let radius = (self.collider.max - self.collider.min).length() * 0.5;
        let turn = (b.rotation * a.rotation.conjugate()).xyz().length();
        (b.point(center) - a.point(center), 2. * radius * turn)
    }

    fn roundoff(&self, other: &Self) -> f64 {
        let scale = |x: &Self| {
            x.moving.base.translation.abs().max_element()
                + Aabb::from(x.collider).radius(DVec3::ZERO)
        };
        (32. * f64::EPSILON * (1. + scale(self) + scale(other))).min(PENETRATION_M * 0.25)
    }

    fn velocity(&self, root: &Body, motion: &Motion, p: DVec3) -> DVec3 {
        let v = root.velocity_at(p);
        if self.slot == 0 {
            return v;
        }
        let frame = self.moving.system.rig.frame(&motion.angles);
        let path = &self.moving.system.rig.nodes[self.slot - 1].path;
        v + root.pose.rotation * frame.velocity(path, root.pose.local(p), &motion.rates).0
    }

    fn crossing(&self, other: &Self, until: f64) -> Result<Option<Crossing>, Error> {
        let roundoff = self.roundoff(other);
        // 受压初态已由约束验收。只追踪新增穿入，脱离后恢复零间隙首撞。
        let sample = |t| {
            let a = self.at(t);
            let b = other.at(t);
            let plane = separation(&a, &b);
            (t, a, b, plane)
        };
        let mut left = sample(0.);
        let band = left.1.contact_band(&left.2);
        let mut floor = left.3.gap.min(0.);
        if floor < -PENETRATION_M {
            return Err(Error::Interference);
        }
        let mut pending = vec![sample(until)];
        let mut separated = 0.;
        let mut detached = false;
        let mut visits = 0;
        while let Some(right) = pending.pop() {
            visits += 1;
            let (lo, ref a, ref b, ref start) = left;
            let (hi, ref c, ref d, ref end) = right;
            if start.gap > 0. {
                separated = lo;
                floor = 0.;
                let shift = self
                    .moving
                    .correction
                    .at(lo)
                    .distance(other.moving.correction.at(lo));
                detached |= start.gap > band + shift;
            }
            let tol = (roundoff - floor).min(PENETRATION_M);
            if visits > 16384 {
                return Err(Error::UnsafeStep);
            }
            let safe = |axis| {
                let x = a.gap_on(b, axis) + tol;
                let y = c.gap_on(d, axis) + tol;
                x >= 0.
                    && y >= 0.
                    && (x.sqrt() + y.sqrt()).powi(2) >= self.sag(other, axis) * (hi - lo).powi(2)
            };
            if safe(start.normal) || (end.normal != start.normal && safe(end.normal)) {
                left = right;
                continue;
            }
            // 插值分离轴随接触面转动。对任意顶点对，弦差之外只剩轴差与相对位移的交叉项。
            let margin = 0.5 * (start.normal + end.normal).length() * tol;
            if margin > 0. && start.gap >= -margin && end.gap >= -margin {
                let mut error = self.sag(other, start.normal) * (hi - lo).powi(2);
                if start.normal != end.normal {
                    let (x, rx) = self.chord(lo, hi);
                    let (y, ry) = other.chord(lo, hi);
                    error = error.max(self.sag(other, end.normal) * (hi - lo).powi(2))
                        + (x.distance(y) + rx + ry) * start.normal.distance(end.normal);
                }
                if ((start.gap + margin).sqrt() + (end.gap + margin).sqrt()).powi(2) >= error {
                    left = right;
                    continue;
                }
            }
            let mid = (lo + hi) * 0.5;
            if end.gap < -tol && start.gap <= tol && (hi - lo) <= f64::EPSILON.sqrt() {
                let mut a = separated;
                let mut b = hi;
                loop {
                    if !detached
                        && b < SUPPORT_FRACTION
                        && (self.moving.system.carrier.is_some()
                            || other.moving.system.carrier.is_some())
                    {
                        return Ok(Some(Crossing { time: a, detached }));
                    }
                    let t = (a + b) * 0.5;
                    if t == a || t == b {
                        return Ok(Some(Crossing { time: a, detached }));
                    }
                    if separation(&self.at(t), &other.at(t)).gap > floor {
                        a = t;
                    } else {
                        b = t;
                    }
                }
            }
            if mid == lo || mid == hi {
                return Err(Error::UnsafeStep);
            }
            pending.push(right);
            pending.push(sample(mid));
        }
        Ok(None)
    }
}

struct Crossing {
    time: f64,
    detached: bool,
}

enum Advance {
    Through(f64),
    Halve,
    Adjust(usize, usize, Correction),
}

impl Crossing {
    fn response(
        self,
        left: &Leaf<'_>,
        right: &Leaf<'_>,
        units: &[Unit<'_>],
        [i, j]: [usize; 2],
    ) -> Advance {
        let t = self.time;
        let (a, b) = (left.at(0.), right.at(0.));
        let start = separation(&a, &b);
        let band = a.contact_band(&b);
        let approach = |p| {
            let v = right.velocity(&units[j].hull, &units[j].motion, p)
                - left.velocity(&units[i].hull, &units[i].motion, p);
            -v.dot(start.normal)
        };
        if start.gap > band {
            // 输运的位移误差随时长平方缩放。初速不足以到达的近距首触需重新预测。
            if t < 0.5 && start.gap <= RIGID_CONTACT_M {
                let speed = contact::touching(&a, &b, &start)
                    .iter()
                    .map(|c| approach(c.point))
                    .fold(0., f64::max);
                let linear = start.gap / (speed * left.moving.dt);
                return Advance::Through(linear.clamp(t, t.sqrt()));
            }
            return Advance::Through(t);
        }
        if left.moving.system.carrier.is_none() && right.moving.system.carrier.is_none() {
            return Advance::Through(t);
        }

        let patch = contact::touching(&a, &b, &start);
        let support = |x: &Shape<'_>, y: &Shape<'_>, plane: &Plane| {
            if start.normal.dot(plane.normal) <= 0. {
                return None;
            }
            patch.iter().find_map(|c| {
                if approach(c.point).abs() > SOLVER_DELTA_MPS {
                    return None;
                }
                // 接触片以两侧支撑平面的中点记账，片内各角的实际间隙可能不同。
                let p = a.moved_surface(c.point, start.normal, x);
                let q = b.moved_surface(c.point, -start.normal, y);
                (((q - p).dot(plane.normal) - plane.gap).abs() <= band).then_some((p + q) * 0.5)
            })
        };
        let (c, d) = (left.at(1.), right.at(1.));
        let end = separation(&c, &d);
        let held = support(&c, &d, &end);
        let corrected = left.moving.correction != right.moving.correction;
        if held.is_none() && (self.detached || (!corrected && t >= SUPPORT_FRACTION)) {
            // 若原支点先回到接触面、余程才换棱，整段末态不能用于判定首次回触。
            if self.detached && t < 0.5 {
                let (x, y) = (left.at(t), right.at(t));
                if support(&x, &y, &separation(&x, &y)).is_some() {
                    return Advance::Halve;
                }
            }
            return Advance::Through(t);
        }

        let tol = left.roundoff(right);
        let sag = left.sag(right, start.normal);
        if self.detached && sag > 4. * CONTACT_ARC_M {
            return Advance::Halve;
        }
        if end.normal.dot(start.normal) > 0. && end.gap < -tol && -end.gap <= CONTACT_ARC_M {
            return Advance::Adjust(
                i,
                j,
                Correction {
                    end: -end.gap * end.normal,
                    arc: DVec3::ZERO,
                },
            );
        }
        // 两端已可行时，沿同一支撑法线抵消中段向内的弦差，再扫掠所有碰撞对。
        if c.gap_on(&d, start.normal) < -tol || sag <= 0. {
            return Advance::Halve;
        }
        let mut shift = DVec3::ZERO;
        if let Some(p) = held
            && !corrected
            && end.gap > c.contact_band(&d)
            && end.gap <= RIGID_CONTACT_M
        {
            // 同一支点的末速仍朝内时，弦差可使末态虚离地。只在接触带内消除该漂移。
            let v = |leaf: &Leaf<'_>, unit: &Unit<'_>| {
                leaf.velocity(&leaf.moving.end_hull(unit), &leaf.moving.end, p)
            };
            if (v(right, &units[j]) - v(left, &units[i])).dot(end.normal) < -SOLVER_DELTA_MPS {
                shift = -end.gap * end.normal;
            }
        }
        Advance::Adjust(
            i,
            j,
            Correction {
                end: shift,
                arc: sag * start.normal,
            },
        )
    }
}

fn first(flights: &[Flight<'_>], units: &[Unit<'_>]) -> Result<Advance, Error> {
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
                    start: 0.,
                    span: 1.,
                };
                let bounds = Aabb::from(collider);
                let envelope = bounds
                    .world(a)
                    .union(bounds.world(b))
                    .expanded(RIGID_CONTACT_M + moving.curvature(slot, bounds, None) / 8.);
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
            if let Some(hit) = left.crossing(right, until)? {
                match hit.response(left, right, units, [*i, *j]) {
                    Advance::Through(t) => until = until.min(t),
                    other => return Ok(other),
                }
            }
        }
    }
    Ok(Advance::Through(until))
}

fn constrained(flights: &mut [Flight<'_>], units: &[Unit<'_>]) -> Result<f64, Error> {
    // 受压时，切向速度可行不保证有限转角后的几何可行。只校正质心积分，不能重复施加速度冲量。
    for _ in 0..8 {
        match first(flights, units)? {
            Advance::Through(t) => return Ok(t),
            Advance::Halve => break,
            Advance::Adjust(a, b, shift) => {
                let inverse =
                    |k: usize| flights[k].system.carrier.as_ref().map_or(0., |c| 1. / c.kg);
                let (x, y) = (inverse(a), inverse(b));
                flights[a].correction.add(shift, -x / (x + y));
                flights[b].correction.add(shift, y / (x + y));
                if flights[a].correction.bound() + flights[b].correction.bound() > CONTACT_ARC_M {
                    break;
                }
            }
        }
    }
    Ok(0.5)
}

struct Passage<'a> {
    time: f64,
    flight: Flight<'a>,
    envelope: Option<Aabb>,
    bounds: Vec<(usize, usize, Aabb)>,
}

impl<'a> Passage<'a> {
    fn new(time: f64, flight: Flight<'a>) -> Self {
        let mut bounds = Vec::new();
        let mut envelope = None;
        for slot in 0..=flight.system.rig.nodes.len() {
            let start = flight.pose(slot, 0.);
            let end = flight.pose(slot, 1.);
            for (k, shape) in flight.system.rig.tree(slot).colliders().iter().enumerate() {
                let b = Aabb::from(shape);
                let swept = b
                    .world(start)
                    .union(b.world(end))
                    .expanded(RIGID_CONTACT_M + flight.curvature(slot, b, None) / 8.);
                envelope = Some(envelope.map_or(swept, |a: Aabb| a.union(swept)));
                bounds.push((slot, k, swept));
            }
        }
        Self {
            time,
            flight,
            envelope,
            bounds,
        }
    }

    fn leaf(&self, slot: usize, k: usize, lo: f64, hi: f64) -> Leaf<'_> {
        Leaf {
            moving: &self.flight,
            slot,
            collider: &self.flight.system.rig.tree(slot).colliders()[k],
            start: (lo - self.time) / self.flight.dt,
            span: (hi - lo) / self.flight.dt,
        }
    }

    fn touches(&self, other: &Self) -> bool {
        let lo = self.time.max(other.time);
        let hi = (self.time + self.flight.dt).min(other.time + other.flight.dt);
        let Some((left, right)) = self.envelope.zip(other.envelope) else {
            return false;
        };
        if lo > hi || !left.intersects(right) {
            return false;
        }
        for &(i, k, a) in &self.bounds {
            if !a.intersects(right) {
                continue;
            }
            for &(j, l, b) in &other.bounds {
                if !a.intersects(b) {
                    continue;
                }
                let x = self.leaf(i, k, lo, hi);
                let y = other.leaf(j, l, lo, hi);
                if [0., 1.]
                    .into_iter()
                    .any(|t| separation(&x.at(t), &y.at(t)).gap <= RIGID_CONTACT_M)
                    || !matches!(x.crossing(&y, 1.), Ok(None))
                {
                    return true;
                }
            }
        }
        false
    }
}

fn simulate<'a>(
    units: &mut [Unit<'a>],
    out: &mut GroupStep,
    paths: &mut Vec<Passage<'a>>,
    trace: bool,
) -> Result<(), Error> {
    let mut time = 0.;
    super::launch(units, out)?;
    let mut horizon = DT;
    for _ in 0..1024 {
        if time >= DT {
            return Ok(());
        }
        let mut dt = horizon.min(DT - time);
        let mut slow = false;
        let mut attempts = 0;
        let mut flights: Vec<Flight<'_>> = Vec::with_capacity(units.len());
        loop {
            attempts += 1;
            if attempts > 128 || time + dt <= time {
                return Err(Error::UnsafeStep);
            }
            // 规定根的已验证区间可直接保留。自由根的陀螺输运依赖试算时长，缩短时必须重算。
            for (i, u) in units.iter().enumerate() {
                if let Some(f) = flights.get_mut(i) {
                    if !u.hull.prescribed || f.dt != dt {
                        *f = Flight::predict(u, dt)?;
                    }
                } else {
                    flights.push(Flight::predict(u, dt)?);
                }
            }
            let common = flights.iter().map(|f| f.dt).fold(dt, f64::min);
            if common < dt {
                dt = common;
                continue;
            }
            let t = constrained(&mut flights, units)?;
            if t >= 1. {
                break;
            }
            // 自由根的输运和支撑校正随时长变化。连续两次首触仍在后半段时，二分后重新验算。
            dt = ((if slow { t.min(0.5) } else { t }) * dt).min(dt.next_down());
            slow = t > 0.5;
        }
        for (u, f) in units.iter_mut().zip(flights) {
            f.commit(u, time, out)?;
            if trace && !u.boundary() {
                paths.push(Passage::new(time, f));
            }
        }
        time = if dt == DT - time { DT } else { time + dt };
        let contacts = out.contacts.len();
        collision::resolve(units, time, out)?;
        // 多个支点同时受力后，上一段可能只是两次首触的时间差，须按新速度重新预测余程。
        horizon = match out.contacts.len() - contacts {
            0 => 2. * dt,
            1 => (2. * dt).max((DT * dt).sqrt()),
            _ => DT,
        };
    }
    Err(Error::UnsafeStep)
}

struct Trial<'a> {
    units: Vec<Unit<'a>>,
    paths: Vec<Passage<'a>>,
    events: GroupStep,
}

impl<'a> Trial<'a> {
    fn run(original: &[Unit<'a>], members: &[usize], trace: bool) -> Result<Self, Error> {
        let mut units: Vec<_> = members.iter().map(|&i| original[i].clone()).collect();
        let mut paths = Vec::new();
        let mut events = GroupStep::default();
        simulate(&mut units, &mut events, &mut paths, trace)?;
        Ok(Self {
            units,
            paths,
            events,
        })
    }
}

// 独立机构保持原有积分分段。按已走过的整段轨迹检测交叉，合组后必须重新检查可能新增的第三方接触。
pub(super) fn advance(units: &mut [Unit<'_>], out: &mut GroupStep) -> Result<(), Error> {
    let mut groups: Vec<_> = (0..units.len())
        .filter(|&i| !units[i].boundary())
        .map(|i| vec![i])
        .collect();
    let boundaries: Vec<_> = (0..units.len()).filter(|&i| units[i].boundary()).collect();
    if groups.len() <= 1 {
        return simulate(units, out, &mut Vec::new(), false);
    }
    let trial = |group: &[usize]| {
        let mut all = group.to_vec();
        all.extend(&boundaries);
        all.sort_unstable();
        Trial::run(units, &all, all.len() != units.len())
    };
    let mut trials = groups
        .iter()
        .map(|g| trial(g))
        .collect::<Result<Vec<_>, _>>()?;
    while let Some((a, b)) = (0..trials.len()).find_map(|a| {
        (a + 1..trials.len())
            .find(|&b| {
                trials[a]
                    .paths
                    .iter()
                    .any(|x| trials[b].paths.iter().any(|y| x.touches(y)))
            })
            .map(|b| (a, b))
    }) {
        let appended = groups.remove(b);
        groups[a].extend(appended);
        groups[a].sort_unstable();
        trials.remove(b);
        trials[a] = trial(&groups[a])?;
    }
    for trial in trials {
        out.contacts.extend(trial.events.contacts);
        out.limits.extend(trial.events.limits);
        out.impact_j += trial.events.impact_j;
        for u in trial.units {
            let k = units
                .binary_search_by_key(&u.hull.id, |x| x.hull.id)
                .unwrap();
            if u.boundary() {
                units[k].loads[0] = units[k].loads[0].plus(u.loads[0]);
                units[k].external = units[k].external.plus(u.external);
            } else {
                units[k] = u;
            }
        }
    }
    for k in boundaries {
        units[k].hull.pose.translation += units[k].hull.linear * DT;
    }
    out.contacts.sort_by(|a, b| a.time.total_cmp(&b.time));
    out.limits.sort_by(|a, b| a.time.total_cmp(&b.time));
    Ok(())
}

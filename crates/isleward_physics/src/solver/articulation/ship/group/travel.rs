use super::{
    DT, DVec3, Error, Events, GroupStep, Motion, Pose, Row, System, Unit, collision, dynamics,
};
use crate::{
    Collider,
    broad_phase::Aabb,
    precision::CONTACT_ARC_M,
    solver::{
        PENETRATION_M, RIGID_CONTACT_M, SOLVER_DELTA_MPS,
        articulation::sweep::{Bend, Segment},
        contact::{Shape, separation},
    },
};

struct Flight<'a> {
    system: System<'a>,
    start: Motion,
    end: Motion,
    bend: Bend,
    support: Vec<Row>,
    base: Pose,
    velocity: DVec3,
    correction: DVec3,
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
        } = system.segment(&start, &held, dt)?;
        Ok(Self {
            system,
            start,
            end,
            bend,
            support,
            base: unit.hull.pose,
            velocity,
            correction: DVec3::ZERO,
            dt,
        })
    }

    fn pose(&self, slot: usize, t: f64) -> Pose {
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
                + self.correction * t,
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
            if index != 0 {
                for &i in &rig.nodes[index - 1].path {
                    let node = &rig.nodes[i];
                    let mount = node.joint.mount;
                    bound +=
                        (factor * speed * speed + acceleration) * previous.distance(mount.pivot);
                    let delta = self.end.angles[i] - self.start.angles[i];
                    let bend = self.bend.at(i).abs();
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
                    speed += delta.abs() + bend;
                    acceleration += 2. * bend;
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
        bound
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
        let mut hull = unit.hull.clone();
        hull.pose = self.pose(0, 1.);
        if let Some(c) = &self.system.carrier {
            let f = unit.rig().frame(&self.end.angles);
            let v = c.at(unit.rig(), &f, &self.end.rates, self.dt);
            hull.linear = self.velocity + q * v.linear;
            hull.angular = q * v.angular;
        }
        unit.mechanical(hull);
        unit.motion = self.end.clone();
        Ok(())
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

    fn curvature(&self, n: Option<DVec3>) -> f64 {
        self.moving
            .curvature(self.slot, Aabb::from(self.collider), n)
            * self.span
            * self.span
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

    fn crossing(&self, other: &Self, until: f64) -> Result<Option<Crossing>, Error> {
        let roundoff = self.roundoff(other);
        // 受压初态已由约束验收。只追踪新增穿入，脱离后恢复零间隙首撞。
        let mut floor = separation(&self.at(0.), &other.at(0.)).gap.min(0.);
        if floor < -PENETRATION_M {
            return Err(Error::Interference);
        }
        let mut intervals = vec![(0., until)];
        let mut separated = 0.;
        let mut detached = false;
        let shift = self.moving.correction.distance(other.moving.correction);
        let mut visits = 0;
        while let Some((lo, hi)) = intervals.pop() {
            visits += 1;
            let (a, b) = (self.at(lo), other.at(lo));
            let (c, d) = (self.at(hi), other.at(hi));
            let start = separation(&a, &b);
            let end = separation(&c, &d);
            if start.gap > 0. {
                separated = lo;
                floor = 0.;
                detached |= start.gap > roundoff + lo * shift;
            }
            let tol = (roundoff - floor).min(PENETRATION_M);
            if visits > 16384 {
                return Err(Error::UnsafeStep);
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
            // 插值分离轴随接触面转动。对任意顶点对，弦差之外只剩轴差与相对位移的交叉项。
            let margin = 0.5 * (start.normal + end.normal).length() * tol;
            if margin > 0. && start.gap >= -margin && end.gap >= -margin {
                let (x, rx) = self.chord(lo, hi);
                let (y, ry) = other.chord(lo, hi);
                let bend = |n| self.curvature(Some(n)) + other.curvature(Some(n));
                let error = 0.5 * bend(start.normal).max(bend(end.normal)) * (hi - lo).powi(2)
                    + (x.distance(y) + rx + ry) * start.normal.distance(end.normal);
                if ((start.gap + margin).sqrt() + (end.gap + margin).sqrt()).powi(2) >= error {
                    continue;
                }
            }
            let mid = (lo + hi) * 0.5;
            if end.gap < -tol && start.gap <= tol && (hi - lo) <= f64::EPSILON.sqrt() {
                let mut a = separated;
                let mut b = hi;
                loop {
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
            intervals.push((mid, hi));
            intervals.push((lo, mid));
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
    Adjust(usize, usize, DVec3),
}

fn first(flights: &[Flight<'_>]) -> Result<Advance, Error> {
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
            if let Some(Crossing { time: t, detached }) = left.crossing(right, until)? {
                let corrected = left.moving.correction != right.moving.correction;
                if !detached
                    && (left.moving.system.carrier.is_some()
                        || right.moving.system.carrier.is_some())
                    && (corrected || t < 1. / 1024.)
                {
                    // 盘沿换面可能先穿入再分离，整段终点已分开时先细分，不能沿初始切点反复取零时段。
                    let start = separation(&left.at(0.), &right.at(0.));
                    let end = separation(&left.at(1.), &right.at(1.));
                    if end.normal.dot(start.normal) <= 0.
                        || end.gap >= 0.
                        || -end.gap > CONTACT_ARC_M
                    {
                        return Ok(Advance::Through(t.max(0.5)));
                    }
                    return Ok(Advance::Adjust(*i, *j, -end.gap * end.normal));
                }
                // 校正量依赖时长。缩短后原轨迹上的首触点可能消失，先二分并重算整段。
                if corrected && t < 0.5 {
                    return Ok(Advance::Through(0.5));
                }
                until = t;
            }
        }
    }
    Ok(Advance::Through(until))
}

fn constrained(flights: &mut [Flight<'_>]) -> Result<f64, Error> {
    // 受压时，切向速度可行不保证有限转角后的几何可行。只校正质心积分，不能重复施加速度冲量。
    for _ in 0..8 {
        match first(flights)? {
            Advance::Through(t) => return Ok(t),
            Advance::Adjust(a, b, shift) => {
                let inverse =
                    |k: usize| flights[k].system.carrier.as_ref().map_or(0., |c| 1. / c.kg);
                let (x, y) = (inverse(a), inverse(b));
                flights[a].correction -= shift * (x / (x + y));
                flights[b].correction += shift * (y / (x + y));
                if flights[a].correction.length() + flights[b].correction.length() > CONTACT_ARC_M {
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
    for _ in 0..1024 {
        if time >= DT {
            return Ok(());
        }
        let mut dt = DT - time;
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
            let t = constrained(&mut flights)?;
            if t >= 1. {
                break;
            }
            dt = (t * dt).min(dt.next_down());
        }
        for (u, f) in units.iter_mut().zip(flights) {
            f.commit(u, time, out)?;
            if trace && !u.boundary() {
                paths.push(Passage::new(time, f));
            }
        }
        time += dt;
        collision::resolve(units, time, out)?;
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

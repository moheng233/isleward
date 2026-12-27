use super::{Body, BroadPhase, Constraint, DVec3, RIGID_CONTACT_M, block, seams};
use crate::{
    Pose,
    solver::{Pair, Report, Shape, audit::SleepProjection},
};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

const QUIET_SECONDS: f32 = 0.5;
const LINEAR_THRESHOLD: f64 = 0.05;
const PREDICTION_M: f64 = 0.02;

type Anchor = (u64, DVec3, DVec3);

#[derive(Clone)]
struct Track {
    last: Body,
    previous_pose: Pose,
    extent: f64,
    quiet: f32,
    island: u64,
    asleep: bool,
    supports: Vec<Anchor>,
}

impl Track {
    fn new(b: &Body) -> Self {
        let extent = if b.prescribed {
            0.
        } else {
            b.colliders
                .iter()
                .map(|c| {
                    let center = 0.5 * (c.min + c.max);
                    center.distance(b.mass.center) + 0.5 * c.min.distance(c.max)
                })
                .fold(0., f64::max)
        };
        Self {
            last: b.clone(),
            previous_pose: Pose::IDENTITY,
            extent,
            quiet: 0.,
            island: b.id,
            asleep: false,
            supports: Vec::new(),
        }
    }

    fn observe(&mut self, b: &Body, dt: f64) {
        let old = self.previous_pose;
        self.previous_pose = b.pose;
        let rotation = old.rotation.conjugate() * b.pose.rotation;
        let drift = old.translation.distance(b.pose.translation)
            + 2. * self.extent * rotation.xyz().length();
        let spin_limit = if self.extent > 0. {
            std::f64::consts::FRAC_PI_2
        } else {
            0.5
        };
        if 0.5 * drift < LINEAR_THRESHOLD * dt
            && b.angular.length_squared() < spin_limit * spin_limit
        {
            // 与 rapier3d 默认的单精度计时器保持相同的跨刻边界。
            self.quiet += dt as f32;
        } else {
            self.quiet = 0.;
        }
    }

    fn eligible(&self) -> bool {
        self.quiet >= QUIET_SECONDS
    }

    fn supported_by(&self, anchors: &[Anchor]) -> bool {
        self.supports.len() == anchors.len() && self.supports.iter().all(|p| anchors.contains(p))
    }

    fn wake(&mut self) {
        self.quiet = 0.;
        self.asleep = false;
        self.supports.clear();
    }
}

#[derive(Clone, Default)]
pub(super) struct Activation {
    tracks: Vec<Track>,
    edges: Vec<[u64; 2]>,
    links: Vec<Pair>,
    pub(super) forced: BTreeSet<u64>,
    sleeping: usize,
}

#[derive(Default)]
struct Changes {
    wake: BTreeSet<u64>,
    modified: BTreeSet<u64>,
    recheck_supports: bool,
}

impl Changes {
    fn affected_neighbours(&self, edges: &[[u64; 2]]) -> BTreeSet<u64> {
        // 编辑前的接触边在新宽相里可能已经消失；等待期也必须响应强唤醒。
        let mut neighbours = BTreeSet::new();
        if !self.modified.is_empty() {
            for &[a, b] in edges {
                if self.modified.contains(&a) {
                    neighbours.insert(b);
                }
                if self.modified.contains(&b) {
                    neighbours.insert(a);
                }
            }
        }
        neighbours
    }
}

#[derive(Default)]
struct Floor {
    near: bool,
    anchors: Vec<Anchor>,
}

struct Graph {
    owner: Vec<usize>,
    islands: Vec<Island>,
    floors: Vec<Floor>,
}

#[derive(Default, Clone, Copy)]
struct Island {
    active: bool,
    asleep: bool,
    moving_base: bool,
    wake: bool,
    busy: bool,
    support: Support,
}

impl Island {
    fn can_sleep(self) -> bool {
        !self.busy && !self.wake && !self.moving_base && !self.support.rolling()
    }
}

#[derive(Default, Clone, Copy)]
struct Support {
    near: bool,
    pivot: Option<DVec3>,
    axis: Option<DVec3>,
    spread: bool,
    torque: DVec3,
    weight: f64,
}

impl Support {
    fn include(&mut self, point: DVec3) {
        let arm = point - *self.pivot.get_or_insert(point);
        if let Some(axis) = self.axis {
            self.spread |= arm.cross(axis).length() > RIGID_CONTACT_M;
        } else if arm.length() > RIGID_CONTACT_M {
            self.axis = Some(arm.normalize());
        }
    }

    fn load(&mut self, body: &Body) {
        let force = body.gravity * body.mass.kg;
        self.weight += force.length();
        if let Some(pivot) = self.pivot {
            self.torque += (body.center() - pivot).cross(force);
        }
    }

    fn rolling(&self) -> bool {
        // 基座不能凭空承重，也不能对单支点或同一棱上的支点施加绕轴力矩。
        if !self.near || self.spread || self.weight == 0. {
            return false;
        }
        let moment = match self.axis {
            Some(axis) => self.torque.dot(axis).abs(),
            None => self.torque.length(),
        };
        self.pivot.is_none() || moment > self.weight * RIGID_CONTACT_M
    }
}

impl Activation {
    fn reorder(&mut self, bodies: &[Body], changes: &mut Changes) {
        if self.tracks.len() == bodies.len()
            && self
                .tracks
                .iter()
                .zip(bodies)
                .all(|(s, b)| s.last.id == b.id)
        {
            return;
        }
        let mut old: BTreeMap<_, _> = self.tracks.drain(..).map(|s| (s.last.id, s)).collect();
        self.tracks.extend(
            bodies
                .iter()
                .map(|b| old.remove(&b.id).unwrap_or_else(|| Track::new(b))),
        );
        changes
            .wake
            .extend(old.values().filter(|s| s.asleep).map(|s| s.island));
        changes.modified.extend(old.into_keys());
        changes.recheck_supports = true;
    }

    pub(super) fn begin(
        &mut self,
        broad: &mut BroadPhase,
        bodies: &mut [Body],
        balanced: &mut [bool],
        dt: f64,
        report: &mut Report<'_>,
    ) {
        let forced = std::mem::take(&mut self.forced);
        let Some(mut changes) = self.synchronize(bodies, balanced, &forced) else {
            return;
        };
        let neighbours = changes.affected_neighbours(&self.edges);
        self.edges.clear();
        let reuse_sleeping =
            self.sleeping != 0
                && !changes.recheck_supports
                && changes.wake.is_empty()
                && self.tracks.iter().zip(&*bodies).all(|(s, b)| {
                    s.asleep == b.sleeping && (!s.asleep || s.previous_pose == b.pose)
                });
        self.sleeping = 0;
        if !self.observe(bodies, dt, &neighbours, &forced) {
            return;
        }
        let mut graph = self.contacts(broad, bodies, changes.recheck_supports, reuse_sleeping);
        self.classify(&mut graph, bodies, &mut changes, &forced);
        self.apply(graph, bodies, changes.recheck_supports, dt, report);
    }

    fn synchronize(
        &mut self,
        bodies: &[Body],
        balanced: &mut [bool],
        forced: &BTreeSet<u64>,
    ) -> Option<Changes> {
        let mut changes = Changes::default();
        self.reorder(bodies, &mut changes);
        let mut unchanged = !changes.recheck_supports;
        for (i, (s, b)) in self.tracks.iter_mut().zip(bodies).enumerate() {
            let old = &s.last;
            let forced = forced.contains(&b.id);
            if (forced || old.sleeping && !b.sleeping)
                && let Some(value) = balanced.get_mut(i)
            {
                *value = false;
            }
            let changed = b.prescribed != old.prescribed
                || b.mass != old.mass
                || !Arc::ptr_eq(&b.colliders, &old.colliders);
            let moved = changed || old.pose != b.pose;
            if moved {
                changes.modified.insert(b.id);
            }
            let edited = moved
                || old.gravity != b.gravity
                || old.linear != b.linear
                || old.angular != b.angular
                || old.sleeping != b.sleeping
                || forced;
            changes.recheck_supports |= edited && (b.prescribed || old.prescribed);
            if edited && s.asleep {
                changes.wake.insert(s.island);
            }
            if changed {
                // 同 ID 换形不是新刚体：仍按编辑前的岛唤醒，漂移也从原姿态计算。
                *s = Track {
                    island: s.island,
                    previous_pose: s.previous_pose,
                    ..Track::new(b)
                };
            }
            unchanged &= !edited && (b.prescribed && b.linear == DVec3::ZERO || s.asleep);
            if edited && !b.prescribed {
                s.wake();
            }
        }
        (!unchanged || self.sleeping == 0).then_some(changes)
    }

    fn observe(
        &mut self,
        bodies: &[Body],
        dt: f64,
        neighbours: &BTreeSet<u64>,
        forced: &BTreeSet<u64>,
    ) -> bool {
        let mut check = false;
        for (s, b) in self.tracks.iter_mut().zip(bodies) {
            if b.prescribed {
                continue;
            }
            if !s.asleep {
                if neighbours.contains(&b.id) {
                    s.wake();
                }
                s.observe(b, dt);
            }
            if forced.contains(&b.id) {
                s.wake();
            }
            check |= s.quiet > 0. || b.sleeping;
        }
        check
    }

    fn contacts(
        &mut self,
        broad: &mut BroadPhase,
        bodies: &[Body],
        recheck_supports: bool,
        reuse_sleeping: bool,
    ) -> Graph {
        let mut contacts = Vec::new();
        // 只复用两端一直冻结的动态边。活动体仍查全场，预测接触可在本刻合并并唤醒整岛。
        if reuse_sleeping {
            self.links
                .retain(|p| bodies[p.a].sleeping && bodies[p.b].sleeping);
            self.edges
                .extend(self.links.iter().map(|p| [bodies[p.a].id, bodies[p.b].id]));
        } else {
            self.links.clear();
        }
        let mut floors: Vec<_> = (0..bodies.len()).map(|_| Floor::default()).collect();
        let mut linked = None;
        for (p, left, right) in broad.activation_pairs(bodies, PREDICTION_M, reuse_sleeping) {
            let (a, b) = (&bodies[p.a], &bodies[p.b]);
            let predicted = || {
                let sa = Shape::new(a.pose, &left.colliders()[p.ca]);
                let sb = Shape::new(b.pose, &right.colliders()[p.cb]);
                sa.within_distance(&sb, PREDICTION_M)
            };
            if a.prescribed || b.prescribed {
                let i = if a.prescribed { p.b } else { p.a };
                let track = &self.tracks[i];
                if track.asleep && !recheck_supports || track.quiet == 0. && !bodies[i].sleeping {
                    continue;
                }
                if track.eligible() || bodies[i].sleeping {
                    seams::collect(bodies, p, left, right, None, &mut contacts);
                }
                if linked != Some((p.a, p.b)) && predicted() {
                    floors[i].near = true;
                    linked = Some((p.a, p.b));
                    self.edges.push([a.id, b.id]);
                }
                continue;
            }
            // 预测接触只连接激活岛；力、碰撞时刻和承载仍由真实接触决定。
            if linked == Some((p.a, p.b)) {
                continue;
            }
            let (x, y) = (&self.tracks[p.a], &self.tracks[p.b]);
            if !(x.asleep && y.asleep && x.island == y.island || predicted()) {
                continue;
            }
            linked = Some((p.a, p.b));
            self.edges.push([a.id, b.id]);
            self.links.push(p);
        }
        let owner = block::islands(self.links.iter().copied(), bodies);
        let mut islands = vec![Island::default(); bodies.len()];
        for c in &contacts {
            let p = c.pair;
            let (i, k, n) = if bodies[p.a].prescribed {
                (p.b, p.a, c.normal)
            } else {
                (p.a, p.b, -c.normal)
            };
            let group = &mut islands[owner[i]];
            group.moving_base |= bodies[k].linear != DVec3::ZERO;
            group.support.include(c.point);
            floors[i].anchors.push((bodies[k].id, c.point, n));
        }
        Graph {
            owner,
            islands,
            floors,
        }
    }

    fn classify(
        &self,
        graph: &mut Graph,
        bodies: &[Body],
        changes: &mut Changes,
        forced: &BTreeSet<u64>,
    ) {
        let Graph {
            owner,
            islands,
            floors,
        } = graph;
        for (i, (s, b)) in self.tracks.iter().zip(bodies).enumerate() {
            if b.prescribed {
                continue;
            }
            let group = &mut islands[owner[i]];
            group.support.near |= floors[i].near;
            group.support.load(b);
            if s.asleep && changes.recheck_supports && !s.supported_by(&floors[i].anchors) {
                changes.wake.insert(s.island);
            }
            let cold = b.sleeping
                && !s.asleep
                && s.last.sleeping
                && !forced.contains(&b.id)
                && b.linear == DVec3::ZERO
                && b.angular == DVec3::ZERO
                && (group.support.pivot.is_some() || b.gravity == DVec3::ZERO);
            group.asleep |= s.asleep || cold;
            group.active |= !s.asleep && !cold;
            group.busy |= !s.eligible() && !cold;
        }
        for (i, s) in self.tracks.iter().enumerate() {
            let group = &mut islands[owner[i]];
            group.wake |= changes.wake.contains(&s.island) || group.asleep && group.active;
        }
    }

    fn apply(
        &mut self,
        graph: Graph,
        bodies: &mut [Body],
        recheck_supports: bool,
        dt: f64,
        report: &mut Report<'_>,
    ) {
        let Graph {
            owner,
            islands,
            mut floors,
        } = graph;
        for (i, s) in self.tracks.iter_mut().enumerate() {
            let root = bodies[owner[i]].id;
            let b = &mut bodies[i];
            if b.prescribed {
                continue;
            }
            let group = islands[owner[i]];
            if (group.wake || group.moving_base) && s.asleep {
                s.wake();
                s.observe(b, dt);
            }
            let was_asleep = s.asleep;
            s.asleep = group.can_sleep();
            if s.asleep
                && !b.sleeping
                && let Report::Audit(log) = report
            {
                log.sleep.push(SleepProjection {
                    id: b.id,
                    quiet_seconds: f64::from(s.quiet),
                    linear: b.linear,
                    angular: b.angular,
                });
            }
            b.sleeping = s.asleep;
            if s.asleep {
                self.sleeping += 1;
                s.quiet = QUIET_SECONDS;
                s.island = root;
                if !was_asleep || recheck_supports {
                    s.supports = std::mem::take(&mut floors[i].anchors);
                }
                b.linear = DVec3::ZERO;
                b.angular = DVec3::ZERO;
            }
        }
    }

    pub(super) fn asleep(&self, i: usize) -> bool {
        self.sleeping != 0 && self.tracks[i].asleep
    }

    pub(super) fn wake_contacts(&mut self, rows: &[Constraint], bodies: &mut [Body]) {
        if self.sleeping == 0 {
            return;
        }
        let mut wake = BTreeSet::new();
        for c in rows {
            for (i, k) in [(c.pair.a, c.pair.b), (c.pair.b, c.pair.a)] {
                if self.asleep(i)
                    && !self.asleep(k)
                    && (!bodies[k].prescribed || bodies[k].linear != DVec3::ZERO)
                {
                    wake.insert(self.tracks[i].island);
                }
            }
        }
        if wake.is_empty() {
            return;
        }
        for (s, b) in self.tracks.iter_mut().zip(bodies) {
            if s.asleep && wake.contains(&s.island) {
                s.wake();
                b.sleeping = false;
                self.sleeping -= 1;
            }
        }
    }

    pub(super) fn finish(&mut self, bodies: &[Body]) {
        for (s, b) in self.tracks.iter_mut().zip(bodies) {
            s.last.pose = b.pose;
            s.last.linear = b.linear;
            s.last.angular = b.angular;
            s.last.gravity = b.gravity;
            s.last.sleeping = b.sleeping;
        }
    }
}

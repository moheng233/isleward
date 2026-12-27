use super::{SmallStepConfig, SmallStepStats, rest::Resting, seams};
use crate::broad_phase::Coverage;
use crate::solver::{
    Body, BroadPhase, Collider, Constraint, DVec3, FRICTION, Pair, REPORT_IMPULSE_NS,
    RIGID_CONTACT_M, Shape, contact, separation,
};
use std::{collections::BTreeMap, sync::Arc};

#[derive(Clone)]
struct Anchor {
    local: [DVec3; 2],
    normal_impulse: f64,
    tangent_impulse: DVec3,
}

#[derive(Clone)]
struct Patch {
    normal: DVec3,
    points: Vec<Anchor>,
    touched: bool,
}

#[derive(Clone)]
struct Source {
    id: u64,
    prescribed: bool,
    mass: crate::Mass,
    shape: Arc<[Collider]>,
}

#[derive(Clone)]
struct Bearing {
    local: [DVec3; 2],
    normal: DVec3,
    current: bool,
}

#[derive(Default)]
pub(super) struct Cache {
    sources: Vec<Source>,
    patches: BTreeMap<Pair, Patch>,
    loaded: BTreeMap<Pair, Bearing>,
    axes: Vec<(Pair, DVec3)>,
    coverage: Vec<Coverage>,
    incident: Vec<Vec<usize>>,
    visited: Vec<bool>,
    queue: Vec<usize>,
    duration: f64,
}

impl Cache {
    pub(super) fn history(&self) -> Self {
        Self {
            sources: self.sources.clone(),
            patches: self.patches.clone(),
            loaded: self.loaded.clone(),
            axes: self.axes.clone(),
            duration: self.duration,
            ..Self::default()
        }
    }

    pub(super) fn candidates(&self, bodies: &[Body], dt: f64) -> Option<&[(Pair, DVec3)]> {
        (self.coverage.len() == bodies.len()
            && self
                .coverage
                .iter()
                .zip(bodies)
                .all(|(c, b)| c.covers(b, dt)))
        .then_some(&self.axes)
    }

    pub(super) fn invalidate_sweep(&mut self) {
        self.coverage.clear();
    }

    pub(super) fn advance(&mut self, paths: &[Body], dt: f64) {
        for (c, b) in self.coverage.iter_mut().zip(paths) {
            c.advance(b, dt);
        }
    }

    pub(super) fn recollect(
        &mut self,
        broad: &mut BroadPhase,
        bodies: &[Body],
        active: &mut [bool],
        rows: &mut Vec<Constraint>,
    ) {
        if self.candidates(bodies, 0.).is_none() {
            broad.sync(bodies, 0.);
            super::collect_connected_with(broad, bodies, active, rows, seams::collect);
            return;
        }
        // 改轨只沿实际接触向动态邻居传播，静止地形不联通独立的受力链。
        rows.clear();
        self.visited.clear();
        self.visited.resize(bodies.len(), false);
        self.queue.extend((0..active.len()).filter(|&i| active[i]));
        while let Some(i) = self.queue.pop() {
            self.visited[i] = true;
            for &slot in &self.incident[i] {
                let (p, axis) = self.axes[slot];
                let other = if i == p.a { p.b } else { p.a };
                if self.visited[other] {
                    continue;
                }
                let left = broad.local(p.a).surface();
                let right = broad.local(p.b).surface();
                let x = Shape::new(bodies[p.a].pose, &left.colliders()[p.ca]);
                let y = Shape::new(bodies[p.b].pose, &right.colliders()[p.cb]);
                if x.gap_on(&y, axis) > RIGID_CONTACT_M {
                    continue;
                }
                let before = rows.len();
                seams::collect(bodies, p, left, right, None, rows);
                if before != rows.len() && !active[other] && !bodies[other].prescribed {
                    active[other] = true;
                    self.queue.push(other);
                }
            }
        }
        rows.sort_by_key(|c| c.pair);
        contact::merge_supports(rows, bodies, |i| broad.local(i).surface(), None);
    }

    pub(super) fn empty(&self) -> bool {
        self.patches.is_empty() && self.loaded.is_empty()
    }

    pub(super) fn begin(&mut self, bodies: &[Body], h: f64, rest: &mut Resting) {
        if self.duration != h {
            self.patches.clear();
            self.loaded.clear();
            *rest = Resting::default();
            self.duration = h;
        }
        let valid = |i: usize| {
            let Some(b) = bodies.get(i) else { return false };
            let s = &self.sources[i];
            s.id == b.id
                && s.prescribed == b.prescribed
                && s.mass == b.mass
                && Arc::ptr_eq(&s.shape, &b.colliders)
        };
        self.patches.retain(|p, _| valid(p.a) && valid(p.b));
        self.loaded.retain(|p, _| valid(p.a) && valid(p.b));
        rest.invalidate(valid);
        self.sources.clear();
        self.sources.extend(bodies.iter().map(|b| Source {
            id: b.id,
            prescribed: b.prescribed,
            mass: b.mass,
            shape: b.colliders.clone(),
        }));
    }

    pub(super) fn refresh(
        &mut self,
        cfg: SmallStepConfig,
        bodies: &[Body],
        broad: &mut BroadPhase,
        rows: &mut Vec<Constraint>,
        stats: &mut SmallStepStats,
        rest: &mut Resting,
    ) {
        rows.clear();
        self.loaded
            .retain(|_, old| std::mem::take(&mut old.current));
        self.incident.resize_with(bodies.len(), Vec::new);
        for list in &mut self.incident {
            list.clear();
        }
        let pairs = broad.nearby_pairs(bodies, cfg.prediction_m, self.duration, &mut self.coverage);
        for (slot, p) in pairs.iter().enumerate() {
            for index in [p.a, p.b] {
                if !bodies[index].prescribed {
                    self.incident[index].push(slot);
                }
            }
        }
        self.axes.clear();
        self.axes.extend(pairs.iter().map(|&p| (p, DVec3::ZERO)));
        rest.wake_neighbours(bodies, &self.axes, &self.incident, |p| {
            let a = Shape::new(
                bodies[p.a].pose,
                &broad.local(p.a).surface().colliders()[p.ca],
            );
            let b = Shape::new(
                bodies[p.b].pose,
                &broad.local(p.b).surface().colliders()[p.cb],
            );
            separation(&a, &b).gap <= RIGID_CONTACT_M
        });
        for (pair, axis) in &mut self.axes {
            let p = *pair;
            if rest.fixed[p.a] && rest.fixed[p.b] {
                if let Some(old) = self.patches.get_mut(&p) {
                    *axis = old.normal;
                    old.touched = true;
                }
                if let Some(load) = self.loaded.get_mut(&p) {
                    load.current = true;
                }
                continue;
            }
            let (a, b) = (&bodies[p.a], &bodies[p.b]);
            let left = broad.local(p.a).surface();
            let right = broad.local(p.b).surface();
            let x = Shape::new(a.pose, &left.colliders()[p.ca]);
            let y = Shape::new(b.pose, &right.colliders()[p.cb]);
            if let Some(old) = self.patches.get_mut(&p) {
                let gap = x.gap_on(&y, old.normal);
                if gap > RIGID_CONTACT_M {
                    *axis = old.normal;
                    if gap <= cfg.prediction_m {
                        old.touched = true;
                        if gap > cfg.retention_m {
                            old.points.clear();
                        }
                    }
                    continue;
                }
            }
            let offset = rows.len();
            seams::collect(bodies, p, left, right, Some(self.duration), rows);
            let Some(c) = rows.get(offset) else {
                let plane = separation(&x, &y);
                *axis = plane.normal;
                if plane.gap <= cfg.prediction_m {
                    self.patches.insert(
                        p,
                        Patch {
                            normal: plane.normal,
                            points: Vec::new(),
                            touched: true,
                        },
                    );
                }
                continue;
            };
            *axis = c.normal;
            let patch = self.patches.entry(p).or_insert_with(|| Patch {
                normal: c.normal,
                points: Vec::new(),
                touched: true,
            });
            patch.touched = true;
            if patch.normal.dot(c.normal) < 0.999 {
                patch.points.clear();
            }
            patch.normal = c.normal;
        }
        self.patches
            .retain(|_, patch| std::mem::take(&mut patch.touched));
        contact::merge_supports(
            rows,
            bodies,
            |i| broad.local(i).surface(),
            Some(self.duration),
        );
        for row in rows {
            let p = row.pair;
            let Some(patch) = self.patches.get_mut(&p) else {
                continue;
            };
            let a = &bodies[p.a];
            let b = &bodies[p.b];
            let distance = |anchor: &Anchor| {
                a.pose
                    .point(anchor.local[0])
                    .distance_squared(row.point)
                    .max(b.pose.point(anchor.local[1]).distance_squared(row.point))
            };
            let nearest = patch
                .points
                .iter()
                .enumerate()
                .map(|(i, anchor)| (i, distance(anchor)))
                .filter(|&(_, d)| d <= cfg.retention_m.powi(2))
                .min_by(|x, y| x.1.total_cmp(&y.1));
            let Some((i, _)) = nearest else { continue };
            stats.cached_rows += 1;
            let guess = patch.points.swap_remove(i);
            if !cfg.warm_start || guess.normal_impulse <= REPORT_IMPULSE_NS {
                continue;
            }
            row.j = guess.normal_impulse;
            row.friction = guess
                .tangent_impulse
                .reject_from_normalized(row.normal)
                .clamp_length_max(FRICTION * row.j);
        }
    }

    pub(super) fn record(&mut self, rows: &[Constraint], bodies: &[Body]) {
        for patch in rows.chunk_by(|a, b| a.pair == b.pair) {
            let Some(c) = patch.iter().find(|c| c.j > REPORT_IMPULSE_NS) else {
                continue;
            };
            let p = c.pair;
            self.loaded.insert(
                p,
                Bearing {
                    local: [
                        bodies[p.a].pose.local(c.point),
                        bodies[p.b].pose.local(c.point),
                    ],
                    normal: c.normal,
                    current: true,
                },
            );
        }
    }

    pub(super) fn loaded_normal(
        &self,
        p: Pair,
        a: &Body,
        b: &Body,
        retention: f64,
    ) -> Option<DVec3> {
        let x = self.loaded.get(&p)?;
        let d = a
            .pose
            .point(x.local[0])
            .distance_squared(b.pose.point(x.local[1]));
        (d <= retention * retention).then_some(x.normal)
    }

    pub(super) fn touched(&self, p: Pair) -> bool {
        self.loaded.get(&p).is_some_and(|x| x.current)
    }

    pub(super) fn store(&mut self, rows: &[Constraint], bodies: &[Body]) {
        for group in rows.chunk_by(|x, y| x.pair == y.pair) {
            let p = group[0].pair;
            let Some(patch) = self.patches.get_mut(&p) else {
                continue;
            };
            patch.points.clear();
            patch.points.extend(group.iter().map(|r| Anchor {
                local: [
                    bodies[p.a].pose.local(r.point),
                    bodies[p.b].pose.local(r.point),
                ],
                normal_impulse: r.j,
                tangent_impulse: r.friction,
            }));
        }
    }
}

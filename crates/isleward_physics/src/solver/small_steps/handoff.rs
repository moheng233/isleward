use super::{
    Body, BroadPhase, DVec3, Events, PENETRATION_M, SOLVER_ITERATIONS, SmallSteps, SolverBody,
    block, collect_connected_with, seams,
};
use std::{collections::BTreeMap, sync::Arc};

fn guard_corners(
    rows: &mut Vec<crate::solver::Constraint>,
    broad: &BroadPhase,
    bodies: &[Body],
    pair: crate::solver::Pair,
    limit: f64,
) {
    use crate::solver::{Constraint, Shape, contact::face_gaps};
    let Some(&row) = rows.iter().find(|r| {
        let p = r.pair;
        p == pair || (p.b, p.a, p.cb, p.ca) == (pair.a, pair.b, pair.ca, pair.cb)
    }) else {
        return;
    };
    let p = row.pair;
    let left = broad.local(p.a).surface();
    let right = broad.local(p.b).surface();
    let a = Shape::new(bodies[p.a].pose, &left.colliders()[p.ca]);
    let b = Shape::new(bodies[p.b].pose, &right.colliders()[p.cb]);
    // 转动修正可能压入原本离面的角。负深度只约束试算位姿，不参与接触冲量。
    for gap in face_gaps(&a, &b, row.normal, limit) {
        if (-limit..0.).contains(&gap.depth) {
            let guard = Constraint {
                point: gap.point,
                depth: gap.depth,
                ..row
            };
            if !guard.internal(bodies, left, right) {
                rows.push(guard);
            }
        }
    }
}

impl SmallSteps {
    pub(super) fn repair(
        &self,
        broad: &mut BroadPhase,
        bodies: &mut [Body],
        active: &mut [bool],
        sample: Option<&mut crate::solver::audit::Substep>,
    ) -> bool {
        use crate::solver::{Shape, audit::Motion, safe_interval, separation};
        for (candidate, &dense) in active.iter_mut().zip(&self.dense) {
            *candidate &= !dense;
        }
        let mut rows = Vec::new();
        collect_connected_with(broad, bodies, active, &mut rows, seams::collect);
        let mut owner = vec![None; bodies.len()];
        let mut blocked = Vec::new();
        let mut correction = Vec::new();
        for group in block::groups(rows.iter().map(|c| c.pair), bodies) {
            if !group.iter().any(|&i| rows[i].depth > PENETRATION_M)
                || group.iter().any(|&i| {
                    let c = rows[i];
                    c.depth > crate::precision::CONTACT_ARC_M
                        || self.dense[c.pair.a]
                        || self.dense[c.pair.b]
                })
            {
                continue;
            }
            for i in group {
                let p = rows[i].pair;
                for k in [p.a, p.b] {
                    if !bodies[k].prescribed {
                        owner[k] = Some(blocked.len());
                    }
                }
                correction.push(rows[i]);
            }
            blocked.push(false);
        }
        if correction.is_empty() {
            return false;
        }
        // 角点重试只补充原接触对。试算保留基座，扫掠仍对照全场未参与修正的刚体。
        let mut slots: Vec<_> = correction
            .iter()
            .flat_map(|c| [c.pair.a, c.pair.b])
            .collect();
        slots.sort_unstable();
        slots.dedup();
        let local = |i| slots.binary_search(&i).unwrap();
        let indices: Vec<_> = slots
            .iter()
            .copied()
            .filter(|&i| owner[i].is_some())
            .collect();
        let mut trial = Vec::with_capacity(slots.len());
        let mut rows = Vec::with_capacity(correction.len());
        let mut pinned = Vec::<usize>::new();
        let original = correction.len();
        for retry in [false, true] {
            trial.clear();
            trial.extend(slots.iter().map(|&i| bodies[i].clone()));
            if retry {
                blocked.fill(false);
                for &i in &pinned {
                    trial[local(i)].prescribed = true;
                }
            }
            rows.extend(correction[rows.len()..].iter().copied().map(|mut c| {
                c.pair.a = local(c.pair.a);
                c.pair.b = local(c.pair.b);
                c
            }));
            let inv: Vec<_> = trial.iter().map(SolverBody::of).collect();
            block::correct_pose(&rows, &mut trial, &inv);
            let mut reach = 0_f64;
            let mut paths = Vec::new();
            for &i in &indices {
                let mut path = bodies[i].clone();
                let next = &trial[local(i)];
                path.linear = next.center() - path.center();
                path.angular =
                    (next.pose.rotation * path.pose.rotation.conjugate()).to_scaled_axis();
                let distance = path.linear.length()
                    + path.angular.length()
                        * broad.local(i).bounds().unwrap().radius(path.mass.center);
                if distance > self.config.contact_arc_m {
                    blocked[owner[i].unwrap()] = true;
                }
                reach = reach.max(distance);
                paths.push(path);
            }
            for p in broad.correction_pairs(bodies, &indices, &paths, reach) {
                let group = owner[p.a].unwrap();
                // 两个独立修正的扫掠包络相交时，不能假设对方也会获准移动。
                if let Some(other) = owner[p.b]
                    && other != group
                {
                    blocked[group] = true;
                    blocked[other] = true;
                    continue;
                }
                if blocked[group] {
                    continue;
                }
                let a = &paths[indices.binary_search(&p.a).unwrap()];
                let still;
                let b = if let Ok(i) = indices.binary_search(&p.b) {
                    &paths[i]
                } else {
                    still = Body {
                        linear: DVec3::ZERO,
                        angular: DVec3::ZERO,
                        ..bodies[p.b].clone()
                    };
                    &still
                };
                let ca = &broad.local(p.a).surface().colliders()[p.ca];
                let cb = &broad.local(p.b).surface().colliders()[p.cb];
                let gap = |x, y| separation(&Shape::new(x, ca), &Shape::new(y, cb)).gap;
                let start = gap(a.pose, b.pose);
                let other = if owner[p.b].is_some() {
                    trial[local(p.b)].pose
                } else {
                    b.pose
                };
                if gap(trial[local(p.a)].pose, other) < start.min(-PENETRATION_M)
                    || (start > super::RIGID_CONTACT_M && safe_interval(a, ca, b, cb, 1.) < 1.)
                {
                    blocked[group] = true;
                    if !retry && start <= super::RIGID_CONTACT_M {
                        let limit = self.config.contact_arc_m * if b.prescribed { 1. } else { 2. };
                        guard_corners(&mut correction, broad, bodies, p, limit);
                    }
                    // 静态第三体挡住一端时，可将修正留给另一端。不能锁住同一行的两端。
                    if !retry
                        && start > super::RIGID_CONTACT_M
                        && b.prescribed
                        && !correction.iter().any(|c| {
                            let (x, y) = (c.pair.a, c.pair.b);
                            x == p.a && bodies[y].prescribed || y == p.a && bodies[x].prescribed
                        })
                    {
                        pinned.push(p.a);
                    }
                }
            }
            if pinned.is_empty() && correction.len() == original {
                break;
            }
        }
        if blocked.iter().all(|&b| b) {
            return false;
        }
        if let Some(s) = sample
            && s.fit_from.is_empty()
        {
            s.fit_from = Motion::snapshot(bodies);
        }
        for i in indices {
            if !blocked[owner[i].unwrap()] {
                bodies[i].pose = trial[local(i)].pose;
            }
        }
        true
    }

    pub(in crate::solver) fn track_joined(&mut self, id: u64) {
        self.released.insert(id);
    }

    // 机构的起始姿态要求比普通接触严格。只修正本求解器上次留下的重叠，编辑后的输入仍须通过干涉检查。
    pub(in crate::solver) fn prepare_handoff(&self, bodies: &mut [Body]) -> bool {
        let previous: BTreeMap<_, _> = self.paths.iter().map(|b| (b.id, b)).collect();
        let known: Vec<_> = bodies
            .iter()
            .map(|b| {
                previous.get(&b.id).is_some_and(|old| {
                    old.pose == b.pose
                        && old.mass == b.mass
                        && old.prescribed == b.prescribed
                        && Arc::ptr_eq(&old.colliders, &b.colliders)
                })
            })
            .collect();
        let mut active: Vec<_> = bodies.iter().map(|b| !b.prescribed).collect();
        let limit = self.config.retention_m;
        align(
            &mut BroadPhase::default(),
            bodies,
            &mut active,
            &mut Events::default(),
            |a, b, depth| known[a] && known[b] && depth <= limit,
        ) == Alignment::Adjusted
    }

    pub(super) fn finish_handoff(
        &mut self,
        broad: &mut BroadPhase,
        bodies: &mut [Body],
        events: &mut Events,
    ) {
        let mut active: Vec<_> = bodies
            .iter()
            .map(|b| !b.prescribed && self.released.contains(&b.id))
            .collect();
        self.released.clear();
        if !active.contains(&true) {
            return;
        }
        let unchanged =
            align(broad, bodies, &mut active, events, |_, _, _| true) == Alignment::Unchanged;
        for (i, b) in bodies.iter().enumerate() {
            self.paths[i].pose = b.pose;
            if active[i] && !b.prescribed && !(unchanged && self.rest.fixed[i] && b.sleeping) {
                self.released.insert(b.id);
            }
        }
    }
}

#[derive(PartialEq)]
enum Alignment {
    Unchanged,
    Adjusted,
    Unresolved,
}

fn align(
    broad: &mut BroadPhase,
    bodies: &mut [Body],
    active: &mut [bool],
    events: &mut Events,
    allowed: impl Fn(usize, usize, f64) -> bool,
) -> Alignment {
    let mut rows = Vec::new();
    let mut inv = Vec::new();
    for iteration in 0..SOLVER_ITERATIONS {
        broad.sync(bodies, 0.);
        collect_connected_with(broad, bodies, active, &mut rows, seams::collect);
        if !rows.iter().any(|c| c.depth > PENETRATION_M) {
            return if iteration == 0 {
                Alignment::Unchanged
            } else {
                Alignment::Adjusted
            };
        }
        if rows.iter().any(|c| !allowed(c.pair.a, c.pair.b, c.depth)) {
            return Alignment::Unresolved;
        }
        inv.clear();
        inv.extend(bodies.iter().map(SolverBody::of));
        block::correct_pose(&rows, bodies, &inv);
        events.record(broad, bodies, 0.);
    }
    Alignment::Unresolved
}

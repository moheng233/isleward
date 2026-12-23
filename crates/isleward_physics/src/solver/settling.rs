use super::{
    Body, BroadPhase, Constraint, DVec3, PENETRATION_M, Pair, REST_SLIP_MPS, RIGID_CONTACT_M,
    SOLVER_DELTA_MPS, SOLVER_ITERATIONS, SUPPORT_IMPULSE_NS, Shape, SolverBody, block, contact,
    pair_contacts, safe_interval, separation, support,
};
use crate::{CELL, DT};

fn radius(broad: &BroadPhase, i: usize, b: &Body) -> f64 {
    broad.local(i).bounds().unwrap().radius(b.mass.center)
}

fn rocking(broad: &BroadPhase, bodies: &[Body], pair: Pair) -> bool {
    let Pair { a, b, .. } = pair;
    !bodies[a].prescribed
        && !bodies[b].prescribed
        && [a, b].into_iter().any(|i| {
            let body = &bodies[i];
            body.angular != DVec3::ZERO
                && body.angular.length() * radius(broad, i, body) > REST_SLIP_MPS
        })
}

#[derive(Default)]
pub(super) struct Loads(Vec<Pair>);

impl Loads {
    pub(super) fn record(&mut self, contacts: &[Constraint]) {
        let start = self.0.len();
        for patch in contacts.chunk_by(|a, b| a.pair == b.pair) {
            if patch.iter().any(|c| c.j > SUPPORT_IMPULSE_NS) {
                self.0.push(patch[0].pair);
            }
        }
        if start != 0 && self.0.len() != start {
            self.0.sort_unstable();
            self.0.dedup();
        }
    }

    pub(super) fn fit(&self, broad: &BroadPhase, bodies: &mut [Body]) -> bool {
        if self.0.len() < 2 || !self.0.iter().any(|&p| rocking(broad, bodies, p)) {
            return false;
        }
        let mut prior_motion = 0_f64;
        for group in block::groups(self.0.iter().copied(), bodies) {
            if group.len() < 2 || !group.iter().any(|&i| rocking(broad, bodies, self.0[i])) {
                continue;
            }
            let mut pairs: Vec<_> = group.iter().map(|&i| self.0[i]).collect();
            let mut indices: Vec<_> = pairs.iter().flat_map(|p| [p.a, p.b]).collect();
            indices.sort_unstable();
            indices.dedup();
            for p in &mut pairs {
                p.a = indices.binary_search(&p.a).unwrap();
                p.b = indices.binary_search(&p.b).unwrap();
            }
            let island = Island {
                broad,
                indices: &indices,
                pairs: &pairs,
            };
            if let Some(distance) = island.try_fit(bodies, prior_motion) {
                prior_motion = prior_motion.max(distance);
            }
        }
        prior_motion > 0.
    }
}

struct Island<'a> {
    broad: &'a BroadPhase,
    indices: &'a [usize],
    pairs: &'a [Pair],
}

impl Island<'_> {
    fn try_fit(&self, bodies: &mut [Body], prior_motion: f64) -> Option<f64> {
        let dt = self.broad.supports.duration.min(DT);
        let base = self
            .indices
            .iter()
            .map(|&i| &bodies[i])
            .find(|b| b.prescribed)?
            .linear;
        // 只消解一刻重力可能引起的摇摆，按最远角点限制转动位移。
        let mut limit = CELL / 32.;
        for &i in self.indices {
            let b = &bodies[i];
            if b.prescribed {
                if b.linear != base {
                    return None;
                }
                continue;
            }
            let gravity_step = b.gravity.length() * dt;
            let spin = b.angular.length() * radius(self.broad, i, b);
            if gravity_step == 0. || b.linear.distance(base) + spin > gravity_step {
                return None;
            }
            limit = limit.min(gravity_step * dt);
        }
        let mut trial: Vec<_> = self.indices.iter().map(|&i| bodies[i].clone()).collect();
        if !self.align(&mut trial, limit, dt) {
            return None;
        }
        let mut paths = Vec::with_capacity(trial.len());
        let mut rise = 0.;
        let mut max_motion = 0_f64;
        for (&i, t) in self.indices.iter().zip(&trial) {
            let b = &bodies[i];
            let mut path = b.clone();
            path.linear = t.center() - b.center();
            path.angular = (t.pose.rotation * b.pose.rotation.conjugate()).to_scaled_axis();
            let motion = path.linear.length() + radius(self.broad, i, b) * path.angular.length();
            if !motion.is_finite() || motion > limit {
                return None;
            }
            max_motion = max_motion.max(motion);
            rise -= b.mass.kg * path.linear.dot(b.gravity);
            paths.push(path);
        }
        if rise > 0.
            || max_motion <= RIGID_CONTACT_M
            || !self.balanced(&mut trial, dt)
            || !self.clear(bodies, &paths, prior_motion.max(max_motion))
        {
            return None;
        }
        // 试算的重力冲量和速度均丢弃；真实末解仍从碰撞后的速度出发。
        for (&i, t) in self.indices.iter().zip(trial) {
            bodies[i].pose = t.pose;
        }
        Some(max_motion)
    }

    fn align(&self, trial: &mut [Body], limit: f64, dt: f64) -> bool {
        let mut rows = Vec::new();
        for pass in 0..6 {
            rows.clear();
            for &pair in self.pairs {
                let Pair { a, b, ca, cb } = pair;
                let left = self.broad.local(self.indices[a]).surface();
                let right = self.broad.local(self.indices[b]).surface();
                let x = Shape::new(trial[a].pose, &left.colliders()[ca]);
                let y = Shape::new(trial[b].pose, &right.colliders()[cb]);
                let plane = separation(&x, &y);
                let normal = plane.normal;
                let gaps = contact::face_gaps(&x, &y, normal);
                // 本刻早先的压力不能把已经离开且整面远离的物体拉回来。
                if pass == 0
                    && plane.gap > RIGID_CONTACT_M
                    && gaps.iter().all(|c| {
                        let v = trial[b].velocity_at(c.point) - trial[a].velocity_at(c.point);
                        v.dot(normal) > REST_SLIP_MPS
                    })
                {
                    return false;
                }
                let start = rows.len();
                for contact::ContactPoint { point, depth } in gaps {
                    if depth >= -limit {
                        rows.push(Constraint {
                            pair,
                            point,
                            normal,
                            depth,
                            j: 0.,
                            friction: DVec3::ZERO,
                            steady: false,
                        });
                    }
                }
                if rows.len() == start {
                    return false;
                }
            }
            match block::fit_pose(&rows, trial, dt) {
                block::Fit::Aligned => return true,
                block::Fit::Adjusted => (),
                block::Fit::Rejected => return false,
            }
        }
        false
    }

    fn balanced(&self, trial: &mut [Body], dt: f64) -> bool {
        let mut rows = Vec::new();
        for &p in self.pairs {
            let left = self.broad.local(self.indices[p.a]).surface();
            let right = self.broad.local(self.indices[p.b]).surface();
            let start = rows.len();
            pair_contacts(trial, p, left, right, None, &mut rows);
            if rows.len() == start || rows[start..].iter().any(|c| c.depth > PENETRATION_M) {
                return false;
            }
        }
        for b in &mut *trial {
            b.linear = if b.prescribed {
                DVec3::ZERO
            } else {
                b.gravity * dt
            };
            b.angular = DVec3::ZERO;
        }
        let state: Vec<_> = trial.iter().map(SolverBody::of).collect();
        block::seed(
            &mut rows,
            trial,
            &state,
            None,
            &mut support::Chains::default(),
        );
        for _ in 0..SOLVER_ITERATIONS {
            let mut delta = 0_f64;
            for row in &mut rows {
                delta = delta.max(row.solve(trial, &state));
            }
            if delta < SOLVER_DELTA_MPS {
                break;
            }
        }
        trial.iter().zip(self.indices).all(|(b, &i)| {
            b.linear.length()
                + b.angular.length() * radius(self.broad, i, b).max(super::REST_MIN_ARM_M)
                <= REST_SLIP_MPS
        })
    }

    fn clear(&self, bodies: &[Body], paths: &[Body], other_motion: f64) -> bool {
        for Pair { a, b, ca, cb } in
            self.broad
                .correction_pairs(bodies, self.indices, paths, other_motion)
        {
            let i = self.indices.binary_search(&a).unwrap();
            let other;
            let y = if let Ok(j) = self.indices.binary_search(&b) {
                let p = if i < j {
                    Pair { a: i, b: j, ca, cb }
                } else {
                    Pair {
                        a: j,
                        b: i,
                        ca: cb,
                        cb: ca,
                    }
                };
                if self.pairs.binary_search(&p).is_ok() {
                    continue;
                }
                &paths[j]
            } else {
                other = Body {
                    linear: DVec3::ZERO,
                    angular: DVec3::ZERO,
                    ..bodies[b].clone()
                };
                &other
            };
            let x = &paths[i];
            let left = &self.broad.local(a).surface().colliders()[ca];
            let right = &self.broad.local(b).surface().colliders()[cb];
            if separation(&Shape::new(x.pose, left), &Shape::new(y.pose, right)).gap
                <= RIGID_CONTACT_M
                || safe_interval(x, left, y, right, 1.) < 1.
            {
                return false;
            }
        }
        true
    }
}

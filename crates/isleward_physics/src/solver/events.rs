use super::{Body, BroadPhase, LocalTree, Pair, Pose, Report, integrate, safe_interval};
use glam::DVec3;

mod islands;

#[derive(Default)]
pub(super) struct Events {
    pub active: Vec<bool>,
    pending: Vec<(Pair, f64)>,
    origins: Vec<(Pose, f64)>,
}

impl Events {
    pub(super) fn active_since(&self, i: usize, last: bool) -> Option<f64> {
        (last || self.active[i]).then(|| self.origins.get(i).map_or(0., |origin| origin.1))
    }

    pub(super) fn advance(
        &mut self,
        broad: &mut BroadPhase,
        bodies: &mut [Body],
        time: f64,
        end: f64,
        report: &mut Report<'_>,
    ) -> Result<f64, String> {
        if time == 0.
            && matches!(report, Report::Off)
            && bodies
                .iter()
                .all(|b| b.angular == DVec3::ZERO && b.linear == bodies[0].linear)
        {
            broad.translate_index(bodies[0].linear * end);
            self.project(bodies, time, end, end, report);
            return Ok(end);
        }
        // 没有改轨的两端仍受上次整段扫掠的保证。远处的时间切分不续期、不提前重解。
        let changed = |p: Pair| self.active.is_empty() || self.active[p.a] || self.active[p.b];
        self.pending.retain(|&(p, _)| !changed(p));
        let remaining = end - time;
        let mut valid = true;
        let retained = self.pending.len();
        let mut sweep = |p: Pair, left: &LocalTree, right: &LocalTree| {
            let safe = safe_interval(
                &bodies[p.a],
                &left.colliders()[p.ca],
                &bodies[p.b],
                &right.colliders()[p.cb],
                remaining,
            );
            if !safe.is_finite() || time + safe <= time {
                valid = false;
            } else if safe < remaining && time + safe < end {
                self.pending.push((p, time + safe));
            }
        };
        if self.active.is_empty() {
            broad.for_each_contact_pair(bodies, remaining, sweep);
        } else {
            broad.sync(bodies, remaining);
            broad.visit_active(&mut self.active, |p, left, right| {
                sweep(p, left, right);
                false
            });
            self.pending[retained..].sort_unstable_by_key(|&(pair, _)| pair);
        }
        let next = self.pending.iter().map(|&(_, t)| t).fold(end, f64::min);
        if !valid || next <= time {
            return Err("invalid continuous collision step".into());
        }
        self.project(bodies, time, next, end, report);
        Ok(next)
    }

    fn project(
        &mut self,
        bodies: &mut [Body],
        time: f64,
        next: f64,
        end: f64,
        report: &mut Report<'_>,
    ) {
        if next < end && self.origins.is_empty() {
            self.origins.extend(bodies.iter().map(|b| (b.pose, time)));
        }
        for (i, b) in bodies.iter_mut().enumerate() {
            if self.origins.is_empty() {
                integrate(b, end - time);
                continue;
            }
            if !self.active.is_empty() && self.active[i] {
                self.origins[i] = (b.pose, time);
            }
            let (pose, start) = self.origins[i];
            b.pose = pose;
            integrate(b, next - start);
        }
        self.active.clear();
        if next < end {
            self.active.resize(bodies.len(), false);
            for &(p, t) in &self.pending {
                if t != next {
                    continue;
                }
                self.active[p.a] = !bodies[p.a].prescribed;
                self.active[p.b] = !bodies[p.b].prescribed;
                if let Report::Audit(log) = report {
                    let step = log.substeps.last_mut().unwrap();
                    let ids = [bodies[p.a].id, bodies[p.b].id];
                    step.sweep_limit.get_or_insert(ids);
                    step.sweep_pairs.push([(ids[0], p.ca), (ids[1], p.cb)]);
                }
            }
        }
    }
}

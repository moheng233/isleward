use super::{Body, BroadPhase, Constraint, Pair, Pose, Report, block, integrate, safe_interval};

#[derive(Default)]
pub(super) struct Events {
    pub active: Vec<bool>,
    pending: Vec<(Pair, f64)>,
    origins: Vec<(Pose, f64)>,
}

pub(super) fn connected(contacts: &mut Vec<Constraint>, bodies: &[Body], active: &mut [bool]) {
    if active.is_empty() || contacts.is_empty() {
        return;
    }
    for group in block::groups(contacts.iter().map(|c| c.pair), bodies) {
        if group.iter().any(|&i| {
            let p = contacts[i].pair;
            active[p.a] || active[p.b]
        }) {
            for i in group {
                let p = contacts[i].pair;
                active[p.a] = !bodies[p.a].prescribed;
                active[p.b] = !bodies[p.b].prescribed;
            }
        }
    }
    contacts.retain(|c| active[c.pair.a] || active[c.pair.b]);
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
        // 没有改轨的两端仍受上次整段扫掠的保证。远处的时间切分不续期、不提前重解。
        let changed = |p: Pair| self.active.is_empty() || self.active[p.a] || self.active[p.b];
        self.pending.retain(|&(p, _)| !changed(p));
        let remaining = end - time;
        let mut valid = true;
        broad.for_each_contact_pair(bodies, remaining, |p, left, right| {
            if !changed(p) {
                return;
            }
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
        });
        let next = self.pending.iter().map(|&(_, t)| t).fold(end, f64::min);
        if !valid || next <= time {
            return Err("invalid continuous collision step".into());
        }
        if next < end && self.origins.is_empty() {
            self.origins.extend(bodies.iter().map(|b| (b.pose, time)));
        }
        for (i, b) in bodies.iter_mut().enumerate() {
            if self.origins.is_empty() {
                integrate(b, remaining);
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
        Ok(next)
    }
}

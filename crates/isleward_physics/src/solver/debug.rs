use super::{
    Body, CONTACT_DEBUG_LIMIT, Constraint, ContactSample, ContactStep, DVec3, PENETRATION_M, Pair,
    REPORT_IMPULSE_NS, REST_SLIP_MPS, SUPPORT_IMPULSE_NS,
};
use crate::precision::HULL_MERGE_M;
use std::collections::BTreeMap;

struct Anchor {
    local: [DVec3; 2],
    event: usize,
}

#[derive(Default)]
pub(super) struct Trace {
    frame: ContactStep,
    initial: BTreeMap<Pair, Vec<Anchor>>,
}

impl Trace {
    pub(super) fn capture(&mut self, rows: &[Constraint], bodies: &[Body], time: f64, dt: f64) {
        let last = time >= dt;
        for c in rows {
            if !last && c.j <= REPORT_IMPULSE_NS {
                continue;
            }
            let count = if last {
                self.frame.final_contacts.len()
            } else {
                self.frame.events.len()
            };
            if count == CONTACT_DEBUG_LIMIT {
                self.frame.truncated = true;
                break;
            }
            let a = &bodies[c.pair.a];
            let b = &bodies[c.pair.b];
            let mut sample = ContactSample {
                first: a.id,
                second: b.id,
                time,
                point: c.point,
                normal: c.normal,
                penetration: c.depth,
                normal_impulse: c.j,
                friction_impulse: c.friction,
                supporting: false,
            };
            let quiet = || {
                c.depth <= PENETRATION_M
                    && a.velocity_at(c.point)
                        .distance_squared(b.velocity_at(c.point))
                        <= REST_SLIP_MPS.powi(2)
            };
            if !last {
                if c.steady && c.j > SUPPORT_IMPULSE_NS && quiet() {
                    self.initial.entry(c.pair).or_default().push(Anchor {
                        local: [a.pose.local(c.point), b.pose.local(c.point)],
                        event: count,
                    });
                }
                self.frame.events.push(sample);
                continue;
            }
            // 重力只在初解施加。两侧锚点仍重合才把本刻完整反力转给末态，不能再算一次撞击。
            if let Some(anchors) = self.initial.get_mut(&c.pair)
                && quiet()
                && let Some(i) = anchors.iter().position(|p| {
                    a.pose.point(p.local[0]).abs_diff_eq(c.point, HULL_MERGE_M)
                        && b.pose.point(p.local[1]).abs_diff_eq(c.point, HULL_MERGE_M)
                        && self.frame.events[p.event].normal.dot(c.normal) >= 1. - 8. * f64::EPSILON
                })
            {
                let prior = &mut self.frame.events[anchors.swap_remove(i).event];
                prior.supporting = true;
                sample.supporting = true;
                sample.normal_impulse += prior.normal_impulse;
                sample.friction_impulse += prior.friction_impulse;
            }
            self.frame.final_contacts.push(sample);
        }
    }

    pub(super) fn finish(mut self) -> ContactStep {
        self.frame.events.retain(|e| !e.supporting);
        self.frame
    }
}

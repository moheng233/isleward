use super::{
    Body, BroadPhase, Collider, Constraint, DVec3, FRICTION, PENETRATION_M, REST_MIN_ARM_M,
    REST_SLIP_MPS, Rest, SOLVER_DELTA_MPS, SUPPORT_IMPULSE_NS, SolverBody,
};
use crate::precision::HULL_MERGE_M;
use std::{collections::HashMap, ops::Range, sync::Arc};

type Key = [(u64, usize); 2];

pub(super) fn still_relative_to(
    body: &Body,
    broad: &BroadPhase,
    index: usize,
    base: DVec3,
    threshold: f64,
) -> bool {
    let speed = body.linear.distance(base);
    if speed >= threshold || body.angular == DVec3::ZERO {
        return speed < threshold;
    }
    let radius = broad
        .local(index)
        .bounds()
        .unwrap()
        .radius(body.mass.center);
    speed + body.angular.length() * radius.max(REST_MIN_ARM_M) < threshold
}

#[derive(Default)]
pub(super) struct Chains(Vec<(usize, Vec<usize>)>);

impl Chains {
    pub(super) fn base(
        group: &[usize],
        contacts: &[Constraint],
        bodies: &[Body],
        broad: &BroadPhase,
    ) -> Option<usize> {
        if contacts[group[0]].pair == contacts[*group.last()?].pair {
            return None;
        }
        let base = group.iter().find_map(|&i| {
            let p = contacts[i].pair;
            [p.a, p.b].into_iter().find(|&k| bodies[k].prescribed)
        })?;
        let velocity = bodies[base].linear;
        for &i in group {
            let c = &contacts[i];
            if !c.steady || c.depth > PENETRATION_M {
                return None;
            }
            for k in [c.pair.a, c.pair.b] {
                let b = &bodies[k];
                if b.prescribed {
                    if b.linear != velocity || b.angular != DVec3::ZERO {
                        return None;
                    }
                    continue;
                }
                // 初解已施加本刻重力。上刻的求解残差不能阻止整条承载链再次认证。
                let expected = velocity + broad.supports.duration * b.gravity;
                if !still_relative_to(b, broad, k, expected, SOLVER_DELTA_MPS) {
                    return None;
                }
            }
        }
        Some(base)
    }

    pub(super) fn push(&mut self, base: usize, group: Vec<usize>) {
        self.0.push((base, group));
    }

    pub(super) fn discard_unconverged(&mut self, remaining: &[Vec<usize>]) {
        self.0.retain(|(_, group)| {
            remaining
                .binary_search_by_key(&group[0], |rows| rows[0])
                .is_err()
        });
    }

    pub(super) fn certify(
        self,
        contacts: &[Constraint],
        bodies: &[Body],
        state: &mut [SolverBody],
        broad: &BroadPhase,
    ) {
        if self.0.is_empty() {
            return;
        }
        let mut heads = vec![usize::MAX; bodies.len()];
        let mut links = Vec::new();
        let mut stack = Vec::new();
        for (base, group) in self.0 {
            // 块初值不能证明静止。摩擦迭代后再核对整组的线性与角运动。
            let settled = |k: usize| {
                bodies[k].prescribed
                    || (!matches!(state[k].rest, Rest::Moving)
                        && still_relative_to(
                            &bodies[k],
                            broad,
                            k,
                            bodies[base].linear,
                            SOLVER_DELTA_MPS,
                        ))
            };
            if !group.iter().all(|&i| {
                let p = contacts[i].pair;
                settled(p.a) && settled(p.b)
            }) {
                continue;
            }
            for i in group {
                let c = &contacts[i];
                if c.j <= SUPPORT_IMPULSE_NS {
                    continue;
                }
                let (a, b) = (c.pair.a, c.pair.b);
                for (below, above, n) in [(a, b, c.normal), (b, a, -c.normal)] {
                    if bodies[above].prescribed || n.dot(bodies[above].gravity) >= 0. {
                        continue;
                    }
                    if bodies[below].prescribed {
                        if !matches!(state[above].rest, Rest::Chain(_)) {
                            state[above].rest = Rest::Chain(base);
                            stack.push(above);
                        }
                    } else {
                        links.push((above, heads[below]));
                        heads[below] = links.len() - 1;
                    }
                }
            }
            while let Some(k) = stack.pop() {
                let mut edge = heads[k];
                while edge != usize::MAX {
                    let (above, next) = links[edge];
                    if !matches!(state[above].rest, Rest::Chain(_)) {
                        state[above].rest = Rest::Chain(base);
                        stack.push(above);
                    }
                    edge = next;
                }
            }
        }
    }
}

#[derive(Clone)]
struct Patch {
    shapes: [Arc<[Collider]>; 2],
    range: Range<usize>,
}

#[derive(Clone)]
struct Anchor {
    local: [DVec3; 2],
    normal: DVec3,
    j: f64,
    friction: DVec3,
}

#[derive(Clone, Default)]
pub(crate) struct SupportCache {
    pub(super) duration: f64,
    patches: HashMap<Key, Patch>,
    points: Vec<Anchor>,
}

pub(super) fn was_still(a: &Body, b: &Body, p: DVec3, dt: f64) -> bool {
    let before = |body: &Body| {
        let v = body.velocity_at(p);
        if body.prescribed {
            v
        } else {
            v - dt * body.gravity
        }
    };
    before(a).distance_squared(before(b)) <= REST_SLIP_MPS.powi(2)
}

fn sides<'a>(c: &Constraint, bodies: &'a [Body]) -> (Key, [&'a Body; 2], f64) {
    let p = c.pair;
    let (a, b) = (&bodies[p.a], &bodies[p.b]);
    let (i, k) = ((a.id, p.ca), (b.id, p.cb));
    if a.id < b.id {
        ([i, k], [a, b], 1.)
    } else {
        ([k, i], [b, a], -1.)
    }
}

impl SupportCache {
    pub(crate) fn debug_contacts(&self, bodies: &[Body]) -> (Vec<super::ContactSample>, bool) {
        let by_id: HashMap<_, _> = bodies.iter().map(|body| (body.id, body)).collect();
        let mut contacts = Vec::with_capacity(self.points.len().min(super::CONTACT_DEBUG_LIMIT));
        let mut truncated = false;
        for (&[first, second], patch) in &self.patches {
            let (Some(a), Some(b)) = (by_id.get(&first.0), by_id.get(&second.0)) else {
                continue;
            };
            for anchor in &self.points[patch.range.clone()] {
                if contacts.len() == super::CONTACT_DEBUG_LIMIT {
                    truncated = true;
                    return (contacts, truncated);
                }
                contacts.push(super::ContactSample {
                    first: first.0,
                    second: second.0,
                    time: 0.,
                    point: (a.pose.point(anchor.local[0]) + b.pose.point(anchor.local[1])) * 0.5,
                    normal: anchor.normal,
                    penetration: 0.,
                    normal_impulse: anchor.j,
                    friction_impulse: anchor.friction,
                    supporting: true,
                });
            }
        }
        (contacts, truncated)
    }

    pub(super) fn begin(&mut self, dt: f64) {
        if self.duration != dt {
            self.clear();
            self.duration = dt;
        }
    }

    pub(super) fn clear(&mut self) {
        self.patches.clear();
        self.points.clear();
    }

    pub(super) fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    pub(super) fn capture(&mut self, contacts: &[Constraint], bodies: &[Body]) {
        self.clear();
        self.extend(contacts, bodies);
    }

    pub(super) fn contains(&self, c: &Constraint, bodies: &[Body]) -> bool {
        self.patches.contains_key(&sides(c, bodies).0)
    }

    pub(super) fn extend(&mut self, contacts: &[Constraint], bodies: &[Body]) {
        for patch in contacts.chunk_by(|a, b| a.pair == b.pair) {
            let (key, sides, sign) = sides(&patch[0], bodies);
            if !patch.iter().all(|c| {
                c.steady
                    && c.j > SUPPORT_IMPULSE_NS
                    && c.depth <= PENETRATION_M
                    && sides[0]
                        .velocity_at(c.point)
                        .distance_squared(sides[1].velocity_at(c.point))
                        <= REST_SLIP_MPS.powi(2)
            }) {
                continue;
            }
            let start = self.points.len();
            self.points.extend(patch.iter().map(|c| Anchor {
                local: sides.map(|b| b.pose.local(c.point)),
                normal: sign * c.normal,
                j: c.j,
                friction: sign * c.friction,
            }));
            self.patches.insert(
                key,
                Patch {
                    shapes: sides.map(|b| b.colliders.clone()),
                    range: start..self.points.len(),
                },
            );
        }
    }

    pub(super) fn take(&mut self, c: &mut Constraint, bodies: &[Body]) -> bool {
        if !c.steady || c.depth > PENETRATION_M {
            return false;
        }
        let (key, sides, sign) = sides(c, bodies);
        let Some(patch) = self.patches.get(&key) else {
            return false;
        };
        if !(0..2).all(|i| Arc::ptr_eq(&sides[i].colliders, &patch.shapes[i])) {
            return false;
        }
        let local = sides.map(|b| b.pose.local(c.point));
        let Some(old) = self.points[patch.range.clone()].iter_mut().find(|p| {
            p.j > 0.
                && (0..2).all(|i| p.local[i].abs_diff_eq(local[i], HULL_MERGE_M))
                && p.normal.dot(sign * c.normal) >= 1. - 8. * f64::EPSILON
        }) else {
            return false;
        };
        // 同一旧锚点至多匹配一次；切向量投影到本刻的摩擦圆盘。
        c.j = std::mem::take(&mut old.j);
        let t = sign * old.friction;
        c.friction = (t - c.normal * t.dot(c.normal)).clamp_length_max(FRICTION * c.j);
        true
    }
}

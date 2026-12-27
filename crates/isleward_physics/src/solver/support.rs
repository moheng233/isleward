use super::{
    Body, BroadPhase, Constraint, DVec3, PENETRATION_M, REST_MIN_ARM_M, REST_SLIP_MPS, Rest,
    SOLVER_DELTA_MPS, SUPPORT_IMPULSE_NS, SolverBody,
};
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
                let expected = velocity + broad.substep_dt * b.gravity;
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

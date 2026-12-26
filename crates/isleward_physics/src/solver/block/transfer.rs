use super::{Body, Change, DVec3, Load, Row, SOLVER_DELTA_MPS, SolverBody};
use crate::precision::{AXIS_MIN_LENGTH_SQ, REST_MIN_ARM_M, TANGENT_MPS};
use glam::{DMat2, DVec2};
use std::collections::BTreeMap;

struct Port {
    row: usize,
    to: usize,
    here: DVec2,
}

#[derive(Default)]
struct Node {
    pending: usize,
    outlets: Vec<Port>,
    chain_load: Option<(f64, DVec2)>,
    pressure: f64,
    incoming: Load,
}

#[derive(Clone, Copy)]
struct Mean {
    reference: DVec3,
    correction: DVec3,
}

impl Mean {
    fn of(bodies: &[Body], members: impl Iterator<Item = usize> + Clone, origin: DVec3) -> Self {
        let mut momentum = DVec3::ZERO;
        let mut mass = 0.;
        for i in members.clone() {
            mass += bodies[i].mass.kg;
            momentum += bodies[i].mass.kg * (bodies[i].linear - origin);
        }
        // 先移入近似质心系再算小量，避免重载体的动量相减把误差集中在链端。
        let reference = origin + momentum / mass;
        let residual = members
            .map(|i| bodies[i].mass.kg * (bodies[i].linear - reference))
            .sum::<DVec3>();
        Self {
            reference,
            correction: residual / mass,
        }
    }
}

pub(super) struct Motion {
    common: Mean,
    separate: BTreeMap<usize, Mean>,
}

impl Motion {
    fn mean(&self, i: usize) -> Mean {
        self.separate.get(&i).copied().unwrap_or(self.common)
    }

    pub(super) fn velocity(&self, i: usize) -> DVec3 {
        let mean = self.mean(i);
        mean.reference + mean.correction
    }
}

struct Segment {
    start: usize,
    mass: f64,
    momentum: f64,
}

// 自由单链的碰后轴速必须沿链单调。仅合并反序段，段间不靠拉力维持共速。
fn partition(
    nodes: &mut BTreeMap<usize, Node>,
    bodies: &[Body],
    mut i: usize,
    axis: DVec3,
    plane: impl Fn(DVec3) -> DVec2,
) -> Option<BTreeMap<usize, Mean>> {
    let origin = bodies[i].linear;
    let mut order = Vec::with_capacity(nodes.len());
    let mut segments = Vec::<Segment>::new();
    loop {
        if order.len() == nodes.len() {
            return None;
        }
        let mass = bodies[i].mass.kg;
        let mut right = Segment {
            start: order.len(),
            mass,
            momentum: mass * (bodies[i].linear - origin).dot(axis),
        };
        order.push(i);
        while let Some(left) = segments.last() {
            if left.momentum * right.mass <= right.momentum * left.mass {
                break;
            }
            right.start = left.start;
            right.mass += left.mass;
            right.momentum += left.momentum;
            segments.pop();
        }
        segments.push(right);
        let ports = &nodes[&i].outlets;
        let Some(next) = ports.first() else { break };
        if ports.iter().any(|p| p.to != next.to) {
            return None;
        }
        i = next.to;
    }
    if order.len() != nodes.len() {
        return None;
    }
    let mut result = BTreeMap::new();
    let mut end = order.len();
    let split = segments.len() > 1;
    for s in segments.into_iter().rev() {
        let members = &order[s.start..end];
        let mean = Mean::of(bodies, members.iter().copied(), bodies[members[0]].linear);
        if split {
            result.extend(members.iter().map(|&k| (k, mean)));
        }
        // 由两端向重体累加理想截面载荷。不要把逐点分摊的舍入力矩沿整条链传给轻端。
        let change = |i: usize| {
            bodies[i].mass.kg * (bodies[i].linear - mean.reference - mean.correction).dot(axis)
        };
        let pivot = (0..members.len())
            .max_by(|&a, &b| {
                let distance = |i: usize| i.abs_diff(members.len() / 2);
                bodies[members[a]]
                    .mass
                    .kg
                    .total_cmp(&bodies[members[b]].mass.kg)
                    .then_with(|| distance(b).cmp(&distance(a)))
            })
            .unwrap();
        let mut pressure = 0.;
        let mut moment = DVec2::ZERO;
        for &[i, j] in members[..=pivot].array_windows() {
            pressure += change(i);
            nodes.get_mut(&i).unwrap().chain_load = Some((pressure, moment));
            moment += pressure * plane(bodies[i].center() - bodies[j].center());
        }
        let left = moment;
        pressure = 0.;
        moment = DVec2::ZERO;
        nodes.get_mut(&order[end - 1]).unwrap().chain_load = Some((pressure, moment));
        for &[i, j] in members[pivot..].array_windows().rev() {
            pressure -= change(j);
            moment += pressure * plane(bodies[j].center() - bodies[i].center());
            nodes.get_mut(&i).unwrap().chain_load = Some((pressure, moment));
        }
        // 斜置时相邻质心差的投影有舍入。使两端递推的一阶矩按段内质量连续衔接，
        // 不把整段差额留给中心一体；真实偏载仍须通过各体和接触点的速度复核。
        if moment != left {
            let mismatch = (moment - left) / s.mass;
            let mut mass = 0.;
            for (k, &i) in members[..members.len() - 1].iter().enumerate() {
                mass += bodies[i].mass.kg;
                let weight = if k < pivot { mass } else { mass - s.mass };
                nodes.get_mut(&i).unwrap().chain_load.as_mut().unwrap().1 += weight * mismatch;
            }
        }
        end = s.start;
    }
    Some(result)
}

impl Node {
    // 在实际承压点上分配合力和两个力矩，不假设某个几何中心一定能承载。
    fn distribute(&self, total: f64, first_moment: DVec2, rows: &mut [Row]) -> bool {
        let count = self.outlets.len() as f64;
        let center = self.outlets.iter().map(|p| p.here).sum::<DVec2>() / count;
        let moment = first_moment - total * center;
        let mut gradient = DVec2::ZERO;
        if moment != DVec2::ZERO {
            let mut gram = DMat2::ZERO;
            for p in &self.outlets {
                let r = p.here - center;
                gram += DMat2::from_cols(r * r.x, r * r.y);
            }
            if gram.determinant() <= 0. {
                return false;
            }
            gradient = gram.inverse() * moment;
        }
        for p in &self.outlets {
            let j = total / count + gradient.dot(p.here - center);
            if j < 0. || !j.is_finite() {
                return false;
            }
            rows[p.row].impulse = j;
        }
        true
    }
}

// 沿同向受压图消元，避免长程传力受局部迭代半径限制。侧面也保留在最终复核中。
pub(super) fn solve(
    rows: &mut [Row],
    bodies: &[Body],
    state: &[SolverBody],
    delta: &mut [Change],
) -> Option<Motion> {
    let drive = rows.iter().find(|r| r.target > SOLVER_DELTA_MPS)?;
    let direction = drive.normal;
    let axial = |r: &Row| r.normal.cross(direction).length_squared() <= AXIS_MIN_LENGTH_SQ;
    let base = rows
        .iter()
        .find(|r| axial(r) && (bodies[r.a].prescribed || bodies[r.b].prescribed));
    let (axis, origin) = match base {
        Some(r) if bodies[r.a].prescribed => (-r.normal, bodies[r.a].linear),
        Some(r) => (r.normal, bodies[r.b].linear),
        None => (drive.normal, bodies[drive.a].linear),
    };
    let prescribed = base.is_some();
    let x = axis.any_orthonormal_vector();
    let y = axis.cross(x);
    let plane = |r: DVec3| DVec2::new(x.dot(r), y.dot(r));
    let mut nodes = BTreeMap::<usize, Node>::new();
    for (i, r) in rows.iter().enumerate() {
        for k in [r.a, r.b] {
            let b = &bodies[k];
            if b.angular != DVec3::ZERO
                || (!b.prescribed
                    && (b.linear - origin).cross(axis).length_squared() > TANGENT_MPS.powi(2))
            {
                return None;
            }
        }
        delta[r.a] = Change::default();
        delta[r.b] = Change::default();
        if !axial(r) {
            continue;
        }
        let (from, to, here) = if r.normal.dot(axis) > 0. {
            (r.a, r.b, r.ra)
        } else {
            (r.b, r.a, r.rb)
        };
        if bodies[from].prescribed {
            return None;
        }
        nodes.entry(from).or_default().outlets.push(Port {
            row: i,
            to,
            here: plane(here),
        });
        nodes.entry(to).or_default().pending += 1;
    }
    let mut ready: Vec<_> = nodes
        .iter()
        .filter_map(|(&i, n)| (n.pending == 0).then_some(i))
        .collect();
    let common = if prescribed {
        Mean {
            reference: origin,
            correction: DVec3::ZERO,
        }
    } else {
        Mean::of(bodies, nodes.keys().copied(), origin)
    };
    let mut motion = Motion {
        common,
        separate: BTreeMap::new(),
    };
    if !prescribed
        && let [first] = ready.as_slice()
        && rows.iter().all(axial)
        && let Some(parts) = partition(&mut nodes, bodies, *first, axis, plane)
    {
        motion.separate = parts;
    }
    let mut visited = 0;
    while let Some(i) = ready.pop() {
        visited += 1;
        let node = nodes.get_mut(&i).unwrap();
        let Mean {
            reference,
            correction,
        } = motion.mean(i);
        let dv = (bodies[i].linear - reference - correction).dot(axis);
        let (total, moment) = node.chain_load.unwrap_or_else(|| {
            (
                node.pressure + bodies[i].mass.kg * dv,
                plane(axis.cross(node.incoming.torque)),
            )
        });
        if !node.outlets.is_empty() && total != 0. && !node.distribute(total, moment, rows) {
            return None;
        }
        let incoming = std::mem::take(&mut node.incoming);
        let mut outgoing = Load::default();
        for port in std::mem::take(&mut node.outlets) {
            let r = &rows[port.row];
            let j = r.impulse * r.normal;
            let (here, there, j) = if r.a == i {
                (r.ra, r.rb, j)
            } else {
                (r.rb, r.ra, -j)
            };
            outgoing.add(here, j);
            let next = nodes.get_mut(&port.to).unwrap();
            next.pressure += r.impulse;
            next.incoming.add(there, j);
            next.pending -= 1;
            if next.pending == 0 {
                ready.push(port.to);
            }
        }
        // 对消两侧大载荷后再变换到速度空间，避免逐点除质量损失微小净响应。
        delta[i].linear = (incoming.impulse - outgoing.impulse) * state[i].inv_mass;
        delta[i].angular = state[i].inv_inertia * (incoming.torque - outgoing.torque);
    }
    if visited != nodes.len() {
        return None;
    }
    // 直接提交各受压段的共速。分体累加舍入后的 Δv 会在余程制造二次闭合。
    let after = |i: usize, arm| bodies[i].linear + delta[i].at(arm);
    let valid = |i: usize, arm: DVec3| {
        let common = motion.velocity(i);
        let d = delta[i];
        (d.linear != DVec3::ZERO || bodies[i].linear == common)
            && (bodies[i].linear + d.linear).distance(common)
                + d.angular.length() * arm.length().max(REST_MIN_ARM_M)
                <= SOLVER_DELTA_MPS
    };
    rows.iter()
        .all(|r| {
            let relative = after(r.b, r.rb) - after(r.a, r.ra);
            if !axial(r) && (bodies[r.a].prescribed || bodies[r.b].prescribed) {
                // 未受压的侧壁只约束法向，不能强制货物与壁面同速。
                let (k, arm, sign) = if bodies[r.a].prescribed {
                    (r.b, r.rb, 1.)
                } else {
                    (r.a, r.ra, -1.)
                };
                let wall = if bodies[r.a].prescribed { r.a } else { r.b };
                return valid(k, arm)
                    && r.impulse == 0.
                    && relative.dot(r.normal) >= 0.
                    && sign * (motion.velocity(k) - bodies[wall].linear).dot(r.normal) >= 0.;
            }
            let separating = r.impulse == 0.
                && relative.dot(r.normal) >= 0.
                && (motion.velocity(r.b) - motion.velocity(r.a)).dot(r.normal) > 0.;
            valid(r.a, r.ra)
                && valid(r.b, r.rb)
                && (separating || relative.length_squared() <= SOLVER_DELTA_MPS.powi(2))
        })
        .then_some(motion)
}

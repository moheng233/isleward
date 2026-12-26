use super::{
    Articulation, DMat3, DVec3, Error, Frame, GroupStep, Load, Pose, Row, Ship, Source, Unit,
    dynamics,
};
use crate::{
    Body,
    broad_phase::{Aabb, Pair},
    solver::{
        ContactDiagnostic, LocalTree, PENETRATION_M, RIGID_CONTACT_M,
        articulation::{Limit, constraints},
        collect_patch,
        contact::{self, Shape},
    },
};

struct Block {
    offset: usize,
    axis: usize,
    center: DVec3,
    axes: Vec<DVec3>,
    pivots: Vec<DVec3>,
    inverse: dynamics::Matrix,
}

impl Block {
    fn jacobian(&self, path: &[usize], p: DVec3) -> (Vec<DVec3>, Vec<DVec3>) {
        let mut v = vec![DVec3::ZERO; self.axis - self.offset + self.axes.len()];
        let mut w = v.clone();
        if self.axis != self.offset {
            for (i, dir) in [DVec3::X, DVec3::Y, DVec3::Z].into_iter().enumerate() {
                v[i] = dir;
                v[i + 3] = dir.cross(p - self.center);
                w[i + 3] = dir;
            }
        }
        for &j in path {
            let index = self.axis - self.offset + j;
            w[index] = self.axes[j];
            v[index] = w[index].cross(p - self.pivots[j]);
        }
        (v, w)
    }

    fn new(
        rig: &Articulation,
        f: &Frame,
        root: &Body,
        members: &[Body],
        offset: usize,
    ) -> Result<Self, Error> {
        let axis = offset + if root.prescribed { 0 } else { 6 };
        let mut block = Self {
            offset,
            axis,
            center: root.center(),
            axes: f.axes.iter().map(|&a| root.pose.rotation * a).collect(),
            pivots: f.pivots.iter().map(|&p| root.pose.point(p)).collect(),
            inverse: Vec::new(),
        };
        let count = axis - offset + members.len();
        let mut mass = vec![vec![0.; count]; count];
        // 用同一组列计算 M 和接触点速度，轴上的动件只贡献一次质量矩。
        for (slot, b) in std::iter::once(root).chain(members).enumerate() {
            if b.prescribed {
                continue;
            }
            let (v, w) = block.jacobian(path(rig, slot), b.center());
            let r = DMat3::from_quat(b.pose.rotation);
            let inertia = r * b.mass.inertia * r.transpose();
            for i in 0..count {
                for j in 0..=i {
                    mass[i][j] += b.mass.kg * v[i].dot(v[j]) + w[i].dot(inertia * w[j]);
                    mass[j][i] = mass[i][j];
                }
            }
        }
        block.inverse = dynamics::inverse(mass)?;
        Ok(block)
    }
}

fn path(rig: &Articulation, slot: usize) -> &[usize] {
    slot.checked_sub(1).map_or(&[], |i| &rig.nodes[i].path)
}

pub(in super::super) struct Projection {
    pub velocities: Vec<(DVec3, DVec3)>,
    pub rates: Vec<f64>,
}

pub(in super::super) fn project(ship: &Ship, loads: &[Load]) -> Result<Projection, Error> {
    let angles: Vec<_> = ship.commands.iter().map(|c| c.state.angle).collect();
    let f = ship.rig.frame(&angles);
    let block = Block::new(&ship.rig, &f, &ship.hull, &ship.members, 0)?;
    let mut impulse = vec![0.; block.inverse.len()];
    let jacobians: Vec<_> = std::iter::once(&ship.hull)
        .chain(&ship.members)
        .enumerate()
        .map(|(slot, body)| {
            let (v, w) = block.jacobian(path(&ship.rig, slot), body.center());
            let load = loads[slot];
            for ((total, a), b) in impulse.iter_mut().zip(&v).zip(&w) {
                *total += a.dot(load.linear) + b.dot(load.angular);
            }
            (v, w)
        })
        .collect();
    let mut rates = dynamics::apply(&block.inverse, &impulse);
    let sum = |j: &[DVec3]| j.iter().zip(&rates).map(|(&a, &x)| x * a).sum();
    let velocities = jacobians.iter().map(|(v, w)| (sum(v), sum(w))).collect();
    rates.drain(..block.axis);
    Ok(Projection { velocities, rates })
}

fn response(blocks: &[Block], jac: &[DVec3]) -> Vec<DVec3> {
    let mut result = vec![DVec3::ZERO; jac.len()];
    for b in blocks {
        let part = &jac[b.offset..b.offset + b.inverse.len()];
        if part.iter().all(|&v| v == DVec3::ZERO) {
            continue;
        }
        for (i, row) in b.inverse.iter().enumerate() {
            result[b.offset + i] = row.iter().zip(part).map(|(&a, &x)| a * x).sum();
        }
    }
    result
}

struct Layout<'a> {
    owners: Vec<(usize, usize)>,
    bodies: Vec<Body>,
    trees: Vec<&'a LocalTree>,
    blocks: Vec<Block>,
    rates: Vec<f64>,
}

impl<'a> Layout<'a> {
    fn new(units: &[Unit<'a>]) -> Result<Self, Error> {
        let mut rates = Vec::new();
        let mut blocks = Vec::new();
        let mut bodies = Vec::new();
        let mut trees = Vec::new();
        let mut owners = Vec::new();
        for (k, u) in units.iter().enumerate() {
            let f = u.rig().frame(&u.motion.angles);
            let group = u.bodies(&f);
            blocks.push(Block::new(
                u.rig(),
                &f,
                &group[0],
                &group[1..],
                rates.len(),
            )?);
            if !u.hull.prescribed {
                rates.extend(u.hull.linear.to_array());
                rates.extend(u.hull.angular.to_array());
            }
            rates.extend(&u.motion.rates);
            for (slot, b) in group.into_iter().enumerate() {
                owners.push((k, slot));
                trees.push(u.rig().tree(slot));
                bodies.push(b);
            }
        }
        Ok(Self {
            owners,
            bodies,
            trees,
            blocks,
            rates,
        })
    }

    fn constraints(&self, units: &[Unit<'a>]) -> Result<Vec<Row>, Error> {
        let mut rows = Vec::new();
        let n = self.rates.len();
        for (k, u) in units.iter().enumerate() {
            for (i, node) in u.rig().nodes.iter().enumerate() {
                let Some([lo, hi]) = node.joint.mount.limits else {
                    continue;
                };
                let q = u.motion.angles[i];
                let normal = if q <= lo {
                    DVec3::X
                } else if q >= hi {
                    -DVec3::X
                } else {
                    continue;
                };
                let ix = self.blocks[k].axis + i;
                let mut jac = vec![DVec3::ZERO; n];
                jac[ix] = DVec3::X;
                let delta = response(&self.blocks, &jac);
                rows.push(
                    Row::coupled(Source::Bound(ix), jac, normal, delta, DVec3::ZERO)
                        .ok_or(Error::UnsafeStep)?,
                );
            }
        }
        let mut contacts = Vec::new();
        let mut hits = Vec::new();
        for a in 0..self.bodies.len() {
            let left = self.trees[a];
            let Some(bound) = left.bounds() else { continue };
            let l = &self.bodies[a];
            for b in a + 1..self.bodies.len() {
                let r = &self.bodies[b];
                if l.prescribed && r.prescribed {
                    continue;
                }
                let right = self.trees[b];
                let Some(other) = right.bounds() else {
                    continue;
                };
                let relative = Pose::between(l.pose, r.pose);
                if !other
                    .world(relative)
                    .expanded(RIGID_CONTACT_M)
                    .intersects(bound)
                {
                    continue;
                }
                for (cb, leaf) in right.colliders().iter().enumerate() {
                    left.ordered(
                        Aabb::from(leaf).world(relative).expanded(RIGID_CONTACT_M),
                        0,
                        &mut hits,
                    );
                    while let Some(ca) = hits.pop() {
                        let item = &left.colliders()[ca];
                        let gap = contact::separation(
                            &Shape::new(l.pose, item),
                            &Shape::new(r.pose, leaf),
                        )
                        .gap;
                        if gap < -PENETRATION_M {
                            return Err(Error::Interference);
                        }
                        let scale = l
                            .pose
                            .translation
                            .abs()
                            .max(r.pose.translation.abs())
                            .max_element()
                            + Aabb::from(item).radius(DVec3::ZERO)
                            + Aabb::from(leaf).radius(DVec3::ZERO);
                        if gap <= (64. * f64::EPSILON * (1. + scale)).min(PENETRATION_M) {
                            let (owner, sa) = self.owners[a];
                            let (other, sb) = self.owners[b];
                            // 同根轴向贴合与扫掠使用同一分离证明，避免把舍入级力臂当作可传力的法向自由度。
                            if owner == other
                                && units[owner].rig().axially_clear(
                                    Pair {
                                        a: sa,
                                        b: sb,
                                        ca,
                                        cb,
                                    },
                                    &units[owner].motion.angles,
                                )
                            {
                                continue;
                            }
                            // 机构扫掠按零间隙分段，不能让尚在刚体预留带内的下一条棱提前施力。
                            collect_patch(
                                &self.bodies,
                                Pair { a, b, ca, cb },
                                left,
                                right,
                                None,
                                &mut contacts,
                                contact::touching,
                            );
                        }
                    }
                }
            }
        }
        contact::merge_supports(&mut contacts, &self.bodies, |i| self.trees[i], None);
        for c in contacts {
            let mut jac = vec![DVec3::ZERO; n];
            let mut bias = DVec3::ZERO;
            for (slot, sign) in [(c.pair.a, -1.), (c.pair.b, 1.)] {
                let (k, part) = self.owners[slot];
                let u = &units[k];
                let block = &self.blocks[k];
                if u.hull.prescribed {
                    bias += sign * u.hull.linear;
                }
                let (v, _) = block.jacobian(path(u.rig(), part), c.point);
                for (x, y) in jac[block.offset..].iter_mut().zip(v) {
                    *x += sign * y;
                }
            }
            let delta = response(&self.blocks, &jac);
            if let Some(row) = Row::coupled(Source::Face(c), jac, c.normal, delta, bias) {
                rows.push(row);
            } else if c.normal.dot(bias) < 0. {
                return Err(Error::UnsafeStep);
            }
        }
        Ok(rows)
    }
}

impl Pose {
    fn between(a: Self, b: Self) -> Self {
        Self {
            translation: a.local(b.translation),
            rotation: (a.rotation.conjugate() * b.rotation).normalize(),
        }
    }
}

pub(super) fn resolve(units: &mut [Unit<'_>], time: f64, out: &mut GroupStep) -> Result<(), Error> {
    let mut layout = Layout::new(units)?;
    let mut rows = layout.constraints(units)?;
    let before = layout.rates.clone();
    if rows.iter().all(|r| r.feasible(&layout.rates)) {
        return Ok(());
    }
    constraints::solve(&mut rows, &mut layout.rates, &before)?;
    let mut direct = vec![false; units.len()];
    let mut loss = 0.;
    for row in rows.iter().filter(|r| r.pressure > 0.) {
        let j = row.pressure * row.normal + row.shear;
        // 规定基座可以做功。耗散按双方的相对点速积分，不对世界系动能差取绝对值。
        loss -= 0.5 * j.dot(row.velocity(&before) + row.velocity(&layout.rates));
        match row.source {
            Source::Bound(index) => {
                let (k, b) = layout
                    .blocks
                    .iter()
                    .enumerate()
                    .rfind(|(_, b)| b.axis <= index)
                    .ok_or(Error::UnsafeStep)?;
                out.limits.push(Limit {
                    id: units[k].commands[index - b.axis].id,
                    time,
                    impulse: j.x,
                });
            }
            Source::Face(c) => {
                let (a, b) = (c.pair.a, c.pair.b);
                let external = layout.owners[a].0 != layout.owners[b].0;
                for (i, impulse) in [(a, -j), (b, j)] {
                    let (k, slot) = layout.owners[i];
                    let u = &mut units[k];
                    if let Some(spin) = &mut u.loose_spin {
                        *spin += (c.point - u.hull.center()).cross(impulse);
                    }
                    let load = Load {
                        linear: impulse,
                        angular: (c.point - u.reference(time)).cross(impulse),
                    };
                    u.loads[slot] = u.loads[slot].plus(load);
                    if external {
                        u.external = u.external.plus(load);
                        direct[k] = true;
                    }
                }
                out.contacts.push(ContactDiagnostic {
                    first: layout.bodies[a].id,
                    second: layout.bodies[b].id,
                    time,
                    point: c.point,
                    normal: row.normal,
                    penetration: c.depth,
                    normal_impulse: row.pressure,
                    friction_impulse: row.shear,
                });
            }
        }
    }
    if !loss.is_finite() || loss < -super::SOLVER_DELTA_MPS {
        return Err(Error::UnsafeStep);
    }
    out.impact_j += loss.max(0.);
    for (k, u) in units.iter_mut().enumerate() {
        let block = &layout.blocks[k];
        let rates = &layout.rates[block.offset..];
        if !u.hull.prescribed {
            let mut next = u.hull.clone();
            next.linear = DVec3::from_slice(rates);
            next.angular = DVec3::from_slice(&rates[3..]);
            if direct[k] {
                u.hull = next;
            } else {
                u.react(next);
            }
        }
        u.motion
            .rates
            .copy_from_slice(&layout.rates[block.axis..block.axis + u.commands.len()]);
    }
    Ok(())
}

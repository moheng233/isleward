use super::{
    Articulation, DMat3, DVec3, Error, Frame, GroupStep, Load, Pose, Row, Ship, Source, System,
    Unit, dynamics,
};
use crate::{
    Body,
    broad_phase::{Aabb, Pair},
    solver::{
        ContactDiagnostic, FRICTION, LocalTree, PENETRATION_M, REST_FRICTION_LIMIT,
        RIGID_CONTACT_M, SOLVER_DELTA_MPS, SOLVER_ITERATIONS,
        articulation::Limit,
        collect_patch,
        contact::{self, Shape},
        friction,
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

struct Face {
    pair: (usize, usize),
    normal: DVec3,
    speed: f64,
    points: Vec<usize>,
}

impl Face {
    // 当轴系限制了滑动方向，摩擦也会改变闭合速度；沿预测滑向一次解出锥边界上的压力。
    fn sliding(
        &self,
        rows: &mut [Row],
        rates: &mut [f64],
        normal_jac: &[f64],
        closing: f64,
    ) -> bool {
        let mut response = vec![0.; rates.len()];
        for &i in &self.points {
            let r = &mut rows[i];
            let Some(direction) = r.shear.try_normalize() else {
                return false;
            };
            r.shear = direction * FRICTION;
            r.apply(&mut response, self.normal + r.shear);
        }
        let pressure = closing / dynamics::dot(normal_jac, &response);
        if !pressure.is_finite() || pressure <= 0. {
            return false;
        }
        let mut candidate = rates.to_vec();
        for &i in &self.points {
            let r = &mut rows[i];
            r.pressure = pressure;
            r.shear *= pressure;
            r.apply(&mut candidate, self.normal * pressure + r.shear);
        }
        if !rows.iter().all(|r| r.feasible(&candidate)) {
            return false;
        }
        rates.copy_from_slice(&candidate);
        true
    }

    // 沿各点相反滑向同时施力，按共同滑移模态的有效质量限制到粘着，逐点裁到库仑锥。
    fn friction(&self, rows: &mut [Row], rates: &mut [f64]) {
        let mut jac = vec![0.; rates.len()];
        let mut response = jac.clone();
        let mut speed = 0.;
        for &i in &self.points {
            let r = &mut rows[i];
            let slip = r.velocity(rates).reject_from_normalized(r.normal);
            if slip.length() <= super::SOLVER_DELTA_MPS {
                continue;
            }
            r.shear = -slip.normalize() * FRICTION * r.pressure;
            speed -= r.shear.dot(slip);
            for k in 0..rates.len() {
                jac[k] += r.jac[k].dot(r.shear);
                response[k] += r.response[k].dot(r.shear);
            }
        }
        if speed == 0. {
            return;
        }
        let scale = (speed / dynamics::dot(&jac, &response)).clamp(0., 1.);
        for &i in &self.points {
            rows[i].shear *= scale;
        }
        for (r, x) in rates.iter_mut().zip(response) {
            *r += scale * x;
        }
    }
}

// 同一支面上闭合最快的极点先试等压合力。只在全部原始点都满足互补和摩擦条件时接受。
fn face_solution(rows: &mut [Row], rates: &mut [f64]) -> Option<()> {
    let mut sets: Vec<Face> = Vec::new();
    for (i, r) in rows.iter().enumerate() {
        let Source::Face(c) = r.source else {
            return None;
        };
        let speed = r.normal.dot(r.velocity(rates));
        if speed > super::SOLVER_DELTA_MPS {
            continue;
        }
        let pair = (c.pair.a, c.pair.b);
        if let Some(s) = sets
            .iter_mut()
            .find(|s| s.pair == pair && s.normal == r.normal)
        {
            if speed < s.speed - super::SOLVER_DELTA_MPS {
                s.points.clear();
                s.speed = speed;
            }
            if speed <= s.speed + super::SOLVER_DELTA_MPS {
                s.points.push(i);
            }
        } else {
            sets.push(Face {
                pair,
                normal: r.normal,
                speed,
                points: vec![i],
            });
        }
    }
    let mut response = Vec::new();
    let mut jac = Vec::new();
    let mut rhs = Vec::new();
    for Face {
        normal: n,
        points: group,
        ..
    } in &sets
    {
        let weight = 1. / group.len() as f64;
        let mut x = vec![0.; rates.len()];
        let mut y = x.clone();
        let mut speed = 0.;
        for &i in group {
            speed += rows[i].velocity(rates).dot(*n) * weight;
            for k in 0..rates.len() {
                x[k] += rows[i].jac[k].dot(*n) * weight;
                y[k] += rows[i].response[k].dot(*n) * weight;
            }
        }
        jac.push(x);
        response.push(y);
        rhs.push(-speed);
    }
    let a = jac
        .iter()
        .map(|x| response.iter().map(|y| dynamics::dot(x, y)).collect())
        .collect();
    let closing = rhs.first().copied()?;
    let j = dynamics::solve(&dynamics::cholesky(a).ok()?, rhs);
    if j.iter().any(|&v| v < 0. || !v.is_finite()) {
        return None;
    }
    let mut candidate = rates.to_vec();
    for (v, column) in j.iter().zip(response) {
        for (w, r) in candidate.iter_mut().zip(column) {
            *w += v * r;
        }
    }
    for (v, face) in j.iter().zip(&sets) {
        for &i in &face.points {
            rows[i].pressure = *v / face.points.len() as f64;
        }
        face.friction(rows, &mut candidate);
    }
    if rows.iter().all(|r| r.feasible(&candidate)) {
        rates.copy_from_slice(&candidate);
        return Some(());
    }
    if let [face] = sets.as_slice()
        && face.sliding(rows, rates, &jac[0], closing)
    {
        return Some(());
    }
    for r in rows {
        r.pressure = 0.;
        r.shear = DVec3::ZERO;
    }
    None
}

// 粘着时接触点速度同时归零。取冲量 Jx 消去冗余自应力，按 Jᵀ(J M⁻¹ Jᵀ)J 解广义坐标，
// 再回到所有原始接触点复核；不能以合力矩可行替代逐点摩擦锥。
fn stick(rows: &mut [Row], before: &[f64], rates: &mut [f64], warm: bool) -> Option<()> {
    let n = before.len();
    if n > 96 || rows.iter().any(|r| matches!(r.source, Source::Bound(_))) {
        return None;
    }
    let mut gram = vec![vec![0.; n]; n];
    let mut response = gram.clone();
    let mut rhs = vec![0.; n];
    let active = |r: &Row| !warm || r.shear.length() < REST_FRICTION_LIMIT * r.pressure;
    for r in rows.iter().filter(|r| active(r)) {
        let v = r.velocity(before);
        for (i, &a) in r.jac.iter().enumerate() {
            if a == DVec3::ZERO {
                continue;
            }
            rhs[i] -= a.dot(v);
            for j in 0..n {
                gram[i][j] += a.dot(r.jac[j]);
                response[i][j] += a.dot(r.response[j]);
            }
        }
    }
    let mut matrix = vec![vec![0.; n + 1]; n];
    for (i, line) in matrix.iter_mut().enumerate() {
        for j in 0..n {
            line[j] = dynamics::dot(&gram[i], &response[j]);
        }
        line[n] = rhs[i];
    }
    let x = friction::eliminate(&mut matrix)?;
    rates.copy_from_slice(before);
    for r in rows.iter_mut().filter(|r| active(r)) {
        let impulse: DVec3 = r.jac.iter().zip(&x).map(|(a, &k)| *a * k).sum();
        if warm {
            r.pressure += r.normal.dot(impulse);
            r.shear += impulse.reject_from_normalized(r.normal);
        } else {
            r.pressure = r.normal.dot(impulse);
            r.shear = impulse.reject_from_normalized(r.normal);
        }
        if r.pressure < 0. || r.shear.length() > FRICTION * r.pressure {
            return None;
        }
        for (w, &d) in rates.iter_mut().zip(&r.response) {
            *w += d.dot(impulse);
        }
    }
    rows.iter().all(|r| r.feasible(rates)).then_some(())
}

fn coupling(a: &Row, b: &Row) -> DMat3 {
    a.jac
        .iter()
        .zip(&b.response)
        .map(|(x, y)| DMat3::from_cols(x * y.x, x * y.y, x * y.z))
        .sum()
}

// 投影的速度残差在微滑时不能辨明摩擦方向。沿滑向及其垂线分别线性化库仑等式。
fn slip_step(row: &mut Row, v: DVec3, change: &mut [f64]) -> Option<()> {
    let n = row.normal;
    let slip = v.reject_from_normalized(n);
    let u = slip.try_normalize()?;
    let t = n.cross(u);
    let w = coupling(row, row).transpose();
    let limit = FRICTION * row.pressure;
    let derivative =
        DMat3::from_cols(w * n, u + FRICTION * n, slip.length() * t + limit * (w * t)).transpose();
    let delta = derivative.inverse()
        * DVec3::new(
            -n.dot(v),
            -u.dot(row.shear) - limit,
            -slip.length() * t.dot(row.shear),
        );
    let pressure = row.pressure + n.dot(delta);
    if !delta.is_finite() || pressure <= 0. {
        return None;
    }
    let shear = (row.shear + delta).reject_from_normalized(n).normalize() * (FRICTION * pressure);
    if !shear.is_finite() {
        return None;
    }
    row.apply(change, delta);
    row.pressure = pressure;
    row.shear = shear;
    Some(())
}

// 微滑时速度的末位舍入会放大为滑向误差。沿可写自由度消去垂直于摩擦力的剩余点速，
// 最终速度必须同时通过逐点库仑条件和从碰前速度重放冲量的核对。
fn finish_slide(rows: &[Row], before: &[f64], rates: &mut [f64], change: &[f64]) -> Option<()> {
    let mut replay = before.to_vec();
    for row in rows {
        row.apply(&mut replay, row.pressure * row.normal + row.shear);
    }
    let mut result: Vec<_> = rates.iter().zip(change).map(|(a, b)| a + b).collect();
    for r in rows {
        if r.feasible(&result) {
            continue;
        }
        let transverse = r.normal.cross(r.shear).try_normalize()?;
        let error = r.velocity(&result).dot(transverse);
        for (i, j) in r.jac.iter().enumerate() {
            let derivative = j.dot(transverse);
            if derivative == 0. {
                continue;
            }
            let old = result[i];
            let new = old - error / derivative;
            if (new - old).abs() > SOLVER_DELTA_MPS {
                continue;
            }
            result[i] = new;
            if r.feasible(&result) {
                break;
            }
            result[i] = old;
        }
    }
    if rows.iter().all(|r| {
        r.feasible(&result) && r.velocity(&result).distance(r.velocity(&replay)) <= SOLVER_DELTA_MPS
    }) {
        rates.copy_from_slice(&result);
        return Some(());
    }
    None
}

// 同一转盘的所有接触点共享角速度。用完整的 J M⁻¹ Jᵀ 复用刚体接触的粘滑切换，逐点复核原约束。
fn slide(rows: &mut [Row], before: &[f64], rates: &mut [f64]) -> Option<()> {
    let contacts = rows
        .iter()
        .map(|r| {
            let Source::Face(c) = r.source else {
                return None;
            };
            Some((c, r.inverse_mass))
        })
        .collect::<Option<Vec<_>>>()?;
    let mut work =
        friction::Coupled::new(contacts.into_iter(), |i, j| coupling(&rows[i], &rows[j]))?;
    let mut change = vec![0.; rates.len()];
    for _ in 0..SOLVER_ITERATIONS {
        let state = rows.iter().map(|r| {
            (
                r.point_velocity(&change, r.velocity(rates)),
                r.pressure * r.normal + r.shear,
            )
        });
        if let Some(next) = work.correct(state) {
            change.fill(0.);
            rates.copy_from_slice(before);
            for (r, impulse) in rows.iter_mut().zip(next) {
                r.pressure = impulse.pressure;
                r.shear = impulse.shear;
                let j = r.pressure * r.normal + r.shear;
                r.apply(rates, j);
            }
        } else {
            for r in rows.iter_mut() {
                let v = r.point_velocity(&change, r.velocity(rates));
                if r.feasible_at(v) {
                    continue;
                }
                if r.pressure > 0.
                    && r.shear.length() >= REST_FRICTION_LIMIT * r.pressure
                    && v.reject_from_normalized(r.normal).length() > SOLVER_DELTA_MPS
                    && slip_step(r, v, &mut change).is_some()
                {
                    continue;
                }
                for (w, dw) in rates.iter_mut().zip(&mut change) {
                    *w += *dw;
                    *dw = 0.;
                }
                r.normal_step(rates);
                r.shear_step(rates);
            }
        }
        if rows
            .iter()
            .all(|r| r.feasible_at(r.point_velocity(&change, r.velocity(rates))))
            && finish_slide(rows, before, rates, &change).is_some()
        {
            return Some(());
        }
    }
    None
}

pub(super) fn resolve(units: &mut [Unit<'_>], time: f64, out: &mut GroupStep) -> Result<(), Error> {
    let mut layout = Layout::new(units)?;
    let mut rows = layout.constraints(units)?;
    let before = layout.rates.clone();
    if rows.iter().all(|r| r.feasible(&layout.rates)) {
        return Ok(());
    }
    if face_solution(&mut rows, &mut layout.rates).is_none()
        && System::iterate(&mut rows, &mut layout.rates).is_err()
    {
        let mut trial = rows.clone();
        let mut rates = before.clone();
        if stick(&mut trial, &before, &mut rates, false).is_some() || {
            trial.clone_from_slice(&rows);
            stick(&mut trial, &layout.rates, &mut rates, true).is_some()
        } {
            rows = trial;
            layout.rates = rates;
        } else if slide(&mut rows, &before, &mut layout.rates).is_none() {
            return Err(Error::UnsafeStep);
        }
    }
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

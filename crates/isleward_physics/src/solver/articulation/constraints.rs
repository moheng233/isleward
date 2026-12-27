use super::{
    DMat3, DVec3, Error, SOLVER_DELTA_MPS, SOLVER_ITERATIONS, dynamics,
    impact::{Row, Source},
};
use crate::solver::{FRICTION, REST_FRICTION_LIMIT, friction};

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
            if slip.length() <= SOLVER_DELTA_MPS {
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
        if speed > SOLVER_DELTA_MPS {
            continue;
        }
        let pair = (c.pair.a, c.pair.b);
        if let Some(s) = sets
            .iter_mut()
            .find(|s| s.pair == pair && s.normal == r.normal)
        {
            if speed < s.speed - SOLVER_DELTA_MPS {
                s.points.clear();
                s.speed = speed;
            }
            if speed <= s.speed + SOLVER_DELTA_MPS {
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

fn align_slip(row: &Row, rates: &mut [f64], transverse: DVec3) -> bool {
    let error = row.velocity(rates).dot(transverse);
    for (i, j) in row.jac.iter().enumerate() {
        let derivative = j.dot(transverse);
        if derivative == 0. {
            continue;
        }
        let old = rates[i];
        let new = old - error / derivative;
        if (new - old).abs() > SOLVER_DELTA_MPS {
            continue;
        }
        rates[i] = new;
        if row.feasible(rates) {
            return true;
        }
        rates[i] = old;
    }
    false
}

// 微滑时单个自由度的末位间隔可能大于可行滑向的宽度。再试相邻舍入值与另一自由度的组合，
// 仍须逐点验证库仑条件和从碰前速度重放的冲量。
fn finish_slide(rows: &[Row], before: &[f64], rates: &mut [f64], change: &[f64]) -> Option<()> {
    let mut replay = before.to_vec();
    for row in rows {
        row.apply(&mut replay, row.pressure * row.normal + row.shear);
    }
    let mut result: Vec<_> = rates.iter().zip(change).map(|(a, b)| a + b).collect();
    'contact: for r in rows {
        if r.feasible(&result) {
            continue;
        }
        let transverse = r.normal.cross(r.shear).try_normalize()?;
        if align_slip(r, &mut result, transverse) {
            continue;
        }
        for (i, j) in r.jac.iter().enumerate() {
            if j.dot(transverse) == 0. {
                continue;
            }
            let old = result[i];
            for neighbor in [old.next_down(), old.next_up()] {
                if (neighbor - old).abs() <= SOLVER_DELTA_MPS {
                    result[i] = neighbor;
                    if align_slip(r, &mut result, transverse) {
                        continue 'contact;
                    }
                }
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
        if rows.iter().all(|r| {
            let v = r.point_velocity(&change, r.velocity(rates));
            r.feasible_at(v)
                || (r.pressure > 0.
                    && r.normal.dot(v).abs() <= SOLVER_DELTA_MPS
                    && r.shear.dot(v) < 0.
                    && v.dot(r.normal.cross(r.shear)).abs() <= SOLVER_DELTA_MPS * r.shear.length())
        }) && finish_slide(rows, before, rates, &change).is_some()
        {
            return Some(());
        }
    }
    None
}

fn iterate(rows: &mut [Row], rates: &mut [f64]) {
    for _ in 0..SOLVER_ITERATIONS {
        for r in rows.iter_mut() {
            r.normal_step(rates);
        }
        for r in rows.iter_mut() {
            r.shear_step(rates);
        }
        if !rows.iter().all(|r| r.feasible(rates)) {
            continue;
        }
        // 触限轴必须精确落在边界的切空间，否则一个向外的舍入尾数会令下一安全时段为零。
        for row in rows.iter() {
            if let Source::Bound(i) = row.source
                && row.pressure > 0.
            {
                rates[i] = 0.;
            }
        }
        if rows.iter().all(|r| r.feasible(rates)) {
            break;
        }
    }
}

fn settle(rows: &[Row], rates: &mut [f64], before: &[f64]) -> bool {
    let mut rest = rates.to_vec();
    for (i, w) in rest.iter_mut().enumerate() {
        if w.abs() <= SOLVER_DELTA_MPS
            && w.abs() < before[i].abs()
            && rows
                .iter()
                .any(|r| r.pressure > 0. && r.jac[i] != DVec3::ZERO)
        {
            *w = 0.;
        }
    }
    if rows.iter().all(|r| r.feasible(&rest)) {
        rates.copy_from_slice(&rest);
        return true;
    }
    rows.iter().all(|r| r.feasible(rates))
}

// 共线支撑的法向速度由两端确定。端点试解仍须满足所有原始点，未受力处允许分离。
fn supporting_pair(rows: &[Row]) -> Option<[usize; 2]> {
    if rows.len() < 3 {
        return None;
    }
    let active = rows
        .iter()
        .enumerate()
        .filter(|(_, r)| r.pressure > 0.)
        .map(|(i, r)| {
            let Source::Face(c) = r.source else {
                return None;
            };
            Some((i, c))
        })
        .collect::<Option<Vec<_>>>()?;
    if let [(i, _), (j, _)] = active.as_slice() {
        return Some([*i, *j]);
    }
    let (_, a) = active.first()?;
    let far = |p: DVec3| {
        active.iter().max_by(|(_, a), (_, b)| {
            a.point
                .distance_squared(p)
                .total_cmp(&b.point.distance_squared(p))
        })
    };
    let (i, x) = far(a.point)?;
    let (j, y) = far(x.point)?;
    let axis = (y.point - x.point).try_normalize()?;
    active
        .iter()
        .all(|(_, c)| {
            c.pair.a == a.pair.a
                && c.pair.b == a.pair.b
                && c.normal == a.normal
                && (c.point - x.point).cross(axis).length() <= crate::precision::HULL_MERGE_M
        })
        .then_some([*i, *j])
}

fn retry_pair(rows: &mut [Row], rates: &mut [f64], before: &[f64]) -> Option<()> {
    let [i, j] = supporting_pair(rows)?;
    let mut pair = [rows[i].clone(), rows[j].clone()];
    for r in &mut pair {
        r.pressure = 0.;
        r.shear = DVec3::ZERO;
    }
    let mut result = before.to_vec();
    solve_all(&mut pair, &mut result, before).ok()?;
    for r in &mut *rows {
        r.pressure = 0.;
        r.shear = DVec3::ZERO;
    }
    [rows[i], rows[j]] = pair;
    if !rows.iter().all(|r| r.feasible(&result)) {
        return None;
    }
    rates.copy_from_slice(&result);
    Some(())
}

pub(super) fn solve(rows: &mut [Row], rates: &mut [f64], before: &[f64]) -> Result<(), Error> {
    solve_all(rows, rates, before).or_else(|err| retry_pair(rows, rates, before).ok_or(err))
}

fn solve_all(rows: &mut [Row], rates: &mut [f64], before: &[f64]) -> Result<(), Error> {
    if face_solution(rows, rates).is_none() {
        iterate(rows, rates);
    }
    if settle(rows, rates, before) {
        // 短力臂会将合格的点速残差放大为持续的轴速。仅用粘着点的剩余速度重算冲量，保留自由方向。
        if rows.iter().any(|r| {
            r.shear.length() < REST_FRICTION_LIMIT * r.pressure
                && r.velocity(rates).dot(r.normal) < 0.
        }) {
            let mut trial = rows.to_vec();
            let mut candidate = rates.to_vec();
            if stick(&mut trial, rates, &mut candidate, true).is_some()
                && settle(&trial, &mut candidate, before)
            {
                rows.swap_with_slice(&mut trial);
                rates.copy_from_slice(&candidate);
            }
        }
        return Ok(());
    }
    let mut trial = rows.to_vec();
    let mut candidate = before.to_vec();
    if stick(&mut trial, before, &mut candidate, false).is_some() || {
        trial.clone_from_slice(rows);
        stick(&mut trial, rates, &mut candidate, true).is_some()
    } {
        rows.swap_with_slice(&mut trial);
        rates.copy_from_slice(&candidate);
    } else if slide(rows, before, rates).is_none() {
        trial.clone_from_slice(rows);
        let mut replay = before.to_vec();
        for r in rows.iter() {
            r.apply(&mut replay, r.pressure * r.normal + r.shear);
        }
        stick(&mut trial, &replay, &mut candidate, true).ok_or(Error::UnsafeStep)?;
        rows.swap_with_slice(&mut trial);
        rates.copy_from_slice(&candidate);
    }
    settle(rows, rates, before)
        .then_some(())
        .ok_or(Error::UnsafeStep)
}

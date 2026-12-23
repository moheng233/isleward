use super::{
    Body, CORRECTION_RESIDUAL_M, Constraint, DVec3, FRICTION, PENETRATION_M, SOLVER_DELTA_MPS,
    SOLVER_ITERATIONS, SUPPORT_IMPULSE_NS, SolverBody, SupportCache, support::Chains,
};
use glam::DQuat;

fn root(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

fn groups(contacts: &[Constraint], bodies: &[Body]) -> Vec<Vec<usize>> {
    let mut parent: Vec<_> = (0..bodies.len()).collect();
    for c in contacts {
        let (a, b) = (c.pair.a, c.pair.b);
        if !bodies[a].prescribed && !bodies[b].prescribed {
            let i = root(&mut parent, a);
            let j = root(&mut parent, b);
            parent[i.max(j)] = i.min(j);
        }
    }
    let mut indices = vec![usize::MAX; bodies.len()];
    let mut sets = Vec::new();
    for (i, c) in contacts.iter().enumerate() {
        let mut body = c.pair.a;
        if bodies[body].prescribed {
            body = c.pair.b;
        }
        let group = &mut indices[root(&mut parent, body)];
        if *group == usize::MAX {
            *group = sets.len();
            sets.push(Vec::new());
        }
        sets[*group].push(i);
    }
    sets
}

#[derive(Clone, Copy, Default)]
struct Change {
    linear: DVec3,
    angular: DVec3,
}

impl Change {
    fn add(&mut self, state: &SolverBody, arm: DVec3, impulse: DVec3) {
        self.linear += impulse * state.inv_mass;
        self.angular += state.inv_inertia * arm.cross(impulse);
    }

    fn at(self, arm: DVec3) -> DVec3 {
        self.linear + self.angular.cross(arm)
    }
}

struct Row {
    a: usize,
    b: usize,
    ra: DVec3,
    rb: DVec3,
    normal: DVec3,
    target: f64,
    active: bool,
    impulse: f64,
    residual: f64,
    direction: f64,
    response: f64,
}

impl Row {
    fn new(c: &Constraint, bodies: &[Body], target: f64) -> Self {
        let (a, b) = (c.pair.a, c.pair.b);
        Self {
            a,
            b,
            ra: c.point - bodies[a].center(),
            rb: c.point - bodies[b].center(),
            normal: c.normal,
            target,
            active: true,
            impulse: 0.,
            residual: target,
            direction: target,
            response: 0.,
        }
    }
}

// 只算 J M⁻¹ Jᵀ 与向量的积。共面四角本就线性相关，不能假定矩阵可逆。
fn project(rows: &mut [Row], state: &[SolverBody], delta: &mut [Change], value: fn(&Row) -> f64) {
    for r in rows.iter() {
        delta[r.a] = Change::default();
        delta[r.b] = Change::default();
    }
    for r in rows.iter() {
        let j = value(r) * r.normal;
        delta[r.a].add(&state[r.a], r.ra, -j);
        delta[r.b].add(&state[r.b], r.rb, j);
    }
    for r in rows {
        r.response = r.normal.dot(delta[r.b].at(r.rb) - delta[r.a].at(r.ra));
    }
}

fn bilateral(rows: &mut [Row], state: &[SolverBody], delta: &mut [Change], tolerance: f64) -> bool {
    let mut norm = 0.;
    for r in rows.iter_mut() {
        r.impulse = 0.;
        r.residual = if r.active { r.target } else { 0. };
        r.direction = r.residual;
        norm += r.residual * r.residual;
    }
    for _ in 0..(2 * rows.len()).min(64) {
        if norm <= tolerance * tolerance {
            break;
        }
        project(rows, state, delta, |r| r.direction);
        let denom: f64 = rows.iter().map(|r| r.direction * r.response).sum();
        if denom <= 0. || !denom.is_finite() {
            return false;
        }
        let step = norm / denom;
        let mut next = 0.;
        for r in rows.iter_mut().filter(|r| r.active) {
            r.impulse += step * r.direction;
            r.residual -= step * r.response;
            next += r.residual * r.residual;
        }
        for r in rows.iter_mut().filter(|r| r.active) {
            r.direction = r.residual + next / norm * r.direction;
        }
        norm = next;
    }
    project(rows, state, delta, |r| r.impulse);
    rows.iter().all(|r| {
        let error = r.response - r.target;
        r.impulse.is_finite()
            && error.is_finite()
            && error >= -tolerance
            && (!r.active || error <= tolerance)
    })
}

fn solve(rows: &mut [Row], state: &[SolverBody], delta: &mut [Change], tolerance: f64) -> bool {
    // 只在逐点互补条件成立时采用初解；活动集退化时交还完整的顺序求解器。
    for _ in 0..=rows.len().min(8) {
        if !bilateral(rows, state, delta, tolerance) {
            return false;
        }
        if let Some(release) = rows
            .iter_mut()
            .filter(|r| r.impulse < 0.)
            .min_by(|a, b| a.impulse.total_cmp(&b.impulse))
        {
            release.active = false;
            continue;
        }
        return true;
    }
    false
}

fn stick(rows: &mut Vec<Row>, bodies: &[Body], state: &[SolverBody], delta: &mut [Change]) -> bool {
    let count = rows.len();
    let mut needs_friction = false;
    for r in rows.iter().filter(|r| r.impulse > SUPPORT_IMPULSE_NS) {
        let velocity = |i: usize, arm: DVec3| {
            bodies[i].linear + bodies[i].angular.cross(arm) + delta[i].at(arm)
        };
        needs_friction |=
            velocity(r.a, r.ra).distance_squared(velocity(r.b, r.rb)) > SOLVER_DELTA_MPS.powi(2);
    }
    if !needs_friction {
        return false;
    }
    for i in 0..count {
        rows[i].active = rows[i].impulse > SUPPORT_IMPULSE_NS;
        if !rows[i].active {
            continue;
        }
        let u = rows[i].normal.any_orthonormal_vector();
        for normal in [u, rows[i].normal.cross(u)] {
            let r = &rows[i];
            let velocity = |i: usize, arm| bodies[i].linear + bodies[i].angular.cross(arm);
            let target = (velocity(r.a, r.ra) - velocity(r.b, r.rb)).dot(normal);
            rows.push(Row {
                normal,
                target,
                ..*r
            });
        }
    }
    if !bilateral(rows, state, delta, SOLVER_DELTA_MPS) {
        return false;
    }
    rows[..count]
        .iter()
        .filter(|r| r.active)
        .zip(rows[count..].as_chunks::<2>().0)
        .all(|(r, [u, v])| u.impulse.hypot(v.impulse) <= FRICTION * r.impulse)
}

fn project_pose(rows: &mut [Row], state: &[SolverBody], delta: &mut [Change]) {
    for r in rows.iter_mut() {
        r.impulse = 0.;
        delta[r.a] = Change::default();
        delta[r.b] = Change::default();
    }
    for _ in 0..SOLVER_ITERATIONS {
        let mut changed = false;
        for r in rows.iter_mut() {
            let moved = r.normal.dot(delta[r.b].at(r.rb) - delta[r.a].at(r.ra));
            let error = r.target - moved;
            if error.abs() <= CORRECTION_RESIDUAL_M || (error < 0. && r.impulse == 0.) {
                continue;
            }
            let inverse = state[r.a].response(r.ra, r.normal) + state[r.b].response(r.rb, r.normal);
            let next = (r.impulse + error / inverse).max(0.);
            let d = (next - r.impulse) * r.normal;
            r.impulse = next;
            delta[r.a].add(&state[r.a], r.ra, -d);
            delta[r.b].add(&state[r.b], r.rb, d);
            changed = true;
        }
        if !changed {
            break;
        }
    }
}

pub(super) fn correct_pose(contacts: &[Constraint], bodies: &mut [Body], state: &[SolverBody]) {
    let mut delta = vec![Change::default(); bodies.len()];
    let mut rows = Vec::new();
    for group in groups(contacts, bodies) {
        if !group.iter().any(|&i| contacts[i].depth > PENETRATION_M) {
            continue;
        }
        rows.clear();
        rows.extend(group.iter().map(|&i| {
            let c = &contacts[i];
            Row::new(c, bodies, c.depth)
        }));
        if !solve(&mut rows, state, &mut delta, CORRECTION_RESIDUAL_M) {
            project_pose(&mut rows, state, &mut delta);
        }

        // 线性化的转角只用于分配位姿修正；用两侧真实锚点旋转后的距离消掉余量。
        for r in &mut rows {
            let offset = r.normal * (0.5 * r.target);
            let orbit = |i: usize, arm| DQuat::from_scaled_axis(delta[i].angular) * arm - arm;
            r.target -= r
                .normal
                .dot(orbit(r.b, r.rb - offset) - orbit(r.a, r.ra + offset));
        }
        for _ in 0..SOLVER_ITERATIONS {
            let mut changed = false;
            for r in &rows {
                let remaining = r.target - r.normal.dot(delta[r.b].linear - delta[r.a].linear);
                if remaining <= CORRECTION_RESIDUAL_M {
                    continue;
                }
                let d = r.normal * (remaining / (state[r.a].inv_mass + state[r.b].inv_mass));
                delta[r.a].linear -= d * state[r.a].inv_mass;
                delta[r.b].linear += d * state[r.b].inv_mass;
                changed = true;
            }
            if !changed {
                break;
            }
        }
    }
    for (b, ds) in bodies.iter_mut().zip(delta) {
        if ds.angular == DVec3::ZERO {
            b.pose.translation += ds.linear;
            continue;
        }
        let center = b.center() + ds.linear;
        b.pose.rotation = (DQuat::from_scaled_axis(ds.angular) * b.pose.rotation).normalize();
        b.pose.translation = center - b.pose.rotation * b.mass.center;
    }
}

fn restore(
    group: &[usize],
    contacts: &mut [Constraint],
    bodies: &[Body],
    state: &[SolverBody],
    delta: &mut [Change],
    history: &mut SupportCache,
) -> bool {
    for &i in group {
        let c = &mut contacts[i];
        if !history.take(c, bodies) {
            return false;
        }
        let j = c.j * c.normal + c.friction;
        for (k, load) in [(c.pair.a, -j), (c.pair.b, j)] {
            delta[k].add(&state[k], c.point - bodies[k].center(), load);
        }
    }
    // 一侧撤撑或变载会改变整组解。试算必须同时消除法向闭合和切向滑移。
    group.iter().all(|&i| {
        let c = &contacts[i];
        let after =
            |k: usize| bodies[k].velocity_at(c.point) + delta[k].at(c.point - bodies[k].center());
        after(c.pair.a).distance_squared(after(c.pair.b)) <= SOLVER_DELTA_MPS.powi(2)
    })
}

pub(super) fn seed(
    contacts: &mut [Constraint],
    bodies: &mut [Body],
    state: &[SolverBody],
    mut history: Option<&mut SupportCache>,
    chains: &mut Chains,
) -> usize {
    let mut warm = 0;
    let cached = history.as_ref().is_some_and(|h| !h.is_empty());
    let duration = history.as_ref().map(|h| h.duration);
    if contacts.is_empty()
        || (contacts[0].pair == contacts.last().unwrap().pair && !contacts[0].steady)
    {
        return 0;
    }
    let mut delta = Vec::new();
    let mut rows = Vec::new();
    for group in groups(contacts, bodies) {
        if cached && contacts[group[0]].steady {
            delta.resize(bodies.len(), Change::default());
            for &i in &group {
                let p = contacts[i].pair;
                delta[p.a] = Change::default();
                delta[p.b] = Change::default();
            }
            if restore(
                &group,
                contacts,
                bodies,
                state,
                &mut delta,
                history.as_deref_mut().unwrap(),
            ) {
                warm += group.len();
                commit(group, contacts, bodies, &mut delta, duration, chains);
                continue;
            }
            for &i in &group {
                contacts[i].j = 0.;
                contacts[i].friction = DVec3::ZERO;
            }
        }
        if group.len() == 1
            || (contacts[group[0]].pair == contacts[*group.last().unwrap()].pair
                && !group.iter().all(|&i| contacts[i].steady))
        {
            continue;
        }
        rows.clear();
        rows.extend(group.iter().map(|&i| {
            let c = &contacts[i];
            let v = bodies[c.pair.a].velocity_at(c.point) - bodies[c.pair.b].velocity_at(c.point);
            Row::new(c, bodies, v.dot(c.normal))
        }));
        if !rows.iter().any(|r| r.target > SOLVER_DELTA_MPS) {
            continue;
        }
        delta.resize(bodies.len(), Change::default());
        if !solve(&mut rows, state, &mut delta, SOLVER_DELTA_MPS) {
            continue;
        }
        let mut tangents = None;
        if contacts[group[0]].pair != contacts[*group.last().unwrap()].pair {
            for (row, &index) in rows.iter().zip(&group) {
                contacts[index].j = row.impulse;
            }
            if stick(&mut rows, bodies, state, &mut delta) {
                tangents = Some(rows[group.len()..].as_chunks::<2>().0.iter());
            } else if rows.len() != group.len() {
                rows.truncate(group.len());
                for (row, &index) in rows.iter_mut().zip(&group) {
                    row.impulse = contacts[index].j;
                }
                project(&mut rows, state, &mut delta, |r| r.impulse);
            }
        }
        for (row, &index) in rows.iter().zip(&group) {
            contacts[index].j = row.impulse;
            if row.active
                && let Some(t) = &mut tangents
            {
                let [u, v] = t.next().unwrap();
                contacts[index].friction = u.impulse * u.normal + v.impulse * v.normal;
            }
        }
        commit(group, contacts, bodies, &mut delta, duration, chains);
    }
    warm
}

fn commit(
    group: Vec<usize>,
    contacts: &[Constraint],
    bodies: &mut [Body],
    delta: &mut [Change],
    duration: Option<f64>,
    chains: &mut Chains,
) {
    let base = duration.and_then(|dt| Chains::base(&group, contacts, bodies, dt));
    for &i in &group {
        let p = contacts[i].pair;
        for k in [p.a, p.b] {
            let update = std::mem::take(&mut delta[k]);
            if update.linear != DVec3::ZERO || update.angular != DVec3::ZERO {
                bodies[k].sleeping = false;
            }
            bodies[k].linear += update.linear;
            bodies[k].angular += update.angular;
        }
    }
    if let Some(base) = base {
        chains.push(base, group);
    }
}

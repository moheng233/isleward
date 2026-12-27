use super::{
    Body, BroadPhase, CORRECTION_RESIDUAL_M, Constraint, DVec3, FRICTION, PENETRATION_M, Pair,
    SOLVER_DELTA_MPS, SOLVER_ITERATIONS, SUPPORT_IMPULSE_NS, SolverBody,
    audit::{Attempt, AttemptKind, Substep},
    support::{Chains, still_relative_to},
};
use glam::DQuat;

mod transfer;

fn root(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

pub(super) fn groups(
    pairs: impl Iterator<Item = Pair> + Clone,
    bodies: &[Body],
) -> Vec<Vec<usize>> {
    let mut parent: Vec<_> = (0..bodies.len()).collect();
    for Pair { a, b, .. } in pairs.clone() {
        if !bodies[a].prescribed && !bodies[b].prescribed {
            let i = root(&mut parent, a);
            let j = root(&mut parent, b);
            parent[i.max(j)] = i.min(j);
        }
    }
    let mut indices = vec![usize::MAX; bodies.len()];
    let mut sets = Vec::new();
    for (i, p) in pairs.enumerate() {
        let mut body = p.a;
        if bodies[body].prescribed {
            body = p.b;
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

#[derive(Default)]
struct Load {
    impulse: DVec3,
    torque: DVec3,
}

impl Load {
    fn add(&mut self, r: DVec3, j: DVec3) {
        self.impulse += j;
        self.torque += r.cross(j);
    }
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
    // 同对先合力矩再乘逆惯量，避免细长体的低惯量轴放大逐点相消误差。
    for patch in rows.chunk_by(|x, y| (x.a, x.b) == (y.a, y.b)) {
        let (mut left, mut right) = (Load::default(), Load::default());
        for r in patch {
            let j = value(r) * r.normal;
            left.add(r.ra, -j);
            right.add(r.rb, j);
        }
        for (i, load) in [(patch[0].a, left), (patch[0].b, right)] {
            delta[i].linear += load.impulse * state[i].inv_mass;
            delta[i].angular += state[i].inv_inertia * load.torque;
        }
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

fn project_pose(rows: &mut [Row], state: &[SolverBody], delta: &mut [Change], iterations: usize) {
    for r in rows.iter_mut() {
        r.impulse = 0.;
        delta[r.a] = Change::default();
        delta[r.b] = Change::default();
    }
    for _ in 0..iterations {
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

pub(super) enum Fit {
    Aligned,
    Adjusted,
    Rejected,
}

pub(super) fn fit_pose(
    contacts: &[Constraint],
    bodies: &mut [Body],
    fall_time: Option<f64>,
) -> Fit {
    let state: Vec<_> = bodies.iter().map(SolverBody::of).collect();
    let mut delta = vec![Change::default(); bodies.len()];
    let mut rows: Vec<_> = contacts
        .iter()
        .map(|c| Row::new(c, bodies, c.depth))
        .collect();
    if let Some(dt) = fall_time {
        let fall = |i: usize| {
            if bodies[i].prescribed {
                DVec3::ZERO
            } else {
                bodies[i].gravity * dt * dt
            }
        };
        // 只用假想下落筛选受压角点。不能强求不共面的所有棱端同时着地。
        for r in &mut rows {
            r.target += (fall(r.a) - fall(r.b)).dot(r.normal);
        }
        project_pose(&mut rows, &state, &mut delta, 16);
        for (row, c) in rows.iter_mut().zip(contacts) {
            row.target = c.depth;
        }
        rows.retain(|row| row.impulse > 0.);
    }
    if rows.is_empty() {
        return Fit::Rejected;
    }
    if rows.iter().all(|r| r.target.abs() <= PENETRATION_M) {
        return Fit::Aligned;
    }
    // 筛选后可能有刚体不再出现在任何行中，不能带入假想下落的残差。
    delta.fill(Change::default());
    if !bilateral(&mut rows, &state, &mut delta, CORRECTION_RESIDUAL_M) {
        return Fit::Rejected;
    }
    apply_pose(bodies, delta);
    Fit::Adjusted
}

pub(super) fn correct_pose(contacts: &[Constraint], bodies: &mut [Body], state: &[SolverBody]) {
    let mut delta = vec![Change::default(); bodies.len()];
    let mut rows = Vec::new();
    for group in groups(contacts.iter().map(|c| c.pair), bodies) {
        if !group.iter().any(|&i| contacts[i].depth > PENETRATION_M) {
            continue;
        }
        rows.clear();
        rows.extend(group.iter().map(|&i| {
            let c = &contacts[i];
            Row::new(c, bodies, c.depth)
        }));
        if !solve(&mut rows, state, &mut delta, CORRECTION_RESIDUAL_M) {
            project_pose(&mut rows, state, &mut delta, SOLVER_ITERATIONS);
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
    apply_pose(bodies, delta);
}

fn apply_pose(bodies: &mut [Body], delta: Vec<Change>) {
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
    mut load: impl FnMut(&mut Constraint) -> bool,
) -> bool {
    for &i in group {
        let c = &mut contacts[i];
        if !load(c) {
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

// 平行承载面可能同时达到摩擦极限。只在逐点验证整组能共同滑行后采用锥边界解。
fn slide_seed(
    group: &[usize],
    contacts: &mut [Constraint],
    bodies: &[Body],
    state: &[SolverBody],
    delta: &mut [Change],
    rows: &[Row],
) -> bool {
    let Some(base) = rows
        .iter()
        .find(|r| bodies[r.a].prescribed || bodies[r.b].prescribed)
    else {
        return false;
    };
    let n = if bodies[base.a].prescribed {
        base.normal
    } else {
        -base.normal
    };
    if base.target <= SOLVER_DELTA_MPS
        || !rows
            .iter()
            .any(|r| !bodies[r.a].prescribed && !bodies[r.b].prescribed)
        || rows
            .iter()
            .any(|r| r.normal.cross(n).length_squared() > crate::precision::AXIS_MIN_LENGTH_SQ)
    {
        return false;
    }
    let dv = bodies[base.b].linear - bodies[base.a].linear;
    let tangent = dv.reject_from_normalized(n) * base.normal.dot(n);
    let speed = tangent.length();
    let slip = speed - FRICTION * base.target;
    if slip <= SOLVER_DELTA_MPS {
        return false;
    }
    let along = tangent / speed;
    let velocity = |i: usize, arm| {
        if bodies[i].prescribed {
            bodies[i].linear + slip * along
        } else {
            bodies[i].linear + bodies[i].angular.cross(arm)
        }
    };
    let mut load: Vec<_> = rows
        .iter()
        .map(|r| {
            let normal = r.normal - (FRICTION * r.normal.dot(n).signum()) * along;
            let target = (velocity(r.a, r.ra) - velocity(r.b, r.rb)).dot(normal);
            Row {
                normal,
                target,
                ..*r
            }
        })
        .collect();
    if !solve(&mut load, state, delta, SOLVER_DELTA_MPS)
        || !load.iter().all(|r| {
            let after = |i: usize, arm| velocity(i, arm) + delta[i].at(arm);
            after(r.a, r.ra).distance_squared(after(r.b, r.rb)) <= SOLVER_DELTA_MPS.powi(2)
        })
    {
        return false;
    }
    for (&i, r) in group.iter().zip(&load) {
        let c = &mut contacts[i];
        c.j = r.impulse;
        c.friction = (r.normal - c.normal) * c.j;
    }
    true
}

// 斜搭时沿各自法线先解会把静载变成相反的侧推。以抗重力方向分配载荷，
// 再消除各点剩余的三轴相对速度；任一点超出真实摩擦锥都交回原解。
fn gravity_seed(
    group: &[usize],
    contacts: &mut [Constraint],
    bodies: &[Body],
    state: &[SolverBody],
    delta: &mut [Change],
    rows: &[Row],
) -> bool {
    let indices = || rows.iter().flat_map(|r| [r.a, r.b]);
    if group.len() < 3 || !indices().any(|i| bodies[i].prescribed) {
        return false;
    }
    let Some(up) = indices()
        .find(|&i| !bodies[i].prescribed)
        .and_then(|i| (-bodies[i].gravity).try_normalize())
    else {
        return false;
    };
    if rows
        .iter()
        .all(|r| r.normal.cross(up).length_squared() <= crate::precision::AXIS_MIN_LENGTH_SQ)
    {
        return false;
    }
    if rows
        .iter()
        .any(|r| (1. + FRICTION * FRICTION) * r.normal.dot(up).powi(2) < 1.)
    {
        return slide_seed(group, contacts, bodies, state, delta, rows);
    }
    let velocity = |i: usize, arm| bodies[i].linear + bodies[i].angular.cross(arm);
    let mut vertical: Vec<_> = rows
        .iter()
        .map(|r| {
            let normal = up * r.normal.dot(up).signum();
            let target = (velocity(r.a, r.ra) - velocity(r.b, r.rb)).dot(normal);
            Row {
                normal,
                target,
                ..*r
            }
        })
        .collect();
    if !solve(&mut vertical, state, delta, SOLVER_DELTA_MPS) {
        return false;
    }
    let mut residual = Vec::with_capacity(3 * rows.len());
    for r in &vertical {
        if r.impulse <= SUPPORT_IMPULSE_NS {
            return false;
        }
        let dv =
            velocity(r.a, r.ra) - velocity(r.b, r.rb) + delta[r.a].at(r.ra) - delta[r.b].at(r.rb);
        for normal in [DVec3::X, DVec3::Y, DVec3::Z] {
            residual.push(Row {
                normal,
                target: dv.dot(normal),
                ..*r
            });
        }
    }
    if !bilateral(&mut residual, state, delta, SOLVER_DELTA_MPS) {
        return false;
    }
    let impulses = vertical
        .iter()
        .zip(residual.as_chunks::<3>().0)
        .map(|(p, d)| p.normal * p.impulse + DVec3::new(d[0].impulse, d[1].impulse, d[2].impulse));
    for (r, j) in rows.iter().zip(impulses.clone()) {
        let n = j.dot(r.normal);
        if n <= SUPPORT_IMPULSE_NS || (j - r.normal * n).length() > FRICTION * n {
            return false;
        }
    }
    for ((&i, r), j) in group.iter().zip(&vertical).zip(impulses) {
        let c = &mut contacts[i];
        c.j = j.dot(c.normal);
        c.friction = j - c.normal * c.j;
        let initial = r.normal * r.impulse;
        delta[r.a].add(&state[r.a], r.ra, -initial);
        delta[r.b].add(&state[r.b], r.rb, initial);
    }
    true
}

#[cfg(any(test, feature = "small-steps"))]
#[derive(Default)]
pub(super) struct Axial {
    delta: Vec<Change>,
    rows: Vec<Row>,
}

#[cfg(any(test, feature = "small-steps"))]
impl Axial {
    pub(super) fn solve(
        &mut self,
        group: &[usize],
        contacts: &mut [Constraint],
        bodies: &mut [Body],
        state: &[SolverBody],
        initial: Option<&BroadPhase>,
        chains: &mut Chains,
    ) -> Option<usize> {
        if group.iter().any(|&i| {
            let p = contacts[i].pair;
            bodies[p.a].angular != DVec3::ZERO || bodies[p.b].angular != DVec3::ZERO
        }) {
            return None;
        }
        let Self { delta, rows } = self;
        delta.resize(bodies.len(), Change::default());
        if initial.is_some() && group.iter().all(|&i| contacts[i].steady) {
            let mut warm = 0;
            for &i in group {
                let c = &contacts[i];
                warm += usize::from(c.j > 0.);
                delta[c.pair.a] = Change::default();
                delta[c.pair.b] = Change::default();
            }
            if warm != 0 && restore(group, contacts, bodies, state, delta, |_| true) {
                commit(
                    group,
                    contacts,
                    bodies,
                    Update::Delta(delta),
                    initial,
                    chains,
                );
                return Some(warm);
            }
        }
        rows.clear();
        rows.extend(group.iter().map(|&i| {
            let c = &contacts[i];
            let relative = bodies[c.pair.a].linear - bodies[c.pair.b].linear;
            Row::new(c, bodies, relative.dot(c.normal))
        }));
        let motion = transfer::solve(rows, bodies, state, delta)?;
        for (&i, row) in group.iter().zip(rows) {
            contacts[i].j = row.impulse;
            contacts[i].friction = DVec3::ZERO;
        }
        commit(
            group,
            contacts,
            bodies,
            Update::Transfer(motion),
            initial,
            chains,
        );
        Some(0)
    }
}

pub(super) fn seed(
    contacts: &mut [Constraint],
    bodies: &mut [Body],
    state: &[SolverBody],
    mut initial: Option<&mut BroadPhase>,
    chains: &mut Chains,
    mut sample: Option<&mut Substep>,
) -> (usize, Vec<Vec<usize>>) {
    let mut warm = 0;
    if contacts.is_empty() {
        return (0, Vec::new());
    }
    let mut delta = Vec::new();
    let mut rows = Vec::new();
    let islands = groups(contacts.iter().map(|c| c.pair), bodies);
    for group in &islands {
        let mut attempted = |kind, accepted| {
            if let Some(s) = &mut sample {
                s.attempts.push(Attempt {
                    kind,
                    accepted,
                    rows: group.clone(),
                });
            }
            accepted
        };
        if contacts[group[0]].steady
            && let Some(broad) = initial.as_deref_mut()
            && !broad.supports.is_empty()
        {
            delta.resize(bodies.len(), Change::default());
            for &i in group {
                let p = contacts[i].pair;
                delta[p.a] = Change::default();
                delta[p.b] = Change::default();
            }
            if attempted(
                AttemptKind::Warm,
                restore(group, contacts, bodies, state, &mut delta, |c| {
                    broad.supports.take(c, bodies)
                }),
            ) {
                warm += group.len();
                commit(
                    group,
                    contacts,
                    bodies,
                    Update::Delta(&mut delta),
                    Some(broad),
                    chains,
                );
                continue;
            }
            for &i in group {
                contacts[i].j = 0.;
                contacts[i].friction = DVec3::ZERO;
            }
        }
        if group.len() == 1 {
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
        let motion = transfer::solve(&mut rows, bodies, state, &mut delta);
        attempted(AttemptKind::Transfer, motion.is_some());
        if let Some(motion) = motion {
            for (&i, row) in group.iter().zip(&rows) {
                contacts[i].j = row.impulse;
            }
            commit(
                group,
                contacts,
                bodies,
                Update::Transfer(motion),
                initial.as_deref(),
                chains,
            );
            continue;
        }
        if contacts[group[0]].pair != contacts[*group.last().unwrap()].pair
            && (initial.is_some()
                || rows.iter().all(|r| {
                    bodies[r.a].angular == DVec3::ZERO && bodies[r.b].angular == DVec3::ZERO
                }))
            && attempted(
                AttemptKind::Gravity,
                gravity_seed(group, contacts, bodies, state, &mut delta, &rows),
            )
        {
            commit(
                group,
                contacts,
                bodies,
                Update::Delta(&mut delta),
                initial.as_deref(),
                chains,
            );
            continue;
        }
        if !attempted(
            AttemptKind::Normal,
            solve(&mut rows, state, &mut delta, SOLVER_DELTA_MPS),
        ) {
            continue;
        }
        let mut tangents = None;
        for (row, &index) in rows.iter().zip(group) {
            contacts[index].j = row.impulse;
        }
        if attempted(
            AttemptKind::Stick,
            stick(&mut rows, bodies, state, &mut delta),
        ) {
            tangents = Some(rows[group.len()..].as_chunks::<2>().0.iter());
        } else if rows.len() != group.len() {
            rows.truncate(group.len());
            for (row, &index) in rows.iter_mut().zip(group) {
                row.impulse = contacts[index].j;
            }
            project(&mut rows, state, &mut delta, |r| r.impulse);
        }
        for (row, &index) in rows.iter().zip(group) {
            contacts[index].j = row.impulse;
            if row.active
                && let Some(t) = &mut tangents
            {
                let [u, v] = t.next().unwrap();
                contacts[index].friction = u.impulse * u.normal + v.impulse * v.normal;
            }
        }
        commit(
            group,
            contacts,
            bodies,
            Update::Delta(&mut delta),
            initial.as_deref(),
            chains,
        );
    }
    if let Some(broad) = initial {
        for group in &islands {
            if group.len() < 2 || !contacts[group[0]].steady {
                continue;
            }
            let indices = || {
                group.iter().flat_map(|&i| {
                    let p = contacts[i].pair;
                    [p.a, p.b]
                })
            };
            let Some(base) = indices().find(|&k| bodies[k].prescribed) else {
                continue;
            };
            let still = |budget| {
                indices()
                    .all(|k| still_relative_to(&bodies[k], broad, k, bodies[base].linear, budget))
            };
            if still(SOLVER_DELTA_MPS) || !still(super::REST_SLIP_MPS) {
                continue;
            }
            delta.resize(bodies.len(), Change::default());
            let accepted = refine_support(group, contacts, bodies, state, &mut rows, &mut delta);
            if accepted {
                commit(
                    group,
                    contacts,
                    bodies,
                    Update::Delta(&mut delta),
                    None,
                    chains,
                );
            }
            if let Some(s) = &mut sample {
                s.attempts.push(Attempt {
                    kind: AttemptKind::Stick,
                    accepted,
                    rows: group.clone(),
                });
            }
        }
    }
    (warm, islands)
}

// 逐点切向速度可能都小于舍入预算，但沿承载链累计后整组仍在运动。
fn refine_support(
    group: &[usize],
    contacts: &mut [Constraint],
    bodies: &[Body],
    state: &[SolverBody],
    rows: &mut Vec<Row>,
    delta: &mut [Change],
) -> bool {
    rows.clear();
    for &i in group {
        let c = &contacts[i];
        if !c.steady || c.j <= SUPPORT_IMPULSE_NS {
            return false;
        }
        let dv = bodies[c.pair.a].velocity_at(c.point) - bodies[c.pair.b].velocity_at(c.point);
        rows.extend([DVec3::X, DVec3::Y, DVec3::Z].map(|normal| Row {
            normal,
            ..Row::new(c, bodies, dv.dot(normal))
        }));
    }
    if !bilateral(rows, state, delta, SOLVER_DELTA_MPS / group.len() as f64) {
        return false;
    }
    let impulses = rows
        .as_chunks::<3>()
        .0
        .iter()
        .map(|r| DVec3::new(r[0].impulse, r[1].impulse, r[2].impulse));
    for (&i, j) in group.iter().zip(impulses.clone()) {
        let c = &contacts[i];
        let n = j.dot(c.normal);
        if c.j + n <= SUPPORT_IMPULSE_NS
            || (c.friction + j - n * c.normal).length() > FRICTION * (c.j + n)
        {
            return false;
        }
    }
    for (&i, j) in group.iter().zip(impulses) {
        let c = &mut contacts[i];
        let n = j.dot(c.normal);
        c.j += n;
        c.friction += j - n * c.normal;
    }
    true
}

enum Update<'a> {
    Transfer(transfer::Motion),
    Delta(&'a mut [Change]),
}

fn commit(
    group: &[usize],
    contacts: &[Constraint],
    bodies: &mut [Body],
    mut update: Update<'_>,
    initial: Option<&BroadPhase>,
    chains: &mut Chains,
) {
    let base = initial.and_then(|broad| Chains::base(group, contacts, bodies, broad));
    for &i in group {
        let p = contacts[i].pair;
        for k in [p.a, p.b] {
            let b = &mut bodies[k];
            match &mut update {
                Update::Transfer(motion) => {
                    let v = motion.velocity(k);
                    if !b.prescribed && b.linear != v {
                        b.sleeping = false;
                        b.linear = v;
                    }
                }
                Update::Delta(delta) => {
                    let d = std::mem::take(&mut delta[k]);
                    if d.linear != DVec3::ZERO || d.angular != DVec3::ZERO {
                        b.sleeping = false;
                        b.linear += d.linear;
                        b.angular += d.angular;
                    }
                }
            }
        }
    }
    if let Some(base) = base {
        chains.push(base, group.to_vec());
    }
}

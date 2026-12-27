use super::{
    Body, BroadPhase, Collider, Constraint, ContactDiagnostic, ContactResponse, DVec3, Equilibrium,
    PENETRATION_M, REPORT_IMPULSE_NS, RIGID_CONTACT_M, Report, Rest, SOLVER_DELTA_MPS,
    SOLVER_ITERATIONS, SolverBody, Sweep, block, collect_connected_with, events::Events,
    feature_transition, friction, orbital_speed, patch_transition, safe_interval, separation,
    support, validate_step,
};

mod cache;
mod frame;
mod handoff;
mod rest;
mod seams;

#[derive(Clone, Copy, Debug)]
pub struct SmallStepConfig {
    pub substeps: usize,
    pub iterations: usize,
    pub warm_start: bool,
    pub prediction_m: f64,
    pub retention_m: f64,
    pub contact_arc_m: f64,
}

impl Default for SmallStepConfig {
    fn default() -> Self {
        Self {
            substeps: 4,
            iterations: 12,
            warm_start: true,
            prediction_m: 0.015,
            retention_m: 0.002,
            contact_arc_m: 0.0005,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SmallStepStats {
    pub reused_balance: bool,
    pub contacts: usize,
    pub solves: usize,
    pub warm_rows: usize,
    pub cached_rows: usize,
    pub impacts: usize,
    pub boundaries: usize,
    pub repeat_boundaries: usize,
    pub deferred: usize,
    pub sweeps: usize,
    pub refined_groups: usize,
    pub residual_groups: usize,
    pub max_penetration_m: f64,
    pub max_normal_error_mps: f64,
}

pub struct SmallSteps {
    config: SmallStepConfig,
    cache: cache::Cache,
    rest: rest::Resting,
    released: std::collections::BTreeSet<u64>,
    stats: SmallStepStats,
    rows: Vec<Constraint>,
    inv: Vec<SolverBody>,
    responses: Vec<ContactResponse>,
    axial: block::Axial,
    paths: Vec<Body>,
    corrections: Vec<f64>,
    impulses: Vec<ContactDiagnostic>,
    steady_pairs: Vec<Option<super::Pair>>,
    connected: Vec<bool>,
}

impl Default for SmallSteps {
    fn default() -> Self {
        Self::new(SmallStepConfig::default()).expect("valid default solver parameters")
    }
}

impl SmallSteps {
    pub fn reset(&mut self) {
        self.cache = cache::Cache::default();
        self.rest = rest::Resting::default();
        self.released.clear();
        self.stats = SmallStepStats::default();
        self.paths.clear();
        self.impulses.clear();
        self.steady_pairs.clear();
    }

    pub fn new(config: SmallStepConfig) -> Result<Self, String> {
        if config.substeps == 0
            || config.iterations == 0
            || !config.prediction_m.is_finite()
            || !(RIGID_CONTACT_M..=config.prediction_m).contains(&config.retention_m)
            || !(RIGID_CONTACT_M..=config.retention_m).contains(&config.contact_arc_m)
        {
            return Err("invalid small step configuration".into());
        }
        Ok(Self {
            config,
            cache: cache::Cache::default(),
            rest: rest::Resting::default(),
            released: Default::default(),
            stats: SmallStepStats::default(),
            rows: Vec::new(),
            inv: Vec::new(),
            responses: Vec::new(),
            axial: block::Axial::default(),
            paths: Vec::new(),
            corrections: Vec::new(),
            impulses: Vec::new(),
            steady_pairs: Vec::new(),
            connected: Vec::new(),
        })
    }

    pub fn substeps(&self) -> usize {
        self.config.substeps
    }

    pub fn stats(&self) -> SmallStepStats {
        self.stats
    }

    pub fn impulses(&self) -> &[ContactDiagnostic] {
        &self.impulses
    }

    pub(super) fn trial(&self) -> Self {
        Self {
            config: self.config,
            cache: self.cache.history(),
            rest: self.rest.clone(),
            released: self.released.clone(),
            ..Self::default()
        }
    }

    pub fn step(
        &mut self,
        broad: &mut BroadPhase,
        bodies: &mut [Body],
        dt: f64,
    ) -> Result<(), String> {
        self.step_tracking(broad, bodies, dt, &mut Events::default())
    }

    pub(super) fn step_tracking(
        &mut self,
        broad: &mut BroadPhase,
        bodies: &mut [Body],
        dt: f64,
        events: &mut Events,
    ) -> Result<(), String> {
        validate_step(bodies, dt)?;
        self.impulses.clear();
        self.steady_pairs.clear();
        self.stats = SmallStepStats::default();
        if dt == 0. {
            return Ok(());
        }
        let h = dt / self.config.substeps as f64;
        if h == 0. {
            return Err("small step duration underflow".into());
        }
        broad.supports.clear();
        broad.supports.begin(h);
        broad.equilibrium = Equilibrium::default();
        broad.step_stats = Default::default();
        broad.islands = Default::default();
        self.paths.clear();
        if bodies.iter().all(|b| b.prescribed) {
            self.reset();
            for b in &mut *bodies {
                super::integrate(b, dt);
            }
            broad.sync(bodies, 0.);
            return validate_step(bodies, dt);
        }
        if self.cache.empty()
            && bodies.iter().all(|b| {
                (b.prescribed || b.gravity == DVec3::ZERO)
                    && b.angular == DVec3::ZERO
                    && b.linear == bodies[0].linear
            })
            && broad.contact_pairs(bodies, 0.).is_empty()
        {
            events.record(broad, bodies, dt);
            self.rest = rest::Resting::default();
            self.released.clear();
            let delta = bodies[0].linear * h;
            for b in bodies.iter_mut() {
                b.sleeping = false;
                for _ in 0..self.config.substeps {
                    b.pose.translation += delta;
                }
            }
            broad.translate_index(bodies[0].linear * dt);
            if delta != DVec3::ZERO {
                broad.sync(bodies, 0.);
            }
            return validate_step(bodies, dt);
        }
        self.cache.begin(bodies, h, &mut self.rest);
        self.paths.extend_from_slice(bodies);
        for i in 0..self.config.substeps {
            events.restart_substep();
            self.substep(broad, bodies, i, h, events)?;
        }
        if !self.released.is_empty() {
            self.finish_handoff(broad, bodies, events);
        }
        broad.sync(bodies, 0.);
        validate_step(bodies, dt)
    }

    fn substep(
        &mut self,
        broad: &mut BroadPhase,
        bodies: &mut [Body],
        index: usize,
        h: f64,
        events: &mut Events,
    ) -> Result<(), String> {
        let start = index as f64 * h;
        if self.rest.begin(bodies, self.config.warm_start) {
            self.restore(broad, start);
            return Ok(());
        }
        self.connected.clear();
        self.connected.resize(bodies.len(), false);
        for b in bodies.iter_mut() {
            b.sleeping = false;
            b.linear = b.linear_after_gravity(h);
        }
        self.cache.refresh(
            self.config,
            bodies,
            broad,
            &mut self.rows,
            &mut self.stats,
            &mut self.rest,
        );
        for (i, b) in bodies.iter_mut().enumerate() {
            if !b.prescribed && self.rest.fixed[i] {
                b.linear = DVec3::ZERO;
                b.sleeping = true;
                self.connected[i] = true;
            }
        }
        self.restore(broad, start);
        let mut time = 0.;
        let mut boundaries = 0;
        let mut deferred = std::collections::BTreeSet::<super::Pair>::new();
        loop {
            let count = self.impulses.len();
            self.solve(bodies, start + time, broad, time == 0.);
            if time == 0. {
                // 只有等长子步的外力需要重复平衡。中途撞击的增量已在速度中。
                self.cache.store(&self.rows, bodies);
                self.rest.capture(&self.rows, bodies);
            } else if self.impulses.len() > count {
                self.stats.impacts += 1;
            }
            self.cache.record(&self.rows, bodies);
            for c in &self.rows {
                for i in [c.pair.a, c.pair.b] {
                    self.connected[i] = !bodies[i].prescribed;
                }
            }
            deferred.retain(|p| !events.active[p.a] && !events.active[p.b]);
            self.correct_paths(bodies, &events.active, h);
            let arc = self.config.contact_arc_m;
            let previous = time;
            let candidates = self.cache.candidates(&self.paths, h - time);
            time = events.advance_with(
                broad,
                &mut self.paths,
                time..h,
                &mut Report::Off,
                candidates,
                |p, a, ca, b, cb, limit, axis| {
                    if a.linear == b.linear && a.angular == DVec3::ZERO && b.angular == DVec3::ZERO
                    {
                        return limit;
                    }
                    if axis != DVec3::ZERO {
                        let x = super::Shape::new(a.pose, ca);
                        let y = super::Shape::new(b.pose, cb);
                        let gap = x.gap_on(&y, axis);
                        let rate = (b.linear - a.linear).dot(axis)
                            - orbital_speed(a, ca)
                            - orbital_speed(b, cb);
                        if gap > RIGID_CONTACT_M && gap + limit * rate > RIGID_CONTACT_M {
                            return limit;
                        }
                    }
                    let loaded = self.cache.loaded_normal(p, a, b, self.config.retention_m);
                    let connected = self.connected[p.a] || self.connected[p.b];
                    let (safe, postpone) =
                        interval((a, ca), (b, cb), limit, arc, loaded, connected);
                    if postpone {
                        deferred.insert(p);
                    }
                    safe
                },
            )?;
            self.cache.advance(&self.paths, time - previous);
            for (b, path) in bodies.iter_mut().zip(&self.paths) {
                b.pose = path.pose;
            }
            if time >= h {
                if !deferred.is_empty() {
                    self.stats.deferred += deferred.len();
                    // 下一子步在同一姿态重建全部接触。刻末没有下一子步，须立即结算。
                    if index + 1 < self.config.substeps {
                        return Ok(());
                    }
                    events.active.resize(bodies.len(), false);
                    for p in deferred {
                        events.active[p.a] = !bodies[p.a].prescribed;
                        events.active[p.b] = !bodies[p.b].prescribed;
                    }
                    self.cache
                        .recollect(broad, bodies, &mut events.active, &mut self.rows);
                    self.solve(bodies, start + h, broad, false);
                    self.cache.record(&self.rows, bodies);
                }
                return Ok(());
            }
            boundaries += 1;
            self.stats.boundaries += 1;
            self.stats.repeat_boundaries +=
                usize::from(events.arrivals_at(time).any(|p| self.cache.touched(p)));
            if boundaries > 4096 {
                return Err(format!("small step failed to complete CCD at {time}/{h}"));
            }
            self.cache
                .recollect(broad, bodies, &mut events.active, &mut self.rows);
        }
    }

    fn solve(&mut self, bodies: &mut [Body], time: f64, broad: &BroadPhase, initial: bool) {
        if self.rows.is_empty() {
            return;
        }
        self.stats.solves += 1;
        self.stats.contacts += self.rows.len();
        self.inv.clear();
        self.inv.extend(bodies.iter().map(SolverBody::of));
        self.responses.clear();
        self.responses.extend(
            self.rows
                .iter()
                .map(|c| ContactResponse::new(c, bodies, &self.inv)),
        );
        let mut chains = support::Chains::default();
        for group in block::groups(self.rows.iter().map(|c| c.pair), bodies) {
            let closing = |i: usize| {
                let c = &self.rows[i];
                let p = c.pair;
                -self.responses[i]
                    .relative(&bodies[p.a], &bodies[p.b])
                    .dot(c.normal)
            };
            if group.iter().all(|&i| closing(i) <= 0.) {
                for &i in &group {
                    self.rows[i].j = 0.;
                    self.rows[i].friction = DVec3::ZERO;
                }
                continue;
            }
            if let Some(warm) = self.axial.solve(
                &group,
                &mut self.rows,
                bodies,
                &self.inv,
                initial.then_some(broad),
                &mut chains,
            ) {
                self.stats.warm_rows += warm;
                continue;
            }
            // 仅筛选初猜。碰撞和夹持的内力可能远超本子步外力，不应反复施加。
            if initial {
                for &i in &group {
                    let c = &mut self.rows[i];
                    if c.j == 0. {
                        continue;
                    }
                    let (a, b) = (&bodies[c.pair.a], &bodies[c.pair.b]);
                    let response = &self.responses[i];
                    let dv = a.gravity.length().max(b.gravity.length()) * broad.supports.duration;
                    let approach = -response.relative(a, b).dot(c.normal);
                    if approach > 2. * dv || c.j * response.normal > 64. * dv {
                        c.j = 0.;
                        c.friction = DVec3::ZERO;
                    }
                }
            }
            for &i in &group {
                let c = &self.rows[i];
                if c.j == 0. {
                    continue;
                }
                self.stats.warm_rows += 1;
                let row = &self.responses[i];
                let j = c.normal * c.j + c.friction;
                let p = c.pair;
                self.inv[p.a].apply(&mut bodies[p.a], row.ra, -j);
                self.inv[p.b].apply(&mut bodies[p.b], row.rb, j);
            }
            self.iterate(group, bodies, broad.supports.duration);
        }
        for c in &self.rows {
            c.collect_rest(bodies, &mut self.inv);
            self.stats.max_penetration_m = self.stats.max_penetration_m.max(c.depth);
            self.stats.max_normal_error_mps = self
                .stats
                .max_normal_error_mps
                .max(c.normal_error_mps(bodies));
            if c.j > REPORT_IMPULSE_NS {
                self.impulses.push(c.diagnostic(bodies, time));
                self.steady_pairs
                    .push((initial && c.steady).then_some(c.pair));
            }
        }
        chains.certify(&self.rows, bodies, &mut self.inv, broad);
        for (i, state) in self.inv.iter().enumerate() {
            let (Rest::Supported(k) | Rest::Chain(k)) = state.rest else {
                continue;
            };
            let base = bodies[k].linear;
            if support::still_relative_to(&bodies[i], broad, i, base, SOLVER_DELTA_MPS) {
                bodies[i].linear = base;
                bodies[i].angular = DVec3::ZERO;
                bodies[i].sleeping = true;
            }
        }
    }

    fn sweep(&mut self, group: &[usize], bodies: &mut [Body]) -> f64 {
        self.stats.sweeps += 1;
        group.iter().fold(0_f64, |delta, &i| {
            delta.max(self.rows[i].solve(bodies, &self.inv, &self.responses[i]))
        })
    }

    fn iterate(&mut self, group: Vec<usize>, bodies: &mut [Body], h: f64) {
        for _ in 0..self.config.iterations {
            if self.sweep(&group, bodies) <= SOLVER_DELTA_MPS {
                return;
            }
        }
        let first = &self.rows[group[0]];
        // 凹槽对侧的法向约束可能线性相关，稠密摩擦修正只用于单支面。
        let single = group.len() <= 4
            && group.iter().all(|&i| {
                let c = &self.rows[i];
                c.pair == first.pair && c.normal.dot(first.normal) > 0.999
            });
        // 按一个子步内可能累积的法向偏差筛选精修组，单对保留斜碰的摩擦精度。
        let arc = 0.5 * self.config.contact_arc_m;
        let over_budget = |rows: &[Constraint], group: &[usize], bodies: &[Body]| {
            group
                .iter()
                .any(|&i| rows[i].normal_error_mps(bodies) * h > arc)
        };
        if !single && !over_budget(&self.rows, &group, bodies) {
            return;
        }
        let mut rounds = self.config.iterations;
        self.stats.refined_groups += usize::from(rounds < SOLVER_ITERATIONS);
        if !single {
            let limit = SOLVER_ITERATIONS * 2;
            while rounds < limit {
                for _ in 0..(limit - rounds).min(8) {
                    rounds += 1;
                    if self.sweep(&group, bodies) <= SOLVER_DELTA_MPS {
                        return;
                    }
                }
                if !over_budget(&self.rows, &group, bodies) {
                    return;
                }
            }
            self.stats.residual_groups += 1;
            return;
        }
        let mut work = friction::Iterations::new(vec![group]);
        while rounds < SOLVER_ITERATIONS {
            rounds += 1;
            self.stats.sweeps += 1;
            if friction::sweep(
                &mut work,
                &mut self.rows,
                &self.responses,
                bodies,
                &self.inv,
                rounds,
                None,
            ) <= SOLVER_DELTA_MPS
            {
                return;
            }
        }
        self.stats.residual_groups += usize::from(
            work.groups
                .iter()
                .any(|g| over_budget(&self.rows, g, bodies)),
        );
    }

    fn correct_paths(&mut self, bodies: &[Body], active: &[bool], h: f64) {
        // 用含纠偏速度的路径做 CCD，真实速度和冲量账本不包含位置修正。
        for (i, path) in self.paths.iter_mut().enumerate() {
            if active.is_empty() || active[i] {
                path.linear = bodies[i].linear;
                path.angular = bodies[i].angular;
            }
        }
        if !self.rows.iter().any(|c| c.depth > PENETRATION_M) {
            return;
        }
        self.corrections.clear();
        self.corrections.resize(self.rows.len(), 0.);
        for _ in 0..self.config.iterations {
            let mut delta = 0_f64;
            for ((c, response), j) in self
                .rows
                .iter()
                .zip(&self.responses)
                .zip(&mut self.corrections)
            {
                let p = c.pair;
                let speed = response
                    .relative(&self.paths[p.a], &self.paths[p.b])
                    .dot(c.normal);
                let target = 0.25 * c.depth / h;
                let next = (*j + (target - speed) / response.normal).max(0.);
                let dj = next - *j;
                if dj == 0. {
                    continue;
                }
                *j = next;
                delta = delta.max(dj.abs() * response.normal);
                self.inv[p.a].apply(&mut self.paths[p.a], response.ra, -c.normal * dj);
                self.inv[p.b].apply(&mut self.paths[p.b], response.rb, c.normal * dj);
            }
            if delta <= SOLVER_DELTA_MPS {
                break;
            }
        }
    }
}

fn interval(
    (a, ca): (&Body, &Collider),
    (b, cb): (&Body, &Collider),
    end: f64,
    arc: f64,
    loaded: Option<DVec3>,
    connected: bool,
) -> (f64, bool) {
    let left = Sweep {
        body: a,
        leaf: ca,
        start: DVec3::ZERO,
        linear: DVec3::ZERO,
    };
    let right = Sweep {
        body: b,
        leaf: cb,
        start: b.pose.translation - a.pose.translation,
        linear: b.linear - a.linear,
    };
    let plane = separation(&left.at(0.), &right.at(0.));
    if plane.gap > RIGID_CONTACT_M
        && ((!connected && loaded.is_none_or(|n| n.dot(plane.normal) < 0.999)) || plane.gap > arc)
    {
        return (safe_interval(a, ca, b, cb, end), false);
    }
    let x = orbital_speed(a, ca);
    let y = orbital_speed(b, cb);
    let curvature = |n: DVec3| n.cross(a.angular).length() * x + n.cross(b.angular).length() * y;
    let feature = (ca.max - ca.min).min(cb.max - cb.min).min_element();
    let slack = arc.min(feature * 0.01);
    let slow = (right.linear.length() + x + y) * end <= 0.125 * feature;
    if plane.gap > RIGID_CONTACT_M {
        // 对已接触组只合并全程深度有界、终点也确实闭合的慢速碰撞。
        if slow {
            let normal = plane.normal;
            let until = patch_transition(&left, &right, plane, end, x + y, curvature, slack);
            let next = separation(&left.at(until), &right.at(until));
            if next.gap <= RIGID_CONTACT_M && next.normal.dot(normal) >= 0.999 {
                return (until, until == end);
            }
        }
        return (safe_interval(a, ca, b, cb, end), false);
    }
    let limit = slack.max(-plane.gap + 0.25 * slack);
    let end = if slow {
        end
    } else {
        feature_transition(&left, &right, &plane, x + y, end)
    };
    (
        patch_transition(&left, &right, plane, end, x + y, curvature, limit),
        false,
    )
}

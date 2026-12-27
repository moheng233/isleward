use super::{
    Body, BroadPhase, Collider, Constraint, ContactDiagnostic, ContactResponse, DVec3,
    PENETRATION_M, REPORT_IMPULSE_NS, RIGID_CONTACT_M, Report, Rest, SOLVER_DELTA_MPS,
    SOLVER_ITERATIONS, SolveDiagnostic, SolverBody, Sweep,
    audit::{Attempt, AttemptKind},
    block, collect_connected_with,
    events::Events,
    feature_transition, friction, orbital_speed, patch_transition, safe_interval, separation,
    settling::Loads,
    support, validate_step,
};
use crate::precision::{REST_SLIP_MPS, REST_SURFACE_MPS, SUPPORT_IMPULSE_NS};

mod activation;
mod cache;
mod frame;
mod handoff;
mod islands;
mod rest;
mod seams;

pub(super) const REFINEMENT_ROUNDS: usize = 4 * SOLVER_ITERATIONS;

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
    activation: activation::Activation,
    pub(super) balanced: Vec<bool>,
    cache: cache::Cache,
    rest: rest::Resting,
    released: std::collections::BTreeSet<u64>,
    stats: SmallStepStats,
    pub(super) rows: Vec<Constraint>,
    partition: block::Partition,
    participants: Vec<usize>,
    inv: Vec<SolverBody>,
    responses: Vec<ContactResponse>,
    guess: block::InitialGuess,
    paths: Vec<Body>,
    corrections: Vec<f64>,
    dense: Vec<bool>,
    impulses: Vec<ContactDiagnostic>,
    steady_pairs: Vec<Option<super::Pair>>,
}

impl Default for SmallSteps {
    fn default() -> Self {
        Self::new(SmallStepConfig::default()).expect("valid default solver parameters")
    }
}

impl SmallSteps {
    pub fn reset(&mut self) {
        self.activation = activation::Activation::default();
        self.balanced.clear();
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
            activation: activation::Activation::default(),
            balanced: Vec::new(),
            cache: cache::Cache::default(),
            rest: rest::Resting::default(),
            released: Default::default(),
            stats: SmallStepStats::default(),
            rows: Vec::new(),
            partition: block::Partition::default(),
            participants: Vec::new(),
            inv: Vec::new(),
            responses: Vec::new(),
            guess: block::InitialGuess::default(),
            paths: Vec::new(),
            corrections: Vec::new(),
            dense: Vec::new(),
            impulses: Vec::new(),
            steady_pairs: Vec::new(),
        })
    }

    pub fn substeps(&self) -> usize {
        self.config.substeps
    }

    pub fn keep_awake(&mut self, id: u64) {
        self.activation.forced.insert(id);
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
            activation: self.activation.clone(),
            balanced: self.balanced.clone(),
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
        self.step_tracking(broad, bodies, dt, &mut Events::default(), &mut Report::Off)
    }

    pub(super) fn step_tracking(
        &mut self,
        broad: &mut BroadPhase,
        bodies: &mut [Body],
        dt: f64,
        events: &mut Events,
        report: &mut Report<'_>,
    ) -> Result<(), String> {
        validate_step(bodies, dt)?;
        broad.step_stats = Default::default();
        broad.islands = Default::default();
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
        broad.substep_dt = h;
        self.paths.clear();
        if bodies.iter().all(|b| b.prescribed) {
            self.reset();
            for b in &mut *bodies {
                super::integrate(b, dt);
            }
            broad.sync(bodies, 0.);
            return validate_step(bodies, dt);
        }
        self.activation
            .begin(broad, bodies, &mut self.balanced, dt, report);
        if let Report::Audit(log) = report {
            log.external.extend(bodies.iter().map(|b| {
                let impulse = if b.prescribed {
                    DVec3::ZERO
                } else {
                    b.mass.kg * b.gravity * dt
                };
                (b.id, impulse)
            }));
        }
        let common = self.cache.empty()
            && bodies.iter().all(|b| {
                (b.prescribed || b.gravity == DVec3::ZERO)
                    && b.angular == DVec3::ZERO
                    && b.linear == bodies[0].linear
            });
        if common && broad.contact_pairs(bodies, 0.).is_empty() {
            events.record(broad, bodies, dt);
            self.rest = rest::Resting::default();
            self.balanced.clear();
            self.released.clear();
            let delta = bodies[0].linear * h;
            for i in 0..self.config.substeps {
                report.idle(i as f64 * h, h, bodies);
                for b in &mut *bodies {
                    b.pose.translation += delta;
                }
            }
            broad.step_stats.sweep_queries = self.config.substeps;
            report.idle(dt, 0., bodies);
            broad.translate_index(bodies[0].linear * dt);
            if delta != DVec3::ZERO {
                broad.sync(bodies, 0.);
            }
            self.activation.finish(bodies);
            return validate_step(bodies, dt);
        }
        if !common
            && self.cache.empty()
            && self.released.is_empty()
            && self.rest.reactions.is_empty()
            && matches!(report, Report::Off)
            && events.paths.is_empty()
            && let Some(shift) =
                broad.separated_drift(bodies, dt, self.config.substeps, self.config.prediction_m)
        {
            self.rest = rest::Resting::default();
            self.balanced.clear();
            for _ in 0..self.config.substeps {
                for b in &mut *bodies {
                    b.linear = b.linear_after_gravity(h);
                    super::integrate(b, h);
                }
            }
            broad.step_stats.contact_queries = 1;
            broad.step_stats.sweep_queries = self.config.substeps;
            broad.shift_index(shift);
            broad.sync(bodies, 0.);
            self.activation.finish(bodies);
            return validate_step(bodies, dt);
        }
        self.cache.begin(bodies, h, &mut self.rest);
        self.paths.extend_from_slice(bodies);
        for i in 0..self.config.substeps {
            events.restart_substep();
            self.substep(broad, bodies, i, h, events, report)?;
        }
        if !self.released.is_empty() {
            self.finish_handoff(broad, bodies, events);
        }
        if report
            .sample()
            .is_some_and(|s| s.after.is_empty() || s.time < dt)
        {
            report.idle(dt, 0., bodies);
        }
        broad.sync(bodies, 0.);
        self.activation.finish(bodies);
        validate_step(bodies, dt)
    }

    fn substep(
        &mut self,
        broad: &mut BroadPhase,
        bodies: &mut [Body],
        index: usize,
        h: f64,
        events: &mut Events,
        report: &mut Report<'_>,
    ) -> Result<(), String> {
        let start = index as f64 * h;
        if self
            .rest
            .begin(bodies, &self.balanced, self.config.warm_start)
        {
            report.idle(start, h, bodies);
            if let Some(s) = report.sample() {
                s.balanced.clone_from(&self.balanced);
            }
            self.restore(broad, start, bodies, report);
            self.rest.audit_cached(report);
            let n = self.rest.reactions.len();
            broad.islands.fixed_rows += n;
            broad.step_stats.sweep_queries += 1;
            if n != 0 {
                report.convergence(SolveDiagnostic::cached(start, n));
            }
            return Ok(());
        }
        for (i, b) in bodies.iter_mut().enumerate() {
            b.sleeping = self.activation.asleep(i);
            b.linear = b.linear_after_gravity(h);
        }
        report.begin(start, h, bodies);
        broad.step_stats.contact_queries += 1;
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
            }
        }
        self.restore(broad, start, bodies, report);
        let mut time = 0.;
        let mut boundaries = 0;
        let mut loads = Loads::default();
        self.dense.clear();
        self.dense.resize(bodies.len(), false);
        let last = index + 1 == self.config.substeps;
        let mut repair = if last {
            vec![false; bodies.len()]
        } else {
            Vec::new()
        };
        let mut deferred = std::collections::BTreeSet::<super::Pair>::new();
        loop {
            let count = self.impulses.len();
            if time != 0. {
                report.begin(start + time, 0., bodies);
            }
            self.solve_boundary(bodies, start + time, broad, time == 0., report);
            if time == 0. {
                // 只有等长子步的外力需要重复平衡。中途撞击的增量已在速度中。
                self.cache.store(&self.rows, bodies);
            } else if self.impulses.len() > count {
                self.stats.impacts += 1;
            }
            self.cache.record(&self.rows, bodies);
            loads.record_active(&self.rows, time, &self.balanced, |i| {
                self.activation.asleep(i)
            });
            if last {
                for c in &self.rows {
                    for i in [c.pair.a, c.pair.b] {
                        if !bodies[i].prescribed
                            && !self.activation.asleep(i)
                            && (c.depth > PENETRATION_M || bodies[i].angular != DVec3::ZERO)
                        {
                            repair[i] = true;
                        }
                    }
                }
            }
            deferred.retain(|p| !events.active[p.a] && !events.active[p.b]);
            events.redirect(&mut self.paths, bodies);
            self.correct_paths(bodies, h);
            report.finish(bodies, &self.paths);
            broad.step_stats.sweep_queries += 1;
            let arc = self.config.contact_arc_m;
            let previous = time;
            let candidates = self
                .cache
                .candidates(&self.paths, h - time, events.moving());
            time = events.advance_with(
                broad,
                &mut self.paths,
                time..h,
                report,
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
                    let dense = self.dense[p.a] || self.dense[p.b];
                    let (safe, postpone) =
                        interval((a, ca), (b, cb), limit, arc, loaded, dense, last);
                    if postpone {
                        deferred.insert(p);
                    }
                    safe
                },
            )?;
            let moving = if previous == 0. {
                None
            } else {
                events.moving()
            };
            self.cache
                .advance(&self.paths, bodies, time - previous, moving);
            let finish = time >= h && last;
            let align = loads.needs_alignment(broad, bodies);
            let project = finish
                && repair
                    .iter()
                    .zip(&self.dense)
                    .any(|(&candidate, &dense)| candidate && !dense);
            if align || project {
                let mut sample = report.arrival();
                let rolled = align
                    && loads.roll(
                        broad,
                        bodies,
                        time,
                        |i| events.active_since(i, time >= h),
                        sample.as_deref_mut(),
                    );
                if project {
                    broad.sync(bodies, 0.);
                } else if time >= h {
                    broad.sync_corrections(bodies);
                }
                let fitted =
                    time >= h && align && loads.fit_observed(broad, bodies, sample.as_deref_mut());
                if fitted && project {
                    broad.sync(bodies, 0.);
                }
                let repaired = project && self.repair(broad, bodies, &mut repair, sample);
                if rolled || fitted || repaired {
                    for (i, (path, b)) in self.paths.iter_mut().zip(&*bodies).enumerate() {
                        if path.pose != b.pose {
                            if last && time >= h {
                                events.active.resize(bodies.len(), false);
                                events.mark(i);
                            }
                            path.pose = b.pose;
                        }
                    }
                    self.cache.invalidate_sweep();
                    events.record(broad, bodies, 0.);
                }
            }
            if time >= h {
                if !deferred.is_empty() || !events.active.is_empty() {
                    self.stats.deferred += deferred.len();
                    // 下一子步在同一姿态重建全部接触。刻末没有下一子步，须立即结算。
                    if !last {
                        return Ok(());
                    }
                    events.active.resize(bodies.len(), false);
                    for p in deferred {
                        events.mark_pair(p, bodies);
                    }
                    broad.step_stats.contact_queries += 1;
                    self.cache.recollect(broad, bodies, events, &mut self.rows);
                    report.begin(start + h, 0., bodies);
                    self.solve_boundary(bodies, start + h, broad, false, report);
                    report.finish(bodies, bodies);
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
            broad.step_stats.contact_queries += 1;
            self.cache.recollect(broad, bodies, events, &mut self.rows);
        }
    }

    fn solve_boundary(
        &mut self,
        bodies: &mut [Body],
        time: f64,
        broad: &mut BroadPhase,
        initial: bool,
        report: &mut Report<'_>,
    ) {
        self.activation.wake_contacts(&self.rows, bodies);
        self.solve(bodies, time, broad, initial, report);
        if let Some(s) = report.sample() {
            if s.solved.is_empty() {
                s.solved = super::audit::Motion::snapshot(bodies);
            }
            s.balanced.clone_from(&self.balanced);
        }
        if initial {
            self.rest.audit_cached(report);
            self.rest
                .capture(&self.rows, bodies, &self.activation, &self.balanced);
        }
    }

    pub(super) fn solve(
        &mut self,
        bodies: &mut [Body],
        time: f64,
        broad: &mut BroadPhase,
        initial: bool,
        report: &mut Report<'_>,
    ) {
        self.balanced.resize(bodies.len(), false);
        if initial {
            for (i, settled) in self.balanced.iter_mut().enumerate() {
                *settled = *settled && self.rest.fixed.get(i) == Some(&true);
            }
        } else {
            for row in &self.rows {
                self.balanced[row.pair.a] = false;
                self.balanced[row.pair.b] = false;
            }
        }
        let cached = if initial {
            self.rest.reactions.len()
        } else {
            0
        };
        let mut diagnostic = SolveDiagnostic::cached(time, cached);
        if self.rows.is_empty() {
            if cached != 0 {
                report.convergence(diagnostic);
            }
            return;
        }
        let groups = self
            .partition
            .groups(self.rows.iter().map(|c| c.pair), bodies);
        self.dense.resize(bodies.len(), false);
        for group in &groups {
            if self.refine(group, bodies, broad)
                && group
                    .iter()
                    .all(|&i| self.rows[i].depth <= crate::precision::CONTACT_ARC_M)
            {
                continue;
            }
            for &i in group {
                let p = self.rows[i].pair;
                self.dense[p.a] = !bodies[p.a].prescribed;
                self.dense[p.b] = !bodies[p.b].prescribed;
            }
        }
        if let Some(s) = report.sample() {
            s.seeded(&self.rows, bodies);
        }
        let prior = self.stats.warm_rows;
        diagnostic.constraints += self.rows.len();
        self.stats.solves += 1;
        self.stats.contacts += self.rows.len();
        // 只有本边界的接触端点可以读写响应。按原下标保留遍历次序，不继承上次的支撑状态。
        self.participants.clear();
        self.participants
            .extend(self.rows.iter().flat_map(|c| [c.pair.a, c.pair.b]));
        self.participants.sort_unstable();
        self.participants.dedup();
        self.inv.resize_with(bodies.len(), || SolverBody::FIXED);
        for &i in &self.participants {
            self.inv[i] = SolverBody::of(&bodies[i]);
        }
        self.responses.clear();
        self.responses.extend(
            self.rows
                .iter()
                .map(|c| ContactResponse::new(c, bodies, &self.inv)),
        );
        if matches!(report, Report::Off) && self.try_parallel(bodies, time, broad, initial, &groups)
        {
            return;
        }
        let mut chains = support::Chains::default();
        for group in groups {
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
            // 初猜可能失败，承载链仍须按最终冲量和速度认证。
            let base = initial
                .then(|| support::Chains::base(&group, &self.rows, bodies, broad))
                .flatten();
            if let Some(base) = base {
                chains.push(base, group.clone());
            }
            let axial = self
                .guess
                .axial(&group, &mut self.rows, bodies, &self.inv, initial);
            if let Some(s) = report.sample() {
                let kind = if axial.is_some_and(|n| n > 0) {
                    AttemptKind::Warm
                } else {
                    AttemptKind::Transfer
                };
                let rows = group
                    .iter()
                    .map(|i| cached + i)
                    .filter(|&i| kind != AttemptKind::Warm || s.rows[i].seed_normal > 0.)
                    .collect();
                s.attempts.push(Attempt {
                    kind,
                    accepted: axial.is_some(),
                    rows,
                });
            }
            if let Some(warm) = axial {
                self.stats.warm_rows += warm;
                continue;
            }
            let refine = self.refine(&group, bodies, broad);
            if refine {
                for &i in &group {
                    self.rows[i].j = 0.;
                    self.rows[i].friction = DVec3::ZERO;
                }
                self.guess.seed(
                    &group,
                    &mut self.rows,
                    bodies,
                    &self.inv,
                    initial.then_some(broad),
                    report.sample(),
                );
            } else {
                // 仅筛选初猜。碰撞和夹持的内力可能远超本子步外力，不应反复施加。
                if initial {
                    for &i in &group {
                        let c = &mut self.rows[i];
                        if c.j == 0. {
                            continue;
                        }
                        let (a, b) = (&bodies[c.pair.a], &bodies[c.pair.b]);
                        let response = &self.responses[i];
                        let dv = a.gravity.length().max(b.gravity.length()) * broad.substep_dt;
                        let approach = -response.relative(a, b).dot(c.normal);
                        if approach > 2. * dv || c.j * response.normal > 64. * dv {
                            c.j = 0.;
                            c.friction = DVec3::ZERO;
                        }
                    }
                }
                if let Some(s) = report.sample() {
                    let rows: Vec<_> = group
                        .iter()
                        .copied()
                        .filter(|&i| self.rows[i].j > 0.)
                        .map(|i| i + cached)
                        .collect();
                    if !rows.is_empty() {
                        s.attempts.push(Attempt {
                            kind: AttemptKind::Warm,
                            accepted: true,
                            rows,
                        });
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
            }
            let (iterations, delta) = self.iterate(&group, bodies, broad, base, refine, report);
            diagnostic.iterations = diagnostic.iterations.max(iterations);
            diagnostic.last_delta_mps = diagnostic.last_delta_mps.max(delta);
            diagnostic.stopped_by_delta &= delta <= SOLVER_DELTA_MPS;
        }
        diagnostic.warm_rows += self.stats.warm_rows - prior;
        if let Some(s) = report.sample() {
            s.finish_solve(&self.rows, bodies);
        }
        for c in &self.rows {
            c.collect_rest(bodies, &mut self.inv);
            self.stats.max_penetration_m = self.stats.max_penetration_m.max(c.depth);
            diagnostic.max_normal_error_mps = diagnostic
                .max_normal_error_mps
                .max(c.normal_error_mps(bodies));
            if c.j > REPORT_IMPULSE_NS {
                self.impulses.push(c.diagnostic(bodies, time));
                self.steady_pairs
                    .push((initial && c.steady).then_some(c.pair));
            }
        }
        self.stats.max_normal_error_mps = self
            .stats
            .max_normal_error_mps
            .max(diagnostic.max_normal_error_mps);
        report.convergence(diagnostic);
        chains.certify(&self.rows, bodies, &mut self.inv, broad);
        for &i in &self.participants {
            let (k, threshold) = match self.inv[i].rest {
                Rest::Supported(k) => (k, crate::precision::REST_SURFACE_MPS),
                Rest::Chain(k) => (k, SOLVER_DELTA_MPS),
                _ => continue,
            };
            let base = bodies[k].linear;
            if support::still_relative_to(&bodies[i], broad, i, base, threshold) {
                bodies[i].linear = base;
                bodies[i].angular = DVec3::ZERO;
                self.balanced[i] = true;
                bodies[i].sleeping = base != DVec3::ZERO;
            }
        }
    }

    fn refine(&self, group: &[usize], bodies: &[Body], broad: &BroadPhase) -> bool {
        let anchored = |&i: &usize| {
            let p = self.rows[i].pair;
            bodies[p.a].prescribed || bodies[p.b].prescribed
        };
        if group.iter().all(|&i| self.rows[i].steady)
            || group.iter().all(anchored)
            || group.len() <= 8 && group.iter().any(anchored)
        {
            return true;
        }
        // 深重叠仍在按子步释放，在旧接触面上求高精度静力解会随下一次改轨立即失效。
        if group
            .iter()
            .any(|&i| self.rows[i].depth > crate::precision::CONTACT_ARC_M)
        {
            return false;
        }
        let first = self.rows[group[0]];
        let sliding_support = |&i: &usize| {
            let c = self.rows[i];
            let p = c.pair;
            let (base, leaf, normal, gravity) = if bodies[p.a].prescribed {
                (p.a, p.ca, c.normal, bodies[p.b].gravity)
            } else if bodies[p.b].prescribed {
                (p.b, p.cb, -c.normal, bodies[p.a].gravity)
            } else {
                return false;
            };
            let load = -normal.dot(gravity);
            load > 0.
                && gravity.cross(normal).length() > super::FRICTION * load
                && super::Shape::new(
                    bodies[base].pose,
                    &broad.local(base).surface().colliders()[leaf],
                )
                .has_face(normal)
        };
        group
            .iter()
            .all(|&i| self.rows[i].normal.dot(first.normal).abs() >= 0.99)
            || group.len() <= friction::DIRECT_LIMIT
                && (group.iter().all(|&i| {
                    let cosine = self.rows[i].normal.dot(first.normal).abs();
                    cosine >= 0.99 || cosine <= 0.01
                }) || group.iter().any(sliding_support))
    }

    fn sweep(&mut self, group: &[usize], bodies: &mut [Body]) -> f64 {
        self.stats.sweeps += 1;
        group.iter().fold(0_f64, |delta, &i| {
            delta.max(self.rows[i].solve(bodies, &self.inv, &self.responses[i]))
        })
    }

    pub(super) fn sliding_converged(&self, group: &[usize], bodies: &[Body]) -> bool {
        let mut sliding = false;
        for &i in group {
            let c = &self.rows[i];
            let p = c.pair;
            // 动态体间的压力会沿支撑链传递，局部滑动容差不足以认证整条链。
            if c.j > 0. && !bodies[p.a].prescribed && !bodies[p.b].prescribed {
                return false;
            }
            let v = self.responses[i].relative(&bodies[p.a], &bodies[p.b]);
            let vn = v.dot(c.normal);
            if vn < -REST_SURFACE_MPS || c.j > 0. && vn > REST_SURFACE_MPS {
                return false;
            }
            let tangent = v - c.normal * vn;
            if c.j == 0. || tangent.length() <= REST_SURFACE_MPS {
                continue;
            }
            let friction = c.friction.length();
            if friction < super::REST_FRICTION_LIMIT * c.j || friction == 0. {
                return false;
            }
            let direction = -c.friction / friction;
            if tangent.distance(direction * tangent.dot(direction).max(0.)) > REST_SURFACE_MPS {
                return false;
            }
            sliding |= c.j > SUPPORT_IMPULSE_NS;
        }
        sliding
    }

    fn iterate(
        &mut self,
        group: &[usize],
        bodies: &mut [Body],
        broad: &BroadPhase,
        base: Option<usize>,
        refine: bool,
        report: &mut Report<'_>,
    ) -> (usize, f64) {
        let h = broad.substep_dt;
        // 单行冲量增量收敛时，承载链上各层的速度残差仍可能累积。
        let settled = |solver: &Self, bodies: &[Body], delta: f64| {
            delta <= SOLVER_DELTA_MPS
                && base.is_none_or(|k| {
                    group.iter().all(|&i| {
                        let p = solver.rows[i].pair;
                        [p.a, p.b].into_iter().all(|j| {
                            bodies[j].prescribed
                                || support::still_relative_to(
                                    &bodies[j],
                                    broad,
                                    j,
                                    bodies[k].linear,
                                    SOLVER_DELTA_MPS,
                                )
                        })
                    })
                })
        };
        let mut delta = 0.;
        for round in 1..=self.config.iterations {
            delta = self.sweep(group, bodies);
            if settled(self, bodies, delta) {
                return (round, delta);
            }
        }
        // 大接触组按一个子步内可能累积的法向偏差筛选后续迭代。
        let arc = 0.5 * self.config.contact_arc_m;
        let over_budget = |rows: &[Constraint], bodies: &[Body]| {
            group
                .iter()
                .any(|&i| rows[i].normal_error_mps(bodies) * h > arc)
        };
        if !refine && !over_budget(&self.rows, bodies) {
            return (self.config.iterations, delta);
        }
        let mut rounds = self.config.iterations;
        self.stats.refined_groups += usize::from(rounds < SOLVER_ITERATIONS);
        if !refine {
            let limit = SOLVER_ITERATIONS * 2;
            while rounds < limit {
                for _ in 0..(limit - rounds).min(8) {
                    rounds += 1;
                    delta = self.sweep(group, bodies);
                    if delta <= SOLVER_DELTA_MPS {
                        return (rounds, delta);
                    }
                }
                if !over_budget(&self.rows, bodies) {
                    return (rounds, delta);
                }
            }
            self.stats.residual_groups += 1;
            return (rounds, delta);
        }
        // 持续滑动时冗余接触间的冲量仍可能交换，逐行复核实际速度和摩擦方向。
        let converged = |solver: &Self, bodies: &[Body], rounds: usize, delta: f64| {
            settled(solver, bodies, delta)
                || rounds.is_multiple_of(SOLVER_ITERATIONS)
                    && delta <= REST_SURFACE_MPS
                    && solver.sliding_converged(group, bodies)
        };
        let mut work = friction::Iterations::new(group);
        while rounds < REFINEMENT_ROUNDS {
            rounds += 1;
            self.stats.sweeps += 1;
            delta = friction::sweep(
                &mut work,
                &mut self.rows,
                &self.responses,
                bodies,
                &self.inv,
                rounds,
                report.sample(),
            );
            if converged(self, bodies, rounds, delta)
                || rounds.is_multiple_of(SOLVER_ITERATIONS) && delta <= REST_SLIP_MPS
            {
                return (rounds, delta);
            }
        }
        // 近共线的支点间交换压力时，微小速度误差可能锁住大冲量。重分配只用作初值，所有行仍参与投影。
        if delta > REST_SLIP_MPS {
            let accepted = work.redistribute(&mut self.rows, &self.responses, bodies, &self.inv);
            if let Some(s) = report.sample() {
                let offset = s.rows.len() - self.rows.len();
                s.attempts.push(Attempt {
                    kind: AttemptKind::Friction {
                        iteration: rounds + 1,
                    },
                    accepted,
                    rows: group.iter().map(|i| i + offset).collect(),
                });
            }
            for _ in 0..16 * SOLVER_ITERATIONS {
                rounds += 1;
                delta = self.sweep(group, bodies);
                if converged(self, bodies, rounds, delta) {
                    return (rounds, delta);
                }
            }
        }
        if delta > REST_SLIP_MPS {
            work = friction::Iterations::new(group);
            for _ in 0..REFINEMENT_ROUNDS {
                rounds += 1;
                self.stats.sweeps += 1;
                delta = friction::sweep(
                    &mut work,
                    &mut self.rows,
                    &self.responses,
                    bodies,
                    &self.inv,
                    rounds,
                    report.sample(),
                );
                if converged(self, bodies, rounds, delta) {
                    break;
                }
            }
        }
        self.stats.residual_groups += usize::from(over_budget(&self.rows, bodies));
        (rounds, delta)
    }

    fn correct_paths(&mut self, bodies: &[Body], h: f64) {
        // 用含纠偏速度的路径做 CCD，真实速度和冲量账本不包含位置修正。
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
                if self.activation.asleep(p.a) || self.activation.asleep(p.b) {
                    continue;
                }
                let speed = response
                    .relative(&self.paths[p.a], &self.paths[p.b])
                    .dot(c.normal);
                let target = if c.depth <= crate::precision::CONTACT_ARC_M
                    && !self.dense[p.a]
                    && !self.dense[p.b]
                {
                    let a = bodies[p.a].angular;
                    let b = bodies[p.b].angular;
                    if a == DVec3::ZERO && b == DVec3::ZERO {
                        0.
                    } else {
                        let acceleration = a.length_squared() * response.ra.length()
                            + b.length_squared() * response.rb.length();
                        c.depth
                            * (1. / h)
                                .max((acceleration / (2. * crate::precision::CONTACT_ARC_M)).sqrt())
                    }
                } else {
                    0.25 * c.depth / h
                };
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
    dense: bool,
    last: bool,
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
    let arrival = || {
        let safe = safe_interval(a, ca, b, cb, end);
        let at_end =
            last && safe == end && separation(&left.at(end), &right.at(end)).gap <= RIGID_CONTACT_M;
        (safe, at_end)
    };
    if plane.gap > RIGID_CONTACT_M
        && ((!dense && loaded.is_none_or(|n| n.dot(plane.normal) < 0.999)) || plane.gap > arc)
    {
        return arrival();
    }
    let x = orbital_speed(a, ca);
    let y = orbital_speed(b, cb);
    let curvature = |n: DVec3| n.cross(a.angular).length() * x + n.cross(b.angular).length() * y;
    let feature = (ca.max - ca.min).min(cb.max - cb.min).min_element();
    let slack = arc.min(feature * 0.01);
    let slow = (right.linear.length() + x + y) * end <= 0.125 * feature;
    if plane.gap > RIGID_CONTACT_M {
        let rotating = x + y > 0.;
        let budget = if rotating && !dense {
            slack.min(crate::precision::CONTACT_ARC_M)
        } else {
            slack
        };
        if slow && plane.gap <= budget && (dense || !rotating || !a.prescribed && !b.prescribed) {
            let normal = plane.normal;
            let until = patch_transition(&left, &right, plane, end, x + y, curvature, budget);
            let next = separation(&left.at(until), &right.at(until));
            if next.gap <= RIGID_CONTACT_M && next.normal.dot(normal) >= 0.999 {
                return (until, until == end);
            }
        }
        return arrival();
    }
    let slack = if dense {
        slack
    } else {
        slack.min(crate::precision::CONTACT_ARC_M)
    };
    let limit = if dense || -plane.gap >= slack {
        slack.max(-plane.gap + 0.25 * slack)
    } else {
        slack.max(-plane.gap + RIGID_CONTACT_M)
    };
    let end = if slow && (dense || !a.prescribed && !b.prescribed) {
        end
    } else {
        feature_transition(&left, &right, &plane, x + y, end)
    };
    (
        patch_transition(&left, &right, plane, end, x + y, curvature, limit),
        false,
    )
}

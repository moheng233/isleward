use crate::solver::kernel::dynamics::ccd::ccd_solver::{
    Drift, Frontier, SweepBatch, SweepHit, SweepScene, Window,
};
use crate::solver::kernel::dynamics::solver::SweepProjection;
use crate::solver::kernel::dynamics::solver::manifold_store::ManifoldStore;
use crate::solver::kernel::dynamics::solver::solver_contact_graph::SolverContactGraph;
use crate::solver::kernel::dynamics::{
    ImpulseJoint, ImpulseJointHandle, ImpulseJointSet, JointGraphEdge, JointIndex, RigidBodyHandle,
    RigidBodySet, RigidBodyVelocity,
};
use crate::solver::kernel::geometry::{ColliderSet, ContactManifold, NarrowPhase, SolverFlags};
use crate::solver::kernel::math::{AngVector, Vector};
use crate::solver::kernel::{PhysicsHooks, State};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Phase {
    Kick,
    Impact,
}

#[derive(Clone, Copy)]
pub(crate) enum ContactQuery<'a> {
    Initial,
    Kick,
    Impact(&'a SolveSelection, &'a SweepBatch),
}

pub(crate) struct SolveSelection {
    pub phase: Phase,
    roots: Vec<RigidBodyHandle>,
}

fn passive(joint: &ImpulseJoint) -> bool {
    !(joint.data.locked_axes | joint.data.limit_axes).is_empty()
}

fn touching(m: &ContactManifold) -> bool {
    !m.data.solver_contacts.is_empty()
        && !m.data.solver_flags.contains(SolverFlags::PREDICTED_SUPPORT)
}

pub(crate) struct ImpactClosure {
    pub selected: Vec<bool>,
    pub graph: SolverContactGraph,
    pub joints: Vec<JointIndex>,
}

struct Components {
    parent: Vec<u32>,
    sizes: Vec<usize>,
}

impl Components {
    fn new(writable: impl Iterator<Item = bool>) -> Self {
        let parent: Vec<_> = writable
            .enumerate()
            .map(|(i, dynamic)| if dynamic { i as u32 } else { u32::MAX })
            .collect();
        Self {
            sizes: vec![1; parent.len()],
            parent,
        }
    }

    fn root(&mut self, mut slot: u32) -> Option<usize> {
        if slot == u32::MAX || self.parent[slot as usize] == u32::MAX {
            return None;
        }
        while self.parent[slot as usize] != slot {
            let parent = self.parent[slot as usize];
            self.parent[slot as usize] = self.parent[parent as usize];
            slot = parent;
        }
        Some(slot as usize)
    }

    fn connect(&mut self, slots: [u32; 2]) {
        let [Some(mut a), Some(mut b)] = slots.map(|slot| self.root(slot)) else {
            return;
        };
        if a == b {
            return;
        }
        if self.sizes[a] < self.sizes[b] {
            std::mem::swap(&mut a, &mut b);
        }
        self.parent[b] = a as u32;
        self.sizes[a] += self.sizes[b];
    }

    fn select(mut self, roots: impl Iterator<Item = u32>) -> Vec<bool> {
        let mut selected = vec![false; self.parent.len()];
        for i in roots.filter_map(|slot| self.root(slot)) {
            selected[i] = true;
        }
        for slot in 0..self.parent.len() {
            if let Some(i) = self.root(slot as u32) {
                selected[slot] = selected[i];
            }
        }
        selected
    }
}

impl SolveSelection {
    pub fn kick() -> Self {
        Self {
            phase: Phase::Kick,
            roots: Vec::new(),
        }
    }

    pub fn impact(due: &SweepBatch, bodies: &RigidBodySet) -> Self {
        let roots = due
            .hits
            .iter()
            .flat_map(|hit| hit.bodies)
            .filter(|&h| bodies[h].is_dynamic())
            .collect();
        Self {
            phase: Phase::Impact,
            roots,
        }
    }

    pub fn roots(&self) -> &[RigidBodyHandle] {
        &self.roots
    }

    pub fn reachable(
        &self,
        narrow: &NarrowPhase,
        bodies: &RigidBodySet,
        colliders: &ColliderSet,
        joints: &ImpulseJointSet,
    ) -> Vec<RigidBodyHandle> {
        debug_assert_eq!(self.phase, Phase::Impact);
        let mut seen = std::collections::HashSet::with_capacity(self.roots.len());
        let mut queue = Vec::with_capacity(self.roots.len());
        let mut visit = |h: RigidBodyHandle, queue: &mut Vec<RigidBodyHandle>| {
            let body = &bodies[h];
            if body.is_dynamic() && body.is_enabled() && seen.insert(h) {
                queue.push(h);
            }
        };
        for &h in self.roots() {
            visit(h, &mut queue);
        }
        let mut index = 0;
        while let Some(&h) = queue.get(index) {
            index += 1;
            for &co in bodies[h].colliders() {
                for (edge, other) in narrow.touching_edges_with(co) {
                    let pair = narrow.contact_pair_at(edge).expect("live contact edge");
                    if !pair.solver_manifolds().iter().any(touching) {
                        continue;
                    }
                    if let Some(parent) = colliders[other].parent {
                        visit(parent.handle, &mut queue);
                    }
                }
            }
            for (a, b, _, joint) in joints.attached_enabled_joints(h) {
                if passive(joint) {
                    visit(if h == a { b } else { a }, &mut queue);
                }
            }
        }
        queue
    }

    pub(super) fn initial(state: &State) -> Option<Self> {
        let mut roots = Vec::new();
        let check_support = !state.integration_parameters.contact_recycling
            && !state.integration_parameters.contact_clustering;
        for pair in state.narrow_phase.contact_pairs() {
            if !pair.has_any_active_contact() {
                continue;
            }
            let [Some(a), Some(b)] = [pair.collider1, pair.collider2]
                .map(|h| state.colliders[h].parent.map(|p| p.handle))
            else {
                continue;
            };
            let [first, second] = [a, b].map(|h| &state.bodies[h]);
            if [first, second]
                .iter()
                .all(|body| body.is_fixed() || body.is_sleeping())
            {
                continue;
            }
            let closing = pair.solver_manifolds().iter().any(|m| {
                if !touching(m) {
                    return false;
                }
                let normal = m.data.normal;
                let dom = m.data.relative_dominance;
                m.data.solver_contacts.iter().enumerate().any(|(i, sc)| {
                    if check_support && m.data.continued_rows & (1 << i) != 0 {
                        return false;
                    }
                    let point = &m.points[sc.contact_indices()[0] as usize].data;
                    let p = if dom <= 0 {
                        first.center_of_mass() + point.solver_dp1
                    } else {
                        point.solver_dp1
                    };
                    (second.velocity_at_point(p) - first.velocity_at_point(p)).dot(normal) < 0.
                })
            });
            if closing {
                roots.extend([a, b].into_iter().filter(|&h| state.bodies[h].is_dynamic()));
            }
        }
        if roots.is_empty() {
            return None;
        }
        roots.sort_unstable_by_key(|&h| h.into_raw_parts());
        roots.dedup();
        Some(Self {
            phase: Phase::Impact,
            roots,
        })
    }

    pub fn closure(
        &self,
        active: &[RigidBodyHandle],
        bodies: &mut RigidBodySet,
        graph: &SolverContactGraph,
        store: &ManifoldStore<'_>,
        joints: &[JointGraphEdge],
        indices: &[JointIndex],
    ) -> ImpactClosure {
        debug_assert_eq!(self.phase, Phase::Impact);
        let mut groups = Components::new(active.iter().map(|&h| bodies[h].is_dynamic()));
        for (_, refs) in graph.buckets() {
            for &id in refs {
                let m = store.get(id);
                if touching(m) {
                    groups.connect(m.data.solver_body_ids);
                }
            }
        }
        for &id in indices {
            let joint = &joints[id].weight;
            if passive(joint) {
                groups.connect(joint.solver_body_ids);
            }
        }
        let selected = groups.select(self.roots.iter().map(|&h| {
            let slot = bodies[h].ids.active_set_id;
            assert_eq!(
                active.get(slot as usize),
                Some(&h),
                "impact island not awake"
            );
            slot
        }));
        let accepts = |ids: [u32; 2]| {
            ids.iter()
                .any(|&id| id != u32::MAX && selected[id as usize])
        };
        let mut filtered = SolverContactGraph::new();
        for (color, refs) in graph.buckets() {
            for &id in refs {
                let m = store.get(id);
                if touching(m) && accepts(m.data.solver_body_ids) {
                    filtered.insert(color, id);
                    if m.data.restitution != 0. {
                        for slot in m.data.solver_body_ids {
                            if slot != u32::MAX && selected[slot as usize] {
                                bodies
                                    .index_mut_internal(active[slot as usize])
                                    .drift_excluded = true;
                            }
                        }
                    }
                }
            }
        }
        let joints = indices
            .iter()
            .copied()
            .filter(|&i| {
                let joint = &joints[i].weight;
                passive(joint) && accepts(joint.solver_body_ids)
            })
            .collect();
        ImpactClosure {
            graph: filtered,
            selected,
            joints,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct SolvedRow {
    pub edge: usize,
    pub ordinal: usize,
    pub row: usize,
    pub point: u8,
}

struct SolvedJoint {
    handle: ImpulseJointHandle,
    child: RigidBodyHandle,
    slot: u32,
}

pub(crate) type JointFreeVelocity = (Vector, AngVector);

pub(crate) struct SolvedPass {
    pub phase: Phase,
    pub window: Window,
    pub arrivals: Vec<SweepHit>,
    pub contact_tolerance: f64,
    pub rows: Vec<SolvedRow>,
    pub affected: Vec<RigidBodyHandle>,
    pub projection: SweepProjection,
    pub sweep_queries: usize,
    pub skipped_iterations: usize,
    pub reused_contact_chunks: usize,
    #[cfg(feature = "bench-narrow")]
    pub solve_time: std::time::Duration,
    #[cfg(feature = "bench-narrow")]
    pub sweep_time: std::time::Duration,
    joints: Vec<SolvedJoint>,
    free_slots: Vec<u32>,
    free_values: Vec<Option<JointFreeVelocity>>,
}

impl SolvedPass {
    pub fn new(phase: Phase, window: Window) -> Self {
        Self {
            phase,
            window,
            arrivals: Vec::new(),
            contact_tolerance: 0.,
            rows: Vec::new(),
            affected: Vec::new(),
            projection: SweepProjection::default(),
            sweep_queries: 0,
            skipped_iterations: 0,
            reused_contact_chunks: 0,
            #[cfg(feature = "bench-narrow")]
            solve_time: std::time::Duration::ZERO,
            #[cfg(feature = "bench-narrow")]
            sweep_time: std::time::Duration::ZERO,
            joints: Vec::new(),
            free_slots: Vec::new(),
            free_values: Vec::new(),
        }
    }

    pub fn begin(&mut self, phase: Phase, window: Window) {
        self.phase = phase;
        self.window = window;
        self.arrivals.clear();
        self.rows.clear();
        self.affected.clear();
        self.projection.clear();
        self.sweep_queries = 0;
        self.skipped_iterations = 0;
        self.reused_contact_chunks = 0;
        #[cfg(feature = "bench-narrow")]
        {
            self.sweep_time = std::time::Duration::ZERO;
        }
        self.joints.clear();
        self.free_slots.clear();
        self.free_values.clear();
    }

    pub fn freeze(
        &mut self,
        graph: &SolverContactGraph,
        store: &ManifoldStore<'_>,
        joints: &[JointGraphEdge],
        indices: &[JointIndex],
    ) {
        self.joints.clear();
        self.free_slots.clear();
        self.free_values.clear();
        self.joints.extend(indices.iter().filter_map(|&id| {
            let joint = &joints[id].weight;
            (passive(joint) || (self.phase == Phase::Kick && !joint.data.motor_axes.is_empty()))
                .then_some(SolvedJoint {
                    handle: joint.handle,
                    child: joint.body2,
                    slot: joint.solver_body_ids[1],
                })
        }));
        self.joints.sort_unstable_by_key(|j| j.handle.0);
        self.rows.clear();
        for (_, refs) in graph.buckets() {
            for &id in refs {
                let rows = &store.get(id).data.solver_contacts;
                for (row, contact) in rows.iter().enumerate() {
                    let point = contact.contact_indices()[0];
                    assert!(
                        point < u64::from(u8::MAX),
                        "contact point outside solver table"
                    );
                    self.rows.push(SolvedRow {
                        edge: id.edge as usize,
                        ordinal: id.manifold as usize,
                        row,
                        point: point as u8,
                    });
                }
            }
        }
        self.rows.sort_unstable();
    }

    #[cfg(test)]
    pub fn solved(&self, edge: usize, ordinal: usize) -> bool {
        self.rows
            .binary_search_by_key(&(edge, ordinal), |r| (r.edge, r.ordinal))
            .is_ok()
    }

    pub fn solved_joint(&self, handle: ImpulseJointHandle) -> bool {
        self.joint(handle).is_some()
    }

    fn joint(&self, handle: ImpulseJointHandle) -> Option<&SolvedJoint> {
        let index = self
            .joints
            .binary_search_by_key(&handle.0, |j| j.handle.0)
            .ok()?;
        Some(&self.joints[index])
    }

    pub fn prepare_joint_free(
        &mut self,
        active: &[RigidBodyHandle],
        bodies: &RigidBodySet,
    ) -> (&[u32], &mut [Option<JointFreeVelocity>]) {
        debug_assert_eq!(self.phase, Phase::Kick);
        for joint in &mut self.joints {
            if active.get(joint.slot as usize) != Some(&joint.child)
                || !bodies[joint.child].is_dynamic()
            {
                joint.slot = u32::MAX;
                continue;
            }
            self.free_slots.push(joint.slot);
        }
        self.free_slots.sort_unstable();
        self.free_slots.dedup();
        self.free_values.resize(self.free_slots.len(), None);
        (&self.free_slots, &mut self.free_values)
    }

    pub fn solved_joint_free(
        &self,
        handle: ImpulseJointHandle,
        child: RigidBodyHandle,
    ) -> Option<JointFreeVelocity> {
        let joint = self.joint(handle)?;
        if joint.child != child || self.phase != Phase::Kick {
            return None;
        }
        let index = self.free_slots.binary_search(&joint.slot).ok()?;
        self.free_values[index]
    }
}

#[must_use]
pub(super) struct CheckedDrift {
    start: f64,
    through: f64,
    due: SweepBatch,
}

#[derive(Default)]
pub(crate) struct Clock {
    pub time: f64,
    pub end: f64,
    pub due: SweepBatch,
    pub(super) pending: SweepProjection,
    paths: Vec<Drift>,
    candidates: SweepBatch,
    spare: SweepBatch,
    pub(super) prepared: bool,
    #[cfg(test)]
    arrivals: usize,
    #[cfg(test)]
    first_hit: Option<crate::solver::kernel::dynamics::ccd::ccd_solver::SweepHit>,
    #[cfg(test)]
    repeated: usize,
    #[cfg(test)]
    min_step: f64,
}

impl Clock {
    pub fn begin(&mut self, state: &State, order: &[RigidBodyHandle], time: f64, end: f64) {
        #[cfg(test)]
        {
            self.arrivals = 0;
            self.first_hit = None;
            self.repeated = 0;
            self.min_step = f64::INFINITY;
        }
        self.time = time;
        self.end = end;
        self.prepared = false;
        self.pending.clear();
        self.due.hits.clear();
        self.due.sensors.clear();
        self.paths.clear();
        self.paths
            .extend(order.iter().enumerate().map(|(slot, &h)| {
                let rb = &state.bodies[h];
                debug_assert_eq!(slot, rb.slot);
                Drift {
                    body: h,
                    time,
                    pose: *rb.position(),
                    local_com: rb.local_center_of_mass(),
                    linear: rb.linvel(),
                    angular: rb.angvel(),
                }
            }));
    }

    pub fn window(&self, external_dt: f64) -> Window {
        Window {
            time: self.time,
            external_dt,
            drift_dt: self.end - self.time,
        }
    }

    pub(in crate::solver) fn paths(&self) -> &[Drift] {
        &self.paths
    }

    pub fn adopt(&mut self, state: &State, pass: &SolvedPass) {
        let anchor = |path: &mut Drift| {
            let rb = &state.bodies[path.body];
            let velocity = if rb.is_sleeping() || rb.is_fixed() {
                RigidBodyVelocity::zero()
            } else if rb.is_dynamic() {
                rb.ccd_vels
            } else {
                rb.vels
            };
            path.time = self.time;
            path.pose = rb.pos.position;
            path.linear = velocity.linvel;
            path.angular = velocity.angvel;
        };
        match pass.phase {
            Phase::Kick => self.paths.iter_mut().for_each(anchor),
            Phase::Impact => {
                for &h in &pass.affected {
                    let path = &mut self.paths[state.bodies[h].slot];
                    debug_assert_eq!(path.body, h);
                    anchor(path);
                }
            }
        }
    }

    pub fn prepare_drift(&self, state: &mut State) {
        for h in state.islands.active_bodies() {
            let rb = state.bodies.index_mut_internal(h);
            let path = &self.paths[rb.slot];
            debug_assert_eq!(h, path.body);
            rb.pos.next_position = path.at(self.time);
        }
    }

    fn capture_support(state: &mut State, pass: &SolvedPass) {
        for row in &pass.rows {
            let pair = state
                .narrow_phase
                .contact_pair_at(row.edge as u32)
                .expect("live solved contact");
            let m = &pair.solver_manifolds()[row.ordinal];
            let point = &m.points[row.point as usize].data;
            let loaded = touching(m)
                && m.data.solver_contacts[row.row].dist <= 0.
                && point.loaded
                && point.impulse.is_finite();
            for h in [m.data.rigid_body1, m.data.rigid_body2]
                .into_iter()
                .flatten()
            {
                let rb = state.bodies.index_mut_internal(h);
                rb.drift_supported |= loaded && rb.is_dynamic();
                rb.drift_excluded |= m.data.restitution != 0.;
            }
        }
        for joint in &pass.joints {
            let j = state
                .impulse_joints
                .get(joint.handle)
                .expect("live solved joint");
            for h in [j.body1, j.body2] {
                state.bodies.index_mut_internal(h).drift_excluded = true;
            }
        }
    }

    pub(super) fn validate_drift(
        &mut self,
        state: &mut State,
        hooks: &dyn PhysicsHooks,
        pass: &mut SolvedPass,
    ) -> Result<CheckedDrift, String> {
        self.adopt(state, pass);
        #[cfg(test)]
        if self.trace() {
            let (_, store, _) = state.narrow_phase.solver_data();
            let mut rows = Vec::new();
            for row in &pass.rows {
                let id =
                    crate::solver::kernel::dynamics::solver::solver_contact_graph::ContactRef {
                        edge: row.edge as u32,
                        manifold: row.ordinal as u32,
                    };
                let point = store.get(id).points[row.point as usize].data;
                rows.push((row.edge, row.ordinal, row.row, point.impulse));
            }
            eprintln!(
                "TOI {:?} at={:e} end={:e} due={:?} bodies={:?} J={:?}",
                pass.phase,
                self.time,
                self.end,
                self.due.hits.first(),
                &pass.affected[..pass.affected.len().min(6)],
                &rows[..rows.len().min(16)]
            );
        }
        pass.contact_tolerance = state.integration_parameters.allowed_linear_error();
        if pass.phase == Phase::Impact {
            std::mem::swap(&mut pass.arrivals, &mut self.due.hits);
        }
        let scene = SweepScene {
            bodies: &state.bodies,
            colliders: &state.colliders,
            joints: &state.impulse_joints,
            narrow_phase: &state.narrow_phase,
            solved: Some(pass),
            hooks,
        };
        let mut queries = 0;
        #[cfg(feature = "bench-narrow")]
        let started = std::time::Instant::now();
        let drift = self.search(pass.window, |window, paths, out| {
            queries += 1;
            state.ccd_solver.query_continuous(scene, window, paths, out)
        })?;
        #[cfg(feature = "bench-narrow")]
        {
            pass.sweep_time = started.elapsed();
        }
        pass.sweep_queries = queries;
        if pass.phase == Phase::Kick && drift.through < self.end && !drift.due.hits.is_empty() {
            #[cfg(feature = "bench-narrow")]
            let started = std::time::Instant::now();
            self.pending.predict(&drift.due.hits, state);
            #[cfg(feature = "bench-narrow")]
            {
                pass.solve_time += started.elapsed();
            }
        }
        Ok(drift)
    }

    fn accept(&mut self, window: &mut Window, drift: CheckedDrift) {
        debug_assert_eq!(drift.start, self.time);
        debug_assert_eq!(window.time, self.time);
        window.drift_dt = drift.through - self.time;
        self.time = drift.through;
        self.spare = std::mem::replace(&mut self.due, drift.due);
        self.prepared = false;
    }

    pub(super) fn commit(&mut self, state: &mut State, pass: &mut SolvedPass, drift: CheckedDrift) {
        self.accept(&mut pass.window, drift);
        if pass.phase == Phase::Kick && !self.due.hits.is_empty() && self.time < self.end {
            Self::capture_support(state, pass);
        }
        #[cfg(test)]
        if let Some(&hit) = self.due.hits.first() {
            self.first_hit.get_or_insert(hit);
            self.arrivals += 1;
            self.min_step = self.min_step.min(pass.window.drift_dt);
            self.repeated += usize::from(
                pass.arrivals
                    .first()
                    .is_some_and(|h| h.bodies == hit.bodies),
            );
            if self.arrivals == 64 || self.trace() {
                let anchors = hit.bodies.map(|h| self.paths[state.bodies[h].slot]);
                eprintln!(
                    "TOI arrivals={} repeat={} min_dt={:e} first={:?} window={:?} hit={hit:?} anchors={anchors:?}",
                    self.arrivals, self.repeated, self.min_step, self.first_hit, pass.window
                );
            }
        }
        self.prepare_drift(state);
    }

    #[cfg(test)]
    fn trace(&self) -> bool {
        (self.arrivals <= 3 || self.arrivals.is_power_of_two())
            && std::env::var_os("ISLEWARD_TOI_TRACE").is_some()
    }

    fn search(
        &mut self,
        window: Window,
        mut query: impl FnMut(Window, &[Drift], &mut SweepBatch) -> Frontier,
    ) -> Result<CheckedDrift, String> {
        let mut due = std::mem::take(&mut self.spare);
        due.hits.clear();
        due.sensors.clear();
        let mut cursor = self.time;
        let mut upper = self.end;
        #[cfg(test)]
        let mut queries = (0_usize, None);
        #[cfg(test)]
        let mut depth = (0_usize, 0_usize, f64::INFINITY);
        while cursor < self.end {
            self.candidates.hits.clear();
            self.candidates.sensors.clear();
            // 查询按 time + drift_dt 求右端。若差值回加不精确，拆窗后复查余段。
            let mut drift_dt = upper - cursor;
            if cursor + drift_dt != upper {
                drift_dt = cursor.midpoint(upper) - cursor;
            }
            let queried_end = cursor + drift_dt;
            debug_assert!(cursor < queried_end && queried_end <= upper);
            let range = Window {
                time: cursor,
                external_dt: window.external_dt,
                drift_dt,
            };
            #[cfg(test)]
            let timer = ((queries.0 < 3 || (queries.0 + 1).is_power_of_two()) && self.trace())
                .then(|| {
                    eprintln!("TOI enter query={} range={range:?}", queries.0 + 1);
                    std::time::Instant::now()
                });
            let result = query(range, &self.paths, &mut self.candidates);
            #[cfg(test)]
            {
                let at = match result {
                    Frontier::Refine { safe, .. } => {
                        depth.0 += 1;
                        depth.1 = depth.1.max(depth.0);
                        safe
                    }
                    Frontier::Hit { at } => at,
                    Frontier::Clear => {
                        depth.0 = 0;
                        queried_end
                    }
                };
                if at > cursor {
                    depth.2 = depth.2.min(at - cursor);
                }
                if let Some(begin) = timer {
                    eprintln!(
                        "TOI query {range:?} -> {result:?} dt={:?} depth={} max_depth={} min_advance={:e} hit={:?}",
                        begin.elapsed(),
                        depth.0,
                        depth.1,
                        depth.2,
                        self.candidates.hits.first()
                    );
                }
                queries.0 += 1;
                queries.1.get_or_insert((range, result));
                if queries.0 == 64 {
                    eprintln!(
                        "TOI queries=64 first={:?} latest={range:?} frontier={result:?} anchors={:?}",
                        queries.1,
                        &self.paths[..self.paths.len().min(4)]
                    );
                }
            }
            let through = match result {
                Frontier::Clear => queried_end,
                Frontier::Hit { at } => at,
                Frontier::Refine { safe, .. } => safe,
            };
            if !(cursor..=queried_end).contains(&through) {
                return Err(format!("invalid CCD frontier {result:?} for {range:?}"));
            }
            due.sensors.extend(
                self.candidates
                    .sensors
                    .iter()
                    .copied()
                    .filter(|s| s.at > cursor && s.at <= through),
            );
            match result {
                Frontier::Clear => {
                    cursor = through;
                    upper = self.end;
                }
                Frontier::Hit { at } => {
                    if at == cursor || self.candidates.hits.is_empty() {
                        return Err(format!("invalid CCD arrival {at} in {range:?}"));
                    }
                    std::mem::swap(&mut due.hits, &mut self.candidates.hits);
                    cursor = at;
                    break;
                }
                Frontier::Refine { safe, upper: bound } => {
                    let next = if safe == cursor && bound == queried_end {
                        safe.midpoint(bound)
                    } else {
                        bound
                    };
                    if !(safe < next
                        && bound <= queried_end
                        && (safe > cursor || next < queried_end))
                    {
                        return Err(format!("invalid CCD refinement {result:?} for {range:?}"));
                    }
                    upper = next;
                    cursor = safe;
                }
            }
        }
        Ok(CheckedDrift {
            start: self.time,
            through: cursor,
            due,
        })
    }
}

#[cfg(test)]
mod tests;

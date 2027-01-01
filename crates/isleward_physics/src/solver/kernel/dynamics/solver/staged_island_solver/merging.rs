mod load;

use super::{ContactRef, ManifoldStore, RigidBodyHandle, diagnostics::Diagnostics};
use crate::precision::{CONTACT_BAND_M, RIGID_CONTACT_M, STICK_SPEED_MPS};
use crate::solver::kernel::{
    dynamics::{
        IntegrationParameters, RigidBody, RigidBodySet,
        rigid_body::gyroscopic_corrected_angvel,
        solver::{
            contact_constraint::compute_tangent_contact_directions,
            solver_contact_graph::SolverContactGraph,
        },
    },
    geometry::SolverFlags,
    math::Vector,
    pipeline::toi::{SolvedPass, SolvedRow},
};
use crate::solver::layout::{LAYOUT_LIMIT, MergedBody};
use load::{Balance, Wrench};

#[derive(Clone, Copy)]
struct Face {
    start: usize,
    count: usize,
    side: usize,
    parent: Option<usize>,
}

#[derive(Default, Clone)]
struct Node {
    root: usize,
    size: usize,
    rejected: bool,
    recapture: bool,
    platform: Option<Vector>,
    velocity: Vector,
    force: Vector,
    mass: f64,
    base: Option<usize>,
    force_scale: f64,
    torque_scale: f64,
    face: Option<Face>,
    children: usize,
    load: Wrench,
}

pub(super) struct Assembly {
    nodes: Vec<Node>,
    leaves: Vec<usize>,
    all: Vec<SolvedRow>,
    impulses: Vec<Vector>,
    reused: Vec<bool>,
    arms: Vec<Vector>,
    graph: SolverContactGraph,
}

impl Default for Assembly {
    fn default() -> Self {
        Self {
            nodes: Vec::new(),
            leaves: Vec::new(),
            all: Vec::new(),
            impulses: Vec::new(),
            reused: Vec::new(),
            arms: Vec::new(),
            graph: SolverContactGraph::new(),
        }
    }
}

fn reference(r: SolvedRow) -> ContactRef {
    ContactRef {
        edge: r.edge as u32,
        manifold: r.ordinal as u32,
    }
}

fn root(nodes: &mut [Node], mut i: usize) -> usize {
    while nodes[i].root != i {
        nodes[i].root = nodes[nodes[i].root].root;
        i = nodes[i].root;
    }
    i
}

fn dynamic(slots: [u32; 2], nodes: &[Node]) -> [Option<usize>; 2] {
    slots.map(|s| (s != u32::MAX && nodes[s as usize].size > 0).then_some(s as usize))
}

pub(super) fn free_spin(rb: &RigidBody, dt: f64) -> Vector {
    if rb.angvel() == Vector::ZERO || !rb.forces.gyroscopic_forces_enabled {
        return rb.angvel();
    }
    let local = &rb.mprops.local_mprops;
    gyroscopic_corrected_angvel(
        rb.angvel(),
        rb.pos.position.rotation * local.principal_inertia_local_frame,
        local.principal_inertia(),
        local.inv_principal_inertia,
        dt,
    )
}

impl Assembly {
    fn connect(
        &mut self,
        active: &[RigidBodyHandle],
        bodies: &RigidBodySet,
        store: &ManifoldStore,
        rows: &[SolvedRow],
    ) {
        self.nodes.clear();
        self.nodes
            .extend(active.iter().enumerate().map(|(i, &id)| Node {
                root: i,
                size: usize::from(bodies[id].is_dynamic()),
                ..Node::default()
            }));
        for r in rows.iter().filter(|r| r.row == 0) {
            let d = &store.get(reference(*r)).data;
            let [Some(a), Some(b)] = dynamic(d.solver_body_ids, &self.nodes) else {
                continue;
            };
            let mut a = root(&mut self.nodes, a);
            let mut b = root(&mut self.nodes, b);
            if a == b {
                continue;
            }
            if self.nodes[a].size < self.nodes[b].size {
                std::mem::swap(&mut a, &mut b);
            }
            self.nodes[b].root = a;
            self.nodes[a].size += self.nodes[b].size;
        }
        for (i, &id) in active.iter().enumerate() {
            let rb = &bodies[id];
            if !rb.is_dynamic() {
                continue;
            }
            let set = root(&mut self.nodes, i);
            self.nodes[i].root = set;
            let im = rb.mprops.effective_inv_mass;
            let group = &mut self.nodes[set];
            let reference = bodies[active[set]].linvel();
            group.recapture |= rb.linvel() != reference || rb.angvel() != Vector::ZERO;
            group.rejected |= group.size < 2
                || rb.driven
                || rb.is_sleeping()
                || !rb.mprops.flags.is_empty()
                || rb.forces.torque != Vector::ZERO
                || rb.damping != Default::default()
                || im.x <= 0.
                || im != Vector::splat(im.x);
            if !group.rejected {
                group.velocity = reference;
                group.mass += im.x.recip();
                group.force += rb.forces.force;
            }
        }
    }

    fn boundary(&mut self, bodies: &RigidBodySet, store: &ManifoldStore, row: SolvedRow) {
        let m = store.get(reference(row));
        let d = &m.data;
        let ends = dynamic(d.solver_body_ids, &self.nodes);
        let i = ends[0].or(ends[1]).unwrap();
        let index = self.nodes[i].root;
        let set = &mut self.nodes[index];
        if set.rejected {
            return;
        }
        if d.restitution != 0.
            || d.solver_flags.contains(SolverFlags::DRIVEN_CONTACT)
            || d.solver_contacts.iter().any(|c| {
                if c.tangent_velocity != Vector::ZERO || !c.dist.is_finite() {
                    return true;
                }
                if c.dist >= -CONTACT_BAND_M {
                    return false;
                }
                // 与窄相同量级的坐标舍入，只用于辨认恰处在容差边界的点。
                let scale = |id: Option<RigidBodyHandle>, anchor: Vector| {
                    let origin = id.map_or(Vector::ZERO, |h| bodies[h].pos.position.translation);
                    (origin.abs() + anchor.abs()).max_element()
                };
                let size = scale(d.rigid_body1, c.anchor1) + scale(d.rigid_body2, c.anchor2);
                -c.dist - CONTACT_BAND_M > (size * 64. * f64::EPSILON).min(RIGID_CONTACT_M)
            })
        {
            set.rejected = true;
            return;
        }
        if ends.iter().all(Option::is_some) {
            set.rejected |= d.relative_dominance != 0;
            return;
        }
        let boundary = if ends[0].is_none() {
            d.rigid_body1
        } else {
            d.rigid_body2
        };
        let mut velocity = Vector::ZERO;
        if let Some(id) = boundary {
            let rb = &bodies[id];
            set.rejected |= rb.is_dynamic() || rb.angvel() != Vector::ZERO;
            velocity = rb.linvel();
        }
        let member = if ends[0].is_some() {
            d.rigid_body1
        } else {
            d.rigid_body2
        };
        let delta = velocity - bodies[member.expect("dynamic face")].linvel();
        set.rejected |= *set.platform.get_or_insert(velocity) != velocity
            || delta.dot(d.normal) != 0.
            || delta.length_squared() > STICK_SPEED_MPS.powi(2);
    }

    fn accelerate(
        &mut self,
        active: &[RigidBodyHandle],
        bodies: &RigidBodySet,
        dt: f64,
        max_speed: f64,
    ) {
        for (i, group) in self.nodes.iter_mut().enumerate() {
            if group.root != i || group.rejected || group.size == 0 {
                continue;
            }
            group.velocity = group
                .platform
                .unwrap_or_else(|| group.velocity + group.force / group.mass * dt);
            group.rejected = (group.recapture && group.platform.is_none())
                || !group.velocity.is_finite()
                || group.velocity.length() > max_speed;
        }
        for (i, &id) in active.iter().enumerate() {
            let set = self.nodes[i].root;
            let group = &self.nodes[set];
            if self.nodes[i].size == 0 || group.rejected {
                continue;
            }
            let rb = &bodies[id];
            let delta = match group.platform {
                Some(v) => v - rb.linvel(),
                None => group.force / group.mass * dt,
            };
            if group.recapture {
                let w = free_spin(rb, dt);
                if delta.length() + w.length() * rb.mprops.max_extent() > STICK_SPEED_MPS {
                    self.nodes[set].rejected = true;
                    continue;
                }
                if w != Vector::ZERO {
                    let local = &rb.mprops.local_mprops;
                    let axes = rb.pos.position.rotation * local.principal_inertia_local_frame;
                    self.nodes[i].load.angular =
                        -(axes * (local.principal_inertia() * (axes.inverse() * w)));
                }
            }
            let group = &self.nodes[set];
            let required = delta / rb.mprops.effective_inv_mass.x - rb.forces.force * dt;
            // 自由组里底座也受反力。先选受力最大的节点为根，最后逐项验算根部余量。
            if group.platform.is_none()
                && group.base.is_none_or(|j| {
                    self.nodes[j].load.linear.length_squared() < required.length_squared()
                })
            {
                self.nodes[set].base = Some(i);
            }
            self.nodes[i].load.linear = required;
        }
    }

    fn supports(&mut self, bodies: &RigidBodySet, store: &ManifoldStore, rows: &[SolvedRow]) {
        for (start, &r) in rows.iter().enumerate().filter(|(_, r)| r.row == 0) {
            let m = store.get(reference(r));
            let d = &m.data;
            let ends = dynamic(d.solver_body_ids, &self.nodes);
            let set = self.nodes[ends[0].or(ends[1]).unwrap()].root;
            if self.nodes[set].rejected
                || d.solver_contacts.len() < 3
                || d.solver_flags.contains(SolverFlags::PREDICTED_SUPPORT)
                || d.solver_contacts.iter().any(|c| c.dist > RIGID_CONTACT_M)
            {
                continue;
            }
            if self.nodes[set].recapture {
                let mut loaded = 0;
                let mut separating = false;
                for row in &rows[start..start + d.solver_contacts.len()] {
                    let p = &m.points[row.point as usize].data;
                    loaded += usize::from(p.warmstart_impulse > 0.);
                    let velocity = |id: Option<RigidBodyHandle>, arm: Vector| {
                        id.map_or(Vector::ZERO, |h| {
                            bodies[h].linvel() + bodies[h].angvel().cross(arm)
                        })
                    };
                    let relative = velocity(d.rigid_body2, p.solver_dp2)
                        - velocity(d.rigid_body1, p.solver_dp1);
                    separating |= relative.dot(d.normal) > 0.;
                }
                if loaded < 3 || separating {
                    continue;
                }
            }
            for side in 0..2 {
                let Some(i) = ends[side] else { continue };
                if self.nodes[set].base == Some(i) {
                    continue;
                }
                let force = self.nodes[i].load.linear;
                let axis = if side == 0 { -d.normal } else { d.normal };
                let n = axis.dot(force);
                if n <= 0. || (force - axis * n).length_squared() > (n * d.friction).powi(2) {
                    continue;
                }
                // 跨列棱边也能给出四点流形，但若所有力臂产生同向力矩，它不能单独承托本体。
                let mut min = Vector::splat(f64::INFINITY);
                let mut max = Vector::splat(f64::NEG_INFINITY);
                for row in &rows[start..start + d.solver_contacts.len()] {
                    let p = &m.points[row.point as usize].data;
                    let moment = [p.solver_dp1, p.solver_dp2][side].cross(force);
                    min = min.min(moment);
                    max = max.max(moment);
                }
                if min.cmpgt(Vector::ZERO).any() || max.cmplt(Vector::ZERO).any() {
                    continue;
                }
                if self.nodes[i].face.is_some() {
                    self.nodes[set].rejected = true;
                    break;
                }
                let parent = ends[1 - side];
                self.nodes[i].face = Some(Face {
                    start,
                    count: d.solver_contacts.len(),
                    side,
                    parent,
                });
                if let Some(j) = parent {
                    self.nodes[j].children += 1;
                }
            }
        }
    }

    fn balance(&mut self, store: &ManifoldStore, rows: &[SolvedRow], warmstart: f64) {
        self.impulses.clear();
        self.impulses.resize(rows.len(), Vector::ZERO);
        self.reused.clear();
        self.reused.resize(rows.len(), false);
        self.leaves.clear();
        for i in 0..self.nodes.len() {
            let node = &self.nodes[i];
            if node.size == 0 || self.nodes[node.root].rejected {
                continue;
            }
            if node.face.is_none() {
                let set = node.root;
                self.nodes[set].rejected = node.children == 0 || self.nodes[set].base != Some(i);
            } else if node.children == 0 {
                self.leaves.push(i);
            }
        }
        while let Some(i) = self.leaves.pop() {
            let set = self.nodes[i].root;
            if self.nodes[set].rejected {
                continue;
            }
            let face = self.nodes[i].face.unwrap();
            let m = store.get(reference(rows[face.start]));
            let range = face.start..face.start + face.count;
            let arms = |r: &SolvedRow| {
                let p = &m.points[r.point as usize].data;
                [p.solver_dp1, p.solver_dp2]
            };
            self.arms.clear();
            self.arms
                .extend(rows[range.clone()].iter().map(|r| arms(r)[face.side]));
            let sign = if face.side == 0 { 1. } else { -1. };
            let out = &mut self.impulses[range.clone()];
            if warmstart > 0. {
                let axis = -m.data.normal;
                for (r, f) in rows[range.clone()].iter().zip(out.iter_mut()) {
                    let data = &m.points[r.point as usize].data;
                    let t = data.warmstart_tangent_world;
                    *f = (sign * warmstart)
                        * (axis * data.warmstart_impulse + (t - axis * axis.dot(t)));
                }
            }
            let Some(balance) = self.nodes[i].load.distribute(
                -sign * m.data.normal,
                m.data.friction,
                &self.arms,
                out,
            ) else {
                self.nodes[set].rejected = true;
                continue;
            };
            if balance == Balance::Reused {
                self.reused[range.clone()].fill(true);
            }
            for (r, f) in rows[range].iter().zip(out) {
                if let Some(j) = face.parent {
                    let arm = arms(r)[1 - face.side];
                    self.nodes[j].load.add(arm, *f);
                    if self.nodes[set].base == Some(j) {
                        let size = f.length();
                        self.nodes[set].force_scale += size;
                        self.nodes[set].torque_scale += size * arm.length();
                    }
                }
                *f *= sign;
            }
            if let Some(j) = face.parent {
                self.nodes[j].children -= 1;
                if self.nodes[j].children == 0 && self.nodes[j].face.is_some() {
                    self.leaves.push(j);
                }
            }
        }
        for i in 0..self.nodes.len() {
            if self.nodes[i].children != 0 {
                let set = self.nodes[i].root;
                self.nodes[set].rejected = true;
            }
            if let Some(base) = self.nodes[i].base {
                let residual = self.nodes[base].load;
                let group = &mut self.nodes[i];
                let eps = 128. * f64::EPSILON;
                group.rejected |= residual.linear.length() > eps * group.force_scale
                    || residual.angular.length() > eps * group.torque_scale;
            }
        }
    }

    fn accepts(&self, store: &ManifoldStore, id: ContactRef) -> bool {
        let ends = dynamic(store.get(id).data.solver_body_ids, &self.nodes);
        !self.nodes[self.nodes[ends[0].or(ends[1]).unwrap()].root].rejected
    }

    pub fn prepare(
        &mut self,
        active: &[RigidBodyHandle],
        bodies: &RigidBodySet,
        store: &ManifoldStore,
        pass: &mut SolvedPass,
        params: &IntegrationParameters,
    ) -> bool {
        self.connect(active, bodies, store, &pass.rows);
        if !self.nodes.iter().any(|n| n.size >= 2 && !n.rejected) {
            return false;
        }
        for &r in pass.rows.iter().filter(|r| r.row == 0) {
            self.boundary(bodies, store, r);
        }
        self.accelerate(
            active,
            bodies,
            pass.window.external_dt,
            params.max_linear_velocity(),
        );
        self.supports(bodies, store, &pass.rows);
        self.balance(store, &pass.rows, params.warmstart_coefficient);
        pass.merged_bodies = self
            .nodes
            .iter()
            .filter(|n| n.size != 0 && !self.nodes[n.root].rejected)
            .count();
        pass.merged_bodies != 0
    }

    pub fn complete(&self) -> bool {
        self.nodes
            .iter()
            .all(|n| n.size == 0 || !self.nodes[n.root].rejected)
    }

    pub fn separate(
        &mut self,
        store: &ManifoldStore,
        graph: &SolverContactGraph,
        pass: &mut SolvedPass,
    ) -> SolverContactGraph {
        self.graph.refill(&[]);
        for (color, ids) in graph.buckets() {
            for &id in ids {
                if !self.accepts(store, id) {
                    self.graph.insert(color, id);
                }
            }
        }
        std::mem::swap(&mut self.all, &mut pass.rows);
        pass.rows.clear();
        pass.rows.extend(
            self.all
                .iter()
                .copied()
                .filter(|&r| !self.accepts(store, reference(r))),
        );
        std::mem::take(&mut self.graph)
    }

    pub fn restore(&mut self, graph: SolverContactGraph, pass: &mut SolvedPass) {
        self.graph = graph;
        std::mem::swap(&mut self.all, &mut pass.rows);
    }

    pub fn commit(
        &mut self,
        active: &[RigidBodyHandle],
        bodies: &mut RigidBodySet,
        store: &ManifoldStore,
        pass: &mut SolvedPass,
        diagnostics: &mut Diagnostics,
    ) {
        for (i, node) in self.nodes.iter().enumerate() {
            let set = &self.nodes[node.root];
            if node.size == 0 || set.rejected {
                continue;
            }
            if let Some(layout) = pass.layout.as_deref_mut() {
                if layout.merged.len() < LAYOUT_LIMIT {
                    let id = |j: usize| bodies[active[j]].id;
                    layout.merged.push(MergedBody {
                        body: id(i),
                        root: id(node.root),
                        support: node.face.and_then(|face| face.parent).map(id),
                    });
                } else {
                    layout.truncated = true;
                }
            }
            let rb = bodies.index_mut_internal(active[i]);
            rb.vels.linvel = set.velocity;
            rb.vels.angvel = Vector::ZERO;
            rb.ccd_vels = rb.vels;
            rb.drift_supported = false;
            rb.drift_excluded = false;
            diagnostics.balanced(i, active.len());
        }
        let mut warm = 0;
        for (i, (&r, &force)) in pass.rows.iter().zip(&self.impulses).enumerate() {
            if !self.accepts(store, reference(r)) {
                continue;
            }
            // SAFETY: 聚合行已从两种后端的求解输入移除，所有工作线程已返回。
            let m = unsafe { store.get_mut(reference(r)) };
            let axis = -m.data.normal;
            let [t, b] =
                compute_tangent_contact_directions::<f64>(&axis, &Vector::ZERO, &Vector::ZERO);
            let data = &mut m.points[r.point as usize].data;
            data.impulse = force.dot(axis);
            data.loaded = data.impulse > 0.;
            data.tangent_impulse.x = force.dot(t);
            data.tangent_impulse.y = force.dot(b);
            data.warmstart_impulse = data.impulse;
            data.warmstart_tangent_impulse = data.tangent_impulse;
            data.warmstart_tangent_world = force - data.impulse * axis;
            #[cfg(feature = "avbd")]
            {
                data.memory = Default::default();
            }
            if self.reused[i] {
                warm += 1;
                diagnostics.block_seed(r, data.impulse, data.warmstart_tangent_world);
            } else {
                diagnostics.block_seed(r, 0., Vector::ZERO);
            }
        }
        diagnostics.balanced_seeds(warm);
        diagnostics.finish();
    }
}

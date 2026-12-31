use super::{Batch, Block, Body, Contact, IntegrationParameters, RigidBodySet, Settings, Vector};
use crate::solver::kernel::{
    dynamics::{
        JointAxesMask, JointGraphEdge, JointIndex,
        solver::{
            joint_constraint::{AngularLimitParams, JointConstraint, JointSolverBody, WritebackId},
            joint_data_num_constraints, reset_buffer,
        },
    },
    math::DIM,
};

type Row = JointConstraint<f64, 1>;

struct Joint {
    ends: [usize; 2],
    row: Row,
    bias: f64,
    rho: f64,
}

impl Joint {
    fn rate(&self, nodes: &[Body]) -> f64 {
        let [a, b] = self.ends.map(|i| nodes[i].velocity);
        self.row.lin_jac.dot(b.linvel - a.linvel) + self.row.ang_jac2.dot(b.angvel)
            - self.row.ang_jac1.dot(a.angvel)
    }

    fn project(&self, nodes: &[Body]) -> (f64, f64) {
        let [min, max] = self.row.impulse_bounds;
        if min == max {
            return (min, 0.);
        }
        // CFM 作用于本轮总冲量，隐式消元后原始块和对偶更新共享同一斜率。
        let scale = (1. + self.rho * self.row.cfm_gain).recip();
        let load = (self.row.impulse + self.rho * (self.rate(nodes) + self.bias)) * scale;
        (load.clamp(min, max), self.rho * scale)
    }

    fn jacobian(&self, side: usize) -> (Vector, Vector) {
        if side == 0 {
            (self.row.lin_jac, self.row.ang_jac1)
        } else {
            (-self.row.lin_jac, -self.row.ang_jac2)
        }
    }
}

#[derive(Default)]
struct Links {
    rows: Vec<(usize, usize)>,
    coupled: bool,
}

#[derive(Default)]
struct Mixed {
    batch: Batch,
    joints: Vec<usize>,
}

#[derive(Default)]
pub(super) struct Joints {
    rows: Vec<Joint>,
    links: Vec<Links>,
    groups: [Mixed; 2],
    scratch: Vec<Row>,
    component: Vec<usize>,
}

impl Joints {
    pub(super) fn assemble(
        &mut self,
        nodes: &[Body],
        bodies: &RigidBodySet,
        edges: &[JointGraphEdge],
        indices: &[JointIndex],
        params: &IntegrationParameters,
        advance: bool,
        split: bool,
    ) {
        self.rows.clear();
        for group in &mut self.groups {
            group.batch.slots.clear();
            group.batch.rows.clear();
            group.joints.clear();
        }
        if indices.is_empty() {
            return;
        }
        self.links.resize_with(nodes.len(), Links::default);
        for link in &mut self.links {
            link.rows.clear();
            link.coupled = false;
        }
        for &id in indices {
            let edge = &edges[id].weight;
            let mut joint = edge.data;
            if !advance {
                joint.motor_axes = Default::default();
            }
            let count = joint_data_num_constraints(&joint);
            if count == 0 {
                continue;
            }
            let ends = edge.solver_body_ids.map(|i| {
                if i == u32::MAX {
                    nodes.len() - 1
                } else {
                    i as usize
                }
            });
            let frames = [
                bodies[edge.body1].pos.position * joint.local_frame1,
                bodies[edge.body2].pos.position * joint.local_frame2,
            ];
            // 保留双锚点的 ERP 误差，但必须在同一世界点交换冲量，否则残差会注入力偶。
            let offset = if joint.locked_axes.contains(JointAxesMask::LIN_AXES) {
                (frames[1].translation - frames[0].translation) * 0.5
            } else {
                Vector::ZERO
            };
            let [a, b] = [0, 1].map(|side| {
                let rb = &bodies[[edge.body1, edge.body2][side]];
                let dynamic = nodes[ends[side]].inertia.is_some();
                JointSolverBody {
                    im: if dynamic {
                        rb.mprops.effective_inv_mass
                    } else {
                        Vector::ZERO
                    },
                    ii: if dynamic {
                        rb.mprops.effective_world_inv_inertia
                    } else {
                        Default::default()
                    },
                    world_com: rb.center_of_mass() + if side == 0 { -offset } else { offset },
                    solver_vel: [edge.solver_body_ids[side]],
                }
            });
            let limits = core::array::from_fn(|i| {
                let limit = joint.limits[DIM + i];
                AngularLimitParams::new(limit.min, limit.max)
            });
            // SAFETY: 与标量关节装配使用相同的零值行（WritebackId::Dof(0)）。
            unsafe { reset_buffer(&mut self.scratch, count) };
            let len = Row::update(
                params,
                id,
                &a,
                &b,
                &frames[0],
                &frames[1],
                &joint,
                &limits,
                &mut self.scratch,
            );
            assert_eq!(len, count, "unsupported AVBD joint rows");
            for mut row in self.scratch.iter().copied() {
                if advance && params.warmstart_joints {
                    let seed = match row.writeback_id {
                        WritebackId::Dof(i) => edge.impulses[i],
                        WritebackId::Limit(i) => joint.limits[i].impulse,
                        WritebackId::Motor(i) => joint.motors[i].impulse,
                    };
                    let [min, max] = row.impulse_bounds;
                    row.impulse = (seed * params.warmstart_coefficient).clamp(min, max);
                }
                for (side, i) in ends.into_iter().enumerate() {
                    if nodes[i].inertia.is_some() {
                        self.links[i].rows.push((self.rows.len(), side));
                    }
                }
                self.rows.push(Joint {
                    ends,
                    row,
                    bias: if advance && !split {
                        row.rhs
                    } else {
                        row.rhs_wo_bias
                    },
                    rho: 2. * row.inv_lhs,
                });
            }
        }
    }

    pub(super) fn partition(
        &mut self,
        nodes: &mut [Body],
        slots: &[usize],
        contacts: &[Contact],
        local_budget: bool,
    ) {
        if self.rows.is_empty() {
            return;
        }
        for &root in slots {
            if self.links[root].coupled || self.links[root].rows.is_empty() {
                continue;
            }
            self.component.clear();
            self.component.push(root);
            self.links[root].coupled = true;
            let mut heavy = false;
            let mut head = 0;
            while head < self.component.len() {
                let i = self.component[head];
                head += 1;
                let a = nodes[i].inertia.unwrap();
                heavy |= nodes[i].loaded_group;
                for k in 0..self.links[i].rows.len() {
                    let (j, side) = self.links[i].rows[k];
                    let other = self.rows[j].ends[1 - side];
                    if let Some(b) = nodes[other].inertia {
                        heavy |= local_budget && a.mass.max(b.mass) >= 32. * a.mass.min(b.mass);
                        self.visit(other);
                    }
                }
                for &(j, side) in &nodes[i].rows {
                    let other = contacts[j].ends[1 - side];
                    if nodes[other].inertia.is_some() {
                        self.visit(other);
                    }
                }
            }
            for &i in &self.component {
                nodes[i].loaded_group = heavy;
            }
        }
        for &i in slots {
            if self.coupled(i) {
                self.groups[usize::from(nodes[i].loaded_group)]
                    .batch
                    .slots
                    .push(i);
            }
        }
        for (j, row) in self.rows.iter().enumerate() {
            let heavy = row.ends.iter().any(|&i| nodes[i].loaded_group);
            self.groups[usize::from(heavy)].joints.push(j);
        }
    }

    fn visit(&mut self, i: usize) {
        if !self.links[i].coupled {
            self.links[i].coupled = true;
            self.component.push(i);
        }
    }

    pub(super) fn coupled(&self, i: usize) -> bool {
        !self.rows.is_empty() && self.links[i].coupled
    }

    pub(super) fn assign_contact(&mut self, j: usize, row: &Contact, heavy: bool) -> bool {
        if !row.ends.iter().any(|&i| self.coupled(i)) {
            return false;
        }
        self.groups[usize::from(heavy)].batch.rows.push(j);
        true
    }

    pub(super) fn exchange(&self, i: usize, mut load: (Vector, Vector)) -> (Vector, Vector) {
        if self.coupled(i) {
            for &(j, side) in &self.links[i].rows {
                let joint = &self.rows[j];
                let (linear, angular) = joint.jacobian(side);
                load.0 += linear * joint.row.impulse;
                load.1 += angular * joint.row.impulse;
            }
        }
        load
    }

    pub(super) fn writeback(&self, edges: &mut [JointGraphEdge]) {
        for joint in &self.rows {
            joint.row.writeback_impulses(edges);
        }
    }

    pub(super) fn repair(&mut self, nodes: &[Body]) -> bool {
        let mut needed = false;
        for joint in &mut self.rows {
            if matches!(joint.row.writeback_id, WritebackId::Motor(_)) {
                joint.row.impulse_bounds = [0.; 2];
            } else {
                joint.bias =
                    joint.rate(nodes) + joint.row.rhs - joint.row.cfm_gain * joint.row.impulse;
                needed |= joint.bias != 0. && joint.row.impulse_bounds != [0.; 2];
            }
            joint.row.impulse = 0.;
        }
        needed
    }

    pub(super) fn run(
        &mut self,
        nodes: &mut [Body],
        contacts: &mut [Contact],
        p: &Settings,
        h: f64,
        correcting: bool,
    ) -> usize {
        let mut rounds = 0;
        for (group, config) in self.groups.iter().zip([*p, p.loaded()]) {
            if group.joints.is_empty() {
                continue;
            }
            let count = if correcting {
                config.correction
            } else if h > 0. {
                config.regular
            } else {
                config.instant
            };
            for _ in 0..count {
                for &i in &group.batch.slots {
                    let body = &nodes[i];
                    let mut block = Block::new(body.inertia.unwrap(), body.free - body.velocity);
                    for &(j, side) in &body.rows {
                        let row = &contacts[j];
                        let sign = if side == 0 { 1. } else { -1. };
                        let (load, _) = row.project(row.rate(nodes));
                        let axes = if row.friction == 0. { 1 } else { 3 };
                        for (k, direction) in row.frame.0[..axes].iter().enumerate() {
                            block.add(*direction * sign, row.arms[side], load[k], row.rho[k]);
                        }
                    }
                    for &(j, side) in &self.links[i].rows {
                        let joint = &self.rows[j];
                        let (linear, angular) = joint.jacobian(side);
                        let (load, penalty) = joint.project(nodes);
                        block.add_jacobian(linear, angular, load, penalty);
                    }
                    let delta = block.solve().expect("invalid AVBD joint mass block");
                    nodes[i].velocity += delta;
                    nodes[i].delta = delta;
                }
                for &j in &group.batch.rows {
                    let row = &mut contacts[j];
                    row.update(row.rate(nodes), &config, h);
                }
                for &j in &group.joints {
                    let joint = &mut self.rows[j];
                    joint.row.impulse = joint.project(nodes).0;
                }
            }
            rounds = rounds.max(count);
        }
        rounds
    }
}

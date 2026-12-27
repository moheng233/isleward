use super::super::{Kick, angular_momentum};
use super::{AxisStep, Body, ContactDiagnostic, DT, Error, GroupStep, Limit, Load, RootStep};
use crate::precision::OVERLAP_M;
use crate::solver::{
    articulation::{Command, MountInterface, Node},
    rapier::{JointDriver, quat, rotation, slot, vec3, vector},
    revolute::{Motor, Mount, State, positive_work},
};
use glam::{DQuat, DVec3};
use rapier3d_f64::prelude as r;
use std::{
    collections::BTreeMap,
    f64::consts::{PI, TAU},
};

const AXIS: r::JointAxis = r::JointAxis::AngX;

struct Part {
    root: usize,
    interface: Option<(usize, MountInterface)>,
    handle: r::RigidBodyHandle,
    before: Body,
    origin: DVec3,
    reaction: Load,
    external: Load,
    on_root: Load,
    kick: Load,
}

struct Axis {
    parent: usize,
    child: usize,
    handle: r::ImpulseJointHandle,
    mount: Mount,
    pivot: DVec3,
    rest: DQuat,
    motor: Motor,
    cmd: Command,
    inverse_inertia: f64,
    bearing: Load,
    impulse: f64,
    consumed: f64,
    loss: f64,
    braking: f64,
}

#[derive(Default)]
pub(super) struct Driver {
    pub(super) index: BTreeMap<u64, usize>,
    pub(super) remounts: BTreeMap<u64, f64>,
    pub(super) error: Option<Error>,
    parts: Vec<Part>,
    axes: Vec<Axis>,
    time: f64,
    impact: f64,
    limits: Vec<Limit>,
}

impl Driver {
    pub(super) fn add_body(
        &mut self,
        b: &Body,
        root: usize,
        kick: Option<&Kick>,
    ) -> Result<(), Error> {
        if self.index.insert(b.id, self.parts.len()).is_some() {
            return Err(Error::Input);
        }
        let reaction = kick.map_or(Load::ZERO, |k| k.external.plus(k.applied.opposite()));
        self.parts.push(Part {
            root,
            interface: None,
            handle: r::RigidBodyHandle::invalid(),
            before: b.clone(),
            origin: b.center(),
            reaction,
            external: Load::ZERO,
            on_root: Load::ZERO,
            kick: kick.map_or(Load::ZERO, |k| k.applied),
        });
        if let Some(k) = kick {
            let r = &mut self.parts[root];
            r.external = r.external.plus(k.external.shifted(b.center() - r.origin));
        }
        Ok(())
    }

    pub(super) fn add_joint(&mut self, node: &Node, cmd: Command, root: usize) {
        let parent = root + node.parent;
        let child = self.index[&cmd.id];
        self.parts[child].interface = node.interface.map(|interface| (parent, interface));
        let mount = node.joint.mount;
        let inverse_spin = |slot: usize, axis: DVec3| {
            let b = &self.parts[slot].before;
            if b.prescribed {
                0.
            } else {
                axis.dot(b.mass.inertia.inverse() * axis)
            }
        };
        let rest = node.joint.link.rest.rotation;
        let inverse_inertia = if self.parts[parent].before.prescribed {
            node.inertia.recip()
        } else {
            inverse_spin(parent, mount.axis) + inverse_spin(child, rest.conjugate() * mount.axis)
        };
        self.axes.push(Axis {
            parent,
            child,
            inverse_inertia,
            handle: r::ImpulseJointHandle::invalid(),
            mount,
            pivot: node.pivot,
            rest,
            motor: node.joint.motor,
            cmd,
            bearing: Load::ZERO,
            impulse: 0.,
            consumed: 0.,
            loss: 0.,
            braking: 0.,
        });
    }

    fn contact(&mut self, world: &r::PhysicsWorld, contact: &ContactDiagnostic) {
        let a = self.index[&contact.first];
        let b = self.index[&contact.second];
        let external = self.parts[a].root != self.parts[b].root;
        let j = contact.normal * contact.normal_impulse + contact.friction_impulse;
        let mut work = 0.;
        for (index, linear) in [(a, -j), (b, j)] {
            let p = &mut self.parts[index];
            let point = contact.point;
            let after = vec3(world.bodies[p.handle].velocity_at_point(vector(point)));
            work += 0.5 * linear.dot(p.before.velocity_at(point) + after);
            let load = Load {
                linear,
                angular: DVec3::ZERO,
            };
            p.reaction = p.reaction.plus(load.shifted(point - p.before.center()));
            if external {
                let root = p.root;
                let group = &mut self.parts[root];
                group.external = group.external.plus(load.shifted(point - group.origin));
            }
        }
        self.impact += (-work).max(0.);
    }

    pub(super) fn finish(
        &mut self,
        bodies: &[Body],
        contacts: Vec<ContactDiagnostic>,
        attached: usize,
    ) -> Result<GroupStep, Error> {
        let mut out = GroupStep {
            contacts,
            limits: std::mem::take(&mut self.limits),
            impact_j: self.impact,
            ..GroupStep::default()
        };
        for (i, part) in self.parts[..attached].iter().enumerate() {
            if i != part.root {
                continue;
            }
            let b = &bodies[i];
            let shift = part.origin - b.center();
            let on_root = part.on_root.shifted(shift);
            let external = part.external.shifted(shift);
            if !on_root.is_finite() || !external.is_finite() {
                return Err(Error::UnsafeStep);
            }
            out.roots.push(RootStep {
                id: b.id,
                on_root,
                external,
                direct: on_root,
            });
        }
        for a in &self.axes {
            let mut state = a.cmd.state;
            if let Some([min, max]) = a.mount.limits {
                state.angle = state.angle.clamp(min, max);
            }
            if !state.angle.is_finite()
                || !state.speed.is_finite()
                || !a.bearing.is_finite()
                || !a.impulse.is_finite()
                || !a.consumed.is_finite()
                || a.consumed > a.cmd.drive.available_j
                || !a.braking.is_finite()
                || !a.loss.is_finite()
            {
                return Err(Error::UnsafeStep);
            }
            out.axes.push(AxisStep {
                member: bodies[a.child].clone(),
                state,
                motor_impulse: a.impulse,
                consumed_j: a.consumed,
                loss_j: a.loss,
                braking_j: a.braking,
                bearing: a.bearing,
            });
        }
        if !out.impact_j.is_finite() {
            return Err(Error::UnsafeStep);
        }
        Ok(out)
    }
}

impl Axis {
    fn joint(&self) -> r::GenericJoint {
        let basis = DQuat::from_rotation_arc(DVec3::X, self.mount.axis);
        let mut joint = r::GenericJoint::new(r::JointAxesMask::LOCKED_REVOLUTE_AXES);
        joint
            .set_local_frame1(r::Pose::from_parts(
                vector(self.mount.pivot),
                rotation(basis),
            ))
            .set_local_frame2(r::Pose::from_parts(
                vector(self.pivot),
                rotation(self.rest.conjugate() * basis),
            ))
            .set_contacts_enabled(true);
        joint
    }

    fn drive(&self, joint: &mut r::GenericJoint, elapsed: f64, dt: f64) {
        let drive = self.cmd.drive;
        let available = (drive.available_j - self.consumed).max(0.);
        let remaining = (DT - elapsed).max(dt);
        let power = (available / remaining) * (1. - 8. * f64::EPSILON);
        let speed = self.cmd.state.speed.abs();
        // 预算按两端自由转动的最大加速功和铜损给出扭矩上限，实际负载交给关节求解。
        let cost = self.motor.loss_w_per_nm2 + 0.5 * remaining * self.inverse_inertia;
        let cap = if power == 0. {
            0.
        } else {
            let torque = 2. * power / (speed + speed.hypot(2. * (cost * power).sqrt()));
            self.motor.max_torque.min(torque)
        };
        if cap > 0. {
            // 联动轴也能使本轴加速。限制实际下发的目标速度，防止外力令本子步的电机正功透支。
            let power_limit = available / dt * (1. - 8. * f64::EPSILON);
            let limit = (power_limit / cap - self.motor.loss_w_per_nm2 * cap).max(0.);
            let target = drive.target_speed.clamp(-limit, limit);
            joint
                .set_motor_velocity(AXIS, target, 1.0e6)
                .set_motor_max_force(AXIS, cap);
        } else {
            joint.motor_axes.remove(r::JointAxesMask::ANG_X);
        }
        joint.limit_axes.remove(r::JointAxesMask::ANG_X);
        if let Some([min, max]) = self.mount.limits {
            // Rapier 对角限位取模。以当前圈为原点，远于半圈的边界在后续子步再启用。
            let angle = self.cmd.state.angle;
            let lower = min.max(angle - PI);
            let upper = max.min(angle + PI);
            if min > angle - PI || max < angle + PI {
                joint.set_limits(AXIS, [lower, upper]);
            }
        }
    }

    fn observe(
        &mut self,
        world: &r::PhysicsWorld,
        parts: &mut [Part],
        time: f64,
        dt: f64,
    ) -> Option<Limit> {
        let parent = &parts[self.parent];
        let child = &parts[self.child];
        let parent_end = &world.bodies[parent.handle];
        let child_end = &world.bodies[child.handle];
        let q = quat(*parent_end.rotation());
        let axis = q * self.mount.axis;
        let twist = q.conjugate() * quat(*child_end.rotation()) * self.rest.conjugate();
        let speed = axis.dot(vec3(child_end.angvel() - parent_end.angvel()));
        let before = self.cmd.state;
        let phase = 2. * twist.xyz().dot(self.mount.axis).atan2(twist.w);
        let prediction = before.angle + 0.5 * dt * (before.speed + speed);
        let angle = phase + TAU * ((prediction - phase) / TAU).round();
        self.cmd.state = State { angle, speed };

        // 轴承负载还包括所有子级的接触、重力和惯性反作用。
        let b = &child.before;
        let end = quat(*child_end.rotation());
        let spin = end * (b.mass.inertia * (end.conjugate() * vec3(child_end.angvel())));
        let impulse = Load {
            linear: b.mass.kg * (b.linear + b.gravity * dt - vec3(child_end.linvel())),
            angular: angular_momentum(b, b.angular) - spin,
        };
        let center = b.center();
        let pivot = parent.before.pose.point(self.mount.pivot);
        let net = child.reaction.plus(impulse);
        let bearing = net.shifted(center - pivot);
        self.bearing = self.bearing.plus(bearing);
        let parent = &mut parts[self.parent];
        parent.reaction = parent
            .reaction
            .plus(net.shifted(center - parent.before.center()));
        let joint = &world.impulse_joints.get(self.handle).unwrap().data;
        if child_end.is_sleeping() {
            return None;
        }
        // Rapier 写回的是作用在第一体上的冲量，转轴以第二体为正。
        let target = joint.motor(AXIS).map_or(0., |m| m.target_vel);
        let motor = -joint.motor(AXIS).map_or(0., |m| m.impulse);
        self.impulse += motor;
        let loss = self.motor.loss_w_per_nm2 * motor.powi(2) / dt;
        let max_work = (motor * target).max(0.);
        let work = positive_work(motor * before.speed, motor * speed).min(max_work);
        self.loss += loss;
        self.consumed += loss + work;
        self.braking += positive_work(-motor * before.speed, -motor * speed);
        let impulse = -joint.limits(AXIS)?.impulse;
        if impulse == 0. {
            return None;
        }
        Some(Limit {
            id: self.cmd.id,
            time,
            impulse,
        })
    }
}

impl r::PhysicsHooks for Driver {
    fn modify_solver_contacts(&self, context: &mut r::ContactModificationContext<'_>) {
        let (Some(a), Some(b), r::ModifiableContacts::Rigid(patch)) = (
            context.rigid_body1,
            context.rigid_body2,
            &mut context.contacts,
        ) else {
            return;
        };
        let (a, b) = (slot(&context.bodies[a]), slot(&context.bodies[b]));
        // 装配序中父体总在子体之前，Rapier 流形的两侧顺序则不固定。
        let child = &self.parts[a.max(b)];
        let Some((parent, interface)) = child.interface else {
            return;
        };
        let m = patch.manifold;
        let (housing, head) = if a < b {
            (m.subshape1, m.subshape2)
        } else {
            (m.subshape2, m.subshape1)
        };
        if a.min(b) != parent || housing as usize != interface.housing {
            return;
        }
        let leaf = &child.before.colliders[head as usize];
        let region = interface.head;
        if leaf.max.cmple(region.min).any() || leaf.min.cmpge(region.max).any() {
            return;
        }
        // 转盘与加装体素可能合并为同一凸块，按子形状局部锚点保留接口以外的接触。
        let center = (leaf.min + leaf.max) * 0.5;
        let region = region.expanded(OVERLAP_M);
        patch.solver_contacts.retain(|c| {
            let point = &m.points[c.contact_indices()[0] as usize];
            let local = center
                + vec3(if a < b {
                    point.local_p2
                } else {
                    point.local_p1
                });
            local.cmplt(region.min).any() || local.cmpgt(region.max).any()
        });
    }
}

impl JointDriver for Driver {
    fn filters_contacts(&self, slot: usize) -> bool {
        self.parts[slot].interface.is_some()
    }

    fn prepare(
        &mut self,
        world: &mut r::PhysicsWorld,
        handles: &BTreeMap<u64, r::RigidBodyHandle>,
    ) -> Result<(), String> {
        for part in &mut self.parts {
            part.handle = handles[&part.before.id];
        }
        let mut previous: BTreeMap<_, _> = world
            .impulse_joints()
            .map(|(h, joint)| (joint.body2().into_raw_parts(), h))
            .collect();
        for a in &mut self.axes {
            let parent = self.parts[a.parent].handle;
            let child = self.parts[a.child].handle;
            let desired = a.joint();
            let depth = self.remounts.get(&a.cmd.id).copied().unwrap_or(0.);
            if let Some(handle) = previous.remove(&child.into_raw_parts()) {
                let old = world.impulse_joints.get(handle).unwrap();
                if old.body1() == parent
                    && old.data.local_frame1 == desired.local_frame1
                    && old.data.local_frame2 == desired.local_frame2
                    && depth <= world.integration_parameters.allowed_linear_error()
                {
                    a.handle = handle;
                    continue;
                }
                world.remove_impulse_joint(handle);
            }
            if depth != 0. {
                self.error = Some(Error::Interference);
                return Err(format!("overlapping assembly at joint {}", a.cmd.id));
            }
            a.handle = world.insert_impulse_joint(parent, child, desired);
        }
        for handle in previous.into_values() {
            world.remove_impulse_joint(handle);
        }
        Ok(())
    }

    fn before_step(&mut self, world: &mut r::PhysicsWorld, dt: f64) {
        for axis in &self.axes {
            let old = &world.impulse_joints.get(axis.handle).unwrap().data;
            let mut next = *old;
            axis.drive(&mut next, self.time, dt);
            // 匀速慢转与持续制动都可能低于 Rapier 的休眠阈值。
            if next
                .motor(AXIS)
                .is_some_and(|m| m.target_vel != 0. || m.impulse != 0.)
            {
                world.bodies[self.parts[axis.child].handle].wake_up(true);
            }
            if next != *old {
                world
                    .impulse_joints
                    .get_mut(axis.handle, true)
                    .unwrap()
                    .data = next;
            }
        }
    }

    fn after_step(&mut self, world: &r::PhysicsWorld, dt: f64, impulses: &[ContactDiagnostic]) {
        for contact in impulses {
            self.contact(world, contact);
        }
        for axis in self.axes.iter_mut().rev() {
            let before = axis.cmd.state.speed;
            if let Some(limit) = axis.observe(world, &mut self.parts, self.time, dt) {
                let loss = -0.5 * limit.impulse * (before + axis.cmd.state.speed);
                self.impact += loss.max(0.);
                self.limits.push(limit);
            }
        }
        for (slot, part) in self.parts.iter_mut().enumerate() {
            if slot == part.root {
                let load = part
                    .reaction
                    .plus(part.kick)
                    .shifted(part.before.center() - part.origin);
                part.on_root = part.on_root.plus(load);
            }
            part.reaction = Load::ZERO;
            part.kick = Load::ZERO;
            let b = &world.bodies[part.handle];
            part.before.pose.translation = vec3(b.translation());
            part.before.pose.rotation = quat(*b.rotation());
            part.before.linear = vec3(b.linvel());
            part.before.angular = vec3(b.angvel());
        }
        self.time += dt;
    }
}

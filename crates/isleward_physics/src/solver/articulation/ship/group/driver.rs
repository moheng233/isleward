use super::super::{Kick, angular_momentum};
use super::{
    AxisStep, BodyGeometry, BodyOf, ContactDiagnostic, DT, Error, GroupStep, Limit, Load, RootStep,
};
use crate::geometry::contact::Exclusion;
use crate::solver::{
    articulation::{Command, MountInterface, Node},
    kernel as r,
    kernel::pipeline::toi::{Phase, SolvedPass},
    revolute::{Motor, Mount, State, positive_work},
    simulation::{JointDriver, MountFilter, quat, rotation, vec3, vector},
};
use glam::{DQuat, DVec3};
use std::{
    collections::BTreeMap,
    f64::consts::{PI, TAU},
};

#[cfg(test)]
mod tests;

const AXIS: r::JointAxis = r::JointAxis::AngX;

struct Part<G> {
    root: usize,
    interface: Option<(usize, MountInterface)>,
    handle: r::RigidBodyHandle,
    before: BodyOf<G>,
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

pub(super) struct Driver<G> {
    pub(super) index: BTreeMap<u64, usize>,
    pub(super) remounts: BTreeMap<u64, f64>,
    pub(super) error: Option<Error>,
    parts: Vec<Part<G>>,
    axes: Vec<Axis>,
    drive_time: f64,
    impact: f64,
    limits: Vec<Limit>,
}

impl<G: BodyGeometry> Driver<G> {
    pub(super) fn new() -> Self {
        Self {
            index: BTreeMap::new(),
            remounts: BTreeMap::new(),
            error: None,
            parts: Vec::new(),
            axes: Vec::new(),
            drive_time: 0.,
            impact: 0.,
            limits: Vec::new(),
        }
    }

    pub(super) fn add_body(
        &mut self,
        b: &BodyOf<G>,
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

    pub(super) fn add_joint(&mut self, node: &Node<G>, cmd: Command, root: usize) {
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

    fn capture(&mut self, world: &r::State) {
        for part in &mut self.parts {
            let b = &world.bodies[part.handle];
            part.before.pose.translation = vec3(b.translation());
            part.before.pose.rotation = quat(*b.rotation());
            part.before.linear = vec3(b.linvel());
            part.before.angular = vec3(b.angvel());
        }
    }

    fn contact(&mut self, world: &r::State, contact: &ContactDiagnostic) {
        let a = self.index[&contact.first];
        let b = self.index[&contact.second];
        let external = self.parts[a].root != self.parts[b].root;
        let j = contact.normal * contact.normal_impulse + contact.friction_impulse;
        let mut work = 0.;
        for (index, linear) in [(a, -j), (b, j)] {
            let p = &mut self.parts[index];
            let point = contact.point;
            let solved = &world.bodies[p.handle];
            // 回读时位姿可能已漂移；冲量前后必须使用作用时的同一力臂。
            let arm = point - p.before.center();
            let after = vec3(solved.linvel()) + vec3(solved.angvel()).cross(arm);
            work += 0.5 * linear.dot(p.before.velocity_at(point) + after);
            let load = Load {
                linear,
                angular: DVec3::ZERO,
            };
            p.reaction = p.reaction.plus(load.shifted(arm));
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
        bodies: &[BodyOf<G>],
        contacts: Vec<ContactDiagnostic>,
        attached: usize,
    ) -> Result<GroupStep<G>, Error> {
        if let Some(error) = self.error {
            return Err(error);
        }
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

    fn observe<G>(
        &mut self,
        world: &r::State,
        parts: &mut [Part<G>],
        pass: &SolvedPass,
    ) -> Result<Option<(Limit, f64)>, Error> {
        let parent = &parts[self.parent];
        let child = &parts[self.child];
        let parent_end = &world.bodies[parent.handle];
        let child_end = &world.bodies[child.handle];
        let q = quat(*parent_end.rotation());
        let axis = q * self.mount.axis;
        let twist = q.conjugate() * quat(*child_end.rotation()) * self.rest.conjugate();
        let relative = vec3(child_end.angvel() - parent_end.angvel());
        let speed = axis.dot(relative);
        let before = self.cmd.state;
        let phase = 2. * twist.xyz().dot(self.mount.axis).atan2(twist.w);
        let prediction = before.angle + 0.5 * pass.window.drift_dt * (before.speed + speed);
        let angle = phase + TAU * ((prediction - phase) / TAU).round();
        self.cmd.state = State { angle, speed };

        let b = &child.before;
        let solved = pass.solved_joint(self.handle);
        let mut net = child.reaction;
        if solved {
            let (linear, angular) = match pass.phase {
                Phase::Impact => (b.linear, b.angular),
                Phase::Kick => {
                    let (v, w) = pass
                        .solved_joint_free(self.handle, child.handle)
                        .ok_or(Error::UnsafeStep)?;
                    (vec3(v), vec3(w))
                }
            };
            // 同一作用姿态下的约束增量排除了自由陀螺和随后漂移造成的惯量变化。
            net = net.plus(Load {
                linear: b.mass.kg * (linear - vec3(child_end.linvel())),
                angular: angular_momentum(b, angular - vec3(child_end.angvel())),
            });
        } else if net.linear == DVec3::ZERO && net.angular == DVec3::ZERO {
            return Ok(None);
        }
        let center = b.center();
        let pivot = parent.before.pose.point(self.mount.pivot);
        let at_axis = parent.before.pose.rotation * self.mount.axis;
        let incoming = at_axis.dot(b.angular - parent.before.angular);
        let outgoing = at_axis.dot(relative);
        let bearing = net.shifted(center - pivot);
        self.bearing = self.bearing.plus(bearing);
        let parent = &mut parts[self.parent];
        parent.reaction = parent
            .reaction
            .plus(net.shifted(center - parent.before.center()));
        if !solved {
            return Ok(None);
        }
        let joint = &world.impulse_joints.get(self.handle).unwrap().data;
        // 被动冲击不改写马达槽，不能把片首冲量再领一次。
        if pass.phase == Phase::Kick
            && let Some(motor) = joint.motor(AXIS)
        {
            let j = -motor.impulse;
            let loss = self.motor.loss_w_per_nm2 * j.powi(2) / pass.window.external_dt;
            let work =
                positive_work(j * incoming, j * outgoing).min((j * motor.target_vel).max(0.));
            self.impulse += j;
            self.loss += loss;
            self.consumed += loss + work;
            self.braking += positive_work(-j * incoming, -j * outgoing);
        }
        let impulse = -joint.limits(AXIS).map_or(0., |l| l.impulse);
        if impulse == 0. {
            return Ok(None);
        }
        let limit = Limit {
            id: self.cmd.id,
            time: pass.window.time,
            impulse,
        };
        Ok(Some((limit, -0.5 * impulse * (incoming + outgoing))))
    }
}

impl<G: BodyGeometry> r::PhysicsHooks for Driver<G> {
    fn exclusion(&self, [a, b]: [usize; 2]) -> Option<Exclusion> {
        let child = &self.parts[a.max(b)];
        let (parent, interface) = child.interface?;
        (a.min(b) == parent).then_some(Exclusion {
            parent: usize::from(a != parent),
            housing: interface.housing,
            head_local: interface.head,
        })
    }
}

impl<G: BodyGeometry> JointDriver for Driver<G> {
    fn mount_filter(&self, slot: usize) -> Option<MountFilter> {
        let (parent, interface) = self.parts[slot].interface?;
        Some(MountFilter {
            parent: self.parts[parent].before.id,
            housing: interface.housing,
            head: interface.head,
        })
    }

    fn prepare(
        &mut self,
        world: &mut r::State,
        handles: &[r::RigidBodyHandle],
    ) -> Result<(), String> {
        assert_eq!(self.parts.len(), handles.len());
        for (part, &handle) in self.parts.iter_mut().zip(handles) {
            debug_assert_eq!(part.before.id, world.bodies[handle].id);
            part.handle = handle;
        }
        let mut previous: BTreeMap<_, _> = world
            .impulse_joints
            .iter()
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
                world.impulse_joints.remove(handle, true);
            }
            if depth != 0. {
                self.error = Some(Error::Interference);
                return Err(format!("overlapping assembly at joint {}", a.cmd.id));
            }
            a.handle = world.impulse_joints.insert(parent, child, desired, true);
        }
        for handle in previous.into_values() {
            world.impulse_joints.remove(handle, true);
        }
        Ok(())
    }

    fn before_step(&mut self, world: &mut r::State, dt: f64) {
        self.capture(world);
        for axis in &self.axes {
            let old = &world.impulse_joints.get(axis.handle).unwrap().data;
            let mut next = *old;
            axis.drive(&mut next, self.drive_time, dt);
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

    fn before_impact(&mut self, world: &r::State, _time: f64) {
        self.capture(world);
    }

    fn after_pass(&mut self, world: &r::State, pass: &SolvedPass, impulses: &[ContactDiagnostic]) {
        for contact in impulses {
            self.contact(world, contact);
        }
        for axis in self.axes.iter_mut().rev() {
            match axis.observe(world, &mut self.parts, pass) {
                Ok(Some((limit, loss))) => {
                    self.impact += loss.max(0.);
                    self.limits.push(limit);
                }
                Ok(None) => {}
                Err(error) => {
                    self.error = Some(error);
                    return;
                }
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
        }
        if pass.phase == Phase::Kick {
            self.drive_time += pass.window.external_dt;
        } else if pass.window.time == 0. {
            // 首时贴合先解冲击，再沿用已下发的控制，片首不再调用 before_step。
            self.capture(world);
        }
    }
}

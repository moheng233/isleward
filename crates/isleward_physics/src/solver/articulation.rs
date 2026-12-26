use super::{
    ContactDiagnostic, LocalTree, SOLVER_DELTA_MPS, SOLVER_ITERATIONS,
    revolute::{Drive, Error, Link, Load, Motor, Mount, Revolute, State, positive_work},
};
use crate::{Body, DT, Pose};
use glam::{DMat3, DQuat, DVec3};
use std::collections::BTreeMap;

mod dynamics;
mod impact;
mod sweep;

pub struct Joint {
    pub mount: Mount,
    pub motor: Motor,
    pub link: Link,
}

#[derive(Clone, Copy, Debug)]
pub struct Command {
    pub id: u64,
    pub state: State,
    pub drive: Drive,
}

#[derive(Debug)]
pub struct AxisStep {
    pub member: Body,
    pub state: State,
    pub motor_impulse: f64,
    pub consumed_j: f64,
    pub loss_j: f64,
    pub braking_j: f64,
    pub bearing: Load,
}

#[derive(Clone, Copy, Debug)]
pub struct Limit {
    pub id: u64,
    pub time: f64,
    pub impulse: f64,
}

#[derive(Debug)]
pub struct Step {
    pub axes: Vec<AxisStep>,
    pub on_root: Load,
    pub contacts: Vec<ContactDiagnostic>,
    pub limits: Vec<Limit>,
    pub impact_j: f64,
}

struct Node {
    joint: Joint,
    parent: usize,
    pivot: DVec3,
    path: Vec<usize>,
    tree: LocalTree,
}

pub struct Articulation {
    root: u64,
    nodes: Vec<Node>,
    slots: BTreeMap<u64, usize>,
    base_tree: LocalTree,
}

struct Frame {
    poses: Vec<Pose>,
    pivots: Vec<DVec3>,
    axes: Vec<DVec3>,
}

struct Motion {
    angles: Vec<f64>,
    rates: Vec<f64>,
}

impl Load {
    const ZERO: Self = Self {
        linear: DVec3::ZERO,
        angular: DVec3::ZERO,
    };

    fn plus(self, other: Self) -> Self {
        Self {
            linear: self.linear + other.linear,
            angular: self.angular + other.angular,
        }
    }

    fn opposite(self) -> Self {
        Self {
            linear: -self.linear,
            angular: -self.angular,
        }
    }

    fn shifted(self, old_minus_new: DVec3) -> Self {
        Self {
            angular: self.angular + old_minus_new.cross(self.linear),
            ..self
        }
    }

    fn rotated(self, q: DQuat) -> Self {
        Self {
            linear: q * self.linear,
            angular: q * self.angular,
        }
    }
}

impl Articulation {
    pub fn new(root: u64, joints: Vec<Joint>) -> Result<Self, Error> {
        if joints.is_empty() {
            return Err(Error::Mount);
        }
        let mut pending = BTreeMap::new();
        for joint in joints {
            if joint.link.id == root || pending.insert(joint.link.id, joint).is_some() {
                return Err(Error::Link);
            }
        }
        let mut nodes: Vec<Node> = Vec::with_capacity(pending.len());
        let mut slots: BTreeMap<u64, usize> = BTreeMap::from([(root, 0)]);
        while !pending.is_empty() {
            let id = pending
                .iter()
                .find_map(|(&id, j)| slots.contains_key(&j.mount.base_id).then_some(id))
                .ok_or(Error::Mount)?;
            let joint = pending.remove(&id).unwrap();
            let (pivot, _) = Revolute::validate(joint.mount, &joint.link, joint.motor)?;
            let parent = slots[&joint.mount.base_id];
            let mut path = if parent == 0 {
                Vec::new()
            } else {
                nodes[parent - 1].path.clone()
            };
            path.push(nodes.len());
            let tree = LocalTree::new(joint.link.colliders.clone());
            nodes.push(Node {
                joint,
                parent,
                pivot,
                path,
                tree,
            });
            slots.insert(id, nodes.len());
        }
        Ok(Self {
            root,
            nodes,
            slots,
            base_tree: LocalTree::default(),
        })
    }

    fn inputs(&self, commands: &[Command]) -> Result<Vec<Command>, Error> {
        if commands.len() != self.nodes.len() {
            return Err(Error::Input);
        }
        let mut ordered = vec![None; commands.len()];
        for &cmd in commands {
            let slot = self
                .slots
                .get(&cmd.id)
                .and_then(|n| n.checked_sub(1))
                .ok_or(Error::Input)?;
            let limits = self.nodes[slot].joint.mount.limits;
            if ordered[slot].replace(cmd).is_some()
                || !cmd.state.angle.is_finite()
                || !cmd.state.speed.is_finite()
                || limits.is_some_and(|[a, b]| !(a..=b).contains(&cmd.state.angle))
                || !cmd.drive.target_speed.is_finite()
                || !cmd.drive.available_j.is_finite()
                || cmd.drive.available_j < 0.
            {
                return Err(Error::Input);
            }
        }
        Ok(ordered.into_iter().flatten().collect())
    }

    // 位姿下标 0 属于根，转轴 i 连接父件与位姿 i+1。
    fn frame(&self, angles: &[f64]) -> Frame {
        let mut poses = Vec::with_capacity(angles.len() + 1);
        let mut axes = Vec::with_capacity(angles.len());
        let mut pivots = Vec::with_capacity(angles.len());
        poses.push(Pose::IDENTITY);
        for (node, &angle) in self.nodes.iter().zip(angles) {
            let parent = poses[node.parent];
            let mount = node.joint.mount;
            let pivot = parent.point(mount.pivot);
            let axis = parent.rotation * mount.axis;
            let rotation = (parent.rotation
                * DQuat::from_axis_angle(mount.axis, angle)
                * node.joint.link.rest.rotation)
                .normalize();
            poses.push(Pose {
                translation: pivot - rotation * node.pivot,
                rotation,
            });
            axes.push(axis);
            pivots.push(pivot);
        }
        Frame {
            poses,
            axes,
            pivots,
        }
    }

    fn momentum(&self, i: usize, frame: &Frame, rates: &[f64]) -> Load {
        let node = &self.nodes[i];
        let mass = node.joint.link.mass;
        let pose = frame.poses[i + 1];
        let p = pose.point(mass.center);
        let (v, w) = frame.velocity(&node.path, p, rates);
        let linear = mass.kg * v;
        let spin = pose.rotation * (mass.inertia * (pose.rotation.conjugate() * w));
        Load {
            linear,
            angular: spin + p.cross(linear),
        }
    }

    pub fn step(
        &mut self,
        base: &Body,
        commands: &[Command],
        gravity: DVec3,
    ) -> Result<Step, Error> {
        if !base.prescribed
            || base.angular != DVec3::ZERO
            || base.id != self.root
            || !base.pose.rotation.is_normalized()
            || !base.linear.is_finite()
            || !base.pose.translation.is_finite()
        {
            return Err(Error::Base);
        }
        if !gravity.is_finite() {
            return Err(Error::Input);
        }
        let commands = self.inputs(commands)?;
        if !std::sync::Arc::ptr_eq(self.base_tree.colliders(), &base.colliders) {
            self.base_tree = LocalTree::new(base.colliders.clone());
        }
        let angles = commands.iter().map(|c| c.state.angle).collect::<Vec<_>>();
        let speeds = commands.iter().map(|c| c.state.speed).collect::<Vec<_>>();
        let start = self.frame(&angles);
        let rot = base.pose.rotation;
        let g = rot.conjugate() * gravity;
        let mut loads = vec![Load::ZERO];
        for (i, node) in self.nodes.iter().enumerate() {
            let m = node.joint.link.mass;
            let linear = m.kg * DT * g;
            let angular = start.poses[i + 1].point(m.center).cross(linear);
            loads.push(
                self.momentum(i, &start, &speeds)
                    .plus(Load { linear, angular }),
            );
        }
        let mut held = vec![false; speeds.len()];
        let mut drive = self.drive(&commands, &start, &speeds, g, &held)?;
        let mut motion = Motion {
            angles,
            rates: drive.rates.clone(),
        };
        let mut events = impact::Events::new(self.nodes.len());
        self.resolve(&motion.angles, &mut motion.rates, 0., &mut events)?;
        for i in 0..speeds.len() {
            held[i] = speeds[i] == 0. && motion.rates[i] == 0. && drive.rates[i] != 0.;
        }
        if events.has_stop() && held.iter().any(|x| *x) {
            let mut candidate = self.drive(&commands, &start, &speeds, g, &held)?;
            let mut trial = candidate.rates.clone();
            let mut stalled = impact::Events::new(self.nodes.len());
            self.resolve(&motion.angles, &mut trial, 0., &mut stalled)?;
            if held.iter().zip(&trial).all(|(&h, &w)| !h || w == 0.)
                && let Some(loss) = self.stalled_cost(&start, &commands, &mut candidate, &trial)
            {
                drive = candidate;
                motion.rates = trial;
                stalled.impact_j = loss;
                events = stalled;
            }
        }
        self.advance(&mut motion, &mut events)?;
        let end = self.frame(&motion.angles);
        let mut axes = Vec::with_capacity(self.nodes.len());
        for (load, contact) in loads.iter_mut().zip(events.loads) {
            *load = load.plus(contact);
        }
        for (i, node) in self.nodes.iter().enumerate().rev() {
            let pose = end.poses[i + 1];
            let link = &node.joint.link;
            let after = self.momentum(i, &end, &motion.rates);
            let (_, omega) = end.velocity(&node.path, pose.point(link.mass.center), &motion.rates);
            let member = Body {
                id: link.id,
                mass: link.mass,
                colliders: link.colliders.clone(),
                gravity,
                sleeping: false,
                prescribed: false,
                pose: Pose {
                    translation: base.pose.point(pose.translation) + base.linear * DT,
                    rotation: (rot * pose.rotation).normalize(),
                },
                linear: base.linear + rot * (after.linear / link.mass.kg),
                angular: rot * omega,
            };
            // 各级都关于根原点相加，发布轴载时才转到本刻末轴心。内碰的两端在公共祖先处抵消。
            let net = loads[i + 1].plus(after.opposite());
            loads[node.parent] = loads[node.parent].plus(net);
            let bearing = net.shifted(-end.pivots[i]).rotated(rot);
            if !bearing.is_finite()
                || !member.pose.translation.is_finite()
                || !member.linear.is_finite()
                || !member.angular.is_finite()
            {
                return Err(Error::UnsafeStep);
            }
            let motor = drive.motors[i];
            axes.push(AxisStep {
                member,
                bearing,
                state: State {
                    angle: motion.angles[i],
                    speed: motion.rates[i],
                },
                motor_impulse: motor.impulse,
                consumed_j: motor.consumed,
                loss_j: motor.loss,
                braking_j: motor.braking,
            });
        }
        axes.reverse();
        let on_root = loads[0].rotated(rot);
        if !on_root.is_finite() || !events.impact_j.is_finite() {
            return Err(Error::UnsafeStep);
        }
        for c in &mut events.contacts {
            c.point = base.pose.point(c.point) + base.linear * c.time;
            c.normal = rot * c.normal;
            c.friction_impulse = rot * c.friction_impulse;
            if !c.point.is_finite() || !c.friction_impulse.is_finite() {
                return Err(Error::UnsafeStep);
            }
        }
        Ok(Step {
            axes,
            on_root,
            contacts: events.contacts,
            limits: events.limits,
            impact_j: events.impact_j,
        })
    }
}

impl Frame {
    fn velocity(&self, path: &[usize], p: DVec3, rates: &[f64]) -> (DVec3, DVec3) {
        let mut v = DVec3::ZERO;
        let mut w = DVec3::ZERO;
        for &i in path {
            let spin = self.axes[i] * rates[i];
            v += spin.cross(p - self.pivots[i]);
            w += spin;
        }
        (v, w)
    }
}

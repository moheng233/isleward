use super::{
    ContactDiagnostic, LocalTree, SOLVER_DELTA_MPS, SOLVER_ITERATIONS,
    revolute::{Drive, Error, Link, Load, Motor, Mount, Revolute, State, positive_work},
};
use crate::{Body, DT, Pose};
use glam::{DMat3, DQuat, DVec3};
use std::collections::BTreeMap;

mod constraints;
mod dynamics;
mod floating;
mod impact;
mod ship;
mod sweep;
#[cfg(test)]
mod tests;

pub use ship::{GroupStep, Receipt, RootStep, Ship, Stamp, advance_group, advance_mixed};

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

#[derive(Clone)]
struct Motion {
    angles: Vec<f64>,
    rates: Vec<f64>,
}

struct System<'a> {
    rig: &'a Articulation,
    carrier: Option<floating::Carrier>,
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
        let mut rig = Self::bare(root, LocalTree::default());
        rig.nodes.reserve(pending.len());
        while !pending.is_empty() {
            let id = pending
                .iter()
                .find_map(|(&id, j)| rig.slots.contains_key(&j.mount.base_id).then_some(id))
                .ok_or(Error::Mount)?;
            let joint = pending.remove(&id).unwrap();
            let (pivot, _) = Revolute::validate(joint.mount, &joint.link, joint.motor)?;
            let tree = LocalTree::new(joint.link.colliders.clone());
            rig.append(joint, pivot, tree);
        }
        Ok(rig)
    }

    fn bare(root: u64, base_tree: LocalTree) -> Self {
        Self {
            root,
            nodes: Vec::new(),
            slots: BTreeMap::from([(root, 0)]),
            base_tree,
        }
    }

    fn append(&mut self, joint: Joint, pivot: DVec3, tree: LocalTree) {
        let parent = self.slots[&joint.mount.base_id];
        let mut path = if parent == 0 {
            Vec::new()
        } else {
            self.nodes[parent - 1].path.clone()
        };
        path.push(self.nodes.len());
        self.slots.insert(joint.link.id, self.nodes.len() + 1);
        self.nodes.push(Node {
            joint,
            parent,
            pivot,
            path,
            tree,
        });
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

    fn sync(&mut self, base: &Body) {
        if !std::sync::Arc::ptr_eq(self.base_tree.colliders(), &base.colliders) {
            self.base_tree = LocalTree::new(base.colliders.clone());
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
        self.sync(base);
        let system = System {
            rig: self,
            carrier: None,
        };
        system.simulate(base, &commands, gravity)
    }
}

struct Kinematics {
    pose: Pose,
    linear: DVec3,
    angular: DVec3,
}

impl Kinematics {
    fn momentum(&self, mass: crate::Mass) -> Load {
        let q = self.pose.rotation;
        let linear = self.linear * mass.kg;
        Load {
            linear,
            angular: q * (mass.inertia * (q.conjugate() * self.angular))
                + self.pose.point(mass.center).cross(linear),
        }
    }
}

impl System<'_> {
    fn simulate(&self, base: &Body, commands: &[Command], gravity: DVec3) -> Result<Step, Error> {
        let rig = self.rig;
        let angles = commands.iter().map(|c| c.state.angle).collect::<Vec<_>>();
        let start = rig.frame(&angles);
        let rot = base.pose.rotation;
        let mut speeds = commands.iter().map(|c| c.state.speed).collect::<Vec<_>>();
        let start_motion = self.members(&start, &speeds, false);
        let g = if let Some(carrier) = &self.carrier {
            speeds.clone_from(&carrier.rates);
            DVec3::ZERO
        } else {
            rot.conjugate() * gravity
        };
        let mut loads = vec![Load::ZERO];
        for (i, node) in rig.nodes.iter().enumerate() {
            let m = node.joint.link.mass;
            let linear = m.kg * DT * g;
            let angular = start.poses[i + 1].point(m.center).cross(linear);
            loads.push(start_motion[i].momentum(m).plus(Load { linear, angular }));
        }
        let mut held = vec![false; speeds.len()];
        let mut drive = self.drive(commands, &start, &speeds, g, &held)?;
        let mut motion = Motion {
            angles,
            rates: drive.rates.clone(),
        };
        let mut events = impact::Events::new(rig.nodes.len());
        let mut anchors = self.resolve(&motion.angles, &mut motion.rates, 0., &mut events)?;
        for i in 0..speeds.len() {
            held[i] = speeds[i] == 0. && motion.rates[i] == 0. && drive.rates[i] != 0.;
        }
        if events.has_stop() && held.iter().any(|x| *x) {
            let mut candidate = self.drive(commands, &start, &speeds, g, &held)?;
            let mut trial = candidate.rates.clone();
            let mut stalled = impact::Events::new(rig.nodes.len());
            let supports = self.resolve(&motion.angles, &mut trial, 0., &mut stalled)?;
            if held.iter().zip(&trial).all(|(&h, &w)| !h || w == 0.)
                && let Some(loss) =
                    self.stalled_cost(&start, commands, &speeds, &mut candidate, &trial)
            {
                drive = candidate;
                motion.rates = trial;
                anchors = supports;
                stalled.impact_j = loss;
                events = stalled;
            }
        }
        self.advance(&mut motion, &mut events, anchors)?;
        let end = rig.frame(&motion.angles);
        let end_motion = self.members(&end, &motion.rates, true);
        let root = self.origin(&end, DT);
        let mut axes = Vec::with_capacity(rig.nodes.len());
        for (load, contact) in loads.iter_mut().zip(events.loads) {
            *load = load.plus(contact);
        }
        for (i, node) in rig.nodes.iter().enumerate().rev() {
            let k = &end_motion[i];
            let link = &node.joint.link;
            let after = k.momentum(link.mass);
            let member = Body {
                id: link.id,
                mass: link.mass,
                colliders: link.colliders.clone(),
                gravity,
                sleeping: false,
                prescribed: false,
                pose: Pose {
                    translation: base.pose.point(k.pose.translation) + base.linear * DT,
                    rotation: (rot * k.pose.rotation).normalize(),
                },
                linear: base.linear + rot * k.linear,
                angular: rot * k.angular,
            };
            // 各级都关于根原点相加，发布轴载时才转到本刻末轴心。内碰的两端在公共祖先处抵消。
            let net = loads[i + 1].plus(after.opposite());
            loads[node.parent] = loads[node.parent].plus(net);
            let bearing = net.shifted(-root.point(end.pivots[i])).rotated(rot);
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
        let on_root = loads[0].shifted(-root.translation).rotated(rot);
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

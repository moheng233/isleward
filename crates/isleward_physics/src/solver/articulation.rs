use super::{
    ContactDiagnostic,
    revolute::{Drive, Error, LinkOf, Load, Motor, Mount, Revolute, State},
};
#[cfg(test)]
use crate::{Body, solver::revolute::Link};
use crate::{BodyGeometry, BodyOf, Collider, broad_phase::Aabb, geometry::contact::Housing};
use glam::DVec3;
use std::{collections::BTreeMap, sync::Arc};

mod ship;
#[cfg(test)]
mod tests;

pub use ship::{GroupStep, Receipt, RootStep, Ship, Stamp, advance_group, advance_mixed};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointResponse {
    pub speed: f64,
    pub inverse_mass: f64,
}

#[derive(Clone)]
pub struct Joint<G = Arc<[Collider]>> {
    pub mount: Mount,
    pub motor: Motor,
    pub link: LinkOf<G>,
}

#[derive(Clone, Copy, Debug)]
pub struct Command {
    pub id: u64,
    pub state: State,
    pub drive: Drive,
}

#[derive(Debug)]
pub struct AxisStep<G = Arc<[Collider]>> {
    pub member: BodyOf<G>,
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
pub struct Step<G = Arc<[Collider]>> {
    pub axes: Vec<AxisStep<G>>,
    pub on_root: Load,
    pub contacts: Vec<ContactDiagnostic>,
    pub limits: Vec<Limit>,
    pub impact_j: f64,
}

#[derive(Clone, Copy)]
struct MountInterface {
    housing: Housing,
    head: Aabb,
}

#[derive(Clone)]
struct Node<G> {
    joint: Joint<G>,
    parent: usize,
    interface: Option<MountInterface>,
    pivot: DVec3,
    inertia: f64,
    path: Vec<usize>,
}

#[derive(Clone)]
pub struct Articulation<G = Arc<[Collider]>> {
    root: u64,
    nodes: Vec<Node<G>>,
    slots: BTreeMap<u64, usize>,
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
}

impl<G: BodyGeometry> Articulation<G> {
    pub fn new(root: u64, joints: Vec<Joint<G>>) -> Result<Self, Error> {
        if joints.is_empty() {
            return Err(Error::Mount);
        }
        let mut pending = BTreeMap::new();
        for joint in joints {
            if joint.link.id == root || pending.insert(joint.link.id, joint).is_some() {
                return Err(Error::Link);
            }
        }
        let mut rig = Self::bare(root);
        rig.nodes.reserve(pending.len());
        while !pending.is_empty() {
            let id = pending
                .iter()
                .find_map(|(&id, j)| rig.slots.contains_key(&j.mount.base_id).then_some(id))
                .ok_or(Error::Mount)?;
            let joint = pending.remove(&id).unwrap();
            let (pivot, inertia) = Revolute::validate(joint.mount, &joint.link, joint.motor)?;
            rig.append(joint, pivot, inertia, None);
        }
        Ok(rig)
    }

    fn bare(root: u64) -> Self {
        Self {
            root,
            nodes: Vec::new(),
            slots: BTreeMap::from([(root, 0)]),
        }
    }

    fn append(
        &mut self,
        joint: Joint<G>,
        pivot: DVec3,
        inertia: f64,
        interface: Option<MountInterface>,
    ) {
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
            interface,
            pivot,
            inertia,
            path,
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
            let node = &self.nodes[slot];
            let limits = node.joint.mount.limits;
            if ordered[slot].replace(cmd).is_some()
                || !cmd.state.angle.is_finite()
                || !(0.5 * node.inertia * cmd.state.speed.powi(2)).is_finite()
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

    pub fn step(
        &mut self,
        base: &BodyOf<G>,
        commands: &[Command],
        gravity: DVec3,
    ) -> Result<Step<G>, Error> {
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
        let stamp = Stamp {
            id: self.root,
            generation: 0,
            tick: 0,
        };
        let states: Vec<_> = commands.iter().map(|c| (c.id, c.state)).collect();
        let drives: Vec<_> = commands.iter().map(|c| (c.id, c.drive)).collect();
        let mut base = base.clone();
        base.gravity = gravity;
        let mut ship = Ship::mounted(base, self.clone(), stamp, &states)?;
        ship.begin(stamp)?;
        ship.advance(&drives)
    }
}

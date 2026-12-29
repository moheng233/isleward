use super::{Articulation, Command, DVec3, Drive, Error, Load, State, Step};
use crate::{
    BodyGeometry, BodyOf, Collider, Pose,
    broad_phase::{Aabb, LocalTree},
    geometry::{
        boundary::{Raw, SourceKey},
        contact::Housing,
    },
};
use glam::DQuat;
use std::sync::Arc;

#[cfg(test)]
mod geometry_tests;
mod group;
mod projection;
pub use group::{GroupStep, RootStep, advance_group, advance_mixed};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stamp {
    pub id: u64,
    pub generation: u64,
    pub tick: u64,
}

#[derive(Debug)]
pub struct Receipt {
    pub issued: Stamp,
    pub due: Stamp,
    pub point: DVec3,
    pub impulse: Load,
}

#[derive(Clone, Copy)]
struct Kick {
    external: Load,
    applied: Load,
}

enum Phase {
    Waiting,
    Ready(Vec<Kick>),
}

pub struct Ship<G = Arc<[Collider]>> {
    hull: BodyOf<G>,
    rig: Articulation<G>,
    stamp: Stamp,
    commands: Vec<Command>,
    members: Vec<BodyOf<G>>,
    phase: Phase,
    fresh: bool,
}

fn angular_momentum<G>(body: &BodyOf<G>, velocity: DVec3) -> DVec3 {
    let r = glam::DMat3::from_quat(body.pose.rotation);
    r * body.mass.inertia * r.transpose() * velocity
}

impl Ship {
    pub fn set_mount_interface(
        &mut self,
        member: u64,
        housing: &Collider,
        head: Aabb,
    ) -> Result<(), Error> {
        self.mount_interface(member, head, |parent| {
            parent
                .colliders
                .iter()
                .rposition(|c| c == housing)
                .map(|i| Housing::Raw(Raw(i)))
        })
    }
}

impl<G: BodyGeometry> Ship<G> {
    pub fn new(
        hull: BodyOf<G>,
        rig: Articulation<G>,
        stamp: Stamp,
        states: &[(u64, State)],
    ) -> Result<Self, Error> {
        if hull.prescribed {
            return Err(Error::Base);
        }
        Self::build(hull, rig, stamp, states)
    }

    pub fn mounted(
        base: BodyOf<G>,
        rig: Articulation<G>,
        stamp: Stamp,
        states: &[(u64, State)],
    ) -> Result<Self, Error> {
        if !base.prescribed || base.angular != DVec3::ZERO {
            return Err(Error::Base);
        }
        Self::build(base, rig, stamp, states)
    }

    pub fn rigid(body: BodyOf<G>, stamp: Stamp) -> Result<Self, Error> {
        let rig = Articulation::bare(body.id);
        Self::build(body, rig, stamp, &[])
    }

    fn build(
        hull: BodyOf<G>,
        rig: Articulation<G>,
        stamp: Stamp,
        states: &[(u64, State)],
    ) -> Result<Self, Error> {
        if (hull.prescribed && hull.angular != DVec3::ZERO)
            || stamp.id != rig.root
            || hull.id != stamp.id
            || !hull.pose.rotation.is_normalized()
            || !hull.center().is_finite()
            || !hull.linear.is_finite()
            || !hull.angular.is_finite()
            || !hull.gravity.is_finite()
            || (!hull.prescribed && !crate::solver::valid_dynamic_mass(hull.mass))
        {
            return Err(Error::Base);
        }
        let commands = rig.inputs(
            &states
                .iter()
                .map(|&(id, state)| Command {
                    id,
                    state,
                    drive: Drive {
                        target_speed: 0.,
                        available_j: 0.,
                    },
                })
                .collect::<Vec<_>>(),
        )?;
        let mut members: Vec<BodyOf<G>> = Vec::with_capacity(commands.len());
        for (node, cmd) in rig.nodes.iter().zip(&commands) {
            let parent = if node.parent == 0 {
                &hull
            } else {
                &members[node.parent - 1]
            };
            let link = &node.joint.link;
            let mount = node.joint.mount;
            let pivot = parent.pose.point(mount.pivot);
            let rotation = (parent.pose.rotation
                * DQuat::from_axis_angle(mount.axis, cmd.state.angle)
                * link.rest.rotation)
                .normalize();
            let angular = parent.angular + parent.pose.rotation * mount.axis * cmd.state.speed;
            let offset = rotation * (link.mass.center - node.pivot);
            members.push(BodyOf {
                id: link.id,
                mass: link.mass,
                colliders: link.colliders.clone(),
                pose: Pose {
                    translation: pivot - rotation * node.pivot,
                    rotation,
                },
                linear: parent.velocity_at(pivot) + angular.cross(offset),
                angular,
                prescribed: false,
                sleeping: false,
                gravity: hull.gravity,
            });
        }
        if members
            .iter()
            .any(|b| !b.center().is_finite() || !b.linear.is_finite() || !b.angular.is_finite())
        {
            return Err(Error::Input);
        }
        Ok(Self {
            hull,
            rig,
            stamp,
            commands,
            members,
            phase: Phase::Waiting,
            fresh: true,
        })
    }

    pub fn hull(&self) -> &BodyOf<G> {
        &self.hull
    }

    pub fn members(&self) -> &[BodyOf<G>] {
        &self.members
    }

    fn body(&self, slot: usize) -> &BodyOf<G> {
        match slot {
            0 => &self.hull,
            slot => &self.members[slot - 1],
        }
    }

    pub(crate) fn mount_pairs(
        &self,
    ) -> impl Iterator<Item = ([&BodyOf<G>; 2], Housing, Aabb)> + '_ {
        self.rig
            .nodes
            .iter()
            .zip(&self.members)
            .filter_map(move |(node, child)| {
                let interface = node.interface?;
                Some((
                    [self.body(node.parent), child],
                    interface.housing,
                    interface.head,
                ))
            })
    }

    pub fn set_sourced_mount_interface(
        &mut self,
        member: u64,
        tree: &LocalTree,
        housing: SourceKey,
        head: Aabb,
    ) -> Result<(), Error> {
        self.mount_interface(member, head, |parent| {
            let local = parent.colliders.local_tree()?;
            if !local.same(tree) {
                return None;
            }
            local.raw_for(housing).map(|_| Housing::Source(housing))
        })
    }

    fn mount_interface(
        &mut self,
        member: u64,
        head: Aabb,
        resolve: impl FnOnce(&BodyOf<G>) -> Option<Housing>,
    ) -> Result<(), Error> {
        if !self.fresh
            || !head.min.is_finite()
            || !head.max.is_finite()
            || !head.min.cmplt(head.max).all()
        {
            return Err(Error::Mount);
        }
        let index = self
            .rig
            .slots
            .get(&member)
            .and_then(|s| s.checked_sub(1))
            .ok_or(Error::Link)?;
        let parent = self.body(self.rig.nodes[index].parent);
        let housing = resolve(parent).ok_or(Error::Mount)?;
        self.rig.nodes[index].interface = Some(super::MountInterface { housing, head });
        Ok(())
    }

    pub fn states(&self) -> impl Iterator<Item = (u64, State)> + '_ {
        self.commands.iter().map(|c| (c.id, c.state))
    }

    pub fn set_gravity(&mut self, id: u64, gravity: DVec3) -> Result<(), Error> {
        if !gravity.is_finite() {
            return Err(Error::Input);
        }
        let &slot = self.rig.slots.get(&id).ok_or(Error::Input)?;
        let body = if slot == 0 {
            &mut self.hull
        } else {
            &mut self.members[slot - 1]
        };
        if body.gravity != gravity {
            body.gravity = gravity;
            body.sleeping = false;
        }
        Ok(())
    }

    pub fn apply_kicks(&mut self, kicks: &[(u64, DVec3, DVec3)]) -> Result<(), Error> {
        if kicks.is_empty() {
            return Ok(());
        }
        let mut loads = vec![Load::ZERO; 1 + self.members.len()];
        for &(id, dv, dw) in kicks {
            let &slot = self.rig.slots.get(&id).ok_or(Error::Input)?;
            let body = self.body(slot);
            loads[slot] = loads[slot].plus(Load {
                linear: body.mass.kg * dv,
                angular: angular_momentum(body, dw),
            });
            if !loads[slot].is_finite() {
                return Err(Error::Input);
            }
        }
        if loads
            .iter()
            .all(|j| j.linear == DVec3::ZERO && j.angular == DVec3::ZERO)
        {
            return Ok(());
        }
        let mut projection = projection::project(self, &loads)?;
        let mut ledger = Vec::new();
        for (slot, (body, (dv, dw))) in std::iter::once(&self.hull)
            .chain(&self.members)
            .zip(&mut projection.velocities)
            .enumerate()
        {
            if let Phase::Ready(previous) = &self.phase {
                let mut kick = Kick {
                    external: loads[slot],
                    applied: Load {
                        linear: body.mass.kg * *dv,
                        angular: angular_momentum(body, *dw),
                    },
                };
                if let Some(old) = previous.get(slot) {
                    kick.external = kick.external.plus(old.external);
                    kick.applied = kick.applied.plus(old.applied);
                }
                if !kick.external.is_finite() || !kick.applied.is_finite() {
                    return Err(Error::UnsafeStep);
                }
                ledger.push(kick);
            }
            *dv += body.linear;
            *dw += body.angular;
            if !dv.is_finite() || !dw.is_finite() {
                return Err(Error::UnsafeStep);
            }
        }
        for (cmd, rate) in self.commands.iter().zip(&mut projection.rates) {
            *rate += cmd.state.speed;
            if !rate.is_finite() {
                return Err(Error::UnsafeStep);
            }
        }
        for (body, (linear, angular)) in std::iter::once(&mut self.hull)
            .chain(&mut self.members)
            .zip(projection.velocities)
        {
            if body.linear != linear || body.angular != angular {
                body.sleeping = false;
            }
            body.linear = linear;
            body.angular = angular;
        }
        for (c, speed) in self.commands.iter_mut().zip(projection.rates) {
            c.state.speed = speed;
        }
        if let Phase::Ready(entries) = &mut self.phase {
            *entries = ledger;
        }
        Ok(())
    }

    pub fn pending(&self) -> Option<&Receipt> {
        // Rapier 已在同一子步对两端施力，不产生延后回执。
        None
    }

    pub fn stamp(&self) -> Stamp {
        self.stamp
    }

    pub fn detach(&mut self, stamp: Stamp, member: u64) -> Result<Self, Error> {
        if stamp != self.stamp || !matches!(self.phase, Phase::Waiting) {
            return Err(Error::Input);
        }
        let cut = self
            .rig
            .slots
            .get(&member)
            .and_then(|i| i.checked_sub(1))
            .ok_or(Error::Link)?;
        let generation = stamp.generation.checked_add(1).ok_or(Error::Input)?;
        let mut branch = Ship {
            hull: self.members[cut].clone(),
            rig: Articulation::bare(member),
            stamp: Stamp {
                id: member,
                generation,
                ..stamp
            },
            commands: Vec::new(),
            members: Vec::new(),
            phase: Phase::Waiting,
            fresh: self.fresh,
        };
        self.stamp.generation = generation;
        let nodes = std::mem::take(&mut self.rig.nodes);
        let commands = std::mem::take(&mut self.commands);
        let members = std::mem::take(&mut self.members);
        self.rig.slots = std::collections::BTreeMap::from([(stamp.id, 0)]);
        for ((node, cmd), body) in nodes.into_iter().zip(commands).zip(members) {
            if body.id == member {
                continue;
            }
            let target = if node.path.contains(&cut) {
                &mut branch
            } else {
                &mut *self
            };
            target
                .rig
                .append(node.joint, node.pivot, node.inertia, node.interface);
            target.commands.push(cmd);
            target.members.push(body);
        }
        Ok(branch)
    }

    pub fn begin(&mut self, stamp: Stamp) -> Result<Option<Receipt>, Error> {
        if stamp != self.stamp || self.hull.id != stamp.id || !matches!(self.phase, Phase::Waiting)
        {
            return Err(Error::Input);
        }
        self.phase = Phase::Ready(Vec::new());
        Ok(None)
    }

    pub fn advance(&mut self, drives: &[(u64, Drive)]) -> Result<Step<G>, Error> {
        let group = advance_group(std::slice::from_mut(self), drives)?;
        Ok(Step {
            axes: group.axes,
            on_root: group.roots[0]
                .on_root
                .shifted(self.hull.pose.rotation * self.hull.mass.center),
            contacts: group.contacts,
            limits: group.limits,
            impact_j: group.impact_j,
        })
    }
}

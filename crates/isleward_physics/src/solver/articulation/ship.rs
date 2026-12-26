use super::{
    Articulation, Body, Command, DT, DVec3, Drive, Error, Load, Pose, State, Step, System,
    floating::Carrier,
};

mod group;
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
    Waiting(Option<Receipt>),
    Ready(Vec<Kick>),
}

pub struct Ship {
    hull: Body,
    rig: Articulation,
    stamp: Stamp,
    commands: Vec<Command>,
    members: Vec<Body>,
    phase: Phase,
}

fn spin(body: &Body) -> DVec3 {
    let q = body.pose.rotation;
    q * (body.mass.inertia * (q.conjugate() * body.angular))
}

fn angular_momentum(body: &Body, velocity: DVec3) -> DVec3 {
    let r = glam::DMat3::from_quat(body.pose.rotation);
    r * body.mass.inertia * r.transpose() * velocity
}

fn angular(body: &Body, spin: DVec3) -> DVec3 {
    let q = body.pose.rotation;
    q * (body.mass.inertia.inverse() * (q.conjugate() * spin))
}

impl Ship {
    pub fn new(
        hull: Body,
        rig: Articulation,
        stamp: Stamp,
        states: &[(u64, State)],
    ) -> Result<Self, Error> {
        if hull.prescribed {
            return Err(Error::Base);
        }
        Self::build(hull, rig, stamp, states)
    }

    pub fn mounted(
        base: Body,
        rig: Articulation,
        stamp: Stamp,
        states: &[(u64, State)],
    ) -> Result<Self, Error> {
        if !base.prescribed || base.angular != DVec3::ZERO {
            return Err(Error::Base);
        }
        Self::build(base, rig, stamp, states)
    }

    pub fn rigid(body: Body, stamp: Stamp) -> Result<Self, Error> {
        let rig = Articulation::bare(body.id, super::LocalTree::default());
        Self::build(body, rig, stamp, &[])
    }

    fn build(
        hull: Body,
        mut rig: Articulation,
        stamp: Stamp,
        states: &[(u64, State)],
    ) -> Result<Self, Error> {
        let m = hull.mass;
        let i = m.inertia;
        let scale = i.x_axis.x.max(i.y_axis.y).max(i.z_axis.z);
        if (hull.prescribed && hull.angular != DVec3::ZERO)
            || stamp.id != rig.root
            || hull.id != stamp.id
            || !hull.pose.rotation.is_normalized()
            || !hull.center().is_finite()
            || !hull.linear.is_finite()
            || !hull.angular.is_finite()
            || !hull.gravity.is_finite()
            || (!hull.prescribed
                && (m.kg <= 0.
                    || !m.kg.is_finite()
                    || !i.is_finite()
                    || !i.abs_diff_eq(i.transpose(), 64. * f64::EPSILON * scale)
                    || i.x_axis.x <= 0.
                    || i.x_axis.cross(i.y_axis).z <= 0.
                    || i.determinant() <= 0.
                    || !i.inverse().is_finite()))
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
        rig.sync(&hull);
        let angles: Vec<_> = commands.iter().map(|x| x.state.angle).collect();
        let rates: Vec<_> = commands.iter().map(|x| x.state.speed).collect();
        let frame = rig.frame(&angles);
        let members = rig
            .nodes
            .iter()
            .enumerate()
            .map(|(i, node)| {
                let link = &node.joint.link;
                let pose = frame.poses[i + 1];
                let p = pose.point(link.mass.center);
                let (v, w) = frame.velocity(&node.path, p, &rates);
                let q = hull.pose.rotation;
                Body {
                    id: link.id,
                    mass: link.mass,
                    colliders: link.colliders.clone(),
                    pose: Pose {
                        translation: hull.pose.point(pose.translation),
                        rotation: (q * pose.rotation).normalize(),
                    },
                    linear: hull.velocity_at(hull.pose.point(p)) + q * v,
                    angular: hull.angular + q * w,
                    prescribed: false,
                    sleeping: false,
                    gravity: hull.gravity,
                }
            })
            .collect::<Vec<_>>();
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
            phase: Phase::Waiting(None),
        })
    }

    pub fn hull(&self) -> &Body {
        &self.hull
    }

    pub fn members(&self) -> &[Body] {
        &self.members
    }

    pub fn states(&self) -> impl Iterator<Item = (u64, State)> + '_ {
        self.commands.iter().map(|c| (c.id, c.state))
    }

    pub fn apply_kicks(&mut self, kicks: &[(u64, DVec3, DVec3)]) -> Result<(), Error> {
        if kicks.is_empty() {
            return Ok(());
        }
        let mut loads = vec![Load::ZERO; 1 + self.members.len()];
        for &(id, dv, dw) in kicks {
            let &slot = self.rig.slots.get(&id).ok_or(Error::Input)?;
            let body = if slot == 0 {
                &self.hull
            } else {
                &self.members[slot - 1]
            };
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
        let mut projection = group::project(self, &loads)?;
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
        // Waiting 的成员已含未交给船壳的反作用，只叠加增量，不用船壳的暂存速度重建成员。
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
        match &self.phase {
            Phase::Waiting(r) => r.as_ref(),
            Phase::Ready(_) => None,
        }
    }

    pub fn stamp(&self) -> Stamp {
        self.stamp
    }

    pub fn detach(&mut self, stamp: Stamp, member: u64) -> Result<Ship, Error> {
        if stamp != self.stamp || !matches!(self.phase, Phase::Waiting(_)) {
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
            rig: Articulation::bare(member, self.rig.nodes[cut].tree.clone()),
            stamp: Stamp {
                id: member,
                generation,
                ..stamp
            },
            commands: Vec::new(),
            members: Vec::new(),
            phase: Phase::Waiting(None),
        };
        // 已结算的动件按世界末态拆出。未施加的冲量只属于旧船壳，拆轴不改变其质量矩和参考点。
        self.stamp.generation = generation;
        if let Phase::Waiting(Some(r)) = &mut self.phase {
            r.due = self.stamp;
        }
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
            target.rig.append(node.joint, node.pivot, node.tree);
            target.commands.push(cmd);
            target.members.push(body);
        }
        Ok(branch)
    }

    pub fn begin(&mut self, stamp: Stamp) -> Result<Option<Receipt>, Error> {
        if stamp != self.stamp || self.hull.id != stamp.id {
            return Err(Error::Input);
        }
        let Phase::Waiting(pending) = &mut self.phase else {
            return Err(Error::Input);
        };
        if let Some(r) = pending.as_ref() {
            if r.due != stamp {
                return Err(Error::Input);
            }
            let load = r.impulse.shifted(r.point - self.hull.center());
            let v = self.hull.linear + load.linear / self.hull.mass.kg;
            let w = self.hull.angular + angular(&self.hull, load.angular);
            if !v.is_finite() || !w.is_finite() {
                return Err(Error::UnsafeStep);
            }
            self.hull.linear = v;
            self.hull.angular = w;
        }
        let received = pending.take();
        self.phase = Phase::Ready(Vec::new());
        Ok(received)
    }

    pub fn advance(&mut self, drives: &[(u64, Drive)]) -> Result<Step, Error> {
        let Phase::Ready(entries) = &self.phase else {
            return Err(Error::Input);
        };
        if !entries.is_empty() {
            let group = advance_group(std::slice::from_mut(self), drives)?;
            return Ok(Step {
                axes: group.axes,
                on_root: group.roots[0]
                    .on_root
                    .shifted(self.hull.pose.rotation * self.hull.mass.center),
                contacts: group.contacts,
                limits: group.limits,
                impact_j: group.impact_j,
            });
        }
        let due = Stamp {
            tick: self.stamp.tick.checked_add(1).ok_or(Error::Input)?,
            ..self.stamp
        };
        let mut commands = Vec::with_capacity(drives.len());
        for &(id, drive) in drives {
            let i = self
                .rig
                .slots
                .get(&id)
                .and_then(|i| i.checked_sub(1))
                .ok_or(Error::Input)?;
            commands.push(Command {
                drive,
                ..self.commands[i]
            });
        }
        let commands = self.rig.inputs(&commands)?;
        if self.hull.prescribed {
            let result = self.rig.step(&self.hull, &commands, self.hull.gravity)?;
            self.hull.pose.translation += self.hull.linear * DT;
            self.publish(due, &result.axes, None);
            return Ok(result);
        }
        let angles: Vec<_> = commands.iter().map(|cmd| cmd.state.angle).collect();
        let rates: Vec<_> = commands.iter().map(|cmd| cmd.state.speed).collect();
        let start = self.rig.frame(&angles);
        let c = Carrier::new(&self.rig, &self.hull, &start, &rates)?;
        let mut reference = self.hull.clone();
        let q = reference.pose.rotation;
        reference.linear += reference.gravity * DT + q * c.translation;
        let system = System {
            rig: &self.rig,
            carrier: Some(c),
        };
        let mut step = system.simulate(&reference, &commands, reference.gravity)?;
        let angles: Vec<_> = step.axes.iter().map(|a| a.state.angle).collect();
        let rates: Vec<_> = step.axes.iter().map(|a| a.state.speed).collect();
        let frame = self.rig.frame(&angles);
        let end = system
            .carrier
            .as_ref()
            .unwrap()
            .base(&self.rig, &frame, &rates);
        let mut hull = self.hull.clone();
        let h0 = spin(&hull);
        hull.sleeping = false;
        hull.pose = Pose {
            translation: reference.pose.point(end.pose.translation) + reference.linear * DT,
            rotation: if end.pose.rotation == glam::DQuat::IDENTITY {
                q
            } else {
                (q * end.pose.rotation).normalize()
            },
        };
        hull.linear += hull.gravity * DT;
        hull.angular = angular(&hull, h0);
        let mut confirmed = hull.clone();
        confirmed.angular = q * end.angular;
        let impulse = Load {
            linear: hull.mass.kg * (reference.linear + q * end.linear - hull.linear),
            angular: spin(&confirmed) - h0,
        };
        step.on_root = impulse.shifted(hull.pose.rotation * hull.mass.center);
        if !step.on_root.is_finite()
            || !hull.center().is_finite()
            || !hull.linear.is_finite()
            || !hull.angular.is_finite()
            || !confirmed.angular.is_finite()
        {
            return Err(Error::UnsafeStep);
        }
        let residual = impulse.linear != DVec3::ZERO || impulse.angular != DVec3::ZERO;
        let receipt = (!self.commands.is_empty() && residual).then_some(Receipt {
            issued: self.stamp,
            due,
            point: hull.center(),
            impulse,
        });
        self.hull = hull;
        self.publish(due, &step.axes, receipt);
        Ok(step)
    }

    fn publish(&mut self, due: Stamp, axes: &[super::AxisStep], receipt: Option<Receipt>) {
        for (cmd, a) in self.commands.iter_mut().zip(axes) {
            cmd.state = a.state;
        }
        self.members = axes.iter().map(|a| a.member.clone()).collect();
        self.stamp = due;
        self.phase = Phase::Waiting(receipt);
    }
}

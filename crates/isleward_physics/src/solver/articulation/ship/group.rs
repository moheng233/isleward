use super::{Phase, Receipt, Ship, Stamp, angular, spin};
use crate::{
    Body, DT, Pose,
    broad_phase::Aabb,
    solver::{
        ContactDiagnostic, SOLVER_DELTA_MPS,
        articulation::{
            Articulation, AxisStep, Command, Frame, Kinematics, Limit, Motion, System,
            dynamics::{self, DriveStep},
            floating::Carrier,
            impact::{Events, Row, Source},
        },
        revolute::{Drive, Error, Load, State},
    },
};
use glam::{DMat3, DVec3};
use std::collections::{BTreeMap, BTreeSet};

mod collision;
mod mixed;
mod travel;
pub(super) use collision::project;
pub use mixed::advance_mixed;

#[derive(Debug)]
pub struct RootStep {
    pub id: u64,
    pub on_root: Load,
    pub external: Load,
    pub direct: Load,
}

#[derive(Debug, Default)]
pub struct GroupStep {
    pub roots: Vec<RootStep>,
    pub axes: Vec<AxisStep>,
    pub contacts: Vec<ContactDiagnostic>,
    pub limits: Vec<Limit>,
    pub impact_j: f64,
}

#[derive(Clone)]
struct Unit<'a> {
    index: usize,
    loose_spin: Option<DVec3>,
    ship: &'a Ship,
    hull: Body,
    motion: Motion,
    commands: Vec<Command>,
    drive: DriveStep,
    loads: Vec<Load>,
    external: Load,
    deferred: Load,
    baseline: DVec3,
    paths: Vec<Option<Aabb>>,
}

struct Commit {
    index: usize,
    hull: Body,
    start: usize,
    end: usize,
    due: Stamp,
    receipt: Option<Receipt>,
}

fn relative(body: &Body, origin: DVec3, velocity: DVec3) -> Load {
    Kinematics {
        pose: Pose {
            translation: body.pose.translation - origin,
            ..body.pose
        },
        linear: body.linear - velocity,
        angular: body.angular,
    }
    .momentum(body.mass)
}

impl<'a> Unit<'a> {
    fn boundary(&self) -> bool {
        self.hull.prescribed && self.commands.is_empty()
    }

    fn rig(&self) -> &'a Articulation {
        &self.ship.rig
    }

    fn new(index: usize, ship: &'a Ship, inputs: &mut BTreeMap<u64, Drive>) -> Result<Self, Error> {
        let mut commands = ship.commands.clone();
        for c in &mut commands {
            c.drive = inputs.remove(&c.id).ok_or(Error::Input)?;
        }
        let commands = ship.rig.inputs(&commands)?;
        let motion = Motion {
            angles: commands.iter().map(|c| c.state.angle).collect(),
            rates: commands.iter().map(|c| c.state.speed).collect(),
        };
        let mut hull = ship.hull.clone();
        hull.sleeping = false;
        let baseline = hull.linear;
        let origin = hull.center();
        let mut loads = vec![Load::ZERO];
        for b in &ship.members {
            let mut m = relative(b, origin, baseline);
            let j = hull.gravity * DT * b.mass.kg;
            m.linear += j;
            m.angular += (b.center() - origin).cross(j);
            loads.push(m);
        }
        if !hull.prescribed {
            hull.linear += DT * hull.gravity;
        }
        Ok(Self {
            index,
            loose_spin: None,
            ship,
            hull,
            commands,
            motion,
            loads,
            baseline,
            paths: Vec::new(),
            drive: DriveStep {
                rates: Vec::new(),
                motors: Vec::new(),
            },
            external: Load::ZERO,
            deferred: Load::ZERO,
        })
    }

    fn system(&self, dt: f64) -> Result<System<'a>, Error> {
        let rig = self.rig();
        let carrier = if self.hull.prescribed {
            None
        } else if self.loose_spin.is_some() {
            Some(Carrier::loose(&self.hull))
        } else {
            Some(Carrier::during(
                rig,
                &self.hull,
                &rig.frame(&self.motion.angles),
                &self.motion.rates,
                dt,
            )?)
        };
        Ok(System { rig, carrier })
    }

    fn start(&mut self, held: &[bool]) -> Result<(), Error> {
        let frame = self.rig().frame(&self.motion.angles);
        let system = self.system(0.)?;
        let r = self.hull.pose.rotation;
        let g = if self.hull.prescribed {
            r.conjugate() * self.hull.gravity
        } else {
            DVec3::ZERO
        };
        self.drive = system.drive(&self.commands, &frame, &self.motion.rates, g, held)?;
        if let Some(c) = &system.carrier
            && self.drive.rates != self.motion.rates
        {
            let k = c.at(self.rig(), &frame, &self.drive.rates, 0.);
            let mut next = self.hull.clone();
            next.linear += r * (c.translation + k.linear);
            next.angular = r * k.angular;
            self.react(next);
        }
        self.motion.rates.clone_from(&self.drive.rates);
        Ok(())
    }

    fn coaxial(&self) -> bool {
        let Some(first) = self.rig().nodes.first() else {
            return false;
        };
        let axis = first.joint.mount.axis;
        let aligned = |value: DVec3| axis.cross(value) == DVec3::ZERO;
        let local = DMat3::from_quat(self.hull.pose.rotation).transpose() * self.hull.angular;
        if !aligned(local) || !aligned(self.hull.mass.inertia * axis) {
            return false;
        }
        let frame = self.rig().frame(&self.motion.angles);
        self.rig().nodes.iter().enumerate().all(|(i, n)| {
            let pose = frame.poses[i + 1];
            let mass = n.joint.link.mass;
            let r = DMat3::from_quat(pose.rotation);
            aligned(frame.axes[i])
                && aligned(frame.pivots[i] - self.hull.mass.center)
                && aligned(pose.point(mass.center) - self.hull.mass.center)
                && aligned(r * mass.inertia * r.transpose() * axis)
        })
    }

    fn mechanical(&mut self, next: Body) {
        // 各质心和转动主轴共线时，自由转运没有陀螺反作用，重建角速度的舍入差不能生成回执。
        if self.loose_spin.is_some() || (!self.hull.prescribed && self.coaxial()) {
            self.hull.pose = next.pose;
            return;
        }
        self.react(next);
    }

    fn react(&mut self, next: Body) {
        if !self.hull.prescribed && !self.commands.is_empty() {
            self.deferred = self.deferred.plus(Load {
                linear: (next.linear - self.hull.linear) * self.hull.mass.kg,
                angular: spin(&next) - spin(&self.hull),
            });
        }
        self.hull = next;
    }

    fn reference(&self, t: f64) -> DVec3 {
        self.ship.hull.center() + self.baseline * t
    }

    fn bodies(&self, frame: &Frame) -> Vec<Body> {
        let mut bodies = self.rig().bodies(frame, &self.motion.rates);
        let root = &self.hull;
        bodies[0] = root.clone();
        let q = root.pose.rotation;
        for b in &mut bodies[1..] {
            b.pose.translation = root.pose.point(b.pose.translation);
            b.pose.rotation = (q * b.pose.rotation).normalize();
            b.linear = root.velocity_at(b.center()) + q * b.linear;
            b.angular = root.angular + q * b.angular;
            b.gravity = root.gravity;
        }
        bodies
    }

    fn finish(mut self, out: &mut GroupStep) -> Result<Commit, Error> {
        let frame = self.rig().frame(&self.motion.angles);
        let origin = self.reference(DT);
        let Phase::Ready(kicks) = &self.ship.phase else {
            return Err(Error::Input);
        };
        // 投影已改变初速。各动件只把未变成自身动量的部分传给轴承，规定基座在试算归并后记一次。
        for (slot, kick) in kicks.iter().enumerate() {
            let mut load = kick.external;
            if slot != 0 {
                let arm = self.ship.members[slot - 1].center() - self.ship.hull.center();
                load = load.shifted(arm);
                self.loads[slot] =
                    self.loads[slot].plus(load.plus(kick.applied.shifted(arm).opposite()));
            } else {
                self.loads[0] = self.loads[0].plus(load);
            }
            self.external = self.external.plus(load);
        }
        let start = out.axes.len();
        for (i, member) in self.bodies(&frame).into_iter().skip(1).enumerate().rev() {
            let node = &self.rig().nodes[i];
            let after = relative(&member, origin, self.baseline);
            let net = self.loads[i + 1].plus(after.opposite());
            self.loads[node.parent] = self.loads[node.parent].plus(net);
            let bearing = net.shifted(origin - self.hull.pose.point(frame.pivots[i]));
            if !bearing.is_finite()
                || !member.center().is_finite()
                || !member.angular.is_finite()
                || !member.linear.is_finite()
            {
                return Err(Error::UnsafeStep);
            }
            let motor = self.drive.motors[i];
            out.axes.push(AxisStep {
                member,
                bearing,
                state: State {
                    angle: self.motion.angles[i],
                    speed: self.motion.rates[i],
                },
                motor_impulse: motor.impulse,
                consumed_j: motor.consumed,
                loss_j: motor.loss,
                braking_j: motor.braking,
            });
        }
        out.axes[start..].reverse();
        let due = Stamp {
            tick: self.ship.stamp.tick.checked_add(1).ok_or(Error::Input)?,
            ..self.ship.stamp
        };
        let point = self.hull.center();
        let on_root = self.loads[0].shifted(origin - point);
        let external = self.external.shifted(origin - point);
        let direct = if self.hull.prescribed {
            on_root
        } else {
            Load {
                linear: self.hull.mass.kg
                    * (self.hull.linear - (self.baseline + DT * self.hull.gravity)),
                angular: self
                    .loose_spin
                    .unwrap_or_else(|| spin(&self.hull) - spin(&self.ship.hull)),
            }
            .plus(self.deferred.opposite())
            .plus(kicks.first().map_or(Load::ZERO, |k| k.applied))
        };
        out.roots.push(RootStep {
            id: due.id,
            on_root,
            external,
            direct,
        });
        let receipt = (self.deferred.linear != DVec3::ZERO || self.deferred.angular != DVec3::ZERO)
            .then(|| {
                self.hull.linear -= self.deferred.linear / self.hull.mass.kg;
                self.hull.angular -= angular(&self.hull, self.deferred.angular);
                Receipt {
                    issued: self.ship.stamp,
                    due,
                    point,
                    impulse: self.deferred,
                }
            });
        if !on_root.is_finite()
            || !direct.is_finite()
            || !external.is_finite()
            || !point.is_finite()
            || !self.hull.linear.is_finite()
            || !self.hull.angular.is_finite()
        {
            return Err(Error::UnsafeStep);
        }
        Ok(Commit {
            index: self.index,
            hull: self.hull,
            start,
            end: out.axes.len(),
            due,
            receipt,
        })
    }
}

fn launch(units: &mut [Unit<'_>], out: &mut GroupStep) -> Result<(), Error> {
    let powered = units.iter().any(|u| {
        u.commands
            .iter()
            .any(|c| c.state.speed == 0. && c.drive.available_j > 0.)
    });
    let retry = powered.then(|| units.to_vec());
    for u in units.iter_mut() {
        u.start(&vec![false; u.commands.len()])?;
    }
    collision::resolve(units, 0., out)?;
    let Some(mut trial) = retry else {
        return Ok(());
    };
    let held = |u: &Unit<'_>, i: usize| {
        u.commands[i].state.speed == 0.
            && u.drive.motors[i].impulse != 0.
            && u.drive.rates[i] != 0.
            && u.motion.rates[i] == 0.
    };
    if !units
        .iter()
        .any(|u| (0..u.commands.len()).any(|i| held(u, i)))
    {
        return Ok(());
    }
    // 先证实静止轴被约束，再以零轴功重算可用扭矩；外物也要从同一未驱动状态参与回代。
    let mut candidate = GroupStep::default();
    for (old, u) in units.iter().zip(&mut trial) {
        let mask: Vec<_> = (0..u.commands.len()).map(|i| held(old, i)).collect();
        u.start(&mask)?;
    }
    collision::resolve(&mut trial, 0., &mut candidate)?;
    let mut work = 0.;
    for (old, u) in units.iter().zip(&trial) {
        for (i, m) in u.drive.motors.iter().enumerate() {
            if held(old, i) {
                if u.motion.rates[i] != 0. {
                    return Ok(());
                }
                work += 0.5 * m.impulse * u.drive.rates[i];
            }
        }
    }
    // 联立持载时，虚拟自由加速的功不进入真实撞击耗散。
    let loss = candidate.impact_j - work;
    if loss.is_finite() && loss >= -64. * f64::EPSILON * work.abs() {
        candidate.impact_j = loss.max(0.);
        for (dst, src) in units.iter_mut().zip(trial) {
            *dst = src;
        }
        *out = candidate;
    }
    Ok(())
}

struct Plan {
    out: GroupStep,
    commits: Vec<Commit>,
    bounds: Vec<Aabb>,
}

fn plan(
    ships: &[Ship],
    extras: &[Ship],
    drives: &[(u64, Drive)],
    trace: bool,
) -> Result<Plan, Error> {
    let tick = ships.first().ok_or(Error::Input)?.stamp.tick;
    let mut ids = BTreeSet::new();
    let mut inputs: BTreeMap<_, _> = drives.iter().copied().collect();
    if inputs.len() != drives.len() {
        return Err(Error::Input);
    }
    let mut units = Vec::with_capacity(ships.len() + extras.len());
    for (index, ship) in ships.iter().chain(extras).enumerate() {
        if !matches!(ship.phase, Phase::Ready(_))
            || ship.stamp.tick != tick
            || ship.rig.slots.keys().any(|&id| !ids.insert(id))
        {
            return Err(Error::Input);
        }
        let mut unit = Unit::new(index, ship, &mut inputs)?;
        if index >= ships.len() {
            unit.loose_spin = Some(DVec3::ZERO);
        }
        if trace {
            unit.paths.resize(ship.members.len() + 1, None);
        }
        units.push(unit);
    }
    if !inputs.is_empty() {
        return Err(Error::Input);
    }
    units.sort_by_key(|u| u.hull.id);
    let mut out = GroupStep::default();
    travel::advance(&mut units, &mut out)?;
    let bounds = units
        .iter()
        .flat_map(|u| u.paths.iter().flatten().copied())
        .collect();
    let commits = units
        .into_iter()
        .map(|u| u.finish(&mut out))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Plan {
        out,
        commits,
        bounds,
    })
}

impl Plan {
    fn publish(self, ships: &mut [Ship], extras: &mut [Ship]) -> GroupStep {
        for commit in self.commits {
            let ship = if commit.index < ships.len() {
                &mut ships[commit.index]
            } else {
                &mut extras[commit.index - ships.len()]
            };
            ship.hull = commit.hull;
            ship.publish(
                commit.due,
                &self.out.axes[commit.start..commit.end],
                commit.receipt,
            );
        }
        self.out
    }
}

pub fn advance_group(ships: &mut [Ship], drives: &[(u64, Drive)]) -> Result<GroupStep, Error> {
    Ok(plan(ships, &[], drives, false)?.publish(ships, &mut []))
}

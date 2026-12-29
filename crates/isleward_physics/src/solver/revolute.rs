use super::{
    ContactDiagnostic,
    articulation::{Articulation, Command, Joint},
};
use crate::{BodyGeometry, BodyOf, Collider, Mass, Pose};
use glam::DVec3;
use std::sync::Arc;

#[derive(Clone, Copy, Debug)]
pub struct Mount {
    pub base_id: u64,
    pub pivot: DVec3,
    pub axis: DVec3,
    pub limits: Option<[f64; 2]>,
}

pub type Link = LinkOf<Arc<[Collider]>>;
pub type TreeLink = LinkOf<crate::broad_phase::LocalTree>;

#[derive(Clone)]
pub struct LinkOf<G> {
    pub id: u64,
    pub rest: Pose,
    pub mass: Mass,
    pub colliders: G,
}

#[derive(Clone, Copy, Debug)]
pub struct Motor {
    pub max_torque: f64,
    pub loss_w_per_nm2: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Drive {
    pub target_speed: f64,
    pub available_j: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct State {
    pub angle: f64,
    pub speed: f64,
}

#[derive(Debug)]
pub enum Stop {
    Limit { time: f64 },
    Contact(Vec<ContactDiagnostic>),
}

#[derive(Clone, Copy, Debug)]
pub struct Load {
    pub linear: DVec3,
    pub angular: DVec3,
}

impl Load {
    pub(super) fn is_finite(self) -> bool {
        self.linear.is_finite() && self.angular.is_finite()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Energy {
    pub consumed_j: f64,
    pub loss_j: f64,
    pub braking_j: f64,
    pub impact_j: f64,
}

#[derive(Debug)]
pub struct Step<G = Arc<[Collider]>> {
    pub state: State,
    pub member: BodyOf<G>,
    pub motor_impulse: f64,
    pub energy: Energy,
    pub stop: Option<Stop>,
    pub bearing: Load,
    pub on_root: Load,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Mount,
    Link,
    Motor,
    Base,
    Input,
    Interference,
    UnsafeStep,
}

pub struct Revolute<G = Arc<[Collider]>> {
    rig: Articulation<G>,
    member: u64,
    inertia: f64,
}

// 反转时先消耗原转动动能，再由电源支付反向加速，不能用制动热抵扣。
pub(super) fn positive_work(start: f64, end: f64) -> f64 {
    let high = start.max(end);
    let low = start.min(end);
    if high <= 0. {
        0.
    } else if low >= 0. {
        0.5 * (high + low)
    } else {
        0.5 * high * (high / (high - low))
    }
}

impl<G: BodyGeometry> Revolute<G> {
    pub fn new(mount: Mount, link: LinkOf<G>, motor: Motor) -> Result<Self, Error> {
        let (_, inertia) = Self::validate(mount, &link, motor)?;
        let member = link.id;
        let rig = Articulation::new(mount.base_id, vec![Joint { mount, link, motor }])?;
        Ok(Self {
            rig,
            member,
            inertia,
        })
    }

    pub(super) fn validate(
        mount: Mount,
        link: &LinkOf<G>,
        motor: Motor,
    ) -> Result<(DVec3, f64), Error> {
        if !mount.axis.is_normalized()
            || !mount.pivot.is_finite()
            || mount
                .limits
                .is_some_and(|[a, b]| !a.is_finite() || !b.is_finite() || a >= b)
        {
            return Err(Error::Mount);
        }
        if !motor.max_torque.is_finite()
            || motor.max_torque < 0.
            || !motor.loss_w_per_nm2.is_finite()
            || motor.loss_w_per_nm2 <= 0.
        {
            return Err(Error::Motor);
        }
        let m = link.mass;
        let i = m.inertia;
        let local_pivot = link.rest.local(mount.pivot);
        let axis = link.rest.rotation.conjugate() * mount.axis;
        let inertia =
            axis.dot(i * axis) + m.kg * axis.cross(m.center - local_pivot).length_squared();
        if link.id == mount.base_id
            || link.colliders.is_empty()
            || !link.rest.rotation.is_normalized()
            || !local_pivot.is_finite()
            || !super::valid_dynamic_mass(m)
            || !inertia.is_finite()
            || inertia <= 0.
        {
            return Err(Error::Link);
        }
        Ok((local_pivot, inertia))
    }

    pub fn inertia(&self) -> f64 {
        self.inertia
    }

    pub fn step(
        &mut self,
        base: &BodyOf<G>,
        state: State,
        gravity: DVec3,
        input: Drive,
    ) -> Result<Step<G>, Error> {
        let command = Command {
            id: self.member,
            state,
            drive: input,
        };
        let mut step = self.rig.step(base, &[command], gravity)?;
        let axis = step.axes.pop().ok_or(Error::UnsafeStep)?;
        let stop = match (step.contacts.first(), step.limits.first()) {
            (None, None) => None,
            (contact, Some(limit)) if contact.is_none_or(|c| limit.time < c.time) => {
                Some(Stop::Limit { time: limit.time })
            }
            _ => Some(Stop::Contact(step.contacts)),
        };
        Ok(Step {
            state: axis.state,
            member: axis.member,
            motor_impulse: axis.motor_impulse,
            energy: Energy {
                consumed_j: axis.consumed_j,
                loss_j: axis.loss_j,
                braking_j: axis.braking_j,
                impact_j: step.impact_j,
            },
            stop,
            bearing: axis.bearing,
            on_root: step.on_root,
        })
    }
}

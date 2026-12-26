use super::{
    BroadPhase, Constraint, ContactDiagnostic, PENETRATION_M, Shape, contact, pair_contacts,
    safe_interval,
};
use crate::{Body, Collider, DT, Mass, Pose};
use glam::{DQuat, DVec3};
use std::{f64::consts::TAU, sync::Arc};

#[derive(Clone, Copy, Debug)]
pub struct Mount {
    pub base_id: u64,
    pub pivot: DVec3,
    pub axis: DVec3,
    pub limits: Option<[f64; 2]>,
}

pub struct Link {
    pub id: u64,
    pub rest: Pose,
    pub mass: Mass,
    pub colliders: Arc<[Collider]>,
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
pub struct Step {
    pub state: State,
    pub member: Body,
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

pub struct Revolute {
    mount: Mount,
    link: Link,
    motor: Motor,
    local_pivot: DVec3,
    inertia: f64,
    broad: BroadPhase,
    contacts: Vec<Constraint>,
}

struct DriveStep {
    impulse: f64,
    speed: f64,
    energy: Energy,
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

fn projection_roundoff(rest: Pose, root: &Collider, member: &Collider) -> f64 {
    let extent = |s: &Collider| s.min.abs().max(s.max.abs()).max_element();
    let scale = extent(root) + extent(member) + rest.translation.abs().max_element();
    (16. * f64::EPSILON * scale).min(PENETRATION_M)
}

// 进入 CCD 接受带不等于能穿过支面，近切时尤其不能用带内的短力臂结算止动。
// 固定当前分离轴，顶点距平面为 a + b cos θ + c sin θ。首次穿面之前整对都安全。
fn plane_entry(
    pair: &[Body; 2],
    root: &Collider,
    member: &Collider,
    axis: DVec3,
    speed: f64,
    roundoff: f64,
) -> f64 {
    let base = Shape::new(pair[0].pose, root);
    let link = Shape::new(pair[1].pose, member);
    let plane = contact::separation(&base, &link);
    if plane.gap < -roundoff || speed == 0. {
        return 0.;
    }
    let n = plane.normal;
    let h = base.project(n, DVec3::ZERO).1;
    let mut angle = f64::INFINITY;
    contact::vertices(member, |p| {
        let r = pair[1].pose.point(p);
        let parallel = axis.dot(r) * axis.dot(n);
        let a = parallel - h;
        let b = r.dot(n) - parallel;
        let c = speed.signum() * axis.cross(r).dot(n);
        let radius = b.hypot(c);
        if a - radius >= -roundoff {
            return;
        }
        if a + b <= roundoff {
            angle = 0.;
            return;
        }
        let minimum = (-c).atan2(-b).rem_euclid(TAU);
        angle = angle.min((minimum - (a / radius).acos()).max(0.));
    });
    angle / speed.abs()
}

impl Revolute {
    pub fn new(mount: Mount, link: Link, motor: Motor) -> Result<Self, Error> {
        let (local_pivot, inertia) = Self::validate(mount, &link, motor)?;
        Ok(Self {
            mount,
            link,
            motor,
            local_pivot,
            inertia,
            broad: BroadPhase::default(),
            contacts: Vec::new(),
        })
    }

    pub(super) fn validate(mount: Mount, link: &Link, motor: Motor) -> Result<(DVec3, f64), Error> {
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
        let moment_scale = i.x_axis.x.max(i.y_axis.y).max(i.z_axis.z);
        let local_pivot = link.rest.local(mount.pivot);
        let axis = link.rest.rotation.conjugate() * mount.axis;
        let inertia =
            axis.dot(i * axis) + m.kg * axis.cross(m.center - local_pivot).length_squared();
        if link.id == mount.base_id
            || link.colliders.is_empty()
            || !link.rest.rotation.is_normalized()
            || !local_pivot.is_finite()
            || !m.kg.is_finite()
            || m.kg <= 0.
            || !m.center.is_finite()
            || !i.is_finite()
            || !i.abs_diff_eq(i.transpose(), 64. * f64::EPSILON * moment_scale)
            || i.x_axis.x <= 0.
            || i.x_axis.cross(i.y_axis).z <= 0.
            || i.determinant() <= 0.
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

    fn pose(&self, angle: f64) -> Pose {
        let rotation =
            (DQuat::from_axis_angle(self.mount.axis, angle) * self.link.rest.rotation).normalize();
        Pose {
            translation: rotation * -self.local_pivot,
            rotation,
        }
    }

    fn drive(&self, speed: f64, free: f64, input: Drive, held: bool) -> DriveStep {
        let max = self.motor.max_torque * DT;
        let wanted = self.inertia * (input.target_speed - free);
        let trial = |impulse: f64| {
            let next = if impulse == wanted {
                input.target_speed
            } else {
                free + impulse / self.inertia
            };
            let loss_j = self.motor.loss_w_per_nm2 * impulse.powi(2) / DT;
            let start = impulse * speed;
            let end = if held { 0. } else { impulse * next };
            DriveStep {
                impulse,
                speed: next,
                energy: Energy {
                    consumed_j: loss_j + positive_work(start, end),
                    loss_j,
                    braking_j: positive_work(-start, -end),
                    impact_j: 0.,
                },
            }
        };
        let mut high = wanted.clamp(-max, max);
        let request = trial(high);
        if request.energy.consumed_j <= input.available_j {
            return request;
        }
        let mut low = trial(0.);
        // 从零到限矩值，正功和铜耗均单调。只提交预算内的一侧。
        while low.energy.consumed_j < input.available_j {
            let mid = (low.impulse + high) * 0.5;
            if mid == low.impulse || mid == high {
                break;
            }
            let attempt = trial(mid);
            if attempt.energy.consumed_j <= input.available_j {
                low = attempt;
            } else {
                high = mid;
            }
        }
        low
    }

    fn first_contact(
        &mut self,
        base: &Body,
        angle: f64,
        speed: f64,
        end: f64,
    ) -> Result<Option<f64>, Error> {
        // 仅扫掠代理绕轴心外推；动量、承载和对外发布都使用构件真质心。
        let mut root = base.clone();
        root.pose = Pose {
            translation: -self.mount.pivot,
            ..Pose::IDENTITY
        };
        root.linear = DVec3::ZERO;
        let proxy = Body {
            id: self.link.id,
            pose: self.pose(angle),
            linear: DVec3::ZERO,
            angular: self.mount.axis * speed,
            mass: Mass {
                center: self.local_pivot,
                ..self.link.mass
            },
            colliders: self.link.colliders.clone(),
            prescribed: false,
            sleeping: false,
            gravity: DVec3::ZERO,
        };
        let mut pair = [root, proxy];
        let mut time = 0.;
        // 同根刚接几何不变，一整圈后不会出现新的首次碰撞。
        let end = if speed == 0. {
            0.
        } else {
            end.min(TAU / speed.abs())
        };
        loop {
            pair[1].pose = self.pose(angle + speed * time);
            let left = end - time;
            let mut next = end;
            self.contacts.clear();
            self.broad.for_each_contact_pair(&pair, left, |p, a, b| {
                let root = &a.colliders()[p.ca];
                let member = &b.colliders()[p.cb];
                let axis = self.mount.axis;
                let rest = self.link.rest;
                let roundoff = projection_roundoff(rest, root, member);
                // 绕固定轴转动不改变轴向投影，齐平的端面在整个时窗都不会互相穿入。
                let (lo, hi) = Shape::new(Pose::IDENTITY, root).project(axis, rest.translation);
                let (x, y) = Shape::new(rest, member).project(axis, rest.translation);
                if (hi - x).min(y - lo) <= roundoff {
                    return;
                }
                let start = self.contacts.len();
                pair_contacts(&pair, p, a, b, None, &mut self.contacts);
                if self.contacts.len() > start {
                    let entry = plane_entry(&pair, root, member, axis, speed, roundoff);
                    if entry > 0. {
                        self.contacts.truncate(start);
                        next = next.min(time + entry);
                        return;
                    }
                }
                if left > 0. {
                    let safe = safe_interval(&pair[0], root, &pair[1], member, left);
                    if safe < left {
                        next = next.min(time + safe);
                    }
                }
            });
            contact::merge_supports(
                &mut self.contacts,
                &pair,
                |i| self.broad.local(i).surface(),
                None,
            );
            if self.contacts.iter().any(|c| c.depth > PENETRATION_M) {
                return Err(Error::Interference);
            }
            self.contacts
                .retain(|c| speed * c.point.cross(c.normal).dot(self.mount.axis) < 0.);
            if !self.contacts.is_empty() {
                return Ok(Some(time));
            }
            if time >= end {
                return Ok(None);
            }
            if next <= time {
                return Err(Error::UnsafeStep);
            }
            time = next;
        }
    }

    fn impact(
        &self,
        base: &Body,
        time: f64,
        speed: f64,
        bearing: &mut Load,
    ) -> Result<Stop, Error> {
        // 单自由度非弹性止动后切速也为零；在闭合行中取非负最小范数法向解。
        let arm = |c: &Constraint| c.point.cross(c.normal).dot(self.mount.axis);
        let scale =
            -self.inertia * speed / self.contacts.iter().map(|c| arm(c).powi(2)).sum::<f64>();
        let mut rows = Vec::with_capacity(self.contacts.len());
        let q = base.pose.rotation;
        for c in &self.contacts {
            let normal = q * c.normal;
            let normal_impulse = arm(c) * scale;
            let point = base.pose.point(self.mount.pivot + c.point) + base.linear * time;
            if !normal_impulse.is_finite() || !point.is_finite() {
                return Err(Error::UnsafeStep);
            }
            let impulse = normal * normal_impulse;
            bearing.linear += impulse;
            bearing.angular += (q * c.point).cross(impulse);
            rows.push(ContactDiagnostic {
                first: base.id,
                second: self.link.id,
                time,
                point,
                normal,
                penetration: c.depth,
                normal_impulse,
                friction_impulse: DVec3::ZERO,
            });
        }
        Ok(Stop::Contact(rows))
    }

    fn momentum(&self, pose: Pose, speed: f64) -> Load {
        let w = self.mount.axis * speed;
        let r = pose.point(self.link.mass.center);
        let linear = self.link.mass.kg * w.cross(r);
        let spin = pose.rotation * (self.link.mass.inertia * (pose.rotation.conjugate() * w));
        Load {
            linear,
            angular: spin + r.cross(linear),
        }
    }

    pub fn step(
        &mut self,
        base: &Body,
        state: State,
        gravity: DVec3,
        input: Drive,
    ) -> Result<Step, Error> {
        if base.id != self.mount.base_id
            || !base.prescribed
            || base.angular != DVec3::ZERO
            || !base.pose.rotation.is_normalized()
            || !base.pose.translation.is_finite()
            || !base.linear.is_finite()
        {
            return Err(Error::Base);
        }
        if !state.angle.is_finite()
            || !state.speed.is_finite()
            || !gravity.is_finite()
            || self
                .mount
                .limits
                .is_some_and(|[a, b]| !(a..=b).contains(&state.angle))
            || !input.target_speed.is_finite()
            || !input.available_j.is_finite()
            || input.available_j < 0.
        {
            return Err(Error::Input);
        }
        let q = base.pose.rotation;
        let start = self.pose(state.angle);
        let jg = (q.conjugate() * gravity) * (self.link.mass.kg * DT);
        let hg = start.point(self.link.mass.center).cross(jg);
        let free = state.speed + hg.dot(self.mount.axis) / self.inertia;
        let kinetic = |w: f64| 0.5 * self.inertia * w.powi(2);
        if !kinetic(state.speed).is_finite() || !kinetic(free).is_finite() {
            return Err(Error::Input);
        }
        let mut drive = self.drive(state.speed, free, input, false);
        let speed = drive.speed;
        let kinetic_j = kinetic(speed);
        if !kinetic_j.is_finite() {
            return Err(Error::Input);
        }
        let limit = self.mount.limits.and_then(|[low, high]| {
            let angle = if speed > 0. { high } else { low };
            let time = (angle - state.angle) / speed;
            (speed != 0. && time <= DT).then_some((time, angle))
        });
        let hit = self.first_contact(base, state.angle, speed, limit.map_or(DT, |(t, _)| t))?;
        let stopped = hit.is_some() || limit.is_some();
        let held = stopped && state.speed == 0. && hit.or(limit.map(|p| p.0)) == Some(0.);
        if held {
            drive = self.drive(state.speed, free, input, true);
        } else if stopped {
            drive.energy.impact_j = kinetic_j;
        }
        let angle = match (hit, limit) {
            (Some(t), _) => state.angle + speed * t,
            (_, Some((_, bound))) => bound,
            _ => state.angle + speed * DT,
        };
        let next = State {
            angle,
            speed: if stopped { 0. } else { speed },
        };
        let end = self.pose(angle);
        let before = self.momentum(start, state.speed);
        let after = self.momentum(end, next.speed);
        // 同根内碰的直接作用与轴上反馈配对。轴载荷关于轴心，合计关于平移基座原点。
        let mut bearing = Load {
            linear: q * (jg + before.linear - after.linear),
            angular: q * (hg + before.angular - after.angular),
        };
        let on_root = Load {
            linear: bearing.linear,
            angular: bearing.angular + (q * self.mount.pivot).cross(bearing.linear),
        };
        let stop = match (hit, limit) {
            (Some(t), _) => Some(self.impact(base, t, drive.speed, &mut bearing)?),
            (_, Some((time, _))) => Some(Stop::Limit { time }),
            _ => None,
        };
        let member = Body {
            id: self.link.id,
            pose: Pose {
                translation: base.pose.point(self.mount.pivot + end.translation) + base.linear * DT,
                rotation: (q * end.rotation).normalize(),
            },
            mass: self.link.mass,
            colliders: self.link.colliders.clone(),
            linear: base.linear + q * (after.linear / self.link.mass.kg),
            angular: q * (self.mount.axis * next.speed),
            prescribed: false,
            sleeping: false,
            gravity,
        };
        if !bearing.is_finite()
            || !on_root.is_finite()
            || !member.pose.translation.is_finite()
            || !member.linear.is_finite()
            || !drive.energy.braking_j.is_finite()
        {
            return Err(Error::UnsafeStep);
        }
        Ok(Step {
            state: next,
            member,
            motor_impulse: drive.impulse,
            energy: drive.energy,
            stop,
            bearing,
            on_root,
        })
    }
}

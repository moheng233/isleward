use glam::{DMat3, DVec3};

use crate::{Body, Collider, Pose};

mod collision;
#[cfg(test)]
mod tests;

use collision::{Contact, contact};

pub const RADIUS: f64 = 0.3;
pub const HEIGHT: f64 = 1.8;
pub const EYE_HEIGHT: f64 = 1.62;
pub const STEP_HEIGHT: f64 = 0.375;
pub const WALK_SPEED: f64 = 4.0;
pub const RUN_SPEED: f64 = 7.0;
const JUMP_SPEED: f64 = 7.0;
const WALKABLE: f64 = 0.6427876096865394;
const SKIN: f64 = 1.0e-6;
const CONTACT_MARGIN: f64 = 1.0e-5;
const SUPPORT_GAP: f64 = 5.0e-2;
const SUPPORT_SEPARATION_SPEED: f64 = 0.75;
const MAX_TRAVEL: f64 = 0.02;
const MAX_DT: f64 = 1.0 / 120.0;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Control {
    pub direction: DVec3,
    pub run: bool,
    pub jump: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Support {
    pub body: u64,
    pub point: DVec3,
    pub normal: DVec3,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Stride {
    Idle,
    Walking,
    Crossing { body: u64, local: DVec3 },
}

pub(crate) struct Landing {
    body: usize,
    hit: Contact,
    impulse: f64,
}

impl Landing {
    pub(crate) fn solve(&mut self, player: &mut Character, bodies: &mut [Body]) -> f64 {
        let body = &mut bodies[self.body];
        let Contact { point, normal, .. } = self.hit;
        let inverse = effective_inverse_mass(body, point, normal, player.mass);
        let closing = (player.velocity - body.velocity_at(point)).dot(normal);
        let next = (self.impulse - closing / inverse).max(0.);
        let change = next - self.impulse;
        self.impulse = next;
        if change != 0. {
            player.apply_impulse(body, point, normal * change);
        }
        change.abs() * inverse
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Character {
    pub feet: DVec3,
    pub velocity: DVec3,
    pub support: Option<Support>,
    pub mass: f64,
    pub max_force: f64,
    support_load: f64,
    stride: Stride,
    takeoff_velocity: DVec3,
}

impl Character {
    pub fn new(feet: DVec3) -> Self {
        Self {
            feet,
            velocity: DVec3::ZERO,
            support: None,
            mass: 80.0,
            max_force: 3200.0,
            support_load: 0.0,
            stride: Stride::Idle,
            takeoff_velocity: DVec3::ZERO,
        }
    }

    pub fn eye(&self) -> DVec3 {
        self.feet + DVec3::Z * EYE_HEIGHT
    }

    pub fn overlaps(&self, pose: Pose, collider: &Collider) -> bool {
        contact(self.feet, pose, collider, 0.0).is_some_and(|hit| hit.depth > 1.0e-9)
    }

    pub fn step(
        &mut self,
        bodies: &mut [Body],
        control: Control,
        gravity: DVec3,
        dt: f64,
    ) -> Result<(), String> {
        self.validate()?;
        if !dt.is_finite() || dt < 0.0 || !gravity.is_finite() || !control.direction.is_finite() {
            return Err("invalid character step input".into());
        }
        if gravity.x.abs() > 1.0e-9 || gravity.y.abs() > 1.0e-9 || gravity.z > 0.0 {
            return Err("upright character requires gravity along -Z or zero".into());
        }
        if dt == 0.0 {
            return Ok(());
        }
        self.validate_support(bodies);
        let grounded = self.support.is_some() && self.support_load > 1.0e-8;
        let mut direction = DVec3::new(control.direction.x, control.direction.y, 0.0);
        direction = direction.clamp_length_max(1.0);
        self.drive(bodies, direction, control.run, grounded, dt);
        if control.jump && grounded {
            let support = self.support.unwrap();
            let index = bodies
                .iter()
                .position(|body| body.id == support.body)
                .unwrap();
            let point = bodies[index].pose.point(support.point);
            let relative = (self.velocity - bodies[index].velocity_at(point)).z;
            let impulse = (JUMP_SPEED - relative).max(0.0)
                / effective_inverse_mass(&bodies[index], point, DVec3::Z, self.mass);
            self.apply_impulse(&mut bodies[index], point, DVec3::Z * impulse);
            self.support = None;
            self.support_load = 0.0;
        }
        self.stride = if direction.length_squared() <= 1e-12 {
            Stride::Idle
        } else if grounded && !control.jump {
            Stride::Walking
        } else if matches!(self.stride, Stride::Crossing { .. }) {
            self.stride
        } else {
            Stride::Idle
        };
        let mut max_speed = 0_f64;
        for body in bodies.iter() {
            let spin = if body.angular == DVec3::ZERO {
                0.
            } else {
                let reach = body
                    .colliders
                    .iter()
                    .map(|c| {
                        (c.min - body.mass.center)
                            .abs()
                            .max((c.max - body.mass.center).abs())
                            .length()
                    })
                    .fold(0., f64::max);
                reach * body.angular.length()
            };
            let relative = self.velocity + gravity * dt - body.linear_after_gravity(dt);
            max_speed = max_speed.max(relative.length() + spin);
        }
        let count = ((dt / MAX_DT).max(dt * max_speed / MAX_TRAVEL).ceil() as usize).max(1);
        if count > 32768 {
            return Err("character sweep exceeds 32768 substeps".into());
        }
        let h = dt / count as f64;
        let mut loaded = None;
        let mut load = 0.0;
        // 与刚体共用整刻重力冲量，改变扫掠密度不能让共同下落的两者分离。
        self.velocity += gravity * dt;
        for i in 0..count {
            let t = (i + 1) as f64 * h;
            let original = self.feet;
            self.feet = original + self.velocity * h;
            if self.stride != Stride::Idle {
                self.try_step(original, bodies, t, h, dt);
            }
            let (support, impulse) = self.resolve(bodies, t, dt);
            if support.is_some() && impulse > 1.0e-8 {
                loaded = support;
                load += impulse;
            }
        }
        self.support = loaded;
        self.support_load = load;
        Ok(())
    }

    pub fn finish(&mut self, bodies: &mut [Body]) -> Result<(), String> {
        self.validate()?;
        // 台阶本身可能刚被地面托住；用实际末态复核预测时尚未碰到的台沿。
        if self.stride != Stride::Idle {
            self.try_step(self.feet, bodies, 0., 0., 0.);
        }
        let mut contacts = Vec::new();
        for _ in 0..8 {
            contacts.clear();
            let mut corrected = false;
            for (index, body) in bodies.iter().enumerate() {
                for shape in body.colliders.iter() {
                    let Some(hit) = contact(self.feet, body.pose, shape, CONTACT_MARGIN) else {
                        continue;
                    };
                    if hit.depth > 0. {
                        self.feet += hit.normal * (hit.depth + SKIN);
                        corrected = true;
                    }
                    contacts.push(Landing {
                        body: index,
                        hit,
                        impulse: 0.,
                    });
                }
            }
            if !corrected {
                break;
            }
        }
        if contacts.iter().any(|c| {
            (self.velocity - bodies[c.body].velocity_at(c.hit.point)).dot(c.hit.normal) < -1e-10
        }) {
            // 脚下的自由平台也可能在承载；只结算速度约束，不再积分或重复施加重力。
            crate::solver::settle_character(bodies, self, &mut contacts);
            for c in contacts {
                if c.impulse > 1e-8 && c.hit.normal.z >= WALKABLE {
                    let body = &bodies[c.body];
                    self.support = Some(Support {
                        body: body.id,
                        point: body.pose.local(c.hit.point),
                        normal: body.pose.rotation.conjugate() * c.hit.normal,
                    });
                    self.support_load += c.impulse;
                }
            }
        }
        self.validate_support(bodies);
        Ok(())
    }

    fn validate(&self) -> Result<(), String> {
        if !self.feet.is_finite()
            || !self.velocity.is_finite()
            || !self.mass.is_finite()
            || self.mass <= 0.0
            || !self.max_force.is_finite()
            || self.max_force < 0.0
        {
            return Err("invalid character state".into());
        }
        Ok(())
    }

    fn validate_support(&mut self, bodies: &[Body]) {
        let valid = self.support.is_some_and(|support| {
            bodies
                .iter()
                .find(|body| body.id == support.body)
                .is_some_and(|body| {
                    body.colliders.iter().any(|collider| {
                        contact(self.feet, body.pose, collider, SUPPORT_GAP).is_some_and(|hit| {
                            hit.normal.z >= WALKABLE
                                && (self.velocity - body.velocity_at(hit.point)).dot(hit.normal)
                                    <= SUPPORT_SEPARATION_SPEED
                        })
                    })
                })
        });
        if !valid {
            self.support = None;
            self.support_load = 0.0;
        }
        // 抬脚后腿部暂时离开台沿，保留本次跨步目标而非承载或起跳资格。
        if let Stride::Crossing { body, local } = self.stride
            && !valid
            && let Some(target) = bodies.iter().find(|b| b.id == body)
        {
            let point = target.pose.point(local);
            let delta = point - self.feet;
            let relative = self.velocity - target.velocity_at(point);
            if delta.z.abs() <= STEP_HEIGHT
                && delta.truncate().length_squared() <= RADIUS * RADIUS
                && delta.truncate().dot(relative.truncate()) > 0.
            {
                return;
            }
        }
        self.stride = Stride::Idle;
    }

    fn drive(&mut self, bodies: &mut [Body], direction: DVec3, run: bool, grounded: bool, dt: f64) {
        let speed = if run { RUN_SPEED } else { WALK_SPEED };
        if grounded {
            let support = self.support.unwrap();
            let index = bodies
                .iter()
                .position(|body| body.id == support.body)
                .unwrap();
            let body = &mut bodies[index];
            let normal = body.pose.rotation * support.normal;
            let point = body.pose.point(support.point);
            let surface = body.velocity_at(point);
            self.takeoff_velocity = surface;
            let relative = self.velocity - surface;
            let desired = (direction - normal * direction.dot(normal)).normalize_or_zero()
                * direction.length()
                * speed;
            let tangent = relative - normal * relative.dot(normal);
            let change = desired - tangent;
            if change.length_squared() <= 1.0e-18 {
                return;
            }
            let axis = change.normalize();
            let impulse = (change.length() / effective_inverse_mass(body, point, axis, self.mass))
                .min(self.max_force * dt);
            self.apply_impulse(body, point, axis * impulse);
        } else if direction.length_squared() > 1.0e-12 {
            let horizontal = (self.velocity - self.takeoff_velocity).with_z(0.);
            let desired = direction * speed;
            let change =
                (desired - horizontal).clamp_length_max(self.max_force / self.mass * dt * 0.1);
            self.velocity += change;
        }
    }

    fn apply_impulse(&mut self, body: &mut Body, point: DVec3, impulse: DVec3) {
        self.velocity += impulse / self.mass;
        if inverse_mass(body) == 0.0 {
            return;
        }
        let arm = point - body.center();
        body.linear -= impulse * inverse_mass(body);
        body.angular -= inverse_inertia(body) * arm.cross(impulse);
        body.sleeping = false;
    }

    fn resolve(&mut self, bodies: &mut [Body], t: f64, dt: f64) -> (Option<Support>, f64) {
        let mut support = None;
        let mut total = 0.0;
        for _ in 0..8 {
            let mut deepest = 0.0_f64;
            for body in bodies.iter_mut() {
                let pose = body.project(body.linear_after_gravity(dt), t);
                for ci in 0..body.colliders.len() {
                    let Some(hit) = contact(self.feet, pose, &body.colliders[ci], CONTACT_MARGIN)
                    else {
                        continue;
                    };
                    let surface = predicted_velocity(body, pose, hit.point, dt);
                    let normal = hit.normal;
                    if hit.depth > 0.0 {
                        self.feet += normal * (hit.depth + SKIN);
                        deepest = deepest.max(hit.depth);
                    }
                    let closing = (self.velocity - surface).dot(normal);
                    if closing >= -1.0e-10 {
                        continue;
                    }
                    let impulse = -closing
                        / effective_inverse_mass_at(body, pose, hit.point, normal, self.mass);
                    let local_point = pose.local(hit.point);
                    self.apply_impulse(body, body.pose.point(local_point), normal * impulse);
                    if normal.z >= WALKABLE {
                        support = Some(Support {
                            body: body.id,
                            point: local_point,
                            normal: pose.rotation.conjugate() * normal,
                        });
                        total += impulse;
                    }
                }
            }
            if deepest <= SKIN {
                break;
            }
        }
        (support, total)
    }

    fn try_step(&mut self, original: DVec3, bodies: &[Body], t: f64, h: f64, dt: f64) {
        for body in bodies {
            if matches!(self.stride, Stride::Crossing { body: id, .. } if id != body.id) {
                continue;
            }
            let pose = body.project(body.linear_after_gravity(dt), t);
            for collider in body.colliders.iter() {
                let Some(hit) = contact(self.feet, pose, collider, CONTACT_MARGIN) else {
                    continue;
                };
                let velocity = predicted_velocity(body, pose, hit.point, dt);
                if (self.stride == Stride::Walking && hit.normal.z >= WALKABLE)
                    || hit.normal.z < -SKIN
                    || (self.velocity - velocity)
                        .truncate()
                        .dot(hit.normal.truncate())
                        >= -1e-9
                {
                    continue;
                }
                let top = collider
                    .hull
                    .as_ref()
                    .map(|hull| hull.vertices.iter())
                    .map(|vertices| {
                        vertices
                            .map(|point| pose.point(*point).z)
                            .fold(f64::NEG_INFINITY, f64::max)
                    })
                    .unwrap_or_else(|| {
                        [
                            DVec3::new(collider.min.x, collider.min.y, collider.min.z),
                            DVec3::new(collider.min.x, collider.min.y, collider.max.z),
                            DVec3::new(collider.min.x, collider.max.y, collider.min.z),
                            DVec3::new(collider.min.x, collider.max.y, collider.max.z),
                            DVec3::new(collider.max.x, collider.min.y, collider.min.z),
                            DVec3::new(collider.max.x, collider.min.y, collider.max.z),
                            DVec3::new(collider.max.x, collider.max.y, collider.min.z),
                            DVec3::new(collider.max.x, collider.max.y, collider.max.z),
                        ]
                        .iter()
                        .map(|point| pose.point(*point).z)
                        .fold(f64::NEG_INFINITY, f64::max)
                    });
                let rise = top - velocity.z * h - original.z;
                if !(SKIN..=STEP_HEIGHT + SKIN).contains(&rise) {
                    continue;
                }
                let edge = hit.point.with_z(top);
                if let Stride::Crossing { local, .. } = self.stride {
                    let delta = pose.point(local) - edge;
                    if delta.z.abs() > CONTACT_MARGIN || delta.truncate().length() > RADIUS {
                        continue;
                    }
                }
                let raised = original + DVec3::Z * (rise + SKIN);
                let across = self.feet.with_z(top + SKIN);
                if path_clear(original, raised, bodies, t - h, dt)
                    && path_clear(raised, across, bodies, t, dt)
                {
                    self.feet = across;
                    self.velocity.z = velocity.z;
                    self.stride = Stride::Crossing {
                        body: body.id,
                        local: pose.local(edge),
                    };
                    return;
                }
            }
        }
    }
}

fn clear(feet: DVec3, bodies: &[Body], t: f64, dt: f64) -> bool {
    bodies.iter().all(|body| {
        let pose = body.project(body.linear_after_gravity(dt), t);
        body.colliders
            .iter()
            .all(|collider| contact(feet, pose, collider, 0.0).is_none_or(|hit| hit.depth <= SKIN))
    })
}

fn path_clear(a: DVec3, b: DVec3, bodies: &[Body], t: f64, dt: f64) -> bool {
    let n = ((b - a).length() / MAX_TRAVEL).ceil().max(1.0) as usize;
    (1..=n).all(|i| clear(a.lerp(b, i as f64 / n as f64), bodies, t, dt))
}

fn predicted_velocity(body: &Body, pose: Pose, point: DVec3, dt: f64) -> DVec3 {
    body.linear_after_gravity(dt) + body.angular.cross(point - pose.point(body.mass.center))
}

fn inverse_mass(body: &Body) -> f64 {
    if body.prescribed || body.mass.kg <= 0.0 {
        0.0
    } else {
        body.mass.kg.recip()
    }
}

fn inverse_inertia_at(body: &Body, pose: Pose) -> DMat3 {
    if inverse_mass(body) == 0.0 || body.mass.inertia.determinant().abs() <= 1.0e-18 {
        return DMat3::ZERO;
    }
    let rotation = DMat3::from_quat(pose.rotation);
    rotation * body.mass.inertia.inverse() * rotation.transpose()
}

fn inverse_inertia(body: &Body) -> DMat3 {
    inverse_inertia_at(body, body.pose)
}

fn effective_inverse_mass(body: &Body, point: DVec3, normal: DVec3, mass: f64) -> f64 {
    effective_inverse_mass_at(body, body.pose, point, normal, mass)
}

fn effective_inverse_mass_at(
    body: &Body,
    pose: Pose,
    point: DVec3,
    normal: DVec3,
    mass: f64,
) -> f64 {
    let arm = point - pose.point(body.mass.center);
    mass.recip()
        + inverse_mass(body)
        + arm
            .cross(normal)
            .dot(inverse_inertia_at(body, pose) * arm.cross(normal))
}

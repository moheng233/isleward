use glam::{DMat3, DVec3};

#[cfg(test)]
use crate::Body;
use crate::{
    BodyGeometry, BodyOf, Collider, Pose,
    broad_phase::{Aabb, BroadPhase},
    geometry::boundary::Raw,
    solver::articulation::PointResponse,
};

mod bearing;
mod collision;
#[cfg(test)]
mod departure_tests;
#[cfg(test)]
mod launch_tests;
mod sweep;
#[cfg(test)]
mod tests;
mod workshop;

use collision::{Contact, contact, surface_contact};
use sweep::{Sweep, capsule};
pub use workshop::{Walk, WorkshopControl};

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
const OVERLAP_M: f64 = 1.0e-9;
const LATERAL_GRAVITY_MPS2: f64 = 1.0e-9;
const SUPPORT_IMPULSE_NS: f64 = 1.0e-8;
const CLOSING_MPS: f64 = 1.0e-10;
const LANDING_ITERATIONS: usize = 8;
const DRIVE_DELTA_MPS_SQ: f64 = 1.0e-18;
const DIRECTION_LENGTH_SQ: f64 = 1.0e-12;
const STEP_DOWN_NORMAL_Z: f64 = -1.0e-6;
const STEP_APPROACH_MPS: f64 = 1.0e-9;
const STEP_EDGE_M: f64 = 1.0e-5;
const INERTIA_DET_MIN: f64 = 1.0e-18;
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

#[derive(Clone, Copy)]
pub struct Drive {
    control: Control,
    dt: f64,
    jump_speed: f64,
    air_force_fraction: f64,
    late_jump: bool,
}

impl Drive {
    pub fn new(control: Control, dt: f64) -> Self {
        Self {
            control,
            dt,
            jump_speed: JUMP_SPEED,
            air_force_fraction: 0.1,
            late_jump: false,
        }
    }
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

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StridePressure {
    path: [DVec3; 2],
    normal: DVec3,
}

struct StrideLoad {
    body: usize,
    point: DVec3,
    normal: DVec3,
    closing: f64,
    impulse: f64,
}

struct Landing {
    body: usize,
    hit: Contact,
    impulse: f64,
}

impl Landing {
    fn solve(&mut self, player: &mut Character, bodies: &mut [BodyOf<impl BodyGeometry>]) -> f64 {
        let body = &mut bodies[self.body];
        let Contact { point, normal, .. } = self.hit;
        let inverse = effective_inverse_mass(body, point, normal, player.mass);
        let closing = (player.velocity - body.velocity_at(point)).dot(normal);
        let next = (self.impulse - closing / inverse).max(0.);
        let change = next - self.impulse;
        let delta = change.abs() * inverse;
        if delta <= CLOSING_MPS {
            return 0.;
        }
        self.impulse = next;
        player.apply_impulse(body, point, normal * change);
        delta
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
    flight: Option<workshop::Flight>,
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
            flight: None,
        }
    }

    pub fn eye(&self) -> DVec3 {
        self.feet + DVec3::Z * EYE_HEIGHT
    }

    pub fn overlaps(&self, pose: Pose, collider: &Collider) -> bool {
        contact(self.feet, pose, collider, 0.0).is_some_and(|hit| hit.depth > OVERLAP_M)
    }

    pub fn bounds_in(&self, pose: Pose) -> Aabb {
        capsule(self.feet, pose, 0.)
    }

    pub fn step(
        &mut self,
        bodies: &mut [BodyOf<impl BodyGeometry>],
        control: Control,
        gravity: DVec3,
        dt: f64,
    ) -> Result<(), String> {
        self.step_indexed(&mut BroadPhase::default(), bodies, control, gravity, dt)
    }

    pub fn step_indexed(
        &mut self,
        broad: &mut BroadPhase,
        bodies: &mut [BodyOf<impl BodyGeometry>],
        control: Control,
        gravity: DVec3,
        dt: f64,
    ) -> Result<(), String> {
        self.move_indexed(
            broad,
            bodies,
            Drive::new(control, dt),
            gravity,
            |_, _, _, _| Ok(None),
        )
        .map(|_| ())
    }

    pub fn move_indexed<G: BodyGeometry>(
        &mut self,
        broad: &mut BroadPhase,
        bodies: &mut [BodyOf<G>],
        drive: Drive,
        gravity: DVec3,
        response: impl FnOnce(&[BodyOf<G>], u64, DVec3, DVec3) -> Result<Option<PointResponse>, String>,
    ) -> Result<Walk, String> {
        let Drive { control, dt, .. } = drive;
        self.validate()?;
        if !dt.is_finite() || dt < 0.0 || !gravity.is_finite() || !control.direction.is_finite() {
            return Err("invalid character step input".into());
        }
        if gravity.x.abs() > LATERAL_GRAVITY_MPS2
            || gravity.y.abs() > LATERAL_GRAVITY_MPS2
            || gravity.z > 0.0
        {
            return Err("upright character requires gravity along -Z or zero".into());
        }
        if dt == 0.0 {
            return Ok(Walk::Other);
        }
        broad.predict(bodies, dt);
        if self.flight.take().is_some() {
            self.velocity = self.landing_velocity(broad, bodies);
            self.takeoff_velocity = self.velocity;
        }
        self.validate_support(broad, bodies);
        let base = self.support;
        let grounded = self.support.is_some() && self.support_load > SUPPORT_IMPULSE_NS;
        let mut direction = DVec3::new(control.direction.x, control.direction.y, 0.0);
        direction = direction.clamp_length_max(1.0);
        self.drive(bodies, direction, drive, grounded, dt);
        let mut result = if control.jump && grounded {
            let support = self.support.unwrap();
            let index = bodies
                .iter()
                .position(|body| body.id == support.body)
                .unwrap();
            let point = bodies[index].pose.point(support.point);
            // 机构在本刻稍后才投影，当前支点响应已计入横蹬和同船其他增量。
            let support = match response(bodies, support.body, point, DVec3::Z)? {
                Some(value) => value,
                None => PointResponse {
                    speed: self.takeoff_velocity.z,
                    inverse_mass: bearing::reaction(broad, bodies, index, point)?.inverse_mass(),
                },
            };
            if !support.speed.is_finite()
                || !support.inverse_mass.is_finite()
                || support.inverse_mass < 0.
            {
                return Err("invalid jump support response".into());
            }
            let relative = self.velocity.z - support.speed;
            let impulse =
                (drive.jump_speed - relative).max(0.) / (self.mass.recip() + support.inverse_mass);
            if impulse > 0. {
                self.apply_impulse(&mut bodies[index], point, DVec3::Z * impulse);
            }
            self.support = None;
            self.support_load = 0.0;
            Walk::Jumped
        } else if control.jump && drive.late_jump && self.support.is_none() {
            // 离开边缘后只补偿玩家跳速，不能再给原平台施加反冲。
            self.velocity.z = self
                .velocity
                .z
                .max(self.takeoff_velocity.z + drive.jump_speed);
            Walk::Jumped
        } else if grounded
            && (self.velocity - self.takeoff_velocity).dot(direction) > STEP_APPROACH_MPS
        {
            Walk::Striding {
                body: self.support.unwrap().body,
                free_velocity: self.velocity + gravity * dt,
                pressure: None,
            }
        } else {
            Walk::Other
        };
        self.stride = if direction.length_squared() <= DIRECTION_LENGTH_SQ {
            Stride::Idle
        } else if grounded && !control.jump {
            Stride::Walking
        } else if matches!(self.stride, Stride::Crossing { .. }) {
            self.stride
        } else {
            Stride::Idle
        };
        let mut load = if grounded && !control.jump && self.stride == Stride::Idle && gravity.z < 0.
        {
            self.standing_load(broad, bodies, gravity * dt)?
        } else {
            0.
        };
        let mut loaded = self.support.filter(|_| load > SUPPORT_IMPULSE_NS);
        let mut max_speed = 0_f64;
        for (i, body) in bodies.iter().enumerate() {
            if base.is_some_and(|s| s.body == body.id) {
                broad.repredict(i, body, dt);
            }
            let spin = if body.angular == DVec3::ZERO {
                0.
            } else {
                broad.orbital_radius(i, body.mass.center) * body.angular.length()
            };
            let relative = self.velocity + gravity * dt - body.linear_after_gravity(dt);
            max_speed = max_speed.max(relative.length() + spin);
        }
        let count = ((dt / MAX_DT).max(dt * max_speed / MAX_TRAVEL).ceil() as usize).max(1);
        if count > 32768 {
            return Err("character sweep exceeds 32768 substeps".into());
        }
        let h = dt / count as f64;
        let mut sweep = Sweep::new(broad, dt);
        // 与刚体共用整刻重力冲量，改变扫掠密度不能让共同下落的两者分离。
        self.velocity += gravity * dt;
        for i in 0..count {
            let t = (i + 1) as f64 * h;
            let original = self.feet;
            self.feet = original + self.velocity * h;
            if self.stride != Stride::Idle {
                self.try_step(&mut sweep, original, bodies, t, h);
            }
            let (support, impulse, reaction) = self.resolve(&mut sweep, bodies, t);
            // 整刻重力可能在走出边缘前就被原脚面抵消；其他碰撞仍须通过离台速度复核。
            if loaded.is_none()
                && let Walk::Striding {
                    free_velocity,
                    pressure,
                    ..
                } = &mut result
                && let Some(reaction) = reaction
                && let Some(base) = base
            {
                let body = &bodies[reaction.body];
                let falling = gravity * dt - (body.linear_after_gravity(dt) - body.linear);
                let fraction = (-falling.dot(reaction.normal) / reaction.closing).clamp(0., 1.);
                *free_velocity += reaction.normal * (reaction.impulse * fraction / self.mass);
                *pressure = Some(StridePressure {
                    path: [base.point, reaction.point],
                    normal: base.normal,
                });
            }
            if support.is_some() && impulse > SUPPORT_IMPULSE_NS {
                loaded = support;
                load += impulse;
            }
        }
        self.support = loaded;
        self.support_load = load;
        Ok(result)
    }

    pub fn finish(&mut self, bodies: &mut [BodyOf<impl BodyGeometry>]) -> Result<(), String> {
        self.finish_indexed(&mut BroadPhase::default(), bodies)
    }

    pub fn finish_indexed(
        &mut self,
        broad: &mut BroadPhase,
        bodies: &mut [BodyOf<impl BodyGeometry>],
    ) -> Result<(), String> {
        self.validate()?;
        broad.sync(bodies, 0.);
        let mut sweep = Sweep::new(broad, 0.);
        // 台阶本身可能刚被地面托住；用实际末态复核预测时尚未碰到的台沿。
        if self.stride != Stride::Idle {
            self.try_step(&mut sweep, self.feet, bodies, 0., 0.);
        }
        let mut contacts = Vec::new();
        for _ in 0..8 {
            contacts.clear();
            let depth = sweep.contacts(self, bodies, None, |_, index, _, _, hit| {
                contacts.push(Landing {
                    body: index,
                    hit,
                    impulse: 0.,
                });
            });
            if depth == 0. {
                break;
            }
        }
        for _ in 0..LANDING_ITERATIONS {
            let mut delta = 0_f64;
            for c in &mut contacts {
                delta = delta.max(c.solve(self, bodies));
            }
            if delta <= CLOSING_MPS {
                break;
            }
        }
        for c in contacts {
            if c.impulse > SUPPORT_IMPULSE_NS && c.hit.normal.z >= WALKABLE {
                let body = &bodies[c.body];
                self.support = Some(Support {
                    body: body.id,
                    point: body.pose.local(c.hit.point),
                    normal: body.pose.rotation.conjugate() * c.hit.normal,
                });
                self.support_load += c.impulse;
            }
        }
        self.validate_support(broad, bodies);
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

    fn validate_support(&mut self, broad: &BroadPhase, bodies: &[BodyOf<impl BodyGeometry>]) {
        self.support = self.support.and_then(|support| {
            let i = bodies.iter().position(|body| body.id == support.body)?;
            collision::support_contact(
                self.feet,
                self.velocity,
                &bodies[i],
                broad.local(i),
                support,
            )
        });
        let valid = self.support.is_some();
        if !valid {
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

    fn drive(
        &mut self,
        bodies: &mut [BodyOf<impl BodyGeometry>],
        direction: DVec3,
        drive: Drive,
        grounded: bool,
        dt: f64,
    ) {
        let speed = if drive.control.run {
            RUN_SPEED
        } else {
            WALK_SPEED
        };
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
            if change.length_squared() <= DRIVE_DELTA_MPS_SQ {
                return;
            }
            let axis = change.normalize();
            let impulse = (change.length() / effective_inverse_mass(body, point, axis, self.mass))
                .min(self.max_force * dt);
            self.apply_impulse(body, point, axis * impulse);
        } else if direction.length_squared() > DIRECTION_LENGTH_SQ {
            let horizontal = (self.velocity - self.takeoff_velocity).with_z(0.);
            let desired = direction * speed;
            let change = (desired - horizontal)
                .clamp_length_max(self.max_force / self.mass * dt * drive.air_force_fraction);
            self.velocity += change;
        }
    }

    fn apply_impulse<G>(&mut self, body: &mut BodyOf<G>, point: DVec3, impulse: DVec3) {
        self.velocity += impulse / self.mass;
        if inverse_mass(body) == 0.0 {
            return;
        }
        let arm = point - body.center();
        body.linear -= impulse * inverse_mass(body);
        body.angular -= inverse_inertia(body) * arm.cross(impulse);
        body.sleeping = false;
    }

    // 已在承重的动态平台必须在本刻刚体求解前收到站立载荷，否则末态会一直保留向下的反冲速度。
    fn standing_load(
        &mut self,
        broad: &BroadPhase,
        bodies: &mut [BodyOf<impl BodyGeometry>],
        gravity_delta: DVec3,
    ) -> Result<f64, String> {
        let support = self.support.unwrap();
        let index = bodies.iter().position(|b| b.id == support.body).unwrap();
        let base = &bodies[index];
        if base.prescribed {
            return Ok(0.);
        }
        let tree = broad.local(index);
        let mut contact = None;
        tree.any(capsule(self.feet, base.pose, CONTACT_MARGIN), |i| {
            contact = surface_contact(self.feet, base.pose, tree, i, CONTACT_MARGIN)
                .filter(|hit| hit.normal.z >= WALKABLE);
            contact.is_some()
        });
        let Some(Contact { point, normal, .. }) = contact else {
            return Ok(0.);
        };
        let bearing::Reaction::Carried(speed) = bearing::reaction(broad, bodies, index, point)?
        else {
            return Ok(0.);
        };
        let carrier = base.velocity_at(point).with_z(speed);
        let closing = (self.velocity + gravity_delta - carrier).dot(normal);
        if closing >= -CLOSING_MPS {
            return Ok(0.);
        }
        let load = -closing * self.mass;
        self.support = Some(Support {
            body: base.id,
            point: base.pose.local(point),
            normal: base.pose.rotation.conjugate() * normal,
        });
        self.apply_impulse(&mut bodies[index], point, normal * load);
        Ok(load)
    }

    fn resolve(
        &mut self,
        sweep: &mut Sweep,
        bodies: &mut [BodyOf<impl BodyGeometry>],
        t: f64,
    ) -> (Option<Support>, f64, Option<StrideLoad>) {
        let mut support = None;
        let mut total = 0.0;
        let mut pressure = None;
        let dt = sweep.dt;
        for _ in 0..8 {
            let deepest =
                sweep.contacts(self, bodies, Some(t), |player, index, body, pose, hit| {
                    let surface = predicted_velocity(body, pose, hit.point, dt);
                    let normal = hit.normal;
                    let closing = (player.velocity - surface).dot(normal);
                    if closing >= -CLOSING_MPS {
                        return;
                    }
                    let impulse = -closing
                        / effective_inverse_mass_at(body, pose, hit.point, normal, player.mass);
                    let local_point = pose.local(hit.point);
                    player.apply_impulse(body, body.pose.point(local_point), normal * impulse);
                    if normal.z >= WALKABLE {
                        let local_normal = pose.rotation.conjugate() * normal;
                        if support.is_none()
                            && impulse > SUPPORT_IMPULSE_NS
                            && player.stride == Stride::Walking
                            && let Some(base) = player.support
                            && base.body == body.id
                            && local_normal.abs_diff_eq(base.normal, CONTACT_MARGIN)
                        {
                            pressure = Some(StrideLoad {
                                body: index,
                                point: local_point,
                                normal,
                                closing: -closing,
                                impulse,
                            });
                        }
                        support = Some(Support {
                            body: body.id,
                            point: local_point,
                            normal: local_normal,
                        });
                        total += impulse;
                    }
                });
            if deepest <= SKIN {
                break;
            }
        }
        (support, total, pressure)
    }

    fn try_step(
        &mut self,
        sweep: &mut Sweep,
        original: DVec3,
        bodies: &[BodyOf<impl BodyGeometry>],
        t: f64,
        h: f64,
    ) {
        let dt = sweep.dt;
        sweep.bodies(self.feet, 0);
        while let Some(i) = sweep.nearby.pop() {
            let body = &bodies[i];
            if matches!(self.stride, Stride::Crossing { body: id, .. } if id != body.id) {
                continue;
            }
            let pose = body.project(body.linear_after_gravity(dt), t);
            sweep.leaves(self.feet, i, pose, 0);
            while let Some(ci) = sweep.shapes.pop() {
                let collider = body.colliders.raw(Raw(ci));
                let Some(hit) =
                    surface_contact(self.feet, pose, sweep.broad.local(i), ci, CONTACT_MARGIN)
                else {
                    continue;
                };
                let velocity = predicted_velocity(body, pose, hit.point, dt);
                if (self.stride == Stride::Walking && hit.normal.z >= WALKABLE)
                    || hit.normal.z < STEP_DOWN_NORMAL_Z
                    || (self.velocity - velocity)
                        .truncate()
                        .dot(hit.normal.truncate())
                        >= -STEP_APPROACH_MPS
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
                    if delta.z.abs() > STEP_EDGE_M || delta.truncate().length() > RADIUS {
                        continue;
                    }
                }
                let raised = original + DVec3::Z * (rise + SKIN);
                let across = self.feet.with_z(top + SKIN);
                if sweep.path_clear(original, raised, bodies, t - h)
                    && sweep.path_clear(raised, across, bodies, t)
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

fn predicted_velocity<G>(body: &BodyOf<G>, pose: Pose, point: DVec3, dt: f64) -> DVec3 {
    body.linear_after_gravity(dt) + body.angular.cross(point - pose.point(body.mass.center))
}

fn inverse_mass<G>(body: &BodyOf<G>) -> f64 {
    if body.prescribed || body.mass.kg <= 0.0 {
        0.0
    } else {
        body.mass.kg.recip()
    }
}

fn inverse_inertia_at<G>(body: &BodyOf<G>, pose: Pose) -> DMat3 {
    if inverse_mass(body) == 0.0 || body.mass.inertia.determinant().abs() <= INERTIA_DET_MIN {
        return DMat3::ZERO;
    }
    let rotation = DMat3::from_quat(pose.rotation);
    rotation * body.mass.inertia.inverse() * rotation.transpose()
}

fn inverse_inertia<G>(body: &BodyOf<G>) -> DMat3 {
    inverse_inertia_at(body, body.pose)
}

fn effective_inverse_mass<G>(body: &BodyOf<G>, point: DVec3, normal: DVec3, mass: f64) -> f64 {
    effective_inverse_mass_at(body, body.pose, point, normal, mass)
}

fn effective_inverse_mass_at<G>(
    body: &BodyOf<G>,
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

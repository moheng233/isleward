use super::*;
use crate::part::{PartId, PartType};
use glam::DQuat;

const CRUISE_SPEED: f64 = 18.;
const HOVER_SPEED: f64 = 7.;
const BANK_SPEED: f64 = 15.;
const PITCH_LIMIT: f64 = std::f64::consts::FRAC_PI_4;
const PITCH_RATE: f64 = 1.2;
const HOVER_FORCE: f64 = 1_780_000.;
const FLIGHT_FORCE: f64 = 2_800_000.;

#[derive(Clone, Copy, Debug)]
pub enum HelmCommand {
    Take {
        ship: SpatialId,
        key: PartKey,
        ray: DVec3,
    },
    Gangway {
        ship: SpatialId,
        stow: bool,
    },
    Leave {
        ship: SpatialId,
    },
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct PilotInput {
    pub forward: i8,
    pub lateral: i8,
    pub lift: i8,
    pub turn: i8,
    pub steer: i8,
    pub pitch: i8,
    pub boost: bool,
    pub brake: bool,
    pub level: bool,
}

struct Guidance {
    acceleration: DVec3,
    angular_acceleration: DVec3,
    force_limit: f64,
    torque_limit: f64,
}

impl Pilot {
    fn guidance(&mut self, body: &TreeBody) -> Guidance {
        let input = self.state.input;
        let rotation = body.pose.rotation;
        let nose = rotation * DVec3::X;
        let level = DQuat::from_rotation_z(nose.y.atan2(nose.x));
        let velocity = level.conjugate() * body.linear;
        let speed = velocity.truncate().length();
        let t = ((speed - HOVER_SPEED) / (BANK_SPEED - HOVER_SPEED)).clamp(0., 1.);
        let flight = t * t * (3. - 2. * t);
        let axis = |key: i8| f64::from(key.signum());
        let stick = |value: i8| f64::from(value.max(-127)) / 127.;
        let turn = (axis(input.turn) + stick(input.steer)).clamp(-1., 1.);
        let strafe = axis(input.lateral);
        let thrust = input.forward > 0 && !input.brake;
        let boost = thrust && input.boost;
        let braking = input.brake || input.forward < 0 && velocity.x > 0.;

        // 按权威刻积累俯仰，松杆保持爬升或俯冲，回到悬停区后再起步不会带出旧指令。
        self.pitch = if input.level || braking || velocity.x <= HOVER_SPEED {
            0.
        } else {
            (self.pitch + stick(input.pitch) * PITCH_RATE * DT).clamp(-PITCH_LIMIT, PITCH_LIMIT)
        };
        let pitch = self.pitch * flight;
        let lift = if input.lift < 0 {
            -2.
        } else {
            axis(input.lift) * 5.
        };
        let cruise = if boost {
            PilotState::BOOST_SPEED
        } else {
            CRUISE_SPEED
        };
        let target = if thrust {
            cruise * pitch.cos()
        } else if input.forward < 0 && !input.brake {
            -10.
        } else {
            0.
        };
        let drive = if braking {
            10. + 8. * flight
        } else if boost {
            17.
        } else if input.forward != 0 {
            9.
        } else {
            10. - flight * 6.
        };
        let along = ((target - velocity.x) * 3.5).clamp(-drive, drive);

        // 用实际横滚产生转弯的侧向加速度，船头与航迹之间允许有侧滑。
        let bank = (level.conjugate() * (rotation * DVec3::Z)).y;
        let lateral = if input.brake {
            0.
        } else {
            strafe * HOVER_SPEED
        };
        let cross = (lateral - velocity.y) * 3. + bank * velocity.x * flight * 0.8;
        let climb = lift + velocity.x.max(0.) * pitch.tan();
        let vertical = ((climb - velocity.z) * 3.).clamp(-6. - 7. * flight, 6. + 7. * flight);
        let acceleration = level * DVec3::new(along, cross.clamp(-18., 18.), vertical);

        let roll = -flight * (turn * 0.68 + strafe * 0.28).clamp(-0.78, 0.78);
        let trim = flight * (lift.atan2(speed.max(12.)) + along * 0.005);
        let attitude = level * DQuat::from_rotation_y(-pitch - trim) * DQuat::from_rotation_x(roll);
        let error = attitude * rotation.conjugate();
        let tilt = if error.w < 0. { -error } else { error };
        let rate = 0.55 + flight * ((20. / speed.max(1.)).min(1.05) - 0.55);
        let spin = tilt.to_scaled_axis() * (2. + flight * 2.5) + DVec3::Z * (turn * rate);
        Guidance {
            acceleration,
            angular_acceleration: (spin - body.angular) * (5. + flight * 7.),
            force_limit: if boost || braking {
                FLIGHT_FORCE
            } else {
                HOVER_FORCE + (FLIGHT_FORCE - HOVER_FORCE) * flight
            },
            torque_limit: 3_200_000. + 17_000_000. * flight,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PilotState {
    pub helm: PartKey,
    pub input: PilotInput,
    pub powered: bool,
    pub landed: bool,
    pub thrust_n: f64,
}

impl PilotState {
    pub const BOOST_SPEED: f64 = 34.;
}

pub(in crate::logic) struct Pilot {
    ship: SpatialId,
    feet: DVec3,
    pitch: f64,
    state: PilotState,
}

pub(super) struct Driven {
    index: usize,
    gravity: DVec3,
}

impl Physics {
    pub(in crate::logic) fn pilot_state(&self, id: SpatialId) -> Option<PilotState> {
        self.pilot
            .as_ref()
            .filter(|p| p.ship == id)
            .map(|p| p.state)
    }

    pub(super) fn release_stick(&mut self) {
        if let Some(p) = &mut self.pilot {
            p.state.input = PilotInput {
                brake: true,
                ..PilotInput::default()
            };
        }
    }

    pub(super) fn finish_pilot(&mut self, driven: Driven, bodies: &mut [TreeBody]) {
        let pilot = self.pilot.as_ref().unwrap();
        let body = &mut bodies[driven.index];
        body.gravity = driven.gravity;
        let passenger = self.player.as_mut().unwrap();
        passenger.feet = body.pose.point(pilot.feet);
        passenger.velocity = body.velocity_at(passenger.feet);
        passenger.support = Some(Support {
            body: body.id,
            point: pilot.feet,
            normal: DVec3::Z,
        });
    }
}

impl LogicWorld {
    pub fn pilot_control(&mut self, ship: SpatialId, input: PilotInput) {
        if let Some(p) = self.physics.pilot.as_mut().filter(|p| p.ship == ship) {
            p.state.input = input;
        }
    }

    pub(in crate::logic) fn accept_helm(
        &mut self,
        command: HelmCommand,
    ) -> Result<Acceptance, String> {
        match command {
            HelmCommand::Take { ship, key, ray } => {
                let player = self.player().ok_or("没有驾驶员")?;
                if self.physics.pilot.is_some()
                    || player.flying()
                    || !player.support.is_some_and(|s| s.body == ship.local)
                {
                    return Err("请站在船内操作驾驶台".into());
                }
                if !matches!(self.pick(player.eye(), ray, 2.5), Some((id, hit)) if id == ship && hit.target == pick::HitTarget::Part(key))
                {
                    return Err("请靠近并瞄准驾驶台".into());
                }
                let entity = &self.entities[&ship];
                if self.gangway(ship).is_none()
                    || !entity
                        .config
                        .parts
                        .current
                        .get(key)
                        .is_some_and(|p| p.kind().same_definition(&PartType::native(PartId::Helm)))
                {
                    return Err("没有可用的试飞装置".into());
                }
                let body = self.physics.projection.body(ship).ok_or("船体已改变")?;
                if body.prescribed || entity.edit_at.is_some() {
                    return Err("请先解锁船体并等待施工完成".into());
                }
                let feet = body.pose.local(player.feet);
                self.release_workshop_control();
                self.physics.tractor = tractor::Tractor::default();
                self.physics.pilot = Some(Pilot {
                    ship,
                    feet,
                    pitch: 0.,
                    state: PilotState {
                        helm: key,
                        input: PilotInput::default(),
                        powered: false,
                        landed: false,
                        thrust_n: 0.,
                    },
                });
            }
            HelmCommand::Gangway { ship, stow } => {
                let state = self.physics.pilot_state(ship).ok_or("请先接管驾驶台")?;
                if !stow && (state.powered || !state.landed) {
                    return Err("请先平稳着陆".into());
                }
                self.set_gangway(ship, stow)?;
            }
            HelmCommand::Leave { ship } => {
                let state = self.physics.pilot_state(ship).ok_or("没有接管该驾驶台")?;
                if state.powered || !state.landed {
                    return Err("请先平稳着陆".into());
                }
                self.set_gangway(ship, false)?;
                self.physics.pilot = None;
                self.release_workshop_control();
            }
        }
        Ok(Acceptance {
            transaction: None,
            count: 1,
        })
    }

    fn landed(&self, body: &TreeBody, ramp: SpatialId) -> bool {
        if body.linear.length() > 0.2 || body.angular.length() > 0.04 {
            return false;
        }
        self.physics.small_steps.has_load_contact(body, |c| {
            c.other != ramp.local
                && c.normal.z > 0.9
                && c.point.z < body.center().z
                && self
                    .physics
                    .projection
                    .body(SpatialId {
                        local: c.other,
                        ..ramp
                    })
                    .is_some_and(|b| b.prescribed)
        })
    }

    pub(super) fn drive_ship(&mut self, bodies: &mut [TreeBody]) -> Option<Driven> {
        let pilot = self.physics.pilot.as_ref()?;
        let ship = pilot.ship;
        let Some((index, ramp)) = self.gangway(ship).and_then(|g| {
            let index = bodies
                .iter()
                .position(|b| b.id == ship.local && !b.prescribed)?;
            self.entities
                .get(&ship)?
                .config
                .parts
                .current
                .get(pilot.state.helm)?;
            Some((index, g))
        }) else {
            self.physics.pilot = None;
            self.release_workshop_control();
            return None;
        };
        let landed = self.landed(&bodies[index], ramp.head);
        let pilot = self.physics.pilot.as_mut().unwrap();
        let state = &mut pilot.state;
        let input = state.input;
        state.landed = landed;
        if !state.powered && input.lift > 0 && ramp.stowed() {
            state.powered = true;
        } else if landed && input.lift < 0 {
            state.powered = false;
        }
        let b = &bodies[index];
        let driven = Driven {
            index,
            gravity: b.gravity,
        };
        state.thrust_n = 0.;
        if !state.powered {
            return Some(driven);
        }
        let ladder = bodies.iter().find(|b| b.id == ramp.head.local).unwrap();
        let rotation = b.pose.rotation;
        let guidance = pilot.guidance(b);
        let ladder_force = (guidance.acceleration - ladder.gravity) * ladder.mass.kg;
        let force = ((guidance.acceleration - b.gravity) * b.mass.kg + ladder_force)
            .clamp_length_max(guidance.force_limit);
        let torque = rotation
            * (b.mass.inertia * (rotation.conjugate() * guidance.angular_acceleration))
            + (ladder.center() - b.center()).cross(ladder_force);
        // 让推进力和重力一起进入每个子步，接触及铰链照常参与解算。
        let b = &mut bodies[index];
        b.gravity += force / b.mass.kg;
        b.angular += rotation
            * (b.mass.inertia.inverse()
                * (rotation.conjugate() * torque.clamp_length_max(guidance.torque_limit)))
            * DT;
        b.sleeping = false;
        pilot.state.thrust_n = force.length();
        self.physics.small_steps.mark_driven(b.id);
        Some(driven)
    }
}

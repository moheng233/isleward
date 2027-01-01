use super::*;
use crate::part::{PartId, PartType};
use glam::DQuat;

const MAX_FORCE: f64 = 1_780_000.;
const MAX_TORQUE: f64 = 3_200_000.;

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
    pub boost: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct PilotState {
    pub helm: PartKey,
    pub powered: bool,
    pub landed: bool,
    pub thrust_n: f64,
}

pub(in crate::logic) struct Pilot {
    ship: SpatialId,
    feet: DVec3,
    state: PilotState,
    input: PilotInput,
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
            p.input = PilotInput::default();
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
            p.input = input;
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
                    state: PilotState {
                        helm: key,
                        powered: false,
                        landed: false,
                        thrust_n: 0.,
                    },
                    input: PilotInput::default(),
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
        self.physics.small_steps.impulses().iter().any(|c| {
            let (support, up) = if c.second == body.id {
                (c.first, c.normal.z)
            } else if c.first == body.id {
                (c.second, -c.normal.z)
            } else {
                return false;
            };
            support != ramp.local
                && up > 0.9
                && c.normal_impulse > 0.
                && c.point.z < body.center().z
                && self
                    .physics
                    .projection
                    .body(SpatialId {
                        local: support,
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
        let input = pilot.input;
        let state = &mut pilot.state;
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
        let forward = rotation * DVec3::X;
        let level = DQuat::from_rotation_z(forward.y.atan2(forward.x));
        let axis = |v: i8| f64::from(v.signum());
        let horizontal =
            DVec3::new(axis(input.forward), axis(input.lateral), 0.).normalize_or_zero();
        let target = level * horizontal * if input.boost { 19. } else { 9. }
            + DVec3::Z
                * if input.lift < 0 {
                    -2.
                } else {
                    axis(input.lift) * 5.
                };
        let acceleration = ((target - b.linear) * 3.).clamp_length_max(6.);
        let ladder_force = (acceleration - ladder.gravity) * ladder.mass.kg;
        let force =
            ((acceleration - b.gravity) * b.mass.kg + ladder_force).clamp_length_max(MAX_FORCE);
        let error = level * rotation.conjugate();
        let tilt = if error.w < 0. { -error } else { error };
        let spin = tilt.to_scaled_axis() * 2. + DVec3::Z * (axis(input.turn) * 0.55);
        let torque = rotation
            * (b.mass.inertia * (rotation.conjugate() * ((spin - b.angular) * 5.)))
            + (ladder.center() - b.center()).cross(ladder_force);
        // 让推进力和重力一起进入每个子步，接触及铰链照常参与解算。
        let b = &mut bodies[index];
        b.gravity += force / b.mass.kg;
        b.angular += rotation
            * (b.mass.inertia.inverse()
                * (rotation.conjugate() * torque.clamp_length_max(MAX_TORQUE)))
            * DT;
        b.sleeping = false;
        state.thrust_n = force.length();
        self.physics.small_steps.mark_driven(b.id);
        Some(driven)
    }
}

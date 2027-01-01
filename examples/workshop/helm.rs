use super::*;
use crate::{
    logic::{GangwayState, HelmCommand, PilotInput},
    part::{PartId, PartType},
};

#[derive(Default)]
pub(super) struct View {
    outside: bool,
    yaw: f64,
    pitch: f64,
}

impl View {
    pub(super) fn pan(&mut self, x: f64, y: f64) {
        self.yaw -= x * 0.002;
        let (min, max) = if self.outside {
            (-1.48, -0.08)
        } else {
            (-1.55, 1.55)
        };
        self.pitch = (self.pitch - y * 0.002).clamp(min, max);
    }

    fn reset(&mut self, outside: bool, powered: bool) {
        self.outside = outside;
        (self.yaw, self.pitch) = match (outside, powered) {
            (false, _) => (0., -0.13),
            (true, false) => (1.07, -0.63),
            (true, true) => (0., -0.43),
        };
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Display {
    Aboard {
        aimed: bool,
    },
    Flying {
        outside: bool,
        height: f64,
        speed: f64,
        lift: f64,
        heading: u16,
        thrust: f64,
        powered: bool,
        landed: bool,
        ramp: GangwayState,
    },
}

pub(super) fn controls(down: impl Fn(KeyCode) -> bool) -> PilotInput {
    use KeyCode::*;
    let axis = |a, b| i8::from(down(a)) - i8::from(down(b));
    PilotInput {
        forward: axis(KeyW, KeyS),
        lateral: axis(KeyZ, KeyC),
        lift: i8::from(down(Space)) - i8::from(down(ControlLeft) || down(ControlRight)),
        turn: axis(KeyA, KeyD),
        boost: down(ShiftLeft) || down(ShiftRight),
    }
}

fn heading(ship: &SpatialSnapshot) -> f64 {
    let axis = ship.pose.rotation * DVec3::X;
    axis.y.atan2(axis.x)
}

impl Workshop {
    pub(super) fn piloting(&self) -> Option<&SpatialSnapshot> {
        self.states.iter().find(|s| s.pilot.is_some())
    }

    fn aboard(&self) -> Option<&SpatialSnapshot> {
        if self.debug_camera || !self.captured || self.brush.tool != Tool::Hand || self.traveling()
        {
            return None;
        }
        let support = self.deck().player?.support?.body;
        self.states
            .iter()
            .find(|s| s.id.get() == support && s.gangway().is_some())
    }

    fn helm_target(&self, ship: &SpatialSnapshot) -> Option<HelmCommand> {
        let (s, hit) = self.hit()?;
        let HitTarget::Part(key) = hit.target else {
            return None;
        };
        (s.id == ship.id
            && hit.distance <= 2.5
            && s.parts
                .get(key)?
                .kind()
                .same_definition(&PartType::native(PartId::Helm)))
        .then_some(HelmCommand::Take {
            ship: s.id,
            key,
            ray: self.camera.forward(),
        })
    }

    pub(super) fn helm_display(&self) -> Option<Display> {
        if let Some(ship) = self.piloting() {
            let state = ship.pilot?;
            return Some(Display::Flying {
                outside: self.helm_camera.outside,
                height: ship.pose.translation.z,
                speed: ship.linear.truncate().length(),
                lift: ship.linear.z,
                heading: (90. - heading(ship).to_degrees()).round().rem_euclid(360.) as u16,
                thrust: state.thrust_n * 0.001,
                powered: state.powered,
                landed: state.landed,
                ramp: ship.gangway()?,
            });
        }
        let ship = self.aboard()?;
        Some(Display::Aboard {
            aimed: self.helm_target(ship).is_some(),
        })
    }

    pub(super) fn helm_key(&mut self, key: KeyCode, repeat: bool) -> GameResult<bool> {
        use KeyCode::*;
        let order = if let Some(s) = self.piloting() {
            if repeat {
                return Ok(true);
            }
            let ship = s.id;
            match key {
                Escape => {
                    self.grab(false)?;
                    return Ok(true);
                }
                F3 | F6 => return Ok(false),
                _ if !self.captured => return Ok(true),
                KeyV | KeyR => {
                    let outside = self.helm_camera.outside ^ (key == KeyV);
                    self.helm_camera.reset(outside, s.pilot.unwrap().powered);
                    self.follow_player();
                    return Ok(true);
                }
                KeyG | KeyE => {
                    let state = s.pilot.unwrap();
                    if state.powered || !state.landed {
                        self.notice = Some((self.tick + 90, "按住 Ctrl 下降，停稳后操作"));
                        return Ok(true);
                    }
                    if key == KeyG {
                        HelmCommand::Gangway {
                            ship,
                            stow: !s.gangway().unwrap().stow,
                        }
                    } else {
                        HelmCommand::Leave { ship }
                    }
                }
                _ => return Ok(true),
            }
        } else {
            if repeat || key != KeyE {
                return Ok(false);
            }
            let Some(command) = self.aboard().and_then(|s| self.helm_target(s)) else {
                return Ok(false);
            };
            self.release_control()?;
            command
        };
        self.submit_object(Command::Helm(order))?;
        Ok(true)
    }

    pub(super) fn steer(&mut self, ship: SpatialId, input: PilotInput) -> GameResult {
        match &mut self.driver {
            Driver::Live(live) => live
                .pilot_control(ship, input)
                .map_err(BootError::Generic)?,
            Driver::Replay(world) => world.pilot_control(ship, input),
        }
        Ok(())
    }

    pub(super) fn reconcile_helm(&mut self, states: &[SpatialSnapshot]) {
        match (self.piloting(), states.iter().find(|s| s.pilot.is_some())) {
            (None, Some(_)) => {
                self.helm_camera.reset(false, false);
                self.jump_pending = false;
                self.notice = None;
                self.debug_camera = false;
                self.cancel_build();
                self.brush.tool = Tool::Hand;
            }
            (Some(ship), None) => {
                let text = if ship.gangway().is_some_and(|g| g.deployed()) {
                    "已退出驾驶，登船梯已放下"
                } else {
                    "已退出驾驶，登船梯正在放下"
                };
                self.camera.yaw = heading(ship) + std::f64::consts::PI;
                self.camera.pitch = -0.12;
                self.notice = Some((states[0].tick + 160, text));
            }
            _ => (),
        }
    }

    pub(super) fn follow_helm(&mut self) -> bool {
        let Some(ship) = self.piloting() else {
            return false;
        };
        let yaw = heading(ship);
        let center = ship.pose.point(DVec3::new(0., 0., 3.));
        let eye = ship.player.unwrap().eye();
        self.camera.yaw = yaw + self.helm_camera.yaw;
        self.camera.pitch = self.helm_camera.pitch;
        self.camera.position = if self.helm_camera.outside {
            center - self.camera.forward() * 24.
        } else {
            eye
        };
        true
    }
}

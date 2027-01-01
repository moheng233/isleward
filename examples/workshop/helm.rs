use super::*;
use crate::{
    logic::{GangwayState, HelmCommand, PilotInput, PilotState},
    part::{PartId, PartType},
};
use glam::{DQuat, DVec2};
use isleward_render::FOV_Y;

mod airflow;

#[derive(Default)]
pub(super) struct View {
    outside: bool,
    yaw: f64,
    pitch: f64,
    stick: DVec2,
    level_pending: bool,
    distance: f64,
}

impl View {
    pub(super) fn pan(&mut self, x: f64, y: f64) {
        self.yaw -= x * 0.002;
        self.pitch = (self.pitch - y * 0.002).clamp(-1.45, 1.55);
    }

    pub(super) fn motion(&mut self, dx: f64, dy: f64, look: bool) {
        if look {
            self.pan(dx, dy);
        } else {
            self.stick = (self.stick - DVec2::new(dx, dy) / 190.).clamp_length_max(1.);
        }
    }

    pub(super) fn center_stick(&mut self) {
        self.stick = DVec2::ZERO;
    }

    pub(super) fn sample(
        &mut self,
        mut input: PilotInput,
        powered: bool,
        look: bool,
        dt: f64,
    ) -> PilotInput {
        input.level |= std::mem::take(&mut self.level_pending);
        if !powered || look || input.brake || input.level {
            self.center_stick();
        }
        if powered && !look {
            let decay = (-8. * dt).exp();
            self.yaw = self.yaw.sin().atan2(self.yaw.cos()) * decay;
            self.pitch *= decay;
        }
        let axis = |x: f64| {
            let t = ((x.abs() - 0.04) / 0.96).max(0.);
            (x.signum() * t * (0.45 + 0.55 * t) * 127.).round() as i8
        };
        input.steer = axis(self.stick.x);
        input.pitch = axis(self.stick.y);
        self.stick *= (-1.65 * dt).exp();
        input
    }

    fn reset(&mut self, outside: bool, powered: bool) {
        self.outside = outside;
        (self.yaw, self.pitch) = if outside && !powered {
            (1.07, -0.2)
        } else {
            (0., 0.)
        };
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Sight {
    pub nose: [f32; 2],
    pub course: Option<[f32; 2]>,
    pub stick: [f32; 2],
    pub horizon: Option<[f32; 2]>,
}

impl Sight {
    fn horizon(camera: &Camera) -> Option<[f32; 2]> {
        let forward = camera.forward();
        let right = forward.cross(camera.up);
        let up = right.cross(forward);
        DVec2::new(up.z, right.z)
            .try_normalize()
            .map(|v| v.as_vec2().to_array())
    }

    fn project(
        camera: &Camera,
        ship: &SpatialSnapshot,
        input: PilotInput,
        outside: bool,
    ) -> Option<Self> {
        let vp = camera.view_projection()?;
        let project = |dir: DVec3| {
            let clip = vp * dir.extend(0.);
            if clip.w <= 0. || clip.x.abs() >= clip.w || clip.y.abs() >= clip.w {
                return None;
            }
            Some([
                (0.5 + 0.5 * clip.x / clip.w) as f32,
                (0.5 - 0.5 * clip.y / clip.w) as f32,
            ])
        };
        let nose = project(ship.pose.rotation * DVec3::X)?;
        let course = if ship.linear.length_squared() > 4. {
            project(ship.linear)
        } else {
            None
        };
        Some(Self {
            nose,
            course,
            horizon: if outside { None } else { Self::horizon(camera) },
            stick: [
                -f32::from(input.steer) / 127.,
                -f32::from(input.pitch) / 127.,
            ],
        })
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
        pitch: f64,
        thrust: f64,
        input: PilotInput,
        sight: Option<Sight>,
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
        steer: 0,
        pitch: 0,
        boost: down(ShiftLeft) || down(ShiftRight),
        brake: down(KeyX),
        level: down(KeyR),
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
                pitch: (ship.pose.rotation * DVec3::X)
                    .z
                    .clamp(-1., 1.)
                    .asin()
                    .to_degrees(),
                thrust: state.thrust_n * 0.001,
                input: state.input,
                sight: if self.captured && state.powered {
                    Sight::project(&self.camera, ship, state.input, self.helm_camera.outside)
                } else {
                    None
                },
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
                    let powered = s.pilot.unwrap().powered;
                    self.helm_camera.reset(outside, powered);
                    if key == KeyR {
                        self.helm_camera.center_stick();
                        self.helm_camera.level_pending = powered;
                    }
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
            (Some(previous), Some(ship)) if previous.id == ship.id => {
                self.helm_camera.distance +=
                    previous.pose.translation.distance(ship.pose.translation);
            }
            (None, Some(_)) => {
                self.helm_camera = View::default();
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
                self.camera.up = DVec3::Z;
                self.camera.fov_y = FOV_Y;
                self.notice = Some((states[0].tick + 160, text));
            }
            _ => (),
        }
    }

    pub(super) fn follow_helm(&mut self) -> bool {
        let Some(ship) = self.piloting() else {
            return false;
        };
        let view = &self.helm_camera;
        let rot = ship.pose.rotation;
        let pilot = ship.player.unwrap();
        let speed = ((ship.linear.length() - 6.) / (PilotState::BOOST_SPEED - 6.)).clamp(0., 1.);
        let fov = FOV_Y + speed * 0.23;
        if view.outside {
            let yaw = heading(ship) + view.yaw - 0.14 * ship.angular.z.clamp(-1.5, 1.5);
            let upper = if ship.pilot.unwrap().powered {
                0.65
            } else {
                -0.08
            };
            let pitch =
                (view.pitch - 0.43 + speed * 0.17 + (rot * DVec3::X).z * 0.8).clamp(-1.48, upper);
            let center = ship.pose.point(DVec3::new(0., 0., 3.));
            let roll = (rot * DVec3::Y).z.atan2((rot * DVec3::Z).z);
            self.camera.yaw = yaw;
            self.camera.pitch = pitch;
            self.camera.up =
                DQuat::from_axis_angle(self.camera.forward(), roll * speed * 0.22) * DVec3::Z;
            self.camera.position =
                center + DVec3::Z * (2.6 * speed) - self.camera.forward() * (24. + 1.2 * speed);
        } else {
            let eye = pilot.eye();
            let position = if ship.pilot.unwrap().powered {
                pilot.feet + rot * (eye - pilot.feet)
            } else {
                eye
            };
            let pitch = (view.pitch - 0.13 + 0.06 * speed).clamp(-1.55, 1.55);
            let look = rot * DQuat::from_rotation_z(view.yaw) * DQuat::from_rotation_y(-pitch);
            self.camera.position = position;
            self.camera.up = look * DVec3::Z;
            self.camera.look_at(position + look * DVec3::X);
        }
        self.camera.fov_y = fov;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cockpit_horizon_opposes_roll_at_any_heading() {
        let mut camera = Camera::new(DVec3::ZERO);
        for (yaw, pitch) in [(0., 0.), (1.2, -0.45), (-2.1, 0.6)] {
            camera.yaw = yaw;
            camera.pitch = pitch;
            for roll in [-0.7, 0., 0.7] {
                camera.up = DQuat::from_axis_angle(camera.forward(), roll) * DVec3::Z;
                let [x, y] = Sight::horizon(&camera).unwrap();
                assert!((y.atan2(x) + roll as f32).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn flight_stick_recenters_and_free_look_does_not_steer() {
        let neutral = PilotInput::default();
        for fps in [30, 60, 144] {
            let dt = 1. / f64::from(fps);
            let mut view = View::default();
            view.motion(-120., -85., false);
            let start = view.sample(neutral, true, false, dt);
            assert!(start.steer > 0 && start.pitch > 0);
            for _ in 0..fps * 2 {
                view.sample(neutral, true, false, dt);
            }
            assert_eq!(view.sample(neutral, true, false, dt), neutral);
            view.motion(85., 100., false);
            view.motion(200., -100., true);
            assert_eq!(view.sample(neutral, true, true, dt), neutral);
            assert!(view.yaw < -0.3 && view.pitch > 0.1);
            for _ in 0..fps {
                assert_eq!(view.sample(neutral, true, false, dt), neutral);
            }
            assert!(view.yaw.abs() < 0.001 && view.pitch.abs() < 0.001);
        }
    }

    #[test]
    fn brake_level_and_parking_discard_deflection() {
        for (powered, key) in [
            (true, KeyCode::KeyR),
            (true, KeyCode::KeyX),
            (false, KeyCode::KeyW),
        ] {
            let mut view = View::default();
            view.motion(-500., 500., false);
            let input = controls(|k| k == key);
            assert_eq!(view.sample(input, powered, false, 1. / 60.), input);
            assert_eq!(view.stick, DVec2::ZERO);
        }
    }
}

use super::platforms::{self, DOCK, Gates, SITES};
use super::{BootError, Camera, Command, DVec3, Driver, GameResult, KeyCode, Tool, Workshop};
use crate::logic::{GATE_RADIUS, standing_on_gate};
use isleward_render::debug::{DebugDraw, Depth, Marker};

mod flight;
use flight::Flight;

pub(super) const TRANSIT_SECONDS: f64 = 2.4;
const CYAN: [f32; 4] = [0.24, 1., 0.87, 1.];
const GOLD: [f32; 4] = [1., 0.74, 0.22, 1.];

#[derive(Clone, Copy, PartialEq)]
pub(super) struct Display {
    pub current: Option<usize>,
    pub hint: Option<&'static str>,
    pub bearing: Option<Bearing>,
    pub on_pad: bool,
    pub aiming: Option<Aim>,
    pub cinematic: bool,
}

#[derive(Clone, Copy, PartialEq)]
pub(super) struct Bearing {
    pub target: usize,
    pub meters: f64,
    pub turn: f64,
    pub climb: f64,
}

impl Bearing {
    fn new(target: usize, feet: DVec3, yaw: f64) -> Self {
        let d = SITES[target].feet() - feet;
        let (s, c) = yaw.sin_cos();
        let turn = (d.x * s - d.y * c).atan2(d.x * c + d.y * s);
        Self {
            target,
            meters: d.length(),
            turn: turn.to_degrees(),
            climb: d.z,
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
pub(super) struct Aim {
    from: usize,
    pub target: Option<usize>,
    pub anchors: [Option<[f32; 2]>; SITES.len()],
}

impl Aim {
    fn new(from: usize, camera: &Camera) -> Option<Self> {
        let projection = camera.view_projection()?;
        let forward = camera.forward();
        let mut best = 5.0_f64.to_radians().cos();
        let mut target = None;
        let anchors = std::array::from_fn(|i| {
            if i == from {
                return None;
            }
            let ray = SITES[i].ring() - camera.position;
            let clip = projection * ray.extend(1.);
            if clip.w <= 0. || clip.x.abs() > clip.w || clip.y.abs() > clip.w {
                return None;
            }
            let score = forward.dot(ray.normalize());
            if score > best {
                best = score;
                target = Some(i);
            }
            Some([
                (0.5 + 0.5 * clip.x / clip.w) as f32,
                (0.5 - 0.5 * clip.y / clip.w) as f32,
            ])
        });
        Some(Self {
            from,
            target,
            anchors,
        })
    }
}

enum Passage {
    Waiting { from: usize, to: usize },
    Moving(Flight),
}

pub(super) struct Voyage {
    gates: Gates,
    marked: Option<usize>,
    passage: Option<Passage>,
}

impl Voyage {
    pub fn new(gates: Gates) -> Self {
        Self {
            gates,
            marked: None,
            passage: None,
        }
    }

    pub fn location(&self, feet: DVec3) -> Option<usize> {
        SITES.iter().position(|s| {
            let d = feet - s.origin.as_dvec3();
            d.x.abs() <= f64::from(s.size[0]) * 0.5
                && d.y.abs() <= f64::from(s.size[1]) * 0.5
                && (-2.0..=32.0).contains(&d.z)
        })
    }

    pub fn update(&mut self, feet: DVec3) {
        if self
            .marked
            .is_some_and(|i| feet.distance(SITES[i].feet()) <= GATE_RADIUS)
        {
            self.marked = None;
        }
    }
}

fn illuminate_ring(draw: &mut DebugDraw, i: usize, selected: bool, scale: f32) {
    let site = SITES[i];
    let normal = site.forward.as_dvec3();
    let center = site.ring();
    let light = if selected { GOLD } else { CYAN };
    let shadow = [0.01, 0.10, 0.15, 0.87];
    let floor = site.feet() + DVec3::Z * 0.04;
    draw.set_depth(Depth::Always);
    for (color, width) in [(shadow, 4.8), (light, 2.1)] {
        draw.ring(floor, DVec3::Z, GATE_RADIUS, color, width * scale);
        draw.ring(center, normal, 1.86, color, width * scale);
    }
    let top = center + DVec3::Z * 2.35;
    draw.line(top, top + DVec3::Z * 1.4, light, 1.6 * scale);
    if selected {
        draw.ring(center, normal, 1.32, [1., 0.84, 0.32, 0.6], 1.3 * scale);
    }
}

impl Voyage {
    pub fn illuminate(&self, display: Display, draw: &mut DebugDraw, camera: &Camera, tick: u64) {
        let scale = (camera.height as f32 / 800.).clamp(0.8, 3.);
        if let Some(Passage::Moving(flight)) = &self.passage {
            flight.illuminate(draw, scale);
            return;
        }
        if let Some(aim) = display.aiming {
            for (i, pin) in aim.anchors.iter().enumerate() {
                if pin.is_some() {
                    illuminate_ring(draw, i, aim.target == Some(i), scale);
                }
            }
        }
        let Some(bearing) = display.bearing else {
            return;
        };
        let site = SITES[bearing.target];
        let bottom = site.ring() + DVec3::Z * 2.25;
        let top = bottom + DVec3::Z * 16.;
        let pulse = (tick as f32 * 0.05).sin() * 0.5 + 0.5;
        let light = [0.22, 1., 0.83, 1.];
        draw.set_depth(Depth::Visible);
        draw.ring(site.ring(), site.forward.as_dvec3(), 1.29, light, 3.);
        draw.line(bottom, top, [0.08, 0.98, 0.92, 0.2], 10. + 3. * pulse);
        draw.line(bottom, top, light, 2.);
        draw.set_depth(Depth::Always);
        draw.marker(top, Marker::Diamond, [0.01, 0.10, 0.15, 0.95], 24.);
        draw.marker(top, Marker::Diamond, light, 17.);
        draw.marker(top, Marker::Dot, [1.; 4], 5.);
    }
}

impl Workshop {
    pub(super) fn navigation(&self) -> Option<Display> {
        let nav = self.voyage.as_ref()?;
        if self.debug_camera {
            return None;
        }
        let player = self.deck().player?;
        let current = nav.location(player.feet);
        let pad = current.filter(|&i| standing_on_gate(&player, nav.gates[i], SITES[i].feet()));
        let cinematic = matches!(nav.passage, Some(Passage::Moving(_)));
        let aiming = pad
            .filter(|_| self.captured && self.brush.tool == Tool::Hand && !cinematic)
            .and_then(|i| Aim::new(i, &self.camera));
        let hint = match (pad, self.brush.tool, self.brush.removing) {
            (Some(DOCK), Tool::Hand, _) | (Some(DOCK), Tool::Build, true) => self
                .states
                .iter()
                .find(|s| s.id == nav.gates[DOCK])
                .map(|s| platforms::dock_hint(s, self.brush.removing)),
            (Some(i), Tool::Hand, _) => Some(SITES[i].task),
            _ => None,
        };
        Some(Display {
            current,
            on_pad: pad.is_some(),
            aiming,
            cinematic,
            hint,
            bearing: nav
                .marked
                .map(|i| Bearing::new(i, player.feet, self.camera.yaw)),
        })
    }

    pub(super) fn traveling(&self) -> bool {
        self.voyage.as_ref().is_some_and(|v| v.passage.is_some())
    }

    pub(super) fn stop_travel(&mut self) {
        if let Some(nav) = &mut self.voyage {
            nav.passage = None;
        }
    }

    pub(super) fn navigation_key(&mut self, key: KeyCode, repeat: bool) -> GameResult<bool> {
        if self.traveling() {
            if key == KeyCode::Escape {
                self.grab(false)?;
            }
            return Ok(true);
        }
        if !self.captured || self.debug_camera || self.voyage.is_none() || repeat {
            return Ok(false);
        }
        match key {
            KeyCode::Backspace => self.voyage.as_mut().unwrap().marked = None,
            KeyCode::KeyF if self.brush.tool == Tool::Hand => {
                let Some(i) = self.navigation().and_then(|n| n.aiming?.target) else {
                    return Ok(false);
                };
                let nav = self.voyage.as_mut().unwrap();
                nav.marked = (nav.marked != Some(i)).then_some(i);
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    pub(super) fn launch_travel(&mut self) -> GameResult {
        if self.traveling() {
            return Ok(());
        }
        let Some(Aim {
            from,
            target: Some(to),
            ..
        }) = self.navigation().and_then(|n| n.aiming)
        else {
            return Ok(());
        };
        self.release_control()?;
        self.notice = None;
        let nav = self.voyage.as_mut().unwrap();
        let command = Command::Travel {
            from: nav.gates[from],
            to: nav.gates[to],
        };
        nav.passage = Some(Passage::Waiting { from, to });
        if let Driver::Replay(world) = &mut self.driver {
            let report = world.step_commands([command]).map_err(BootError::Generic)?;
            let states = world.snapshots();
            self.install(states)?;
            let result = report.accepted.into_iter().next().unwrap().map(|r| r.count);
            self.travel_result(result);
            return Ok(());
        }
        if !self.send_live(command, 65)? {
            self.stop_travel();
            self.notice = Some((self.tick + 65, "传送队列已满，请重试"));
        }
        Ok(())
    }

    pub(super) fn travel_result(&mut self, result: Result<usize, String>) {
        if let Err(reason) = result {
            self.stop_travel();
            eprintln!("workshop travel rejected: {reason}");
            let text = match reason.as_str() {
                "传送落点被占用" => "落点被占用，请先清理目标航标",
                "传送落点正在施工" => "落点正在施工，请稍后再试",
                "请站在出发传送台上" => "请站在出发传送台上",
                _ => "航标无法使用，请检查平台和落点支撑",
            };
            self.notice = Some((self.tick + 100, text));
            return;
        }
        let eye = self.deck().player.unwrap().eye();
        let nav = self
            .voyage
            .as_mut()
            .expect("travel requires workshop gates");
        let Some(Passage::Waiting { from, to }) = nav.passage else {
            unreachable!("travel receipt without request");
        };
        nav.marked = None;
        nav.passage = Some(Passage::Moving(Flight::new(&self.camera, eye, from, to)));
    }

    pub(super) fn advance_travel(&mut self, seconds: f64) {
        let Some(player) = self.deck().player else {
            return;
        };
        if let Some(Passage::Moving(flight)) = self.voyage.as_mut().and_then(|v| v.passage.as_mut())
            && flight.advance(&mut self.camera, player.eye(), seconds)
        {
            self.stop_travel();
        }
    }
}

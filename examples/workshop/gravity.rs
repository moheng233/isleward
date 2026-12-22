use super::*;
use crate::logic::{Grip, TractorInput};
use glam::DQuat;

pub(super) const PRACTICE: DVec3 = DVec3::new(1.875, -0.5, 0.);

pub(super) fn practice_crate(world: &mut LogicWorld) -> Result<SpatialId, String> {
    let mut model = voxel::VoxelModel::empty();
    let mut edit = model.begin_edit();
    for z in 0..6 {
        for y in -3..3 {
            for x in -4..4 {
                let trim = x == -4 || x == 3 || z == 0 || z == 5;
                let slot = match (x, y, z) {
                    (-1 | 0, -3, 3) => 30,
                    (-1 | 0, -3, 2 | 4) => 23,
                    (-3 | 2, _, _) => 27,
                    _ if trim => 23,
                    _ => 31,
                };
                edit.set(IVec3::new(x, y, z), Symbol::cube(slot))
                    .map_err(|e| format!("practice crate: {e:?}"))?;
            }
        }
    }
    edit.publish();
    world.spawn_rigid(
        model,
        Pose {
            translation: PRACTICE,
            ..Pose::IDENTITY
        },
        DVec3::ZERO,
    )
}

pub(super) struct Handle {
    target: SpatialId,
    issued_for: u64,
    distance: f64,
    turn: DQuat,
}

#[derive(PartialEq)]
pub(super) enum Sight {
    Unavailable(&'static str),
    Pending,
    Ready {
        mass: f64,
        range: f64,
    },
    Holding {
        mass: f64,
        range: f64,
        distance: f64,
        anchor: Option<[f32; 2]>,
    },
}

impl Workshop {
    fn grab_candidate(&self) -> Result<(&SpatialSnapshot, Hit), &'static str> {
        if self.debug_camera {
            return Err("按 F4 返回玩家视角");
        }
        let (state, hit) = self.hit().ok_or("请瞄准 16 m 内的独立结构")?;
        if state.free_mass.is_none() {
            return Err("固定结构不可抓取  ·  请先断开连接");
        }
        if state
            .player
            .and_then(|p| p.support)
            .is_some_and(|s| s.body == state.id.get())
        {
            return Err("不能抓取脚下的支撑");
        }
        Ok((state, hit))
    }

    pub(super) fn gravity_sight(&self) -> Sight {
        let Some(handle) = &self.held else {
            return match self.grab_candidate() {
                Ok((state, hit)) => Sight::Ready {
                    mass: state.free_mass.unwrap(),
                    range: hit.distance,
                },
                Err(message) => Sight::Unavailable(message),
            };
        };
        if self.deck().tick < handle.issued_for {
            return Sight::Pending;
        }
        let Some((s, grip)) = self
            .states
            .iter()
            .find(|s| s.id == handle.target)
            .and_then(|s| Some((s, s.grip?)))
        else {
            return Sight::Unavailable("未锁定  ·  松开右键后重新抓取");
        };
        let point = s.pose.point(grip.local_point) - self.camera.position;
        let anchor = self.camera.view_projection().and_then(|vp| {
            let clip = vp * point.extend(1.);
            if clip.w <= 0. || clip.x.abs() >= clip.w || clip.y.abs() >= clip.w {
                return None;
            }
            Some([
                (0.5 + 0.5 * clip.x / clip.w) as f32,
                (0.5 - 0.5 * clip.y / clip.w) as f32,
            ])
        });
        Sight::Holding {
            mass: s.free_mass.unwrap(),
            range: point.length(),
            distance: grip.distance,
            anchor,
        }
    }

    fn tractor(&mut self, input: TractorInput) -> Result<u64, BootError> {
        match &mut self.driver {
            Driver::Replay(world) => {
                world.tractor(input);
                Ok(world.next_tick())
            }
            Driver::Live(live) => live.tractor(input).map_err(BootError::Generic),
        }
    }

    pub(super) fn start_grab(&mut self) -> GameResult {
        self.scroll = PixelScroll::default();
        self.notice = None;
        let Ok((state, hit)) = self.grab_candidate() else {
            return Ok(());
        };
        let target = state.id;
        let issued_for = self.tractor(TractorInput::Grab {
            target,
            revision: state.structure_revision,
            direction: self.camera.forward(),
        })?;
        self.held = Some(Handle {
            target,
            issued_for,
            distance: Grip::initial_distance(hit.distance),
            turn: DQuat::IDENTITY,
        });
        Ok(())
    }

    pub(super) fn aim_held(&mut self) -> GameResult {
        if let Some(h) = &self.held {
            self.tractor(TractorInput::Aim {
                direction: self.camera.forward(),
                distance: h.distance,
                turn: h.turn,
            })?;
        }
        Ok(())
    }

    pub(super) fn reel_held(&mut self, steps: i32) -> GameResult {
        if let Some(h) = &mut self.held {
            h.distance =
                (h.distance + steps as f64 * 0.25).clamp(Grip::MIN_DISTANCE, Grip::MAX_DISTANCE);
        }
        self.aim_held()
    }

    pub(super) fn rotate_held(&mut self, dx: f64, dy: f64) -> GameResult {
        if let Some(h) = &mut self.held {
            let (s, c) = self.camera.yaw.sin_cos();
            let yaw = DQuat::from_rotation_z(-dx * 0.006);
            let pitch = DQuat::from_axis_angle(DVec3::new(s, -c, 0.), -dy * 0.006);
            h.turn = (yaw * pitch * h.turn).normalize();
        }
        self.aim_held()
    }

    pub(super) fn drop_held(&mut self) -> GameResult {
        if self.held.take().is_some() {
            self.tractor(TractorInput::Release)?;
        }
        Ok(())
    }

    pub(super) fn launch_held(&mut self) -> GameResult {
        if self.held.is_none() {
            self.start_grab()?;
        }
        if self.held.take().is_some() {
            self.tractor(TractorInput::Launch {
                direction: self.camera.forward(),
            })?;
        }
        Ok(())
    }
}

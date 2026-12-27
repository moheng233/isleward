use super::*;
use crate::logic::{Grip, ObjectCommand, ObjectCopy, TractorInput};
use glam::DQuat;
use isleward_render::preview::StructureGhost;

mod preview;
#[cfg(test)]
mod tests;
pub(super) use preview::Framing;

pub(super) const PRACTICE: DVec3 = DVec3::new(1.875, -0.5, 0.);

pub(super) fn practice_crate(world: &mut LogicWorld) -> Result<SpatialId, String> {
    world.spawn_rigid(
        yard::practice_crate()?,
        Pose {
            translation: PRACTICE,
            ..Pose::IDENTITY
        },
        DVec3::ZERO,
    )
}

#[test]
fn practice_crate_is_a_full_size_lightweight_assembly() {
    let mut world = LogicWorld::default();
    let id = practice_crate(&mut world).unwrap();
    let body = world.snapshot(id).unwrap();
    assert_eq!(body.voxels.occupied_voxels(), 288);
    // 12 steel fittings, 56 edge cells and 220 timber-panel cells.
    assert_eq!(
        body.free_mass,
        Some((12. * 1_200. + 56. * 750. + 220. * 200.) / 512.)
    );
}

pub(super) struct Handle {
    target: SpatialId,
    revision: u64,
    issued_for: u64,
    distance: f64,
    turn: DQuat,
    delete: Option<Deletion>,
}

pub(super) struct PendingLock {
    target: SpatialId,
    locked: bool,
    issued_for: u64,
}

pub(super) const LOCK_NOTICE: &str = "已原位锁定";
const DELETE_TICKS: u64 = 48;

struct Deletion {
    started: u64,
    image: StructureGhost,
}

impl Deletion {
    fn progress(&self, now: u64) -> f32 {
        now.saturating_sub(self.started).min(DELETE_TICKS) as f32 / DELETE_TICKS as f32
    }
}

impl Handle {
    fn gripped<'a>(&self, states: &'a [SpatialSnapshot]) -> Option<(&'a SpatialSnapshot, Grip)> {
        let state = snapshot(states, self.target)?;
        if state.tick < self.issued_for || state.structure_revision != self.revision {
            return None;
        }
        Some((state, state.grip?))
    }

    fn delete_target<'a>(
        &self,
        states: &'a [SpatialSnapshot],
    ) -> Result<&'a SpatialSnapshot, &'static str> {
        let (state, _) = self.gripped(states).ok_or("请按住右键抓稳实体")?;
        state.check_object_edit()?;
        Ok(state)
    }

    fn begin_delete(&mut self, states: &[SpatialSnapshot], now: u64) -> Result<(), &'static str> {
        let state = self.delete_target(states)?;
        self.delete = Some(Deletion {
            started: now,
            image: preview::image(state),
        });
        Ok(())
    }

    fn advance_delete(&mut self, states: &[SpatialSnapshot], now: u64) -> Option<ObjectCommand> {
        let deletion = self.delete.as_ref()?;
        if self.delete_target(states).is_err() {
            self.delete = None;
            return None;
        }
        if now.saturating_sub(deletion.started) < DELETE_TICKS {
            return None;
        }
        self.delete = None;
        Some(ObjectCommand::Delete {
            target: self.target,
            revision: self.revision,
        })
    }
}

pub(super) struct Replica {
    sample: ObjectCopy,
    image: StructureGhost,
    pose: Pose,
    mass: f64,
    distance: f64,
    blocked: Option<&'static str>,
}

fn snapshot(states: &[SpatialSnapshot], target: SpatialId) -> Option<&SpatialSnapshot> {
    states.iter().find(|s| s.id == target)
}

impl Replica {
    fn pick(states: &[SpatialSnapshot], camera: &Camera) -> Result<Self, &'static str> {
        let sample = ObjectCopy::pick(states, camera.forward())?;
        let source = snapshot(states, sample.target()).ok_or("复制来源已移除")?;
        let point = source.pose.point(sample.local_point());
        let mut replica = Self {
            sample,
            image: preview::image(source),
            pose: source.pose,
            mass: source.object_mass().ok_or("请瞄准独立结构")?,
            distance: Grip::initial_distance(point.distance(camera.position)),
            blocked: None,
        };
        replica.update(states, camera)?;
        Ok(replica)
    }

    fn update(&mut self, states: &[SpatialSnapshot], camera: &Camera) -> Result<(), &'static str> {
        let source = snapshot(states, self.sample.target()).ok_or("复制来源已移除")?;
        if source.structure_revision != self.sample.revision() {
            return Err("原件已改变，请重新复制");
        }
        let point = camera.position + camera.forward() * self.distance;
        self.pose.translation = point - self.pose.rotation * self.sample.local_point();
        self.blocked = self.sample.preview(source, self.pose).err();
        Ok(())
    }

    fn placement(&self) -> Result<ObjectCommand, &'static str> {
        if let Some(reason) = self.blocked {
            return Err(reason);
        }
        Ok(ObjectCommand::Copy {
            sample: self.sample,
            pose: self.pose,
        })
    }
}

#[derive(PartialEq)]
pub(super) enum Sight {
    Unavailable(&'static str),
    Pending,
    Ready {
        mass: f64,
        range: f64,
    },
    Locked {
        mass: f64,
        range: f64,
    },
    Holding {
        mass: f64,
        range: f64,
        distance: f64,
        anchor: Option<[f32; 2]>,
    },
    Copying {
        mass: f64,
        distance: f64,
        blocked: Option<&'static str>,
    },
    Deleting {
        mass: f64,
        progress: f32,
        cells: u64,
        parts: usize,
    },
}

fn check_target(state: &SpatialSnapshot) -> Result<(), &'static str> {
    if state.object_mass().is_none() {
        return Err("固定结构不可抓取  ·  请先断开连接");
    }
    if state
        .player
        .and_then(|p| p.support)
        .is_some_and(|s| s.body == state.id.get())
    {
        return Err("不能抓取脚下的支撑");
    }
    Ok(())
}

impl Workshop {
    fn gravity_target(&self) -> Result<(&SpatialSnapshot, Hit), &'static str> {
        if self.debug_camera {
            return Err("按 F4 返回玩家视角");
        }
        let (state, hit) = self.hit().ok_or("请瞄准 16 m 内的独立结构")?;
        check_target(state)?;
        Ok((state, hit))
    }

    pub(super) fn gravity_sight(&self) -> Sight {
        if let Some(replica) = &self.replica {
            return Sight::Copying {
                mass: replica.mass,
                distance: replica.distance,
                blocked: replica.blocked,
            };
        }
        let Some(handle) = &self.held else {
            return match self.gravity_target() {
                Ok((state, hit)) if state.position_locked => Sight::Locked {
                    mass: state.object_mass().unwrap(),
                    range: hit.distance,
                },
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
        let Some((s, grip)) = handle.gripped(&self.states) else {
            return Sight::Unavailable("未抓取  ·  松开右键后重新抓取");
        };
        if let Some(deletion) = &handle.delete {
            return Sight::Deleting {
                mass: s.free_mass.unwrap(),
                progress: deletion.progress(self.tick),
                cells: s.voxels.occupied_voxels(),
                parts: s.parts.len(),
            };
        }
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

    fn lock_request(&self) -> Result<(&SpatialSnapshot, TractorInput), &'static str> {
        if let Some(handle) = &self.held {
            let state = snapshot(&self.states, handle.target).ok_or("结构已移除")?;
            if state.structure_revision != handle.revision
                || (state.tick >= handle.issued_for && state.grip.is_none())
            {
                return Err("未抓取  ·  松开右键后重新抓取");
            }
            state.check_position_lock()?;
            return Ok((state, TractorInput::LockHeld));
        }
        let (state, _) = self.gravity_target()?;
        state.check_position_lock()?;
        Ok((
            state,
            TractorInput::SetLocked {
                target: state.id,
                revision: state.structure_revision,
                direction: self.camera.forward(),
                locked: !state.position_locked,
            },
        ))
    }

    pub(super) fn toggle_position_lock(&mut self) -> GameResult {
        if self.debug_camera
            || self.replica.is_some()
            || self.held.as_ref().is_some_and(|h| h.delete.is_some())
        {
            return Ok(());
        }
        let (state, input) = match self.lock_request() {
            Ok(request) => request,
            Err(reason) => {
                self.notice = Some((self.tick + 60, reason));
                return Ok(());
            }
        };
        let target = state.id;
        let locked = !state.position_locked;
        let issued_for = self.tractor(input)?;
        self.pending_lock = Some(PendingLock {
            target,
            locked,
            issued_for,
        });
        self.held = None;
        self.scroll = PixelScroll::default();
        self.notice = None;
        Ok(())
    }

    pub(super) fn reconcile_position_lock(&mut self, states: &[SpatialSnapshot]) {
        let Some(request) = self.pending_lock.take_if(|p| self.tick >= p.issued_for) else {
            return;
        };
        if self.brush.tool != Tool::Gravity || !self.captured {
            return;
        }
        let message = match snapshot(states, request.target) {
            Some(s) if s.position_locked == request.locked => {
                if request.locked {
                    LOCK_NOTICE
                } else {
                    "已解除锁定"
                }
            }
            _ => "目标失效，请重新瞄准",
        };
        self.notice = Some((self.tick + 45, message));
    }

    pub(super) fn toggle_replica(&mut self) {
        self.scroll = PixelScroll::default();
        self.notice = None;
        if self.replica.take().is_some() {
            return;
        }
        if self.held.is_some() {
            self.cancel_delete();
            self.notice = Some((self.tick + 60, "请先松开右键，再瞄准原件复制"));
            return;
        }
        if self.debug_camera {
            self.notice = Some((self.tick + 60, "按 F4 返回玩家视角"));
            return;
        }
        match Replica::pick(&self.states, &self.camera) {
            Ok(replica) => self.replica = Some(replica),
            Err(reason) => self.notice = Some((self.tick + 60, reason)),
        }
    }

    pub(super) fn refresh_replica(&mut self) {
        if let Some(replica) = &mut self.replica
            && let Err(reason) = replica.update(&self.states, &self.camera)
        {
            self.replica = None;
            self.notice = Some((self.tick + 60, reason));
        }
    }

    pub(super) fn begin_delete(&mut self) {
        let Some(handle) = &mut self.held else {
            self.notice = Some((self.tick + 60, "请按住右键抓稳实体"));
            return;
        };
        self.notice = handle
            .begin_delete(&self.states, self.tick)
            .err()
            .map(|reason| (self.tick + 60, reason));
    }

    pub(super) fn cancel_delete(&mut self) {
        if let Some(handle) = &mut self.held {
            handle.delete = None;
        }
    }

    pub(super) fn update_gravity(&mut self, ctx: &Context) -> GameResult {
        if !ctx.keyboard.is_key_down(KeyCode::KeyX) || !ctx.mouse.is_button_down(MouseButton::Right)
        {
            self.cancel_delete();
            return Ok(());
        }
        self.advance_delete()
    }

    pub(super) fn advance_delete(&mut self) -> GameResult {
        if !self.captured || self.debug_camera || self.brush.tool != Tool::Gravity {
            self.cancel_delete();
            return Ok(());
        }
        if let Some(handle) = &mut self.held
            && let Some(command) = handle.advance_delete(&self.states, self.tick)
        {
            self.submit_object(command.into())?;
        }
        Ok(())
    }

    pub(super) fn start_grab(&mut self) -> GameResult {
        self.scroll = PixelScroll::default();
        self.notice = None;
        if self.replica.is_some() {
            self.refresh_replica();
            if let Some(replica) = &self.replica
                && let Ok(command) = replica.placement()
            {
                self.submit_object(command.into())?;
            }
            return Ok(());
        }
        let Ok((state, hit)) = self.gravity_target() else {
            return Ok(());
        };
        if state.position_locked {
            return Ok(());
        }
        let target = state.id;
        let revision = state.structure_revision;
        let issued_for = self.tractor(TractorInput::Grab {
            target,
            revision,
            direction: self.camera.forward(),
        })?;
        self.held = Some(Handle {
            target,
            revision,
            issued_for,
            distance: Grip::initial_distance(hit.distance),
            turn: DQuat::IDENTITY,
            delete: None,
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
        if let Some(distance) = self
            .held
            .as_mut()
            .map(|h| &mut h.distance)
            .or_else(|| self.replica.as_mut().map(|r| &mut r.distance))
        {
            *distance =
                (*distance + steps as f64 * 0.25).clamp(Grip::MIN_DISTANCE, Grip::MAX_DISTANCE);
        }
        self.aim_held()
    }

    pub(super) fn rotate_held(&mut self, dx: f64, dy: f64) -> GameResult {
        if let Some(turn) = self
            .held
            .as_mut()
            .map(|h| &mut h.turn)
            .or_else(|| self.replica.as_mut().map(|r| &mut r.pose.rotation))
        {
            let (s, c) = self.camera.yaw.sin_cos();
            let yaw = DQuat::from_rotation_z(-dx * 0.006);
            let pitch = DQuat::from_axis_angle(DVec3::new(s, -c, 0.), -dy * 0.006);
            *turn = (yaw * pitch * *turn).normalize();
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
        if self.replica.take().is_some() {
            self.scroll = PixelScroll::default();
            self.notice = None;
            return Ok(());
        }
        if self.held.as_ref().is_some_and(|h| h.delete.is_some()) {
            self.cancel_delete();
            return Ok(());
        }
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

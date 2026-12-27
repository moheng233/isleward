use super::*;

#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ObjectCopy {
    target: SpatialId,
    revision: u64,
    local_point: DVec3,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ObjectCommand {
    Copy { sample: ObjectCopy, pose: Pose },
    Delete { target: SpatialId, revision: u64 },
}

impl From<ObjectCommand> for Command {
    fn from(value: ObjectCommand) -> Self {
        Self::Object(value)
    }
}

impl SpatialSnapshot {
    pub fn object_mass(&self) -> Option<f64> {
        let body = self.bodies.body(self.id)?;
        (!body.prescribed || self.position_locked).then_some(body.mass.kg)
    }

    fn check_object_target(&self) -> Result<(), &'static str> {
        let player = self.player.as_ref().ok_or("请切换至玩家视角")?;
        if self.object_mass().is_none() {
            return Err("只能操作独立结构");
        }
        if player.support.is_some_and(|s| s.body == self.id.local) {
            return Err("不能操作脚下的支撑");
        }
        if self.reservations.export.is_some() {
            return Err("结构正在施工或焊接");
        }
        Ok(())
    }

    pub fn check_position_lock(&self) -> Result<(), &'static str> {
        self.check_object_target()?;
        if self.rotors.is_head(self.id) {
            return Err("请瞄准旋转轴的基座");
        }
        Ok(())
    }

    pub fn check_object_edit(&self) -> Result<(), &'static str> {
        self.check_object_target()?;
        if self.rotors.connected(self.id) {
            return Err("请先拆开旋转轴，再操作独立结构");
        }
        if self.active().len() != 0 {
            return Err("结构正在施工或焊接");
        }
        Ok(())
    }
}

impl ObjectCopy {
    pub fn pick(states: &[SpatialSnapshot], direction: DVec3) -> Result<Self, &'static str> {
        let eye = states
            .first()
            .and_then(|s| s.player.as_ref())
            .ok_or("请切换至玩家视角")?
            .eye();
        let direction = direction.try_normalize().ok_or("无效的瞄准方向")?;
        let (state, hit) = pick::pick_scene(states, eye, direction, Grip::REACH)
            .ok_or("请瞄准 16 m 内的独立结构")?;
        let sample = Self {
            target: state.id,
            revision: state.structure_revision,
            local_point: state.pose.local(eye + direction * hit.distance),
        };
        sample.check_source(state)?;
        Ok(sample)
    }

    pub fn target(self) -> SpatialId {
        self.target
    }

    pub fn revision(self) -> u64 {
        self.revision
    }

    pub fn local_point(self) -> DVec3 {
        self.local_point
    }

    pub fn check_source(self, source: &SpatialSnapshot) -> Result<(), &'static str> {
        if source.id != self.target || source.structure_revision != self.revision {
            return Err("原件已更改，请重新复制");
        }
        source.check_object_edit()?;
        let eye = source.player.as_ref().unwrap().eye();
        if !(1e-6..=Grip::REACH).contains(&eye.distance(source.pose.point(self.local_point))) {
            return Err("原件超出操作范围");
        }
        Ok(())
    }

    pub fn preview(self, source: &SpatialSnapshot, pose: Pose) -> Result<(), &'static str> {
        self.check_source(source)?;
        let player = source.player.as_ref().unwrap();
        if !source
            .bodies
            .grip_visible(player.eye(), source.id, source.pose.point(self.local_point))
        {
            return Err("原件已被遮挡");
        }
        if !valid_pose(pose)
            || !(0.0..=Grip::REACH).contains(&player.eye().distance(pose.point(self.local_point)))
        {
            return Err("副本超出操作范围");
        }
        if source.bodies.copy_blocked(self.target, pose, player) {
            return Err("副本与玩家或结构重叠");
        }
        Ok(())
    }
}

impl LogicWorld {
    pub(in crate::logic) fn accept_object(
        &mut self,
        command: ObjectCommand,
    ) -> Result<Acceptance, String> {
        match command {
            ObjectCommand::Copy { sample, pose } => self.copy_object(sample, pose)?,
            ObjectCommand::Delete { target, revision } => {
                self.check_delete(target, revision)?;
                self.despawn(target);
            }
        }
        Ok(Acceptance {
            transaction: None,
            count: 1,
        })
    }

    fn check_delete(&self, target: SpatialId, revision: u64) -> Result<(), &'static str> {
        let state = self.snapshot(target).ok_or("结构已移除")?;
        state.check_object_edit()?;
        if state.structure_revision != revision
            || !self.physics.tractor.holds(self, target, revision)
        {
            return Err("抓取已失效，取消删除");
        }
        Ok(())
    }

    fn copy_object(&mut self, sample: ObjectCopy, pose: Pose) -> Result<(), String> {
        sample.preview(&self.snapshot(sample.target).ok_or("原件已移除")?, pose)?;
        let id = self.next_spatial_id()?;
        let original = &self.entities[&sample.target];
        let body = original.simulation.rigid.as_ref().unwrap();
        let config = Configuration {
            voxels: original.config.voxels.fork(),
            parts: original.config.parts.duplicate(&mut self.ids)?,
            revision: 0,
        };
        let mut rigid =
            Rigid::compile(id, &config, body.anchor, body.topology.clone(), Some(body))?;
        rigid.body.pose = pose;
        self.publish_new(id, config, pose, Some(rigid));
        Ok(())
    }
}

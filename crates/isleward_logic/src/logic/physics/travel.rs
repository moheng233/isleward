use super::*;

#[cfg(test)]
mod tests;

pub const GATE_RADIUS: f64 = 20. * CELL;

pub fn standing_on_gate(player: &Character, island: SpatialId, center: DVec3) -> bool {
    let offset = player.feet - center;
    !player.flying()
        && player.support.is_some_and(|s| s.body == island.get())
        && offset.z.abs() < 1e-4
        && offset.truncate().length_squared() <= GATE_RADIUS * GATE_RADIUS
}

impl SpatialEntity {
    fn gate_support(&self, local_feet: DVec3) -> Result<IVec3, &'static str> {
        if !self.simulation.rigid.as_ref().is_some_and(Rigid::is_island) {
            return Err("航标必须设在已启用的岛上");
        }
        pick::floor_voxel(&self.config.voxels.snapshot(), local_feet).ok_or("航标脚下缺少支撑")
    }

    fn reserves_landing(&self, player: &Character) -> bool {
        let reservations = &self.agenda.reservations;
        if reservations.active().len() == 0 {
            return false;
        }
        let pose = self.simulation.pose;
        let bounds = player.bounds_in(pose);
        let cells = CellBox {
            min: (bounds.min / CELL).floor().as_ivec3(),
            max: (bounds.max / CELL).ceil().as_ivec3(),
        };
        if !cells.min.cmplt(cells.max).all() {
            return false;
        }
        let mut blocked = false;
        reservations.visit_reserved(cells, |cell| {
            let min = cell.as_dvec3() * CELL;
            blocked |= player.overlaps(pose, &Collider::cuboid(min, min + CELL));
        });
        blocked
    }
}

impl LogicWorld {
    pub fn register_workshop_gate(
        &mut self,
        id: SpatialId,
        local_feet: DVec3,
    ) -> Result<(), String> {
        let entity = self.entities.get(&id).ok_or("航标所在平台不存在")?;
        if !local_feet.is_finite() || !entity.simulation.pose.point(local_feet).is_finite() {
            return Err("航标坐标无效".into());
        }
        entity.gate_support(local_feet)?;
        if self.physics.workshop_gates.contains_key(&id) {
            return Err("该平台已有航标".into());
        }
        self.physics.workshop_gates.insert(id, local_feet);
        Ok(())
    }

    fn workshop_gate(&self, id: SpatialId) -> Result<(DVec3, IVec3), &'static str> {
        let local = *self.physics.workshop_gates.get(&id).ok_or("航标未登记")?;
        let entity = self.entities.get(&id).ok_or("航标所在平台不存在")?;
        let support = entity.gate_support(local)?;
        Ok((entity.simulation.pose.point(local), support))
    }

    pub(in crate::logic) fn accept_travel(
        &mut self,
        from: SpatialId,
        to: SpatialId,
    ) -> Result<Acceptance, String> {
        if from == to {
            return Err("请选择另一座平台".into());
        }
        if self.physics.last_travel_tick == Some(self.next_tick) {
            return Err("本刻已完成传送".into());
        }
        let previous = self.player().ok_or("未找到玩家")?;
        let (source, _) = self.workshop_gate(from)?;
        if !standing_on_gate(&previous, from, source) {
            return Err("请站在出发传送台上".into());
        }
        let (feet, support) = self.workshop_gate(to)?;
        let mut player = Character::new(feet);
        if self.physics.projection.overlaps_player(&player) {
            return Err("传送落点被占用".into());
        }
        let destination = &self.entities[&to];
        if destination.agenda.reservations.reserved(support)
            || !self.editing.is_empty()
                && self.entities.values().any(|e| e.reserves_landing(&player))
        {
            return Err("传送落点正在施工".into());
        }
        player.mass = previous.mass;
        player.max_force = previous.max_force;
        player.velocity = destination
            .simulation
            .rigid
            .as_ref()
            .unwrap()
            .body
            .velocity_at(feet);
        self.release_workshop_control();
        self.physics.tractor = tractor::Tractor::default();
        self.physics.player = Some(player);
        self.physics.last_travel_tick = Some(self.next_tick);
        Ok(Acceptance {
            transaction: None,
            count: 1,
        })
    }
}

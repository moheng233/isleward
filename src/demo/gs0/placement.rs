//! Single-order replay fixtures and a multi-order editor. No render clock or GPU
//! acknowledgement participates in this state transition.
use super::*;
use voxel::model::PreparedEdit;

pub(crate) mod agenda;
pub(crate) mod fleet;
mod transaction;
pub(crate) use transaction::Change;
use transaction::{Animation, Modification};

pub(crate) const START: u64 = 90;
pub(crate) const DURATION: u64 = 30;
pub(crate) const DUE: u64 = START + DURATION;
pub(crate) const REMOVE_START: u64 = 150;
const PULSE_TICKS: u64 = 20;
pub(crate) const CELL: IVec3 = IVec3::new(0, 4, 31);
pub(crate) const BLOCK: Symbol = Symbol::new(Shape::Full as u8, 31);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Action {
    Place,
    Dismantle,
    /// An authoritative destruction decision, not every nonlethal hit.
    Destroy,
}

impl Action {
    pub(crate) fn event(self) -> &'static str {
        match self {
            Self::Place => "place_voxel",
            Self::Dismantle => "dismantle_voxel",
            Self::Destroy => "destroy_voxel",
        }
    }

    fn duration(self) -> u64 {
        match self {
            Self::Place | Self::Dismantle => DURATION,
            Self::Destroy => 3 * PULSE_TICKS,
        }
    }

    pub(crate) fn final_tick(self) -> u64 {
        if self == Self::Place {
            DUE
        } else {
            REMOVE_START + self.duration()
        }
    }

    pub(crate) fn final_revision(self) -> u64 {
        if self == Self::Place { 2 } else { 3 }
    }

    fn permitted(self, model: &VoxelModel, cell: IVec3) -> bool {
        match self {
            Self::Place => available(model, cell),
            Self::Dismantle | Self::Destroy => !model.symbol_at(cell).is_air(),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Patch {
    pub min: IVec3,
    pub side: i32,
}

impl From<IVec3> for Patch {
    fn from(min: IVec3) -> Self {
        Self { min, side: 1 }
    }
}

impl Patch {
    fn cells(self) -> impl Iterator<Item = IVec3> {
        (0..self.side)
            .flat_map(move |y| (0..self.side).map(move |x| self.min + IVec3::new(x, y, 0)))
    }
}

pub(crate) struct Order {
    owner: LogicalEntityId,
    modification: Modification,
    edit: PreparedEdit,
}

fn available(model: &VoxelModel, cell: IVec3) -> bool {
    cell.z > i32::MIN
        && model.symbol_at(cell).is_air()
        && !model.symbol_at(cell - IVec3::Z).is_air()
}

impl Order {
    fn accept(
        entity: &mut LogicEntity,
        patch: impl Into<Patch>,
        start: u64,
        action: Action,
    ) -> Result<Self, String> {
        let mut modification = Modification::new(start, action)?;
        let patch = patch.into();
        if !patch
            .cells()
            .all(|cell| action.permitted(&entity.model, cell))
        {
            return Err(format!("invalid {action:?} target"));
        }
        for cell in patch.cells() {
            modification.accept(cell, entity.model.symbol_at(cell), BLOCK);
        }
        let mut edit = entity.model.begin_edit();
        for change in &modification.changes {
            edit.set(change.cell, change.after)
                .map_err(|e| format!("{action:?}: {e:?}"))?;
        }
        Ok(Self {
            owner: entity.identity,
            modification,
            edit: edit.prepare().ok_or("order did not change content")?,
        })
    }

    fn request(
        slot: &mut Option<Self>,
        entity: &mut LogicEntity,
        patch: impl Into<Patch>,
        tick: u64,
        action: Action,
    ) -> Result<(), String> {
        let patch = patch.into();
        if let Some(old) = slot {
            if old.owner != entity.identity
                || old.patch() != patch
                || tick >= old.deadline()
                || !std::sync::Arc::ptr_eq(old.edit.base(), &entity.model.snapshot())
            {
                return Err("conflicting or expired order".into());
            }
            if old.action() == action {
                return Ok(());
            }
            if (old.action(), action) != (Action::Dismantle, Action::Destroy) {
                return Err("cannot replace active order".into());
            }
        }
        *slot = Some(Self::accept(entity, patch, tick, action)?);
        Ok(())
    }

    pub(crate) fn action(&self) -> Action {
        self.modification.action
    }

    pub(crate) fn deadline(&self) -> u64 {
        self.modification.due
    }

    // The all-or-nothing replay fixture accepts only solid square layers.
    pub(crate) fn patch(&self) -> Patch {
        let (min, max) = self.modification.bounds();
        Patch {
            min,
            side: max.x - min.x + 1,
        }
    }

    pub(crate) fn animation(&self, tick: u64) -> Option<Animation<'_>> {
        self.modification.animation(tick)
    }

    pub(crate) fn flash(&self, tick: u64) -> f32 {
        self.animation(tick).map_or(0., |a| a.flash)
    }

    pub(crate) fn prepared(&self) -> &PreparedEdit {
        &self.edit
    }

    // One writer, one reservation in this fixture. Clearing the slot cancels
    // the order. A conflicting edit invalidates it rather than rebasing silently.
    fn advance(slot: &mut Option<Self>, entity: &mut LogicEntity, tick: u64) -> Result<(), String> {
        let Some(order) = slot.as_ref() else {
            return Ok(());
        };
        if order.owner != entity.identity
            || !std::sync::Arc::ptr_eq(order.edit.base(), &entity.model.snapshot())
        {
            *slot = None;
            return Err("staged edit predecessor changed".into());
        }
        if tick < order.deadline() {
            return Ok(());
        }
        let order = slot.take().unwrap();
        if tick != order.deadline()
            || !order
                .modification
                .changes
                .iter()
                .all(|change| order.action().permitted(&entity.model, change.cell))
            || !order.edit.try_publish(&mut entity.model)
        {
            return Err("staged edit failed at authority deadline".into());
        }
        Ok(())
    }
}

pub(crate) fn step(
    route: Action,
    pending: &mut Option<Order>,
    replay: &mut Replay,
    world: &mut DemoWorld,
    camera: &mut Camera,
    tick: u64,
) -> Result<(), String> {
    replay.advance(world, camera, tick, LAST_TICK, false)?;
    let ship = &mut world.entities[SHIP_INDEX];
    if (60..=route.final_tick() + 60).contains(&tick) {
        let offset = DVec3::new(0.31, 0.52, 0.34);
        let center = (CELL.as_dvec3() + DVec3::splat(0.5)) / 8.0;
        camera.position = ship.pose.transform_point(center + offset);
        let d = ship.pose.transform_normal(-offset);
        camera.yaw = d.y.atan2(d.x);
        camera.pitch = d.z.atan2(d.x.hypot(d.y));
    }
    if tick == START {
        Order::request(pending, ship, CELL, tick, Action::Place)?;
    } else if tick == REMOVE_START && route != Action::Place {
        Order::request(pending, ship, CELL, tick, route)?;
    }
    Order::advance(pending, ship, tick)?;
    let removed = route != Action::Place && tick >= route.final_tick();
    let expected = if tick < DUE || removed {
        Symbol::AIR
    } else {
        BLOCK
    };
    if ship.model.symbol_at(CELL) != expected
        || ship.model.version() != 1 + u64::from(tick >= DUE) + u64::from(removed)
    {
        return Err(format!(
            "wrong authoritative placement state at tick {tick}"
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scheduled_placement_is_invisible_until_due_without_any_renderer() {
        let (mut replay, mut world, mut camera) = Replay::new_world(DVec3::ZERO).unwrap();
        let before = world.entities[SHIP_INDEX].model.snapshot();
        let mut pending = None;
        for tick in 0..=LAST_TICK {
            step(
                Action::Place,
                &mut pending,
                &mut replay,
                &mut world,
                &mut camera,
                tick,
            )
            .unwrap();
            let model = &world.entities[SHIP_INDEX].model;
            assert_eq!(pending.is_some(), (START..DUE).contains(&tick));
            assert_eq!(
                model.occupied_voxels(),
                before.occupied_voxels() + u64::from(tick >= DUE)
            );
            assert_eq!(
                std::sync::Arc::ptr_eq(&model.snapshot(), &before),
                tick < DUE
            );
        }
    }

    #[test]
    fn cancellation_support_loss_and_owner_reuse_never_restore_old_work() {
        let (_, mut world, _) = Replay::new_world(DVec3::ZERO).unwrap();
        let ship = &mut world.entities[SHIP_INDEX];
        let mut pending = Some(Order::accept(ship, CELL, START, Action::Place).unwrap());
        drop(pending.take());
        Order::advance(&mut pending, ship, DUE).unwrap();
        assert_eq!(ship.model.version(), 1);
        pending = Some(Order::accept(ship, CELL, START, Action::Place).unwrap());
        ship.identity.0 += 1;
        assert!(Order::advance(&mut pending, ship, DUE).is_err());
        assert!(pending.is_none());
        pending = Some(Order::accept(ship, CELL, START, Action::Place).unwrap());
        let mut damage = ship.model.begin_edit();
        damage.set(CELL - IVec3::Z, Symbol::AIR).unwrap();
        damage.publish();
        assert!(Order::advance(&mut pending, ship, DUE).is_err());
        assert!(pending.is_none());
        assert!(Order::accept(ship, CELL, DUE, Action::Place).is_err());
        assert!(ship.model.symbol_at(CELL).is_air());
        assert_eq!(ship.model.version(), 2);
    }

    #[test]
    fn teardown_keeps_the_exact_block_until_due_without_a_renderer() {
        for (route, end) in [(Action::Dismantle, 180), (Action::Destroy, 210)] {
            let (mut replay, mut world, mut camera) = Replay::new_world(DVec3::ZERO).unwrap();
            let mut slot = None;
            let mut base = None;
            let mut peaks = Vec::new();
            for tick in 0..=LAST_TICK {
                step(route, &mut slot, &mut replay, &mut world, &mut camera, tick).unwrap();
                let m = &world.entities[SHIP_INDEX].model;
                if tick == DUE {
                    base = Some(m.snapshot());
                }
                if (REMOVE_START..end).contains(&tick) {
                    assert!(std::sync::Arc::ptr_eq(
                        &m.snapshot(),
                        base.as_ref().unwrap()
                    ));
                    let order = slot.as_ref().unwrap();
                    assert!(order.prepared().candidate().symbol_at(CELL).is_air());
                    if order.flash(tick) == 1.0 {
                        peaks.push(tick);
                    }
                }
                if tick >= end {
                    assert!(slot.is_none());
                    assert!(m.symbol_at(CELL).is_air());
                    assert_eq!(m.version(), 3);
                }
            }
            assert_eq!(
                peaks,
                if route == Action::Destroy {
                    vec![150, 170, 190]
                } else {
                    vec![]
                }
            );
        }
    }

    #[test]
    fn destruction_preempts_dismantle_once_and_repeated_hits_do_not_extend_it() {
        let (_, mut world, _) = Replay::new_world(DVec3::ZERO).unwrap();
        let ship = &mut world.entities[SHIP_INDEX];
        let mut slot = None;
        assert!(Order::request(&mut slot, ship, CELL, 0, Action::Destroy).is_err());
        Order::request(&mut slot, ship, CELL, START, Action::Place).unwrap();
        Order::advance(&mut slot, ship, DUE).unwrap();
        Order::request(&mut slot, ship, CELL, 150, Action::Dismantle).unwrap();
        let abandoned = slot.as_ref().unwrap().edit.candidate().clone();
        Order::request(&mut slot, ship, CELL, 160, Action::Destroy).unwrap();
        assert!(Order::request(&mut slot, ship, CELL, 161, Action::Dismantle).is_err());
        Order::advance(&mut slot, ship, 180).unwrap();
        Order::request(&mut slot, ship, CELL, 219, Action::Destroy).unwrap();
        assert_eq!(ship.model.symbol_at(CELL), BLOCK);
        Order::advance(&mut slot, ship, 220).unwrap();
        assert!(slot.is_none());
        assert_eq!(ship.model.version(), 3);
        assert!(!std::sync::Arc::ptr_eq(&abandoned, &ship.model.snapshot()));
        assert!(ship.model.symbol_at(CELL).is_air());
    }
}

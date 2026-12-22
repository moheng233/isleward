use super::{Action, IVec3, Modification, Symbol};
use crate::{
    logic::{Configuration, SpatialId, StructureCommand, TransactionId, weld::WeldPreview},
    part::{
        Blocks, CellBox, Directory, MAX_BUCKETS, PartChange, PartDefinitions, PartInstance, PartKey,
    },
};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};
use voxel::model::{I3Ops, PreparedEdit};

mod prepared;
use prepared::Prepared;

type CellOwners = BTreeMap<[i32; 3], u64>;

#[derive(Default, Clone)]
struct Owners(BTreeMap<[i32; 3], Arc<CellOwners>>);

impl Owners {
    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    fn get(&self, cell: &[i32; 3]) -> Option<&u64> {
        self.0
            .get(&IVec3::from_array(*cell).block().to_array())?
            .get(cell)
    }

    fn insert(&mut self, cell: [i32; 3], id: u64) {
        let block = IVec3::from_array(cell).block().to_array();
        Arc::make_mut(self.0.entry(block).or_default()).insert(cell, id);
    }

    fn remove(&mut self, cell: &[i32; 3]) {
        let block = IVec3::from_array(*cell).block().to_array();
        if let Some(owners) = self.0.get_mut(&block) {
            Arc::make_mut(owners).remove(cell);
            if owners.is_empty() {
                self.0.remove(&block);
            }
        }
    }

    fn any_in(&self, bounds: CellBox, mut test: impl FnMut(IVec3) -> bool) -> bool {
        if self.is_empty() {
            return false;
        }
        let blocks = Blocks::from(bounds);
        let range = [bounds.min.x, i32::MIN, i32::MIN]..[bounds.max.x, i32::MIN, i32::MIN];
        let mut in_block = |owners: &CellOwners| {
            owners.range(range.clone()).any(|(&cell, _)| {
                let cell = IVec3::from_array(cell);
                bounds.contains(cell) && test(cell)
            })
        };
        if blocks.count() > MAX_BUCKETS {
            return self
                .0
                .range(blocks.x_range())
                .any(|(&block, owners)| blocks.contains(block.into()) && in_block(owners));
        }
        blocks.iter().any(|block| {
            self.0
                .get(&block.to_array())
                .is_some_and(|owners| in_block(owners))
        })
    }
}

#[derive(Default, Clone)]
pub(crate) struct Reservations {
    pub(crate) export: Option<TransactionId>,
    orders: BTreeMap<u64, Arc<Modification>>,
    migrated: BTreeMap<u64, SpatialId>,
    part_only: BTreeSet<(u64, u64)>,
    owner: Owners,
    removals: BTreeMap<PartKey, u64>,
    installs: Directory,
}

impl Reservations {
    pub fn iter(&self) -> impl Iterator<Item = (u64, &Modification)> {
        self.orders.iter().map(|(&id, tx)| (id, tx.as_ref()))
    }

    pub fn origin(&self, serial: u64, current: SpatialId) -> SpatialId {
        self.migrated.get(&serial).copied().unwrap_or(current)
    }

    pub fn active(&self) -> impl ExactSizeIterator<Item = &Modification> {
        self.orders.values().map(Arc::as_ref)
    }

    pub fn reserved(&self, cell: IVec3) -> bool {
        self.export.is_some()
            || self.owner.get(&cell.to_array()).is_some()
            || self.installing_at(cell).is_some()
    }

    pub fn overlaps(&self, b: CellBox) -> bool {
        self.export.is_some() || self.owner.any_in(b, |_| true) || self.installs.overlaps(b)
    }

    pub(crate) fn visit_reserved(&self, bounds: CellBox, mut visit: impl FnMut(IVec3)) {
        if self.export.is_some() {
            bounds.cells().for_each(visit);
            return;
        }
        self.owner.any_in(bounds, |cell| {
            visit(cell);
            false
        });
        self.installs.visit_occupied(bounds, |_, intersection| {
            intersection.cells().for_each(&mut visit);
        });
    }

    pub fn removing(&self, key: PartKey) -> bool {
        self.removals.contains_key(&key)
    }

    pub fn installing_at(&self, cell: IVec3) -> Option<&PartInstance> {
        if self.installs.len() == 0 {
            return None;
        }
        self.installs
            .in_block(cell.block())
            .find(|p| p.occupancy().any(|b| b.contains(cell)))
    }

    fn can_replace(&self, owner: u64, action: Action, tick: u64) -> bool {
        let old = &self.orders[&owner];
        old.action == Action::Dismantle && action == Action::Destroy && old.due > tick
    }

    pub fn order(&self, serial: u64) -> Option<&Modification> {
        self.orders.get(&serial).map(Arc::as_ref)
    }

    fn retire(&mut self, id: u64, mut removed: impl FnMut(PartKey)) -> usize {
        let tx = self.orders.remove(&id).unwrap();
        self.migrated.remove(&id);
        self.part_only.remove(&(tx.due, id));
        for change in &tx.changes {
            self.owner.remove(&change.cell.to_array());
        }
        for change in &tx.parts {
            match change {
                PartChange::Remove(p) => {
                    self.removals.remove(&p.key());
                    removed(p.key());
                }
                PartChange::Install(p) => self.installs.remove(p).expect("reserved installation"),
            }
        }
        tx.changes.len() + tx.parts.len()
    }
}

#[derive(Default)]
pub(crate) struct Agenda {
    serial: u64,
    pub rejected: u64,
    pub reservations: Arc<Reservations>,
    next_voxel: Option<Prepared>,
    next_part: Option<Prepared>,
    withdrawn: Vec<(u64, Option<SpatialId>)>,
}

impl Agenda {
    pub fn sequence_after(&mut self, serial: u64) {
        self.serial = serial;
    }

    pub fn preview_physical(&mut self, config: &mut Configuration) -> Option<u64> {
        let (id, tx) = self
            .reservations
            .iter()
            .min_by_key(|(id, tx)| (tx.due, *id))?;
        let (slot, other) = if tx.changes.is_empty() {
            (&mut self.next_part, &mut self.next_voxel)
        } else {
            (&mut self.next_voxel, &mut self.next_part)
        };
        *other = None;
        if !slot
            .as_ref()
            .is_some_and(|p| p.matches(config) && p.ids == [id])
        {
            *slot = Prepared::build(config, &[(id, tx)], None).ok();
        }
        Some(tx.due)
    }

    pub fn project(
        &mut self,
        config: &Configuration,
        id: u64,
        mut blocked: impl FnMut(IVec3, Symbol) -> bool,
    ) -> Result<(Configuration, usize), String> {
        let mut candidate = config.clone();
        let mut order = self.reservations.orders[&id].clone();
        let mut previous = [&mut self.next_voxel, &mut self.next_part]
            .into_iter()
            .find_map(|slot| slot.take_if(|p| p.ids == [id] && p.matches(config)));
        if order.atomic {
            if order
                .changes
                .iter()
                .any(|c| !c.after.is_air() && blocked(c.cell, c.after))
            {
                return Err("structure intersects another body".into());
            }
        } else {
            let mut valid = |c: &super::Change| {
                config.voxels.symbol_at(c.cell) == c.before
                    && (c.after.is_air()
                        || (config.parts.current.occupant(c.cell).is_none()
                            && !blocked(c.cell, c.after)))
            };
            if let Some(first) = order.changes.iter().position(|c| !valid(c)) {
                previous = None;
                let cells = &mut Arc::make_mut(&mut order).changes;
                let mut i = 0;
                cells.retain(|c| {
                    let keep = i < first || (i > first && valid(c));
                    i += 1;
                    keep
                });
                if cells.is_empty() {
                    return Err("no valid brush cells at deadline".into());
                }
            }
        }
        let count = order.changes.len() + order.parts.len();
        let edit = match previous {
            Some(p) => p,
            None => Prepared::build(&mut candidate, &[(id, &order)], None)
                .map_err(|(_, reason)| reason)?,
        };
        edit.publish(&mut candidate)?;
        Ok((candidate, count))
    }

    pub fn finish_order(&mut self, id: u64, removed: impl FnMut(PartKey)) {
        self.invalidate(id);
        Arc::make_mut(&mut self.reservations).retire(id, removed);
    }

    pub fn transfer(&mut self, id: u64, from: SpatialId, destination: &mut Self) {
        let order = self.reservations.orders[&id].clone();
        let origin = self.reservations.origin(id, from);
        self.finish_order(id, |_| {});
        let r = Arc::make_mut(&mut destination.reservations);
        if order.changes.is_empty() {
            r.part_only.insert((order.due, id));
        }
        for c in &order.changes {
            r.owner.insert(c.cell.to_array(), id);
        }
        for p in &order.parts {
            match p {
                PartChange::Remove(p) => {
                    r.removals.insert(p.key(), id);
                }
                PartChange::Install(p) => {
                    r.installs.insert(p).expect("disjoint source reservations")
                }
            }
        }
        r.migrated.insert(id, origin);
        r.orders.insert(id, order);
    }

    pub fn pending(&self) -> Option<&PreparedEdit> {
        self.next_voxel.as_ref()?.edit.as_ref()
    }

    pub fn pending_parts(&self) -> Option<&Arc<crate::part::PartVersion>> {
        [&self.next_voxel, &self.next_part]
            .into_iter()
            .flatten()
            .filter(|p| p.parts.is_some())
            .min_by_key(|p| p.priority())?
            .parts
            .as_ref()
    }

    fn invalidate(&mut self, id: u64) {
        for slot in [&mut self.next_voxel, &mut self.next_part] {
            if slot.as_ref().is_some_and(|p| p.ids.contains(&id)) {
                *slot = None;
            }
        }
    }

    pub fn serial(&self) -> u64 {
        self.serial
    }

    pub fn prepared_due(&self) -> Option<u64> {
        let due = [&self.next_voxel, &self.next_part]
            .into_iter()
            .flatten()
            .map(|p| p.due)
            .min();
        debug_assert_eq!(due, self.reservations.active().map(Modification::due).min());
        due
    }

    pub fn cancel(&mut self, id: u64) -> Result<(), String> {
        let order = self.reservations.order(id).ok_or("inactive transaction")?;
        if order.action == Action::Destroy {
            return Err("destruction is not cancellable".into());
        }
        self.invalidate(id);
        Arc::make_mut(&mut self.reservations).retire(id, |_| {});
        Ok(())
    }

    fn supersede(&mut self, owners: BTreeSet<u64>, cells: &BTreeSet<[i32; 3]>) {
        for id in owners {
            self.invalidate(id);
            let r = Arc::make_mut(&mut self.reservations);
            let tx = r.orders.get_mut(&id).unwrap();
            if !tx.atomic {
                Arc::make_mut(tx).changes.retain(|c| {
                    if !cells.contains(&c.cell.to_array()) {
                        return true;
                    }
                    r.owner.remove(&c.cell.to_array());
                    false
                });
                if !tx.changes.is_empty() {
                    continue;
                }
            }
            self.withdrawn.push((id, r.migrated.get(&id).copied()));
            r.retire(id, |_| {});
        }
    }

    pub fn structure(
        &mut self,
        config: &mut Configuration,
        tick: u64,
        command: StructureCommand,
        definitions: &PartDefinitions,
        ids: &mut isleward_ecs::IdSource,
    ) -> Result<usize, String> {
        if command.install.is_empty() && command.remove.is_empty() && command.voxels.is_empty() {
            return Err("empty structure order".into());
        }
        if command.action != Action::Place
            && (!command.install.is_empty() || command.voxels.iter().any(|c| !c.after.is_air()))
        {
            return Err("removal cannot install new content".into());
        }
        let id = self.serial.checked_add(1).ok_or("order id overflow")?;
        let mut tx = Modification::new(tick, command.action)?;
        tx.atomic = true;
        let mut cells = BTreeSet::new();
        let mut superseded = BTreeSet::new();
        for change in command.voxels {
            if self.reservations.installing_at(change.cell).is_some()
                || !cells.insert(change.cell.to_array())
            {
                return Err("reserved or duplicate voxel".into());
            }
            if let Some(&owner) = self.reservations.owner.get(&change.cell.to_array()) {
                if !self.reservations.can_replace(owner, tx.action, tick) {
                    return Err("voxel reserved".into());
                }
                superseded.insert(owner);
            }
            tx.changes.push(change);
        }
        for key in command.remove {
            if let Some(&owner) = self.reservations.removals.get(&key) {
                if !self.reservations.can_replace(owner, tx.action, tick) {
                    return Err("part already reserved".into());
                }
                superseded.insert(owner);
            }
            let p = config
                .parts
                .current
                .get(key)
                .ok_or("unknown part on this structure")?;
            tx.parts.push(PartChange::Remove(p.clone()));
        }
        for placement in command.install {
            let p = definitions.instantiate(ids, placement)?;
            if p.occupancy().any(|b| self.reservations.overlaps(b)) {
                return Err("part space reserved".into());
            }
            tx.parts.push(PartChange::Install(p));
        }
        let prepared = Prepared::build(config, &[(id, &tx)], None).map_err(|(_, msg)| msg)?;
        self.supersede(superseded, &cells);
        Ok(self.enqueue(id, tx, prepared))
    }

    pub fn weld(
        &mut self,
        config: &mut Configuration,
        tick: u64,
        serial: u64,
        preview: WeldPreview,
    ) -> Result<usize, String> {
        let mut tx = Modification::new(tick, Action::Place)?;
        tx.atomic = true;
        tx.weld = Some(preview.command);
        tx.changes = preview.voxels;
        tx.parts = preview.parts.into_iter().map(PartChange::Install).collect();
        let prepared = Prepared::build(config, &[(serial, &tx)], None).map_err(|(_, msg)| msg)?;
        Ok(self.enqueue(serial, tx, prepared))
    }

    fn enqueue(&mut self, id: u64, tx: Modification, prepared: Prepared) -> usize {
        let count = tx.changes.len() + tx.parts.len();
        let r = Arc::make_mut(&mut self.reservations);
        if tx.changes.is_empty() {
            r.part_only.insert((tx.due, id));
            if r.part_only.first() == Some(&(tx.due, id)) {
                self.next_part = Some(prepared);
            }
        } else if r.owner.is_empty() || self.next_voxel.as_ref().is_some_and(|p| tx.due < p.due) {
            self.next_voxel = Some(prepared);
        }
        for change in &tx.changes {
            r.owner.insert(change.cell.to_array(), id);
        }
        for change in &tx.parts {
            match change {
                PartChange::Remove(p) => {
                    r.removals.insert(p.key(), id);
                }
                PartChange::Install(p) => r.installs.insert(p).expect("validated layout"),
            }
        }
        r.orders.insert(id, Arc::new(tx));
        self.serial = id;
        count
    }

    /// Brush semantics: skip occupied placement cells, empty removal cells and
    /// conflicts. Destruction supersedes dismantling only where they intersect.
    pub fn request(
        &mut self,
        config: &Configuration,
        tick: u64,
        action: Action,
        material: Symbol,
        cells: impl IntoIterator<Item = IVec3>,
    ) -> Result<usize, String> {
        let mut transaction = Modification::new(tick, action)?;
        if !material.is_valid() {
            return Err("invalid voxel symbol".into());
        }
        if action == Action::Place && material.is_air() {
            return Err("empty placement".into());
        }
        let id = self.serial.checked_add(1).ok_or("order id overflow")?;
        let mut superseded = BTreeSet::new();
        let mut contested = BTreeSet::new();
        for cell in cells {
            let key = cell.to_array();
            let before = config.voxels.symbol_at(cell);
            if before.is_air() != (action == Action::Place) {
                continue;
            }
            if action == Action::Place
                && (config.parts.current.occupant(cell).is_some()
                    || self.reservations.installing_at(cell).is_some())
            {
                continue;
            }
            if let Some(&owner) = self.reservations.owner.get(&key) {
                if owner == id
                    || !self.reservations.can_replace(owner, action, tick)
                    || !contested.insert(key)
                {
                    continue;
                }
                superseded.insert(owner);
            } else {
                Arc::make_mut(&mut self.reservations).owner.insert(key, id);
            }
            transaction.accept(cell, before, material);
        }
        self.supersede(superseded, &contested);
        for cell in contested {
            Arc::make_mut(&mut self.reservations).owner.insert(cell, id);
        }
        let count = transaction.changes.len();
        if count != 0 {
            if self.next_voxel.as_ref().is_some_and(|p| {
                transaction.due < p.due
                    || (transaction.due == p.due && !self.reservations.orders[&p.ids[0]].atomic)
            }) {
                self.next_voxel = None;
            }
            self.serial = id;
            Arc::make_mut(&mut self.reservations)
                .orders
                .insert(id, Arc::new(transaction));
        }
        Ok(count)
    }

    fn prepare_voxels(&mut self, config: &mut Configuration) -> Result<(), (u64, String)> {
        if self.reservations.owner.is_empty()
            || self.next_voxel.as_ref().is_some_and(|p| p.matches(config))
        {
            return Ok(());
        }
        let mut previous = self.next_voxel.take();
        let orders = &self.reservations.orders;
        let (first, due) = orders
            .iter()
            .filter(|(_, tx)| !tx.changes.is_empty())
            .map(|(&id, tx)| (id, tx.due))
            .min_by_key(|&(id, due)| (due, id))
            .expect("reserved voxel without an order");
        if orders[&first].atomic {
            self.next_voxel = Some(Prepared::build(
                config,
                &[(first, &orders[&first])],
                previous,
            )?);
            return Ok(());
        }
        let ids: Vec<_> = orders
            .range(first..)
            .filter(|(_, order)| order.due == due)
            .take_while(|(_, order)| !order.atomic)
            .map(|(&id, _)| id)
            .collect();
        for &id in &ids {
            let order = &self.reservations.orders[&id];
            let valid = |c: &super::Change| {
                config.voxels.symbol_at(c.cell) == c.before
                    && config.parts.current.occupant(c.cell).is_none()
            };
            if order.changes.iter().all(valid) {
                continue;
            }
            let r = Arc::make_mut(&mut self.reservations);
            let tx = Arc::make_mut(r.orders.get_mut(&id).unwrap());
            tx.changes.retain(|c| {
                if valid(c) {
                    return true;
                }
                r.owner.remove(&c.cell.to_array());
                false
            });
            if tx.changes.is_empty() {
                return Err((id, "stale brush".into()));
            }
            previous = None;
        }
        let group: Vec<_> = ids
            .into_iter()
            .map(|id| (id, self.reservations.orders[&id].as_ref()))
            .collect();
        self.next_voxel = Some(Prepared::build(config, &group, previous)?);
        Ok(())
    }

    fn prepare_next(&mut self, config: &mut Configuration) -> Result<(), (u64, String)> {
        self.prepare_voxels(config)?;
        if let Some(&(_, id)) = self.reservations.part_only.first()
            && self.next_part.as_ref().is_none_or(|p| !p.matches(config))
        {
            let tx = &self.reservations.orders[&id];
            self.next_part = Some(Prepared::build(config, &[(id, tx)], None)?);
        }
        Ok(())
    }

    pub fn settle(
        &mut self,
        config: &mut Configuration,
        tick: u64,
        mut report: impl FnMut(u64, Result<u64, String>),
        mut detached: impl FnMut(PartKey),
    ) -> Result<usize, String> {
        let mut committed = 0;
        while !self.reservations.orders.is_empty() {
            if let Err((id, reason)) = self.prepare_next(config) {
                self.invalidate(id);
                Arc::make_mut(&mut self.reservations).retire(id, |_| {});
                self.rejected += 1;
                report(id, Err(reason));
                continue;
            }
            let next = match (&self.next_voxel, &self.next_part) {
                (None, None) => unreachable!("active order without a candidate"),
                (Some(v), Some(p)) if v.priority() < p.priority() => &mut self.next_voxel,
                (_, Some(_)) => &mut self.next_part,
                (_, None) => &mut self.next_voxel,
            };
            let Some(candidate) = next.take_if(|p| p.due <= tick) else {
                break;
            };
            let finished = candidate.publish(config)?;
            let reservations = Arc::make_mut(&mut self.reservations);
            for id in finished {
                committed += reservations.retire(id, &mut detached);
                report(id, Ok(config.revision));
            }
        }
        Ok(committed)
    }

    pub fn withdrawn(&mut self) -> impl Iterator<Item = (u64, Option<SpatialId>)> + '_ {
        self.withdrawn.drain(..)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use voxel::{Face, MaterialId, Ramp, Spin};

    const BLOCK: Symbol = Symbol::cube(31);

    impl Agenda {
        fn advance(&mut self, config: &mut Configuration, tick: u64) -> Result<usize, String> {
            self.settle(config, tick, |_, _| {}, |_| {})
        }
    }

    #[test]
    fn animations_borrow_accepted_writes_not_input_boxes_or_deadline_cohorts() {
        let mut model = Configuration::default();
        let mut a = Agenda::default();
        let mut e = model.voxels.begin_edit();
        e.set(IVec3::X, BLOCK).unwrap();
        e.publish();
        let slope = Symbol::new(
            Ramp::builder().base(Face::NegX).build().id(),
            MaterialId(24),
        );
        let cells = [IVec3::ZERO, IVec3::X, IVec3::X * 2, IVec3::ZERO];
        assert_eq!(
            a.request(&model, 10, Action::Place, slope, cells).unwrap(),
            2
        );
        assert_eq!(
            a.request(&model, 10, Action::Place, BLOCK, [IVec3::Y])
                .unwrap(),
            1
        );
        assert_eq!(
            a.request(&model, 10, Action::Place, BLOCK, cells).unwrap(),
            0
        );
        a.advance(&mut model, 10).unwrap();
        assert_eq!(a.reservations.active().len(), 2);
        let future = a.pending().unwrap().candidate().clone();
        for tx in a.reservations.active() {
            assert!(tx.animation(9).is_none() && tx.animation(40).is_none());
            let fx = tx.animation(25).unwrap();
            assert_eq!(fx.progress, 0.5);
            assert!(std::ptr::eq(fx.changes, tx.changes.as_slice()));
            for c in fx.changes {
                assert!(c.before.is_air() && c.cell != IVec3::X);
                assert_eq!(future.symbol_at(c.cell), c.after);
            }
        }
        assert_eq!(a.advance(&mut model, 40).unwrap(), 3);
        assert_eq!(a.reservations.active().len(), 0);
        assert!(a.reservations.owner.is_empty());
        assert!(Arc::ptr_eq(&future, &model.voxels.snapshot()));
    }

    #[test]
    fn partial_preemption_transfers_only_the_actual_damage_and_never_restarts() {
        let mut model = Configuration::default();
        let mut a = Agenda::default();
        let mut e = model.voxels.begin_edit();
        let slope = Symbol::new(
            Ramp::builder().spin(Spin::Deg180).build().id(),
            MaterialId(25),
        );
        for i in 0..10 {
            e.set(IVec3::X * i, slope).unwrap();
        }
        e.publish();
        a.request(
            &model,
            0,
            Action::Dismantle,
            BLOCK,
            (0..10).map(|i| IVec3::X * i),
        )
        .unwrap();
        a.advance(&mut model, 0).unwrap();
        let hit = [IVec3::X * 3, IVec3::X * 7];
        assert_eq!(
            a.request(&model, 5, Action::Destroy, BLOCK, hit).unwrap(),
            2
        );
        assert_eq!(
            a.request(&model, 6, Action::Destroy, BLOCK, hit).unwrap(),
            0
        );
        a.advance(&mut model, 6).unwrap();
        let tx: Vec<_> = a.reservations.active().collect();
        assert_eq!(tx.len(), 2);
        let remaining = tx[0].animation(15).unwrap();
        assert_eq!(remaining.progress, 0.5);
        assert_eq!(remaining.changes.len(), 8);
        assert!(remaining.changes.iter().all(|c| !hit.contains(&c.cell)));
        let damage = tx[1].animation(15).unwrap();
        assert_eq!(damage.changes.len(), 2);
        assert!(
            damage
                .changes
                .iter()
                .all(|c| hit.contains(&c.cell) && c.before == slope && c.after.is_air())
        );
        let peaks: Vec<_> = (0..=65)
            .filter(|&t| tx[1].animation(t).is_some_and(|fx| fx.flash == 1.))
            .collect();
        assert_eq!(peaks, [5, 25, 45]);
        assert_eq!(a.advance(&mut model, 30).unwrap(), 8);
        assert!(
            hit.iter()
                .all(|&c| a.reservations.reserved(c) && model.voxels.symbol_at(c) == slope)
        );
        assert_eq!(a.advance(&mut model, 65).unwrap(), 2);
        assert!(a.reservations.owner.is_empty() && a.reservations.orders.is_empty());
    }

    #[test]
    fn promotion_to_wide_slots_commits_the_whole_cohort() {
        let mut model = Configuration::default();
        let mut a = Agenda::default();
        let mut e = model.voxels.begin_edit();
        for x in 0..32 {
            e.set(IVec3::X * x, Symbol::cube(x as u8)).unwrap();
        }
        e.publish();
        let outside = IVec3::NEG_X;
        let inside = IVec3::Y;
        let symbol = Symbol::cube(200);
        a.request(&model, 2, Action::Place, symbol, [outside, inside])
            .unwrap();
        a.request(&model, 2, Action::Place, BLOCK, [IVec3::X * 64])
            .unwrap();
        assert_eq!(a.advance(&mut model, 2).unwrap(), 0);
        assert_eq!(a.rejected, 0);
        assert!(a.reservations.reserved(outside) && a.reservations.reserved(inside));
        assert_eq!(a.reservations.active().len(), 2);
        assert_eq!(a.advance(&mut model, 32).unwrap(), 3);
        assert_eq!(model.voxels.symbol_at(outside), symbol);
        assert_eq!(model.voxels.symbol_at(inside), symbol);
        assert_eq!(model.voxels.symbol_at(IVec3::X * 64), BLOCK);
        assert!(a.reservations.owner.is_empty());
    }

    #[test]
    fn invalid_symbol_cannot_reserve_or_partially_commit_a_brush() {
        let mut model = Configuration::default();
        let mut a = Agenda::default();
        let [outside, inside] = [IVec3::NEG_X, IVec3::Y];
        let invalid = Symbol(0xffff);
        assert!(
            a.request(&model, 2, Action::Place, invalid, [outside, inside])
                .is_err()
        );
        assert!(a.reservations.owner.is_empty() && a.reservations.orders.is_empty());
        a.request(&model, 2, Action::Place, BLOCK, [outside, inside])
            .unwrap();
        let reservations = Arc::make_mut(&mut a.reservations);
        Arc::make_mut(reservations.orders.values_mut().next().unwrap()).changes[1].after = invalid;
        a.request(&model, 2, Action::Place, BLOCK, [IVec3::X * 64])
            .unwrap();
        a.advance(&mut model, 2).unwrap();
        assert_eq!(a.rejected, 1);
        assert!(!a.reservations.reserved(outside) && !a.reservations.reserved(inside));
        assert_eq!(a.reservations.active().len(), 1);
        assert_eq!(a.advance(&mut model, 32).unwrap(), 1);
        assert!(
            model.voxels.symbol_at(outside).is_air() && model.voxels.symbol_at(inside).is_air()
        );
        assert_eq!(model.voxels.symbol_at(IVec3::X * 64), BLOCK);
    }

    #[test]
    fn independent_orders_share_a_version_and_do_not_starve_earlier_work() {
        let mut model = Configuration::default();
        let mut a = Agenda::default();
        for x in 0..100 {
            assert_eq!(
                a.request(&model, 1, Action::Place, BLOCK, [IVec3::X * x])
                    .unwrap(),
                1
            );
        }
        a.advance(&mut model, 1).unwrap();
        let planned = a.pending().unwrap().candidate().clone();
        for t in 2..=30 {
            a.request(&model, t, Action::Place, BLOCK, [IVec3::Y * t as i32])
                .unwrap();
            a.advance(&mut model, t).unwrap();
            assert_eq!(model.voxels.occupied_voxels(), 0);
        }
        assert_eq!(a.advance(&mut model, 31).unwrap(), 100);
        assert!(Arc::ptr_eq(&planned, &model.voxels.snapshot()));
        assert_eq!(model.voxels.version(), 1);
        assert_eq!(a.advance(&mut model, 60).unwrap(), 29);
        assert_eq!(
            (model.voxels.occupied_voxels(), model.voxels.version()),
            (129, 30)
        );
    }

    #[test]
    fn overlap_and_stale_reads_only_cancel_intersecting_cells() {
        let mut model = Configuration::default();
        let mut a = Agenda::default();
        let area = [IVec3::ZERO, IVec3::X, IVec3::Y, IVec3::Z];
        a.request(&model, 0, Action::Place, BLOCK, area).unwrap();
        a.advance(&mut model, 30).unwrap();
        a.request(&model, 30, Action::Dismantle, BLOCK, area)
            .unwrap();
        a.advance(&mut model, 30).unwrap();
        a.request(&model, 32, Action::Destroy, BLOCK, [IVec3::X])
            .unwrap();
        assert_eq!(
            a.request(&model, 34, Action::Destroy, BLOCK, [IVec3::X])
                .unwrap(),
            0
        );
        a.advance(&mut model, 35).unwrap();
        let other = Symbol::cube(4);
        let mut e = model.voxels.begin_edit();
        e.set(IVec3::Y, other).unwrap();
        e.prepare().unwrap().try_publish(&mut model.voxels);
        assert_eq!(a.advance(&mut model, 60).unwrap(), 2);
        assert_eq!(a.reservations.active().next().unwrap().due, 92);
        assert_eq!(a.advance(&mut model, 92).unwrap(), 1);
        assert_eq!(model.voxels.symbol_at(IVec3::Y), other);
    }
}

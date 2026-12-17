//! One authoritative writer. A reservation is local to a cell; the renderable
//! successor is the union of the earliest deadline, never a speculative write.
use super::{Action, IVec3, Modification, Symbol};
use std::{collections::BTreeMap, sync::Arc};
use voxel::{VoxelModel, model::PreparedEdit};

pub(crate) struct Agenda {
    serial: u64,
    pub rejected: u64,
    pub model: VoxelModel,
    orders: BTreeMap<u64, Modification>,
    // Exclusion index only. No duplicate changes, actions, or deadlines here.
    owner: BTreeMap<[i32; 3], u64>,
    next: Option<(u64, PreparedEdit)>,
}

impl Agenda {
    pub fn new(model: VoxelModel) -> Self {
        Self {
            serial: 0,
            rejected: 0,
            model,
            orders: BTreeMap::new(),
            owner: BTreeMap::new(),
            next: None,
        }
    }

    pub fn active(&self) -> impl ExactSizeIterator<Item = &Modification> {
        self.orders.values()
    }

    pub fn reserved(&self, cell: IVec3) -> bool {
        self.owner.contains_key(&cell.to_array())
    }

    fn retire(&mut self, id: u64) {
        for change in self.orders.remove(&id).unwrap().changes {
            self.owner.remove(&change.cell.to_array());
        }
    }

    pub fn pending(&self) -> Option<&(u64, PreparedEdit)> {
        self.next.as_ref()
    }

    /// Brush semantics: skip occupied placement cells, empty removal cells and
    /// conflicts. Destruction supersedes dismantling only where they intersect.
    pub fn request(
        &mut self,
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
        let mut replaced = false;
        for cell in cells {
            let key = cell.to_array();
            let before = self.model.symbol_at(cell);
            if before.is_air() != (action == Action::Place) {
                continue;
            }
            if let Some(&owner) = self.owner.get(&key) {
                if owner == id {
                    continue;
                }
                let old = &self.orders[&owner];
                if (old.action, action) != (Action::Dismantle, Action::Destroy) || old.due <= tick {
                    continue;
                }
                if self.next.as_ref().is_some_and(|(at, _)| *at == old.due) {
                    self.next = None;
                }
                replaced = true;
            }
            self.owner.insert(key, id);
            transaction.accept(cell, before, material);
        }
        if replaced {
            self.orders.retain(|old, tx| {
                tx.changes
                    .retain(|c| self.owner[&c.cell.to_array()] == *old);
                !tx.changes.is_empty()
            });
        }
        let count = transaction.changes.len();
        if count != 0 {
            if self
                .next
                .as_ref()
                .is_some_and(|(at, _)| transaction.due <= *at)
            {
                self.next = None;
            }
            self.serial = id;
            self.orders.insert(id, transaction);
        }
        Ok(count)
    }

    /// Call after input and on every fixed tick, including catch-up ticks.
    /// Retire stale reads locally. Even if multiple deadlines elapsed, each
    /// cohort still consumes exactly one version in its original order.
    pub fn advance(&mut self, tick: u64) -> Result<usize, String> {
        let mut committed = 0;
        'cohorts: loop {
            if let Some((_, candidate)) = &self.next
                && !Arc::ptr_eq(candidate.base(), &self.model.snapshot())
            {
                self.next = None;
            }
            if self.next.is_none() {
                self.orders.retain(|_, tx| {
                    tx.changes.retain(|c| {
                        if self.model.symbol_at(c.cell) == c.before {
                            return true;
                        }
                        self.owner.remove(&c.cell.to_array());
                        false
                    });
                    !tx.changes.is_empty()
                });
                let Some(due) = self.orders.values().map(|r| r.due).min() else {
                    break;
                };
                let mut edit = self.model.begin_edit();
                for place in [false, true] {
                    for (&id, tx) in &self.orders {
                        if tx.due != due || (tx.action == Action::Place) != place {
                            continue;
                        }
                        for change in &tx.changes {
                            if let Err(error) = edit.set(change.cell, change.after) {
                                eprintln!("reservation {id} rejected: {error:?}");
                                self.retire(id);
                                self.rejected += 1;
                                continue 'cohorts;
                            }
                        }
                    }
                }
                self.next = Some((due, edit.prepare().ok_or("empty reservation cohort")?));
            }
            if self.next.as_ref().unwrap().0 > tick {
                break;
            }
            let (due, candidate) = self.next.take().unwrap();
            if !candidate.try_publish(&mut self.model) {
                return Err("stale reservation cohort".into());
            }
            let finished: Vec<_> = self
                .orders
                .iter()
                .filter_map(|(&id, tx)| (tx.due == due).then_some(id))
                .collect();
            for id in finished {
                committed += self.orders[&id].changes.len();
                self.retire(id);
            }
        }
        Ok(committed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use voxel::{Face, MaterialId, Ramp, Spin};

    const BLOCK: Symbol = Symbol::cube(31);

    #[test]
    fn animations_borrow_accepted_writes_not_input_boxes_or_deadline_cohorts() {
        let mut a = Agenda::new(VoxelModel::empty());
        let mut e = a.model.begin_edit();
        e.set(IVec3::X, BLOCK).unwrap();
        e.publish();
        let slope = Symbol::new(
            Ramp::builder().base(Face::NegX).build().id(),
            MaterialId(24),
        );
        let cells = [IVec3::ZERO, IVec3::X, IVec3::X * 2, IVec3::ZERO];
        assert_eq!(a.request(10, Action::Place, slope, cells).unwrap(), 2);
        assert_eq!(a.request(10, Action::Place, BLOCK, [IVec3::Y]).unwrap(), 1);
        assert_eq!(a.request(10, Action::Place, BLOCK, cells).unwrap(), 0);
        a.advance(10).unwrap();
        assert_eq!(a.active().len(), 2);
        let future = a.pending().unwrap().1.candidate().clone();
        for tx in a.active() {
            assert!(tx.animation(9).is_none() && tx.animation(40).is_none());
            let fx = tx.animation(25).unwrap();
            assert_eq!(fx.progress, 0.5);
            assert!(std::ptr::eq(fx.changes, tx.changes.as_slice()));
            for c in fx.changes {
                assert!(c.before.is_air() && c.cell != IVec3::X);
                assert_eq!(future.symbol_at(c.cell), c.after);
            }
        }
        assert_eq!(a.advance(40).unwrap(), 3);
        assert_eq!(a.active().len(), 0);
        assert!(a.owner.is_empty());
        assert!(Arc::ptr_eq(&future, &a.model.snapshot()));
    }

    #[test]
    fn partial_preemption_transfers_only_the_actual_damage_and_never_restarts() {
        let mut a = Agenda::new(VoxelModel::empty());
        let mut e = a.model.begin_edit();
        let slope = Symbol::new(
            Ramp::builder().spin(Spin::Deg180).build().id(),
            MaterialId(25),
        );
        for i in 0..10 {
            e.set(IVec3::X * i, slope).unwrap();
        }
        e.publish();
        a.request(0, Action::Dismantle, BLOCK, (0..10).map(|i| IVec3::X * i))
            .unwrap();
        a.advance(0).unwrap();
        let hit = [IVec3::X * 3, IVec3::X * 7];
        assert_eq!(a.request(5, Action::Destroy, BLOCK, hit).unwrap(), 2);
        assert_eq!(a.request(6, Action::Destroy, BLOCK, hit).unwrap(), 0);
        a.advance(6).unwrap();
        let tx: Vec<_> = a.active().collect();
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
        assert_eq!(a.advance(30).unwrap(), 8);
        assert!(
            hit.iter()
                .all(|&c| a.reserved(c) && a.model.symbol_at(c) == slope)
        );
        assert_eq!(a.advance(65).unwrap(), 2);
        assert!(a.owner.is_empty() && a.orders.is_empty());
    }

    #[test]
    fn promotion_to_wide_slots_commits_the_whole_cohort() {
        let mut a = Agenda::new(VoxelModel::empty());
        let mut e = a.model.begin_edit();
        for x in 0..32 {
            e.set(IVec3::X * x, Symbol::cube(x as u8)).unwrap();
        }
        e.publish();
        let outside = IVec3::NEG_X;
        let inside = IVec3::Y;
        let symbol = Symbol::cube(200);
        a.request(2, Action::Place, symbol, [outside, inside])
            .unwrap();
        a.request(2, Action::Place, BLOCK, [IVec3::X * 64]).unwrap();
        assert_eq!(a.advance(2).unwrap(), 0);
        assert_eq!(a.rejected, 0);
        assert!(a.reserved(outside) && a.reserved(inside));
        assert_eq!(a.active().len(), 2);
        assert_eq!(a.advance(32).unwrap(), 3);
        assert_eq!(a.model.symbol_at(outside), symbol);
        assert_eq!(a.model.symbol_at(inside), symbol);
        assert_eq!(a.model.symbol_at(IVec3::X * 64), BLOCK);
        assert!(a.owner.is_empty());
    }

    #[test]
    fn invalid_symbol_cannot_reserve_or_partially_commit_a_brush() {
        let mut a = Agenda::new(VoxelModel::empty());
        let [outside, inside] = [IVec3::NEG_X, IVec3::Y];
        let invalid = Symbol(0xffff);
        assert!(
            a.request(2, Action::Place, invalid, [outside, inside])
                .is_err()
        );
        assert!(a.owner.is_empty() && a.orders.is_empty());
        a.request(2, Action::Place, BLOCK, [outside, inside])
            .unwrap();
        a.orders.values_mut().next().unwrap().changes[1].after = invalid;
        a.request(2, Action::Place, BLOCK, [IVec3::X * 64]).unwrap();
        a.advance(2).unwrap();
        assert_eq!(a.rejected, 1);
        assert!(!a.reserved(outside) && !a.reserved(inside));
        assert_eq!(a.active().len(), 1);
        assert_eq!(a.advance(32).unwrap(), 1);
        assert!(a.model.symbol_at(outside).is_air() && a.model.symbol_at(inside).is_air());
        assert_eq!(a.model.symbol_at(IVec3::X * 64), BLOCK);
    }

    #[test]
    fn independent_orders_share_a_version_and_do_not_starve_earlier_work() {
        let mut a = Agenda::new(VoxelModel::empty());
        for x in 0..100 {
            assert_eq!(
                a.request(1, Action::Place, BLOCK, [IVec3::X * x]).unwrap(),
                1
            );
        }
        a.advance(1).unwrap();
        let planned = a.pending().unwrap().1.candidate().clone();
        for t in 2..=30 {
            a.request(t, Action::Place, BLOCK, [IVec3::Y * t as i32])
                .unwrap();
            a.advance(t).unwrap();
            assert_eq!(a.model.occupied_voxels(), 0);
        }
        assert_eq!(a.advance(31).unwrap(), 100);
        assert!(Arc::ptr_eq(&planned, &a.model.snapshot()));
        assert_eq!(a.model.version(), 1);
        assert_eq!(a.advance(60).unwrap(), 29);
        assert_eq!((a.model.occupied_voxels(), a.model.version()), (129, 30));
    }

    #[test]
    fn overlap_and_stale_reads_only_cancel_intersecting_cells() {
        let mut a = Agenda::new(VoxelModel::empty());
        let area = [IVec3::ZERO, IVec3::X, IVec3::Y, IVec3::Z];
        a.request(0, Action::Place, BLOCK, area).unwrap();
        a.advance(30).unwrap();
        a.request(30, Action::Dismantle, BLOCK, area).unwrap();
        a.advance(30).unwrap();
        a.request(32, Action::Destroy, BLOCK, [IVec3::X]).unwrap();
        assert_eq!(
            a.request(34, Action::Destroy, BLOCK, [IVec3::X]).unwrap(),
            0
        );
        a.advance(35).unwrap();
        let other = Symbol::cube(4);
        let mut e = a.model.begin_edit();
        e.set(IVec3::Y, other).unwrap();
        e.prepare().unwrap().try_publish(&mut a.model);
        assert_eq!(a.advance(60).unwrap(), 2);
        assert_eq!(a.active().next().unwrap().due, 92);
        assert_eq!(a.advance(92).unwrap(), 1);
        assert_eq!(a.model.symbol_at(IVec3::Y), other);
    }
}

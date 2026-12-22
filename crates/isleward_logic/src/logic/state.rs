use super::{LogicWorld, PartInstance, PartKey, SpatialEntity, SpatialId, SpatialSnapshot};
use isleward_ecs::DueIndex;
use std::collections::BTreeMap;

#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PartRef {
    parent: SpatialId,
    key: PartKey,
}

impl PartRef {
    pub fn parent(self) -> SpatialId {
        self.parent
    }

    pub fn key(self) -> PartKey {
        self.key
    }
}

impl SpatialSnapshot {
    pub fn part_ref(&self, key: PartKey) -> Option<PartRef> {
        self.parts.get(key)?;
        Some(PartRef {
            parent: self.id,
            key,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Health {
    pub current: u32,
    pub limit: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Deadline {
    due: u64,
    serial: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HealthCheck {
    target: PartRef,
    deadline: Deadline,
}

impl HealthCheck {
    pub fn target(self) -> PartRef {
        self.target
    }

    pub fn due(self) -> u64 {
        self.deadline.due
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StateCounts {
    pub health_rows: usize,
    pub checks: usize,
    pub editing: usize,
}

#[derive(Default)]
pub(super) struct PartState {
    health: BTreeMap<PartKey, Health>,
    checks: BTreeMap<PartKey, Deadline>,
}

#[derive(Default)]
pub(super) struct CheckQueue {
    last: u64,
    due: DueIndex<(u64, PartRef)>,
}

impl CheckQueue {
    pub(super) fn first_tick(&self) -> Option<u64> {
        self.due.first_tick()
    }

    pub(super) fn clear_index(&mut self) {
        self.due = DueIndex::default();
    }

    fn insert(&mut self, target: PartRef, at: Deadline) {
        self.due.insert(at.due, (at.serial, target));
    }

    fn remove(&mut self, target: PartRef, at: Deadline) {
        self.due.remove(at.due, (at.serial, target));
    }
}

impl PartState {
    pub(super) fn transfer(
        &mut self,
        from: SpatialId,
        to: SpatialId,
        key: PartKey,
        destination: &mut Self,
        queue: &mut CheckQueue,
    ) {
        if let Some(value) = self.health.remove(&key) {
            destination.health.insert(key, value);
        }
        if let Some(at) = self.checks.remove(&key) {
            queue.remove(PartRef { parent: from, key }, at);
            destination.checks.insert(key, at);
            queue.insert(PartRef { parent: to, key }, at);
        }
    }

    pub(super) fn detach(&mut self, parent: SpatialId, key: PartKey, queue: &mut CheckQueue) {
        self.health.remove(&key);
        if let Some(at) = self.checks.remove(&key) {
            queue.remove(PartRef { parent, key }, at);
        }
    }

    pub(super) fn detach_all(&self, parent: SpatialId, queue: &mut CheckQueue) {
        for (&key, &at) in &self.checks {
            queue.remove(PartRef { parent, key }, at);
        }
    }

    pub(super) fn reindex(&self, parent: SpatialId, queue: &mut CheckQueue) {
        for (&key, &at) in &self.checks {
            queue.insert(PartRef { parent, key }, at);
        }
    }
}

impl SpatialEntity {
    fn initial_health(&self, key: PartKey) -> Result<Health, &'static str> {
        let part = self
            .config
            .parts
            .current
            .get(key)
            .ok_or("stale attachment")?;
        let limit = part.kind().initial_health().ok_or("part has no health")?;
        Ok(Health {
            current: limit,
            limit,
        })
    }

    fn health(&self, key: PartKey) -> Result<Health, &'static str> {
        let initial = self.initial_health(key)?;
        Ok(self
            .simulation
            .parts
            .health
            .get(&key)
            .copied()
            .unwrap_or(initial))
    }
}

impl LogicWorld {
    pub fn attachments(
        &self,
        parent: SpatialId,
    ) -> Option<impl Iterator<Item = (PartRef, &PartInstance)>> {
        let parts = &self.entities.get(&parent)?.config.parts.current;
        Some(parts.iter().map(move |part| {
            (
                PartRef {
                    parent,
                    key: part.key(),
                },
                part,
            )
        }))
    }

    pub fn part_ref(&self, parent: SpatialId, key: PartKey) -> Option<PartRef> {
        let target = PartRef { parent, key };
        self.part(target)?;
        Some(target)
    }

    pub fn part(&self, target: PartRef) -> Option<&PartInstance> {
        self.entities
            .get(&target.parent)?
            .config
            .parts
            .current
            .get(target.key)
    }

    pub fn health(&self, target: PartRef) -> Result<Health, &'static str> {
        self.entities
            .get(&target.parent)
            .ok_or("stale parent")?
            .health(target.key)
    }

    pub fn set_health(&mut self, target: PartRef, value: Health) -> Result<(), &'static str> {
        let entity = self
            .entities
            .get_mut(&target.parent)
            .ok_or("stale parent")?;
        let initial = entity.initial_health(target.key)?;
        if value.limit == 0 || value.current > value.limit {
            return Err("invalid health");
        }
        let rows = &mut entity.simulation.parts.health;
        if value == initial {
            rows.remove(&target.key);
        } else {
            rows.insert(target.key, value);
        }
        Ok(())
    }

    pub fn schedule_health_check(
        &mut self,
        target: PartRef,
        due: u64,
    ) -> Result<HealthCheck, &'static str> {
        let entity = self
            .entities
            .get_mut(&target.parent)
            .ok_or("stale parent")?;
        entity.initial_health(target.key)?;
        if !(self.next_tick..u64::MAX).contains(&due) {
            return Err("unreachable deadline");
        }
        let serial = self
            .checks
            .last
            .checked_add(1)
            .ok_or("health check id overflow")?;
        let deadline = Deadline { due, serial };
        self.checks.last = serial;
        if let Some(old) = entity.simulation.parts.checks.insert(target.key, deadline) {
            self.checks.remove(target, old);
        }
        self.checks.insert(target, deadline);
        Ok(HealthCheck { target, deadline })
    }

    pub fn cancel_health_check(&mut self, ticket: HealthCheck) -> bool {
        let HealthCheck { target, deadline } = ticket;
        let Some(entity) = self.entities.get_mut(&target.parent) else {
            return false;
        };
        let checks = &mut entity.simulation.parts.checks;
        if checks.get(&target.key) != Some(&deadline) {
            return false;
        }
        checks.remove(&target.key);
        self.checks.remove(target, deadline);
        true
    }

    pub(super) fn run_checks(&mut self, tick: u64) -> Vec<(HealthCheck, Health)> {
        let mut results = Vec::new();
        while let Some((due, (serial, target))) = self.checks.due.pop_due(tick) {
            let entity = self.entities.get_mut(&target.parent).expect("live parent");
            let deadline = Deadline { due, serial };
            assert_eq!(
                entity.simulation.parts.checks.remove(&target.key),
                Some(deadline)
            );
            let value = entity.health(target.key).expect("live health capability");
            results.push((HealthCheck { target, deadline }, value));
        }
        results
    }

    pub fn state_counts(&self) -> StateCounts {
        StateCounts {
            health_rows: self
                .entities
                .values()
                .map(|e| e.simulation.parts.health.len())
                .sum(),
            checks: self.checks.due.len(),
            editing: self.editing.len(),
        }
    }
}

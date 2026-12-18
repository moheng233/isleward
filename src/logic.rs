use crate::placement::{
    Action, Modification,
    agenda::{Agenda, Reservations},
};
use glam::{DQuat, DVec3, IVec3};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};
use voxel::{ModelVersion, Symbol, VoxelModel};

pub mod realtime;

#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SpatialId(u64);

impl SpatialId {
    pub fn get(self) -> u64 {
        self.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    pub translation: DVec3,
    pub rotation: DQuat,
}

impl Pose {
    pub const IDENTITY: Self = Self {
        translation: DVec3::ZERO,
        rotation: DQuat::IDENTITY,
    };
}

struct Configuration {
    voxels: VoxelModel,
    revision: u64,
}

struct Simulation {
    pose: Pose,
}

struct SpatialEntity {
    config: Configuration,
    simulation: Simulation,
    agenda: Agenda,
}

pub struct EditCommand {
    pub target: SpatialId,
    pub action: Action,
    pub material: Symbol,
    pub cells: Vec<IVec3>,
}

pub struct TickReport {
    pub tick: u64,
    pub accepted: Vec<Result<usize, String>>,
    pub committed: usize,
}

pub struct SpatialSnapshot {
    pub id: SpatialId,
    pub tick: u64,
    pub structure_revision: u64,
    pub pose: Pose,
    pub voxels: Arc<ModelVersion>,
    pub candidate: Option<Arc<ModelVersion>>,
    pub rejected: u64,
    reservations: Arc<Reservations>,
}

impl SpatialSnapshot {
    pub fn active(&self) -> impl ExactSizeIterator<Item = &Modification> {
        self.reservations.active()
    }

    pub fn reserved(&self, cell: IVec3) -> bool {
        self.reservations.reserved(cell)
    }
}

#[derive(Default)]
pub struct LogicWorld {
    next_tick: u64,
    last_id: u64,
    entities: BTreeMap<SpatialId, SpatialEntity>,
    editing: BTreeSet<SpatialId>,
}

impl LogicWorld {
    pub fn spawn(&mut self, voxels: VoxelModel, pose: Pose) -> Result<SpatialId, String> {
        if !pose.translation.is_finite()
            || !pose.rotation.is_finite()
            || (pose.rotation.length_squared() - 1.).abs() > 1e-12
        {
            return Err("invalid spatial pose".into());
        }
        // IDs are never recycled, including after a despawn at the same position.
        self.last_id = self.last_id.checked_add(1).ok_or("spatial id overflow")?;
        let id = SpatialId(self.last_id);
        self.entities.insert(
            id,
            SpatialEntity {
                config: Configuration {
                    voxels,
                    revision: 0,
                },
                simulation: Simulation { pose },
                agenda: Agenda::default(),
            },
        );
        Ok(id)
    }

    pub fn despawn(&mut self, id: SpatialId) -> bool {
        self.editing.remove(&id);
        self.entities.remove(&id).is_some()
    }

    pub fn snapshot(&self, id: SpatialId) -> Option<SpatialSnapshot> {
        let entity = self.entities.get(&id)?;
        Some(SpatialSnapshot {
            id,
            tick: self.next_tick.saturating_sub(1),
            structure_revision: entity.config.revision,
            pose: entity.simulation.pose,
            voxels: entity.config.voxels.snapshot(),
            candidate: entity
                .agenda
                .pending()
                .map(|(_, edit)| edit.candidate().clone()),
            rejected: entity.agenda.rejected,
            reservations: entity.agenda.reservations.clone(),
        })
    }

    pub fn next_tick(&self) -> u64 {
        self.next_tick
    }

    fn accept(&mut self, command: EditCommand) -> Result<usize, String> {
        let entity = self
            .entities
            .get_mut(&command.target)
            .ok_or("unknown spatial entity")?;
        let count = entity.agenda.request(
            &entity.config.voxels,
            self.next_tick,
            command.action,
            command.material,
            command.cells,
        )?;
        if count != 0 {
            self.editing.insert(command.target);
        }
        Ok(count)
    }

    pub fn step(
        &mut self,
        commands: impl IntoIterator<Item = EditCommand>,
    ) -> Result<TickReport, String> {
        let tick = self.next_tick;
        let next = tick.checked_add(1).ok_or("simulation tick overflow")?;
        let accepted = commands
            .into_iter()
            .map(|command| self.accept(command))
            .collect();
        let mut committed = 0;
        for id in &self.editing {
            let entity = self.entities.get_mut(id).expect("live edit target");
            let count = entity.agenda.advance(&mut entity.config.voxels, tick)?;
            if count != 0 {
                entity.config.revision += 1;
                committed += count;
            }
        }
        self.editing
            .retain(|id| self.entities[id].agenda.pending().is_some());
        self.next_tick = next;
        Ok(TickReport {
            tick,
            accepted,
            committed,
        })
    }

    pub fn advance_before(&mut self, tick: u64) -> Result<(), String> {
        if tick < self.next_tick {
            return Err(format!(
                "tick {tick} already settled; next tick is {}",
                self.next_tick
            ));
        }
        while self.next_tick < tick {
            self.step([])?;
        }
        Ok(())
    }
}

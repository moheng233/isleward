use crate::part::{
    PartDefinition, PartKey, PartModel, PartRegistry, PartType, PartVersion, Placement,
};
use crate::placement::{
    Action, Change, Modification,
    agenda::{Agenda, Reservations},
};
use glam::{DQuat, DVec3, IVec3};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};
use voxel::{ModelVersion, Symbol, VoxelModel};

pub mod pick;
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

#[derive(Default)]
pub(crate) struct Configuration {
    pub voxels: VoxelModel,
    pub parts: PartModel,
    pub revision: u64,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransactionId {
    pub(crate) target: SpatialId,
    pub(crate) serial: u64,
}

#[derive(Clone, Debug)]
pub struct StructureCommand {
    pub target: SpatialId,
    pub action: Action,
    pub voxels: Vec<Change>,
    pub remove: Vec<PartKey>,
    pub install: Vec<Placement>,
}

pub enum Command {
    Brush(EditCommand),
    Structure(StructureCommand),
    Cancel(TransactionId),
}

impl From<EditCommand> for Command {
    fn from(value: EditCommand) -> Self {
        Self::Brush(value)
    }
}

impl From<StructureCommand> for Command {
    fn from(value: StructureCommand) -> Self {
        Self::Structure(value)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Acceptance {
    pub transaction: Option<TransactionId>,
    pub count: usize,
}

pub struct CommandReport {
    pub tick: u64,
    pub accepted: Vec<Result<Acceptance, String>>,
    pub committed: usize,
    pub outcomes: Vec<Outcome>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    Committed(TransactionId, u64),
    Cancelled(TransactionId),
    Rejected(TransactionId, String),
}

pub struct TickReport {
    pub tick: u64,
    pub accepted: Vec<Result<usize, String>>,
    pub committed: usize,
    pub outcomes: Vec<Outcome>,
}

pub struct SpatialSnapshot {
    pub id: SpatialId,
    pub tick: u64,
    pub structure_revision: u64,
    pub pose: Pose,
    pub voxels: Arc<ModelVersion>,
    pub parts: Arc<PartVersion>,
    pub candidate: Option<Arc<ModelVersion>>,
    pub part_candidate: Option<Arc<PartVersion>>,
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

    pub fn transaction(&self, id: TransactionId) -> Option<&Modification> {
        if self.id != id.target {
            return None;
        }
        self.reservations.order(id.serial)
    }
}

#[derive(Default)]
pub struct LogicWorld {
    next_tick: u64,
    last_id: u64,
    last_part: u64,
    registry: PartRegistry,
    entities: BTreeMap<SpatialId, SpatialEntity>,
    editing: BTreeSet<SpatialId>,
}

impl LogicWorld {
    pub fn registry(&self) -> &PartRegistry {
        &self.registry
    }

    pub fn register_part(&mut self, name: &str, data: PartDefinition) -> Result<PartType, String> {
        self.registry.register(name, data)
    }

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
                    parts: PartModel::default(),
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
            parts: entity.config.parts.current.clone(),
            candidate: entity.agenda.pending().map(|edit| edit.candidate().clone()),
            part_candidate: entity.agenda.pending_parts().cloned(),
            rejected: entity.agenda.rejected,
            reservations: entity.agenda.reservations.clone(),
        })
    }

    pub fn next_tick(&self) -> u64 {
        self.next_tick
    }

    fn accept(
        &mut self,
        command: Command,
        outcomes: &mut Vec<Outcome>,
    ) -> Result<Acceptance, String> {
        let target = match &command {
            Command::Brush(c) => c.target,
            Command::Structure(c) => c.target,
            Command::Cancel(id) => id.target,
        };
        let entity = self
            .entities
            .get_mut(&target)
            .ok_or("unknown spatial entity")?;
        let agenda = &mut entity.agenda;
        let count = match command {
            Command::Brush(c) => agenda.request(
                &entity.config,
                self.next_tick,
                c.action,
                c.material,
                c.cells,
            )?,
            Command::Structure(c) => agenda.structure(
                &mut entity.config,
                self.next_tick,
                c,
                &self.registry,
                &mut self.last_part,
            )?,
            Command::Cancel(id) => {
                agenda.cancel(id.serial)?;
                outcomes.push(Outcome::Cancelled(id));
                return Ok(Acceptance {
                    transaction: None,
                    count: 0,
                });
            }
        };
        outcomes.extend(
            agenda
                .withdrawn()
                .map(|serial| Outcome::Cancelled(TransactionId { target, serial })),
        );
        let transaction = (count != 0).then(|| {
            self.editing.insert(target);
            TransactionId {
                target,
                serial: agenda.serial(),
            }
        });
        Ok(Acceptance { transaction, count })
    }

    pub fn step(
        &mut self,
        commands: impl IntoIterator<Item = EditCommand>,
    ) -> Result<TickReport, String> {
        let report = self.step_commands(commands.into_iter().map(Command::Brush))?;
        Ok(TickReport {
            tick: report.tick,
            accepted: report
                .accepted
                .into_iter()
                .map(|r| r.map(|a| a.count))
                .collect(),
            committed: report.committed,
            outcomes: report.outcomes,
        })
    }

    pub fn step_commands(
        &mut self,
        commands: impl IntoIterator<Item = Command>,
    ) -> Result<CommandReport, String> {
        let tick = self.next_tick;
        let next = tick.checked_add(1).ok_or("simulation tick overflow")?;
        let mut outcomes = Vec::new();
        let accepted = commands
            .into_iter()
            .map(|command| self.accept(command, &mut outcomes))
            .collect();
        let mut committed = 0;
        for id in &self.editing {
            let entity = self.entities.get_mut(id).expect("live edit target");
            committed += entity
                .agenda
                .settle(&mut entity.config, tick, |serial, result| {
                    let tx = TransactionId {
                        target: *id,
                        serial,
                    };
                    outcomes.push(match result {
                        Ok(revision) => Outcome::Committed(tx, revision),
                        Err(reason) => Outcome::Rejected(tx, reason),
                    });
                })?;
        }
        self.editing
            .retain(|id| self.entities[id].agenda.has_orders());
        self.next_tick = next;
        Ok(CommandReport {
            tick,
            accepted,
            committed,
            outcomes,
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

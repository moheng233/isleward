use crate::part::{
    CellBox, PartDefinitions, PartInstance, PartKey, PartModel, PartVersion, Placement,
    visit_voxels,
};
use crate::placement::{
    Action, Change, Modification,
    agenda::{Agenda, Reservations},
};
use glam::{DQuat, DVec3, IVec3};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, Weak},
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

impl SpatialEntity {
    fn snapshot(&self, id: SpatialId, tick: u64) -> SpatialSnapshot {
        SpatialSnapshot {
            id,
            tick,
            structure_revision: self.config.revision,
            pose: self.simulation.pose,
            voxels: self.config.voxels.snapshot(),
            parts: self.config.parts.current.clone(),
            candidate: self.agenda.pending().map(|edit| edit.candidate().clone()),
            part_candidate: self.agenda.pending_parts().cloned(),
            rejected: self.agenda.rejected,
            reservations: self.agenda.reservations.clone(),
        }
    }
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

#[derive(Debug, Default, PartialEq, Eq)]
pub struct PlacementConflicts {
    pub occupied: Vec<IVec3>,
    pub reserved: Vec<IVec3>,
    pub parts: Vec<PartKey>,
}

#[derive(Clone)]
pub struct PlacementSpace {
    id: SpatialId,
    voxels: Weak<ModelVersion>,
    parts: Weak<PartVersion>,
    reservations: Weak<Reservations>,
}

impl PlacementSpace {
    pub fn matches(&self, snapshot: &SpatialSnapshot) -> bool {
        self.id == snapshot.id
            && self.voxels.as_ptr() == Arc::as_ptr(&snapshot.voxels)
            && self.parts.as_ptr() == Arc::as_ptr(&snapshot.parts)
            && self.reservations.as_ptr() == Arc::as_ptr(&snapshot.reservations)
    }
}

impl SpatialSnapshot {
    pub fn active(&self) -> impl ExactSizeIterator<Item = &Modification> {
        self.reservations.active()
    }

    pub fn reserved(&self, cell: IVec3) -> bool {
        self.reservations.reserved(cell)
    }

    pub fn installing_at(&self, cell: IVec3) -> Option<&PartInstance> {
        self.reservations.installing_at(cell)
    }

    pub fn placement_space(&self) -> PlacementSpace {
        PlacementSpace {
            id: self.id,
            voxels: Arc::downgrade(&self.voxels),
            parts: Arc::downgrade(&self.parts),
            reservations: Arc::downgrade(&self.reservations),
        }
    }

    pub fn placement_conflicts(&self, boxes: &[CellBox]) -> PlacementConflicts {
        let mut occupied = BTreeSet::new();
        let mut reserved = BTreeSet::new();
        let mut parts = BTreeSet::new();
        for &bounds in boxes.iter().filter(|b| b.min.cmplt(b.max).all()) {
            visit_voxels(&self.voxels, bounds, |cell| {
                occupied.insert(cell.to_array());
            });
            self.parts.visit_occupied(bounds, |key, intersection| {
                parts.insert(key);
                occupied.extend(intersection.cells().map(|cell| cell.to_array()));
            });
            self.reservations.visit_reserved(bounds, |cell| {
                reserved.insert(cell.to_array());
            });
        }
        PlacementConflicts {
            reserved: reserved
                .difference(&occupied)
                .copied()
                .map(IVec3::from)
                .collect(),
            occupied: occupied.into_iter().map(IVec3::from).collect(),
            parts: parts.into_iter().collect(),
        }
    }

    pub fn available(&self, bounds: CellBox) -> bool {
        bounds.min.cmplt(bounds.max).all()
            && !bounds.intersects_voxels(&self.voxels)
            && !self.parts.overlaps(bounds)
            && !self.reservations.overlaps(bounds)
    }

    pub fn removing(&self, key: PartKey) -> bool {
        self.reservations.removing(key)
    }

    pub fn transaction(&self, id: TransactionId) -> Option<&Modification> {
        if self.id != id.target {
            return None;
        }
        self.reservations.order(id.serial)
    }
}

pub struct LogicWorld {
    next_tick: u64,
    last_id: u64,
    last_part: u64,
    definitions: &'static PartDefinitions,
    entities: BTreeMap<SpatialId, SpatialEntity>,
    editing: BTreeSet<SpatialId>,
}

impl Default for LogicWorld {
    fn default() -> Self {
        Self::with_definitions(PartDefinitions::native())
    }
}

impl LogicWorld {
    pub fn with_definitions(definitions: &'static PartDefinitions) -> Self {
        Self {
            next_tick: 0,
            last_id: 0,
            last_part: 0,
            definitions,
            entities: BTreeMap::new(),
            editing: BTreeSet::new(),
        }
    }

    pub fn definitions(&self) -> &'static PartDefinitions {
        self.definitions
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
        Some(entity.snapshot(id, self.next_tick.saturating_sub(1)))
    }

    pub fn snapshots(&self) -> Vec<SpatialSnapshot> {
        let tick = self.next_tick.saturating_sub(1);
        self.entities
            .iter()
            .map(|(&id, entity)| entity.snapshot(id, tick))
            .collect()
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
                self.definitions,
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

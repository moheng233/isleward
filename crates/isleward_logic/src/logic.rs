use crate::part::{
    CellBox, PartDefinitions, PartInstance, PartKey, PartModel, PartVersion, Placement,
    visit_voxels,
};
use crate::placement::{
    Action, Change, Modification,
    agenda::{Agenda, Reservations},
};
#[cfg(test)]
use glam::DQuat;
use glam::{DVec3, IVec3};
pub use isleward_ecs::Scope as WorldId;
use isleward_ecs::{DueIndex, IdSource};
#[cfg(any(test, feature = "test-support"))]
pub use isleward_physics::solver::small_steps::{SmallStepConfig, SmallStepStats};
pub use isleward_physics::{
    Pose,
    character::{Character, Control, Support, WorkshopControl},
};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, Weak},
};
use voxel::{ModelVersion, Symbol, VoxelModel};

pub mod debug;
mod physics;
pub mod pick;
pub mod realtime;
mod state;
pub mod weld;

pub use physics::mechanisms;
pub use physics::objects::{ObjectCommand, ObjectCopy};
pub use physics::pilot::{HelmCommand, PilotInput, PilotState};
pub use physics::rotor::{GangwayState, RotorCommand, RotorState};
pub use physics::tractor::{Grip, TractorInput};
pub use physics::{GATE_RADIUS, standing_on_gate};
use physics::{Physics, Rigid};
use state::{CheckQueue, PartState};
pub use state::{Health, HealthCheck, PartRef, StateCounts};

#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SpatialId {
    scope: WorldId,
    local: u64,
}

impl SpatialId {
    pub fn world(self) -> WorldId {
        self.scope
    }

    pub fn get(self) -> u64 {
        self.local
    }
}

#[derive(Clone, Default)]
pub(crate) struct Configuration {
    pub voxels: VoxelModel,
    pub parts: PartModel,
    pub revision: u64,
}

struct Simulation {
    pose: Pose,
    parts: PartState,
    rigid: Option<Rigid>,
}

struct SpatialEntity {
    family: SpatialId,
    config: Configuration,
    simulation: Simulation,
    agenda: Agenda,
    edit_at: Option<u64>,
}

impl SpatialEntity {
    fn schedule(&mut self, index: &mut DueIndex<SpatialId>, id: SpatialId, at: Option<u64>) {
        if self.edit_at == at {
            return;
        }
        if let Some(old) = self.edit_at {
            index.remove(old, id);
        }
        if let Some(tick) = at {
            index.insert(tick, id);
        }
        self.edit_at = at;
    }

    fn snapshot(&self, id: SpatialId, tick: u64, physics: &Physics) -> SpatialSnapshot {
        let rigid = self.simulation.rigid.as_ref();
        let body = rigid.map(|r| &r.body);
        SpatialSnapshot {
            id,
            family: self.family,
            family_size: physics.family_sizes.get(&self.family).copied().unwrap_or(1),
            player: physics.player,
            pilot: physics.pilot_state(id),
            free_mass: body.filter(|b| !b.prescribed).map(|b| b.mass.kg),
            position_locked: rigid.is_some_and(|r| r.body.prescribed && !r.is_island()),
            grip: physics.tractor.grip(id, self.config.revision),
            bodies: physics.projection.clone(),
            rotors: physics.rotors.clone(),
            linear: body.map_or(DVec3::ZERO, |b| b.linear),
            angular: body.map_or(DVec3::ZERO, |b| b.angular),
            sleeping: body.is_some_and(|b| b.sleeping),
            tick,
            structure_revision: self.config.revision,
            pose: self.simulation.pose,
            voxels: self.config.voxels.snapshot(),
            parts: self.config.parts.current.clone(),
            candidate: self.agenda.pending().map(|edit| edit.candidate().clone()),
            part_candidate: self.agenda.pending_parts().cloned(),
            rejected: self.agenda.rejected,
            reservations: self.agenda.reservations.clone(),
            debug_contacts: physics.contact_frame.clone(),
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
    Rotor(RotorCommand),
    Helm(HelmCommand),
    Object(ObjectCommand),
    Weld(weld::WeldCommand),
    Travel { from: SpatialId, to: SpatialId },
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
    pub visited_structures: usize,
    pub health_checks: Vec<(HealthCheck, Health)>,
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
    pub visited_structures: usize,
    pub health_checks: Vec<(HealthCheck, Health)>,
}

pub struct SpatialSnapshot {
    pub id: SpatialId,
    pub family: SpatialId,
    family_size: usize,
    pub player: Option<Character>,
    pub pilot: Option<PilotState>,
    pub free_mass: Option<f64>,
    pub position_locked: bool,
    pub grip: Option<Grip>,
    pub linear: DVec3,
    pub angular: DVec3,
    pub sleeping: bool,
    bodies: Arc<physics::Projection>,
    rotors: Arc<physics::rotor::Rotors>,
    pub tick: u64,
    pub structure_revision: u64,
    pub pose: Pose,
    pub voxels: Arc<ModelVersion>,
    pub parts: Arc<PartVersion>,
    pub candidate: Option<Arc<ModelVersion>>,
    pub part_candidate: Option<Arc<PartVersion>>,
    pub rejected: u64,
    reservations: Arc<Reservations>,
    debug_contacts: Option<Arc<debug::ContactFrame>>,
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
    physics_tick: Option<u64>,
    voxels: Weak<ModelVersion>,
    parts: Weak<PartVersion>,
    reservations: Weak<Reservations>,
}

impl PlacementSpace {
    pub fn matches(&self, snapshot: &SpatialSnapshot) -> bool {
        self.id == snapshot.id
            && self.physics_tick == snapshot.physics_tick()
            && self.voxels.as_ptr() == Arc::as_ptr(&snapshot.voxels)
            && self.parts.as_ptr() == Arc::as_ptr(&snapshot.parts)
            && self.reservations.as_ptr() == Arc::as_ptr(&snapshot.reservations)
    }
}

impl SpatialSnapshot {
    pub fn debug_body_state(&self) -> Option<debug::BodyState<'_>> {
        let boundary = self.bodies.debug_boundary(self.id)?;
        Some(debug::BodyState {
            body: &boundary.body,
            parts_start: boundary.voxel_colliders,
        })
    }

    pub fn debug_body(&self) -> Option<debug::BodyView<'_>> {
        Some(self.debug_body_state()?.with_raw())
    }

    pub fn debug_contacts(&self) -> Option<&debug::ContactFrame> {
        self.debug_contacts.as_deref()
    }

    pub fn debug_player_support(&self) -> Option<(SpatialId, DVec3, DVec3)> {
        let support = self.player?.support?;
        let id = self.bodies.id_for_local(support.body)?;
        let body = self.bodies.debug_boundary(id)?;
        Some((
            id,
            body.body.pose.point(support.point),
            body.body.pose.rotation * support.normal,
        ))
    }

    pub fn family_size(&self) -> usize {
        self.family_size
    }

    pub fn active(&self) -> impl ExactSizeIterator<Item = &Modification> {
        self.reservations.active()
    }

    pub fn visit_occupied_voxels(&self, mut visit: impl FnMut(IVec3, Symbol)) {
        visit_voxels(&self.voxels, None, |cell| {
            visit(cell, self.voxels.symbol_at(cell))
        });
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
            physics_tick: self.physics_tick(),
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
        if self.reservations.origin(id.serial, self.id) != id.target {
            return None;
        }
        self.reservations.order(id.serial)
    }
}

pub struct LogicWorld {
    next_tick: u64,
    physics: Physics,
    order_serial: u64,
    last_id: u64,
    ids: IdSource,
    definitions: &'static PartDefinitions,
    entities: BTreeMap<SpatialId, SpatialEntity>,
    editing: DueIndex<SpatialId>,
    checks: CheckQueue,
}

impl Default for LogicWorld {
    fn default() -> Self {
        Self::with_definitions(PartDefinitions::native())
    }
}

fn valid_pose(pose: Pose) -> bool {
    pose.translation.is_finite()
        && pose.rotation.is_finite()
        && (pose.rotation.length_squared() - 1.).abs() <= 1e-12
}

impl LogicWorld {
    pub fn set_contact_debug(&mut self, enabled: bool) {
        self.set_physics_debug(debug::Sampling::contacts(enabled));
    }

    pub fn set_physics_debug(&mut self, sampling: debug::Sampling) {
        if self.physics.contact_debug != sampling {
            self.physics.contact_debug = sampling;
            self.physics.contact_frame = None;
        }
    }

    pub fn with_definitions(definitions: &'static PartDefinitions) -> Self {
        Self {
            next_tick: 0,
            physics: Physics::default(),
            order_serial: 0,
            last_id: 0,
            ids: IdSource::default(),
            definitions,
            entities: BTreeMap::new(),
            editing: DueIndex::default(),
            checks: CheckQueue::default(),
        }
    }

    pub fn definitions(&self) -> &'static PartDefinitions {
        self.definitions
    }

    pub fn spawn(&mut self, voxels: VoxelModel, pose: Pose) -> Result<SpatialId, String> {
        if !valid_pose(pose) {
            return Err("invalid spatial pose".into());
        }
        let id = self.next_spatial_id()?;
        let config = Configuration {
            voxels,
            ..Configuration::default()
        };
        self.publish_new(id, config, pose, None);
        Ok(id)
    }

    fn next_spatial_id(&self) -> Result<SpatialId, String> {
        Ok(SpatialId {
            scope: self.ids.scope(),
            local: self.last_id.checked_add(1).ok_or("spatial id overflow")?,
        })
    }

    fn publish_new(
        &mut self,
        id: SpatialId,
        config: Configuration,
        pose: Pose,
        rigid: Option<Rigid>,
    ) {
        self.last_id = id.local;
        self.entities.insert(
            id,
            SpatialEntity {
                family: id,
                config,
                simulation: Simulation {
                    pose,
                    parts: PartState::default(),
                    rigid,
                },
                agenda: Agenda::default(),
                edit_at: None,
            },
        );
        self.physics.publish(id, self.entities.get(&id));
    }

    pub fn despawn(&mut self, id: SpatialId) -> bool {
        if self.physics.rotors.connected(id) {
            return false;
        }
        let Some(mut entity) = self.entities.remove(&id) else {
            return false;
        };
        for (serial, order) in entity.agenda.reservations.iter() {
            if let Some(weld) = order.weld {
                self.release_source(weld, TransactionId { target: id, serial });
            }
        }
        entity.schedule(&mut self.editing, id, None);
        entity.simulation.parts.detach_all(id, &mut self.checks);
        self.physics.tractor.forget(id);
        self.physics.workshop_gates.remove(&id);
        self.physics.publish(id, None);
        true
    }

    pub fn rebuild_indexes(&mut self) {
        self.editing = DueIndex::default();
        self.checks.clear_index();
        self.physics.clear_indexes();
        for (&id, entity) in &mut self.entities {
            let due = entity
                .agenda
                .reservations
                .active()
                .map(Modification::due)
                .min();
            entity.edit_at = None;
            entity.schedule(&mut self.editing, id, due);
            entity.simulation.parts.reindex(id, &mut self.checks);
            self.physics.publish(id, Some(entity));
        }
    }

    pub fn snapshot(&self, id: SpatialId) -> Option<SpatialSnapshot> {
        let entity = self.entities.get(&id)?;
        Some(entity.snapshot(id, self.next_tick.saturating_sub(1), &self.physics))
    }

    pub fn snapshots(&self) -> Vec<SpatialSnapshot> {
        let tick = self.next_tick.saturating_sub(1);
        self.entities
            .iter()
            .map(|(&id, entity)| entity.snapshot(id, tick, &self.physics))
            .collect()
    }

    pub fn next_tick(&self) -> u64 {
        self.next_tick
    }

    fn accept(
        &mut self,
        mut command: Command,
        outcomes: &mut Vec<Outcome>,
    ) -> Result<Acceptance, String> {
        if let Command::Helm(order) = command {
            return self.accept_helm(order);
        }
        if self.physics.pilot.is_some() {
            return Err("请先退出驾驶".into());
        }
        let target = match &command {
            Command::Brush(c) => c.target,
            Command::Structure(c) => c.target,
            Command::Rotor(c) => return self.physics.control_rotor(*c),
            Command::Helm(_) => unreachable!(),
            Command::Object(c) => return self.accept_object(*c),
            Command::Weld(c) => return self.accept_weld(*c),
            Command::Travel { from, to } => return self.accept_travel(*from, *to),
            Command::Cancel(id) => self
                .entities
                .iter()
                .find_map(|(&current, e)| {
                    let r = &e.agenda.reservations;
                    (r.order(id.serial).is_some() && r.origin(id.serial, current) == id.target)
                        .then_some(current)
                })
                .unwrap_or(id.target),
        };
        let entity = self
            .entities
            .get_mut(&target)
            .ok_or("unknown spatial entity")?;
        if entity.agenda.reservations.export.is_some() {
            return Err("weld source reserved".into());
        }
        if entity.simulation.rigid.is_some() {
            self.physics.check_input(
                target,
                entity.simulation.pose,
                &entity.config.voxels,
                &mut command,
            )?;
        } else if let Command::Structure(order) = &command
            && order.install.iter().any(|p| p.kind.is_rotor())
        {
            return Err("rotor requires a physical base".into());
        }
        let agenda = &mut entity.agenda;
        agenda.sequence_after(self.order_serial);
        let cancelling = matches!(&command, Command::Cancel(_));
        let mut release = None;
        let count = match command {
            Command::Weld(_)
            | Command::Object(_)
            | Command::Rotor(_)
            | Command::Helm(_)
            | Command::Travel { .. } => {
                unreachable!()
            }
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
                &mut self.ids,
            )?,
            Command::Cancel(id) => {
                if agenda.reservations.origin(id.serial, target) != id.target {
                    return Err("foreign transaction".into());
                }
                release = agenda
                    .reservations
                    .order(id.serial)
                    .and_then(|tx| tx.weld)
                    .map(|w| (w, id));
                agenda.cancel(id.serial)?;
                outcomes.push(Outcome::Cancelled(id));
                0
            }
        };
        outcomes.extend(agenda.withdrawn().map(|(serial, original)| {
            Outcome::Cancelled(TransactionId {
                target: original.unwrap_or(target),
                serial,
            })
        }));
        let transaction = (count != 0).then(|| TransactionId {
            target,
            serial: agenda.serial(),
        });
        if count != 0 || cancelling {
            self.order_serial = agenda.serial();
            entity.schedule(&mut self.editing, target, Some(self.next_tick));
        }
        if let Some((weld, ticket)) = release {
            self.release_source(weld, ticket);
        }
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
            visited_structures: report.visited_structures,
            health_checks: report.health_checks,
        })
    }

    pub fn step_commands(
        &mut self,
        commands: impl IntoIterator<Item = Command>,
    ) -> Result<CommandReport, String> {
        let tick = self.next_tick;
        let next = tick.checked_add(1).ok_or("simulation tick overflow")?;
        let mut outcomes = Vec::new();
        let mut committed = 0;
        let accepted = commands
            .into_iter()
            .map(|command| {
                let accepted = self.accept(command, &mut outcomes)?;
                if accepted.transaction.is_none() {
                    committed += accepted.count;
                }
                Ok(accepted)
            })
            .collect();
        let mut visited_structures = 0;
        let mut physical = Vec::new();
        while let Some((at, id)) = self.editing.pop_due(tick) {
            let entity = self.entities.get_mut(&id).expect("live edit target");
            debug_assert_eq!(entity.edit_at, Some(at));
            visited_structures += 1;
            if entity.simulation.rigid.is_some() {
                entity.edit_at = None;
                physical.push(id);
                continue;
            }
            let before = entity.config.revision;
            let settled = entity.agenda.settle(
                &mut entity.config,
                tick,
                |serial, result| {
                    let tx = TransactionId { target: id, serial };
                    outcomes.push(match result {
                        Ok(revision) => Outcome::Committed(tx, revision),
                        Err(reason) => Outcome::Rejected(tx, reason),
                    });
                },
                |key| entity.simulation.parts.detach(id, key, &mut self.checks),
            );
            committed += settled.inspect_err(|_| self.editing.insert(at, id))?;
            if entity.config.revision != before {
                self.physics.publish(id, Some(entity));
            }
            entity.edit_at = None;
            entity.schedule(&mut self.editing, id, entity.agenda.prepared_due());
        }
        committed += self.settle_physical(physical, tick, &mut outcomes);
        let health_checks = self.run_checks(tick);
        self.simulate()?;
        self.next_tick = next;
        Ok(CommandReport {
            tick,
            accepted,
            committed,
            outcomes,
            visited_structures,
            health_checks,
        })
    }

    pub fn advance_before(&mut self, tick: u64) -> Result<(), String> {
        self.advance_before_with(tick, |_| {})
    }

    pub fn advance_before_with(
        &mut self,
        tick: u64,
        mut on_work: impl FnMut(TickReport),
    ) -> Result<(), String> {
        if tick < self.next_tick {
            return Err(format!(
                "tick {tick} already settled; next tick is {}",
                self.next_tick
            ));
        }
        // Input-free intervals are inert only until the earliest obligation in any domain.
        while let Some(at) = self
            .editing
            .first_tick()
            .into_iter()
            .chain(self.checks.first_tick())
            .chain(self.physics.active().then_some(self.next_tick))
            .min()
        {
            if at >= tick {
                break;
            }
            assert!(at >= self.next_tick);
            self.next_tick = at;
            on_work(self.step([])?);
        }
        self.next_tick = tick;
        Ok(())
    }
}

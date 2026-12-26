use super::*;
use crate::part::voxel_overlap;
use grid::WeldTransform;
use isleward_physics::topology::connected;

mod grid;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WeldFace {
    pub entity: SpatialId,
    pub revision: u64,
    pub cell: IVec3,
    pub normal: IVec3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WeldCommand {
    pub source: WeldFace,
    pub target: WeldFace,
    pub turns: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeldError {
    SameEntity,
    Stale,
    FixedSource,
    Busy,
    Face,
    Bounds,
    Occupied,
    Reserved,
    Obstructed,
}

pub struct WeldPreview {
    pub(crate) command: WeldCommand,
    pub(crate) voxels: Vec<Change>,
    pub(crate) parts: Vec<PartInstance>,
    relative: Pose,
    conflict: Option<WeldError>,
}

impl WeldFace {
    pub fn new(state: &SpatialSnapshot, cell: IVec3, normal: IVec3) -> Self {
        Self {
            entity: state.id,
            revision: state.structure_revision,
            cell,
            normal,
        }
    }

    fn matches(self, state: &SpatialSnapshot) -> bool {
        self.entity == state.id && self.revision == state.structure_revision
    }

    pub fn check_source(self, state: &SpatialSnapshot) -> Result<(), WeldError> {
        if !self.matches(state) {
            return Err(WeldError::Stale);
        }
        if state.free_mass.is_none() || state.rotors.connected(state.id) {
            return Err(WeldError::FixedSource);
        }
        if state.reservations.export.is_some() || state.active().len() != 0 {
            return Err(WeldError::Busy);
        }
        if !connected(
            state.voxels.symbol_at(self.cell),
            Symbol::cube(0),
            self.normal,
        ) {
            return Err(WeldError::Face);
        }
        Ok(())
    }
}

impl WeldCommand {
    fn transform(self) -> Result<WeldTransform, WeldError> {
        WeldTransform::align(
            self.source.cell,
            self.source.normal,
            self.target.cell,
            self.target.normal,
            self.turns,
        )
        .map_err(|_| WeldError::Bounds)
    }

    pub fn preview(
        self,
        source: &SpatialSnapshot,
        target: &SpatialSnapshot,
    ) -> Result<WeldPreview, WeldError> {
        self.source.check_source(source)?;
        if self.source.entity == self.target.entity {
            return Err(WeldError::SameEntity);
        }
        if !self.target.matches(target) || !target.has_body() {
            return Err(WeldError::Stale);
        }
        let base = target.voxels.symbol_at(self.target.cell);
        if !connected(base, Symbol::cube(0), self.target.normal) {
            return Err(WeldError::Face);
        }
        let transform = self.transform()?;
        let seam = transform.symbol(source.voxels.symbol_at(self.source.cell));
        let mut conflict = (!connected(base, seam, self.target.normal)).then_some(WeldError::Face);
        let extent = source.voxels.aabb().ok_or(WeldError::Stale)?;
        let bounds = CellBox {
            min: extent.min,
            max: extent
                .max
                .checked_add(IVec3::ONE)
                .ok_or(WeldError::Bounds)?,
        };
        let mut voxels = Vec::new();
        let count = source.voxels.occupied_voxels() as usize;
        voxels
            .try_reserve_exact(count)
            .map_err(|_| WeldError::Bounds)?;
        visit_voxels(&source.voxels, bounds, |old| {
            let Some(cell) = transform.cell(old) else {
                return;
            };
            if !target.voxels.symbol_at(cell).is_air() || target.parts.occupant(cell).is_some() {
                conflict = Some(WeldError::Occupied);
            }
            voxels.push(Change {
                cell,
                before: Symbol::AIR,
                after: transform.symbol(source.voxels.symbol_at(old)),
            });
        });
        if voxels.len() != count {
            return Err(WeldError::Bounds);
        }
        let mut parts = Vec::with_capacity(source.parts.len());
        for original in source.parts.iter() {
            let moved = transform.part(original).map_err(|_| WeldError::Bounds)?;
            if moved
                .occupancy()
                .any(|b| target.parts.overlaps(b) || voxel_overlap(&target.voxels, b))
            {
                conflict = Some(WeldError::Occupied);
            }
            parts.push(moved);
        }
        Ok(WeldPreview {
            command: self,
            voxels,
            parts,
            relative: transform.pose(),
            conflict,
        })
    }
}

impl WeldPreview {
    pub fn command(&self) -> WeldCommand {
        self.command
    }

    pub fn voxels(&self) -> &[Change] {
        &self.voxels
    }

    pub fn parts(&self) -> &[PartInstance] {
        &self.parts
    }

    pub fn check(
        &self,
        source: &SpatialSnapshot,
        target: &SpatialSnapshot,
    ) -> Result<(), WeldError> {
        self.command.source.check_source(source)?;
        if !self.command.target.matches(target) || source.tick != target.tick {
            return Err(WeldError::Stale);
        }
        if let Some(reason) = self.conflict {
            return Err(reason);
        }
        if target.reserved(self.command.target.cell)
            || self.voxels.iter().any(|c| target.reserved(c.cell))
            || self
                .parts
                .iter()
                .any(|p| p.occupancy().any(|b| target.reservations.overlaps(b)))
        {
            return Err(WeldError::Reserved);
        }
        if target.weld_obstructed(source.id, self.relative) {
            return Err(WeldError::Obstructed);
        }
        Ok(())
    }
}

impl LogicWorld {
    fn weld_pair(&self, weld: WeldCommand) -> Result<(SpatialSnapshot, SpatialSnapshot), String> {
        let from = self
            .snapshot(weld.source.entity)
            .ok_or("missing weld source")?;
        let to = self
            .snapshot(weld.target.entity)
            .ok_or("missing weld target")?;
        Ok((from, to))
    }

    pub(super) fn accept_weld(&mut self, weld: WeldCommand) -> Result<Acceptance, String> {
        let (from, to) = self.weld_pair(weld)?;
        let preview = weld
            .preview(&from, &to)
            .map_err(|e| format!("invalid weld: {e:?}"))?;
        preview
            .check(&from, &to)
            .map_err(|e| format!("blocked weld: {e:?}"))?;
        let serial = self
            .order_serial
            .checked_add(1)
            .ok_or("order id overflow")?;
        let ticket = TransactionId {
            target: to.id,
            serial,
        };
        let target = self.entities.get_mut(&to.id).unwrap();
        let count = target
            .agenda
            .weld(&mut target.config, self.next_tick, serial, preview)?;
        target.schedule(&mut self.editing, to.id, Some(self.next_tick));
        let source = self.entities.get_mut(&from.id).unwrap();
        Arc::make_mut(&mut source.agenda.reservations).export = Some(ticket);
        self.order_serial = serial;
        Ok(Acceptance {
            transaction: Some(ticket),
            count,
        })
    }

    pub(super) fn release_source(&mut self, weld: WeldCommand, ticket: TransactionId) {
        if let Some(source) = self.entities.get_mut(&weld.source.entity)
            && source.agenda.reservations.export == Some(ticket)
        {
            Arc::make_mut(&mut source.agenda.reservations).export = None;
        }
    }

    pub(super) fn check_weld(
        &self,
        weld: WeldCommand,
        ticket: TransactionId,
    ) -> Result<(), String> {
        let (from, to) = self.weld_pair(weld)?;
        if !weld.source.matches(&from)
            || !weld.target.matches(&to)
            || from.free_mass.is_none()
            || from.rotors.connected(from.id)
            || from.reservations.export != Some(ticket)
            || to.id != ticket.target
        {
            return Err("weld dependencies changed".into());
        }
        let transform = weld.transform().map_err(|_| "invalid weld transform")?;
        if to.weld_obstructed(from.id, transform.pose()) {
            return Err("weld obstructed at deadline".into());
        }
        Ok(())
    }

    pub(super) fn consume_source(&mut self, weld: WeldCommand, target: &mut SpatialEntity) {
        let from = weld.source.entity;
        let mut source = self.entities.remove(&from).expect("verified weld source");
        source.schedule(&mut self.editing, from, None);
        for part in source.config.parts.current.iter() {
            source.simulation.parts.transfer(
                from,
                weld.target.entity,
                part.key(),
                &mut target.simulation.parts,
                &mut self.checks,
            );
        }
    }
}

//! Accepted writes, not brush intent and not a renderer-owned queue. The same
//! changes feed the future model and the read-only presentation projection.
use crate::part::PartChange;
use glam::IVec3;
use voxel::Symbol;

pub(crate) mod agenda;

const PULSE_TICKS: u64 = 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Place,
    Dismantle,
    /// An authoritative destruction decision, not every nonlethal hit.
    Destroy,
}

impl Action {
    pub const fn duration(self) -> u64 {
        match self {
            Self::Place | Self::Dismantle => 30,
            Self::Destroy => 3 * PULSE_TICKS,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Change {
    pub cell: IVec3,
    pub before: Symbol,
    pub after: Symbol,
}

#[derive(Clone)]
pub struct Modification {
    action: Action,
    atomic: bool,
    pub(crate) weld: Option<crate::logic::weld::WeldCommand>,
    start: u64,
    due: u64,
    changes: Vec<Change>,
    parts: Vec<PartChange>,
}

pub struct Animation<'a> {
    pub changes: &'a [Change],
    pub action: Action,
    pub progress: f32,
    pub flash: f32,
    pub min: IVec3,
    pub max: IVec3,
}

pub struct PartAnimation<'a> {
    pub changes: &'a [PartChange],
    pub action: Action,
    pub progress: f32,
    pub flash: f32,
}

impl Modification {
    pub fn new(start: u64, action: Action) -> Result<Self, String> {
        Ok(Self {
            action,
            atomic: false,
            weld: None,
            start,
            due: start
                .checked_add(action.duration())
                .filter(|&due| due < u64::MAX)
                .ok_or("deadline overflow")?,
            changes: Vec::new(),
            parts: Vec::new(),
        })
    }

    pub fn action(&self) -> Action {
        self.action
    }

    pub fn due(&self) -> u64 {
        self.due
    }

    pub fn changes(&self) -> &[Change] {
        &self.changes
    }

    pub fn part_changes(&self) -> &[PartChange] {
        &self.parts
    }

    pub fn start(&self) -> u64 {
        self.start
    }

    pub fn accept(&mut self, cell: IVec3, before: Symbol, material: Symbol) {
        let after = if self.action == Action::Place {
            material
        } else {
            Symbol::AIR
        };
        debug_assert_ne!(before, after);
        self.changes.push(Change {
            cell,
            before,
            after,
        });
    }

    pub fn bounds(&self) -> Option<(IVec3, IVec3)> {
        let (first, rest) = self.changes.split_first()?;
        Some(rest.iter().fold((first.cell, first.cell), |(lo, hi), c| {
            (lo.min(c.cell), hi.max(c.cell))
        }))
    }

    /// No independent timer. A cancelled or replaced write cannot outlive the
    /// modification it borrows. In particular, a deadline cohort is not an effect.
    fn timing(&self, tick: u64) -> Option<(f32, f32)> {
        if !(self.start..self.due).contains(&tick) {
            return None;
        }
        let elapsed = tick - self.start;
        let flash = if self.action == Action::Destroy {
            let t = ((elapsed % PULSE_TICKS) as f32 / 13.).min(1.);
            1. - t * t * (3. - 2. * t)
        } else {
            0.
        };
        Some((elapsed as f32 / (self.due - self.start) as f32, flash))
    }

    pub fn animation(&self, tick: u64) -> Option<Animation<'_>> {
        let (progress, flash) = self.timing(tick)?;
        let (min, max) = self.bounds()?;
        Some(Animation {
            action: self.action,
            changes: &self.changes,
            min,
            max,
            progress,
            flash,
        })
    }

    pub fn part_animation(&self, tick: u64) -> Option<PartAnimation<'_>> {
        if self.parts.is_empty() {
            return None;
        }
        let (progress, flash) = self.timing(tick)?;
        Some(PartAnimation {
            action: self.action,
            changes: &self.parts,
            progress,
            flash,
        })
    }
}

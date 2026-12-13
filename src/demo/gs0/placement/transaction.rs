//! Accepted writes, not brush intent and not a renderer-owned queue. The same
//! changes feed the future model and the read-only presentation projection.
use super::{Action, IVec3, PULSE_TICKS, Symbol};

pub(crate) struct Change {
    pub cell: IVec3,
    pub before: Symbol,
    pub after: Symbol,
}

pub(crate) struct Modification {
    pub action: Action,
    start: u64,
    pub due: u64,
    pub changes: Vec<Change>,
}

pub(crate) struct Animation<'a> {
    pub changes: &'a [Change],
    pub action: Action,
    pub progress: f32,
    pub flash: f32,
    pub min: IVec3,
    pub max: IVec3,
}

impl Modification {
    pub(super) fn new(start: u64, action: Action) -> Result<Self, String> {
        Ok(Self {
            action,
            start,
            due: start
                .checked_add(action.duration())
                .ok_or("deadline overflow")?,
            changes: Vec::new(),
        })
    }

    pub(super) fn accept(&mut self, cell: IVec3, before: Symbol, material: Symbol) {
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

    pub(super) fn bounds(&self) -> (IVec3, IVec3) {
        let first = self.changes[0].cell;
        self.changes.iter().fold((first, first), |(lo, hi), c| {
            (lo.min(c.cell), hi.max(c.cell))
        })
    }

    /// No independent timer. A cancelled or replaced write cannot outlive the
    /// modification it borrows. In particular, a deadline cohort is not an effect.
    pub fn animation(&self, tick: u64) -> Option<Animation<'_>> {
        if !(self.start..self.due).contains(&tick) || self.changes.is_empty() {
            return None;
        }
        let elapsed = tick - self.start;
        let flash = if self.action == Action::Destroy {
            let t = ((elapsed % PULSE_TICKS) as f32 / 13.).min(1.);
            1. - t * t * (3. - 2. * t)
        } else {
            0.
        };
        let (min, max) = self.bounds();
        Some(Animation {
            action: self.action,
            changes: &self.changes,
            min,
            max,
            progress: elapsed as f32 / (self.due - self.start) as f32,
            flash,
        })
    }
}

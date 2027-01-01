use glam::DVec3;

pub(super) const LAYOUT_LIMIT: usize = 4096;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum SolverBackend {
    #[default]
    Idle,
    Pgs {
        workers: usize,
    },
    Avbd,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MergedBody<Id> {
    pub body: Id,
    pub root: Id,
    pub support: Option<Id>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConstraintKind {
    Contact,
    Joint,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColoredConstraint<Id> {
    pub bodies: [Id; 2],
    pub point: DVec3,
    pub kind: ConstraintKind,
    pub color: Option<u8>,
    pub parallel_batch: bool,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SolverLayout<Id> {
    pub backend: SolverBackend,
    pub merged: Vec<MergedBody<Id>>,
    pub constraints: Vec<ColoredConstraint<Id>>,
    pub truncated: bool,
}

impl<Id> SolverLayout<Id> {
    pub fn translate(&mut self, delta: DVec3) {
        for constraint in &mut self.constraints {
            constraint.point += delta;
        }
    }
}

impl SolverLayout<u64> {
    pub(super) fn clear(&mut self) {
        self.backend = SolverBackend::Idle;
        self.merged.clear();
        self.constraints.clear();
        self.truncated = false;
    }

    pub fn map_ids<Id>(&self, map: impl Fn(u64) -> Id) -> SolverLayout<Id> {
        SolverLayout {
            backend: self.backend,
            merged: self
                .merged
                .iter()
                .map(|m| MergedBody {
                    body: map(m.body),
                    root: map(m.root),
                    support: m.support.map(&map),
                })
                .collect(),
            constraints: self
                .constraints
                .iter()
                .map(|c| ColoredConstraint {
                    bodies: c.bodies.map(&map),
                    point: c.point,
                    kind: c.kind,
                    color: c.color,
                    parallel_batch: c.parallel_batch,
                })
                .collect(),
            truncated: self.truncated,
        }
    }
}

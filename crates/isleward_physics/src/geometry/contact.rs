use super::boundary::{Change, Merged, Raw, SourceKey, View};
use crate::{
    BodyGeometry, Collider, Pose,
    broad_phase::{Aabb, LocalTree},
};
use glam::DVec3;
use std::{fmt, ops::Range, sync::Arc};

pub(crate) fn contact_roundoff(origins: [DVec3; 2], leaves: [&Collider; 2]) -> f64 {
    let scale = |i: usize| {
        let extent = leaves[i].min.abs().max(leaves[i].max.abs());
        (origins[i].abs() + extent).max_element()
    };
    (scale(0) + scale(1)) * (64. * f64::EPSILON)
}

#[derive(Clone)]
pub(crate) enum BoundGeometry {
    One(Arc<[Collider]>),
    Tree(Arc<LocalTree>),
}

impl BoundGeometry {
    pub fn new(geometry: &impl BodyGeometry) -> Self {
        if let Some(tree) = geometry.local_tree() {
            return Self::Tree(Arc::new(tree.clone()));
        }
        let raw = geometry.raw_arc().expect("raw geometry");
        if raw.len() == 1 {
            return Self::One(raw.clone());
        }
        Self::Tree(Arc::new(LocalTree::new(raw.clone())))
    }

    pub fn view(&self) -> View<'_> {
        match self {
            Self::One(raw) => View::One(&raw[0]),
            Self::Tree(tree) => View::Tree(tree),
        }
    }

    pub(crate) fn change_from(&self, previous: &Self) -> Option<Change<'_>> {
        let (Self::Tree(old), Self::Tree(next)) = (previous, self) else {
            return None;
        };
        let (old, next) = (old.snapshot()?, next.snapshot()?);
        next.change.filter(|delta| {
            old.motion == next.motion && delta.base == old.revision && delta.next == next.revision
        })
    }

    pub fn matches(&self, geometry: &impl BodyGeometry) -> bool {
        if let Some(other) = geometry.local_tree() {
            return matches!(self, Self::Tree(tree) if tree.same(other));
        }
        let raw = geometry.raw_arc().expect("raw geometry");
        match self {
            Self::One(current) => Arc::ptr_eq(current, raw),
            Self::Tree(tree) => tree.snapshot().is_none() && tree.matches(raw),
        }
    }

    #[cfg(test)]
    pub fn surface_len(&self) -> usize {
        match self {
            Self::One(_) => 1,
            Self::Tree(tree) => tree.surface_len(),
        }
    }

    pub fn needs_boundary(&self) -> bool {
        match self {
            Self::One(raw) => raw[0].hull.is_some(),
            Self::Tree(tree) => {
                tree.len() > 1 || (!tree.is_empty() && tree.raw(Raw(0)).hull.is_some())
            }
        }
    }

    pub(crate) fn single_box(&self) -> Option<&Collider> {
        let shape = match self {
            Self::One(raw) => &raw[0],
            Self::Tree(tree) if tree.surface_len() == 1 => tree.leaf(Merged(0)),
            Self::Tree(_) => return None,
        };
        shape.hull.is_none().then_some(shape)
    }
}

impl fmt::Debug for BoundGeometry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let count = match self {
            Self::One(raw) => raw.len(),
            Self::Tree(tree) => tree.len(),
        };
        f.debug_struct("BoundGeometry")
            .field("leaves", &count)
            .finish()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Feature {
    Face(u32),
    Edge(u32),
    Vertex(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Axis {
    Face { side: usize, face: u32 },
    Edges([u32; 2]),
    Point,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct Response(pub u32);

#[derive(Clone, Copy)]
pub(crate) struct PairView<'a> {
    pub sides: [View<'a>; 2],
    pub b_in_a: Pose,
    pub response: Response,
}

impl<'a> PairView<'a> {
    pub fn new(sides: [View<'a>; 2], [a, b]: [Pose; 2], response: Response) -> Self {
        Self {
            sides,
            b_in_a: Pose {
                translation: a.local(b.translation),
                rotation: a.rotation.conjugate() * b.rotation,
            },
            response,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Housing {
    Source(SourceKey),
    Raw(Raw),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Exclusion {
    pub parent: usize,
    pub housing: Housing,
    pub head_local: Aabb,
}

impl Exclusion {
    pub fn raw_housing(&self, parent: &View<'_>) -> Option<Raw> {
        match self.housing {
            Housing::Source(key) => parent.raw_for(key),
            Housing::Raw(index) => Some(index),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Witness {
    pub local: [DVec3; 2],
    pub n_a: DVec3,
    pub gap: f64,
    pub feature: [Option<Feature>; 2],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Site {
    pub point: Witness,
    pub raw: [Raw; 2],
    pub source: [Option<SourceKey>; 2],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Kind {
    Face,
    Segment,
    Point,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Patch {
    pub kind: Kind,
    pub axis: Axis,
    pub incident: [Option<Feature>; 2],
    pub members: [Raw; 2],
    pub response: Response,
    pub vertices: Range<usize>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Patches {
    pub pieces: Vec<Patch>,
    pub vertices: Vec<Site>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Decision {
    Keep,
    Separate,
    Replace,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct RowKey {
    pub site: Site,
    pub normals: [DVec3; 2],
    pub response: Response,
}

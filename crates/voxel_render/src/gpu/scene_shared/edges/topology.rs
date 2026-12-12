use super::geometry::interior_mask;
use super::{EdgeMasks, GeometryError, Point, Primitive, Shape, Triangulation};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, hash_map},
    fmt,
};

/// Caller-owned asset identity and grid level; distinct domains never share cuts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Domain {
    pub asset: u32,
    pub lod: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ChunkKey {
    pub domain: Domain,
    /// Chunk8 index, not its cell origin. Enclosing Node16 is `at.map(|i| i.div_euclid(2))`.
    pub at: Point,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PrimitiveKey {
    pub owner: ChunkKey,
    /// Stable within the owning Chunk8, not a frame ordinal.
    pub local: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct Input {
    pub local: u32,
    pub primitive: Primitive,
}

#[derive(Clone, Copy, Debug)]
pub struct ChunkUpdate<'a> {
    pub owner: ChunkKey,
    /// The full replacement, not a patch. An empty slice removes the owner.
    pub primitives: &'a [Input],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndexError {
    DuplicateChunk(ChunkKey),
    DuplicatePrimitive(PrimitiveKey),
    WrongOwner(PrimitiveKey),
    Geometry(PrimitiveKey, GeometryError),
}

impl fmt::Display for IndexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateChunk(key) => write!(f, "repeated Chunk8 replacement {key:?}"),
            Self::DuplicatePrimitive(key) => write!(f, "repeated primitive {key:?}"),
            Self::WrongOwner(key) => write!(f, "primitive source outside owning Chunk8: {key:?}"),
            Self::Geometry(key, e) => write!(f, "invalid primitive {key:?}: {e}"),
        }
    }
}

impl std::error::Error for IndexError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Geometry(_, e) => Some(e),
            _ => None,
        }
    }
}

/// Deterministically sorted invalidation sets for a complete replacement batch.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Rebuild {
    /// Added, removed, or geometrically changed primitives.
    pub geometry_changed: Vec<PrimitiveKey>,
    /// Surviving, geometrically unchanged primitives whose masks changed.
    pub masks_changed: Vec<PrimitiveKey>,
    /// Owners of either type of change, for publication.
    pub dirty_owners: Vec<ChunkKey>,
}

#[derive(Clone, Copy)]
struct Entry {
    primitive: Primitive,
    masks: EdgeMasks,
}

type Chunks = HashMap<ChunkKey, BTreeMap<u32, Entry>>;

// Each varying interval stays in one Chunk8 band. Consecutive bands may
// meet at an endpoint, which cannot be a cut within either interval.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Line {
    domain: Domain,
    axis: usize,
    fixed: [i32; 2],
    band: i32,
}

#[derive(Clone, Copy)]
struct Edge {
    key: PrimitiveKey,
    side: Option<usize>, // None: unit template witness without a writable mask
    lo: u8,
    hi: u8,
}

fn axis_edge(key: PrimitiveKey, side: Option<usize>, a: Point, b: Point) -> Option<(Line, Edge)> {
    let axis = (0..3).find(|&i| a[i] != b[i])?;
    let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
    if a[u] != b[u] || a[v] != b[v] {
        return None;
    }
    let (lo, hi) = (a[axis].min(b[axis]), a[axis].max(b[axis]));
    let band = lo.div_euclid(8);
    let offset = lo.rem_euclid(8) as u8;
    let end = offset + (hi - lo) as u8;
    debug_assert_eq!(band, key.owner.at[axis]);
    debug_assert!(end <= 8);
    Some((
        Line {
            domain: key.owner.domain,
            axis,
            fixed: [a[u], a[v]],
            band,
        },
        Edge {
            key,
            side,
            lo: offset,
            hi: end,
        },
    ))
}

fn primitive_edges(key: PrimitiveKey, primitive: Primitive) -> impl Iterator<Item = (Line, Edge)> {
    let edges = match primitive.shape {
        Shape::Quad { dir, width, height } => {
            let [a, b, c, d] = primitive.quad_corners(dir, width, height);
            let pairs = [(a, d), (b, c), (a, b), (d, c)];
            std::array::from_fn(|i| axis_edge(key, Some(i), pairs[i].0, pairs[i].1))
        }
        Shape::Template(tri) => {
            // Diagonal unit-cell edges have no interior sites and cannot
            // overlap axis edges along a positive-length interval.
            let [a, b, c] = tri.map(|p| primitive.absolute(p));
            [
                axis_edge(key, None, a, b),
                axis_edge(key, None, b, c),
                axis_edge(key, None, c, a),
                None,
            ]
        }
    };
    edges.into_iter().flatten()
}

fn line_masks(edges: &[Edge]) -> impl Iterator<Item = (PrimitiveKey, usize, u8)> + '_ {
    let sites = edges
        .iter()
        .fold(0u16, |sites, e| sites | (1 << e.lo) | (1 << e.hi));
    edges.iter().filter_map(move |e| {
        let cuts = (sites >> e.lo) as u8 & interior_mask(e.hi - e.lo);
        Some((e.key, e.side?, cuts))
    })
}

fn set_mask(chunks: &mut Chunks, key: PrimitiveKey, side: usize, cuts: u8) -> bool {
    let entry = chunks
        .get_mut(&key.owner)
        .expect("indexed owner")
        .get_mut(&key.local)
        .expect("indexed primitive");
    std::mem::replace(&mut entry.masks.0[side], cuts) != cuts
}

fn checked_updates(updates: &[ChunkUpdate<'_>]) -> Result<Chunks, IndexError> {
    let mut chunks = Chunks::with_capacity(updates.len());
    for &ChunkUpdate { owner, primitives } in updates {
        let hash_map::Entry::Vacant(slot) = chunks.entry(owner) else {
            return Err(IndexError::DuplicateChunk(owner));
        };
        let mut entries = BTreeMap::new();
        for &Input { local, primitive } in primitives {
            let key = PrimitiveKey { owner, local };
            if primitive.source.map(|x| x.div_euclid(8)) != owner.at {
                return Err(IndexError::WrongOwner(key));
            }
            primitive
                .validate()
                .map_err(|e| IndexError::Geometry(key, e))?;
            let entry = Entry {
                primitive,
                masks: EdgeMasks::NONE,
            };
            if entries.insert(local, entry).is_some() {
                return Err(IndexError::DuplicatePrimitive(key));
            }
        }
        slot.insert(entries);
    }
    Ok(chunks)
}

/// CPU index over complete geometry, independent of pools and frame visibility.
#[derive(Default)]
pub struct EdgeIndex {
    chunks: Chunks,
    lines: HashMap<Line, Vec<Edge>>,
}

impl EdgeIndex {
    pub fn from_chunks(chunks: &[ChunkUpdate<'_>]) -> Result<Self, IndexError> {
        let mut out = Self {
            chunks: checked_updates(chunks)?,
            ..Self::default()
        };
        out.chunks.retain(|_, entries| !entries.is_empty());
        for (&owner, entries) in &out.chunks {
            for (&local, e) in entries {
                let key = PrimitiveKey { owner, local };
                for (line, edge) in primitive_edges(key, e.primitive) {
                    out.lines.entry(line).or_default().push(edge);
                }
            }
        }
        for edges in out.lines.values() {
            for (key, side, cuts) in line_masks(edges) {
                set_mask(&mut out.chunks, key, side, cuts);
            }
        }
        Ok(out)
    }

    /// Applies the full batch before computing cuts on touched lines, including
    /// lines with unchanged neighboring owners. Invalid input has no effect.
    pub fn replace_chunks(&mut self, updates: &[ChunkUpdate<'_>]) -> Result<Rebuild, IndexError> {
        let mut touched = HashMap::<Line, Vec<Edge>>::new();
        let mut geometry_changed = BTreeSet::new();
        for (owner, mut next) in checked_updates(updates)? {
            let old = self.chunks.remove(&owner).unwrap_or_default();
            for (&local, e) in &old {
                if next.get(&local).is_some_and(|n| n.primitive == e.primitive) {
                    continue;
                }
                let key = PrimitiveKey { owner, local };
                geometry_changed.insert(key);
                for (line, _) in primitive_edges(key, e.primitive) {
                    touched.entry(line).or_default();
                }
            }
            for (&local, e) in &mut next {
                if let Some(prev) = old.get(&local).filter(|p| p.primitive == e.primitive) {
                    e.masks = prev.masks;
                    continue;
                }
                let key = PrimitiveKey { owner, local };
                geometry_changed.insert(key);
                for (line, edge) in primitive_edges(key, e.primitive) {
                    touched.entry(line).or_default().push(edge);
                }
            }
            if !next.is_empty() {
                self.chunks.insert(owner, next);
            }
        }

        let mut masks_changed = BTreeSet::new();
        for (line, added) in touched {
            let edges = self.lines.entry(line).or_default();
            edges.retain(|e| !geometry_changed.contains(&e.key));
            edges.extend(added);
            if edges.is_empty() {
                self.lines.remove(&line);
                continue;
            }
            for (key, side, cuts) in line_masks(edges) {
                if set_mask(&mut self.chunks, key, side, cuts) && !geometry_changed.contains(&key) {
                    masks_changed.insert(key);
                }
            }
        }
        let dirty_owners = geometry_changed
            .union(&masks_changed)
            .map(|key| key.owner)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        Ok(Rebuild {
            geometry_changed: geometry_changed.into_iter().collect(),
            masks_changed: masks_changed.into_iter().collect(),
            dirty_owners,
        })
    }

    pub fn triangulation(&self, key: PrimitiveKey) -> Option<Triangulation> {
        let e = self.chunks.get(&key.owner)?.get(&key.local)?;
        Some(Triangulation::from_valid(e.primitive, e.masks))
    }
}

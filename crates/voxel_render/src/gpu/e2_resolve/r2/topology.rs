use super::{EdgeMasks, GeometryError, Point, Primitive, Shape, Triangulation};
use std::collections::{BTreeSet, HashMap};
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Domain {
    pub entity: u32,
    pub lod: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ChunkKey {
    pub domain: Domain,
    /// Chunk8 index in this domain's integer grid, not its cell origin.
    pub at: Point,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PrimitiveKey {
    pub owner: ChunkKey,
    /// Caller-owned stable key within this Chunk8, not a frame ordinal.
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
    /// Whole Chunk8 geometry, not a patch. An empty slice removes the owner.
    pub primitives: &'a [Input],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    Demand,
    /// Unit-split the full edges with positive-length cross-owner witnesses,
    /// then project each seeded site onto all other edges containing it.
    ForceSharedCross8,
    /// Unit-split every edge along a Chunk8 boundary plane; elsewhere Demand.
    ForceAnyBoundary8,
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
            Self::WrongOwner(key) => {
                write!(f, "primitive source outside its owning Chunk8: {key:?}")
            }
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

#[derive(Debug, Default, PartialEq, Eq)]
pub struct Rebuild {
    pub lines_rechecked: usize,
    /// Live edges visited in old/new changed line bands, including witnesses.
    pub live_edges_rechecked: usize,
    pub scanned_owners: Vec<ChunkKey>,
    /// Added, removed or geometrically changed primitives (may also have cuts).
    pub geometry_changed: Vec<PrimitiveKey>,
    /// Only the surviving, geometrically unchanged primitives whose masks changed.
    pub masks_changed: Vec<PrimitiveKey>,
    /// Union of the above two invalidation sets, grouped by owner for publication.
    pub dirty_owners: Vec<ChunkKey>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IndexStats {
    pub chunks: usize,
    pub primitives: usize,
    pub lines: usize,
    pub axis_edges: usize,
    /// Used payload only; excludes bucket/vector headers, capacity and allocator overhead.
    pub axis_edge_bytes: usize,
    pub split_primitives: usize,
    pub split_edges: usize,
    pub interior_sites: usize,
}

#[derive(Clone, Copy)]
struct Entry {
    local: u32,
    primitive: Primitive,
    masks: EdgeMasks,
}

type Chunks = HashMap<ChunkKey, Vec<Entry>>;

// An edge's varying axis stays in one Chunk8 unit band. Different bands
// can only meet at an endpoint: no inter-band dependency or extrapolation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Line {
    domain: Domain,
    fixed: [i32; 2],
    band: i32,
    axis: u8,
}

impl Line {
    fn boundary(self) -> bool {
        self.fixed.into_iter().any(|v| v.rem_euclid(8) == 0)
    }

    fn owner(self, corner: u8) -> ChunkKey {
        let a = usize::from(self.axis);
        let mut at = [0; 3];
        at[a] = self.band;
        at[(a + 1) % 3] = self.fixed[0].div_euclid(8) - i32::from(corner & 1);
        at[(a + 2) % 3] = self.fixed[1].div_euclid(8) - i32::from(corner >> 1);
        ChunkKey {
            domain: self.domain,
            at,
        }
    }

    fn key(self, edge: Edge) -> PrimitiveKey {
        PrimitiveKey {
            owner: self.owner(edge.corner),
            local: edge.local,
        }
    }
}

#[derive(Clone, Copy)]
struct Edge {
    local: u32,
    lo: u8,
    hi: u8,
    // 0..4 is a quad side; 4 is a template witness without a writable mask.
    side: u8,
    // Supporting line determines the owner except for the two boundary choices.
    corner: u8,
}

impl Edge {
    fn interior(self) -> u8 {
        ((1u16 << self.hi) - (2u16 << self.lo)) as u8
    }

    fn units(self) -> u8 {
        self.interior() | (1 << self.lo)
    }
}

fn axis_edge(key: PrimitiveKey, side: u8, a: Point, b: Point) -> Option<(Line, Edge)> {
    let axis = (0..3).find(|&i| a[i] != b[i])?;
    let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
    if a[u] != b[u] || a[v] != b[v] {
        return None;
    }
    let (lo, hi) = (a[axis].min(b[axis]), a[axis].max(b[axis]));
    let band = lo.div_euclid(8);
    let corner_u = a[u].div_euclid(8) - key.owner.at[u];
    let corner_v = a[v].div_euclid(8) - key.owner.at[v];
    debug_assert_eq!(key.owner.at[axis], band);
    debug_assert!((0..=1).contains(&corner_u) && (0..=1).contains(&corner_v));
    let local_lo = lo.rem_euclid(8) as u8;
    let local_hi = local_lo + (hi - lo) as u8;
    debug_assert!(local_hi <= 8);
    Some((
        Line {
            domain: key.owner.domain,
            fixed: [a[u], a[v]],
            band,
            axis: axis as u8,
        },
        Edge {
            local: key.local,
            lo: local_lo,
            hi: local_hi,
            side,
            corner: (corner_u | (corner_v << 1)) as u8,
        },
    ))
}

fn primitive_edges(key: PrimitiveKey, primitive: Primitive) -> impl Iterator<Item = (Line, Edge)> {
    let edges = match primitive.shape {
        Shape::Quad { dir, width, height } => {
            let [a, b, c, d] = primitive.quad_corners(dir, width, height);
            let pairs = [(a, d), (b, c), (a, b), (d, c)];
            std::array::from_fn(|i| axis_edge(key, i as u8, pairs[i].0, pairs[i].1))
        }
        Shape::Template(tri) => {
            // A diagonal unit-cell edge has no interior lattice site, and
            // cannot share a positive interval with an axis-aligned edge.
            let [a, b, c] = tri.map(|p| primitive.absolute(p));
            [
                axis_edge(key, 4, a, b),
                axis_edge(key, 4, b, c),
                axis_edge(key, 4, c, a),
                None,
            ]
        }
    };
    edges.into_iter().flatten()
}

fn line_sites(policy: Policy, line: Line, edges: &[Edge]) -> u8 {
    if policy == Policy::ForceAnyBoundary8 && line.boundary() {
        return u8::MAX;
    }
    let mut sites = 0u8;
    for edge in edges {
        // 8 is a band endpoint and never an interior site; bit 0 is harmless.
        sites |= ((1u16 << edge.lo) | (1u16 << edge.hi)) as u8;
    }
    if policy == Policy::ForceSharedCross8 && line.boundary() {
        let mut owners = [0u8; 8];
        for edge in edges {
            for unit in edge.lo..edge.hi {
                owners[usize::from(unit)] |= 1 << edge.corner;
            }
        }
        let cross = owners
            .into_iter()
            .enumerate()
            .fold(0u8, |m, (i, o)| m | (u8::from(o.count_ones() > 1) << i));
        for edge in edges {
            if edge.units() & cross != 0 {
                sites |= edge.interior();
            }
        }
        // A seeded site only affects edges containing it. Any two intervals
        // containing it strictly overlap, so propagating via the site's union
        // is the full closure, without forcing distant linked intervals.
    }
    sites
}

fn entry_index(entries: &[Entry], local: u32) -> Option<usize> {
    entries.binary_search_by_key(&local, |e| e.local).ok()
}

fn entry(chunks: &Chunks, key: PrimitiveKey) -> Option<&Entry> {
    let entries = chunks.get(&key.owner)?;
    entry_index(entries, key.local).map(|i| &entries[i])
}

fn set_mask(chunks: &mut Chunks, key: PrimitiveKey, edge: Edge, sites: u8) -> bool {
    if edge.side == 4 {
        return false;
    }
    let entries = chunks.get_mut(&key.owner).expect("indexed owner");
    let i = entry_index(entries, edge.local).expect("indexed primitive");
    let slot = &mut entries[i].masks.0[usize::from(edge.side)];
    let new = (sites & edge.interior()) >> edge.lo;
    let changed = *slot != new;
    *slot = new;
    changed
}

fn checked_updates(updates: &[ChunkUpdate<'_>]) -> Result<Vec<(ChunkKey, Vec<Entry>)>, IndexError> {
    let mut sorted: Vec<_> = updates.iter().collect();
    sorted.sort_unstable_by_key(|u| u.owner);
    if let Some(dupe) = sorted.windows(2).find(|w| w[0].owner == w[1].owner) {
        return Err(IndexError::DuplicateChunk(dupe[0].owner));
    }
    sorted
        .into_iter()
        .map(|u| {
            let mut entries: Vec<_> = u
                .primitives
                .iter()
                .map(|p| Entry {
                    local: p.local,
                    primitive: p.primitive,
                    masks: EdgeMasks::NONE,
                })
                .collect();
            entries.sort_unstable_by_key(|e| e.local);
            if let Some(dupe) = entries.windows(2).find(|w| w[0].local == w[1].local) {
                return Err(IndexError::DuplicatePrimitive(PrimitiveKey {
                    owner: u.owner,
                    local: dupe[0].local,
                }));
            }
            for e in &entries {
                let key = PrimitiveKey {
                    owner: u.owner,
                    local: e.local,
                };
                if e.primitive.source.map(|x| x.div_euclid(8)) != u.owner.at {
                    return Err(IndexError::WrongOwner(key));
                }
                e.primitive
                    .validate()
                    .map_err(|e| IndexError::Geometry(key, e))?;
            }
            Ok((u.owner, entries))
        })
        .collect()
}

#[derive(Default)]
struct Delta {
    remove: Vec<(u8, u32)>,
    add: Vec<Edge>,
}

/// CPU index for one subdivision policy; no dependency on camera/prefix
/// visibility. Only complete, same-generation published geometry should feed
/// it. Each entity/LOD is independently keyed, never joined across domains.
pub struct EdgeIndex {
    policy: Policy,
    chunks: Chunks,
    lines: HashMap<Line, Vec<Edge>>,
}

impl EdgeIndex {
    pub fn from_chunks(policy: Policy, chunks: &[ChunkUpdate<'_>]) -> Result<Self, IndexError> {
        let mut out = Self {
            policy,
            chunks: HashMap::new(),
            lines: HashMap::new(),
        };
        for (owner, entries) in checked_updates(chunks)? {
            if entries.is_empty() {
                continue;
            }
            for e in &entries {
                let key = PrimitiveKey {
                    owner,
                    local: e.local,
                };
                for (line, edge) in primitive_edges(key, e.primitive) {
                    out.lines.entry(line).or_default().push(edge);
                }
            }
            out.chunks.insert(owner, entries);
        }
        for (&line, edges) in &out.lines {
            let sites = line_sites(policy, line, edges);
            for &edge in edges {
                set_mask(&mut out.chunks, line.key(edge), edge, sites);
            }
        }
        Ok(out)
    }

    /// Replace all geometry of the supplied owners as one CPU transaction.
    /// There is no remeshing here: supply all base producers changed by the
    /// authoritative edit (for example the opposite side of an edited face).
    /// The caller must publish base geometry and these cuts from the same generation.
    /// Invalid inputs leave the entire index unchanged.
    pub fn replace_chunks(&mut self, updates: &[ChunkUpdate<'_>]) -> Result<Rebuild, IndexError> {
        let updates = checked_updates(updates)?;
        let mut deltas = HashMap::<Line, Delta>::new();
        let mut geometry_changed = BTreeSet::new();
        for (owner, mut next) in updates {
            let old = self.chunks.remove(&owner).unwrap_or_default();
            for e in &old {
                if entry_index(&next, e.local).is_some_and(|i| next[i].primitive == e.primitive) {
                    continue;
                }
                let key = PrimitiveKey {
                    owner,
                    local: e.local,
                };
                geometry_changed.insert(key);
                for (line, edge) in primitive_edges(key, e.primitive) {
                    deltas
                        .entry(line)
                        .or_default()
                        .remove
                        .push((edge.corner, edge.local));
                }
            }
            for e in &mut next {
                if let Some(i) =
                    entry_index(&old, e.local).filter(|&i| old[i].primitive == e.primitive)
                {
                    e.masks = old[i].masks;
                    continue;
                }
                let key = PrimitiveKey {
                    owner,
                    local: e.local,
                };
                geometry_changed.insert(key);
                for (line, edge) in primitive_edges(key, e.primitive) {
                    deltas.entry(line).or_default().add.push(edge);
                }
            }
            if !next.is_empty() {
                self.chunks.insert(owner, next);
            }
        }

        let mut out = Rebuild {
            lines_rechecked: deltas.len(),
            ..Rebuild::default()
        };
        let mut scanned = BTreeSet::new();
        let mut masks_changed = BTreeSet::new();
        for (line, mut delta) in deltas {
            let edges = self.lines.entry(line).or_default();
            delta.remove.sort_unstable();
            edges.retain(|e| delta.remove.binary_search(&(e.corner, e.local)).is_err());
            edges.extend(delta.add);
            if edges.is_empty() {
                self.lines.remove(&line);
                continue;
            }
            out.live_edges_rechecked += edges.len();
            let sites = line_sites(self.policy, line, edges);
            for &edge in edges.iter() {
                let key = line.key(edge);
                scanned.insert(key.owner);
                if set_mask(&mut self.chunks, key, edge, sites) && !geometry_changed.contains(&key)
                {
                    masks_changed.insert(key);
                }
            }
        }
        out.dirty_owners = geometry_changed
            .union(&masks_changed)
            .map(|key| key.owner)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        out.geometry_changed = geometry_changed.into_iter().collect();
        out.masks_changed = masks_changed.into_iter().collect();
        out.scanned_owners = scanned.into_iter().collect();
        Ok(out)
    }

    pub fn triangulation(&self, key: PrimitiveKey) -> Option<Triangulation> {
        let e = entry(&self.chunks, key)?;
        Some(Triangulation::from_valid(e.primitive, e.masks))
    }

    pub fn stats(&self) -> IndexStats {
        let mut s = IndexStats {
            chunks: self.chunks.len(),
            lines: self.lines.len(),
            axis_edges: self.lines.values().map(Vec::len).sum(),
            ..IndexStats::default()
        };
        s.axis_edge_bytes = s.axis_edges * std::mem::size_of::<Edge>();
        for e in self.chunks.values().flatten() {
            s.primitives += 1;
            s.split_primitives += usize::from(e.masks != EdgeMasks::NONE);
            for side in e.masks.0 {
                s.split_edges += usize::from(side != 0);
                s.interior_sites += side.count_ones() as usize;
            }
        }
        s
    }
}

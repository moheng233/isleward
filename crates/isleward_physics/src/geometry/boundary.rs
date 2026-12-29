use std::{
    collections::HashSet,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use glam::{DVec3, I64Vec3, IVec3};
use voxel::{ModelVersion, Symbol, model::Slot};

use super::{Columns, Geometry, contact::PairView};
use crate::{
    CELL, Collider,
    broad_phase::{Aabb, LocalTree},
};

#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Raw(pub usize);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Merged(pub usize);

pub(crate) enum Membership<'a> {
    Single(usize),
    Indexed(usize, &'a [usize]),
    Cover(usize),
}

fn in_cover(leaf: &Collider, raw: &Collider) -> bool {
    leaf.min.cmple(raw.min).all() && leaf.max.cmpge(raw.max).all()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct GridKey(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Generation(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Revision {
    config: u64,
    token: u64,
}

impl Revision {
    pub fn new(config: u64) -> Self {
        // 不同分支可以发布相同配置序号，令牌只判同一份快照，不参与求解排序。
        static TOKEN: AtomicU64 = AtomicU64::new(0);
        let token = TOKEN
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
            .expect("配置快照令牌耗尽");
        Self { config, token }
    }

    pub fn config(self) -> u64 {
        self.config
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SourceKey {
    Cell {
        grid: GridKey,
        cell: IVec3,
        piece: u32,
    },
    Part {
        part: u64,
        piece: u32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SourceSpan {
    Cells {
        grid: GridKey,
        lo: I64Vec3,
        hi_exclusive: I64Vec3,
    },
    One(SourceKey),
}

impl SourceSpan {
    fn cells(grid: GridKey, c: &Collider) -> Self {
        Self::Cells {
            grid,
            lo: (c.min / CELL).as_i64vec3(),
            hi_exclusive: (c.max / CELL).as_i64vec3(),
        }
    }

    pub fn key_at(self, local: DVec3) -> SourceKey {
        match self {
            Self::One(key) => key,
            Self::Cells {
                grid,
                lo,
                hi_exclusive,
            } => {
                let cell = (local / CELL)
                    .floor()
                    .as_i64vec3()
                    .clamp(lo, hi_exclusive - I64Vec3::ONE);
                SourceKey::Cell {
                    grid,
                    cell: cell.as_ivec3(),
                    piece: 0,
                }
            }
        }
    }

    pub fn contains(self, key: SourceKey) -> bool {
        match (self, key) {
            (Self::One(k), _) => k == key,
            (
                Self::Cells {
                    grid,
                    lo,
                    hi_exclusive,
                },
                SourceKey::Cell {
                    grid: other,
                    cell,
                    piece: 0,
                },
            ) => {
                let cell = cell.as_i64vec3();
                grid == other && cell.cmpge(lo).all() && cell.cmplt(hi_exclusive).all()
            }
            _ => false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Change<'a> {
    pub base: Revision,
    pub next: Revision,
    pub old: &'a [Aabb],
    pub new: &'a [Aabb],
    pub reindex: &'a [SourceSpan],
}

#[derive(Clone, Copy)]
pub struct Snapshot<'a> {
    pub revision: Revision,
    pub motion: Generation,
    pub tree: &'a LocalTree,
    pub change: Option<Change<'a>>,
}

pub(crate) struct Sources {
    grid: GridKey,
    revision: Revision,
    motion: Generation,
    model: Option<Arc<ModelVersion>>,
    columns: Columns,
    parts: Arc<[(u64, u32)]>,
    change: Option<Delta>,
}

struct Delta {
    base: Revision,
    old: Vec<Aabb>,
    new: Vec<Aabb>,
    reindex: Vec<SourceSpan>,
}

#[derive(Default)]
struct RegionQueries {
    // 单格钻孔的初始小界、原整板与八个新分片无需分配查询表。
    inline: arrayvec::ArrayVec<(Aabb, u8), 10>,
    overflow: std::collections::HashMap<[u64; 6], u8>,
}

impl RegionQueries {
    fn first(&mut self, target: usize, bounds: Aabb) -> bool {
        let bit = 1_u8 << target;
        let visited = if let Some(i) = self.inline.iter().position(|(b, _)| *b == bounds) {
            &mut self.inline[i].1
        } else if !self.inline.is_full() {
            self.inline.push((bounds, bit));
            return true;
        } else {
            let [x, y, z] = bounds.min.to_array();
            let [u, v, w] = bounds.max.to_array();
            let key = [x, y, z, u, v, w].map(|a| if a == 0. { 0 } else { a.to_bits() });
            self.overflow.entry(key).or_default()
        };
        let first = *visited & bit == 0;
        *visited |= bit;
        first
    }
}

#[cfg(test)]
#[derive(Debug, Default)]
struct RegionVisits {
    seeds: [usize; 2],
    seed_hits: [usize; 2],
    processed: [usize; 2],
    interior: [usize; 2],
    interior_hits: [usize; 2],
    repeated: [usize; 2],
}

#[cfg(test)]
thread_local! {
    static REGION_VISITS: std::cell::RefCell<RegionVisits> = std::cell::RefCell::default();
}

impl Delta {
    fn cells(&mut self, old: &ModelVersion, new: &ModelVersion) {
        let empty = Slot::Empty;
        for change in &new.journal().changes {
            let before = old.block_slot(change.block).unwrap_or(&empty);
            let after = new.block_slot(change.block).unwrap_or(&empty);
            let origin = change.block * voxel::BLOCK_SIZE as i32;
            if !matches!(before, Slot::Chunk(_)) && !matches!(after, Slot::Chunk(_)) {
                if before.is_empty() != after.is_empty() {
                    let min = origin.as_dvec3() * CELL;
                    let bounds = Aabb {
                        min,
                        max: min + CELL * voxel::BLOCK_SIZE as f64,
                    };
                    if before.is_empty() {
                        self.new.push(bounds);
                    } else {
                        self.old.push(bounds);
                    }
                }
                continue;
            }
            let (lo, hi) = (change.local_aabb.min, change.local_aabb.max);
            for z in lo.z..=hi.z {
                for y in lo.y..=hi.y {
                    let mut start = [None; 2];
                    for x in lo.x..=hi.x + 1 {
                        let local = IVec3::new(x, y, z);
                        let (a, b) = if x <= hi.x {
                            (before.read(local), after.read(local))
                        } else {
                            (Symbol::AIR, Symbol::AIR)
                        };
                        let changed = a.shape() != b.shape();
                        for (side, symbol) in [a, b].into_iter().enumerate() {
                            if changed && !symbol.is_air() {
                                start[side].get_or_insert(x);
                            } else if let Some(first) = start[side].take() {
                                let min = (origin + IVec3::new(first, y, z)).as_dvec3() * CELL;
                                let max = min + DVec3::new(f64::from(x - first), 1., 1.) * CELL;
                                let out = if side == 0 {
                                    &mut self.old
                                } else {
                                    &mut self.new
                                };
                                out.push(Aabb { min, max });
                            }
                        }
                    }
                }
            }
        }
        for list in [&mut self.old, &mut self.new] {
            for [w, u, v] in [[1, 0, 2], [2, 0, 1], [0, 1, 2]] {
                let key = |b: &Aabb| [b.min[u], b.min[v], b.max[u], b.max[v], b.min[w]];
                list.sort_unstable_by(|a, b| key(a).partial_cmp(&key(b)).unwrap());
                list.dedup_by(|b, a| {
                    if a.max[w] == b.min[w] && key(a)[..4] == key(b)[..4] {
                        a.max[w] = b.max[w];
                        return true;
                    }
                    false
                });
            }
        }
    }

    fn parts(&mut self, old: &LocalTree, new: &LocalTree, ids: &[u64]) {
        let mut keys = ids.to_vec();
        keys.sort_unstable();
        keys.dedup();
        for (tree, other, out) in [(old, new, &mut self.old), (new, old, &mut self.new)] {
            let parts = &tree.sources.as_ref().unwrap().parts;
            let offset = tree.len() - parts.len();
            for &part in &keys {
                let start = parts.partition_point(|&(p, _)| p < part);
                let end = parts.partition_point(|&(p, _)| p <= part);
                for (index, &(_, piece)) in parts[start..end].iter().enumerate() {
                    let collider = tree.raw(Raw(offset + start + index));
                    let key = SourceKey::Part { part, piece };
                    if other
                        .raw_for(key)
                        .is_none_or(|raw| other.raw(raw) != collider)
                    {
                        out.push(collider.into());
                    }
                }
            }
        }
    }

    fn changed_partition(trees: [&LocalTree; 2], parts: bool, mut add: impl FnMut(usize, usize)) {
        let sources = trees.map(|t| t.sources.as_ref().unwrap());
        let partitions = [0, 1].map(|s| trees[s].voxel_partition(sources[s].columns.len()));
        if !parts && !partitions.iter().any(|p| p.1) {
            return;
        }
        let ranges = [0, 1].map(|s| {
            let split = partitions[s].0;
            if !parts {
                return 0..split;
            }
            // 直通部件按实例键排序，只有重切过的分区才按几何序归并。
            let end = trees[s].surface_len();
            if end - split == sources[s].parts.len() {
                return end..end;
            }
            split..end
        });
        // 挤出轴序和同跨度校验可以改变远处分片，撤撑界仍只取原格和部件差。
        for hull in [true, false] {
            let [mut left, mut right] = [0, 1].map(|side| {
                ranges[side]
                    .clone()
                    .filter_map(move |i| {
                        #[cfg(test)]
                        super::surface::scans::record(|s| s.fallback_checks += 1);
                        let tree = trees[side];
                        let c = tree.leaf(Merged(i));
                        if c.hull.is_some() != hull {
                            return None;
                        }
                        if !parts {
                            return Some((i, c, &[][..]));
                        }
                        let Membership::Indexed(offset, group) = tree.membership(i) else {
                            unreachable!()
                        };
                        if group.len() == 1 && tree.raw(Raw(offset + group[0])) == c {
                            return None;
                        }
                        Some((i, c, group))
                    })
                    .peekable()
            });
            while let (Some(&(i, a, owners)), Some(&(j, b, next))) = (left.peek(), right.peek()) {
                let order = super::collider_order(a, b);
                let same = a == b
                    && owners
                        .iter()
                        .map(|&k| sources[0].parts[k])
                        .eq(next.iter().map(|&k| sources[1].parts[k]));
                if !order.is_gt() {
                    left.next();
                    if !same {
                        add(0, i)
                    }
                }
                if !order.is_lt() {
                    right.next();
                    if !same {
                        add(1, j)
                    }
                }
            }
            for (i, ..) in left {
                add(0, i);
            }
            for (j, ..) in right {
                add(1, j);
            }
        }
    }

    fn regions(&mut self, old: &LocalTree, new: &LocalTree, voxel_bounds: usize) {
        if self.old.is_empty() && self.new.is_empty() {
            return;
        }
        let mut unique = HashSet::new();
        let mut visited = HashSet::new();
        let mut pending = Vec::new();
        let trees = [old, new];
        let mut add = |side, i| {
            if visited.insert((side, i)) {
                pending.push((side, i));
            }
        };
        if voxel_bounds != 0 {
            Self::changed_partition(trees, false, &mut add);
        }
        if self.old.len() + self.new.len() > voxel_bounds {
            Self::changed_partition(trees, true, &mut add);
        }
        let mut queries = RegionQueries::default();
        for (side, tree) in trees.iter().enumerate() {
            for &bounds in self.old.iter().chain(&self.new) {
                if !queries.first(side, bounds) {
                    continue;
                }
                #[cfg(test)]
                REGION_VISITS.with_borrow_mut(|w| w.seeds[side] += 1);
                tree.surface().any(bounds, |i| {
                    #[cfg(test)]
                    REGION_VISITS.with_borrow_mut(|w| w.seed_hits[side] += 1);
                    add(side, i);
                    false
                });
            }
        }
        while let Some((side, i)) = pending.pop() {
            #[cfg(test)]
            REGION_VISITS.with_borrow_mut(|w| w.processed[side] += 1);
            let tree = trees[side];
            let other = trees[1 - side];
            let leaf = tree.leaf(Merged(i));
            let mut insert = |span| {
                if unique.insert(span) {
                    self.reindex.push(span);
                }
            };
            match tree.membership(i) {
                Membership::Cover(_) => {
                    insert(SourceSpan::cells(tree.sources.as_ref().unwrap().grid, leaf))
                }
                Membership::Single(raw) => insert(tree.source_span(Raw(raw)).unwrap()),
                Membership::Indexed(offset, members) => {
                    let first = tree.source_span(Raw(offset + members[0])).unwrap();
                    if let SourceSpan::Cells { grid, .. } = first
                        && leaf.hull.is_none()
                    {
                        insert(SourceSpan::cells(grid, leaf));
                    } else {
                        for &index in members {
                            insert(tree.source_span(Raw(offset + index)).unwrap());
                        }
                    }
                }
            }
            // 首圈已完整查过闭界，同一目标树上的内界不会再发现新叶。来源仍逐叶记入。
            if !queries.first(1 - side, leaf.into()) {
                continue;
            }
            // 两版交替查有体积交集的分片，避免沿贴面整墙扩散。
            let interior = Aabb {
                min: leaf.min.map(f64::next_up),
                max: leaf.max.map(f64::next_down),
            };
            #[cfg(test)]
            REGION_VISITS.with_borrow_mut(|w| w.interior[1 - side] += 1);
            other.surface().any(interior, |j| {
                #[cfg(test)]
                REGION_VISITS.with_borrow_mut(|w| {
                    w.interior_hits[1 - side] += 1;
                    w.repeated[1 - side] += usize::from(visited.contains(&(1 - side, j)));
                });
                if visited.insert((1 - side, j)) {
                    pending.push((1 - side, j));
                }
                false
            });
        }
    }
}

impl Geometry {
    pub fn sourced_tree(
        &self,
        grid: GridKey,
        revision: Revision,
        motion: Generation,
        parts: impl IntoIterator<Item = (u64, u32, Collider)>,
        previous: Option<(&LocalTree, &[u64])>,
    ) -> LocalTree {
        let prior = previous.and_then(|(tree, keys)| {
            let base = tree.sources.as_deref()?;
            if grid != base.grid || motion != base.motion {
                return None;
            }
            let same = match (&base.model, &self.source) {
                (None, None) => true,
                (Some(old), Some(new)) if Arc::ptr_eq(old, new) => true,
                (Some(old), Some(new))
                    if new.follows(old)
                        && old.version().checked_add(1) == Some(new.version())
                        && new.journal().source_revision == old.version() =>
                {
                    false
                }
                _ => return None,
            };
            if base.revision.config.checked_add(1) != Some(revision.config)
                && !(same && keys.is_empty() && revision == base.revision)
            {
                return None;
            }
            Some((tree, base, keys, same))
        });
        let (mut tree, part_keys) = match prior {
            Some((tree, base, [], true)) => {
                if revision == base.revision {
                    return tree.clone();
                }
                (tree.clone(), base.parts.clone())
            }
            Some((tree, base, [], false)) => (
                self.collision_tree(std::iter::empty()).reuse_parts(tree),
                base.parts.clone(),
            ),
            _ => {
                let mut parts: Vec<_> = parts.into_iter().collect();
                parts.sort_unstable_by_key(|(part, piece, _)| (*part, *piece));
                let keys: Arc<[_]> = parts
                    .iter()
                    .map(|&(part, piece, _)| (part, piece))
                    .collect();
                assert!(keys.windows(2).all(|w| w[0] != w[1]), "重复的部件碰撞片号");
                (
                    self.collision_tree(parts.into_iter().map(|(_, _, c)| c)),
                    keys,
                )
            }
        };
        tree.sources = Some(Arc::new(Sources {
            grid,
            revision,
            motion,
            model: self.source.clone(),
            columns: self.columns.clone(),
            parts: part_keys,
            change: None,
        }));
        if let Some((old, base, keys, same)) = prior {
            let mut delta = Delta {
                base: base.revision,
                old: Vec::new(),
                new: Vec::new(),
                reindex: Vec::new(),
            };
            if !same {
                delta.cells(base.model.as_ref().unwrap(), self.source.as_ref().unwrap());
            }
            let voxel_bounds = delta.old.len() + delta.new.len();
            if !keys.is_empty() {
                delta.parts(old, &tree, keys);
            }
            delta.regions(old, &tree, voxel_bounds);
            Arc::get_mut(tree.sources.as_mut().unwrap()).unwrap().change = Some(delta);
        }
        tree
    }
}

impl LocalTree {
    pub fn snapshot(&self) -> Option<Snapshot<'_>> {
        let sources = self.sources.as_ref()?;
        Some(Snapshot {
            revision: sources.revision,
            motion: sources.motion,
            tree: self,
            change: sources.change.as_ref().map(|change| Change {
                base: change.base,
                next: sources.revision,
                old: &change.old,
                new: &change.new,
                reindex: &change.reindex,
            }),
        })
    }

    pub fn raw_for(&self, key: SourceKey) -> Option<Raw> {
        let sources = self.sources.as_ref()?;
        match key {
            SourceKey::Part { part, piece } => {
                let i = sources.parts.binary_search(&(part, piece)).ok()?;
                Some(Raw(self.len() - sources.parts.len() + i))
            }
            SourceKey::Cell { grid, cell, .. } if grid == sources.grid => {
                let min = cell.as_dvec3() * CELL;
                let mut result = None;
                self.any(
                    Aabb {
                        min,
                        max: min + CELL,
                    },
                    |i| {
                        if self
                            .source_span(Raw(i))
                            .is_some_and(|span| span.contains(key))
                        {
                            result = Some(Raw(i));
                            return true;
                        }
                        false
                    },
                );
                result
            }
            _ => None,
        }
    }

    pub fn source_span(&self, Raw(i): Raw) -> Option<SourceSpan> {
        let sources = self.sources.as_ref()?;
        let start = self.len() - sources.parts.len();
        if i >= start {
            let &(part, piece) = sources.parts.get(i - start)?;
            return Some(SourceSpan::One(SourceKey::Part { part, piece }));
        }
        let (shape, piece) = sources.columns.select(i)?;
        if shape.hull.is_none() {
            return Some(SourceSpan::cells(sources.grid, shape));
        }
        Some(SourceSpan::One(SourceKey::Cell {
            grid: sources.grid,
            cell: (shape.min / CELL).floor().as_ivec3(),
            piece: u32::from(piece),
        }))
    }

    pub fn visit_merged(&self, raw: Raw, mut visit: impl FnMut(Merged) -> bool) -> bool {
        let shape = self.raw(raw);
        self.surface().any(shape.into(), |i| {
            let found = match self.membership(i) {
                Membership::Single(index) => raw.0 == index,
                Membership::Indexed(start, indices) => raw
                    .0
                    .checked_sub(start)
                    .is_some_and(|j| indices.binary_search(&j).is_ok()),
                Membership::Cover(end) => raw.0 < end && in_cover(self.leaf(Merged(i)), shape),
            };
            found && visit(Merged(i))
        })
    }
}

#[derive(Clone, Copy)]
pub(crate) enum View<'a> {
    One(&'a Collider),
    Tree(&'a LocalTree),
}

impl<'a> View<'a> {
    pub(crate) fn raw(&self, Raw(index): Raw) -> &'a Collider {
        match *self {
            Self::One(c) => &std::slice::from_ref(c)[index],
            Self::Tree(t) => t.raw(Raw(index)),
        }
    }

    pub(crate) fn leaf(&self, Merged(index): Merged) -> &'a Collider {
        match *self {
            Self::One(c) => &std::slice::from_ref(c)[index],
            Self::Tree(t) => t.leaf(Merged(index)),
        }
    }

    pub(crate) fn raw_for(&self, key: SourceKey) -> Option<Raw> {
        match self {
            Self::One(_) => None,
            Self::Tree(t) => t.raw_for(key),
        }
    }

    pub(crate) fn source_span(&self, index: Raw) -> Option<SourceSpan> {
        match self {
            Self::One(_) => None,
            Self::Tree(t) => t.source_span(index),
        }
    }

    pub(crate) fn visit_raw(
        &self,
        bounds: Aabb,
        mut visit: impl FnMut(Raw, &Collider) -> bool,
    ) -> bool {
        match self {
            Self::One(c) => bounds.intersects(Aabb::from(*c)) && visit(Raw(0), c),
            Self::Tree(t) => t.visit_raw(bounds, |i| visit(i, t.raw(i))),
        }
    }

    pub(crate) fn visit_members(
        &self,
        merged: Merged,
        bounds: Aabb,
        mut visit: impl FnMut(Raw) -> bool,
    ) -> bool {
        let leaf = self.leaf(merged);
        let Some(bounds) = clipped(bounds, leaf) else {
            return false;
        };
        let Self::Tree(tree) = self else {
            return overlaps_hull(bounds, leaf) && visit(Raw(0));
        };
        let (start, indices) = match tree.membership(merged.0) {
            Membership::Cover(end) => {
                return tree.any(bounds, |i| {
                    i < end && in_cover(leaf, tree.raw(Raw(i))) && visit(Raw(i))
                });
            }
            Membership::Single(i) => (i, &[0][..]),
            Membership::Indexed(start, group) => (start, group),
        };
        let mut test = |i| {
            let raw = self.raw(Raw(i));
            let Some(common) = clipped(bounds, raw) else {
                return false;
            };
            // 背衬可分给多个棱柱：同一个原叶的两半不能互相取得归属。
            let hull = if raw.hull.is_some() { raw } else { leaf };
            overlaps_hull(common, hull) && visit(Raw(i))
        };
        if indices.len() <= 4 {
            return indices.iter().any(|i| test(start + i));
        }
        tree.any(bounds, |i| {
            i.checked_sub(start)
                .is_some_and(|j| indices.binary_search(&j).is_ok())
                && test(i)
        })
    }
}

fn clipped(bounds: Aabb, c: &Collider) -> Option<Aabb> {
    let min = bounds.min.max(c.min);
    let max = bounds.max.min(c.max);
    min.cmple(max).all().then_some(Aabb { min, max })
}

fn overlaps_hull(bounds: Aabb, collider: &Collider) -> bool {
    let Some(hull) = &collider.hull else {
        return true;
    };
    let center = (bounds.min + bounds.max) * 0.5;
    let half = (bounds.max - bounds.min) * 0.5;
    let tolerance = collider
        .min
        .abs()
        .max(collider.max.abs())
        .max_element()
        .max(1.)
        * (32. * f64::EPSILON);
    let intersects = |axis: DVec3| {
        let radius = axis.abs().dot(half + tolerance);
        let mut below = false;
        let mut above = false;
        for &p in &hull.vertices {
            let position = axis.dot(p - center);
            below |= position <= radius;
            above |= position >= -radius;
            if below && above {
                return true;
            }
        }
        false
    };
    hull.normals.iter().copied().all(intersects)
        && hull.edges.iter().all(|&(i, j)| {
            let edge = hull.vertices[i] - hull.vertices[j];
            DVec3::AXES
                .into_iter()
                .all(|axis| intersects(axis.cross(edge)))
        })
}

pub(crate) fn candidates(pair: &PairView<'_>, margin: f64, visit: impl FnMut([Merged; 2])) {
    LocalTree::visit_surface_pairs(pair.sides, pair.b_in_a, margin, visit);
}

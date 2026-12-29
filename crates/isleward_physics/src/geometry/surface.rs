use std::{collections::BTreeMap, sync::Arc};

use glam::{DVec3, I64Vec2 as Point, I64Vec3, IVec3};

use super::{
    BlockGeometry, Blocks, Columns, block_key,
    storage::{self, Pages, Summary},
};
use crate::{CELL, Collider, Hull, broad_phase::Aabb};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Section {
    lo: [i64; 2],
    hi: [i64; 2],
    cut: [i64; 2],
}

#[derive(Clone, Copy)]
struct Axis {
    u: usize,
    v: usize,
    w: usize,
}

impl Axis {
    fn new(w: usize) -> Self {
        let [u, v] = [[1, 2], [0, 2], [0, 1]][w];
        Self { u, v, w }
    }

    fn point(self, p: Point, depth: i64) -> DVec3 {
        let mut out = DVec3::ZERO;
        out[self.u] = p.x as f64;
        out[self.v] = p.y as f64;
        out[self.w] = depth as f64;
        out * CELL
    }

    fn section(self, c: &Collider) -> Option<(Section, [i64; 2])> {
        let grid = |x: DVec3| {
            let q = (x / CELL).as_i64vec3();
            (q.as_dvec3() * CELL == x
                && q.cmpge(I64Vec3::splat(i32::MIN as i64)).all()
                && q.cmple(I64Vec3::splat(i32::MAX as i64 + 1)).all())
            .then_some(q)
        };
        let a = grid(c.min)?;
        let b = grid(c.max)?;
        let mut section = Section {
            lo: [a[self.u], a[self.v]],
            hi: [b[self.u], b[self.v]],
            cut: [0, 0],
        };
        if let Some(h) = &c.hull {
            if h.vertices.len() != 6 || b[self.u] - a[self.u] != 1 || b[self.v] - a[self.v] != 1 {
                return None;
            }
            let mut mask = [0_u8; 2];
            for &vertex in &h.vertices {
                let p = grid(vertex)?;
                if !(p.cmpeq(a) | p.cmpeq(b)).all() {
                    return None;
                }
                let corner = 2 * (p[self.u] - a[self.u]) + p[self.v] - a[self.v];
                mask[usize::from(p[self.w] == b[self.w])] |= 1 << corner;
            }
            if mask[0] != mask[1] || mask[0].count_ones() != 3 {
                return None;
            }
            let missing = (15 ^ mask[0]).trailing_zeros() as i64;
            section.cut = [2 * (missing >> 1) - 1, 2 * (missing & 1) - 1];
        }
        Some((section, [a[self.w], b[self.w]]))
    }

    fn prism(self, ring: &[Point], span: [i64; 2]) -> Collider {
        let mut lo = DVec3::splat(f64::INFINITY);
        let mut hi = DVec3::splat(f64::NEG_INFINITY);
        let mut vertices = Vec::with_capacity(2 * ring.len());
        let mut normals = vec![DVec3::AXES[self.w], -DVec3::AXES[self.w]];
        let mut edges = Vec::with_capacity(3 * ring.len());
        for (j, depth) in span.into_iter().enumerate() {
            let base = vertices.len();
            for (i, &p) in ring.iter().enumerate() {
                let point = self.point(p, depth);
                lo = lo.min(point);
                hi = hi.max(point);
                vertices.push(point);
                let next = (i + 1) % ring.len();
                edges.push((base + i, base + next));
                if j == 0 {
                    edges.push((i, i + ring.len()));
                    let edge = ring[next] - p;
                    normals.push(self.point(Point::new(edge.y, -edge.x), 0).normalize());
                }
            }
        }
        Collider {
            min: lo,
            max: hi,
            hull: Some(Arc::new(Hull {
                vertices: vertices.into(),
                normals: normals.into(),
                edges: edges.into(),
            })),
        }
    }
}

impl Section {
    fn corner(self, direction: Point) -> Point {
        Point::select(direction.cmpgt(Point::ZERO), self.hi.into(), self.lo.into())
    }

    fn vertices(self) -> impl Iterator<Item = Point> {
        let cut = Point::from(self.cut);
        [
            Point::ONE,
            Point::new(-1, 1),
            -Point::ONE,
            Point::new(1, -1),
        ]
        .into_iter()
        .filter(move |&d| d != cut)
        .map(move |d| self.corner(d))
    }

    fn area2(self) -> i128 {
        let d = Point::from(self.hi) - Point::from(self.lo);
        2 * d.x as i128 * d.y as i128 - i128::from(self.cut != [0, 0])
    }
}

fn det(a: Point, b: Point) -> i128 {
    a.x as i128 * b.y as i128 - a.y as i128 * b.x as i128
}

fn outline(mut points: Vec<Point>) -> Vec<Point> {
    points.sort_unstable_by_key(|p| (p.y, p.x));
    points.dedup();
    let mut ring = Vec::new();
    for _ in 0..2 {
        let start = ring.len();
        for &p in &points {
            while ring.len() >= start + 2 {
                let n = ring.len();
                let q = ring[n - 1];
                if det(q - ring[n - 2], p - q) > 0 {
                    break;
                }
                ring.pop();
            }
            ring.push(p);
        }
        ring.pop();
        points.reverse();
    }
    ring
}

// 面积相等只有在各片内部不重叠时才能证明凸包没有填孔。
fn disjoint(group: &[Section]) -> bool {
    let mut events = Vec::with_capacity(2 * group.len());
    for &s in group {
        events.push((s.lo[0], true, s.lo[1], s.hi[1]));
        events.push((s.hi[0], false, s.lo[1], s.hi[1]));
    }
    events.sort_unstable();
    let mut active = BTreeMap::new();
    for (_, enter, lo, hi) in events {
        if !enter {
            active.remove(&lo);
            continue;
        }
        if active
            .range(..hi)
            .next_back()
            .is_some_and(|(_, &end)| end > lo)
        {
            return false;
        }
        active.insert(lo, hi);
    }
    true
}

fn convex_section(group: &[Section]) -> Option<Vec<Point>> {
    let hull = outline(group.iter().flat_map(|s| s.vertices()).collect());
    let area: i128 = hull
        .iter()
        .zip(hull.iter().cycle().skip(1))
        .map(|(&a, &b)| det(a, b))
        .sum();
    let filled: i128 = group.iter().map(|s| s.area2()).sum();
    (area == filled && disjoint(group)).then_some(hull)
}

type Indexed = (usize, Collider);

struct Origins {
    count: usize,
    joins: Vec<[usize; 2]>,
}

impl Origins {
    fn join(&mut self, a: usize, b: usize) -> usize {
        let index = self.count + self.joins.len();
        self.joins.push([a, b]);
        index
    }

    fn finish(self, shapes: &[Indexed]) -> Members {
        let mut entries = vec![0; shapes.len()];
        let mut stack = Vec::new();
        let mut group = Vec::new();
        for (i, &(origin, _)) in shapes.iter().enumerate() {
            if origin < self.count {
                entries[i] = origin;
                continue;
            }
            stack.push(origin);
            group.clear();
            while let Some(node) = stack.pop() {
                if node < self.count {
                    group.push(node);
                } else {
                    stack.extend(self.joins[node - self.count]);
                }
            }
            group.sort_unstable();
            group.dedup();
            entries[i] = self.count + entries.len();
            entries.push(group.len());
            entries.extend_from_slice(&group);
        }
        Members {
            count: self.count,
            entries: entries.into_boxed_slice(),
        }
    }
}

pub(crate) struct Members {
    count: usize,
    entries: Box<[usize]>,
}

impl Members {
    pub(crate) fn get(&self, i: usize) -> &[usize] {
        // 单来源直接内联；仅合并项指向同一数组尾部的有序成员段。
        let Some(start) = self.entries[i].checked_sub(self.count) else {
            return &self.entries[i..=i];
        };
        &self.entries[start + 1..][..self.entries[start]]
    }
}

fn strips(
    axis: Axis,
    span: [i64; 2],
    layer: &Layer,
    origins: &mut Origins,
    out: &mut Vec<Indexed>,
) -> BTreeMap<usize, Point> {
    let group = &layer.sections;
    let mut boxes = BTreeMap::new();
    let mut slopes = Vec::new();
    for (index, &s) in group.iter().enumerate() {
        let d = Point::from(s.cut);
        if d == Point::ZERO {
            for dir in [
                Point::ONE,
                Point::new(-1, 1),
                -Point::ONE,
                Point::new(1, -1),
            ] {
                boxes.insert((dir.to_array(), s.corner(dir).to_array()), index);
            }
        } else {
            let p = s.corner(d) * d;
            slopes.push((s.cut, p.x + p.y, p.x, s, index));
        }
    }
    slopes.sort_unstable();
    let mut cuts = BTreeMap::new();
    let mut i = 0;
    while i < slopes.len() {
        let (dir, level, _, first, index) = slopes[i];
        let mut origin = layer.origins[index];
        let d = Point::from(dir);
        let mut last = first;
        i += 1;
        while let Some(&(next, k, x, s, index)) = slopes.get(i) {
            if next != dir || k != level || x != slopes[i - 1].2 + 1 {
                break;
            }
            // 两片斜面仅共棱。两者间的半格必须从同跨度的实心背衬切出。
            let corner = last.corner(d) - Point::new(0, d.y);
            let Some(&back) = boxes.get(&(dir, corner.to_array())) else {
                break;
            };
            if cuts.contains_key(&back) {
                break;
            }
            cuts.insert(back, d);
            origin = origins.join(origin, layer.origins[back]);
            origin = origins.join(origin, layer.origins[index]);
            last = s;
            i += 1;
        }
        let ring = outline(first.vertices().chain(last.vertices()).collect());
        out.push((origin, axis.prism(&ring, span)));
    }
    for (&index, &d) in &cuts {
        let s = group[index];
        let p = s.corner(d);
        let mut points: Vec<_> = s.vertices().filter(|&v| v != p).collect();
        points.extend([p - Point::new(d.x, 0), p - Point::new(0, d.y)]);
        out.push((layer.origins[index], axis.prism(&outline(points), span)));
    }
    cuts
}

#[derive(Default)]
struct Layer {
    sections: Vec<Section>,
    origins: Vec<usize>,
    boxes: Vec<Indexed>,
}

fn extrude(
    shapes: &mut Vec<Indexed>,
    boxes: &mut Vec<Indexed>,
    origins: &mut Origins,
    axis: Axis,
    axes: u8,
) {
    let mut pieces = Vec::new();
    shapes.retain(|(origin, c)| {
        let Some((section, span)) = axis.section(c) else {
            return true;
        };
        pieces.push((section, span, *origin));
        false
    });
    if pieces.is_empty() {
        return;
    }
    pieces.sort_unstable();
    let mut layers = BTreeMap::<[i64; 2], Layer>::new();
    let mut input = pieces.into_iter().peekable();
    while let Some((s, mut span, mut origin)) = input.next() {
        while let Some((_, next, other)) = input.next_if(|(p, t, _)| *p == s && span[1] == t[0]) {
            span[1] = next[1];
            origin = origins.join(origin, other);
        }
        let layer = layers.entry(span).or_default();
        layer.sections.push(s);
        layer.origins.push(origin);
    }
    // 先跨块恢复背衬的完整跨度。仅在确有同跨度斜面的层中建立截面目录。
    if axes & (1 << axis.w) != 0 {
        join_boxes(boxes, origins, axis);
    }
    boxes.retain(|entry| {
        let Some((s, span)) = axis.section(&entry.1) else {
            return true;
        };
        let Some(layer) = layers.get_mut(&span) else {
            return true;
        };
        layer.sections.push(s);
        layer.origins.push(entry.0);
        layer.boxes.push(entry.clone());
        false
    });
    for (span, layer) in layers {
        let group = &layer.sections;
        if group.len() > 1
            && let Some(hull) = convex_section(group)
        {
            let origin = layer
                .origins
                .into_iter()
                .reduce(|a, b| origins.join(a, b))
                .unwrap();
            shapes.push((origin, axis.prism(&hull, span)));
        } else {
            let cuts = strips(axis, span, &layer, origins, shapes);
            let start = group.len() - layer.boxes.len();
            for (i, entry) in layer.boxes.into_iter().enumerate() {
                if !cuts.contains_key(&(start + i)) {
                    boxes.push(entry);
                }
            }
        }
    }
}

fn join_boxes(shapes: &mut Vec<Indexed>, origins: &mut Origins, axis: Axis) {
    let Axis { u, v, w } = axis;
    shapes.sort_unstable_by(|(_, a), (_, b)| {
        let key = |c: &Collider| [c.min[u], c.min[v], c.max[u], c.max[v], c.min[w], c.max[w]];
        key(a).partial_cmp(&key(b)).unwrap()
    });
    shapes.dedup_by(|(other, b), (index, a)| {
        if a.max[w] != b.min[w]
            || a.min[u] != b.min[u]
            || a.min[v] != b.min[v]
            || a.max[u] != b.max[u]
            || a.max[v] != b.max[v]
        {
            return false;
        }
        a.max[w] = b.max[w];
        *index = origins.join(*index, *other);
        true
    });
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct CellBox {
    lo: [i32; 3],
    hi: [i32; 3],
}

impl CellBox {
    fn from(c: &Collider) -> Self {
        debug_assert!(c.hull.is_none());
        Self {
            lo: (c.min / CELL).as_ivec3().to_array(),
            // 闭端点保证最后一格和第一格都能用有符号 32 位键表示。
            hi: (c.max / CELL - 1.).as_ivec3().to_array(),
        }
    }

    fn collider(self) -> Collider {
        Collider::cuboid(
            IVec3::from_array(self.lo).as_dvec3() * CELL,
            (IVec3::from_array(self.hi).as_dvec3() + 1.) * CELL,
        )
    }

    fn owner(self) -> [i32; 3] {
        self.lo.map(|i| i.div_euclid(voxel::BLOCK_SIZE as i32))
    }

    fn key(self, Axis { u, v, w }: Axis) -> [u8; 20] {
        let fields = [self.lo[u], self.lo[v], self.hi[u], self.hi[v], self.lo[w]];
        let mut key = [0; 20];
        for (out, i) in key.as_chunks_mut::<4>().0.iter_mut().zip(fields) {
            *out = ((i as u32) ^ (1 << 31)).to_be_bytes();
        }
        key
    }

    fn indexed(self, w: usize) -> bool {
        // 块内贪心已经穷尽同截面贴合。前序轴只跨块缝，不能制造新的块内贴合。
        let n = voxel::BLOCK_SIZE as i32;
        self.lo[w].rem_euclid(n) == 0
            || self.hi[w].rem_euclid(n) == n - 1
            || self.lo[w].div_euclid(n) != self.hi[w].div_euclid(n)
    }

    fn neighbor(self, axis: Axis, key: &[u8; 20], hi: i32) -> Option<Self> {
        if self.key(axis)[..16] != key[..16] {
            return None;
        }
        let mut other = self;
        other.lo[axis.w] = (u32::from_be_bytes(key[16..].try_into().unwrap()) ^ (1 << 31)) as i32;
        other.hi[axis.w] = hi;
        Some(other)
    }
}

type Intervals = Pages<20, i32, usize>;
pub(crate) type CoverBlocks = Pages<12, Arc<BlockGeometry>, CoverSummary>;
pub(crate) type CoverCursor<'a> = storage::Cursor<'a, 12, Arc<BlockGeometry>, CoverSummary>;

pub(crate) type Checked = Result<f64, Arc<str>>;

#[cfg(test)]
thread_local! {
    pub(crate) static LEAF_CHECKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn valid_bounds(c: &Collider) -> bool {
    c.min.is_finite() && c.max.is_finite() && c.min.cmplt(c.max).all()
}

pub(crate) fn check<'a>(mut leaves: impl Iterator<Item = &'a Collider>) -> Checked {
    leaves.try_fold(f64::MAX, |min, c| {
        #[cfg(test)]
        LEAF_CHECKS.set(LEAF_CHECKS.get() + 1);
        if !valid_bounds(c) {
            return Err("invalid collider bounds".into());
        }
        let thickness = if c.hull.is_some() {
            crate::solver::leaf(c)?.1.ccd_thickness()
        } else {
            ((c.max - c.min) * 0.5).min_element()
        };
        Ok(min.min(thickness))
    })
}

pub(crate) struct CoverSummary {
    pub(crate) bounds: Aabb,
    pub(crate) leaves: usize,
    checked: Checked,
}

impl CoverSummary {
    fn new(page: &BlockGeometry) -> Self {
        Self {
            bounds: page.bounds(),
            leaves: page.colliders.len(),
            checked: check(page.colliders.iter()),
        }
    }
}

impl Summary for CoverSummary {
    fn join(left: &Self, right: &Self) -> Self {
        Self {
            bounds: left.bounds.union(right.bounds),
            leaves: left.leaves + right.leaves,
            checked: left
                .checked
                .clone()
                .and_then(|l| right.checked.clone().map(|r| l.min(r))),
        }
    }

    fn weight(&self) -> usize {
        self.leaves
    }
}

const COUPLED: u8 = 1 << 3;

struct Dependencies {
    flags: u8,
    pages: usize,
}

impl Summary for Dependencies {
    fn join(left: &Self, right: &Self) -> Self {
        Self {
            flags: left.flags | right.flags,
            pages: left.pages + right.pages,
        }
    }

    fn weight(&self) -> usize {
        self.pages
    }
}

#[derive(Clone, Default)]
pub(crate) struct Hulls {
    dependencies: Pages<12, (), Dependencies>,
    pub(crate) blocks: CoverBlocks,
    pub(crate) columns: Columns,
}

impl Hulls {
    fn remove(&mut self, key: &[u8; 12]) {
        self.dependencies.remove(key);
        self.columns.replace(self.blocks.get(key), None);
        self.blocks.remove(key);
    }
}

fn coupled(blocks: &Blocks, c: &Collider, axis: Axis, section: Section, span: [i64; 2]) -> bool {
    let p = (c.min / CELL).as_i64vec3();
    for d in 0..3 {
        for step in [-1, 1] {
            let mut cell = p;
            cell[d] += step;
            let Ok(_) = i32::try_from(cell[d]) else {
                continue;
            };
            let position = cell
                .as_ivec3()
                .div_euclid(IVec3::splat(voxel::BLOCK_SIZE as i32));
            let Some(block) = blocks.get(&block_key(position)) else {
                continue;
            };
            let center = (cell.as_dvec3() + 0.5) * CELL;
            if block
                .tree
                .get()
                .unwrap()
                .at_cell(&block.colliders, center, |other| {
                    let Some((cross, range)) = axis.section(other) else {
                        return false;
                    };
                    if d == axis.w {
                        cross == section
                    } else {
                        range == span
                    }
                })
            {
                return true;
            }
        }
    }
    false
}

#[derive(Clone, Default)]
pub(crate) struct BoxRuns {
    axes: [Intervals; 3],
    pub(crate) blocks: CoverBlocks,
    pub(crate) columns: Columns,
    pub(crate) hulls: Option<Arc<Hulls>>,
}

struct Edit {
    shape: CellBox,
    sign: i32,
}

impl BoxRuns {
    pub(crate) fn checked(&self) -> Checked {
        let boxes = self
            .blocks
            .summary()
            .map_or(Ok(f64::MAX), |s| s.checked.clone())?;
        let hulls = self.hulls.as_ref().and_then(|h| h.blocks.summary());
        Ok(boxes.min(hulls.map_or(Ok(f64::MAX), |s| s.checked.clone())?))
    }

    pub(super) fn certified(&self, raw: &Blocks) -> Option<&Self> {
        let Some(hulls) = &self.hulls else {
            return Some(self);
        };
        let flags = hulls.dependencies.summary()?.flags;
        if flags & COUPLED != 0 {
            return None;
        }
        // X 与通用 XYZ 的首轮重合。Y/Z 预拼必须看原块两端，合并叶会隐藏内部块缝。
        if let Some(boxes) = self.blocks.summary() {
            let span = CELL * voxel::BLOCK_SIZE as f64;
            for (i, [lower, upper]) in raw.summary()?.seams.into_iter().enumerate() {
                let w = i + 1;
                if flags & (1 << w) != 0
                    && lower & upper != 0
                    && (boxes.bounds.min[w] / span).floor() + 1.
                        < (boxes.bounds.max[w] / span).ceil()
                {
                    return None;
                }
            }
        }
        Some(self)
    }

    fn update_hulls(&mut self, blocks: &Blocks, position: IVec3) {
        let key = block_key(position);
        if let Some(block) = blocks.get(&key) {
            self.check_hulls(key, blocks, block);
        } else if let Some(hulls) = &mut self.hulls
            && hulls.dependencies.get(&key).is_some()
        {
            Arc::make_mut(hulls).remove(&key);
        }
        for d in IVec3::AXES {
            for neighbor in [position + d, position - d] {
                let key = block_key(neighbor);
                if self
                    .hulls
                    .as_ref()
                    .is_some_and(|h| h.dependencies.get(&key).is_some())
                    && let Some(block) = blocks.get(&key)
                {
                    self.check_hulls(key, blocks, block);
                }
            }
        }
    }

    fn check_hulls(&mut self, key: [u8; 12], blocks: &Blocks, block: &Arc<BlockGeometry>) {
        let mut flags = 0;
        let mut shapes = Vec::new();
        for c in block.colliders.iter().filter(|c| c.hull.is_some()) {
            #[cfg(test)]
            scans::record(|s| s.hull_checks += 1);
            if !block.pieces.is_empty() {
                flags = COUPLED;
                break;
            }
            let Some((axis, (section, span))) = (0..3).find_map(|w| {
                let axis = Axis::new(w);
                axis.section(c).map(|pair| (axis, pair))
            }) else {
                shapes.push(c.clone());
                continue;
            };
            if coupled(blocks, c, axis, section, span) {
                flags = COUPLED;
                break;
            }
            flags |= 1 << axis.w;
            shapes.push(axis.prism(&outline(section.vertices().collect()), span));
        }
        if flags == 0 && shapes.is_empty() {
            if let Some(hulls) = &mut self.hulls
                && hulls.dependencies.get(&key).is_some()
            {
                Arc::make_mut(hulls).remove(&key);
            }
            return;
        }
        let hulls = Arc::make_mut(self.hulls.get_or_insert_with(Arc::default));
        hulls
            .dependencies
            .insert(key, (), Dependencies { flags, pages: 1 });
        let previous = hulls.blocks.get(&key);
        if flags == COUPLED {
            hulls.columns.replace(previous, None);
            hulls.blocks.remove(&key);
            return;
        }
        if previous.is_some_and(|b| b.colliders == shapes) {
            return;
        }
        let page = if shapes == block.colliders {
            block.clone()
        } else {
            Self::page(shapes)
        };
        hulls.columns.replace(previous, Some(&page));
        let summary = CoverSummary::new(&page);
        hulls.blocks.insert(key, page, summary);
    }

    pub(super) fn build(blocks: &Blocks, columns: &Columns, len: usize) -> Self {
        #[cfg(test)]
        scans::record(|s| s.cold += len);
        let mut runs = Self::default();
        let mut boxes = Vec::with_capacity(len);
        boxes.extend(
            columns
                .iter()
                .filter(|c| c.hull.is_none())
                .map(CellBox::from),
        );
        if boxes.len() < len {
            for (key, block) in blocks.iter() {
                runs.check_hulls(*key, blocks, block);
            }
        }
        for (w, intervals) in runs.axes.iter_mut().enumerate() {
            let axis = Axis::new(w);
            let Axis { u, v, .. } = axis;
            let key = |b: &CellBox| [b.lo[u], b.lo[v], b.hi[u], b.hi[v], b.lo[w]];
            boxes.sort_unstable_by_key(key);
            boxes.dedup_by(|b, a| {
                if a.hi[w].checked_add(1) != Some(b.lo[w]) || key(a)[..4] != key(b)[..4] {
                    return false;
                }
                a.hi[w] = b.hi[w];
                true
            });
            for &b in boxes.iter().filter(|b| b.indexed(w)) {
                intervals.insert(b.key(axis), b.hi[w], 1);
            }
        }
        let share = boxes.len() >= len - boxes.len();
        if share {
            runs.columns = columns.clone();
        }
        boxes.sort_unstable_by_key(|b| (b.owner(), *b));
        for group in boxes.chunk_by(|a, b| a.owner() == b.owner()) {
            let key = block_key(group[0].owner().into());
            let base = blocks.get(&key).unwrap();
            let block = if base.colliders.len() == group.len()
                && group.iter().copied().eq(base
                    .colliders
                    .iter()
                    .filter(|c| c.hull.is_none())
                    .map(CellBox::from))
            {
                base.clone()
            } else {
                Self::page(group.iter().map(|b| b.collider()).collect())
            };
            if !share || !Arc::ptr_eq(base, &block) {
                runs.columns.replace(share.then_some(base), Some(&block));
            }
            runs.store(key, block);
        }
        if share && boxes.len() < len {
            for (key, block) in blocks.iter() {
                if runs.blocks.get(key).is_none() {
                    runs.columns.replace(Some(block), None);
                }
            }
        }
        runs
    }

    fn page(colliders: Vec<Collider>) -> Arc<BlockGeometry> {
        Arc::new(BlockGeometry {
            colliders,
            pieces: Vec::new(),
            tree: Default::default(),
        })
    }

    fn store(&mut self, key: [u8; 12], block: Arc<BlockGeometry>) {
        let summary = CoverSummary::new(&block);
        self.blocks.insert(key, block, summary);
    }

    pub(super) fn updated(
        &self,
        old: &Blocks,
        new: &Blocks,
        dirty: impl Iterator<Item = IVec3>,
    ) -> Self {
        let mut runs = self.clone();
        let mut edits = Vec::new();
        let mixed = new.summary().is_some_and(|s| !s.boxes_only);
        if !mixed {
            runs.hulls = None;
        }
        for block in dirty {
            let key = block_key(block);
            let before = old.get(&key).map_or(&[][..], |b| b.colliders.as_slice());
            let after = new.get(&key).map_or(&[][..], |b| b.colliders.as_slice());
            if mixed {
                runs.update_hulls(new, block);
            }
            #[cfg(test)]
            scans::record(|s| s.dirty_raw += before.len() + after.len());
            for (from, to, sign) in [(before, after, -1), (after, before, 1)] {
                let mut other = to.iter().filter(|c| c.hull.is_none()).peekable();
                for c in from.iter().filter(|c| c.hull.is_none()) {
                    while other
                        .next_if(|v| super::collider_order(v, c).is_lt())
                        .is_some()
                    {}
                    if other.next_if(|v| *v == c).is_none() {
                        runs.apply(0, CellBox::from(c), sign, &mut edits);
                    }
                }
            }
        }
        #[cfg(test)]
        scans::record(|s| s.emitted += edits.len());
        edits.sort_unstable_by_key(|e| (e.shape.owner(), e.shape));
        edits.dedup_by(|b, a| {
            if a.shape != b.shape {
                return false;
            }
            a.sign += b.sign;
            true
        });
        edits.retain(|e| e.sign != 0);
        #[cfg(test)]
        scans::record(|s| s.net += edits.len());
        for group in edits.chunk_by(|a, b| a.shape.owner() == b.shape.owner()) {
            runs.rewrite(group, new);
        }
        runs
    }

    fn apply(&mut self, w: usize, mut b: CellBox, sign: i32, edits: &mut Vec<Edit>) {
        if w == 3 {
            edits.push(Edit { shape: b, sign });
            return;
        }
        if !b.indexed(w) {
            self.apply(w + 1, b, sign, edits);
            return;
        }
        #[cfg(test)]
        scans::record(|s| s.axes[w] += 1);
        let axis = Axis::new(w);
        let key = b.key(axis);
        let left = || {
            self.axes[w]
                .predecessor(&key)
                .and_then(|(k, &end)| b.neighbor(axis, k, end))
        };
        if sign < 0 {
            let run = self.axes[w]
                .get(&key)
                .map(|&end| {
                    let mut run = b;
                    run.hi[w] = end;
                    run
                })
                .or_else(left)
                .expect("删除的整盒不在本版区间内");
            assert!(b.hi[w] <= run.hi[w]);
            self.remove(axis, run, edits);
            if run.lo[w] < b.lo[w] {
                let mut prefix = run;
                prefix.hi[w] = b.lo[w] - 1;
                self.add(axis, prefix, edits);
            }
            if b.hi[w] < run.hi[w] {
                let mut suffix = run;
                suffix.lo[w] = b.hi[w] + 1;
                self.add(axis, suffix, edits);
            }
            return;
        }
        if let Some(run) = left()
            && run.hi[w].checked_add(1) == Some(b.lo[w])
        {
            self.remove(axis, run, edits);
            b.lo[w] = run.lo[w];
        }
        if let Some((k, &end)) = self.axes[w].successor(&key)
            && let Some(run) = b.neighbor(axis, k, end)
            && b.hi[w].checked_add(1) == Some(run.lo[w])
        {
            self.remove(axis, run, edits);
            b.hi[w] = run.hi[w];
        }
        self.add(axis, b, edits);
    }

    fn remove(&mut self, axis: Axis, run: CellBox, edits: &mut Vec<Edit>) {
        assert!(self.axes[axis.w].remove(&run.key(axis)));
        self.apply(axis.w + 1, run, -1, edits);
    }

    fn add(&mut self, axis: Axis, run: CellBox, edits: &mut Vec<Edit>) {
        self.axes[axis.w].insert(run.key(axis), run.hi[axis.w], 1);
        self.apply(axis.w + 1, run, 1, edits);
    }

    fn rewrite(&mut self, edits: &[Edit], raw: &Blocks) {
        let key = block_key(edits[0].shape.owner().into());
        let previous = self.blocks.get(&key);
        let mut old = previous.map_or(&[][..], |p| p.colliders.as_slice());
        #[cfg(test)]
        scans::record(|s| {
            s.pages += 1;
            s.prior_page_leaves += old.len();
        });
        let mut boxes = Vec::with_capacity(old.len() + edits.len());
        for edit in edits {
            let split = old.partition_point(|c| CellBox::from(c) < edit.shape);
            boxes.extend_from_slice(&old[..split]);
            old = &old[split..];
            if edit.sign == 1 {
                boxes.push(edit.shape.collider());
            } else {
                debug_assert_eq!(edit.sign, -1);
                debug_assert_eq!(CellBox::from(&old[0]), edit.shape);
                old = &old[1..];
            }
        }
        boxes.extend_from_slice(old);
        if boxes.is_empty() {
            self.columns.replace(previous, None);
            self.blocks.remove(&key);
            return;
        }
        let block = match raw.get(&key) {
            Some(source) if source.colliders == boxes => source.clone(),
            _ => Self::page(boxes),
        };
        self.columns.replace(previous, Some(&block));
        self.store(key, block);
    }
}

const LARGE: usize = 1024;

// 散列只排除根本没有相对端面的方向。桶冲突会多排一次序，绝不能代替精确贴合判定。
fn possible_axes<'a>(source: impl Iterator<Item = &'a Collider>) -> u8 {
    let mut planes = [0u8; 8192];
    let mut axes = 0;
    for c in source.filter(|c| c.hull.is_none()) {
        for w in 0..3 {
            let bit = 1 << w;
            if axes & bit != 0 {
                continue;
            }
            let bucket = |x: f64| (x / CELL) as i64 as usize & (planes.len() - 1);
            let (lo, hi) = (bucket(c.min[w]), bucket(c.max[w]));
            axes |= (planes[hi] | (planes[lo] >> 3)) & bit;
            planes[lo] |= bit;
            planes[hi] |= bit << 3;
        }
        if axes == 7 {
            break;
        }
    }
    axes
}

pub(crate) struct Surface {
    pub colliders: Arc<[Collider]>,
    pub patch: Option<LeafPatch>,
    pub members: Members,
}

pub(crate) struct LeafPatch {
    pub retained: Vec<usize>,
    pub added: Vec<usize>,
}

pub(crate) fn compile(source: &[Collider]) -> Option<Surface> {
    // 非法盒不能被拼入正常分片，也不能进入浮点排序。保留原叶以交给绑定校验。
    if source.iter().any(|c| !valid_bounds(c)) {
        return None;
    }
    compile_iter(source.len(), || source.iter())
}

pub(crate) fn compile_iter<'a, I: Iterator<Item = &'a Collider>>(
    len: usize,
    source: impl Fn() -> I,
) -> Option<Surface> {
    #[cfg(test)]
    scans::record(|s| s.generic += len);
    if len < 2 {
        return None;
    }
    let simple = !source().any(|c| c.hull.is_some());
    let large = len >= LARGE;
    let axes = if large { possible_axes(source()) } else { 7 };
    if axes == 0 && simple {
        return None;
    }
    let mut origins = Origins {
        count: len,
        joins: Vec::new(),
    };
    let mut shapes = Vec::new();
    let mut boxes = Vec::with_capacity(len);
    for (i, c) in source().enumerate() {
        if c.hull.is_some() {
            shapes.push((i, c.clone()));
        } else {
            boxes.push((i, c.clone()));
        }
    }
    for w in 0..3 {
        extrude(&mut shapes, &mut boxes, &mut origins, Axis::new(w), axes);
    }
    for w in 0..3 {
        if axes & (1 << w) != 0 {
            join_boxes(&mut boxes, &mut origins, Axis::new(w));
        }
    }
    if shapes.len() + boxes.len() >= len {
        return None;
    }
    shapes.sort_unstable_by(|(_, a), (_, b)| super::collider_order(a, b));
    boxes.sort_unstable_by(|(_, a), (_, b)| super::collider_order(a, b));
    let patch = (large && len - boxes.len() <= len / 16).then(|| {
        let mut retained = vec![usize::MAX; len];
        let mut added: Vec<_> = (0..shapes.len()).collect();
        for (i, &(old, _)) in boxes.iter().enumerate() {
            let index = i + shapes.len();
            if old >= len {
                added.push(index);
            } else {
                retained[old] = index;
            }
        }
        LeafPatch { retained, added }
    });
    shapes.extend(boxes);
    let members = origins.finish(&shapes);
    Some(Surface {
        colliders: shapes.into_iter().map(|(_, c)| c).collect(),
        patch,
        members,
    })
}

#[cfg(test)]
pub(crate) mod scans {
    use std::cell::Cell;

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(crate) struct Work {
        pub cold: usize,
        pub generic: usize,
        pub dirty_raw: usize,
        pub axes: [usize; 3],
        pub emitted: usize,
        pub net: usize,
        pub pages: usize,
        pub prior_page_leaves: usize,
        pub nodes: usize,
        pub leaf_tests: usize,
        pub hull_checks: usize,
        pub hull_nodes: usize,
        pub fallback_checks: usize,
    }

    thread_local! { static WORK: Cell<Work> = Cell::default(); }

    pub(crate) fn record(change: impl FnOnce(&mut Work)) {
        WORK.with(|slot| {
            let mut work = slot.get();
            change(&mut work);
            slot.set(work);
        });
    }

    pub(crate) fn take() -> Work {
        WORK.take()
    }
}

#[cfg(test)]
mod tests;

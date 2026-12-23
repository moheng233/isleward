use std::{collections::BTreeMap, sync::Arc};

use glam::{DVec3, I64Vec2 as Point, I64Vec3};

use crate::{CELL, Collider, Hull};

#[cfg(test)]
mod tests;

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

type IndexedBox = (usize, Collider);

fn strips(
    axis: Axis,
    span: [i64; 2],
    group: &[Section],
    out: &mut Vec<Collider>,
) -> BTreeMap<Section, Point> {
    let mut boxes = BTreeMap::new();
    let mut slopes = Vec::new();
    for &s in group {
        let d = Point::from(s.cut);
        if d == Point::ZERO {
            for dir in [
                Point::ONE,
                Point::new(-1, 1),
                -Point::ONE,
                Point::new(1, -1),
            ] {
                boxes.insert((dir.to_array(), s.corner(dir).to_array()), s);
            }
        } else {
            let p = s.corner(d) * d;
            slopes.push((s.cut, p.x + p.y, p.x, s));
        }
    }
    slopes.sort_unstable();
    let mut cuts = BTreeMap::new();
    let mut i = 0;
    while i < slopes.len() {
        let (dir, level, _, first) = slopes[i];
        let d = Point::from(dir);
        let mut last = first;
        i += 1;
        while let Some(&(next, k, x, s)) = slopes.get(i) {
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
            last = s;
            i += 1;
        }
        out.push(axis.prism(
            &outline(first.vertices().chain(last.vertices()).collect()),
            span,
        ));
    }
    for (&s, &d) in &cuts {
        let p = s.corner(d);
        let mut points: Vec<_> = s.vertices().filter(|&v| v != p).collect();
        points.extend([p - Point::new(d.x, 0), p - Point::new(0, d.y)]);
        out.push(axis.prism(&outline(points), span));
    }
    cuts
}

#[derive(Default)]
struct Layer {
    sections: Vec<Section>,
    boxes: Vec<IndexedBox>,
}

fn extrude(shapes: &mut Vec<Collider>, boxes: &mut Vec<IndexedBox>, axis: Axis, axes: u8) {
    let mut pieces = Vec::new();
    shapes.retain(|c| {
        let Some(piece) = axis.section(c) else {
            return true;
        };
        pieces.push(piece);
        false
    });
    if pieces.is_empty() {
        return;
    }
    pieces.sort_unstable();
    let mut layers = BTreeMap::<[i64; 2], Layer>::new();
    let mut input = pieces.into_iter().peekable();
    while let Some((s, mut span)) = input.next() {
        while let Some((_, next)) = input.next_if(|(p, t)| *p == s && span[1] == t[0]) {
            span[1] = next[1];
        }
        layers.entry(span).or_default().sections.push(s);
    }
    // 先跨块恢复背衬的完整跨度。仅在确有同跨度斜面的层中建立截面目录。
    if axes & (1 << axis.w) != 0 {
        join_boxes(boxes, axis);
    }
    boxes.retain(|entry| {
        let Some((s, span)) = axis.section(&entry.1) else {
            return true;
        };
        let Some(layer) = layers.get_mut(&span) else {
            return true;
        };
        layer.sections.push(s);
        layer.boxes.push(entry.clone());
        false
    });
    for (span, layer) in layers {
        let group = &layer.sections;
        if group.len() > 1
            && let Some(hull) = convex_section(group)
        {
            shapes.push(axis.prism(&hull, span));
        } else {
            let mut cuts = strips(axis, span, group, shapes);
            let start = group.len() - layer.boxes.len();
            for (&s, entry) in group[start..].iter().zip(layer.boxes) {
                if cuts.remove(&s).is_none() {
                    boxes.push(entry);
                }
            }
        }
    }
}

fn join_boxes(shapes: &mut Vec<IndexedBox>, axis: Axis) {
    let Axis { u, v, w } = axis;
    shapes.sort_unstable_by(|(_, a), (_, b)| {
        let key = |c: &Collider| [c.min[u], c.min[v], c.max[u], c.max[v], c.min[w], c.max[w]];
        key(a).partial_cmp(&key(b)).unwrap()
    });
    shapes.dedup_by(|(_, b), (index, a)| {
        if a.max[w] != b.min[w]
            || a.min[u] != b.min[u]
            || a.min[v] != b.min[v]
            || a.max[u] != b.max[u]
            || a.max[v] != b.max[v]
        {
            return false;
        }
        a.max[w] = b.max[w];
        *index = usize::MAX;
        true
    });
}

const LARGE: usize = 1024;

// 散列只排除根本没有相对端面的方向。桶冲突会多排一次序，绝不能代替精确贴合判定。
fn possible_axes(source: &[Collider]) -> u8 {
    let mut planes = [0u8; 8192];
    let mut axes = 0;
    for c in source.iter().filter(|c| c.hull.is_none()) {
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
}

pub(crate) struct LeafPatch {
    pub retained: Vec<usize>,
    pub added: Vec<usize>,
}

pub(crate) fn compile(source: &[Collider]) -> Option<Surface> {
    if source.len() < 2 {
        return None;
    }
    let simple = !source.iter().any(|c| c.hull.is_some());
    let large = source.len() >= LARGE;
    let axes = if large { possible_axes(source) } else { 7 };
    if axes == 0 && simple {
        return None;
    }
    let mut shapes = Vec::new();
    let mut boxes = Vec::with_capacity(source.len());
    for (i, c) in source.iter().enumerate() {
        if c.hull.is_some() {
            shapes.push(c.clone());
        } else {
            boxes.push((i, c.clone()));
        }
    }
    for w in 0..3 {
        extrude(&mut shapes, &mut boxes, Axis::new(w), axes);
    }
    for w in 0..3 {
        if axes & (1 << w) != 0 {
            join_boxes(&mut boxes, Axis::new(w));
        }
    }
    if shapes.len() + boxes.len() >= source.len() {
        return None;
    }
    super::sort_colliders(&mut shapes);
    boxes.sort_unstable_by(|(_, a), (_, b)| super::collider_order(a, b));
    let patch = (large && source.len() - boxes.len() <= source.len() / 16).then(|| {
        let mut retained = vec![usize::MAX; source.len()];
        let mut added: Vec<_> = (0..shapes.len()).collect();
        for (i, &(old, _)) in boxes.iter().enumerate() {
            let index = i + shapes.len();
            if old == usize::MAX {
                added.push(index);
            } else {
                retained[old] = index;
            }
        }
        LeafPatch { retained, added }
    });
    shapes.extend(boxes.into_iter().map(|(_, c)| c));
    Some(Surface {
        colliders: shapes.into(),
        patch,
    })
}

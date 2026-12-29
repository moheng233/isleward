use super::{
    boundary::{Merged, Raw, View},
    contact::{
        Axis, Exclusion, Feature, Kind, PairView, Patch, Patches, Response, RowKey, Site, Witness,
        contact_roundoff,
    },
    convex,
    distance::Convex,
};
use crate::{Collider, broad_phase::Aabb, precision::OVERLAP_M};
use glam::DVec3;
use std::cmp::Ordering;

#[cfg(test)]
mod tests;

type Anchors = [DVec3; 2];
type Region = Vec<Anchors>;

fn tolerance(p: DVec3) -> f64 {
    (64. * f64::EPSILON * p.abs().max_element()).max(OVERLAP_M)
}

fn bounds(anchors: &[Anchors], side: usize) -> Aabb {
    let mut min = anchors[0][side];
    let mut max = min;
    for p in anchors {
        min = min.min(p[side]);
        max = max.max(p[side]);
    }
    Aabb { min, max }.expanded(tolerance(min.abs().max(max.abs())))
}

fn coincident(a: Anchors, b: Anchors) -> bool {
    (0..2).all(|i| a[i].abs_diff_eq(b[i], tolerance(a[i]).max(tolerance(b[i]))))
}

fn interpolate(a: Anchors, b: Anchors, t: f64) -> Anchors {
    std::array::from_fn(|i| a[i] + t * (b[i] - a[i]))
}

fn normals(pair: &PairView, n: DVec3) -> [DVec3; 2] {
    [n, pair.b_in_a.rotation.conjugate() * -n]
}

fn extends(shape: &Convex, p: DVec3, n: DVec3) -> bool {
    (shape.support(n) - p).dot(n) > tolerance(p)
}

fn contains_raw(view: &View, raw: Raw) -> bool {
    match view {
        View::One(_) => raw.0 == 0,
        View::Tree(tree) => raw.0 < tree.len(),
    }
}

pub(crate) fn visible(side: &View, raw: Raw, local: DVec3, outward: DVec3) -> bool {
    if !local.is_finite() || !outward.is_normalized() || !contains_raw(side, raw) {
        return false;
    }
    let current = Convex::new(side.raw(raw));
    let eps = tolerance(local);
    if !current.inside(local, eps) || extends(&current, local, outward) {
        return false;
    }
    let query = Aabb {
        min: local,
        max: local,
    }
    .expanded(eps);
    !side.visit_raw(query, |other, c| {
        let shape = Convex::new(c);
        other != raw && extends(&shape, local, outward) && shape.inside(local, eps)
    })
}

#[derive(Clone, Copy)]
struct Plane {
    origin: DVec3,
    n: DVec3,
}

impl Plane {
    fn distance(self, p: DVec3) -> f64 {
        let d = (p - self.origin).dot(self.n);
        if d.abs() <= tolerance(p) { 0. } else { d }
    }
}

fn planes<'a>(shape: &'a Convex<'_>) -> impl Iterator<Item = Plane> + 'a {
    shape.normals().iter().map(|&n| Plane {
        origin: shape.support(n),
        n,
    })
}

fn face_normal(shape: &Convex, side: usize, region: &[Anchors], outward: DVec3) -> Option<DVec3> {
    if region.iter().all(|p| !extends(shape, p[side], outward)) {
        return Some(outward);
    }
    planes(shape)
        .filter(|plane| {
            plane.n.dot(outward) > 0. && region.iter().all(|p| plane.distance(p[side]) == 0.)
        })
        .max_by(|a, b| a.n.dot(outward).total_cmp(&b.n.dot(outward)))
        .map(|plane| plane.n)
}

fn continuous_face(a: &Convex, b: &Convex, p: DVec3, m: DVec3) -> bool {
    if extends(b, p, m)
        || !b
            .normals()
            .iter()
            .any(|n| n.abs_diff_eq(m, 64. * f64::EPSILON))
    {
        return false;
    }
    let active = || {
        planes(a)
            .chain(planes(b))
            .filter(|plane| plane.distance(p) == 0.)
    };
    active()
        .filter_map(|plane| m.cross(plane.n).try_normalize())
        .any(|u| {
            [u, -u]
                .into_iter()
                .any(|d| active().all(|plane| d.dot(plane.n) <= 64. * f64::EPSILON))
        })
}

fn connected_at(view: &View, a: &Convex, b: &Convex, p: DVec3, m: DVec3) -> bool {
    if continuous_face(a, b, p, m) {
        return true;
    }
    if extends(b, p, m)
        || !b
            .normals()
            .iter()
            .any(|n| n.abs_diff_eq(m, 64. * f64::EPSILON))
    {
        return false;
    }
    // 同一顶点可被多片三角面围绕。只沿经过该点的共边走，不能跨过缺口。
    let mut fan = Vec::new();
    view.visit_raw(Aabb { min: p, max: p }.expanded(tolerance(p)), |raw, c| {
        let shape = Convex::new(c);
        if shape.inside(p, tolerance(p)) && !extends(&shape, p, m) {
            fan.push(raw);
        }
        false
    });
    let mut reached = 0;
    for i in 0..=fan.len() {
        let next;
        let from = if i == 0 {
            a
        } else if i <= reached {
            next = Convex::new(view.raw(fan[i - 1]));
            &next
        } else {
            break;
        };
        let start = reached;
        for j in start..fan.len() {
            let c = Convex::new(view.raw(fan[j]));
            if continuous_face(from, &c, p, m) {
                if continuous_face(&c, b, p, m) {
                    return true;
                }
                fan.swap(reached, j);
                reached += 1;
            }
        }
    }
    false
}

// 叶对的最短轴可能指向剖分棱。只有每个支撑极点都被同体邻片覆盖，
// 且两片外表面在极点处沿共边连通时，才有连续面的替换证据。
fn seam_axis(
    pair: &PairView,
    leaves: [Merged; 2],
    face: &[Witness],
    mask: Option<&Exclusion>,
) -> Option<DVec3> {
    let n = normals(pair, face[0].n_a);
    let shapes: [_; 2] = std::array::from_fn(|i| Convex::new(pair.sides[i].leaf(leaves[i])));
    let low = face.iter().map(|p| p.gap).reduce(f64::min)?;
    let support = [shapes[0].support(n[0]), shapes[1].support(n[1])];
    let gap_n = (pair.b_in_a.point(support[1]) - support[0]).dot(n[0]);
    let roundoff = 64.
        * f64::EPSILON
        * support[0]
            .abs()
            .max(support[1].abs())
            .max(pair.b_in_a.translation.abs())
            .max_element()
            .max(1.);
    let mut best: Option<(f64, DVec3)> = None;
    for i in 0..2 {
        let j = 1 - i;
        let view = &pair.sides[i];
        let View::Tree(tree) = view else {
            continue;
        };
        let face_axis = shapes[i]
            .normals()
            .iter()
            .any(|m| m.abs_diff_eq(n[i], 64. * f64::EPSILON));
        if tree.len() == 1 || (face_axis && low >= -tolerance(face[0].local[i])) {
            continue;
        }
        let cut_by_mount = |raw: Raw, neighbor: &Collider| {
            let Some(mask) = mask else { return false };
            let parent = &pair.sides[mask.parent];
            let Some(housing) = mask
                .raw_housing(parent)
                .filter(|&h| contains_raw(parent, h))
            else {
                return false;
            };
            if !(i == mask.parent && raw == housing)
                && !parent.visit_members(
                    leaves[mask.parent],
                    Aabb::from(parent.raw(housing)),
                    |r| r == housing,
                )
            {
                return false;
            }
            let child = 1 - mask.parent;
            let mut domain = Aabb::from(pair.sides[child].leaf(leaves[child]));
            if i == child {
                domain = domain.union(Aabb::from(neighbor));
            }
            domain
                .expanded(tolerance(domain.min.abs().max(domain.max.abs())))
                .intersects(mask.head_local)
        };
        let active = |k: usize, plane: Plane| {
            let side = &pair.sides[k];
            face.iter().all(|v| {
                let p = v.local[k];
                plane.distance(p) == 0.
                    && (support[k] - p).dot(n[k]) <= roundoff
                    && side.visit_members(
                        leaves[k],
                        Aabb { min: p, max: p }.expanded(tolerance(p)),
                        |raw| visible(side, raw, p, plane.n),
                    )
            })
        };
        let mut candidate = None;
        for v in face.iter().filter(|p| p.gap <= low + roundoff) {
            let p = v.local[i];
            if (support[i] - p).dot(n[i]) > roundoff {
                continue;
            }
            let query = Aabb { min: p, max: p }.expanded(tolerance(p));
            let mut hidden = false;
            view.visit_raw(query, |raw, collider| {
                let neighbor = Convex::new(collider);
                let extra = (neighbor.support(n[i]) - support[i]).dot(n[i]);
                if extra <= roundoff || !neighbor.inside(p, tolerance(p)) {
                    return false;
                }
                hidden = true;
                let envelope = |axis: DVec3| {
                    let [a, b] = normals(pair, axis);
                    (pair.b_in_a.point(shapes[1].support(b)) - shapes[0].support(a)).dot(a)
                };
                let mut consider = |axis: DVec3, gap: f64, hidden: f64| {
                    // 邻片也可能位于倾斜入射侧。延长共面支撑后，原轴仍最短就保留它。
                    if gap <= gap_n - hidden + roundoff {
                        return;
                    }
                    // 反面的投影已越过任一叶的中面时，不能将窄侧碰换算成槽深。
                    let [a, b] = normals(pair, axis);
                    if shapes.iter().zip([a, b]).any(|(shape, d)| {
                        (shape.support(d) - shape.support(-d)).dot(d) + 2. * gap <= 0.
                    }) {
                        return;
                    }
                    if candidate.is_none_or(|(g, _)| gap > g) {
                        candidate = Some((gap, axis));
                    }
                };
                let to_a = |side: usize, normal: DVec3| {
                    if side == 0 {
                        normal
                    } else {
                        -(pair.b_in_a.rotation * normal)
                    }
                };
                for plane in planes(&shapes[i]) {
                    if plane.n.dot(n[i]) < -64. * f64::EPSILON
                        || plane.distance(p) != 0.
                        || !connected_at(view, &shapes[i], &neighbor, p, plane.n)
                    {
                        continue;
                    }
                    let local = to_a(i, plane.n);
                    let local_gap = envelope(local);
                    consider(local, local_gap, extra);
                    // 剖分棱截断斜入射片时，对面的活动端面也可能是同一连通域的最短轴。
                    if plane.n.dot(n[i]) <= 0.
                        || extra <= tolerance(p)
                        || (0..2).any(|k| {
                            shapes[k]
                                .normals()
                                .iter()
                                .any(|m| m.abs_diff_eq(n[k], 128. * f64::EPSILON))
                        })
                        || cut_by_mount(raw, collider)
                        || plane.distance(neighbor.support(n[i])) != 0.
                        || !active(i, plane)
                        || !face.iter().all(|v| {
                            let q = v.local[i];
                            neighbor.inside(q, tolerance(q))
                                && continuous_face(&shapes[i], &neighbor, q, plane.n)
                        })
                    {
                        continue;
                    }
                    for opposite in planes(&shapes[j]) {
                        if opposite.n.dot(n[j]) <= 0. || !active(j, opposite) {
                            continue;
                        }
                        let axis = to_a(j, opposite.n);
                        let d = normals(pair, axis)[i];
                        let a = shapes[i].support(d);
                        let b = neighbor.support(d);
                        if plane.n.dot(d) <= 0.
                            || plane.distance(a) != 0.
                            || plane.distance(b) != 0.
                        {
                            continue;
                        }
                        let mut depth = extra;
                        let mut reach = (b - a).dot(d).max(0.);
                        let gap = envelope(axis);
                        // 沿真实面内投影追到两轴等距处。只查每个出口的邻片，不能以首邻代替整段。
                        let Some(along) = plane.n.cross(d).cross(plane.n).try_normalize() else {
                            continue;
                        };
                        let slope = along.dot(d);
                        if slope <= 64. * f64::EPSILON {
                            continue;
                        }
                        let mut at = p;
                        let mut last = None;
                        while gap - reach > local_gap + roundoff {
                            let end = (gap - local_gap + (a - at).dot(d)) / slope;
                            let eps = tolerance(at);
                            let mut advance = 0.;
                            let query = Aabb { min: at, max: at }.expanded(eps);
                            let from = last.map(|r| Convex::new(view.raw(r)));
                            let mut clear_fan = None;
                            let mut can_join = |next: &Convex| {
                                let previous = from.as_ref().unwrap_or(&shapes[i]);
                                if continuous_face(previous, next, at, plane.n) {
                                    return true;
                                }
                                // 射线可只穿过中间扇区的尖点；禁片或遮片不能充当共边桥。
                                from.is_some()
                                    && *clear_fan.get_or_insert_with(|| {
                                        !view.visit_raw(query, |id, c| {
                                            let sector = Convex::new(c);
                                            sector.inside(at, eps)
                                                && (extends(&sector, at, plane.n)
                                                    || cut_by_mount(id, c))
                                        })
                                    })
                                    && connected_at(view, previous, next, at, plane.n)
                            };
                            view.visit_raw(query, |r, c| {
                                let next = Convex::new(c);
                                if !next.inside(at, eps) || cut_by_mount(r, c) {
                                    return false;
                                }
                                let to = at + along * end.min((c.max - c.min).length());
                                for piece in open_parts(view, r, i, &[[at; 2], [to; 2]], plane.n) {
                                    let [a, b] = piece.as_slice() else {
                                        continue;
                                    };
                                    let far = if a[i].abs_diff_eq(at, eps) {
                                        b[i]
                                    } else if b[i].abs_diff_eq(at, eps) {
                                        a[i]
                                    } else {
                                        continue;
                                    };
                                    let step = (far - at).dot(along);
                                    if step <= eps || step <= advance || !can_join(&next) {
                                        continue;
                                    }
                                    advance = step;
                                    last = Some(r);
                                }
                                false
                            });
                            if advance == 0. {
                                break;
                            }
                            at += advance * along;
                            reach = reach.max((at - a).dot(d));
                            depth = depth.max((at - support[i]).dot(n[i]));
                        }
                        consider(local, local_gap, depth);
                        if gap - reach > local_gap + roundoff {
                            consider(axis, gap - reach, depth);
                        }
                    }
                }
                false
            });
            if !hidden {
                candidate = None;
                break;
            }
        }
        if face_axis && candidate.is_some() {
            let anchors: Region = face.iter().map(|v| v.local).collect();
            if view.visit_members(leaves[i], bounds(&anchors, i), |raw| {
                !open_parts(view, raw, i, &anchors, n[i]).is_empty()
            }) {
                continue;
            }
        }
        if let Some((gap, axis)) = candidate
            && best.is_none_or(|(g, _)| gap > g)
        {
            best = Some((gap, axis));
        }
    }
    best.map(|(_, axis)| axis)
}

// 同一插值参数同时作用于两侧，倾斜入射面的深度随位置变化。
fn cut(region: Region, side: usize, plane: Plane, mut outside: Option<&mut Vec<Region>>) -> Region {
    if region.iter().all(|p| plane.distance(p[side]) <= 0.) {
        return region;
    }
    if region.iter().all(|p| plane.distance(p[side]) > 0.) {
        if let Some(out) = outside {
            out.push(region);
        }
        return Vec::new();
    }
    let mut inside = Vec::with_capacity(region.len() + 1);
    let mut rest = Vec::new();
    let mut a = *region.last().unwrap();
    let mut da = plane.distance(a[side]);
    for b in region {
        let db = plane.distance(b[side]);
        if (da > 0. && db < 0.) || (db > 0. && da < 0.) {
            let q = interpolate(a, b, da / (da - db));
            inside.push(q);
            if outside.is_some() {
                rest.push(q);
            }
        }
        if db <= 0. {
            inside.push(b);
        }
        if db >= 0. && outside.is_some() {
            rest.push(b);
        }
        a = b;
        da = db;
    }
    let close = |points: &mut Region| {
        points.dedup_by(|a, b| coincident(*a, *b));
        if points.len() > 1 && coincident(points[0], *points.last().unwrap()) {
            points.pop();
        }
    };
    close(&mut inside);
    if let Some(out) = &mut outside {
        close(&mut rest);
        out.push(rest);
    }
    inside
}

fn subtract(pieces: &mut Vec<Region>, side: usize, shape: &Convex) {
    let mut outside = Vec::new();
    for mut remainder in pieces.drain(..) {
        for plane in planes(shape) {
            remainder = cut(remainder, side, plane, Some(&mut outside));
            if remainder.is_empty() {
                break;
            }
        }
    }
    *pieces = outside;
}

pub(crate) fn permitted_faces(shape: &Collider, head: Aabb, mut emit: impl FnMut(DVec3, &[DVec3])) {
    let shape = Convex::new(shape);
    let cutout = Collider::cuboid(head.min, head.max);
    let mask = Convex::new(&cutout);
    let mut vertices = Vec::new();
    for plane in planes(&shape) {
        vertices.clear();
        vertices.extend(
            shape
                .vertices()
                .iter()
                .copied()
                .filter(|&p| plane.distance(p) == 0.),
        );
        if vertices.len() < 3 {
            continue;
        }
        let center = vertices.iter().sum::<DVec3>() / vertices.len() as f64;
        let u = plane.n.any_orthonormal_vector();
        let v = plane.n.cross(u);
        let angle = |p: DVec3| (p - center).dot(v).atan2((p - center).dot(u));
        vertices.sort_unstable_by(|&a, &b| angle(a).total_cmp(&angle(b)));
        let mut parts = vec![vertices.iter().map(|&p| [p, p]).collect()];
        subtract(&mut parts, 0, &mask);
        for piece in parts {
            if piece.len() >= 3 {
                vertices.clear();
                vertices.extend(piece.into_iter().map(|p| p[0]));
                emit(plane.n, &vertices);
            }
        }
    }
}

fn regions(
    view: &View,
    leaf: Merged,
    side: usize,
    region: &[Anchors],
    outward: DVec3,
    mut emit: impl FnMut(Raw, Region),
) {
    view.visit_members(leaf, bounds(region, side), |raw| {
        for piece in open_parts(view, raw, side, region, outward) {
            emit(raw, piece);
        }
        false
    });
}

fn open_parts(
    view: &View,
    raw: Raw,
    side: usize,
    region: &[Anchors],
    outward: DVec3,
) -> Vec<Region> {
    let shape = Convex::new(view.raw(raw));
    let mut part = region.to_vec();
    for plane in planes(&shape) {
        part = cut(part, side, plane, None);
        if part.is_empty() {
            return Vec::new();
        }
    }
    let Some(n) = face_normal(&shape, side, &part, outward) else {
        return Vec::new();
    };
    let p = part[0][side];
    let query = bounds(&part, side);
    let mut open = vec![part];
    view.visit_raw(query, |other, c| {
        if other != raw {
            let neighbor = Convex::new(c);
            if extends(&neighbor, p, n) {
                subtract(&mut open, side, &neighbor);
            }
        }
        open.is_empty()
    });
    open
}

fn make_site(pair: &PairView, raw: [Raw; 2], n_a: DVec3, local: Anchors) -> Site {
    let delta = pair.b_in_a.point(local[1]) - local[0];
    let feature = std::array::from_fn(|i| convex::feature(pair.sides[i].raw(raw[i]), local[i]));
    Site {
        point: Witness {
            local,
            n_a,
            gap: delta.dot(n_a),
            feature,
        },
        raw,
        source: std::array::from_fn(|i| {
            pair.sides[i]
                .source_span(raw[i])
                .map(|span| span.key_at(local[i]))
        }),
    }
}

pub(crate) fn box_row(pair: &PairView, point: Witness) -> Option<RowKey> {
    let n = normals(pair, point.n_a);
    let mut best = None;
    regions(
        &pair.sides[0],
        Merged(0),
        0,
        &[point.local],
        n[0],
        |a, anchors| {
            regions(&pair.sides[1], Merged(0), 1, &anchors, n[1], |b, _| {
                let mut site = make_site(pair, [a, b], point.n_a, point.local);
                site.point.gap = point.gap;
                if best
                    .as_ref()
                    .is_none_or(|s| site_order(pair, &site, s).is_lt())
                {
                    best = Some(site);
                }
            });
        },
    );
    Some(RowKey {
        site: best?,
        normals: n,
        response: pair.response,
    })
}

fn append(
    pair: &PairView,
    members: [Raw; 2],
    n_a: DVec3,
    axis: Axis,
    incident: [Option<Feature>; 2],
    region: Region,
    out: &mut Patches,
) {
    let kind = match region.len() {
        0 => return,
        1 => Kind::Point,
        2 => Kind::Segment,
        _ => Kind::Face,
    };
    let start = out.vertices.len();
    out.vertices.extend(
        region
            .into_iter()
            .map(|local| make_site(pair, members, n_a, local)),
    );
    out.pieces.push(Patch {
        kind,
        axis,
        incident,
        members,
        response: pair.response,
        vertices: start..out.vertices.len(),
    });
}

fn permitted_support(shape: &Convex, head: &Convex, n: DVec3) -> Option<DVec3> {
    let original = shape.support(n);
    if !head.inside(original, tolerance(original)) {
        return Some(original);
    }
    // 禁区的补集是六个开半空间的并。逐半空间取裁后极点，纯禁区的边界不算支撑。
    let mut best = None;
    let mut include = |p: DVec3| {
        if best.is_none_or(|q: DVec3| (p - q).dot(n) > 0.) {
            best = Some(p);
        }
    };
    for plane in planes(head) {
        if plane.distance(shape.support(plane.n)) <= 0. {
            continue;
        }
        for (a, b) in shape.edges() {
            let (da, db) = (plane.distance(a), plane.distance(b));
            if da > 0. {
                include(a);
            }
            if db > 0. {
                include(b);
            }
            if (da > 0.) != (db > 0.) {
                include(a + (b - a) * (da / (da - db)));
            }
        }
    }
    best
}

struct Mount {
    parent: usize,
    housing: Raw,
    head: Collider,
}

impl Mount {
    fn resolve(pair: &PairView, leaves: [Merged; 2], mask: &Exclusion) -> Option<Self> {
        let parent = mask.parent;
        let view = &pair.sides[parent];
        let housing = mask.raw_housing(view)?;
        if !contains_raw(view, housing)
            || !view.visit_members(leaves[parent], Aabb::from(view.raw(housing)), |raw| {
                raw == housing
            })
        {
            return None;
        }
        Some(Self {
            parent,
            housing,
            head: Collider::cuboid(mask.head_local.min, mask.head_local.max),
        })
    }

    fn alternative(
        &self,
        pair: &PairView,
        shapes: [&Collider; 2],
        axis: Axis,
        incident: [Option<Feature>; 2],
        n_a: DVec3,
    ) -> Option<DVec3> {
        let Axis::Face { side, .. } = axis else {
            return None;
        };
        let other = 1 - side;
        let Feature::Face(id) = incident[other]? else {
            return None;
        };
        let shapes = shapes.map(Convex::new);
        let normal = shapes[other].normals()[id as usize];
        let m = if other == 0 {
            normal
        } else {
            pair.b_in_a.rotation * -normal
        };
        if m.dot(n_a) <= 0. || m.abs_diff_eq(n_a, 64. * f64::EPSILON) {
            return None;
        }

        // 被禁的最深点不能替两张真实外表面选参考轴。裁口自身不产生新的实体侧壁。
        let child = 1 - self.parent;
        let head = Convex::new(&self.head);
        let gap = |n: DVec3| {
            let ns = normals(pair, n);
            let mut support: [DVec3; 2] = std::array::from_fn(|i| shapes[i].support(ns[i]));
            let permitted = permitted_support(&shapes[child], &head, ns[child])?;
            let removed = (support[child] - permitted).dot(ns[child]);
            support[child] = permitted;
            let eps = tolerance(support[0]).max(tolerance(support[1]));
            Some((
                (pair.b_in_a.point(support[1]) - support[0]).dot(n),
                removed,
                eps,
            ))
        };
        let (candidate, removed, eps) = gap(m)?;
        (removed > eps && candidate > gap(n_a)?.0 + eps).then_some(m)
    }
}

fn vertex_axis(directions: &[DVec3], velocity: DVec3) -> Option<DVec3> {
    const ANGLE: f64 = 128. * f64::EPSILON;
    let mut rays = Vec::<DVec3>::new();
    for (k, &u) in directions.iter().enumerate() {
        for &v in &directions[..k] {
            let cross = u.cross(v);
            if cross.length_squared() <= ANGLE * ANGLE {
                continue;
            }
            let ray = cross.normalize();
            for n in [ray, -ray] {
                if directions.iter().all(|d| d.dot(n) <= ANGLE)
                    && rays.iter().all(|r| !r.abs_diff_eq(n, ANGLE))
                {
                    rays.push(n);
                }
            }
        }
    }
    // 必须有严格支撑方向，否则这里可能是共面内点或共棱，不能压成一个尖点。
    let interior = rays.iter().sum::<DVec3>().try_normalize()?;
    if directions.iter().any(|d| d.dot(interior) >= -ANGLE) {
        return None;
    }
    if velocity == DVec3::ZERO {
        return Some(interior);
    }
    let best = rays.iter().map(|n| n.dot(velocity)).reduce(f64::max)?;
    let tie = ANGLE * velocity.length();
    rays.iter()
        .filter(|n| best - n.dot(velocity) <= tie)
        .sum::<DVec3>()
        .try_normalize()
}

fn has_tip_support(
    pair: &PairView,
    leaves: [Merged; 2],
    mask: Option<&Exclusion>,
    point: &Witness,
    eps: f64,
    velocity: DVec3,
) -> bool {
    let local = point.local;
    let bounds = local.map(|p| Aabb { min: p, max: p }.expanded(eps));
    let excluded = mask.and_then(|m| {
        let child = local[1 - m.parent];
        let head = m.head_local.expanded(tolerance(child));
        if child.cmplt(head.min).any() || child.cmpgt(head.max).any() {
            return None;
        }
        Some((m.parent, m.raw_housing(&pair.sides[m.parent])?))
    });
    let exposed = |ids: [Merged; 2], n: DVec3| {
        let ns = normals(pair, n);
        (0..2).all(|i| {
            let view = &pair.sides[i];
            view.visit_members(ids[i], bounds[i], |raw| {
                excluded != Some((i, raw)) && visible(view, raw, local[i], ns[i])
            })
        })
    };
    if exposed(leaves, point.n_a) {
        return true;
    }
    // 原来已经外露的方向可能来自相邻的另一对叶，不能由共锥合并其独立约束。
    let owners: [Vec<Merged>; 2] = std::array::from_fn(|i| {
        let mut ids = Vec::new();
        if let View::Tree(tree) = pair.sides[i] {
            tree.visit_surface(bounds[i], |id| {
                if Convex::new(tree.leaf(id)).vertices().contains(&local[i]) {
                    ids.push(id);
                }
                false
            });
        } else {
            ids.push(Merged(0));
        }
        ids
    });
    let mut previous = Vec::new();
    for &a in &owners[0] {
        for &b in &owners[1] {
            if [a, b] == leaves {
                continue;
            }
            let shapes = [pair.sides[0].leaf(a), pair.sides[1].leaf(b)];
            convex::verify_motion(shapes, pair.b_in_a, 0., &[], &mut previous, |_| velocity);
            if previous.iter().any(|w| {
                w.gap.abs() <= eps
                    && (0..2).all(|i| w.local[i].distance(local[i]) <= eps)
                    && exposed([a, b], w.n_a)
            }) {
                return true;
            }
        }
    }
    false
}

fn shared_vertex(
    pair: &PairView,
    leaves: [Merged; 2],
    face: &[Witness],
    mask: Option<&Exclusion>,
    velocity: impl Fn(DVec3) -> DVec3,
) -> Option<(Witness, DVec3)> {
    let [w] = face else { return None };
    let [Some(Feature::Vertex(a)), Some(Feature::Vertex(b))] = w.feature else {
        return None;
    };
    if !pair
        .sides
        .iter()
        .any(|s| matches!(s, View::Tree(t) if t.len() > 1))
    {
        return None;
    }
    let shapes = std::array::from_fn(|i| pair.sides[i].leaf(leaves[i]));
    let eps = contact_roundoff([DVec3::ZERO, pair.b_in_a.translation], shapes);
    let local = [
        *Convex::new(shapes[0]).vertices().get(a as usize)?,
        *Convex::new(shapes[1]).vertices().get(b as usize)?,
    ];
    let delta = pair.b_in_a.point(local[1]) - local[0];
    if w.gap.abs() > eps
        || delta.length() > eps
        || (0..2).any(|i| local[i].distance(w.local[i]) > eps)
    {
        return None;
    }
    // 各剖分片的私有支撑方向会互相遮挡。只取原锚的邻域，在 A 系求两侧支撑锥的交集。
    let mut directions = Vec::new();
    let mut shared = false;
    for (i, &p) in local.iter().enumerate() {
        let mut count = 0;
        let query = Aabb { min: p, max: p }.expanded(eps);
        let invalid = pair.sides[i].visit_raw(query, |_, c| {
            let shape = Convex::new(c);
            if !shape.inside(p, eps) {
                return false;
            }
            if !shape.vertices().contains(&p) {
                return true;
            }
            count += 1;
            for (a, b) in shape.edges() {
                let v = if a == p {
                    b
                } else if b == p {
                    a
                } else {
                    continue;
                };
                let d = (v - p).normalize();
                directions.push(if i == 0 { d } else { pair.b_in_a.rotation * -d });
            }
            false
        });
        if invalid || count == 0 {
            return None;
        }
        shared |= count > 1;
    }
    if !shared {
        return None;
    }
    directions.sort_unstable_by(|&a, &b| coordinate_order(a, b));
    directions.dedup();
    let rate = velocity(local[0]);
    let n_a = vertex_axis(&directions, rate)?;
    if has_tip_support(pair, leaves, mask, &Witness { local, ..*w }, eps, rate) {
        return None;
    }
    Some((
        Witness {
            local,
            n_a,
            gap: delta.dot(n_a),
            feature: w.feature,
        },
        rate,
    ))
}

pub(crate) fn exposed(
    pair: &PairView,
    leaves: [Merged; 2],
    points: &[Witness],
    mask: Option<&Exclusion>,
    out: &mut Patches,
) {
    project_patches(pair, leaves, points, mask, out, |_| DVec3::ZERO);
}

fn project_patches(
    pair: &PairView,
    leaves: [Merged; 2],
    points: &[Witness],
    mask: Option<&Exclusion>,
    out: &mut Patches,
    velocity: impl Fn(DVec3) -> DVec3,
) {
    let Some(first) = points.first().filter(|p| p.n_a.is_normalized()) else {
        return;
    };
    let shapes = std::array::from_fn(|i| pair.sides[i].leaf(leaves[i]));
    let mut face = Vec::new();
    let (mut axis, mut incident) = convex::intersection(shapes, pair.b_in_a, points, &mut face);
    if face.is_empty() {
        if points.len() != 1 || !first.gap.is_finite() || !first.local.iter().all(|p| p.is_finite())
        {
            return;
        }
        let n = normals(pair, first.n_a);
        if (0..2).any(|i| extends(&Convex::new(shapes[i]), first.local[i], n[i])) {
            return;
        }
        let residual = pair.b_in_a.point(first.local[1]) - first.local[0] - first.n_a * first.gap;
        if !residual.abs_diff_eq(
            DVec3::ZERO,
            tolerance(first.local[0]).max(tolerance(first.local[1])),
        ) {
            return;
        }
        face.push(*first);
    }
    let replacement = shared_vertex(pair, leaves, &face, mask, velocity);
    if let Some((tip, _)) = replacement {
        face[0] = tip;
        axis = Axis::Point;
        incident = tip.feature;
    } else if let Some(n_a) = seam_axis(pair, leaves, &face, mask) {
        let seed = Witness { n_a, ..*first };
        (axis, incident) = convex::intersection(shapes, pair.b_in_a, &[seed], &mut face);
        if face.is_empty() {
            return;
        }
    }
    let mount = mask.and_then(|m| Mount::resolve(pair, leaves, m));
    let mut project = |points: &[Witness], axis, incident, filtered: Option<bool>| {
        let n = normals(pair, points[0].n_a);
        let anchors: Region = points.iter().map(|v| v.local).collect();
        regions(&pair.sides[0], leaves[0], 0, &anchors, n[0], |a, side_a| {
            regions(&pair.sides[1], leaves[1], 1, &side_a, n[1], |b, region| {
                let members = [a, b];
                let target = mount.as_ref().filter(|m| m.housing == members[m.parent]);
                if filtered.is_some_and(|only| only != target.is_some()) {
                    return;
                }
                if let Some((tip, rate)) = replacement
                    && rate != DVec3::ZERO
                {
                    // 共锥闭合不蕴含非凸体接近。每一原片对均须排除自身的开离轴。
                    let raw = [pair.sides[0].raw(a), pair.sides[1].raw(b)];
                    let direction = convex::motion_axis(raw, pair.b_in_a, &[tip], |_| rate);
                    if !direction.is_some_and(|d| d.dot(rate) < 0.) {
                        return;
                    }
                }
                if let Some(m) = target {
                    let mut pieces = vec![region];
                    subtract(&mut pieces, 1 - m.parent, &Convex::new(&m.head));
                    for piece in pieces {
                        append(pair, members, n[0], axis, incident, piece, out);
                    }
                } else {
                    append(pair, members, n[0], axis, incident, region, out);
                }
            });
        });
    };
    if let Some(mount) = &mount
        && let Some(n_a) = mount.alternative(pair, shapes, axis, incident, face[0].n_a)
    {
        let mut clipped = Vec::new();
        let seed = Witness { n_a, ..*first };
        let (reference, features) =
            convex::intersection(shapes, pair.b_in_a, &[seed], &mut clipped);
        if !clipped.is_empty() {
            project(&clipped, reference, features, Some(true));
            project(&face, axis, incident, Some(false));
            return;
        }
    }
    project(&face, axis, incident, None);
}

pub(crate) fn exposed_motion(
    pair: &PairView,
    leaves: [Merged; 2],
    points: &[Witness],
    mask: Option<&Exclusion>,
    out: &mut Patches,
    relative_velocity: impl Fn(DVec3) -> DVec3,
) {
    let first = out.pieces.len();
    project_patches(pair, leaves, points, mask, out, &relative_velocity);
    let pieces = &mut out.pieces[first..];
    if pieces.is_empty() {
        return;
    }
    let shapes = std::array::from_fn(|i| pair.sides[i].leaf(leaves[i]));
    let roundoff = contact_roundoff([DVec3::ZERO, pair.b_in_a.translation], shapes);
    let mut touching = points.iter().filter(|p| p.gap.abs() <= roundoff);
    let (Some(a), Some(b), None) = (touching.next(), touching.next(), touching.next()) else {
        return;
    };
    let Some(direction) = (b.local[0] - a.local[0]).try_normalize() else {
        return;
    };
    let along = |w: Witness| (w.local[0] - a.local[0]).dot(direction);
    let eps = tolerance(a.local[0]).max(tolerance(b.local[0]));
    // 斜入射面也可能只在一条棱上相切，正间隙端点不参与选轴。
    let span = |sites: &[Site]| {
        let mut edge = sites
            .iter()
            .map(|s| s.point)
            .filter(|w| w.gap.abs() <= roundoff);
        let mut ends = [edge.next()?; 2];
        for w in edge {
            if along(w) < along(ends[0]) {
                ends[0] = w;
            }
            if along(w) > along(ends[1]) {
                ends[1] = w;
            }
        }
        Some(ends)
    };
    let mut spans = Vec::new();
    for (index, piece) in pieces.iter().enumerate() {
        let sites = &out.vertices[piece.vertices.clone()];
        let Some(ends) = span(sites) else {
            continue;
        };
        if !ends[0].n_a.abs_diff_eq(a.n_a, 256. * f64::EPSILON) {
            continue;
        }
        if pieces.len() == 1
            && coincident(ends[0].local, a.local)
            && coincident(ends[1].local, b.local)
        {
            return;
        }
        spans.push((index, ends));
    }

    // 同一共棱在原叶之间可以延续，禁区和遮挡留下的空段不能参与端点速度的极值。
    spans.sort_unstable_by(|x, y| along(x.1[0]).total_cmp(&along(y.1[0])));
    let mut rebuilt = Patches::default();
    let mut replacements = Vec::new();
    let mut remaining = spans.as_slice();
    while let Some(&(_, mut endpoints)) = remaining.first() {
        let mut count = 1;
        for &(_, [start, end]) in &remaining[1..] {
            if along(start) > along(endpoints[1]) + eps {
                break;
            }
            if along(end) > along(endpoints[1]) {
                endpoints[1] = end;
            }
            count += 1;
        }
        let (run, rest) = remaining.split_at(count);
        remaining = rest;
        if coincident(endpoints[0].local, a.local) && coincident(endpoints[1].local, b.local) {
            continue;
        }
        let count = if coincident(endpoints[0].local, endpoints[1].local) {
            1
        } else {
            2
        };
        let Some(n_a) =
            convex::motion_axis(shapes, pair.b_in_a, &endpoints[..count], &relative_velocity)
        else {
            continue;
        };
        if n_a.abs_diff_eq(a.n_a, 256. * f64::EPSILON) {
            continue;
        }
        let seed = Witness {
            n_a,
            ..endpoints[0]
        };
        let start = rebuilt.pieces.len();
        exposed(pair, leaves, &[seed], mask, &mut rebuilt);
        for &(index, ends) in run {
            let same = |p: &&Patch| {
                if p.members != pieces[index].members {
                    return false;
                }
                let Some(updated) = span(&rebuilt.vertices[p.vertices.clone()]) else {
                    return false;
                };
                updated[0].n_a.abs_diff_eq(n_a, 256. * f64::EPSILON)
                    && (0..2).all(|i| coincident(ends[i].local, updated[i].local))
            };
            if let Some(patch) = rebuilt.pieces[start..].iter().find(same) {
                replacements.push((index, patch.clone()));
            }
        }
    }
    if replacements.is_empty() {
        return;
    }
    // 换轴后整片的双锚与深度都要重算，交片也可能在线段与面之间切换。
    replacements.sort_unstable_by_key(|(i, _)| *i);
    let mut changes = replacements.into_iter().peekable();
    let offset = pieces[0].vertices.start;
    let old = out.vertices.split_off(offset);
    for (i, piece) in pieces.iter_mut().enumerate() {
        let vertices = if let Some((_, new)) = changes.next_if(|(j, _)| *j == i) {
            *piece = new;
            &rebuilt.vertices[piece.vertices.clone()]
        } else {
            &old[piece.vertices.start - offset..piece.vertices.end - offset]
        };
        piece.vertices = out.vertices.len()..out.vertices.len() + vertices.len();
        out.vertices.extend_from_slice(vertices);
    }
}

fn owns(pair: &PairView, row: &RowKey) -> bool {
    let site = &row.site;
    (0..2).all(|i| {
        let view = &pair.sides[i];
        let raw = site.raw[i];
        let p = site.point.local[i];
        if !p.is_finite() || !row.normals[i].is_normalized() || !contains_raw(view, raw) {
            return false;
        }
        let c = view.raw(raw);
        let shape = Convex::new(c);
        site.source[i] == view.source_span(raw).map(|span| span.key_at(p))
            && shape.inside(p, tolerance(p))
            && face_normal(&shape, i, &[site.point.local], row.normals[i]).is_some()
            && site.point.feature[i].is_none_or(|f| convex::feature(c, p) == Some(f))
    })
}

fn on_rim(child: &Convex, head: &Convex, line: &[Anchors], side: usize, n: DVec3) -> bool {
    planes(head).any(|plane| {
        plane.n.cross(n).length_squared() > f64::EPSILON
            && line.iter().all(|p| plane.distance(p[side]) == 0.)
            && extends(child, plane.origin, plane.n)
    })
}

#[derive(Clone, Copy, Default)]
struct Sector {
    exposed: bool,
    restricted: bool,
    ends: [bool; 2],
}

struct Crossing<'a> {
    sides: &'a [View<'a>; 2],
    line: [Anchors; 2],
    outward: [DVec3; 2],
    parent: usize,
    housing: Option<Raw>,
    head: Option<&'a Convex<'a>>,
}

impl Crossing<'_> {
    fn fan(&self, i: usize, owners: [Raw; 2], p: DVec3) -> Vec<Sector> {
        use std::f64::consts::{PI, TAU};

        const ROUND: f64 = 64. * f64::EPSILON;
        let view = &self.sides[i];
        let [a, b] = owners.map(|id| Convex::new(view.raw(id)));
        let Some(face) = planes(&a)
            .filter(|plane| {
                plane.n.dot(self.outward[i]) > ROUND
                    && plane.distance(p) == 0.
                    && self.line.iter().all(|at| plane.distance(at[i]) == 0.)
                    && planes(&b)
                        .any(|other| other.n.abs_diff_eq(plane.n, ROUND) && other.distance(p) == 0.)
            })
            .max_by(|a, b| {
                a.n.dot(self.outward[i])
                    .total_cmp(&b.n.dot(self.outward[i]))
            })
        else {
            return Vec::new();
        };
        let m = face.n;
        let u = m.any_orthonormal_vector();
        let v = m.cross(u);
        let angle = |d: DVec3| d.dot(v).atan2(d.dot(u)).rem_euclid(TAU);
        // 交接点邻域内，只有穿过该点的平面能分开允许域。按它们的交线划分，
        // 每个开扇区的覆盖关系恒定，沿公共射线相邻才有非零长度的共边。
        let mut cuts = vec![0., PI, TAU];
        let mut cone = |shape: &Convex| {
            let mut normals = Vec::new();
            for plane in planes(shape).filter(|plane| plane.distance(p) == 0.) {
                let edge = m.cross(plane.n);
                if edge.length_squared() <= ROUND * ROUND {
                    continue;
                }
                cuts.extend([angle(edge), angle(-edge)]);
                normals.push(edge.cross(m).normalize());
            }
            normals
        };
        let mask = self
            .head
            .filter(|h| i != self.parent && h.inside(p, tolerance(p)))
            .map(&mut cone);
        let mut leaves = Vec::new();
        view.visit_raw(Aabb { min: p, max: p }.expanded(tolerance(p)), |raw, c| {
            let shape = Convex::new(c);
            if shape.inside(p, tolerance(p)) {
                let above = extends(&shape, p, m);
                if above || shape.normals().iter().any(|n| n.abs_diff_eq(m, ROUND)) {
                    leaves.push((raw, above, cone(&shape)));
                }
            }
            false
        });
        cuts.sort_unstable_by(f64::total_cmp);
        let rays = self.line.map(|at| {
            let d = at[i] - p;
            (d.length() > tolerance(p)).then(|| angle(d))
        });
        let mut sectors = Vec::new();
        for arc in cuts.windows(2) {
            let width = arc[1] - arc[0];
            if width <= ROUND {
                continue;
            }
            let (sin, cos) = ((arc[0] + arc[1]) * 0.5).sin_cos();
            let d = u * cos + v * sin;
            let inside = |planes: &Vec<DVec3>| planes.iter().all(|n| n.dot(d) <= 0.);
            let mut sector = Sector {
                restricted: i == self.parent || mask.as_ref().is_some_and(inside),
                ..Sector::default()
            };
            for (raw, above, normals) in &leaves {
                if !inside(normals) {
                    continue;
                }
                if *above {
                    sector = Sector::default();
                    break;
                }
                sector.exposed = true;
                if i == self.parent && Some(*raw) != self.housing {
                    sector.restricted = false;
                }
                for k in 0..2 {
                    if *raw == owners[k]
                        && rays[k].is_none_or(|r| {
                            let offset = (r - arc[0]).rem_euclid(TAU);
                            offset <= width + ROUND || offset >= TAU - ROUND
                        })
                    {
                        sector.ends[k] = true;
                    }
                }
            }
            sectors.push(sector);
        }
        sectors
    }

    fn joins(&self, from: [Raw; 2], to: [Raw; 2], at: Anchors) -> bool {
        let parent = self.parent;
        let child = 1 - parent;
        let owners = [from[parent], to[parent]];
        let a = self.fan(parent, owners, at[parent]);
        let b = self.fan(child, [from[child], to[child]], at[child]);
        let mut stack = Vec::new();
        let mut unseen = Vec::with_capacity(a.len() * b.len());
        for (i, left) in a.iter().enumerate() {
            for (j, right) in b.iter().enumerate() {
                let allowed =
                    left.exposed && right.exposed && !(left.restricted && right.restricted);
                unseen.push(allowed);
                if allowed
                    && left.ends[0]
                    && right.ends[0]
                    && !(right.restricted && self.housing == Some(owners[0]))
                {
                    stack.push((i, j));
                }
            }
        }
        while let Some((i, j)) = stack.pop() {
            if !std::mem::take(&mut unseen[i * b.len() + j]) {
                continue;
            }
            if a[i].ends[1] && b[j].ends[1] && !(b[j].restricted && self.housing == Some(owners[1]))
            {
                return true;
            }
            stack.extend([
                ((i + 1) % a.len(), j),
                ((i + a.len() - 1) % a.len(), j),
                (i, (j + 1) % b.len()),
                (i, (j + b.len() - 1) % b.len()),
            ]);
        }
        false
    }
}

pub(crate) fn compatible(
    pair: &PairView,
    mask: Option<&Exclusion>,
    old: &RowKey,
    new: &RowKey,
) -> bool {
    if old.response != new.response
        || new.response != pair.response
        || !owns(pair, old)
        || !owns(pair, new)
    {
        return false;
    }
    let a = old.site.point.local;
    let b = new.site.point.local;
    let line = [a, b];
    let i = usize::from(a[1].distance_squared(b[1]) > a[0].distance_squared(b[0]));
    let d = b[i] - a[i];
    let length = d.length();
    let eps = tolerance(a[i]).max(tolerance(b[i]));
    let unit = d.try_normalize().unwrap_or(DVec3::ZERO);
    let parent = mask.map_or(0, |m| m.parent);
    let child = 1 - parent;
    let housing = mask.and_then(|m| m.raw_housing(&pair.sides[parent]));
    let head = mask.map(|m| Collider::cuboid(m.head_local.min, m.head_local.max));
    let head = head.as_ref().map(Convex::new);
    let crossing = Crossing {
        sides: &pair.sides,
        line,
        outward: new.normals,
        parent,
        housing,
        head: head.as_ref(),
    };
    if let Some(head) = &head {
        for row in [old, new] {
            let site = row.site;
            let p = site.point.local[child];
            if Some(site.raw[parent]) == housing
                && head.inside(p, tolerance(p))
                && !on_rim(
                    &Convex::new(pair.sides[child].raw(site.raw[child])),
                    head,
                    &[site.point.local],
                    child,
                    row.normals[child],
                )
            {
                return false;
            }
        }
    }
    let mut intervals = Vec::new();
    let base = &pair.sides[parent];
    let other = &pair.sides[child];
    base.visit_raw(bounds(&line, parent), |raw, _| {
        for path in open_parts(base, raw, parent, &line, new.normals[parent]) {
            other.visit_raw(bounds(&path, child), |id, c| {
                let mut parts = open_parts(other, id, child, &path, new.normals[child]);
                if let Some(head) = &head
                    && Some(raw) == housing
                    && !on_rim(&Convex::new(c), head, &line, child, new.normals[child])
                {
                    subtract(&mut parts, child, head);
                }
                for piece in parts {
                    let s = (piece[0][i] - a[i]).dot(unit);
                    let t = (piece.last().unwrap()[i] - a[i]).dot(unit);
                    let mut members = [raw; 2];
                    members[child] = id;
                    intervals.push((s.min(t), s.max(t), members));
                }
                false
            });
        }
        false
    });
    intervals.sort_unstable_by(|x, y| x.0.total_cmp(&y.0).then(y.1.total_cmp(&x.1)));
    let mut covered = 0_f64;
    let mut previous = old.site.raw;
    for (lo, hi, members) in intervals {
        if lo > covered + eps {
            return false;
        }
        if hi < covered {
            continue;
        }
        if lo >= covered - eps && (previous != members || lo > eps && hi > lo + eps) {
            let p = if length > eps {
                interpolate(a, b, lo / length)
            } else {
                a
            };
            if !crossing.joins(previous, members, p) {
                continue;
            }
        }
        previous = members;
        covered = hi;
        if covered + eps >= length
            && (members == new.site.raw || crossing.joins(members, new.site.raw, b))
        {
            return true;
        }
    }
    false
}

struct Fragment<'a> {
    points: &'a [Site],
    kind: Kind,
    response: Response,
    n: DVec3,
    frame: [DVec3; 2],
    bounds: [Aabb; 2],
}

impl<'a> Fragment<'a> {
    fn new(patch: &Patch, points: &'a [Site]) -> Self {
        let first = points[0].point;
        let frame = std::array::from_fn(|i| {
            let a = first.local[i];
            points[1..]
                .windows(2)
                .map(|w| (w[0].point.local[i] - a).cross(w[1].point.local[i] - a))
                .max_by(|a, b| a.length_squared().total_cmp(&b.length_squared()))
                .and_then(DVec3::try_normalize)
                .unwrap_or(DVec3::ZERO)
        });
        let bounds = std::array::from_fn(|i| {
            let mut min = first.local[i];
            let mut max = min;
            for p in points {
                min = min.min(p.point.local[i]);
                max = max.max(p.point.local[i]);
            }
            Aabb { min, max }.expanded(tolerance(min.abs().max(max.abs())))
        });
        Self {
            points,
            kind: patch.kind,
            response: patch.response,
            n: first.n_a,
            frame,
            bounds,
        }
    }

    fn neighbors(&self, other: &Self) -> bool {
        self.response == other.response
            && self.n.abs_diff_eq(other.n, 256. * f64::EPSILON)
            && (0..2).all(|i| self.bounds[i].intersects(other.bounds[i]))
    }

    fn on_planes(&self, p: Anchors) -> bool {
        let a = self.points[0].point.local;
        (0..2).all(|i| (p[i] - a[i]).dot(self.frame[i]).abs() <= tolerance(p[i]))
    }

    fn edge(&self, k: usize) -> [Site; 2] {
        [self.points[k], self.points[(k + 1) % self.points.len()]]
    }

    fn coverage(&self, a: Anchors, b: Anchors) -> Option<Cover> {
        if self.kind == Kind::Point {
            return None;
        }
        if self.kind == Kind::Segment {
            let [p, q] = self.edge(0).map(|v| v.point.local);
            let d = q[0] - p[0];
            let param = |x: Anchors| {
                let t = (x[0] - p[0]).dot(d) / d.length_squared();
                coincident(interpolate(p, q, t), x).then_some(t)
            };
            let (u, v) = (param(a)?, param(b)?);
            let mut range = Cover {
                start: 0.,
                end: 1.,
                parallel: true,
            };
            range.clip(-u, -v)?;
            range.clip(u - 1., v - 1.)?;
            return Some(range);
        }
        if !self.on_planes(a) || !self.on_planes(b) {
            return None;
        }
        let mut range = Cover {
            start: 0.,
            end: 1.,
            parallel: false,
        };
        for k in 0..self.points.len() {
            let [p, q] = self.edge(k).map(|v| v.point.local[0]);
            let edge = q - p;
            let Some(n) = edge.cross(self.frame[0]).try_normalize() else {
                continue;
            };
            let plane = Plane { origin: p, n };
            let u = plane.distance(a[0]);
            let v = plane.distance(b[0]);
            if u == 0. && v == 0. && edge.dot(b[0] - a[0]) > 0. {
                range.parallel = true;
            }
            range.clip(u, v)?;
        }
        Some(range)
    }
}

#[derive(Clone, Copy)]
struct Cover {
    start: f64,
    end: f64,
    parallel: bool,
}

impl Cover {
    fn clip(&mut self, a: f64, b: f64) -> Option<()> {
        if a > 0. && b > 0. {
            return None;
        }
        if a > 0. {
            self.start = self.start.max(a / (a - b));
        } else if b > 0. {
            self.end = self.end.min(a / (a - b));
        }
        (self.start <= self.end).then_some(())
    }

    fn remove(self, intervals: &mut Vec<(f64, f64)>) {
        for i in (0..intervals.len()).rev() {
            let (lo, hi) = intervals[i];
            if hi <= self.start || lo >= self.end {
                continue;
            }
            intervals.swap_remove(i);
            if lo < self.start {
                intervals.push((lo, self.start));
            }
            if hi > self.end {
                intervals.push((self.end, hi));
            }
        }
    }

    fn split(self, intervals: &mut Vec<(f64, f64)>) {
        for t in [self.start, self.end] {
            if let Some((_, hi)) = intervals.iter_mut().find(|(a, b)| *a < t && t < *b) {
                let end = *hi;
                *hi = t;
                intervals.push((t, end));
            }
        }
    }
}

struct Components(Vec<usize>);

impl Components {
    fn root(&mut self, mut i: usize) -> usize {
        while self.0[i] != i {
            self.0[i] = self.0[self.0[i]];
            i = self.0[i];
        }
        i
    }

    fn connect(&mut self, i: usize, j: usize) {
        let a = self.root(i);
        let b = self.root(j);
        self.0[a.max(b)] = a.min(b);
    }
}

fn neighborhoods(parts: &[Fragment], axis: usize) -> Vec<Vec<usize>> {
    let mut order: Vec<_> = (0..parts.len()).collect();
    let mut neighbors = vec![Vec::new(); parts.len()];
    order.sort_unstable_by(|&a, &b| {
        parts[a].bounds[0].min[axis].total_cmp(&parts[b].bounds[0].min[axis])
    });
    for (k, &i) in order.iter().enumerate() {
        for &j in &order[k + 1..] {
            if parts[j].bounds[0].min[axis] > parts[i].bounds[0].max[axis] {
                break;
            }
            if parts[i].neighbors(&parts[j]) {
                neighbors[i].push(j);
                neighbors[j].push(i);
            }
        }
    }
    neighbors
}

#[derive(Clone, Copy)]
struct End {
    site: Site,
    other: Option<Anchors>,
    piece: usize,
}

fn contour(
    pair: &PairView,
    parts: &[Fragment],
    axis: usize,
    components: &mut Components,
) -> Vec<End> {
    let mut ends = Vec::new();
    let mut open = Vec::new();
    for (i, neighbors) in neighborhoods(parts, axis).into_iter().enumerate() {
        let src = &parts[i];
        if src.kind == Kind::Point {
            let site = src.points[0];
            let p = site.point.local;
            if !neighbors.iter().any(|&j| parts[j].coverage(p, p).is_some()) {
                ends.push(End {
                    site,
                    other: None,
                    piece: i,
                });
            }
            continue;
        }
        let count = if src.kind == Kind::Face {
            src.points.len()
        } else {
            1
        };
        for k in 0..count {
            let [start, end] = src.edge(k);
            let (a, b) = (start.point.local, end.point.local);
            open.clear();
            open.push((0., 1.));
            for &j in &neighbors {
                let dst = &parts[j];
                if src.kind == Kind::Face
                    && (dst.kind != Kind::Face
                        || !src.points.iter().all(|p| dst.on_planes(p.point.local)))
                {
                    continue;
                }
                let Some(range) = dst.coverage(a, b) else {
                    continue;
                };
                if range.start == range.end && (src.kind == Kind::Face || dst.kind == Kind::Face) {
                    continue;
                }
                components.connect(i, j);
                // 同向重边按共同端点分割，各自带来源过资格；反向边两侧均有实面。
                if range.parallel && src.kind == dst.kind {
                    range.split(&mut open);
                } else {
                    range.remove(&mut open);
                }
            }
            let at = |t| {
                if t == 0. {
                    return start;
                }
                if t == 1. {
                    return end;
                }
                make_site(pair, start.raw, src.n, interpolate(a, b, t))
            };
            for &(lo, hi) in &open {
                let l = at(lo);
                let r = at(hi);
                if coincident(l.point.local, r.point.local) {
                    continue;
                }
                ends.push(End {
                    site: l,
                    other: Some(r.point.local),
                    piece: i,
                });
                ends.push(End {
                    site: r,
                    other: Some(l.point.local),
                    piece: i,
                });
            }
        }
    }
    ends
}

fn coordinate_order(a: DVec3, b: DVec3) -> Ordering {
    let key = |p: DVec3| (p / OVERLAP_M).round().to_array();
    key(a).partial_cmp(&key(b)).unwrap()
}

fn site_order(pair: &PairView, a: &Site, b: &Site) -> Ordering {
    let canonical = |s: &Site| {
        let n = normals(pair, s.point.n_a);
        let mut p = s.point.local;
        if coordinate_order(n[0], n[1])
            .then_with(|| coordinate_order(p[0], p[1]))
            .is_gt()
        {
            p.swap(0, 1);
        }
        p
    };
    let x = canonical(a);
    let y = canonical(b);
    coordinate_order(x[0], y[0])
        .then_with(|| coordinate_order(x[1], y[1]))
        .then_with(|| a.point.gap.total_cmp(&b.point.gap))
        .then_with(|| {
            for i in 0..2 {
                let order =
                    super::collider_order(pair.sides[i].raw(a.raw[i]), pair.sides[i].raw(b.raw[i]));
                if order != Ordering::Equal {
                    return order;
                }
            }
            a.raw.cmp(&b.raw)
        })
}

fn profile_corner(pair: &PairView, end: End, part: &Fragment<'_>) -> bool {
    if part.kind != Kind::Face {
        return false;
    }
    let site = end.site;
    let Some(other) = end.other else {
        return false;
    };
    (0..2).any(|i| {
        let p = site.point.local[i];
        let view = &pair.sides[i];
        let raw = site.raw[i];
        let View::Tree(tree) = view else {
            return false;
        };
        if !matches!(site.point.feature[i], Some(Feature::Vertex(_))) {
            return false;
        }
        // 入射面倾斜时，按接触法线取侧向会把相邻叶的厚度投到轮廓外。
        let Some(t) = (other[i] - p).cross(part.frame[i]).try_normalize() else {
            return false;
        };
        tree.visit_merged(raw, |leaf| {
            let c = view.leaf(leaf);
            c.hull.is_some() && matches!(convex::feature(c, p), Some(Feature::Vertex(_)))
        }) && (visible(view, raw, p, t) || visible(view, raw, p, -t))
    })
}

fn straight(ends: &[End]) -> bool {
    let Some(first) = ends.iter().find(|e| e.other.is_some()) else {
        return false;
    };
    let p = first.site.point.local;
    let q = first.other.unwrap();
    let mut reverse = false;
    for r in ends.iter().filter_map(|e| e.other) {
        for i in 0..2 {
            let a = q[i] - p[i];
            let b = r[i] - p[i];
            if a.cross(b).length() > tolerance(p[i]) * (a.length() + b.length()) {
                return false;
            }
            if i == 0 && a.dot(b) < 0. {
                reverse = true;
            }
        }
    }
    reverse
}

pub(crate) fn group(
    pair: &PairView,
    patches: &Patches,
    eligible: impl Fn(&Site) -> bool,
    mut emit: impl FnMut(&[RowKey]),
) {
    let parts: Vec<_> = patches
        .pieces
        .iter()
        .map(|p| Fragment::new(p, &patches.vertices[p.vertices.clone()]))
        .collect();
    let Some(domain) = parts.iter().map(|p| p.bounds[0]).reduce(Aabb::union) else {
        return;
    };
    let extent = domain.max - domain.min;
    let axis = (0..3)
        .max_by(|&a, &b| extent[a].total_cmp(&extent[b]))
        .unwrap();
    let mut components = Components((0..parts.len()).collect());
    let mut ends = contour(pair, &parts, axis, &mut components);
    ends.sort_unstable_by(|a, b| {
        a.site.point.local[0][axis].total_cmp(&b.site.point.local[0][axis])
    });
    let mut nodes: Vec<Vec<End>> = Vec::new();
    for end in ends {
        let p = end.site.point.local;
        let existing = nodes
            .iter_mut()
            .rev()
            .take_while(|node| p[0][axis] - node[0].site.point.local[0][axis] <= tolerance(p[0]))
            .find(|node| {
                let a = node[0];
                parts[end.piece].neighbors(&parts[a.piece]) && coincident(a.site.point.local, p)
            });
        if let Some(node) = existing {
            node.push(end);
        } else {
            nodes.push(vec![end]);
        }
    }
    let mut groups = vec![Vec::new(); parts.len()];
    for node in nodes {
        let Some(chosen) = node
            .iter()
            .filter(|e| eligible(&e.site))
            .min_by(|a, b| site_order(pair, &a.site, &b.site))
        else {
            continue;
        };
        if straight(&node)
            && !node
                .iter()
                .any(|&e| profile_corner(pair, e, &parts[e.piece]))
        {
            continue;
        }
        let component = components.root(chosen.piece);
        let site = chosen.site;
        groups[component].push(RowKey {
            site,
            response: parts[chosen.piece].response,
            normals: normals(pair, site.point.n_a),
        });
    }
    groups.retain(|g| !g.is_empty());
    let compare = |a: &RowKey, b: &RowKey| {
        a.response
            .cmp(&b.response)
            .then_with(|| site_order(pair, &a.site, &b.site))
            .then_with(|| coordinate_order(a.normals[0], b.normals[0]))
    };
    for rows in &mut groups {
        rows.sort_unstable_by(compare);
    }
    groups.sort_unstable_by(|a, b| compare(&a[0], &b[0]));
    for rows in groups {
        for batch in rows.chunks(4) {
            emit(batch);
        }
    }
}

pub(crate) fn continuous_footing(view: &View, [a, b]: [DVec3; 2], normal: DVec3) -> bool {
    let eps = tolerance(a).max(tolerance(b));
    let query = Aabb {
        min: a.min(b),
        max: a.max(b),
    }
    .expanded(eps);
    let mut whole = false;
    let mut pieces = Vec::new();
    let blocked = view.visit_raw(query, |raw, leaf| {
        let shape = Convex::new(leaf);
        let mut cover = Cover {
            start: 0.,
            end: 1.,
            parallel: false,
        };
        let mut coplanar = false;
        for plane in planes(&shape) {
            let (u, v) = (plane.distance(a), plane.distance(b));
            if cover.clip(u, v).is_none() {
                return false;
            }
            coplanar |= u == 0. && v == 0. && plane.n.abs_diff_eq(normal, 64. * f64::EPSILON);
        }
        // 单叶已覆盖整段时仍需查完遮挡，不能仅凭两端外露续接。
        if extends(&shape, a, normal) {
            return true;
        }
        if !whole && coplanar && cover.start < cover.end {
            whole = cover.start == 0. && cover.end == 1.;
            if !whole {
                pieces.push((cover, raw));
            }
        }
        false
    });
    if blocked || whole {
        return !blocked;
    }
    pieces.sort_unstable_by(|(x, _), (y, _)| x.start.total_cmp(&y.start));
    let mut pieces = pieces.into_iter();
    let Some((mut range, mut owner)) = pieces.next() else {
        return false;
    };
    if range.start != 0. {
        return false;
    }
    let length = a.distance(b);
    for (next, raw) in pieces {
        if next.end <= range.end {
            continue;
        }
        let gap = (next.start - range.end) * length;
        if gap > eps {
            return false;
        }
        if gap >= -eps {
            let p = a.lerp(b, range.end);
            let left = Convex::new(view.raw(owner));
            let right = Convex::new(view.raw(raw));
            if !connected_at(view, &left, &right, p, normal) {
                return false;
            }
        }
        range = next;
        owner = raw;
    }
    range.end == 1.
}

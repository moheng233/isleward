use super::{
    contact::{Axis, Decision, Feature, Witness},
    distance::Convex,
};
use crate::{Collider, Pose};
use glam::DVec3;

#[cfg(test)]
mod tests;

const ANGLE: f64 = 128. * f64::EPSILON;
const BOX_NORMALS: [DVec3; 6] = [
    DVec3::X,
    DVec3::NEG_X,
    DVec3::Y,
    DVec3::NEG_Y,
    DVec3::Z,
    DVec3::NEG_Z,
];

fn scale(c: &Collider) -> f64 {
    c.min.abs().max(c.max.abs()).max_element()
}

fn project(p: DVec3, [a, b]: [DVec3; 2]) -> DVec3 {
    let edge = b - a;
    if a == b {
        return a;
    }
    let t = (p - a).dot(edge) / edge.length_squared();
    a + edge * t.clamp(0., 1.)
}

fn closest(a: [DVec3; 2], b: [DVec3; 2]) -> [DVec3; 2] {
    let u = a[1] - a[0];
    let v = b[1] - b[0];
    let n = u.cross(v);
    let det = n.length_squared();
    if det > 0. {
        let r = b[0] - a[0];
        let s = r.cross(v).dot(n) / det;
        let t = r.cross(u).dot(n) / det;
        if (0. ..=1.).contains(&s) && (0. ..=1.).contains(&t) {
            return [a[0] + s * u, b[0] + t * v];
        }
    }
    let distance = |p: &[DVec3; 2]| p[0].distance_squared(p[1]);
    a.into_iter()
        .map(|p| [p, project(p, b)])
        .chain(b.into_iter().map(|q| [project(q, a), q]))
        .min_by(|x, y| distance(x).total_cmp(&distance(y)))
        .unwrap()
}

impl Convex<'_> {
    pub(crate) fn vertices(&self) -> &[DVec3] {
        match self {
            Self::Cuboid(v) => v,
            Self::Hull(h) => &h.vertices,
        }
    }

    pub(crate) fn normals(&self) -> &[DVec3] {
        match self {
            Self::Cuboid(_) => &BOX_NORMALS,
            Self::Hull(h) => &h.normals,
        }
    }

    pub(crate) fn directions(&self) -> impl Iterator<Item = DVec3> + '_ {
        let count = match self {
            Self::Cuboid(_) => 3,
            Self::Hull(h) => h.edges.len(),
        };
        self.edges()
            .take(count)
            .enumerate()
            .filter_map(|(i, (a, b))| {
                let edge = b - a;
                if matches!(self, Self::Hull(_))
                    && self
                        .edges()
                        .take(i)
                        .any(|(x, y)| edge.cross(y - x) == DVec3::ZERO)
                {
                    return None;
                }
                Some(edge.normalize())
            })
    }

    fn tip(&self, n: DVec3) -> usize {
        if let Self::Cuboid(_) = self {
            return n.cmpgt(DVec3::ZERO).bitmask() as usize;
        }
        let v = self.vertices();
        let mut best = 0;
        for i in 1..v.len() {
            if (v[i] - v[best]).dot(n) > 0. {
                best = i;
            }
        }
        best
    }

    pub(crate) fn support(&self, n: DVec3) -> DVec3 {
        self.vertices()[self.tip(n)]
    }

    pub(super) fn inside(&self, p: DVec3, tol: f64) -> bool {
        if let Self::Cuboid(v) = self {
            return (v[0] - p).max(p - v[7]).max_element() <= tol;
        }
        self.normals()
            .iter()
            .all(|&n| (p - self.support(n)).dot(n) <= tol)
    }

    fn feature_at(&self, p: DVec3, tol: f64) -> Option<Feature> {
        let sq = tol * tol;
        if let Some(i) = self
            .vertices()
            .iter()
            .position(|v| v.distance_squared(p) <= sq)
        {
            return Some(Feature::Vertex(i as u32));
        }
        if let Some(i) = self
            .edges()
            .position(|(a, b)| project(p, [a, b]).distance_squared(p) <= sq)
        {
            return Some(Feature::Edge(i as u32));
        }
        if !self.inside(p, tol) {
            return None;
        }
        self.normals()
            .iter()
            .position(|&n| (p - self.support(n)).dot(n).abs() <= tol)
            .map(|i| Feature::Face(i as u32))
    }

    fn support_feature(&self, n: DVec3) -> Feature {
        if let Some(i) = self
            .normals()
            .iter()
            .position(|m| m.distance_squared(n) <= ANGLE * ANGLE)
        {
            return Feature::Face(i as u32);
        }
        let v = self.tip(n);
        let p = self.vertices()[v];
        let edge = self
            .edges()
            .enumerate()
            .filter(|&(_, (a, b))| a == p || b == p)
            .map(|(i, (a, b))| (i, (b - a).normalize().dot(n).abs()))
            .min_by(|x, y| x.1.total_cmp(&y.1));
        if let Some((i, d)) = edge
            && d <= ANGLE
        {
            return Feature::Edge(i as u32);
        }
        Feature::Vertex(v as u32)
    }

    fn segment(&self, feature: Feature) -> [DVec3; 2] {
        match feature {
            Feature::Vertex(i) => [self.vertices()[i as usize]; 2],
            Feature::Edge(i) => self.edges().nth(i as usize).unwrap().into(),
            Feature::Face(_) => unreachable!(),
        }
    }

    fn incident(&self, feature: Feature, n: DVec3, tol: f64) -> usize {
        if let Feature::Face(i) = feature {
            return i as usize;
        }
        let segment = self.segment(feature);
        self.normals()
            .iter()
            .enumerate()
            .filter(|&(_, &m)| {
                let origin = self.support(m);
                segment.iter().all(|&v| (v - origin).dot(m).abs() <= tol)
            })
            .max_by(|(_, a), (_, b)| a.dot(n).total_cmp(&b.dot(n)))
            .unwrap()
            .0
    }
}

pub(crate) fn feature(c: &Collider, p: DVec3) -> Option<Feature> {
    Convex::new(c).feature_at(p, 64. * f64::EPSILON * scale(c).max(p.abs().max_element()))
}

struct Pair<'a> {
    shapes: [Convex<'a>; 2],
    pose: Pose,
    tol: f64,
}

#[derive(PartialEq, Eq)]
enum Support {
    FaceInterior,
    Boundary,
}

#[derive(Default)]
struct Cone {
    first: Option<DVec3>,
    rest: Vec<DVec3>,
}

impl Cone {
    fn include(&mut self, n: DVec3) {
        let Some(first) = self.first else {
            self.first = Some(n);
            return;
        };
        if first.distance_squared(n) > ANGLE * ANGLE
            && self
                .rest
                .iter()
                .all(|v| v.distance_squared(n) > ANGLE * ANGLE)
        {
            self.rest.push(n);
        }
    }

    fn directions(&self) -> impl Iterator<Item = DVec3> + '_ {
        self.first.into_iter().chain(self.rest.iter().copied())
    }

    fn motion_axis(
        &self,
        points: &[Witness],
        tol: f64,
        velocity: impl Fn(DVec3) -> DVec3,
    ) -> Option<DVec3> {
        let mut touching = points.iter().filter(|w| w.gap.abs() <= tol);
        let a = touching.next()?;
        let b = touching.next();
        if touching.next().is_some() {
            return None;
        }
        let u = velocity(a.local[0]);
        let v = b.map_or(u, |w| velocity(w.local[0]));
        if u == DVec3::ZERO && v == DVec3::ZERO {
            return None;
        }
        let mut best = f64::NEG_INFINITY;
        let mut axis = DVec3::ZERO;
        let mut choose = |n: DVec3| {
            let rate = u.dot(n).min(v.dot(n));
            if (rate - best).abs() <= ANGLE * rate.abs() {
                axis += n;
            } else if rate > best {
                axis = n;
                best = rate;
            }
        };
        for n in self.directions() {
            choose(n);
        }
        // 旋转使同一棱两端的法向速度不同。两端等速处也可能存在共同分离轴。
        let dv = u - v;
        if dv.length_squared() > 0. {
            for a in self.directions().filter(|a| dv.dot(*a) > 0.) {
                for b in self.directions().filter(|b| dv.dot(*b) < 0.) {
                    if let Some(n) = (b * dv.dot(a) - a * dv.dot(b)).try_normalize() {
                        choose(n);
                    }
                }
            }
        }
        axis.try_normalize()
    }
}

impl<'a> Pair<'a> {
    fn new(leaves: [&'a Collider; 2], pose: Pose) -> Self {
        let size = scale(leaves[0])
            .max(scale(leaves[1]))
            .max(pose.translation.abs().max_element());
        Self {
            shapes: leaves.map(Convex::new),
            pose,
            tol: 64. * f64::EPSILON * size,
        }
    }

    fn normals(&self, n: DVec3) -> [DVec3; 2] {
        [n, self.pose.rotation.conjugate() * -n]
    }

    fn delta(&self, local: [DVec3; 2]) -> DVec3 {
        self.pose.point(local[1]) - local[0]
    }

    fn gap(&self, n: DVec3) -> f64 {
        let [a, b] = self.normals(n);
        self.delta([self.shapes[0].support(a), self.shapes[1].support(b)])
            .dot(n)
    }

    fn raw_decision(&self, raw: &[Witness], margin: f64) -> Option<Decision> {
        let n = normal(raw)?;
        let gap = self.gap(n);
        if gap > margin + self.tol {
            return Some(Decision::Separate);
        }
        (self.certify(raw, n, gap)? == Support::FaceInterior).then_some(Decision::Keep)
    }

    fn certify(&self, raw: &[Witness], n: DVec3, gap: f64) -> Option<Support> {
        let mut center = [DVec3::ZERO; 2];
        for w in raw {
            if !w.gap.is_finite()
                || (w.gap - gap).abs() > self.tol
                || !w.n_a.is_finite()
                || w.n_a.distance_squared(n) > ANGLE * ANGLE
                || !w.local.iter().all(|p| p.is_finite())
                || (self.delta(w.local) - n * w.gap).length_squared() > self.tol * self.tol
            {
                return None;
            }
            for (sum, p) in center.iter_mut().zip(w.local) {
                *sum += p;
            }
        }
        // 两体同时包含以中点为心的半深度球，才证明没有更短的分离方向。
        let radius = (-0.5 * gap).max(0.);
        let normals = self.normals(n);
        let mut unique = false;
        for i in 0..2 {
            let shape = &self.shapes[i];
            let ball = center[i] / raw.len() as f64 - radius * normals[i];
            if let Convex::Cuboid(v) = shape {
                if !raw.iter().all(|w| shape.inside(w.local[i], self.tol))
                    || !shape.inside(ball, self.tol - radius)
                {
                    return None;
                }
                if !unique {
                    let slack = (ball - v[0]).min(v[7] - ball);
                    unique = DVec3::AXES.iter().enumerate().any(|(j, &axis)| {
                        normals[i].cross(axis).length_squared() <= ANGLE * ANGLE
                            && slack[(j + 1) % 3] > radius + self.tol
                            && slack[(j + 2) % 3] > radius + self.tol
                            && v[7][j] - v[0][j] > 2. * radius + self.tol
                    });
                }
                continue;
            }
            let mut face = false;
            let mut interior = true;
            for &m in shape.normals() {
                let support = shape.support(m);
                let slack = (support - ball).dot(m) - radius;
                if slack < -self.tol || raw.iter().any(|w| (w.local[i] - support).dot(m) > self.tol)
                {
                    return None;
                }
                if m.distance_squared(normals[i]) <= ANGLE * ANGLE {
                    face = true;
                } else if slack <= self.tol {
                    interior = false;
                }
            }
            unique |= face && interior;
        }
        // 若接触中心在任一侧的支持面内部，其他方向就不可能同时支持这对锚点。
        Some(if unique {
            Support::FaceInterior
        } else {
            Support::Boundary
        })
    }

    fn select_axis(
        &self,
        cone: &Cone,
        points: &[Witness],
        velocity: impl Fn(DVec3) -> DVec3,
    ) -> Option<DVec3> {
        if cone.rest.is_empty() {
            return None;
        }
        let axis = cone.motion_axis(points, self.tol, velocity)?;
        (self.gap(axis).abs() <= self.tol).then_some(axis)
    }

    fn axis(&self, margin: f64, cone: &mut Cone) -> Option<(DVec3, f64)> {
        let [a, b] = &self.shapes;
        let mut best = f64::NEG_INFINITY;
        let mut axis = DVec3::ZERO;
        let mut visit = |n: DVec3| {
            let gap = self.gap(n);
            if gap > margin + self.tol {
                return None;
            }
            if gap.abs() <= self.tol {
                cone.include(n);
            }
            if gap > best {
                best = gap;
                axis = n;
            }
            Some(())
        };
        for n in self.face_axes() {
            visit(n)?;
        }
        for e in a.directions() {
            for f in b.directions() {
                let cross = e.cross(self.pose.rotation * f);
                if cross.length_squared() > ANGLE * ANGLE {
                    let n = cross.normalize();
                    visit(n)?;
                    visit(-n)?;
                }
            }
        }
        if best.abs() <= self.tol
            && !cone.rest.is_empty()
            && let Some(n) = cone.directions().sum::<DVec3>().try_normalize()
            && n.distance_squared(axis) > f64::EPSILON
        {
            let gap = self.gap(n);
            if gap.abs() <= self.tol {
                return Some((n, gap));
            }
        }
        Some((axis, best))
    }

    fn face_axes(&self) -> impl Iterator<Item = DVec3> + '_ {
        self.shapes[0].normals().iter().copied().chain(
            self.shapes[1]
                .normals()
                .iter()
                .map(|&n| self.pose.rotation * -n),
        )
    }

    fn witness(&self, local: [DVec3; 2], n_a: DVec3) -> Witness {
        Witness {
            local,
            n_a,
            gap: self.delta(local).dot(n_a),
            feature: [None; 2],
        }
    }

    fn faces(&self, side: usize, faces: [usize; 2], n: DVec3, out: &mut Vec<Witness>) {
        let other = 1 - side;
        let reference = &self.shapes[side];
        let incident = &self.shapes[other];
        let m = reference.normals()[faces[side]];
        let anchor = reference.support(m);
        let d = incident.normals()[faces[other]];
        let origin = incident.support(d);
        for &p in incident.vertices() {
            if (p - origin).dot(d).abs() > self.tol {
                continue;
            }
            let q = if side == 0 {
                self.pose.point(p)
            } else {
                self.pose.local(p)
            };
            let mut local = [p; 2];
            local[side] = q - m * (q - anchor).dot(m);
            out.push(self.witness(local, n));
        }
        order(out, n);
        for &normal in reference.normals() {
            if normal == m || out.is_empty() {
                continue;
            }
            let v = reference.support(normal);
            let distance = |w: Witness| (w.local[side] - v).dot(normal);
            let mut prev = *out.last().unwrap();
            let mut i = 0;
            while i < out.len() {
                let cur = out[i];
                let a = distance(prev);
                let b = distance(cur);
                if (a > self.tol && b < -self.tol) || (a < -self.tol && b > self.tol) {
                    let t = a / (a - b);
                    let local = std::array::from_fn(|j| prev.local[j].lerp(cur.local[j], t));
                    out.insert(i, self.witness(local, n));
                    i += 1;
                }
                if b > self.tol {
                    out.remove(i);
                } else {
                    i += 1;
                }
                prev = cur;
            }
            let same = |a: &Witness, b: &Witness| {
                a.local[side].distance_squared(b.local[side]) <= self.tol * self.tol
            };
            out.dedup_by(|a, b| same(a, b));
            if out.len() > 1 && same(&out[0], out.last().unwrap()) {
                out.pop();
            }
        }
    }

    fn segments(&self, features: [Feature; 2], n: DVec3, out: &mut Vec<Witness>) {
        let a = self.shapes[0].segment(features[0]);
        let b = self.shapes[1]
            .segment(features[1])
            .map(|p| self.pose.point(p));
        let mut push = |[p, q]: [DVec3; 2]| {
            if (q - p).cross(n).length_squared() <= self.tol * self.tol {
                out.push(self.witness([p, self.pose.local(q)], n));
            }
        };
        let (Some(u), Some(v)) = ((a[1] - a[0]).try_normalize(), (b[1] - b[0]).try_normalize())
        else {
            push(closest(a, b));
            return;
        };
        if u.cross(v).length_squared() > ANGLE * ANGLE {
            push(closest(a, b));
            return;
        }
        let [s, t] = b.map(|p| (p - a[0]).dot(u));
        let lo = s.min(t).max(0.);
        let hi = s.max(t).min(a[0].distance(a[1]));
        if lo <= hi + self.tol {
            let p = a[0] + lo * u;
            push([p, project(p, b)]);
        }
        if lo < hi - self.tol {
            let p = a[0] + hi * u;
            push([p, project(p, b)]);
        }
    }

    fn rebuild(&self, n: DVec3, out: &mut Vec<Witness>) -> (Axis, [Option<Feature>; 2]) {
        let normals = self.normals(n);
        let features: [Feature; 2] =
            std::array::from_fn(|i| self.shapes[i].support_feature(normals[i]));
        let (axis, incident) = if let Some(side) =
            features.iter().position(|f| matches!(f, Feature::Face(_)))
        {
            let faces =
                std::array::from_fn(|i| self.shapes[i].incident(features[i], normals[i], self.tol));
            self.faces(side, faces, n, out);
            (
                Axis::Face {
                    side,
                    face: faces[side] as u32,
                },
                faces.map(|i| Some(Feature::Face(i as u32))),
            )
        } else {
            self.segments(features, n, out);
            let axis = match features {
                [Feature::Edge(a), Feature::Edge(b)] => Axis::Edges([a, b]),
                _ => Axis::Point,
            };
            (axis, features.map(Some))
        };
        for point in out {
            point.feature =
                std::array::from_fn(|i| self.shapes[i].feature_at(point.local[i], self.tol));
        }
        (axis, incident)
    }

    fn nearest_edges(&self, target: DVec3) -> [DVec3; 2] {
        let mut distance = f64::INFINITY;
        let mut pair = [DVec3::ZERO; 2];
        for (u, v) in self.shapes[1].edges() {
            let edge = [self.pose.point(u) - target, self.pose.point(v) - target];
            for (a, b) in self.shapes[0].edges() {
                let [p, q] = closest([a, b], edge);
                let d = p.distance_squared(q);
                if d < distance {
                    pair = [p, q + target];
                    distance = d;
                }
            }
        }
        pair
    }

    fn nearest_normal(&self, local: [DVec3; 2], separation: DVec3) -> Option<DVec3> {
        let distance = separation.length();
        let supported = |n: DVec3| {
            (separation - distance * n).length_squared() <= self.tol * self.tol
                && self.gap(n) >= distance - self.tol
        };
        let direction = separation.try_normalize()?;
        if supported(direction) {
            return Some(direction);
        }
        // 极短间隙归一化会放大沿棱舍入误差，端点处必须检查所有相邻棱。
        for (i, shape) in self.shapes.iter().enumerate() {
            for (a, b) in shape.edges() {
                if project(local[i], [a, b]).distance_squared(local[i]) > self.tol * self.tol {
                    continue;
                }
                let edge = (b - a).normalize();
                let u = if i == 0 {
                    edge
                } else {
                    self.pose.rotation * edge
                };
                if let Some(n) = (separation - u * u.dot(separation)).try_normalize()
                    && supported(n)
                {
                    return Some(n);
                }
            }
        }
        None
    }
}

fn order(points: &mut [Witness], n: DVec3) {
    if points.len() < 3 {
        return;
    }
    let center = points.iter().map(|p| p.local[0]).sum::<DVec3>() / points.len() as f64;
    let u = n.any_orthonormal_vector();
    let v = n.cross(u);
    let half = |p: DVec3| p.dot(v) < 0. || (p.dot(v) == 0. && p.dot(u) < 0.);
    points.sort_unstable_by(|a, b| {
        let a = a.local[0] - center;
        let b = b.local[0] - center;
        half(a)
            .cmp(&half(b))
            .then_with(|| 0_f64.partial_cmp(&n.dot(a.cross(b))).unwrap())
    });
}

pub(crate) fn intersection(
    leaves: [&Collider; 2],
    b_in_a: Pose,
    points: &[Witness],
    out: &mut Vec<Witness>,
) -> (Axis, [Option<Feature>; 2]) {
    out.clear();
    let Some(n) = points.first().and_then(|w| w.n_a.try_normalize()) else {
        return (Axis::Point, [None; 2]);
    };
    let pair = Pair::new(leaves, b_in_a);
    let result = pair.rebuild(n, out);
    if out.is_empty() && points.len() == 1 && pair.certify(points, n, pair.gap(n)).is_some() {
        out.push(points[0]);
        return (Axis::Point, points[0].feature);
    }
    result
}

pub(crate) fn verify(
    leaves: [&Collider; 2],
    b_in_a: Pose,
    margin: f64,
    raw: &[Witness],
    out: &mut Vec<Witness>,
) -> Decision {
    verify_motion(leaves, b_in_a, margin, raw, out, |_| DVec3::ZERO)
}

pub(crate) fn requires_motion(leaves: [&Collider; 2], b_in_a: Pose, raw: &[Witness]) -> bool {
    let pair = Pair::new(leaves, b_in_a);
    if pair.raw_decision(raw, f64::INFINITY) == Some(Decision::Keep) {
        return false;
    }
    let Some(n) = normal(raw) else { return true };
    let gap = pair.gap(n);
    // 近共面的旧锚点未通过整片校验时重建外边界。明显倾斜的面仍需保留逐点深度。
    if raw.len() < 3
        || gap.abs() <= pair.tol
        || raw
            .iter()
            .all(|p| (p.gap - gap).abs() <= crate::precision::RIGID_CONTACT_M)
        || pair
            .face_axes()
            .any(|m| pair.gap(m) > gap.max(0.) + pair.tol)
    {
        return true;
    }
    let origin = raw[0].local[0];
    let edge = raw[1].local[0] - origin;
    !raw[2..]
        .iter()
        .any(|w| edge.cross(w.local[0] - origin).length() > pair.tol * edge.length())
        || raw.iter().any(|w| {
            !w.gap.is_finite() || w.gap < gap - pair.tol || !w.local.iter().all(|x| x.is_finite())
        })
}

fn normal(points: &[Witness]) -> Option<DVec3> {
    let n = points.first()?.n_a;
    ((n.length_squared() - 1.).abs() <= ANGLE).then_some(n)
}

pub(crate) fn motion_axis(
    leaves: [&Collider; 2],
    b_in_a: Pose,
    points: &[Witness],
    velocity: impl Fn(DVec3) -> DVec3,
) -> Option<DVec3> {
    if points.len() > 2 {
        return None;
    }
    let n = normal(points)?;
    let pair = Pair::new(leaves, b_in_a);
    let gap = pair.gap(n);
    if gap.abs() > pair.tol
        || points.iter().any(|w| w.gap.abs() > pair.tol)
        || pair.certify(points, n, gap)? != Support::Boundary
    {
        return None;
    }
    // 裁口只限制同一连通段上采样的位置，候选法线仍来自两片原始凸叶。
    let mut cone = Cone::default();
    pair.axis(0., &mut cone)?;
    pair.select_axis(&cone, points, velocity)
}

pub(crate) fn verify_motion(
    leaves: [&Collider; 2],
    b_in_a: Pose,
    margin: f64,
    raw: &[Witness],
    out: &mut Vec<Witness>,
    relative_velocity: impl Fn(DVec3) -> DVec3,
) -> Decision {
    out.clear();
    let pair = Pair::new(leaves, b_in_a);
    if let Some(decision) = pair.raw_decision(raw, margin) {
        return decision;
    }
    let mut cone = Cone::default();
    let Some((n, gap)) = pair.axis(margin, &mut cone) else {
        return Decision::Separate;
    };
    pair.rebuild(n, out);
    if gap.abs() <= pair.tol
        && let Some(axis) = pair.select_axis(&cone, out, relative_velocity)
    {
        out.clear();
        pair.rebuild(axis, out);
        if out.iter().any(|w| w.gap.abs() <= pair.tol) {
            return Decision::Replace;
        }
        out.clear();
        pair.rebuild(n, out);
    }
    if out.iter().any(|w| (w.gap - gap).abs() <= pair.tol) {
        return Decision::Replace;
    }
    // 同一支撑界的舍入平局中，棱轴可能没有真实交点，须检验相邻面本身。
    for face in pair.face_axes() {
        if (pair.gap(face) - gap).abs() <= pair.tol {
            out.clear();
            pair.rebuild(face, out);
            if out.iter().any(|w| (w.gap - gap).abs() <= pair.tol) {
                return Decision::Replace;
            }
        }
    }
    out.clear();
    // 分离时 SAT 只给欧氏间隙下界；穿入时寻找符合最小分离向量的双侧锚点。
    let [p, q] = pair.nearest_edges(n * gap.min(0.));
    let local = [p, b_in_a.local(q)];
    let mut axis = n;
    if gap > pair.tol
        && let Some(dir) = pair.nearest_normal(local, q - p)
    {
        if pair.gap(dir) > margin + pair.tol {
            return Decision::Separate;
        }
        axis = dir;
        pair.rebuild(axis, out);
    }
    if out.is_empty() {
        let mut w = pair.witness(local, axis);
        w.feature = std::array::from_fn(|i| pair.shapes[i].feature_at(w.local[i], pair.tol));
        debug_assert!(w.feature.iter().all(Option::is_some));
        debug_assert!((pair.delta(local) - axis * w.gap).length() <= 4. * pair.tol);
        debug_assert!((w.gap - pair.gap(axis)).abs() <= 4. * pair.tol);
        out.push(w);
    }
    Decision::Replace
}

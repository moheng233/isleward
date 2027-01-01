// Adapted by Isleward from Rapier b0f27467, src/dynamics/ccd/sweeps.rs (Apache-2.0, see LICENSE-RAPIER).
use super::ccd_solver::{Drift, SweepBatch, SweepHit, SweepScratch};
use crate::broad_phase::Aabb as Bounds;
use crate::geometry::{
    boundary::{Merged, Raw, View, candidates},
    contact::{Decision, Exclusion, PairView, Response, Site, contact_roundoff},
    convex,
    distance::Convex,
    patch,
};
use crate::precision::CONTACT_BAND_M;
use crate::solver::kernel::geometry::{ColliderHandle, NarrowPhase, SolverFlags};
use crate::solver::kernel::math::{Real, Vector};
use crate::solver::kernel::pipeline::toi::SolvedPass;
use crate::solver::simulation::{quat, vec3, vector};
use glam::DVec3;

use parry3d_f64::shape::{Shape, TypedShape};

#[cfg(test)]
std::thread_local! {
    static TRANSLATIONS: std::cell::Cell<[usize; 3]> = const { std::cell::Cell::new([0; 3]) };
}

#[cfg(test)]
fn count_linear(index: usize) {
    let mut counts = TRANSLATIONS.get();
    counts[index] += 1;
    TRANSLATIONS.set(counts);
}

pub(super) struct SweepPair<'a> {
    pub source: [&'a Drift; 2],
    pub motion: [Drift; 2],
    pub colliders: [ColliderHandle; 2],
    pub sides: [View<'a>; 2],
    pub mask: Option<Exclusion>,
    pub sensor: bool,
    pub solved: Option<(&'a NarrowPhase, &'a SolvedPass)>,
}

struct SweepLeaf<'a> {
    pair: &'a SweepPair<'a>,
    ids: [Merged; 2],
    shapes: [Convex<'a>; 2],
    parent: Option<(usize, Raw)>,
    face: Option<PermittedFace<'a>>,
    radius: [Real; 2],
    relative: DVec3,
}

#[derive(Clone, Copy)]
struct PermittedFace<'a> {
    side: usize,
    normal: DVec3,
    ring: &'a [DVec3],
}

impl PermittedFace<'_> {
    fn contains(self, point: DVec3, error: Real) -> bool {
        if (point - self.ring[0]).dot(self.normal).abs() > error {
            return false;
        }
        self.ring
            .iter()
            .zip(self.ring.iter().cycle().skip(1))
            .all(|(u, v)| {
                let edge = *v - *u;
                edge.cross(point - *u).dot(self.normal) >= -error * edge.length()
            })
    }
}

#[derive(Clone, Copy)]
struct Arrival {
    side: usize,
    normal: DVec3,
    before: Sample,
    cut: Option<Cut>,
}

#[derive(Clone, Copy)]
struct Cut {
    edges: [[DVec3; 2]; 2],
}

impl Cut {
    fn contains(self, points: [DVec3; 2], error: Real) -> bool {
        self.edges.into_iter().zip(points).all(|([p, q], x)| {
            let edge = q - p;
            let t = (x - p).dot(edge) / edge.length_squared();
            t > 0. && t < 1. && (x - p - edge * t).length() <= error
        })
    }

    fn lines(self, poses: [crate::Pose; 2], side: usize) -> [DVec3; 3] {
        let [a, b] = self.edges[side];
        let [p, q] = self.edges[1 - side];
        let r = poses[side];
        let s = poses[1 - side];
        let d = (s.translation - r.translation) + (s.rotation * p - r.rotation * a);
        [r.rotation * (b - a), s.rotation * (q - p), d]
    }

    fn clipped_gap(self, poses: [crate::Pose; 2], side: usize, normal: DVec3) -> Option<Real> {
        let [u, v, d] = self.lines(poses, side);
        let n = poses[side].rotation * normal;
        let axis = u.cross(v);
        let det = axis.dot(n);
        let s = d.cross(v).dot(n);
        let t = d.cross(u).dot(n);
        (0. < s && s < det && 0. < t && t < det).then(|| d.dot(axis) / det)
    }
}

#[derive(Clone, Copy)]
pub(super) struct Sample {
    time: Real,
    poses: [crate::Pose; 2],
    normal: DVec3,
    gap: Real,
}

struct Projection {
    start: Real,
    middle: Real,
    end: Real,
    remainder: Real,
}

impl<'a> SweepPair<'a> {
    fn shapes(&self, ids: [Merged; 2]) -> [&'a crate::Collider; 2] {
        [self.sides[0].leaf(ids[0]), self.sides[1].leaf(ids[1])]
    }

    fn leaf(&self, ids: [Merged; 2]) -> SweepLeaf<'_> {
        let leaves = self.shapes(ids);
        SweepLeaf {
            pair: self,
            ids,
            shapes: leaves.map(Convex::new),
            parent: None,
            face: None,
            radius: std::array::from_fn(|i| {
                Bounds::from(leaves[i]).radius(vec3(self.motion[i].local_com))
            }),
            relative: vec3(self.motion[1].linear - self.motion[0].linear),
        }
    }

    pub fn scan(
        &self,
        ids: [Merged; 2],
        start: Real,
        end: Real,
        interval_budget: usize,
        scratch: &mut SweepScratch,
        out: &mut SweepBatch,
    ) {
        let sweep = |leaf: &SweepLeaf, scratch: &mut SweepScratch, out: &mut SweepBatch| {
            leaf.search(start, end, interval_budget, scratch, out);
        };
        let leaves = self.shapes(ids);
        let Some((mask, housing)) = self.mask.and_then(|m| {
            let parent = self.sides[m.parent];
            let housing = m.raw_housing(&parent)?;
            let contains =
                parent.visit_members(ids[m.parent], Bounds::from(leaves[m.parent]), |i| {
                    i == housing
                });
            (contains && m.head_local.intersects(Bounds::from(leaves[1 - m.parent])))
                .then_some((m, housing))
        }) else {
            sweep(&self.leaf(ids), scratch, out);
            return;
        };
        let parent = mask.parent;
        let child = 1 - parent;
        let view = self.sides[parent];
        view.visit_members(ids[parent], Bounds::from(leaves[parent]), |raw| {
            let mut leaf = self.leaf(ids);
            leaf.shapes[parent] = Convex::new(view.raw(raw));
            leaf.radius[parent] =
                Bounds::from(view.raw(raw)).radius(vec3(self.motion[parent].local_com));
            leaf.parent = Some((parent, raw));
            if raw != housing {
                sweep(&leaf, scratch, out);
                return false;
            }
            // 整叶在禁区持续相交时，每个真实面仍有自己的进入区间。裁口不生成新侧壁。
            patch::permitted_faces(leaves[child], mask.head_local, |normal, ring| {
                let face = PermittedFace {
                    side: child,
                    normal,
                    ring,
                };
                let candidate = SweepLeaf {
                    face: Some(face),
                    shapes: std::array::from_fn(|i| {
                        Convex::new(if i == parent {
                            view.raw(raw)
                        } else {
                            leaves[i]
                        })
                    }),
                    ..leaf
                };
                sweep(&candidate, scratch, out);
            });
            false
        });
    }
}

impl SweepLeaf<'_> {
    fn search(
        &self,
        start: Real,
        end: Real,
        interval_budget: usize,
        scratch: &mut SweepScratch,
        out: &mut SweepBatch,
    ) {
        let [a, b] = self.pair.motion;
        let until = out.hits.first().map_or(end, |h| h.at);
        if a.angular != Vector::ZERO || b.angular != Vector::ZERO {
            self.rotating(start, until, interval_budget, scratch, out);
            return;
        }
        #[cfg(test)]
        count_linear(0);
        let Some((enter, leave)) = self.linear_interval(start) else {
            return;
        };
        let remainder = |from: Real, scratch: &mut SweepScratch, out: &mut SweepBatch| {
            let last = (start + leave).min(until);
            if self.pair.sensor || last <= from {
                return;
            }
            // 同向完整盒的每个入射面只有一个接近高度；其余角点在背面。
            if self.face.is_none()
                && self.shapes.iter().all(|s| matches!(s, Convex::Cuboid(_)))
                && (a.pose.rotation == b.pose.rotation || a.pose.rotation == -b.pose.rotation)
            {
                return;
            }
            // 拒绝首棱或已有近端支撑，不等于远端早已闭合。保留原锚的正隙证据。
            #[cfg(test)]
            count_linear(1);
            let initial = Sample {
                time: from,
                poses: self.poses(from),
                normal: DVec3::ZERO,
                gap: 0.,
            };
            self.arrivals(
                initial,
                a.time.max(b.time),
                last,
                interval_budget,
                scratch,
                out,
            );
        };
        if enter <= 0. {
            remainder(start, scratch, out);
            return;
        }
        let at = (start + enter).max(start.next_up());
        let (at, poses) = if at <= until {
            (at, self.poses(at))
        } else {
            // 除法求根可能晚于闭右端。只认主钟实际提交的端点，不给时间或投影间隙加容差。
            let mut poses = self.pair.source.map(|path| path.grid_at(until));
            let mut touching = false;
            let entering = self.axes(poses, |n, gap| {
                touching |= gap == 0.;
                gap < 0. || (gap == 0. && self.relative.dot(n) < 0.)
            });
            if !entering || !touching {
                return;
            }
            let offset = (poses[1].translation - poses[0].translation) * 0.5;
            poses[0].translation = -offset;
            poses[1].translation = offset;
            (until, poses)
        };
        let resolved = self.pair.solved.is_some() && self.resolved_at(self.sample(start));
        if !resolved && self.confirm(at, start, poses, None, scratch, out) {
            return;
        }
        remainder(at, scratch, out);
    }

    fn poses(&self, time: Real) -> [crate::Pose; 2] {
        self.pair.motion.map(|m| m.grid_at(time))
    }

    fn spin_speed(&self) -> Real {
        (0..2)
            .map(|i| self.pair.motion[i].angular.length() * self.radius[i])
            .sum()
    }

    fn spin_acceleration(&self) -> Real {
        (0..2)
            .map(|i| self.pair.motion[i].angular.length_squared() * self.radius[i])
            .sum()
    }

    fn axial_speed(&self, n: DVec3) -> Real {
        (0..2)
            .map(|i| vec3(self.pair.motion[i].angular).cross(n).length() * self.radius[i])
            .sum()
    }

    fn relative_travel(&self, side: usize, start: Real, dt: Real) -> Real {
        let a = self.pair.motion[side];
        let b = self.pair.motion[1 - side];
        let axis = vec3(a.angular);
        let d = vec3(b.center_at(start) - a.center_at(start));
        let velocity = vec3(b.linear - a.linear);
        // 在 A 随体系中，B 各点仅剩质心相对漂移与两侧角速度差。
        dt * ((velocity - axis.cross(d)).length()
            + dt * axis.cross(velocity).length() * 0.5
            + vec3(b.angular - a.angular).length() * self.radius[1 - side])
    }

    fn vertices(&self, side: usize) -> &[DVec3] {
        self.face
            .filter(|f| f.side == side)
            .map_or_else(|| self.shapes[side].vertices(), |f| f.ring)
    }

    fn within_band(&self, axis: DVec3, anchors: Option<[DVec3; 2]>, pass: &SolvedPass) -> bool {
        let start = pass.window.time;
        let dt = pass.window.drift_dt;
        // 绕质心匀速转动时，每个顶点在固定轴上的投影与端点弦线之差至多为 |ω|²r·dt²/8。
        let limit = if anchors.is_some() {
            CONTACT_BAND_M.min(pass.contact_tolerance)
        } else {
            pass.contact_tolerance
        };
        let margin = limit - self.spin_acceleration() * dt.powi(2) / 8.;
        margin > 0.
            && [start, start + dt].into_iter().all(|t| {
                let [a, b] = self.poses(t);
                self.gap([a, b], axis).abs() <= margin
                    && anchors.is_none_or(|[x, y]| {
                        a.point(x).distance_squared(b.point(y)) <= margin * margin
                    })
            })
    }

    fn supported_arrival(&self, site: &Site, normal: DVec3) -> bool {
        const MIN_SUPPORT_DOT: Real = 0.99999;
        let Some((narrow, pass)) = self.pair.solved else {
            return false;
        };
        // 斜楔边界的接触法向可随滑移改变，仍按实际到达时刻更新摩擦。
        if self.pair.sensor
            || self.pair.mask.is_some()
            || pass.rows.is_empty()
            || !self.shapes.iter().all(|s| matches!(s, Convex::Cuboid(_)))
        {
            return false;
        }
        let [left, right] = self.pair.colliders;
        let Some(edge) = narrow.contact_edge(left, right) else {
            return false;
        };
        let Some(pair) = narrow.contact_pair_at(edge) else {
            return false;
        };
        let reversed = pair.collider1 == right;
        let mut sides = self.pair.sides;
        let mut raw = site.raw;
        if reversed {
            sides.reverse();
            raw.reverse();
        }
        let first = pass.rows.partition_point(|r| r.edge < edge as usize);
        pass.rows[first..]
            .iter()
            .take_while(|r| r.edge == edge as usize)
            .any(|row| {
                let manifold = &pair.solver_manifolds()[row.ordinal];
                let point = row.point as usize;
                if manifold.data.restitution != 0.
                    || !pair
                        .current_row(sides, row.ordinal, point)
                        .is_some_and(|key| key.site.raw == raw)
                {
                    return false;
                }
                // 主动施压会改变下一批载荷，仍需验证实际承压面。支点低速也不代表远端低速。
                if pass.window.external_dt > 0.
                    && !manifold
                        .data
                        .solver_flags
                        .contains(SolverFlags::DRIVEN_CONTACT)
                    && manifold.data.solver_contacts[row.row].dist <= CONTACT_BAND_M
                    && (self.relative.length() + self.spin_speed()) * pass.window.external_dt
                        <= CONTACT_BAND_M
                    && self.within_band(normal, Some(site.point.local), pass)
                {
                    return true;
                }
                let n = vec3(manifold.data.normal);
                let axis = if reversed { -n } else { n };
                // 单点入射仍可能绕支点翻转，另一端必须保留独立的到达时刻。
                manifold.data.solver_contacts.len() > 1
                    && manifold.points[point].data.impulse > 0.
                    && axis.dot(normal) >= MIN_SUPPORT_DOT
                    && self.within_band(axis, None, pass)
            })
    }

    fn repeated_arrival(&self, at: Real, site: &Site, roundoff: Real, velocity: DVec3) -> bool {
        let Some((_, pass)) = self.pair.solved else {
            return false;
        };
        if pass.arrivals.is_empty() || at != pass.window.time.next_up() || self.pair.sensor {
            return false;
        }
        let dt = pass.window.drift_dt;
        if (self.relative.length() + self.spin_speed()) * dt > pass.contact_tolerance {
            // 绕支点转动时远端行程不代表支点行程。由两侧向心加速度界定同一对材料点的余程。
            let travel = dt * (velocity.length() + 0.5 * dt * self.spin_acceleration());
            if travel + roundoff > CONTACT_BAND_M.min(pass.contact_tolerance) {
                return false;
            }
        }
        let key = self.pair.colliders.map(ColliderHandle::into_raw_parts);
        let start = pass
            .arrivals
            .partition_point(|hit| hit.colliders.map(ColliderHandle::into_raw_parts) < key);
        pass.arrivals[start..]
            .iter()
            .take_while(|hit| hit.colliders == self.pair.colliders)
            .any(|hit| {
                let old = hit.site.point;
                hit.at == pass.window.time
                    && hit.leaves == self.ids
                    && hit.site.raw == site.raw
                    && old.feature == site.point.feature
                    && old.n_a.dot(site.point.n_a) >= 1. - 64. * Real::EPSILON
                    && (0..2).all(|i| old.local[i].distance(site.point.local[i]) <= roundoff)
            })
    }

    fn resolved_at(&self, a: Sample) -> bool {
        let Some((narrow, pass)) = self.pair.solved else {
            return false;
        };
        if self.pair.sensor || a.time != pass.window.time || pass.rows.is_empty() {
            return false;
        }
        let leaves = self.pair.shapes(self.ids);
        if a.gap > contact_roundoff(a.poses.map(|p| p.translation), leaves) {
            return false;
        }
        let [left, right] = self.pair.colliders;
        let Some(edge) = narrow.contact_edge(left, right) else {
            return false;
        };
        let Some(pair) = narrow.contact_pair_at(edge) else {
            return false;
        };
        let reversed = pair.collider1 == right;
        let axis = if reversed { -a.normal } else { a.normal };
        let first = pass.rows.partition_point(|r| r.edge < edge as usize);
        pass.rows[first..]
            .iter()
            .take_while(|r| r.edge == edge as usize)
            .any(|row| {
                let m = &pair.solver_manifolds()[row.ordinal];
                if vec3(m.data.normal).dot(axis) < 1. - 64. * Real::EPSILON {
                    return false;
                }
                let mut raw = pair.raw_leaves(row.ordinal, row.point as usize).map(Raw);
                if reversed {
                    raw.reverse();
                }
                self.parent.is_none_or(|(i, parent)| raw[i] == parent)
                    && (0..2).all(|i| {
                        let view = self.pair.sides[i];
                        view.visit_members(self.ids[i], Bounds::from(view.raw(raw[i])), |j| {
                            raw[i] == j
                        })
                    })
            })
    }

    fn support(&self, side: usize, n: DVec3) -> DVec3 {
        if let Some(face) = self.face.filter(|f| f.side == side) {
            return face
                .ring
                .iter()
                .copied()
                .reduce(|p, q| if (q - p).dot(n) > 0. { q } else { p })
                .expect("nonempty permitted face");
        }
        self.shapes[side].support(n)
    }

    fn gap(&self, poses: [crate::Pose; 2], n: DVec3) -> Real {
        let [a, b] = poses;
        let pa = self.support(0, a.rotation.conjugate() * n);
        let pb = self.support(1, b.rotation.conjugate() * -n);
        let offset = (b.translation - a.translation) + (b.rotation * pb - a.rotation * pa);
        n.dot(offset)
    }

    fn axes(&self, poses: [crate::Pose; 2], mut test: impl FnMut(DVec3, Real) -> bool) -> bool {
        let mut both = |n: DVec3| test(n, self.gap(poses, n)) && test(-n, self.gap(poses, -n));
        for (i, s) in self.shapes.iter().enumerate() {
            if let Some(face) = self.face.filter(|f| f.side == i) {
                if !both(poses[i].rotation * face.normal) {
                    return false;
                }
            } else if matches!(s, Convex::Cuboid(_)) {
                for axis in DVec3::AXES {
                    if !both(poses[i].rotation * axis) {
                        return false;
                    }
                }
            } else {
                for &axis in s.normals() {
                    if !both(poses[i].rotation * axis) {
                        return false;
                    }
                }
            }
        }
        if let Some(face) = self.face {
            let other = 1 - face.side;
            return self.shapes[other].directions().all(|u| {
                let x = poses[other].rotation * u;
                let ring = face.ring;
                (0..ring.len()).all(|i| {
                    let y = poses[face.side].rotation * (ring[(i + 1) % ring.len()] - ring[i]);
                    x.cross(y).try_normalize().is_none_or(&mut both)
                })
            });
        }
        for u in self.shapes[0].directions() {
            let x = poses[0].rotation * u;
            for v in self.shapes[1].directions() {
                let y = poses[1].rotation * v;
                if let Some(n) = x.cross(y).try_normalize()
                    && !both(n)
                {
                    return false;
                }
            }
        }
        true
    }

    fn linear_interval(&self, start: Real) -> Option<(Real, Real)> {
        let mut enter = Real::NEG_INFINITY;
        let mut leave = Real::INFINITY;
        let crossed = self.axes(self.poses(start), |n, gap| {
            let speed = self.relative.dot(n);
            if speed == 0. {
                // 整段只有共面相切时，另一轴越过同高边缘并不进入实体。
                return gap < 0.;
            }
            if speed < 0. {
                enter = enter.max(-gap / speed);
            } else {
                leave = leave.min(-gap / speed);
            }
            leave > enter && leave > 0.
        });
        crossed.then_some((enter, leave))
    }

    fn continuing_crossing(&self, view: &PairView, before: Real, at: Real, margin: Real) -> bool {
        if self
            .pair
            .sides
            .iter()
            .all(|side| matches!(side, View::One(_)))
        {
            return false;
        }
        let rotating = self.pair.motion.iter().any(|m| m.angular != Vector::ZERO);
        let mut occupied = false;
        candidates(view, margin, |ids| {
            if occupied || self.ids == ids {
                return;
            }
            let other = self.pair.leaf(ids);
            // 传感器事件属于碰撞体对。前一片的离开与后一片的进入同刻时仍连续。
            occupied = if rotating {
                other.sample(before).gap < 0. && other.sample(at).gap <= 0.
            } else {
                other
                    .linear_interval(before)
                    .is_some_and(|(enter, leave)| before + enter < at && before + leave >= at)
            };
        });
        occupied
    }

    fn sample(&self, time: Real) -> Sample {
        let poses = self.poses(time);
        let mut sample = Sample {
            time,
            poses,
            normal: DVec3::ZERO,
            gap: Real::NEG_INFINITY,
        };
        self.axes(poses, |normal, gap| {
            if gap > sample.gap {
                sample.normal = normal;
                sample.gap = gap;
            }
            true
        });
        sample
    }

    fn outside(&self, a: Sample, b: Sample, n: DVec3) -> bool {
        let before = self.gap(a.poses, n);
        if before >= 0. && self.relative.dot(n) >= self.axial_speed(n) {
            return true;
        }
        let after = self.gap(b.poses, n);
        if before < 0. || after < 0. {
            return false;
        }
        let curvature = (0..2)
            .map(|i| {
                let omega = vec3(self.pair.motion[i].angular);
                omega.cross(n).length() * omega.length() * self.radius[i]
            })
            .sum::<Real>();
        if curvature == 0. {
            return after > 0. || (before == 0. && self.relative.dot(n) == 0.);
        }
        if after == 0. {
            return false;
        }
        // 整段固定轴下界 g(u) ≥ (1−u)g₀ + u g₁ − c u(1−u)。
        let c = curvature * (b.time - a.time).powi(2) * 0.5;
        let minimum = (before.sqrt() + after.sqrt()).powi(2);
        c < minimum
    }

    fn moving_plane(&self, a: Sample, b: Sample, speed: Real) -> bool {
        if a.gap < 0. || b.gap <= 0. {
            return false;
        }
        // 插值两端分离轴。对任一对材料点，投影二阶导数还含 2n'·v 项。
        let dt = b.time - a.time;
        let deviation =
            dt * (0.5 * dt * self.spin_acceleration() + a.normal.distance(b.normal) * speed);
        deviation < (a.gap.sqrt() + b.gap.sqrt()).powi(2)
    }

    // 随体支撑面与对侧材料点之间的有向距离。二阶 Bernstein 控制值包住整段，余项按两侧的真实角速度界定。
    fn project(&self, a: Sample, dt: Real, side: usize, normal: DVec3, point: DVec3) -> Projection {
        let other = 1 - side;
        let r = self.pair.motion[side];
        let p = self.pair.motion[other];
        let n = a.poses[side].rotation * normal;
        let plane = a.poses[side].rotation * self.support(side, normal);
        let arm = a.poses[other].rotation * (point - vec3(p.local_com));
        let d = vec3(p.center_at(a.time) - r.center_at(a.time)) + arm;
        let u = vec3(p.linear - r.linear);
        let wr = vec3(r.angular);
        let wp = vec3(p.angular);
        let dn = wr.cross(n);
        let dp = wp.cross(arm);
        let v = u + dp;
        // 与 SAT 在同一网格原点作差，避免先加再减偏心质心使同刻各段过早归零。
        let offset = a.poses[other].translation - a.poses[side].translation;
        let start = n.dot(offset + (a.poses[other].rotation * point - plane));
        let first = dn.dot(d) + n.dot(v);
        let second = wr.cross(dn).dot(d) + 2. * dn.dot(v) + n.dot(wp.cross(dp));
        let nr = dn.length();
        let tangent = dp.length();
        let speed = u.length() + tangent;
        let spin = wp.length();
        let third = nr
            * (wr.length_squared() * (d.length() + dt * speed)
                + 3. * (wr.length() * speed + spin * tangent))
            + (wp.cross(n).length() + spin * nr * dt) * spin * tangent;
        Projection {
            start,
            middle: start + 0.5 * dt * first,
            end: start + dt * (first + 0.5 * dt * second),
            remainder: dt * dt * dt * third / 6.,
        }
    }

    fn separating_plane(&self, a: Sample, dt: Real) -> bool {
        (0..2).any(|side| {
            self.shapes[side].normals().iter().any(|&n| {
                let axis = a.poses[side].rotation * n;
                if self.gap(a.poses, if side == 0 { axis } else { -axis }) < 0. {
                    return false;
                }
                self.vertices(1 - side).iter().all(|&point| {
                    let p = self.project(a, dt, side, n, point);
                    p.start >= 0. && p.middle >= 0. && p.end > p.remainder
                })
            })
        })
    }

    fn continuous_overlap(&self, a: Sample, dt: Real, roundoff: Real) -> bool {
        (0..2).any(|side| {
            if self.face.is_some_and(|f| f.side == side) {
                return false;
            }
            let inside = |point| {
                self.shapes[side].normals().iter().all(|&n| {
                    let p = self.project(a, dt, side, n, point);
                    p.start.max(p.middle).max(p.end + p.remainder) <= roundoff
                })
            };
            let other = 1 - side;
            if self.vertices(other).iter().copied().any(inside) {
                return true;
            }
            let axis = if other == 0 { a.normal } else { -a.normal };
            let n = a.poses[other].rotation.conjugate() * axis;
            let extreme = self.support(other, n);
            let on_support = |p: DVec3| (extreme - p).dot(n) <= roundoff;
            let mut sum = DVec3::ZERO;
            let mut count = 0;
            for &p in self.vertices(other) {
                if on_support(p) {
                    sum += p;
                    count += 1;
                }
            }
            if count > 1 && inside(sum / count as Real) {
                return true;
            }
            // 两端和中点都可能越界。用真棱两端的投影上界裁出共同参数段，再以同一个材料点验整窗。
            let edge_inside = |[u, v]: [DVec3; 2]| {
                let controls = |n, point| {
                    let p = self.project(a, dt, side, n, point);
                    [p.start, p.middle, p.end + p.remainder].map(Real::next_up)
                };
                let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
                for &normal in self.shapes[side].normals() {
                    let [left, right] = [u, v].map(|p| controls(normal, p));
                    for (x, y) in left.into_iter().zip(right) {
                        if !x.is_finite() || !y.is_finite() || x.min(y) >= roundoff {
                            return false;
                        }
                        if x.max(y) <= roundoff {
                            continue;
                        }
                        let t = (roundoff - x) / (y - x);
                        if x > roundoff {
                            lo = lo.max(t.next_up());
                        } else {
                            hi = hi.min(t.next_down());
                        }
                        if lo >= hi {
                            return false;
                        }
                    }
                }
                let t = lo.midpoint(hi);
                let point = u + (v - u) * t;
                lo < t
                    && t < hi
                    && point.is_finite()
                    && point != u
                    && point != v
                    && self.shapes[side].normals().iter().all(|&normal| {
                        controls(normal, point)
                            .into_iter()
                            .all(|x| x.is_finite() && x <= roundoff)
                    })
            };
            // 窄面斜交时只有面边穿过对方，仍须证明同一个材料点在整个时间窗内都未离开。
            if count >= 2
                && !self.pair.sensor
                && self
                    .segments(other)
                    .any(|edge| edge.into_iter().all(on_support) && edge_inside(edge))
            {
                return true;
            }
            let Some(face) = self.face else {
                return false;
            };
            // 薄承台可以完全落在裁后面内，面顶点均在台外。把承台中心投影到该面和它的真边上。
            let vertices = self.vertices(side);
            let center = vertices.iter().copied().sum::<DVec3>() / vertices.len() as Real;
            let local = a.poses[other].local(a.poses[side].point(center));
            let n = face.normal;
            let p = local + n * n.dot(face.ring[0] - local);
            let mut positive = false;
            let mut negative = false;
            for (u, v) in face.ring.iter().zip(face.ring.iter().cycle().skip(1)) {
                let edge = *v - *u;
                let side = edge.cross(p - *u).dot(n);
                positive |= side > 0.;
                negative |= side < 0.;
                let t = (p - *u).dot(edge) / edge.length_squared();
                if t > 0. && t < 1. && inside(*u + edge * t) {
                    return true;
                }
            }
            positive != negative && inside(p)
        })
    }

    fn supporting_edge(&self, side: usize, sample: Sample, error: Real) -> Option<[DVec3; 2]> {
        let axis = if side == 0 {
            sample.normal
        } else {
            -sample.normal
        };
        let n = sample.poses[side].rotation.conjugate() * axis;
        let tip = self.support(side, n);
        let mut points = self
            .vertices(side)
            .iter()
            .copied()
            .filter(|&p| (tip - p).dot(n) <= error);
        let edge = [points.next()?, points.next()?];
        if points.next().is_some() {
            return None;
        }
        let adjacent = |(p, q)| [p, q] == edge || [q, p] == edge;
        let valid = if let Some(face) = self.face.filter(|f| f.side == side) {
            face.ring
                .iter()
                .copied()
                .zip(face.ring.iter().copied().cycle().skip(1))
                .any(adjacent)
        } else {
            self.shapes[side].edges().any(adjacent)
        };
        valid.then_some(edge)
    }

    fn edge_anchors(
        &self,
        sample: Sample,
        edges: [[DVec3; 2]; 2],
        normal: DVec3,
    ) -> Option<[DVec3; 2]> {
        let [a, b] = sample.poses;
        let delta = |[p, q]: [DVec3; 2]| b.rotation * q - a.rotation * p;
        let mut origins = edges.map(|[p, _]| p);
        let mut arms = edges.map(|[p, q]| q - p);
        let offset = b.translation - a.translation;
        let gap = (offset + delta(origins)).dot(normal);
        if gap < 0. {
            // 负隙时两条棱自身不交。向各自允许凸域的背点作同一比例的截面，恢复共面内锚。
            let back = [
                self.support(0, a.rotation.conjugate() * -normal),
                self.support(1, b.rotation.conjugate() * normal),
            ];
            let shift = [back[0] - origins[0], back[1] - origins[1]];
            let span = delta(shift).dot(normal);
            if !span.is_finite() || span <= -gap {
                return None;
            }
            let fraction = -gap / span;
            for i in 0..2 {
                origins[i] += fraction * shift[i];
                arms[i] *= 1. - fraction;
            }
        }
        let [u, v] = [a.rotation * arms[0], b.rotation * arms[1]];
        let n = u.cross(v);
        let det = n.length_squared();
        if !det.is_finite() || det <= 0. {
            return None;
        }
        let d = offset + delta(origins);
        let params = [d.cross(v).dot(n) / det, d.cross(u).dot(n) / det];
        if !params.iter().all(|t| (0.0..=1.0).contains(t)) {
            return None;
        }
        Some(std::array::from_fn(|i| origins[i] + params[i] * arms[i]))
    }

    fn sliding_edges(&self, a: Sample, b: Sample, speed: Real, error: Real) -> bool {
        if a.gap.max(b.gap) > error {
            return false;
        }
        let dt = b.time - a.time;
        let turns = self.pair.motion.map(|p| p.angular.length() * dt);
        let bend = (turns[0].powi(2) * self.radius[0] + turns[1].powi(2) * self.radius[1]) / 8.;
        if bend >= error {
            return false;
        }
        let [Some(first), Some(second)] =
            std::array::from_fn(|i| self.supporting_edge(i, a, error))
        else {
            return false;
        };
        let edges = [first, second];
        let lengths = edges.map(|[p, q]| p.distance(q));
        let directions =
            std::array::from_fn::<_, 2, _>(|i| (edges[i][1] - edges[i][0]) / lengths[i]);
        let [left, right] = self.pair.motion;
        let turn = turns[0] + turns[1];
        let normal_bend = turn * (left.angular - right.angular).length() * dt / 8.;
        let diameter = [a.time, b.time].map(|t| (left.center_at(t) - right.center_at(t)).length());
        let reach = diameter[0].max(diameter[1]) + self.radius[0] + self.radius[1];
        // 最近参数的四个分子是有向三重积。弦差界内仍严格为正，才不越端点、不经过平行退化。
        let clearance = error + bend + 0.5 * turn * (dt * speed + turn * reach);
        let mut side = 0.;
        let mut previous = [DVec3::ZERO; 2];
        let mut residual = 0_f64;
        for sample in [a, b] {
            let [p, q] = sample.poses;
            let u = p.rotation * directions[0];
            let v = q.rotation * directions[1];
            let n = u.cross(v);
            let det = n.length_squared();
            let d =
                (q.translation - p.translation) + (q.rotation * second[0] - p.rotation * first[0]);
            let s = d.cross(v).dot(n);
            let t = d.cross(u).dot(n);
            let margin = s.min(t).min(lengths[0] * det - s).min(lengths[1] * det - t);
            if margin.partial_cmp(&clearance) != Some(std::cmp::Ordering::Greater) {
                return false;
            }
            if sample.time == a.time {
                side = n.dot(sample.normal).signum();
            }
            // 在本体局部，叉积轴的变化只来自另一条棱的相对转动。排除其他顶点中途接管支撑。
            for i in 0..2 {
                let axis =
                    sample.poses[i].rotation.conjugate() * (n * if i == 0 { side } else { -side });
                if self.vertices(i).iter().any(|&point| {
                    let arm = point - edges[i][0];
                    !edges[i].contains(&point)
                        && arm.dot(axis) + normal_bend * arm.length() >= -error
                }) {
                    return false;
                }
            }
            let Some(anchors) = self.edge_anchors(sample, edges, n * (side / det.sqrt())) else {
                return false;
            };
            let distance = ((q.translation - p.translation)
                + (q.rotation * anchors[1] - p.rotation * anchors[0]))
                .length();
            if !distance.is_finite() {
                return false;
            }
            residual = residual.max(distance);
            if sample.time == a.time {
                previous = anchors;
            } else {
                // 两端内锚同属一个允许凸域。局部插值随体转动，弧差之外另有 2ω×滑移 项。
                for i in 0..2 {
                    residual += 0.25 * turns[i] * anchors[i].distance(previous[i]);
                }
            }
        }
        residual + bend <= error
    }

    // 整叶不分离时，支点另一端也可能首次抵达同一承压面。按真实材料点独立查根。
    fn arrivals(
        &self,
        initial: Sample,
        anchor: Real,
        end: Real,
        mut budget: usize,
        scratch: &mut SweepScratch,
        out: &mut SweepBatch,
    ) {
        let linear = self.pair.motion.iter().all(|p| p.angular == Vector::ZERO);
        let poses = |time| {
            if !linear {
                return self.poses(time);
            }
            // 先按主钟原锚提交再取相对位置；先平移锚、再推进可能使闭端提前或延后。
            let mut poses = self.pair.source.map(|m| m.grid_at(time));
            let half = (poses[1].translation - poses[0].translation) * 0.5;
            poses[0].translation = -half;
            poses[1].translation = half;
            poses
        };
        let mut initial = initial;
        if linear {
            initial.poses = poses(initial.time);
        }
        let error = contact_roundoff(
            initial.poses.map(|p| p.translation),
            self.pair.shapes(self.ids),
        );
        let prior = (anchor < initial.time).then(|| Sample {
            time: anchor,
            poses: poses(anchor),
            ..initial
        });
        for side in 0..2 {
            let other = 1 - side;
            let reach = self.relative_travel(side, initial.time, end - initial.time) + error;
            let bounds = Bounds::from(self.pair.sides[side].leaf(self.ids[side])).expanded(reach);
            let face = self.face.filter(|f| f.side == side);
            let normals = face.as_ref().map_or_else(
                || self.shapes[side].normals(),
                |f| std::slice::from_ref(&f.normal),
            );
            // 近端可一直压在面内。只有该极点自己的可达球够不到有限面，才排除它的首次入射。
            let reference = initial.poses[side];
            let incident = initial.poses[other];
            for &point in self.vertices(other) {
                let local = reference.rotation.conjugate()
                    * ((incident.translation - reference.translation) + incident.rotation * point);
                if local.cmplt(bounds.min).any() || local.cmpgt(bounds.max).any() {
                    continue;
                }
                for &normal in normals {
                    if (local - self.support(side, normal)).dot(normal).abs() > reach {
                        continue;
                    }
                    let axis = reference.rotation * normal;
                    let until = out.hits.first().map_or(end, |h| h.at.min(end));
                    if until <= initial.time {
                        return;
                    }
                    let sample = |time: Real| Sample {
                        time,
                        poses: poses(time),
                        normal: axis,
                        gap: 0.,
                    };
                    let distance = |s| self.project(s, 0., side, normal, point).start;
                    if linear {
                        let rate = self.relative.dot(if side == 0 { axis } else { -axis });
                        if rate >= 0. || distance(initial) <= 0. {
                            continue;
                        }
                    }
                    // 细化只移动查询游标，正隙证据仍有效；已处理的左端不重新触发。
                    let mut before =
                        prior.filter(|&s| distance(initial) > 0. && distance(s) > error);
                    scratch.intervals.clear();
                    scratch.intervals.push((initial, sample(until)));
                    while let Some((a, b)) = scratch.intervals.pop() {
                        let span = b.time - a.time;
                        let p = self.project(a, span, side, normal, point);
                        if p.start > error {
                            before = Some(a);
                        }
                        let tied = out.hits.first().is_some_and(|h| h.at == b.time)
                            && out.hits.last().is_some_and(|h| {
                                h.colliders == self.pair.colliders && h.leaves == self.ids
                            });
                        let bound = if tied && !linear { error } else { 0. };
                        // 平移已验负速；投影外推的端值不一定等于实际提交的端值。
                        if !linear
                            && ((p.start > bound
                                && p.middle > bound
                                && p.end - p.remainder > bound)
                                || (p.middle >= p.start && p.end - p.middle >= 1.5 * p.remainder)
                                || p.start.max(p.middle).max(p.end + p.remainder)
                                    <= if before.is_some() { 0. } else { error })
                        {
                            continue;
                        }
                        let mid = a.time.midpoint(b.time);
                        let adjacent = mid == a.time || mid == b.time;
                        let decreasing =
                            p.middle <= p.start && p.end - p.middle <= -1.5 * p.remainder;
                        if linear || adjacent || decreasing {
                            let Some(previous) = before else { continue };
                            let mut high = b;
                            let mut gap = distance(high);
                            if p.start <= 0. || gap > bound {
                                continue;
                            }
                            let mut low = a.time;
                            while low.next_up() < high.time && !(linear && gap == 0.) {
                                if budget == 0 {
                                    scratch.refine(initial.time, high.time);
                                    return;
                                }
                                budget -= 1;
                                let next = sample(low.midpoint(high.time));
                                let d = distance(next);
                                if d > 0. {
                                    low = next.time;
                                } else {
                                    high = next;
                                    gap = d;
                                }
                            }
                            let entry = Arrival {
                                side,
                                normal,
                                before: previous,
                                cut: None,
                            };
                            #[cfg(test)]
                            if linear {
                                count_linear(2);
                            }
                            if self.confirm(high.time, low, high.poses, Some(entry), scratch, out) {
                                break;
                            }
                            before = None;
                            continue;
                        }
                        if budget == 0 {
                            scratch.refine(initial.time, b.time);
                            return;
                        }
                        budget -= 1;
                        let center = sample(mid);
                        scratch.intervals.push((center, b));
                        scratch.intervals.push((a, center));
                    }
                }
            }
            if !linear {
                self.cut_arrivals(
                    initial,
                    prior,
                    end,
                    side,
                    normals,
                    reach,
                    error,
                    &mut budget,
                    scratch,
                    out,
                );
            }
        }
    }

    fn segments(&self, side: usize) -> impl Iterator<Item = [DVec3; 2]> + '_ {
        let f = self.face.filter(|f| f.side == side);
        let ring = f.map_or(&[][..], |f| f.ring);
        self.shapes[side]
            .edges()
            .take(if f.is_none() { usize::MAX } else { 0 })
            .chain(
                ring.iter()
                    .copied()
                    .zip(ring.iter().copied().cycle().skip(1)),
            )
            .map(|(p, q)| [p, q])
    }

    fn cut_arrivals(
        &self,
        initial: Sample,
        prior: Option<Sample>,
        end: Real,
        side: usize,
        normals: &[DVec3],
        reach: Real,
        error: Real,
        budget: &mut usize,
        scratch: &mut SweepScratch,
        out: &mut SweepBatch,
    ) {
        let other = 1 - side;
        let pose = initial.poses[side];
        let incident = initial.poses[other];
        let offset = incident.translation - pose.translation;
        for &normal in normals {
            let n = pose.rotation * normal;
            let axis = if side == 0 { n } else { -n };
            if self.gap(initial.poses, axis) < initial.gap - 2. * reach {
                continue;
            }
            let support = self.support(side, normal);
            let height = |p| n.dot(offset + (incident.rotation * p - pose.rotation * support));
            for edge in self.segments(other) {
                let [x, y] = edge.map(height);
                if x.min(y) > reach || x.max(y) <= 0. {
                    continue;
                }
                for boundary in self.segments(side) {
                    if boundary
                        .iter()
                        .any(|&p| (p - support).dot(normal).abs() > error)
                    {
                        continue;
                    }
                    let mut cut = Cut {
                        edges: [boundary; 2],
                    };
                    cut.edges[other] = edge;
                    let [u, v, _] = cut.lines(initial.poses, side);
                    if u.cross(v).dot(n) < 0. {
                        cut.edges[other].reverse();
                    }
                    let Some(g) = cut.clipped_gap(initial.poses, side, normal) else {
                        continue;
                    };
                    if g <= 0. || g > reach {
                        continue;
                    }
                    let before = if g > error {
                        initial
                    } else if let Some(s) = prior.filter(|s| {
                        cut.clipped_gap(s.poses, side, normal)
                            .is_some_and(|d| d > error)
                    }) {
                        s
                    } else {
                        continue;
                    };
                    let until = out.hits.first().map_or(end, |h| h.at.min(end));
                    if until <= initial.time {
                        return;
                    }
                    let arrival = Arrival {
                        side,
                        normal,
                        before,
                        cut: Some(cut),
                    };
                    // F = (p-a)·(u×v) 的零点随两棱一起运动，固定初始交点会漏掉沿棱滑移。
                    let sample = |time| {
                        let poses = self.poses(time);
                        let [u, v, d] = cut.lines(poses, side);
                        Sample {
                            time,
                            poses,
                            normal: n,
                            gap: d.dot(u.cross(v)),
                        }
                    };
                    let speed = self.relative.length() + self.spin_speed();
                    let [l, r] = self.pair.motion.map(|m| m.angular.length());
                    let accel = l * l * self.radius[0] + r * r * self.radius[1];
                    let distance =
                        cut.lines(initial.poses, side)[2].length() + speed * (until - initial.time);
                    let curvature = u.length()
                        * v.length()
                        * ((l + r).powi(2) * distance + 2. * (l + r) * speed + accel);
                    scratch.intervals.clear();
                    scratch
                        .intervals
                        .push((sample(initial.time), sample(until)));
                    while let Some((a, b)) = scratch.intervals.pop() {
                        let deviation = curvature * (b.time - a.time).powi(2);
                        if a.gap.min(b.gap) > deviation / 8.
                            || a.gap.max(b.gap) < -deviation / 8.
                            || b.gap - a.gap >= deviation / 2.
                        {
                            continue;
                        }
                        let mid = a.time.midpoint(b.time);
                        if a.time == mid || b.time == mid || a.gap - b.gap >= deviation / 2. {
                            if a.gap <= 0. || b.gap > 0. {
                                continue;
                            }
                            let mut low = a.time;
                            let mut high = b;
                            while low.next_up() < high.time {
                                if *budget == 0 {
                                    scratch.refine(initial.time, high.time);
                                    return;
                                }
                                *budget -= 1;
                                let next = sample(low.midpoint(high.time));
                                if next.gap > 0. {
                                    low = next.time;
                                } else {
                                    high = next;
                                }
                            }
                            if cut
                                .clipped_gap(high.poses, side, normal)
                                .is_some_and(|d| d <= 0.)
                                && self.confirm(
                                    high.time,
                                    low,
                                    high.poses,
                                    Some(arrival),
                                    scratch,
                                    out,
                                )
                            {
                                break;
                            }
                            continue;
                        }
                        if *budget == 0 {
                            scratch.refine(initial.time, b.time);
                            return;
                        }
                        *budget -= 1;
                        let m = sample(mid);
                        scratch.intervals.push((m, b));
                        scratch.intervals.push((a, m));
                    }
                }
            }
        }
    }

    fn orbit_extent(&self, side: usize, n: DVec3) -> Real {
        let motion = self.pair.motion[side];
        let center = vec3(motion.local_com);
        let inverse = quat(motion.pose.rotation).conjugate();
        let Some(axis) = vec3(motion.angular).try_normalize() else {
            let local = inverse * n;
            return (self.support(side, local) - center).dot(local);
        };
        let local = (inverse * axis).normalize();
        let axial = axis.dot(n);
        let radial = axis.cross(n).length();
        self.vertices(side)
            .iter()
            .fold(Real::NEG_INFINITY, |best, p| {
                let arm = *p - center;
                let r = local.cross(arm);
                let length = r.x.hypot(r.y).hypot(r.z);
                best.max(local.dot(arm) * axial + length * radial)
            })
    }

    fn separate_orbits(&self, start: Real, end: Real) -> bool {
        let [a, b] = self.pair.motion;
        let separation = |t| vec3(b.center_at(t) - a.center_at(t));
        let before = separation(start);
        let after = separation(end);
        // 对每个顶点绕质心的整圈投影取上界，极值处的相切不构成向内穿越。
        for d in DVec3::AXES {
            let n = if before.dot(d) < 0. { -d } else { d };
            let span = self.orbit_extent(0, n) + self.orbit_extent(1, -n);
            if before.dot(n) >= span
                && (after.dot(n) > span || (after.dot(n) == span && self.relative.dot(n) >= 0.))
            {
                return true;
            }
        }
        false
    }

    fn rotating(
        &self,
        start: Real,
        end: Real,
        mut remaining: usize,
        scratch: &mut SweepScratch,
        out: &mut SweepBatch,
    ) {
        if self.separate_orbits(start, end) {
            return;
        }
        let spin = self.spin_speed();
        let speed = self.relative.length() + spin;
        let local_roundoff = contact_roundoff([DVec3::ZERO; 2], self.pair.shapes(self.ids));
        let initial = self.sample(start);
        let mut armed = initial.gap > 0. && !self.resolved_at(initial);
        if initial.gap >= 0.
            && self.relative.dot(initial.normal) >= self.axial_speed(initial.normal)
        {
            return;
        }
        let [a, b] = self.pair.motion;
        let anchor = a.time.max(b.time);
        if !armed && self.relative_travel(0, anchor, end - anchor) <= local_roundoff {
            return;
        }
        let mut need_arrivals = armed && initial.gap > local_roundoff && !self.pair.sensor;
        if !need_arrivals && !self.pair.sensor {
            self.arrivals(initial, anchor, end, remaining, scratch, out);
        }
        let end = out.hits.first().map_or(end, |h| h.at.min(end));
        scratch.intervals.clear();
        scratch.intervals.push((initial, self.sample(end)));
        while let Some((a, mut b)) = scratch.intervals.pop() {
            if let Some(hit) = out.hits.first() {
                if hit.at <= a.time {
                    continue;
                }
                if hit.at < b.time {
                    b = self.sample(hit.at);
                }
            }
            let dt = b.time - a.time;
            armed |= a.gap > local_roundoff;
            if a.gap <= 0. {
                // 双端相交时插值各自局部交点，平移抵消，分离上界为 2u(1-u)·dt·Σr|ω|。
                if speed * dt <= local_roundoff
                    || (b.gap <= 0. && 0.5 * spin * dt <= local_roundoff)
                    // 固定起始朝向的平移覆盖两端，真实轨迹至多偏离其旋转行程。
                    || (spin * dt <= local_roundoff
                        && self.axes(a.poses, |n, g| g + dt * self.relative.dot(n) <= 0.))
                {
                    continue;
                }
            }
            let time = a.time.midpoint(b.time);
            let entering = armed && a.gap > 0. && b.gap <= 0.;
            if time == a.time || time == b.time {
                if entering {
                    if self.confirm(b.time, a.time, b.poses, None, scratch, out)
                        && !self.pair.sensor
                    {
                        return;
                    }
                    // 首次接触可能只是邻片间的内缝。同一段重叠内，远端仍可首次入射。
                    if need_arrivals && self.has_neighbors() {
                        need_arrivals = false;
                        let pending = std::mem::take(&mut scratch.intervals);
                        self.arrivals(initial, anchor, end, remaining, scratch, out);
                        scratch.intervals = pending;
                    }
                }
                if b.gap <= 0. {
                    armed = false;
                }
                continue;
            }
            if remaining == 0 {
                #[cfg(test)]
                {
                    std::thread_local! { static RETRIES: std::cell::Cell<usize> = const { std::cell::Cell::new(1) }; }
                    let retries = RETRIES.replace(RETRIES.get() + 1);
                    if retries.is_power_of_two() && std::env::var_os("ISLEWARD_TOI_TRACE").is_some()
                    {
                        eprintln!(
                            "CCD refine #{retries} {start:e}..{end:e} safe={:e} upper={:e} depth={:.0} gaps={:e},{:e} normal={:?} leaf={:?} face={:?} motion={:?}",
                            a.time,
                            b.time,
                            ((end - start) / (b.time - a.time)).log2(),
                            a.gap,
                            b.gap,
                            a.normal,
                            self.ids,
                            self.face.map(|f| f.normal),
                            self.pair.motion
                        );
                    }
                }
                scratch.refine(a.time, b.time);
                return;
            }
            remaining -= 1;
            if !armed
                && b.gap <= local_roundoff
                && (self.continuous_overlap(a, dt, local_roundoff)
                    || self.sliding_edges(a, b, speed, local_roundoff))
            {
                continue;
            }
            if !entering
                && (armed || b.gap > local_roundoff)
                && (self.moving_plane(a, b, speed)
                    || self.outside(a, b, a.normal)
                    || self.outside(a, b, b.normal)
                    || (a.gap >= 0. && self.separating_plane(a, dt)))
            {
                continue;
            }
            let mid = self.sample(time);
            let reach = speed * (time - a.time).max(b.time - time);
            // SAT 正间隙是距离下界，负间隙的模是 Minkowski 差内到边界的距离。
            if !entering
                && (mid.gap < -reach
                    || ((armed || mid.gap > local_roundoff)
                        && (mid.gap > reach || self.outside(a, b, mid.normal))))
            {
                armed |= mid.gap > local_roundoff;
                continue;
            }
            scratch.intervals.push((mid, b));
            scratch.intervals.push((a, mid));
        }
    }

    fn has_neighbors(&self) -> bool {
        self.pair
            .sides
            .iter()
            .any(|side| matches!(side, View::Tree(tree) if tree.surface_len() > 1))
    }

    fn neighbors(&self, site: &Site, roundoff: Real, keys: &mut Vec<[Merged; 2]>) {
        let bounds = |i| {
            let p = site.point.local[i];
            Bounds { min: p, max: p }.expanded(roundoff.max(crate::precision::OVERLAP_M))
        };
        let [a, b] = self.pair.sides;
        let mut push = |pair| {
            if pair != self.ids {
                keys.push(pair);
            }
            false
        };
        let mut other = |left| match b {
            View::One(_) => push([left, Merged(0)]),
            View::Tree(t) => t.visit_surface(bounds(1), |right| push([left, right])),
        };
        match a {
            View::One(_) => other(Merged(0)),
            View::Tree(t) => t.visit_surface(bounds(0), other),
        };
    }

    fn confirm(
        &self,
        at: Real,
        safe: Real,
        poses: [crate::Pose; 2],
        arrival: Option<Arrival>,
        scratch: &mut SweepScratch,
        out: &mut SweepBatch,
    ) -> bool {
        let view = PairView::new(self.pair.sides, poses, Response(0));
        let leaves = self.pair.shapes(self.ids);
        let roundoff = contact_roundoff(poses.map(|p| p.translation), leaves);
        let relative_velocity = |local| {
            let point = vector(poses[0].point(local));
            let [a, b] = self.pair.motion.map(|m| m.velocity_at(at, point));
            poses[0].rotation.conjugate() * vec3(b - a)
        };
        debug_assert!(at > safe);
        let adjacent = safe.next_up() == at;
        // 无可分时刻时让分离证明覆盖整段相对行程。命中资格仍按到时窄相复核。
        let margin = if adjacent {
            roundoff.max((self.relative.length() + self.spin_speed()) * (at - safe))
        } else {
            roundoff
        };
        match convex::verify_motion(
            leaves,
            view.b_in_a,
            margin,
            &[],
            &mut scratch.verified,
            relative_velocity,
        ) {
            Decision::Separate => {
                if !adjacent {
                    scratch.refine(safe, at);
                }
                return false;
            }
            Decision::Keep => unreachable!("no cached witnesses"),
            Decision::Replace => {}
        }
        let patches = &mut scratch.patches;
        patches.vertices.clear();
        patches.pieces.clear();
        patch::exposed_motion(
            &view,
            self.ids,
            &scratch.verified,
            self.pair.mask.as_ref(),
            patches,
            relative_velocity,
        );
        let eligible = |site: &Site| {
            let w = site.point;
            if w.gap.abs() > roundoff
                || self
                    .parent
                    .is_some_and(|(parent, raw)| site.raw[parent] != raw)
                || self
                    .face
                    .is_some_and(|f| !f.contains(w.local[f.side], roundoff))
            {
                return false;
            }
            if let Some(entry) = arrival {
                let side = entry.side;
                let n = if side == 0 {
                    w.n_a
                } else {
                    view.b_in_a.rotation.conjugate() * -w.n_a
                };
                if entry
                    .cut
                    .is_some_and(|cut| !cut.contains(w.local, roundoff))
                    || n.dot(entry.normal) <= 0.
                    || (w.local[side] - self.support(side, entry.normal))
                        .dot(entry.normal)
                        .abs()
                        > roundoff
                    || self
                        .project(entry.before, 0., side, entry.normal, w.local[1 - side])
                        .start
                        <= roundoff
                {
                    return false;
                }
            }
            let [a, b] = std::array::from_fn(|i| {
                let world = vector(poses[i].point(w.local[i]));
                vec3(self.pair.motion[i].velocity_at(at, world))
            });
            let normal = poses[0].rotation * w.n_a;
            (b - a).dot(normal) < 0.
                && !(adjacent
                    && arrival.is_none()
                    && self.repeated_arrival(at, site, roundoff, b - a))
                && !self.supported_arrival(site, normal)
        };
        let hit = |site| SweepHit {
            at,
            bodies: self.pair.motion.map(|m| m.body),
            colliders: self.pair.colliders,
            leaves: self.ids,
            site,
        };
        if self.pair.sensor {
            if let Some(&site) = patches.vertices.iter().find(|v| eligible(v))
                && !self.continuing_crossing(&view, safe, at, roundoff)
            {
                out.sensors.push(hit(site));
                return true;
            }
            return false;
        }
        let primary = patches.pieces.len();
        if self.has_neighbors() {
            let mut keys = Vec::new();
            for v in &patches.vertices {
                if eligible(v) {
                    self.neighbors(v, roundoff, &mut keys);
                }
            }
            keys.sort_unstable();
            keys.dedup();
            for key in keys {
                let neighbors = self.pair.shapes(key);
                let reach = contact_roundoff(poses.map(|p| p.translation), neighbors);
                if convex::verify_motion(
                    neighbors,
                    view.b_in_a,
                    reach,
                    &[],
                    &mut scratch.verified,
                    relative_velocity,
                ) == Decision::Separate
                {
                    continue;
                }
                patch::exposed_motion(
                    &view,
                    key,
                    &scratch.verified,
                    self.pair.mask.as_ref(),
                    patches,
                    relative_velocity,
                );
            }
        }
        // 邻片参与轮廓重建；到时、原叶和裁口的入射证据只属于本次查询的叶对。
        let qualified = |site: &Site| {
            eligible(site)
                && (primary == patches.pieces.len()
                    || patches.pieces[..primary].iter().any(|p| {
                        p.members == site.raw
                            && patches.vertices[p.vertices.start].point.n_a == site.point.n_a
                    }))
        };
        let mut found = false;
        patch::group(&view, patches, qualified, |rows| {
            if out.hits.first().is_some_and(|h| h.at > at) {
                out.hits.clear();
            }
            if out.hits.first().is_none_or(|h| h.at == at) {
                for row in rows {
                    let next = hit(row.site);
                    let same = out
                        .hits
                        .iter_mut()
                        .rev()
                        .take_while(|h| h.colliders == next.colliders)
                        .find(|h| {
                            if **h == next {
                                return true;
                            }
                            if h.at != at
                                || h.site.point.n_a != row.site.point.n_a
                                || h.site.point.local != row.site.point.local
                            {
                                return false;
                            }
                            let old = crate::geometry::contact::RowKey {
                                site: h.site,
                                ..*row
                            };
                            patch::compatible(&view, self.pair.mask.as_ref(), &old, row)
                        });
                    if let Some(old) = same {
                        if (next.site.raw, next.leaves) < (old.site.raw, old.leaves) {
                            *old = next;
                        }
                    } else {
                        out.hits.push(next);
                    }
                }
            }
            found = true;
        });
        found
    }
}

pub(crate) fn shape_never_ccd_swept(shape: &dyn Shape) -> bool {
    matches!(
        shape.as_typed_shape(),
        TypedShape::TriMesh(_)
            | TypedShape::Polyline(_)
            | TypedShape::HeightField(_)
            | TypedShape::Voxels(_)
    )
}

#[cfg(test)]
#[test]
fn translation_cost_is_local_to_unresolved_material_points() {
    use super::ccd_solver::{Frontier, SweepScene, Window};
    use crate::geometry::contact::BoundGeometry;
    use crate::solver::kernel::{
        ColliderBuilder, RigidBodyBuilder, State,
        math::{Pose, Rotation},
    };
    use std::sync::Arc;

    let mut world = State::default();
    let mut out = SweepBatch::default();
    let mut paths = std::array::from_fn::<_, 2, _>(|slot| {
        let length = if slot == 0 { 2. } else { 0.5 };
        let half = DVec3::new(length, length, 0.5);
        let raw: Arc<[crate::Collider]> = [crate::Collider::cuboid(-half, half)].into();
        let (body, collider) = world.insert(
            RigidBodyBuilder::dynamic().binding(slot as u64 + 1, slot),
            ColliderBuilder::cuboid(length, length, 0.5).density(1.),
        );
        world.colliders.index_mut_internal(collider).geometry = Some(BoundGeometry::new(&raw));
        Drift {
            body,
            time: 0.,
            pose: Pose::from_parts(Vector::Z * slot as f64, Rotation::IDENTITY),
            local_com: Vector::ZERO,
            linear: Vector::ZERO,
            angular: Vector::ZERO,
        }
    });
    let mut run = |label, input: &[Drift; 2], start: Real, expected: [usize; 3]| {
        TRANSLATIONS.set([0; 3]);
        let scene = SweepScene {
            bodies: &world.bodies,
            colliders: &world.colliders,
            joints: &world.impulse_joints,
            hooks: &(),
            narrow_phase: &world.narrow_phase,
            solved: None,
        };
        let window = Window {
            time: start,
            external_dt: 0.,
            drift_dt: 1. / 240. - start,
        };
        let state = world
            .ccd_solver
            .query_continuous(scene, window, input, &mut out);
        let counts = TRANSLATIONS.get();
        eprintln!(
            "linear-count {label} leaf/remainder/confirm={counts:?} {state:?} sites={}",
            out.hits.len()
        );
        if expected[2] == 0 {
            assert_eq!(state, Frontier::Clear);
            assert!(out.hits.is_empty());
        } else {
            assert!(matches!(state, Frontier::Hit { at } if (at - 0.00025).abs() < 1e-14));
            assert_eq!(out.hits.len(), 2);
            for x in [-0.5, 0.5] {
                assert!(out.hits.iter().any(|h| {
                    let [a, b] = h.site.point.local;
                    b.abs_diff_eq(DVec3::new(x, 0.5, -0.5), 1e-13)
                        && a.abs_diff_eq(input[1].grid_at(h.at).point(b), 1e-13)
                        && input[1].grid_at(start).point(b).z > 0.5
                        && (input[1].linear - input[0].linear).dot(vector(h.site.point.n_a)) < 0.
                }));
            }
        }
        assert_eq!(counts, expected, "{label}");
    };
    run("still", &paths, 0., [0, 0, 0]);
    for path in &mut paths {
        path.linear = Vector::new(50., -40., 20.);
    }
    run("common", &paths, 0., [0, 0, 0]);
    paths[0].linear = Vector::ZERO;
    paths[1].linear = Vector::X;
    run("tangent", &paths, 0., [1, 0, 0]);
    paths[1].linear = -Vector::Z;
    run("pressed", &paths, 0., [1, 0, 0]);
    let angle = 0.05_f64;
    paths[1].pose = Pose::from_parts(
        Vector::Z * (0.50025 + 0.5 * (angle.cos() - angle.sin())),
        Rotation::from_scaled_axis(Vector::X * angle),
    );
    run("later-rim", &paths, 0., [1, 1, 2]);
    run("past-rim", &paths, 0.000251, [1, 1, 0]);
}

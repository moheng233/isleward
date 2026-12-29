// Adapted by Isleward from Rapier b0f27467, src/dynamics/ccd/ccd_solver.rs (Apache-2.0, see LICENSE-RAPIER).
use super::CCDSolver;
use super::sweeps::{Sample, SweepPair};
use crate::broad_phase::Aabb as Bounds;
use crate::geometry::{
    boundary::{Merged, View, candidates},
    contact::{PairView, Patches, Response, Site, Witness},
};
use crate::solver::kernel::dynamics::{ImpulseJointSet, RigidBodyHandle, RigidBodySet};
use crate::solver::kernel::geometry::{ColliderHandle, ColliderSet, NarrowPhase};
use crate::solver::kernel::math::{Pose, Real, Rotation, Vector};
use crate::solver::kernel::pipeline::PhysicsHooks;
use crate::solver::simulation::{quat, vec3};
use glam::DVec3;

#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Window {
    pub time: Real,
    pub external_dt: Real,
    pub drift_dt: Real,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Drift {
    pub body: RigidBodyHandle,
    pub time: Real,
    pub pose: Pose,
    pub local_com: Vector,
    pub linear: Vector,
    pub angular: Vector,
}

impl Drift {
    pub fn center_at(&self, time: Real) -> Vector {
        self.pose * self.local_com + self.linear * (time - self.time)
    }

    pub fn at(&self, time: Real) -> Pose {
        let dt = time - self.time;
        if dt == 0. {
            return self.pose;
        }
        if self.angular == Vector::ZERO {
            return Pose::from_parts(self.pose.translation + self.linear * dt, self.pose.rotation);
        }
        let rotation =
            (Rotation::from_scaled_axis(self.angular * dt) * self.pose.rotation).normalize();
        Pose::from_parts(self.center_at(time) - rotation * self.local_com, rotation)
    }

    pub fn velocity_at(&self, time: Real, point: Vector) -> Vector {
        self.linear + self.angular.cross(point - self.center_at(time))
    }

    pub(super) fn grid_at(&self, time: Real) -> crate::Pose {
        let pose = self.at(time);
        crate::Pose {
            translation: vec3(pose.translation),
            rotation: quat(pose.rotation),
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct SweepScene<'a> {
    pub bodies: &'a RigidBodySet,
    pub colliders: &'a ColliderSet,
    pub joints: &'a ImpulseJointSet,
    pub hooks: &'a dyn PhysicsHooks,
    pub narrow_phase: &'a NarrowPhase,
    pub solved: Option<&'a crate::solver::kernel::pipeline::toi::SolvedPass>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SweepHit {
    pub at: Real,
    pub bodies: [RigidBodyHandle; 2],
    pub colliders: [ColliderHandle; 2],
    pub leaves: [Merged; 2],
    pub site: Site,
}

#[derive(Default, Clone, Debug)]
pub(crate) struct SweepBatch {
    pub hits: Vec<SweepHit>,
    pub sensors: Vec<SweepHit>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Frontier {
    Clear,
    Hit { at: Real },
    Refine { safe: Real, upper: Real },
}

#[derive(Clone, Copy)]
pub(super) struct Proxy {
    handle: ColliderHandle,
    slot: usize,
    bounds: Bounds,
    radius: Real,
}

#[derive(Clone, Default)]
pub(super) struct SweepScratch {
    pub verified: Vec<Witness>,
    pub patches: Patches,
    pub pending: Option<(Real, Real)>,
    pub intervals: Vec<(Sample, Sample)>,
}

impl SweepScratch {
    pub fn refine(&mut self, safe: Real, upper: Real) {
        if self.pending.is_none_or(|old| (safe, upper) < old) {
            self.pending = Some((safe, upper));
        }
    }
}

impl CCDSolver {
    fn collect_swept(
        &mut self,
        scene: SweepScene<'_>,
        window: Window,
        paths: &[Drift],
    ) -> Option<usize> {
        let start = window.time;
        let end = start + window.drift_dt;
        let mut lo = DVec3::splat(Real::INFINITY);
        let mut hi = DVec3::splat(Real::NEG_INFINITY);
        self.proxies.clear();
        for (handle, co) in scene.colliders.iter_enabled() {
            let parent = co.parent()?;
            let slot = scene.bodies.get(parent)?.slot;
            let path = paths.get(slot)?;
            if path.body != parent || path.time > start || !path.time.is_finite() {
                return None;
            }
            let local = match co.geometry.as_ref()?.view() {
                View::One(c) => Bounds::from(c),
                View::Tree(t) => t.bounds()?,
            };
            let radius = local.radius(vec3(path.local_com));
            let turn = path.angular.length() * window.drift_dt;
            // 恒角速度下，任一点对端点弦的偏差不超过 max|p''| Δt² / 8。
            let arc = radius * (turn * turn / 8.).min(2.);
            let bounds = local
                .world(path.grid_at(start))
                .union(local.world(path.grid_at(end)))
                .expanded(arc);
            if !bounds.min.is_finite() || !bounds.max.is_finite() || !radius.is_finite() {
                return None;
            }
            let center = bounds.min * 0.5 + bounds.max * 0.5;
            lo = lo.min(center);
            hi = hi.max(center);
            self.proxies.push(Proxy {
                handle,
                slot,
                bounds,
                radius,
            });
        }
        let span = hi - lo;
        Some(if span.x >= span.y.max(span.z) {
            0
        } else if span.y >= span.z {
            1
        } else {
            2
        })
    }

    pub(crate) fn query_continuous(
        &mut self,
        scene: SweepScene<'_>,
        window: Window,
        paths: &[Drift],
        out: &mut SweepBatch,
    ) -> Frontier {
        self.query_limited(scene, window, paths, 4096, out)
    }

    fn query_limited(
        &mut self,
        scene: SweepScene<'_>,
        window: Window,
        paths: &[Drift],
        interval_budget: usize,
        out: &mut SweepBatch,
    ) -> Frontier {
        #[cfg(test)]
        let trace = {
            std::thread_local! { static SEARCHES: std::cell::Cell<usize> = const { std::cell::Cell::new(1) }; }
            let count = SEARCHES.replace(SEARCHES.get() + 1);
            if (count < 8 || count.is_power_of_two())
                && std::env::var_os("ISLEWARD_TOI_TRACE").is_some()
            {
                eprintln!("CCD begin #{count} {window:?} paths={}", paths.len());
                Some((count, std::time::Instant::now()))
            } else {
                None
            }
        };
        #[cfg(test)]
        let mut leaf_pairs = 0usize;
        out.hits.clear();
        out.sensors.clear();
        self.scratch.pending = None;
        let end = window.time + window.drift_dt;
        if end == window.time {
            return Frontier::Clear;
        }
        let Some(axis) = self.collect_swept(scene, window, paths) else {
            return Frontier::Refine {
                safe: window.time,
                upper: end,
            };
        };
        self.proxies.sort_unstable_by(|a, b| {
            a.bounds.min[axis]
                .total_cmp(&b.bounds.min[axis])
                .then_with(|| a.handle.into_raw_parts().cmp(&b.handle.into_raw_parts()))
        });
        for (index, a) in self.proxies.iter().enumerate() {
            for b in &self.proxies[index + 1..] {
                if b.bounds.min[axis] > a.bounds.max[axis] {
                    break;
                }
                if a.slot == b.slot || !a.bounds.intersects(b.bounds) {
                    continue;
                }
                let mut proxies = [*a, *b];
                if a.handle.into_raw_parts() > b.handle.into_raw_parts() {
                    proxies.swap(0, 1);
                }
                let motion = proxies.map(|p| paths[p.slot]);
                let [left, right] = motion;
                let relative = right.linear - left.linear;
                if relative == Vector::ZERO && motion.iter().all(|m| m.angular == Vector::ZERO) {
                    continue;
                }
                let colliders = proxies.map(|p| p.handle);
                let shapes = colliders.map(|h| &scene.colliders[h]);
                let [ta, tb] = motion.map(|m| scene.bodies[m.body].body_type());
                if !shapes
                    .iter()
                    .any(|c| c.flags.active_collision_types.test(ta, tb))
                {
                    continue;
                }
                let sensor = shapes.iter().any(|co| co.is_sensor());
                if !sensor
                    && scene
                        .joints
                        .joints_between(left.body, right.body)
                        .any(|(_, joint)| !joint.data.contacts_enabled)
                {
                    continue;
                }
                let mask = if !sensor && shapes.iter().any(|co| co.flags.filter_contacts) {
                    scene.hooks.exclusion(proxies.map(|p| p.slot))
                } else {
                    None
                };
                let sides = shapes.map(|co| co.geometry.as_ref().unwrap().view());
                // 在两锚点的中点系内求值，让同船的世界位移不参与局部间隙的有效位数。
                let mut motion = motion;
                let half_offset = (right.pose.translation - left.pose.translation) * 0.5;
                motion[0].pose.translation = -half_offset;
                motion[1].pose.translation = half_offset;
                let pair = SweepPair {
                    source: proxies.map(|p| &paths[p.slot]),
                    motion,
                    colliders,
                    sides,
                    mask,
                    sensor,
                    solved: scene.solved.map(|pass| (scene.narrow_phase, pass)),
                };
                let middle = window.time.midpoint(end);
                let half = (middle - window.time).max(end - middle);
                let reach = relative.length() * half
                    + (0..2)
                        .map(|i| proxies[i].radius * (motion[i].angular.length() * half).min(2.))
                        .sum::<Real>();
                let view = PairView::new(sides, motion.map(|p| p.grid_at(middle)), Response(0));
                candidates(&view, reach, |leaves| {
                    #[cfg(test)]
                    {
                        leaf_pairs += 1;
                        if let Some((count, _)) = trace
                            && leaf_pairs <= 3
                        {
                            eprintln!(
                                "CCD pair #{count} colliders={colliders:?} leaves={leaves:?} mask={mask:?}"
                            );
                        }
                    }
                    pair.scan(
                        leaves,
                        window.time,
                        end,
                        interval_budget,
                        &mut self.scratch,
                        out,
                    );
                });
            }
        }
        let first = out.hits.first().map(|h| h.at);
        let frontier = if let Some((safe, upper)) = self.scratch.pending
            && first.is_none_or(|t| safe < t)
        {
            out.hits.clear();
            Frontier::Refine {
                safe,
                upper: first.map_or(upper, |t| upper.min(t)),
            }
        } else if let Some(at) = first {
            Frontier::Hit { at }
        } else {
            Frontier::Clear
        };
        let accepted = match frontier {
            Frontier::Hit { at } => at,
            Frontier::Refine { safe, .. } => safe,
            Frontier::Clear => end,
        };
        out.sensors.retain(|h| h.at <= accepted);
        let key = |h: &SweepHit| {
            (
                h.colliders.map(ColliderHandle::into_raw_parts),
                h.leaves,
                h.site.raw,
            )
        };
        out.hits.sort_unstable_by_key(&key);
        out.sensors
            .sort_unstable_by(|a, b| a.at.total_cmp(&b.at).then_with(|| key(a).cmp(&key(b))));
        out.sensors
            .dedup_by(|a, b| a.at == b.at && a.colliders == b.colliders);
        #[cfg(test)]
        if let Some((count, started)) = trace {
            eprintln!(
                "CCD end #{count} {window:?} {frontier:?} leaves={leaf_pairs} elapsed={:?} first={:?}",
                started.elapsed(),
                out.hits.first()
            );
        }
        frontier
    }
}

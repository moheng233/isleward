use super::{
    BodyGeometry, BodyOf, BroadPhase, ContactDiagnostic, DVec3, Pose, Report, SolveDiagnostic,
    kernel as r,
    simulation::{slot, vec3},
};

#[cfg(test)]
mod convergence_tests;

#[cfg(feature = "bench-narrow")]
pub fn sweep_limit(
    bodies: &[BodyOf<impl BodyGeometry>],
    pairs: &[crate::broad_phase::Pair],
    horizon: f64,
) -> f64 {
    use crate::geometry::boundary::Raw;
    pairs.iter().fold(horizon, |limit, p| {
        let (a, b) = (&bodies[p.a], &bodies[p.b]);
        limit.min(super::simulation::safe_interval(
            a,
            a.colliders.raw(Raw(p.ca)),
            b,
            b.colliders.raw(Raw(p.cb)),
            horizon,
        ))
    })
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Motion {
    pub id: u64,
    pub center: DVec3,
    pub pose: Pose,
    pub linear: DVec3,
    pub angular: DVec3,
    pub sleeping: bool,
}

impl Motion {
    pub(super) fn snapshot<G>(bodies: &[BodyOf<G>]) -> Vec<Self> {
        bodies
            .iter()
            .map(|b| Self {
                id: b.id,
                center: b.center(),
                pose: b.pose,
                linear: b.linear,
                angular: b.angular,
                sleeping: b.sleeping,
            })
            .collect()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttemptKind {
    Warm,
    Transfer,
    Gravity,
    Normal,
    Stick,
    Friction { iteration: usize },
}

#[derive(Debug, Clone)]
pub struct Attempt {
    pub kind: AttemptKind,
    pub accepted: bool,
    pub rows: Vec<usize>,
}

#[derive(Debug, Clone)]
pub struct PoseTrial {
    pub ids: Vec<u64>,
    pub accepted: bool,
}

#[derive(Debug, Clone)]
pub struct ContactRow {
    pub leaves: [usize; 2],
    pub centers: [DVec3; 2],
    pub seed_normal: f64,
    pub seed_friction: DVec3,
    pub net: ContactDiagnostic,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FreeMotion {
    pub id: u64,
    pub applied: bool,
    pub external_linear: DVec3,
    pub gyroscopic_angular: DVec3,
}

#[derive(Debug, Clone, Default)]
pub struct BoundaryImpact {
    pub before: Vec<Motion>,
    pub solved: Vec<Motion>,
    pub rows: std::ops::Range<usize>,
}

#[derive(Debug, Clone, Default)]
pub struct Substep {
    pub time: f64,
    pub external_dt: f64,
    pub drift_dt: f64,
    pub impact: Option<BoundaryImpact>,
    pub incoming: Vec<Motion>,
    pub free: Vec<FreeMotion>,
    pub fit_from: Vec<Motion>,
    pub pose_trials: Vec<PoseTrial>,
    pub before: Vec<Motion>,
    pub attempts: Vec<Attempt>,
    pub rows: Vec<ContactRow>,
    pub solved: Vec<Motion>,
    pub balanced: Vec<bool>,
    pub after: Vec<Motion>,
    pub path: Vec<Motion>,
    pub sweep_limit: Option<[u64; 2]>,
    pub sweep_pairs: Vec<[(u64, usize); 2]>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SleepProjection {
    pub id: u64,
    pub time: f64,
    pub quiet_seconds: f64,
    pub linear: DVec3,
    pub angular: DVec3,
}

#[derive(Debug, Clone, Default)]
pub struct StepAudit {
    pub sleep: Vec<SleepProjection>,
    pub external: Vec<(u64, DVec3)>,
    pub substeps: Vec<Substep>,
}

impl Report<'_> {
    pub(super) fn begin<G>(&mut self, time: f64, external_dt: f64, bodies: &[BodyOf<G>]) {
        if let Self::Audit(log) = self {
            let incoming = Motion::snapshot(bodies);
            if let Some(s) = log
                .substeps
                .last_mut()
                .filter(|s| s.time == time && !s.solved.is_empty())
            {
                // 到达点和片首重合时，冲击在前，两次作用共享时钟但不共享外力。
                assert!(
                    s.impact.is_none()
                        && s.drift_dt == 0.
                        && s.external_dt == 0.
                        && external_dt > 0.
                );
                s.impact = Some(BoundaryImpact {
                    before: std::mem::replace(&mut s.before, incoming),
                    solved: std::mem::take(&mut s.solved),
                    rows: 0..s.rows.len(),
                });
                s.external_dt = external_dt;
                s.after.clear();
                s.balanced.clear();
                return;
            }
            log.substeps.push(Substep {
                time,
                external_dt,
                before: incoming.clone(),
                incoming,
                free: bodies
                    .iter()
                    .map(|b| FreeMotion {
                        id: b.id,
                        applied: false,
                        external_linear: DVec3::ZERO,
                        gyroscopic_angular: DVec3::ZERO,
                    })
                    .collect(),
                ..Default::default()
            });
        }
    }

    pub(super) fn woken(&mut self, world: &r::State, order: &[r::RigidBodyHandle]) {
        if let Some(s) = self.sample() {
            for (before, &handle) in s.before.iter_mut().zip(order) {
                let rb = &world.bodies[handle];
                before.sleeping = rb.is_dynamic() && rb.is_sleeping();
            }
        }
    }

    pub(super) fn swept(
        &mut self,
        world: &r::State,
        due: &r::dynamics::ccd::ccd_solver::SweepBatch,
        drift_dt: f64,
    ) {
        if drift_dt == 0. {
            return;
        }
        if let Some(s) = self.sample() {
            for hit in &due.hits {
                let ids = hit.bodies.map(|h| world.bodies[h].id);
                s.sweep_limit.get_or_insert(ids);
                s.sweep_pairs
                    .push(std::array::from_fn(|i| (ids[i], hit.site.raw[i].0)));
            }
        }
    }

    pub(super) fn free_motion(
        &mut self,
        time: f64,
        world: &r::State,
        pipeline: &r::PhysicsPipeline,
        order: &[r::RigidBodyHandle],
        bodies: &[BodyOf<impl BodyGeometry>],
    ) -> Result<(), String> {
        let Self::Audit(log) = self else {
            return Ok(());
        };
        let s = log
            .substeps
            .last_mut()
            .filter(|s| s.time == time)
            .ok_or_else(|| format!("missing audit boundary at {time}"))?;
        let sizes = [order.len(), s.incoming.len(), s.before.len(), s.free.len()];
        if sizes != [bodies.len(); 4] {
            return Err(format!(
                "incomplete audit boundary at {time}: {sizes:?} vs {} bodies",
                bodies.len()
            ));
        }
        let lookup = |handle| {
            let rb = world
                .bodies
                .get(handle)
                .ok_or_else(|| format!("stale audit handle at {time}: {handle:?}"))?;
            let i = slot(rb);
            if order.get(i) != Some(&handle) {
                return Err(format!("wrong audit slot at {time}: id={} slot={i}", rb.id));
            }
            Ok((i, rb))
        };
        for sample in pipeline.free_motion() {
            let (handle, increment, linear, angular) = sample
                .map_err(|slot| format!("missing free motion at {time}: solver slot={slot}"))?;
            let (i, rb) = lookup(handle)?;
            if !increment.is_finite() || !linear.is_finite() || !angular.is_finite() {
                return Err(format!("non-finite free motion at {time}: id={}", rb.id));
            }
            if !rb.is_dynamic() {
                continue;
            }
            let free = &mut s.free[i];
            if free.applied {
                return Err(format!("duplicate free motion at {time}: id={}", rb.id));
            }
            free.applied = true;
            free.external_linear = vec3(increment);
            // 此入口只在质心施加外力，约束热启动前的角速度变化全部来自陀螺项。
            let incoming = s.impact.as_ref().map_or(s.incoming[i], |p| p.solved[i]);
            free.gyroscopic_angular = vec3(angular) - incoming.angular;
            if !free.gyroscopic_angular.is_finite() {
                return Err(format!(
                    "non-finite gyroscopic increment at {time}: id={}",
                    rb.id
                ));
            }
            s.before[i].linear = vec3(linear);
            s.before[i].angular = vec3(angular);
        }
        // 入睡会把计时器重置为阈值，必须使用分岛前的累计时间。
        let mut quiet = std::collections::BTreeMap::new();
        for (handle, seconds) in pipeline.sleep_candidates() {
            let (i, rb) = lookup(handle)?;
            if !seconds.is_finite() || seconds < 0. {
                return Err(format!(
                    "invalid sleep time at {time}: id={} seconds={seconds}",
                    rb.id
                ));
            }
            if rb.is_sleeping() && quiet.insert(i, seconds).is_some() {
                return Err(format!("duplicate sleep time at {time}: id={}", rb.id));
            }
        }
        for (i, (&handle, b)) in order.iter().zip(bodies).enumerate() {
            let (index, rb) = lookup(handle)?;
            if index != i || b.id != rb.id || b.prescribed == rb.is_dynamic() {
                return Err(format!(
                    "wrong audit body at {time}: slot={i} id={} vs {}",
                    b.id, rb.id
                ));
            }
            let sleeping = rb.is_dynamic() && rb.is_sleeping();
            if s.free[i].applied != (!b.prescribed && !sleeping) {
                let kind = if s.free[i].applied {
                    "unexpected"
                } else {
                    "missing"
                };
                return Err(format!("{kind} free motion at {time}: id={}", b.id));
            }
            let before = &mut s.before[i];
            before.sleeping = sleeping;
            if sleeping && !b.sleeping {
                log.sleep.push(SleepProjection {
                    id: b.id,
                    time: s.time,
                    quiet_seconds: *quiet
                        .get(&i)
                        .ok_or_else(|| format!("missing sleep time at {time}: id={}", b.id))?,
                    linear: b.linear,
                    angular: b.angular,
                });
                before.linear = DVec3::ZERO;
                before.angular = DVec3::ZERO;
            }
        }
        Ok(())
    }

    pub(super) fn sample(&mut self) -> Option<&mut Substep> {
        match self {
            Self::Audit(log) => log.substeps.last_mut(),
            _ => None,
        }
    }

    pub(super) fn finish_drift<G>(
        &mut self,
        bodies: &[BodyOf<G>],
        drift_dt: f64,
        paths: &[r::dynamics::ccd::ccd_solver::Drift],
    ) {
        if let Some(s) = self.sample() {
            s.drift_dt = drift_dt;
            for (i, (&start, b)) in s.before.iter().zip(bodies).enumerate() {
                s.solved.push(Motion {
                    linear: b.linear,
                    angular: b.angular,
                    sleeping: b.sleeping,
                    ..start
                });
                if drift_dt > 0. {
                    s.path.push(Motion {
                        linear: (b.center() - start.center) / drift_dt,
                        // 极短段的姿态差会丢失转动，解后角速也可能与实际漂移不同。
                        angular: vec3(paths[i].angular),
                        ..start
                    });
                }
                s.balanced.push(b.sleeping);
            }
            s.after = s.solved.clone();
        }
    }

    pub(super) fn convergence(&mut self, values: SolveDiagnostic) {
        if let Self::Convergence(log) = self {
            log.push(values);
        }
    }
}

impl BroadPhase {
    pub fn step_with_audit(
        &mut self,
        bodies: &mut [BodyOf<impl BodyGeometry>],
        dt: f64,
    ) -> Result<StepAudit, String> {
        // 全规定体不生成审计子步，但末态校验前同样会发布运动。
        let prescribed = bodies
            .iter()
            .all(|b| b.prescribed)
            .then(|| Motion::snapshot(bodies));
        let mut audit = StepAudit::default();
        let result = self.with_solver(|solver, broad| {
            solver.step_tracking(broad, bodies, dt, &mut Report::Audit(&mut audit))
        });
        if let Err(error) = result {
            let original = audit
                .substeps
                .first()
                .map(|s| &s.incoming)
                .or(prescribed.as_ref());
            if let Some(original) = original {
                for (b, m) in bodies.iter_mut().zip(original) {
                    b.pose = m.pose;
                    b.linear = m.linear;
                    b.angular = m.angular;
                    b.sleeping = m.sleeping;
                }
            }
            return Err(error);
        }
        Ok(audit)
    }
}

#[cfg(test)]
mod drift_rotation_tests {
    use super::{Motion, Pose, Report, StepAudit, r};
    use crate::broad_phase::BroadPhase;
    use crate::solver::kernel::pipeline::toi::{Clock, Phase, SolvedPass};
    use crate::solver::simulation::{pose, quat, vector};
    use crate::{Body, Collider, DT, Mass};
    use glam::{DQuat, DVec3};

    const H: f64 = DT / 4.;
    const MIN_DT: f64 = f64::from_bits(1);

    fn shape_56() -> DQuat {
        DQuat::from_xyzw(
            0.06524311631790558,
            0.09528416647502683,
            0.1827158855975896,
            0.9763601633324539,
        )
    }

    fn angular_error(path: &Motion, next: DQuat, dt: f64) -> f64 {
        assert!(dt > 0. && path.angular.is_finite());
        let end = DQuat::from_scaled_axis(path.angular * dt) * path.pose.rotation;
        let delta = next * end.conjugate();
        let error = 2. * delta.xyz().length().atan2(delta.w.abs());
        assert!(
            error <= 1e-10,
            "path={path:?} next={next:?} dt={dt:e} error={error:e}"
        );
        error
    }

    fn pose_estimate(first: DQuat, last: DQuat, dt: f64) -> DVec3 {
        let delta = last * first.conjugate();
        let axis = delta.xyz() * delta.w.signum();
        let sin = axis.length();
        let scale = if sin == 0. {
            2.
        } else {
            2. * sin.atan2(delta.w.abs()) / sin
        };
        axis * (scale / dt)
    }

    fn body(id: u64, rotation: DQuat) -> Body {
        let h = DVec3::splat(0.5);
        Body {
            id,
            pose: Pose {
                rotation,
                ..Pose::IDENTITY
            },
            mass: Mass::cuboid(-h, h, 1.),
            colliders: [Collider::cuboid(-h, h)].into(),
            linear: DVec3::ZERO,
            angular: DVec3::ZERO,
            sleeping: false,
            prescribed: false,
            gravity: DVec3::ZERO,
        }
    }

    #[test]
    fn two_smallest_positive_drifts_keep_their_distinct_nonzero_rotation() {
        let mut w = r::State::default();
        let h = w
            .bodies
            .insert(r::RigidBodyBuilder::dynamic().binding(2, 0));
        let mut b = body(2, shape_56());
        let rb = w.bodies.index_mut_internal(h);
        rb.set_position(pose(b.pose), true);
        let kick = DVec3::new(-0.067, -0.152, 1e-16);
        let impact = DVec3::new(
            -0.06727603365263463,
            -0.1525311383340027,
            1.2394936033943222e-16,
        );
        rb.ccd_vels.angvel = vector(kick);
        b.angular = DVec3::new(
            -0.06725525242799231,
            -0.15248402224111532,
            1.057025790603335e-16,
        );
        rb.vels.angvel = vector(b.angular);
        let mut clock = Clock::default();
        clock.begin(&w, &[h], 0., H);
        let mut pass = SolvedPass::new(Phase::Kick, clock.window(H));
        let mut log = StepAudit::default();
        let mut report = Report::Audit(&mut log);
        for (i, external) in [H, 0.].into_iter().enumerate() {
            report.begin(clock.time, external, std::slice::from_ref(&b));
            if i == 1 {
                pass.begin(Phase::Impact, clock.window(0.));
                pass.affected.push(h);
                let rb = w.bodies.index_mut_internal(h);
                rb.ccd_vels.angvel = vector(impact);
                rb.vels.angvel = vector(impact);
                b.angular = impact;
            }
            clock.adopt(&w, &pass);
            clock.time += MIN_DT;
            b.pose.rotation = quat(clock.paths()[0].at(clock.time).rotation);
            assert_eq!(b.pose.rotation, shape_56());
            report.finish_drift(std::slice::from_ref(&b), MIN_DT, clock.paths());
        }
        assert_eq!(clock.time, f64::from_bits(2));
        assert_eq!(log.substeps.len(), 2);
        for (i, expected) in [kick, impact].into_iter().enumerate() {
            let s = &log.substeps[i];
            assert_eq!((s.time, s.drift_dt), (i as f64 * MIN_DT, MIN_DT));
            assert_eq!(s.path[0].angular, expected);
            assert_eq!(s.path[0].pose, s.before[0].pose);
            assert_eq!(DQuat::from_scaled_axis(expected * MIN_DT), DQuat::IDENTITY);
            angular_error(&s.path[0], b.pose.rotation, MIN_DT);
        }
        assert_ne!(log.substeps[0].solved[0].angular, kick);
    }

    #[test]
    fn normalization_roundoff_cannot_replace_the_committed_angular_velocity() {
        let mut q = shape_56();
        q.w += 16. * f64::EPSILON;
        assert!(q.is_normalized());
        assert_ne!(q.length_squared(), 1.);
        let mut w = r::State::default();
        let h = w
            .bodies
            .insert(r::RigidBodyBuilder::dynamic().binding(2, 0));
        let mut b = body(2, q);
        let rb = w.bodies.index_mut_internal(h);
        rb.set_position(pose(b.pose), true);
        let speed = DVec3::new(2., -4., 1.);
        rb.ccd_vels.angvel = vector(speed);
        let mut clock = Clock::default();
        clock.begin(&w, &[h], 0., H);
        clock.adopt(&w, &SolvedPass::new(Phase::Kick, clock.window(H)));
        let mut log = StepAudit::default();
        let mut report = Report::Audit(&mut log);
        report.begin(0., H, std::slice::from_ref(&b));
        b.pose.rotation = quat(clock.paths()[0].at(MIN_DT).rotation);
        assert_ne!(b.pose.rotation, q);
        report.finish_drift(std::slice::from_ref(&b), MIN_DT, clock.paths());
        let path = log.substeps[0].path[0];
        assert_eq!(path.pose.rotation, q);
        assert_eq!(path.angular, speed);
        angular_error(&path, b.pose.rotation, MIN_DT);
    }

    #[test]
    fn paths_use_clock_order_and_reanchor_only_the_impact_closure() {
        use r::RigidBodyType::{Dynamic, Fixed, KinematicVelocityBased};
        let mut w = r::State::default();
        let mut order = Vec::new();
        let mut bodies = Vec::new();
        for (slot, ty) in [Dynamic, Fixed, KinematicVelocityBased, Dynamic, Dynamic]
            .into_iter()
            .enumerate()
            .rev()
        {
            let mut b = body(10 + slot as u64, DQuat::IDENTITY);
            let h = w
                .bodies
                .insert(r::RigidBodyBuilder::new(ty).binding(b.id, slot));
            let rb = w.bodies.index_mut_internal(h);
            b.prescribed = ty != Dynamic;
            rb.ccd_vels.angvel = vector((slot + 1) as f64 * DVec3::X);
            if ty == KinematicVelocityBased {
                rb.vels.angvel = vector(DVec3::Z);
                b.angular = DVec3::Z;
            }
            if slot == 3 {
                rb.sleep();
                b.sleeping = true;
            }
            order.push(h);
            bodies.push(b);
        }
        order.reverse();
        bodies.reverse();
        let mut clock = Clock::default();
        clock.begin(&w, &order, 0., H);
        let mut pass = SolvedPass::new(Phase::Kick, clock.window(H));
        clock.adopt(&w, &pass);
        pass.begin(Phase::Impact, clock.window(0.));
        pass.affected.push(order[0]);
        w.bodies.index_mut_internal(order[0]).ccd_vels.angvel = vector(DVec3::Y);
        w.bodies.index_mut_internal(order[4]).ccd_vels.angvel = vector(-DVec3::Y);
        clock.adopt(&w, &pass);
        for dt in [MIN_DT, f64::MIN_POSITIVE.next_down(), f64::MIN_POSITIVE, H] {
            let mut log = StepAudit::default();
            let mut report = Report::Audit(&mut log);
            report.begin(0., 0., &bodies);
            let mut end = bodies.clone();
            for (b, anchor) in end.iter_mut().zip(clock.paths()) {
                b.pose.rotation = quat(anchor.at(dt).rotation);
            }
            report.finish_drift(&end, dt, clock.paths());
            let path = &log.substeps[0].path;
            assert_eq!(path.len(), 5);
            for (i, expected) in [DVec3::Y, DVec3::ZERO, DVec3::Z, DVec3::ZERO, 5. * DVec3::X]
                .into_iter()
                .enumerate()
            {
                assert_eq!((path[i].id, path[i].angular), (bodies[i].id, expected));
                angular_error(&path[i], end[i].pose.rotation, dt);
            }
        }
    }

    #[test]
    fn a_finite_pose_estimate_can_still_be_wrong_on_either_side_of_min_normal() {
        let mut w = r::State::default();
        let h = w
            .bodies
            .insert(r::RigidBodyBuilder::dynamic().binding(2, 0));
        let b = body(2, shape_56());
        let rb = w.bodies.index_mut_internal(h);
        rb.set_position(pose(b.pose), true);
        let speed = DVec3::new(
            -0.06727603365263463,
            -0.1525311383340027,
            1.2394936033943222e-16,
        );
        rb.ccd_vels.angvel = vector(speed);
        let mut clock = Clock::default();
        clock.begin(&w, &[h], 0., H);
        clock.adopt(&w, &SolvedPass::new(Phase::Kick, clock.window(H)));
        for dt in [
            f64::MIN_POSITIVE.next_down(),
            f64::MIN_POSITIVE,
            f64::MIN_POSITIVE.next_up(),
        ] {
            let mut log = StepAudit::default();
            let mut report = Report::Audit(&mut log);
            report.begin(0., H, std::slice::from_ref(&b));
            let end = quat(clock.paths()[0].at(dt).rotation);
            assert_eq!(end, b.pose.rotation);
            report.finish_drift(std::slice::from_ref(&b), dt, clock.paths());
            let path = &log.substeps[0].path[0];
            let old = pose_estimate(b.pose.rotation, end, dt);
            assert!(old.is_finite() && old.y > 0. && speed.y < 0.);
            assert_eq!(path.angular, speed);
            let error = angular_error(path, end, dt);
            eprintln!(
                "dt={dt:e} pose_estimate={old:?} actual={:?} remaining={error:e}",
                path.angular
            );
        }
    }

    #[test]
    fn zero_duration_has_no_path_and_a_regular_drift_matches_the_rotation() {
        let mut w = r::State::default();
        let h = w
            .bodies
            .insert(r::RigidBodyBuilder::dynamic().binding(2, 0));
        let mut b = body(2, shape_56());
        let rb = w.bodies.index_mut_internal(h);
        rb.set_position(pose(b.pose), true);
        rb.ccd_vels.angvel = vector(DVec3::new(0.25, -0.75, 0.5));
        let mut clock = Clock::default();
        clock.begin(&w, &[h], 0., H);
        clock.adopt(&w, &SolvedPass::new(Phase::Kick, clock.window(H)));
        let mut log = StepAudit::default();
        let mut report = Report::Audit(&mut log);
        report.begin(0., H, std::slice::from_ref(&b));
        b.pose.rotation = quat(clock.paths()[0].at(H).rotation);
        report.finish_drift(std::slice::from_ref(&b), H, clock.paths());
        report.begin(H, 0., std::slice::from_ref(&b));
        report.finish_drift(std::slice::from_ref(&b), 0., &[]);
        assert!(log.substeps[1].path.is_empty());
        let path = &log.substeps[0].path[0];
        let recovered = pose_estimate(shape_56(), b.pose.rotation, H);
        assert_eq!(path.angular, DVec3::new(0.25, -0.75, 0.5));
        let error = angular_error(path, b.pose.rotation, H);
        let difference = path.angular.distance(recovered);
        assert!(difference * H <= 1e-10);
        eprintln!("h={H:e} speed_difference={difference:e} remaining={error:e}");
    }

    #[test]
    fn a_remote_impact_preserves_the_limited_spin_and_the_physical_momentum() {
        let mut moving = body(1, DQuat::IDENTITY);
        moving.pose.translation = -(1. + 1. / 32.) * DVec3::X;
        moving.linear = 15. * DVec3::X;
        let mut wall = body(2, DQuat::IDENTITY);
        wall.prescribed = true;
        let limit = std::f64::consts::FRAC_PI_4 / H;
        let spin = 2. * limit * DVec3::Z;
        let mut rotor = body(3, shape_56());
        rotor.pose.translation = 20. * DVec3::Y;
        rotor.angular = spin;
        for reverse in [false, true] {
            let mut bodies = [moving.clone(), wall.clone(), rotor.clone()];
            if reverse {
                bodies.reverse();
            }
            let mut plain = bodies.clone();
            BroadPhase::default().step(&mut plain, DT).unwrap();
            let log = BroadPhase::default()
                .step_with_audit(&mut bodies, DT)
                .unwrap();
            assert_eq!(Motion::snapshot(&bodies), Motion::snapshot(&plain));
            let idx = bodies.iter().position(|b| b.id == 3).unwrap();
            let mut collision = false;
            let mut peak_error = 0.0_f64;
            let mut peak_difference = 0.0_f64;
            for pair in log.substeps.windows(2) {
                let (s, next) = (&pair[0], &pair[1]);
                assert_eq!(next.time - s.time, s.drift_dt);
                assert!(s.rows.iter().all(|r| r.net.first != 3 && r.net.second != 3));
                if s.external_dt == 0. && s.rows.iter().any(|r| r.net.normal_impulse > 0.) {
                    collision = true;
                    assert!((s.time - H / 2.).abs() <= 1e-13);
                    assert_eq!(s.path[idx].angular, log.substeps[0].path[idx].angular);
                }
                assert!(s.solved[idx].angular.distance(spin) * H <= 1e-10);
                assert!(s.path[idx].angular.distance(limit * DVec3::Z) * H <= 1e-10);
                for (path, incoming) in s.path.iter().zip(&next.incoming) {
                    let q = incoming.pose.rotation;
                    let error = angular_error(path, q, s.drift_dt);
                    let old = pose_estimate(path.pose.rotation, q, s.drift_dt);
                    let difference = old.distance(path.angular);
                    assert!(difference * s.drift_dt <= 1e-10);
                    peak_difference = peak_difference.max(difference);
                    peak_error = peak_error.max(error);
                }
            }
            assert!(collision);
            assert!(log.substeps.last().unwrap().path.is_empty());
            eprintln!(
                "reverse={reverse} phases={} peak_dw={peak_difference:e} peak_rad={peak_error:e}",
                log.substeps.len()
            );
        }
    }
}

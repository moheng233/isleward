use super::{
    BodyGeometry, BodyOf, BroadPhase, ContactDiagnostic, DVec3, Pose, Report, SolveDiagnostic,
    kernel as r,
    simulation::{slot, vec3},
};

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
pub struct Substep {
    pub time: f64,
    pub external_dt: f64,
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
            free.gyroscopic_angular = vec3(angular) - s.incoming[i].angular;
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

    pub(super) fn finish<G>(&mut self, bodies: &[BodyOf<G>]) {
        if let Some(s) = self.sample() {
            for (&start, b) in s.before.iter().zip(bodies) {
                s.solved.push(Motion {
                    linear: b.linear,
                    angular: b.angular,
                    sleeping: b.sleeping,
                    ..start
                });
                if s.external_dt > 0. {
                    let delta = b.pose.rotation * start.pose.rotation.conjugate();
                    // glam 的 to_scaled_axis 会丢弃小于 1e-8 的向量部。
                    let axis = delta.xyz() * delta.w.signum();
                    let sin = axis.length();
                    let angle_scale = if sin == 0. {
                        2.
                    } else {
                        2. * sin.atan2(delta.w.abs()) / sin
                    };
                    s.path.push(Motion {
                        linear: (b.center() - start.center) / s.external_dt,
                        angular: axis * (angle_scale / s.external_dt),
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

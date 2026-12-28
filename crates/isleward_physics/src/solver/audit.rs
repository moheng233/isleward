use super::{Body, BroadPhase, ContactDiagnostic, DVec3, Pose, Report, SolveDiagnostic};

#[cfg(feature = "bench-narrow")]
pub fn sweep_limit(bodies: &[Body], pairs: &[crate::broad_phase::Pair], horizon: f64) -> f64 {
    pairs.iter().fold(horizon, |limit, p| {
        let (a, b) = (&bodies[p.a], &bodies[p.b]);
        limit.min(super::simulation::safe_interval(
            a,
            &a.colliders[p.ca],
            b,
            &b.colliders[p.cb],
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
    pub(super) fn snapshot(bodies: &[Body]) -> Vec<Self> {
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

#[derive(Debug, Clone, Default)]
pub struct Substep {
    pub time: f64,
    pub external_dt: f64,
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
    pub(super) fn begin(&mut self, time: f64, external_dt: f64, bodies: &[Body]) {
        if let Self::Audit(log) = self {
            let mut before = Motion::snapshot(bodies);
            // 对账采用子步起点的力臂，把 Rapier 在迭代中分摊的外力合成一个自由速度增量。
            for (m, b) in before.iter_mut().zip(bodies) {
                if !b.prescribed && !b.sleeping {
                    m.linear += b.gravity * external_dt;
                }
            }
            log.substeps.push(Substep {
                time,
                external_dt,
                before,
                ..Default::default()
            });
        }
    }

    pub(super) fn sample(&mut self) -> Option<&mut Substep> {
        match self {
            Self::Audit(log) => log.substeps.last_mut(),
            _ => None,
        }
    }

    pub(super) fn finish(&mut self, bodies: &[Body]) {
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
    pub fn step_with_audit(&mut self, bodies: &mut [Body], dt: f64) -> Result<StepAudit, String> {
        let mut audit = StepAudit::default();
        self.with_solver(|solver, broad| {
            solver.step_tracking(broad, bodies, dt, &mut Report::Audit(&mut audit))
        })?;
        Ok(audit)
    }
}

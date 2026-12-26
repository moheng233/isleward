use super::{Body, BroadPhase, Constraint, ContactDiagnostic, DVec3, Pose, Report, advance};

#[cfg(feature = "bench-narrow")]
pub fn sweep_limit(bodies: &[Body], pairs: &[super::Pair], horizon: f64) -> f64 {
    pairs.iter().fold(horizon, |limit, p| {
        let (a, b) = (&bodies[p.a], &bodies[p.b]);
        // 每一对都扫完整时窗，不能用先前对的到期时刻截短后续工作。
        let safe = super::safe_interval(a, &a.colliders[p.ca], b, &b.colliders[p.cb], horizon);
        assert!(safe.is_finite() && safe > 0.);
        limit.min(safe)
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
    pub fit_from: Vec<Motion>,
    pub pose_trials: Vec<PoseTrial>,
    pub before: Vec<Motion>,
    pub attempts: Vec<Attempt>,
    pub rows: Vec<ContactRow>,
    pub solved: Vec<Motion>,
    pub after: Vec<Motion>,
    pub sweep_limit: Option<[u64; 2]>,
    pub sweep_pairs: Vec<[(u64, usize); 2]>,
}

impl Substep {
    pub(super) fn seeded(&mut self, contacts: &[Constraint], bodies: &[Body]) {
        self.rows = contacts
            .iter()
            .map(|c| {
                let p = c.pair;
                ContactRow {
                    leaves: [p.ca, p.cb],
                    centers: [bodies[p.a].center(), bodies[p.b].center()],
                    seed_normal: c.j,
                    seed_friction: c.friction,
                    net: c.diagnostic(bodies, self.time),
                }
            })
            .collect();
    }

    pub(super) fn finish_solve(&mut self, contacts: &[Constraint], bodies: &[Body]) {
        self.solved = Motion::snapshot(bodies);
        assert_eq!(self.rows.len(), contacts.len());
        for (row, c) in self.rows.iter_mut().zip(contacts) {
            row.net = c.diagnostic(bodies, self.time);
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct StepAudit {
    pub external: Vec<(u64, DVec3)>,
    pub substeps: Vec<Substep>,
}

impl BroadPhase {
    pub fn step_with_audit(&mut self, bodies: &mut [Body], dt: f64) -> Result<StepAudit, String> {
        let mut audit = StepAudit::default();
        advance(self, bodies, dt, Report::Audit(&mut audit))?;
        Ok(audit)
    }
}

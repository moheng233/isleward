#[cfg(test)]
use crate::Body;
use crate::{BodyGeometry, BodyOf, Collider, Pose, broad_phase::BroadPhase};
use glam::DVec3;

pub mod articulation;
pub mod audit;
mod kernel;
pub mod revolute;
mod simulation;
pub mod small_steps;
#[cfg(test)]
mod tests;

pub(crate) use simulation::leaf;
#[cfg(test)]
pub(crate) use simulation::pose;
use small_steps::SmallSteps;

const FRICTION: f64 = 0.65;
const STATIC_FRICTION: f64 = 0.75;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactDiagnostic {
    pub first: u64,
    pub second: u64,
    pub time: f64,
    pub point: DVec3,
    pub normal: DVec3,
    pub penetration: f64,
    pub normal_impulse: f64,
    pub friction_impulse: DVec3,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactSample {
    pub first: u64,
    pub second: u64,
    pub time: f64,
    pub point: DVec3,
    pub normal: DVec3,
    pub penetration: f64,
    pub normal_impulse: f64,
    pub friction_impulse: DVec3,
    pub supporting: bool,
}

#[derive(Default)]
pub struct ContactStep {
    pub events: Vec<ContactSample>,
    pub final_contacts: Vec<ContactSample>,
    pub truncated: bool,
}

const CONTACT_DEBUG_LIMIT: usize = 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolveStop {
    FixedBudget,
    RepeatedState { skipped: usize },
    Delta,
    IterationLimit,
    Unobserved,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolvePhase {
    Biased,
    Stabilization,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolvePass {
    Kick,
    Impact,
    #[cfg(test)]
    Untimed,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolveDiagnostic {
    pub time: f64,
    pub pass: SolvePass,
    pub constraints: usize,
    pub warm_rows: usize,
    pub iterations: usize,
    pub stabilization_iterations: usize,
    pub stop: SolveStop,
    pub stopped_by_delta: bool,
    pub last_delta_mps: f64,
    pub max_normal_error_mps: f64,
}

impl SolveDiagnostic {
    pub fn last_phase(&self) -> Option<SolvePhase> {
        if self.stop == SolveStop::Unobserved {
            return None;
        }
        if self.stabilization_iterations != 0 {
            return Some(SolvePhase::Stabilization);
        }
        (self.iterations != 0).then_some(SolvePhase::Biased)
    }
}

enum Report<'a> {
    Off,
    Audit(&'a mut audit::StepAudit),
    Convergence(&'a mut Vec<SolveDiagnostic>),
}

pub fn overlaps(a: Pose, ca: &Collider, b: Pose, cb: &Collider) -> bool {
    simulation::overlaps(a, ca, b, cb)
}

fn valid_dynamic_mass(mass: crate::Mass) -> bool {
    let i = mass.inertia;
    let scale = i.x_axis.x.max(i.y_axis.y).max(i.z_axis.z);
    mass.kg.is_finite()
        && mass.kg > 0.
        && mass.kg.recip().is_finite()
        && mass.center.is_finite()
        && i.is_finite()
        && i.abs_diff_eq(i.transpose(), 64. * f64::EPSILON * scale)
        && i.x_axis.x > 0.
        && i.x_axis.cross(i.y_axis).z > 0.
        && i.determinant() > 0.
        && i.determinant().is_finite()
        && i.inverse().is_finite()
}

fn validate_step<G>(bodies: &[BodyOf<G>], dt: f64) -> Result<(), String> {
    if !dt.is_finite() || dt < 0. {
        return Err("invalid physics step duration".into());
    }
    for b in bodies.iter() {
        if !b.linear.is_finite()
            || !b.angular.is_finite()
            || !b.gravity.is_finite()
            || !b.pose.translation.is_finite()
            || !b.pose.rotation.is_normalized()
            || !b.center().is_finite()
            || (b.prescribed
                && (b.angular != DVec3::ZERO || !b.mass.kg.is_finite() || b.mass.kg < 0.))
            || (!b.prescribed
                && (!valid_dynamic_mass(b.mass) || !(b.mass.kg * b.gravity).is_finite()))
        {
            return Err(format!("invalid rigid body {}", b.id));
        }
    }
    Ok(())
}

pub fn step_with_diagnostics(
    bodies: &mut [BodyOf<impl BodyGeometry>],
    dt: f64,
) -> Result<Vec<ContactDiagnostic>, String> {
    BroadPhase::default().step_with_diagnostics(bodies, dt)
}

pub fn step(bodies: &mut [BodyOf<impl BodyGeometry>], dt: f64) -> Result<(), String> {
    BroadPhase::default().step(bodies, dt)
}

impl BroadPhase {
    fn with_solver<T>(&mut self, run: impl FnOnce(&mut SmallSteps, &mut Self) -> T) -> T {
        let mut solver = self.solver.take().unwrap_or_default();
        let result = run(&mut solver, self);
        self.solver = Some(solver);
        result
    }

    pub fn keep_awake(&mut self, id: u64) {
        self.solver
            .get_or_insert_with(Default::default)
            .keep_awake(id);
    }

    pub fn step(
        &mut self,
        bodies: &mut [BodyOf<impl BodyGeometry>],
        dt: f64,
    ) -> Result<(), String> {
        self.with_solver(|solver, broad| solver.step(broad, bodies, dt))
    }

    pub fn step_with_diagnostics(
        &mut self,
        bodies: &mut [BodyOf<impl BodyGeometry>],
        dt: f64,
    ) -> Result<Vec<ContactDiagnostic>, String> {
        self.with_solver(|solver, broad| {
            solver.step(broad, bodies, dt)?;
            Ok(solver.impulses().to_vec())
        })
    }

    pub fn step_with_contact_debug(
        &mut self,
        bodies: &mut [BodyOf<impl BodyGeometry>],
        dt: f64,
    ) -> Result<ContactStep, String> {
        self.with_solver(|solver, broad| {
            solver.step(broad, bodies, dt)?;
            Ok(solver.contact_frame(broad, bodies, dt))
        })
    }

    pub fn step_with_convergence(
        &mut self,
        bodies: &mut [BodyOf<impl BodyGeometry>],
        dt: f64,
    ) -> Result<Vec<SolveDiagnostic>, String> {
        let mut report = Vec::new();
        self.with_solver(|solver, broad| {
            solver.step_tracking(broad, bodies, dt, &mut Report::Convergence(&mut report))
        })?;
        Ok(report)
    }
}

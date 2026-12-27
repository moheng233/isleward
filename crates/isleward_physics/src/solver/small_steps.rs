use super::{
    Body, BroadPhase, ContactDiagnostic, ContactStep, DVec3, Report,
    rapier::{JointDriver, Simulation},
};
use crate::precision::RIGID_CONTACT_M;

#[derive(Clone, Copy, Debug)]
pub struct SmallStepConfig {
    pub substeps: usize,
    pub iterations: usize,
    pub warm_start: bool,
    pub prediction_m: f64,
    pub retention_m: f64,
    pub contact_arc_m: f64,
}

impl Default for SmallStepConfig {
    fn default() -> Self {
        Self {
            substeps: 4,
            iterations: 12,
            warm_start: true,
            prediction_m: 0.015,
            retention_m: 0.002,
            contact_arc_m: 0.0005,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SmallStepStats {
    pub reused_balance: bool,
    pub contacts: usize,
    pub solves: usize,
    pub warm_rows: usize,
    pub cached_rows: usize,
    pub impacts: usize,
    pub boundaries: usize,
    pub active_body_steps: usize,
    pub repeat_boundaries: usize,
    pub deferred: usize,
    pub sweeps: usize,
    pub refined_groups: usize,
    pub residual_groups: usize,
    pub max_penetration_m: f64,
    pub max_normal_error_mps: f64,
}

pub struct SmallSteps {
    config: SmallStepConfig,
    simulation: Simulation,
}

impl Default for SmallSteps {
    fn default() -> Self {
        Self::new(SmallStepConfig::default()).expect("valid default solver parameters")
    }
}

impl SmallSteps {
    pub fn new(config: SmallStepConfig) -> Result<Self, String> {
        if config.substeps == 0
            || config.iterations == 0
            || !config.prediction_m.is_finite()
            || !(RIGID_CONTACT_M..=config.prediction_m).contains(&config.retention_m)
            || !(RIGID_CONTACT_M..=config.retention_m).contains(&config.contact_arc_m)
        {
            return Err("invalid small step configuration".into());
        }
        Ok(Self {
            config,
            simulation: Simulation::new(config),
        })
    }

    pub fn reset(&mut self) {
        self.simulation = Simulation::new(self.config);
    }

    pub fn substeps(&self) -> usize {
        self.config.substeps
    }

    pub(super) fn is_current_geometry(&self, b: &Body) -> bool {
        self.simulation.is_current_geometry(b)
    }

    pub fn keep_awake(&mut self, id: u64) {
        self.simulation.keep_awake(id);
    }

    pub fn stats(&self) -> SmallStepStats {
        self.simulation.stats()
    }

    pub fn impulses(&self) -> &[ContactDiagnostic] {
        self.simulation.impulses()
    }

    pub fn translate_impulses(&mut self, delta: DVec3) {
        self.simulation.translate_impulses(delta);
    }

    pub fn contact_frame(&self, _: &mut BroadPhase, _: &[Body], dt: f64) -> ContactStep {
        self.simulation.frame(dt)
    }

    pub fn step(
        &mut self,
        broad: &mut BroadPhase,
        bodies: &mut [Body],
        dt: f64,
    ) -> Result<(), String> {
        self.step_tracking(broad, bodies, dt, &mut Report::Off)
    }

    pub(super) fn step_tracking(
        &mut self,
        broad: &mut BroadPhase,
        bodies: &mut [Body],
        dt: f64,
        report: &mut Report<'_>,
    ) -> Result<(), String> {
        broad.step_stats = Default::default();
        broad.islands = Default::default();
        self.run(bodies, dt, &mut (), report)?;
        self.sync_broad(broad, bodies);
        Ok(())
    }

    pub(super) fn sync_broad(&self, broad: &mut BroadPhase, bodies: &[Body]) {
        let stats = self.stats();
        // 一次 world.step 做一轮接触检测和运动预测；只有需要截断时才进入硬 CCD。
        broad.step_stats.contact_queries = stats.boundaries;
        broad.step_stats.sweep_queries = stats.boundaries;
        broad.islands.local_body_steps = stats.active_body_steps;
        broad.sync(bodies, 0.);
    }

    pub(super) fn step_jointed(
        &mut self,
        bodies: &mut [Body],
        dt: f64,
        joints: &mut impl JointDriver,
    ) -> Result<(), String> {
        self.run(bodies, dt, joints, &mut Report::Off)
    }

    fn run(
        &mut self,
        bodies: &mut [Body],
        dt: f64,
        joints: &mut impl JointDriver,
        report: &mut Report<'_>,
    ) -> Result<(), String> {
        if let Err(error) = self.simulation.advance(bodies, dt, joints, report) {
            self.reset();
            return Err(error);
        }
        Ok(())
    }
}

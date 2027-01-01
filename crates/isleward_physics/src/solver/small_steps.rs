use super::{
    BroadPhase, ContactDiagnostic, ContactStep, DVec3, Report,
    simulation::{JointDriver, Simulation},
};
use crate::{BodyGeometry, BodyOf, precision::RIGID_CONTACT_M};
use bootstarp_tasks::{TaskError, TaskLimits, WORKER_STACK_BYTES, WorkerScope};
use rayon::{ThreadPool, ThreadPoolBuilder};
use std::{sync::LazyLock, thread};

#[cfg(test)]
mod atomic_tests;

static STANDALONE_POOL: LazyLock<Result<ThreadPool, String>> = LazyLock::new(|| {
    let available = thread::available_parallelism().map_or(1, usize::from);
    physics_pool("standalone", TaskLimits::default().workers.min(available))
});

// 宿主满载时不再并行抢占 CPU，也不隐式启动全局 Rayon 池。
static FALLBACK_POOL: LazyLock<Result<ThreadPool, String>> =
    LazyLock::new(|| physics_pool("fallback", 1));

fn physics_pool(name: &'static str, workers: usize) -> Result<ThreadPool, String> {
    ThreadPoolBuilder::new()
        .num_threads(workers)
        .stack_size(WORKER_STACK_BYTES)
        .thread_name(move |i| format!("physics-{name}-{i}"))
        .build()
        .map_err(|error| format!("physics thread pool: {error}"))
}

#[derive(Clone, Copy, Debug)]
pub struct SmallStepConfig {
    pub substeps: usize,
    pub iterations: usize,
    pub warm_start: bool,
    pub prediction_m: f64,
    pub retention_m: f64,
    pub contact_arc_m: f64,
    pub recovery_per_tick: f64,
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
            recovery_per_tick: 0.25,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PassStats {
    pub passes: usize,
    pub projected_passes: usize,
    pub repeated_passes: usize,
    pub skipped_iterations: usize,
    pub reused_contact_chunks: usize,
    #[cfg(feature = "adaptive-merge")]
    pub merged_bodies: usize,
    pub body_steps: usize,
    pub contact_rows: usize,
    pub max_normal_error_mps: f64,
    #[cfg(feature = "bench-narrow")]
    pub solve_time: std::time::Duration,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SmallStepStats {
    pub kicks: PassStats,
    pub initial_impacts: PassStats,
    pub swept_impacts: PassStats,
    pub sweep_queries: usize,
    pub new_pair_hits: usize,
    pub new_feature_hits: usize,
    pub repeated_feature_hits: usize,
    #[cfg(feature = "bench-narrow")]
    pub sweep_time: std::time::Duration,
    pub pool_threads: usize,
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

#[derive(Clone, Copy, Debug)]
pub struct LoadContact {
    pub other: u64,
    pub point: DVec3,
    pub normal: DVec3,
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
            || !(0.0..1.0).contains(&config.recovery_per_tick)
        {
            return Err("invalid small step configuration".into());
        }
        Ok(Self {
            config,
            simulation: Simulation::new(config),
        })
    }

    pub fn reset(&mut self) {
        let debug = self.simulation.layout.is_some();
        self.simulation = Simulation::new(self.config);
        self.set_layout_debug(debug);
    }

    pub fn set_layout_debug(&mut self, enabled: bool) {
        if enabled {
            self.simulation.layout.get_or_insert_with(Box::default);
        } else {
            self.simulation.layout = None;
        }
    }

    pub fn solver_layout(&self) -> Option<&super::layout::SolverLayout<u64>> {
        self.simulation.layout.as_deref()
    }

    pub fn substeps(&self) -> usize {
        self.config.substeps
    }

    pub(super) fn is_current_geometry(&self, b: &BodyOf<impl BodyGeometry>) -> bool {
        self.simulation.is_current_geometry(b)
    }

    pub fn keep_awake(&mut self, id: u64) {
        self.simulation.keep_awake(id);
    }

    pub fn mark_driven(&mut self, id: u64) {
        self.simulation.mark_driven(id);
    }

    pub fn stats(&self) -> SmallStepStats {
        self.simulation.stats()
    }

    pub fn impulses(&self) -> &[ContactDiagnostic] {
        self.simulation.impulses()
    }

    pub fn has_load_contact(
        &self,
        body: &BodyOf<impl BodyGeometry>,
        accept: impl Fn(LoadContact) -> bool,
    ) -> bool {
        if body.sleeping {
            return self.simulation.has_sleeping_load(body, accept);
        }
        self.impulses().iter().any(|c| {
            let (other, normal) = if c.second == body.id {
                (c.first, c.normal)
            } else if c.first == body.id {
                (c.second, -c.normal)
            } else {
                return false;
            };
            c.normal_impulse > 0.
                && accept(LoadContact {
                    other,
                    point: c.point,
                    normal,
                })
        })
    }

    pub fn translate_impulses(&mut self, delta: DVec3) {
        self.simulation.translate_impulses(delta);
    }

    pub fn contact_frame(
        &self,
        _: &mut BroadPhase,
        _: &[BodyOf<impl BodyGeometry>],
        dt: f64,
    ) -> ContactStep {
        self.simulation.frame(dt)
    }

    pub fn step(
        &mut self,
        broad: &mut BroadPhase,
        bodies: &mut [BodyOf<impl BodyGeometry>],
        dt: f64,
    ) -> Result<(), String> {
        self.step_tracking(broad, bodies, dt, &mut Report::Off)
    }

    pub(super) fn step_tracking(
        &mut self,
        broad: &mut BroadPhase,
        bodies: &mut [BodyOf<impl BodyGeometry>],
        dt: f64,
        report: &mut Report<'_>,
    ) -> Result<(), String> {
        self.run(broad, bodies, dt, &mut (), report)?;
        broad.clear_mounts();
        self.sync_broad(broad, bodies);
        Ok(())
    }

    pub(super) fn sync_broad(&self, broad: &mut BroadPhase, bodies: &[BodyOf<impl BodyGeometry>]) {
        let stats = self.stats();
        // 同时刻的冲击与片首共用一个边界，只有非零推进区间计入查询。
        broad.step_stats.contact_queries = stats.boundaries;
        broad.step_stats.sweep_queries = stats.boundaries;
        broad.islands.local_body_steps = stats.active_body_steps;
        broad.sync(bodies, 0.);
    }

    pub(super) fn step_jointed(
        &mut self,
        broad: &mut BroadPhase,
        bodies: &mut [BodyOf<impl BodyGeometry>],
        dt: f64,
        joints: &mut impl JointDriver,
    ) -> Result<(), String> {
        self.run(broad, bodies, dt, joints, &mut Report::Off)
    }

    #[cfg(test)]
    pub(super) fn step_jointed_audit(
        &mut self,
        broad: &mut BroadPhase,
        bodies: &mut [BodyOf<impl BodyGeometry>],
        dt: f64,
        joints: &mut impl JointDriver,
    ) -> Result<super::audit::StepAudit, String> {
        let mut audit = super::audit::StepAudit::default();
        self.run(broad, bodies, dt, joints, &mut Report::Audit(&mut audit))?;
        Ok(audit)
    }

    fn run(
        &mut self,
        broad: &mut BroadPhase,
        bodies: &mut [BodyOf<impl BodyGeometry>],
        dt: f64,
        joints: &mut impl JointDriver,
        report: &mut Report<'_>,
    ) -> Result<(), String> {
        broad.step_stats = Default::default();
        broad.islands = Default::default();
        // 窄相跨批次就会广播并等待所有 worker。每个刚体至多一个碰撞体。
        let max_pairs = bodies.len().saturating_mul(bodies.len().saturating_sub(1)) / 2;
        let scope = if max_pairs > super::kernel::CONTACT_BATCH {
            WorkerScope::All
        } else {
            WorkerScope::Shared
        };
        // 内核继承调用线程的 Rayon 池，整刻只需一次派发，重建世界也不持有旧池。
        let mut advance = || self.simulation.advance(bodies, dt, joints, report);
        let result = match broad
            .executor()
            .map(|pool| pool.try_install_logic(scope, &mut advance))
        {
            Some(Ok(result)) => {
                broad.islands.tasks = 1;
                result
            }
            None => STANDALONE_POOL
                .as_ref()
                .map_err(Clone::clone)?
                .install(advance),
            Some(Err(TaskError::Closed | TaskError::Capacity { .. })) => {
                broad.islands.retries = 1;
                FALLBACK_POOL
                    .as_ref()
                    .map_err(Clone::clone)?
                    .install(advance)
            }
            Some(Err(error)) => Err(format!("physics task: {error:?}")),
        };
        if let Err(error) = result {
            self.reset();
            return Err(error);
        }
        Ok(())
    }
}

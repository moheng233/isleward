use super::{JointDriver, Report, Simulation};
use crate::solver::kernel::pipeline::toi::{Clock, Phase, SolveSelection, SolvedPass};
use crate::{BodyGeometry, BodyOf};

#[cfg(test)]
mod boundaries;
#[cfg(test)]
mod tests;

impl Simulation {
    pub(super) fn advance_timed(
        &mut self,
        bodies: &mut [BodyOf<impl BodyGeometry>],
        h: f64,
        joints: &mut impl JointDriver,
        report: &mut Report<'_>,
        audit_motion: bool,
    ) -> Result<(), String> {
        let mut clock = Clock::default();
        let mut pass = SolvedPass::new(Phase::Kick, clock.window(h));
        for i in 0..self.config.substeps {
            let time = i as f64 * h;
            let end = (i + 1) as f64 * h;
            joints.before_step(&mut self.world, h);
            clock.begin(&self.world, &self.order, time, end);
            let initial = if i == 0 {
                self.pipeline
                    .initial_due(&mut self.world, joints, &mut clock)
            } else {
                None
            };
            let mut at_start = initial.is_some();
            let mut selection = initial.unwrap_or_else(SolveSelection::kick);
            loop {
                let phase = selection.phase;
                let external_dt = if phase == Phase::Kick { h } else { 0. };
                pass.begin(phase, clock.window(external_dt));
                if audit_motion {
                    report.begin(clock.time, external_dt, bodies);
                }
                if phase == Phase::Impact {
                    self.pipeline.wake_due(&mut self.world, &clock.due);
                    joints.before_impact(&self.world, clock.time);
                }
                let start = self.contacts.impulses().len();
                self.contacts.begin(&self.world);
                self.pipeline.step_pass(
                    &mut self.world,
                    joints,
                    &mut clock,
                    &selection,
                    &mut pass,
                )?;
                if audit_motion && phase == Phase::Impact {
                    report.woken(&self.world, &self.order);
                }
                let invalid = self.pipeline.quarantine();
                if !invalid.is_empty() {
                    return Err(format!(
                        "quarantined bodies {:?} or colliders {:?}",
                        invalid.bodies(),
                        invalid.colliders()
                    ));
                }
                self.stats.boundaries += usize::from(pass.window.drift_dt > 0.);
                self.stats.sweeps += usize::from(!clock.due.hits.is_empty());
                self.stats.active_body_steps += match phase {
                    Phase::Kick => self.world.islands.num_active_bodies(),
                    Phase::Impact => pass.affected.len(),
                };
                if audit_motion && phase == Phase::Kick {
                    report.free_motion(
                        pass.window.time,
                        &self.world,
                        &self.pipeline,
                        &self.order,
                        bodies,
                    )?;
                }
                #[cfg(test)]
                if phase == Phase::Kick
                    && let Some(inject) = self.before_collect
                {
                    inject(i, &mut self.world, &mut self.pipeline);
                }
                self.contacts.collect_pass(
                    &self.world,
                    &self.pipeline,
                    &pass,
                    &mut self.stats,
                    report,
                )?;
                joints.after_pass(&self.world, &pass, &self.contacts.impulses()[start..]);
                let reached_end = !at_start && clock.due.hits.is_empty();
                if audit_motion || (i + 1 == self.config.substeps && reached_end) {
                    self.publish(bodies);
                }
                if audit_motion {
                    report.swept(&self.world, &clock.due, pass.window.drift_dt);
                    report.finish_drift(bodies, pass.window.drift_dt, clock.paths());
                }
                if at_start {
                    self.pipeline.refresh_history(&mut self.world, &pass);
                    at_start = false;
                    selection = SolveSelection::kick();
                    continue;
                }
                if reached_end {
                    debug_assert_eq!(clock.time, end);
                    break;
                }
                selection = SolveSelection::impact(&clock.due, &self.world.bodies);
            }
        }
        Ok(())
    }
}

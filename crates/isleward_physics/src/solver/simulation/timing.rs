use super::{JointDriver, Report, Simulation};
use crate::solver::kernel::pipeline::toi::{Clock, Phase, SolveSelection, SolvedPass};
use crate::solver::small_steps::{PassStats, SmallStepStats};
use crate::{BodyGeometry, BodyOf};

#[cfg(test)]
mod boundaries;
#[cfg(test)]
mod tests;

impl SmallStepStats {
    pub(super) fn phase_stats(&mut self, pass: &SolvedPass) -> &mut PassStats {
        match pass.phase {
            Phase::Kick => &mut self.kicks,
            Phase::Impact if pass.arrivals.is_empty() => &mut self.initial_impacts,
            Phase::Impact => &mut self.swept_impacts,
        }
    }

    fn record_work(&mut self, world: &super::r::State, clock: &Clock, pass: &SolvedPass) {
        let bodies = match pass.phase {
            Phase::Kick => world.islands.num_active_bodies(),
            Phase::Impact => pass.affected.len(),
        };
        self.active_body_steps += bodies;
        self.sweep_queries += pass.sweep_queries;
        let work = self.phase_stats(pass);
        work.passes += 1;
        work.projected_passes += usize::from(!pass.projection.is_empty());
        work.repeated_passes += usize::from(pass.skipped_iterations != 0);
        work.skipped_iterations += pass.skipped_iterations;
        work.reused_contact_chunks += pass.reused_contact_chunks;
        #[cfg(feature = "adaptive-merge")]
        {
            work.merged_bodies += pass.merged_bodies;
        }
        work.body_steps += bodies;
        work.contact_rows += pass.rows.len();
        #[cfg(feature = "bench-narrow")]
        {
            work.solve_time += pass.solve_time;
            self.sweep_time += pass.sweep_time;
        }
        // 新旧以刚求过的行表为准，休眠体和其他岛残留的流形不算。
        for hit in &clock.due.hits {
            let [a, b] = hit.colliders;
            let Some(edge) = world.narrow_phase.contact_edge(a, b) else {
                self.new_pair_hits += 1;
                continue;
            };
            let start = pass.rows.partition_point(|r| r.edge < edge as usize);
            if pass.rows.get(start).is_none_or(|r| r.edge != edge as usize) {
                self.new_pair_hits += 1;
                continue;
            }
            let pair = world
                .narrow_phase
                .contact_pair_at(edge)
                .expect("solved edge");
            let [Some(left), Some(right)] =
                [pair.collider1, pair.collider2].map(|c| world.colliders[c].geometry.as_ref())
            else {
                self.new_feature_hits += 1;
                continue;
            };
            let order = if pair.collider1 == a { [0, 1] } else { [1, 0] };
            let repeated = pass.rows[start..]
                .iter()
                .take_while(|r| r.edge == edge as usize)
                .any(|r| {
                    let Some(key) =
                        pair.current_row([left.view(), right.view()], r.ordinal, r.point as usize)
                    else {
                        return false;
                    };
                    key.site.raw == order.map(|i| hit.site.raw[i])
                        && key.site.point.feature == order.map(|i| hit.site.point.feature[i])
                        && key.normals[order[0]].dot(hit.site.point.n_a) >= 1. - 1e-6
                });
            self.repeated_feature_hits += usize::from(repeated);
            self.new_feature_hits += usize::from(!repeated);
        }
    }
}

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
        let mut selection = SolveSelection::kick();
        for i in 0..self.config.substeps {
            let time = i as f64 * h;
            let end = (i + 1) as f64 * h;
            joints.before_step(&mut self.world, h);
            clock.begin(&self.world, &self.order, time, end);
            if i == 0
                && let Some(initial) =
                    self.pipeline
                        .initial_due(&mut self.world, joints, &mut clock)
            {
                selection = initial;
            }
            loop {
                let phase = selection.phase;
                pass.begin(phase, clock.window(h));
                if audit_motion {
                    report.begin(clock.time, pass.window.external_dt, bodies);
                }
                if phase == Phase::Impact {
                    self.pipeline.wake_due(&mut self.world, &clock.due);
                    joints.before_impact(&self.world, clock.time);
                }
                let start = self.contacts.impulses().len();
                self.contacts.begin(&self.world);
                // 局部撞击只包含受影响的约束，不能覆盖最后一次完整布局。
                let capture = phase == Phase::Kick && i + 1 == self.config.substeps;
                if capture {
                    pass.layout = self.layout.take();
                }
                let result = self.pipeline.step_pass(
                    &mut self.world,
                    joints,
                    &mut clock,
                    &selection,
                    &mut pass,
                );
                if capture {
                    self.layout = pass.layout.take();
                }
                result?;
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
                self.stats.record_work(&self.world, &clock, &pass);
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
                if audit_motion {
                    self.publish(bodies);
                    report.swept(&self.world, &clock.due, pass.window.drift_dt);
                    report.finish_drift(bodies, pass.window.drift_dt, clock.paths());
                }
                if !self
                    .pipeline
                    .resume_substep(&mut self.world, &clock, &pass, &mut selection)
                {
                    break;
                }
            }
        }
        if !audit_motion {
            self.publish(bodies);
        }
        Ok(())
    }
}

use super::{Case, Checks};
use isleward_physics::solver::{SolveDiagnostic, SolveStop};
use std::io::{self, Write};

pub(super) const HEADER: &str = concat!(
    "id\tparams\tstatus\tchecks\tcapped\tsolves\tsweeps\tblock_ok\tblock_rejected\twarm",
    "\tresidual_mps\tpenetration_m\tviolations\tfirst\ttransfer_ok\ttransfer_rejected",
    "\titerations\telapsed_us\tfriction_ok\tfriction_rejected",
    "\tconvergence_frames\tfixed_budget\tstopped_by_delta\tunobserved",
    "\tstabilization_iterations\tmax_last_delta_mps",
    "\trepeated_state\tskipped_iterations",
);

#[derive(Default)]
pub(super) struct Convergence {
    frames: usize,
    fixed_budget: usize,
    repeated_state: usize,
    skipped_iterations: usize,
    stopped_by_delta: usize,
    capped: usize,
    unobserved: usize,
    warm: usize,
    iterations: usize,
    stabilization_iterations: usize,
    max_residual: f64,
    delta_samples: usize,
    max_last_delta: f64,
}

impl Convergence {
    fn solves(&self) -> usize {
        self.fixed_budget
            + self.repeated_state
            + self.stopped_by_delta
            + self.capped
            + self.unobserved
    }

    pub(super) fn record(&mut self, solves: &[SolveDiagnostic]) {
        for s in solves {
            assert!(s.last_delta_mps.is_finite() && s.max_normal_error_mps.is_finite());
            assert_eq!(s.stopped_by_delta, s.stop == SolveStop::Delta);
            assert!(s.warm_rows <= s.constraints);
        }
        let expected = self.solves() + solves.len();
        self.frames += 1;
        for s in solves {
            match s.stop {
                SolveStop::FixedBudget => self.fixed_budget += 1,
                SolveStop::RepeatedState { skipped } => {
                    self.repeated_state += 1;
                    self.skipped_iterations += skipped;
                }
                SolveStop::Delta => self.stopped_by_delta += 1,
                SolveStop::IterationLimit => self.capped += 1,
                SolveStop::Unobserved => {
                    self.unobserved += 1;
                    continue;
                }
            }
            self.warm += s.warm_rows;
            self.iterations += s.iterations;
            self.stabilization_iterations += s.stabilization_iterations;
            self.max_residual = self.max_residual.max(s.max_normal_error_mps);
            if s.last_phase().is_some() {
                self.delta_samples += 1;
                self.max_last_delta = self.max_last_delta.max(s.last_delta_mps);
            }
        }
        assert_eq!(self.solves(), expected);
    }
}

impl Checks {
    pub(super) fn write_result(
        &self,
        out: &mut impl Write,
        case: &Case,
        status: &str,
        elapsed: u128,
    ) -> io::Result<()> {
        let s = &self.convergence;
        let solves = s.solves();
        write!(
            out,
            "{}\t{}\t{status}\t{}\t{}\t{solves}\t{}\t{}\t{}\t{}\t{:e}\t{:e}\t{:?}\t{:?}\t{}\t{}\t{}\t{elapsed}\t{}\t{}\t{}\t{}\t{}\t{}\t",
            case.id,
            case.params,
            self.count,
            s.capped,
            self.sweeps,
            self.normal_blocks[1],
            self.normal_blocks[0],
            s.warm,
            s.max_residual,
            self.penetration,
            self.violations,
            self.first.as_ref().or(self.undecided.as_ref()),
            self.transfers[1],
            self.transfers[0],
            s.iterations,
            self.friction[1],
            self.friction[0],
            s.frames,
            s.fixed_budget,
            s.stopped_by_delta,
            s.unobserved,
        )?;
        // 旧数值列保留已观测子集的归约；新增量不把部分观测当作整例统计。
        if solves == 0 || s.unobserved != 0 {
            return writeln!(out, "NA\tNA\t{}\tNA", s.repeated_state);
        }
        if s.delta_samples == solves {
            write!(
                out,
                "{}\t{:e}",
                s.stabilization_iterations, s.max_last_delta
            )?;
        } else {
            write!(out, "{}\tNA", s.stabilization_iterations)?;
        }
        writeln!(out, "\t{}\t{}", s.repeated_state, s.skipped_iterations)
    }
}

#[cfg(test)]
mod tests;

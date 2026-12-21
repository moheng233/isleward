mod target;
mod timing;

use bootstarp_render::{OffscreenDevice, profile};
pub use render_view::ViewTiming;
use std::{
    collections::VecDeque,
    error::Error,
    time::{Duration, Instant},
};
pub use target::{FORMAT, Harness};
use timing::GpuTiming;
pub use timing::GpuTimingReport;

pub type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Throughput,
    Latency,
}

#[derive(Clone, Copy, Debug)]
pub struct Plan {
    warmup: usize,
    frames: usize,
    mode: Mode,
    gpu_timing: bool,
}

impl Plan {
    pub fn new(
        warmup: usize,
        rounds: usize,
        frames_per_round: usize,
        mode: Mode,
        gpu_timing: bool,
    ) -> Result<Self> {
        let frames = rounds
            .checked_mul(frames_per_round)
            .ok_or("frame count overflow")?;
        if warmup == 0 || frames == 0 || warmup.checked_add(frames).is_none() {
            return Err("invalid warmup or sample count".into());
        }
        if gpu_timing && timing::query_count(frames as u64).is_none() {
            return Err("GPU 计时查询槽不足，请减少 --rounds".into());
        }
        Ok(Self {
            warmup,
            frames,
            mode,
            gpu_timing,
        })
    }

    pub fn draws(self) -> usize {
        self.warmup + self.frames
    }

    pub fn max_in_flight(self) -> usize {
        // Overlapping adjacent frames can invalidate the timestamp range.
        if self.gpu_timing || self.mode == Mode::Latency {
            1
        } else {
            2
        }
    }
}

pub trait Workload {
    type Counters;

    fn ready(&mut self) -> Result<()>;
    fn advance(&mut self, frame: usize) -> Result<()>;
    fn submit(
        &mut self,
        output: &wgpu::TextureView,
        timing: ViewTiming<'_>,
    ) -> Result<wgpu::SubmissionIndex>;
    fn verify(&mut self, frame: usize) -> Result<Self::Counters>;
}

pub struct Sample<T> {
    pub interval: Option<Duration>,
    pub throttle: Duration,
    pub logic: Duration,
    pub host: Duration,
    pub completion: Option<Duration>,
    pub counters: T,
}

pub struct Run<T> {
    pub samples: Vec<Sample<T>>,
    pub elapsed: Duration,
    pub gpu: Option<GpuTimingReport>,
}

impl<T> Run<T> {
    pub fn gpu_ns(&self, index: usize) -> Option<u64> {
        self.gpu.as_ref()?.frame_ns.get(index).copied().flatten()
    }
}

impl Harness {
    pub fn run<W: Workload>(
        &self,
        plan: Plan,
        workload: &mut W,
        report: impl FnOnce(&W, &Run<W::Counters>) -> Result<()>,
    ) -> Result<()> {
        let OffscreenDevice {
            device,
            queue,
            adapter_info,
            ..
        } = &self.gpu;
        let clock = plan
            .gpu_timing
            .then(|| GpuTiming::new(device, adapter_info, plan.frames as u64));
        for i in 0..plan.warmup {
            let marker = clock.as_ref().filter(|_| i + 1 == plan.warmup);
            let submission = self.submit(workload, marker, None)?;
            wait(device, submission)?;
            profile::frame();
        }
        workload.ready()?;
        let depth = plan.max_in_flight();
        let mut pending = VecDeque::with_capacity(depth);
        let mut samples = Vec::with_capacity(plan.frames);
        let start = Instant::now();
        let mut previous = None;
        for index in 0..plan.frames {
            let throttle = if pending.len() == depth {
                let at = Instant::now();
                wait(device, pending.pop_front().unwrap())?;
                at.elapsed()
            } else {
                Duration::ZERO
            };
            let begin = Instant::now();
            workload.advance(index)?;
            let render = Instant::now();
            let submission = self.submit(workload, clock.as_ref(), Some(index))?;
            let end = Instant::now();
            let completion = match plan.mode {
                Mode::Throughput => {
                    pending.push_back(submission);
                    None
                }
                Mode::Latency => {
                    wait(device, submission)?;
                    Some(begin.elapsed())
                }
            };
            samples.push(Sample {
                interval: previous.map(|at| end - at),
                throttle,
                logic: render - begin,
                host: end - begin,
                completion,
                counters: workload.verify(index)?,
            });
            previous = Some(end);
            profile::frame();
        }
        if let Some(last) = pending.pop_back() {
            wait(device, last)?;
        }
        let elapsed = start.elapsed();
        let gpu = clock.map(|c| c.finish(device, queue, samples.len()));
        let run = Run {
            samples,
            elapsed,
            gpu,
        };
        report(workload, &run)?;
        if let Some(reason) = run.gpu.and_then(|r| r.failure) {
            return Err(reason.into());
        }
        Ok(())
    }

    pub fn draw_once(&self, workload: &mut impl Workload) -> Result<Duration> {
        let start = Instant::now();
        let submission = self.submit(workload, None, None)?;
        let cpu = start.elapsed();
        wait(&self.gpu.device, submission)?;
        profile::frame();
        Ok(cpu)
    }

    fn submit(
        &self,
        workload: &mut impl Workload,
        clock: Option<&GpuTiming>,
        slot: Option<usize>,
    ) -> Result<wgpu::SubmissionIndex> {
        bootstarp_render::profile_zone!("Benchmark.Render");
        let timing = ViewTiming {
            begin: clock.and_then(|t| t.render_begin(slot)),
            end: clock.and_then(|t| t.render_end(slot)),
        };
        workload.submit(&self.output, timing)
    }
}

fn wait(device: &wgpu::Device, index: wgpu::SubmissionIndex) -> Result<()> {
    device.poll(wgpu::PollType::Wait {
        submission_index: Some(index),
        timeout: Some(Duration::from_secs(10)),
    })?;
    Ok(())
}

pub fn quantiles(mut values: Vec<u64>) -> [u64; 4] {
    values.sort_unstable();
    [50, 95, 99, 100].map(|p| values[(values.len() * p).div_ceil(100) - 1])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn warmup_is_not_scored_and_only_throughput_can_overlap() {
        for (mode, gpu, depth) in [
            (Mode::Throughput, false, 2),
            (Mode::Throughput, true, 1),
            (Mode::Latency, false, 1),
            (Mode::Latency, true, 1),
        ] {
            let plan = Plan::new(30, 3, 300, mode, gpu).unwrap();
            assert_eq!(plan.draws(), 930);
            assert_eq!(plan.frames, 900);
            assert_eq!(plan.max_in_flight(), depth);
        }
    }

    #[test]
    fn invalid_plans_fail_before_device_creation() {
        for (warmup, rounds, frames) in [
            (0, 1, 1),
            (1, 0, 1),
            (1, 1, 0),
            (1, 2, usize::MAX),
            (1, 1, usize::MAX),
            (1, 100, 300),
        ] {
            assert!(Plan::new(warmup, rounds, frames, Mode::Latency, true).is_err());
        }
    }

    #[test]
    fn quantiles_use_nearest_rank_even_for_small_samples() {
        assert_eq!(quantiles(vec![9, 7, 1, 2]), [2, 9, 9, 9]);
        assert_eq!(quantiles((1..=100).rev().collect()), [50, 95, 99, 100]);
    }
}

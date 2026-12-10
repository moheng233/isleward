//! 单独的稳态吞吐窗。不混用逐帧 map/readback 的诊断样本。
use bootstarp_render::{BootError, GameResult, wgpu};
use std::{
    collections::VecDeque,
    time::{Duration, Instant},
};

#[derive(Default)]
pub(super) struct ThroughputWindow {
    started: Option<Instant>,
    previous_start: Option<Instant>,
    pending: VecDeque<wgpu::SubmissionIndex>,
    cpu_ms: Vec<f64>,
    intervals_ms: Vec<f64>,
    depth_wait: Duration,
    raw: Vec<CleanFrame>,
}

struct CleanFrame {
    number: u64,
    start: Instant,
    cpu_wall: Duration,
}

pub(super) struct FrameSample {
    pub(super) start: Instant,
    pub(super) cpu_wall: Duration,
    pub(super) raw_frame_number: Option<u64>,
}

impl ThroughputWindow {
    /// 在 submit/可选 present 之后、任何本帧 map 或 wait 之前调用。窗口中最多
    /// 两次未等待的提交；只在占满时等最早一次，末帧等待最后一次完成后才报告。
    pub(super) fn record(
        &mut self,
        device: &wgpu::Device,
        submission: wgpu::SubmissionIndex,
        sample: FrameSample,
        wanted: u32,
        remaining: Duration,
    ) -> GameResult<bool> {
        let frame_start = sample.start;
        let count = self.cpu_ms.len() + 1;
        if count > wanted as usize || remaining.is_zero() {
            return Err(BootError::Generic(
                "invalid or expired GPU throughput window".into(),
            ));
        }
        let started = *self.started.get_or_insert(frame_start);
        if let Some(previous) = self.previous_start.replace(frame_start) {
            self.intervals_ms
                .push((frame_start - previous).as_secs_f64() * 1000.0);
        }
        self.cpu_ms.push(sample.cpu_wall.as_secs_f64() * 1000.0);
        if let Some(number) = sample.raw_frame_number {
            self.raw.push(CleanFrame {
                number,
                start: frame_start,
                cpu_wall: sample.cpu_wall,
            });
        }
        self.pending.push_back(submission);
        let final_frame = count == wanted as usize;
        let fence = if final_frame {
            // 同一队列有序。最后这个 submission 完成即可证明整个观察窗完成。
            self.pending.pop_back()
        } else if self.pending.len() == 2 {
            self.pending.pop_front()
        } else {
            None
        };
        if let Some(index) = fence {
            let wait_start = Instant::now();
            super::readback::wait(device, index, remaining)?;
            self.depth_wait += wait_start.elapsed();
        }
        if final_frame {
            self.pending.clear();
            let seconds = started.elapsed().as_secs_f64();
            println!(
                "gpu_throughput frames={count} max_frames_in_flight=2 per_frame_readbacks=0 wall_ms={:.3} wall_ms_per_frame={:.3} completed_fps={:.3} depth_limit_and_drain_wait_ms={:.3} scanout_measured=false",
                1000.0 * seconds,
                1000.0 * seconds / count as f64,
                count as f64 / seconds,
                1000.0 * self.depth_wait.as_secs_f64()
            );
            super::print_distribution("throughput_cpu_wall_ms", &self.cpu_ms);
            super::print_distribution("throughput_frame_start_interval_ms", &self.intervals_ms);
        }
        Ok(final_frame)
    }

    fn raw_records(
        &self,
        epoch: Instant,
    ) -> impl Iterator<Item = (usize, u64, u128, Option<u128>, u128)> + '_ {
        self.raw.iter().enumerate().map(move |(i, frame)| {
            let interval = i
                .checked_sub(1)
                .map(|last| (frame.start - self.raw[last].start).as_nanos());
            (
                i + 1,
                frame.number,
                (frame.start - epoch).as_nanos(),
                interval,
                frame.cpu_wall.as_nanos(),
            )
        })
    }

    /// Emit only after the edit measurement, so detailed output can't change either window.
    pub(super) fn report_raw(&self, epoch: Instant) {
        for (index, frame, frame_start_ns, interval, cpu_wall_ns) in self.raw_records(epoch) {
            let interval_ns = interval.map_or_else(|| "none".into(), |ns| ns.to_string());
            println!(
                "gpu_throughput_frame index={index} frame={frame} frame_start_ns={frame_start_ns} interval_ns={interval_ns} cpu_wall_ns={cpu_wall_ns}"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_clean_window_has_120_frames_and_119_integer_intervals() {
        let epoch = Instant::now();
        let mut window = ThroughputWindow::default();
        for i in 0..120 {
            window.raw.push(CleanFrame {
                number: 31 + i,
                start: epoch + Duration::from_nanos(100 + i * 17),
                cpu_wall: Duration::from_nanos(2 + i),
            });
        }
        let records: Vec<_> = window.raw_records(epoch).collect();
        assert_eq!(records.len(), 120);
        assert_eq!(records[0], (1, 31, 100, None, 2));
        assert_eq!(records[119], (120, 150, 2123, Some(17), 121));
        assert_eq!(records.iter().filter(|row| row.3 == Some(17)).count(), 119);
    }
}

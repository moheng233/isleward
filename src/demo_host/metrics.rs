use std::time::Duration;

// 32 subdivisions per power of two: <3.125% quantization, constant 16 KiB/stage.
pub(super) struct Histogram {
    buckets: [u64; 2049],
    count: u64,
    max_ns: u64,
}
impl Default for Histogram {
    fn default() -> Self {
        Self {
            buckets: [0; 2049],
            count: 0,
            max_ns: 0,
        }
    }
}
impl Histogram {
    pub fn record(&mut self, duration: Duration) {
        let ns = duration.as_nanos().min(u64::MAX as u128) as u64;
        let index = if ns == 0 {
            0
        } else {
            let exponent = 63 - ns.leading_zeros() as usize;
            let base = 1u64 << exponent;
            1 + exponent * 32 + (((ns - base) as u128 * 32 / base as u128) as usize)
        };
        self.buckets[index] += 1;
        self.count += 1;
        self.max_ns = self.max_ns.max(ns);
    }
    fn percentile_ns(&self, percent: u64) -> Option<u64> {
        if self.count == 0 {
            return None;
        }
        let rank = (self.count as u128 * percent as u128).div_ceil(100).max(1);
        let mut cumulative = 0u128;
        for (index, &count) in self.buckets.iter().enumerate() {
            cumulative += count as u128;
            if cumulative >= rank {
                if index == 0 {
                    return Some(0);
                }
                let exponent = (index - 1) / 32;
                let sub = (index - 1) % 32;
                let base = 1u128 << exponent;
                let upper = base + ((sub + 1) as u128 * base).div_ceil(32) - 1;
                return Some((upper.min(self.max_ns as u128)) as u64);
            }
        }
        None
    }
    pub fn print(&self, phase: &str, stage: &str) {
        let ms = |p| {
            self.percentile_ns(p)
                .map(|n| format!("{:.6}", n as f64 / 1e6))
                .unwrap_or_else(|| "not_observed".into())
        };
        println!(
            "phase={phase} main_thread_stage={stage} count={} p50_ms={} p95_ms={} p99_ms={} max_ms={:.6} quantization=upper_bound_lt_3.125_percent_plus_1ns",
            self.count,
            ms(50),
            ms(95),
            ms(99),
            self.max_ns as f64 / 1e6
        );
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct TickTimings {
    pub logic: Duration,
    pub extract: Duration,
    pub update: Duration,
    pub cull: Duration,
    pub main: Duration,
}

#[derive(Default)]
pub(super) struct Stages {
    logic: Histogram,
    extract: Histogram,
    update: Histogram,
    cull: Histogram,
    main: Histogram,
}
impl Stages {
    fn record(&mut self, tick: TickTimings) {
        self.logic.record(tick.logic);
        self.extract.record(tick.extract);
        self.update.record(tick.update);
        self.cull.record(tick.cull);
        self.main.record(tick.main);
    }
    fn print(&self, phase: &str) {
        self.logic.print(phase, "logic");
        self.extract.print(phase, "extract");
        self.update.print(phase, "update_builds");
        self.cull.print(phase, "cull");
        self.main.print(phase, "total_main");
    }
}

#[derive(Default)]
pub(super) struct PhasedStages {
    overall: Stages,
    loading: Stages,
    stable: Stages,
    pub loading_ticks: u64,
    pub stable_ticks: u64,
    pub convergence_entries: u64,
    pub stable_resets: u64,
    was_converged: bool,
}
impl PhasedStages {
    // Classification uses one final, real convergence observation for this same tick.
    pub fn record(&mut self, tick: TickTimings, converged: bool) {
        self.overall.record(tick);
        if converged {
            self.stable.record(tick);
            self.stable_ticks += 1;
            self.convergence_entries += u64::from(!self.was_converged);
        } else {
            self.loading.record(tick);
            self.loading_ticks += 1;
            self.stable_resets += u64::from(self.was_converged);
        }
        self.was_converged = converged;
    }
    pub fn print(&self) {
        println!(
            "phase_counts loading_ticks={} stable_ticks={} convergence_entries={} final_state_convergence_losses={} classification=same_tick_final_convergence stable_histogram=all_converged_ticks_including_interrupted_windows",
            self.loading_ticks, self.stable_ticks, self.convergence_entries, self.stable_resets
        );
        self.overall.print("overall");
        self.loading.print("loading");
        self.stable.print("stable");
    }
}

pub(super) fn resident_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        let kb = status
            .lines()
            .find_map(|line| {
                line.strip_prefix("VmRSS:")
                    .and_then(|value| value.split_whitespace().next())
            })?
            .parse::<u64>()
            .ok()?;
        kb.checked_mul(1024)
    }
    #[cfg(target_os = "macos")]
    {
        let output = std::process::Command::new("/bin/ps")
            .args(["-o", "rss=", "-p", &std::process::id().to_string()])
            .output()
            .ok()?;
        if !output.status.success() {
            return None;
        }
        std::str::from_utf8(&output.stdout)
            .ok()?
            .trim()
            .parse::<u64>()
            .ok()?
            .checked_mul(1024)
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn empty_and_zero() {
        let mut histogram = Histogram::default();
        assert_eq!(histogram.percentile_ns(50), None);
        histogram.record(Duration::ZERO);
        assert_eq!(histogram.percentile_ns(99), Some(0));
    }
    #[test]
    fn nearest_rank_bounded_quantization() {
        let mut histogram = Histogram::default();
        for n in 1..=100 {
            histogram.record(Duration::from_millis(n));
        }
        for percent in [50, 95, 99] {
            let actual = histogram.percentile_ns(percent).unwrap();
            let expected = percent * 1_000_000;
            assert!(actual >= expected && actual <= expected + expected / 32 + 1);
        }
        assert_eq!(histogram.max_ns, 100_000_000);
        assert_eq!(histogram.count, 100);
    }
    #[test]
    fn phases_use_same_tick_and_count_reconvergence() {
        let mut phases = PhasedStages::default();
        for converged in [false, true, true, false, true] {
            phases.record(
                TickTimings {
                    main: Duration::from_millis(1),
                    ..Default::default()
                },
                converged,
            );
        }
        assert_eq!(phases.overall.main.count, 5);
        assert_eq!(phases.loading.main.count, 2);
        assert_eq!(phases.stable.main.count, 3);
        assert_eq!(phases.loading_ticks, 2);
        assert_eq!(phases.stable_ticks, 3);
        assert_eq!(phases.convergence_entries, 2);
        assert_eq!(phases.stable_resets, 1);
        assert_eq!(phases.stable.extract.count, 3);
        assert_eq!(phases.loading.update.count, 2);
    }
    #[test]
    fn extreme_duration_is_saturated() {
        let mut histogram = Histogram::default();
        histogram.record(Duration::MAX);
        assert_eq!(histogram.percentile_ns(99), Some(u64::MAX));
    }
}

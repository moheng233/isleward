//! 固定 tick 模拟主循环（自驱，DESIGN.md §4.0 / §8.1 / §12）。
//!
//! SimWorld / ClientWorld 跑在独立模拟线程，固定 tick 就是线程主循环的自驱节奏
//! （sleep 至下一 tick 或 spin），不存在被渲染帧驱动的调度段，无累积器。
//!
//! - `tick_interval ≈ 33.3ms`（30tps）。
//! - 每 tick 单调递增 tick 编号。
//! - 与 `bootstarp_render` 的 `TimeContext`（纯帧时间，渲染侧）并存，不替换。

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// 固定 tick 时钟：自驱节奏（sleep 至下一 tick）。
///
/// 用法（模拟线程主循环）：
/// ```no_run
/// # use bootstarp_ecs::tick::TickClock;
/// # use std::time::Duration;
/// let mut clock = TickClock::new(Duration::from_millis(33)); // 30tps
/// loop {
///     // ... 运行本 tick 的系统 ...
///     clock.wait_next(); // sleep 至下一 tick 起点
///     if clock.should_stop() { break; }
/// }
/// ```
#[derive(Debug)]
pub struct TickClock {
    /// tick 间隔。
    interval: Duration,
    /// 下一 tick 的目标起点。
    next_tick: Instant,
    /// 当前 tick 序号（单调递增）。
    tick: u64,
    /// 停止标志（可被外部线程置位）。
    stop: Arc<AtomicBool>,
}

impl TickClock {
    /// 新建时钟，`interval` 为 tick 间隔。
    pub fn new(interval: Duration) -> Self {
        TickClock {
            interval,
            next_tick: Instant::now() + interval,
            tick: 0,
            stop: Arc::new(AtomicBool::new(false)),
        }
    }

    /// 30tps 默认时钟（`tick_interval ≈ 33.3ms`）。
    pub fn tps30() -> Self {
        Self::new(Duration::from_nanos(1_000_000_000 / 30))
    }

    /// 当前 tick 序号。
    pub fn tick(&self) -> u64 {
        self.tick
    }

    /// tick 间隔。
    pub fn interval(&self) -> Duration {
        self.interval
    }

    /// 停止句柄：可在其他线程置位以请求停止。
    pub fn stop_handle(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.stop)
    }

    /// 是否被请求停止。
    pub fn should_stop(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
    }

    /// 推进到下一 tick：sleep 至下一 tick 起点，tick 序号 +1。
    ///
    /// 若本 tick 逻辑超时（晚于目标起点），立即返回不补睡（不追赶，避免螺旋死亡）。
    pub fn wait_next(&mut self) {
        let now = Instant::now();
        if now < self.next_tick {
            std::thread::sleep(self.next_tick - now);
        }
        // 目标起点对齐到下一周期；若已落后多个周期则重置基线（不追赶）。
        self.next_tick += self.interval;
        let now = Instant::now();
        if self.next_tick < now {
            self.next_tick = now + self.interval;
        }
        self.tick += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tick_increments() {
        let mut c = TickClock::new(Duration::from_millis(1));
        assert_eq!(c.tick(), 0);
        c.wait_next();
        assert_eq!(c.tick(), 1);
        c.wait_next();
        assert_eq!(c.tick(), 2);
    }

    #[test]
    fn stop_flag() {
        let c = TickClock::tps30();
        assert!(!c.should_stop());
        let h = c.stop_handle();
        h.store(true, Ordering::Relaxed);
        assert!(c.should_stop());
    }
}

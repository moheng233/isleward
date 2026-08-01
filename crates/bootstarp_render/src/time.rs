use std::time::{Duration, Instant};

/// 时间上下文，追踪帧时间和 FPS。
#[derive(Debug)]
pub struct TimeContext {
    /// 上一帧的 delta 时间
    pub delta: Duration,
    /// 自启动以来的总时间
    pub total: Duration,
    /// 当前每秒帧数
    pub fps: f64,
    /// 帧计数
    frame_count: u64,
    /// 上次 FPS 更新时间
    last_fps_update: Instant,
    /// 上次 FPS 更新时的帧计数
    fps_frame_count: u64,
    /// 当前帧起始时刻
    frame_start: Instant,
    /// 启动时刻
    start: Instant,
}

impl TimeContext {
    pub(crate) fn new() -> Self {
        let now = Instant::now();
        Self {
            delta: Duration::ZERO,
            total: Duration::ZERO,
            fps: 0.0,
            frame_count: 0,
            last_fps_update: now,
            fps_frame_count: 0,
            frame_start: now,
            start: now,
        }
    }

    /// 标记新一帧开始，更新所有时间值。
    pub(crate) fn tick(&mut self) {
        let now = Instant::now();
        self.delta = now - self.frame_start;
        self.total = now - self.start;
        self.frame_start = now;
        self.frame_count += 1;

        // 每 0.25 秒更新一次 FPS
        let fps_elapsed = now - self.last_fps_update;
        if fps_elapsed >= Duration::from_millis(250) {
            let frames = self.frame_count - self.fps_frame_count;
            self.fps = frames as f64 / fps_elapsed.as_secs_f64();
            self.last_fps_update = now;
            self.fps_frame_count = self.frame_count;
        }
    }

    /// 获取 delta 时间（秒）。
    pub fn delta_secs(&self) -> f32 {
        self.delta.as_secs_f32()
    }

    /// 获取最新计算的 FPS。
    pub fn fps(&self) -> f64 {
        self.fps
    }
}

impl Default for TimeContext {
    fn default() -> Self {
        Self::new()
    }
}

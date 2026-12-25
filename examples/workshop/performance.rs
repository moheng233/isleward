use super::{Duration, Instant, SceneStats};

const REFRESH: Duration = Duration::from_millis(500);

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) enum Reading {
    #[default]
    Sampling,
    Live {
        fps: f64,
        ups: f64,
        mean_ms: f64,
        worst_ms: f64,
        render_ms: f64,
        triangles: u64,
        geometry_bytes: u64,
    },
}

#[derive(Default)]
struct Samples {
    count: u32,
    updates: u64,
    elapsed: Duration,
    worst: Duration,
    render: Duration,
}

#[derive(Default)]
pub(super) struct Meter {
    last_present: Option<(Instant, u64)>,
    pending: Samples,
    pub reading: Reading,
}

impl Meter {
    pub fn presented(
        &mut self,
        now: Instant,
        tick: u64,
        render: Duration,
        scene: impl FnOnce() -> SceneStats,
    ) {
        // The first present has no matching interval and includes cold scene setup.
        let Some((last, last_tick)) = self.last_present.replace((now, tick)) else {
            return;
        };
        let interval = now - last;
        let batch = &mut self.pending;
        batch.count += 1;
        // Realtime may coalesce several completed ticks into a single snapshot.
        batch.updates += tick.saturating_sub(last_tick);
        batch.elapsed += interval;
        batch.worst = batch.worst.max(interval);
        batch.render += render;
        if batch.elapsed < REFRESH {
            return;
        }
        let count = f64::from(batch.count);
        let seconds = batch.elapsed.as_secs_f64();
        let stats = scene();
        self.reading = Reading::Live {
            fps: count / seconds,
            ups: batch.updates as f64 / seconds,
            mean_ms: seconds * 1000. / count,
            worst_ms: batch.worst.as_secs_f64() * 1000.,
            render_ms: batch.render.as_secs_f64() * 1000. / count,
            triangles: stats.quads * 2 + stats.slopes,
            geometry_bytes: stats.geometry_bytes,
        };
        *batch = Samples::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn publish_complete_intervals_without_polling_scene_between_samples() {
        let mut meter = Meter::default();
        let start = Instant::now();
        let ms = Duration::from_millis;
        let unexpected = || panic!("early scene read");
        meter.presented(start, 900, ms(800), unexpected);
        meter.presented(start + ms(10), 900, ms(2), unexpected);
        meter.presented(start + ms(100), 906, ms(4), unexpected);
        assert_eq!(meter.reading, Reading::Sampling);
        meter.presented(start + ms(500), 930, ms(9), || SceneStats {
            quads: 12,
            slopes: 5,
            geometry_bytes: 1024,
            ..Default::default()
        });
        let first = Reading::Live {
            fps: 6.,
            ups: 60.,
            mean_ms: 500. / 3.,
            worst_ms: 400.,
            render_ms: 5.,
            triangles: 29,
            geometry_bytes: 1024,
        };
        assert_eq!(meter.reading, first);
        meter.presented(start + ms(999), 930, ms(3), unexpected);
        assert_eq!(meter.reading, first);
        meter.presented(start + ms(1000), 930, ms(1), SceneStats::default);
        assert_eq!(
            meter.reading,
            Reading::Live {
                fps: 4.,
                ups: 0.,
                mean_ms: 250.,
                worst_ms: 499.,
                render_ms: 2.,
                triangles: 0,
                geometry_bytes: 0,
            }
        );
    }

    #[test]
    fn overshooting_the_window_keeps_the_whole_slow_frame() {
        let mut meter = Meter::default();
        let start = Instant::now();
        meter.presented(start, 0, Duration::ZERO, SceneStats::default);
        meter.presented(
            start + Duration::from_secs(2),
            73,
            Duration::from_millis(7),
            SceneStats::default,
        );
        assert!(matches!(
            meter.reading,
            Reading::Live {
                fps: 0.5,
                ups: 36.5,
                mean_ms: 2000.,
                worst_ms: 2000.,
                render_ms: 7.,
                ..
            }
        ));
    }
}

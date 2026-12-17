use super::{Duration, Instant, SceneStats};

const REFRESH: Duration = Duration::from_millis(500);

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) enum Reading {
    #[default]
    Sampling,
    Live {
        fps: f64,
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
    elapsed: Duration,
    worst: Duration,
    render: Duration,
}

#[derive(Default)]
pub(super) struct Meter {
    last_present: Option<Instant>,
    pending: Samples,
    pub reading: Reading,
}

impl Meter {
    pub fn presented(
        &mut self,
        now: Instant,
        render: Duration,
        scene: impl FnOnce() -> SceneStats,
    ) {
        // The first present has no matching interval and includes cold scene setup.
        let Some(last) = self.last_present.replace(now) else {
            return;
        };
        let interval = now - last;
        let batch = &mut self.pending;
        batch.count += 1;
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
        meter.presented(start, ms(800), unexpected);
        meter.presented(start + ms(10), ms(2), unexpected);
        meter.presented(start + ms(100), ms(4), unexpected);
        assert_eq!(meter.reading, Reading::Sampling);
        meter.presented(start + ms(500), ms(9), || SceneStats {
            quads: 12,
            slopes: 5,
            geometry_bytes: 1024,
            ..Default::default()
        });
        let first = Reading::Live {
            fps: 6.,
            mean_ms: 500. / 3.,
            worst_ms: 400.,
            render_ms: 5.,
            triangles: 29,
            geometry_bytes: 1024,
        };
        assert_eq!(meter.reading, first);
        meter.presented(start + ms(999), ms(3), unexpected);
        assert_eq!(meter.reading, first);
        meter.presented(start + ms(1000), ms(1), SceneStats::default);
        assert_eq!(
            meter.reading,
            Reading::Live {
                fps: 4.,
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
        meter.presented(start, Duration::ZERO, SceneStats::default);
        meter.presented(
            start + Duration::from_secs(2),
            Duration::from_millis(7),
            SceneStats::default,
        );
        assert!(matches!(
            meter.reading,
            Reading::Live {
                fps: 0.5,
                mean_ms: 2000.,
                worst_ms: 2000.,
                render_ms: 7.,
                ..
            }
        ));
    }
}

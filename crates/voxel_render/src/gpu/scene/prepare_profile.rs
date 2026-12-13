use std::time::Instant;

/// CPU wall-clock phase measurements for one successful scene prepare.
/// Durations are consecutive boundary-to-boundary intervals, accumulated
/// without overlap. They include clock/recorder overhead and thread stalls,
/// and are not independent estimates of uninstrumented CPU time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrepareProfile {
    /// Frame entity collection, residency work (including geometry writes), and residency stats.
    pub residency_ns: u64,
    /// Frustum creation, entity/Cell traversal, pose and bounds tests, and uniform generation checks.
    pub frustum_traversal_ns: u64,
    /// View conversion, instance matrix/constant packing and batch staging/run assembly.
    pub uniform_pack_ns: u64,
    /// CPU calls to `queue.write_buffer` for instance uniforms only; not GPU transfer time.
    pub queue_write_ns: u64,
    /// Draw-list clearing and assembly, including post-write and visible-count bookkeeping.
    pub draw_list_ns: u64,
    pub draw_sort_ns: u64,
    /// Logical instance uniforms packed this frame.
    pub uniform_writes: u64,
    /// Actual instance-uniform `queue.write_buffer` API calls; excludes geometry uploads.
    pub queue_write_calls: u64,
    /// Payload bytes including alignment inside shared runs, not driver padding or geometry uploads.
    pub queue_write_bytes: u64,
    /// Active Cells visited after entity-level culling, including Cells rejected by Cell-level tests.
    pub traversed_cells: u64,
    /// Cells entered in the draw list, not a pixel-visibility count.
    pub visible_cells: u64,
}

pub(super) enum PreparePhase {
    Residency,
    FrustumTraversal,
    UniformPack,
    QueueWrite,
    DrawList,
    DrawSort,
}

/// A statically dispatched no-op for the default prepare path. It has no
/// clock state and does not sample a clock for any entity or Cell.
pub(super) trait PrepareRecorder {
    #[inline(always)]
    fn end(&mut self, _: PreparePhase) {}

    #[inline(always)]
    fn traverse(&mut self, _: usize) {}

    #[inline(always)]
    fn pack_uniform(&mut self) {}

    #[inline(always)]
    fn write_queue(&mut self, _: usize) {}

    #[inline(always)]
    fn visible(&mut self, _: usize) {}
}

impl PrepareRecorder for () {}

pub(super) struct PhaseProfiler {
    profile: PrepareProfile,
    last: Instant,
}

impl PhaseProfiler {
    pub(super) fn new() -> Self {
        Self {
            profile: PrepareProfile::default(),
            last: Instant::now(),
        }
    }

    pub(super) fn finish(self) -> PrepareProfile {
        self.profile
    }

    #[inline(always)]
    fn end_at(&mut self, phase: PreparePhase, now: Instant) {
        let ns = now.duration_since(self.last).as_nanos() as u64;
        self.last = now;
        let phase_ns = match phase {
            PreparePhase::Residency => &mut self.profile.residency_ns,
            PreparePhase::FrustumTraversal => &mut self.profile.frustum_traversal_ns,
            PreparePhase::UniformPack => &mut self.profile.uniform_pack_ns,
            PreparePhase::QueueWrite => &mut self.profile.queue_write_ns,
            PreparePhase::DrawList => &mut self.profile.draw_list_ns,
            PreparePhase::DrawSort => &mut self.profile.draw_sort_ns,
        };
        *phase_ns += ns;
    }
}

impl PrepareRecorder for PhaseProfiler {
    #[inline(always)]
    fn end(&mut self, phase: PreparePhase) {
        // One timestamp for both the end of this interval and the start of
        // the next. Traversal only closes an interval for visible Cells.
        self.end_at(phase, Instant::now());
    }

    #[inline(always)]
    fn traverse(&mut self, cells: usize) {
        self.profile.traversed_cells += cells as u64;
    }

    #[inline(always)]
    fn pack_uniform(&mut self) {
        self.profile.uniform_writes += 1;
    }

    #[inline(always)]
    fn write_queue(&mut self, bytes: usize) {
        self.profile.queue_write_calls += 1;
        self.profile.queue_write_bytes += bytes as u64;
    }

    #[inline(always)]
    fn visible(&mut self, cells: usize) {
        self.profile.visible_cells = cells as u64;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn interleaved_intervals_are_attributed_once() {
        use PreparePhase::*;

        const NS_PER_MS: u64 = 1_000_000;
        let start = Instant::now();
        let mut profiler = PhaseProfiler {
            profile: PrepareProfile::default(),
            last: start,
        };
        for (phase, end_ms) in [
            (DrawList, 1),
            (Residency, 4),
            (FrustumTraversal, 6),
            (UniformPack, 7),
            (FrustumTraversal, 11),
            (UniformPack, 13),
            (QueueWrite, 18),
            (DrawList, 20),
            (FrustumTraversal, 21),
            (DrawList, 22),
            (FrustumTraversal, 24),
            (DrawSort, 28),
            (DrawList, 29),
        ] {
            profiler.end_at(phase, start + Duration::from_millis(end_ms));
        }

        assert_eq!(
            profiler.finish(),
            PrepareProfile {
                residency_ns: 3 * NS_PER_MS,
                frustum_traversal_ns: 9 * NS_PER_MS,
                uniform_pack_ns: 3 * NS_PER_MS,
                queue_write_ns: 5 * NS_PER_MS,
                draw_list_ns: 5 * NS_PER_MS,
                draw_sort_ns: 4 * NS_PER_MS,
                ..PrepareProfile::default()
            },
        );
    }

    #[test]
    fn counts_cells_logical_uniforms_and_queue_payload_separately() {
        let mut profiler = PhaseProfiler::new();
        profiler.traverse(5);
        profiler.traverse(4);
        profiler.visible(3);
        profiler.pack_uniform();
        profiler.pack_uniform();
        profiler.pack_uniform();
        profiler.write_queue(144);
        profiler.write_queue(288);

        assert_eq!(
            profiler.finish(),
            PrepareProfile {
                traversed_cells: 9,
                visible_cells: 3,
                uniform_writes: 3,
                queue_write_calls: 2,
                queue_write_bytes: 432,
                ..PrepareProfile::default()
            },
        );
    }
}

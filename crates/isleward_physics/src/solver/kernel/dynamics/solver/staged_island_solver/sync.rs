// Adapted by Isleward from Rapier b0f27467, src/dynamics/solver/staged_island_solver/sync.rs (Apache-2.0, see LICENSE-RAPIER).
use core::ops::Range;
use core::sync::atomic::{AtomicUsize, Ordering};

#[cfg(target_has_atomic = "64")]
type CursorInt = u64;
#[cfg(target_has_atomic = "64")]
type AtomicCursor = core::sync::atomic::AtomicU64;
#[cfg(not(target_has_atomic = "64"))]
type CursorInt = u32;
#[cfg(not(target_has_atomic = "64"))]
type AtomicCursor = core::sync::atomic::AtomicU32;

const STAGE_SHIFT: u32 = CursorInt::BITS / 2;
const POS_MASK: CursorInt = (1 << STAGE_SHIFT) - 1;

// A stale claim must fail its CAS even after the next stage resets the position.
#[repr(align(64))]
struct PaddedCursor(AtomicCursor);

// Count executed work, not arrivals: a delayed worker's share may be stolen.
pub(super) struct StageSync {
    pub(super) num_workers: usize,
    published: AtomicUsize,
    advance_ticket: AtomicUsize,
    completed: AtomicUsize,
    cursors: Vec<PaddedCursor>,
}

impl StageSync {
    pub(super) fn new(num_workers: usize) -> Self {
        Self {
            num_workers,
            published: AtomicUsize::new(0),
            advance_ticket: AtomicUsize::new(0),
            completed: AtomicUsize::new(0),
            cursors: (0..num_workers)
                .map(|_| PaddedCursor(AtomicCursor::new(0)))
                .collect(),
        }
    }

    pub(super) fn complete(&self, stage: usize, count: usize, stage_work: usize) {
        if count == 0 {
            return;
        }
        let prev = self.completed.fetch_add(count, Ordering::AcqRel);
        debug_assert!(prev + count <= stage_work, "stage work over-completed");
        if prev + count == stage_work {
            self.advance(stage);
        }
    }

    fn advance(&self, stage: usize) {
        let next = stage + 1;
        // Keep the zero-work advance ticket in lockstep with the publishes so its CAS
        // (expecting the current stage) keeps working after completion-driven advances;
        // idempotent when the ticket CAS itself already stored it.
        self.advance_ticket.store(next, Ordering::Relaxed);
        for cursor in &self.cursors {
            cursor
                .0
                .store((next as CursorInt) << STAGE_SHIFT, Ordering::Relaxed);
        }
        self.completed.store(0, Ordering::Relaxed);
        self.published.store(next, Ordering::Release);
    }

    pub(super) fn sync(&self, stage: usize, stage_work: usize) -> usize {
        let next = stage + 1;

        if stage_work == 0
            && self.published.load(Ordering::Acquire) == stage
            && self
                .advance_ticket
                .compare_exchange(stage, next, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
        {
            self.advance(stage);
            return next;
        }

        let mut spins = 0u32;
        while self.published.load(Ordering::Acquire) == stage {
            core::hint::spin_loop();
            spins += 1;
            if spins > 10_000 {
                // Only reachable with >1 worker (a single worker never waits on
                // another), so `std` is always available here in practice; the
                // `alloc`-only build still needs this to compile.

                std::thread::yield_now();
                spins = 0;
            }
        }
        next
    }

    pub(super) fn claim(
        &self,
        stage: usize,
        range: &Range<usize>,
        batch: usize,
        worker_id: usize,
    ) -> Option<Range<usize>> {
        let len = range.end - range.start;
        let per_worker = len.div_ceil(self.num_workers);
        let stage_tag = (stage as CursorInt) << STAGE_SHIFT;

        for k in 0..self.num_workers {
            let victim = (worker_id + k) % self.num_workers;
            let slice_start = (per_worker * victim).min(len);
            let slice_end = (per_worker * (victim + 1)).min(len);
            let slice_len = slice_end - slice_start;
            if slice_len == 0 {
                continue;
            }

            let cursor = &self.cursors[victim].0;
            let mut packed = cursor.load(Ordering::Relaxed);
            loop {
                if packed & !POS_MASK != stage_tag {
                    // The machine advanced past the claimant's stage; everything
                    // it could claim is already done.
                    return None;
                }
                let got = (packed & POS_MASK) as usize;
                if got >= slice_len {
                    // This slice is exhausted (don't grow the cursor).
                    break;
                }
                match cursor.compare_exchange_weak(
                    packed,
                    packed + batch as CursorInt,
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        let start = slice_start + got;
                        let end = (start + batch).min(slice_end);
                        return Some(range.start + start..range.start + end);
                    }
                    Err(actual) => packed = actual,
                }
            }
        }

        None
    }
}

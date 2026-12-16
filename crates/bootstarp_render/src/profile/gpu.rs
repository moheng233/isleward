//! Timestamp readbacks piggyback on later submissions. Only the explicit
//! end-of-run drain may wait. Never substitute CPU durations for GPU time.
use super::Pass;
use std::time::{Duration, Instant};
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex, OnceLock, Weak},
};
use tracy_client::{Client, GpuContext, GpuContextType, SpanLocation, span_location};
use wgpu::{Buffer, BufferUsages as U, Device, QuerySet, Queue};

const SLOTS: usize = 8;
const PAIRS: usize = 97; // 32 x (gather, mesh, compact) + gate
const MAX_LANES: usize = 12; // per pass kind, only allocated for actual overlap

// Different producers on the same queue must agree on the origin. Weak entries
// avoid keeping a dead device alive. No extra submissions for calibration.
struct Clock {
    queue: Queue,
    anchor: OnceLock<(u64, Instant)>,
}

fn clock_for(queue: &Queue) -> Arc<Clock> {
    static CLOCKS: Mutex<Vec<Weak<Clock>>> = Mutex::new(Vec::new());
    let mut clocks = CLOCKS.lock().unwrap();
    clocks.retain(|c| c.strong_count() != 0);
    if let Some(clock) = clocks
        .iter()
        .filter_map(Weak::upgrade)
        .find(|c| c.queue == *queue)
    {
        return clock;
    }
    let clock = Arc::new(Clock {
        queue: queue.clone(),
        anchor: OnceLock::new(),
    });
    clocks.push(Arc::downgrade(&clock));
    clock
}

impl Pass {
    fn location(self) -> &'static SpanLocation {
        match self {
            Self::GBuffer => span_location!("GPU.GBuffer"),
            Self::Ssao => span_location!("GPU.SSAO"),
            Self::Lighting => span_location!("GPU.LightingAO"),
            Self::Resolve => span_location!("GPU.Resolve"),
            Self::Fxaa => span_location!("GPU.FXAA"),
            Self::SmaaEdges => span_location!("GPU.SMAA.Edges"),
            Self::SmaaWeights => span_location!("GPU.SMAA.Weights"),
            Self::SmaaBlend => span_location!("GPU.SMAA.Blend"),
            Self::Overlay => span_location!("GPU.Overlay"),
            Self::Blit => span_location!("GPU.Blit"),
            Self::Gather => span_location!("GPU.Gather"),
            Self::Mesh => span_location!("GPU.MeshCountToEmit"),
            Self::Compact => span_location!("GPU.Compact"),
            Self::Select => span_location!("GPU.Select"),
        }
    }
}

struct Slot {
    set: QuerySet,
    resolve: Buffer,
    read: Buffer,
    passes: Vec<Pass>,
    completed_at: Option<Instant>,
}

impl Slot {
    fn new(d: &Device) -> Self {
        let label = Some("Tracy pass timestamps");
        let buffer = |usage| {
            d.create_buffer(&wgpu::BufferDescriptor {
                label,
                size: PAIRS as u64 * 16,
                usage,
                mapped_at_creation: false,
            })
        };
        Self {
            set: d.create_query_set(&wgpu::QuerySetDescriptor {
                label,
                ty: wgpu::QueryType::Timestamp,
                count: PAIRS as u32 * 2,
            }),
            resolve: buffer(U::QUERY_RESOLVE | U::COPY_SRC),
            read: buffer(U::COPY_DST | U::MAP_READ),
            passes: Vec::with_capacity(PAIRS),
            completed_at: None,
        }
    }
}

#[derive(Default)]
pub(super) struct Pool(OnceLock<Option<Arc<Mutex<State>>>>);

struct State {
    name: String,
    backend: wgpu::Backend,
    period: f32,
    allocated: usize,
    free: Vec<Slot>,
    next: u64,
    head: u64,
    completed: Vec<(u64, Slot)>,
    ready: BTreeMap<u64, (Slot, bool)>,
    clock: Arc<Clock>,
    lanes: BTreeMap<Pass, Vec<(GpuContext, u64)>>,
    compute: bool,
    emitted: u64,
    dropped: u64,
    invalid: u64,
}

impl Pool {
    pub(super) fn begin(&self, d: &Device, q: &Queue, name: &str) -> Option<Lease> {
        if !Client::is_connected() {
            return None;
        }
        let pool = self.0.get_or_init(|| {
            let backend = d.adapter_info().backend;
            let period = q.get_timestamp_period();
            if !super::gpu_allowed(backend)
                || !d.features().contains(wgpu::Features::TIMESTAMP_QUERY)
                || !period.is_finite()
                || period <= 0.0
            {
                eprintln!("Tracy: {backend:?} / {name}: GPU timestamps disabled or unavailable; CPU only");
                return None;
            }
            eprintln!("Tracy: {backend:?} / {name}: {period} ns/tick (approximate CPU alignment)");
            Some(Arc::new(Mutex::new(State {
                name: format!("{backend:?} / {name} (approx. alignment)"),
                backend,
                period,
                allocated: 0,
                free: Vec::new(),
                next: 0,
                head: 0,
                ready: BTreeMap::new(),
                completed: Vec::new(),
                clock: clock_for(q),
                lanes: BTreeMap::new(),
                dropped: 0,
                invalid: 0,
                compute: name == "Voxel compute",
                emitted: 0,
            })))
        }).as_ref()?;
        let mut state = pool.lock().unwrap();
        let slot = if let Some(slot) = state.free.pop() {
            slot
        } else if state.allocated < SLOTS {
            state.allocated += 1;
            drop(state);
            Slot::new(d)
        } else {
            state.dropped += 1;
            if state.compute {
                crate::profile_plot!("Compute dropped batches", state.dropped);
            } else {
                crate::profile_plot!("Render dropped batches", state.dropped);
            }
            return None;
        };
        Some(Lease {
            pool: pool.clone(),
            slot: Some(slot),
            sequence: None,
            mapped: false,
        })
    }

    pub(super) fn collect(&self, encoder: &mut wgpu::CommandEncoder) {
        let Some(Some(pool)) = self.0.get() else {
            return;
        };
        let completed = std::mem::take(&mut pool.lock().unwrap().completed);
        for (seq, slot) in completed {
            Lease {
                pool: pool.clone(),
                slot: Some(slot),
                sequence: Some(seq),
                mapped: false,
            }
            .resolve(encoder);
        }
    }

    pub(super) fn finish(&self, d: &Device, q: &Queue) {
        let Some(Some(pool)) = self.0.get() else {
            return;
        };
        let drain = || {
            d.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(Duration::from_secs(3)),
            })
        };
        if drain().is_err() {
            eprintln!("Tracy: incomplete GPU drain");
            return;
        }
        if !pool.lock().unwrap().completed.is_empty() {
            let mut encoder = d.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Tracy final readback"),
            });
            self.collect(&mut encoder);
            if q.submit([encoder.finish()]).is_none() || drain().is_err() {
                eprintln!("Tracy: incomplete final timestamp readback");
            }
        }
        let s = pool.lock().unwrap();
        eprintln!(
            "Tracy: {} batches={} pending={} dropped={} invalid={} emitted={} lanes={}",
            s.name,
            s.next,
            s.next - s.head,
            s.dropped,
            s.invalid,
            s.emitted,
            s.lanes.values().map(Vec::len).sum::<usize>()
        );
    }
}

pub(super) struct Lease {
    pool: Arc<Mutex<State>>,
    slot: Option<Slot>,
    sequence: Option<u64>,
    mapped: bool,
}

impl Lease {
    pub(super) fn pair(&mut self, pass: Pass) -> Option<(&QuerySet, u32, u32)> {
        let slot = self.slot.as_mut()?;
        if slot.passes.len() == PAIRS {
            let mut state = self.pool.lock().unwrap();
            state.invalid += 1;
            state.report_invalid();
            return None;
        }
        let a = slot.passes.len() as u32 * 2;
        slot.passes.push(pass);
        Some((&slot.set, a, a + 1))
    }

    pub(super) fn seal(mut self, encoder: &mut wgpu::CommandEncoder) {
        if self.slot.as_ref().unwrap().passes.is_empty() {
            return;
        }
        {
            let mut state = self.pool.lock().unwrap();
            self.sequence = Some(state.next);
            state.next += 1;
        }
        // On Metal the final fragment counter can still be zero or stale if
        // resolved in the writing submission. Move the slot, never submit here.
        encoder.on_submitted_work_done(move || {
            let mut slot = self.slot.take().unwrap();
            slot.completed_at = Some(Instant::now());
            self.pool
                .lock()
                .unwrap()
                .completed
                .push((self.sequence.unwrap(), slot));
        });
    }

    fn resolve(mut self, encoder: &mut wgpu::CommandEncoder) {
        let slot = self.slot.as_ref().unwrap();
        if slot.passes.is_empty() {
            return;
        }
        let count = slot.passes.len() as u32 * 2;
        let bytes = u64::from(count) * 8;
        encoder.resolve_query_set(&slot.set, 0..count, &slot.resolve, 0);
        encoder.copy_buffer_to_buffer(&slot.resolve, 0, &slot.read, 0, bytes);
        let read = slot.read.clone();
        encoder.map_buffer_on_submit(&read, wgpu::MapMode::Read, 0..bytes, move |result| {
            self.mapped = result.is_ok();
            drop(self);
        });
    }
}

// Early encode errors and discarded command buffers must not strand a slot or
// leave a hole preventing all subsequent callbacks from retiring.
impl Drop for Lease {
    fn drop(&mut self) {
        let Some(mut slot) = self.slot.take() else {
            return;
        };
        let mut state = self.pool.lock().unwrap();
        if let Some(seq) = self.sequence {
            state.ready.insert(seq, (slot, self.mapped));
            loop {
                let head = state.head;
                let Some((mut completed, mapped)) = state.ready.remove(&head) else {
                    break;
                };
                state.head += 1;
                state.record(&completed, mapped);
                completed.passes.clear();
                completed.completed_at = None;
                state.free.push(completed);
            }
        } else {
            slot.passes.clear();
            state.free.push(slot);
        }
    }
}

fn valid(begin: u64, end: u64) -> bool {
    begin != 0 && begin < end && end <= i64::MAX as u64
}

fn free_lane<T>(lanes: &[(T, u64)], start: u64) -> usize {
    lanes
        .iter()
        .position(|(_, end)| *end <= start)
        .unwrap_or(lanes.len())
}

impl State {
    fn report_invalid(&self) {
        if self.compute {
            crate::profile_plot!("Compute rejected zones", self.invalid);
        } else {
            crate::profile_plot!("Render rejected zones", self.invalid);
        }
    }

    fn emit(&mut self, pass: Pass, a: u64, b: u64, anchor: (u64, Instant)) -> Option<()> {
        // Metal can overlap independent compute encoders and the vertex work of
        // frame N+1 with fragments of N. Tracy siblings must never overlap.
        let lanes = self.lanes.entry(pass).or_default();
        let index = free_lane(lanes, a);
        if index == lanes.len() {
            if index >= MAX_LANES {
                return None;
            }
            let ty = match self.backend {
                wgpu::Backend::Vulkan => GpuContextType::Vulkan,
                wgpu::Backend::Dx12 => GpuContextType::Direct3D12,
                wgpu::Backend::Gl => GpuContextType::OpenGL,
                _ => GpuContextType::Invalid, // binding has no Metal variant
            };
            let name = format!("{} / {pass:?} #{}", self.name, index + 1);
            let now = anchor.0.checked_add(
                (anchor.1.elapsed().as_nanos() as f64 / f64::from(self.period)) as u64,
            )?;
            let context = Client::start()
                .new_gpu_context(Some(&name), ty, now.try_into().ok()?, self.period)
                .ok()?;
            lanes.push((context, 0));
        }
        let (context, last) = &mut lanes[index];
        let mut zone = context.span(pass.location()).ok()?;
        *last = b;
        zone.end_zone();
        zone.upload_timestamp_start(a as i64);
        zone.upload_timestamp_end(b as i64);
        self.emitted += 1;
        Some(())
    }

    fn record(&mut self, slot: &Slot, mapped: bool) {
        if !mapped {
            self.invalid += slot.passes.len() as u64;
        } else {
            if Client::is_connected() {
                let Ok(bytes) = slot
                    .read
                    .slice(..slot.passes.len() as u64 * 16)
                    .get_mapped_range()
                else {
                    self.invalid += slot.passes.len() as u64;
                    self.report_invalid();
                    slot.read.unmap();
                    return;
                };
                let mut intervals = Vec::with_capacity(slot.passes.len());
                for (&pass, pair) in slot.passes.iter().zip(bytes.as_chunks::<16>().0) {
                    let a = u64::from_ne_bytes(pair[..8].try_into().unwrap());
                    let b = u64::from_ne_bytes(pair[8..].try_into().unwrap());
                    if !valid(a, b) {
                        self.invalid += 1;
                    } else {
                        intervals.push((a, b, pass));
                    }
                }
                if let Some(end) = intervals.iter().map(|i| i.1).max() {
                    // Completion callback is an upper bound, not CPU/GPU calibration.
                    let anchor = *self
                        .clock
                        .anchor
                        .get_or_init(|| (end, slot.completed_at.unwrap()));
                    intervals.sort_unstable();
                    // Plot a span, NOT the sum of overlapping GPU pass times.
                    // Don't label partial batches as the cost of a full draw.
                    if intervals.len() == slot.passes.len() {
                        let ms = (end - intervals[0].0) as f64 * f64::from(self.period) / 1e6;
                        if self.compute {
                            crate::profile_plot!("GPU compute batch span ms (readback)", ms);
                        } else {
                            crate::profile_plot!("GPU render span ms (readback)", ms);
                            // Ordered by submission, unlike GPU zones spread over
                            // overlapping lanes with approximate CPU alignment.
                            if let Some(&(start, stop, _)) = intervals
                                .iter()
                                .find(|(_, _, pass)| matches!(pass, Pass::GBuffer))
                            {
                                crate::profile_plot!(
                                    "GPU GBuffer ms (readback)",
                                    (stop - start) as f64 * f64::from(self.period) / 1e6
                                );
                            }
                        }
                    }
                    for (a, b, pass) in intervals {
                        if self.emit(pass, a, b, anchor).is_none() {
                            self.invalid += 1;
                        }
                    }
                }
            }
            slot.read.unmap();
        }
        self.report_invalid();
    }
}

#[test]
fn refuse_sentinels_reversal_and_unrepresentable_ticks() {
    assert!(valid(1, 2));
    for (a, b) in [(0, 2), (2, 2), (3, 2), (3, u64::MAX)] {
        assert!(!valid(a, b));
    }
}

#[test]
fn overlap_uses_another_lane_without_truncating_device_intervals() {
    let lanes = [((), 31), ((), 22)];
    assert_eq!(free_lane(&lanes, 20), 2);
    assert_eq!(free_lane(&lanes, 22), 1);
    assert_eq!(free_lane(&lanes, 31), 0);
}

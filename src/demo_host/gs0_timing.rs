//! Opt-in, same-queue GS0 timing through voxel view output or window blit.
//!
//! Sample the real first and last render passes using `TIMESTAMP_QUERY`;
//! there are no extra passes or dispatches in the frame. The interval includes
//! intervening GPU stalls, but doesn't bracket uploads, CPU work, capture,
//! presentation or readback. Compare with a no-query replay to see sampling
//! overhead; don't subtract the zero-payload calibration.

use std::{
    fmt,
    future::Future,
    pin::pin,
    sync::mpsc,
    task::{Context, Poll, Waker},
    time::{Duration, Instant},
};

const READBACK_LIMIT: Duration = Duration::from_secs(10);
const WORKGROUPS: u32 = 512;
const THREADS_PER_WORKGROUP: u32 = 64;
const PROBE_DEPENDENT_ROUNDS: u32 = 1_024;
const PROBE_BOUNDARY_SIZE: u32 = 4;
const PROBE_BOUNDARY_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const PROBE_WARMUP_DISPATCHES: u32 = 1;
const MIN_ONE_OVER_ZERO_NS: u64 = 1_000;
const MIN_EIGHT_TO_ONE_NET_RATIO: u128 = 2;
const MACOS_VULKAN_QUERY_CRASH: &str =
    "macos_vulkan_timestamp_queries_disabled_moltenvk_completion_crash";
const NO_TIMESTAMP_QUERY: &str = "timestamp_query_unavailable";

// Each level occurs once in each position. Query slots are never reused:
// start anchor, nine trailing probes, then one pair per submitted frame.
const PROBE_WORK: [u32; 9] = [0, 1, 8, 8, 0, 1, 1, 8, 0];
const FIRST_FRAME_PAIR: usize = 1 + PROBE_WORK.len();
const FIRST_FRAME_QUERY: u32 = 2 * FIRST_FRAME_PAIR as u32;
const PAIR_BYTES: usize = 2 * wgpu::QUERY_SIZE as usize;

#[cfg(test)]
mod compile_probe;

const CALIBRATION_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read_write> words: array<u32>;
@group(0) @binding(1) var leading_color: texture_2d<f32>;
@group(0) @binding(2) var<storage, read> boundary_words: array<u32>;
@group(0) @binding(3) var prior_color: texture_2d<f32>;
override dependent_rounds: u32;

@compute @workgroup_size(64)
fn work(@builtin(global_invocation_id) id: vec3<u32>) {
    let seed = u32(255.0 * textureLoad(leading_color, vec2i(0), 0).r);
    var word = words[id.x] ^ (id.x + 0x9e3779b9u) ^ seed;
    for (var i = 0u; i < dependent_rounds; i = i + 1u) {
        word = (word ^ (word >> 16u)) * 0x7feb352du + i;
        word = (word ^ (word >> 15u)) * 0x846ca68bu;
    }
    words[id.x] = word;
}

struct BoundaryVertex {
    @builtin(position) position: vec4f,
    @location(0) shade: f32,
}

@vertex
fn boundary_vs(@builtin(vertex_index) vertex: u32) -> BoundaryVertex {
    let positions = array(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
    let prior = textureLoad(prior_color, vec2i(0), 0).r;
    let mixed = f32((boundary_words[0] & 255u) + 1u) * (0.5 / 256.0);
    return BoundaryVertex(vec4f(positions[vertex], 0.0, 1.0), 0.125 + prior * 0.25 + mixed);
}

@fragment
fn boundary_fs(vertex: BoundaryVertex) -> @location(0) vec4f {
    return vec4f(vertex.shade, 0.25, 0.5, 1.0);
}
"#;

pub(super) struct GpuTiming {
    batch: Result<QueryBatch, &'static str>,
}

struct QueryBatch {
    frame_capacity: usize,
    queries: wgpu::QuerySet,
    calibration: Calibration,
}

struct Calibration {
    work_pipeline: wgpu::ComputePipeline,
    work_bind: wgpu::BindGroup,
    boundary_pipeline: wgpu::RenderPipeline,
    boundary_binds: [wgpu::BindGroup; 2],
    boundary_targets: [wgpu::TextureView; 2],
}

impl GpuTiming {
    /// Construct only for an explicit --gpu-timing run.
    pub(super) fn new(
        device: &wgpu::Device,
        adapter: &wgpu::AdapterInfo,
        frame_capacity: u64,
    ) -> Self {
        let batch = timing_preflight(
            cfg!(target_os = "macos"),
            adapter.backend,
            device.features(),
            frame_capacity,
        )
        .and_then(|count| scoped_gpu(device, || QueryBatch::new(device, frame_capacity, count)));
        Self { batch }
    }

    /// The ready warm-up frame uses `None` once, installing the clock anchor
    /// on the same actual scene and resolve passes before its existing fence.
    pub(super) fn render_begin(
        &self,
        frame_slot: Option<usize>,
    ) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        let batch = self.batch.as_ref().ok()?;
        let index = frame_query(frame_slot, batch.frame_capacity)?;
        Some(render_writes(&batch.queries, Some(index), None))
    }

    /// Attach only to the final pass: voxel view output offscreen, blit on a window.
    pub(super) fn render_end(
        &self,
        frame_slot: Option<usize>,
    ) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        let batch = self.batch.as_ref().ok()?;
        let index = frame_query(frame_slot, batch.frame_capacity)?;
        Some(render_writes(&batch.queries, None, Some(index + 1)))
    }

    /// Run on the original queue after the last scored submission, with the
    /// count of successfully submitted frame slots. Never call in the loop.
    pub(super) fn finish(
        self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame_count: usize,
    ) -> GpuTimingReport {
        let mut report = GpuTimingReport::new(frame_count);
        report.failure = match self.batch {
            Err(reason) => Some(reason),
            Ok(_) if frame_count == 0 => Some("no_measured_frames"),
            Ok(batch) if frame_count > batch.frame_capacity => Some("frame_count_exceeds_capacity"),
            Ok(batch) => {
                // wgpu returns 1.0 if it already normalized the resolved timestamps.
                let period = queue.get_timestamp_period();
                report.period = Some(period);
                match batch.readback(device, queue, frame_count) {
                    Ok(raw) => report.accept(&raw, period).err(),
                    Err(reason) => Some(reason),
                }
            }
        };
        report
    }
}

fn timing_preflight(
    is_macos: bool,
    backend: wgpu::Backend,
    features: wgpu::Features,
    frame_capacity: u64,
) -> Result<u32, &'static str> {
    // On macOS/Vulkan the advertised feature is not safe: the MoltenVK
    // query completion callback has faulted even after bounded readback.
    // Reject before creating any query resources or encoding timestamps.
    if is_macos && backend == wgpu::Backend::Vulkan {
        return Err(MACOS_VULKAN_QUERY_CRASH);
    }
    if !features.contains(wgpu::Features::TIMESTAMP_QUERY) {
        return Err(NO_TIMESTAMP_QUERY);
    }
    query_count(frame_capacity).ok_or("query_capacity_exceeded")
}

fn query_count(frames: u64) -> Option<u32> {
    let count = u32::try_from(frames)
        .ok()?
        .checked_mul(2)?
        .checked_add(FIRST_FRAME_QUERY)?;
    (count <= wgpu::QUERY_SET_MAX_QUERIES).then_some(count)
}

fn frame_query(slot: Option<usize>, capacity: usize) -> Option<u32> {
    match slot {
        None => Some(0),
        Some(slot) if slot < capacity => Some(FIRST_FRAME_QUERY + 2 * slot as u32),
        Some(_) => None,
    }
}

fn render_writes(
    queries: &wgpu::QuerySet,
    begin: Option<u32>,
    end: Option<u32>,
) -> wgpu::RenderPassTimestampWrites<'_> {
    wgpu::RenderPassTimestampWrites {
        query_set: queries,
        beginning_of_pass_write_index: begin,
        end_of_pass_write_index: end,
    }
}

impl QueryBatch {
    fn new(device: &wgpu::Device, frame_capacity: u64, count: u32) -> Self {
        Self {
            frame_capacity: frame_capacity as usize, // bounded by query_count
            queries: device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("GS0 GPU timing (fresh slots)"),
                ty: wgpu::QueryType::Timestamp,
                count,
            }),
            calibration: Calibration::new(device),
        }
    }
}

impl Calibration {
    fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("GS0 GPU timing calibration"),
            source: wgpu::ShaderSource::Wgsl(CALIBRATION_WGSL.into()),
        });
        let work_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("GS0 GPU timing calibration"),
            layout: None,
            module: &shader,
            entry_point: Some("work"),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &[("dependent_rounds", f64::from(PROBE_DEPENDENT_ROUNDS))],
                ..Default::default()
            },
            cache: None,
        });
        let boundary_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("GS0 GPU timing calibration boundaries"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("boundary_vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("boundary_fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: PROBE_BOUNDARY_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let boundary_targets = std::array::from_fn(|_| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("GS0 GPU timing calibration color"),
                    size: wgpu::Extent3d {
                        width: PROBE_BOUNDARY_SIZE,
                        height: PROBE_BOUNDARY_SIZE,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: PROBE_BOUNDARY_FORMAT,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                    texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2),
                })
                .create_view(&wgpu::TextureViewDescriptor::default())
        });
        let scratch = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("GS0 GPU timing calibration scratch"),
            size: u64::from(WORKGROUPS * THREADS_PER_WORKGROUP) * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let work_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("GS0 GPU timing calibration work inputs"),
            layout: &work_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: scratch.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&boundary_targets[0]),
                },
            ],
        });
        let boundary_layout = boundary_pipeline.get_bind_group_layout(0);
        let boundary_binds = std::array::from_fn(|target| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("GS0 GPU timing calibration boundary inputs"),
                layout: &boundary_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: scratch.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&boundary_targets[1 - target]),
                    },
                ],
            })
        });
        Self {
            work_pipeline,
            work_bind,
            boundary_pipeline,
            boundary_binds,
            boundary_targets,
        }
    }

    fn boundary(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: usize,
        timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("GS0 GPU timing calibration boundary"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.boundary_targets[target],
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            occlusion_query_set: None,
            timestamp_writes,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.boundary_pipeline);
        pass.set_bind_group(0, &self.boundary_binds[target], &[]);
        pass.draw(0..3, 0..1);
    }

    fn probe(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        work: u32,
        query: Option<(&wgpu::QuerySet, u32)>,
    ) {
        // B → leading draw → A; the work reads A, then reads/replaces the
        // scratch words on each dispatch. The trailing draw reads A and the
        // words, then writes B (also orders the zero-work and next probes).
        self.boundary(
            encoder,
            0,
            query.map(|(set, index)| render_writes(set, Some(index), None)),
        );
        for _ in 0..work {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("GS0 GPU timing calibration work"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.work_pipeline);
            pass.set_bind_group(0, &self.work_bind, &[]);
            pass.dispatch_workgroups(WORKGROUPS, 1, 1);
        }
        self.boundary(
            encoder,
            1,
            query.map(|(set, index)| render_writes(set, None, Some(index + 1))),
        );
    }
}

impl QueryBatch {
    fn readback(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame_count: usize,
    ) -> Result<Vec<StampPair>, &'static str> {
        let count = query_count(frame_count as u64).ok_or("query_capacity_exceeded")?;
        let deadline = Instant::now() + READBACK_LIMIT;
        // Prime the same draw/compute pipelines, bindings and scratch before
        // sampling the first (zero-payload) probe. This is never a query or a
        // frame sample. The fence keeps any cold work outside the measured
        // boundaries even when a backend can overlap the start of a pass.
        let warmup = scoped_gpu(device, || {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("GS0 GPU timing untimed calibration warm-up"),
            });
            self.calibration
                .probe(&mut encoder, PROBE_WARMUP_DISPATCHES, None);
            queue.submit([encoder.finish()])
        })?
        .ok_or("timing_probe_warmup_submission_rejected")?;
        wait_before(device, warmup, deadline).map_err(|error| match error {
            wgpu::PollError::Timeout => "timing_probe_warmup_timeout",
            _ => "timing_probe_warmup_poll_failed",
        })?;
        remaining_wait(deadline, Instant::now()).ok_or("timing_calibration_timeout")?;

        let calibration = scoped_gpu(device, || {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("GS0 GPU timing final calibration"),
            });
            for (i, work) in PROBE_WORK.into_iter().enumerate() {
                self.calibration.probe(
                    &mut encoder,
                    work,
                    Some((&self.queries, 2 * (1 + i as u32))),
                );
            }
            queue.submit([encoder.finish()])
        })?
        .ok_or("timing_calibration_submission_rejected")?;
        // In particular on Metal, don't resolve the last render counters in
        // the same submission that writes them. Wait only at the batch end.
        wait_before(device, calibration, deadline).map_err(|error| match error {
            wgpu::PollError::Timeout => "timing_calibration_timeout",
            _ => "timing_calibration_poll_failed",
        })?;
        remaining_wait(deadline, Instant::now()).ok_or("timing_readback_timeout")?;

        let size = u64::from(count) * u64::from(wgpu::QUERY_SIZE);
        let (staging, submission) = scoped_gpu(device, || {
            let resolved = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("GS0 GPU timing resolve"),
                size,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("GS0 GPU timing readback"),
                size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("GS0 GPU timing final resolve and copy"),
            });
            encoder.resolve_query_set(&self.queries, 0..count, &resolved, 0);
            encoder.copy_buffer_to_buffer(&resolved, 0, &staging, 0, size);
            (staging, queue.submit([encoder.finish()]))
        })?;
        let submission = submission.ok_or("timing_submission_rejected")?;

        let slice = staging.slice(..);
        let (tx, rx) = mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.try_send(result);
        });
        let result = (|| {
            wait_before(device, submission, deadline).map_err(|error| match error {
                wgpu::PollError::Timeout => "timing_readback_timeout",
                _ => "timing_poll_failed",
            })?;
            // Native Wait delivers the map callback. Never block on the channel.
            rx.try_recv()
                .map_err(|_| "timing_map_callback_missing")?
                .map_err(|_| "timing_map_failed")?;
            let bytes = slice
                .get_mapped_range()
                .map_err(|_| "timing_range_failed")?;
            let (pairs, remainder) = bytes.as_chunks::<PAIR_BYTES>();
            if !remainder.is_empty() {
                return Err("timing_readback_size_mismatch");
            }
            Ok(pairs.iter().map(StampPair::decode).collect())
        })();
        // Also cancels a pending map after the bounded wait fails. The view
        // (if any) has already dropped; submitted buffers are kept by wgpu.
        staging.unmap();
        result
    }
}

fn remaining_wait(deadline: Instant, now: Instant) -> Option<Duration> {
    deadline
        .checked_duration_since(now)
        .filter(|duration| !duration.is_zero())
}

fn wait_before(
    device: &wgpu::Device,
    submission: wgpu::SubmissionIndex,
    deadline: Instant,
) -> Result<(), wgpu::PollError> {
    let timeout = remaining_wait(deadline, Instant::now()).ok_or(wgpu::PollError::Timeout)?;
    device.poll(wgpu::PollType::Wait {
        submission_index: Some(submission),
        timeout: Some(timeout),
    })?;
    Ok(())
}

fn scoped_gpu<T>(device: &wgpu::Device, work: impl FnOnce() -> T) -> Result<T, &'static str> {
    let oom = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let internal = device.push_error_scope(wgpu::ErrorFilter::Internal);
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let output = work();
    let mut cx = Context::from_waker(Waker::noop());
    let mut result = Ok(output);
    for (guard, reason) in [
        (validation, "timing_gpu_validation_error"),
        (internal, "timing_gpu_internal_error"),
        (oom, "timing_gpu_out_of_memory"),
    ] {
        let failure = match pin!(guard.pop()).poll(&mut cx) {
            Poll::Ready(None) => None,
            Poll::Ready(Some(_)) => Some(reason),
            Poll::Pending => Some("timing_gpu_error_scope_pending"),
        };
        if result.is_ok()
            && let Some(failure) = failure
        {
            result = Err(failure);
        }
    }
    result
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct StampPair {
    begin: u64,
    end: u64,
}

impl StampPair {
    fn decode(bytes: &[u8; PAIR_BYTES]) -> Self {
        let (begin, end) = bytes.split_at(wgpu::QUERY_SIZE as usize);
        Self {
            begin: u64::from_le_bytes(begin.try_into().expect("one timestamp")),
            end: u64::from_le_bytes(end.try_into().expect("one timestamp")),
        }
    }

    fn elapsed_ns(self, period: f32) -> Option<u64> {
        if self.begin == 0 || self.end == u64::MAX || !(period.is_finite() && period > 0.0) {
            return None;
        }
        // Subtract integer counters first. Casting absolute clocks to float
        // first can collapse a positive interval into zero at high uptime.
        let delta = self
            .end
            .checked_sub(self.begin)
            .filter(|&ticks| ticks != 0)?;
        if period == 1.0 {
            return Some(delta);
        }
        let ns = (delta as f64 * f64::from(period)).round();
        // `u64::MAX as f64` rounds up to 2^64. Exclude that endpoint, so the
        // saturating float-to-integer cast cannot hide an overflow or zero.
        (1.0..u64::MAX as f64).contains(&ns).then_some(ns as u64)
    }
}

impl fmt::Display for StampPair {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(out, "[{},{}]", self.begin, self.end)
    }
}

pub(super) struct GpuTimingReport {
    /// Same ordering and length as the host's submitted frame samples.
    pub(super) frame_ns: Vec<Option<u64>>,
    failure: Option<&'static str>,
    period: Option<f32>,
    start: Option<StampPair>,
    calibration: Option<[StampPair; PROBE_WORK.len()]>,
    // (frame slot, failing raw pair, preceding pair's end)
    bad_frame: Option<(usize, StampPair, u64)>,
}

impl GpuTimingReport {
    fn new(frame_count: usize) -> Self {
        Self {
            frame_ns: vec![None; frame_count],
            failure: None,
            period: None,
            start: None,
            calibration: None,
            bad_frame: None,
        }
    }

    fn accept(&mut self, raw: &[StampPair], period: f32) -> Result<(), &'static str> {
        let (&start, rest) = raw.split_first().ok_or("timing_readback_size_mismatch")?;
        self.start = Some(start);
        let (probes, frames) = rest
            .split_at_checked(PROBE_WORK.len())
            .ok_or("timing_readback_size_mismatch")?;
        self.calibration = probes.try_into().ok();
        if frames.len() != self.frame_ns.len() {
            return Err("timing_readback_size_mismatch");
        }
        if !(period.is_finite() && period > 0.0) {
            return Err("invalid_timestamp_period");
        }
        start.elapsed_ns(period).ok_or("invalid_run_start_marker")?;
        validate_calibration(start.end, probes, period)?;

        let mut last = start.end;
        let tail_start = probes[0].begin;
        for (slot, (pair, value)) in frames.iter().zip(&mut self.frame_ns).enumerate() {
            let result = pair
                .elapsed_ns(period)
                .ok_or("invalid_frame_marker")
                .and_then(|ns| {
                    if pair.begin < last || pair.end > tail_start {
                        Err("frame_marker_order_or_staleness")
                    } else {
                        Ok(ns)
                    }
                });
            match result {
                Ok(ns) => {
                    *value = Some(ns);
                    last = pair.end;
                }
                Err(reason) => {
                    self.bad_frame = Some((slot, *pair, last));
                    // Do not select a favorable prefix from a suspect clock.
                    self.frame_ns.fill(None);
                    return Err(reason);
                }
            }
        }
        Ok(())
    }
}

fn validate_calibration(
    mut last: u64,
    probes: &[StampPair],
    period: f32,
) -> Result<(), &'static str> {
    let mut min = [u64::MAX; 3];
    let mut max = [0; 3];
    for (&work, &pair) in PROBE_WORK.iter().zip(probes) {
        let ns = pair
            .elapsed_ns(period)
            .ok_or("invalid_calibration_marker")?;
        if pair.begin < last {
            return Err("calibration_marker_order_or_staleness");
        }
        last = pair.end;
        let level = match work {
            0 => 0,
            1 => 1,
            _ => 2,
        };
        min[level] = min[level].min(ns);
        max[level] = max[level].max(ns);
    }
    let one_min_net = min[1].saturating_sub(max[0]);
    let one_max_net = max[1].saturating_sub(min[0]);
    let eight_min_net = min[2].saturating_sub(max[0]);
    if one_min_net < MIN_ONE_OVER_ZERO_NS
        || min[2] <= max[1]
        || u128::from(eight_min_net) < MIN_EIGHT_TO_ONE_NET_RATIO * u128::from(one_max_net)
    {
        return Err("calibration_work_not_distinguished");
    }
    Ok(())
}

fn write_optional(out: &mut fmt::Formatter<'_>, value: Option<impl fmt::Display>) -> fmt::Result {
    match value {
        Some(value) => write!(out, "{value}"),
        None => out.write_str("null"),
    }
}

/// JSON object for run_end. Raw wgpu resolve words are retained even on a
/// calibration failure; probe deltas are diagnostics, never frame samples.
impl fmt::Display for GpuTimingReport {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        let status = match self.failure {
            None => "valid",
            Some(NO_TIMESTAMP_QUERY | MACOS_VULKAN_QUERY_CRASH) => "unsupported",
            Some(_) => "invalid",
        };
        write!(out, "{{\"status\":\"{status}\",\"reason\":")?;
        if let Some(reason) = self.failure {
            write!(out, "\"{reason}\"")?;
        } else {
            out.write_str("null")?;
        }
        write!(
            out,
            ",\"scope\":\"scene_draw_ssao_lighting_optional_aa; window_adds_optional_overlay_and_blit\",\
             \"method\":\"first_scene_render_pass_begin_to_terminal_render_pass_end\",\
             \"extra_frame_passes\":0,\"timestamp_sampling_overhead_not_subtracted\":true,\
             \"gpu_dependency_stalls_included\":true,\
             \"not_bracketed\":[\"cpu_prepare\",\"upload_commands\",\"cpu_submit\",\"capture_copy\",\"present\",\"readback\"],\
             \"readback_method\":\"untimed_probe_warmup_submit_wait_then_calibration_submit_wait_then_resolve_copy_submit_map\",\
             \"readback_timeout_ms\":{},\"timestamp_period_ns\":",
            READBACK_LIMIT.as_millis(),
        )?;
        write_optional(out, self.period.filter(|p| p.is_finite()))?;
        out.write_str(",\"run_start_raw\":")?;
        write_optional(out, self.start)?;
        write!(
            out,
            ",\"probe_dispatch_workgroups\":{WORKGROUPS},\"probe_threads_per_workgroup\":{THREADS_PER_WORKGROUP},\
             \"probe_dependent_rounds_per_thread\":{PROBE_DEPENDENT_ROUNDS},\
             \"probe_boundary_extent_px\":[{PROBE_BOUNDARY_SIZE},{PROBE_BOUNDARY_SIZE}],\
             \"probe_boundaries\":\"two_texture_dependent_render_passes_bracket_payload_dispatches\",\
             \"probe_pipeline_warmup\":{{\"dispatches\":{PROBE_WARMUP_DISPATCHES},\"boundary_passes\":2,\
             \"timestamp_queries\":false,\"ordering\":\"separate_submit_wait_before_scored_probes\"}},\
             \"min_one_over_zero_ns\":{MIN_ONE_OVER_ZERO_NS},\
             \"min_eight_to_one_net_ratio\":{MIN_EIGHT_TO_ONE_NET_RATIO},\"calibration\":[",
        )?;
        if let Some(probes) = self.calibration {
            for (i, (work, pair)) in PROBE_WORK.into_iter().zip(probes).enumerate() {
                if i != 0 {
                    out.write_str(",")?;
                }
                write!(
                    out,
                    "{{\"dispatches\":{work},\"raw\":{pair},\"delta_ns_unvalidated\":"
                )?;
                write_optional(out, self.period.and_then(|period| pair.elapsed_ns(period)))?;
                out.write_str("}")?;
            }
        }
        out.write_str("],\"first_invalid_frame\":")?;
        if let Some((slot, pair, last)) = self.bad_frame {
            write!(
                out,
                "{{\"slot\":{slot},\"raw\":{pair},\"previous_end_raw\":{last}}}"
            )?;
        } else {
            out.write_str("null")?;
        }
        let valid = self
            .frame_ns
            .iter()
            .filter(|sample| sample.is_some())
            .count();
        write!(
            out,
            ",\"valid_frames\":{valid},\"missing_frames\":{}}}",
            self.frame_ns.len() - valid
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FRAME_COUNT: usize = 3;
    const START_TICK: u64 = (1 << 54) + 1;

    fn pair(begin: u64, elapsed: u64) -> StampPair {
        StampPair {
            begin,
            end: begin + elapsed,
        }
    }

    fn batch(work_ticks: [u64; 3]) -> [StampPair; FIRST_FRAME_PAIR + FRAME_COUNT] {
        let start = pair(START_TICK, 2_000);
        let frames = [
            pair(start.end + 10, 40),
            pair(start.end + 100, 60),
            pair(start.end + 200, 80),
        ];
        let mut last = frames[2].end;
        let probes = PROBE_WORK.map(|work| {
            let level = match work {
                0 => 0,
                1 => 1,
                _ => 2,
            };
            let probe = pair(last + 20, work_ticks[level]);
            last = probe.end;
            probe
        });
        std::array::from_fn(|i| match i {
            0 => start,
            1..FIRST_FRAME_PAIR => probes[i - 1],
            _ => frames[i - FIRST_FRAME_PAIR],
        })
    }

    fn assess(raw: &[StampPair], period: f32) -> GpuTimingReport {
        let mut report = GpuTimingReport::new(FRAME_COUNT);
        report.period = Some(period);
        report.failure = report.accept(raw, period).err();
        report
    }

    #[test]
    fn calibrated_frames_keep_slot_order_and_convert_only_differences() {
        let raw = batch([100, 2_400, 17_000]);
        let report = assess(&raw, 2.5);
        assert_eq!(report.failure, None);
        assert_eq!(report.frame_ns, [Some(100), Some(150), Some(200)]);
        assert_eq!(report.start, Some(raw[0]));
        assert_eq!(report.calibration.unwrap(), raw[1..FIRST_FRAME_PAIR]);
    }

    #[test]
    fn calibration_rejects_flat_unresolved_and_under_separated_work() {
        for levels in [
            [0, 0, 0],
            [100, 100, 100],
            [100, 1_099, 10_000],
            [100, 2_000, 3_000],
        ] {
            let raw = batch(levels);
            let report = assess(&raw, 1.0);
            let reason = if levels[0] == 0 {
                "invalid_calibration_marker"
            } else {
                "calibration_work_not_distinguished"
            };
            assert_eq!(report.failure, Some(reason), "{levels:?}");
            assert_eq!(report.frame_ns, [None; FRAME_COUNT]);
            assert_eq!(report.calibration.unwrap(), raw[1..FIRST_FRAME_PAIR]);
        }
        let mut raw = batch([100, 2_400, 17_000]);
        raw[2].end = raw[2].begin + 100; // only one one-dispatch sample overlaps the zero level
        assert_eq!(
            assess(&raw, 1.0).failure,
            Some("calibration_work_not_distinguished")
        );
    }

    #[test]
    fn calibration_rejects_duplicate_and_partly_unwritten_slots() {
        let mut raw = batch([100, 2_400, 17_000]);
        raw[2] = raw[1];
        assert_eq!(
            assess(&raw, 1.0).failure,
            Some("calibration_marker_order_or_staleness")
        );
        raw[2].end = 0;
        assert_eq!(
            assess(&raw, 1.0).failure,
            Some("invalid_calibration_marker")
        );
        raw[0] = pair(0, 0);
        assert_eq!(assess(&raw, 1.0).failure, Some("invalid_run_start_marker"));
    }

    #[test]
    fn expired_duplicate_future_and_inverted_frames_invalidate_the_batch() {
        let raw = batch([100, 2_400, 17_000]);
        let second = raw[FIRST_FRAME_PAIR + 1];
        let cases = [
            (
                pair(raw[0].begin - 100, 80),
                "frame_marker_order_or_staleness",
            ),
            (raw[FIRST_FRAME_PAIR], "frame_marker_order_or_staleness"),
            (pair(raw[1].begin, 1), "frame_marker_order_or_staleness"),
            (
                StampPair {
                    begin: second.end,
                    end: second.begin,
                },
                "invalid_frame_marker",
            ),
            (pair(0, 0), "invalid_frame_marker"),
        ];
        for (bad, reason) in cases {
            let mut readback = raw;
            readback[FIRST_FRAME_PAIR + 1] = bad;
            let report = assess(&readback, 1.0);
            assert_eq!(report.failure, Some(reason));
            assert_eq!(report.frame_ns, [None; FRAME_COUNT]);
            assert_eq!(report.bad_frame, Some((1, bad, raw[FIRST_FRAME_PAIR].end)));
        }
    }

    #[test]
    fn checked_query_capacity_and_elapsed_ns_reject_bad_values() {
        let max_frames = u64::from((wgpu::QUERY_SET_MAX_QUERIES - FIRST_FRAME_QUERY) / 2);
        assert_eq!(query_count(max_frames), Some(wgpu::QUERY_SET_MAX_QUERIES));
        assert_eq!(query_count(max_frames + 1), None);
        assert_eq!(query_count(u64::MAX), None);
        assert_eq!(query_count(1 << 31), None);
        let mut bytes = [0; PAIR_BYTES];
        bytes[..8].copy_from_slice(&START_TICK.to_le_bytes());
        bytes[8..].copy_from_slice(&(START_TICK + 1).to_le_bytes());
        assert_eq!(StampPair::decode(&bytes), pair(START_TICK, 1));
        assert_eq!(pair(START_TICK, 1).elapsed_ns(2.5), Some(3));
        assert_eq!(pair(START_TICK, 1).elapsed_ns(0.25), None);
        for period in [0.0, -1.0, f32::INFINITY, f32::NAN] {
            assert_eq!(pair(START_TICK, 1).elapsed_ns(period), None);
            assert_eq!(
                assess(&batch([100, 2_400, 17_000]), period).failure,
                Some("invalid_timestamp_period")
            );
        }
        assert_eq!(pair(1, u64::MAX - 2).elapsed_ns(3.0), None);
        assert_eq!(pair(1, u64::MAX - 1).elapsed_ns(1.0), None); // backend error sentinel
        let raw = batch([100, 2_400, 17_000]);
        assert_eq!(
            assess(&raw[..raw.len() - 1], 1.0).failure,
            Some("timing_readback_size_mismatch")
        );
    }

    #[test]
    fn macos_vulkan_rejects_timing_even_when_timestamp_query_is_advertised() {
        use wgpu::{Backend, Features};

        let features = Features::TIMESTAMP_QUERY;
        for unavailable_features in [features, Features::empty()] {
            let reason = timing_preflight(true, Backend::Vulkan, unavailable_features, 3)
                .expect_err("macOS Vulkan must not create a query set");
            assert_eq!(reason, MACOS_VULKAN_QUERY_CRASH);
            let timing = GpuTiming { batch: Err(reason) };
            for slot in [None, Some(0)] {
                assert!(timing.render_begin(slot).is_none());
                assert!(timing.render_end(slot).is_none());
            }
            let mut report = GpuTimingReport::new(3);
            report.failure = timing.batch.err();
            assert_eq!(report.frame_ns, [None; 3]);
            assert!(report.to_string().starts_with(&format!(
                "{{\"status\":\"unsupported\",\"reason\":\"{MACOS_VULKAN_QUERY_CRASH}\""
            )));
        }
        assert_eq!(
            timing_preflight(true, Backend::Metal, features, 3),
            Ok(FIRST_FRAME_QUERY + 6)
        );
        assert_eq!(
            timing_preflight(false, Backend::Vulkan, features, 3),
            Ok(FIRST_FRAME_QUERY + 6)
        );
        assert_eq!(
            timing_preflight(false, Backend::Vulkan, Features::empty(), 3),
            Err(NO_TIMESTAMP_QUERY)
        );
    }

    #[test]
    fn endpoint_slots_separate_warmup_probes_and_bounded_frame_range() {
        assert_eq!(frame_query(None, 3), Some(0));
        assert_eq!(frame_query(Some(0), 3), Some(FIRST_FRAME_QUERY));
        assert_eq!(frame_query(Some(2), 3), Some(FIRST_FRAME_QUERY + 4));
        assert_eq!(frame_query(Some(3), 3), None);
    }

    #[test]
    fn warmup_calibration_and_map_waits_consume_one_tail_budget() {
        let start = Instant::now();
        let deadline = start + READBACK_LIMIT;
        assert_eq!(remaining_wait(deadline, start), Some(READBACK_LIMIT));
        assert_eq!(
            remaining_wait(deadline, start + Duration::from_secs(3)),
            Some(Duration::from_secs(7))
        );
        assert_eq!(
            remaining_wait(deadline, start + Duration::from_secs(9)),
            Some(Duration::from_secs(1))
        );
        assert_eq!(remaining_wait(deadline, deadline), None);
        assert_eq!(
            remaining_wait(deadline, deadline + Duration::from_millis(1)),
            None
        );
    }

    #[test]
    fn raw_calibration_remains_in_invalid_json() {
        let raw = batch([100, 100, 100]);
        let report = assess(&raw, 1.0);
        let json = report.to_string();
        assert!(json.starts_with(
            "{\"status\":\"invalid\",\"reason\":\"calibration_work_not_distinguished\""
        ));
        assert_eq!(json.matches("\"delta_ns_unvalidated\":100").count(), 9);
        assert!(json.contains("\"probe_pipeline_warmup\":{\"dispatches\":1,\"boundary_passes\":2,\"timestamp_queries\":false,\"ordering\":\"separate_submit_wait_before_scored_probes\"}"));
        assert!(json.contains("\"probe_dependent_rounds_per_thread\":1024"));
        assert!(json.contains(&format!("\"run_start_raw\":{}", raw[0])));
        assert!(json.contains(&format!("\"dispatches\":8,\"raw\":{}", raw[3])));
        assert!(json.ends_with("\"valid_frames\":0,\"missing_frames\":3}"));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn calibration_shader_validates_and_preserves_boundary_dependencies_without_a_device() {
        use naga::valid::GlobalUse;
        use wgpu::naga;

        let module = naga::front::wgsl::parse_str(CALIBRATION_WGSL)
            .unwrap_or_else(|error| panic!("{}", error.emit_to_string(CALIBRATION_WGSL)));
        let info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap();
        assert_eq!(
            module.entry_points[0].workgroup_size,
            [THREADS_PER_WORKGROUP, 1, 1]
        );
        let uses = |entry: &str, binding: u32| {
            let entry = module
                .entry_points
                .iter()
                .position(|ep| ep.name == entry)
                .unwrap();
            let (global, _) = module
                .global_variables
                .iter()
                .find(|(_, global)| {
                    global
                        .binding
                        .as_ref()
                        .is_some_and(|resource| resource.binding == binding)
                })
                .unwrap();
            info.get_entry_point(entry)[global]
        };
        assert!(uses("work", 0).contains(GlobalUse::READ | GlobalUse::WRITE));
        assert!(uses("work", 1).contains(GlobalUse::READ));
        assert!(uses("boundary_vs", 2).contains(GlobalUse::READ));
        assert!(uses("boundary_vs", 3).contains(GlobalUse::READ));

        for entry in &module.entry_points {
            let mut constants = naga::back::PipelineConstants::default();
            if entry.stage == naga::ShaderStage::Compute {
                constants.insert("dependent_rounds".into(), f64::from(PROBE_DEPENDENT_ROUNDS));
            }
            let (specialized, _) = naga::back::pipeline_constants::process_overrides(
                &module,
                &info,
                Some((entry.stage, &entry.name)),
                &constants,
            )
            .unwrap();
            // Naga retains declarations but resolves the expressions that
            // refer to them. Verify the selected entry and actual value.
            let selected = &specialized.entry_points[0];
            assert_eq!(specialized.entry_points.len(), 1);
            assert_eq!(selected.name, entry.name);
            assert!(
                specialized
                    .global_expressions
                    .iter()
                    .chain(selected.function.expressions.iter())
                    .all(|(_, expr)| !matches!(expr, naga::Expression::Override(_)))
            );
            if entry.stage == naga::ShaderStage::Compute {
                let (_, dependent_rounds) = specialized
                    .constants
                    .iter()
                    .find(|(_, constant)| constant.name.as_deref() == Some("dependent_rounds"))
                    .expect("resolved dispatch workload constant");
                assert!(matches!(
                    specialized.global_expressions[dependent_rounds.init],
                    naga::Expression::Literal(naga::Literal::U32(rounds))
                        if rounds == PROBE_DEPENDENT_ROUNDS
                ));
            }
        }
    }
}

//! 实际 compute pass 的 end→end；包含尾标记与排序开销，不是纯 copy 时间。

use super::Result;
use bootstarp_render::OffscreenDevice;
use std::{
    collections::VecDeque,
    num::NonZeroU64,
    sync::mpsc,
    time::{Duration, Instant},
};
use wgpu::{BufferUsages as Usage, util::DeviceExt};

const TIMEOUT: Duration = Duration::from_secs(30);

pub fn wait(gpu: &OffscreenDevice, producer: wgpu::SubmissionIndex) -> Result<()> {
    gpu.device.poll(wgpu::PollType::Wait {
        submission_index: Some(producer),
        timeout: Some(TIMEOUT),
    })?;
    Ok(())
}

fn buffer(gpu: &OffscreenDevice, label: &str, size: u64, usage: Usage) -> wgpu::Buffer {
    gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    })
}

fn read_buffer(
    gpu: &OffscreenDevice,
    buf: &wgpu::Buffer,
    sub: wgpu::SubmissionIndex,
) -> Result<Vec<u8>> {
    let slice = buf.slice(..);
    let (tx, rx) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    wait(gpu, sub)?;
    rx.recv_timeout(TIMEOUT)??;
    let bytes = slice.get_mapped_range()?.to_vec();
    buf.unmap();
    Ok(bytes)
}

pub struct Timeline {
    pub queries: wgpu::QuerySet,
    pub period_ns: f64,
    count: u32,
    resolved: wgpu::Buffer,
    mapped: wgpu::Buffer,
}

impl Timeline {
    pub fn new(gpu: &OffscreenDevice, query_count: u32) -> Result<Self> {
        if !(1..=wgpu::QUERY_SET_MAX_QUERIES).contains(&query_count) {
            return Err(format!("invalid timestamp query count: {query_count}").into());
        }
        if !gpu
            .device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
        {
            return Err("the device lacks TIMESTAMP_QUERY".into());
        }
        let period_ns = f64::from(gpu.queue.get_timestamp_period());
        if !period_ns.is_finite() || period_ns <= 0.0 {
            return Err(format!("invalid timestamp period: {period_ns}").into());
        }
        let queries = gpu.device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("E2 unique producer timestamps"),
            ty: wgpu::QueryType::Timestamp,
            count: query_count,
        });
        let size = u64::from(query_count) * u64::from(wgpu::QUERY_SIZE);
        Ok(Self {
            queries,
            period_ns,
            count: query_count,
            resolved: buffer(
                gpu,
                "E2 timestamp resolve",
                size,
                Usage::QUERY_RESOLVE | Usage::COPY_SRC,
            ),
            mapped: buffer(
                gpu,
                "E2 timestamp readback",
                size,
                Usage::MAP_READ | Usage::COPY_DST,
            ),
        })
    }

    /// 不能把 resolve 放进 producer：MoltenVK 可能读到旧值。整批只做一次读回，保留原始 tick。
    pub fn read(&self, gpu: &OffscreenDevice, producer: wgpu::SubmissionIndex) -> Result<Vec<u64>> {
        wait(gpu, producer)?;
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("E2 timestamp resolve after final producer completion"),
            });
        encoder.resolve_query_set(&self.queries, 0..self.count, &self.resolved, 0);
        encoder.copy_buffer_to_buffer(&self.resolved, 0, &self.mapped, 0, Some(self.mapped.size()));
        let sub = gpu
            .queue
            .submit([encoder.finish()])
            .ok_or("E2 timestamp readback submission failed")?;
        let bytes = read_buffer(gpu, &self.mapped, sub)?;
        let (words, tail) = bytes.as_chunks::<8>();
        if !tail.is_empty() || words.len() != self.count as usize {
            return Err("timestamp readback missing words".into());
        }
        Ok(words.iter().copied().map(u64::from_le_bytes).collect())
    }
}

const MIB: u64 = 1024 * 1024;
const CASES: [u64; 3] = [0, MIB, 32 * MIB];
const WARMUP: u32 = 8;
const BATCH: u32 = 24;
const WALL_TRIALS: usize = 7;
const MASK: u32 = 0x9e37_79b9;
const CONTENT: [u32; 3] = [0, 0x0102_0304, 0x1122_3344];

struct CopyBracket {
    src: wgpu::Buffer,
    dst: wgpu::Buffer,
    sink: wgpu::Buffer,
    pipeline: wgpu::ComputePipeline,
    groups: [wgpu::BindGroup; CASES.len()],
}

impl CopyBracket {
    fn new(gpu: &OffscreenDevice) -> Result<Self> {
        let capacity = CASES[CASES.len() - 1];
        let limits = gpu.device.limits();
        if capacity > limits.max_buffer_size || capacity > limits.max_storage_buffer_binding_size {
            return Err("timestamp calibration needs a 32 MiB storage binding".into());
        }
        let mut data = vec![0xa5; capacity as usize];
        for (&bytes, &word) in CASES[1..].iter().zip(&CONTENT[1..]) {
            let end = bytes as usize;
            data[end - 4..end].copy_from_slice(&word.to_le_bytes());
        }
        let src = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("E2 calibration populated copy source"),
                contents: &data,
                usage: Usage::COPY_SRC,
            });
        let dst = buffer(
            gpu,
            "E2 calibration copy destination",
            capacity,
            Usage::COPY_DST | Usage::STORAGE,
        );
        let sink = buffer(
            gpu,
            "E2 calibration marker sink",
            4,
            Usage::STORAGE | Usage::COPY_SRC,
        );
        let shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("E2 executed copy marker"),
                source: wgpu::ShaderSource::Wgsl(
                    format!(
                        r#"
@group(0) @binding(0) var<storage, read> dst: array<u32>;
@group(0) @binding(1) var<storage, read_write> sink: u32;
@compute @workgroup_size(1) fn mark() {{
    sink = dst[arrayLength(&dst) - 1u] ^ {MASK}u;
}}
"#
                    )
                    .into(),
                ),
            });
        let pipeline = gpu
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("E2 executed copy marker"),
                layout: None,
                module: &shader,
                entry_point: Some("mark"),
                compilation_options: Default::default(),
                cache: None,
            });
        let layout = pipeline.get_bind_group_layout(0);
        let groups = CASES.map(|bytes| {
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("E2 copy marker reads the last copied word"),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &dst,
                            offset: 0,
                            size: NonZeroU64::new(bytes.max(4)),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: sink.as_entire_binding(),
                    },
                ],
            })
        });
        Ok(Self {
            src,
            dst,
            sink,
            pipeline,
            groups,
        })
    }

    fn mark(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        case: usize,
        stamp: Option<(&wgpu::QuerySet, u32)>,
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("E2 calibration executed end marker"),
            timestamp_writes: stamp.map(|(query_set, index)| wgpu::ComputePassTimestampWrites {
                query_set,
                beginning_of_pass_write_index: None,
                end_of_pass_write_index: Some(index),
            }),
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.groups[case], &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }

    fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        case: usize,
        stamps: Option<(&wgpu::QuerySet, u32)>,
    ) {
        self.mark(encoder, case, stamps);
        let bytes = CASES[case];
        if bytes != 0 {
            encoder.copy_buffer_to_buffer(&self.src, 0, &self.dst, 0, Some(bytes));
        }
        self.mark(encoder, case, stamps.map(|(queries, i)| (queries, i + 1)));
    }
}

fn median<T: Ord + Copy>(values: &mut [T]) -> T {
    values.sort_unstable();
    values[(values.len() - 1) / 2]
}

pub fn calibration(gpu: &OffscreenDevice, per_submission: bool) -> Result<()> {
    let clock = Timeline::new(gpu, CASES.len() as u32 * BATCH * 2)?;
    let work = CopyBracket::new(gpu)?;
    let topology = if per_submission {
        "one-bracket-per-submit"
    } else {
        "one-command-buffer"
    };
    println!("timestamp_calibration_topology topology={topology}");
    let sink_readback = buffer(
        gpu,
        "E2 calibration sink readback",
        4,
        Usage::COPY_DST | Usage::MAP_READ,
    );
    let encoder = || {
        gpu.device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("E2 timestamp calibration"),
            })
    };
    for (case, &content) in CONTENT.iter().enumerate() {
        let mut e = encoder();
        for _ in 0..WARMUP {
            work.encode(&mut e, case, None);
        }
        e.copy_buffer_to_buffer(&work.sink, 0, &sink_readback, 0, Some(4));
        let sub = gpu
            .queue
            .submit([e.finish()])
            .ok_or("E2 timestamp calibration warmup submission failed")?;
        let bytes = read_buffer(gpu, &sink_readback, sub)?;
        if bytes != (content ^ MASK).to_le_bytes() {
            return Err(format!("unreliable timestamp calibration: marker observed wrong destination data for {} bytes", CASES[case]).into());
        }
    }

    let prepare_batch = |cases: &[usize], timed: bool| {
        let mut commands = Vec::new();
        let mut e = encoder();
        for &case in cases {
            for j in 0..BATCH {
                let s = timed.then_some((&clock.queries, (case as u32 * BATCH + j) * 2));
                if per_submission {
                    let mut single = encoder();
                    work.encode(&mut single, case, s);
                    commands.push(single.finish());
                } else {
                    work.encode(&mut e, case, s);
                }
            }
        }
        if !per_submission {
            commands.push(e.finish());
        }
        commands
    };
    let submit_batch = |commands: Vec<wgpu::CommandBuffer>| -> Result<wgpu::SubmissionIndex> {
        let mut pending = VecDeque::with_capacity(super::IN_FLIGHT);
        for command in commands {
            if pending.len() == super::IN_FLIGHT {
                wait(gpu, pending.pop_front().unwrap())?;
            }
            let sub = gpu
                .queue
                .submit([command])
                .ok_or("E2 timestamp calibration batch submission failed")?;
            pending.push_back(sub);
        }
        Ok(pending.pop_back().expect("nonempty calibration batch"))
    };
    let ticks = clock.read(gpu, submit_batch(prepare_batch(&[0, 1, 2], true))?)?;
    if ticks.contains(&0) || ticks.contains(&u64::MAX) || ticks.windows(2).any(|p| p[0] > p[1]) {
        return Err(format!(
            "unreliable timestamp calibration: invalid or reversed ticks {ticks:?}"
        )
        .into());
    }
    let mut gpu_ns = [0.0; CASES.len()];
    let mut wall_ns = [[0; WALL_TRIALS]; CASES.len()];
    for trial in 0..WALL_TRIALS {
        for shift in 0..CASES.len() {
            let case = (trial + shift) % CASES.len();
            let commands = prepare_batch(&[case], false);
            let start = Instant::now();
            wait(gpu, submit_batch(commands)?)?;
            wall_ns[case][trial] = start.elapsed().as_nanos();
        }
    }
    let mut wall_ns_per_bracket = [0.0; CASES.len()];
    for (case, &bytes) in CASES.iter().enumerate() {
        let start = case * BATCH as usize * 2;
        let raw = &ticks[start..start + BATCH as usize * 2];
        let mut span: Vec<_> = raw.chunks_exact(2).map(|p| p[1] - p[0]).collect();
        if span.contains(&0) {
            return Err(format!("unreliable timestamp calibration: empty end→end span for {bytes} bytes; ticks={raw:?}").into());
        }
        gpu_ns[case] = median(&mut span) as f64 * clock.period_ns;
        wall_ns_per_bracket[case] = median(&mut wall_ns[case]) as f64 / f64::from(BATCH);
        println!(
            "timestamp_calibration copy_bytes={bytes} timestamp_period_ns={} warmup_brackets={WARMUP} brackets_per_batch={BATCH} gpu_end_to_end_p50_ns={:.3} min_ns={:.3} max_ns={:.3} wall_queryless_batch_amortized_p50_ns={:.3} wall_batch_ns={:?} ticks={raw:?}",
            clock.period_ns,
            gpu_ns[case],
            span[0] as f64 * clock.period_ns,
            span[span.len() - 1] as f64 * clock.period_ns,
            wall_ns_per_bracket[case],
            wall_ns[case],
        );
    }
    let gpu_scale = gpu_ns[2] / gpu_ns[1];
    let wall_scale = wall_ns_per_bracket[2] / wall_ns_per_bracket[1];
    let reliable =
        gpu_scale.is_finite() && wall_scale.is_finite() && gpu_scale >= 3.0 && wall_scale >= 3.0;
    println!(
        "timestamp_calibration_scale large_to_small_gpu={gpu_scale:.3} large_to_small_queryless_wall={wall_scale:.3} reliable={reliable}"
    );
    if !reliable {
        return Err("unreliable timestamp calibration: 32 MiB / 1 MiB below 3× in the GPU bracket or queryless completion wall clock".into());
    }
    Ok(())
}

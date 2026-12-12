use std::{
    collections::VecDeque,
    sync::{Arc, OnceLock, mpsc},
    time::{Duration, Instant},
};

use bytemuck::{Pod, Zeroable};
use glam::IVec3;
use voxel::ModelVersion;
use wgpu::util::DeviceExt;

#[path = "m1_bridge.rs"]
mod m1_bridge;

use super::{
    BANKS, Error, PoolConfig, PoolUsage, RETIRE_FRAMES,
    arena::Span,
    image::{Host, Initial, LocatedNode16, Node16Record, PUBLISH, Plan, Undo},
    scatter::{ComputeScatter, GuardStatus, Staged},
};

const TIMEOUT: Duration = Duration::from_secs(30);
const LABELS: [&str; BANKS] = [
    "E2 node pool",
    "E2 brick header pool",
    "E2 payload 0",
    "E2 payload 1",
    "E2 payload 2",
];

#[derive(Clone, Debug)]
pub struct Ticket {
    pub index: wgpu::SubmissionIndex,
    pub submitted_at: Instant,
    done: Arc<OnceLock<Instant>>,
}
impl Ticket {
    /// CPU 观察回调的时刻，不是 GPU timestamp，也不是 scanout。
    pub fn observed_done(&self) -> Option<Instant> {
        self.done.get().copied()
    }
    fn after_submit(
        queue: &wgpu::Queue,
        index: wgpu::SubmissionIndex,
        submitted_at: Instant,
    ) -> Self {
        let done = Arc::new(OnceLock::new());
        let signal = done.clone();
        queue.on_submitted_work_done(move || {
            let _ = signal.set(Instant::now());
        });
        Self {
            index,
            submitted_at,
            done,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct LoadTimings {
    pub derive: Duration,
    pub prepare: Duration,
    pub encode: Duration,
    pub submit: Duration,
    pub callback_total: Duration,
    pub upload_bytes: [u64; BANKS],
}

#[derive(Clone, Copy, Debug)]
pub struct EditTimings {
    pub frame: u64,
    pub revision: u64,
    pub maintain: Duration,
    pub derive: Duration,
    pub stage: Duration,
    pub encode: Duration,
    pub submit: Duration,
    pub commit_cpu: Duration,
    pub candidate_bricks: usize,
    pub dirty_bricks: usize,
    pub upload_bytes: [u64; BANKS],
    pub ingress_bytes: u64,
    pub explicit_staging_bytes: u64,
    pub receipt_bytes: u64,
    pub copy_commands: usize,
    pub scatter_dispatches: usize,
    pub scatter_descriptors: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EditUpload {
    #[default]
    CopyRuns,
    ComputeScatter,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct ProbePoint {
    position_inline: [i32; 4],
    record: Node16Record,
}
impl ProbePoint {
    pub fn tree(at: IVec3) -> Self {
        Self {
            position_inline: [at.x, at.y, at.z, 0],
            record: Node16Record::EMPTY,
        }
    }
    /// Audit only: the caller must prove this inline record still refers to the
    /// same unaffected Node16 child table. Do not pass stale edited records.
    pub fn inline(at: IVec3, record: Node16Record) -> Self {
        Self {
            position_inline: [at.x, at.y, at.z, 1],
            record,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct ProbeValue {
    pub raw: u32,
    revision_lo: u32,
    revision_hi: u32,
    _reserved: u32,
}
impl ProbeValue {
    pub const fn revision(self) -> u64 {
        self.revision_lo as u64 | ((self.revision_hi as u64) << 32)
    }
}

pub struct ProbeBatch {
    id: wgpu::BindGroupLayout,
    group: wgpu::BindGroup,
    output: wgpu::Buffer,
    count: u32,
}

#[derive(Clone, Copy)]
pub struct ProbeStamp<'a> {
    pub query_set: &'a wgpu::QuerySet,
    pub first: u32,
}

struct Retired {
    not_before: u64,
    ticket: Ticket,
    spans: Vec<Span>,
}

struct Guarded {
    frame: u64,
    target: u64,
    receipt: GuardStatus,
    undo: Undo,
}

enum UploadStage {
    Runs {
        buffer: wgpu::Buffer,
        bases: [u64; BANKS],
        data_bytes: u64,
    },
    Scatter(Staged),
}

/// Single submitting owner. All consumers of these arena buffers must execute on
/// this device's same queue; a previous frame must be submitted before `edit`.
/// No raw buffers are exposed, and no baked reference into a parent table is retained.
pub struct GpuTree {
    pub(super) device: wgpu::Device,
    pub(super) queue: wgpu::Queue,
    pub(super) buffers: [wgpu::Buffer; BANKS],
    pub(super) cap: PoolConfig,
    pub(super) host: Host,
    frame: u64,
    retired: VecDeque<Retired>,
    retired_bytes: [u64; BANKS],
    reclaimed_bytes: [u64; BANKS],
    scatter: Option<ComputeScatter>,
    guarded: VecDeque<Guarded>,
    guard_map_error: Option<String>,
    receipts: [u64; 2], // confirmed transactions, rejected suffixes
    pool_group: wgpu::BindGroup,
    probe_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
}

pub(super) fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

pub(super) fn wait(device: &wgpu::Device, index: wgpu::SubmissionIndex) -> Result<(), Error> {
    device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(index),
            timeout: Some(TIMEOUT),
        })
        .map_err(|e| Error::Gpu(e.to_string()))?;
    Ok(())
}

pub(super) fn request_map(
    buffer: &wgpu::Buffer,
) -> mpsc::Receiver<Result<(), wgpu::BufferAsyncError>> {
    let (tx, rx) = mpsc::channel();
    buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    rx
}

pub(super) fn receive_map(
    rx: mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
) -> Result<(), Error> {
    rx.recv_timeout(TIMEOUT)
        .map_err(|e| Error::Gpu(e.to_string()))?
        .map_err(|e| Error::Gpu(e.to_string()))
}

impl GpuTree {
    pub fn load(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cap: PoolConfig,
        snapshot: Arc<ModelVersion>,
    ) -> Result<(Self, LoadTimings), Error> {
        Self::load_with_upload(device, queue, cap, snapshot, EditUpload::CopyRuns)
    }

    pub fn load_with_upload(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cap: PoolConfig,
        snapshot: Arc<ModelVersion>,
        upload: EditUpload,
    ) -> Result<(Self, LoadTimings), Error> {
        cap.validate()?;
        let limits = device.limits();
        let limit = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        for (bank, bytes) in cap.bytes().into_iter().enumerate() {
            if bytes > limit {
                return Err(Error::DeviceLimit { bank, bytes, limit });
            }
        }
        if limits.max_storage_buffers_per_shader_stage < 7 || limits.max_bind_groups < 2 {
            return Err(Error::UnsupportedDevice(
                "probe needs 7 storage bindings in 2 groups",
            ));
        }
        let start = Instant::now();
        let initial = Initial::build(&snapshot, cap)?;
        let derived = Instant::now();
        use wgpu::BufferUsages as U;
        let buffers = std::array::from_fn(|i| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(LABELS[i]),
                size: cap.bytes()[i],
                usage: U::STORAGE | U::COPY_DST | U::COPY_SRC,
                mapped_at_creation: false,
            })
        });
        let upload_bytes: [u64; BANKS] =
            std::array::from_fn(|i| size_of_val(initial.words[i].as_slice()) as u64);
        let stage: [Option<wgpu::Buffer>; BANKS] = std::array::from_fn(|i| {
            (upload_bytes[i] != 0).then(|| {
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("E2 initial mapped staging"),
                    contents: bytemuck::cast_slice(&initial.words[i]),
                    usage: U::COPY_SRC,
                })
            })
        });
        let pool_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("E2 tree64 buffers"),
            entries: &(0..BANKS as u32)
                .map(|i| storage_entry(i, true))
                .collect::<Vec<_>>(),
        });
        let pool_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("E2 tree64 buffers"),
            layout: &pool_layout,
            entries: &buffers
                .iter()
                .enumerate()
                .map(|(i, b)| wgpu::BindGroupEntry {
                    binding: i as u32,
                    resource: b.as_entire_binding(),
                })
                .collect::<Vec<_>>(),
        });
        let probe_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("E2 probe buffers"),
            entries: &[storage_entry(0, true), storage_entry(1, false)],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("E2 probe pipeline layout"),
            bind_group_layouts: &[Some(&pool_layout), Some(&probe_layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("E2 tree64 probe"),
            source: wgpu::ShaderSource::Wgsl(include_str!("query.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("E2 tree64 probe"),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some("probe"),
            compilation_options: Default::default(),
            cache: None,
        });
        let scatter = (upload == EditUpload::ComputeScatter)
            .then(|| ComputeScatter::new(device, &buffers))
            .transpose()?;
        let prepared = Instant::now();
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("E2 initial full island upload"),
        });
        for (i, src) in stage.iter().enumerate() {
            let skip = if i == PUBLISH.bank { PUBLISH.size() } else { 0 };
            if let Some(src) = src
                && upload_bytes[i] > skip
            {
                enc.copy_buffer_to_buffer(
                    src,
                    skip,
                    &buffers[i],
                    skip,
                    Some(upload_bytes[i] - skip),
                );
            }
        }
        enc.copy_buffer_to_buffer(
            stage[PUBLISH.bank].as_ref().expect("publication"),
            0,
            &buffers[PUBLISH.bank],
            0,
            Some(PUBLISH.size()),
        );
        let command = enc.finish();
        let encoded = Instant::now();
        let index = crate::gpu::submit_native(queue, [command], "E2 initial tree upload")?;
        let submitted = Instant::now();
        let ticket = Ticket::after_submit(queue, index, submitted);
        wait(device, ticket.index.clone())?;
        let callback = ticket
            .observed_done()
            .ok_or_else(|| Error::Gpu("initial submit callback missing".into()))?;
        let load = LoadTimings {
            derive: derived - start,
            prepare: prepared - derived,
            encode: encoded - prepared,
            submit: submitted - encoded,
            callback_total: callback - start,
            upload_bytes,
        };
        let tree = Self {
            device: device.clone(),
            queue: queue.clone(),
            buffers,
            cap,
            host: initial.into_host(snapshot),
            frame: 0,
            retired: VecDeque::new(),
            retired_bytes: [0; BANKS],
            reclaimed_bytes: [0; BANKS],
            scatter,
            guarded: VecDeque::new(),
            guard_map_error: None,
            receipts: [0; 2],
            pool_group,
            probe_layout,
            pipeline,
        };
        Ok((tree, load))
    }

    /// Submitted revision. The actual GPU revision is returned by the probe;
    /// scatter receipt failures are reported by `collect` and undo submissions.
    pub fn revision(&self) -> u64 {
        self.host.source.version()
    }
    pub fn frame(&self) -> u64 {
        self.frame
    }
    pub fn usage(&self) -> PoolUsage {
        self.host.arenas.usage(self.retired_bytes)
    }
    pub fn reclaimed_bytes(&self) -> [u64; BANKS] {
        self.reclaimed_bytes
    }
    /// Number of zero-fault scatter receipts and number of rejected suffixes.
    pub fn scatter_receipts(&self) -> [u64; 2] {
        self.receipts
    }
    pub fn locate_node16(&self, at: IVec3) -> LocatedNode16 {
        self.host.locate_node16(at)
    }

    pub fn new_probe(&self, values: &[ProbePoint]) -> Result<ProbeBatch, Error> {
        let count =
            u32::try_from(values.len()).map_err(|_| Error::InvalidProbe("too many points"))?;
        let size = size_of_val(values) as u64;
        let limit = self.device.limits();
        if count == 0
            || count.div_ceil(64) > limit.max_compute_workgroups_per_dimension
            || size
                > limit
                    .max_buffer_size
                    .min(limit.max_storage_buffer_binding_size)
        {
            return Err(Error::InvalidProbe(
                "probe batch exceeds device limits or is empty",
            ));
        }
        use wgpu::BufferUsages as U;
        let input = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("E2 probe input"),
                contents: bytemuck::cast_slice(values),
                usage: U::STORAGE,
            });
        let output = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("E2 probe output"),
            size: u64::from(count) * size_of::<ProbeValue>() as u64,
            usage: U::STORAGE | U::COPY_SRC,
            mapped_at_creation: false,
        });
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("E2 probes"),
            layout: &self.probe_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: input.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: output.as_entire_binding(),
                },
            ],
        });
        Ok(ProbeBatch {
            id: self.probe_layout.clone(),
            group,
            output,
            count,
        })
    }

    fn validate_probe(&self, probe: &ProbeBatch) -> Result<(), Error> {
        if probe.id != self.probe_layout {
            return Err(Error::InvalidProbe("probe belongs to another tree"));
        }
        Ok(())
    }

    fn encode_probe(
        &self,
        enc: &mut wgpu::CommandEncoder,
        probe: &ProbeBatch,
        stamp: Option<(&wgpu::QuerySet, u32)>,
    ) {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("E2 real GPU tree consumer"),
            timestamp_writes: stamp.map(|(query_set, index)| wgpu::ComputePassTimestampWrites {
                query_set,
                beginning_of_pass_write_index: None,
                end_of_pass_write_index: Some(index),
            }),
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.pool_group, &[]);
        pass.set_bind_group(1, &probe.group, &[]);
        pass.dispatch_workgroups(probe.count.div_ceil(64), 1, 1);
    }

    pub fn query(&self, probe: &ProbeBatch) -> Result<Vec<ProbeValue>, Error> {
        self.validate_probe(probe)?;
        let mut enc = self.device.create_command_encoder(&Default::default());
        self.encode_probe(&mut enc, probe, None);
        self.read_probe_after(probe, enc)
    }

    /// Does not rerun a query: reads the output of the last actual encoded consumer.
    pub fn read_probe(&self, probe: &ProbeBatch) -> Result<Vec<ProbeValue>, Error> {
        self.validate_probe(probe)?;
        self.read_probe_after(
            probe,
            self.device.create_command_encoder(&Default::default()),
        )
    }

    fn read_probe_after(
        &self,
        probe: &ProbeBatch,
        mut enc: wgpu::CommandEncoder,
    ) -> Result<Vec<ProbeValue>, Error> {
        let mapped = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("E2 probe readback"),
            size: probe.output.size(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        enc.copy_buffer_to_buffer(&probe.output, 0, &mapped, 0, Some(probe.output.size()));
        let index = crate::gpu::submit_native(&self.queue, [enc.finish()], "E2 probe readback")?;
        let rx = request_map(&mapped);
        wait(&self.device, index)?;
        receive_map(rx)?;
        let view = mapped
            .slice(..)
            .get_mapped_range()
            .map_err(|e| Error::Gpu(e.to_string()))?;
        let out = bytemuck::cast_slice(&view).to_vec();
        drop(view);
        mapped.unmap();
        Ok(out)
    }

    /// Requires an immutable adjacent revision of the same VoxelModel, already
    /// published by its authority. On CPU admission or submission rejection the
    /// old root/metadata stay active. Retry the same target after pressure
    /// subsides, or recompile after a journal gap.
    pub fn edit(
        &mut self,
        target: Arc<ModelVersion>,
        probe: Option<&ProbeBatch>,
        stamps: Option<ProbeStamp<'_>>,
    ) -> Result<Option<(EditTimings, Ticket)>, Error> {
        self.edit_inner(target, probe, stamps, None)
    }

    /// Diagnostic only: leave receipts unobserved to exercise an already submitted
    /// suffix. `inject` deliberately corrupts one validated descriptor on the GPU.
    #[doc(hidden)]
    pub fn edit_scatter_in_flight_for_audit(
        &mut self,
        target: Arc<ModelVersion>,
        probe: &ProbeBatch,
        inject: bool,
    ) -> Result<Option<(EditTimings, Ticket)>, Error> {
        if self.scatter.is_none() {
            return Err(Error::InvalidScatter(
                "fault injection requires compute scatter",
            ));
        }
        self.edit_inner(target, Some(probe), None, Some(inject))
    }

    fn edit_inner(
        &mut self,
        target: Arc<ModelVersion>,
        probe: Option<&ProbeBatch>,
        stamps: Option<ProbeStamp<'_>>,
        defer_observation: Option<bool>,
    ) -> Result<Option<(EditTimings, Ticket)>, Error> {
        if let Some(probe) = probe {
            self.validate_probe(probe)?;
        }
        if let Some(stamp) = stamps
            && (probe.is_none()
                || !self
                    .device
                    .features()
                    .contains(wgpu::Features::TIMESTAMP_QUERY)
                || !matches!(stamp.query_set.ty(), wgpu::QueryType::Timestamp)
                || stamp
                    .first
                    .checked_add(3)
                    .is_none_or(|end| end > stamp.query_set.count()))
        {
            return Err(Error::InvalidProbe(
                "three sequential timestamps and a real probe are required",
            ));
        }
        let start = Instant::now();
        if defer_observation.is_none() {
            self.collect()?;
        }
        let maintained = Instant::now();
        let Some(mut plan) = self.host.derive(&target)? else {
            return Ok(None);
        };
        let derived = Instant::now();
        let words = &plan.scatter.words;
        let mut bytes = words.each_ref().map(|w| size_of_val(w.as_slice()) as u64);
        let data_bytes = bytes.iter().sum::<u64>();
        let stage = if let Some(scatter) = &self.scatter {
            match scatter.stage(
                &self.device,
                &plan,
                self.cap.bytes(),
                self.revision(),
                defer_observation == Some(true),
            ) {
                Ok(packed) => UploadStage::Scatter(packed),
                Err(error) => {
                    self.host.cancel(&mut plan);
                    return Err(error);
                }
            }
        } else {
            let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("E2 edit mapped scatter staging"),
                size: data_bytes + PUBLISH.size(),
                usage: wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: true,
            });
            let mut bases = [0; BANKS];
            {
                let mut data = buffer
                    .slice(..)
                    .get_mapped_range_mut()
                    .expect("mapped, aligned staging range");
                let mut offset = 0;
                for (i, words) in words.iter().enumerate() {
                    bases[i] = offset as u64;
                    let b = bytemuck::cast_slice(words);
                    data.slice(offset..offset + b.len()).copy_from_slice(b);
                    offset += b.len();
                }
                data.slice(offset..)
                    .copy_from_slice(bytemuck::cast_slice(&plan.publication));
            }
            buffer.unmap();
            UploadStage::Runs {
                buffer,
                bases,
                data_bytes,
            }
        };
        let staged = Instant::now();
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("E2 CoW upload and publish"),
            });
        if let (Some(p), Some(s)) = (probe, stamps) {
            self.encode_probe(&mut enc, p, Some((s.query_set, s.first)));
        }
        let (
            publication,
            publish_at,
            copy_commands,
            dispatches,
            descriptors,
            ingress,
            staging_bytes,
            receipt_bytes,
        ) = match &stage {
            UploadStage::Runs {
                buffer,
                bases,
                data_bytes,
            } => {
                let mut copies = 1;
                for (i, blits) in plan.scatter.blits.iter().enumerate() {
                    for b in blits {
                        enc.copy_buffer_to_buffer(
                            buffer,
                            bases[i] + u64::from(b.src) * 4,
                            &self.buffers[i],
                            b.dst.offset(),
                            Some(b.dst.size()),
                        );
                        copies += 1;
                    }
                }
                let bytes = data_bytes + PUBLISH.size();
                (buffer, *data_bytes, copies, 0, 0, bytes, bytes, 0)
            }
            UploadStage::Scatter(s) => {
                let dispatches = self
                    .scatter
                    .as_ref()
                    .expect("scatter staging owner")
                    .encode(&mut enc, s);
                let (buffer, offset) = s.publication();
                (
                    buffer,
                    offset,
                    3,
                    dispatches,
                    s.descriptors,
                    s.ingress_bytes,
                    2 * s.ingress_bytes + 4,
                    4,
                )
            }
        };
        if let (Some(p), Some(s)) = (probe, stamps) {
            self.encode_probe(&mut enc, p, Some((s.query_set, s.first + 1)));
        }
        // The only in-place update is this control record. Queue ordering means every
        // previously submitted consumer is done reading it before this copy. No WG can
        // observe the write in progress; new consumers execute after this whole copy.
        enc.copy_buffer_to_buffer(
            publication,
            publish_at,
            &self.buffers[PUBLISH.bank],
            PUBLISH.offset(),
            Some(PUBLISH.size()),
        );
        if let Some(p) = probe {
            self.encode_probe(&mut enc, p, stamps.map(|s| (s.query_set, s.first + 2)));
        }
        if let UploadStage::Scatter(s) = &stage {
            s.encode_receipt(&mut enc);
        }
        let command = enc.finish();
        let encoded = Instant::now();
        let index = match crate::gpu::submit_native(&self.queue, [command], "E2 CoW publication") {
            Ok(index) => index,
            Err(error) => {
                self.host.cancel(&mut plan);
                return Err(error.into());
            }
        };
        let submitted = Instant::now();
        let ticket = Ticket::after_submit(&self.queue, index, submitted);
        self.frame += 1;
        if let UploadStage::Scatter(s) = &stage {
            let revision = target.version();
            let undo = self.host.commit_guarded(&mut plan, target);
            self.guarded.push_back(Guarded {
                frame: self.frame,
                target: revision,
                receipt: s.map_receipt(),
                undo,
            });
        } else {
            self.host.commit(&mut plan, target);
        }
        self.retire(&mut plan, &ticket);
        bytes[PUBLISH.bank] += PUBLISH.size();
        Ok(Some((
            EditTimings {
                frame: self.frame,
                revision: self.revision(),
                maintain: maintained - start,
                derive: derived - maintained,
                stage: staged - derived,
                encode: encoded - staged,
                submit: submitted - encoded,
                commit_cpu: submitted.elapsed(),
                candidate_bricks: plan.candidate_bricks,
                dirty_bricks: plan.dirty_bricks,
                upload_bytes: bytes,
                ingress_bytes: ingress,
                explicit_staging_bytes: staging_bytes,
                receipt_bytes,
                copy_commands,
                scatter_dispatches: dispatches,
                scatter_descriptors: descriptors,
            },
            ticket,
        )))
    }

    fn retire(&mut self, plan: &mut Plan, ticket: &Ticket) {
        if plan.retired.is_empty() {
            return;
        }
        let spans = std::mem::take(&mut plan.retired);
        for s in &spans {
            self.retired_bytes[s.bank] += s.size();
        }
        self.retired.push_back(Retired {
            not_before: self.frame + RETIRE_FRAMES,
            ticket: ticket.clone(),
            spans,
        });
    }

    /// A submitted frame with no edit (no per-frame idle wait). Advancing the frame
    /// counter is independent of observing completions, including in the audit.
    pub fn idle_frame(&mut self) -> Result<Ticket, Error> {
        let index = crate::gpu::submit_native(&self.queue, [], "E2 idle frame")?;
        self.frame += 1;
        Ok(Ticket::after_submit(&self.queue, index, Instant::now()))
    }

    pub fn collect(&mut self) -> Result<usize, Error> {
        if let Some(e) = &self.guard_map_error {
            return Err(Error::Gpu(e.clone()));
        }
        if self.retired.is_empty() && self.guarded.is_empty() {
            return Ok(0);
        }
        self.device
            .poll(wgpu::PollType::Poll)
            .map_err(|e| Error::Gpu(e.to_string()))?;
        while let Some(g) = self.guarded.front() {
            let Some(result) = g.receipt.faults() else {
                break;
            };
            let faults = match result {
                Ok(f) => f,
                Err(e) => {
                    let error = format!(
                        "cannot read GPU scatter receipt; retain all pages and reload: {e}"
                    );
                    self.guard_map_error = Some(error.clone());
                    return Err(Error::Gpu(error));
                }
            };
            if faults == 0 {
                self.receipts[0] += 1;
                self.guarded.pop_front();
                continue;
            }
            let first = g.frame;
            let target = g.target;
            let discarded = self.guarded.len();
            // This receipt follows the failing dispatch. Later queued dispatches
            // all expect a revision that never became current, so write no pages.
            // The same queue orders any future reuse after that rejected suffix.
            while let Some(p) = self.guarded.pop_back() {
                self.host.undo(p.undo);
            }
            while self
                .retired
                .back()
                .is_some_and(|r| r.not_before - RETIRE_FRAMES >= first)
            {
                for s in self.retired.pop_back().expect("back inspected").spans {
                    self.retired_bytes[s.bank] -= s.size();
                }
            }
            self.receipts[1] += 1;
            return Err(Error::ScatterRejected {
                target,
                resident: self.revision(),
                faults,
                discarded,
            });
        }
        let mut count = 0;
        while self.retired.front().is_some_and(|r| {
            self.frame >= r.not_before
                && r.ticket.observed_done().is_some()
                && self
                    .guarded
                    .front()
                    .is_none_or(|g| g.frame > r.not_before - RETIRE_FRAMES)
        }) {
            let r = self.retired.pop_front().expect("front was inspected");
            count += r.spans.len();
            for s in r.spans {
                self.retired_bytes[s.bank] -= s.size();
                self.reclaimed_bytes[s.bank] += s.size();
                self.host.arenas.release(s);
            }
        }
        Ok(count)
    }

    pub(super) fn retired_spans(&self) -> impl Iterator<Item = Span> + '_ {
        self.retired.iter().flat_map(|r| r.spans.iter().copied())
    }
}

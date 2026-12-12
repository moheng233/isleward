//! E2 Chunk8 网格生成：CPU halo 对照与 M1 tree64 GPU Gather 共用几何合并。

#[doc(hidden)]
pub mod material_summary;

use bytemuck::{Pod, Zeroable};
use std::{fmt, sync::mpsc, time::Duration};
use voxel::{
    Symbol,
    shape::{SHAPE_COUNT, SHAPE_FACES, SHAPE_TEMPLATES},
};
use wgpu::{BufferUsages as U, util::DeviceExt};

pub const HALO_LEN: usize = 1000;
pub const MAX_QUADS: u32 = 6 * 8 * 64;
pub const MAX_SLOPES: u32 = 512 * 16;
const LANES: u32 = 64;
const SHARED_COUNT_BYTES: u32 = 1000 * 4 + 48 * 32 * 4 + 64 * 16 + 4;
const STORAGE_BINDINGS: u32 = 8;
const TIMEOUT: Duration = Duration::from_secs(30);
const SHADER: &str = include_str!("mesh.wgsl");

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error(String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "chunk8_mesh: {}", self.0)
    }
}

impl std::error::Error for Error {}

fn err(message: impl Into<String>) -> Error {
    Error(message.into())
}

#[derive(Clone, Copy)]
pub struct Halo<'a> {
    /// Chunk8 网格坐标，不是体素坐标；负坐标有效。
    pub chunk: [i32; 3],
    /// 10³，x-fast，中心 [1,8]³；来自同一 CPU 权威快照。
    pub raw: &'a [u16; HALO_LEN],
}

impl Halo<'_> {
    pub fn node_offset(self) -> [u32; 3] {
        self.chunk.map(|x| (x.rem_euclid(2) as u32) * 8)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct ChunkMeta {
    pub quads: u32,
    pub slopes: u32,
    pub quad_base: u32,
    pub slope_base: u32,
    pub max_slice: u32,
    /// 从 32 个片内槽溢到确定性重放的 quad 数，不是截断。
    pub spill: u32,
    pub faults: u32,
    pub overflow_slices: u32,
}

const _: () = assert!(size_of::<ChunkMeta>() == 32);

#[derive(Debug, PartialEq, Eq)]
pub struct MeshData {
    pub chunks: Vec<ChunkMeta>,
    pub total: ChunkMeta,
    pub quads: Vec<u32>,
    pub slopes: Vec<u32>,
    pub digest: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StorageBytes {
    pub halo: u64,
    pub lookup: u64,
    pub scratch: u64,
    pub lane_offsets: u64,
    pub directory: u64,
    pub quad_capacity: u64,
    pub slope_capacity: u64,
    pub digest: u64,
}

pub struct Mesher {
    device: wgpu::Device,
    layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    shader: wgpu::ShaderModule,
    lookup: wgpu::Buffer,
    shape_slope_bound: u32,
    steps: Steps,
    summary_emit: Option<wgpu::ComputePipeline>,
    marker: wgpu::ComputePipeline,
}

struct Steps {
    count: wgpu::ComputePipeline,
    allocate: wgpu::ComputePipeline,
    emit: wgpu::ComputePipeline,
}

pub struct Poison {
    seed: u32,
    prelude: wgpu::ComputePipeline,
    steps: Steps,
}

pub struct Batch {
    device: wgpu::Device,
    n: u32,
    group: wgpu::BindGroup,
    meta: wgpu::Buffer,
    quads: wgpu::Buffer,
    slopes: wgpu::Buffer,
    digest: wgpu::Buffer,
    pub bytes: StorageBytes,
}

pub fn wait(device: &wgpu::Device, index: wgpu::SubmissionIndex) -> Result<(), Error> {
    device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(index),
            timeout: Some(TIMEOUT),
        })
        .map_err(|e| err(e.to_string()))?;
    Ok(())
}

fn lut() -> Result<[[u32; 8]; 32], Error> {
    let mut words = [[0; 8]; 32];
    for (shape, (faces, template)) in SHAPE_FACES.iter().zip(SHAPE_TEMPLATES.iter()).enumerate() {
        let dest = &mut words[shape];
        for d in 0..6 {
            match faces.axis_face_area(d) {
                1.0 => dest[0] |= 1 << d,
                0.5 | 0.0 => (),
                a => {
                    return Err(err(format!(
                        "shape {shape} has unsupported axial coverage {a}"
                    )));
                }
            }
        }
        if template.triangles.len() > 16
            || template.triangles.len() != faces.triangle_mask_bits.len()
        {
            return Err(err(format!(
                "shape {shape} exceeds the packed triangle ABI"
            )));
        }
        for (tri, &bits) in faces.triangle_mask_bits.iter().enumerate() {
            if bits.count_ones() != 1 {
                return Err(err(format!(
                    "shape {shape}, template triangle {tri}: non-unique face"
                )));
            }
            let face = bits.trailing_zeros() as usize;
            if face >= 6 {
                dest[1] |= 1 << tri;
            } else if (dest[0] & (1 << face)) == 0 {
                dest[2 + face] |= 1 << tri;
            }
        }
    }
    Ok(words)
}

fn storage(device: &wgpu::Device, label: &str, size: u64, extra: U) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: U::STORAGE | extra,
        mapped_at_creation: false,
    })
}

fn pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    name: &str,
    seed: u32,
    zero: bool,
) -> wgpu::ComputePipeline {
    let specialization = [("SHARED_POISON", f64::from(seed))];
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(name),
        layout: Some(layout),
        module: shader,
        entry_point: Some(name),
        compilation_options: wgpu::PipelineCompilationOptions {
            constants: if seed == 0 { &[] } else { &specialization },
            zero_initialize_workgroup_memory: zero,
        },
        cache: None,
    })
}

impl Steps {
    fn new(
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
        shader: &wgpu::ShaderModule,
        seed: u32,
        zero: bool,
    ) -> Self {
        // Every read location is written before use (tested by `Poison`).
        // MoltenVK 1.4.2 emits undefined gl_WorkGroupSize in the auto-init loop.
        let build = |entry| pipeline(device, layout, shader, entry, seed, zero);
        Self {
            count: build("count"),
            allocate: build("allocate"),
            emit: build("emit"),
        }
    }
}

impl Mesher {
    pub fn new(device: &wgpu::Device) -> Result<Self, Error> {
        Self::new_impl(device, false)
    }

    /// Only the tree64 GPU Gather path may select the alternate emit pipeline.
    pub(super) fn new_gpu_material_summary(device: &wgpu::Device) -> Result<Self, Error> {
        let source = material_summary::mesh_emit(SHADER).map_err(|e| err(e.to_string()))?;
        let mut mesher = Self::new(device)?;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("E2 Chunk8 GPU material-summary emit shader"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        mesher.summary_emit = Some(device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("E2 Chunk8 GPU material-summary emit"),
            layout: Some(&mesher.pipeline_layout),
            module: &module,
            entry_point: Some("emit"),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &[(material_summary::EMIT_OVERRIDE, 1.0)],
                zero_initialize_workgroup_memory: false,
            },
            cache: None,
        }));
        Ok(mesher)
    }

    /// A/B diagnostic only. Some MoltenVK versions fail to compile this
    /// specialization, so run it in a separate process from the normal path.
    #[doc(hidden)]
    pub fn new_auto_zero_diagnostic(device: &wgpu::Device) -> Result<Self, Error> {
        Self::new_impl(device, true)
    }

    fn new_impl(device: &wgpu::Device, zero: bool) -> Result<Self, Error> {
        let caps = device.limits();
        if caps.max_storage_buffers_per_shader_stage < STORAGE_BINDINGS
            || caps.max_compute_workgroup_size_x < LANES
            || caps.max_compute_invocations_per_workgroup < LANES
            || caps.max_compute_workgroup_storage_size < SHARED_COUNT_BYTES
        {
            return Err(err(format!("insufficient limits for Chunk8: {caps:?}")));
        }
        let lut = lut()?;
        // The GPU-halo path may cover up to 8,192 Chunk8 in one edit. Its
        // capacity uses the actual immutable LUT union, not an empirical
        // mesh count. The original CPU-halo buffer sizing stays unchanged.
        let shape_slope_bound = 512 * lut.iter()
            .map(|w| w[1..].iter().fold(0_u32, |mask, &x| mask | x).count_ones())
            .max().unwrap_or_default().max(1);
        let lookup = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("E2 Chunk8 shape full-face/triangle LUT"),
            contents: bytemuck::bytes_of(&lut),
            usage: U::STORAGE,
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("E2 Chunk8 storage ABI"),
            entries: &(0..STORAGE_BINDINGS)
                .map(|binding| wgpu::BindGroupLayoutEntry {
                    binding,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage {
                            read_only: binding < 2,
                        },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                })
                .collect::<Vec<_>>(),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("E2 Chunk8 layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let source = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("E2 Chunk8 deterministic compute"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let steps = Steps::new(device, &pipeline_layout, &source, 0, zero);
        let marker = pipeline(device, &pipeline_layout, &source, "marker", 0, true);
        Ok(Self {
            device: device.clone(),
            layout,
            pipeline_layout,
            shader: source,
            lookup,
            shape_slope_bound,
            steps,
            summary_emit: None,
            marker,
        })
    }

    pub fn prepare<'a>(
        &self,
        chunks: impl ExactSizeIterator<Item = Halo<'a>>,
        classes: &[u8; 256],
    ) -> Result<Batch, Error> {
        self.prepare_impl(chunks, classes, false)
    }

    pub fn prepare_with_poison_witness<'a>(
        &self,
        chunks: impl ExactSizeIterator<Item = Halo<'a>>,
        classes: &[u8; 256],
    ) -> Result<Batch, Error> {
        self.prepare_impl(chunks, classes, true)
    }

    fn prepare_impl<'a>(
        &self,
        chunks: impl ExactSizeIterator<Item = Halo<'a>>,
        classes: &[u8; 256],
        witness: bool,
    ) -> Result<Batch, Error> {
        if classes.iter().any(|&c| c >= 3) {
            return Err(err("render class must be in 0..3"));
        }
        let (n, bytes) = self.layout_bytes(chunks.len(), witness, false)?;
        let mut words = Vec::with_capacity(bytes.halo as usize / 4);
        for halo in chunks {
            let [x, y, z] = halo.node_offset();
            words.push(x | y << 4 | z << 8);
            for &raw in halo.raw {
                let symbol = Symbol(raw);
                if usize::from(symbol.shape()) >= SHAPE_COUNT
                    || (symbol.shape() == 0 && raw != 0)
                    || raw >> 13 != 0
                {
                    return Err(err(format!(
                        "invalid raw symbol {raw:#x} in {:?}",
                        halo.chunk
                    )));
                }
                words.push(
                    u32::from(raw) | (u32::from(classes[usize::from(symbol.material())]) << 16),
                );
            }
        }
        let input = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("E2 packed CPU halo and Chunk8-in-Node16 offset"),
            contents: bytemuck::cast_slice(&words),
            usage: U::STORAGE,
        });
        Ok(self.bind_batch(n, bytes, &input))
    }

    /// The original halo words are followed by one 16 B Node16 record per
    /// Chunk8 for the persistence stage. The original mesh shader ignores it.
    pub(crate) fn prepare_gpu_input(&self, chunks: usize) -> Result<(Batch, wgpu::Buffer), Error> {
        let (n, bytes) = self.layout_bytes(chunks, false, true)?;
        let input = storage(&self.device, "E2 GPU-filled halo and Node16 record",bytes.halo,U::COPY_SRC);
        Ok((self.bind_batch(n,bytes,&input),input))
    }

    fn layout_bytes(&self, chunks:usize, witness:bool, gpu_input:bool) -> Result<(u32, StorageBytes),Error> {
        let caps = self.device.limits();
        let n = u32::try_from(chunks).map_err(|e| err(e.to_string()))?;
        let slope_bound = if gpu_input {self.shape_slope_bound} else {MAX_SLOPES};
        if n == 0
            || n > caps.max_compute_workgroups_per_dimension
            || n.checked_mul(slope_bound).is_none()
        {
            return Err(err(format!(
                "unsupported size {n} for one-dimensional Chunk8 dispatch"
            )));
        }
        let nw = u64::from(n);
        let bytes = StorageBytes {
            halo: nw * (HALO_LEN as u64 + 1 + 4 * u64::from(gpu_input)) * 4,
            lookup: self.lookup.size(),
            scratch: nw * u64::from(MAX_QUADS) * 4,
            lane_offsets: nw * u64::from(LANES) * 4,
            directory: (nw + 1) * size_of::<ChunkMeta>() as u64,
            quad_capacity: nw * u64::from(MAX_QUADS) * 4,
            slope_capacity: nw * u64::from(slope_bound) * 4,
            digest: if witness {
                4 * (1 + 4 * nw * u64::from(LANES))
            } else {
                4
            },
        };
        let cap = caps
            .max_storage_buffer_binding_size
            .min(caps.max_buffer_size);
        if [
            bytes.halo,
            bytes.scratch,
            bytes.lane_offsets,
            bytes.directory,
            bytes.quad_capacity,
            bytes.slope_capacity,
            bytes.lookup,
            bytes.digest,
        ]
        .iter()
        .any(|&n| n > cap)
        {
            return Err(err(format!("storage binding exceeds {cap} B: {bytes:?}")));
        }
        Ok((n,bytes))
    }

    fn bind_batch(&self, n:u32, bytes:StorageBytes, input:&wgpu::Buffer) -> Batch {
        let dev = &self.device;
        let scratch = storage(
            dev,
            "E2 conservative axis scratch",
            bytes.scratch,
            U::empty(),
        );
        let lanes = storage(
            dev,
            "E2 slope-exclusive lane offsets",
            bytes.lane_offsets,
            U::empty(),
        );
        let meta = storage(
            dev,
            "E2 batch exact ranges and counters",
            bytes.directory,
            U::COPY_SRC,
        );
        let quads = storage(
            dev,
            "E2 PackedQuad output capacity",
            bytes.quad_capacity,
            U::COPY_SRC | U::COPY_DST,
        );
        let slopes = storage(
            dev,
            "E2 PackedSlopeTri output capacity",
            bytes.slope_capacity,
            U::COPY_SRC | U::COPY_DST,
        );
        let digest = storage(
            dev,
            "E2 timestamp consumer digest",
            bytes.digest,
            U::COPY_SRC,
        );
        let buffers = [
            input,
            &self.lookup,
            &scratch,
            &lanes,
            &meta,
            &quads,
            &slopes,
            &digest,
        ];
        let group = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("E2 Chunk8 batch"),
            layout: &self.layout,
            entries: &buffers
                .iter()
                .enumerate()
                .map(|(i, b)| wgpu::BindGroupEntry {
                    binding: i as u32,
                    resource: b.as_entire_binding(),
                })
                .collect::<Vec<_>>(),
        });
        Batch {
            device: dev.clone(),
            n,
            group,
            meta,
            quads,
            slopes,
            digest,
            bytes,
        }
    }

    fn pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        batch: &Batch,
        label: &'static str,
        pipeline: &wgpu::ComputePipeline,
        workgroups: u32,
        stamp: Option<(&wgpu::QuerySet, u32)>,
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(label),
            timestamp_writes: stamp.map(|(query_set, idx)| wgpu::ComputePassTimestampWrites {
                query_set,
                beginning_of_pass_write_index: None,
                end_of_pass_write_index: Some(idx),
            }),
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &batch.group, &[]);
        pass.dispatch_workgroups(workgroups, 1, 1);
    }

    fn encode_steps(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        batch: &Batch,
        steps: &Steps,
        emit: &wgpu::ComputePipeline,
    ) {
        self.pass(
            encoder,
            batch,
            "E2 Chunk8 count + axis scratch",
            &steps.count,
            batch.n,
            None,
        );
        self.pass(
            encoder,
            batch,
            "E2 batch prefix exact offsets",
            &steps.allocate,
            1,
            None,
        );
        self.pass(
            encoder,
            batch,
            "E2 Chunk8 direct emit",
            emit,
            batch.n,
            None,
        );
    }

    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder, batch: &Batch) {
        self.encode_steps(encoder, batch, &self.steps, &self.steps.emit);
    }

    pub(super) fn encode_gpu(&self, encoder: &mut wgpu::CommandEncoder, batch: &Batch) {
        let emit = self.summary_emit.as_ref().unwrap_or(&self.steps.emit);
        self.encode_steps(encoder, batch, &self.steps, emit);
    }

    pub fn diagnostic_poison(&self, seed: u32) -> Result<Poison, Error> {
        if seed == 0 {
            return Err(err("zero is the production specialization"));
        }
        Ok(Poison {
            seed,
            prelude: pipeline(
                &self.device,
                &self.pipeline_layout,
                &self.shader,
                "poison_prelude",
                seed,
                false,
            ),
            steps: Steps::new(
                &self.device,
                &self.pipeline_layout,
                &self.shader,
                seed,
                false,
            ),
        })
    }

    pub fn encode_with_shared_poison(
        &self,
        enc: &mut wgpu::CommandEncoder,
        batch: &Batch,
        diagnostic: &Poison,
    ) -> Result<(), Error> {
        if batch.bytes.digest <= 4 {
            return Err(err("no poison witness storage"));
        }
        self.pass(
            enc,
            batch,
            "E2 diagnostic workgroup poison prelude",
            &diagnostic.prelude,
            batch.n,
            None,
        );
        self.encode_steps(enc, batch, &diagnostic.steps, &diagnostic.steps.emit);
        Ok(())
    }

    pub fn encode_marker(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        batch: &Batch,
        stamp: Option<(&wgpu::QuerySet, u32)>,
    ) {
        self.pass(
            encoder,
            batch,
            "E2 Chunk8 last-output consumer",
            &self.marker,
            1,
            stamp,
        );
    }
}

fn read(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    source: &[(&wgpu::Buffer, u64)],
) -> Result<Vec<u8>, Error> {
    let size = source.iter().map(|(_, n)| n).sum::<u64>();
    if size == 0 {
        return Ok(Vec::new());
    }
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("E2 Chunk8 explicit readback"),
        size,
        usage: U::MAP_READ | U::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("E2 Chunk8 explicit readback"),
    });
    let mut offset = 0;
    for &(src, bytes) in source {
        if bytes > src.size() {
            return Err(err("readback exceeds its buffer size"));
        }
        if bytes != 0 {
            encoder.copy_buffer_to_buffer(src, 0, &buffer, offset, Some(bytes));
        }
        offset += bytes;
    }
    let index = super::submit_native(queue, [encoder.finish()], "E2 Chunk8 explicit readback")
        .map_err(|e| err(e.to_string()))?;
    let (tx, rx) = mpsc::channel();
    let slice = buffer.slice(..);
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    wait(device, index)?;
    rx.recv_timeout(TIMEOUT)
        .map_err(|e| err(e.to_string()))?
        .map_err(|e| err(e.to_string()))?;
    let bytes = slice
        .get_mapped_range()
        .map_err(|e| err(e.to_string()))?
        .to_vec();
    buffer.unmap();
    Ok(bytes)
}

fn validate(meta: &[ChunkMeta], total: ChunkMeta) -> Result<(), Error> {
    let mut cursor = ChunkMeta::default();
    for (i, c) in meta.iter().enumerate() {
        if c.faults != 0
            || c.quads > MAX_QUADS
            || c.slopes > MAX_SLOPES
            || c.quad_base != cursor.quads
            || c.slope_base != cursor.slopes
            || c.max_slice > 64
            || c.spill > c.quads
            || c.overflow_slices > 48
            || (c.spill == 0) != (c.overflow_slices == 0)
            || c.overflow_slices > c.spill
            || (c.max_slice > 32) != (c.overflow_slices != 0)
        {
            return Err(err(format!("invalid GPU range for chunk {i}: {c:?}")));
        }
        cursor.quads += c.quads;
        cursor.slopes += c.slopes;
        cursor.spill += c.spill;
        cursor.overflow_slices += c.overflow_slices;
        cursor.max_slice = cursor.max_slice.max(c.max_slice);
    }
    if cursor != total {
        return Err(err(format!(
            "GPU total/fault mismatch: {total:?} != {cursor:?}"
        )));
    }
    Ok(())
}

impl Batch {
    pub(crate) fn mesh_buffers(&self) -> [&wgpu::Buffer;3] {
        [&self.meta,&self.quads,&self.slopes]
    }

    /// Verify all live diagnostic lanes, including all 2,793 shared u32 words
    /// in each workgroup. The allocation phase dispatches only group zero.
    pub fn verify_shared_poison(
        &self,
        queue: &wgpu::Queue,
        diagnostic: &Poison,
    ) -> Result<(usize, u64), Error> {
        if self.bytes.digest <= 4 {
            return Err(err("no poison witness storage"));
        }
        let bytes = read(&self.device, queue, &[(&self.digest, self.bytes.digest)])?;
        let words = bytes.as_chunks::<4>().0;
        let mul = |x: u32| x.wrapping_mul(16_777_619);
        let mut verified = 0;
        let mut hash = 0xcbf29ce484222325_u64;
        for phase in 0_u32..4 {
            let count = if phase == 2 { 1 } else { self.n };
            for chunk in 0..count {
                let seed = diagnostic.seed
                    ^ (chunk + 1).wrapping_mul(0x9e37_79b9)
                    ^ (phase + 1).wrapping_mul(0x85eb_ca6b);
                let pattern = |array: u32, i| seed ^ array.wrapping_mul(0x27d4_eb2d) ^ mul(i);
                for lane in 0..LANES {
                    let other = (lane + 1) % LANES;
                    let mut expected = seed ^ lane;
                    for (array, len) in [(0, 1000), (1, 48 * 32)] {
                        for i in (other..len).step_by(LANES as usize) {
                            expected = mul(expected ^ pattern(array, i));
                        }
                    }
                    for j in 0..4 {
                        expected = mul(expected ^ pattern(2, 4 * other + j));
                    }
                    expected = mul(expected ^ pattern(3, 0));
                    let at = 1 + (phase * self.n + chunk) * LANES + lane;
                    let raw = words[at as usize];
                    let actual = u32::from_le_bytes(raw);
                    if expected != actual {
                        return Err(err(format!(
                            "poison witness seed={:08x} phase={phase} chunk={chunk} lane={lane}: {actual:08x} != {expected:08x}",
                            diagnostic.seed
                        )));
                    }
                    for b in raw {
                        hash = (hash ^ u64::from(b)).wrapping_mul(0x100000001b3);
                    }
                    verified += 1;
                }
            }
        }
        Ok((verified, hash))
    }

    /// Diagnostic only. Different poison in two runs distinguishes unwritten
    /// allocated words from deterministic output; do not call in timed runs.
    pub fn poison(&self, queue: &wgpu::Queue, pattern: u32) {
        for b in [&self.quads, &self.slopes] {
            let v = vec![pattern; b.size() as usize / 4];
            queue.write_buffer(b, 0, bytemuck::cast_slice(&v));
        }
    }

    pub fn census(&self, queue: &wgpu::Queue) -> Result<(Vec<ChunkMeta>, ChunkMeta, u32), Error> {
        let bytes = read(
            &self.device,
            queue,
            &[(&self.meta, self.meta.size()), (&self.digest, 4)],
        )?;
        let meta_end = self.meta.size() as usize;
        let mut records: Vec<ChunkMeta> = bytes[..meta_end]
            .chunks_exact(size_of::<ChunkMeta>())
            .map(bytemuck::pod_read_unaligned)
            .collect();
        let total = records.pop().ok_or_else(|| err("empty GPU metadata"))?;
        validate(&records, total)?;
        Ok((
            records,
            total,
            u32::from_le_bytes(bytes[meta_end..].try_into().expect("digest word")),
        ))
    }

    pub fn readback(&self, queue: &wgpu::Queue) -> Result<MeshData, Error> {
        let (chunks, total, digest) = self.census(queue)?;
        let q = u64::from(total.quads) * 4;
        let s = u64::from(total.slopes) * 4;
        let bytes = read(&self.device, queue, &[(&self.quads, q), (&self.slopes, s)])?;
        let to_words = |a: &[u8]| {
            a.chunks_exact(4)
                .map(|x| u32::from_le_bytes(x.try_into().unwrap()))
                .collect()
        };
        let quads = to_words(&bytes[..q as usize]);
        let slopes = to_words(&bytes[q as usize..]);
        Ok(MeshData {
            chunks,
            total,
            quads,
            slopes,
            digest,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shader_and_lut_validate() {
        let parsed = naga::front::wgsl::parse_str(SHADER)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(SHADER)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&parsed)
        .unwrap();
        let t = lut().unwrap();
        assert_eq!(t[0], [0; 8]);
        assert_eq!(t[1], [63, 0, 0, 0, 0, 0, 0, 0]);
        assert_ne!(t[2][1], 0);
    }

    #[test]
    fn exact_ranges_reject_any_overlap_or_loss() {
        let a = ChunkMeta {
            quads: 64,
            slopes: 1,
            max_slice: 64,
            spill: 32,
            overflow_slices: 1,
            ..Default::default()
        };
        let mut b = ChunkMeta {
            quads: 4,
            slopes: 10,
            quad_base: 64,
            slope_base: 1,
            max_slice: 4,
            ..Default::default()
        };
        let t = ChunkMeta {
            quads: 68,
            slopes: 11,
            max_slice: 64,
            spill: 32,
            overflow_slices: 1,
            ..Default::default()
        };
        validate(&[a, b], t).unwrap();
        b.slope_base = 0;
        assert!(validate(&[a, b], t).is_err());
        assert!(validate(&[a], t).is_err());
    }

    #[test]
    #[ignore = "requires the physical Vulkan adapter; use scripts/run-with-vulkan.sh"]
    fn physical_vulkan_cross_node16_smoke() {
        use bootstarp_render::{OffscreenDevice, conf::GraphicsOptions};
        let g = OffscreenDevice::new_blocking(GraphicsOptions::strict_vulkan()).unwrap();
        assert_eq!(g.adapter_info.backend, wgpu::Backend::Vulkan);
        g.device.on_uncaptured_error(std::sync::Arc::new(|e| {
            eprintln!("Chunk8 device error: {e}")
        }));
        g.device
            .set_device_lost_callback(|why, msg| eprintln!("Chunk8 device lost {why:?}: {msg}"));
        let raw: [[u16; 1000]; 2] = std::array::from_fn(|which| {
            std::array::from_fn(|i| {
                let x = (which as i32 - 1) * 8 + (i % 10) as i32 - 1;
                let y = i / 10 % 10;
                let z = i / 100;
                if (-8..8).contains(&x) && (1..=8).contains(&y) && (1..=8).contains(&z) {
                    Symbol::new(1, 20 + ((x ^ y as i32 ^ z as i32) & 1) as u8).0
                } else {
                    0
                }
            })
        });
        let m = Mesher::new(&g.device).unwrap();
        g.device.poll(wgpu::PollType::Poll).unwrap();
        let b = m
            .prepare(
                raw.iter().enumerate().map(|(i, h)| Halo {
                    chunk: [i as i32 - 1, 0, 0],
                    raw: h,
                }),
                &[0; 256],
            )
            .unwrap();
        let mut enc = g
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        m.encode(&mut enc, &b);
        m.encode_marker(&mut enc, &b, None);
        let index = crate::gpu::submit_native(&g.queue, [enc.finish()], "Chunk8 mesh test").unwrap();
        wait(&g.device, index).unwrap();
        let out = b.readback(&g.queue).unwrap();
        assert_eq!((out.total.quads, out.total.slopes), (10, 0));
        for (side, expected) in [(0, 0b11_1101), (1, 0b11_1110)] {
            let off = out.chunks[side].quad_base as usize;
            assert_eq!(out.chunks[side].quads, 5);
            let mut different = 0;
            for quad in &out.quads[off..off + 5] {
                different |= 1 << ((quad >> 18) & 7);
                assert_eq!((quad >> 12) & 63, 63, "8-by-8 exterior face");
                assert_eq!(quad >> 21, 0, "opaque render class");
            }
            assert_eq!(
                different, expected,
                "shared +X/-X interface must not be emitted"
            );
        }
    }
}

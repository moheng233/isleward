//! 独立测真实岛屿表层子样本的 MeshCompiler，不进入生产场景路径。

use bootstarp_render::{GraphicsOptions, OffscreenDevice};
use voxel::{I3, ModelVersion};
use voxel_render::{
    gpu::scene_shared::{
        halo,
        mesh::{
            Capacity, ChunkMeta, HALO_WORDS, MAX_QUADS, MAX_SLOPES, MeshBuffers, MeshCompiler,
            MeshTimestampWrites,
        },
    },
    scene::MaterialBuildRules,
};
use wgpu::{BufferUsages as U, util::DeviceExt};

use super::{GpuTiming, PROBE_WORK, READBACK_LIMIT, frame_query, scoped_gpu, wait_before};
use crate::demo::{DEFAULT_SEED, island};
use std::{mem::offset_of, sync::mpsc, time::Instant};

const CHUNKS: [u32; 2] = [128, 1024];
const REPEATS: usize = 3;
const SAMPLES: usize = REPEATS * CHUNKS.len();
const META_BYTES: usize = size_of::<ChunkMeta>();
const WORD_BYTES: usize = size_of::<u32>();

#[test]
#[ignore = "独立原生 Metal 时间戳诊断"]
fn metal_island_mat_split_compile_probe() -> Result<(), String> {
    let result = run();
    let chunks = std::array::from_fn::<_, SAMPLES, _>(|slot| CHUNKS[slot % CHUNKS.len()]);
    let status = if result.is_ok() { "valid" } else { "invalid" };
    let ns = result.as_deref().unwrap_or(&[None; SAMPLES]);
    println!(
        "mat_split_compile_probe status={status} seed={DEFAULT_SEED} \
         scope=terrain_surface_subsample_count_begin_through_emit_end \
         excludes=world_generation,halo_gather,upload,compaction,render,readback \
         timestamp_overhead_subtracted=false chunks={chunks:?} compile_ns={ns:?} reason={:?}",
        result.as_ref().err(),
    );
    result.map(|_| ())
}

fn run() -> Result<Vec<Option<u64>>, String> {
    // 共享设备入口的 Auto 在 macOS 不创建 Vulkan instance。拒绝其环境覆盖，
    // 因为查询特性在 request_device 时启用，不能等到设备创建后再拦截 Vulkan。
    if !cfg!(target_os = "macos") {
        return Err("native Metal on macOS required".into());
    }
    if std::env::var_os("BOOTSTARP_GPU_BACKEND").is_some() {
        return Err("unset BOOTSTARP_GPU_BACKEND; this probe never requests Vulkan".into());
    }
    let gpu =
        OffscreenDevice::new_blocking(GraphicsOptions::default().with_optional_timestamp_queries())
            .map_err(|error| format!("Metal device: {error}"))?;
    let device = &gpu.device;
    if gpu.adapter_info.backend != wgpu::Backend::Metal {
        return Err(format!("non-Metal adapter: {:?}", gpu.adapter_info.backend));
    }
    println!("mat_split_compile_device adapter={:?}", gpu.adapter_info);
    let timing = GpuTiming::new(device, &gpu.adapter_info, SAMPLES as u64);
    let queries = timing.batch.as_ref().map_err(|&reason| reason)?;
    let compiler = scoped_gpu(device, || MeshCompiler::new_material_split(device))
        .map_err(|reason| format!("MAT-Split compiler setup: {reason}"))?
        .map_err(|error| error.to_string())?;

    let world = island::world(DEFAULT_SEED, glam::DVec3::ZERO);
    let terrain = &world.entities[0];
    let snapshot = terrain.model.snapshot();
    println!(
        "mat_split_compile_snapshot entity={} revision={} chunk_xy=[-16,16)^2 \
         z=highest_occupied_voxel_in_chunk_center_column subset_xy_stride=[4,2]",
        terrain.identity.0,
        snapshot.version(),
    );
    let raw = surface_halos(&snapshot)?;
    let batches = scoped_gpu(device, || {
        raw.into_iter()
            .zip(CHUNKS)
            .map(|(bytes, chunks)| Batch::new(device, chunks, &bytes))
            .collect::<Vec<_>>()
    })?;
    for batch in &batches {
        let [quads, slopes] = batch
            .validate(&gpu, &compiler)
            .map_err(|error| format!("{}-chunk preflight: {error}", batch.chunks))?;
        println!(
            "mat_split_compile_input chunks={} nonempty_input_chunks={} quads={quads} slopes={slopes} faults=0",
            batch.chunks, batch.chunks,
        );
    }

    // The unscored start anchor and scored samples use the same real passes.
    // Each submit is fenced so no previous compile can overlap the next start.
    let submit = |batch: &Batch, slot| -> Result<(), String> {
        let index =
            frame_query(slot, queries.frame_capacity).ok_or("compile query slot out of range")?;
        let submission = batch.submit(
            &gpu,
            &compiler,
            Some(MeshTimestampWrites {
                query_set: &queries.queries,
                count_begin_index: index,
                emit_end_index: index + 1,
            }),
            None,
        )?;
        wait_before(device, submission, Instant::now() + READBACK_LIMIT)
            .map_err(|error| format!("compile poll (slot {slot:?}): {error}"))
    };
    submit(&batches[0], None)?;
    for (slot, batch) in (0..REPEATS).flat_map(|_| &batches).enumerate() {
        submit(batch, Some(slot))?;
    }

    let report = timing.finish(device, &gpu.queue, SAMPLES);
    // 不使用渲染报表的 scope、method 或 frame 字段；保留失败时的原始校准证据。
    println!(
        "mat_split_compile_clock period_ns={:?} anchor_raw={:?} probe_dispatches={PROBE_WORK:?} \
         calibration_raw={:?} first_invalid_sample={:?}",
        report.period, report.start, report.calibration, report.bad_frame,
    );
    match report.failure {
        None => Ok(report.frame_ns),
        Some("invalid_frame_marker") => Err("invalid_compile_marker".into()),
        Some("frame_marker_order_or_staleness") => Err("compile_marker_order_or_staleness".into()),
        Some(reason) => Err(reason.into()),
    }
}

fn surface_halos(snapshot: &ModelVersion) -> Result<[Vec<u8>; 2], String> {
    let aabb = snapshot.aabb().ok_or("empty island snapshot")?;
    let classes = MaterialBuildRules::default().classes;
    let [mut small, mut large] =
        CHUNKS.map(|n| Vec::with_capacity(n as usize * HALO_WORDS * WORD_BYTES));
    // 以固定 32×32 Chunk8 XY 窗口内各块中心柱最高实格选择 z；小批是 x/y
    // 步幅 4/2 的子集。两批共享同一快照及完全相同的重叠 halo 记录。
    for y in -16..16 {
        for x in -16..16 {
            let z = (aabb.min.z..=aabb.max.z)
                .rev()
                .find(|&z| {
                    !snapshot
                        .symbol_at(I3::new(8 * x + 4, 8 * y + 4, z))
                        .is_air()
                })
                .ok_or_else(|| format!("empty island surface column ({x}, {y})"))?;
            let chunk = [x, y, z.div_euclid(8)];
            let record = halo::gather(snapshot, chunk, &classes)
                .ok_or_else(|| format!("invalid island surface chunk {chunk:?}"))?;
            let halo_xy = 4 + 1;
            let halo_z = z.rem_euclid(8) as usize + 1;
            let center = 1 + halo_xy + 10 * halo_xy + 100 * halo_z;
            if voxel::Symbol(record[center] as u16).is_air() {
                return Err(format!(
                    "selected surface voxel missing from halo {chunk:?}"
                ));
            }
            if x % 4 == 0 && y % 2 == 0 {
                small.extend(record.iter().flat_map(|word| word.to_le_bytes()));
            }
            large.extend(record.into_iter().flat_map(u32::to_le_bytes));
        }
    }
    Ok([small, large])
}

struct Batch {
    chunks: u32,
    capacity: Capacity,
    halo: wgpu::Buffer,
    directory: wgpu::Buffer,
    quads: wgpu::Buffer,
    slopes: wgpu::Buffer,
}

impl Batch {
    fn new(device: &wgpu::Device, chunks: u32, bytes: &[u8]) -> Self {
        let capacity = Capacity {
            quads: chunks * MAX_QUADS,
            slopes: chunks * MAX_SLOPES,
        };
        let output = |label, words| {
            buffer(
                device,
                label,
                u64::from(words) * WORD_BYTES as u64,
                U::STORAGE,
            )
        };
        Self {
            chunks,
            capacity,
            halo: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("compile probe raw halo"),
                contents: bytes,
                usage: U::STORAGE,
            }),
            directory: buffer(
                device,
                "compile probe directory",
                (u64::from(chunks) + 1) * META_BYTES as u64,
                U::STORAGE | U::COPY_SRC,
            ),
            quads: output("compile probe quads", capacity.quads),
            slopes: output("compile probe slopes", capacity.slopes),
        }
    }

    fn submit(
        &self,
        gpu: &OffscreenDevice,
        compiler: &MeshCompiler,
        timestamps: Option<MeshTimestampWrites<'_>>,
        readback: Option<&wgpu::Buffer>,
    ) -> Result<wgpu::SubmissionIndex, String> {
        scoped_gpu(&gpu.device, || {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            compiler
                .encode_with_timestamps(
                    &mut encoder,
                    self.chunks,
                    self.capacity,
                    MeshBuffers::new(&self.halo, &self.directory, &self.quads, &self.slopes),
                    timestamps,
                )
                .map_err(|error| error.to_string())?;
            if let Some(staging) = readback {
                encoder.copy_buffer_to_buffer(
                    &self.directory,
                    self.directory.size() - staging.size(),
                    staging,
                    0,
                    staging.size(),
                );
            }
            gpu.queue
                .submit([encoder.finish()])
                .ok_or_else(|| "compile submission rejected".into())
        })?
    }

    fn validate(&self, gpu: &OffscreenDevice, compiler: &MeshCompiler) -> Result<[u32; 2], String> {
        let staging = buffer(
            &gpu.device,
            "compile probe directory total readback",
            META_BYTES as u64,
            U::COPY_DST | U::MAP_READ,
        );
        let submission = self.submit(gpu, compiler, None, Some(&staging))?;
        let slice = staging.slice(..);
        let (tx, rx) = mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.try_send(result);
        });
        let result = (|| {
            wait_before(&gpu.device, submission, Instant::now() + READBACK_LIMIT)
                .map_err(|error| format!("directory poll: {error}"))?;
            rx.try_recv()
                .map_err(|_| "directory map callback missing")?
                .map_err(|error| format!("directory map: {error}"))?;
            let bytes = slice
                .get_mapped_range()
                .map_err(|error| format!("directory range: {error}"))?;
            validate_total(&bytes)
        })();
        staging.unmap();
        result
    }
}

fn validate_total(bytes: &[u8]) -> Result<[u32; 2], String> {
    if bytes.len() != META_BYTES {
        return Err("directory total size mismatch".into());
    }
    let field = |offset| u32::from_le_bytes(bytes[offset..offset + WORD_BYTES].try_into().unwrap());
    let counts = [
        field(offset_of!(ChunkMeta, quads)),
        field(offset_of!(ChunkMeta, slopes)),
    ];
    let faults = field(offset_of!(ChunkMeta, faults));
    if faults != 0 || counts == [0, 0] {
        return Err(format!(
            "directory total counts={counts:?} faults={faults:#x}"
        ));
    }
    Ok(counts)
}

fn buffer(device: &wgpu::Device, label: &str, size: u64, usage: U) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    })
}

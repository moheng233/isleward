use std::num::NonZeroU64;

use wgpu::{BufferUsages as U, util::DeviceExt as _};

const SHADER: &str = include_str!("halo.wgsl");
const BANKS: usize = 5;
const BINDINGS: usize = 8;
const LANES: u32 = 64;
const SEAL_BYTES: u64 = 7 * 4;
const REQUEST_PREFIX_WORDS: u64 = 2 + 256 / 4;
/// 1001 Mesh ABI words followed by four Node16 words per chunk (in separate regions).
pub(crate) const BYTES_PER_CHUNK: u64 = (1001 + 4) * 4;

pub(crate) struct Gather {
    device: wgpu::Device,
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    committed_seal: wgpu::Buffer,
}

pub(crate) struct GatherBatch {
    group: wgpu::BindGroup,
    count: u32,
}

fn validate_binding(
    limits: &wgpu::Limits,
    label: &str,
    buffer: &wgpu::Buffer,
    offset: u64,
    size: u64,
    min_size: u64,
) -> Result<(), String> {
    let align = u64::from(limits.min_storage_buffer_offset_alignment).max(4);
    if !buffer.usage().contains(U::STORAGE) {
        return Err(format!("{label} buffer lacks STORAGE usage"));
    }
    if !offset.is_multiple_of(align) {
        return Err(format!("{label} offset {offset} is not aligned to {align}"));
    }
    if size < min_size
        || !size.is_multiple_of(4)
        || size > limits.max_storage_buffer_binding_size
        || offset
            .checked_add(size)
            .is_none_or(|end| end > buffer.size())
    {
        return Err(format!(
            "{label} binding at byte {offset} with size {size} exceeds limits or buffer size"
        ));
    }
    Ok(())
}

fn valid_chunk_axis(axis: i32) -> bool {
    let start = i64::from(axis) * 8;
    start - 1 >= i64::from(i32::MIN) && start + 8 <= i64::from(i32::MAX)
}

impl Gather {
    pub(crate) fn new(device: &wgpu::Device) -> Result<Self, String> {
        let limits = device.limits();
        if limits.max_bind_groups < 1
            || limits.max_bindings_per_bind_group < BINDINGS as u32
            || limits.max_storage_buffers_per_shader_stage < BINDINGS as u32
            || limits.max_compute_workgroup_size_x < LANES
            || limits.max_compute_invocations_per_workgroup < LANES
            || limits
                .max_storage_buffer_binding_size
                .min(limits.max_buffer_size)
                < BYTES_PER_CHUNK
        {
            return Err("E2 halo gather requires eight storage bindings and 64 lanes".into());
        }
        let entries = std::array::from_fn::<_, BINDINGS, _>(|i| wgpu::BindGroupLayoutEntry {
            binding: i as u32,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: i != 6 },
                has_dynamic_offset: false,
                min_binding_size: NonZeroU64::new(match i {
                    0 => 16,
                    5 => (REQUEST_PREFIX_WORDS + 3) * 4,
                    6 => BYTES_PER_CHUNK,
                    7 => SEAL_BYTES,
                    _ => 4,
                }),
            },
            count: None,
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("E2 halo gather bindings"),
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("E2 halo gather pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("E2 tree64 halo gather"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("E2 tree64 halo gather"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("gather_halo"),
            compilation_options: Default::default(),
            cache: None,
        });
        let committed_seal = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("E2 halo gather unused committed seal binding"),
            size: SEAL_BYTES,
            usage: U::STORAGE,
            mapped_at_creation: false,
        });
        Ok(Self {
            device: device.clone(),
            layout,
            pipeline,
            committed_seal,
        })
    }

    /// `coords` are Chunk8 grid coordinates, not voxel positions. `output` must
    /// be disjoint from the inputs. The optional seal is M0 scatter's exact
    /// aligned publication slice; encode scatter before this gather in that mode.
    pub(crate) fn prepare(
        &self,
        banks: &[wgpu::Buffer; BANKS],
        coords: &[[i32; 3]],
        classes: &[u8; 256],
        output: &wgpu::Buffer,
        seal: Option<(&wgpu::Buffer, u64)>,
    ) -> Result<GatherBatch, String> {
        let limits = self.device.limits();
        let count = u32::try_from(coords.len()).map_err(|_| "E2 halo chunk count overflow")?;
        if count == 0 || count > limits.max_compute_workgroups_per_dimension {
            return Err(format!("unsupported E2 halo dispatch size {count}"));
        }
        let output_bytes = u64::from(count) * BYTES_PER_CHUNK;
        let request_bytes = (REQUEST_PREFIX_WORDS + 3 * u64::from(count)) * 4;
        if output.size() != output_bytes {
            return Err(format!(
                "E2 halo output requires {output_bytes} B, got {} B",
                output.size()
            ));
        }
        if request_bytes
            > limits
                .max_storage_buffer_binding_size
                .min(limits.max_buffer_size)
            || output_bytes / 4 > u64::from(u32::MAX)
        {
            return Err("E2 halo request/indices exceed limits".into());
        }
        if classes.iter().any(|&class| class >= 3) {
            return Err("E2 halo material class must be in 0..=2".into());
        }
        if let Some(chunk) = coords
            .iter()
            .find(|v| !v.iter().copied().all(valid_chunk_axis))
        {
            return Err(format!(
                "E2 halo for Chunk8 {chunk:?} exceeds i32 world bounds"
            ));
        }
        let (seal_buf, seal_offset) = seal.unwrap_or((&self.committed_seal, 0));
        if banks.contains(output) || seal_buf == output {
            return Err("E2 halo output aliases a read-only input".into());
        }
        for (i, bank) in banks.iter().enumerate() {
            validate_binding(
                &limits,
                "E2 tree64 bank",
                bank,
                0,
                bank.size(),
                if i == 0 { 16 } else { 4 },
            )?;
        }
        validate_binding(
            &limits,
            "E2 halo output",
            output,
            0,
            output_bytes,
            BYTES_PER_CHUNK,
        )?;
        validate_binding(
            &limits,
            "E2 scatter seal",
            seal_buf,
            seal_offset,
            SEAL_BYTES,
            SEAL_BYTES,
        )?;

        // Words: mode, chunk count, 64 packed LUT words, then signed XYZ triplets.
        let mut bytes = Vec::with_capacity(request_bytes as usize);
        bytes.extend_from_slice(&u32::from(seal.is_some()).to_le_bytes());
        bytes.extend_from_slice(&count.to_le_bytes());
        bytes.extend_from_slice(classes);
        for chunk in coords {
            for axis in chunk {
                bytes.extend_from_slice(&axis.to_le_bytes());
            }
        }
        let request = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("E2 halo gather requests"),
                contents: &bytes,
                usage: U::STORAGE,
            });
        let entries = std::array::from_fn::<_, BINDINGS, _>(|i| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: match i {
                0..=4 => banks[i].as_entire_binding(),
                5 => request.as_entire_binding(),
                6 => output.as_entire_binding(),
                _ => wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: seal_buf,
                    offset: seal_offset,
                    size: NonZeroU64::new(SEAL_BYTES),
                }),
            },
        });
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("E2 halo gather batch"),
            layout: &self.layout,
            entries: &entries,
        });
        Ok(GatherBatch { group, count })
    }

    pub(crate) fn encode(&self, enc: &mut wgpu::CommandEncoder, batch: &GatherBatch) {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("E2 gather tree64 halos and center Node16 records"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &batch.group, &[]);
        pass.dispatch_workgroups(batch.count, 1, 1);
    }
}

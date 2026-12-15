use super::CompiledSceneError;
use crate::gpu::scene_shared::{halo::GATHER_WGSL, material::symbol_abi_wgsl, mesh::HALO_WORDS};

const PACKED_WGSL: &str = include_str!("gather.wgsl");
const LANES: u32 = 64;
const BINDINGS: usize = 3;
const WORD_BYTES: u64 = size_of::<u32>() as u64;
const ORIGIN_BYTES: u64 = size_of::<[i32; 4]>() as u64;

/// 从紧凑 Brick4 目录和原始符号生成现有编译器的 Chunk8 halo。
pub(super) struct Gather {
    device: wgpu::Device,
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    max_dispatch: u32,
    max_binding: u64,
}

impl Gather {
    pub(super) fn new(device: &wgpu::Device) -> Result<Self, CompiledSceneError> {
        let limits = device.limits();
        if limits.max_compute_invocations_per_workgroup < LANES
            || limits.max_compute_workgroup_size_x < LANES
            || limits.max_bind_groups == 0
            || limits.max_bindings_per_bind_group < BINDINGS as u32
            || limits.max_storage_buffers_per_shader_stage < BINDINGS as u32
        {
            return Err(CompiledSceneError::new(
                "packed halo gather requires 64 lanes and three storage bindings",
            ));
        }
        let entries = std::array::from_fn::<_, BINDINGS, _>(|i| wgpu::BindGroupLayoutEntry {
            binding: i as u32,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: i < 2 },
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(if i == 1 {
                    ORIGIN_BYTES
                } else {
                    WORD_BYTES
                }),
            },
            count: None,
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Chunk8 packed halo gather bindings"),
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Chunk8 packed halo gather layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Chunk8 packed halo gather"),
            source: wgpu::ShaderSource::Wgsl(shader_source().into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Chunk8 packed halo gather"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("gs_gather"),
            compilation_options: Default::default(),
            cache: None,
        });
        Ok(Self {
            device: device.clone(),
            layout,
            pipeline,
            max_dispatch: limits
                .max_compute_workgroups_per_dimension
                .min(u32::MAX / HALO_WORDS as u32),
            max_binding: limits
                .max_storage_buffer_binding_size
                .min(limits.max_buffer_size),
        })
    }

    /// 每个非空批记录一次派发；同一 encoder 可接续 MeshCompiler。要求缓冲区和
    /// encoder 同设备；内容错误由 MeshCompiler 的批尾故障报告，不在这里读回。
    pub(super) fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        n: u32,
        words: &wgpu::Buffer,
        origins: &wgpu::Buffer,
        halo: &wgpu::Buffer,
        timestamp_writes: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) -> Result<(), CompiledSceneError> {
        if n == 0 {
            return Ok(());
        }
        if n > self.max_dispatch {
            return Err(CompiledSceneError::new(format!(
                "packed halo gather chunk count {n} exceeds {}",
                self.max_dispatch
            )));
        }
        if halo == words || halo == origins {
            return Err(CompiledSceneError::new(
                "packed halo gather output must use a separate buffer",
            ));
        }
        let inputs = [
            ("words", words, words.size()),
            ("origins", origins, u64::from(n) * ORIGIN_BYTES),
            ("halo", halo, u64::from(n) * HALO_WORDS as u64 * WORD_BYTES),
        ];
        for (name, buffer, bytes) in inputs {
            if bytes == 0
                || !bytes.is_multiple_of(WORD_BYTES)
                || bytes > self.max_binding
                || bytes > buffer.size()
                || !buffer.usage().contains(wgpu::BufferUsages::STORAGE)
            {
                return Err(CompiledSceneError::new(format!(
                    "invalid packed halo gather {name} binding ({bytes} bytes)"
                )));
            }
        }
        let entries = std::array::from_fn::<_, BINDINGS, _>(|i| {
            let (_, buffer, bytes) = inputs[i];
            wgpu::BindGroupEntry {
                binding: i as u32,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer,
                    offset: 0,
                    size: wgpu::BufferSize::new(bytes),
                }),
            }
        });
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Chunk8 packed halo gather batch"),
            layout: &self.layout,
            entries: &entries,
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Chunk8 packed halo gather"),
            timestamp_writes,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(n, 1, 1);
        Ok(())
    }
}

fn shader_source() -> String {
    format!("{}{PACKED_WGSL}\n{GATHER_WGSL}", symbol_abi_wgsl())
}

#[cfg(test)]
mod tests;

//! Chunk8 GPU 表面编译器。只读取调用方提供的 halo，不绑定场景树或页池。
//!
//! 输入按 Chunk8 连续存放：一个 [`octant_word`]，随后是 x-fast 的 10³ 个
//! [`cell_word`]（其中 `[1,8]³` 是本块，外圈用于遮挡）。输出是在同一 16³
//! 局部坐标系中的两个紧凑 `u32` 流，其低位布局为：
//!
//! - 轴向 quad：`x:4 y:4 z:4 width-1:3 height-1:3 dir:3 class:2`；方向为
//!   `-X,+X,-Y,+Y,-Z,+Z`；对轴 `a`，宽、高分别沿 `(a+1)%3`、`(a+2)%3`。
//! - 模板三角：`x:4 y:4 z:4 geometry:6 triangle:4 0:1`；材质取自对应源格。
//!
//! 两者的高 9 位使用 [`super::material`] 的摘要。完整轴面按类别贪婪合并，
//! [`MeshCompiler::new_material_split`] 还按材质分割。只有全覆盖的 Opaque 邻面遮挡；
//! 模板流含斜面和未遮挡的轴向半面。

use super::material;
use bytemuck::{Pod, Zeroable};
use std::fmt;
use voxel::{
    MAX_SHAPES, Symbol,
    shape::{SHAPE_COUNT, SHAPE_FACES, SHAPE_TEMPLATES},
    surface_ir::codec::RenderClass,
};
use wgpu::{BufferUsages as U, util::DeviceExt};

pub const HALO_LEN: usize = 10 * 10 * 10;
pub const HALO_WORDS: usize = 1 + HALO_LEN;
const OCTANT_MASK: u32 = 0x888;
const AXIS_SLICES: u32 = 6 * 8;
const SLICE_SCRATCH: u32 = 32;
const LANES: u32 = 64;
pub(crate) const TEMPLATE_CELL_BITS: u32 = 12;
pub(crate) const TEMPLATE_SHAPE_BITS: u32 = 6;
pub(crate) const TEMPLATE_SHAPES: usize = 1 << TEMPLATE_SHAPE_BITS;
pub(crate) const TRIANGLES_PER_CELL: usize = 16;
pub(crate) const TEMPLATE_INDEX_MASK: u32 = (TEMPLATE_SHAPES * TRIANGLES_PER_CELL - 1) as u32;
const _: () = assert!(
    SHAPE_COUNT <= MAX_SHAPES
        && MAX_SHAPES == TEMPLATE_SHAPES
        && TEMPLATE_INDEX_MASK << TEMPLATE_CELL_BITS & !material::GEOMETRY_MASK == 0
);
/// 每块最多 48 个切片，每个切片最多 64 个矩形。
pub const MAX_QUADS: u32 = AXIS_SLICES * 64;
/// 模板 ABI 允许的每块三角上界，不要求调用方按该上界分配。
pub const MAX_SLOPES: u32 = 512 * TRIANGLES_PER_CELL as u32;
const WORD_BYTES: u64 = size_of::<u32>() as u64;
// halo、切片 scratch、64 个六字扫描项、写出门控。
const SHARED_BYTES: u32 = (HALO_LEN as u32 + AXIS_SLICES * SLICE_SCRATCH + LANES * 6 + 1) * 4;
const STORAGE_BINDINGS: u32 = 7;
const PARAM_BYTES: u64 = 4 * WORD_BYTES;
const MATERIAL_QUADS: &str = include_str!("material_quads.wgsl");
#[cfg(any(test, feature = "benchmarks"))]
const CLASS_QUADS: &str = include_str!("class_quads.wgsl");

/// 实际图元数超过至少一个输出容量，只出现在批总计。
pub const CAPACITY_FAULT: u32 = 1;
/// 此块含非法 origin、Symbol 或渲染类别；也会汇总到批总计。
pub const INVALID_HALO_FAULT: u32 = 2;

/// Chunk8 网格坐标（非体素坐标），每轴奇偶对应本块在 16³ 内的 0 或 8 偏移。
pub const fn octant_word([x, y, z]: [i32; 3]) -> u32 {
    (((x & 1) as u32) << 3) | (((y & 1) as u32) << 7) | (((z & 1) as u32) << 11)
}

/// 打包一个 halo 格。低 16 位是原始 Symbol，高 16 位是渲染类别。
pub const fn cell_word(symbol: Symbol, class: RenderClass) -> u32 {
    (symbol.0 as u32) | ((class as u32) << 16)
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct ChunkMeta {
    pub quads: u32,
    pub slopes: u32,
    /// 以本次绑定的 quad 输出起点为基准，单位为 u32。
    pub quad_base: u32,
    /// 以本次绑定的模板三角输出起点为基准，单位为 u32。
    pub slope_base: u32,
    pub max_slice: u32,
    /// 确定性重放、未被截断的 quad 数。
    pub spill: u32,
    pub faults: u32,
    /// 超出切片内 32 个槽、需要重放的切片数。
    pub overflow_slices: u32,
}

const _: () = assert!(size_of::<ChunkMeta>() == 32);

/// 两个输出绑定中的逻辑容量，单位为 u32 图元。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Capacity {
    pub quads: u32,
    pub slopes: u32,
}

/// 外部 GPU 缓冲区。允许提供对齐的子区间；只读 halo 必须使用独立缓冲区，
/// 可写绑定的实际子区间不得重叠。
/// 全部要求 `STORAGE`，需要拷贝输入或读回时由调用方添加对应的 `COPY_*`。
#[derive(Clone, Debug)]
pub struct MeshBuffers<'a> {
    pub halo: wgpu::BufferBinding<'a>,
    pub directory: wgpu::BufferBinding<'a>,
    pub quads: wgpu::BufferBinding<'a>,
    pub slopes: wgpu::BufferBinding<'a>,
}

impl<'a> MeshBuffers<'a> {
    pub fn new(
        halo: &'a wgpu::Buffer,
        directory: &'a wgpu::Buffer,
        quads: &'a wgpu::Buffer,
        slopes: &'a wgpu::Buffer,
    ) -> Self {
        Self {
            halo: halo.as_entire_buffer_binding(),
            directory: directory.as_entire_buffer_binding(),
            quads: quads.as_entire_buffer_binding(),
            slopes: slopes.as_entire_buffer_binding(),
        }
    }
}

/// 调用方所有的查询槽：覆盖 count 到 emit 的三次派发。
#[derive(Clone, Copy, Debug)]
pub struct MeshTimestampWrites<'a> {
    pub query_set: &'a wgpu::QuerySet,
    pub count_begin_index: u32,
    pub emit_end_index: u32,
}

/// 主机侧的配置或绑定错误；GPU 内容故障经 [`ChunkMeta::faults`] 报告。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error(String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Chunk8 mesh: {}", self.0)
    }
}

impl std::error::Error for Error {}

pub struct MeshCompiler {
    device: wgpu::Device,
    limits: wgpu::Limits,
    layout: wgpu::BindGroupLayout,
    lookup: wgpu::Buffer,
    count: wgpu::ComputePipeline,
    allocate: wgpu::ComputePipeline,
    emit: wgpu::ComputePipeline,
}

pub(in crate::gpu) struct MeshScratch {
    axis: wgpu::Buffer,
    lanes: wgpu::Buffer,
}

impl MeshCompiler {
    /// 按渲染类别合并完整轴面；跨材质的 quad 不携带材质摘要。
    #[cfg(any(test, feature = "benchmarks"))]
    pub fn new(device: &wgpu::Device) -> Result<Self, Error> {
        Self::with_quad_rules(device, CLASS_QUADS)
    }

    /// 按渲染类别和材质合并完整轴面；所有成功写出的图元都携带有效材质摘要。
    /// 包括材质 0。
    pub fn new_material_split(device: &wgpu::Device) -> Result<Self, Error> {
        Self::with_quad_rules(device, MATERIAL_QUADS)
    }

    fn with_quad_rules(device: &wgpu::Device, quad_rules: &str) -> Result<Self, Error> {
        let limits = device.limits();
        for (name, actual, required) in [
            (
                "storage bindings",
                limits.max_storage_buffers_per_shader_stage,
                STORAGE_BINDINGS,
            ),
            (
                "uniform bindings",
                limits.max_uniform_buffers_per_shader_stage,
                1,
            ),
            ("bind groups", limits.max_bind_groups, 1),
            (
                "bindings per group",
                limits.max_bindings_per_bind_group,
                STORAGE_BINDINGS + 1,
            ),
            (
                "workgroup X size",
                limits.max_compute_workgroup_size_x,
                LANES,
            ),
            (
                "workgroup invocations",
                limits.max_compute_invocations_per_workgroup,
                LANES,
            ),
            (
                "workgroup storage bytes",
                limits.max_compute_workgroup_storage_size,
                SHARED_BYTES,
            ),
        ] {
            if actual < required {
                return Err(Error(format!(
                    "{name}: need {required}, device provides {actual}"
                )));
            }
        }
        if limits.max_uniform_buffer_binding_size < PARAM_BYTES {
            return Err(Error(format!("uniform binding needs {PARAM_BYTES} bytes")));
        }
        let lut = shape_lookup()?;
        check_storage_size(&limits, "shape lookup", size_of_val(&lut) as u64)?;
        let lookup = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Chunk8 shape full-face and triangle masks"),
            contents: bytemuck::bytes_of(&lut),
            usage: U::STORAGE,
        });
        let entries = std::array::from_fn::<_, { STORAGE_BINDINGS as usize + 1 }, _>(|i| {
            let binding = i as u32;
            let ty = if binding == STORAGE_BINDINGS {
                wgpu::BufferBindingType::Uniform
            } else {
                wgpu::BufferBindingType::Storage {
                    read_only: binding < 2,
                }
            };
            wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Chunk8 compiler bindings"),
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Chunk8 compiler pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Chunk8 surface compiler"),
            source: wgpu::ShaderSource::Wgsl(shader_source(quad_rules).into()),
        });
        let pipeline = |entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some(entry),
                // 本地共享数据全部先写再读；避免在部分 MoltenVK 后端生成隐式清零循环。
                compilation_options: wgpu::PipelineCompilationOptions {
                    zero_initialize_workgroup_memory: false,
                    ..Default::default()
                },
                cache: None,
            })
        };
        Ok(Self {
            device: device.clone(),
            limits,
            layout,
            lookup,
            count: pipeline("count"),
            allocate: pipeline("allocate"),
            emit: pipeline("emit"),
        })
    }

    /// 在同一 encoder 依序记录 count → allocate → emit，不提交命令或读回。
    /// 允许前序 GPU 命令写 halo；编译期间不能修改输入。缓冲区及 encoder 必须
    /// 属于编译器的设备。
    ///
    /// 目录前 `chunk_count` 项按输入顺序写出，最后一项为批总计（两个 base 为 0）。
    /// 容量不足时只写目录（需求和前缀仍精确），两个图元输出都保持原样。
    /// 非法 halo 也拒绝整批，此时仅故障位有意义。消费图元前必须检查总计的
    /// `faults == 0`。空批仍写一个零总计；零长度逻辑区间需提供至少一个 u32 的
    /// 占位绑定，以符合 WebGPU 非空绑定约束。
    pub fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        chunk_count: u32,
        capacity: Capacity,
        buffers: MeshBuffers<'_>,
    ) -> Result<(), Error> {
        self.encode_with_timestamps(encoder, chunk_count, capacity, buffers, None)
    }

    /// 与 [`Self::encode`] 相同；可选地标记非空批的整个 count → allocate → emit 区间。
    /// 不创建或解析查询；调用方须启用 `TIMESTAMP_QUERY` 并提供不同的有效查询槽。
    pub fn encode_with_timestamps(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        chunk_count: u32,
        capacity: Capacity,
        buffers: MeshBuffers<'_>,
        timestamps: Option<MeshTimestampWrites<'_>>,
    ) -> Result<(), Error> {
        self.encode_batch(encoder, chunk_count, capacity, buffers, timestamps, None)
    }

    pub(in crate::gpu) fn scratch(&self, chunks: u32) -> Result<MeshScratch, Error> {
        let n = u64::from(chunks);
        let axis = words(n * u64::from(MAX_QUADS));
        let lanes = words(n * u64::from(LANES));
        check_storage_size(&self.limits, "axis scratch", axis)?;
        check_storage_size(&self.limits, "lane scratch", lanes)?;
        Ok(MeshScratch {
            axis: storage(&self.device, "Chunk8 axis scratch", axis),
            lanes: storage(&self.device, "Chunk8 slope lane prefixes", lanes),
        })
    }

    pub(in crate::gpu) fn encode_batch(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        chunk_count: u32,
        capacity: Capacity,
        buffers: MeshBuffers<'_>,
        timestamps: Option<MeshTimestampWrites<'_>>,
        scratch: Option<&MeshScratch>,
    ) -> Result<(), Error> {
        if chunk_count == 0 && timestamps.is_some() {
            return Err(Error("timestamp writes require a non-empty batch".into()));
        }
        let limits = &self.limits;
        let max = limits
            .max_compute_workgroups_per_dimension
            .min(u32::MAX / MAX_SLOPES.max(MAX_QUADS));
        if chunk_count > max {
            return Err(Error(format!(
                "chunk count {chunk_count} exceeds dispatch/count limit {max}"
            )));
        }
        let n = u64::from(chunk_count);
        let requirements = [
            ("halo", buffers.halo, words(n * HALO_WORDS as u64)),
            (
                "directory",
                buffers.directory,
                (n + 1) * size_of::<ChunkMeta>() as u64,
            ),
            ("quads", buffers.quads, words(u64::from(capacity.quads))),
            ("slopes", buffers.slopes, words(u64::from(capacity.slopes))),
        ];
        let [
            (hn, halo, hb),
            (dn, directory, db),
            (qn, quads, qb),
            (tn, slopes, tb),
        ] = requirements;
        let halo = checked_binding(limits, hn, halo, hb)?;
        let directory = checked_binding(limits, dn, directory, db)?;
        let quads = checked_binding(limits, qn, quads, qb)?;
        let slopes = checked_binding(limits, tn, slopes, tb)?;
        let outputs = [(dn, &directory, db), (qn, &quads, qb), (tn, &slopes, tb)];
        for (i, &(name, a, a_len)) in outputs.iter().enumerate() {
            // 资源使用状态以整个 buffer 跟踪，非重叠并不能解开只读/可写冲突。
            if halo.buffer == a.buffer {
                return Err(Error(format!("halo and {name} must use distinct buffers")));
            }
            for &(other, b, b_len) in &outputs[i + 1..] {
                if a.buffer == b.buffer
                    && a.offset < b.offset + b_len
                    && b.offset < a.offset + a_len
                {
                    return Err(Error(format!("{name} and {other} bindings overlap")));
                }
            }
        }

        let private;
        let scratch = match scratch {
            Some(shared) => shared,
            None => {
                private = self.scratch(chunk_count)?;
                &private
            }
        };
        let axis = checked_binding(
            limits,
            "axis scratch",
            scratch.axis.as_entire_buffer_binding(),
            words(n * u64::from(MAX_QUADS)),
        )?;
        let lanes = checked_binding(
            limits,
            "lane scratch",
            scratch.lanes.as_entire_buffer_binding(),
            words(n * u64::from(LANES)),
        )?;
        let params = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Chunk8 batch dimensions and capacities"),
                contents: bytemuck::bytes_of(&[chunk_count, capacity.quads, capacity.slopes, 0]),
                usage: U::UNIFORM,
            });
        let bindings = [
            halo,
            self.lookup.as_entire_buffer_binding(),
            axis,
            lanes,
            directory,
            quads,
            slopes,
            params.as_entire_buffer_binding(),
        ];
        let entries = bindings.map(wgpu::BindingResource::Buffer);
        let entries = std::array::from_fn::<_, { STORAGE_BINDINGS as usize + 1 }, _>(|i| {
            wgpu::BindGroupEntry {
                binding: i as u32,
                resource: entries[i].clone(),
            }
        });
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Chunk8 compiler batch"),
            layout: &self.layout,
            entries: &entries,
        });

        let timestamp_writes = timestamps.map(|writes| wgpu::ComputePassTimestampWrites {
            query_set: writes.query_set,
            beginning_of_pass_write_index: Some(writes.count_begin_index),
            end_of_pass_write_index: Some(writes.emit_end_index),
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Chunk8 count, allocate and emit"),
            timestamp_writes,
        });
        pass.set_bind_group(0, &group, &[]);
        if chunk_count != 0 {
            pass.set_pipeline(&self.count);
            pass.dispatch_workgroups(chunk_count, 1, 1);
        }
        pass.set_pipeline(&self.allocate);
        pass.dispatch_workgroups(1, 1, 1);
        if chunk_count != 0 {
            pass.set_pipeline(&self.emit);
            pass.dispatch_workgroups(chunk_count, 1, 1);
        }
        Ok(())
    }
}

fn words(n: u64) -> u64 {
    n.max(1) * WORD_BYTES
}

fn check_storage_size(limits: &wgpu::Limits, name: &str, size: u64) -> Result<(), Error> {
    let max = limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size);
    if size > max {
        return Err(Error(format!(
            "{name} needs {size} bytes, storage binding limit is {max}"
        )));
    }
    Ok(())
}

fn checked_binding<'a>(
    limits: &wgpu::Limits,
    name: &str,
    mut binding: wgpu::BufferBinding<'a>,
    required: u64,
) -> Result<wgpu::BufferBinding<'a>, Error> {
    check_storage_size(limits, name, required)?;
    if !binding.buffer.usage().contains(U::STORAGE) {
        return Err(Error(format!("{name} is not a STORAGE buffer")));
    }
    let alignment = u64::from(limits.min_storage_buffer_offset_alignment);
    if !binding.offset.is_multiple_of(alignment) {
        return Err(Error(format!(
            "{name} binding offset {} is not {alignment}-byte aligned",
            binding.offset
        )));
    }
    let available = binding.buffer.size().saturating_sub(binding.offset);
    let len = binding.size.map_or(available, |v| v.get());
    if len < required || len > available {
        return Err(Error(format!(
            "{name} binding: need {required} bytes, range has {len} bytes, buffer has {available} bytes after offset"
        )));
    }
    // 只绑定实际访问的前缀，例如调用方可能提供整块较大的共享缓冲。
    binding.size = wgpu::BufferSize::new(required);
    Ok(binding)
}

fn storage(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: U::STORAGE,
        mapped_at_creation: false,
    })
}

fn shape_lookup() -> Result<[[u32; 8]; MAX_SHAPES], Error> {
    let mut words = [[0; 8]; MAX_SHAPES];
    for (shape, (faces, template)) in SHAPE_FACES.iter().zip(SHAPE_TEMPLATES.iter()).enumerate() {
        let dest = &mut words[shape];
        for d in 0..6 {
            match faces.axis_face_area(d) {
                1.0 => dest[0] |= 1 << d,
                0.5 | 0.0 => (),
                a => {
                    return Err(Error(format!(
                        "shape {shape} has unsupported axial coverage {a}"
                    )));
                }
            }
        }
        if template.triangles.len() > TRIANGLES_PER_CELL
            || template.triangles.len() != faces.triangle_mask_bits.len()
        {
            return Err(Error(format!("shape {shape} exceeds packed triangle ABI")));
        }
        for (tri, &bits) in faces.triangle_mask_bits.iter().enumerate() {
            if bits.count_ones() != 1 {
                return Err(Error(format!(
                    "shape {shape}, triangle {tri} has no unique face"
                )));
            }
            let face = bits.trailing_zeros() as usize;
            if face >= 6 {
                dest[1] |= 1 << tri;
            } else if dest[0] & (1 << face) == 0 {
                dest[2 + face] |= 1 << tri;
            }
        }
    }
    Ok(words)
}

pub(crate) fn template_abi_wgsl() -> String {
    format!(
        "const TEMPLATE_CELL_BITS: u32 = {TEMPLATE_CELL_BITS}u;
         const TEMPLATE_SHAPE_BITS: u32 = {TEMPLATE_SHAPE_BITS}u;
         const TEMPLATE_SHAPE_MASK: u32 = {}u;
         const TEMPLATE_INDEX_MASK: u32 = {TEMPLATE_INDEX_MASK}u;\n",
        TEMPLATE_SHAPES - 1,
    )
}

fn shader_source(quad_rules: &str) -> String {
    format!(
        "{}{}
         const HALO_LEN: u32 = {HALO_LEN}u;
         const HALO_WORDS: u32 = {HALO_WORDS}u;
         const OCTANT_MASK: u32 = {OCTANT_MASK}u;
         const AXIS_SLICES: u32 = {AXIS_SLICES}u;
         const AXIS_BOUND: u32 = {MAX_QUADS}u;
         const SLICE_SCRATCH: u32 = {SLICE_SCRATCH}u;
         const LANES: u32 = {LANES}u;
         const CAPACITY_FAULT: u32 = {CAPACITY_FAULT}u;
         const INVALID_HALO_FAULT: u32 = {INVALID_HALO_FAULT}u;
         {quad_rules}
         {}",
        material::abi_wgsl(),
        template_abi_wgsl(),
        include_str!("mesh.wgsl"),
    )
}

#[cfg(test)]
mod material_split_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packing_preserves_signed_chunk_octants_and_symbol_bits() {
        assert_eq!(octant_word([i32::MIN, -1, i32::MAX]), 0x880);
        assert_eq!(octant_word([-3, -2, -4]), 0x008);
        assert_eq!(
            cell_word(
                Symbol::new(voxel::StateId::from_u8(73).unwrap(), voxel::MaterialId(255)),
                RenderClass::Blend,
            ),
            0x2_ff49
        );
        assert_eq!(cell_word(Symbol::AIR, RenderClass::Opaque), 0);
    }

    #[test]
    fn compiler_shader_and_shape_lookup_validate() {
        let lut = shape_lookup().unwrap();
        assert_eq!(lut[0], [0; 8]);
        assert_eq!(lut[1], [63, 0, 0, 0, 0, 0, 0, 0]);
        for entry in &lut {
            let mut seen = 0;
            for &mask in &entry[1..] {
                assert_eq!(seen & mask, 0, "triangle appears in two face masks");
                seen |= mask;
            }
            assert_eq!(seen >> TRIANGLES_PER_CELL, 0);
        }
        for rules in [MATERIAL_QUADS, CLASS_QUADS] {
            let module = naga::front::wgsl::parse_str(&shader_source(rules)).unwrap();
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::default(),
            )
            .validate(&module)
            .unwrap();
            let mut layouter = naga::proc::Layouter::default();
            layouter.update(module.to_ctx()).unwrap();
            let shared_bytes: u32 = module
                .global_variables
                .iter()
                .filter(|(_, var)| var.space == naga::AddressSpace::WorkGroup)
                .map(|(_, var)| layouter[var.ty].size)
                .sum();
            assert_eq!(shared_bytes, SHARED_BYTES);
        }
    }
}

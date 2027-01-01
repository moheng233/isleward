//! GPU-only Chunk8 directory compaction and direct vertex pulling into the GBuffer.

use std::{
    fmt,
    num::NonZeroU64,
    sync::{Mutex, OnceLock},
};

use bootstarp_render::scene::RigidPose;
use bytemuck::{Pod, Zeroable};
use glam::{DMat4, DVec3, Vec3};
use voxel::shape::{SHAPE_COUNT, SHAPE_FACES, SHAPE_TEMPLATES};
use wgpu::{BufferUsages as U, ShaderStages as S, util::DeviceExt};

use crate::{
    gpu::{
        GBuffer,
        gbuffer::*,
        material::{self, Bucket, Complexity, Library, Material},
        scene_shared::mesh::{ChunkMeta, TEMPLATE_SHAPES, TRIANGLES_PER_CELL, template_abi_wgsl},
    },
    scene::METERS_PER_VOXEL,
};

mod frustum;
#[cfg(test)]
mod frustum_tests;
pub(crate) mod model;
mod packet;
pub(super) use packet::pack;
#[cfg(test)]
#[path = "draw/tests.rs"]
mod tests;

/// Three local i32 base coordinates (16³, or 8³ for glass) and one u32 primitive.
pub(super) const RECORD_BYTES: u64 = 16;
pub(super) const ENTITY_UNIFORM_BYTES: u64 = size_of::<FrameTransform>() as u64;
const WORKGROUP_LANES: u32 = 64;
const TRANSFORM_BANK_BYTES: u64 = 64 << 10;
const TEMPLATE_LUT_WORDS: usize = TEMPLATE_SHAPES * TRIANGLES_PER_CELL;
const PULL_WGSL: &str = include_str!("draw/pull.wgsl");
const TEMPLATE_VERTEX: &str = "vs_template";
const TEMPLATE_VERTICES: u32 = 3;

#[derive(Debug)]
pub(super) struct DrawError(String);

impl fmt::Display for DrawError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "compiled voxel draw: {}", self.0)
    }
}

impl std::error::Error for DrawError {}

/// Binding offsets are relative to the compiler's batch, never to a global directory.
pub(super) struct CompactBuffers<'a> {
    /// One `[i32; 4]` 16³ model-voxel base per input Chunk8, in compiler order.
    pub origins: wgpu::BufferBinding<'a>,
    pub directory: wgpu::BufferBinding<'a>,
    pub quads: wgpu::BufferBinding<'a>,
    pub slopes: wgpu::BufferBinding<'a>,
    /// Quads immediately followed by template triangles, with no alignment gap.
    pub records: wgpu::BufferBinding<'a>,
}

/// Per-entity camera-rebasing parameters; preflight does not enqueue any GPU writes.
#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
pub(super) struct FrameTransform {
    relative_voxel_to_clip: [[f32; 4]; 4],
    local_to_world_normal: [[f32; 4]; 3],
    camera_grid: [i32; 4],
    camera_residual: [f32; 4],
}

const _: () = assert!(ENTITY_UNIFORM_BYTES == 144 && size_of::<ChunkMeta>() == 32);

impl FrameTransform {
    /// `view_projection` maps camera-relative world positions to clip space.
    pub(super) fn new(
        pose: RigidPose,
        camera: DVec3,
        view_projection: DMat4,
    ) -> Result<Self, DrawError> {
        let c = pose.inverse_point(camera) / METERS_PER_VOXEL;
        // Clamp the anchor only for cameras outside the representable grid. The
        // residual carries the remainder; subtraction is still in one direction
        // there, so even at the edge of the grid it cannot lose nearby detail.
        let anchor = c
            .floor()
            .clamp(DVec3::splat(i32::MIN as f64), DVec3::splat(i32::MAX as f64));
        let residual = (c - anchor).as_vec3();
        let rotation = DMat4::from_quat(pose.rotation());
        let projection =
            (view_projection * rotation * DMat4::from_scale(DVec3::splat(METERS_PER_VOXEL)))
                .as_mat4();
        if !c.is_finite() || !residual.is_finite() || !projection.is_finite() {
            return Err(DrawError("non-finite camera-relative transform".into()));
        }
        let [x, y, z] = anchor.as_ivec3().to_array();
        let world = rotation.as_mat4();
        Ok(Self {
            relative_voxel_to_clip: projection.to_cols_array_2d(),
            local_to_world_normal: [world.x_axis, world.y_axis, world.z_axis].map(|v| v.to_array()),
            camera_grid: [x, y, z, 0],
            camera_residual: residual.extend(0.0).to_array(),
        })
    }
}

pub struct PreviewParent {
    uniform: wgpu::Buffer,
    binding: wgpu::BindGroup,
}

impl PreviewParent {
    pub fn update(
        &self,
        queue: &wgpu::Queue,
        pose: RigidPose,
        camera: DVec3,
        projection: DMat4,
    ) -> Result<&wgpu::BindGroup, super::CompiledSceneError> {
        let frame = FrameTransform::new(pose, camera, projection)
            .map_err(|e| super::CompiledSceneError::new(e.to_string()))?;
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&frame));
        Ok(&self.binding)
    }
}

#[derive(Default)]
pub(super) struct EntityDraw {
    slot: usize,
    transform: FrameTransform,
}

impl EntityDraw {
    pub(super) fn page_test(&self) -> impl Fn([i32; 3]) -> bool {
        let frustum = frustum::Frustum::new(&self.transform);
        move |key| frustum.intersects(key)
    }

    pub(super) fn bounds_test(&self) -> impl Fn(DVec3, DVec3) -> bool + use<> {
        frustum::Frustum::bounds_test(&self.transform)
    }
}

struct TransformTable {
    stride: usize,
    capacity: usize,
    banks: Vec<wgpu::Buffer>,
    bindings: Vec<wgpu::BindGroup>,
    bytes: Vec<u8>,
}

impl TransformTable {
    fn new(limits: &wgpu::Limits) -> Self {
        let alignment = u64::from(limits.min_uniform_buffer_offset_alignment);
        let stride = ENTITY_UNIFORM_BYTES.next_multiple_of(alignment);
        let size = TRANSFORM_BANK_BYTES.min(limits.max_buffer_size);
        Self {
            stride: stride as usize,
            capacity: (1 + (size - ENTITY_UNIFORM_BYTES) / stride) as usize,
            banks: Vec::new(),
            bindings: Vec::new(),
            bytes: Vec::new(),
        }
    }

    fn span(&self, slots: usize) -> usize {
        (slots - 1) * self.stride + size_of::<FrameTransform>()
    }

    fn resize(
        &mut self,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        template_lut: &wgpu::Buffer,
        len: usize,
    ) {
        let count = len.div_ceil(self.capacity);
        let size = self.span(self.capacity) as u64;
        // Bindings follow physical slots, not entity identities. Keep the last bank's hot slots.
        self.bindings.truncate(count * self.capacity);
        self.banks.resize_with(count, || {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Chunk8 camera rebases"),
                size,
                usage: U::UNIFORM | U::COPY_DST,
                mapped_at_creation: false,
            })
        });
        for slot in self.bindings.len()..len {
            let binding = wgpu::BufferBinding {
                buffer: &self.banks[slot / self.capacity],
                offset: (slot % self.capacity * self.stride) as u64,
                size: NonZeroU64::new(ENTITY_UNIFORM_BYTES),
            };
            self.bindings.push(bind_group(
                device,
                "Chunk8 entity draw",
                layout,
                [binding, template_lut.as_entire_buffer_binding()],
            ));
        }
    }
}

#[derive(Clone)]
pub(super) struct BatchDraw {
    span: packet::Span,
    quads: u32,
    records: u32,
    extended: u32,
    pub(super) has_glass: bool,
    runs: [Runs; 2],
}

#[derive(Clone)]
enum Runs {
    Whole(Bucket),
    Split(Vec<Run>),
}

#[derive(Clone, Copy)]
struct Run {
    bucket: Bucket,
    start: u32,
    end: u32,
}

impl BatchDraw {
    pub(super) fn counts(&self) -> [u32; 2] {
        [self.quads, self.records - self.quads]
    }

    pub(super) fn partition(&mut self, parts: impl Iterator<Item = (Bucket, [u32; 4])>) {
        let origins = [0, self.quads];
        let mut cursor = origins;
        for (bucket, [q, nq, t, nt]) in parts {
            if bucket != Bucket::Simple {
                self.extended += nq + nt;
            }
            self.has_glass |= bucket == Bucket::MixedGlass && nq + nt > 0;
            for (i, (start, len)) in [(q, nq), (t, nt)].into_iter().enumerate() {
                if len == 0 {
                    continue;
                }
                debug_assert_eq!(cursor[i], start);
                cursor[i] += len;
                let next = Run {
                    bucket,
                    start,
                    end: cursor[i],
                };
                match &mut self.runs[i] {
                    Runs::Whole(first) if start == origins[i] => *first = bucket,
                    Runs::Whole(first) if *first == bucket => (),
                    Runs::Whole(first) => {
                        let head = Run {
                            bucket: *first,
                            start: origins[i],
                            end: start,
                        };
                        self.runs[i] = Runs::Split(vec![head, next]);
                    }
                    Runs::Split(runs) => {
                        let last = runs.last_mut().unwrap();
                        if last.bucket == bucket {
                            last.end = next.end;
                        } else {
                            runs.push(next);
                        }
                    }
                }
            }
        }
        debug_assert_eq!([cursor[0], cursor[1] - self.quads], self.counts());
    }

    fn ranges(&self, template: bool, wire: bool) -> impl Iterator<Item = Run> + '_ {
        let runs = &self.runs[usize::from(template)];
        let whole = if template {
            self.quads..self.records
        } else {
            0..self.quads
        };
        let (bucket, split) = match runs {
            _ if wire => (Bucket::Simple, &[][..]),
            Runs::Whole(bucket) => (*bucket, &[][..]),
            Runs::Split(runs) => (Bucket::Simple, runs.as_slice()),
        };
        let single = (split.is_empty() && !whole.is_empty()).then_some(Run {
            bucket,
            start: whole.start,
            end: whole.end,
        });
        single.into_iter().chain(split.iter().copied())
    }

    pub(super) fn extended_records(&self) -> u64 {
        u64::from(self.extended)
    }
}

struct Pipelines {
    quad: wgpu::RenderPipeline,
    template: wgpu::RenderPipeline,
    quad_vertices: u32,
    template_vertices: u32,
}

struct Raster {
    shader: wgpu::ShaderModule,
    simple: Pipelines,
    extended: Option<Pipelines>,
    wire: OnceLock<Pipelines>,
    glass: Mutex<Vec<(wgpu::TextureFormat, Pipelines)>>,
}

impl Raster {
    fn new(device: &wgpu::Device, layout: &wgpu::PipelineLayout, complexity: &Complexity) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Chunk8 vertex pulling"),
            source: wgpu::ShaderSource::Wgsl(pull_shader_source().into()),
        });
        let simple = pipelines(device, layout, &shader, Some(Bucket::Simple));
        let extended = (!complexity.simple_only())
            .then(|| pipelines(device, layout, &shader, Some(Bucket::Extended)));
        Self {
            shader,
            simple,
            extended,
            wire: OnceLock::new(),
            glass: Mutex::default(),
        }
    }
}

pub(super) struct Draw {
    device: wgpu::Device,
    limits: wgpu::Limits,
    compact_layout: wgpu::BindGroupLayout,
    compact: wgpu::ComputePipeline,
    entity_layout: wgpu::BindGroupLayout,
    transforms: TransformTable,
    batch_layout: wgpu::BindGroupLayout,
    render_layout: wgpu::PipelineLayout,
    template_lut: wgpu::Buffer,
    pub(super) materials: Library,
    surface: Raster,
    wire_enabled: bool,
}

impl Draw {
    #[cfg(test)]
    pub(super) fn new(device: &wgpu::Device) -> Result<Self, DrawError> {
        Self::with_materials(device, None)
    }

    pub(super) fn with_materials(
        device: &wgpu::Device,
        content: Option<(&wgpu::Queue, &[Material])>,
    ) -> Result<Self, DrawError> {
        let limits = device.limits();
        if limits.max_storage_buffers_per_shader_stage < 5
            || limits.max_uniform_buffers_per_shader_stage < 1
            || limits.max_bind_groups < 3
            || limits.max_samplers_per_shader_stage == 0
            || limits.max_sampled_textures_per_shader_stage == 0
            || limits.max_bindings_per_bind_group < 6
            || limits.max_uniform_buffer_binding_size
                < material::TABLE_BYTES.max(ENTITY_UNIFORM_BYTES)
            || limits.max_compute_workgroup_size_x < WORKGROUP_LANES
            || limits.max_compute_invocations_per_workgroup < WORKGROUP_LANES
            || limits
                .max_storage_buffer_binding_size
                .min(limits.max_buffer_size)
                < (TEMPLATE_LUT_WORDS * size_of::<u32>()) as u64
        {
            return Err(DrawError(format!("insufficient device limits: {limits:?}")));
        }
        let compact_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Chunk8 compaction bindings"),
            entries: &std::array::from_fn::<_, 6, _>(|i| {
                let ty = if i == 5 {
                    wgpu::BufferBindingType::Uniform
                } else {
                    wgpu::BufferBindingType::Storage { read_only: i < 4 }
                };
                // WGSL runtime-array minimum includes the first element.
                let minimum = [16, 32, 4, 4, RECORD_BYTES, 16][i];
                buffer_entry(i as u32, S::COMPUTE, ty, minimum)
            }),
        });
        let compact_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Chunk8 compaction pipeline layout"),
                bind_group_layouts: &[Some(&compact_layout)],
                immediate_size: 0,
            });
        let compact_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Chunk8 compaction"),
            source: wgpu::ShaderSource::Wgsl(compact_shader_source().into()),
        });
        let compact = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Chunk8 compaction"),
            layout: Some(&compact_pipeline_layout),
            module: &compact_module,
            entry_point: Some("compact"),
            compilation_options: Default::default(),
            cache: None,
        });

        let read_storage = wgpu::BufferBindingType::Storage { read_only: true };
        let entity_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Chunk8 entity draw bindings"),
            entries: &[
                buffer_entry(
                    0,
                    S::VERTEX,
                    wgpu::BufferBindingType::Uniform,
                    ENTITY_UNIFORM_BYTES,
                ),
                buffer_entry(
                    1,
                    S::VERTEX,
                    read_storage,
                    (TEMPLATE_LUT_WORDS * size_of::<u32>()) as u64,
                ),
            ],
        });
        let batch_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Chunk8 batch draw bindings"),
            entries: &std::array::from_fn::<_, { packet::WIDTH }, _>(|i| {
                buffer_entry(i as u32, S::VERTEX, read_storage, RECORD_BYTES)
            }),
        });
        let materials = Library::new(device, content).map_err(DrawError)?;
        let render_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Chunk8 draw pipeline layout"),
            bind_group_layouts: &[
                Some(&entity_layout),
                Some(&batch_layout),
                Some(&materials.layout),
            ],
            immediate_size: 0,
        });
        let template_lut = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Canonical template triangle LUT"),
            contents: bytemuck::cast_slice(&template_lut()?),
            usage: U::STORAGE,
        });
        let surface = Raster::new(device, &render_layout, &materials.complexity);
        Ok(Self {
            device: device.clone(),
            transforms: TransformTable::new(&limits),
            limits,
            compact_layout,
            compact,
            entity_layout,
            batch_layout,
            render_layout,
            template_lut,
            materials,
            surface,
            wire_enabled: false,
        })
    }

    pub(super) fn set_wireframe(&mut self, enabled: bool) {
        self.wire_enabled = enabled;
    }

    pub(super) fn upload_transforms<'a>(
        &mut self,
        queue: &wgpu::Queue,
        mut entities: impl ExactSizeIterator<Item = (&'a mut EntityDraw, &'a FrameTransform)>,
    ) {
        bootstarp_render::profile_zone!("Scene.UploadTransforms");
        let table = &mut self.transforms;
        table.resize(
            &self.device,
            &self.entity_layout,
            &self.template_lut,
            entities.len(),
        );
        bootstarp_render::profile_plot!("Transform writes", table.banks.len());
        bootstarp_render::profile_plot!(
            "Transform upload bytes",
            entities.len() * table.stride
                - table.banks.len() * (table.stride - size_of::<FrameTransform>())
        );
        for (bank, uniform) in table.banks.iter().enumerate() {
            let n = entities.len().min(table.capacity);
            let bytes = table.span(n);
            if table.bytes.len() < bytes {
                table.bytes.resize(bytes, 0);
            }
            for (i, (entity, transform)) in entities.by_ref().take(n).enumerate() {
                entity.slot = bank * table.capacity + i;
                entity.transform = *transform;
                let offset = i * table.stride;
                table.bytes[offset..offset + size_of::<FrameTransform>()]
                    .copy_from_slice(bytemuck::bytes_of(transform));
            }
            queue.write_buffer(uniform, 0, &table.bytes[..bytes]);
        }
    }

    /// Convert a signed Chunk8 key to its compiler 16³ base. Positive faces
    /// and template corners can reach the inclusive upper endpoint of a chunk.
    pub(super) fn chunk_origin(chunk: [i32; 3]) -> Result<[i32; 4], DrawError> {
        let mut base = [0; 4];
        for (xyz, &key) in base.iter_mut().zip(&chunk) {
            let first = i64::from(key) * 8;
            if first < i64::from(i32::MIN) || first + 8 > i64::from(i32::MAX) {
                return Err(DrawError(format!(
                    "Chunk8 {chunk:?} exceeds the signed voxel grid"
                )));
            }
            *xyz = (first & !15) as i32;
        }
        Ok(base)
    }

    /// Encode one dispatch; neither submit nor read back here. `totals` is the
    /// verified compiler batch footer. Publish only after the compute submission
    /// is accepted, for ordered consumption on that queue, and only for a
    /// matching, fault-free compiler run.
    #[cfg(test)]
    pub(super) fn encode_compact(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        chunk_count: u32,
        totals: ChunkMeta,
        buffers: CompactBuffers<'_>,
    ) -> Result<(), DrawError> {
        self.compact_records(encoder, chunk_count, totals, buffers, None)
    }

    pub(super) fn compact_records(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        chunk_count: u32,
        totals: ChunkMeta,
        buffers: CompactBuffers<'_>,
        timestamp_writes: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) -> Result<(), DrawError> {
        let records = record_count(totals)?;
        if chunk_count > self.limits.max_compute_workgroups_per_dimension
            || (chunk_count == 0 && records != 0)
        {
            return Err(DrawError(format!(
                "invalid batch chunk count {chunk_count}"
            )));
        }
        if records == 0 {
            return Ok(());
        }

        let n = u64::from(chunk_count);
        let inputs = [
            ("chunk origins", buffers.origins, n * 16),
            (
                "compiler directory",
                buffers.directory,
                (n + 1) * size_of::<ChunkMeta>() as u64,
            ),
            (
                "compiler quads",
                buffers.quads,
                u64::from(totals.quads.max(1)) * 4,
            ),
            (
                "compiler slopes",
                buffers.slopes,
                u64::from(totals.slopes.max(1)) * 4,
            ),
        ];
        let [origins, directory, quads, slopes] = inputs.map(|(name, binding, bytes)| {
            if binding.buffer == buffers.records.buffer {
                return Err(DrawError(format!(
                    "{name} and compact records must use distinct buffers"
                )));
            }
            storage_binding(&self.limits, name, binding, bytes)
        });
        let (origins, directory, quads, slopes) = (origins?, directory?, quads?, slopes?);
        let records = storage_binding(
            &self.limits,
            "compact records",
            buffers.records,
            u64::from(records) * RECORD_BYTES,
        )?;
        let params = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Chunk8 compaction counts"),
                contents: bytemuck::bytes_of(&[chunk_count, totals.quads, totals.slopes, 0]),
                usage: U::UNIFORM,
            });
        let bind = bind_group(
            &self.device,
            "Chunk8 compaction batch",
            &self.compact_layout,
            [
                origins,
                directory,
                quads,
                slopes,
                records,
                params.as_entire_buffer_binding(),
            ],
        );
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Compact Chunk8 draw records"),
            timestamp_writes,
        });
        pass.set_pipeline(&self.compact);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(chunk_count, 1, 1);
        Ok(())
    }

    pub(super) fn bind_batch(
        &self,
        records: wgpu::BufferBinding<'_>,
        totals: ChunkMeta,
    ) -> Result<BatchDraw, DrawError> {
        let n = record_count(totals)?;
        let records = storage_binding(
            &self.limits,
            "draw records",
            records,
            u64::from(n.max(1)) * RECORD_BYTES,
        )?;
        Ok(BatchDraw {
            span: packet::Span::new(records),
            quads: totals.quads,
            records: n,
            extended: 0,
            has_glass: false,
            runs: [const { Runs::Whole(Bucket::Simple) }; 2],
        })
    }

    pub(super) fn parent_layout(&self) -> &wgpu::BindGroupLayout {
        &self.entity_layout
    }

    pub(super) fn preview_cameras(&self) -> impl Fn() -> PreviewParent + use<> {
        let device = self.device.clone();
        let layout = self.entity_layout.clone();
        let lut = self.template_lut.clone();
        move || {
            let uniform = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Preview camera rebase"),
                size: ENTITY_UNIFORM_BYTES,
                usage: U::UNIFORM | U::COPY_DST,
                mapped_at_creation: false,
            });
            let binding = bind_group(
                &device,
                "Preview parent",
                &layout,
                [
                    uniform.as_entire_buffer_binding(),
                    lut.as_entire_buffer_binding(),
                ],
            );
            PreviewParent { uniform, binding }
        }
    }

    pub(super) fn parent_binding(&self, entity: &EntityDraw) -> &wgpu::BindGroup {
        &self.transforms.bindings[entity.slot]
    }

    #[cfg(test)]
    pub(super) fn render<'a>(
        &'a self,
        encoder: &mut wgpu::CommandEncoder,
        target: &GBuffer,
        batches: impl Clone + Iterator<Item = (&'a EntityDraw, &'a BatchDraw)>,
        timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) -> (usize, usize) {
        self.render_with(encoder, target, batches, timestamp_writes, |_| {})
    }

    pub(super) fn render_with<'a>(
        &'a self,
        encoder: &mut wgpu::CommandEncoder,
        target: &GBuffer,
        batches: impl Clone + Iterator<Item = (&'a EntityDraw, &'a BatchDraw)>,
        timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
        append: impl FnOnce(&mut wgpu::RenderPass<'_>),
    ) -> (usize, usize) {
        let raster = &self.surface;
        let wire = self.wire_enabled.then(|| {
            raster
                .wire
                .get_or_init(|| pipelines(&self.device, &self.render_layout, &raster.shader, None))
        });
        let colors = target.color_attachments(wgpu::Color::BLACK);
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Scene geometry"),
            color_attachments: &colors,
            depth_stencil_attachment: Some(target.depth_attachment()),
            timestamp_writes,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_bind_group(2, &self.materials.bind, &[]);
        let (direct, bindings) = draw_streams(&mut pass, Layer::Opaque, self, batches.clone());
        bootstarp_render::profile_plot!("Draw direct calls", direct);
        bootstarp_render::profile_plot!("Draw record bindings", bindings);
        if let Some(wire) = wire {
            draw_streams(&mut pass, Layer::Wire(wire), self, batches);
        }
        append(&mut pass);
        (direct, bindings)
    }

    pub(super) fn render_glass<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'_>,
        format: wgpu::TextureFormat,
        batches: impl Clone + Iterator<Item = (&'a EntityDraw, &'a BatchDraw)>,
    ) {
        let mut cache = self.surface.glass.lock().unwrap();
        let pipelines = match cache.iter().position(|(key, _)| *key == format) {
            Some(index) => &cache[index].1,
            None => {
                let make = pipeline_factory(
                    &self.device,
                    &self.render_layout,
                    &self.surface.shader,
                    [format],
                    RasterMode::Glass,
                );
                cache.push((
                    format,
                    Pipelines {
                        quad: make("Glass quads", "vs_linear_quad", "fs_glass"),
                        template: make("Glass templates", TEMPLATE_VERTEX, "fs_glass"),
                        quad_vertices: 6,
                        template_vertices: TEMPLATE_VERTICES,
                    },
                ));
                &cache.last().unwrap().1
            }
        };
        pass.set_bind_group(2, &self.materials.bind, &[]);
        let (_calls, _) = draw_streams(pass, Layer::Glass(pipelines), self, batches);
        bootstarp_render::profile_plot!("Glass direct calls", _calls);
    }
}

fn record_count(total: ChunkMeta) -> Result<u32, DrawError> {
    if total.faults != 0 || total.quad_base != 0 || total.slope_base != 0 {
        return Err(DrawError(format!(
            "invalid compiler batch footer: {total:?}"
        )));
    }
    total
        .quads
        .checked_add(total.slopes)
        .ok_or_else(|| DrawError("draw record count overflow".into()))
}

fn storage_binding<'a>(
    limits: &wgpu::Limits,
    name: &str,
    binding: wgpu::BufferBinding<'a>,
    bytes: u64,
) -> Result<wgpu::BufferBinding<'a>, DrawError> {
    let available = binding.buffer.size().saturating_sub(binding.offset);
    let bound = binding.size.map_or(available, NonZeroU64::get);
    if !binding.buffer.usage().contains(U::STORAGE)
        || !binding
            .offset
            .is_multiple_of(u64::from(limits.min_storage_buffer_offset_alignment))
        || bytes > limits.max_storage_buffer_binding_size
        || bytes > bound
        || bound > available
    {
        return Err(DrawError(format!(
            "{name}: cannot bind {bytes} storage bytes at offset {} (binding {bound}, available {available})",
            binding.offset
        )));
    }
    Ok(wgpu::BufferBinding {
        size: NonZeroU64::new(bytes),
        ..binding
    })
}

fn buffer_entry(
    binding: u32,
    visibility: S,
    ty: wgpu::BufferBindingType,
    bytes: u64,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: NonZeroU64::new(bytes),
        },
        count: None,
    }
}

fn bind_group<const N: usize>(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    bindings: [wgpu::BufferBinding<'_>; N],
) -> wgpu::BindGroup {
    let mut n = 0;
    let entries = bindings.map(|buffer| {
        let binding = n;
        n += 1;
        wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::Buffer(buffer),
        }
    });
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &entries,
    })
}

fn compact_shader_source() -> String {
    template_abi_wgsl() + include_str!("draw/compact.wgsl")
}

fn pull_shader_source() -> String {
    let mut source = template_abi_wgsl() + render_view::PARENT_WGSL + PULL_WGSL;
    material::append_shader(&mut source);
    source.push_str(&format!(
        "\nconst METERS_PER_VOXEL: f32 = {METERS_PER_VOXEL};\n"
    ));
    source.push_str(include_str!("draw/surface.wgsl"));
    source
}

fn template_index(shape: usize, triangle: usize) -> usize {
    shape + TEMPLATE_SHAPES * triangle
}

/// Only the fixed canonical shape library (4 KiB), never per-scene vertices or indices.
fn template_lut() -> Result<[u32; TEMPLATE_LUT_WORDS], DrawError> {
    let mut lut = [0; TEMPLATE_LUT_WORDS];
    for (shape, template) in SHAPE_TEMPLATES[..SHAPE_COUNT].iter().enumerate() {
        if template.triangles.len() > TRIANGLES_PER_CELL {
            return Err(DrawError(
                "template table exceeds the compiler index width".into(),
            ));
        }
        // 整面与同材质玻璃半面相接，只画整面剩余的半个三角，沿用半面所在格和记录容量。
        let complements = SHAPE_FACES[shape]
            .axis
            .iter()
            .enumerate()
            .filter_map(|(dir, face)| {
                let &[mut tri] = face.as_slice() else {
                    return None;
                };
                let axis = dir / 2;
                for point in &mut tri.vertices {
                    point[(axis + 1) % 3] = 1. - point[(axis + 1) % 3];
                    point[(axis + 2) % 3] = 1. - point[(axis + 2) % 3];
                }
                tri.vertices.swap(1, 2);
                Some((TRIANGLES_PER_CELL - 1 - dir, tri))
            });
        for (tri_index, tri) in template
            .triangles
            .iter()
            .copied()
            .enumerate()
            .chain(complements)
        {
            if lut[template_index(shape, tri_index)] != 0 {
                return Err(DrawError(format!(
                    "template index collision at {shape}/{tri_index}"
                )));
            }
            let mut word = 0;
            for (j, corner) in tri.vertices.iter().flat_map(|v| v.to_array()).enumerate() {
                if corner != 0.0 && corner != 1.0 {
                    return Err(DrawError(format!(
                        "non-grid vertex in template {shape}/{tri_index}"
                    )));
                }
                word |= (corner as u32) << j;
            }
            let normal = tri.normal_unscaled();
            if normal == Vec3::ZERO {
                return Err(DrawError(format!(
                    "degenerate triangle in template {shape}/{tri_index}"
                )));
            }
            for (axis, n) in normal.to_array().into_iter().enumerate() {
                if n != -1.0 && n != 0.0 && n != 1.0 {
                    return Err(DrawError(format!(
                        "non-grid normal in template {shape}/{tri_index}"
                    )));
                }
                word |= ((n as i32 + 1) as u32) << (9 + axis * 2);
            }
            lut[template_index(shape, tri_index)] = word;
        }
    }
    Ok(lut)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RasterMode {
    Fill,
    Glass,
    PolygonLine,
    LineList,
}

fn pipeline_factory<const N: usize>(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    formats: [wgpu::TextureFormat; N],
    mode: RasterMode,
) -> impl Fn(&str, &str, &str) -> wgpu::RenderPipeline {
    let wire = matches!(mode, RasterMode::PolygonLine | RasterMode::LineList);
    let native_line = mode == RasterMode::PolygonLine;
    let fallback_line = mode == RasterMode::LineList;
    let targets = formats.map(|format| {
        Some(wgpu::ColorTargetState {
            format,
            blend: (mode == RasterMode::Glass).then_some(wgpu::BlendState::ALPHA_BLENDING),
            write_mask: wgpu::ColorWrites::ALL,
        })
    });
    move |label, vertex, fragment| {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module: shader,
                entry_point: Some(vertex),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: match mode {
                        RasterMode::Fill => &[("FILTER_GLASS", 0.)],
                        RasterMode::Glass => &[("FILTER_GLASS", 1.)],
                        _ => &[],
                    },
                    ..Default::default()
                },
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: if fallback_line {
                    wgpu::PrimitiveTopology::LineList
                } else {
                    wgpu::PrimitiveTopology::TriangleList
                },
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: if wire { None } else { Some(wgpu::Face::Back) },
                polygon_mode: if native_line {
                    wgpu::PolygonMode::Line
                } else {
                    wgpu::PolygonMode::Fill
                },
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: GBUFFER_FORMAT_DEPTH,
                depth_write_enabled: Some(mode == RasterMode::Fill),
                depth_compare: Some(if wire {
                    wgpu::CompareFunction::GreaterEqual
                } else {
                    wgpu::CompareFunction::Greater
                }),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: shader,
                entry_point: Some(fragment),
                compilation_options: Default::default(),
                targets: &targets,
            }),
            multiview_mask: None,
            cache: None,
        })
    }
}

fn pipelines(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    bucket: Option<Bucket>,
) -> Pipelines {
    let wire = bucket.is_none();
    let fill = match bucket {
        Some(Bucket::Simple) => "fs_simple",
        Some(Bucket::Extended | Bucket::MixedGlass) => "fs_extended",
        None => "",
    };
    let mode = if !wire {
        RasterMode::Fill
    } else if device
        .features()
        .contains(wgpu::Features::POLYGON_MODE_LINE)
    {
        RasterMode::PolygonLine
    } else {
        RasterMode::LineList
    };
    let fallback_line = mode == RasterMode::LineList;
    let make = pipeline_factory(device, layout, shader, COLOR_FORMATS, mode);
    Pipelines {
        quad: make(
            if wire {
                "Compiled quad wireframe"
            } else {
                "Compiled quad fill"
            },
            if fallback_line {
                "vs_linear_edges"
            } else {
                "vs_linear_quad"
            },
            if wire { "fs_quad_wire" } else { fill },
        ),
        template: make(
            if wire {
                "Compiled template wireframe"
            } else {
                "Compiled template fill"
            },
            if fallback_line {
                "vs_template_edges"
            } else {
                TEMPLATE_VERTEX
            },
            if wire { "fs_template_wire" } else { fill },
        ),
        quad_vertices: if fallback_line { 12 } else { 6 },
        template_vertices: if fallback_line { 6 } else { TEMPLATE_VERTICES },
    }
}

#[derive(Clone, Copy)]
enum Layer<'a> {
    Opaque,
    Wire(&'a Pipelines),
    Glass(&'a Pipelines),
}

fn draw_streams<'a>(
    pass: &mut wgpu::RenderPass<'_>,
    layer: Layer<'_>,
    draw: &Draw,
    batches: impl Clone + Iterator<Item = (&'a EntityDraw, &'a BatchDraw)>,
) -> (usize, usize) {
    let mut direct = 0;
    let mut bindings = 0;
    for template in [false, true] {
        let mut active = None;
        let mut previous = None;
        let mut bound = None;
        // Preserve the winner for equal-depth faces, including across bucket boundaries.
        let mut stream = batches
            .clone()
            .flat_map(|(entity, batch)| {
                batch
                    .ranges(template, matches!(layer, Layer::Wire(_)))
                    .filter(move |run| {
                        !matches!(layer, Layer::Glass(_)) || run.bucket == Bucket::MixedGlass
                    })
                    .map(move |run| (entity, batch, run))
            })
            .peekable();
        while let Some((entity, batch, run)) = stream.next() {
            let pipelines = match (layer, run.bucket) {
                (Layer::Wire(p) | Layer::Glass(p), _) => p,
                (_, Bucket::Simple) => &draw.surface.simple,
                (_, Bucket::Extended | Bucket::MixedGlass) => draw
                    .surface
                    .extended
                    .as_ref()
                    .expect("extended material pipeline"),
            };
            let (pipeline, vertices) = if template {
                (&pipelines.template, pipelines.template_vertices)
            } else {
                (&pipelines.quad, pipelines.quad_vertices)
            };
            if active != Some(run.bucket) {
                pass.set_pipeline(pipeline);
                active = Some(run.bucket);
            }
            if previous != Some(entity.slot) {
                pass.set_bind_group(0, &draw.transforms.bindings[entity.slot], &[]);
                previous = Some(entity.slot);
            }
            let bind = batch.span.binding(draw);
            if bound != Some(bind) {
                pass.set_bind_group(1, bind, &[]);
                bound = Some(bind);
                bindings += 1;
            }
            if template {
                pass.draw(0..vertices, run.start..run.end);
                direct += 1;
                continue;
            }
            let first = batch.span.first + run.start;
            let mut end = batch.span.first + run.end;
            while let Some((next_entity, next, next_run)) = stream.peek()
                && entity.slot == next_entity.slot
                && run.bucket == next_run.bucket
                && next_run.start == 0
                && batch.span.continues(&next.span, end)
            {
                end += next_run.end;
                stream.next();
            }
            for (vertices, instances) in linear_draws(vertices, first..end) {
                pass.draw(vertices, instances);
                direct += 1;
            }
        }
    }
    (direct, bindings)
}

fn linear_draws(
    stride: u32,
    records: std::ops::Range<u32>,
) -> impl Iterator<Item = (std::ops::Range<u32>, std::ops::Range<u32>)> {
    let mut first = records.start;
    std::iter::from_fn(move || {
        let count = (records.end - first).min(u32::MAX / stride);
        if count == 0 {
            return None;
        }
        let draw = (0..count * stride, first..first + 1);
        first += count;
        Some(draw)
    })
}

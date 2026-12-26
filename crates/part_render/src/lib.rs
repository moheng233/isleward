mod compact;
mod preview;

use compact::CompactPiece;
use render_view::{GBUFFER_FORMAT_A, GBUFFER_FORMAT_B, GBUFFER_FORMAT_DEPTH};
use std::sync::OnceLock;
use wgpu::util::DeviceExt;

pub use preview::{PreviewPipeline, Scan, ScanBatch, ScanPipeline};

const VOXELS_PER_METER: f32 = 1.0 / render_view::METERS_PER_VOXEL as f32;

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PieceVertex {
    pub vertex: Vertex,
    pub piece: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct PieceTransform {
    pub origin: [f32; 3],
    pub axes: [[f32; 3]; 3],
    pub tint: [f32; 3],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PieceEncoding {
    Full,
    Compact,
}

impl PieceEncoding {
    pub const fn stride(self) -> u64 {
        match self {
            Self::Full => size_of::<PackedPiece>() as u64,
            Self::Compact => size_of::<CompactPiece>() as u64,
        }
    }
}

trait PieceRecord: bytemuck::Pod {
    const ENCODING: PieceEncoding;

    fn pack(piece: &PieceTransform, piece_count: u32) -> Result<(Self, f64), &'static str>;
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PackedPiece {
    axes_and_origin: [[f32; 4]; 3],
    tint: [f32; 3],
    piece_count: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Instance {
    pub origin: [i32; 3],
    pub axes: [[i32; 3]; 3],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PackedInstance {
    origin: [i32; 3],
    axes: u32,
}

const _: () = {
    assert!(size_of::<Vertex>() == 36 && size_of::<PackedInstance>() == 16);
    assert!(size_of::<PieceVertex>() == 40 && size_of::<PackedPiece>() == 64);
};

impl TryFrom<&Instance> for PackedInstance {
    type Error = &'static str;

    fn try_from(instance: &Instance) -> Result<Self, Self::Error> {
        let mut columns = [0; 3];
        let mut used = 0;
        let mut negatives = 0;
        let mut axes = 0;
        for (i, column) in instance.axes.iter().enumerate() {
            let mut axis = None;
            for (j, &entry) in column.iter().enumerate() {
                match entry {
                    0 => (),
                    -1 | 1 if axis.is_none() => axis = Some((j, entry < 0)),
                    _ => return Err("each axis must be a signed unit vector"),
                }
            }
            let (j, negative) = axis.ok_or("each axis must be a signed unit vector")?;
            if used & (1 << j) != 0 {
                return Err("axes must use distinct parent dimensions");
            }
            used |= 1 << j;
            columns[i] = j;
            negatives += u32::from(negative);
            // One 3-bit code per column: 2 dimension bits and 1 sign bit.
            axes |= ((j as u32) | u32::from(negative) << 2) << (i * 3);
        }
        let [x, y, z] = columns;
        let inversions = u32::from(x > y) + u32::from(x > z) + u32::from(y > z);
        if !(inversions + negatives).is_multiple_of(2) {
            return Err("axes must preserve orientation");
        }

        Ok(Self {
            origin: instance.origin,
            axes,
        })
    }
}

impl PackedPiece {
    fn new(piece: &PieceTransform, piece_count: u32) -> Result<Self, &'static str> {
        piece.validated_frame()?;
        Ok(Self {
            axes_and_origin: std::array::from_fn(|i| {
                let [x, y, z] = piece.axes[i];
                [x, y, z, piece.origin[i]]
            }),
            tint: piece.tint,
            piece_count,
        })
    }
}

impl PieceRecord for PackedPiece {
    const ENCODING: PieceEncoding = PieceEncoding::Full;

    fn pack(piece: &PieceTransform, piece_count: u32) -> Result<(Self, f64), &'static str> {
        Ok((Self::new(piece, piece_count)?, 0.0))
    }
}

struct PieceFrame {
    unit: [[f64; 3]; 3],
    scale: [f64; 3],
}

impl PieceTransform {
    fn validated_frame(&self) -> Result<PieceFrame, &'static str> {
        if !self
            .origin
            .iter()
            .all(|p| (VOXELS_PER_METER * p).is_finite())
        {
            return Err("origin must be finite in voxel units");
        }
        if !self.tint.iter().all(|c| (0.0..=1.0).contains(c)) {
            return Err("linear tint must be in [0, 1]");
        }

        let mut unit = self.axes.map(|axis| axis.map(f64::from));
        let mut scale = [0.0; 3];
        for (axis, scale) in unit.iter_mut().zip(&mut scale) {
            let length_sq = dot(*axis, *axis);
            // Leave headroom for the shader's inverse lengths and normal normalization.
            if !(4.0 * f64::from(f32::MIN_POSITIVE)..=f64::from(f32::MAX) / 4.0)
                .contains(&length_sq)
            {
                return Err("axis squared length is outside the finite GPU range");
            }
            *scale = length_sq.sqrt();
            *axis = axis.map(|n| n / *scale);
        }
        let [x, y, z] = unit;
        if [dot(x, y), dot(y, z), dot(z, x)]
            .into_iter()
            .any(|d| d.abs() > 1e-5)
        {
            return Err("axes must be mutually orthogonal");
        }
        if (0..3)
            .map(|i| x[i] * (y[(i + 1) % 3] * z[(i + 2) % 3] - y[(i + 2) % 3] * z[(i + 1) % 3]))
            .sum::<f64>()
            <= 0.0
        {
            return Err("axes must preserve orientation");
        }
        Ok(PieceFrame { unit, scale })
    }
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.into_iter().zip(b).map(|(a, b)| a * b).sum()
}

#[derive(Clone)]
pub struct Mesh {
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    index_count: u32,
    piece_count: Option<u32>,
}

impl Mesh {
    pub const SEGMENTED_VERTEX_STRIDE: u64 = size_of::<PieceVertex>() as u64;

    pub fn new(
        device: &wgpu::Device,
        vertices: &[Vertex],
        indices: &[u32],
    ) -> Result<Self, String> {
        Self::upload(device, vertices, indices, None)
    }

    pub fn new_segmented(
        device: &wgpu::Device,
        vertices: &[PieceVertex],
        indices: &[u32],
        piece_count: u32,
    ) -> Result<Self, String> {
        Self::upload(device, vertices, indices, Some(piece_count))
    }

    fn upload<V: MeshVertex>(
        device: &wgpu::Device,
        vertices: &[V],
        indices: &[u32],
        piece_count: Option<u32>,
    ) -> Result<Self, String> {
        let max_size = device.limits().max_buffer_size;
        check_capacity::<V>(vertices.len(), max_size, "vertex")?;
        let index_count = check_capacity::<u32>(indices.len(), max_size, "index")?;
        validate_piece_mesh(vertices, indices, piece_count.unwrap_or(1))?;
        Ok(Self {
            vertices: upload(
                device,
                "Part vertices",
                vertices,
                wgpu::BufferUsages::VERTEX,
            ),
            indices: upload(device, "Part indices", indices, wgpu::BufferUsages::INDEX),
            index_count,
            piece_count,
        })
    }

    pub fn bytes(&self) -> u64 {
        self.vertices.size() + self.indices.size()
    }
}

pub struct Instances {
    buffer: Option<wgpu::Buffer>,
    count: u32,
    palette: Option<PiecePalette>,
}

struct PiecePalette {
    buffer: wgpu::Buffer,
    group: wgpu::BindGroup,
    piece_count: u32,
    encoding: PieceEncoding,
    max_coefficient_error: f64,
}

impl Instances {
    pub const STRIDE: u64 = size_of::<PackedInstance>() as u64;
    pub const PIECE_STRIDE: u64 = size_of::<PackedPiece>() as u64;

    pub fn new(device: &wgpu::Device, instances: &[Instance]) -> Result<Self, String> {
        let count = check_capacity::<PackedInstance>(
            instances.len(),
            device.limits().max_buffer_size,
            "instance",
        )?;
        Ok(Self {
            buffer: upload_instances(device, instances)?,
            count,
            palette: None,
        })
    }

    pub fn segmented(
        device: &wgpu::Device,
        pipeline: &PartPipeline,
        instances: &[Instance],
        piece_count: u32,
        pieces: &[PieceTransform],
    ) -> Result<Self, String> {
        Self::segmented_with_encoding(
            device,
            pipeline,
            instances,
            piece_count,
            pieces,
            PieceEncoding::Full,
        )
    }

    pub fn segmented_with_encoding(
        device: &wgpu::Device,
        pipeline: &PartPipeline,
        instances: &[Instance],
        piece_count: u32,
        pieces: &[PieceTransform],
        encoding: PieceEncoding,
    ) -> Result<Self, String> {
        Self::segmented_with_layout(device, instances, piece_count, pieces, encoding, || {
            &pipeline
                .segmented(encoding)
                .get_or_init(|| SegmentedPipeline::new(device, pipeline, encoding))
                .layout
        })
    }

    fn segmented_with_layout<'a>(
        device: &wgpu::Device,
        instances: &[Instance],
        piece_count: u32,
        pieces: &[PieceTransform],
        encoding: PieceEncoding,
        palette_layout: impl FnOnce() -> &'a wgpu::BindGroupLayout,
    ) -> Result<Self, String> {
        match encoding {
            PieceEncoding::Full => Self::upload_segmented::<PackedPiece>(
                device,
                instances,
                piece_count,
                pieces,
                palette_layout,
            ),
            PieceEncoding::Compact => Self::upload_segmented::<CompactPiece>(
                device,
                instances,
                piece_count,
                pieces,
                palette_layout,
            ),
        }
    }

    fn upload_segmented<'a, T: PieceRecord>(
        device: &wgpu::Device,
        instances: &[Instance],
        piece_count: u32,
        pieces: &[PieceTransform],
        palette_layout: impl FnOnce() -> &'a wgpu::BindGroupLayout,
    ) -> Result<Self, String> {
        let limits = device.limits();
        let count =
            check_capacity::<PackedInstance>(instances.len(), limits.max_buffer_size, "instance")?;
        check_palette(
            T::ENCODING,
            count,
            piece_count,
            pieces.len(),
            limits
                .max_storage_buffer_binding_size
                .min(limits.max_buffer_size),
        )?;
        if count == 0 {
            return Ok(Self {
                buffer: None,
                count,
                palette: None,
            });
        }
        if !Self::supports_segmented(device) {
            return Err("device limits do not support segmented part rendering".into());
        }

        let mut packed = Vec::new();
        let mut max_coefficient_error = 0.0_f64;
        packed
            .try_reserve_exact(pieces.len())
            .map_err(|error| format!("cannot allocate packed part pieces: {error}"))?;
        for (i, piece) in pieces.iter().enumerate() {
            let (record, error) = T::pack(piece, piece_count).map_err(|error| {
                format!(
                    "instance {}, piece {}: {error}",
                    i / piece_count as usize,
                    i % piece_count as usize
                )
            })?;
            packed.push(record);
            max_coefficient_error = max_coefficient_error.max(error);
        }
        let buffer = upload_instances(device, instances)?;
        let palette = upload(
            device,
            "Part piece palette",
            &packed,
            wgpu::BufferUsages::STORAGE,
        );
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Part piece palette group"),
            layout: palette_layout(),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: palette.as_entire_binding(),
            }],
        });
        Ok(Self {
            buffer,
            count,
            palette: Some(PiecePalette {
                buffer: palette,
                group,
                piece_count,
                encoding: T::ENCODING,
                max_coefficient_error,
            }),
        })
    }

    pub fn bytes(&self) -> u64 {
        self.buffer.as_ref().map_or(0, wgpu::Buffer::size)
            + self
                .palette
                .as_ref()
                .map_or(0, |palette| palette.buffer.size())
    }

    fn supports_segmented(device: &wgpu::Device) -> bool {
        let limits = device.limits();
        limits.max_storage_buffers_in_vertex_stage >= 1
            && limits.max_bind_groups >= 2
            && limits.max_bind_groups_plus_vertex_buffers >= 4
            && limits.max_vertex_attributes >= 6
            && limits.max_vertex_buffer_array_stride >= Mesh::SEGMENTED_VERTEX_STRIDE as u32
    }

    pub fn max_position_quantization_error(&self, max_abs_local_coordinate: f64) -> f64 {
        assert!(max_abs_local_coordinate.is_finite() && max_abs_local_coordinate >= 0.0);
        self.palette.as_ref().map_or(0.0, |palette| {
            max_abs_local_coordinate * palette.max_coefficient_error
        })
    }
}

fn check_palette(
    encoding: PieceEncoding,
    count: u32,
    piece_count: u32,
    len: usize,
    byte_limit: u64,
) -> Result<(), String> {
    if piece_count == 0 {
        return Err("piece count must be positive".into());
    }
    let expected = u64::from(count) * u64::from(piece_count);
    if u64::try_from(len) != Ok(expected) {
        return Err(format!(
            "piece palette length is {len}; expected {expected}"
        ));
    }
    check_strided_capacity(len, encoding.stride(), byte_limit, "piece palette")?;
    Ok(())
}

fn upload_instances(
    device: &wgpu::Device,
    instances: &[Instance],
) -> Result<Option<wgpu::Buffer>, String> {
    if instances.is_empty() {
        return Ok(None);
    }
    let mut data = Vec::new();
    data.try_reserve_exact(instances.len())
        .map_err(|error| format!("cannot allocate packed part instances: {error}"))?;
    for (i, instance) in instances.iter().enumerate() {
        data.push(
            PackedInstance::try_from(instance).map_err(|error| format!("instance {i}: {error}"))?,
        );
    }
    Ok(Some(upload(
        device,
        "Part instances",
        &data,
        wgpu::BufferUsages::VERTEX,
    )))
}

pub struct PartPipeline {
    pipeline: wgpu::RenderPipeline,
    parent_layout: wgpu::BindGroupLayout,
    target: Target,
    segmented_full: OnceLock<SegmentedPipeline>,
    segmented_compact: OnceLock<SegmentedPipeline>,
}

impl PartPipeline {
    pub fn new(device: &wgpu::Device, parent_layout: &wgpu::BindGroupLayout) -> Self {
        Self::with_target(device, parent_layout, Target::Geometry)
    }

    pub fn for_model(
        device: &wgpu::Device,
        parent_layout: &wgpu::BindGroupLayout,
        lighting: &str,
    ) -> Self {
        let shader = format!("{lighting}\n{}", include_str!("part_model.wgsl"));
        Self::with_target(device, parent_layout, Target::Model(shader))
    }

    fn with_target(
        device: &wgpu::Device,
        parent_layout: &wgpu::BindGroupLayout,
        target: Target,
    ) -> Self {
        Self {
            pipeline: create_pipeline(device, &[Some(parent_layout)], None, &target),
            parent_layout: parent_layout.clone(),
            target,
            segmented_full: OnceLock::new(),
            segmented_compact: OnceLock::new(),
        }
    }

    fn segmented(&self, encoding: PieceEncoding) -> &OnceLock<SegmentedPipeline> {
        match encoding {
            PieceEncoding::Full => &self.segmented_full,
            PieceEncoding::Compact => &self.segmented_compact,
        }
    }

    pub fn draw(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        parent: &wgpu::BindGroup,
        mesh: &Mesh,
        instances: &Instances,
    ) {
        if instances.buffer.is_none() {
            return;
        }
        if let Some(palette) = &instances.palette {
            let segmented = self
                .segmented(palette.encoding)
                .get()
                .expect("segmented instances require their initialized part pipeline");
            pass.set_pipeline(&segmented.pipeline);
        } else {
            pass.set_pipeline(&self.pipeline);
        }
        draw_mesh(pass, parent, mesh, instances);
    }
}

fn draw_mesh(
    pass: &mut wgpu::RenderPass<'_>,
    parent: &wgpu::BindGroup,
    mesh: &Mesh,
    instances: &Instances,
) {
    let Some(buffer) = &instances.buffer else {
        return;
    };
    assert_eq!(
        mesh.piece_count,
        instances
            .palette
            .as_ref()
            .map(|palette| palette.piece_count),
        "part mesh and instances must have the same format and piece count",
    );
    if let Some(palette) = &instances.palette {
        pass.set_bind_group(1, &palette.group, &[]);
    }
    pass.set_bind_group(0, parent, &[]);
    pass.set_vertex_buffer(0, mesh.vertices.slice(..));
    pass.set_vertex_buffer(1, buffer.slice(..));
    pass.set_index_buffer(mesh.indices.slice(..), wgpu::IndexFormat::Uint32);
    pass.draw_indexed(0..mesh.index_count, 0, 0..instances.count);
}

struct SegmentedPipeline {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
}

impl SegmentedPipeline {
    fn new(device: &wgpu::Device, base: &PartPipeline, encoding: PieceEncoding) -> Self {
        let layout = palette_layout(device, encoding);
        let pipeline = create_pipeline(
            device,
            &[Some(&base.parent_layout), Some(&layout)],
            Some(encoding),
            &base.target,
        );
        Self { layout, pipeline }
    }
}

fn palette_layout(device: &wgpu::Device, encoding: PieceEncoding) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Part piece palette layout"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(encoding.stride()),
            },
            count: None,
        }],
    })
}

enum Target {
    Geometry,
    Model(String),
    Preview,
    Scan,
}

fn create_pipeline(
    device: &wgpu::Device,
    bind_group_layouts: &[Option<&wgpu::BindGroupLayout>],
    encoding: Option<PieceEncoding>,
    target: &Target,
) -> wgpu::RenderPipeline {
    let segmented_shader = encoding.map(|encoding| match encoding {
        PieceEncoding::Full => include_str!("part_segmented.wgsl"),
        PieceEncoding::Compact => include_str!("part_segmented_compact.wgsl"),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("Part pipeline layout"),
        bind_group_layouts,
        immediate_size: 0,
    });
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("Part shader"),
        source: wgpu::ShaderSource::Wgsl(
            format!(
                "const VOXELS_PER_METER: f32 = {VOXELS_PER_METER:?};\n{}\n{}\n{}\n{}\n{}",
                render_view::PARENT_WGSL,
                include_str!("part.wgsl"),
                segmented_shader.map_or(include_str!("part_rigid_vertex.wgsl"), |_| include_str!(
                    "part_segmented_vertex.wgsl"
                )),
                segmented_shader.unwrap_or_default(),
                match target {
                    Target::Geometry => "",
                    Target::Model(shader) => shader.as_str(),
                    Target::Preview => include_str!("part_preview.wgsl"),
                    Target::Scan => include_str!("part_scan.wgsl"),
                },
            )
            .into(),
        ),
    });
    let (array_stride, attributes): (_, &[_]) = if segmented_shader.is_some() {
        (
            Mesh::SEGMENTED_VERTEX_STRIDE,
            &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x3, 5 => Uint32],
        )
    } else {
        (
            size_of::<Vertex>() as u64,
            &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x3],
        )
    };
    let color_target = |format| {
        Some(wgpu::ColorTargetState {
            format,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        })
    };
    let pipeline_targets = [GBUFFER_FORMAT_A, GBUFFER_FORMAT_B].map(color_target);
    let preview_targets = [color_target(PreviewPipeline::COLOR_FORMAT)];
    let (vertex, fragment, targets): (_, _, &[_]) = match target {
        Target::Geometry => ("vs_part", "fs_part", &pipeline_targets),
        Target::Model(_) => ("vs_part", "fs_model_part", &preview_targets),
        Target::Preview => ("vs_part", "fs_preview_part", &preview_targets),
        Target::Scan => ("vs_scan", "fs_scan", &preview_targets),
    };
    let buffers = [
        Some(wgpu::VertexBufferLayout {
            array_stride,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes,
        }),
        Some(wgpu::VertexBufferLayout {
            array_stride: size_of::<PackedInstance>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &wgpu::vertex_attr_array![3 => Sint32x3, 4 => Uint32],
        }),
        Some(wgpu::VertexBufferLayout {
            array_stride: size_of::<Scan>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &wgpu::vertex_attr_array![6 => Float32x4],
        }),
    ];
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("Part pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some(vertex),
            compilation_options: Default::default(),
            buffers: if matches!(target, Target::Scan) {
                &buffers
            } else {
                &buffers[..2]
            },
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: Some(wgpu::Face::Back),
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: GBUFFER_FORMAT_DEPTH,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Greater),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some(fragment),
            compilation_options: Default::default(),
            targets,
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn upload<T: bytemuck::Pod>(
    device: &wgpu::Device,
    label: &str,
    data: &[T],
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(data),
        usage,
    })
}

fn check_capacity<T>(count: usize, max_size: u64, label: &str) -> Result<u32, String> {
    check_strided_capacity(count, size_of::<T>() as u64, max_size, label)
}

fn check_strided_capacity(
    count: usize,
    stride: u64,
    max_size: u64,
    label: &str,
) -> Result<u32, String> {
    let count = u32::try_from(count).map_err(|_| format!("{label} count exceeds u32"))?;
    let bytes = u64::from(count) * stride;
    if bytes > max_size {
        return Err(format!(
            "{label} buffer needs {bytes} bytes; limit is {max_size}"
        ));
    }
    Ok(count)
}

trait MeshVertex: bytemuck::Pod {
    fn parts(&self) -> (&Vertex, u32);
}

impl MeshVertex for Vertex {
    fn parts(&self) -> (&Vertex, u32) {
        (self, 0)
    }
}

impl MeshVertex for PieceVertex {
    fn parts(&self) -> (&Vertex, u32) {
        (&self.vertex, self.piece)
    }
}

fn validate_piece_mesh<V: MeshVertex>(
    vertices: &[V],
    indices: &[u32],
    piece_count: u32,
) -> Result<(), String> {
    if piece_count == 0 {
        return Err("piece count must be positive".into());
    }
    if vertices.is_empty() || indices.is_empty() || !indices.len().is_multiple_of(3) {
        return Err("mesh must contain complete indexed triangles".into());
    }
    for (i, v) in vertices.iter().enumerate() {
        let (v, piece) = v.parts();
        if piece >= piece_count {
            return Err(format!("vertex {i}: piece out of bounds"));
        }
        if !v
            .position
            .iter()
            .all(|p| (VOXELS_PER_METER * p).is_finite())
        {
            return Err(format!(
                "vertex {i}: position must be finite in voxel units"
            ));
        }
        let length_sq = v.normal.iter().map(|n| n * n).sum::<f32>();
        if !length_sq.is_normal() {
            return Err(format!(
                "vertex {i}: normal must have a finite nonzero squared length"
            ));
        }
        if !v.color.iter().all(|c| (0.0..=1.0).contains(c)) {
            return Err(format!("vertex {i}: linear albedo must be in [0, 1]"));
        }
    }
    for (i, &[a, b, c]) in indices.as_chunks::<3>().0.iter().enumerate() {
        let [Some(a), Some(b), Some(c)] = [a, b, c].map(|j| vertices.get(j as usize)) else {
            return Err(format!("triangle {i}: index out of bounds"));
        };
        let [(a, a_piece), (b, b_piece), (c, c_piece)] = [a, b, c].map(V::parts);
        if a_piece != b_piece || a_piece != c_piece {
            return Err(format!("triangle {i}: vertices must use the same piece"));
        }
        let [a, b, c] = [a, b, c].map(|v| v.position.map(f64::from));
        let u: [f64; 3] = std::array::from_fn(|j| b[j] - a[j]);
        let v: [f64; 3] = std::array::from_fn(|j| c[j] - a[j]);
        if (0..3).all(|j| u[(j + 1) % 3] * v[(j + 2) % 3] == u[(j + 2) % 3] * v[(j + 1) % 3]) {
            return Err(format!("triangle {i}: degenerate positions"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate_mesh(vertices: &[Vertex], indices: &[u32]) -> Result<(), String> {
        validate_piece_mesh(vertices, indices, 1)
    }

    #[test]
    fn packs_all_proper_grid_rotations_and_rejects_reflections() {
        let origin = [i32::MIN, -9, i32::MAX];
        let mut count = 0;
        for dims in [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ] {
            for signs in 0_u32..8 {
                let mut axes = [[0; 3]; 3];
                for (i, dim) in dims.into_iter().enumerate() {
                    axes[i][dim] = if signs & (1 << i) == 0 { 1 } else { -1 };
                }
                let [x, y, z] = axes;
                let determinant = (0..3)
                    .map(|i| {
                        x[i] * (y[(i + 1) % 3] * z[(i + 2) % 3] - y[(i + 2) % 3] * z[(i + 1) % 3])
                    })
                    .sum::<i32>();
                let packed = PackedInstance::try_from(&Instance { origin, axes });
                if determinant < 0 {
                    assert!(packed.is_err());
                    continue;
                }
                let packed = packed.unwrap();
                assert_eq!(packed.origin, origin);
                assert_eq!(packed.axes >> 9, 0);
                let decoded = std::array::from_fn(|i| {
                    let code = packed.axes >> (i * 3);
                    let mut axis = [0; 3];
                    axis[(code & 3) as usize] = if code & 4 == 0 { 1 } else { -1 };
                    axis
                });
                assert_eq!(decoded, axes);
                count += 1;
            }
        }
        assert_eq!(count, 24);
    }

    #[test]
    fn rejects_invalid_unit_bases() {
        for x in [[0, 0, 0], [1, 1, 0], [i32::MIN, 0, 0], [0, -1, 0]] {
            let instance = Instance {
                origin: [0; 3],
                axes: [x, [0, 1, 0], [0, 0, 1]],
            };
            assert!(PackedInstance::try_from(&instance).is_err());
        }
    }

    #[test]
    fn validates_triangle_geometry_and_vertex_data() {
        let mut vertices =
            [[0.0; 3], [0.125, 0.0, 0.0], [0.0, 0.125, 0.0]].map(|position| Vertex {
                position,
                normal: [0.0, 0.0, 1.0],
                color: [0.1, 0.2, 0.3],
            });
        assert!(validate_mesh(&vertices, &[0, 1, 2]).is_ok());
        for invalid in [&[][..], &[0, 1], &[0, 0, 1], &[0, 1, 3]] {
            assert!(validate_mesh(&vertices, invalid).is_err());
        }
        let v = vertices[2];
        for invalid in [
            Vertex {
                position: [f32::MAX, 0.0, 0.0],
                ..v
            },
            Vertex {
                normal: [0.0; 3],
                ..v
            },
            Vertex {
                color: [f32::NAN, 0.0, 0.0],
                ..v
            },
            Vertex {
                position: [0.25, 0.0, 0.0],
                ..v
            },
        ] {
            vertices[2] = invalid;
            assert!(validate_mesh(&vertices, &[0, 1, 2]).is_err());
        }
    }

    #[test]
    fn enforces_count_and_byte_limits() {
        assert_eq!(check_capacity::<PackedInstance>(0, 0, "instance"), Ok(0));
        assert_eq!(check_capacity::<PackedInstance>(2, 32, "instance"), Ok(2));
        assert!(check_capacity::<PackedInstance>(2, 31, "instance").is_err());
        if let Ok(count) = usize::try_from(u64::from(u32::MAX) + 1) {
            assert!(check_capacity::<u32>(count, u64::MAX, "index").is_err());
        }
    }

    #[test]
    fn enforces_triangle_piece_and_palette_bounds() {
        let mut vertices =
            [[0.0; 3], [0.125, 0.0, 0.0], [0.0, 0.125, 0.0]].map(|position| PieceVertex {
                vertex: Vertex {
                    position,
                    normal: [0.0, 0.0, 1.0],
                    color: [0.5; 3],
                },
                piece: 1,
            });
        assert!(validate_piece_mesh(&vertices, &[0, 1, 2], 2).is_ok());
        assert!(validate_piece_mesh(&vertices, &[0, 1, 2], 0).is_err());
        assert!(
            validate_piece_mesh(&vertices, &[0, 1, 2], 1)
                .unwrap_err()
                .contains("piece out of bounds")
        );
        assert!(
            validate_piece_mesh(&vertices, &[0, 1, 3], 2)
                .unwrap_err()
                .contains("index out of bounds")
        );
        vertices[2].piece = 0;
        assert!(
            validate_piece_mesh(&vertices, &[0, 1, 2], 2)
                .unwrap_err()
                .contains("same piece")
        );
    }

    #[test]
    fn validates_piece_transform_and_matches_storage_layout() {
        let (s, c) = 0.8_f32.sin_cos();
        let piece = PieceTransform {
            origin: [1.0, 2.0, -4.0],
            axes: [
                [2.0 * c, 2.0 * s, 0.0],
                [-0.5 * s, 0.5 * c, 0.0],
                [0.0, 0.0, 3.0],
            ],
            tint: [0.0, 0.5, 1.0],
        };
        let packed = PackedPiece::new(&piece, 7).unwrap();
        assert_eq!(
            packed.axes_and_origin,
            [
                [2.0 * c, 2.0 * s, 0.0, 1.0],
                [-0.5 * s, 0.5 * c, 0.0, 2.0],
                [0.0, 0.0, 3.0, -4.0],
            ]
        );
        assert_eq!(packed.tint, piece.tint);
        assert_eq!(packed.piece_count, 7);
        assert_eq!(std::mem::offset_of!(PackedPiece, tint), 48);
        assert_eq!(std::mem::offset_of!(PackedPiece, piece_count), 60);
        assert_eq!(std::mem::offset_of!(PieceVertex, piece), 36);

        for invalid in [
            PieceTransform {
                origin: [f32::MAX, 0.0, 0.0],
                ..piece
            },
            PieceTransform {
                origin: [f32::NAN, 0.0, 0.0],
                ..piece
            },
            PieceTransform {
                tint: [1.01, 0.0, 0.0],
                ..piece
            },
            PieceTransform {
                tint: [-0.01, 0.0, 0.0],
                ..piece
            },
            PieceTransform {
                tint: [f32::NAN, 0.0, 0.0],
                ..piece
            },
        ] {
            assert!(PackedPiece::new(&invalid, 7).is_err());
        }
        let [x, y, z] = piece.axes;
        for invalid in [
            [x, y, [0.0; 3]],
            [x, y, [0.0, 0.0, f32::MIN_POSITIVE]],
            [x, y, [0.0, 0.0, f32::MAX]],
            [x, y, [0.0, 0.0, f32::INFINITY]],
            [x, y, [f32::NAN, 0.0, 3.0]],
            [x, y, [0.25, 0.0, 3.0]],
            [x, y, [0.0, 0.0, -3.0]],
            [x, x, z],
        ] {
            assert!(
                PackedPiece::new(
                    &PieceTransform {
                        axes: invalid,
                        ..piece
                    },
                    7
                )
                .is_err()
            );
        }
    }

    #[test]
    fn checks_palette_shape_storage_capacity_and_shader_index_width() {
        assert_eq!(Instances::STRIDE, 16);
        assert_eq!(PieceEncoding::Full.stride(), Instances::PIECE_STRIDE);
        for (encoding, stride) in [(PieceEncoding::Full, 64), (PieceEncoding::Compact, 32)] {
            assert_eq!(encoding.stride(), stride);
            assert!(check_palette(encoding, 0, 1, 0, 0).is_ok());
            assert!(check_palette(encoding, 0, 0, 0, 0).is_err());
            let bytes = 6 * stride;
            assert!(check_palette(encoding, 2, 3, 6, bytes).is_ok());
            assert!(check_palette(encoding, 2, 3, 6, bytes - 1).is_err());
            assert!(check_palette(encoding, 2, 3, 5, bytes).is_err());
            assert!(check_palette(encoding, 2, 3, 7, bytes + stride).is_err());
            if let Ok(count) = usize::try_from(u64::from(u32::MAX) + 1) {
                assert!(check_palette(encoding, 1 << 31, 2, count, u64::MAX).is_err());
            }
        }
    }
}

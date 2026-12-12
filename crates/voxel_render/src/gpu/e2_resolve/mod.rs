//! Isolated E2 §③: deterministic LOD0 V-buffer and material resolve. An M1
//! `Resident` is borrowed for the complete frame, so tree and mesh publication
//! cannot be changed through the host API while the frame is being encoded.
mod geometry;
pub mod r2;
pub mod r2_probe;
pub mod r3;
pub mod r4;
pub mod r5;
mod readback;
mod sparse;

use super::e2_m1::{Resident, Snapshot, StoreConfig};
use bootstarp_render::scene::RigidPose;
use bytemuck::{Pod, Zeroable};
pub use geometry::{
    EdgeStats, KIND_SLOPE, ORDINAL, Primitive, Quad, SKY, decode_map, normal_code, normal_from_code,
};
use glam::{DMat4, DVec3, DVec4, IVec3};
pub use readback::{DrawList, FrameImage};
pub use sparse::{RasterTriangle, SparseDrawList};
use std::{fmt, marker::PhantomData, sync::OnceLock};
use voxel::SHAPE_TEMPLATES;
use wgpu::util::DeviceExt;
use wgpu::{BufferUsages as B, ShaderStages as S, TextureUsages as T};

const CULL: &str = include_str!("compact.wgsl");
const DRAW: &str = include_str!("raster.wgsl");
const RESOLVE: &str = include_str!("resolve.wgsl");
const MARKER: &str = include_str!("marker.wgsl");
const V: wgpu::TextureFormat = wgpu::TextureFormat::R32Uint;
const D: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const XYZ: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Sint;
const M: f64 = crate::scene::METERS_PER_VOXEL;

#[derive(Debug)]
pub struct Error(String);
impl Error {
    fn new(m: impl Into<String>) -> Self {
        Self(m.into())
    }
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}
impl From<super::SubmitRejected> for Error {
    fn from(e: super::SubmitRejected) -> Self {
        Self::new(e.to_string())
    }
}
pub type Result<T> = std::result::Result<T, Error>;

#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub eye: DVec3,
    pub forward: DVec3,
    pub up: DVec3,
    pub near: f64,
    pub far: f64,
    pub fov_y: f64,
    pub width: u32,
    pub height: u32,
}

impl Camera {
    pub fn basis(self) -> [DVec3; 3] {
        let f = self.forward.normalize();
        let r = f.cross(self.up).normalize();
        [r, r.cross(f), f]
    }
    pub fn inv_focal(self) -> [f64; 2] {
        let y = (self.fov_y * 0.5).tan();
        [y * f64::from(self.width) / f64::from(self.height), y]
    }
    pub fn ray(self, x: u32, y: u32) -> DVec3 {
        let [r, u, f] = self.basis();
        let [a, b] = self.inv_focal();
        f + r * ((2.0 * (f64::from(x) + 0.5) / f64::from(self.width) - 1.0) * a)
            + u * ((1.0 - 2.0 * (f64::from(y) + 0.5) / f64::from(self.height)) * b)
    }
    pub fn meters(self, depth: f64) -> f64 {
        self.near * self.far / (self.near + depth * (self.far - self.near))
    }
    pub fn project(self, point: DVec3) -> Option<(f64, f64, f64)> {
        let [r, u, f] = self.basis();
        let [a, b] = self.inv_focal();
        let d = point - self.eye;
        let z = d.dot(f);
        if !(self.near..self.far).contains(&z) {
            return None;
        }
        Some((
            (1.0 + d.dot(r) / (a * z)) * 0.5 * f64::from(self.width) - 0.5,
            (1.0 - d.dot(u) / (b * z)) * 0.5 * f64::from(self.height) - 0.5,
            z,
        ))
    }
    fn params(
        self,
        pose: RigidPose,
        variant: Expansion,
        slots: u32,
        e: u32,
        cap: u32,
    ) -> Result<Params> {
        let [r, u, f] = self.basis();
        let [a, b] = self.inv_focal();
        if self.width == 0
            || self.height == 0
            || !(0.0 < self.near
                && self.near < self.far
                && a > 0.0
                && b > 0.0
                && a.is_finite()
                && b.is_finite())
            || !f.is_finite()
            || !u.is_finite()
        {
            return Err(Error::new("invalid E2 camera"));
        }
        // Bound storage-wide coefficients and the 16-bit multiplier limbs in
        // Resolve's Q46 touch-up. Add the size of a worst-case frustum-contact
        // Node16 and rebase slack for its opposite edge.
        let ray_bound = 1.0 + a + b;
        let grid_bound = self.far / M * ray_bound + 32.0;
        if self.width > u16::MAX as u32
            || self.height > u16::MAX as u32
            || grid_bound >= 65535.0
            || ray_bound * (2.0 * grid_bound + 2.0) >= 131072.0
            || (2.0 * grid_bound + 1.0) * f64::from(self.width + self.height) >= f64::from(u32::MAX)
        {
            return Err(Error::new("camera exceeds E2 Resolve Q46 rebase domain"));
        }
        let rot = pose.rotation();
        let to_eye = pose.translation() - self.eye;
        let local_eye = rot.conjugate() * -to_eye / M;
        if !local_eye.is_finite() || local_eye.abs().max_element() > f64::from(i32::MAX / 2) {
            return Err(Error::new("local camera anchor out of range"));
        }
        let base = local_eye.floor().as_ivec3();
        let nearest = to_eye + rot * (base.as_dvec3() * M);
        let column = |q: DVec3, w| DVec4::new(r.dot(q), u.dot(q), -f.dot(q), w);
        let projection = DMat4::from_cols(
            DVec4::X / a,
            DVec4::Y / b,
            DVec4::new(0.0, 0.0, self.near / (self.far - self.near), -1.0),
            DVec4::Z * (self.near * self.far / (self.far - self.near)),
        );
        let view = DMat4::from_cols(
            column(rot * DVec3::X * M, 0.0),
            column(rot * DVec3::Y * M, 0.0),
            column(rot * DVec3::Z * M, 0.0),
            column(nearest, 1.0),
        );
        let clip = projection * view;
        let back = rot.conjugate();
        // Same pinhole inverse as `clip`, in affine pixel-center form.
        let ray_parts = [
            local_eye - base.as_dvec3(),
            back * (f - r * a + u * b),
            back * r * (2.0 * a / f64::from(self.width)),
            back * u * (-2.0 * b / f64::from(self.height)),
        ];
        let hi = ray_parts.map(|v| v.as_vec3().extend(0.).to_array());
        // For exact sign tests, D and D×eye share an affine representation
        // in integer pixel x/y and Q46. Keep both halves, so relaxed f32
        // optimization cannot discard cancellation residuals near a tie.
        let d0 = ray_parts[1] + 0.5 * (ray_parts[2] + ray_parts[3]);
        let d = [d0, ray_parts[2], ray_parts[3]];
        let mut q_lo = [[0_u32; 4]; 6];
        let mut q_hi = q_lo;
        for (i, v) in d
            .into_iter()
            .chain(d.map(|d| d.cross(ray_parts[0])))
            .enumerate()
        {
            for (j, x) in v.to_array().into_iter().enumerate() {
                let bits = (x * 70_368_744_177_664.0).round() as i64 as u64;
                q_lo[i][j] = bits as u32;
                q_hi[i][j] = (bits >> 32) as u32;
            }
        }
        Ok(Params {
            clip: clip.as_mat4().to_cols_array_2d(),
            inverse: clip.inverse().as_mat4().to_cols_array_2d(),
            base: [base.x, base.y, base.z, variant as i32],
            info: [slots, slots.div_ceil(64), e, cap],
            ray_hi: hi,
            q_lo,
            q_hi,
        })
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    clip: [[f32; 4]; 4],
    inverse: [[f32; 4]; 4],
    base: [i32; 4],
    info: [u32; 4],
    ray_hi: [[f32; 4]; 4],
    q_lo: [[u32; 4]; 6],
    q_hi: [[u32; 4]; 6],
}
const _: () = assert!(size_of::<Params>() == 416);

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Expansion {
    Off = 0,
    A = 1,
    B = 2,
}

/// Independent of the visibility output's ID format and material lookup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RasterSubmission {
    Fixed,
    /// R1: stable, actual triangles of B only (no disabled or degenerate work).
    Sparse,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameOptions {
    pub expansion: Expansion,
    pub diagnostic: bool,
    pub submission: RasterSubmission,
}

pub struct EdgeTable {
    config: StoreConfig,
    revision: u64,
    buffer: wgpu::Buffer,
    flags: Vec<u32>,
    pub stats: EdgeStats,
    /// Total published primitives (including ones outside the camera frustum).
    pub primitive_count: usize,
}
impl EdgeTable {
    fn arena_words(&self) -> u32 {
        let c = self.config;
        16 + c.logical + 21 * c.slots + 2 * c.blocks
    }

    /// Read the actual uploaded A/B half-byte for a diagnostic frame record.
    pub fn flags_at(&self, address: u32) -> u8 {
        let i = (address & !geometry::MICRO)
            + if address & geometry::MICRO != 0 {
                self.arena_words()
            } else {
                0
            };
        (self.flags[(i / 4) as usize] >> ((i % 4) * 8)) as u8
    }
}

pub struct Renderer {
    device: wgpu::Device,
    cull_layout: wgpu::BindGroupLayout,
    draw_layout: wgpu::BindGroupLayout,
    resolve_layout: wgpu::BindGroupLayout,
    source_layout: wgpu::BindGroupLayout,
    marker_layout: wgpu::BindGroupLayout,
    templates: wgpu::Buffer,
    count: wgpu::ComputePipeline,
    prefix: wgpu::ComputePipeline,
    emit: wgpu::ComputePipeline,
    draw: wgpu::RenderPipeline,
    resolve: wgpu::ComputePipeline,
    audit: wgpu::ComputePipeline,
    marker: wgpu::ComputePipeline,
    sparse: OnceLock<sparse::Pipelines>,
    compact_markers: OnceLock<sparse::Markers>,
    face_grid: OnceLock<std::result::Result<FaceGridPipelines, r3::ShaderDrift>>,
    material_summary:
        OnceLock<std::result::Result<MaterialSummaryPipelines, r4::shader::SourceDrift>>,
}

struct FaceGridPipelines {
    draw: wgpu::RenderPipeline,
    resolve: wgpu::ComputePipeline,
    audit: wgpu::ComputePipeline,
}

struct MaterialSummaryPipelines {
    resolve: wgpu::ComputePipeline,
    audit: wgpu::ComputePipeline,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum VisibilityOutput {
    Legacy,
    FaceGrid,
    // Only the small diagnostic fixture may override the shared prefix cap
    // or write malformed words into V. Neither changes the formal paths.
    FaceGridProbe { capacity: Option<u32> },
}

fn storage(read_only: bool) -> wgpu::BindingType {
    wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Storage { read_only },
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}
const U: wgpu::BindingType = wgpu::BindingType::Buffer {
    ty: wgpu::BufferBindingType::Uniform,
    has_dynamic_offset: false,
    min_binding_size: None,
};
const UINT: wgpu::BindingType = wgpu::BindingType::Texture {
    sample_type: wgpu::TextureSampleType::Uint,
    view_dimension: wgpu::TextureViewDimension::D2,
    multisampled: false,
};
const DEPTH: wgpu::BindingType = wgpu::BindingType::Texture {
    sample_type: wgpu::TextureSampleType::Depth,
    view_dimension: wgpu::TextureViewDimension::D2,
    multisampled: false,
};
fn write_texture(format: wgpu::TextureFormat) -> wgpu::BindingType {
    wgpu::BindingType::StorageTexture {
        access: wgpu::StorageTextureAccess::WriteOnly,
        format,
        view_dimension: wgpu::TextureViewDimension::D2,
    }
}
fn layout(
    dev: &wgpu::Device,
    label: &str,
    visibility: S,
    types: &[wgpu::BindingType],
) -> wgpu::BindGroupLayout {
    let entries = types
        .iter()
        .enumerate()
        .map(|(i, &ty)| wgpu::BindGroupLayoutEntry {
            binding: i as u32,
            visibility,
            ty,
            count: None,
        })
        .collect::<Vec<_>>();
    dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &entries,
    })
}
fn pipeline_layout(
    dev: &wgpu::Device,
    label: &str,
    groups: &[Option<&wgpu::BindGroupLayout>],
) -> wgpu::PipelineLayout {
    dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: groups,
        immediate_size: 0,
    })
}
fn shader(dev: &wgpu::Device, label: &str, code: &str) -> wgpu::ShaderModule {
    dev.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(code.into()),
    })
}
fn compute(
    dev: &wgpu::Device,
    lay: &wgpu::PipelineLayout,
    src: &wgpu::ShaderModule,
    entry: &str,
) -> wgpu::ComputePipeline {
    dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: Some(lay),
        module: src,
        entry_point: Some(entry),
        compilation_options: wgpu::PipelineCompilationOptions {
            zero_initialize_workgroup_memory: false,
            ..Default::default()
        },
        cache: None,
    })
}
fn bind<'a>(
    dev: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    res: impl IntoIterator<Item = wgpu::BindingResource<'a>>,
) -> wgpu::BindGroup {
    let entries = res
        .into_iter()
        .enumerate()
        .map(|(i, resource)| wgpu::BindGroupEntry {
            binding: i as u32,
            resource,
        })
        .collect::<Vec<_>>();
    dev.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &entries,
    })
}
fn all<'a>(bufs: &[&'a wgpu::Buffer]) -> Vec<wgpu::BindingResource<'a>> {
    bufs.iter().map(|b| b.as_entire_binding()).collect()
}
fn buffer(dev: &wgpu::Device, label: &str, size: u64, usage: B) -> wgpu::Buffer {
    dev.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    })
}
fn init(dev: &wgpu::Device, label: &str, bytes: &[u8], usage: B) -> wgpu::Buffer {
    dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytes,
        usage,
    })
}

// Visibility codecs (e.g. R3) may supply independent entry points without
// changing the geometry submission or duplicating fixed-function state.
fn raster_pipeline(
    dev: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    vertex: &str,
    fragment: &str,
) -> wgpu::RenderPipeline {
    dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("E2 §③ hardware LOD0 V/ReverseZ"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some(vertex),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(fragment),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: V,
                blend: None,
                write_mask: wgpu::ColorWrites::RED,
            })],
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: Some(wgpu::Face::Back),
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: D,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Greater),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    })
}

impl Renderer {
    pub fn new(dev: &wgpu::Device) -> Result<Self> {
        let limits = dev.limits();
        if limits.max_storage_buffers_per_shader_stage < 8 || limits.max_bind_groups < 2 {
            return Err(Error::new(
                "E2 Resolve needs 8 storage buffers/stage and 2 bind groups",
            ));
        }
        let r = storage(true);
        let w = storage(false);
        let cull_layout = layout(
            dev,
            "E2 deterministic prefix ABI",
            S::COMPUTE,
            &[r, r, w, w, U],
        );
        let draw_layout = layout(dev, "E2 vertex pulling ABI", S::VERTEX, &[r, r, r, U, U, r]);
        let resolve_layout = layout(
            dev,
            "E2 Resolve ABI",
            S::COMPUTE,
            &[r, r, r, r, r, r, r, r, U, U, UINT, DEPTH, write_texture(V)],
        );
        let source_layout = layout(
            dev,
            "E2 diagnostic integer voxel texture",
            S::COMPUTE,
            &[write_texture(XYZ)],
        );
        let marker_layout = layout(dev, "E2 end-marker ABI", S::COMPUTE, &[UINT, w]);
        let lc = pipeline_layout(dev, "E2 compact", &[Some(&cull_layout)]);
        let ld = pipeline_layout(dev, "E2 draw", &[Some(&draw_layout)]);
        let lr = pipeline_layout(dev, "E2 production resolve", &[Some(&resolve_layout)]);
        let la = pipeline_layout(
            dev,
            "E2 audit resolve",
            &[Some(&resolve_layout), Some(&source_layout)],
        );
        let lm = pipeline_layout(dev, "E2 markers", &[Some(&marker_layout)]);
        let c = shader(dev, "E2 visibility prefix", CULL);
        let d = shader(dev, "E2 packed vertex pulling", DRAW);
        let q = shader(dev, "E2 M0 material lookup", RESOLVE);
        let m = shader(dev, "E2 consumer markers", MARKER);
        let draw = raster_pipeline(dev, &ld, &d, "vs_main", "fs_main");
        let mut words = [[0_u32; 4]; 512];
        for (s, t) in SHAPE_TEMPLATES.iter().enumerate() {
            for (i, tri) in t.triangles.iter().enumerate() {
                if i >= 16 {
                    return Err(Error::new("shape tri exceeds four-bit packed ordinal"));
                }
                let [a, b, c] = tri
                    .vertices
                    .map(|p| IVec3::new(p.x as i32, p.y as i32, p.z as i32));
                let code = |p: IVec3| (p.x | p.y << 1 | p.z << 2) as u32;
                words[16 * s + i] = [
                    code(a),
                    code(b),
                    code(c),
                    u32::from(normal_code((b - a).cross(c - a).signum())),
                ];
            }
        }
        let templates = init(
            dev,
            "E2 raw voxel triangles & face normals",
            bytemuck::cast_slice(&words),
            B::UNIFORM,
        );
        Ok(Self {
            device: dev.clone(),
            cull_layout,
            draw_layout,
            resolve_layout,
            source_layout,
            marker_layout,
            templates,
            count: compute(dev, &lc, &c, "count"),
            prefix: compute(dev, &lc, &c, "prefix"),
            emit: compute(dev, &lc, &c, "emit"),
            draw,
            resolve: compute(dev, &lr, &q, "resolve"),
            audit: compute(dev, &la, &q, "audit"),
            marker: compute(dev, &lm, &m, "end_marker"),
            sparse: OnceLock::new(),
            compact_markers: OnceLock::new(),
            face_grid: OnceLock::new(),
            material_summary: OnceLock::new(),
        })
    }

    fn face_grid(&self) -> Result<&FaceGridPipelines> {
        self.face_grid
            .get_or_init(|| {
                let src = r3::ShaderSources::from_b(DRAW, RESOLVE)?;
                let d = &self.device;
                let ld = pipeline_layout(d, "E2 R3 draw", &[Some(&self.draw_layout)]);
                let lr = pipeline_layout(d, "E2 R3 resolve", &[Some(&self.resolve_layout)]);
                let la = pipeline_layout(
                    d,
                    "E2 R3 audit",
                    &[Some(&self.resolve_layout), Some(&self.source_layout)],
                );
                let draw = shader(d, "E2 R3 face grid raster", &src.raster);
                let resolve = shader(d, "E2 R3 cell decode", &src.resolve);
                Ok(FaceGridPipelines {
                    draw: raster_pipeline(d, &ld, &draw, "vs_main", "fs_main"),
                    resolve: compute(d, &lr, &resolve, "resolve"),
                    audit: compute(d, &la, &resolve, "audit"),
                })
            })
            .as_ref()
            .map_err(|e| Error::new(e.to_string()))
    }

    fn material_summary(&self) -> Result<&MaterialSummaryPipelines> {
        self.material_summary
            .get_or_init(|| {
                let source = r4::shader::resolve_q46(RESOLVE)?;
                let d = &self.device;
                let lr = pipeline_layout(d, "E2 R4 Resolve", &[Some(&self.resolve_layout)]);
                let la = pipeline_layout(
                    d,
                    "E2 R4 diagnostic Resolve",
                    &[Some(&self.resolve_layout), Some(&self.source_layout)],
                );
                let module = shader(d, "E2 R4 B/Q46 material summary", &source);
                Ok(MaterialSummaryPipelines {
                    resolve: compute(d, &lr, &module, "resolve"),
                    audit: compute(d, &la, &module, "audit"),
                })
            })
            .as_ref()
            .map_err(|e| Error::new(e.to_string()))
    }

    pub fn edges(&self, resident: &Resident, snap: &Snapshot) -> Result<EdgeTable> {
        let (_, _, _, _, config) = resident.resolve_inputs();
        if snap.revision != resident.revision() {
            return Err(Error::new("edge topology derived from another revision"));
        }
        let (words, stats) = geometry::flags(config, snap)?;
        let buffer = init(
            &self.device,
            "E2 A/B microexpansion flags only",
            bytemuck::cast_slice(&words),
            B::STORAGE,
        );
        Ok(EdgeTable {
            config,
            revision: snap.revision,
            buffer,
            flags: words,
            stats,
            primitive_count: snap.slots.values().map(|s| s.words.len()).sum(),
        })
    }

    pub fn prepare<'a>(
        &'a self,
        camera: Camera,
        residents: [&'a Resident; 2],
        poses: [RigidPose; 2],
        edges: [&EdgeTable; 2],
        variant: Expansion,
        diagnostic: bool,
    ) -> Result<Frame<'a>> {
        self.prepare_with_options(
            camera,
            residents,
            poses,
            edges,
            FrameOptions {
                expansion: variant,
                diagnostic,
                submission: RasterSubmission::Fixed,
            },
        )
    }

    fn r1(&self) -> &sparse::Pipelines {
        self.sparse
            .get_or_init(|| sparse::Pipelines::new(&self.device, &self.cull_layout))
    }

    pub fn prepare_with_options<'a>(
        &'a self,
        camera: Camera,
        residents: [&'a Resident; 2],
        poses: [RigidPose; 2],
        edges: [&EdgeTable; 2],
        options: FrameOptions,
    ) -> Result<Frame<'a>> {
        self.prepare_output(
            camera,
            residents,
            poses,
            edges,
            options,
            VisibilityOutput::Legacy,
        )
    }

    /// R3 changes only the V format and the paired Resolve. The fixed B draw
    /// path is intentional: R1 is not a factor in this experiment.
    pub fn prepare_r3<'a>(
        &'a self,
        camera: Camera,
        residents: [&'a Resident; 2],
        poses: [RigidPose; 2],
        edges: [&EdgeTable; 2],
        diagnostic: bool,
    ) -> Result<Frame<'a>> {
        self.prepare_output(
            camera,
            residents,
            poses,
            edges,
            FrameOptions {
                expansion: Expansion::B,
                diagnostic,
                submission: RasterSubmission::Fixed,
            },
            VisibilityOutput::FaceGrid,
        )
    }

    /// R4 uses the fixed B draw, unchanged V/D32/Q46, and a summary-aware
    /// material lookup. The original B can still read the same Residents.
    pub fn prepare_r4<'a>(
        &'a self,
        camera: Camera,
        residents: [&'a Resident; 2],
        poses: [RigidPose; 2],
        edges: [&EdgeTable; 2],
        diagnostic: bool,
    ) -> Result<Frame<'a>> {
        self.prepare_r4_with_submission(
            camera,
            residents,
            poses,
            edges,
            diagnostic,
            RasterSubmission::Fixed,
        )
    }

    /// Explicit R1×R4 experiment; the original `prepare_r4` remains fixed.
    pub fn prepare_r4_with_submission<'a>(
        &'a self,
        camera: Camera,
        residents: [&'a Resident; 2],
        poses: [RigidPose; 2],
        edges: [&EdgeTable; 2],
        diagnostic: bool,
        submission: RasterSubmission,
    ) -> Result<Frame<'a>> {
        r4::mode::check_resolve(true, residents.map(Resident::material_mode))
            .map_err(|e| Error::new(e.to_string()))?;
        let pipelines = self.material_summary()?;
        let mut frame = self.prepare_with_options(
            camera,
            residents,
            poses,
            edges,
            FrameOptions {
                expansion: Expansion::B,
                diagnostic,
                submission,
            },
        )?;
        frame.material_summary = Some(if diagnostic {
            &pipelines.audit
        } else {
            &pipelines.resolve
        });
        Ok(frame)
    }

    /// Small diagnostic only: `capacity` can force the actual prefix shader
    /// to reject a two-entity frame. With no override, one can inject V words
    /// into a valid frame and run the same audit entry.
    #[doc(hidden)]
    pub fn prepare_r3_probe<'a>(
        &'a self,
        camera: Camera,
        residents: [&'a Resident; 2],
        poses: [RigidPose; 2],
        edges: [&EdgeTable; 2],
        capacity: Option<u32>,
    ) -> Result<Frame<'a>> {
        if (camera.width, camera.height) != (320, 192) {
            return Err(Error::new(
                "R3 probe requires the 320x192 diagnostic fixture",
            ));
        }
        self.prepare_output(
            camera,
            residents,
            poses,
            edges,
            FrameOptions {
                expansion: Expansion::B,
                diagnostic: true,
                submission: RasterSubmission::Fixed,
            },
            VisibilityOutput::FaceGridProbe { capacity },
        )
    }

    fn prepare_output<'a>(
        &'a self,
        camera: Camera,
        residents: [&'a Resident; 2],
        poses: [RigidPose; 2],
        edges: [&EdgeTable; 2],
        options: FrameOptions,
        visibility: VisibilityOutput,
    ) -> Result<Frame<'a>> {
        let FrameOptions {
            expansion: variant,
            diagnostic,
            submission,
        } = options;
        let sparse_submission = submission == RasterSubmission::Sparse;
        if sparse_submission && variant != Expansion::B {
            return Err(Error::new(
                "R1 sparse submission only supports the frozen B edges",
            ));
        }
        let d = &self.device;
        let max_extent = d.limits().max_texture_dimension_2d;
        if !(16..=max_extent).contains(&camera.width) || !(16..=max_extent).contains(&camera.height)
        {
            return Err(Error::new("frame extent out of range"));
        }
        let total = edges.iter().try_fold(0_usize, |sum, e| {
            sum.checked_add(e.primitive_count)
                .ok_or_else(|| Error::new("published primitive count not representable"))
        })?;
        let face_grid = visibility != VisibilityOutput::Legacy;
        let mut cap = if face_grid {
            r3::published_capacity(total).map_err(|e| Error::new(e.to_string()))?
        } else {
            u32::try_from(total.max(1))
                .ok()
                .filter(|&n| n <= ORDINAL)
                .ok_or_else(|| Error::new("31-bit frame ordinal exhausted"))?
        };
        if let VisibilityOutput::FaceGridProbe { capacity: Some(n) } = visibility {
            if n == 0 || n >= cap {
                return Err(Error::new(
                    "R3 probe needs a strict positive capacity reduction",
                ));
            }
            cap = n;
        }
        let directory_size = sparse::dispatch_at(cap) + if sparse_submission { 16 } else { 0 };
        if directory_size > d.limits().max_storage_buffer_binding_size {
            return Err(Error::new("visibility map exceeds storage binding"));
        }
        let face_grid = face_grid.then(|| self.face_grid()).transpose()?;
        let list = buffer(
            d,
            "E2 frame map and indirect arguments",
            directory_size,
            B::STORAGE | B::INDIRECT | B::COPY_SRC,
        );
        let sparse = sparse_submission
            .then(|| sparse::Resources::new(d, self.r1(), &list, edges, cap))
            .transpose()?;
        let vis_usage = if visibility == (VisibilityOutput::FaceGridProbe { capacity: None }) {
            T::RENDER_ATTACHMENT | T::COPY_DST
        } else {
            T::RENDER_ATTACHMENT
        };
        let vis = Target::new(d, "E2 visibility R32Uint", camera, V, vis_usage);
        let depth = Target::new(d, "E2 Reverse-Z D32", camera, D, T::RENDER_ATTACHMENT);
        let resolved = Target::new(
            d,
            "E2 packed material/normal/entity",
            camera,
            V,
            T::STORAGE_BINDING,
        );
        let source = diagnostic.then(|| {
            Target::new(
                d,
                "E2 audit source local voxel & raw",
                camera,
                XYZ,
                T::STORAGE_BINDING,
            )
        });
        let source_group = source.as_ref().map(|s| {
            bind(
                d,
                "E2 source attachment",
                &self.source_layout,
                [wgpu::BindingResource::TextureView(&s.view)],
            )
        });
        let sink = buffer(d, "E2 marker consumer sink", 4, B::STORAGE | B::COPY_SRC);
        let make_marker = |target: &Target| {
            bind(
                d,
                "E2 marker input",
                &self.marker_layout,
                [
                    wgpu::BindingResource::TextureView(&target.view),
                    sink.as_entire_binding(),
                ],
            )
        };
        let marker = make_marker(&resolved);
        let raster_marker = make_marker(&vis);
        let entity = |i: usize| -> Result<Entity> {
            let (arena, micro, tree, n, config) = residents[i].resolve_inputs();
            if edges[i].revision != residents[i].revision() || edges[i].config != config {
                return Err(Error::new("stale edge table"));
            }
            let p = camera.params(poses[i], variant, n, i as u32, cap)?;
            let uniform = init(
                d,
                "E2 entity transform/camera-relative anchor",
                bytemuck::bytes_of(&p),
                B::UNIFORM,
            );
            let groups = n.div_ceil(64);
            let scratch = buffer(
                d,
                "E2 deterministic within/across group counts",
                8 * u64::from((n + groups).max(1)),
                B::STORAGE,
            );
            let cull = bind(
                d,
                "E2 cull entity",
                &self.cull_layout,
                all(&[arena, micro, &scratch, &list, &uniform]),
            );
            let mut draw_inputs = all(&[
                arena,
                micro,
                &list,
                &uniform,
                &self.templates,
                &edges[i].buffer,
            ]);
            let draw_layout = if let Some(sparse) = &sparse {
                draw_inputs.push(sparse.triangles.as_entire_binding());
                &self.r1().draw_layout
            } else {
                &self.draw_layout
            };
            let draw = bind(d, "E2 raster entity", draw_layout, draw_inputs);
            let entries = all(&[
                &tree[0],
                &tree[1],
                &tree[2],
                &tree[3],
                &tree[4],
                arena,
                micro,
                &list,
                &uniform,
                &self.templates,
            ]);
            let resolve = bind(
                d,
                "E2 Resolve entity",
                &self.resolve_layout,
                entries.into_iter().chain([
                    wgpu::BindingResource::TextureView(&vis.view),
                    wgpu::BindingResource::TextureView(&depth.view),
                    wgpu::BindingResource::TextureView(&resolved.view),
                ]),
            );
            Ok(Entity {
                cull,
                draw,
                resolve,
                n,
                groups,
            })
        };
        let entities = [entity(0)?, entity(1)?];
        Ok(Frame {
            r: self,
            camera,
            entities,
            vis,
            depth,
            resolved,
            source,
            source_group,
            marker,
            raster_marker,
            sink,
            list,
            cap,
            nvert: if variant == Expansion::Off { 6 } else { 30 },
            sparse,
            face_grid,
            material_summary: None,
            visibility,
            compact_marker: OnceLock::new(),
            _residents: PhantomData,
        })
    }
}

struct Target {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}
impl Target {
    fn new(
        d: &wgpu::Device,
        label: &str,
        c: Camera,
        format: wgpu::TextureFormat,
        extra: T,
    ) -> Self {
        let texture = d.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: c.width,
                height: c.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: T::TEXTURE_BINDING | T::COPY_SRC | extra,
            texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2),
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        Self { texture, view }
    }
}
struct Entity {
    cull: wgpu::BindGroup,
    draw: wgpu::BindGroup,
    resolve: wgpu::BindGroup,
    n: u32,
    groups: u32,
}

pub struct Frame<'a> {
    r: &'a Renderer,
    pub camera: Camera,
    entities: [Entity; 2],
    vis: Target,
    depth: Target,
    resolved: Target,
    source: Option<Target>,
    source_group: Option<wgpu::BindGroup>,
    marker: wgpu::BindGroup,
    raster_marker: wgpu::BindGroup,
    sink: wgpu::Buffer,
    list: wgpu::Buffer,
    cap: u32,
    nvert: u32,
    sparse: Option<sparse::Resources>,
    face_grid: Option<&'a FaceGridPipelines>,
    material_summary: Option<&'a wgpu::ComputePipeline>,
    visibility: VisibilityOutput,
    compact_marker: OnceLock<wgpu::BindGroup>,
    _residents: PhantomData<&'a Resident>,
}

fn pass<'a>(
    e: &'a mut wgpu::CommandEncoder,
    name: &str,
    stamp: Option<(&wgpu::QuerySet, u32)>,
) -> wgpu::ComputePass<'a> {
    e.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some(name),
        timestamp_writes: stamp.map(|(query_set, i)| wgpu::ComputePassTimestampWrites {
            query_set,
            beginning_of_pass_write_index: None,
            end_of_pass_write_index: Some(i),
        }),
    })
}
impl Frame<'_> {
    /// All per-frame GPU preparation needed by this submission mode.
    pub fn encode_compact(&self, e: &mut wgpu::CommandEncoder) {
        let dispatch =
            |e: &mut wgpu::CommandEncoder, x: &Entity, p: &wgpu::ComputePipeline, n: u32| {
                if n == 0 {
                    return;
                }
                let w = n.min(self.r.device.limits().max_compute_workgroups_per_dimension);
                let mut c = pass(e, "E2 stable visibility prefix step", None);
                c.set_pipeline(p);
                c.set_bind_group(0, &x.cull, &[]);
                c.dispatch_workgroups(w, n.div_ceil(w), 1);
            };
        let prefix = if self.sparse.is_some() {
            &self.r.r1().frame_prefix
        } else {
            &self.r.prefix
        };
        for x in &self.entities {
            dispatch(e, x, &self.r.count, x.groups);
            dispatch(e, x, prefix, 1);
        }
        for x in &self.entities {
            dispatch(e, x, &self.r.emit, x.n);
        }
        if let Some(sparse) = &self.sparse {
            sparse.encode(e, self.r.r1(), &self.list, self.cap);
        }
    }
    pub fn encode_raster(&self, e: &mut wgpu::CommandEncoder) {
        let mut p = e.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("E2 §③ LOD0 raster only"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.vis.view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: f64::from(SKY),
                        g: 0.0,
                        b: 0.0,
                        a: 0.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.depth.view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        let fixed = self.face_grid.map_or(&self.r.draw, |p| &p.draw);
        let (pipeline, args) = self.sparse.as_ref().map_or((fixed, &self.list), |sparse| {
            (&self.r.r1().draw, &sparse.args)
        });
        p.set_pipeline(pipeline);
        for (i, x) in self.entities.iter().enumerate() {
            p.set_bind_group(0, &x.draw, &[]);
            p.draw_indirect(args, 16 * i as u64);
        }
    }
    /// A complete same-frame GPU chain; does not reuse a previously prepared V.
    pub fn encode_joint(&self, e: &mut wgpu::CommandEncoder) {
        self.encode_compact(e);
        self.encode_raster(e);
        self.encode_resolve(e);
    }

    pub fn encode_compact_marker(
        &self,
        e: &mut wgpu::CommandEncoder,
        stamp: Option<(&wgpu::QuerySet, u32)>,
    ) {
        let pipes = self
            .r
            .compact_markers
            .get_or_init(|| sparse::Markers::new(&self.r.device));
        let bind = self.compact_marker.get_or_init(|| pipes.marker_bind(self));
        pipes.marker(e, bind, self.sparse.is_some(), stamp);
    }

    pub fn encode_resolve(&self, e: &mut wgpu::CommandEncoder) {
        let mut p = pass(e, "E2 §③ material Resolve only", None);
        p.set_pipeline(self.material_summary.unwrap_or_else(|| {
            match (self.face_grid, self.source_group.is_some()) {
                (None, true) => &self.r.audit,
                (None, false) => &self.r.resolve,
                (Some(grid), true) => &grid.audit,
                (Some(grid), false) => &grid.resolve,
            }
        }));
        if let Some(s) = &self.source_group {
            p.set_bind_group(1, s, &[]);
        }
        for ent in &self.entities {
            p.set_bind_group(0, &ent.resolve, &[]);
            p.dispatch_workgroups(
                self.camera.width.div_ceil(8),
                self.camera.height.div_ceil(8),
                1,
            );
        }
    }
    fn marker(
        &self,
        e: &mut wgpu::CommandEncoder,
        stamp: Option<(&wgpu::QuerySet, u32)>,
        raster: bool,
    ) {
        let mut p = pass(e, "E2 real texture consumer", stamp);
        p.set_pipeline(&self.r.marker);
        p.set_bind_group(
            0,
            if raster {
                &self.raster_marker
            } else {
                &self.marker
            },
            &[],
        );
        p.dispatch_workgroups(1, 1, 1);
    }
    pub fn encode_marker(
        &self,
        e: &mut wgpu::CommandEncoder,
        stamp: Option<(&wgpu::QuerySet, u32)>,
    ) {
        self.marker(e, stamp, false);
    }
    pub fn encode_raster_marker(
        &self,
        e: &mut wgpu::CommandEncoder,
        stamp: Option<(&wgpu::QuerySet, u32)>,
    ) {
        self.marker(e, stamp, true);
    }
    pub fn check_marker(&self, q: &wgpu::Queue) -> Result<u32> {
        Ok(readback::read_buffer(&self.r.device, q, &self.sink, 4)?[0])
    }
    pub fn draw_list(&self, q: &wgpu::Queue) -> Result<DrawList> {
        readback::list(self, q)
    }
    /// Read the failed header without treating a probe's expected failure as
    /// a valid DrawList. Normal readback still requires status zero.
    #[doc(hidden)]
    pub fn r3_probe_failed_header(&self, q: &wgpu::Queue) -> Result<[u32; 16]> {
        if !matches!(
            self.visibility,
            VisibilityOutput::FaceGridProbe { capacity: Some(_) }
        ) {
            return Err(Error::new("not an R3 capacity failure probe"));
        }
        let raw = readback::read_buffer(&self.r.device, q, &self.list, 64)?;
        Ok(raw.try_into().expect("exact 16-word visibility header"))
    }

    /// Overwrite only the first few pixels in the explicitly writable fixture.
    #[doc(hidden)]
    pub fn r3_probe_write_v(&self, q: &wgpu::Queue, words: &[u32]) -> Result<()> {
        if self.visibility != (VisibilityOutput::FaceGridProbe { capacity: None })
            || !(1..=8).contains(&words.len())
        {
            return Err(Error::new(
                "not an R3 writable V probe or invalid word count",
            ));
        }
        q.write_texture(
            self.vis.texture.as_image_copy(),
            bytemuck::cast_slice(words),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: None,
                rows_per_image: None,
            },
            wgpu::Extent3d {
                width: words.len() as u32,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        Ok(())
    }
    /// Read actual draw counts and fail on preparation status; keep outside the
    /// measured window. Sparse failure is sticky across preparations of a Frame.
    pub fn submitted_vertices(&self, q: &wgpu::Queue) -> Result<[u64; 2]> {
        let raw = readback::read_buffer(&self.r.device, q, &self.list, 64)?;
        let h = readback::validate_header(self, &raw)?;
        if let Some(sparse) = &self.sparse {
            let (cmd, _) = sparse.read_commands(&self.r.device, q)?;
            for (draw, n) in cmd.iter().zip([h[1], h[5]]) {
                let tris = draw[0] / 3;
                if tris < n || u64::from(tris) > 10 * u64::from(n) {
                    return Err(Error::new("R1 indirect range disagrees with frame table"));
                }
            }
            Ok(cmd.map(|draw| u64::from(draw[0]) * u64::from(draw[1])))
        } else {
            Ok([
                u64::from(h[0]) * u64::from(h[1]),
                u64::from(h[4]) * u64::from(h[5]),
            ])
        }
    }
    /// Separate from `draw_list()`, which always reads the frozen frame table.
    pub fn sparse_draw_list(&self, q: &wgpu::Queue) -> Result<Option<SparseDrawList>> {
        self.sparse
            .as_ref()
            .map(|s| s.read(&self.r.device, q))
            .transpose()
    }
    pub fn read(&self, q: &wgpu::Queue) -> Result<FrameImage> {
        readback::image(self, q)
    }

    /// R4 test-only readback encoding; does not submit or extend a Resident's
    /// retirement horizon. Capture only an already encoded diagnostic frame.
    #[doc(hidden)]
    pub fn encode_r4_capture(&self, e: &mut wgpu::CommandEncoder) -> Result<r4::capture::Staging> {
        let source = self
            .source
            .as_ref()
            .ok_or_else(|| Error::new("R4 detached capture requires diagnostic source"))?;
        r4::capture::encode(
            &self.r.device,
            e,
            r4::capture::Extent {
                width: self.camera.width,
                height: self.camera.height,
                frame_capacity: self.cap,
                vertices_per_draw: self.nvert,
            },
            r4::capture::Targets {
                list: &self.list,
                vis: &self.vis.texture,
                depth: &self.depth.texture,
                resolved: &self.resolved.texture,
                source: Some(&source.texture),
            },
        )
        .map_err(|e| Error::new(e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shaders_validate_and_camera_rebases() {
        for (label, text) in [
            ("compact", CULL),
            ("pull", DRAW),
            ("resolve", RESOLVE),
            ("marker", MARKER),
            ("sparse compact", sparse::COMPACT),
            ("compact marker", sparse::MARKER),
        ] {
            let module = naga::front::wgsl::parse_str(text)
                .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(text)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::empty(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(text)));
        }
        let camera = Camera {
            eye: DVec3::splat(1.0e7),
            forward: DVec3::X,
            up: DVec3::Z,
            width: 2560,
            height: 1440,
            near: 0.025,
            far: 512.0,
            fov_y: 1.0,
        };
        let pose = RigidPose::new(camera.eye - DVec3::splat(4.0), glam::DQuat::IDENTITY).unwrap();
        let p = camera.params(pose, Expansion::A, 65, 0, 1024).unwrap();
        assert_eq!(p.base, [32, 32, 32, 1]);
        assert_eq!(p.info, [65, 2, 0, 1024]);
        assert_eq!(camera.ray(0, 0).dot(camera.forward), 1.0);
        assert!((camera.meters(1.0) - camera.near).abs() < 1.0e-16);
    }
}

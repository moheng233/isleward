use bootstarp_render::scene::RigidPose;
use bytemuck::{Pod, Zeroable};
use glam::{DMat4, DVec3, DVec4, IVec3};
use wgpu::util::DeviceExt;

use super::{ArenaBytes, ArenaKind, TreeError, TreeImage, image::admit};
use crate::scene::METERS_PER_VOXEL;

pub(super) const NEAR: f64 = 0.025;
pub(super) const FAR: f64 = 2048.0;
const ID_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Sint;
const NORMAL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// 固定缓冲、单队列、仅追加。允许旧/新镜像同时存活；不覆盖、隐式回收或扩容。
/// 本切片释放整池，不实现后续 M2 的分配器、异步退休和根切换。
pub struct TreeArena {
    buffers: [wgpu::Buffer; 3],
    capacity: ArenaBytes,
    used: ArenaBytes,
}

/// 含同一批 GPU 缓冲的 lease；后续追加镜像不改变本镜像可见内容。
pub struct ResidentTree {
    buffers: [wgpu::Buffer; 3],
    bases: [u32; 4],
    root_count: u32,
    proxy_count: u32,
    sector_bounds: Option<(DVec3, DVec3)>,
}

impl TreeArena {
    /// 各池按自己的 ABI stride 对齐，且至少容纳一项（包括用于绑定空镜像的池）。
    pub fn new(device: &wgpu::Device, capacity: ArenaBytes) -> Result<Self, TreeError> {
        let sizes = [capacity.node, capacity.brick, capacity.proxy];
        let limit = device
            .limits()
            .max_buffer_size
            .min(device.limits().max_storage_buffer_binding_size);
        for (size, stride) in sizes.into_iter().zip([16, 4, 8]) {
            if size < stride || !size.is_multiple_of(stride) {
                return Err(TreeError::InvalidArenaSize);
            }
            let limit = limit.min(u64::from(u32::MAX) * stride);
            if size > limit {
                return Err(TreeError::DeviceLimit {
                    requested: size,
                    limit,
                });
            }
        }
        let buffers = std::array::from_fn(|i| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(
                    [
                        "tree64 node + root arena",
                        "tree64 mixed brick arena",
                        "tree64 proxy paths",
                    ][i],
                ),
                size: sizes[i],
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        Ok(Self {
            buffers,
            capacity,
            used: ArenaBytes::default(),
        })
    }

    pub fn capacity(&self) -> ArenaBytes {
        self.capacity
    }
    /// 单调追加，所以实际申请的最高水位等于当前占用（不含未用的预分配字节）。
    pub fn high_water(&self) -> ArenaBytes {
        self.used
    }

    pub fn upload(
        &mut self,
        queue: &wgpu::Queue,
        image: &TreeImage,
    ) -> Result<ResidentTree, TreeError> {
        let bytes = image.stats().bytes;
        let used = ArenaBytes {
            node: self.used.node + bytes.node,
            brick: self.used.brick + bytes.brick,
            proxy: self.used.proxy + bytes.proxy,
        };
        // Validate ALL ranges before a single write or cursor change.
        admit(ArenaKind::Node, used.node, self.capacity.node)?;
        admit(ArenaKind::Brick, used.brick, self.capacity.brick)?;
        admit(ArenaKind::Proxy, used.proxy, self.capacity.proxy)?;
        let node_offset = self.used.node + image.roots.len() as u64 * 16;
        for (i, offset, data) in [
            (0, self.used.node, bytemuck::cast_slice(&image.roots)),
            (0, node_offset, bytemuck::cast_slice(&image.nodes)),
            (1, self.used.brick, bytemuck::cast_slice(&image.bricks)),
            (2, self.used.proxy, bytemuck::cast_slice(&image.proxies)),
        ] {
            if !data.is_empty() {
                queue.write_buffer(&self.buffers[i], offset, data);
            }
        }
        let bases = [
            (self.used.node / 16) as u32,
            (node_offset / 16) as u32,
            (self.used.brick / 4) as u32,
            (self.used.proxy / 8) as u32,
        ];
        self.used = used;
        let sector_bounds = image
            .roots
            .iter()
            .map(|r| {
                let p = IVec3::new(r[0], r[1], r[2]).as_dvec3() * 256.;
                (p, p + 256.)
            })
            .reduce(|(a, b), (c, d)| (a.min(c), b.max(d)));
        Ok(ResidentTree {
            buffers: self.buffers.clone(),
            bases,
            root_count: image.roots.len() as u32,
            proxy_count: image.proxies.len() as u32,
            sector_bounds,
        })
    }
}

/// Perspective only, local integer grid at 1/8 m; world pose and eye remain f64 until rebased.
pub struct TreeView {
    pub(super) pose: RigidPose,
    pub(super) eye: DVec3,
    pub(super) world_vp: DMat4,
    ray_basis: [DVec3; 3],
    focal_px: f64,
    size: [u32; 2],
}

impl TreeView {
    pub fn perspective(
        pose: RigidPose,
        eye: DVec3,
        forward: DVec3,
        up: DVec3,
        fov_y: f64,
        width: u32,
        height: u32,
    ) -> Result<Self, TreeError> {
        let Some(dir) = forward.try_normalize() else {
            return Err(TreeError::InvalidCamera);
        };
        if width == 0
            || height == 0
            || !eye.is_finite()
            || !fov_y.is_finite()
            || !(0.0 < fov_y && fov_y < std::f64::consts::PI)
            || dir.cross(up).try_normalize().is_none()
        {
            return Err(TreeError::InvalidCamera);
        }
        let aspect = f64::from(width) / f64::from(height);
        let focal = 1.0 / (0.5 * fov_y).tan();
        let focal_px = focal * 0.5 * f64::from(height);
        let near_t = (NEAR / (METERS_PER_VOXEL * focal_px)) as f32;
        if !(focal_px as f32).is_normal() || !near_t.is_normal() {
            return Err(TreeError::InvalidCamera);
        }
        let projection = DMat4::from_cols(
            DVec4::X * (focal / aspect),
            DVec4::Y * focal,
            DVec4::new(0., 0., NEAR / (FAR - NEAR), -1.),
            DVec4::Z * (NEAR * FAR / (FAR - NEAR)),
        );
        let world_vp =
            projection * glam::dcamera::rh::view::look_at_mat4(DVec3::ZERO, dir, up.normalize());
        let right = dir.cross(up).normalize();
        let ray_basis = [dir, right, dir.cross(right)].map(|v| pose.rotation().conjugate() * v);
        Ok(Self {
            pose,
            eye,
            world_vp,
            ray_basis,
            focal_px,
            size: [width, height],
        })
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniform {
    clip: [[f32; 4]; 4],
    ray_basis: [[f32; 4]; 3],
    anchor: [i32; 4],
    eye_frac: [f32; 4],
    screen: [u32; 4],
    bases: [u32; 4],
}

/// ID = (local voxel xyz, valid bit 16 | MaterialID << 8 | oriented face family).
/// Faces 0..5: -X, +X, -Y, +Y, -Z, +Z. 6..9: (+X,-X,+Y,-Y) plus +Z;
/// 10..13: same four horizontal directions plus -Z. Normals are unit length, local.
/// Independent normal and actual hardware Reverse-Z depth; miss clears all outputs to zero.
pub struct DiagnosticTarget {
    pub(super) id: wgpu::Texture,
    pub(super) normal: wgpu::Texture,
    pub(super) depth: wgpu::Texture,
}

impl DiagnosticTarget {
    /// `(RGBA32Sint hit identity, RGBA16Float local normal, Depth32Float Reverse-Z)`.
    pub fn textures(&self) -> [&wgpu::Texture; 3] {
        [&self.id, &self.normal, &self.depth]
    }

    pub fn new(device: &wgpu::Device, width: u32, height: u32) -> Result<Self, TreeError> {
        let limit = device.limits().max_texture_dimension_2d;
        if width == 0 || height == 0 || width > limit || height > limit {
            return Err(TreeError::TargetSize);
        }
        let texture = |label, format| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                texture_binding_view_dimension: None,
                view_formats: &[],
            })
        };
        Ok(Self {
            id: texture("tree64 local hit", ID_FORMAT),
            normal: texture("tree64 local normal", NORMAL_FORMAT),
            depth: texture("tree64 actual hit depth", DEPTH_FORMAT),
        })
    }
}

pub struct TreeDraw {
    pipeline: wgpu::RenderPipeline,
}

impl TreeDraw {
    pub fn new(device: &wgpu::Device) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tree64 brick proxy and DDA"),
            source: wgpu::ShaderSource::Wgsl(include_str!("tree64.wgsl").into()),
        });
        let targets = [ID_FORMAT, NORMAL_FORMAT].map(|format| {
            Some(wgpu::ColorTargetState {
                format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("tree64 diagnostic draw"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &targets,
            }),
            multiview_mask: None,
            cache: None,
        });
        Self { pipeline }
    }

    pub fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        image: &ResidentTree,
        camera: &TreeView,
        target: &DiagnosticTarget,
    ) -> Result<(), TreeError> {
        if camera.size != [target.id.width(), target.id.height()] {
            return Err(TreeError::TargetSize);
        }
        let eye = camera.pose.inverse_point(camera.eye) / METERS_PER_VOXEL;
        let floor = eye.floor();
        if !eye.is_finite()
            || floor.min_element() < f64::from(i32::MIN)
            || floor.max_element() > f64::from(i32::MAX)
            || image.sector_bounds.is_some_and(|(lo, hi)| {
                (lo - floor).abs().max((hi - floor).abs()).max_element() >= (1 << 23) as f64
            })
        {
            return Err(TreeError::CoordinateRange);
        }
        let clip = camera.world_vp
            * DMat4::from_quat(camera.pose.rotation())
            * DMat4::from_scale(DVec3::splat(METERS_PER_VOXEL));
        let mut ray_basis = camera.ray_basis.map(|v| v.as_vec3().extend(0.).to_array());
        ray_basis[0][3] = camera.focal_px as f32;
        ray_basis[1][3] = (NEAR / (METERS_PER_VOXEL * camera.focal_px)) as f32;
        let uniform = Uniform {
            clip: clip.as_mat4().to_cols_array_2d(),
            ray_basis,
            anchor: floor.as_ivec3().extend(0).to_array(),
            eye_frac: (eye - floor).as_vec3().extend(NEAR as f32).to_array(),
            screen: [camera.size[0], camera.size[1], image.root_count, 0],
            bases: image.bases,
        };
        let frame = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tree64 camera-relative frame"),
            contents: bytemuck::bytes_of(&uniform),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tree64 snapshot binding"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: frame.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: image.buffers[0].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: image.buffers[1].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: image.buffers[2].as_entire_binding(),
                },
            ],
        });
        let views = [&target.id, &target.normal, &target.depth]
            .map(|tex| tex.create_view(&Default::default()));
        let colors = [&views[0], &views[1]].map(|view| {
            Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })
        });
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("tree64 opaque slice"),
            color_attachments: &colors,
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &views[2],
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..36, 0..image.proxy_count);
        Ok(())
    }
}

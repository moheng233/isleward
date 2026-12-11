use super::{
    camera::Frame,
    image::{ArenaBytes, TreeImage},
    mask,
};
use crate::Result;
use bootstarp_render::OffscreenDevice;
use glam::{DVec3, I64Vec3, IVec3};
use voxel::ModelVersion;
use voxel_render::scene::BuildConfig;

/// 后端不会以 append-only 游标保留先前所有版本。每实体每池一只当前缓冲；
/// 仅在容量不足时倍增，且绝不越过明确的设备/实验上限。
const POOL_CAP: u64 = 64 << 20;
const STRIDES: [u64; 4] = [16, 4, 8, 4];
const LABELS: [&str; 4] = [
    "tree roots + nodes",
    "tree mixed payload",
    "tree proxy paths",
    "tree sealed faces",
];

pub(super) fn limit(d: &wgpu::Device) -> Result<u64> {
    let l = d.limits();
    let cap = l
        .max_buffer_size
        .min(l.max_storage_buffer_binding_size)
        .min(POOL_CAP)
        / 16
        * 16;
    if cap < 32 {
        Err("tree: storage binding limit too small".into())
    } else {
        Ok(cap)
    }
}

pub(super) struct Compiled {
    image: TreeImage,
    masks: Option<Vec<u32>>,
}

impl Compiled {
    pub fn new(source: &ModelVersion, tight: bool, cap: u64) -> Result<Self> {
        let image = TreeImage::compile(
            source,
            &BuildConfig::default(),
            ArenaBytes {
                node: cap,
                brick: cap,
                proxy: cap,
            },
        )
        .map_err(|e| {
            format!(
                "replay: compile frozen tree rev {}: {e:?}",
                source.version()
            )
        })?;
        let masks = if tight {
            if let Some(a) = source.aabb() {
                // mask::aux 是历史候选的确切格式；先把实验上限作为可报告的输入错误处理。
                let dims = a.max.as_i64vec3() - a.min.as_i64vec3() + I64Vec3::ONE;
                let cells = dims
                    .to_array()
                    .into_iter()
                    .try_fold(1u64, |n, v| n.checked_mul(v as u64));
                if !cells.is_some_and(|n| n <= 1 << 22 && (6 + n.div_ceil(4)) * 4 <= cap) {
                    return Err(format!("tree-tight: face-mask AABB exceeds cap: {dims:?}").into());
                }
                Some(mask::aux(source))
            } else {
                Some(vec![0; 6]) // 空目录仍可合法绑定，draw 跳过。
            }
        } else {
            None
        };
        debug_assert_eq!(image.stats().revision, source.version());
        Ok(Self { image, masks })
    }

    pub fn revision(&self) -> u64 {
        self.image.stats().revision
    }

    fn sizes(&self) -> [u64; 4] {
        let b = self.image.stats().bytes;
        [
            b.node,
            b.brick,
            b.proxy,
            self.masks.as_ref().map_or(0, |m| m.len() as u64 * 4),
        ]
    }

    fn count(&self) -> usize {
        if self.masks.is_some() { 4 } else { 3 }
    }

    fn geometry(&self) -> Geometry {
        let sector_bounds = self
            .image
            .roots
            .iter()
            .map(|r| {
                let lo = IVec3::new(r[0], r[1], r[2]).as_dvec3() * 256.;
                (lo, lo + 256.)
            })
            .reduce(|(a, b), (c, d)| (a.min(c), b.max(d)));
        Geometry {
            roots: self.image.roots.len() as u32,
            proxies: self.image.proxies.len() as u32,
            sector_bounds,
        }
    }
}

#[derive(Default)]
pub(super) struct Geometry {
    pub roots: u32,
    pub proxies: u32,
    pub sector_bounds: Option<(DVec3, DVec3)>,
}

pub(super) struct Resident {
    buffers: Vec<wgpu::Buffer>,
    pub group: wgpu::BindGroup,
    pub geometry: Geometry,
}

fn capacity(need: u64, stride: u64, cap: u64) -> u64 {
    debug_assert!(need <= cap && cap.is_multiple_of(stride));
    need.max(stride).next_power_of_two().min(cap)
}

fn buffer(d: &wgpu::Device, i: usize, need: u64, cap: u64) -> wgpu::Buffer {
    d.create_buffer(&wgpu::BufferDescriptor {
        label: Some(LABELS[i]),
        size: capacity(need, STRIDES[i], cap),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn group(
    d: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    camera: &wgpu::Buffer,
    buffers: &[wgpu::Buffer],
) -> wgpu::BindGroup {
    let mut entries = Vec::with_capacity(buffers.len() + 1);
    entries.push(wgpu::BindGroupEntry {
        binding: 0,
        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: camera,
            offset: 0,
            size: wgpu::BufferSize::new(size_of::<Frame>() as u64),
        }),
    });
    entries.extend(
        buffers
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: 1 + i as u32,
                resource: b.as_entire_binding(),
            }),
    );
    d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("replay: persistent per-entity tree resources"),
        layout,
        entries: &entries,
    })
}

impl Resident {
    pub fn new(
        g: &OffscreenDevice,
        layout: &wgpu::BindGroupLayout,
        camera: &wgpu::Buffer,
        part: &Compiled,
        cap: u64,
    ) -> (Self, u64) {
        let sizes = part.sizes();
        let buffers: Vec<_> = (0..part.count())
            .map(|i| buffer(&g.device, i, sizes[i], cap))
            .collect();
        let mut resident = Self {
            group: group(&g.device, layout, camera, &buffers),
            buffers,
            geometry: Geometry::default(),
        };
        let bytes = resident.write(&g.queue, part);
        (resident, bytes)
    }

    pub fn replace(
        &mut self,
        g: &OffscreenDevice,
        layout: &wgpu::BindGroupLayout,
        camera: &wgpu::Buffer,
        part: &Compiled,
        cap: u64,
    ) -> u64 {
        let mut grew = false;
        for (i, (b, n)) in self.buffers.iter_mut().zip(part.sizes()).enumerate() {
            if b.size() < n {
                *b = buffer(&g.device, i, n, cap);
                grew = true;
            }
        }
        if grew {
            // 旧组的在途 GPU 命令仍由 wgpu 持有，CPU 不再保留旧代或退休队列。
            self.group = group(&g.device, layout, camera, &self.buffers);
        }
        self.write(&g.queue, part)
    }

    fn write(&mut self, q: &wgpu::Queue, part: &Compiled) -> u64 {
        // 单 queue：上一帧的使用已 submit，下一次 submit 在新命令之前安排这些写入。
        let mut bytes = 0;
        let mut emit = |i: usize, offset: u64, data: &[u8]| {
            if !data.is_empty() {
                q.write_buffer(&self.buffers[i], offset, data);
                bytes += data.len() as u64;
            }
        };
        let image = &part.image;
        emit(0, 0, bytemuck::cast_slice(&image.roots));
        emit(
            0,
            image.roots.len() as u64 * 16,
            bytemuck::cast_slice(&image.nodes),
        );
        emit(1, 0, bytemuck::cast_slice(&image.bricks));
        emit(2, 0, bytemuck::cast_slice(&image.proxies));
        if let Some(m) = &part.masks {
            emit(3, 0, bytemuck::cast_slice(m));
        }
        debug_assert_eq!(bytes, part.sizes().iter().sum::<u64>());
        self.geometry = part.geometry();
        bytes
    }
}

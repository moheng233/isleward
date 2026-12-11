use super::{
    cull::Bounds,
    image::{ArenaBytes, TreeImage},
};
use crate::Result;
use bootstarp_render::OffscreenDevice;
use glam::{DVec3, IVec3};
use std::time::Instant;
use voxel::VoxelModel;
use voxel_render::scene::BuildConfig;

// ABI also consumed by the frozen camera::frame; no proxy is uploaded.
pub(super) struct Geometry {
    pub roots: u32,
    pub sector_bounds: Option<(DVec3, DVec3)>,
}
pub(super) struct Part {
    image: TreeImage,
    bounds: Option<Bounds>,
    pub cpu_ns: [u64; 2],
}
pub(super) fn admit_uniforms(nodes: &[super::image::Node], rev: u64) -> Result<()> {
    for (id, n) in nodes.iter().enumerate() {
        if n.kind == super::image::UNIFORM
            && (n.base > u16::MAX as u32 || n.base & 31 != voxel::Shape::Full as u32)
        {
            return Err(format!(
                "E1 invalid Uniform rev={rev} node={id} symbol=0x{:08x}: requires Full",
                n.base
            )
            .into());
        }
    }
    Ok(())
}
impl Part {
    pub(super) fn compile(m: &VoxelModel, cap: u64, diagnostic: bool) -> Result<Self> {
        let start = diagnostic.then(Instant::now);
        let s = m.snapshot();
        let image = TreeImage::compile(
            &s,
            &BuildConfig::default(),
            ArenaBytes {
                node: cap,
                brick: cap,
                proxy: cap,
            },
        )
        .map_err(|e| format!("HDDA immutable tree rev {}: {e:?}", s.version()))?;
        admit_uniforms(&image.nodes, s.version())?;
        let middle = diagnostic.then(Instant::now);
        let bounds = s.aabb().map(|a| Bounds {
            lo: a.min,
            hi: a.max + IVec3::ONE,
        }); // checked sector limits in TreeImage
        if image.roots.is_empty() != bounds.is_none() {
            return Err("E1: nonempty bounds/root mismatch".into());
        }
        let cpu_ns = match (start, middle) {
            (Some(a), Some(b)) => [(b - a).as_nanos() as u64, b.elapsed().as_nanos() as u64],
            _ => [0; 2],
        };
        Ok(Self {
            image,
            bounds,
            cpu_ns,
        })
    }
    fn words(&self) -> [u64; 2] {
        let b = self.image.stats().bytes;
        [b.node / 16 + 2, b.brick / 4]
    }
    pub(super) fn rev(&self) -> u64 {
        self.image.stats().revision
    }
}
pub(super) struct Slot {
    pub bases: [u32; 4],
    pub geometry: Geometry,
    pub bounds: Option<Bounds>,
    cap: [u64; 2],
    start: [u64; 2],
}
pub(super) struct Pool {
    pub buf: [wgpu::Buffer; 2],
    pub slots: Vec<Slot>,
    pub limit: u64,
}
impl Pool {
    pub fn new(g: &OffscreenDevice, models: &[VoxelModel], diagnostic: bool) -> Result<Self> {
        if models.is_empty() || models.len() > 32 {
            return Err("E1: 32-bit entity membership mask needs 1..=32 entities".into());
        }
        let lim = g.device.limits();
        let cap = lim
            .max_storage_buffer_binding_size
            .min(lim.max_buffer_size)
            .min(64 << 20);
        let mut slots = Vec::with_capacity(models.len());
        let mut parts = Vec::new();
        let mut end = [0u64; 2];
        for m in models {
            let part = Part::compile(m, cap, diagnostic)?;
            // Explicit, immutable slices. Two spare growth factors/minimum allowances for edits.
            let reserve = part.words().map(|n| n.max(128).next_power_of_two() * 2);
            let start = end;
            for i in 0..2 {
                end[i] = end[i].checked_add(reserve[i]).ok_or("E1 pool overflow")?;
            }
            slots.push(Slot {
                bases: [0; 4],
                geometry: Geometry {
                    roots: 0,
                    sector_bounds: None,
                },
                bounds: None,
                cap: reserve,
                start,
            });
            parts.push(part);
        }
        let sizes = [end[0] * 16, end[1] * 4];
        if sizes.iter().any(|&s| s > cap) {
            return Err(format!("E1 fixed-pool admission: {sizes:?} limit={cap}").into());
        }
        let buf = std::array::from_fn(|i| {
            g.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(
                    [
                        "E1 bounds, signed sector directories & nodes",
                        "E1 mixed payloads",
                    ][i],
                ),
                size: sizes[i],
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let mut pool = Self {
            buf,
            slots,
            limit: cap,
        };
        let mut bytes = 0;
        let mut paths = 0;
        let mut roots = 0;
        for (i, p) in parts.iter().enumerate() {
            bytes += pool.upload(g, i, p);
            paths += p.image.stats().bytes.proxy;
            roots += p.image.roots.len();
        }
        eprintln!(
            "e1_storage geometry_uploaded={bytes} bounds_uploaded={} signed_directory_uploaded={} arena_reserved={sizes:?} cpu_generated_only_proxy_bytes={paths} pool_cap={cap} per_ray_node_cache_bytes=64 entity_membership_bytes=4",
            models.len() * 32,
            roots * 16
        );
        if diagnostic {
            eprintln!(
                "e1_initial_cpu image_ns={} bounds_ns={}",
                parts.iter().map(|p| p.cpu_ns[0]).sum::<u64>(),
                parts.iter().map(|p| p.cpu_ns[1]).sum::<u64>()
            );
        }
        Ok(pool)
    }
    pub fn admit(&self, i: usize, p: &Part) -> Result<()> {
        let need = p.words();
        let cap = self.slots[i].cap;
        if (0..2).any(|k| need[k] > cap[k]) {
            Err(
                format!("E1 slice admission entity={i} required_words={need:?} caps={cap:?}")
                    .into(),
            )
        } else {
            Ok(())
        }
    }
    pub fn upload(&mut self, g: &OffscreenDevice, i: usize, p: &Part) -> u64 {
        let s = &mut self.slots[i];
        let a = s.start[0];
        let b = s.start[1];
        let im = &p.image;
        let bounds = p.bounds.map_or([[0i32; 4]; 2], |v| {
            [v.lo.extend(0).to_array(), v.hi.extend(0).to_array()]
        });
        let mut written = 0;
        let mut emit = |k: usize, off: u64, data: &[u8]| {
            if !data.is_empty() {
                g.queue.write_buffer(&self.buf[k], off, data);
                written += data.len() as u64;
            }
        };
        emit(0, a * 16, bytemuck::cast_slice(&bounds));
        emit(0, (a + 2) * 16, bytemuck::cast_slice(&im.roots));
        emit(
            0,
            (a + 2 + im.roots.len() as u64) * 16,
            bytemuck::cast_slice(&im.nodes),
        );
        emit(1, b * 4, bytemuck::cast_slice(&im.bricks));
        let roots = im.roots.len() as u32;
        s.geometry = Geometry {
            roots,
            sector_bounds: im
                .roots
                .iter()
                .map(|r| {
                    let v = IVec3::new(r[0], r[1], r[2]).as_dvec3() * 256.;
                    (v, v + 256.)
                })
                .reduce(|(a, b), (c, d)| (a.min(c), b.max(d))),
        };
        s.bases = [a as u32 + 2, a as u32 + 2 + roots, b as u32, a as u32];
        s.bounds = p.bounds;
        written
    }
}

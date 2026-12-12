//! 独立示例内原样编译冻结编译器和上传器，只能重排提交的代理路径，不改节点/叶/砖。
use super::{Result, check::Pixels, fixture, mask, timer};
use bootstarp_render::{OffscreenDevice, scene::RigidPose};
use glam::{DVec3, IVec3};
use voxel::ModelVersion;
use voxel_render::scene::{BuildConfig, METERS_PER_VOXEL};

#[path = "../../src/gpu/tree64/image.rs"]
mod image;
use image::{ArenaBytes, ArenaKind, TreeError, TreeImage};
#[allow(dead_code)]
mod draw {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/gpu/tree64/draw.rs"
    ));
    impl ResidentTree {
        pub(super) fn bind_group(
            &self,
            d: &wgpu::Device,
            p: &wgpu::RenderPipeline,
            c: &TreeView,
            mask: &wgpu::Buffer,
            stats: Option<&wgpu::Buffer>,
        ) -> crate::Result<wgpu::BindGroup> {
            let eye = c.pose.inverse_point(c.eye) / METERS_PER_VOXEL;
            let floor = eye.floor();
            if !eye.is_finite()
                || floor.min_element() < f64::from(i32::MIN)
                || floor.max_element() > f64::from(i32::MAX)
                || self.sector_bounds.is_some_and(|(lo, hi)| {
                    (lo - floor).abs().max((hi - floor).abs()).max_element() >= (1 << 23) as f64
                })
            {
                return Err("camera outside frozen frame numeric contract".into());
            }
            let clip = c.world_vp
                * DMat4::from_quat(c.pose.rotation())
                * DMat4::from_scale(DVec3::splat(METERS_PER_VOXEL));
            let mut ray_basis = c.ray_basis.map(|v| v.as_vec3().extend(0.).to_array());
            ray_basis[0][3] = c.focal_px as f32;
            ray_basis[1][3] = (NEAR / (METERS_PER_VOXEL * c.focal_px)) as f32;
            let u = Uniform {
                clip: clip.as_mat4().to_cols_array_2d(),
                ray_basis,
                anchor: floor.as_ivec3().extend(0).to_array(),
                eye_frac: (eye - floor).as_vec3().extend(NEAR as f32).to_array(),
                screen: [c.size[0], c.size[1], self.root_count, 0],
                bases: self.bases,
            };
            let frame = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("same per-frame uniform as tight-mask"),
                contents: bytemuck::bytes_of(&u),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let entries: [_; 6] = std::array::from_fn(|i| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: match i {
                    0 => &frame,
                    1..=3 => &self.buffers[i - 1],
                    4 => mask,
                    _ => stats.unwrap_or(mask),
                }
                .as_entire_binding(),
            });
            Ok(d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("same per-frame original tree + face mask"),
                layout: &p.get_bind_group_layout(0),
                entries: &entries[..if stats.is_some() { 6 } else { 5 }],
            }))
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Order {
    Tree,
    Near,
    Far,
}
impl Order {
    pub fn for_mode(s: &str) -> Self {
        if s.starts_with("near-") {
            Self::Near
        } else if s.starts_with("far-") {
            Self::Far
        } else {
            Self::Tree
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Tree => "tree",
            Self::Near => "near",
            Self::Far => "far",
        }
    }
}

#[derive(Debug)]
struct Proxy {
    path: [u32; 2],
    leaf: u32,
    origin: IVec3,
    edge: i32,
    full_m: f64,
    tight_m: f64,
}
fn digit(s: u32) -> IVec3 {
    IVec3::new((s & 3) as i32, ((s >> 2) & 3) as i32, (s >> 4) as i32)
}
fn axis_nearest(lo: DVec3, hi: DVec3) -> f64 {
    let eye = fixture::eye_grid();
    let f = (fixture::aim_grid() - eye).normalize();
    let p = DVec3::from_array(std::array::from_fn(
        |i| if f[i] >= 0. { lo[i] } else { hi[i] },
    ));
    f.dot(p - eye) * METERS_PER_VOXEL
}
fn describe(img: &TreeImage, path: [u32; 2]) -> Proxy {
    let r = img.roots[path[0] as usize];
    let mut origin = IVec3::new(r[0], r[1], r[2]) * 256;
    let mut edge = 256;
    let mut leaf = r[3].cast_unsigned();
    for level in 0..3 {
        let n = img.nodes[leaf as usize];
        if n.kind != image::BRANCH {
            break;
        }
        let s = (path[1] >> (6 * level)) & 63;
        let bit = 1u64 << s;
        assert_ne!(n.mask() & bit, 0);
        edge /= 4;
        origin += digit(s) * edge;
        leaf = n.base + (n.mask() & (bit - 1)).count_ones();
    }
    let n = img.nodes[leaf as usize];
    assert_ne!(n.kind, image::BRANCH);
    let lo = origin.as_dvec3();
    let hi = lo + f64::from(edge);
    let full_m = axis_nearest(lo, hi);
    let tight_m = if edge == 4 && n.kind == image::BRICK {
        let mut l = IVec3::splat(4);
        let mut h = IVec3::ZERO;
        let mut bits = n.mask();
        assert_ne!(bits, 0);
        while bits != 0 {
            let d = digit(bits.trailing_zeros());
            l = l.min(d);
            h = h.max(d + 1);
            bits &= bits - 1;
        }
        axis_nearest(
            lo + (l.as_dvec3() - 0.03125).max(DVec3::ZERO),
            lo + (h.as_dvec3() + 0.03125).min(DVec3::splat(4.)),
        )
    } else {
        full_m
    };
    Proxy {
        path,
        leaf,
        origin,
        edge,
        full_m,
        tight_m,
    }
}
fn path_hash(paths: &[[u32; 2]]) -> u64 {
    paths
        .iter()
        .flatten()
        .copied()
        .flat_map(u32::to_le_bytes)
        .fold(0xcbf29ce484222325, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
        })
}
fn reorder(p: &mut [Proxy], order: Order) {
    match order {
        Order::Tree => (),
        Order::Near => p.sort_by(|a, b| a.tight_m.total_cmp(&b.tight_m)),
        Order::Far => p.sort_by(|a, b| b.tight_m.total_cmp(&a.tight_m)),
    }
}
fn image(source: &ModelVersion) -> Result<(TreeImage, ArenaBytes)> {
    let x = fixture::CAP;
    let cap = ArenaBytes {
        node: x.node,
        brick: x.brick,
        proxy: x.proxy,
    };
    Ok((
        TreeImage::compile(source, &BuildConfig::default(), cap)
            .map_err(|e| format!("frozen image: {e:?}"))?,
        cap,
    ))
}

pub struct Geometry {
    image: TreeImage,
    proxies: Vec<Proxy>,
    resident: draw::ResidentTree,
    camera: draw::TreeView,
    mask: Vec<u32>,
    pub count: u32,
    pub order: Order,
}
impl Geometry {
    pub fn new(g: &OffscreenDevice, source: &ModelVersion, order: Order) -> Result<Self> {
        let (mut image, cap) = image(source)?;
        let original_hash = path_hash(&image.proxies);
        let mut proxies: Vec<_> = image.proxies.iter().map(|&p| describe(&image, p)).collect();
        assert!(!proxies.is_empty());
        let min_full = proxies
            .iter()
            .map(|p| p.full_m)
            .fold(f64::INFINITY, f64::min);
        let min_tight = proxies
            .iter()
            .map(|p| p.tight_m)
            .fold(f64::INFINITY, f64::min);
        let max_tight = proxies
            .iter()
            .map(|p| p.tight_m)
            .fold(f64::NEG_INFINITY, f64::max);
        if min_full <= 0.025 + 1e-5 || min_tight <= 0.025 + 1e-5 {
            return Err("fixed near-plane/front-proxy precondition failed".into());
        }
        reorder(&mut proxies, order);
        image.proxies = proxies.iter().map(|p| p.path).collect();
        let hash = path_hash(&image.proxies);
        let s = image.stats();
        assert_eq!(s.revision, source.version());
        let mut arena =
            draw::TreeArena::new(&g.device, cap).map_err(|e| format!("frozen arena: {e:?}"))?;
        let resident = arena
            .upload(&g.queue, &image)
            .map_err(|e| format!("frozen upload: {e:?}"))?;
        let sub = g
            .queue
            .submit([])
            .ok_or("frozen upload submission failed")?;
        timer::wait(g, sub)?;
        assert_eq!(arena.high_water(), s.bytes);
        let count = u32::try_from(proxies.len())?;
        assert_eq!(count, s.uniform_nodes + s.mixed_bricks);
        println!(
            "geometry revision={} order={} proxies={count} submitted_triangles={} original_path_hash={original_hash:016x} path_hash={hash:016x} min_full_forward_m={min_full:.9} min_tight_forward_m={min_tight:.9} max_tight_forward_m={max_tight:.9} crossing_near=0 key=tight_bbox_min_forward stable_ties=tree_order",
            s.revision,
            order.name(),
            12 * count
        );
        let camera = draw::TreeView::perspective(
            RigidPose::default(),
            fixture::eye_grid() * METERS_PER_VOXEL,
            fixture::aim_grid() - fixture::eye_grid(),
            DVec3::Z,
            fixture::fov_y(),
            fixture::W,
            fixture::H,
        )
        .map_err(|e| format!("frozen camera: {e:?}"))?;
        Ok(Self {
            image,
            proxies,
            resident,
            camera,
            mask: mask::aux(source),
            count,
            order,
        })
    }
    pub fn bind(
        &self,
        g: &OffscreenDevice,
        p: &wgpu::RenderPipeline,
        mask: &wgpu::Buffer,
        audit: Option<&wgpu::Buffer>,
    ) -> Result<wgpu::BindGroup> {
        self.resident
            .bind_group(&g.device, p, &self.camera, mask, audit)
    }
    pub fn aux(&self, mode: &str, pixels: &Pixels) -> Result<Vec<u32>> {
        let mut words = self.mask.clone();
        if !mode.starts_with("audit-") && !mode.starts_with("sw-") && !mode.starts_with("fixed-") {
            return Ok(words);
        }
        let n = pixels.depth.len();
        assert_eq!(n, (fixture::W * fixture::H) as usize);
        words.reserve_exact(2 * n);
        if mode == "sw-zero" {
            words.resize(words.len() + n, 0);
        } else {
            words.extend_from_slice(&pixels.depth);
        }
        if mode == "sw-winner-pass" {
            words.resize(words.len() + n, u32::MAX);
            return Ok(words);
        }
        let mut cache = std::collections::HashMap::new();
        for &[x, y, z, tag] in &pixels.id {
            if tag == 0 {
                words.push(0);
                continue;
            }
            let coord = IVec3::new(x, y, z);
            if let Some(&value) = cache.get(&coord) {
                words.push(value);
                continue;
            }
            let mut iter = self
                .proxies
                .iter()
                .filter(|p| coord.cmpge(p.origin).all() && coord.cmplt(p.origin + p.edge).all());
            let p = iter
                .next()
                .ok_or("original pixel falls in no candidate leaf")?;
            if iter.next().is_some() {
                return Err("overlapping tree leaves".into());
            }
            let node = self.image.nodes[p.leaf as usize];
            let symbol = if node.kind == image::UNIFORM {
                node.base
            } else {
                let d = coord - p.origin;
                let bit = 1u64 << (d.x + 4 * d.y + 16 * d.z);
                if node.mask() & bit == 0 {
                    return Err("original pixel maps to unoccupied brick cell".into());
                }
                self.image.bricks[(node.base + (node.mask() & (bit - 1)).count_ones()) as usize]
            };
            if symbol >> 5 != ((tag.cast_unsigned() >> 8) & 255) {
                return Err("original pixel material and winner node differ".into());
            }
            let value = p.leaf.checked_add(1).ok_or("winner leaf code overflow")?;
            cache.insert(coord, value);
            words.push(value);
        }
        Ok(words)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sorting_only_permutates_frozen_leaf_paths_and_preserves_ties() {
        for open in [false, true] {
            let mut m = fixture::gate();
            if open {
                fixture::remove_panel(&mut m)
            }
            let (im, _) = image(&m.snapshot()).unwrap();
            let mut set = im.proxies.clone();
            set.sort();
            for ord in [Order::Tree, Order::Near, Order::Far] {
                let mut ps: Vec<_> = im.proxies.iter().map(|&p| describe(&im, p)).collect();
                assert!(
                    ps.iter()
                        .all(|p| p.full_m > 0.025 && p.tight_m >= p.full_m - 1e-12)
                );
                reorder(&mut ps, ord);
                let mut got: Vec<_> = ps.iter().map(|p| p.path).collect();
                got.sort();
                assert_eq!(got, set);
                for w in ps.windows(2) {
                    let a = &w[0];
                    let b = &w[1];
                    match ord {
                        Order::Near => assert!(a.tight_m <= b.tight_m),
                        Order::Far => assert!(a.tight_m >= b.tight_m),
                        _ => {}
                    }
                    if a.tight_m == b.tight_m {
                        let i = |path| im.proxies.iter().position(|&v| v == path).unwrap();
                        assert!(i(a.path) < i(b.path));
                    }
                }
            }
        }
    }
}

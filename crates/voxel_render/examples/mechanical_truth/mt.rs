//! E1 独立真值核心（MiniMax）：MRINPUT1 输入带、射线模型、逐实体 f64 参考、
//! 多实体合并、MTPXL001 输出。全部为新文件；`view`/`workload` 只读引用。
#![allow(dead_code)]

pub mod draw {
    pub use crate::draw::{FAR, NEAR};
}
pub mod oracle;
mod cases;
mod compare;
mod orig_tests;
mod selftest;

use std::{
    fs,
    collections::BTreeMap,
    path::{Path, PathBuf},
};

use bootstarp_render::scene::RigidPose;
use glam::{DMat4, DQuat, DVec3, IVec3};
use oracle::{Bvh, Oracle, Ray};
use rayon::prelude::*;
use voxel::{Symbol, VoxelModel};

use crate::scene::METERS_PER_VOXEL as M;
use crate::Result;

pub const USAGE: &str = "\
mechanical_truth —— E1 独立真值（MiniMax）
  selftest                      自证：reference.rs 副本一致性、九个库内用例、手算解析射线、
                                BVH vs 暴力、输入带 vs workload、裁剪常量
  points [--tape F] [--diff F] [--probe DIR] [--out F]
                                已知五点真值与原盒/紧盒判定
  dump --ticks a,b,c [--variant new|old|both] [--views 0,1,2,3] [--out DIR] [--tape F]
                                写 MTPXL001 dense 真值 + 审计 extra.tsv
  compare --truth DIR --probe NAME=DIR [--probe NAME=DIR] [--out FILE] [--all]
                                审计采样逐像素评分（对真值 / 跨前端）
  cases [--dir DIR] [--out DIR] 规则 1-5 对抗用例：真值核对 + MTPXL001 输出
";

/// 已知五点（reports/mechanical-replay-20261210/PIXELS.md:5-13）：(tick, view, x, y)。
pub const KNOWN: [(u32, u32, u32, u32); 5] = [
    (149, 2, 254, 564),
    (299, 0, 484, 734),
    (299, 2, 526, 695),
    (377, 0, 1470, 172),
    (525, 2, 483, 649),
];

/// 审计 1% 固定种子（公开）：`splitmix64(SEED ^ (y<<32 | x)) % 100 == 0`。
pub const AUDIT_SEED: u64 = 0xE1_2026_1210;
pub const AUDIT_BAND: usize = 2;
pub const AUDIT_POINT_RADIUS: u32 = 2;

pub fn main(args: &[String]) -> Result<()> {
    let cmd = args.first().map(String::as_str).unwrap_or("help");
    let rest = &args[1.min(args.len())..];
    match cmd {
        "selftest" => selftest::run(rest),
        "points" => points(rest),
        "dump" => dump(rest),
        "compare" => compare::run(rest),
        "cases" => cases::run(rest),
        "diagnostics" => diagnostics(rest),
        "verify-io" => verify_io(rest),
        "trace-evidence" => trace_evidence(rest),
        "full" => full_identity(rest),
        _ => {
            print!("{USAGE}");
            Ok(())
        }
    }
}

pub fn opt(args: &[String], name: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == name).map(|w| w[1].clone())
}

pub fn flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

pub fn list(s: &str) -> Vec<u32> {
    s.split(',').filter_map(|x| x.trim().parse().ok()).collect()
}

pub fn repo_root() -> PathBuf {
    let cwd = std::env::current_dir().unwrap_or_default();
    let exe = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
        .map(|p| p.join("../../.."));
    for base in [Some(cwd.clone()), exe].into_iter().flatten() {
        if base
            .join("reports/mechanical-replay-20261210/measured/inputs.bin")
            .exists()
        {
            return base;
        }
    }
    cwd
}

pub fn default_tape(root: &Path) -> PathBuf {
    root.join("reports/mechanical-replay-20261210/measured/inputs.bin")
}

pub fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub fn audit_one_percent(x: u32, y: u32) -> bool {
    mix(AUDIT_SEED ^ ((u64::from(y) << 32) | u64::from(x))) % 100 == 0
}

// ---------------------------------------------------------------------------
// MRINPUT1 输入带
// ---------------------------------------------------------------------------

pub struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).ok_or("tape overflow")?;
        let out = self.bytes.get(self.pos..end).ok_or("tape truncated")?;
        self.pos = end;
        Ok(out)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn vec3(&mut self) -> Result<DVec3> {
        Ok(DVec3::new(self.f64()?, self.f64()?, self.f64()?))
    }
    fn ivec3(&mut self) -> Result<IVec3> {
        Ok(IVec3::new(self.i32()?, self.i32()?, self.i32()?))
    }
}

/// 稠密符号网格（z,y,x 序，含空气）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Grid {
    pub min: IVec3,
    pub max: IVec3,
    pub symbols: Vec<u16>,
}

impl Grid {
    pub fn dims(&self) -> (i32, i32, i32) {
        (
            self.max.x - self.min.x + 1,
            self.max.y - self.min.y + 1,
            self.max.z - self.min.z + 1,
        )
    }
    pub fn index(&self, p: IVec3) -> Option<usize> {
        if p.x < self.min.x
            || p.y < self.min.y
            || p.z < self.min.z
            || p.x > self.max.x
            || p.y > self.max.y
            || p.z > self.max.z
        {
            return None;
        }
        let (nx, ny, _) = self.dims();
        Some((((p.z - self.min.z) * ny + (p.y - self.min.y)) * nx + (p.x - self.min.x)) as usize)
    }
    pub fn get(&self, p: IVec3) -> u16 {
        self.index(p).map_or(0, |i| self.symbols[i])
    }
    pub fn set(&mut self, p: IVec3, s: u16) {
        if let Some(i) = self.index(p) {
            self.symbols[i] = s;
        }
    }
    pub fn cells(&self) -> impl Iterator<Item = (IVec3, u16)> + '_ {
        let (nx, ny, nz) = self.dims();
        (0..nz).flat_map(move |z| {
            (0..ny).flat_map(move |y| {
                (0..nx).map(move |x| {
                    let p = IVec3::new(self.min.x + x, self.min.y + y, self.min.z + z);
                    (p, self.get(p))
                })
            })
        })
    }
    pub fn occupied(&self) -> usize {
        self.symbols.iter().filter(|s| **s != 0).count()
    }
}

#[derive(Clone, Debug)]
pub struct ViewRec {
    pub vp: DMat4,
    pub eye: DVec3,
    pub forward: DVec3,
    pub right: DVec3,
    pub up: DVec3,
    pub near: f64,
    pub far: f64,
    pub fov_y: f64,
    /// 0 = 透视。
    pub ortho_height: f64,
    pub width: u32,
    pub height: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Write {
    pub entity: u32,
    pub p: IVec3,
    pub old: u16,
    pub new: u16,
}

#[derive(Clone, Debug)]
pub struct FrameRec {
    pub index: u32,
    pub phase: u8,
    pub eye: DVec3,
    pub forward: DVec3,
    pub up: DVec3,
    pub poses: Vec<RigidPose>,
    pub views: Vec<ViewRec>,
    pub splits: [f32; 3],
    pub revisions: Vec<u64>,
    pub writes: Vec<Write>,
}

#[derive(Clone, Debug)]
pub struct Tape {
    pub seed: u64,
    pub width: u32,
    pub height: u32,
    pub shadow: u32,
    pub warmup: u32,
    pub frames: u32,
    pub period: u32,
    pub models: Vec<Grid>,
    pub records: Vec<FrameRec>,
}

impl Tape {
    pub fn load(path: &Path) -> Result<Self> {
        let bytes = fs::read(path)?;
        let mut c = Cursor::new(&bytes);
        if c.take(8)? != b"MRINPUT1" {
            return Err("bad tape magic".into());
        }
        let seed = c.u64()?;
        let width = c.u32()?;
        let height = c.u32()?;
        let shadow = c.u32()?;
        let warmup = c.u32()?;
        let frames = c.u32()?;
        let period = c.u32()?;
        let count = c.u32()? as usize;
        let mut models = Vec::with_capacity(count);
        for _ in 0..count {
            let min = c.ivec3()?;
            let max = c.ivec3()?;
            let (nx, ny, nz) = (max.x - min.x + 1, max.y - min.y + 1, max.z - min.z + 1);
            if nx <= 0 || ny <= 0 || nz <= 0 {
                return Err("bad model bounds".into());
            }
            let n = nx as usize * ny as usize * nz as usize;
            let mut symbols = Vec::with_capacity(n);
            for _ in 0..n {
                symbols.push(c.u16()?);
            }
            models.push(Grid { min, max, symbols });
        }
        let total = warmup.checked_add(frames).ok_or("tape frame count overflow")?;
        let mut records = Vec::with_capacity(total as usize);
        for expected in 0..total {
            let index = c.u32()?;
            if index != expected {
                return Err(format!("frame index {index} != {expected}").into());
            }
            let phase = c.u8()?;
            let eye = c.vec3()?;
            let forward = c.vec3()?;
            let up = c.vec3()?;
            let mut poses = Vec::with_capacity(count);
            for _ in 0..count {
                let t = c.vec3()?;
                let (x, y, z, w) = (c.f64()?, c.f64()?, c.f64()?, c.f64()?);
                poses.push(
                    RigidPose::new(t, DQuat::from_xyzw(x, y, z, w))
                        .map_err(|e| format!("pose: {e:?}"))?,
                );
            }
            let mut views = Vec::with_capacity(4);
            for _ in 0..4 {
                let mut vp = [0f64; 16];
                for v in &mut vp {
                    *v = c.f64()?;
                }
                let eye = c.vec3()?;
                let forward = c.vec3()?;
                let right = c.vec3()?;
                let up = c.vec3()?;
                let near = c.f64()?;
                let far = c.f64()?;
                let fov_y = c.f64()?;
                let ortho_height = c.f64()?;
                let width = c.u32()?;
                let height = c.u32()?;
                views.push(ViewRec {
                    vp: DMat4::from_cols_array(&vp),
                    eye,
                    forward,
                    right,
                    up,
                    near,
                    far,
                    fov_y,
                    ortho_height,
                    width,
                    height,
                });
            }
            let splits = [c.f32()?, c.f32()?, c.f32()?];
            let mut revisions = Vec::with_capacity(count);
            for _ in 0..count {
                revisions.push(c.u64()?);
            }
            let nwrites = c.u32()? as usize;
            let mut writes = Vec::with_capacity(nwrites);
            for _ in 0..nwrites {
                let entity = c.u32()?;
                let p = c.ivec3()?;
                let old = c.u16()?;
                let new = c.u16()?;
                writes.push(Write { entity, p, old, new });
            }
            records.push(FrameRec {
                index,
                phase,
                eye,
                forward,
                up,
                poses,
                views,
                splits,
                revisions,
                writes,
            });
        }
        if c.pos != bytes.len() {
            return Err(format!("tape trailing bytes: {} of {}", c.pos, bytes.len()).into());
        }
        Ok(Self {
            seed,
            width,
            height,
            shadow,
            warmup,
            frames,
            period,
            models,
            records,
        })
    }

    pub fn validate(&self) -> Result<()> {
        if (self.seed, self.width, self.height, self.shadow, self.warmup, self.frames, self.period)
            != (24301, 2560, 1440, 1024, 24, 600, 600)
        {
            return Err("不是登记的机械回放 MRINPUT1".into());
        }
        if self.models.len() != 31 || self.records.len() != 624 {
            return Err("实体数或帧数不是 31/624".into());
        }
        for grid in &self.models {
            let n: usize = grid.symbols.iter().filter(|&&s| s != 0).count();
            if n == 0 || grid.symbols.iter().any(|&s| s != 0 && (s & 31) == 0) {
                return Err("模型为空或形状位非法".into());
            }
        }
        for (i, rec) in self.records.iter().enumerate() {
            if rec.index as usize != i
                || rec.poses.len() != 31
                || rec.views.len() != 4
                || rec.revisions.len() != 31
                || rec.writes.is_empty() != (i % 3 != 2)
            {
                return Err(format!("帧 {i} 记录布局/编辑节拍不符").into());
            }
            for (k, view) in rec.views.iter().enumerate() {
                let (w, h, ortho, near) = if k == 0 {
                    (2560, 1440, false, 0.025)
                } else {
                    (1024, 1024, true, 0.01)
                };
                if (view.width, view.height) != (w, h)
                    || (view.ortho_height != 0.) != ortho
                    || view.near != near
                    || (!ortho && view.far != 512.)
                    || (ortho && view.far <= 0.)
                {
                    return Err(format!(
                        "帧 {i} 视图 {k} 与登记不符: size={}x{} ortho_height={} near={} far={}",
                        view.width, view.height, view.ortho_height, view.near, view.far
                    ).into());
                }
            }
            let mut grids = grids_at(self, rec.index, false);
            for w in &rec.writes {
                let grid = &mut grids[w.entity as usize];
                if grid.get(w.p) != w.old {
                    return Err(format!("帧 {} old mismatch e{} {:?}: {} != {}", rec.index, w.entity, w.p, grid.get(w.p), w.old).into());
                }
                grid.set(w.p, w.new);
            }
        }
        Ok(())
    }

    pub fn frame(&self, tick: u32) -> &FrameRec {
        &self.records[tick as usize]
    }
}

/// tick 的模型状态：`new` = 帧 0..=tick 的写入，`old` = 帧 0..=tick-1 的写入。
pub fn grids_at(tape: &Tape, tick: u32, new: bool) -> Vec<Grid> {
    let mut grids = tape.models.clone();
    let last = if new || tick == 0 { tick } else { tick - 1 };
    for rec in &tape.records {
        if rec.index > last {
            break;
        }
        for w in &rec.writes {
            grids[w.entity as usize].set(w.p, w.new);
        }
    }
    grids
}

// ---------------------------------------------------------------------------
// 射线模型（与 tree_output.wgsl / pixels.rs 的 Case::ray 同一约定）
// ---------------------------------------------------------------------------

pub struct ViewBasis {
    pub view: ViewRec,
    pub eye: DVec3,
    pub forward: DVec3,
    pub right: DVec3,
    pub down: DVec3,
    /// 透视：0.5·h/tan(0.5·fov_y)（像素）；正交：1。
    pub focal: f64,
    /// 正交：每像素的体素数；透视：1。
    pub step: f64,
    pub ortho: bool,
    pub width: u32,
    pub height: u32,
}

impl ViewBasis {
    pub fn new(v: &ViewRec) -> Self {
        let ortho = v.ortho_height != 0.;
        let focal = if ortho {
            1.
        } else {
            0.5 * f64::from(v.height) / (0.5 * v.fov_y).tan()
        };
        let step = if ortho {
            v.ortho_height / (f64::from(v.height) * M)
        } else {
            1.
        };
        Self {
            view: v.clone(),
            eye: v.eye,
            forward: v.forward,
            right: v.right,
            down: -v.up,
            focal,
            step,
            ortho,
            width: v.width,
            height: v.height,
        }
    }

    /// 世界空间射线（米）：返回 (原点, 方向)。方向未归一；透视下 forward 分量为 1，
    /// 正交下为单位向量；参数 s（米）= 沿 forward 的深度。
    pub fn world_ray(&self, x: u32, y: u32) -> (DVec3, DVec3) {
        let px = f64::from(x) + 0.5 - f64::from(self.width) * 0.5;
        let py = f64::from(y) + 0.5 - f64::from(self.height) * 0.5;
        if self.ortho {
            (
                self.eye + (self.right * px + self.down * py) * (self.step * M),
                self.forward,
            )
        } else {
            (
                self.eye,
                self.forward + self.right * (px / self.focal) + self.down * (py / self.focal),
            )
        }
    }
}

/// 视图像素 (x,y) 的真值 D32（Reverse-Z）：透视 n(f−m)/(m(f−n))，正交 (f−m)/(f−n)。
pub fn depth_of(view: &ViewRec, meters: f64) -> f64 {
    if view.ortho_height != 0. {
        (view.far - meters) / (view.far - view.near)
    } else {
        view.near * (view.far - meters) / (meters * (view.far - view.near))
    }
}

// ---------------------------------------------------------------------------
// 逐实体真值
// ---------------------------------------------------------------------------

pub struct EntityTruth {
    pub oracle: Oracle,
    pub bvh: Bvh,
    pub pose: RigidPose,
    pub inv: DQuat,
    pub world_lo: [f64; 3],
    pub world_hi: [f64; 3],
    pub grid: Grid,
    pub voxels: usize,
    pub triangles: usize,
}

fn world_bounds(grid: &Grid, pose: &RigidPose) -> ([f64; 3], [f64; 3]) {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for x in [grid.min.x, grid.max.x + 1] {
        for y in [grid.min.y, grid.max.y + 1] {
            for z in [grid.min.z, grid.max.z + 1] {
                let p = pose
                    .transform_point(DVec3::new(f64::from(x), f64::from(y), f64::from(z)) * M)
                    .to_array();
                for a in 0..3 {
                    lo[a] = lo[a].min(p[a]);
                    hi[a] = hi[a].max(p[a]);
                }
            }
        }
    }
    for a in 0..3 {
        lo[a] -= 1e-6;
        hi[a] += 1e-6;
    }
    (lo, hi)
}

impl EntityTruth {
    pub fn build(grid: &Grid, pose: RigidPose) -> Result<Self> {
        let mut model = VoxelModel::empty();
        {
            let mut edit = model.begin_edit();
            for (p, s) in grid.cells() {
                if s != 0 {
                    edit.set(p, Symbol(s)).map_err(|e| format!("set {p:?}: {e:?}"))?;
                }
            }
            edit.publish();
        }
        let snap = model.snapshot();
        let oracle = Oracle::new(&snap);
        let bvh = Bvh::build(&oracle.0);
        let inv = pose.rotation().conjugate();
        let (world_lo, world_hi) = world_bounds(grid, &pose);
        Ok(Self {
            voxels: bvh.voxels.len(),
            triangles: oracle.0.len(),
            oracle,
            bvh,
            pose,
            inv,
            world_lo,
            world_hi,
            grid: grid.clone(),
        })
    }

    pub fn local_ray(&self, basis: &ViewBasis, eye_w: DVec3, dir_w: DVec3) -> Ray {
        Ray {
            eye: self.pose.inverse_point(eye_w) / M,
            dir: self.inv * dir_w,
            right: self.inv * basis.right,
            down: self.inv * basis.down,
        }
    }
}

pub fn build_entities(grids: &[Grid], poses: &[RigidPose]) -> Result<Vec<EntityTruth>> {
    let built: Vec<std::result::Result<EntityTruth, String>> = grids
        .par_iter()
        .zip(poses.par_iter())
        .map(|(g, p)| EntityTruth::build(g, *p).map_err(|e| e.to_string()))
        .collect();
    built
        .into_iter()
        .map(|r| r.map_err(|e| e.into()))
        .collect()
}

pub const F_EDGE_TIE: u32 = 1 << 0;
pub const F_ALT_NEAR: u32 = 1 << 1;
pub const F_START_INSIDE: u32 = 1 << 2;
pub const F_ZERO_DIR: u32 = 1 << 3;
pub const F_NEG_VOXEL: u32 = 1 << 4;
pub const F_CANCELLED: u32 = 1 << 5;
pub const F_NEAR_EDGE: u32 = 1 << 6;
pub const F_FAR_EDGE: u32 = 1 << 7;
pub const F_ENTITY_TIE: u32 = 1 << 8;
pub const F_VOXEL_OVERFLOW: u32 = 1 << 9;
pub const F_SYMBOL_MISMATCH: u32 = 1 << 10;

pub const FLAG_NAMES: [&str; 11] = [
    "edge_tie",
    "alt_near",
    "start_inside",
    "zero_dir",
    "neg_voxel",
    "cancelled",
    "near_edge",
    "far_edge",
    "entity_tie",
    "voxel_overflow",
    "symbol_mismatch",
];

pub fn flag_string(flags: u32) -> String {
    let names: Vec<&str> = FLAG_NAMES
        .iter()
        .enumerate()
        .filter(|(i, _)| flags & (1 << i) != 0)
        .map(|(_, n)| *n)
        .collect();
    if names.is_empty() {
        "-".to_string()
    } else {
        names.join("|")
    }
}

/// 跨实体等深裁决窗口（体素单位），与 reference.rs 的抵消窗口同式。
pub fn tie_window(t: f64) -> f64 {
    32. * f64::EPSILON * t.abs().max(1.)
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Pixel {
    pub status: u8,
    pub entity: u8,
    pub face: u8,
    pub material: u8,
    pub symbol: u16,
    pub voxel: [i16; 3],
    pub d32: f32,
    pub flags: u32,
    pub t_m: f64,
    /// 世界空间单位法线。
    pub normal: [f64; 3],
    pub edge_margin: f64,
    pub gap_t: f64,
    pub alt_entity: u8,
    pub alt_face: u8,
    pub alt_material: u8,
    pub alt_voxel: [i16; 3],
    pub alt_t_m: f64,
}

pub fn truth_pixel(
    entities: &[EntityTruth],
    basis: &ViewBasis,
    view: &ViewRec,
    x: u32,
    y: u32,
) -> Pixel {
    let (eye_w, dir_w) = basis.world_ray(x, y);
    let eye_a = eye_w.to_array();
    let dir_a = dir_w.to_array();
    let mut best: Option<(usize, oracle::Hit)> = None;
    let mut alt: Option<(usize, oracle::Hit)> = None;
    let mut flags = 0u32;
    for (i, e) in entities.iter().enumerate() {
        let s_max = best.map_or(f64::INFINITY, |(_, h)| h.t * M + 1e-9);
        let Some((s_in, s_out)) = oracle::slab(&e.world_lo, &e.world_hi, &eye_a, &dir_a) else {
            continue;
        };
        if s_in > s_max || s_out < view.near - 1e-9 {
            continue;
        }
        let ray = e.local_ray(basis, eye_w, dir_w);
        if ray.dir.x == 0. || ray.dir.y == 0. || ray.dir.z == 0. {
            flags |= F_ZERO_DIR;
        }
        if e.grid.get(ray.eye.floor().as_ivec3()) != 0 {
            flags |= F_START_INSIDE;
        }
        let Some(hit) = e
            .oracle
            .trace_bvh_with_clip(&e.bvh, &ray, view.near, view.far)
        else {
            continue;
        };
        match best {
            None => best = Some((i, hit)),
            Some((bi, b)) => {
                let d = hit.t - b.t;
                if d.abs() <= tie_window(b.t) {
                    // 固定实体序：先到者（下标小）胜。
                    flags |= F_ENTITY_TIE | F_ALT_NEAR;
                    if alt.is_none() {
                        alt = Some((i, hit));
                    }
                } else if d < 0. {
                    alt = Some((bi, b));
                    best = Some((i, hit));
                } else if alt.map_or(true, |(_, a)| d < a.t - b.t) {
                    alt = Some((i, hit));
                }
            }
        }
    }
    let mut px = Pixel {
        status: 0,
        entity: 255,
        face: 255,
        flags,
        ..Pixel::default()
    };
    let Some((i, hit)) = best else {
        return px;
    };
    let e = &entities[i];
    let m = hit.t * M;
    // 透视 ray=forward+right*u+down*v，正交基保证 dir·forward=1。
    // m 既是此参数尺度下的 ray 参数，也是 VP 的 forward 深度，不是 |ray|*m。
    px.t_m = m;
    if m >= view.far {
        px.flags |= F_FAR_EDGE;
        return px;
    }
    let voxel = hit.sample.voxel.unwrap();
    let symbol = e.grid.get(voxel);
    let arr = voxel.to_array();
    if arr.iter().any(|c| *c < i16::MIN as i32 || *c > i16::MAX as i32) {
        px.flags |= F_VOXEL_OVERFLOW;
        px.voxel = [i16::MIN; 3];
    } else {
        px.voxel = [arr[0] as i16, arr[1] as i16, arr[2] as i16];
    }
    if arr.iter().any(|c| *c < 0) {
        px.flags |= F_NEG_VOXEL;
    }
    if hit.cancelled > 0 {
        px.flags |= F_CANCELLED;
    }
    if hit.edge_tie {
        px.flags |= F_EDGE_TIE;
    }
    if m - draw::NEAR <= 1e-3 {
        px.flags |= F_NEAR_EDGE;
    }
    if view.far - m <= 1e-3 {
        px.flags |= F_FAR_EDGE;
    }
    let symbol = Symbol(symbol);
    if symbol.material() != hit.sample.material {
        px.flags |= F_SYMBOL_MISMATCH;
    }
    let mut gap = hit.alt_gap * M;
    if let Some((ai, a)) = alt {
        px.alt_entity = ai as u8;
        px.alt_face = a.sample.face;
        px.alt_material = a.sample.material;
        let av = a.sample.voxel.unwrap().to_array();
        px.alt_voxel = [av[0] as i16, av[1] as i16, av[2] as i16];
        px.alt_t_m = a.t * M;
        gap = gap.min((a.t - hit.t).abs() * M);
    }
    px.gap_t = gap;
    if gap <= 1e-9 {
        px.flags |= F_ALT_NEAR;
    }
    px.status = if px.flags & (F_ENTITY_TIE | F_EDGE_TIE) != 0 {
        2
    } else {
        1
    };
    px.entity = i as u8;
    px.face = hit.sample.face;
    px.material = hit.sample.material;
    px.symbol = symbol.0;
    let analytic_depth = depth_of(view, m);
    let clip = view.vp * (eye_w + dir_w * m).extend(1.);
    let matrix_depth = clip.z / clip.w;
    assert!(
        (analytic_depth - matrix_depth).abs() <= 2e-10 * analytic_depth.abs().max(1.),
        "view depth mismatch: analytic={analytic_depth} matrix={matrix_depth}"
    );
    px.d32 = matrix_depth as f32;
    let n = e.pose.rotation() * hit.sample.normal;
    px.normal = n.to_array();
    px.edge_margin = hit.edge_margin;
    px
}

// ---------------------------------------------------------------------------
// MTPXL001
// ---------------------------------------------------------------------------

/// 紧凑记录（dense 层内存表示）。
#[derive(Clone, Copy, Debug, Default)]
pub struct Rec {
    pub status: u8,
    pub entity: u8,
    pub face: u8,
    pub material: u8,
    pub symbol: u16,
    pub voxel: [i16; 3],
    pub d32: f32,
    pub flags: u32,
    pub margin: f32,
    pub gap: f32,
}

impl From<&Pixel> for Rec {
    fn from(p: &Pixel) -> Self {
        Self {
            status: p.status,
            entity: p.entity,
            face: p.face,
            material: p.material,
            symbol: p.symbol,
            voxel: p.voxel,
            d32: p.d32,
            flags: p.flags,
            margin: p.edge_margin as f32,
            gap: p.gap_t as f32,
        }
    }
}

pub const MTPXL_MAGIC: &[u8; 8] = b"MTPXL001";
pub const MTPXL_RECORD: usize = 16;

pub fn mtpxl_header(
    tick: u32,
    view: u32,
    width: u32,
    height: u32,
    edited: bool,
    old: bool,
) -> [u8; 32] {
    let mut h = [0u8; 32];
    h[..8].copy_from_slice(MTPXL_MAGIC);
    h[8..12].copy_from_slice(&tick.to_le_bytes());
    h[12..16].copy_from_slice(&view.to_le_bytes());
    h[16..20].copy_from_slice(&width.to_le_bytes());
    h[20..24].copy_from_slice(&height.to_le_bytes());
    h[24..28].copy_from_slice(&(MTPXL_RECORD as u32).to_le_bytes());
    let flags = u32::from(edited) | (u32::from(old) << 1);
    h[28..32].copy_from_slice(&flags.to_le_bytes());
    h
}

pub fn mtpxl_record(r: &Rec) -> [u8; MTPXL_RECORD] {
    let mut b = [0u8; MTPXL_RECORD];
    b[0] = r.status;
    b[1] = r.entity;
    b[2] = r.face;
    b[3] = r.material;
    b[4..6].copy_from_slice(&r.symbol.to_le_bytes());
    b[6..8].copy_from_slice(&r.voxel[0].to_le_bytes());
    b[8..10].copy_from_slice(&r.voxel[1].to_le_bytes());
    b[10..12].copy_from_slice(&r.voxel[2].to_le_bytes());
    b[12..16].copy_from_slice(&r.d32.to_le_bytes());
    b
}

pub fn write_mtpxl(
    path: &Path,
    tick: u32,
    view: u32,
    width: u32,
    height: u32,
    edited: bool,
    old: bool,
    recs: &[Rec],
) -> Result<()> {
    let mut out = Vec::with_capacity(32 + recs.len() * MTPXL_RECORD);
    out.extend_from_slice(&mtpxl_header(tick, view, width, height, edited, old));
    for r in recs {
        out.extend_from_slice(&mtpxl_record(r));
    }
    fs::write(path, out)?;
    Ok(())
}

#[derive(Clone)]
pub struct Mtpxl {
    pub tick: u32,
    pub view: u32,
    pub width: u32,
    pub height: u32,
    pub flags: u32,
    pub record_bytes: u32,
    pub data: Vec<u8>,
}

impl Mtpxl {
    pub fn load(path: &Path) -> Result<Self> {
        let bytes = fs::read(path)?;
        if bytes.len() < 32 || &bytes[..8] != MTPXL_MAGIC {
            return Err(format!("{}: bad MTPXL header", path.display()).into());
        }
        let u = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
        let record_bytes = u(24);
        if record_bytes as usize != MTPXL_RECORD {
            return Err(format!("{}: record_bytes={record_bytes}", path.display()).into());
        }
        let width = u(16);
        let height = u(20);
        let data = bytes[32..].to_vec();
        if data.len() != width as usize * height as usize * MTPXL_RECORD {
            return Err(format!("{}: size mismatch", path.display()).into());
        }
        Ok(Self {
            tick: u(8),
            view: u(12),
            width,
            height,
            flags: u(28),
            record_bytes,
            data,
        })
    }

    pub fn len(&self) -> usize {
        self.width as usize * self.height as usize
    }

    pub fn raw(&self, index: usize) -> &[u8] {
        &self.data[index * MTPXL_RECORD..(index + 1) * MTPXL_RECORD]
    }

    pub fn rec(&self, index: usize) -> Rec {
        let b = self.raw(index);
        let i16at = |o: usize| i16::from_le_bytes([b[o], b[o + 1]]);
        Rec {
            status: b[0],
            entity: b[1],
            face: b[2],
            material: b[3],
            symbol: u16::from_le_bytes([b[4], b[5]]),
            voxel: [i16at(6), i16at(8), i16at(10)],
            d32: f32::from_le_bytes([b[12], b[13], b[14], b[15]]),
            flags: 0,
            margin: 0.,
            gap: 0.,
        }
    }
}

// ---------------------------------------------------------------------------
// 审计采样：五点邻域 + ±2 px 参考轮廓带 + 固定种子 1%
// ---------------------------------------------------------------------------

pub const AUDIT_POINT: u8 = 1;
pub const AUDIT_CONTOUR: u8 = 2;
pub const AUDIT_SEED_1PC: u8 = 4;

pub fn contour_band(hit: &[bool], w: usize, h: usize, r: usize) -> Vec<bool> {
    let mut band = vec![false; w * h];
    // 行内过渡：edge[i] 表示像素 i 与 i+1 的命中状态不同。
    let mut edges = vec![0u32; w * h];
    for y in 0..h {
        for x in 0..w.saturating_sub(1) {
            if hit[y * w + x] != hit[y * w + x + 1] {
                edges[y * w + x] = 1;
            }
        }
        let mut prefix = vec![0u32; w + 1];
        for x in 0..w {
            prefix[x + 1] = prefix[x] + edges[y * w + x];
        }
        for x in 0..w {
            let lo = x.saturating_sub(r);
            let hi = (x + r).min(w - 1);
            if prefix[hi] > prefix[lo] {
                band[y * w + x] = true;
            }
        }
    }
    // 列内过渡。
    let mut edges = vec![0u32; w * h];
    for x in 0..w {
        for y in 0..h.saturating_sub(1) {
            if hit[y * w + x] != hit[(y + 1) * w + x] {
                edges[y * w + x] = 1;
            }
        }
        let mut prefix = vec![0u32; h + 1];
        for y in 0..h {
            prefix[y + 1] = prefix[y] + edges[y * w + x];
        }
        for y in 0..h {
            let lo = y.saturating_sub(r);
            let hi = (y + r).min(h - 1);
            if prefix[hi] > prefix[lo] {
                band[y * w + x] = true;
            }
        }
    }
    band
}

pub fn identity_band(recs: &[Rec], w: usize, h: usize, r: usize) -> Vec<bool> {
    assert_eq!(recs.len(), w * h);
    let identity = |r: &Rec| (r.status != 0, r.entity, r.voxel, r.face, r.symbol);
    let mut band = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            for (xx, yy) in [(x.wrapping_sub(1), y), (x + 1, y), (x, y.wrapping_sub(1)), (x, y + 1)] {
                if xx < w && yy < h && identity(&recs[i]) != identity(&recs[yy * w + xx]) {
                    for by in y.saturating_sub(r)..=(y + r).min(h - 1) {
                        for bx in x.saturating_sub(r)..=(x + r).min(w - 1) {
                            band[by * w + bx] = true;
                        }
                    }
                }
            }
        }
    }
    band
}

pub fn audit_mask(recs: &[Rec], w: u32, h: u32, points: &[(u32, u32)]) -> Vec<u8> {
    let (w, h) = (w as usize, h as usize);
    let band = identity_band(recs, w, h, AUDIT_BAND);
    let mut mask = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut m = 0u8;
            if band[y * w + x] {
                m |= AUDIT_CONTOUR;
            }
            if audit_one_percent(x as u32, y as u32) {
                m |= AUDIT_SEED_1PC;
            }
            mask[y * w + x] = m;
        }
    }
    for &(px, py) in points {
        for dy in -(AUDIT_POINT_RADIUS as i64)..=AUDIT_POINT_RADIUS as i64 {
            for dx in -(AUDIT_POINT_RADIUS as i64)..=AUDIT_POINT_RADIUS as i64 {
                let (x, y) = (px as i64 + dx, py as i64 + dy);
                if x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h {
                    mask[y as usize * w + x as usize] |= AUDIT_POINT;
                }
            }
        }
    }
    mask
}

pub fn audit_reason(m: u8) -> String {
    let mut parts = Vec::new();
    if m & AUDIT_POINT != 0 {
        parts.push("point");
    }
    if m & AUDIT_CONTOUR != 0 {
        parts.push("contour");
    }
    if m & AUDIT_SEED_1PC != 0 {
        parts.push("seed1pc");
    }
    parts.join("+")
}

pub fn extra_header() -> &'static str {
    "x\ty\tstatus\tentity\tface\tmaterial\tsymbol\tshape\tvx\tvy\tvz\td32\tt_m\tnx\tny\tnz\tedge_margin_vox\tgap_t\tflags\talt_entity\talt_face\talt_material\talt_vx\talt_vy\talt_vz\talt_t_m\treason"
}

pub fn extra_row(x: u32, y: u32, p: &Pixel, reason: &str) -> String {
    let v = p.voxel;
    let a = p.alt_voxel;
    format!(
        "{x}\t{y}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.9e}\t{:.9e}\t{:.9e}\t{:.9e}\t{:.9e}\t{:.6e}\t{:.6e}\t0x{:03x}:{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.9e}\t{reason}",
        p.status,
        p.entity,
        p.face,
        p.material,
        p.symbol,
        p.symbol & 31,
        v[0],
        v[1],
        v[2],
        p.d32,
        p.t_m,
        p.normal[0],
        p.normal[1],
        p.normal[2],
        p.edge_margin,
        p.gap_t,
        p.flags,
        flag_string(p.flags),
        p.alt_entity,
        p.alt_face,
        p.alt_material,
        a[0],
        a[1],
        a[2],
        p.alt_t_m,
    )
}

pub fn compute_view(entities: &[EntityTruth], view: &ViewRec) -> Vec<Rec> {
    let basis = ViewBasis::new(view);
    let (w, h) = (view.width as usize, view.height as usize);
    let rows: Vec<Vec<Rec>> = (0..h)
        .into_par_iter()
        .map(|y| {
            (0..w)
                .map(|x| Rec::from(&truth_pixel(entities, &basis, view, x as u32, y as u32)))
                .collect()
        })
        .collect();
    let mut out = Vec::with_capacity(w * h);
    for row in rows {
        out.extend_from_slice(&row);
    }
    out
}

/// 审计像素的真值明细（并行重算，只对审计集）。
pub fn compute_pixels(
    entities: &[EntityTruth],
    view: &ViewRec,
    pixels: &[(u32, u32)],
) -> Vec<Pixel> {
    let basis = ViewBasis::new(view);
    pixels
        .par_iter()
        .map(|&(x, y)| truth_pixel(entities, &basis, view, x, y))
        .collect()
}

pub fn stem(tick: u32, old: bool, view: u32) -> String {
    format!("i{tick}-{}-v{view}", if old { "old" } else { "new" })
}

// ---------------------------------------------------------------------------
// dump
// ---------------------------------------------------------------------------

fn dump(args: &[String]) -> Result<()> {
    let root = repo_root();
    let tape_path = opt(args, "--tape")
        .map(PathBuf::from)
        .unwrap_or_else(|| default_tape(&root));
    let tape = Tape::load(&tape_path)?;
    tape.validate()?;
    let mut ticks = list(&opt(args, "--ticks").ok_or("dump: --ticks required")?);
    ticks.sort_unstable();
    ticks.dedup();
    let variants: Vec<bool> = match opt(args, "--variant").as_deref() {
        Some("new") => vec![false],
        Some("old") => vec![true],
        _ => vec![false, true],
    };
    let views: Vec<usize> = opt(args, "--views")
        .map(|s| list(&s).into_iter().map(|v| v as usize).collect())
        .unwrap_or(vec![0, 1, 2, 3]);
    let out = PathBuf::from(
        opt(args, "--out").unwrap_or_else(|| root.join("target/e1-truth/pixels").to_string_lossy().into()),
    );
    fs::create_dir_all(&out)?;
    for tick in ticks {
        let frame = tape.frame(tick);
        let edited = !frame.writes.is_empty();
        for &old in &variants {
            if old && !edited {
                continue;
            }
            let t0 = std::time::Instant::now();
            let grids = grids_at(&tape, tick, !old);
            let entities = build_entities(&grids, &frame.poses)?;
            let built = t0.elapsed().as_secs_f64();
            let tris: usize = entities.iter().map(|e| e.triangles).sum();
            let vox: usize = entities.iter().map(|e| e.voxels).sum();
            println!(
                "tick={tick} variant={} entities={} voxels={vox} triangles={tris} build={built:.2}s",
                if old { "old" } else { "new" },
                entities.len()
            );
            for &k in &views {
                let view = &frame.views[k];
                let t1 = std::time::Instant::now();
                let recs = compute_view(&entities, view);
                let hits = recs.iter().filter(|r| r.status != 0).count();
                let stem = stem(tick, old, k as u32);
                write_mtpxl(
                    &out.join(format!("{stem}.bin")),
                    tick,
                    k as u32,
                    view.width,
                    view.height,
                    edited,
                    old,
                    &recs,
                )?;
                let points: Vec<(u32, u32)> = KNOWN
                    .iter()
                    .filter(|(t, v, _, _)| *t == tick && *v == k as u32)
                    .map(|(_, _, x, y)| (*x, *y))
                    .collect();
                let mask = audit_mask(&recs, view.width, view.height, &points);
                let audit: Vec<(u32, u32, u8)> = mask
                    .iter()
                    .enumerate()
                    .filter(|(_, m)| **m != 0)
                    .map(|(i, m)| ((i % view.width as usize) as u32, (i / view.width as usize) as u32, *m))
                    .collect();
                let pixels = compute_pixels(
                    &entities,
                    view,
                    &audit.iter().map(|&(x, y, _)| (x, y)).collect::<Vec<_>>(),
                );
                let mut tsv = String::new();
                tsv.push_str(&format!(
                    "# tick={tick} variant={} view={k} width={} height={} revisions={:?} audit_seed=0x{:x} band={} point_radius={}\n",
                    if old { "old" } else { "new" },
                    view.width,
                    view.height,
                    frame.revisions,
                    AUDIT_SEED,
                    AUDIT_BAND,
                    AUDIT_POINT_RADIUS
                ));
                tsv.push_str(extra_header());
                tsv.push('\n');
                for ((x, y, m), p) in audit.iter().zip(&pixels) {
                    tsv.push_str(&extra_row(*x, *y, p, &audit_reason(*m)));
                    tsv.push('\n');
                }
                fs::write(out.join(format!("{stem}.extra.tsv")), tsv)?;
                let n_point = audit.iter().filter(|a| a.2 & AUDIT_POINT != 0).count();
                let n_contour = audit.iter().filter(|a| a.2 & AUDIT_CONTOUR != 0).count();
                let n_seed = audit.iter().filter(|a| a.2 & AUDIT_SEED_1PC != 0).count();
                println!(
                    "  view={k} {}x{} hits={hits} audit={} (point={n_point} contour={n_contour} seed1pc={n_seed}) {:.2}s",
                    view.width,
                    view.height,
                    audit.len(),
                    t1.elapsed().as_secs_f64()
                );
            }
        }
    }
    Ok(())
}

fn voxel_to_i16(v: IVec3) -> [i16; 3] { [v.x as i16, v.y as i16, v.z as i16] }

fn full_identity(args: &[String]) -> Result<()> {
    let truth = PathBuf::from(opt(args, "--truth").ok_or("full: --truth")?);
    let probes: Vec<(String, PathBuf)> = args.windows(3).filter(|w|w[0]=="--probe").map(|w|{
        let (name,dir)=w[1].split_once('=').ok_or("full: --probe NAME=DIR")?;
        Ok((name.to_string(),PathBuf::from(dir)))
    }).collect::<Result<_>>()?;
    if probes.len()!=2 {return Err("full: exactly two probes".into());}
    let out = PathBuf::from(opt(args,"--out").ok_or("full: --out")?);
    fs::create_dir_all(&out)?;
    let mut files:Vec<PathBuf>=fs::read_dir(&probes[0].1)?.filter_map(|e|{let p=e.ok()?.path();(p.extension().is_some_and(|e|e=="bin")).then_some(p)}).collect();
    files.sort();assert_eq!(files.len(),73);
    let mut text=String::from("probe\ttick\tview\told\tn\tidentity_bad\tstatus\tentity\tvoxel\tface\tmaterial\tpair_identity_bad\n");
    let mut evidence=String::from("probe\ttick\tview\told\tx\ty\tkind\ttruth\tprobe\tother\n");
    let mut total=BTreeMap::<String,[u64;6]>::new();
    let mut cross_total=0u64;
    for p in files {
        let stem=p.file_stem().unwrap().to_string_lossy();
        let t=Mtpxl::load(&truth.join(p.file_name().unwrap()))?;
        let a=Mtpxl::load(&probes[0].1.join(p.file_name().unwrap()))?;
        let b=Mtpxl::load(&probes[1].1.join(p.file_name().unwrap()))?;
        let mut counts=[[0u64;6];2];let mut cross=0u64;
        let mut shown=[0usize;2];
        for i in 0..t.len() {
            let r=t.rec(i);
            for (j,m) in [&a,&b].into_iter().enumerate() {
                let q=m.rec(i);
                let kind=if (r.status!=0)!=(q.status!=0){1}else if r.status==0{0}else if r.entity!=q.entity{2}else if r.voxel!=q.voxel{3}else if r.face!=q.face{4}else if r.material!=q.material||r.symbol!=q.symbol{5}else{0};
                counts[j][0]+=u64::from(kind!=0);
                if kind!=0 {
                    counts[j][kind]+=1;
                    if shown[j]<100 {evidence.push_str(&format!("{}\t{}\t{}\t{}\t{}\t{}\t{kind}\t{r:?}\t{q:?}\t{:?}\n",probes[j].0,t.tick,t.view,t.flags&2!=0,i as u32%t.width,i as u32/t.width,if j==0{b.rec(i)}else{a.rec(i)}));shown[j]+=1;}
                }
            }
            let same=identity_rec(&a.rec(i),&b.rec(i));cross+=u64::from(!same);
        }
        for j in 0..2 {
            let e=total.entry(probes[j].0.clone()).or_default();for k in 0..6{e[k]+=counts[j][k];}
            text.push_str(&format!("{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{cross}\n",probes[j].0,t.tick,t.view,t.flags&2!=0,t.len(),counts[j][0],counts[j][1],counts[j][2],counts[j][3],counts[j][4],counts[j][5]));
        }
        cross_total+=cross;
        println!("full {stem} hdda_identity={} fixed_identity={} pair_identity={cross}",counts[0][0],counts[1][0]);
    }
    for (name,c) in total {text.push_str(&format!("# TOTAL\t{name}\tn/a\tn/a\tn/a\t{}\t{}\t{}\t{}\t{}\t{}\t{cross_total}\n",c[0],c[1],c[2],c[3],c[4],c[5]));}
    fs::write(out.join("summary.tsv"),text)?;
    fs::write(out.join("first-evidence.tsv"),evidence)?;
    Ok(())
}

fn identity_rec(a:&Rec,b:&Rec)->bool {
    (a.status!=0)==(b.status!=0)&&(a.status==0||(a.entity==b.entity&&a.voxel==b.voxel&&a.face==b.face&&a.material==b.material&&a.symbol==b.symbol))
}

fn trace_evidence(args: &[String]) -> Result<()> {
    let tape = Tape::load(&default_tape(&repo_root()))?;
    tape.validate()?;
    let truth = opt(args, "--truth").map(PathBuf::from).unwrap_or_else(|| repo_root().join("target/e1-truth/pixels-v3"));
    let hdda = opt(args, "--hdda").map(PathBuf::from).unwrap_or_else(|| repo_root().join("target/e1-truth/t3-snapshot/hdda"));
    let fixed = opt(args, "--fixed").map(PathBuf::from).unwrap_or_else(|| repo_root().join("target/e1-truth/t3-snapshot/tightfix"));
    for spec in opt(args, "--pixels").unwrap_or_else(|| "449/0/1842/976,149/3/785/530,149/2/475/221".into()).split(',') {
        let v: Vec<u32> = spec.split('/').map(str::parse).collect::<std::result::Result<_,_>>()?;
        if v.len() != 4 { return Err("trace-evidence pixel=tick:view:x:y".into()); }
        let (tick, view_id, x, y) = (v[0], v[1], v[2], v[3]);
        let f = tape.frame(tick);
        let view = &f.views[view_id as usize];
        let basis = ViewBasis::new(view);
        let (eye_w, dir_w) = basis.world_ray(x, y);
        let entities = build_entities(&grids_at(&tape, tick, true), &f.poses)?;
        let stem = stem(tick, false, view_id);
        let i = (y*view.width+x) as usize;
        for (label, dir) in [("truth", &truth), ("hdda", &hdda), ("fixed", &fixed)] {
            let r = Mtpxl::load(&dir.join(format!("{stem}.bin")))?.rec(i);
            println!("CASE tick={tick} view={view_id} xy={x},{y} {label}={r:?}");
        }
        println!("WORLD eye={eye_w:.17?} dir={dir_w:.17?} right={:.17?} down={:.17?}",basis.right,basis.down);
            let t_rec = Mtpxl::load(&truth.join(format!("{stem}.bin")))?.rec(i);
            let h_rec = Mtpxl::load(&hdda.join(format!("{stem}.bin")))?.rec(i);
            let f_rec = Mtpxl::load(&fixed.join(format!("{stem}.bin")))?.rec(i);
        for (ei, e) in entities.iter().enumerate() {
            let ray = e.local_ray(&basis, eye_w, dir_w);
            let mut rows = Vec::new();
            for (ti, tri) in e.oracle.0.iter().enumerate() {
                let den = tri.normal.dot(ray.dir);
                if den == 0. { continue; }
                let t = tri.normal.dot(tri.p[0] - ray.eye) / den;
                if !(view.near/M..view.far/M).contains(&t) { continue; }
                let p = ray.eye + ray.dir * t;
                let dx = ray.right - ray.dir * (tri.normal.dot(ray.right) / den);
                let dy = ray.down - ray.dir * (tri.normal.dot(ray.down) / den);
                let roundoff = 32. * f64::EPSILON * (1. + ray.eye.abs().max_element() + t.abs());
                let sides: Vec<(f64, f64, f64, bool)> = (0..3).map(|k| {
                    let edge = tri.edge_in[k];
                    let side = edge.dot(p-tri.p[k]);
                    let ex = edge.dot(dx);let ey = edge.dot(dy);
                    let accept = if side.abs()>roundoff {side>0.} else if ex.abs()>32.*f64::EPSILON {ex>0.} else {ey>=0.};
                    (side, ex, ey, accept)
                }).collect();
                let accepted = sides.iter().all(|s|s.3);
                let relevant = [t_rec,h_rec,f_rec].iter().any(|r|r.entity as usize==ei && r.voxel==voxel_to_i16(tri.voxel));
                rows.push((t, ti, tri.face, tri.voxel, tri.material, den < 0., sides, accepted, relevant));
            }
            rows.sort_by(|a,b|a.0.total_cmp(&b.0).then(a.3.to_array().cmp(&b.3.to_array())).then(a.2.cmp(&b.2)));
            if rows.is_empty() { continue; }
            println!("ENTITY {ei} ray_eye={:.17?} ray_dir={:.17?} accepted_candidates={}",ray.eye,ray.dir,rows.len());
            let best_t = rows.iter().filter(|r|r.5&&r.7).map(|r|r.0).fold(f64::INFINITY,f64::min);
            for (idx,(t,ti,face,voxel,material,front,sides,accepted,is_relevant)) in rows.iter().enumerate() {
                let show = (*accepted && *front && (*t-best_t).abs()<1e-5) || *is_relevant ||
                    (!*front && *accepted && rows.iter().any(|r|r.5&&r.7&&(r.0-*t).abs()<=32.*f64::EPSILON*r.0.abs().max(1.)));
                if !show { continue; }
                let side_text = sides.iter().enumerate().map(|(k,(side,ex,ey,accept))|format!("e{k}[side={side:.17e} ex={ex:.17e} ey={ey:.17e} accept={accept}]")).collect::<Vec<_>>().join(" ");
                println!("CROSS rank={idx} t={t:.17e} t_m={:.17e} tri={ti} voxel={voxel:?} face={face} material={material} front={front} accepted={accepted} {side_text}",t*M);
            }
        }
    }
    Ok(())
}

fn verify_io(args: &[String]) -> Result<()> {
    let root = PathBuf::from(opt(args, "--truth").unwrap_or_else(|| "target/e1-truth/pixels".into()));
    let m = Mtpxl::load(&root.join("i149-new-v2.bin"))?;
    let i = 221 * 1024 + 475;
    println!("header={}x{} rec={:?} raw={:02x?}", m.width, m.height, m.rec(i), m.raw(i));
    let bytes = fs::read(root.join("i149-new-v2.bin"))?;
    println!("direct={:02x?}", &bytes[32+i*16..48+i*16]);
    Ok(())
}

// 仅做数值取证：直接展示冻结视图、原始位型和可复算的逆投影。
fn diagnostics(args: &[String]) -> Result<()> {
    let root = repo_root();
    let tape = Tape::load(&default_tape(&root))?;
    tape.validate()?;
    let truth = opt(args, "--truth").map(PathBuf::from).unwrap_or_else(|| root.join("target/e1-truth/pixels"));
    let hdda = opt(args, "--hdda").map(PathBuf::from).unwrap_or_else(|| root.join("target/e1-hdda-mtpxl-on"));
    let fixed = opt(args, "--fixed").map(PathBuf::from).unwrap_or_else(|| root.join("target/e1-tightfix-evidence/mtpxl"));
    println!("depth_evidence inverse_perspective=n*f/(n+(f-n)*D); inverse_ortho=f-D*(f-n)");
    for (tick, view, x, y) in [(623, 0, 1321, 665), (599, 0, 1319, 665), (227, 0, 119, 738)] {
        let stem = stem(tick, false, view);
        let text = fs::read_to_string(truth.join(format!("{stem}.extra.tsv")))?;
        let row = text.lines().find(|l| l.starts_with(&format!("{x}\t{y}\t"))).ok_or("missing depth sample")?;
        let v: Vec<&str> = row.split('\t').collect();
        let t_m: f64 = v[12].parse()?;
        let t = Mtpxl::load(&truth.join(format!("{stem}.bin")))?.rec((y*2560+x) as usize);
        let p = Mtpxl::load(&hdda.join(format!("{stem}.bin")))?.rec((y*2560+x) as usize);
        let f = tape.frame(tick);
        let view = &f.views[view as usize];
        let inv = |d: f64| view.near * view.far / (view.near + (view.far-view.near)*d);
        let rt = inv(f64::from(t.d32));
        let rp = inv(f64::from(p.d32));
        println!("tick={tick} view={} xy={x},{y} truth_t_f64={t_m:.17e} truth_d32={:08x} hdda_d32={:08x} ulp={} near={:.17e} far={:.17e} truth_reproject={rt:.17e} hdda_reproject={rp:.17e} delta_m={:.17e}",
            view.ortho_height, t.d32.to_bits(), p.d32.to_bits(), t.d32.to_bits().abs_diff(p.d32.to_bits()),view.near,view.far,rp-rt);
        let rows = view.vp.to_cols_array();
        println!("vp_column_2=[{:.17e},{:.17e},{:.17e},{:.17e}] vp_column_3=[{:.17e},{:.17e},{:.17e},{:.17e}] note=glam_column_major",rows[8],rows[9],rows[10],rows[11],rows[12],rows[13],rows[14],rows[15]);
        println!("numeric_D32={:.17e} near_over_D32={:.17e} numerator={:.17e} denominator={:.17e}",t.d32,view.near/f64::from(t.d32),view.near*view.far,view.far-(view.far-view.near)*f64::from(t.d32));
        let basis = ViewBasis::new(view);
        let (eye, dir) = basis.world_ray(x, y);
        let world = eye + dir * t_m;
        let clip = view.vp * world.extend(1.);
        println!("world_hit=[{:.17e},{:.17e},{:.17e}] world_dot_forward={:.17e} clip=[{:.17e},{:.17e},{:.17e},{:.17e}] clip_z_over_w={:.17e} analytic_D32={:.17e}",world.x,world.y,world.z,(world-eye).dot(view.forward),clip.x,clip.y,clip.z,clip.w,clip.z/clip.w,depth_of(view,t_m));
    }
    println!("five_points columns=tick view x y truth_bits hdda_bits fixed_bits hdda_ulp fixed_ulp");
    for &(tick,view,x,y) in &KNOWN {
        let stem=stem(tick,false,view);
        let t=Mtpxl::load(&truth.join(format!("{stem}.bin")))?;
        let h=Mtpxl::load(&hdda.join(format!("{stem}.bin")))?;
        let f=Mtpxl::load(&fixed.join(format!("{stem}.bin")))?;
        let i=(y*t.width+x)as usize;
        let a=t.rec(i).d32.to_bits();let b=h.rec(i).d32.to_bits();let c=f.rec(i).d32.to_bits();
        println!("{tick} {view} {x} {y} {a:08x} {b:08x} {c:08x} {} {}",a.abs_diff(b),a.abs_diff(c));
    }
    Ok(())
}


#[derive(Clone, Copy, Debug)]
pub struct Cand {
    pub hit: bool,
    pub entity: u8,
    pub voxel: [i32; 3],
    pub symbol: u16,
    pub face: u8,
    pub z_bits: u32,
}

fn parse_cand(s: &str) -> Option<Cand> {
    let s = s.trim();
    if s == "miss" {
        return Some(Cand {
            hit: false,
            entity: 255,
            voxel: [0; 3],
            symbol: 0,
            face: 255,
            z_bits: 0,
        });
    }
    let mut cand = Cand {
        hit: true,
        entity: 255,
        voxel: [0; 3],
        symbol: 0,
        face: 255,
        z_bits: 0,
    };
    for part in s.split(':') {
        if let Some(v) = part.strip_prefix('e').filter(|v| v.bytes().all(|b| b.is_ascii_digit())) {
            cand.entity = v.parse().ok()?;
        } else if let Some(v) = part.strip_prefix("cell[") {
            let v = v.strip_suffix(']').or_else(|| {eprintln!("bad cell suffix {part}");None})?;
            let nums: Vec<i32> = v.split(',').filter_map(|n| n.trim().parse().ok()).collect();
            if nums.len() != 3 {
                eprintln!("bad cell nums {part}");
                return None;
            }
            cand.voxel = [nums[0], nums[1], nums[2]];
        } else if let Some(v) = part.strip_prefix("symbol") {
            cand.symbol = v.parse().ok()?;
        } else if let Some(v) = part.strip_prefix("face") {
            cand.face = v.parse().ok()?;
        } else if let Some(v) = part.strip_prefix('z') {
            cand.z_bits = u32::from_str_radix(v, 16).ok()?;
        }
    }
    Some(cand)
}

fn between<'a>(line: &'a str, start: &str, end: &str) -> Option<&'a str> {
    let i = line.find(start)? + start.len();
    let rest = &line[i..];
    let j = rest.find(end).unwrap_or(rest.len());
    Some(&rest[..j])
}

fn kv(line: &str, key: &str) -> Option<String> {
    line.split_whitespace().find_map(|field| field.strip_prefix(key).map(str::to_string))
}

#[derive(Clone, Debug)]
pub struct Locate {
    pub tick: u32,
    pub view: u32,
    pub x: u32,
    pub y: u32,
    pub raw: Cand,
    pub tight: Cand,
}

pub fn parse_locate(text: &str) -> Vec<Locate> {
    let mut out = Vec::new();
    for line in text.lines() {
        if !line.starts_with("locate ") {
            continue;
        }
        let tick = kv(line, "i=").and_then(|v| v.parse().ok());
        let view = kv(line, "view=").and_then(|v| v.parse().ok());
        let xy = kv(line, "xy=").and_then(|v| {
            let p: Vec<u32> = v.split(',').filter_map(|n| n.parse().ok()).collect();
            (p.len() == 2).then_some((p[0], p[1]))
        });
        let raw = line.split(" raw=").nth(1).and_then(|s| s.split(" box_only=").next()).and_then(parse_cand);
        let tight = line.rsplit_once(" both=").map(|(_,s)| s).and_then(parse_cand);
        if let (Some(tick), Some(view), Some((x, y)), Some(raw), Some(tight)) = (tick, view, xy, raw, tight) {
            out.push(Locate { tick, view, x, y, raw, tight });
        } else if out.is_empty() {
            eprintln!("parse locate failed: tick={tick:?} view={view:?} xy={xy:?} raw={raw:?} tight={tight:?}");
        }
    }
    out
}

/// `pixel ... target=*_d32` 行的 D32 位型（raw/tight），用于与 locate 的 z 位型互证。
pub fn parse_pixel_bits(text: &str) -> Vec<(u32, u32, u32, u32, u32, u32)> {
    let mut out = Vec::new();
    for line in text.lines() {
        if !line.starts_with("pixel ") || !line.contains("target=") {
            continue;
        }
        let Some(target) = kv(line, "target=") else { continue };
        if !target.ends_with("_d32") {
            continue;
        }
        let tick = kv(line, "i=").and_then(|v| v.parse().ok());
        let view = kv(line, "view=").and_then(|v| v.parse().ok());
        let xy = kv(line, "xy=").and_then(|v| {
            let p: Vec<u32> = v.split(',').filter_map(|n| n.parse().ok()).collect();
            (p.len() == 2).then_some((p[0], p[1]))
        });
        let bits = kv(line, "bits=").and_then(|v| {
            let p: Vec<u32> = v.split('/').filter_map(|n| u32::from_str_radix(n, 16).ok()).collect();
            (p.len() == 2).then_some((p[0], p[1]))
        });
        if let (Some(tick), Some(view), Some((x, y)), Some((a, b))) = (tick, view, xy, bits) {
            out.push((tick, view, x, y, a, b));
        }
    }
    out
}

pub const DEPTH_TOL_ABS: f64 = 2e-5;

pub fn depth_ulp(a: f32, b: f32) -> Option<u32> {
    if !a.is_finite() || !b.is_finite() || a < 0. || b < 0. {
        return None;
    }
    Some(a.to_bits().abs_diff(b.to_bits()))
}

// Frozen project gate: tests/pixels.rs:23-30. ULP is diagnostic only.
pub fn depth_ok(a: f32, b: f32) -> bool {
    a.is_finite()
        && b.is_finite()
        && (f64::from(a) - f64::from(b)).abs() <= DEPTH_TOL_ABS
}

/// 真值与候选的差异类别：`ok` / `depth` / `status` / `entity` / `voxel` / `face` / `material`。
pub fn diff_truth(p: &Pixel, c: &Cand) -> &'static str {
    if (p.status != 0) != c.hit {
        return "status";
    }
    if !c.hit {
        return "ok";
    }
    if p.entity != c.entity {
        return "entity";
    }
    if p.voxel != [c.voxel[0] as i16, c.voxel[1] as i16, c.voxel[2] as i16] {
        return "voxel";
    }
    if p.face != c.face {
        return "face";
    }
    if p.material != (c.symbol >> 5) as u8 || p.symbol != c.symbol {
        return "material";
    }
    if !depth_ok(p.d32, f32::from_bits(c.z_bits)) {
        return "depth";
    }
    "ok"
}

fn describe(p: &Pixel) -> String {
    if p.status == 0 {
        format!("miss t_m={:.6} flags={}", p.t_m, flag_string(p.flags))
    } else {
        format!(
            "e{} cell[{}, {}, {}] symbol{} face{} d32={:.9} ({:08x}) t_m={:.6} flags={}",
            p.entity,
            p.voxel[0],
            p.voxel[1],
            p.voxel[2],
            p.symbol,
            p.face,
            p.d32,
            p.d32.to_bits(),
            p.t_m,
            flag_string(p.flags)
        )
    }
}

fn describe_cand(c: &Cand) -> String {
    if !c.hit {
        return "miss".to_string();
    }
    format!(
        "e{} cell[{}, {}, {}] symbol{} face{} d32={:.9} ({:08x})",
        c.entity,
        c.voxel[0],
        c.voxel[1],
        c.voxel[2],
        c.symbol,
        c.face,
        f32::from_bits(c.z_bits),
        c.z_bits
    )
}

fn points(args: &[String]) -> Result<()> {
    let root = repo_root();
    let tape_path = opt(args, "--tape")
        .map(PathBuf::from)
        .unwrap_or_else(|| default_tape(&root));
    let tape = Tape::load(&tape_path)?;
    tape.validate()?;
    let diff_path = opt(args, "--diff").map(PathBuf::from).unwrap_or_else(|| {
        root.join("reports/mechanical-replay-20261210/pixel-diff/measured.out")
    });
    let text = fs::read_to_string(&diff_path)?;
    let located = parse_locate(&text);
    if located.len() != 5 {
        return Err(format!("五点 locate 应为5条，实际{}条", located.len()).into());
    }
    let bits = parse_pixel_bits(&text);
    let probe_dir = opt(args, "--probe").map(PathBuf::from);
    let out_path = opt(args, "--out")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("target/e1-truth/points.tsv"));
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut tsv = String::from("tick\tview\tx\ty\tvariant\ttruth\traw\ttight\traw_diff\ttight_diff\tprobe\tprobe_diff\n");
    let mut ticks: Vec<u32> = KNOWN.iter().map(|k| k.0).collect();
    ticks.sort_unstable();
    ticks.dedup();
    for tick in ticks {
        let frame = tape.frame(tick);
        let edited = !frame.writes.is_empty();
        let variants: &[bool] = if edited { &[false, true] } else { &[false] };
        for &old in variants {
            if old && !edited {
                continue;
            }
            let grids = grids_at(&tape, tick, !old);
            let entities = build_entities(&grids, &frame.poses)?;
            for &(t, v, x, y) in &KNOWN {
                if t != tick {
                    continue;
                }
                let view = &frame.views[v as usize];
                let basis = ViewBasis::new(view);
                let px = truth_pixel(&entities, &basis, view, x, y);
                // measured.out 是 new 的原盒/紧盒差异；不能把同帧 locate 的
                // box_only/mask_only 当作 old。旧版只保留 old/new 差异计数。
                let loc = (!old).then(|| located
                    .iter()
                    .find(|l| l.tick == t && l.view == v && l.x == x && l.y == y)).flatten();
                let variant = if old { "old" } else { "new" };
                println!("point i={t} view={v} xy={x},{y} variant={variant} revisions={:?}", frame.revisions);
                println!("  truth : {}", describe(&px));
                let (raw_diff, tight_diff, raw_s, tight_s) = match loc {
                    Some(l) => {
                        let b = bits
                            .iter()
                            .find(|(bt, bv, bx, by, _, _)| (*bt, *bv, *bx, *by) == (t, v, x, y));
                        if let Some((_, _, _, _, rb, tb)) = b {
                            if *rb != l.raw.z_bits || *tb != l.tight.z_bits {
                                println!("  WARN  pixel/locate D32 位型不一致 raw {rb:08x}/{:08x} tight {tb:08x}/{:08x}", l.raw.z_bits, l.tight.z_bits);
                            }
                        }
                        println!("  raw   : {}", describe_cand(&l.raw));
                        println!("  tight : {}", describe_cand(&l.tight));
                        (
                            diff_truth(&px, &l.raw),
                            diff_truth(&px, &l.tight),
                            describe_cand(&l.raw),
                            describe_cand(&l.tight),
                        )
                    }
                    None => {
                        println!("  WARN  measured.out 中没有该点的 locate 行");
                        ("n/a", "n/a", "n/a".to_string(), "n/a".to_string())
                    }
                };
                println!("  diff  : raw={raw_diff} tight={tight_diff}");
                let (probe_s, probe_diff) = match &probe_dir {
                    Some(dir) => {
                        let path = dir.join(format!("{}.bin", stem(tick, old, v)));
                        match Mtpxl::load(&path) {
                            Ok(m) => {
                                if m.tick != tick || m.view != v {
                                    return Err(format!("probe header mismatch: {path:?}").into());
                                }
                                let r = m.rec(y as usize * m.width as usize + x as usize);
                                let c = Cand {
                                    hit: r.status != 0,
                                    entity: r.entity,
                                    voxel: [i32::from(r.voxel[0]), i32::from(r.voxel[1]), i32::from(r.voxel[2])],
                                    symbol: r.symbol,
                                    face: r.face,
                                    z_bits: r.d32.to_bits(),
                                };
                                println!("  probe : {}", describe_cand(&c));
                                (describe_cand(&c), diff_truth(&px, &c))
                            }
                            Err(e) if !old && path.exists() => {
                                return Err(e);
                            }
                            Err(_) => {
                                println!("  probe : 未提供 {}", path.display());
                                ("n/a".to_string(), "n/a")
                            }
                        }
                    }
                    None => ("-".to_string(), "-"),
                };
                tsv.push_str(&format!(
                    "{t}\t{v}\t{x}\t{y}\t{variant}\t{}\t{raw_s}\t{tight_s}\t{raw_diff}\t{tight_diff}\t{probe_s}\t{probe_diff}\n",
                    describe(&px)
                ));
            }
        }
    }
    fs::write(&out_path, tsv)?;
    println!("wrote {}", out_path.display());
    Ok(())
}

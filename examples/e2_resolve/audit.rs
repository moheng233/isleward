//! GPU tuple checks, independent f64 imagery, deterministic rerender and slow sweep.
#[path = "r2/witness.rs"]
mod r2_witness_checks;
pub(crate) use r2_witness_checks::run as r2_witness;

use crate::{
    Camera, Expansion, Frame, OffscreenDevice, Renderer, Resident, Result, Snapshot, camera,
    discontinuity::{Plane, View},
    fixture, png, render, support, truth,
};
use bootstarp_render::scene::RigidPose;
use glam::{DVec3, IVec3};
use rayon::prelude::*;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io::{BufRead, BufReader, BufWriter, Write},
    path::Path,
    time::Instant,
};
use voxel::ModelVersion;
use voxel_render::{
    gpu::{
        e2_m1::StoreConfig,
        e2_resolve::{
            DrawList, EdgeTable, FrameImage, KIND_SLOPE, ORDINAL, Primitive, SKY, decode_map,
            normal_code, normal_from_code,
        },
    },
    scene::METERS_PER_VOXEL as M,
};

pub struct Scene<'a> {
    pub g: &'a OffscreenDevice,
    pub r: &'a Renderer,
    pub res: [&'a Resident; 2],
    pub snap: [&'a Snapshot; 2],
    pub edges: [&'a EdgeTable; 2],
    pub case: &'a fixture::Case,
}
impl Scene<'_> {
    fn frame(&self, c: Camera, e: Expansion, audit: bool) -> Result<Frame<'_>> {
        Ok(self
            .r
            .prepare(c, self.res, self.case.poses, self.edges, e, audit)?)
    }
    fn models(&self) -> [&ModelVersion; 2] {
        self.case.snapshots.each_ref().map(|a| a.as_ref())
    }
}
const CONFIG: [StoreConfig; 2] = [StoreConfig::ISLAND, StoreConfig::SHIP];

#[derive(Clone, Debug, Default)]
pub struct Check {
    pub hits: usize,
    pub entities: [usize; 2],
    pub slopes: usize,
    pub lookup: [usize; 3],
    pub zero: usize,
    pub missed: usize,
    pub invalid: usize,
    pub entity: usize,
    pub cell: usize,
    pub material: usize,
    pub normal: usize,
    pub symbol: usize,
    pub in_expanded_band: usize,
    pub tangent_near_integer: usize,
    pub outside_support: usize,
    pub support_reject: usize,
    pub support_max_px: f64,
    pub examples: Vec<String>,
}
impl Check {
    pub fn passes(&self) -> bool {
        self.bad() == 0
    }
    fn bad(&self) -> usize {
        self.zero
            + self.missed
            + self.invalid
            + self.entity
            + self.cell
            + self.material
            + self.normal
            + self.symbol
            + self.support_reject
    }
    fn join(mut self, r: Self) -> Self {
        self.hits += r.hits;
        for i in 0..2 {
            self.entities[i] += r.entities[i];
        }
        for i in 0..3 {
            self.lookup[i] += r.lookup[i];
        }
        self.slopes += r.slopes;
        self.zero += r.zero;
        self.missed += r.missed;
        self.invalid += r.invalid;
        self.entity += r.entity;
        self.cell += r.cell;
        self.material += r.material;
        self.normal += r.normal;
        self.symbol += r.symbol;
        self.in_expanded_band += r.in_expanded_band;
        self.tangent_near_integer += r.tangent_near_integer;
        self.outside_support += r.outside_support;
        self.support_reject += r.support_reject;
        self.support_max_px = self.support_max_px.max(r.support_max_px);
        self.examples.extend(
            r.examples
                .into_iter()
                .take(48_usize.saturating_sub(self.examples.len())),
        );
        self
    }
}

fn pixel(i: usize, c: Camera) -> (u32, u32) {
    (i as u32 % c.width, i as u32 / c.width)
}
pub(super) fn source(p: Primitive, o: DVec3, d: DVec3) -> Option<(IVec3, bool, bool, DVec3, f64)> {
    if p.slope {
        let [a, b, c] = p.triangle()?;
        let n = (b - a).cross(c - a).as_dvec3();
        let t = n.dot(a.as_dvec3() - o) / n.dot(d);
        return Some((p.source(), false, false, o + d * t, t));
    }
    // Independent of D32 and WGSL round(): use the unexpanded packed quad's
    // integer plane and an f64 camera ray. At exact ties floor is half-open.
    let q = p.quad()?;
    let [a, u, v] = q.axes();
    let face = q.source[a] + (q.dir & 1) as i32;
    let t = (f64::from(face) - o[a]) / d[a];
    let at = o + d * t;
    if !at.is_finite() {
        return None;
    }
    let mut cell = q.source;
    let uv = [(u, q.width), (v, q.height)];
    let expanded = uv
        .iter()
        .any(|&(k, n)| at[k] < f64::from(q.source[k]) || at[k] > f64::from(q.source[k] + n));
    let near = uv.iter().any(|&(k, n)| {
        let b = at[k].round();
        b > f64::from(q.source[k]) && b < f64::from(q.source[k] + n) && (at[k] - b).abs() <= 1.0e-4
    });
    for (k, n) in uv {
        cell[k] = (at[k].floor() as i32).clamp(q.source[k], q.source[k] + n - 1);
    }
    Some((cell, expanded, near, at, t))
}

pub fn pixel_check(
    c: Camera,
    poses: &[RigidPose; 2],
    models: [&ModelVersion; 2],
    primitives: &[Primitive],
    gpu: &FrameImage,
    skirts: Option<(Expansion, [&EdgeTable; 2])>,
) -> Result<Check> {
    let points = gpu
        .source
        .as_ref()
        .ok_or("audit source attachment absent")?;
    let eye = poses.map(|p| p.inverse_point(c.eye) / M);
    let inverse = poses.map(|p| p.rotation().conjugate());
    // Keep wgpu handles out of the parallel f64 scan. The uploaded byte is
    // extracted once per primitive, not by every pixel which approaches an edge.
    let edge_flags = skirts.and_then(|(variant, tables)| {
        if variant == Expansion::Off {
            return None;
        }
        Some(
            primitives
                .iter()
                .map(|p| {
                    let pair = tables[p.entity as usize].flags_at(p.address);
                    if variant == Expansion::A {
                        pair & 15
                    } else {
                        pair >> 4
                    }
                })
                .collect::<Vec<_>>(),
        )
    });
    let stat=(0..gpu.vis.len()).into_par_iter().fold(Check::default,|mut a,i|{
        let id=gpu.vis[i];let out=gpu.resolved[i];let (x,y)=pixel(i,c);
        if id==SKY {if out!=SKY || gpu.depth[i]!=0 || points[i]!=[0;4]{a.missed+=1;}return a;}
        a.hits+=1;
        let Some(&p)=primitives.get((id&ORDINAL) as usize)else{a.invalid+=1;return a;};
        let e=p.entity as usize; a.entities[e]+=1; a.slopes+=usize::from(p.slope);
        let z=f32::from_bits(gpu.depth[i]);
        if (id&KIND_SLOPE!=0)!=p.slope || !(z>0.0 && z<=1.0) || out>>17!=0 {a.invalid+=1;}
        let Some((cell,expanded,near,at,t))=source(p,eye[e],inverse[e]*c.ray(x,y)/M)else{a.invalid+=1;return a;};
        let gap=support::gap(c,poses[e],p,at,t,[x,y],||edge_flags.as_ref().map_or(0,|flags|flags[(id&ORDINAL)as usize]));
        a.outside_support+=usize::from(gap>0.0);
        let remote=gap>support::MAX_RASTER_GAP_PX;
        a.support_reject+=usize::from(remote);
        a.support_max_px=a.support_max_px.max(gap);
        a.in_expanded_band+=usize::from(expanded);a.tangent_near_integer+=usize::from(near);
        let own=models[e].symbol_at(cell);
        let [gx,gy,gz,packed]=points[i];let actual=IVec3::new(gx,gy,gz);let raw=packed as u16;
        if let Some(t)=a.lookup.get_mut((packed as u32>>16) as usize){*t+=1;}else{a.invalid+=1;}
        let ty=(out&255) as u8;
        let zero=ty==0;let wrong_e=out>>16&1!=p.entity;let wrong_cell=cell!=actual;
        let mat=ty!=own.material();let norm=p.normal().map(normal_code)!=Some((out>>8)as u8);let sym=own.0!=raw;
        a.zero+=usize::from(zero);a.entity+=usize::from(wrong_e);a.cell+=usize::from(wrong_cell);a.material+=usize::from(mat);a.normal+=usize::from(norm);a.symbol+=usize::from(sym);
        if (wrong_e||wrong_cell||mat||norm||sym||zero||remote) && a.examples.len()<48 {
            a.examples.push(format!("pixel={x},{y} entity={e} vis={id:08x} d32={z:.9} out={out:08x} packed={:08x} solve={at:?} f64src={cell:?}/{} gpu={actual:?}/{raw} near_integer={near} micro_band={expanded} support_gap_px={gap:.9}",p.word,own.0));
        }
        a
    }).reduce(Check::default,Check::join);
    Ok(stat)
}

fn full_truth(c: Camera, t: &truth::Scene<'_>) -> Vec<Option<truth::Hit>> {
    let [r, u, f] = c.basis();
    let [a, b] = c.inv_focal();
    let dx = (0..c.width)
        .map(|x| r * ((2.0 * (f64::from(x) + 0.5) / f64::from(c.width) - 1.0) * a))
        .collect::<Vec<_>>();
    let dy = (0..c.height)
        .map(|y| u * ((1.0 - 2.0 * (f64::from(y) + 0.5) / f64::from(c.height)) * b))
        .collect::<Vec<_>>();
    (0..(c.width * c.height) as usize)
        .into_par_iter()
        .map(|i| {
            let (x, y) = pixel(i, c);
            t.trace(c.eye, f + dx[x as usize] + dy[y as usize], c.near, c.far)
        })
        .collect()
}

fn contour(c: Camera, reference: &[Option<truth::Hit>]) -> Vec<u8> {
    let (w, h) = (c.width as usize, c.height as usize);
    let edge = |a: Option<truth::Hit>, b: Option<truth::Hit>| match (a, b) {
        (Some(a), Some(b)) => {
            (a.meters - b.meters).abs() > (0.5 * M).max(a.meters.min(b.meters) * 0.015)
        }
        (None, None) => false,
        _ => true,
    };
    let mut seeds = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if x + 1 < w && edge(reference[i], reference[i + 1]) {
                seeds[i] = true;
                seeds[i + 1] = true;
            }
            if y + 1 < h && edge(reference[i], reference[i + w]) {
                seeds[i] = true;
                seeds[i + w] = true;
            }
        }
    }
    let mut out = vec![0; w * h];
    for (i, s) in seeds.into_iter().enumerate() {
        if !s {
            continue;
        }
        let x = i % w;
        let y = i / w;
        for b in y.saturating_sub(1)..=(y + 1).min(h - 1) {
            out[b * w + x.saturating_sub(1)..=b * w + (x + 1).min(w - 1)].fill(255);
        }
    }
    out
}

const BACK: [u8; 3] = [28, 42, 65];
fn base(id: u8) -> [f64; 3] {
    match id {
        0 => [0.98, 0.01, 0.85],
        1 => [0.25, 0.34, 0.43],
        2 => [0.30, 0.23, 0.20],
        3 => [0.45, 0.64, 0.73],
        4 => [0.94, 0.57, 0.15],
        5 => [0.40, 0.75, 0.82],
        20 => [0.32, 0.19, 0.14],
        21 => [0.48, 0.43, 0.37],
        22 => [0.15, 0.46, 0.18],
        23 => [0.34, 0.38, 0.46],
        28 => [0.93, 0.87, 0.5],
        29 => [0.70, 0.23, 0.17],
        id => [
            0.33 + f64::from(id % 3) * 0.11,
            0.38 + f64::from(id % 7) * 0.06,
            0.24 + f64::from(id % 5) * 0.08,
        ],
    }
}
fn srgb(x: f64) -> u8 {
    let x = x.clamp(0.0, 1.0);
    ((if x <= 0.0031308 {
        12.92 * x
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }) * 255.0)
        .round() as u8
}
fn lut(poses: [RigidPose; 2]) -> Vec<[u8; 3]> {
    let sun = DVec3::new(-0.43, -0.64, 0.72).normalize();
    (0..2 * 256 * 33)
        .map(|id| {
            let e = id / (256 * 33);
            let m = (id / 33 % 256) as u8;
            let n = normal_from_code((id % 33) as u8);
            let lit = 0.48
                + 0.52
                    * (poses[e].rotation() * n.as_dvec3().normalize_or_zero())
                        .dot(sun)
                        .max(0.0);
            base(m).map(|x| srgb(lit * x))
        })
        .collect()
}
fn idx(e: u32, m: u8, n: u8) -> usize {
    ((e as usize * 256 + usize::from(m)) * 33) + usize::from(n.min(32))
}
fn ref_color(t: &[Option<truth::Hit>], colors: &[[u8; 3]]) -> Vec<u8> {
    t.iter()
        .flat_map(|r| match r {
            None => BACK,
            Some(r) => {
                colors[idx(
                    r.entity,
                    r.material,
                    normal_code(IVec3::from_array(r.normal).signum()),
                )]
            }
        })
        .collect()
}
fn gpu_color(t: &[u32], colors: &[[u8; 3]]) -> Vec<u8> {
    t.iter()
        .flat_map(|&r| {
            if r == SKY {
                BACK
            } else {
                colors[idx(r >> 16 & 1, r as u8, (r >> 8) as u8)]
            }
        })
        .collect()
}

#[derive(Default, Debug)]
struct Compare {
    reference_hit: [usize; 2],
    hole: [usize; 2],
    extra: [usize; 2],
    voxel: [usize; 2],
    material: [usize; 2],
    owners: [usize; 2],
    normals: [usize; 2],
    near_diff: [usize; 2],
    far_diff: [usize; 2],
    raw_d32_nearer: [usize; 2],
    raw_d32_farther: [usize; 2],
    raw_d32_vs_own_max_m: f64,
    sampled: [usize; 2],
    same_plane: usize,
    narrow_contour: usize,
    defects: [usize; 2], // hole/farther, extra/nearer
}
impl Compare {
    fn outside(&self) -> usize {
        self.hole[0] + self.extra[0] + self.near_diff[0] + self.far_diff[0]
    }

    fn rejected(&self) -> usize {
        self.defects.iter().sum()
    }
}
const GEOMETRY_CSV: &str = "frame,x,y,reason,class,original_band,truth_entity,truth_meters,candidate_meters,delta_m,same_world_plane,same_entity_voxel_face,witness_dx,witness_dy,witness_lo_px,witness_hi_px,witness_depth_jump_m,v,d32,out,truth_node16,truth_voxel,truth_normal,truth_mat,candidate_entity,candidate_node16,candidate_voxel,candidate_normal,candidate_mat";
fn compare(
    c: Camera,
    g: &FrameImage,
    reference: &[Option<truth::Hit>],
    mask: &[u8],
    poses: &[RigidPose; 2],
    primitives: &[Primitive],
    oracle: &truth::Scene<'_>,
    frame: usize,
    log: &mut impl Write,
) -> Result<Compare> {
    let mut a = Compare::default();
    let mut printed = 0;
    let src = g.source.as_ref().unwrap();
    let eye = poses.map(|p| p.inverse_point(c.eye) / M);
    let inverse = poses.map(|p| p.rotation().conjugate());
    let view = View { poses, c, oracle };
    for (i, &r) in reference.iter().enumerate() {
        let d = usize::from(mask[i] != 0);
        let exists = g.vis[i] != SKY;
        let mut why = "";
        let mut candidate_z = None;
        let mut same_voxel_face = false;
        match (r, exists) {
            (Some(r), false) => {
                a.reference_hit[r.entity as usize] += 1;
                a.hole[d] += 1;
                why = "hole";
            }
            (None, true) => {
                a.extra[d] += 1;
                why = "extra";
            }
            (Some(r), true) => {
                a.reference_hit[r.entity as usize] += 1;
                a.sampled[d] += 1;
                let t = c.meters(f64::from(f32::from_bits(g.depth[i])));
                // Ordered depth differences larger than one 1e-3-cell expansion
                // plus 1 ppm project/reconstruction rounding.
                let epsilon = 0.001 * M + 1e-6 * r.meters;
                a.raw_d32_nearer[d] += usize::from(t < r.meters - epsilon);
                a.raw_d32_farther[d] += usize::from(t > r.meters + epsilon);
                let prim = primitives[(g.vis[i] & ORDINAL) as usize];
                let e = prim.entity as usize;
                let (x, y) = pixel(i, c);
                let (_, _, _, _, plane_t) = source(prim, eye[e], inverse[e] * c.ray(x, y) / M)
                    .ok_or("cannot intersect visible source plane")?;
                candidate_z = Some(plane_t);
                a.raw_d32_vs_own_max_m = a.raw_d32_vs_own_max_m.max((plane_t - t).abs());
                if plane_t < r.meters - epsilon {
                    a.near_diff[d] += 1;
                    why = "candidate_nearer";
                }
                if plane_t > r.meters + epsilon {
                    a.far_diff[d] += 1;
                    why = "candidate_farther";
                }
                let out = g.resolved[i];
                let p = IVec3::new(src[i][0], src[i][1], src[i][2]);
                same_voxel_face = (out >> 16 & 1) == r.entity
                    && p == r.voxel
                    && (out >> 8) as u8 == normal_code(IVec3::from_array(r.normal).signum());
                a.owners[d] += usize::from((out >> 16 & 1) != r.entity);
                a.voxel[d] += usize::from(p != r.voxel);
                a.material[d] += usize::from(out as u8 != r.material);
                a.normals[d] += usize::from(
                    (out >> 8) as u8 != normal_code(IVec3::from_array(r.normal).signum()),
                );
            }
            (None, false) => {}
        }
        if !why.is_empty() {
            let (x, y) = pixel(i, c);
            let ray = c.ray(x, y);
            let candidate = if exists {
                Plane::candidate(primitives[(g.vis[i] & ORDINAL) as usize], poses)
            } else {
                None
            };
            let ref_plane = r.map(|r| Plane::reference(r, poses, c, ray));
            let same = match (ref_plane, candidate) {
                (Some(p), Some(q)) => p.same(q),
                _ => false,
            };
            let mut witness = None;
            let class = if d != 0 {
                "original_contour"
            } else if same {
                a.same_plane += 1;
                "same_plane"
            } else if let Some(w) = view.witness([x, y], ref_plane, candidate) {
                a.narrow_contour += 1;
                witness = Some(w);
                "narrow_contour"
            } else {
                a.defects[usize::from(matches!(why, "extra" | "candidate_nearer"))] += 1;
                "hard_defect"
            };
            if d != 0 && printed >= 4096 {
                continue;
            }
            let (ref_e, meters) = r.map_or((-1, 0.), |r| (r.entity as i32, r.meters));
            let candidate_z = candidate_z.or_else(|| candidate.map(|p| p.distance(c, ray)));
            let fmt = |v: Option<f64>| v.map_or_else(String::new, |x| format!("{x:.12}"));
            let w = witness.map_or_else(
                || ",,,,".into(),
                |w| {
                    format!(
                        "{},{},{:.9},{:.9},{}",
                        w.direction[0],
                        w.direction[1],
                        w.bracket[0],
                        w.bracket[1],
                        fmt(w.jump_m)
                    )
                },
            );
            let xyz = |x: IVec3| format!("{}:{}:{}", x.x, x.y, x.z);
            let refs = r.map_or_else(
                || ",,,".into(),
                |h| {
                    format!(
                        "{},{},{},{}",
                        xyz(h.voxel >> 4_i32),
                        xyz(h.voxel),
                        xyz(IVec3::from_array(h.normal)),
                        h.material
                    )
                },
            );
            let cands = if exists {
                let p = primitives[(g.vis[i] & ORDINAL) as usize];
                let q = src[i];
                format!(
                    "{},{},{},{},{}",
                    p.entity,
                    xyz(p.node_cell >> 4_i32),
                    xyz(IVec3::new(q[0], q[1], q[2])),
                    p.normal().map_or_else(String::new, xyz),
                    g.resolved[i] as u8
                )
            } else {
                ",,,,".into()
            };
            writeln!(
                log,
                "{frame},{x},{y},{why},{class},{d},{ref_e},{},{},{},{same},{same_voxel_face},{w},{:08x},{:08x},{:08x},{refs},{cands}",
                fmt(r.map(|_| meters)),
                fmt(candidate_z),
                fmt(candidate_z.filter(|_| r.is_some()).map(|z| z - meters)),
                g.vis[i],
                g.depth[i],
                g.resolved[i]
            )?;
            printed += d;
        }
    }
    Ok(a)
}

#[derive(Default, Debug)]
struct Pinhole {
    all: usize,
    truth_background: usize,
    truth_contour: usize,
    truth_interior: usize,
}
fn pinholes(
    c: Camera,
    g: &FrameImage,
    t: &truth::Scene<'_>,
    reference: Option<&[Option<truth::Hit>]>,
    mask: Option<&[u8]>,
    frame: usize,
    out: &mut impl Write,
) -> Result<Pinhole> {
    let w = c.width as usize;
    let h = c.height as usize;
    let mut a = Pinhole::default();
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let i = y * w + x;
            if g.vis[i] != SKY {
                continue;
            }
            let four = [i - 1, i + 1, i - w, i + w];
            if !four.iter().all(|&j| {
                g.vis[j] != SKY && (g.resolved[j] >> 16 & 1) == (g.resolved[four[0]] >> 16 & 1)
            }) {
                continue;
            }
            a.all += 1;
            let ray_hit = |j: usize| {
                let (x, y) = pixel(j, c);
                t.trace(c.eye, c.ray(x, y), c.near, c.far)
            };
            let own = if let Some(r) = reference {
                r[i]
            } else {
                ray_hit(i)
            };
            let inference_band = || {
                let own = own.unwrap();
                // Equivalent local radius around a candidate pinhole for slow
                // frames, without deriving any reference value from the GPU.
                (y - 2..=y + 2).any(|yy| {
                    (x - 2..=x + 2).any(|xx| {
                        if yy >= h || xx >= w {
                            return false;
                        }
                        ray_hit(yy * w + xx).is_none_or(|q| {
                            (q.meters - own.meters).abs()
                                > (0.5 * M).max(own.meters.min(q.meters) * 0.015)
                        })
                    })
                })
            };
            let why = if own.is_none() {
                a.truth_background += 1;
                "truth_bg"
            } else if mask.map_or_else(
                || {
                    if x >= 2 && y >= 2 {
                        inference_band()
                    } else {
                        true
                    }
                },
                |m| m[i] != 0,
            ) {
                a.truth_contour += 1;
                "contour"
            } else {
                a.truth_interior += 1;
                "interior"
            };
            writeln!(
                out,
                "{frame},{x},{y},{why},{},{}",
                g.resolved[four[0]] >> 16 & 1,
                own.map_or(-1, |r| r.entity as i32)
            )?;
        }
    }
    Ok(a)
}

pub(super) fn hash(xs: impl IntoIterator<Item = u32>) -> u64 {
    xs.into_iter()
        .flat_map(|s| s.to_le_bytes())
        .fold(0xcbf29ce484222325, |a, b| {
            (a ^ u64::from(b)).wrapping_mul(0x100000001b3)
        })
}
pub(super) fn fimg(g: &FrameImage) -> u64 {
    hash(g.vis.iter().chain(&g.depth).chain(&g.resolved).copied())
}

pub(super) fn write_resolved_png(path: &Path, poses: [RigidPose; 2], g: &FrameImage) -> Result<()> {
    png::write(
        path,
        g.width,
        g.height,
        3,
        &gpu_color(&g.resolved, &lut(poses)),
    )
}

fn needle_details(
    c: Camera,
    s: &Scene<'_>,
    image: &FrameImage,
    p: &[Primitive],
    t: &truth::Scene<'_>,
    out: &mut impl Write,
) -> Result<()> {
    let w = c.width as usize;
    let edge = |q: Primitive| s.edges[q.entity as usize].flags_at(q.address);
    let xyz = |q: Primitive| {
        q.quad()
            .map(|x| x.corners().to_vec())
            .or_else(|| q.triangle().map(|x| x.to_vec()))
            .unwrap_or_default()
    };
    for i in w..image.vis.len() - w {
        let (x, y) = pixel(i, c);
        if x == 0 || x == c.width - 1 || image.vis[i] != SKY {
            continue;
        }
        let four = [i - 1, i + 1, i - w, i + w];
        if !four.iter().all(|&i| {
            image.vis[i] != SKY && image.resolved[i] >> 16 & 1 == image.resolved[four[0]] >> 16 & 1
        }) {
            continue;
        }
        let ray = c.ray(x, y);
        let trace = t.trace_detailed(c.eye, ray, c.near, c.far);
        writeln!(out, "pixel {x},{y}: {trace:?}")?;
        if let Some(h) = trace.hit {
            let candidates = p.iter().enumerate().filter(|(_, q)| {
                q.entity == h.entity
                    && q.normal() == Some(IVec3::from_array(h.normal).signum())
                    && q.node_cell == (h.voxel >> 4_i32) * 16
            });
            let e = h.entity as usize;
            let pose = s.case.poses[e];
            let eye = pose.inverse_point(c.eye) / M;
            let dir = pose.rotation().conjugate() * ray / M;
            for (i, &q) in candidates {
                if let Some((src, expanded, _, r, _)) = source(q, eye, dir)
                    && src == h.voxel
                {
                    let packed_corners = xyz(q);
                    writeln!(
                        out,
                        "  owner ordinal={i} {q:?} chunk={:?} face={:?} flags={:02x} exact_ray={r:?} expanded_side={expanded} closest_corner_vox={:.9} closest_corner_px={:.9} corners={packed_corners:?}",
                        q.source() >> 3_i32,
                        q.normal(),
                        edge(q),
                        packed_corners
                            .iter()
                            .map(|v| (v.as_dvec3() - r).length())
                            .fold(f64::INFINITY, f64::min),
                        packed_corners
                            .iter()
                            .filter_map(|v| c.project(pose.transform_point(v.as_dvec3() * M)))
                            .map(|(u, v, _)| (u - f64::from(x)).hypot(v - f64::from(y)))
                            .fold(f64::INFINITY, f64::min)
                    )?;
                }
            }
        }
        for (name, ix) in ["left", "right", "above", "below"].into_iter().zip(four) {
            let q = p[(image.vis[ix] & ORDINAL) as usize];
            writeln!(
                out,
                "  {name} id={:08x} {q:?} chunk={:?} face={:?} flags={:02x} corners={:?}",
                image.vis[ix],
                q.source() >> 3_i32,
                q.normal(),
                edge(q),
                xyz(q)
            )?;
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum AuditRaster<'a> {
    Base(Expansion),
    Demand(&'a crate::r2::GpuCase<'a>),
    MaterialSummary(&'a Scene<'a>),
    R6(&'a crate::r6::AuditCase<'a>),
}

impl AuditRaster<'_> {
    fn label(self) -> &'static str {
        match self {
            Self::Base(Expansion::Off) => "Off",
            Self::Base(Expansion::A) => "A",
            Self::Base(Expansion::B) => "B",
            Self::Demand(_) => "R2",
            Self::MaterialSummary(_) => "R4",
            Self::R6(_) => "B",
        }
    }

    fn support(self) -> Expansion {
        match self {
            Self::Base(v) => v,
            Self::Demand(_) => Expansion::Off, // Exact perimeter, no skirt tolerance.
            Self::MaterialSummary(_) | Self::R6(_) => Expansion::B,
        }
    }

    fn gated(self) -> bool {
        !matches!(self, Self::Base(Expansion::Off))
    }

    fn capture_static(self, s: &Scene<'_>, c: Camera) -> Result<StaticCapture> {
        match self {
            Self::Base(variant) => {
                let f = s.frame(c, variant, true)?;
                render(s.g, &f)?;
                let list = f.draw_list(&s.g.queue)?;
                let image = f.read(&s.g.queue)?;
                let primitives = decode_map(CONFIG, s.snap, &list.header, &list.entries)?;
                let mut diffs = 0;
                for _ in 1..3 {
                    render(s.g, &f)?;
                    diffs += usize::from(
                        list != f.draw_list(&s.g.queue)? || image != f.read(&s.g.queue)?,
                    );
                }
                let production = s.frame(c, variant, false)?;
                render(s.g, &production)?;
                let prod = production.read(&s.g.queue)?;
                let prod_diff = usize::from(
                    list != production.draw_list(&s.g.queue)?
                        || image.vis != prod.vis
                        || image.depth != prod.depth
                        || image.resolved != prod.resolved,
                );
                let vertices = list.header[0] as usize * list.header[1] as usize
                    + list.header[4] as usize * list.header[5] as usize;
                Ok(StaticCapture {
                    list,
                    image,
                    primitives,
                    diffs,
                    prod_diff,
                    vertices,
                })
            }
            Self::Demand(candidate) => {
                let first = candidate.capture(s, c, true)?;
                let mut diffs = 0;
                for _ in 1..3 {
                    let next = candidate.capture(s, c, true)?;
                    diffs += usize::from(
                        first.list != next.list
                            || first.image != next.image
                            || first.stream != next.stream,
                    );
                }
                let prod = candidate.capture(s, c, false)?;
                let prod_diff = usize::from(
                    first.list != prod.list
                        || first.image.vis != prod.image.vis
                        || first.image.depth != prod.image.depth
                        || first.image.resolved != prod.image.resolved
                        || first.stream != prod.stream,
                );
                Ok(StaticCapture {
                    list: first.list,
                    image: first.image,
                    primitives: first.primitives,
                    diffs,
                    prod_diff,
                    vertices: first.stream.vertices_verified as usize,
                })
            }
            Self::MaterialSummary(_) => Err("R4 audit requires a paired capture directory".into()),
            Self::R6(control) => {
                let f = control.paired_frame(s, c, None)?;
                let vertices = f.list.header[0] as usize * f.list.header[1] as usize
                    + f.list.header[4] as usize * f.list.header[5] as usize;
                Ok(StaticCapture {
                    list: f.list,
                    image: f.image,
                    primitives: f.primitives,
                    diffs: 0,
                    prod_diff: 0,
                    vertices,
                })
            }
        }
    }

    fn capture_slow(
        self,
        s: &Scene<'_>,
        c: Camera,
    ) -> Result<(DrawList, FrameImage, Vec<Primitive>)> {
        match self {
            Self::Base(v) => {
                let f = s.frame(c, v, true)?;
                render(s.g, &f)?;
                let image = f.read(&s.g.queue)?;
                let list = f.draw_list(&s.g.queue)?;
                let primitives = decode_map(CONFIG, s.snap, &list.header, &list.entries)?;
                Ok((list, image, primitives))
            }
            Self::Demand(candidate) => {
                let frame = candidate.capture(s, c, true)?;
                Ok((frame.list, frame.image, frame.primitives))
            }
            Self::MaterialSummary(_) => Err("R4 audit requires an explicit sweep frame".into()),
            Self::R6(_) => Err("R6 audit requires an explicit sweep frame".into()),
        }
    }
}

/// R4 must match all three arms, then it enters the identical original B f64,
/// pinhole and temporal gate. Historical coverage failures are not waived.
pub(crate) fn r4_case(
    raw: &Scene<'_>,
    packed: &Scene<'_>,
    out: &Path,
    slow: bool,
) -> Result<usize> {
    let variants = [AuditRaster::MaterialSummary(raw)];
    let [hard] = if slow {
        slow_cases(packed, out, variants)?
    } else {
        static_cases(packed, out, variants)?
    };
    Ok(hard)
}

pub(crate) fn r6_case(
    raw: &Scene<'_>,
    control: &crate::r6::AuditCase<'_>,
    out: &Path,
    slow: bool,
) -> Result<usize> {
    let variants = [AuditRaster::R6(control)];
    let [hard] = if slow {
        slow_cases(raw, out, variants)?
    } else {
        static_cases(raw, out, variants)?
    };
    Ok(hard)
}

struct StaticCapture {
    list: DrawList,
    image: FrameImage,
    primitives: Vec<Primitive>,
    diffs: usize,
    prod_diff: usize,
    vertices: usize,
}

pub fn static_case(s: &Scene<'_>, out: &Path) -> Result<[usize; 2]> {
    let [_, a, b] = static_cases(
        s,
        out,
        [Expansion::Off, Expansion::A, Expansion::B].map(AuditRaster::Base),
    )?;
    Ok([a, b])
}

pub(crate) fn r2_case(
    s: &Scene<'_>,
    out: &Path,
    candidate: &crate::r2::GpuCase<'_>,
    slow: bool,
) -> Result<[usize; 2]> {
    let variants = [
        AuditRaster::Base(Expansion::B),
        AuditRaster::Demand(candidate),
    ];
    if slow {
        slow_cases(s, out, variants)
    } else {
        static_cases(s, out, variants)
    }
}

#[derive(Debug)]
struct GeometryMark {
    reason: String,
    class: String,
}

/// Consume the output of the unmodified f64 classifier, not a replacement
/// tolerance. Only the first frame provides anchors for the paired reports.
fn first_frame_marks(path: &Path, c: Camera) -> Result<BTreeMap<[u32; 2], GeometryMark>> {
    let mut rows = BufReader::new(File::open(path)?).lines();
    if rows.next().transpose()?.as_deref() != Some(GEOMETRY_CSV) {
        return Err(format!("unexpected f64 diagnostic schema in {}", path.display()).into());
    }
    let mut marks = BTreeMap::new();
    for row in rows {
        let row = row?;
        let mut fields = row.split(',');
        if fields
            .next()
            .ok_or("missing f64 diagnostic frame")?
            .parse::<usize>()?
            != 0
        {
            break; // The producer writes all frames in sweep order.
        }
        let x = fields
            .next()
            .ok_or("missing f64 diagnostic x")?
            .parse::<u32>()?;
        let y = fields
            .next()
            .ok_or("missing f64 diagnostic y")?
            .parse::<u32>()?;
        let reason = fields
            .next()
            .ok_or("missing f64 diagnostic reason")?
            .to_owned();
        let class = fields
            .next()
            .ok_or("missing f64 diagnostic class")?
            .to_owned();
        if x >= c.width
            || y >= c.height
            || marks
                .insert([x, y], GeometryMark { reason, class })
                .is_some()
        {
            return Err(format!("duplicate or invalid f64 diagnostic pixel ({x},{y})").into());
        }
    }
    Ok(marks)
}

fn original_b_defects(
    d: &Path,
    c: Camera,
    truth: &[Option<truth::Hit>],
    image: &FrameImage,
) -> Result<()> {
    let control = first_frame_marks(&d.join("B-f64.csv"), c)?;
    let candidate = first_frame_marks(&d.join("R2-f64.csv"), c)?;
    let mut csv = BufWriter::new(File::create(d.join("R2-from-B-defects.csv"))?);
    writeln!(
        csv,
        "x,y,b_reason,r2_reason,r2_class,ref_entity,ref_voxel,ref_material,r2_v,r2_depth,r2_resolved,r2_source_xyz"
    )?;
    for ([x, y], b) in control
        .into_iter()
        .filter(|(_, mark)| mark.class == "hard_defect")
    {
        let (reason, class) = candidate
            .get(&[x, y])
            .map_or(("", "within_existing_gate"), |m| {
                (m.reason.as_str(), m.class.as_str())
            });
        let i = (y * c.width + x) as usize;
        let reference = truth[i].map_or_else(
            || ",,".to_owned(),
            |h| {
                format!(
                    "{},{}:{}:{},{}",
                    h.entity, h.voxel.x, h.voxel.y, h.voxel.z, h.material
                )
            },
        );
        let q = image
            .source
            .as_ref()
            .ok_or("missing R2 source diagnostic")?[i];
        writeln!(
            csv,
            "{x},{y},{},{reason},{class},{reference},{:08x},{:08x},{:08x},{}:{}:{}",
            b.reason, image.vis[i], image.depth[i], image.resolved[i], q[0], q[1], q[2]
        )?;
    }
    csv.flush()?;
    Ok(())
}

fn static_cases<const N: usize>(
    s: &Scene<'_>,
    out: &Path,
    variants: [AuditRaster<'_>; N],
) -> Result<[usize; N]> {
    let c = camera(s.case.camera);
    let oracle = truth::Scene::new(s.models(), &s.case.poses);
    let start = Instant::now();
    let truth = full_truth(c, &oracle);
    let mask = contour(c, &truth);
    let d = out.join(s.case.id);
    std::fs::create_dir_all(&d)?;
    let colors = lut(s.case.poses);
    png::write(
        &d.join("reference.png"),
        c.width,
        c.height,
        3,
        &ref_color(&truth, &colors),
    )?;
    png::write(&d.join("contour_mask.png"), c.width, c.height, 1, &mask)?;
    println!(
        "reference case={} hits={} band={} wall={:?}",
        s.case.id,
        truth.iter().filter(|r| r.is_some()).count(),
        mask.iter().filter(|&&b| b != 0).count(),
        start.elapsed()
    );
    let mut hard = [0; N];
    let record_control = variants.iter().any(|v| matches!(v, AuditRaster::Demand(_)));
    let mut control = None;
    for (variant, failures) in variants.into_iter().zip(hard.iter_mut()) {
        let label = variant.label();
        let StaticCapture {
            list,
            image,
            primitives: p,
            diffs,
            prod_diff,
            vertices,
        } = if let AuditRaster::MaterialSummary(raw) = variant {
            use crate::r4::frozen::{FrozenFrame, PairedFrame, paired_frame};
            let PairedFrame {
                list,
                image,
                primitives,
            } = paired_frame(raw, s, c, FrozenFrame::Static(&d))?;
            let vertices = list.header[0] as usize * list.header[1] as usize
                + list.header[4] as usize * list.header[5] as usize;
            // paired_frame rejects any 3-frame/production difference.
            StaticCapture {
                list,
                image,
                primitives,
                diffs: 0,
                prod_diff: 0,
                vertices,
            }
        } else {
            variant.capture_static(s, c)?
        };
        if matches!(variant, AuditRaster::Demand(_)) && control.as_ref() != Some(&list) {
            return Err("R2 changed the original B static frame directory".into());
        }
        let ck = pixel_check(
            c,
            &s.case.poses,
            s.models(),
            &p,
            &image,
            Some((variant.support(), s.edges)),
        )?;
        let mut own = BufWriter::new(File::create(d.join(format!("{label}-tuple.txt")))?);
        for m in &ck.examples {
            writeln!(own, "{m}")?;
        }
        if matches!(
            variant,
            AuditRaster::MaterialSummary(_) | AuditRaster::R6(_)
        ) {
            own.flush()?;
            crate::r4::golden::check(s.case.id, c, s.case.poses, &p, &image, &ck, ck.bad())?;
        }
        let mut out = BufWriter::new(File::create(d.join(format!("{label}-f64.csv")))?);
        writeln!(out, "{GEOMETRY_CSV}")?;
        let diff = compare(
            c,
            &image,
            &truth,
            &mask,
            &s.case.poses,
            &p,
            &oracle,
            0,
            &mut out,
        )?;
        if matches!(variant, AuditRaster::Demand(_)) {
            out.flush()?;
            original_b_defects(&d, c, &truth, &image)?;
        }
        let mut pins = BufWriter::new(File::create(d.join(format!("{label}-pinholes.csv")))?);
        writeln!(pins, "frame,x,y,kind,neighbors_entity,truth_entity")?;
        let holes = pinholes(c, &image, &oracle, Some(&truth), Some(&mask), 0, &mut pins)?;
        let mut needle = BufWriter::new(File::create(d.join(format!("{label}-pin-detail.txt")))?);
        if matches!(variant, AuditRaster::Demand(_)) {
            writeln!(
                needle,
                "flags below are from the old A/B edge table for attribution only; R2 does not expand edges"
            )?;
        }
        needle_details(c, s, &image, &p, &oracle, &mut needle)?;
        png::write(
            &d.join(format!("{label}.png")),
            c.width,
            c.height,
            3,
            &gpu_color(&image.resolved, &colors),
        )?;
        if let Some(edit) = &s.case.edit {
            let i = (1015 * c.width + 964) as usize;
            let src = image.source.as_ref().unwrap()[i];
            let want = if edit.before {
                [-115, -16, 30, 161]
            } else {
                [-115, -16, 29, 97]
            };
            let actual = [src[0], src[1], src[2], src[3] & 65535];
            let exact = actual == want;
            println!(
                "edit probe case={} variant={label} pixel=964,1015 expected={want:?} actual={actual:?} exact={exact}",
                s.case.id
            );
            if !exact && matches!(variant, AuditRaster::R6(_)) {
                return Err("R6 changed frozen B 377 pixel probe".into());
            }
            if variant.gated() {
                *failures += usize::from(!exact);
            }
        }
        let mut ck = ck;
        ck.examples.clear();
        println!(
            "static case={} variant={label} frame_draw={:?} vertices={vertices} map_hash={:016x} output_hash={:016x} repeated_diff={diffs} production_diff={prod_diff} pixels={ck:?} f64={diff:?} pincount={holes:?}",
            s.case.id,
            &list.header[..10],
            hash(list.entries.iter().flatten().copied()),
            fimg(&image)
        );
        // Both A and B are reported; B only takes over on an A pinhole.
        // The two correct source-attribution gates are shared by both variants.
        if variant.gated() {
            *failures += ck.bad() + diffs + prod_diff + diff.rejected() + holes.truth_interior;
        }
        if diff.outside() != 0 {
            eprintln!(
                "visual classification case={} variant={label} initial_unmasked={} same_plane={} narrow_contour={} defects={:?}",
                s.case.id,
                diff.outside(),
                diff.same_plane,
                diff.narrow_contour,
                diff.defects
            );
        }
        if record_control && matches!(variant, AuditRaster::Base(Expansion::B)) {
            control = Some(list);
        }
    }
    Ok(hard)
}

#[derive(Clone, Copy)]
struct Track {
    h: truth::Hit,
    point: DVec3,
}

fn frozen_tracks(c: Camera, reference: &[Option<truth::Hit>]) -> Vec<Track> {
    let mut track = Vec::new();
    for y in (2..c.height - 2).step_by(13) {
        for x in (2..c.width - 2).step_by(13) {
            let i = (y * c.width + x) as usize;
            let Some(h) = reference[i] else {
                continue;
            };
            let world = c.eye + c.ray(x, y) * h.meters;
            track.push(Track { h, point: world });
        }
    }
    track
}

pub(super) fn slow_step(id: &str, c: Camera) -> (DVec3, f64) {
    let rd = match id {
        "far" => 174.0,
        "hull-panel-old" | "hull-panel-new" => 1.0,
        "island-runway" => 1.5,
        "island-tower" => 2.5,
        _ => 2.0,
    };
    (
        c.basis()[0] * (2.0 * c.inv_focal()[0] * rd / (f64::from(c.width) * 16.0)),
        rd,
    )
}

pub fn slow_case(s: &Scene<'_>, out: &Path, off_only: bool) -> Result<[usize; 2]> {
    if off_only {
        slow_cases(s, out, [AuditRaster::Base(Expansion::Off)])?;
        Ok([0; 2])
    } else {
        slow_cases(s, out, [Expansion::A, Expansion::B].map(AuditRaster::Base))
    }
}

fn slow_cases<const N: usize>(
    s: &Scene<'_>,
    out: &Path,
    variants: [AuditRaster<'_>; N],
) -> Result<[usize; N]> {
    let c = camera(s.case.camera);
    let t = truth::Scene::new(s.models(), &s.case.poses);
    let reference = full_truth(c, &t);
    let track = frozen_tracks(c, &reference);
    let (step, rd) = slow_step(s.case.id, c);
    let d = out.join(s.case.id);
    std::fs::create_dir_all(&d)?;
    let mut hard = [0; N];
    let record_control = variants.iter().any(|v| matches!(v, AuditRaster::Demand(_)));
    let mut control = Vec::new();
    for (v, failures) in variants.into_iter().zip(hard.iter_mut()) {
        let label = v.label();
        let mut out = BufWriter::new(File::create(d.join(format!("slow-{label}.csv")))?);
        let mut pin = BufWriter::new(File::create(d.join(format!("slow-{label}-pinholes.csv")))?);
        let mut geom = BufWriter::new(File::create(d.join(format!("slow-{label}-f64.csv")))?);
        let mut events = BufWriter::new(File::create(
            d.join(format!("slow-{label}-material-events.csv")),
        )?);
        writeln!(
            events,
            "track,frame,x,y,original_band,wrong,jump,truth_entity,truth_voxel,truth_mat,candidate_id,candidate_xyz,previous_entity_mat"
        )?;
        let mut diagnostics = BufWriter::new(File::create(
            d.join(format!("slow-{label}-static-defect-tracks.csv")),
        )?);
        writeln!(
            diagnostics,
            "first_x,first_y,frame,x,y,status,original_band,reference_id,candidate_id,candidate_rgb"
        )?;
        let mut targets = match std::fs::read_to_string(d.join(format!("{label}-f64.csv"))) {
            Ok(csv) => csv
                .lines()
                .skip(1)
                .filter_map(|l| {
                    let fields = l.split(',').take(5).collect::<Vec<_>>();
                    if fields.get(4) != Some(&"hard_defect") {
                        return None;
                    }
                    let x = fields[1].parse::<u32>().ok()?;
                    let y = fields[2].parse::<u32>().ok()?;
                    let h = reference[(y * c.width + x) as usize]?;
                    Some((x, y, h, c.eye + c.ray(x, y) * h.meters))
                })
                .collect::<Vec<_>>(),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
            Err(e) => return Err(e.into()),
        };
        if matches!(v, AuditRaster::Demand(_)) {
            let base = first_frame_marks(&d.join("slow-B-f64.csv"), c)?;
            let mut used: BTreeSet<_> = targets.iter().map(|&(x, y, _, _)| [x, y]).collect();
            let (mut added, mut no_anchor) = (0, 0);
            for ([x, y], _) in base
                .into_iter()
                .filter(|(_, mark)| mark.class == "hard_defect")
            {
                if !used.insert([x, y]) {
                    continue;
                }
                let Some(h) = reference[(y * c.width + x) as usize] else {
                    no_anchor += 1; // A false foreground over f64 sky cannot be reprojected.
                    continue;
                };
                targets.push((x, y, h, c.eye + c.ray(x, y) * h.meters));
                added += 1;
            }
            println!(
                "r2 slow original_B_anchors case={} added={added} no_f64_surface={no_anchor}",
                s.case.id
            );
        }
        let palette = lut(s.case.poses);
        writeln!(geom, "{GEOMETRY_CSV}")?;
        writeln!(
            out,
            "frame,stable_interior,stable_contour,resampled,off_projection,occluded,wrong_interior,wrong_contour,changes_interior,changes_contour,tuple_bad,zero"
        )?;
        writeln!(pin, "frame,x,y,kind,neighbors_entity,truth_entity")?;
        let mut wrong = [0; 2];
        let mut changes = [0; 2];
        let mut tested = [0; 2];
        let mut resampled = 0;
        let mut invisible = 0;
        let mut occluded = 0;
        let mut pp = Pinhole::default();
        let mut geo_bad = [0_usize; 2];
        let mut geo_band = 0;
        let mut zero = 0;
        let mut tuple_bad = 0;
        let mut track_attr_bad = 0;
        let mut support_reject = 0;
        let mut support_max = 0.0_f64;
        let mut prev = vec![None; track.len()];
        for frame in 0..17 {
            let cam = Camera {
                eye: c.eye + step * frame as f64,
                ..c
            };
            let (list, image, primitives) = if let AuditRaster::MaterialSummary(raw) = v {
                use crate::r4::frozen::{FrozenFrame, paired_frame};
                let f = paired_frame(raw, s, cam, FrozenFrame::Sweep(frame))?;
                (f.list, f.image, f.primitives)
            } else if let AuditRaster::R6(control) = v {
                let f = control.paired_frame(s, cam, Some(frame.try_into()?))?;
                (f.list, f.image, f.primitives)
            } else {
                v.capture_slow(s, cam)?
            };
            if matches!(v, AuditRaster::Demand(_)) && control.get(frame as usize) != Some(&list) {
                return Err(format!(
                    "R2 changed the original B slow frame directory {}:{frame}",
                    s.case.id
                )
                .into());
            }
            if record_control && matches!(v, AuditRaster::Base(Expansion::B)) {
                control.push(list);
            }
            let frame_reference = full_truth(cam, &t);
            let frame_mask = contour(cam, &frame_reference);
            for &(x0, y0, h, pos) in &targets {
                let Some((x, y, _)) = cam.project(pos) else {
                    writeln!(diagnostics, "{x0},{y0},{frame},,,off_projection,,,,")?;
                    continue;
                };
                let [x, y] = [x.round() as i32, y.round() as i32];
                if !(0..cam.width as i32).contains(&x) || !(0..cam.height as i32).contains(&y) {
                    writeln!(diagnostics, "{x0},{y0},{frame},{x},{y},offscreen,,,,")?;
                    continue;
                }
                let i = (y as u32 * cam.width + x as u32) as usize;
                let ref_id = frame_reference[i]
                    .map(|r| {
                        format!(
                            "{}:{}:{}:{}:{}",
                            r.entity, r.voxel.x, r.voxel.y, r.voxel.z, r.material
                        )
                    })
                    .unwrap_or_default();
                let out_id = image.resolved[i];
                let q = image.source.as_ref().unwrap()[i];
                let cand_id = if out_id != SKY {
                    format!(
                        "{}:{}:{}:{}:{}",
                        out_id >> 16 & 1,
                        q[0],
                        q[1],
                        q[2],
                        out_id as u8
                    )
                } else {
                    String::new()
                };
                let status = if frame_reference[i].is_some_and(|r| {
                    (r.entity, r.voxel, r.normal, r.material)
                        == (h.entity, h.voxel, h.normal, h.material)
                }) {
                    "stable"
                } else {
                    "resampled"
                };
                let rgb = gpu_color(&[out_id], &palette);
                writeln!(
                    diagnostics,
                    "{x0},{y0},{frame},{x},{y},{status},{},{ref_id},{cand_id},{}:{}:{}",
                    u8::from(frame_mask[i] != 0),
                    rgb[0],
                    rgb[1],
                    rgb[2]
                )?;
            }
            let diff = compare(
                cam,
                &image,
                &frame_reference,
                &frame_mask,
                &s.case.poses,
                &primitives,
                &t,
                frame,
                &mut geom,
            )?;
            for k in 0..2 {
                geo_bad[k] += diff.defects[k];
            }
            geo_band += diff.narrow_contour;
            let ck = pixel_check(
                cam,
                &s.case.poses,
                s.models(),
                &primitives,
                &image,
                Some((v.support(), s.edges)),
            )?;
            tuple_bad += ck.bad();
            zero += ck.zero;
            support_reject += ck.support_reject;
            support_max = support_max.max(ck.support_max_px);
            let p = pinholes(
                cam,
                &image,
                &t,
                Some(&frame_reference),
                Some(&frame_mask),
                frame,
                &mut pin,
            )?;
            pp.all += p.all;
            pp.truth_background += p.truth_background;
            pp.truth_contour += p.truth_contour;
            pp.truth_interior += p.truth_interior;
            let mut a = [0; 2];
            let mut b = [0; 2];
            let mut d = [0; 2];
            let mut moved = 0;
            let mut lost = 0;
            let mut hidden = 0;
            for (j, probe) in track.iter().enumerate() {
                let h = probe.h;
                let Some((x, y, center_depth)) = cam.project(probe.point) else {
                    prev[j] = None;
                    lost += 1;
                    continue;
                };
                let x = x.round() as i32;
                let y = y.round() as i32;
                if !(0..cam.width as i32).contains(&x) || !(0..cam.height as i32).contains(&y) {
                    prev[j] = None;
                    lost += 1;
                    continue;
                }
                let i = (y as u32 * cam.width + x as u32) as usize;
                let k = usize::from(frame_mask[i] != 0);
                let actual = frame_reference[i];
                if actual.is_none_or(|q| {
                    (q.entity, q.voxel, q.material, q.normal)
                        != (h.entity, h.voxel, h.material, h.normal)
                }) {
                    if actual.is_some_and(|q| {
                        q.meters < center_depth - (0.001 * M + 1e-6 * center_depth)
                    }) {
                        hidden += 1;
                    } else {
                        moved += 1;
                    }
                    prev[j] = None;
                    continue; // Real finite pixel-center sampling crossed a surface patch.
                }
                let col = image.resolved[i];
                let m = (col != SKY).then_some((col >> 16 & 1, col as u8));
                let q = image.source.as_ref().unwrap()[i];
                track_attr_bad += usize::from(
                    m != Some((h.entity, h.material))
                        || IVec3::new(q[0], q[1], q[2]) != h.voxel
                        || (col >> 8) as u8 != normal_code(IVec3::from_array(h.normal).signum()),
                );
                a[k] += 1;
                let mismatch = m != Some((h.entity, h.material));
                let jump = prev[j].is_some_and(|p| p != m);
                b[k] += usize::from(mismatch);
                d[k] += usize::from(jump);
                if mismatch || jump {
                    let p = prev[j]
                        .flatten()
                        .map_or_else(String::new, |(e, m)| format!("{e}:{m}"));
                    writeln!(
                        events,
                        "{j},{frame},{x},{y},{k},{mismatch},{jump},{},{}:{}:{},{},{col:08x},{}:{}:{},{p}",
                        h.entity, h.voxel.x, h.voxel.y, h.voxel.z, h.material, q[0], q[1], q[2]
                    )?;
                }
                prev[j] = Some(m);
            }
            for j in 0..2 {
                tested[j] += a[j];
                wrong[j] += b[j];
                changes[j] += d[j];
            }
            resampled += moved;
            invisible += lost;
            occluded += hidden;
            writeln!(
                out,
                "{frame},{},{},{moved},{lost},{hidden},{},{},{},{},{},{}",
                a[0],
                a[1],
                b[0],
                b[1],
                d[0],
                d[1],
                ck.bad(),
                ck.zero
            )?;
            if let AuditRaster::R6(control) = v {
                geom.flush()?;
                pin.flush()?;
                events.flush()?;
                diagnostics.flush()?;
                out.flush()?;
                control.hard_step(
                    frame.try_into()?,
                    cam,
                    s.case.poses,
                    &primitives,
                    &image,
                    &ck,
                    ck.bad(),
                )?;
            }
        }
        println!(
            "slow case={} variant={label} depth_anchor={rd} tracks={} frames=17 tested={tested:?} invalid={wrong:?} jumps={changes:?} real_resampling={resampled} occluded={occluded} off_projection={invisible} pinholes={pp:?} narrow_contour={geo_band} geometry_defects={geo_bad:?} material_zero={zero} tuple_bad={tuple_bad} stable_point_attr_diag={track_attr_bad} support_reject={support_reject} support_max_px={support_max:.6}",
            s.case.id,
            track.len()
        );
        if v.gated() {
            *failures += changes[0]
                + changes[1]
                + wrong[0]
                + wrong[1]
                + geo_bad.iter().sum::<usize>()
                + tuple_bad
                + pp.truth_interior;
        }
    }
    Ok(hard)
}

pub use r3_checks::{case as r3_case, material_witness as r3_witness, smoke as r3_smoke};

mod r3_checks {
    use super::*;
    use voxel_render::gpu::e2_resolve::{DrawList, r3 as codec};

    const TAGS: [&str; 2] = ["B", "R3"];
    const PAIR_CSV: &str = "frame,x,y,b_v,r3_raw_v,r3_semantic_v,b_d32,r3_d32,b_out,r3_out,b_xyz_raw,r3_xyz_raw,encoded_xyz,f64_xyz,f64_point,expanded,near_integer,grazing,invalid,b_cell_wrong,r3_cell_wrong";

    struct Capture {
        list: DrawList,
        image: FrameImage,
        primitives: Vec<Primitive>,
        repeat_diff: usize,
        production_diff: usize,
    }

    fn prepare<'a>(s: &'a Scene<'_>, c: Camera, r3: bool, diagnostic: bool) -> Result<Frame<'a>> {
        if r3 {
            Ok(s.r.prepare_r3(c, s.res, s.case.poses, s.edges, diagnostic)?)
        } else {
            s.frame(c, Expansion::B, diagnostic)
        }
    }

    fn capture(s: &Scene<'_>, c: Camera, r3: bool, static_frame: bool) -> Result<Capture> {
        let f = prepare(s, c, r3, true)?;
        render(s.g, &f)?;
        let list = f.draw_list(&s.g.queue)?;
        let image = f.read(&s.g.queue)?;
        let mut repeat_diff = 0;
        let mut production_diff = 0;
        if static_frame {
            for _ in 1..3 {
                render(s.g, &f)?;
                repeat_diff +=
                    usize::from(list != f.draw_list(&s.g.queue)? || image != f.read(&s.g.queue)?);
            }
            let prod = prepare(s, c, r3, false)?;
            render(s.g, &prod)?;
            let check = prod.read(&s.g.queue)?;
            production_diff = usize::from(
                list != prod.draw_list(&s.g.queue)?
                    || image.vis != check.vis
                    || image.depth != check.depth
                    || image.resolved != check.resolved,
            );
        }
        let primitives = decode_map(CONFIG, s.snap, &list.header, &list.entries)?;
        Ok(Capture {
            list,
            image,
            primitives,
            repeat_diff,
            production_diff,
        })
    }

    fn kind(p: Primitive) -> codec::PrimitiveKind {
        p.quad().map_or(codec::PrimitiveKind::Slope, |q| {
            codec::PrimitiveKind::Axis {
                extent: [q.width as u32, q.height as u32],
            }
        })
    }

    fn encoded_cell(p: Primitive, uv: [u32; 2]) -> IVec3 {
        let mut xyz = p.source();
        if let Some(q) = p.quad() {
            let [_, u, v] = q.axes();
            xyz[u] += uv[0] as i32;
            xyz[v] += uv[1] as i32;
        }
        xyz
    }

    fn xyz(a: [i32; 4]) -> IVec3 {
        IVec3::new(a[0], a[1], a[2])
    }

    #[derive(Default, Debug)]
    struct Pair {
        table_diff: usize,
        winner_diff: usize,
        depth_diff: usize,
        tuple_diff: usize,
        invalid: usize,
        encoded_source_diff: usize,
        sky: usize,
        axis: usize,
        slopes: usize,
        high_v: usize,
        expanded: usize,
        near_integer: usize,
        grazing: usize,
        // B only, R3 only, both, against the SAME winner's f64 plane.
        cell_wrong: [usize; 3],
        rows: Vec<(usize, String)>,
    }
    impl Pair {
        fn join(mut self, mut b: Self) -> Self {
            self.winner_diff += b.winner_diff;
            self.depth_diff += b.depth_diff;
            self.tuple_diff += b.tuple_diff;
            self.invalid += b.invalid;
            self.encoded_source_diff += b.encoded_source_diff;
            self.sky += b.sky;
            self.axis += b.axis;
            self.slopes += b.slopes;
            self.high_v += b.high_v;
            self.expanded += b.expanded;
            self.near_integer += b.near_integer;
            self.grazing += b.grazing;
            for i in 0..3 {
                self.cell_wrong[i] += b.cell_wrong[i];
            }
            self.rows.append(&mut b.rows);
            self
        }

        fn invariants(&self) -> usize {
            self.table_diff
                + self.winner_diff
                + self.depth_diff
                + self.invalid
                + self.encoded_source_diff
        }
    }

    // Raw words are borrowed here and kept alongside (not overwritten by)
    // canonical IDs. Bad words are recorded before masking them to sky solely
    // to keep the frozen oracle's unchecked table accesses in-range.
    fn pair(
        c: Camera,
        poses: [RigidPose; 2],
        b: &Capture,
        r: &mut Capture,
        frame: usize,
        log: &mut impl Write,
    ) -> Result<Pair> {
        let raw_v = std::mem::take(&mut r.image.vis);
        let raw_hash = hash(raw_v.iter().copied());
        let baseline = &b.image;
        let image = &r.image;
        let table_diff = usize::from(b.list != r.list);
        let ba = baseline.source.as_deref().ok_or("missing B audit source")?;
        let ra = image.source.as_deref().ok_or("missing R3 audit source")?;
        let eye = poses.map(|p| p.inverse_point(c.eye) / M);
        let inverse = poses.map(|p| p.rotation().conjugate());
        let mut semantic = vec![SKY; raw_v.len()];
        let mut summary = semantic.par_iter_mut().zip(&raw_v).enumerate().fold(Pair::default, |mut a, (i, (canon, &raw))| {
            let bv = baseline.vis[i];
            let br = baseline.resolved[i];
            let rr = image.resolved[i];
            let bsrc = ba[i];
            let rsrc = ra[i];
            let (x, y) = pixel(i, c);
            let canonical = codec::canonical_visibility(raw, |n| r.primitives.get(n as usize).copied().map(kind));
            let invalid = canonical.is_err();
            *canon = canonical.unwrap_or(SKY);
            let winner_diff = *canon != bv;
            let depth_diff = baseline.depth[i] != image.depth[i];
            let tuple_diff = br != rr || bsrc != rsrc;
            a.winner_diff += usize::from(winner_diff);
            a.depth_diff += usize::from(depth_diff);
            a.tuple_diff += usize::from(tuple_diff);
            a.invalid += usize::from(invalid);
            let mut expected = None;
            let mut f64_xyz = None;
            let mut f64_point = None;
            let mut expanded = false;
            let mut near = false;
            let mut grazing = false;
            let mut bw = false;
            let mut rw = false;
            if raw == SKY {
                a.sky += 1;
            } else if !invalid
                && let codec::Visibility::Hardware { ordinal, uv } = codec::decode_visibility(raw)
            {
                let p = r.primitives[ordinal as usize];
                a.axis += usize::from(!p.slope);
                a.slopes += usize::from(p.slope);
                a.high_v += usize::from(uv[1] >= 4);
                expected = Some(encoded_cell(p, uv));
                let e = p.entity as usize;
                let ray = inverse[e] * c.ray(x, y) / M;
                // No threshold here is an exemption; the grazing label is only
                // an incidence diagnostic (<0.05 to the axis normal).
                grazing = p.quad().is_some_and(|q| ray[q.axes()[0]].abs() < 0.05 * ray.length());
                if let Some((cell, ext, boundary, at, _)) = source(p, eye[e], ray) {
                    f64_xyz = Some(cell);
                    f64_point = Some(at);
                    expanded = ext;
                    near = boundary;
                    rw = xyz(rsrc) != cell;
                    if !winner_diff && table_diff == 0 {
                        bw = xyz(bsrc) != cell;
                        match (bw, rw) {
                            (true, false) => a.cell_wrong[0] += 1,
                            (false, true) => a.cell_wrong[1] += 1,
                            (true, true) => a.cell_wrong[2] += 1,
                            _ => {}
                        }
                    }
                }
                a.expanded += usize::from(expanded);
                a.near_integer += usize::from(near);
                a.grazing += usize::from(grazing);
            }
            let encoded_diff = expected.is_some_and(|cell| cell != xyz(rsrc));
            a.encoded_source_diff += usize::from(encoded_diff);
            if invalid || winner_diff || depth_diff || tuple_diff || encoded_diff || bw || rw {
                let row = format!(
                    "{frame},{x},{y},{bv:08x},{raw:08x},{:08x},{:08x},{:08x},{br:08x},{rr:08x},\"{bsrc:?}\",\"{rsrc:?}\",\"{expected:?}\",\"{f64_xyz:?}\",\"{f64_point:?}\",{expanded},{near},{grazing},{invalid},{bw},{rw}",
                    *canon, baseline.depth[i], image.depth[i],
                );
                a.rows.push((i, row));
            }
            a
        }).reduce(Pair::default, Pair::join);
        summary.table_diff = table_diff;
        summary.rows.sort_unstable_by_key(|&(i, _)| i);
        for (_, row) in summary.rows.drain(..) {
            writeln!(log, "{row}")?;
        }
        r.image.vis = semantic;
        println!("r3 pair frame={frame} raw_v_hash={raw_hash:016x} {summary:?}");
        Ok(summary)
    }

    type ColorId = (u32, u8);
    type TruthId = (u32, IVec3, [i32; 3], u8);

    fn truth_id(h: truth::Hit) -> TruthId {
        (h.entity, h.voxel, h.normal, h.material)
    }

    fn color(id: u32) -> Option<ColorId> {
        (id != SKY).then_some((id >> 16 & 1, id as u8))
    }

    #[derive(Clone, Copy, Default)]
    struct History {
        stable: [Option<Option<ColorId>>; 2],
        sample: Option<(TruthId, [Option<ColorId>; 2])>,
    }

    #[derive(Default, Debug)]
    struct Motion {
        stable: [usize; 2],
        wrong: [[usize; 2]; 2],
        jumps: [[usize; 2]; 2],
        stable_attr_diag: [usize; 2],
        resampling: usize,
        hidden: usize,
        off: usize,
        true_same_material: usize,
        true_material_change: usize,
        followed_change: [usize; 2],
    }

    impl Motion {
        fn hard(&self, k: usize) -> usize {
            self.wrong[k].iter().chain(&self.jumps[k]).sum()
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn motion(
        c: Camera,
        reference: &[Option<truth::Hit>],
        mask: &[u8],
        tracks: &[Track],
        prev: &mut [History],
        images: [&FrameImage; 2],
        frame: usize,
        events: &mut impl Write,
    ) -> Result<Motion> {
        let mut a = Motion::default();
        for (j, (probe, hist)) in tracks.iter().zip(prev).enumerate() {
            let Some((x, y, center_depth)) = c.project(probe.point) else {
                *hist = History::default();
                a.off += 1;
                continue;
            };
            let [x, y] = [x.round() as i32, y.round() as i32];
            if !(0..c.width as i32).contains(&x) || !(0..c.height as i32).contains(&y) {
                *hist = History::default();
                a.off += 1;
                continue;
            }
            let i = (y as u32 * c.width + x as u32) as usize;
            let band = usize::from(mask[i] != 0);
            let cols = images.map(|img| color(img.resolved[i]));
            let actual = reference[i];
            let stable = actual.is_some_and(|q| truth_id(q) == truth_id(probe.h));
            let hidden = !stable
                && actual
                    .is_some_and(|q| q.meters < center_depth - (0.001 * M + 1e-6 * center_depth));
            if hidden {
                *hist = History::default();
                a.hidden += 1;
                continue;
            }
            if !stable {
                hist.stable = [None; 2];
                a.resampling += 1;
            }
            if let (Some((before, prev_cols)), Some(q)) = (hist.sample, actual) {
                let now = truth_id(q);
                if before != now {
                    if before.3 == now.3 {
                        a.true_same_material += 1;
                    } else {
                        a.true_material_change += 1;
                        let followed = [0, 1].map(|p| {
                            prev_cols[p] == Some((before.0, before.3))
                                && cols[p] == Some((now.0, now.3))
                        });
                        for (n, ok) in a.followed_change.iter_mut().zip(followed) {
                            *n += usize::from(ok);
                        }
                        writeln!(
                            events,
                            "{j},{frame},{x},{y},{band},real_change,\"{before:?}\",\"{now:?}\",\"{prev_cols:?}\",\"{cols:?}\",\"{followed:?}\""
                        )?;
                    }
                }
            }
            hist.sample = actual.map(|q| (truth_id(q), cols));
            if !stable {
                continue;
            }
            a.stable[band] += 1;
            let want = Some((probe.h.entity, probe.h.material));
            for (p, tag) in TAGS.into_iter().enumerate() {
                let got = cols[p];
                let wrong = got != want;
                let jump = hist.stable[p].is_some_and(|last| last != got);
                let img = images[p];
                let src = img.source.as_ref().unwrap()[i];
                let norm = (img.resolved[i] >> 8) as u8;
                a.stable_attr_diag[p] += usize::from(
                    wrong
                        || xyz(src) != probe.h.voxel
                        || norm != normal_code(IVec3::from_array(probe.h.normal).signum()),
                );
                a.wrong[p][band] += usize::from(wrong);
                a.jumps[p][band] += usize::from(jump);
                if wrong || jump {
                    let want = truth_id(probe.h);
                    let previous = hist.stable[p];
                    writeln!(
                        events,
                        "{j},{frame},{x},{y},{band},stable_{tag},\"{want:?}\",\"{src:?}\",\"{previous:?}\",\"{got:?}\",\"{wrong}/{jump}\""
                    )?;
                }
                hist.stable[p] = Some(got);
            }
        }
        Ok(a)
    }

    pub fn case(s: &Scene<'_>, out: &Path, slow: bool) -> Result<[usize; 2]> {
        let c = camera(s.case.camera);
        let oracle = truth::Scene::new(s.models(), &s.case.poses);
        let reference = full_truth(c, &oracle);
        let tracks = if slow {
            frozen_tracks(c, &reference)
        } else {
            Vec::new()
        };
        let mut history = vec![History::default(); tracks.len()];
        let (step, anchor_m) = slow_step(s.case.id, c);
        let d = out.join(s.case.id);
        std::fs::create_dir_all(&d)?;
        let colors = lut(s.case.poses);
        let lead = if slow { "slow-" } else { "" };
        let open = |file: &str| -> Result<_> { Ok(BufWriter::new(File::create(d.join(file))?)) };
        let mut pairs = open(&format!("{lead}pair.csv"))?;
        writeln!(pairs, "{PAIR_CSV}")?;
        let mut geom = [
            open(&format!("{lead}B-f64.csv"))?,
            open(&format!("{lead}R3-f64.csv"))?,
        ];
        let mut pins = [
            open(&format!("{lead}B-pinholes.csv"))?,
            open(&format!("{lead}R3-pinholes.csv"))?,
        ];
        for p in 0..2 {
            writeln!(geom[p], "{GEOMETRY_CSV}")?;
            writeln!(pins[p], "frame,x,y,kind,neighbors_entity,truth_entity")?;
        }
        let mut events = slow.then(|| open("slow-motion-events.csv")).transpose()?;
        if let Some(e) = &mut events {
            writeln!(
                e,
                "track,frame,x,y,original_band,event,before_or_f64,after_or_gpu_xyz_r3_raw,previous_colors,current_colors,followed_or_wrong_jump"
            )?;
        }
        let mut motion_totals = Motion::default();
        let mut hard = [0; 2];
        for frame in 0..if slow { 17 } else { 1 } {
            println!("r3 audit case={} frame={frame} slow={slow}", s.case.id);
            let cam = Camera {
                eye: c.eye + step * frame as f64,
                ..c
            };
            let next;
            let reference = if frame == 0 {
                &reference
            } else {
                next = full_truth(cam, &oracle);
                &next
            };
            let mask = contour(cam, reference);
            let b = capture(s, cam, false, !slow)?;
            let mut r3 = capture(s, cam, true, !slow)?;
            let pair = pair(cam, s.case.poses, &b, &mut r3, frame, &mut pairs)?;
            hard[1] += pair.invariants();
            if !slow {
                png::write(
                    &d.join("reference.png"),
                    c.width,
                    c.height,
                    3,
                    &ref_color(reference, &colors),
                )?;
                png::write(&d.join("contour_mask.png"), c.width, c.height, 1, &mask)?;
            }
            for (k, shot) in [&b, &r3].into_iter().enumerate() {
                let tag = TAGS[k];
                let img = &shot.image;
                let p = &shot.primitives;
                let mut ck = pixel_check(
                    cam,
                    &s.case.poses,
                    s.models(),
                    p,
                    img,
                    Some((Expansion::B, s.edges)),
                )?;
                let diff = compare(
                    cam,
                    img,
                    reference,
                    &mask,
                    &s.case.poses,
                    p,
                    &oracle,
                    frame,
                    &mut geom[k],
                )?;
                let holes = pinholes(
                    cam,
                    img,
                    &oracle,
                    Some(reference),
                    Some(&mask),
                    frame,
                    &mut pins[k],
                )?;
                if !slow {
                    let [_, h1, _, _, _, h5, ..] = shot.list.header;
                    println!(
                        "r3 static case={} variant={tag} published={:?} admitted={:?} map_hash={:016x} output_hash={:016x} repeat_diff={} production_diff={}",
                        s.case.id,
                        s.edges.map(|e| e.primitive_count),
                        [h1, h5],
                        hash(shot.list.entries.iter().flatten().copied()),
                        fimg(img),
                        shot.repeat_diff,
                        shot.production_diff
                    );
                    let mut tuples = open(&format!("{tag}-tuple.txt"))?;
                    for line in &ck.examples {
                        writeln!(tuples, "{line}")?;
                    }
                    tuples.flush()?;
                    let mut needles = open(&format!("{tag}-pin-detail.txt"))?;
                    needle_details(cam, s, img, p, &oracle, &mut needles)?;
                    needles.flush()?;
                    png::write(
                        &d.join(format!("{tag}.png")),
                        c.width,
                        c.height,
                        3,
                        &gpu_color(&img.resolved, &colors),
                    )?;
                    if let Some(edit) = &s.case.edit {
                        let src = img.source.as_ref().unwrap()[(1015 * c.width + 964) as usize];
                        let want = if edit.before {
                            [-115, -16, 30, 161]
                        } else {
                            [-115, -16, 29, 97]
                        };
                        let actual = [src[0], src[1], src[2], src[3] & 65535];
                        println!(
                            "r3 edit case={} variant={tag} pixel=964,1015 expected={want:?} actual={actual:?} exact={}",
                            s.case.id,
                            actual == want
                        );
                        hard[k] += usize::from(actual != want);
                    }
                }
                ck.examples.clear();
                hard[k] += ck.bad()
                    + diff.rejected()
                    + holes.truth_interior
                    + shot.repeat_diff
                    + shot.production_diff;
                println!(
                    "r3 oracle case={} frame={frame} variant={tag} pixels={ck:?} f64={diff:?} pinholes={holes:?}",
                    s.case.id
                );
            }
            if let Some(e) = &mut events {
                let m = motion(
                    cam,
                    reference,
                    &mask,
                    &tracks,
                    &mut history,
                    [&b.image, &r3.image],
                    frame,
                    e,
                )?;
                for k in 0..2 {
                    hard[k] += m.hard(k);
                    motion_totals.stable[k] += m.stable[k];
                    motion_totals.followed_change[k] += m.followed_change[k];
                    motion_totals.stable_attr_diag[k] += m.stable_attr_diag[k];
                    for band in 0..2 {
                        motion_totals.wrong[k][band] += m.wrong[k][band];
                        motion_totals.jumps[k][band] += m.jumps[k][band];
                    }
                }
                motion_totals.resampling += m.resampling;
                motion_totals.hidden += m.hidden;
                motion_totals.off += m.off;
                motion_totals.true_same_material += m.true_same_material;
                motion_totals.true_material_change += m.true_material_change;
                println!("r3 motion case={} frame={frame} {m:?}", s.case.id);
            }
        }
        pairs.flush()?;
        for w in geom.iter_mut().chain(&mut pins).chain(&mut events) {
            w.flush()?;
        }
        if slow {
            println!(
                "r3 slow case={} frames=17 depth_anchor={anchor_m} tracks={} {motion_totals:?} hard_B_R3={hard:?}",
                s.case.id,
                tracks.len()
            );
        } else {
            println!("r3 static case={} hard_B_R3={hard:?}", s.case.id);
        }
        Ok(hard)
    }

    fn witness_plane(
        c: Camera,
        xy: [u32; 2],
        p: Primitive,
        poses: [RigidPose; 2],
    ) -> Option<(IVec3, bool, DVec3, f64)> {
        let pose = poses[p.entity as usize];
        source(
            p,
            pose.inverse_point(c.eye) / M,
            pose.rotation().conjugate() * c.ray(xy[0], xy[1]) / M,
        )
        .map(|(cell, expanded, _, hit, meters)| (cell, expanded, hit, meters))
    }

    /// Post-hoc supplement, not part of the frozen 13-px track lattice. Keep
    /// both fixed samples and reprojected tangent boundaries on the Y=-30 plane.
    pub fn material_witness(s: &Scene<'_>, out: &Path) -> Result<()> {
        let seeds: &[([u32; 2], [u8; 2], usize, i32)] = match s.case.id {
            "far" => &[([1294, 725], [3, 1], 0, 6)],
            "graze" => &[([2386, 386], [1, 3], 0, -86), ([577, 1124], [1, 5], 2, -15)],
            _ => return Err("no post-hoc R3 witness for this fixed case".into()),
        };
        let c = camera(s.case.camera);
        let poses = s.case.poses;
        let models = s.models();
        let oracle = truth::Scene::new(models, &poses);
        let colors = lut(poses);
        let (step, _) = slow_step(s.case.id, c);
        let folder = out.join(s.case.id);
        std::fs::create_dir_all(&folder)?;
        let mut csv = BufWriter::new(File::create(folder.join("material-witness.csv"))?);
        writeln!(
            csv,
            "seed_x,seed_y,tangent_axis,integer_boundary,mode,frame,center_x,center_y,dx,dy,x,y,global_f64,global_m,winner_cell_f64,winner_local_tangent_f64,b_v,r3_raw_v,b_d32,r3_d32,b_out,r3_out,b_xyz,r3_xyz,reference_rgb,b_rgb,r3_rgb,occluded_anchor,b_exact,r3_exact,r3_only_visible"
        )?;
        let mut anchors = Vec::with_capacity(seeds.len());
        for frame in 0..17 {
            let cam = Camera {
                eye: c.eye + step * frame as f64,
                ..c
            };
            let b = capture(s, cam, false, false)?;
            let r3 = capture(s, cam, true, false)?;
            if b.list != r3.list {
                return Err("R3 witness frame tables differ".into());
            }
            let imgs = [&b.image, &r3.image];
            for (j, &(seed, want, tangent, boundary)) in seeds.iter().enumerate() {
                if frame == 0 {
                    let i = (seed[1] * c.width + seed[0]) as usize;
                    let v = b.image.vis[i];
                    let p = b
                        .primitives
                        .get((v & ORDINAL) as usize)
                        .copied()
                        .ok_or("static R3 witness winner absent")?;
                    let (cell, expanded, mut at, _) =
                        witness_plane(c, seed, p, poses).ok_or("static R3 witness plane absent")?;
                    let quad = p.quad().ok_or("static R3 witness is not a quad")?;
                    let [axis, u, _] = quad.axes();
                    let span = if u == tangent {
                        quad.width
                    } else {
                        quad.height
                    };
                    let r3_cell = xyz(r3.image.source.as_ref().unwrap()[i]);
                    let delta = (r3_cell - cell).abs();
                    if expanded
                        || axis != 1
                        || quad.source.y + (quad.dir & 1) as i32 != -30
                        || !(quad.source[tangent] + 1..quad.source[tangent] + span)
                            .contains(&boundary)
                        || delta.x + delta.y + delta.z != 1
                        || delta[tangent] != 1
                        || cell[tangent].max(r3_cell[tangent]) != boundary
                        || at[tangent].round() != f64::from(boundary)
                        || imgs.map(|img| img.resolved[i] as u8) != want
                        || xyz(b.image.source.as_ref().unwrap()[i]) != cell
                    {
                        return Err(format!("static R3 material witness {seed:?} did not reproduce axis={axis} tangent={tangent} boundary={boundary} point={at:?} delta={delta:?}").into());
                    }
                    at.y = -30.0;
                    at[tangent] = f64::from(boundary);
                    anchors.push(poses[p.entity as usize].transform_point(at * M));
                }
                let [sx, sy] = seed;
                let (px, py, anchor_depth) = cam
                    .project(anchors[j])
                    .ok_or("R3 material witness anchor left the frustum")?;
                for (mode, cx, cy) in [
                    ("fixed", f64::from(sx), f64::from(sy)),
                    ("boundary", px, py),
                ] {
                    for dy in -1..=1 {
                        for dx in -1..=1 {
                            let (x, y) = (cx.round() as i32 + dx, cy.round() as i32 + dy);
                            if !(0..c.width as i32).contains(&x)
                                || !(0..c.height as i32).contains(&y)
                            {
                                return Err(
                                    "R3 material witness neighborhood left the viewport".into()
                                );
                            }
                            let (x, y) = (x as u32, y as u32);
                            let i = (y * c.width + x) as usize;
                            let global = oracle.trace(cam.eye, cam.ray(x, y), cam.near, cam.far);
                            let v = imgs.map(|img| img.vis[i]);
                            let z = imgs.map(|img| img.depth[i]);
                            let outputs = imgs.map(|img| img.resolved[i]);
                            let cells = imgs.map(|img| img.source.as_ref().unwrap()[i]);
                            let canonical = codec::canonical_visibility(v[1], |n| {
                                r3.primitives.get(n as usize).copied().map(kind)
                            });
                            if canonical != Ok(v[0]) || z[0] != z[1] {
                                return Err("R3 material witness winner or D32 changed".into());
                            }
                            let plane = (v[0] != SKY)
                                .then(|| {
                                    let p = b.primitives[(v[0] & ORDINAL) as usize];
                                    witness_plane(cam, [x, y], p, poses)
                                })
                                .flatten();
                            let normal =
                                global.map(|q| normal_code(IVec3::from_array(q.normal).signum()));
                            let exact = [0, 1].map(|k| match global {
                                None => outputs[k] == SKY,
                                Some(h) => {
                                    color(outputs[k]) == Some((h.entity, h.material))
                                        && xyz(cells[k]) == h.voxel
                                        && Some((outputs[k] >> 8) as u8) == normal
                                }
                            });
                            let rgb = outputs.map(|r| gpu_color(&[r], &colors));
                            let reference_rgb = ref_color(&[global], &colors);
                            let r3_only_visible = exact[0]
                                && rgb[0] == reference_rgb
                                && rgb[1] != reference_rgb
                                && global.zip(plane).is_some_and(|(h, (cell, _, _, meters))| {
                                    cell == h.voxel
                                        && (h.meters - meters).abs()
                                            <= (0.001 * M + 1e-6 * h.meters)
                                        && h.material != outputs[1] as u8
                                });
                            let occluded = mode == "boundary"
                                && global.is_some_and(|h| {
                                    h.meters < anchor_depth - (0.001 * M + 1e-6 * anchor_depth)
                                });
                            let global_id = global.map(truth_id);
                            let global_m = global.map(|h| h.meters);
                            let plane_cell = plane.map(|(cell, _, _, _)| cell);
                            let local_tangent = plane.map(|(_, _, at, _)| at[tangent]);
                            writeln!(
                                csv,
                                "{sx},{sy},{tangent},{boundary},{mode},{frame},{cx:.9},{cy:.9},{dx},{dy},{x},{y},\"{global_id:?}\",{global_m:?},\"{plane_cell:?}\",{local_tangent:?},{:08x},{:08x},{:08x},{:08x},{:08x},{:08x},\"{:?}\",\"{:?}\",\"{reference_rgb:?}\",\"{:?}\",\"{:?}\",{occluded},{},{},{r3_only_visible}",
                                v[0],
                                v[1],
                                z[0],
                                z[1],
                                outputs[0],
                                outputs[1],
                                cells[0],
                                cells[1],
                                rgb[0],
                                rgb[1],
                                exact[0],
                                exact[1]
                            )?;
                        }
                    }
                }
            }
        }
        csv.flush()?;
        println!(
            "r3 material witnesses case={} seeds={seeds:?} frames=17",
            s.case.id
        );
        Ok(())
    }

    pub fn smoke(
        g: &OffscreenDevice,
        r: &Renderer,
        c: Camera,
        res: [&Resident; 2],
        poses: [RigidPose; 2],
        edges: [&EdgeTable; 2],
        b: &DrawList,
    ) -> Result<()> {
        let f = r.prepare_r3_probe(c, res, poses, edges, None)?;
        render(g, &f)?;
        let list = f.draw_list(&g.queue)?;
        if list != *b || list.header[1] == 0 || list.header[5] == 0 {
            return Err("R3 probe must begin with the same two-entity list as B".into());
        }
        let watermarks = [
            SKY,
            codec::FRONTEND_BIT,
            codec::FRONTEND_BIT | list.header[1],
            0xffff_fffe,
        ];
        f.r3_probe_write_v(&g.queue, &watermarks)?;
        let mut e = g.device.create_command_encoder(&Default::default());
        f.encode_resolve(&mut e);
        crate::submit(g, e)?;
        let image = f.read(&g.queue)?;
        if image.vis[..4] != watermarks
            || image.resolved[..4] != [SKY, 0xffff_fffe, 0xffff_fffe, 0xffff_fffe]
            || image.source.as_ref().unwrap()[..4] != [[0; 4]; 4]
        {
            return Err("R3 invalid frontend or background did not fail closed".into());
        }
        println!(
            "r3 smoke V={watermarks:08x?} resolved={:08x?} source=zero",
            &image.resolved[..4]
        );

        // Entity 0 fills the cap successfully. Entity 1 must flag capacity
        // and clear both counts, not leave a renderable partial first entity.
        let f = r.prepare_r3_probe(c, res, poses, edges, Some(list.header[1]))?;
        render(g, &f)?;
        let h = f.r3_probe_failed_header(&g.queue)?;
        let img = f.read(&g.queue)?;
        let clear = img.vis.iter().all(|&v| v == SKY)
            && img.depth.iter().all(|&v| v == 0)
            && img.resolved.iter().all(|&v| v == SKY)
            && img.source.unwrap().iter().all(|&v| v == [0; 4]);
        if h[..10] != [30, 0, 0, 0, 30, 0, 0, 0, 1, 0] || !clear {
            return Err(
                format!("R3 prefix overflow emitted partial work h={h:?} clear={clear}").into(),
            );
        }
        println!(
            "r3 smoke prefix_cap={} normal_count={} overflow_header={:?} clear={clear}",
            list.header[1],
            list.header[9],
            &h[..10]
        );
        Ok(())
    }
}

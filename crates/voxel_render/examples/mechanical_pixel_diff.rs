//! 非计时的逐位取证。真实前端及负载通过路径复用，不改正式测量代码。
//! `mechanical_pixel_diff SEED PERIOD W H SHADOW I[,I...] [--archive DIR | --archives TREE_LOG TIGHT_LOG] [--samples N] [--locate N] [--strict]`
//! 默认每个 tick 都绘制两条完整路径，只在指定帧读回。`--locate N` 每个有几何差异的
//! view 另选最多 N 个像素，做盒/掩码因子对照和单代理覆盖实验；这些数据不是正式输出。
#![allow(dead_code)] // 承接同一份示例 ABI，测量器和窗口专用分支在本 binary 不使用。
#![expect(
    clippy::duplicate_mod,
    reason = "基准的私有模块须保持测量指纹不变；仅在旁路探针单独导入同一实现用于四因素着色器，避免复制或改写算法"
)]
use bootstarp_render::{GraphicsOptions, OffscreenDevice, scene::RigidPose};
use glam::{DVec2, DVec3, IVec3};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
};
use voxel::VoxelModel;
use voxel_render::scene::METERS_PER_VOXEL as M;

#[path = "mechanical_replay/cli.rs"]
mod cli;
#[path = "mechanical_replay/logic.rs"]
mod logic;
#[path = "mechanical_replay/targets.rs"]
mod targets;
#[path = "mechanical_replay/timing.rs"]
mod timing;
#[path = "mechanical_replay/tree.rs"]
mod tree;
#[path = "mechanical_replay/view.rs"]
mod view;
#[path = "mechanical_replay/workload.rs"]
mod workload;
pub use view::View;
pub use voxel_render::scene;
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
pub struct Upload {
    pub bytes: u64,
    pub units: u32,
}
pub trait Frontend {
    fn update(
        &mut self,
        g: &OffscreenDevice,
        models: &[VoxelModel],
        dirty: &[usize],
    ) -> Result<Upload>;
    fn prepare(
        &mut self,
        g: &OffscreenDevice,
        poses: &[RigidPose],
        views: &[View; 4],
    ) -> Result<()>;
    fn draw<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>, v: usize) -> u32;
    fn revisions(&self) -> &[u64];
}

// 仅供额外定位 pass：沿用同一个打包器、GPU ABI、相机、闭面表及 WGSL 组合器。
#[path = "mechanical_replay/tree/camera.rs"]
mod camera;
#[path = "../src/gpu/tree64/image.rs"]
mod image;
#[path = "gate_dda_rca/mask.rs"]
mod mask;
#[path = "mechanical_replay/tree/shader.rs"]
mod shader;
#[path = "mechanical_replay/tree/storage.rs"]
mod storage;
#[path = "gate_dda_rca/tight.rs"]
mod tight;

const HELP: &str = "mechanical_pixel_diff SEED PERIOD W H SHADOW I[,I...] [--archive DIR | --archives TREE_LOG TIGHT_LOG] [--samples N] [--locate N] [--strict]\n  帧号为从0开始的绝对逻辑 tick；N=0 可关闭样本/定位。默认只报告差异；--strict 遇任何字节差异或已归档哈希不符即在报告全部帧后非零退出。";
const NAMES: [&str; 7] = [
    "albedo_material",
    "normal_entity",
    "main_d32",
    "csm0_d32",
    "csm1_d32",
    "csm2_d32",
    "lit_witness",
];
struct Args {
    opt: cli::Options,
    frames: BTreeSet<u32>,
    logs: Option<[PathBuf; 2]>,
    samples: usize,
    locate: usize,
    strict: bool,
}
impl Args {
    fn parse() -> Result<Option<Self>> {
        let mut it = std::env::args().skip(1);
        let Some(seed) = it.next() else {
            return Err(HELP.into());
        };
        if matches!(&*seed, "-h" | "--help") {
            println!("{HELP}");
            return Ok(None);
        }
        let period = it.next().ok_or(HELP)?;
        let size = format!("{}x{}", it.next().ok_or(HELP)?, it.next().ok_or(HELP)?);
        let shadow = it.next().ok_or(HELP)?;
        let frames = it
            .next()
            .ok_or(HELP)?
            .split(',')
            .map(str::parse::<u32>)
            .collect::<std::result::Result<BTreeSet<_>, _>>()?;
        let n = frames
            .last()
            .and_then(|x| x.checked_add(1))
            .ok_or("无目标帧或帧索引溢出")?
            .to_string();
        let opt = cli::Options::parse(
            [
                "tree",
                "--mode",
                "audit",
                "--frames",
                &n,
                "--warmup",
                "0",
                "--period",
                &period,
                "--size",
                &size,
                "--shadow-size",
                &shadow,
                "--seed",
                &seed,
            ]
            .into_iter()
            .map(str::to_owned),
        )?
        .ok_or(HELP)?;
        let (mut logs, mut samples, mut locate, mut strict) = (None, 4usize, 0usize, false);
        let mut seen = BTreeSet::new();
        while let Some(flag) = it.next() {
            if !seen.insert(flag.clone()) {
                return Err(format!("重复参数 {flag}").into());
            }
            match flag.as_str() {
                "--strict" => strict = true,
                "--locate" => locate = it.next().ok_or(HELP)?.parse()?,
                "--samples" => samples = it.next().ok_or(HELP)?.parse()?,
                "--archive" if logs.is_none() => {
                    let d = PathBuf::from(it.next().ok_or(HELP)?);
                    let pilot = [d.join("audit-tree.out"), d.join("audit-tree-tight.out")];
                    let measured = [
                        d.join("offscreen-audit-tree.out"),
                        d.join("offscreen-audit-tree-tight.out"),
                    ];
                    logs = Some(
                        match (
                            pilot.iter().all(|f| f.is_file()),
                            measured.iter().all(|f| f.is_file()),
                        ) {
                            (true, false) => pilot,
                            (false, true) => measured,
                            _ => {
                                return Err(format!(
                                    "归档目录 {} 没有唯一的整对日志；可用 --archives 显式指定",
                                    d.display()
                                )
                                .into());
                            }
                        },
                    );
                }
                "--archives" if logs.is_none() => {
                    logs = Some([it.next().ok_or(HELP)?.into(), it.next().ok_or(HELP)?.into()])
                }
                _ => return Err(HELP.into()),
            }
        }
        if samples > 64 || locate > 16 {
            return Err("samples 最大64，locate 每视图最大16；全图比较不限样本数".into());
        }
        Ok(Some(Self {
            opt,
            frames,
            logs,
            samples,
            locate,
            strict,
        }))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Hashes {
    g: u64,
    csm: [u64; 3],
}
fn field<'a>(l: &'a str, key: &str) -> Result<&'a str> {
    l.split_whitespace()
        .filter_map(|w| w.split_once('='))
        .find(|(k, _)| *k == key)
        .map(|(_, v)| v)
        .ok_or_else(|| format!("审计行缺少 {key}").into())
}
fn archive(p: &Path, name: &str, o: &cli::Options, initial: u64) -> Result<BTreeMap<u32, Hashes>> {
    let text = std::fs::read_to_string(p).map_err(|e| format!("读取归档 {}: {e}", p.display()))?;
    let mut setups = text.lines().filter(|l| l.starts_with("setup "));
    let setup = setups.next().ok_or("归档没有 setup")?;
    if setups.next().is_some()
        || field(setup, "path")? != name
        || field(setup, "mode")? != "audit"
        || field(setup, "period")?.parse::<u32>()? != o.period
        || field(setup, "seed")?.parse::<u64>()? != o.seed
        || field(setup, "shadow")?.parse::<u32>()? != o.shadow
        || field(setup, "size")? != format!("{}x{}", o.w, o.h)
        || u64::from_str_radix(field(setup, "initial")?, 16)? != initial
    {
        return Err(format!("归档条件/初始内容不匹配：{}", p.display()).into());
    }
    let mut out = BTreeMap::new();
    for l in text.lines().filter(|l| l.starts_with("audit ")) {
        let c = field(l, "csm_hash")?
            .split(',')
            .map(|s| u64::from_str_radix(s, 16))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let i = field(l, "i")?.parse::<u32>()?;
        if out
            .insert(
                i,
                Hashes {
                    g: u64::from_str_radix(field(l, "g_hash")?, 16)?,
                    csm: c.try_into().map_err(|_| "归档 CSM 层数非3")?,
                },
            )
            .is_some()
        {
            return Err(format!("归档重复帧 {i}").into());
        }
    }
    Ok(out)
}

#[derive(Clone, Copy, Default)]
struct Region {
    base: usize,
    w: usize,
    h: usize,
    bpp: usize,
    pitch: usize,
}
struct Image {
    data: Vec<u8>,
    plane: [Region; 7],
}
impl Image {
    fn read(g: &OffscreenDevice, t: &targets::Targets) -> Result<Self> {
        let mut e = g.device.create_command_encoder(&Default::default());
        let textures = [
            (&t.a.tex, 0, 4),
            (&t.n.tex, 1, 8),
            (&t.z.tex, 2, 4),
            (&t.shadows.tex, 3, 4),
            (&t.lit.tex, 6, 4),
        ];
        let mut plane = [Region::default(); 7];
        let mut total = 0usize;
        for (tex, idx, bpp) in textures {
            let (w, h) = (tex.width() as usize, tex.height() as usize);
            let pitch = (w * bpp).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize);
            for k in 0..tex.depth_or_array_layers() as usize {
                plane[idx + k] = Region {
                    base: total,
                    w,
                    h,
                    bpp,
                    pitch,
                };
                total += pitch * h;
            }
        }
        if total as u64 > g.device.limits().max_buffer_size {
            return Err(format!("读回 {} B 超过单缓冲上限", total).into());
        }
        let b = g.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("non-timed full pixel diff"),
            size: total as _,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        for (tex, idx, _) in textures {
            let r = plane[idx];
            let mut src = tex.as_image_copy();
            if tex.format() == wgpu::TextureFormat::Depth32Float {
                src.aspect = wgpu::TextureAspect::DepthOnly;
            }
            e.copy_texture_to_buffer(
                src,
                wgpu::TexelCopyBufferInfo {
                    buffer: &b,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: r.base as _,
                        bytes_per_row: Some(r.pitch as _),
                        rows_per_image: Some(r.h as _),
                    },
                },
                tex.size(),
            );
        }
        let sub = g
            .queue
            .submit([e.finish()])
            .ok_or("pixel diff readback submission failed")?;
        Ok(Self {
            data: timing::read_buffer(g, &b, sub)?,
            plane,
        })
    }
    fn p(&self, k: usize, x: usize, y: usize) -> &[u8] {
        let r = self.plane[k];
        let i = r.base + y * r.pitch + x * r.bpp;
        &self.data[i..i + r.bpp]
    }
    fn z(&self, v: usize, x: usize, y: usize) -> f32 {
        f32::from_le_bytes(self.p(v + 2, x, y).try_into().unwrap())
    }
    fn obj(&self, x: usize, y: usize) -> f64 {
        half(u16::from_le_bytes(self.p(1, x, y)[6..].try_into().unwrap()))
    }
    fn hashes(&self) -> Hashes {
        let mut h = view::OFFSET;
        let r = self.plane[0];
        for y in 0..r.h {
            for x in 0..r.w {
                for k in 0..3 {
                    h = view::mix(h, self.p(k, x, y));
                }
            }
        }
        Hashes {
            g: h,
            csm: std::array::from_fn(|i| self.hash(i + 3)),
        }
    }
    fn hash(&self, k: usize) -> u64 {
        let r = self.plane[k];
        (0..r.h).fold(view::OFFSET, |h, y| {
            let i = r.base + y * r.pitch;
            view::mix(h, &self.data[i..i + r.w * r.bpp])
        })
    }
}
fn half(u: u16) -> f64 {
    let e = (u >> 10) & 31;
    let f = f64::from(u & 1023);
    let m = match e {
        0 => f * 2f64.powi(-24),
        31 if f == 0. => f64::INFINITY,
        31 => f64::NAN,
        _ => (1. + f / 1024.) * 2f64.powi(i32::from(e) - 15),
    };
    if u & 0x8000 != 0 { -m } else { m }
}
// 单调编码将 -0/+0 重合；存储位差仍单独计，UNORM 的一个码位记作 1 LSB。
fn order(u: u32, sign: u32) -> u32 {
    if u & sign == 0 {
        sign + u
    } else {
        sign - (u & (sign - 1))
    }
}
fn component(k: usize, p: &[u8], c: usize) -> (f64, u32) {
    match k {
        0 | 6 => (f64::from(p[c]) / 255., u32::from(p[c])),
        1 => {
            let u = u16::from_le_bytes(p[c * 2..c * 2 + 2].try_into().unwrap());
            (half(u), order(u32::from(u), 1 << 15))
        }
        _ => {
            let u = u32::from_le_bytes(p.try_into().unwrap());
            (f64::from(f32::from_bits(u)), order(u, 1 << 31))
        }
    }
}
#[derive(Default)]
struct Count {
    mismatch: u64,
    shared: u64,
    shared_diff: u64,
    miss_diff: u64,
    left: u64,
    right: u64,
    max_abs: f64,
    max_ulp: u32,
}
type Coord = (usize, usize, usize); // view,x,y
fn compare(
    i: u32,
    im: [&Image; 2],
    samples: usize,
    locate: usize,
) -> Result<(u64, BTreeSet<Coord>)> {
    let [a, b] = im;
    let mut total = 0;
    let mut coords = BTreeSet::new();
    let mut chosen = [0usize; 4];
    for (k, name) in NAMES.iter().enumerate() {
        let r = a.plane[k];
        let v = if (3..=5).contains(&k) { k - 2 } else { 0 };
        let mut s = Count::default();
        for y in 0..r.h {
            for x in 0..r.w {
                let p = a.p(k, x, y);
                let q = b.p(k, x, y);
                let (za, zb) = (a.z(v, x, y), b.z(v, x, y));
                if ![za, zb]
                    .iter()
                    .all(|z| z.is_finite() && (0.0..=1.0).contains(z))
                {
                    return Err(format!("非法 D32：frame={i} view={v} {x},{y} {za} {zb}").into());
                }
                let (left, right) = (za > 0., zb > 0.);
                s.shared += u64::from(left && right);
                s.left += u64::from(left && !right);
                s.right += u64::from(!left && right);
                if p == q {
                    continue;
                }
                s.mismatch += 1;
                s.shared_diff += u64::from(left && right);
                s.miss_diff += u64::from(!left && !right);
                if left && right {
                    for c in 0..if matches!(k, 0 | 1 | 6) { 4 } else { 1 } {
                        let (pa, oa) = component(k, p, c);
                        let (pb, ob) = component(k, q, c);
                        if !(pa.is_finite() && pb.is_finite()) {
                            return Err("非有限 G-buffer 值".into());
                        }
                        s.max_abs = s.max_abs.max((pa - pb).abs());
                        s.max_ulp = s.max_ulp.max(oa.abs_diff(ob));
                    }
                }
                if s.mismatch <= samples as u64 {
                    let owner = if v == 0 {
                        format!(
                            "obj1={}/{} mat={}/{}",
                            a.obj(x, y),
                            b.obj(x, y),
                            a.p(0, x, y)[3],
                            b.p(0, x, y)[3]
                        )
                    } else {
                        "obj1=not_in_shadow_D32".to_string()
                    };
                    println!(
                        "pixel i={i} target={name} view={v} xy={x},{y} raw={p:02x?} tight={q:02x?} z={za:.9}/{zb:.9} bits={:08x}/{:08x} {owner}",
                        za.to_bits(),
                        zb.to_bits()
                    );
                }
                if k != 6 && chosen[v] < locate && coords.insert((v, x, y)) {
                    chosen[v] += 1;
                }
            }
        }
        println!(
            "diff i={i} target={name} size={}x{} mismatch={} shared_hits={} raw_only_hits={} tight_only_hits={} both_hit_mismatch={} both_miss_mismatch={} shared_max_abs={:.12e} shared_max_{}={} raw_hash={:016x} tight_hash={:016x}",
            r.w,
            r.h,
            s.mismatch,
            s.shared,
            s.left,
            s.right,
            s.shared_diff,
            s.miss_diff,
            s.max_abs,
            if matches!(k, 0 | 6) { "lsb" } else { "ulp" },
            s.max_ulp,
            a.hash(k),
            b.hash(k)
        );
        total += s.mismatch;
    }
    Ok((total, coords))
}
fn render(
    g: &OffscreenDevice,
    f: &mut dyn Frontend,
    t: &targets::Targets,
    light: &targets::Lighting,
    poses: &[RigidPose],
    views: &[View; 4],
    splits: [f32; 3],
) -> Result<()> {
    f.prepare(g, poses, views)?;
    t.write(g, views, splits);
    let mut e = g.device.create_command_encoder(&Default::default());
    for v in [1, 2, 3, 0] {
        if t.geometry(&mut e, f, v) != 31 {
            return Err("正式树未发出31个实体 draw".into());
        }
    }
    t.resolve(&mut e, light);
    let sub = g
        .queue
        .submit([e.finish()])
        .ok_or("pixel diff draw submission failed")?;
    timing::wait(g, sub)
}
fn main() -> Result<()> {
    let Some(args) = Args::parse()? else {
        return Ok(());
    };
    let o = &args.opt;
    let g = OffscreenDevice::new_blocking(GraphicsOptions::strict_vulkan())?;
    if [o.w, o.h, o.shadow]
        .iter()
        .any(|&n| n > g.device.limits().max_texture_dimension_2d)
    {
        return Err("纹理尺寸超过设备能力".into());
    }
    let world = workload::World::new(o.seed)?;
    let initial = world.initial_hash();
    let mut models = world.models.clone();
    if models.len() != 31 {
        return Err("模型不是31实体".into());
    }
    let mut logic = logic::Logic::spawn(world)?;
    let logs = args
        .logs
        .as_ref()
        .map(|p| -> Result<_> {
            Ok([
                archive(&p[0], "tree", o, initial)?,
                archive(&p[1], "tree-tight", o, initial)?,
            ])
        })
        .transpose()?;
    let mut paths = [
        tree::create(&g, &models, false)?,
        tree::create(&g, &models, true)?,
    ];
    let light = targets::Lighting::new(&g.device, None);
    let t = targets::Targets::new(&g.device, o, &light);
    let sub = g
        .queue
        .submit([])
        .ok_or("pixel diff upload submission failed")?;
    timing::wait(&g, sub)?;
    println!(
        "pixel_diff non_timed=true render_every_tick=true seed={} period={} size={}x{} shadow={} frames={:?} initial={initial:016x} adapter={:?} samples={} locate={} strict={}",
        o.seed,
        o.period,
        o.w,
        o.h,
        o.shadow,
        args.frames,
        g.adapter_info,
        args.samples,
        args.locate,
        args.strict
    );
    let (mut mismatch, mut archive_errors) = (0u64, 0usize);
    let mut programs = None;
    for i in 0..o.frames {
        logic.request(i)?;
        let motion = workload::motion(i, o.period);
        let event = logic.install(i, &mut models)?;
        if let Some((ev, _)) = &event {
            for p in &mut paths {
                let u = p.update(&g, &models, &ev.entities)?;
                if u.units != ev.entities.len() as u32 || u.bytes == 0 {
                    return Err("诊断回放未真实上传新整组".into());
                }
            }
        }
        let rev: Vec<_> = models.iter().map(VoxelModel::version).collect();
        if paths.iter().any(|p| p.revisions() != rev.as_slice()) {
            return Err(format!("实体版本不齐 tick={i}").into());
        }
        let (views, splits) = view::views(
            &motion,
            view::scene_bounds(&motion, &models)?,
            o.w,
            o.h,
            o.shadow,
        );
        let selected = args.frames.contains(&i);
        let mut captures = Vec::new();
        for p in &mut paths {
            render(&g, p.as_mut(), &t, &light, &motion.poses, &views, splits)?;
            if selected {
                captures.push(Image::read(&g, &t)?);
            }
        }
        if !selected {
            continue;
        }
        println!(
            "frame i={i} phase={} pose_input_hash={:016x} vp_hash={:016x} revisions_hash={:016x} edit_hash={:016x}",
            motion.phase,
            motion.hash,
            view::hash_views(&views, splits),
            rev.iter()
                .fold(view::OFFSET, |h, r| view::mix(h, &r.to_le_bytes())),
            event.as_ref().map_or(0, |(e, _)| e.hash)
        );
        for (k, im) in captures.iter().enumerate() {
            let h = im.hashes();
            let expected = logs.as_ref().and_then(|r| r[k].get(&i));
            let ok = expected.map(|e| *e == h);
            archive_errors += usize::from(ok == Some(false));
            println!(
                "audit_hash i={i} path={} g_hash={:016x} csm_hash={:016x},{:016x},{:016x} archive={} expected={expected:016x?}",
                if k == 0 { "tree" } else { "tree-tight" },
                h.g,
                h.csm[0],
                h.csm[1],
                h.csm[2],
                match ok {
                    None if logs.is_none() => "not_supplied",
                    None => "frame_not_archived",
                    Some(true) => "match",
                    Some(false) => "MISMATCH",
                }
            );
        }
        let ims = [&captures[0], &captures[1]];
        let (changed, coords) = compare(i, ims, args.samples, args.locate)?;
        mismatch += changed;
        if !coords.is_empty() {
            let programs = programs.get_or_insert_with(|| Programs::new(&g.device));
            locate_frame(
                &g,
                programs,
                i,
                SceneInputs {
                    models: &models,
                    poses: &motion.poses,
                    views: &views,
                },
                ims,
                &coords,
            )?;
        }
    }
    logic.close()?;
    println!(
        "result non_timed=true mismatch_target_pixels_sum={mismatch} archive_errors={archive_errors} strict={}",
        args.strict
    );
    if args.strict && (mismatch != 0 || archive_errors != 0) {
        Err("严格逐位/归档校验失败（差异已全部报告）".into())
    } else {
        Ok(())
    }
}

// 非正式局部消融：改变且只改变 bbox 和 mask 这两个候选因素；另加 flat 证据载荷。
// 不清改体素、位姿、视口、投影、代理路径、near 选择、DDA 或深度比较。
const MODES: [&str; 4] = ["raw", "tight_box_only", "mask_only", "tight_box_mask"];
fn once(s: &str, from: &str, to: &str) -> String {
    assert_eq!(
        s.matches(from).count(),
        1,
        "probe source anchor changed: {from}"
    );
    s.replacen(from, to, 1)
}
fn evidence_source(mode: usize) -> String {
    let mut s = shader::source(false);
    if mode & 2 != 0 {
        s = mask::shader(&s);
    }
    if mode & 1 != 0 {
        s = tight::shader(&s);
    }
    if mode == 3 {
        assert_eq!(
            s,
            shader::source(true),
            "2x2 endpoint differs from production before instrumentation"
        );
    }
    s = once(
        &s,
        "@location(2) @interpolate(flat) back: u32,",
        "@location(2) @interpolate(flat) back: u32,\n    @location(3) @interpolate(flat) path_index:u32, @location(4) @interpolate(flat) tri:u32,",
    );
    s = once(
        &s,
        "return Proxy(raster,vec4i(origin,edge),id,u32(back));",
        "return Proxy(raster,vec4i(origin,edge),id,u32(back),instance,vertex/3u);",
    );
    s = once(
        &s,
        "struct Surface { material: u32, normal: vec3f, depth: f32 };",
        "struct Surface { material: u32, normal: vec3f, depth: f32, voxel:vec3i, symbol:u32 };",
    );
    s = once(
        &s,
        "return Surface(hit.symbol >> 5u, hit.normal, q.z / q.w);",
        "return Surface(hit.symbol >> 5u, hit.normal, q.z / q.w, hit.voxel, hit.symbol);",
    );
    s.push_str(r#"
struct Witness { @location(0) ids:vec4u, @location(1) words:vec4u, @builtin(frag_depth) depth:f32 };
fn ids(i:Proxy, z:f32)->vec4u {
    return vec4u(f.screen.w,i.path_index,(i.leaf<<8u)|(firstTrailingBit(u32(i.box.w))<<4u)|i.tri,bitcast<u32>(z));
}
@fragment fn witness(i:Proxy,@builtin(front_facing) front:bool)->Witness {
    let h=replay_surface(i,front);
    return Witness(ids(i,h.depth),vec4u(bitcast<vec3u>(h.voxel),h.symbol|(face_code(h.normal)<<16u)),h.depth);
}
@fragment fn raster_only(i:Proxy,@builtin(front_facing) front:bool)->Witness {
    if front==(i.back!=0u) {discard;}
    // 只问这一条指定 path 的选定三角形能否启动 FS。不把本深度当作几何命中。
    return Witness(ids(i,1.),vec4u(bitcast<vec3u>(i.box.xyz),u32(i.box.w)),1.);
}
"#);
    s
}
struct Programs {
    group: wgpu::BindGroupLayout,
    pipe: [[wgpu::RenderPipeline; 2]; 4],
}
impl Programs {
    fn new(d: &wgpu::Device) -> Self {
        let group = shader::bindings(d, true);
        let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pixel diagnosis: shared storage ABI"),
            bind_group_layouts: &[Some(&group)],
            immediate_size: 0,
        });
        let targets = [wgpu::TextureFormat::Rgba32Uint; 2].map(|f| {
            Some(wgpu::ColorTargetState {
                format: f,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })
        });
        let pipe = std::array::from_fn(|m| {
            let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(MODES[m]),
                source: wgpu::ShaderSource::Wgsl(evidence_source(m).into()),
            });
            std::array::from_fn(|coverage| {
                d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("non-timed per-path witness"),
                    layout: Some(&pl),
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
                        format: wgpu::TextureFormat::Depth32Float,
                        depth_write_enabled: Some(true),
                        depth_compare: Some(wgpu::CompareFunction::Greater),
                        stencil: Default::default(),
                        bias: Default::default(),
                    }),
                    multisample: Default::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: &module,
                        entry_point: Some(if coverage == 0 {
                            "witness"
                        } else {
                            "raster_only"
                        }),
                        compilation_options: Default::default(),
                        targets: &targets,
                    }),
                    multiview_mask: None,
                    cache: None,
                })
            })
        });
        Self { group, pipe }
    }
}
struct Resources {
    ents: Vec<storage::Resident>,
    stride: u32,
    _frame: wgpu::Buffer,
}
impl Resources {
    fn new(
        g: &OffscreenDevice,
        p: &Programs,
        m: &[VoxelModel],
        poses: &[RigidPose],
        views: &[View; 4],
    ) -> Result<Self> {
        let limit = storage::limit(&g.device)?;
        let stride = size_of::<camera::Frame>()
            .next_multiple_of(g.device.limits().min_uniform_buffer_offset_alignment as usize);
        let mut data = vec![0u8; stride * 4 * m.len()];
        let frame = g.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pixel probe view/entity uniforms"),
            size: data.len() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut ents = Vec::with_capacity(m.len());
        for (i, model) in m.iter().enumerate() {
            let part = storage::Compiled::new(&model.snapshot(), true, limit)?;
            let (ent, _) = storage::Resident::new(g, &p.group, &frame, &part, limit);
            for (j, v) in views.iter().enumerate() {
                let u = camera::frame(v, poses[i], i as u32, &ent.geometry)?;
                let a = stride * (m.len() * j + i);
                data[a..a + size_of::<camera::Frame>()].copy_from_slice(bytemuck::bytes_of(&u));
            }
            ents.push(ent);
        }
        g.queue.write_buffer(&frame, 0, &data);
        Ok(Self {
            ents,
            stride: stride as u32,
            _frame: frame,
        })
    }
}
struct Canvas {
    color: [wgpu::Texture; 2],
    color_views: [wgpu::TextureView; 2],
    depth: wgpu::TextureView,
}
impl Canvas {
    fn new(d: &wgpu::Device, v: &View) -> Self {
        let tex = |f| {
            d.create_texture(&wgpu::TextureDescriptor {
                label: Some("exact viewport 1-pixel scissored evidence"),
                size: wgpu::Extent3d {
                    width: v.width,
                    height: v.height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: f,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        };
        let color = std::array::from_fn(|_| tex(wgpu::TextureFormat::Rgba32Uint));
        let color_views = std::array::from_fn(|i| color[i].create_view(&Default::default()));
        let depth = tex(wgpu::TextureFormat::Depth32Float).create_view(&Default::default());
        Self {
            color,
            color_views,
            depth,
        }
    }
}
#[derive(Clone, Copy)]
struct Query {
    mode: usize,
    coverage: bool,
    only: Option<(usize, u32)>,
}
#[derive(Clone, Copy, Debug)]
struct Hit {
    obj1: u32,
    path: u32,
    leaf: u32,
    tri: u32,
    edge: i32,
    z: u32,
    cell: [i32; 3],
    word: u32,
}
impl Hit {
    fn decode(p: &[u8]) -> Self {
        let u: [u32; 8] =
            std::array::from_fn(|i| u32::from_le_bytes(p[i * 4..i * 4 + 4].try_into().unwrap()));
        Self {
            obj1: u[0],
            path: u[1],
            leaf: u[2] >> 8,
            tri: u[2] & 15,
            edge: 1 << ((u[2] >> 4) & 15),
            z: u[3],
            cell: [u[4] as i32, u[5] as i32, u[6] as i32],
            word: u[7],
        }
    }
    fn compact(self) -> String {
        if self.obj1 == 0 {
            "miss".into()
        } else {
            format!(
                "e{}:p{}:leaf{}:tri{}:edge{}:cell{:?}:symbol{}:face{}:z{:08x}",
                self.obj1 - 1,
                self.path,
                self.leaf,
                self.tri,
                self.edge,
                self.cell,
                self.word & 65535,
                self.word >> 16,
                self.z
            )
        }
    }
}
fn probe(
    g: &OffscreenDevice,
    p: &Programs,
    r: &Resources,
    c: &Canvas,
    coord: Coord,
    qs: &[Query],
) -> Result<Vec<Hit>> {
    let (v, x, y) = coord;
    let buf = g.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("probe outputs only; no sample subsampling in full diff"),
        size: qs.len() as u64 * 32,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut e = g.device.create_command_encoder(&Default::default());
    for (j, q) in qs.iter().enumerate() {
        let colors = c.color_views.each_ref().map(|v| {
            Some(wgpu::RenderPassColorAttachment {
                view: v,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })
        });
        {
            let mut pass = e.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(MODES[q.mode]),
                color_attachments: &colors,
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &c.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_scissor_rect(x as _, y as _, 1, 1);
            pass.set_pipeline(&p.pipe[q.mode][usize::from(q.coverage)]);
            for (i, a) in r.ents.iter().enumerate() {
                let instances = if let Some((id, path)) = q.only {
                    if id != i {
                        continue;
                    }
                    if path >= a.geometry.proxies {
                        return Err("probe instance out of range".into());
                    }
                    path..path + 1
                } else {
                    0..a.geometry.proxies
                };
                pass.set_bind_group(0, &a.group, &[((v * r.ents.len() + i) as u32) * r.stride]);
                pass.draw(0..36, instances);
            }
        }
        for (k, t) in c.color.iter().enumerate() {
            let mut src = t.as_image_copy();
            src.origin = wgpu::Origin3d {
                x: x as _,
                y: y as _,
                z: 0,
            };
            e.copy_texture_to_buffer(
                src,
                wgpu::TexelCopyBufferInfo {
                    buffer: &buf,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: (j * 32 + k * 16) as _,
                        bytes_per_row: None,
                        rows_per_image: None,
                    },
                },
                wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
            );
        }
    }
    let sub = g
        .queue
        .submit([e.finish()])
        .ok_or("pixel diff probe readback submission failed")?;
    let bytes = timing::read_buffer(g, &buf, sub)?;
    let (hits, rest) = bytes.as_chunks::<32>();
    if !rest.is_empty() {
        return Err("探针的命中记录没有按 32 字节对齐".into());
    }
    Ok(hits.iter().map(|p| Hit::decode(p)).collect())
}

// f64 几何证据：有向距离单位为原视口像素，正数在该三角形内。不是固定点光栅的
// 软件模拟，也不是放宽比较阈值；跨眼平面时只报告 GPU 的实际 coverage 结果。
fn margin(
    m: &VoxelModel,
    pose: RigidPose,
    v: &View,
    x: usize,
    y: usize,
    hit: Hit,
    tight_box: bool,
) -> Option<(usize, f64)> {
    let edge = hit.edge;
    let cell = IVec3::from_array(hit.cell);
    let base = cell.div_euclid(IVec3::splat(edge)) * edge;
    let (mut lo, mut hi) = (DVec3::ZERO, DVec3::splat(edge as f64));
    if tight_box && edge == 4 {
        let (mut l, mut h) = (IVec3::splat(4), IVec3::ZERO);
        for z in 0..4 {
            for y in 0..4 {
                for x in 0..4 {
                    let d = IVec3::new(x, y, z);
                    if !m.symbol_at(base + d).is_air() {
                        l = l.min(d);
                        h = h.max(d + 1);
                    }
                }
            }
        }
        lo = (l.as_dvec3() - 0.03125).max(DVec3::ZERO);
        hi = (h.as_dvec3() + 0.03125).min(DVec3::splat(4.));
    }
    let local_dir = pose.rotation().conjugate() * v.forward;
    let relative = base.as_dvec3() - pose.inverse_point(v.eye) / M;
    let back = local_dir.dot(relative) + (edge as f64) * local_dir.min(DVec3::ZERO).element_sum()
        <= v.near / M + 4.0e-7 * local_dir.abs().dot(relative.abs() + edge as f64).max(1.);
    let uv = [(0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1)];
    let ctr = DVec2::new(x as f64 + 0.5, y as f64 + 0.5);
    let mut best = None;
    for tri in 0..12 {
        let face = tri / 2;
        let a = face / 2;
        let pos = face % 2 != 0;
        let mut p = [DVec2::ZERO; 3];
        for j in 0..3 {
            let (u, w) = uv[(3 * tri + j) % 6];
            let mut bit = [0; 3];
            bit[a] = i32::from(pos);
            bit[(a + 1) % 3] = if pos { u } else { w };
            bit[(a + 2) % 3] = if pos { w } else { u };
            let grid = base.as_dvec3()
                + DVec3::from_array(std::array::from_fn(
                    |k| if bit[k] == 0 { lo[k] } else { hi[k] },
                ));
            let q = v.vp * pose.transform_point(grid * M).extend(1.);
            if q.w <= 0. {
                return None;
            }
            p[j] = DVec2::new(
                (q.x / q.w + 1.) * 0.5 * f64::from(v.width),
                (1. - q.y / q.w) * 0.5 * f64::from(v.height),
            );
        }
        let cross = |e: DVec2, f: DVec2| e.x * f.y - e.y * f.x;
        let orient = cross(p[1] - p[0], p[2] - p[0]);
        if orient == 0. || (orient < 0.) == back {
            continue;
        }
        let d = (0..3)
            .map(|j| {
                let e = p[(j + 1) % 3] - p[j];
                orient.signum() * cross(e, ctr - p[j]) / e.length()
            })
            .fold(f64::INFINITY, f64::min);
        if best.is_none_or(|(_, b)| d > b) {
            best = Some((tri, d));
        }
    }
    best
}
struct SceneInputs<'a> {
    models: &'a [VoxelModel],
    poses: &'a [RigidPose],
    views: &'a [View; 4],
}
fn locate_frame(
    g: &OffscreenDevice,
    p: &Programs,
    frame: u32,
    input: SceneInputs<'_>,
    im: [&Image; 2],
    coords: &BTreeSet<Coord>,
) -> Result<()> {
    let SceneInputs {
        models: m,
        poses,
        views,
    } = input;
    let res = Resources::new(g, p, m, poses, views)?;
    for (v, view) in views.iter().enumerate() {
        if !coords.iter().any(|c| c.0 == v) {
            continue;
        }
        let canvas = Canvas::new(&g.device, view);
        for &coord in coords.iter().filter(|c| c.0 == v) {
            let (_, x, y) = coord;
            let scene: Vec<_> = (0..4)
                .map(|mode| Query {
                    mode,
                    coverage: false,
                    only: None,
                })
                .collect();
            let h = probe(g, p, &res, &canvas, coord, &scene)?;
            let baseline = [im[0].z(v, x, y).to_bits(), im[1].z(v, x, y).to_bits()];
            let depth_ok = baseline == [h[0].z, h[3].z];
            let primary_id_mat_ok = v != 0
                || [0usize, 1].into_iter().all(|j| {
                    let a = h[j * 3];
                    f64::from(a.obj1) == im[j].obj(x, y)
                        && ((a.word & 65535) >> 5) == u32::from(im[j].p(0, x, y)[3])
                });
            println!(
                "locate i={frame} view={v} xy={x},{y} authoritative_depth={:08x}/{:08x} probe_endpoints_reproduce_depth={depth_ok} primary_identity_material_agree={primary_id_mat_ok} raw={} box_only={} mask_only={} both={}",
                baseline[0],
                baseline[1],
                h[0].compact(),
                h[1].compact(),
                h[2].compact(),
                h[3].compact()
            );
            if depth_ok && primary_id_mat_ok && baseline[0] != baseline[1] {
                println!(
                    "factor i={frame} view={v} xy={x},{y} exact_depth_delta_box_at_mask0={} box_at_mask1={} mask_at_box0={} mask_at_box1={}",
                    h[0].z != h[1].z,
                    h[2].z != h[3].z,
                    h[0].z != h[2].z,
                    h[1].z != h[3].z
                );
            } else {
                println!(
                    "factor i={frame} view={v} xy={x},{y} depth_attribution=not_applicable_or_endpoint_not_reproduced"
                );
            }
            let mut paths = BTreeMap::new();
            for r in &h {
                if r.obj1 != 0 {
                    paths.entry(((r.obj1 - 1) as usize, r.path)).or_insert(*r);
                }
            }
            for (only, winning) in paths {
                let mut qs = vec![
                    Query {
                        mode: 0,
                        coverage: true,
                        only: Some(only),
                    },
                    Query {
                        mode: 1,
                        coverage: true,
                        only: Some(only),
                    },
                ];
                qs.extend((0..4).map(|mode| Query {
                    mode,
                    coverage: false,
                    only: Some(only),
                }));
                let a = probe(g, p, &res, &canvas, coord, &qs)?;
                let e = only.0;
                let uv = DVec3::new(
                    (x as f64 + 0.5) * 2. / f64::from(view.width) - 1.,
                    1. - (y as f64 + 0.5) * 2. / f64::from(view.height),
                    f64::from(f32::from_bits(winning.z)),
                );
                let q = view.vp.inverse() * uv.extend(1.);
                let world = q.truncate() / q.w;
                let margins =
                    [false, true].map(|b| margin(&m[e], poses[e], view, x, y, winning, b));
                let raster = [a[0], a[1]].map(|r| {
                    if r.obj1 == 0 {
                        None
                    } else {
                        Some((r.tri, r.cell, r.edge))
                    }
                });
                println!(
                    "path_probe i={frame} view={v} xy={x},{y} entity0={e} revision={} path={} raster_raw_tight(tri,origin,edge)={raster:?} nearest_f64_projected_tri_signed_edge_px={margins:?} hit_raw={} hit_box_only={} hit_mask_only={} hit_both={} unprojected_world_m={world:.9?} local_voxel_point={:.9?} source_symbol={}",
                    m[e].version(),
                    only.1,
                    a[2].compact(),
                    a[3].compact(),
                    a[4].compact(),
                    a[5].compact(),
                    poses[e].inverse_point(world) / M,
                    m[e].symbol_at(IVec3::from_array(winning.cell)).0
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod diagnosis_tests {
    use super::*;
    #[test]
    fn four_factor_shaders_validate() {
        for mode in 0..4 {
            let s = evidence_source(mode);
            let m = naga::front::wgsl::parse_str(&s)
                .unwrap_or_else(|e| panic!("mode={mode}: {}", e.emit_to_string(&s)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&m)
            .unwrap();
        }
    }
    #[test]
    fn half_ulp_signed_zero_and_negative_order() {
        assert_eq!(half(0x3c00), 1.);
        assert_eq!(half(0xbc00), -1.);
        assert_eq!(half(1), 2f64.powi(-24));
        assert_eq!(order(0, 32768), order(32768, 32768));
        assert_eq!(order(0xbc00, 32768).abs_diff(order(0xbc01, 32768)), 1);
    }
}

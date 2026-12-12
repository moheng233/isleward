//! Untimed only. Additional identity/work pass uses the same nearest() as production;
//! the D32 word is copied from the actual production attachment, never reconstructed.
use super::Hdda;
use crate::{
    Frontend, Result, View, cli,
    logic::Logic,
    tape::Tape,
    targets::{Lighting, Targets},
    timing, view, workload,
};
use bootstarp_render::{GraphicsOptions, OffscreenDevice};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufWriter, Write},
    path::PathBuf,
};

#[derive(Default)]
pub struct Options {
    dir: Option<PathBuf>,
    counts: bool,
    new_only: bool,
    ticks: Option<BTreeMap<u32, u8>>,
}
impl Options {
    pub fn active(&self) -> bool {
        self.dir.is_some() || self.counts
    }
    pub fn parse(mut it: impl Iterator<Item = String>) -> Result<(Self, Vec<String>)> {
        let mut s = Self::default();
        let mut rest = vec![];
        while let Some(k) = it.next() {
            match k.as_str() {
                "--counts" if !s.counts => s.counts = true,
                "--probe-new-only" if !s.new_only => s.new_only = true,
                "--probe" if s.dir.is_none() => {
                    s.dir = Some(it.next().ok_or("--probe needs NEW_DIR")?.into())
                }
                "--probe-frames" if s.ticks.is_none() => {
                    let v = it.next().ok_or("missing tick list")?;
                    let mut map = BTreeMap::new();
                    for tok in v.split(',') {
                        let (tick, mask) = if let Some((i, j)) = tok.split_once(':') {
                            let j: u32 = j.parse()?;
                            if j >= 4 {
                                return Err("probe view must be 0..=3".into());
                            }
                            (i.parse()?, 1u8 << j)
                        } else {
                            (tok.parse()?, 15)
                        };
                        let old = map.entry(tick).or_insert(0u8);
                        if *old & mask != 0 {
                            return Err("duplicate tick:view".into());
                        }
                        *old |= mask;
                    }
                    s.ticks = Some(map);
                }
                "--probe" | "--counts" | "--probe-frames" | "--probe-new-only" => {
                    return Err("duplicate probe option".into());
                }
                _ => rest.push(k),
            }
        }
        if !s.active() && s.ticks.is_some() {
            return Err("--probe-frames needs --counts or --probe".into());
        }
        if s.dir.is_some() && s.ticks.is_none() {
            return Err("--probe must explicitly select ticks (large files)".into());
        }
        if s.new_only && s.dir.is_none() {
            return Err("--probe-new-only requires --probe DIR".into());
        }
        Ok((s, rest))
    }
}
pub(super) struct Planes {
    pub w: usize,
    pub h: usize,
    pitch: usize,
    zpitch: usize,
    bytes: Vec<u8>,
}
impl Planes {
    fn at(&self, k: usize, x: usize, y: usize) -> usize {
        k * self.pitch * self.h
            + if k == 2 {
                self.zpitch * y + 4 * x
            } else {
                self.pitch * y + 16 * x
            }
    }
    pub fn word(&self, k: usize, x: usize, y: usize, j: usize) -> u32 {
        let at = self.at(k, x, y) + 4 * j;
        u32::from_le_bytes(self.bytes[at..at + 4].try_into().unwrap())
    }
}
pub(super) fn read(g: &OffscreenDevice, h: &Hdda, t: &Targets, v: usize) -> Result<Planes> {
    let real = if v == 0 { &t.z.tex } else { &t.shadows.tex };
    let (w, hh) = (real.width(), real.height());
    let extent = wgpu::Extent3d {
        width: w,
        height: hh,
        depth_or_array_layers: 1,
    };
    let tex = [
        wgpu::TextureFormat::Rgba32Uint,
        wgpu::TextureFormat::Rgba32Sint,
    ]
    .map(|format| {
        g.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("E1 untimed work/identity"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
    });
    let tv = tex.each_ref().map(|t| t.create_view(&Default::default()));
    let pitch = (16 * w).next_multiple_of(256);
    let zpitch = (4 * w).next_multiple_of(256);
    let one = u64::from(pitch) * u64::from(hh);
    let length =
        2 * one + u64::from(zpitch) * u64::from(hh) * u64::from(real.depth_or_array_layers());
    if length > g.device.limits().max_buffer_size {
        return Err(format!("E1 probe readback exceeds max_buffer_size: {length}").into());
    }
    let buf = g.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("E1 raw integer work, identity & actual D32"),
        size: length,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = g.device.create_command_encoder(&Default::default());
    {
        let colors = tv.each_ref().map(|v| {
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
        let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("E1 full-view untimed probe"),
            color_attachments: &colors,
            ..Default::default()
        });
        h.bind(&mut p, v, h.probe.as_ref().ok_or("probe pipeline missing")?);
    }
    for (k, src) in [&tex[0], &tex[1], real].into_iter().enumerate() {
        let mut s = src.as_image_copy();
        if k == 2 {
            s.aspect = wgpu::TextureAspect::DepthOnly;
        }
        enc.copy_texture_to_buffer(
            s,
            wgpu::TexelCopyBufferInfo {
                buffer: &buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: k as u64 * one,
                    bytes_per_row: Some(if k == 2 { zpitch } else { pitch }),
                    rows_per_image: Some(hh),
                },
            },
            src.size(),
        );
    }
    let sub = g
        .queue
        .submit([enc.finish()])
        .ok_or("HDDA probe readback submission failed")?;
    let mut bytes = timing::read_buffer(g, &buf, sub)?;
    if v > 1 {
        let z = u64::from(zpitch) * u64::from(hh);
        let src = (2 * one + z * (v - 1) as u64) as usize;
        bytes.copy_within(src..src + z as usize, 2 * one as usize);
    }
    Ok(Planes {
        w: w as _,
        h: hh as _,
        pitch: pitch as _,
        zpitch: zpitch as _,
        bytes,
    })
}
struct Hist {
    bins: [BTreeMap<u32, u64>; 6],
    n: u64,
}
impl Hist {
    fn new() -> Self {
        Self {
            bins: std::array::from_fn(|_| BTreeMap::new()),
            n: 0,
        }
    }
    fn add(&mut self, values: [u32; 6]) {
        self.n += 1;
        for (m, k) in self.bins.iter_mut().zip(values) {
            *m.entry(k).or_default() += 1;
        }
    }
    fn show(&self, tick: u32, v: usize, old: bool, class: &str) {
        if self.n == 0 {
            return;
        }
        let q = |m: &BTreeMap<u32, u64>, pct: u64| {
            let rank = (self.n * pct).div_ceil(100);
            let mut n = 0;
            for (&k, &c) in m {
                n += c;
                if n >= rank {
                    return k;
                }
            }
            unreachable!()
        };
        print!(
            "e1_counts i={tick} view={v} old={} class={class} rays={}",
            u8::from(old),
            self.n
        );
        for (name, m) in [
            "node_dir_reads",
            "fine_steps",
            "candidate_entities",
            "leaf_entries",
            "mixed_brick_entries",
            "uniform_entries",
        ]
        .into_iter()
        .zip(&self.bins)
        {
            print!(
                " {name}_p50_p99_max={},{},{}",
                q(m, 50),
                q(m, 99),
                m.last_key_value().unwrap().0
            );
            print!(" {name}_hist=");
            for (j, (value, n)) in m.iter().enumerate() {
                if j != 0 {
                    print!(",");
                }
                print!("{value}:{n}");
            }
        }
        println!();
    }
}
fn consume(p: Planes, o: &Options, i: u32, v: usize, edit: bool, old: bool) -> Result<()> {
    let mut output = if let Some(dir) = &o.dir {
        let file = dir.join(format!("i{i}-{}-v{v}.bin", if old { "old" } else { "new" }));
        let mut w = BufWriter::new(File::create_new(file)?);
        w.write_all(b"MTPXL001")?;
        for word in [
            i,
            v as u32,
            p.w as u32,
            p.h as u32,
            16,
            u32::from(edit) | (u32::from(old) << 1),
        ] {
            w.write_all(&word.to_le_bytes())?;
        }
        Some(w)
    } else {
        None
    };
    let mut hist: [Hist; 4] = std::array::from_fn(|_| Hist::new());
    let id = |x, y| p.word(1, x, y, 3);
    let entity = |a: u32| if a == 0 { 255 } else { (a >> 20) & 31 };
    let mut outline = if o.counts && v == 0 {
        vec![false; p.w * p.h]
    } else {
        vec![]
    };
    if !outline.is_empty() {
        // ±2 px Chebyshev band, including the miss side; other hits/sky are disjoint.
        for y in 0..p.h {
            for x in 0..p.w {
                let s = entity(id(x, y));
                if (x + 1 < p.w && s != entity(id(x + 1, y)))
                    || (y + 1 < p.h && s != entity(id(x, y + 1)))
                {
                    for yy in y.saturating_sub(2)..=(y + 2).min(p.h - 1) {
                        outline[yy * p.w + x.saturating_sub(2)..=yy * p.w + (x + 2).min(p.w - 1)]
                            .fill(true);
                    }
                }
            }
        }
    }
    for y in 0..p.h {
        for x in 0..p.w {
            let tag = id(x, y);
            let z = p.word(2, x, y, 0);
            let hit = tag != 0;
            if hit != (z != 0) || !f32::from_bits(z).is_finite() {
                return Err(format!(
                    "identity/depth disagree at i={i} v={v} x={x} y={y}: tag={tag:08x} D32={z:08x}"
                )
                .into());
            }
            if o.counts {
                let leaf = p.word(0, x, y, 3);
                if leaf == u32::MAX {
                    return Err(format!(
                        "E1 probe leaf count exceeds 65534 at i={i} v={v} x={x} y={y}"
                    )
                    .into());
                }
                let (mixed, uniform) = (leaf & 65535, leaf >> 16);
                let c = [
                    p.word(0, x, y, 0),
                    p.word(0, x, y, 1),
                    p.word(0, x, y, 2),
                    mixed + uniform,
                    mixed,
                    uniform,
                ];
                hist[0].add(c);
                if v == 0 {
                    let class = if outline[y * p.w + x] {
                        3
                    } else if hit {
                        2
                    } else {
                        1
                    };
                    hist[class].add(c);
                }
            }
            if let Some(w) = &mut output {
                let sym = tag as u16;
                let mut b = [0u8; 16];
                b[0] = u8::from(hit);
                b[1] = entity(tag) as u8;
                b[2] = if hit { ((tag >> 16) & 15) as u8 } else { 255 };
                b[3] = (sym >> 5) as u8;
                b[4..6].copy_from_slice(&sym.to_le_bytes());
                for j in 0..3 {
                    let q = i16::try_from(p.word(1, x, y, j) as i32)
                        .map_err(|_| "MTPXL001 local voxel exceeds i16; refusing truncation")?;
                    b[6 + 2 * j..8 + 2 * j].copy_from_slice(&q.to_le_bytes());
                }
                b[12..].copy_from_slice(&z.to_le_bytes());
                w.write_all(&b)?;
            }
        }
    }
    if let Some(mut w) = output {
        w.flush()?;
    }
    if o.counts {
        for (h, c) in hist.iter().zip(["all", "sky", "hit", "outline"]) {
            h.show(i, v, old, c);
        }
    }
    Ok(())
}
fn draw(
    g: &OffscreenDevice,
    h: &Hdda,
    t: &Targets,
    l: &Lighting,
    views: &[View; 4],
    splits: [f32; 3],
) -> Result<wgpu::SubmissionIndex> {
    t.write(g, views, splits);
    let mut e = g.device.create_command_encoder(&Default::default());
    for v in [1, 2, 3, 0] {
        t.geometry(&mut e, h, v);
    }
    t.resolve(&mut e, l);
    g.queue
        .submit([e.finish()])
        .ok_or_else(|| "HDDA probe draw submission failed".into())
}
pub fn run(o: cli::Options, extra: Options, cull: bool) -> Result<()> {
    if o.mode == cli::Mode::Gpu || o.window || o.capture.is_some() {
        return Err(
            "--probe/--counts is untimed offscreen; incompatible with gpu, window, capture".into(),
        );
    }
    if extra
        .ticks
        .as_ref()
        .is_some_and(|t| t.keys().any(|&i| i >= o.total()))
    {
        return Err("probe tick not in replay".into());
    }
    if let Some(dir) = &extra.dir {
        std::fs::create_dir(dir)?;
    }
    let g = OffscreenDevice::new_blocking(GraphicsOptions::strict_vulkan())?;
    let world = workload::World::new(o.seed)?;
    let mut models = world.models.clone();
    let mut tape = Tape::new(&o, &models)?;
    let mut logic = Logic::spawn(world)?;
    let mut h = Hdda::new(&g, &models, cull, true)?;
    let l = Lighting::new(&g.device, None);
    let targets = [
        Targets::new(&g.device, &o, &l),
        Targets::new(&g.device, &o, &l),
    ];
    let mut slots = [None, None];
    for i in 0..o.total() {
        logic.request(i)?;
        let slot = (i % 2) as usize;
        if let Some(s) = slots[slot].take() {
            timing::wait(&g, s)?;
        }
        let t = &targets[slot];
        let motion = workload::motion(i, o.period);
        let event = logic.install(i, &mut models)?.map(|r| r.0);
        let (views, splits) = view::views(
            &motion,
            view::scene_bounds(&motion, &models)?,
            o.w,
            o.h,
            o.shadow,
        );
        let mask = extra
            .ticks
            .as_ref()
            .map_or(if i >= o.warmup { 15 } else { 0 }, |s| {
                s.get(&i).copied().unwrap_or(0)
            });
        if mask != 0 && extra.dir.is_some() && !extra.new_only && event.is_some() {
            h.prepare(&g, &motion.poses, &views)?;
            draw(&g, &h, t, &l, &views, splits)?;
            for v in (0..4).filter(|&v| mask & (1 << v) != 0) {
                consume(read(&g, &h, t, v)?, &extra, i, v, true, true)?;
            }
        }
        if let Some(e) = &event {
            h.update(&g, &models, &e.entities)?;
        }
        if h.revisions()
            .iter()
            .zip(&models)
            .any(|(&a, m)| a != m.version())
        {
            return Err("E1 probe revision drift".into());
        }
        if let Some(tape) = &mut tape {
            tape.frame(i, &motion, &views, splits, event.as_ref(), h.revisions());
        }
        h.prepare(&g, &motion.poses, &views)?;
        slots[slot] = Some(draw(&g, &h, t, &l, &views, splits)?);
        if mask != 0 {
            for v in (0..4).filter(|&v| mask & (1 << v) != 0) {
                consume(read(&g, &h, t, v)?, &extra, i, v, event.is_some(), false)?;
            }
        }
    }
    for s in slots.into_iter().flatten() {
        timing::wait(&g, s)?;
    }
    logic.close()?;
    if let Some(t) = tape {
        t.finish()?;
    }
    Ok(())
}

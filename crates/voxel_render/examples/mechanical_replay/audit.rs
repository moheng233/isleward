//! 只供独立 audit 回放。真读回整主画面、三个阴影层、最终光照；不参与性能窗口。
use crate::{
    Result,
    cli::Options,
    targets::Targets,
    timing,
    view::{OFFSET, mix},
};
use bootstarp_render::OffscreenDevice;
use std::{io::Write, path::Path};

pub fn checkpoint(i: u32, o: &Options) -> bool {
    let q = o.period / 4;
    let f = i % q;
    // 不根据可见性更换测量镜头。每阶段起始、中段、末段和中段的实际编辑事件。
    i == o.warmup
        || i + 1 == o.total()
        || f == 0
        || f == q / 2
        || f == q - 1
        || (f >= q / 2 && f < q / 2 + 3 && i % 3 == 2)
}
struct Region {
    at: usize,
    pitch: usize,
    w: usize,
    h: usize,
    bpp: usize,
    layers: usize,
}
impl Region {
    fn slice<'a>(&self, data: &'a [u8], x: usize, y: usize, z: usize) -> &'a [u8] {
        let a = self.at + ((z * self.h + y) * self.pitch) + x * self.bpp;
        &data[a..a + self.bpp]
    }
}

pub struct Readout {
    data: Vec<u8>,
    r: [Region; 5],
}
impl Readout {
    pub fn get(g: &OffscreenDevice, t: &Targets) -> Result<Self> {
        let textures = [
            (&t.a.tex, 4usize),
            (&t.n.tex, 8),
            (&t.z.tex, 4),
            (&t.shadows.tex, 4),
            (&t.lit.tex, 4),
        ];
        let mut size = 0;
        let r = textures.map(|(t, bpp)| {
            let (w, h, layers) = (
                t.width() as usize,
                t.height() as usize,
                t.depth_or_array_layers() as usize,
            );
            let pitch = (w * bpp).next_multiple_of(256);
            let at = size;
            size += pitch * h * layers;
            Region {
                at,
                pitch,
                w,
                h,
                bpp,
                layers,
            }
        });
        if size as u64 > g.device.limits().max_buffer_size {
            return Err(format!("审计平面需要 {size} B，超过单缓冲设备限制").into());
        }
        let b = g.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("audit-only six depth/ID/lighting planes"),
            size: size as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut e = g.device.create_command_encoder(&Default::default());
        for ((t, _), r) in textures.iter().zip(&r) {
            let mut src = t.as_image_copy();
            if t.format() == wgpu::TextureFormat::Depth32Float {
                src.aspect = wgpu::TextureAspect::DepthOnly;
            }
            e.copy_texture_to_buffer(
                src,
                wgpu::TexelCopyBufferInfo {
                    buffer: &b,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: r.at as _,
                        bytes_per_row: Some(r.pitch as _),
                        rows_per_image: Some(r.h as _),
                    },
                },
                t.size(),
            );
        }
        let sub = g
            .queue
            .submit([e.finish()])
            .ok_or("replay audit readback submission failed")?;
        Ok(Self {
            data: timing::read_buffer(g, &b, sub)?,
            r,
        })
    }
    fn value(&self, i: usize, x: usize, y: usize, z: usize) -> &[u8] {
        self.r[i].slice(&self.data, x, y, z)
    }
    fn depth(&self, i: usize, x: usize, y: usize, z: usize) -> f32 {
        f32::from_le_bytes(self.value(i, x, y, z).try_into().unwrap())
    }
    fn obj(&self, x: usize, y: usize) -> Result<u8> {
        let w = self.value(1, x, y, 0);
        let half = u16::from_le_bytes([w[6], w[7]]);
        if half == 0 {
            return Ok(0);
        }
        let e = i32::from(half >> 10) - 15;
        if !(0..=4).contains(&e) {
            return Err(format!("非法刚体半精度编号 {half:04x} ({x},{y})").into());
        }
        let val = (1024 + u32::from(half & 1023)) >> (10 - e);
        if !(1..=31).contains(&val) || ((val << (10 - e)) != (1024 + u32::from(half & 1023))) {
            return Err("未写入整数物体编号".into());
        }
        Ok(val as u8)
    }
    pub fn inspect(
        &self,
        i: u32,
        phase: &str,
        capture: Option<&Path>,
        picture: bool,
    ) -> Result<()> {
        let mut ids = 0u32;
        let mut hits = 0u64;
        let mut sha = [OFFSET; 3];
        let mut csm = [0u64; 3];
        let mut pcs = [0u64; 3];
        let mut recv = [0u64; 3];
        let mut shade = [0u64; 3];
        let mut main_hash = OFFSET;
        for y in 0..self.r[0].h {
            for x in 0..self.r[0].w {
                let z = self.depth(2, x, y, 0);
                let id = self.obj(x, y)?;
                let a = self.value(0, x, y, 0);
                let lit = self.value(4, x, y, 0);
                if !z.is_finite()
                    || !(0.0..=1.0).contains(&z)
                    || (z == 0.) != (id == 0)
                    || (z == 0.) != (lit[3] == 0)
                {
                    return Err(format!(
                        "G-buffer/resolve 前景不一致 i={i} pixel={x},{y} z={z} id={id} witness={}",
                        lit[3]
                    )
                    .into());
                }
                if id != 0 {
                    let tag = lit[3] - 1;
                    let k = (tag / 5) as usize;
                    if k > 2 {
                        return Err("错误的级联标签".into());
                    }
                    recv[k] += 1;
                    shade[k] += u64::from(tag % 5 > 0);
                    hits += 1;
                    ids |= 1 << (id - 1);
                }
                main_hash = mix(
                    mix(mix(main_hash, a), self.value(1, x, y, 0)),
                    self.value(2, x, y, 0),
                );
            }
        }
        for k in 0..3 {
            for y in 0..self.r[3].h {
                for x in 0..self.r[3].w {
                    let z = self.depth(3, x, y, k);
                    if !z.is_finite() || !(0.0..=1.0).contains(&z) {
                        return Err(format!("非法 CSM 深度 {k} {x},{y}").into());
                    }
                    csm[k] += u64::from(z > 0.);
                    pcs[k] += u64::from(z >= 1.);
                    sha[k] = mix(sha[k], self.value(3, x, y, k));
                }
            }
        }
        if hits == 0 || recv.iter().sum::<u64>() != hits || pcs.iter().any(|&n| n > 0) {
            return Err(format!(
                "空画面，级联损失或灯光被裁出：i={i} hits={hits} recv={recv:?} z1={pcs:?}"
            )
            .into());
        }
        let three = |v: [u64; 3]| format!("{},{},{}", v[0], v[1], v[2]);
        println!(
            "audit i={i} phase={phase} hits={hits} pixels={} objects={:08x} csm_hits={} receivers={} shadowed={} g_hash={main_hash:016x} csm_hash={:016x},{:016x},{:016x}",
            self.r[0].w * self.r[0].h,
            ids,
            three(csm),
            three(recv),
            three(shade),
            sha[0],
            sha[1],
            sha[2]
        );
        if let Some(dir) = capture {
            self.save(dir, i)?;
            if picture {
                self.preview(dir, i, phase)?;
            }
        }
        Ok(())
    }
    pub fn compare_old(&self, old: &Self, i: u32) -> Result<()> {
        let g = &self.r[0];
        let mut changed = 0;
        let mut lit = 0;
        let (mut id, mut coverage, mut rgb) = (0u64, 0u64, 0u64);
        for y in 0..g.h {
            for x in 0..g.w {
                changed +=
                    u64::from((0..3).any(|j| self.value(j, x, y, 0) != old.value(j, x, y, 0)));
                lit += u64::from(self.value(4, x, y, 0) != old.value(4, x, y, 0));
                let (a, b) = (self.obj(x, y)?, old.obj(x, y)?);
                coverage += u64::from((a == 0) != (b == 0));
                id += u64::from(a != b || self.value(0, x, y, 0)[3] != old.value(0, x, y, 0)[3]);
                rgb += u64::from(self.value(4, x, y, 0)[..3] != old.value(4, x, y, 0)[..3]);
            }
        }
        let r = &self.r[3];
        let mut c = [0u64; 3];
        for (k, v) in c.iter_mut().enumerate() {
            for y in 0..r.h {
                for x in 0..r.w {
                    *v += u64::from(self.value(3, x, y, k) != old.value(3, x, y, k));
                }
            }
        }
        println!(
            "edit_probe i={i} same_motion=true same_cascades=true changed_g={changed} changed_lit={lit} changed_lit_rgb={rgb} changed_identity={id} changed_coverage={coverage} changed_shadow={},{},{}",
            c[0], c[1], c[2]
        );
        Ok(())
    }
    /// GPU 输出的真实有阴影 RGB，只编码到 sRGB PNG，未增加任何几何或光源。
    fn preview(&self, dir: &Path, i: u32, phase: &str) -> Result<()> {
        let s = &self.r[4];
        let srgb: [u8; 256] = std::array::from_fn(|i| {
            let x = i as f32 / 255.;
            (255.
                * if x <= 0.0031308 {
                    12.92 * x
                } else {
                    1.055 * x.powf(1. / 2.4) - 0.055
                })
            .round() as u8
        });
        let img = image::RgbImage::from_fn(s.w as u32, s.h as u32, |x, y| {
            let c = self.value(4, x as usize, y as usize, 0);
            image::Rgb([
                srgb[c[0] as usize],
                srgb[c[1] as usize],
                srgb[c[2] as usize],
            ])
        });
        let f = std::fs::File::create_new(dir.join(format!("preview-{i:05}-{phase}.png")))?;
        img.write_to(&mut std::io::BufWriter::new(f), image::ImageFormat::Png)?;
        Ok(())
    }
    fn save(&self, dir: &Path, i: u32) -> Result<()> {
        // 固定归一化采样位置；不依赖候选的命中或漏画。整幅覆盖数和哈希另在日志中。
        let mut out = Vec::new();
        out.extend_from_slice(b"MRP1");
        for y in 0..54 {
            for x in 0..96 {
                let xx = (2 * x + 1) * self.r[0].w / 192;
                let yy = (2 * y + 1) * self.r[0].h / 108;
                out.extend([
                    self.obj(xx, yy)?,
                    self.value(0, xx, yy, 0)[3],
                    self.value(4, xx, yy, 0)[3],
                    0,
                ]);
                out.extend(self.value(2, xx, yy, 0));
            }
        }
        for k in 0..self.r[3].layers {
            for y in 0..64 {
                for x in 0..64 {
                    out.extend(self.value(
                        3,
                        (2 * x + 1) * self.r[3].w / 128,
                        (2 * y + 1) * self.r[3].h / 128,
                        k,
                    ));
                }
            }
        }
        std::fs::File::create_new(dir.join(format!("frame-{i:05}.bin")))?.write_all(&out)?;
        Ok(())
    }
}

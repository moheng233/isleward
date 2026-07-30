//! voxel_render 可行性验证示例（ggez + wgpu）。
//!
//! 程序化体素场景 → `MeshMaker` 网格化 → crate 自带 WGSL 着色器 → ggez 窗口渲染。
//!
//! 运行：`cargo run -p voxel_render --example ggez_demo`
//!
//! 验证点：
//! - 逐面剔除网格化 + 32bit 顶点/面字打包的完整渲染链路；
//! - 半兰伯特环境光 + AO（无 lighting 输入时恒 63）；
//! - transp 玻璃块（同类型互遮剔除、与 solid 邻接不剔除）单独分桶 + alpha 混合；
//! - crossed_pair 植物 X 形交叉片、slab/slope 特殊几何；
//! - edge clamp 修复的实机验证（面边缘无 wrap 条纹）。
//!
//! 已知限制（与本 crate 口径一致）：
//! - tex1 回退 = blocktype，texscale 仅 128 项，blocktype > 127 时着色器按 `& 127` 查缩放；
//! - 调色板染色（color）、texlerp 双纹理混合、AO 输入、multi-mesh selector 本示例不覆盖。

use ggez::event;
use ggez::glam::{Mat4, Vec3};
use ggez::graphics::{self};
use ggez::input::keyboard::{Key, KeyInput};
use ggez::input::mouse::{self, MouseButton};
use ggez::{Context, GameResult};
use std::sync::Arc;
use voxel_render::encode::{WORDS_PER_QUAD, quad_index_buffer};
use voxel_render::greedy::GreedyMesher;
use voxel_render::input::{GeoSource, Input, Tex1Source};
use voxel_render::mesher::{Aabb, MeshMaker};
use voxel_render::shader;
use voxel_render::uniforms;
use wgpu::util::DeviceExt;

fn main() -> GameResult {
    let cb = ggez::ContextBuilder::new("voxel_render_demo", "isleward")
        .window_setup(
            ggez::conf::WindowSetup::default()
                .title("voxel_render demo")
                .vsync(true),
        )
        .window_mode(ggez::conf::WindowMode::default().dimensions(1024.0, 768.0))
        .backend(ggez::conf::Backend::Dx12);
    let (mut ctx, event_loop) = cb.build()?;
    let state = MainState::new(&mut ctx);
    event::run(ctx, event_loop, state)
}

/// 体素渲染的 MSAA 采样数（自管：MSAA 颜色/深度纹理 + resolve 到 1 采样 frame）。
const MSAA_SAMPLES: u32 = 4;

// ---------------------------------------------------------------------------
// 方块类型与几何
// ---------------------------------------------------------------------------

/// 泥土（实心立方体，tex1 = 1）。
const BT_DIRT: u8 = 1;
/// 石头（实心立方体，tex1 = 2）。
const BT_STONE: u8 = 2;
/// 玻璃（Transp 几何：同类型互遮剔除，与 solid 邻接不剔除；tex1 = 3 玻璃层）。
const BT_GLASS: u8 = 3;
/// 植物（CrossedPair X 形交叉片，tex1 = 4 超出纹理层数，见 tex1 来源说明）。
const BT_PLANT: u8 = 4;
/// 原木（实心立方体；tex1 分面：侧面 = 5 树皮 / 顶底 = 6 年轮，见 TEX1_FACE）。
const BT_LOG: u8 = 5;
/// 树叶（Transp 几何：镂空贴图进透明桶 alpha 混合；tex1 = 7）。
/// 用 Transp 而非 solid+discard：solid 时 mip 下采样会把镂空孔平均放大、远处掏空树冠。
const BT_LEAVES: u8 = 7;

/// Geom 枚举值（stb 口径，geo 字节低 4 位）：实心 / 半透明 / 强制生面 / 交叉片。
const SOLID: u8 = 2;
const TRANSP: u8 = 3;
const FORCE: u8 = 11;
#[allow(dead_code)]
const CROSSED_PAIR: u8 = 10;

// ---------------------------------------------------------------------------
// 体素世界（照搬 lib.rs 测试的 World 约定：含 1 体素 halo，Z 连续存储）
// ---------------------------------------------------------------------------

/// 逻辑尺寸（不含 halo）。
const WORLD_X: i32 = 32;
const WORLD_Y: i32 = 32;
const WORLD_Z: i32 = 32;

struct World {
    /// blocktype 数组，尺寸 (X+2, Y+2, Z+2)，Z 连续。
    bt: Vec<u8>,
    /// per-voxel 几何数组，与 bt 同尺寸同 stride。
    /// stb 口径：低 4 位 Geom（0=Empty、2=Solid、3=Transp、10=CrossedPair），
    /// 高 2 位旋转。实心必须显式 `Geom::Solid`，不存在"0=缺省实心"的回退。
    geo: Vec<u8>,
    x_stride: i32,
    y_stride: i32,
}

impl World {
    /// 逻辑坐标 (x,y,z)（1..=WORLD_*）→ 数组下标。
    fn idx(&self, x: i32, y: i32, z: i32) -> usize {
        (x * self.x_stride + y * self.y_stride + z) as usize
    }

    fn set(&mut self, x: i32, y: i32, z: i32, bt: u8, geo: u8) {
        let i = self.idx(x, y, z);
        self.bt[i] = bt;
        self.geo[i] = geo;
    }

    fn geo_at(&self, x: i32, y: i32, z: i32) -> u8 {
        self.geo[self.idx(x, y, z)]
    }

    /// 体素列 (x,y) 的表面高度（最高非空 z）；无方块返回 0。供种树定位与相机初始落点。
    fn surface_height(&self, x: i32, y: i32) -> i32 {
        for z in (1..=WORLD_Z).rev() {
            if self.bt[self.idx(x, y, z)] != 0 {
                return z;
            }
        }
        0
    }

    /// 平滑山丘高度（2..=12）：三个不同波长的 value 正弦叠加，产生连绵起伏。
    fn hill_height(x: i32, y: i32) -> i32 {
        let fx = x as f32;
        let fy = y as f32;
        let h = (fx * 0.11).sin() * (fy * 0.13).cos() * 3.0
            + (fx * 0.05 + 1.7).sin() * (fy * 0.06 + 0.4).sin() * 4.0
            + (fx * 0.23 + fy * 0.19).sin() * 1.5;
        (6.0 + h).round().clamp(2.0, 12.0) as i32
    }

    /// 在 (x,y) 的表面种一棵树：原木树干竖列 + 球形树叶冠。树顶须在 WORLD_Z 内。
    fn add_tree(&mut self, x: i32, y: i32) {
        let base = self.surface_height(x, y);
        if base == 0 || base + 8 > WORLD_Z {
            return; // 地表太浅或空间不足，跳过
        }
        let trunk_h = 3;
        // 裸露树干：base+1 ..= base+trunk_h（3 格，树冠之下可见）。
        for z in (base + 1)..=(base + trunk_h) {
            self.set(x, y, z, BT_LOG, SOLID);
        }
        // 树冠底部在树干顶端之上（base+trunk_h+1），树冠中心 = 底部+2。
        // 树冠内部树干贯穿到树冠顶部之下 1 格（树顶不露原木截面）。
        let canopy_base = base + trunk_h + 1; // 树冠底部 z
        let canopy_center = canopy_base + 2;   // 树冠中心 z
        // 树冠内部树干：canopy_base ..= canopy_center+1（顶部 dz=2 格留给树叶）
        for z in canopy_base..=(canopy_center + 1) {
            if z <= WORLD_Z {
                self.set(x, y, z, BT_LOG, SOLID);
            }
        }
        // 树冠：以 canopy_center 为中心的近似球（Chebyshev 距离裁剪成方块团）。
        for dz in -2i32..=2 {
            for dx in -2i32..=2 {
                for dy in -2i32..=2 {
                    // 去掉最外 8 个角，呈圆润球状。
                    let corner = dx.abs() == 2 && dy.abs() == 2 && dz.abs() == 2;
                    // 树干中心位置不覆盖（保留原木），但树顶（dz=+2）中心
                    // 必须有树叶封顶（树干只到 canopy_center+1，此格无树干）。
                    let is_trunk = dx == 0 && dy == 0 && dz < 2;
                    if corner || is_trunk {
                        continue;
                    }
                    let (lx, ly, lz) = (x + dx, y + dy, canopy_center + dz);
                    if (1..=WORLD_X).contains(&lx)
                        && (1..=WORLD_Y).contains(&ly)
                        && (1..=WORLD_Z).contains(&lz)
                        && self.bt[self.idx(lx, ly, lz)] == 0
                    {
                        // 树叶用 Geom::Force（fancy leaves）：内外都生面，
                        // 透过镂空纹理看进树冠仍有面接住视线，不会空心。
                        // 若用 Transp：同类型互遮只剩外壳，透过镂空看进内部会成片镂空。
                        self.set(lx, ly, lz, BT_LEAVES, TRANSP);
                    }
                }
            }
        }
    }

    /// 构造演示场景：连绵山丘地形 + 玻璃/邻接石 + 植物 + slab/slope + 若干棵树。
    fn demo() -> World {
        let xs = WORLD_Z + 2;
        let ys = (WORLD_Z + 2) * (WORLD_X + 2);
        let len = (xs * ys * (WORLD_Y + 2)) as usize;
        let mut w = World {
            bt: vec![0u8; len],
            geo: vec![0u8; len],
            x_stride: xs,
            y_stride: ys,
        };

        // 连绵山丘：z=1..=h 填充，地下石头、表层泥土。实心几何显式写 Geom::Solid(2)。
        for x in 1..=WORLD_X {
            for y in 1..=WORLD_Y {
                let h = Self::hill_height(x, y);
                for z in 1..=h {
                    // 表层 2 格泥土，其余地下石头。
                    let bt = if z > h - 2 { BT_DIRT } else { BT_STONE };
                    w.set(x, y, z, bt, SOLID);
                }
            }
        }

        // 玻璃块（Transp 几何）+ 邻接石头：
        // 验证"与 solid 邻接的面不剔除、同类型互遮剔除"。放在对应柱的表面。
        let gh = w.surface_height(5, 5);
        w.set(5, 5, gh + 1, BT_GLASS, TRANSP);
        w.set(6, 5, gh + 1, BT_STONE, SOLID);

        // 植物（Geom::CrossedPair(10)）立在一处地表。
        let ph = w.surface_height(10, 10);
        w.set(10, 10, ph + 1, BT_PLANT, 10);

        // slab 与斜坡：Geom::SlabUpper(4) / Geom::FloorSlopeNorthIsTop(6)。
        let sh = w.surface_height(12, 3);
        w.set(12, 3, sh + 1, BT_STONE, 4);
        w.set(13, 3, sh + 1, BT_STONE, 6);

        // 随机几棵树（确定性 xorshift，免 rand 依赖）。
        let mut rng = Rng(0x5EED);
        for _ in 0..10 {
            let tx = 3 + (rng.next() % (WORLD_X as u32 - 6)) as i32;
            let ty = 3 + (rng.next() % (WORLD_Y as u32 - 6)) as i32;
            w.add_tree(tx, ty);
        }

        w
    }

    /// 网格化，按"Transp 体素的面"分桶。返回 (不透明 quad 字, 透明 quad 字, 场景 AABB)。
    ///
    /// `use_greedy` = true 时：Solid 面由 GreedyMesher 产出（合并），
    /// 非 Solid 面（Transp/Force/CrossedPair/Slab/Slope）由 MeshMaker 产出（逐面）。
    fn mesh(&self, use_greedy: bool) -> (Vec<u32>, Vec<u32>, Aabb) {
        // tex1 分面表：[方块类型][面]，面顺序 E/N/W/S/Up/Down。
        // 原木(BT_LOG)：4 个侧面用树皮层(5)，顶/底面用年轮层(6)；其余方块全面同层。
        // DefaultConfig 的 Tex1 粒度即 per-blocktype×6面（F），直接喂 BlockFace。
        const TEX1_FACE: &[[u8; 6]] = &[
            [0, 0, 0, 0, 0, 0], // 0 empty（不渲染）
            [1, 1, 1, 1, 1, 1], // 1 泥土
            [2, 2, 2, 2, 2, 2], // 2 石头
            [3, 3, 3, 3, 3, 3], // 3 玻璃
            [4, 4, 4, 4, 4, 4], // 4 植物
            [5, 5, 5, 5, 6, 6], // 5 原木：E/N/W/S=树皮(5)，Up/Down=年轮(6)
            [0, 0, 0, 0, 0, 0], // 6 占位（未用）
            [7, 7, 7, 7, 7, 7], // 7 树叶
        ];
        let range = (1, 1, 1, WORLD_X + 1, WORLD_Y + 1, WORLD_Z + 1);

        let mut opaque: Vec<u32> = Vec::new();
        let mut transp: Vec<u32> = Vec::new();
        let mut bounds: Option<Aabb> = None;

        // 辅助：累积 bounds（两个 mesher 合并时取并集）。
        let mut merge_bounds = |b: Option<Aabb>| {
            if let Some(b) = b {
                match &mut bounds {
                    Some(existing) => {
                        for k in 0..3 {
                            existing.min[k] = existing.min[k].min(b.min[k]);
                            existing.max[k] = existing.max[k].max(b.max[k]);
                        }
                    }
                    none => *none = Some(b),
                }
            }
        };

        if use_greedy {
            // ---- GreedyMesher：产出全部 Solid 面（合并）→ opaque 桶 ----
            let input_g = Input {
                blocktype: &self.bt,
                geo: GeoSource::Voxel(&self.geo),
                tex1: Tex1Source::BlockFace(TEX1_FACE),
                ..Input::new(&self.bt)
            };
            let mut gm = GreedyMesher::new(input_g, range, self.x_stride, self.y_stride)
                .expect("world dimensions within limits");
            gm.for_each_quad(|q| {
                opaque.extend_from_slice(&q.words);
            });
            merge_bounds(gm.bounds());

            // ---- MeshMaker：仅保留非 Solid 面 → 按 quad_is_transp 分桶 ----
            let input_m = Input {
                blocktype: &self.bt,
                geo: GeoSource::Voxel(&self.geo),
                tex1: Tex1Source::BlockFace(TEX1_FACE),
                ..Input::new(&self.bt)
            };
            let mut mm = MeshMaker::new(input_m, range, self.x_stride, self.y_stride)
                .expect("world dimensions within limits");
            mm.for_each_quad(|q| {
                if self.quad_is_non_solid(&q) {
                    if self.quad_is_transp(&q) {
                        transp.extend_from_slice(&q.words);
                    } else {
                        opaque.extend_from_slice(&q.words);
                    }
                }
            });
            merge_bounds(mm.bounds());
        } else {
            // ---- 纯 MeshMaker：全部面逐面产出 ----
            let input = Input {
                blocktype: &self.bt,
                geo: GeoSource::Voxel(&self.geo),
                tex1: Tex1Source::BlockFace(TEX1_FACE),
                ..Input::new(&self.bt)
            };
            let mut mm = MeshMaker::new(input, range, self.x_stride, self.y_stride)
                .expect("world dimensions within limits");
            // 诊断：统计各法线方向的 quad 数。
            let mut normal_hist = [0usize; 32];
            mm.for_each_quad(|q| {
                let n = voxel_render::encode::FaceWord(q.words[7]).normal() as usize;
                normal_hist[n] += 1;
                if self.quad_is_transp(&q) {
                    transp.extend_from_slice(&q.words);
                } else {
                    opaque.extend_from_slice(&q.words);
                }
            });
            let names = ["E", "N", "W", "S", "U", "D"];
            for (i, name) in names.iter().enumerate() {
                eprintln!("  法线 {name}({i}): {} quads", normal_hist[i]);
            }
            merge_bounds(mm.bounds());
        }

        (opaque, transp, bounds.expect("demo scene is not empty"))
    }

    /// 判定 quad 是否属于 Transp 体素的面（进透明桶，cull none + alpha 混合）。
    ///
    /// 顶点字 x/y 为面角点坐标（可能落在体素边界外），z 为半格精度。
    /// 取面中心（4 顶点平均）反查体素，对 axis-aligned 面鲁棒。
    fn quad_is_transp(&self, q: &voxel_render::mesher::Quad) -> bool {
        let (mut sx, mut sy, mut sz) = (0u32, 0u32, 0u32);
        for i in 0..4 {
            let v = voxel_render::encode::VertexWord(q.words[i * 2]);
            sx += v.x();
            sy += v.y();
            sz += v.z();
        }
        // 面中心（z 半格 → /8 得体素内中心，取整到体素）。
        let cx = (sx / 4) as i32;
        let cy = (sy / 4) as i32;
        let cz = (sz / 8) as i32;
        // Transp 面的中心可能恰在两体素边界（如玻璃西面 x=5 与石头东邻接），
        // 沿面法线反方向退半格再查。
        let fw = voxel_render::encode::FaceWord(q.words[7]);
        let (dx, dy, dz) = match fw.normal() {
            0 => (-1, 0, 0), // East 面 → 体素在西侧
            1 => (0, -1, 0), // North → 体素在南侧
            2 => (1, 0, 0),  // West → 体素在东侧
            3 => (0, 1, 0),  // South → 体素在北侧
            4 => (0, 0, -1), // Up → 体素在下
            _ => (0, 0, 1),  // Down → 体素在上
        };
        let (x, y, z) = (cx + dx, cy + dy, cz + dz);
        if !((1..=WORLD_X).contains(&x) && (1..=WORLD_Y).contains(&y) && (1..=WORLD_Z).contains(&z))
        {
            return false;
        }
        // 玻璃(Transp)与树叶(Force)都进透明桶：alpha 混合渲染镂空。
        let g = self.geo_at(x, y, z);
        g == TRANSP || g == FORCE
    }

    /// 判定 quad 是否属于**非 Solid** 体素的面（greedy 模式下由 MeshMaker 保留）。
    ///
    /// 与 `quad_is_transp` 相同的面中心反查逻辑，但检查 geo != Solid。
    /// 非 Solid 类型（Transp/Force/CrossedPair/Slab/Slope/Knockout）返回 true。
    fn quad_is_non_solid(&self, q: &voxel_render::mesher::Quad) -> bool {
        let (mut sx, mut sy, mut sz) = (0u32, 0u32, 0u32);
        for i in 0..4 {
            let v = voxel_render::encode::VertexWord(q.words[i * 2]);
            sx += v.x();
            sy += v.y();
            sz += v.z();
        }
        let cx = (sx / 4) as i32;
        let cy = (sy / 4) as i32;
        let cz = (sz / 8) as i32;
        let fw = voxel_render::encode::FaceWord(q.words[7]);
        let (dx, dy, dz) = match fw.normal() {
            0 => (-1, 0, 0),
            1 => (0, -1, 0),
            2 => (1, 0, 0),
            3 => (0, 1, 0),
            4 => (0, 0, -1),
            _ => (0, 0, 1),
        };
        let (x, y, z) = (cx + dx, cy + dy, cz + dz);
        if !((1..=WORLD_X).contains(&x) && (1..=WORLD_Y).contains(&y) && (1..=WORLD_Z).contains(&z))
        {
            return false;
        }
        let g = self.geo_at(x, y, z);
        g != SOLID && g != 0 // 非 Solid 且非空
    }
}

// ---------------------------------------------------------------------------
// 程序化纹理（16×16 RGBA 纹理数组）
// ---------------------------------------------------------------------------

/// 纹理层边长（纹素）。
const TEX_SIZE: u32 = 16;
/// tex_array1 层数：0 占位 / 1 泥土 / 2 石头 / 3 玻璃 / 4 植物 / 5 树皮 / 6 年轮 / 7 树叶。
const TEX1_LAYERS: u32 = 8;
/// tex_array2 层数：0 必须全透明（alpha 合成 `mix(tex1, tex2, tex2.a)` 的缺省行为）。
const TEX2_LAYERS: u32 = 1;

/// Minecraft 方块纹理所在目录（真实 MC 资源包，16×16 PNG）。
const TEXTURE_DIR: &str = r"D:\textures\block";

/// 确定性伪随机（xorshift32），用于随机种树，避免引入 rand 依赖。
struct Rng(u32);

impl Rng {
    fn next(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }
}

/// 加载一张 16×16 PNG 为 RGBA8 层数据。缺失文件回退为 `fallback` 纯色。
/// 非 16×16 或非 RGBA 的 PNG 经 `to_rgba8` + 最近邻重采样统一到 16×16。
fn load_layer(name: &str, fallback: [u8; 3]) -> Vec<u8> {
    let path = format!(r"{TEXTURE_DIR}\{name}.png");
    let n = (TEX_SIZE * TEX_SIZE) as usize;
    match image::open(&path) {
        Ok(img) => {
            let rgba = img.to_rgba8();
            if rgba.width() == TEX_SIZE && rgba.height() == TEX_SIZE {
                rgba.into_raw()
            } else {
                // 尺寸不符：重采样到 16×16（MC 资源包理论全 16×16，此处兜底）。
                let resized = image::imageops::resize(
                    &rgba,
                    TEX_SIZE,
                    TEX_SIZE,
                    image::imageops::FilterType::Nearest,
                );
                resized.into_raw()
            }
        }
        Err(e) => {
            eprintln!("纹理加载失败 {path}: {e}，回退纯色 {fallback:?}");
            let mut px = Vec::with_capacity(n * 4);
            for _ in 0..n {
                px.extend_from_slice(&[fallback[0], fallback[1], fallback[2], 255]);
            }
            px
        }
    }
}

/// 玻璃层：MC `glass.png` 几乎全透明仅边框可见。整面统一为半透明玻璃：
/// 镂空孔填淡蓝色，不透明边框保留纹理；alpha 统一 160（明显高于透明、
/// 又保留玻璃通透感），避免 alpha 过低导致整块近乎隐形。
fn load_glass_layer() -> Vec<u8> {
    let mut px = load_layer("glass", [170, 220, 235]);
    for p in px.as_chunks_mut::<4>().0 {
        if p[3] < 16 {
            // 透明孔 → 淡蓝色（保留玻璃底色）。
            p[0] = 170;
            p[1] = 220;
            p[2] = 235;
        }
        // 整面统一半透明。
        p[3] = 160;
    }
    px
}

/// 颜色渗色：透明孔（alpha<16）取其 4 邻域任一不透明像素的 RGB，避免
/// 双线性/三线性过滤把透明孔的黑色 RGB 渗进实体边缘（“边缘脏”）。迭代两遍传播到靠内透明区。
fn bleed_transparent_rgb(px: &mut [u8]) {
    let n = TEX_SIZE as usize;
    let idx = |x: usize, y: usize| (y * n + x) * 4;
    for _ in 0..2 {
        let src = px.to_vec();
        for y in 0..n {
            for x in 0..n {
                let i = idx(x, y);
                if src[i + 3] < 16 {
                    // 找一个不透明邻居的颜色。
                    let neighbors = [
                        (x.wrapping_sub(1), y),
                        (x + 1, y),
                        (x, y.wrapping_sub(1)),
                        (x, y + 1),
                    ];
                    for (nx, ny) in neighbors {
                        if nx < n && ny < n {
                            let j = idx(nx, ny);
                            if src[j + 3] >= 16 {
                                px[i] = src[j];
                                px[i + 1] = src[j + 1];
                                px[i + 2] = src[j + 2];
                                break;
                            }
                        }
                    }
                }
            }
        }
    }
}

/// 植物层（CrossedPair 镂空 + alpha 测试）。两个修复：
/// 1. fern.png 是灰度贴图（原版靠 colormap 染色），逐像素乘以绿色染绿；
/// 2. 透明孔黑 RGB 颜色渗色，消除过滤黑晕。
fn load_plant_layer() -> Vec<u8> {
    let mut px = load_layer("fern", [58, 148, 52]);

    // 1) 染色：灰度叶片 × 绿色。
    const TINT: [u8; 3] = [96, 168, 64];
    for p in px.as_chunks_mut::<4>().0 {
        p[0] = ((u16::from(p[0]) * u16::from(TINT[0])) / 255) as u8;
        p[1] = ((u16::from(p[1]) * u16::from(TINT[1])) / 255) as u8;
        p[2] = ((u16::from(p[2]) * u16::from(TINT[2])) / 255) as u8;
    }

    // 2) 颜色渗色。
    bleed_transparent_rgb(&mut px);
    px
}

/// 树叶层：oak_leaves.png 本身绿色带镂空孔（84 全透明 + 172 不透明），
/// solid 方块靠 fs_main alpha 测试镂空。只需颜色渗色防黑边，无需染色。
fn load_leaves_layer() -> Vec<u8> {
    let mut px = load_layer("oak_leaves", [58, 148, 52]);
    bleed_transparent_rgb(&mut px);
    px
}

/// 组装两张纹理数组的像素数据（层顺序连续拼接）。
fn texture_bytes() -> (Vec<u8>, Vec<u8>) {
    let n = (TEX_SIZE * TEX_SIZE * 4) as usize;
    let placeholder = vec![0u8; n]; // 层 0：占位（不会被采样）
    let tex1 = [
        placeholder,                               // 层 0：占位
        load_layer("dirt", [122, 85, 52]),         // 层 1：泥土
        load_layer("stone", [128, 128, 132]),      // 层 2：石头
        load_glass_layer(),                        // 层 3：玻璃（淡蓝半透明 + 镂空边框）
        load_plant_layer(),                        // 层 4：植物（染绿 + 颜色渗色的蕨）
        load_layer("oak_log", [106, 84, 50]),      // 层 5：树皮（原木侧面）
        load_layer("oak_log_top", [178, 144, 90]), // 层 6：年轮（原木顶/底面）
        load_leaves_layer(),                       // 层 7：树叶（镂空 + 颜色渗色）
    ]
    .concat();
    // tex_array2 层 0 全透明：alpha 合成 `mix(tex1, tex2, tex2.a)` 时 albedo = tex1。
    let tex2 = vec![0u8; n];
    (tex1, tex2)
}

// ---------------------------------------------------------------------------
// mip 链生成（远处纹理消 moiré）
// ---------------------------------------------------------------------------

/// 每 quad 的线框线索引：两个三角形 [0,1,2]/[0,2,3] 的全部边（去重）。
/// LineList 拓扑下每 quad 10 索引：[0,1],[1,2],[0,2],[2,3],[3,0]。
fn quad_wire_index_buffer(quad_count: usize) -> Vec<u32> {
    let mut idx = Vec::with_capacity(quad_count * 10);
    for q in 0..quad_count as u32 {
        let b = q * 4;
        idx.extend_from_slice(&[
            b,
            b + 1, // 边 0-1
            b + 1,
            b + 2, // 边 1-2
            b,
            b + 2, // 对角 0-2
            b + 2,
            b + 3, // 边 2-3
            b + 3,
            b, // 边 3-0
        ]);
    }
    idx
}

/// blit 下采样着色器：全屏三角，textureSampleLevel 采样上一级 mip 写入当前级。
/// sRGB 纹理由采样硬件做 sRGB→linear、RENDER_ATTACHMENT 写出做 linear→sRGB，
/// 跨级平均在线性空间进行，避免 sRGB 直接平均偏暗。
const MIP_BLIT_WGSL: &str = r#"
@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_sampler: sampler;

struct VsOut {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
};

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VsOut {
    // 全屏三角：3 顶点覆盖整个视口
    var out: VsOut;
    let xy = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u));
    out.pos = vec4f(xy * 2.0 - 1.0, 0.0, 1.0);
    out.uv = xy;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4f {
    // textureSampleLevel(…, 0.0)：固定采上一级 mip（绑定视图只含该级），
    // 不做隐式梯度选级（渲染目标是 mip，隐式梯度会错级）。
    return textureSampleLevel(src_tex, src_sampler, in.uv, 0.0);
}
"#;

/// 生成纹理数组的完整 mip 链：逐层 × 逐级，上一级 mip 双线性下采样到当前级。
///
/// wgpu 无内建 mip 生成器，手工 render pipeline blit。每层每级建两个单 mip 单层
/// D2 视图：上一级作 sampled texture，当前级作 RENDER_ATTACHMENT。
fn generate_mipmaps(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    tex: &wgpu::Texture,
    layers: u32,
    mip_levels: u32,
    label: &str,
) {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("mip blit"),
        source: wgpu::ShaderSource::Wgsl(MIP_BLIT_WGSL.into()),
    });
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("mip blit bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("mip blit layout"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("mip blit pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    });
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("mip blit sampler"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });

    // 单 mip 单层 D2 视图构造器。
    let mip_view = |mip: u32, layer: u32| {
        tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some(label),
            dimension: Some(wgpu::TextureViewDimension::D2),
            base_mip_level: mip,
            mip_level_count: Some(1),
            base_array_layer: layer,
            array_layer_count: Some(1),
            ..Default::default()
        })
    };

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("mip gen"),
    });
    for layer in 0..layers {
        for mip in 1..mip_levels {
            let src = mip_view(mip - 1, layer);
            let dst = mip_view(mip, layer);
            let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("mip blit bind"),
                layout: &bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&src),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&sampler),
                    },
                ],
            });
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("mip blit pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &dst,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.draw(0..3, 0..1);
        }
    }
    queue.submit([encoder.finish()]);
}

// ---------------------------------------------------------------------------
// ggez 状态
// ---------------------------------------------------------------------------

struct MainState {
    // CPU 侧统计（HUD 显示）
    opaque_quads: usize,
    transp_quads: usize,
    // 体素世界（G 键切换 mesher 时重新网格化）
    world: World,
    use_greedy: bool,

    // GPU 资源
    pipeline_opaque: wgpu::RenderPipeline,
    pipeline_transp: wgpu::RenderPipeline,
    bind_group0: wgpu::BindGroup,
    bind_group1: wgpu::BindGroup,
    frame_buf: wgpu::Buffer,
    vb_opaque: wgpu::Buffer,
    ib_opaque: wgpu::Buffer,
    opaque_indices: u32,
    vb_transp: Option<wgpu::Buffer>,
    ib_transp: Option<wgpu::Buffer>,
    transp_indices: u32,
    // MSAA 渲染目标（颜色 + 深度均为 MSAA_SAMPLES 采样），resolve 到 1 采样 frame。
    msaa_color: graphics::ScreenImage,
    msaa_depth: graphics::ScreenImage,
    // 线框调试（按键 L 切换）：LineList 管线 + 每 quad 三角形边线索引。
    pipeline_opaque_wire: wgpu::RenderPipeline,
    pipeline_transp_wire: wgpu::RenderPipeline,
    ib_opaque_wire: wgpu::Buffer,
    ib_transp_wire: Option<wgpu::Buffer>,
    wireframe: bool,

    // 相机（第一人称模型：位置 + yaw/pitch 朝向）
    aspect: f32,
    /// 相机位置（眼点）。WASD 在水平面移动，Space/Shift 升降。
    cam_pos: Vec3,
    /// 水平朝向角（弧度，绕 Z 轴）。鼠标左右移动改变。
    cam_yaw: f32,
    /// 俯仰角（弧度，鼠标上下移动改变，clamp 防翻转）。
    cam_pitch: f32,
    /// 是否已捕获鼠标（点左键进入第一人称，Esc 释放）。
    captured: bool,
    /// 场景中心（new 时由 bounds 算出），用于初始机位与远平面。
    scene_center: Vec3,
    /// 场景包围球半径（new 时由 bounds 对角线算一次），用于远平面自适应。
    scene_radius: f32,
}

impl MainState {
    fn new(ctx: &mut Context) -> MainState {
        let world = World::demo();
        let use_greedy = true;
        let (opaque, transp, bounds) = world.mesh(use_greedy);
        let opaque_quads = opaque.len() / WORDS_PER_QUAD;
        let transp_quads = transp.len() / WORDS_PER_QUAD;
        println!(
            "meshed ({}): {opaque_quads} opaque quads, {transp_quads} transp quads, \
             bounds = {:?} .. {:?}",
            if use_greedy { "greedy" } else { "culled" },
            bounds.min,
            bounds.max,
        );

        let device = &ctx.gfx.wgpu().device;
        let queue = &ctx.gfx.wgpu().queue;

        // ---- 着色器：单模块含 vs_main + fs_main 两入口（同一源，无重定义）。
        // crate 固定启用 merged_table：三静态表合并为单 storage（binding 3），
        // 规避 ggez max_storage_buffers_per_shader_stage=2 限制。
        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("voxel shader"),
            source: wgpu::ShaderSource::Wgsl(shader::WGSL_SRC.into()),
        });

        // ---- 顶点/索引缓冲（两 vertex slot 共享同一缓冲：loc0@0、loc1@4，步长 8B）----
        let vb_opaque = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("opaque verts"),
            contents: bytemuck::cast_slice(&opaque),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let opaque_idx = quad_index_buffer(opaque_quads);
        let ib_opaque = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("opaque indices"),
            contents: bytemuck::cast_slice(&opaque_idx),
            usage: wgpu::BufferUsages::INDEX,
        });
        let (vb_transp, ib_transp, transp_indices) = if transp_quads > 0 {
            let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("transp verts"),
                contents: bytemuck::cast_slice(&transp),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let idx = quad_index_buffer(transp_quads);
            let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("transp indices"),
                contents: bytemuck::cast_slice(&idx),
                usage: wgpu::BufferUsages::INDEX,
            });
            (Some(vb), Some(ib), (transp_quads * 6) as u32)
        } else {
            (None, None, 0)
        };

        // ---- 线框线索引缓冲（每 quad 三角形边，LineList）----
        let wire_idx_opaque = quad_wire_index_buffer(opaque_quads);
        let ib_opaque_wire = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("opaque wire indices"),
            contents: bytemuck::cast_slice(&wire_idx_opaque),
            usage: wgpu::BufferUsages::INDEX,
        });
        let ib_transp_wire = if transp_quads > 0 {
            let idx = quad_wire_index_buffer(transp_quads);
            Some(
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("transp wire indices"),
                    contents: bytemuck::cast_slice(&idx),
                    usage: wgpu::BufferUsages::INDEX,
                }),
            )
        } else {
            None
        };

        // ---- 纹理数组（单次 write：wgpu 29 create_texture_with_data 不支持多层）----
        // mip 链：16×16 → 8/4/2/1 共 5 级，根治远处纹理 moiré（MSAA 只管几何边缘）。
        // usage 加 RENDER_ATTACHMENT：各级 mip 作为 blit 下采样的渲染目标。
        const MIP_LEVELS: u32 = 5; // log2(16)+1
        let (tex1_bytes, tex2_bytes) = texture_bytes();
        let layer_bytes = (TEX_SIZE * TEX_SIZE * 4) as u64;
        let make_tex = |layers: u32, data: &[u8], label: &str| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: TEX_SIZE,
                    height: TEX_SIZE,
                    depth_or_array_layers: layers,
                },
                mip_level_count: MIP_LEVELS,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                data,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(TEX_SIZE * 4),
                    rows_per_image: Some(TEX_SIZE),
                },
                wgpu::Extent3d {
                    width: TEX_SIZE,
                    height: TEX_SIZE,
                    depth_or_array_layers: layers,
                },
            );
            // 显式 D2Array：单层纹理数组（tex_array2）默认会推断成 D2。
            let view = tex.create_view(&wgpu::TextureViewDescriptor {
                label: Some(label),
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            });
            (tex, view)
        };
        let (tex1, tex1_view) = make_tex(TEX1_LAYERS, &tex1_bytes, "tex_array1");
        let (tex2, tex2_view) = make_tex(TEX2_LAYERS, &tex2_bytes, "tex_array2");
        let _ = layer_bytes;

        // ---- 生成 mip 链：render pipeline 逐层把上一级 mip 下采样到当前级 ----
        generate_mipmaps(device, queue, &tex1, TEX1_LAYERS, MIP_LEVELS, "tex1");
        generate_mipmaps(device, queue, &tex2, TEX2_LAYERS, MIP_LEVELS, "tex2");

        // 采样器：edge clamp 依赖 Repeat 寻址（fract 后 wrap 语义）。
        // 片元用 textureSample 隐式梯度，本管线可安全开启 MSAA（sample_count > 1）。
        // mag=Nearest：近景放大走最近邻，保持 Minecraft 像素风清晰（Linear 会糊成一片）。
        // min/mipmap=Linear + mip 链：远处缩小走三线性，自动选低级 mip 消 moiré。
        // 各向异性不可用：ggez 用 DeviceDescriptor::default() 未请求 ANISOTROPIC_FILTERING。
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("tex sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        // ---- uniform / storage 缓冲 ----
        let frame_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame"),
            size: 80, // mat4x4(64) + camera_pos vec4(16)
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let storage = |label: &str, data: &[[f32; 4]]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(data),
                usage: wgpu::BufferUsages::STORAGE,
            })
        };
        let normal_buf = storage("normal_table", &uniforms::normals_default());
        // 合并表：texgen(64) ++ color_table(64) ++ texscale(128) = 256 vec4。
        let merged: Vec<[f32; 4]> = uniforms::texgen_default()
            .into_iter()
            .chain(uniforms::palette_default())
            .chain(uniforms::texscale_default())
            .collect();
        let table_buf = storage("merged_table", &merged);
        let ambient_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ambient"),
            contents: bytemuck::cast_slice(&uniforms::ambient_default()),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let transform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("transform"),
            contents: bytemuck::cast_slice(&uniforms::transform_default()),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        // 单点光源（lighting_simple）：[0]=位置，[1]=颜色。置于场景上方。
        let light_source: [[f32; 4]; 2] = [
            [
                (bounds.min[0] + bounds.max[0]) * 0.5,
                (bounds.min[1] + bounds.max[1]) * 0.5,
                bounds.max[2] + 24.0,
                0.0,
            ],
            [0.9, 0.85, 0.8, 0.0],
        ];
        let light_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("light_source"),
            contents: bytemuck::cast_slice(&light_source),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        // ---- 绑定布局（槽位与 uniforms::BINDINGS 一致）----
        // 可见性按 WGSL 实际使用精确标注：vertex 只读 frame/normal_table/transform；
        // 片元三表合并为单个 storage（binding 3），规避 max_storage_buffers_per_shader_stage=2。
        let bgl0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("group0"),
            entries: &[
                uniform_entry(0),    // frame（vs+fs）
                uniform_entry(1),    // ambient（vs+fs）
                storage_entry_vs(2), // normal_table（vs）
                storage_entry_fs(3), // merged texgen+color+texscale（fs）
                texture_entry(6),    // tex_array1
                texture_entry(7),    // tex_array2
                sampler_entry(8),    // tex_sampler
                uniform_entry(9),    // light_source（fs）
            ],
        });
        let bgl1 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("group1"),
            entries: &[uniform_entry(0)], // transform
        });
        let bind_group0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("group0"),
            layout: &bgl0,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: frame_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: ambient_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: normal_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: table_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&tex1_view),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&tex2_view),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: light_buf.as_entire_binding(),
                },
            ],
        });
        let bind_group1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("group1"),
            layout: &bgl1,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: transform_buf.as_entire_binding(),
            }],
        });

        // ---- 渲染管线（不透明 + 透明，同布局同着色器）----
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("voxel layout"),
            bind_group_layouts: &[Some(&bgl0), Some(&bgl1)],
            immediate_size: 0,
        });
        let vertex_layouts = [
            wgpu::VertexBufferLayout {
                array_stride: 8,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &[wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Uint32,
                    offset: 0,
                    shader_location: 0,
                }],
            },
            wgpu::VertexBufferLayout {
                array_stride: 8,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &[wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Uint32,
                    offset: 4,
                    shader_location: 1,
                }],
            },
        ];
        // 管线 target 必须对齐实际渲染目标——ggez 的中间帧图（frame_image）。
        // 它由 ScreenImage::new 固定为 Bgra8UnormSrgb，与 surface_format 可能不同。
        let target_format = ctx.gfx.frame().format();
        let make_pipeline = |label: &str,
                             cull: Option<wgpu::Face>,
                             blend: Option<wgpu::BlendState>,
                             topology: wgpu::PrimitiveTopology| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader_module,
                    entry_point: Some(shader::VS_ENTRY),
                    compilation_options: Default::default(),
                    buffers: &vertex_layouts,
                },
                primitive: wgpu::PrimitiveState {
                    topology,
                    strip_index_format: None,
                    // 体素正面绕序在第一人称投影（proj 翻转 Y + look_at）下呈顺时针，
                    // 故 front_face=Cw：Cw 三角形=正面保留、Ccw=背面被 cull Back 剔除。
                    front_face: wgpu::FrontFace::Cw,
                    cull_mode: cull,
                    unclipped_depth: false,
                    polygon_mode: wgpu::PolygonMode::Fill,
                    conservative: false,
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    // ggez 官方 cube.rs 范式：reverse-Z（Clear 0 + Greater）。
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Greater),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                // 体素 MSAA：渲染到 MSAA_SAMPLES 采样纹理，resolve 到 1 采样 frame。
                multisample: wgpu::MultisampleState {
                    count: MSAA_SAMPLES,
                    ..Default::default()
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader_module,
                    entry_point: Some(shader::FS_ENTRY),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: target_format,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        // 体素 quad 绕序：第一人称透视（proj 翻转 Y）+ look_at 下正面呈顺时针(Cw)、
        // 背面逆时针(Ccw)。配合 front_face=Cw，cull Back 剔除逆时针背面（正确背面剔除）。
        let pipeline_opaque = make_pipeline(
            "opaque",
            Some(wgpu::Face::Back),
            None,
            wgpu::PrimitiveTopology::TriangleList,
        );
        let pipeline_transp = make_pipeline(
            "transp",
            None,
            Some(wgpu::BlendState::ALPHA_BLENDING),
            wgpu::PrimitiveTopology::TriangleList,
        );
        // 线框：LineList 拓扑，不剔除（线段无正反面），透明线段也带混合。
        let pipeline_opaque_wire =
            make_pipeline("opaque wire", None, None, wgpu::PrimitiveTopology::LineList);
        let pipeline_transp_wire = make_pipeline(
            "transp wire",
            None,
            Some(wgpu::BlendState::ALPHA_BLENDING),
            wgpu::PrimitiveTopology::LineList,
        );

        // MSAA 颜色/深度目标（MSAA_SAMPLES 采样）；颜色格式对齐 frame（Bgra8UnormSrgb）。
        // ggez 的 ScreenImage::new_depth 硬编码 1 采样，不能用于 MSAA，须自建 raw 深度。
        let msaa_color = graphics::ScreenImage::new(ctx, 1., 1., MSAA_SAMPLES);
        let msaa_depth = graphics::ScreenImage::new_raw(
            ctx,
            graphics::ImageFormat::Depth32Float,
            1.,
            1.,
            MSAA_SAMPLES,
        );
        let (w, h) = ctx.gfx.drawable_size();
        let center = Vec3::new(
            (bounds.min[0] + bounds.max[0]) * 0.5,
            (bounds.min[1] + bounds.max[1]) * 0.5,
            (bounds.min[2] + bounds.max[2]) * 0.5,
        );

        MainState {
            opaque_quads,
            transp_quads,
            world,
            use_greedy,
            pipeline_opaque,
            pipeline_transp,
            bind_group0,
            bind_group1,
            frame_buf,
            vb_opaque,
            ib_opaque,
            opaque_indices: (opaque_quads * 6) as u32,
            vb_transp,
            ib_transp,
            transp_indices,
            msaa_color,
            msaa_depth,
            pipeline_opaque_wire,
            pipeline_transp_wire,
            ib_opaque_wire,
            ib_transp_wire,
            wireframe: false,
            aspect: w / h.max(1.0),
            // 第一人称初始机位：场景中心上空，朝向 -X，略俯视。
            cam_pos: center + Vec3::new(0.0, 0.0, 16.0),
            cam_yaw: std::f32::consts::PI, // 初始朝 -X
            cam_pitch: -0.35,
            captured: false,
            scene_center: center,
            // 场景包围球半径：bounds 对角线的一半。
            scene_radius: {
                let d = [
                    bounds.max[0] - bounds.min[0],
                    bounds.max[1] - bounds.min[1],
                    bounds.max[2] - bounds.min[2],
                ];
                (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() * 0.5
            },
        }
    }

    /// 水平朝向单位向量（yaw 绕 Z，Z-up）。
    fn forward(&self) -> Vec3 {
        let (sy, cy) = self.cam_yaw.sin_cos();
        let (sp, cp) = self.cam_pitch.sin_cos();
        Vec3::new(cy * cp, sy * cp, sp)
    }

    /// 切换 mesher 并重建网格 + GPU 缓冲。
    fn remesh(&mut self, ctx: &mut Context) {
        let device = &ctx.gfx.wgpu().device;
        let (opaque, transp, _bounds) = self.world.mesh(self.use_greedy);
        self.opaque_quads = opaque.len() / WORDS_PER_QUAD;
        self.transp_quads = transp.len() / WORDS_PER_QUAD;
        println!(
            "remeshed ({}): {} opaque + {} transp quads",
            if self.use_greedy { "greedy" } else { "culled" },
            self.opaque_quads,
            self.transp_quads,
        );

        // 重建 opaque 顶点/索引缓冲
        self.vb_opaque = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("opaque verts"),
            contents: bytemuck::cast_slice(&opaque),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let opaque_idx = quad_index_buffer(self.opaque_quads);
        self.ib_opaque = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("opaque indices"),
            contents: bytemuck::cast_slice(&opaque_idx),
            usage: wgpu::BufferUsages::INDEX,
        });
        self.opaque_indices = (self.opaque_quads * 6) as u32;

        // opaque 线框索引
        let opaque_wire_idx = quad_wire_index_buffer(self.opaque_quads);
        self.ib_opaque_wire = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("opaque wire indices"),
            contents: bytemuck::cast_slice(&opaque_wire_idx),
            usage: wgpu::BufferUsages::INDEX,
        });

        // 重建 transp 顶点/索引缓冲
        if self.transp_quads > 0 {
            self.vb_transp = Some(
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("transp verts"),
                    contents: bytemuck::cast_slice(&transp),
                    usage: wgpu::BufferUsages::VERTEX,
                }),
            );
            let transp_idx = quad_index_buffer(self.transp_quads);
            self.ib_transp = Some(
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("transp indices"),
                    contents: bytemuck::cast_slice(&transp_idx),
                    usage: wgpu::BufferUsages::INDEX,
                }),
            );
            self.transp_indices = (self.transp_quads * 6) as u32;

            let transp_wire_idx = quad_wire_index_buffer(self.transp_quads);
            self.ib_transp_wire = Some(device.create_buffer_init(
                &wgpu::util::BufferInitDescriptor {
                    label: Some("transp wire indices"),
                    contents: bytemuck::cast_slice(&transp_wire_idx),
                    usage: wgpu::BufferUsages::INDEX,
                },
            ));
        } else {
            self.vb_transp = None;
            self.ib_transp = None;
            self.ib_transp_wire = None;
            self.transp_indices = 0;
        }
    }
}

// BindGroupLayout entry 构造辅助（合并可见性，WGSL 双 entry 同 module 要求）。

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// 顶点阶段只读 storage（normal_table）。
fn storage_entry_vs(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::VERTEX,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// 片元阶段只读 storage（texgen/color_table/texscale）。
fn storage_entry_fs(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn texture_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2Array,
            multisampled: false,
        },
        count: None,
    }
}

fn sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

impl event::EventHandler for MainState {
    fn update(&mut self, ctx: &mut Context) -> GameResult {
        // 第一人称 WASD 移动：仅在已捕获鼠标时响应（避免释放后还移动）。
        if self.captured {
            use ggez::input::keyboard::KeyCode;
            use ggez::winit::keyboard::PhysicalKey;
            let kb = &ctx.keyboard;
            let pressed = |code: KeyCode| kb.is_physical_key_pressed(&PhysicalKey::Code(code));

            let dt = ctx.time.delta().as_secs_f32();
            const SPEED: f32 = 12.0; // 方块/秒
            // 水平面朝向（不含俯仰）：yaw 绕 Z。fwd=(cy,sy,0)，
            // 右向 = forward × up（Z-up 右手系，与 draw 的 look_at_rh 一致）= (sy,-cy,0)。
            let (sy, cy) = self.cam_yaw.sin_cos();
            let fwd = Vec3::new(cy, sy, 0.0);
            let right = Vec3::new(sy, -cy, 0.0);

            let mut mv = Vec3::ZERO;
            if pressed(KeyCode::KeyW) {
                mv += fwd;
            }
            if pressed(KeyCode::KeyS) {
                mv -= fwd;
            }
            if pressed(KeyCode::KeyD) {
                mv += right;
            }
            if pressed(KeyCode::KeyA) {
                mv -= right;
            }
            if pressed(KeyCode::Space) {
                mv += Vec3::Z;
            }
            if pressed(KeyCode::ShiftLeft) {
                mv -= Vec3::Z;
            }
            if mv != Vec3::ZERO {
                self.cam_pos += mv.normalize() * SPEED * dt;
            }
        }
        Ok(())
    }

    fn draw(&mut self, ctx: &mut Context) -> GameResult {
        // ---- 第一人称相机：位置 + 朝向（yaw/pitch），look_at ----
        let eye = self.cam_pos;
        let view = Mat4::look_at_rh(eye, eye + self.forward(), Vec3::Z);
        // reverse-Z：perspective_rh 交换 near/far（ggez cube.rs 范式）。
        // 远平面覆盖「相机到场景中心距离 + 场景半径」并留 2x 余量，防远处体素被截断。
        let far = (eye.distance(self.scene_center) + self.scene_radius) * 2.0;
        let proj = Mat4::perspective_rh(70f32.to_radians(), self.aspect, far, 0.1);
        let view_proj = proj * view;

        // frame uniform：列主序 mat4x4 + camera_pos。
        let mut frame_data = [0.0f32; 20];
        frame_data[..16].copy_from_slice(&view_proj.to_cols_array());
        frame_data[16..19].copy_from_slice(&eye.to_array());
        ctx.gfx
            .wgpu()
            .queue
            .write_buffer(&self.frame_buf, 0, bytemuck::cast_slice(&frame_data));

        // ---- 体素渲染 pass（借用帧/encoder 的作用域隔离，之后交给 ggez Canvas）----
        {
            let frame = Arc::new(ctx.gfx.frame().clone());
            let msaa_color = self.msaa_color.image(ctx);
            let msaa_depth = self.msaa_depth.image(ctx);
            let cmd = ctx.gfx.commands().expect("frame in progress");
            let mut pass = cmd.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("voxel pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: msaa_color.wgpu(),
                    depth_slice: None,
                    resolve_target: Some(frame.wgpu()),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.05,
                            g: 0.06,
                            b: 0.10,
                            a: 1.0,
                        }),
                        // MSAA 纹理解析后无需保留：store Discard 省带宽。
                        store: wgpu::StoreOp::Discard,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: msaa_depth.wgpu(),
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                occlusion_query_set: None,
                timestamp_writes: None,
                multiview_mask: None,
            });

            pass.set_bind_group(0, &self.bind_group0, &[]);
            pass.set_bind_group(1, &self.bind_group1, &[]);

            // 线框：LineList 管线 + 三角形边线索引；填充：TriangleList + 标准 6 索引。
            let wire = self.wireframe;
            let (pipe_o, ib_o, n_o) = if wire {
                (
                    &self.pipeline_opaque_wire,
                    &self.ib_opaque_wire,
                    (self.opaque_quads * 10) as u32,
                )
            } else {
                (&self.pipeline_opaque, &self.ib_opaque, self.opaque_indices)
            };
            pass.set_pipeline(pipe_o);
            pass.set_vertex_buffer(0, self.vb_opaque.slice(..));
            pass.set_vertex_buffer(1, self.vb_opaque.slice(..));
            pass.set_index_buffer(ib_o.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..n_o, 0, 0..1);

            if let (Some(vb), Some(ib)) = (&self.vb_transp, &self.ib_transp) {
                let (pipe_t, n_t) = if wire {
                    let ibw = self.ib_transp_wire.as_ref().unwrap();
                    pass.set_index_buffer(ibw.slice(..), wgpu::IndexFormat::Uint32);
                    (&self.pipeline_transp_wire, (self.transp_quads * 10) as u32)
                } else {
                    pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                    (&self.pipeline_transp, self.transp_indices)
                };
                pass.set_pipeline(pipe_t);
                pass.set_vertex_buffer(0, vb.slice(..));
                pass.set_vertex_buffer(1, vb.slice(..));
                pass.draw_indexed(0..n_t, 0, 0..1);
            }
        }

        // ---- HUD（ggez 2D，覆盖在体素画面之上；ggez 负责 present）----
        let mut canvas = graphics::Canvas::from_frame(ctx, None);
        let hud = format!(
            "voxel_render demo | {:.0} FPS\n\
             mesher: {} | quads: {} opaque + {} transp\n\
             [L] wireframe: {} | [G] mesher | [LMB] capture [Esc] release\n\
             WASD move | Space/Shift up/down | mouse look",
            ctx.time.fps(),
            if self.use_greedy { "greedy" } else { "culled" },
            self.opaque_quads,
            self.transp_quads,
            if self.wireframe { "on" } else { "off" },
        );
        canvas.draw(
            &graphics::Text::new(hud),
            Vec3::new(10.0, 10.0, 0.0).truncate(),
        );
        canvas.finish(ctx)
    }

    fn resize_event(&mut self, _ctx: &mut Context, width: f32, height: f32) -> GameResult {
        self.aspect = width / height.max(1.0);
        Ok(())
    }

    /// L 键切换线框；G 键切换 mesher（culled ↔ greedy）；Esc 释放鼠标捕获。
    fn key_down_event(
        &mut self,
        ctx: &mut Context,
        input: KeyInput,
        _repeated: bool,
    ) -> GameResult {
        use ggez::winit::keyboard::NamedKey;
        match &input.event.logical_key {
            Key::Character(c) if c.eq_ignore_ascii_case("l") => {
                self.wireframe = !self.wireframe;
            }
            Key::Character(c) if c.eq_ignore_ascii_case("g") => {
                self.use_greedy = !self.use_greedy;
                self.remesh(ctx);
            }
            // 释放鼠标：显示光标、取消锁定（仅在已捕获时）。
            Key::Named(NamedKey::Escape) if self.captured => {
                self.captured = false;
                ctx.gfx
                    .window()
                    .set_cursor_grab(ggez::winit::window::CursorGrabMode::None)
                    .map_err(|e| ggez::GameError::WindowError(e.to_string()))?;
                mouse::set_cursor_hidden(ctx, false);
            }
            _ => {}
        }
        Ok(())
    }

    /// 点左键进入第一人称：锁定并隐藏光标，开始接收鼠标旋转 + WASD 移动。
    fn mouse_button_down_event(
        &mut self,
        ctx: &mut Context,
        button: MouseButton,
        _x: f32,
        _y: f32,
    ) -> GameResult {
        if button == MouseButton::Left && !self.captured {
            self.captured = true;
            // Locked：光标固定原位，持续上报设备位移（raw_mouse_motion_event）。
            // 不用 ggez 的 set_cursor_grabbed（Windows 下是 Confined，光标卡边缘后位移归零）。
            ctx.gfx
                .window()
                .set_cursor_grab(ggez::winit::window::CursorGrabMode::Locked)
                .map_err(|e| ggez::GameError::WindowError(e.to_string()))?;
            mouse::set_cursor_hidden(ctx, true);
        }
        Ok(())
    }

    /// 鼠标位移旋转视角（设备原始位移，光标锁定后仍持续上报）。
    /// 仅在已捕获时生效：左右 → yaw，上下 → pitch。
    fn raw_mouse_motion_event(&mut self, _ctx: &mut Context, dx: f64, dy: f64) -> GameResult {
        if self.captured {
            const SENS: f32 = 0.0032;
            self.cam_yaw -= dx as f32 * SENS;
            self.cam_pitch = (self.cam_pitch - dy as f32 * SENS).clamp(-1.55, 1.55);
        }
        Ok(())
    }
}

//! voxel_render 渲染示例（bootstarp + wgpu 31）——VoxelModel 版本化增量烘焙。
//!
//! 场景构建于 `VoxelModel`（符号 = shape×material）→ `MeshCache` **瓦片级贪婪
//! 合并烘焙**（合并窗口 = 瓦片 256³ = 1/8 m 尺度下 32 m；跨 32³ 存储区块边界
//! 合并，山丘/长条表面 → 单 quad）→ 逐瓦片 transform 平移 → bootstarp 窗口
//! 渲染。运行时编辑（T 放置 / G 删除）演示精细增量烘焙：CPU 只重扫受影响
//! 瓦片的面层局部，GPU 侧重建顶点缓冲。
//!
//! 运行：`cargo run -p voxel_render --example bootstarp_demo`
//! 操作：鼠标左键捕获 / Esc 释放，WASD 移动，Space/左 Shift 升降，
//! 鼠标调整视角，T 放置 / G 删除，L 切换线框。
//!
//! 验证点：
//! - 新体素系统完整链路：VoxelModel → ModelVersion 快照 → MeshCache 烘焙；
//! - **瓦片级贪婪合并**：顶点为瓦片局部坐标，每瓦片 transform 平移（t[1]）、
//!   texgen 世界坐标投影（t[2]）→ 纹理平铺与瓦片坐标解耦；山丘 Up 面/长条
//!   面合并为单 quad（跨区块边界）；
//! - 透明材质分桶：按面字 tex1（= 材质号直通）判定透明材质集合，
//!   单独 alpha 混合桶（cull none）；
//! - 精细增量烘焙：编辑 → publish → bake → 受影响瓦片的面层局部重合并
//!   （窗口标题显示最近一次烘焙摘要）；
//! - MSAA 自管渲染、mip 链消 moiré、线框调试、第一人称相机。
//!
//! 已知限制（与本 crate v0 口径一致）：
//! - 只产轴对齐 quad：斜坡/角形状斜面近似为整格平面（遮挡判定仍精确）；
//! - 无 per-face 纹理：原木侧面/顶底同层（旧 DEMO 的 TEX1_FACE 分面已裁）；
//! - 透明材质未按视距排序（小场景可接受）；无 AO 输入（恒 15，4 bit 最大）。

use std::collections::HashMap;

use bootstarp_render::event;
use bootstarp_render::winit::event::{KeyEvent, MouseButton};
use bootstarp_render::winit::keyboard::{Key, KeyCode, NamedKey};
use bootstarp_render::winit::window::CursorGrabMode;
use bootstarp_render::{BootError, Context, ContextBuilder, GameResult, WindowMode};
use glam::Vec3;
use glam::camera::rh::proj::directx;
use glam::camera::rh::view::look_at_mat4;
use voxel::{Chunk, I3, Shape, Symbol, VoxelModel};
use voxel_render::bake::TILE_SIZE;
use voxel_render::cache::{BakeMode, BakeSummary, MeshCache};
use voxel_render::encode::{FaceWord, WORDS_PER_QUAD, quad_index_buffer};
use voxel_render::shader;
use voxel_render::uniforms;
use wgpu::util::DeviceExt;

const TITLE: &str = "voxel_render demo（VoxelModel + MeshCache）";

fn main() -> GameResult {
    let (conf, event_loop) = ContextBuilder::new("voxel_render_demo", "isleward")
        .window_mode(WindowMode::default().dimensions(1024.0, 768.0).title(TITLE))
        .build()?;
    event::run(conf, event_loop, MainState::new)
}

/// 体素渲染的 MSAA 采样数（自管：MSAA 颜色/深度纹理 + resolve 到 1 采样 frame）。
const MSAA_SAMPLES: u32 = 4;

// ---------------------------------------------------------------------------
// 材质（tex1 = 材质号直通，纹理数组层索引）
// ---------------------------------------------------------------------------

/// 泥土（Full 方块，tex1 = 1）。
const MAT_DIRT: u8 = 1;
/// 石头（Full 方块，tex1 = 2）。
const MAT_STONE: u8 = 2;
/// 玻璃（Full 方块；tex1 = 3 玻璃层）。**透明材质**：alpha 混合桶。
const MAT_GLASS: u8 = 3;
/// 原木（Full 方块，tex1 = 5 树皮层；无 per-face 分面，见模块文档）。
const MAT_LOG: u8 = 5;
/// 树叶（Full 方块；tex1 = 7 树叶层）。**透明材质**：alpha 测试镂空 + 混合桶。
const MAT_LEAVES: u8 = 7;

/// 透明材质集合：这些材质的 quad 进透明桶（alpha 混合、cull none）。
/// 新系统无 stb Transp/Force 几何概念，透明以材质属性表达（面字 tex1 判定）。
const TRANSPARENT_MATERIALS: [u8; 2] = [MAT_GLASS, MAT_LEAVES];

// ---------------------------------------------------------------------------
// 场景构建（VoxelModel）
// ---------------------------------------------------------------------------

/// 地形范围（含）：x,y ∈ [-TERRAIN, TERRAIN]（约 16×16 区块 = 单瓦片内）。
const TERRAIN: i32 = 512;
/// 平滑山丘高度（2..=10）：三个不同波长的正弦叠加，产生连绵起伏。
fn hill_height(x: i32, y: i32) -> i32 {
    let fx = x as f32;
    let fy = y as f32;
    let h = (fx * 0.11).sin() * (fy * 0.13).cos() * 3.0
        + (fx * 0.05 + 1.7).sin() * (fy * 0.06 + 0.4).sin() * 4.0
        + (fx * 0.23 + fy * 0.19).sin() * 1.5;
    (6.0 + h).round().clamp(2.0, 10.0) as i32
}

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

/// 在 (x,y) 的表面种一棵树：原木树干竖列 + 松散树叶冠。
/// 新系统 Full 形状互遮，树冠做成"外壳 + 稀疏内部"，保证外壳饱满。
/// `terrain_height` 返回 (x,y) 处地表高度（按需计算，避免与 TERRAIN 同规模
/// 的栈数组——大 TERRAIN 下栈溢出崩溃）。
fn add_tree(model: &mut VoxelModel, terrain_height: impl Fn(i32, i32) -> i32, x: i32, y: i32) {
    let base = terrain_height(x, y);
    let trunk_h = 3;
    // 裸露树干：base+1 ..= base+trunk_h。
    for z in (base + 1)..=(base + trunk_h) {
        let _ = model_set(model, I3::new(x, y, z), sym(Shape::Full, MAT_LOG));
    }
    // 树冠底部在树干顶端之上，中心 = 底部+2。
    let canopy_base = base + trunk_h + 1;
    let canopy_center = canopy_base + 2;
    // 树冠内部树干：canopy_base ..= canopy_center+1。
    for z in canopy_base..=(canopy_center + 1) {
        let _ = model_set(model, I3::new(x, y, z), sym(Shape::Full, MAT_LOG));
    }
    // 树冠：以 canopy_center 为中心的近似球（Chebyshev 距离裁剪成方块团）。
    for dz in -2i32..=2 {
        for dx in -2i32..=2 {
            for dy in -2i32..=2 {
                // 去掉最外 8 角呈圆润球状；内部距中心 >1 的格也去掉 → 松散树冠
                // （Full 互遮只留外壳，松散内部让外壳有起伏、不呆板）。
                let corner = dx.abs() == 2 && dy.abs() == 2 && dz.abs() == 2;
                let hollow = dx.abs() > 1 && dy.abs() > 1;
                let is_trunk = dx == 0 && dy == 0 && dz < 2;
                if corner || hollow || is_trunk {
                    continue;
                }
                let (lx, ly, lz) = (x + dx, y + dy, canopy_center + dz);
                if lz >= 2 && model.symbol_at(I3::new(lx, ly, lz)).is_air() {
                    let _ = model_set(model, I3::new(lx, ly, lz), sym(Shape::Full, MAT_LEAVES));
                }
            }
        }
    }
}

/// 在模型上 set 一个符号（单事务外逐次编辑；批量场景用编辑函数内 set）。
fn model_set(model: &mut VoxelModel, v: I3, s: Symbol) -> Result<(), voxel::EditError> {
    let mut e = model.begin_edit();
    e.set(v, s)?;
    e.publish();
    Ok(())
}

/// 符号构造（shape + material）。
fn sym(shape: Shape, material: u8) -> Symbol {
    Symbol::new(shape as u8, material)
}

/// 计时并打印耗时日志：`label` 左对齐 + 毫秒（两位小数）。
fn timed<T>(label: &str, f: impl FnOnce() -> T) -> T {
    let t = std::time::Instant::now();
    let r = f();
    println!("{label:<36} {:>10.2} ms", t.elapsed().as_secs_f64() * 1e3);
    r
}

/// 构建演示场景：山丘地形 + 玻璃/邻接石 + 斜坡 + 几棵树 + 远距方块（跨区块）。
fn build_world() -> VoxelModel {
    let mut model = VoxelModel::empty();

    // ---- 山丘：逐区块生成 Chunk 后整体替换（模型层簿记 O(区块)）----
    // 高度 2..=10 全部落在 z 区块 0。每块预计算 32×32 列高（每列一次
    // hill_height，避免 from_fn 闭包内按 z 层重复计算），再由列高表生成区块。
    {
        let mut e = model.begin_edit();
        let bmax = TERRAIN.div_euclid(32);
        for bx in -bmax..=bmax {
            for by in -bmax..=bmax {
                let mut col_h = [[0i32; 32]; 32];
                for ly in 0..32i32 {
                    for lx in 0..32i32 {
                        col_h[ly as usize][lx as usize] = hill_height(bx * 32 + lx, by * 32 + ly);
                    }
                }
                let chunk = Chunk::from_fn(move |lx, ly, lz| {
                    let h = col_h[ly][lx];
                    let z = lz as i32;
                    if z >= 1 && z <= h {
                        // 表层 2 格泥土，其余地下石头。
                        sym(Shape::Full, if z > h - 2 { MAT_DIRT } else { MAT_STONE })
                    } else {
                        Symbol::AIR
                    }
                })
                .expect("2 种符号不触发 TableFull");
                e.set_block(I3::new(bx, by, 0), chunk).unwrap();
            }
        }
        e.publish();
    }

    // ---- 玻璃块 + 邻接石头（验证透明桶 + 与实体邻接的剔除）----
    // 新系统 Full 形状互遮：玻璃底面（贴土）被遮、与石头的接触面被遮，其余可见。
    let gh = hill_height(5, 5);
    let _ = model_set(
        &mut model,
        I3::new(5, 5, gh + 1),
        sym(Shape::Full, MAT_GLASS),
    );
    let _ = model_set(
        &mut model,
        I3::new(6, 5, gh + 1),
        sym(Shape::Full, MAT_STONE),
    );

    // ---- 斜坡两个方向（RampUpYNeg=南低北高；RampDownYNeg=北低南高）----
    let sh = hill_height(13, 3);
    let _ = model_set(
        &mut model,
        I3::new(13, 3, sh + 1),
        sym(Shape::RampUpYNeg, MAT_STONE),
    );
    let _ = model_set(
        &mut model,
        I3::new(15, 3, sh + 1),
        sym(Shape::RampDownYNeg, MAT_STONE),
    );

    // ---- 随机几棵树 ----
    let mut rng = Rng(0x5EED);
    for _ in 0..6 {
        let tx = (rng.next() % (2 * TERRAIN as u32 - 4)) as i32 - TERRAIN + 2;
        let ty = (rng.next() % (2 * TERRAIN as u32 - 4)) as i32 - TERRAIN + 2;
        add_tree(&mut model, hill_height, tx, ty);
    }

    // ---- 远距方块：跨区块（触发多区块 + 展示区块平移）----
    let _ = model_set(&mut model, I3::new(200, 0, 1), sym(Shape::Full, MAT_STONE));
    let _ = model_set(&mut model, I3::new(200, 0, 2), sym(Shape::Full, MAT_STONE));
    let _ = model_set(&mut model, I3::new(201, 0, 1), sym(Shape::Full, MAT_GLASS));

    model
}

// ---------------------------------------------------------------------------
// 程序化纹理（16×16 RGBA 纹理数组）
// ---------------------------------------------------------------------------

/// 纹理层边长（纹素）。
const TEX_SIZE: u32 = 16;
/// tex_array1 层数：0 占位 / 1 泥土 / 2 石头 / 3 玻璃 / 5 树皮 / 7 树叶。
const TEX1_LAYERS: u32 = 8;
/// tex_array2 层数：0 必须全透明（alpha 合成 `mix(tex1, tex2, tex2.a)` 的缺省行为）。
const TEX2_LAYERS: u32 = 1;

/// Minecraft 方块纹理所在目录（真实 MC 资源包，16×16 PNG）。
const TEXTURE_DIR: &str = r"D:\textures\block";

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

/// 玻璃层：整面统一半透明（alpha 160）+ 透明孔填淡蓝，避免近隐形。
fn load_glass_layer() -> Vec<u8> {
    let mut px = load_layer("glass", [170, 220, 235]);
    for p in px.as_chunks_mut::<4>().0 {
        if p[3] < 16 {
            p[0] = 170;
            p[1] = 220;
            p[2] = 235;
        }
        p[3] = 160;
    }
    px
}

/// 颜色渗色：透明孔取其 4 邻域任一不透明像素的 RGB，避免过滤把黑 RGB 渗进实体边缘。
fn bleed_transparent_rgb(px: &mut [u8]) {
    let n = TEX_SIZE as usize;
    let idx = |x: usize, y: usize| (y * n + x) * 4;
    for _ in 0..2 {
        let src = px.to_vec();
        for y in 0..n {
            for x in 0..n {
                let i = idx(x, y);
                if src[i + 3] < 16 {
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

/// 树叶层：镂空 + 颜色渗色防黑边。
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
        placeholder,                          // 层 0：占位
        load_layer("dirt", [122, 85, 52]),    // 层 1：泥土
        load_layer("stone", [128, 128, 132]), // 层 2：石头
        load_glass_layer(),                   // 层 3：玻璃（淡蓝半透明）
        vec![0u8; n],                         // 层 4：占位（未用）
        load_layer("oak_log", [106, 84, 50]), // 层 5：树皮（原木）
        vec![0u8; n],                         // 层 6：占位（未用）
        load_leaves_layer(),                  // 层 7：树叶（镂空 + 颜色渗色）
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
const MIP_BLIT_WGSL: &str = r#"
@group(0) @binding(0) var src_tex: texture_2d_array<f32>;
@group(0) @binding(1) var src_sampler: sampler;

struct VsOut {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
};

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VsOut {
    var out: VsOut;
    let xy = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u));
    out.pos = vec4f(xy * 2.0 - 1.0, 0.0, 1.0);
    out.uv = xy;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4f {
    return textureSampleLevel(src_tex, src_sampler, in.uv, 0, 0.0);
}
"#;

/// 生成纹理数组的完整 mip 链：逐层 × 逐级，上一级 mip 双线性下采样到当前级。
fn generate_mipmaps(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    tex: &wgpu::Texture,
    layers: u32,
    mip_levels: u32,
    label: &str,
) -> Option<wgpu::SubmissionIndex> {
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
                    view_dimension: wgpu::TextureViewDimension::D2Array,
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

    // 单 mip、单层视图：采样维度须匹配纹理的绑定维度，渲染附件仍使用 D2。
    let mip_view = |mip, layer, dimension, usage| {
        tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some(label),
            dimension: Some(dimension),
            usage: Some(usage),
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
            let src = mip_view(
                mip - 1,
                layer,
                wgpu::TextureViewDimension::D2Array,
                wgpu::TextureUsages::TEXTURE_BINDING,
            );
            let dst = mip_view(
                mip,
                layer,
                wgpu::TextureViewDimension::D2,
                wgpu::TextureUsages::RENDER_ATTACHMENT,
            );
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
    queue.submit([encoder.finish()])
}

// ---------------------------------------------------------------------------
// 每瓦片 GPU 资源
// ---------------------------------------------------------------------------

/// 单个桶（opaque / transp）的 GPU 缓冲。
struct BucketGpu {
    vb: wgpu::Buffer,
    /// 填充索引（triangle list，每 quad 6 索引）。
    ib: wgpu::Buffer,
    /// 线框索引（line list，每 quad 10 索引）。
    ib_wire: wgpu::Buffer,
    fill_indices: u32,
    wire_indices: u32,
}

/// 每瓦片的 GPU 资源（顶点为瓦片局部坐标，draw 时经 dynamic transform 平移）。
struct BlockGpu {
    /// 瓦片 → transform 动态偏移（256B stride；64B 数据 + 填充）。
    offset_o: u32,
    offset_t: u32,
    opaque: Option<BucketGpu>,
    transp: Option<BucketGpu>,
}

/// 动态 uniform 偏移对齐（wgpu 要求 min_uniform_buffer_offset_alignment 倍数，通常 256）。
const TRANSFORM_STRIDE: usize = 256;

/// 相机放置缩放：让每个方块在视觉上呈现为 1/8 m。
///
/// 实现方式 = **摄像机的缩放**：transform 保持体素坐标（1 方块 = 1 单位，
/// 纹理每方块恰好一个周期），把相机的场景中心/半径/初始位置/移动速度
/// 放到 `CAMERA_SCALE` 倍远的坐标系里观察——方块视觉尺寸随之缩小 8 倍，
/// 纹理平铺不受影响（texgen 仍按体素坐标投影）。
const CAMERA_SCALE: f32 = 8.0;

// ---------------------------------------------------------------------------
// bootstarp 状态
// ---------------------------------------------------------------------------

struct MainState {
    // 体素系统（数据源 + 烘焙缓存）
    model: VoxelModel,
    cache: MeshCache,

    // 每瓦片 GPU 资源 + transform
    block_gpus: HashMap<I3, BlockGpu>,
    transform_buf: wgpu::Buffer,

    // 统计（窗口标题）
    opaque_quads: usize,
    transp_quads: usize,
    last_bake: BakeSummary,
    title_fps: u32,

    // GPU 管线
    pipeline_opaque: wgpu::RenderPipeline,
    pipeline_transp: wgpu::RenderPipeline,
    bind_group0: wgpu::BindGroup,
    /// per-tile transform（动态偏移），rebuild_gpu 时重建（尺寸变化须重绑）。
    bind_group1: Option<wgpu::BindGroup>,
    frame_buf: wgpu::Buffer,
    // MSAA 渲染目标（颜色 + 深度均为 MSAA_SAMPLES 采样），resolve 到 1 采样 frame。
    msaa_color: wgpu::Texture,
    msaa_depth: wgpu::Texture,
    // 线框调试（按键 L 切换）：LineList 管线。
    pipeline_opaque_wire: wgpu::RenderPipeline,
    pipeline_transp_wire: wgpu::RenderPipeline,
    wireframe: bool,

    // 相机（第一人称模型：位置 + yaw/pitch 朝向）
    aspect: f32,
    cam_pos: Vec3,
    cam_yaw: f32,
    cam_pitch: f32,
    captured: bool,
    /// 场景中心（new 时由模型 AABB 算出），用于初始机位与远平面。
    scene_center: Vec3,
    /// 场景包围球半径，用于远平面自适应。
    scene_radius: f32,
}

impl MainState {
    fn new(ctx: &mut Context) -> MainState {
        let model = timed("构建场景 build_world", build_world);
        let cache = MeshCache::new();
        // 按帧步进：首次烘焙不在此阻塞，由 update 每帧从队列出队一个瓦片烘焙。
        println!(
            "build_world: 按帧烘焙 {} 瓦片（合并窗口 {}³）",
            model.occupied_blocks().max(1),
            TILE_SIZE,
        );

        let device = &ctx.gfx.device;

        // 相机与远平面参数从模型 AABB 计算（model 之后 move 进 MainState）。
        // 相机坐标系 = 体素坐标 × CAMERA_SCALE（方块视觉 1/8 m，纹理不受影响）。
        let (mut scene_center, mut scene_radius, mut cam_pos) = (Vec3::ZERO, 10.0f32, Vec3::ZERO);
        if let Some(aabb) = model.aabb() {
            scene_center = Vec3::new(
                (aabb.min.x + aabb.max.x) as f32 * 0.5,
                (aabb.min.y + aabb.max.y) as f32 * 0.5,
                (aabb.min.z + aabb.max.z) as f32 * 0.5,
            ) * CAMERA_SCALE;
            let d = Vec3::new(
                (aabb.max.x - aabb.min.x) as f32,
                (aabb.max.y - aabb.min.y) as f32,
                (aabb.max.z - aabb.min.z) as f32,
            ) * CAMERA_SCALE;
            scene_radius = d.length() * 0.5;
            // 初始机位：场景中心上空 16 方块（体素）× CAMERA_SCALE。
            cam_pos = scene_center + Vec3::new(0.0, 0.0, 16.0 * CAMERA_SCALE);
        }

        // bind_group0 绑定真实的 frame_buf（相机每帧写入），由辅助函数一并创建。
        let (bind_group0, frame_buf) = timed("GPU 资源（纹理/mip/绑定）", || {
            create_bind_group0(ctx)
        });
        let mut st = MainState {
            model,
            cache,
            last_bake: BakeSummary {
                mode: BakeMode::Noop,
                rebaked: 0,
                total_tiles: 0,
                dirty: 0,
                quads: 0,
            },
            block_gpus: HashMap::new(),
            transform_buf: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("transform"),
                size: 1,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            opaque_quads: 0,
            transp_quads: 0,
            title_fps: 0,
            pipeline_opaque: create_pipeline(
                ctx,
                "opaque",
                None,
                None,
                wgpu::PrimitiveTopology::TriangleList,
            ),
            pipeline_transp: create_pipeline(
                ctx,
                "transp",
                None,
                Some(wgpu::BlendState::ALPHA_BLENDING),
                wgpu::PrimitiveTopology::TriangleList,
            ),
            bind_group0,
            bind_group1: None,
            frame_buf,
            msaa_color: create_msaa_color(ctx),
            msaa_depth: create_msaa_depth(ctx),
            pipeline_opaque_wire: create_pipeline(
                ctx,
                "opaque wire",
                None,
                None,
                wgpu::PrimitiveTopology::LineList,
            ),
            pipeline_transp_wire: create_pipeline(
                ctx,
                "transp wire",
                None,
                Some(wgpu::BlendState::ALPHA_BLENDING),
                wgpu::PrimitiveTopology::LineList,
            ),
            wireframe: false,
            aspect: 1.0,
            cam_pos,
            cam_yaw: std::f32::consts::PI,
            cam_pitch: -0.35,
            captured: false,
            scene_center,
            scene_radius,
        };

        let (w, h) = ctx.gfx.drawable_size();
        let (w, h) = (w.max(1.0) as u32, h.max(1.0) as u32);
        st.aspect = w as f32 / h.max(1) as f32;

        // 初始无烘焙内容（GPU 资源为空），由 update 每帧烘焙一个瓦片后
        // 增量重建（首次烘焙完成后内容逐帧补全）。
        st
    }

    /// 重建全部瓦片的 GPU 缓冲 + transform 动态偏移。
    ///
    /// CPU 侧烘焙是精细增量的（`bake` 只重扫受影响瓦片的面层局部）；此处为
    /// 演示简化，GPU 侧全量重建（瓦片数少，成本可忽略）。透明分桶按面字 tex1
    /// （= 材质号直通）判定透明材质集合。
    fn rebuild_gpu(&mut self, ctx: &mut Context) {
        let device = &ctx.gfx.device;
        let queue = &ctx.gfx.queue;

        // 拆桶：每瓦片 (tile, opaque 字, transp 字)。
        struct Bucket {
            tile: I3,
            opaque: Vec<u32>,
            transp: Vec<u32>,
        }
        let mut buckets: Vec<Bucket> = Vec::new();
        let mut opaque_quads = 0usize;
        let mut transp_quads = 0usize;
        for m in self.cache.tiles() {
            let mut op = Vec::new();
            let mut tr = Vec::new();
            for w in m.buckets[0].as_chunks::<WORDS_PER_QUAD>().0 {
                let f = FaceWord(w[1]);
                if TRANSPARENT_MATERIALS.contains(&(f.tex1() as u8)) {
                    tr.extend_from_slice(w);
                } else {
                    op.extend_from_slice(w);
                }
            }
            opaque_quads += op.len() / WORDS_PER_QUAD;
            transp_quads += tr.len() / WORDS_PER_QUAD;
            buckets.push(Bucket {
                tile: m.tile,
                opaque: op,
                transp: tr,
            });
        }
        self.opaque_quads = opaque_quads;
        self.transp_quads = transp_quads;

        // 每瓦片 GPU 缓冲。
        let mut gpus = HashMap::new();
        for (i, b) in buckets.iter().enumerate() {
            let make = |words: &[u32]| -> Option<BucketGpu> {
                if words.is_empty() {
                    return None;
                }
                let quads = words.len() / WORDS_PER_QUAD;
                let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("tile verts"),
                    contents: bytemuck::cast_slice(words),
                    usage: wgpu::BufferUsages::VERTEX,
                });
                let idx = quad_index_buffer(quads);
                let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("tile indices"),
                    contents: bytemuck::cast_slice(&idx),
                    usage: wgpu::BufferUsages::INDEX,
                });
                let wire = quad_wire_index_buffer(quads);
                let ib_wire = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("tile wire indices"),
                    contents: bytemuck::cast_slice(&wire),
                    usage: wgpu::BufferUsages::INDEX,
                });
                Some(BucketGpu {
                    vb,
                    ib,
                    ib_wire,
                    fill_indices: (quads * 6) as u32,
                    wire_indices: (quads * 10) as u32,
                })
            };
            gpus.insert(
                b.tile,
                BlockGpu {
                    offset_o: (i * 2 * TRANSFORM_STRIDE) as u32,
                    offset_t: (i * 2 * TRANSFORM_STRIDE + TRANSFORM_STRIDE) as u32,
                    opaque: make(&b.opaque),
                    transp: make(&b.transp),
                },
            );
        }
        self.block_gpus = gpus;

        // transform 动态 uniform：每瓦片 2 槽（opaque/transp 各一，内容相同）
        // stride 256B；t[0]=scale(1，保持体素坐标 → 纹理每方块一个周期)、
        // t[1]=translate(tile*TILE_SIZE)、t[2]=texgen 偏移(tile*TILE_SIZE)。
        // 视觉缩放由相机完成（CAMERA_SCALE），见模块文档。
        let n = buckets.len();
        let mut raw = vec![0u8; n * 2 * TRANSFORM_STRIDE];
        for (i, b) in buckets.iter().enumerate() {
            let (bx, by, bz) = (
                b.tile.x as f32 * TILE_SIZE as f32,
                b.tile.y as f32 * TILE_SIZE as f32,
                b.tile.z as f32 * TILE_SIZE as f32,
            );
            let data: [[f32; 4]; 3] = [[1.0, 1.0, 1.0, 0.0], [bx, by, bz, 0.0], [bx, by, bz, 0.0]];
            for slot in 0..2 {
                let base = (i * 2 + slot) * TRANSFORM_STRIDE;
                raw[base..base + 48].copy_from_slice(bytemuck::cast_slice(&data));
            }
        }
        if self.transform_buf.size() < raw.len() as u64 {
            self.transform_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("transform"),
                size: raw.len().max(1) as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        queue.write_buffer(&self.transform_buf, 0, &raw);

        // bind_group1 引用真实的 transform 缓冲（rebuild 后尺寸可能变化，须重建绑定）。
        // 动态偏移绑定的 resource 必须用 BufferBinding 限定单槽大小（48B）：
        // 若用 as_entire_binding() 会把整个 buffer 视为绑定范围，dynamic offset
        // 必须为 0（offset + 绑定范围 > buffer.size → 校验失败）。
        let bgl1 = create_bgl1(ctx);
        self.bind_group1 = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("group1"),
            layout: &bgl1,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &self.transform_buf,
                    offset: 0,
                    size: Some(wgpu::BufferSize::new(48).expect("48 > 0")),
                }),
            }],
        }));
    }

    /// 编辑一个体素 → publish（烘焙由 update 每帧步进，不在此阻塞）。
    fn edit_voxel(&mut self, _ctx: &mut Context, pos: I3, s: Symbol) {
        let mut e = self.model.begin_edit();
        if e.set(pos, s).is_ok() {
            e.publish();
            println!("编辑 {pos:?} → {:?}（烘焙逐帧推进）", s);
        } else {
            // 编辑失败（如符号表满）→ 放弃事务。
            e.discard();
        }
    }

    /// 相机前方 `dist` 处的瞄准体素（向下取整）。
    ///
    /// 相机在放大 `CAMERA_SCALE` 倍的坐标系里，瞄准目标须换算回体素坐标。
    fn aim_pos(&self, dist: f32) -> I3 {
        let p = (self.cam_pos + self.forward() * dist) / CAMERA_SCALE;
        I3::new(p.x.floor() as i32, p.y.floor() as i32, p.z.floor() as i32)
    }

    /// 水平朝向单位向量（yaw 绕 Z，Z-up）。
    fn forward(&self) -> Vec3 {
        let (sy, cy) = self.cam_yaw.sin_cos();
        let (sp, cp) = self.cam_pitch.sin_cos();
        Vec3::new(cy * cp, sy * cp, sp)
    }
}

// ---------------------------------------------------------------------------
// 渲染管线与绑定（模块级辅助，避免 borrow 纠缠）
// ---------------------------------------------------------------------------

/// 主渲染管线（group0 + group1，见 uniforms::BINDINGS）。
fn create_pipeline(
    ctx: &Context,
    label: &str,
    cull: Option<wgpu::Face>,
    blend: Option<wgpu::BlendState>,
    topology: wgpu::PrimitiveTopology,
) -> wgpu::RenderPipeline {
    let device = &ctx.gfx.device;
    let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("voxel shader"),
        source: wgpu::ShaderSource::Wgsl(shader::WGSL_SRC.into()),
    });
    let bgl0 = create_bgl0(ctx);
    let bgl1 = create_bgl1(ctx);
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("voxel layout"),
        bind_group_layouts: &[Some(&bgl0), Some(&bgl1)],
        immediate_size: 0,
    });
    let vertex_layouts = [
        Some(wgpu::VertexBufferLayout {
            array_stride: 8,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Uint32,
                offset: 0,
                shader_location: 0,
            }],
        }),
        Some(wgpu::VertexBufferLayout {
            array_stride: 8,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Uint32,
                offset: 4,
                shader_location: 1,
            }],
        }),
    ];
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
            front_face: wgpu::FrontFace::Cw,
            cull_mode: cull,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Greater),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState {
            count: MSAA_SAMPLES,
            ..Default::default()
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader_module,
            entry_point: Some(shader::FS_ENTRY),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: ctx.gfx.surface_format,
                blend,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

/// group0 绑定布局（与 uniforms::BINDINGS 槽位一致；transform 在 group1）。
fn create_bgl0(ctx: &Context) -> wgpu::BindGroupLayout {
    ctx.gfx
        .device
        .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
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
        })
}

/// group1 绑定布局：per-tile transform（**动态偏移**，每瓦片一个）。
fn create_bgl1(ctx: &Context) -> wgpu::BindGroupLayout {
    ctx.gfx
        .device
        .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("group1"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: wgpu::BufferSize::new(48),
                },
                count: None,
            }],
        })
}

/// group0 绑定组（静态缓冲/纹理，创建一次）并返回其绑定的 frame 缓冲
/// （相机 view_proj/camera_pos 每帧写入该缓冲）。
fn create_bind_group0(ctx: &Context) -> (wgpu::BindGroup, wgpu::Buffer) {
    let device = &ctx.gfx.device;
    let bgl0 = create_bgl0(ctx);

    // ---- 静态缓冲 ----
    let storage = |label: &str, data: &[[f32; 4]]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::cast_slice(data),
            usage: wgpu::BufferUsages::STORAGE,
        })
    };
    let normal_buf = storage("normal_table", &uniforms::normals_default());
    let merged: Vec<[f32; 4]> = uniforms::texgen_default()
        .into_iter()
        .chain(uniforms::palette_default())
        .chain(uniforms::texscale_default())
        .collect();
    let table_buf = storage("merged_table", &merged);
    // 环境光：恒定色抬到 0.65，避免 Down 面纯黑（默认 0.5 与平行光恰好抵消）。
    let mut ambient = uniforms::ambient_default();
    ambient[2] = [0.65, 0.65, 0.65, 0.0];
    let ambient_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ambient"),
        contents: bytemuck::cast_slice(&ambient),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    // 单点光源：[0]=位置（场景上方），[1]=颜色。
    let light_source: [[f32; 4]; 2] = [[0.0, 0.0, 40.0, 0.0], [0.9, 0.85, 0.8, 0.0]];
    let light_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("light_source"),
        contents: bytemuck::cast_slice(&light_source),
        usage: wgpu::BufferUsages::UNIFORM,
    });

    // ---- 纹理数组 ----
    const MIP_LEVELS: u32 = 5; // log2(16)+1
    let (tex1_bytes, tex2_bytes) = texture_bytes();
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
            // 即使只含一层，材质和 mip blit 也按数组纹理绑定。
            texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2Array),
        });
        queue_write_texture(ctx, &tex, data, layers);
        let view = tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some(label),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        (tex, view)
    };
    let (tex1, tex1_view) = make_tex(TEX1_LAYERS, &tex1_bytes, "tex_array1");
    let (tex2, tex2_view) = make_tex(TEX2_LAYERS, &tex2_bytes, "tex_array2");
    for (tex, layers, label) in [(&tex1, TEX1_LAYERS, "tex1"), (&tex2, TEX2_LAYERS, "tex2")] {
        let submission = generate_mipmaps(device, &ctx.gfx.queue, tex, layers, MIP_LEVELS, label);
        assert!(
            submission.is_some() || ctx.gfx.adapter_info.backend == wgpu::Backend::BrowserWebGpu,
            "wgpu rejected mipmap submission for {label}",
        );
    }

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

    let frame_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("frame"),
        size: 80, // mat4x4(64) + camera_pos vec4(16)
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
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
    (bind, frame_buf)
}

fn queue_write_texture(ctx: &Context, tex: &wgpu::Texture, data: &[u8], layers: u32) {
    ctx.gfx.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: tex,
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
}

// BindGroupLayout entry 构造辅助。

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

fn create_msaa_color(ctx: &Context) -> wgpu::Texture {
    let device = &ctx.gfx.device;
    let (w, h) = ctx.gfx.drawable_size();
    let (w, h) = (w.max(1.0) as u32, h.max(1.0) as u32);
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("msaa color"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: MSAA_SAMPLES,
        dimension: wgpu::TextureDimension::D2,
        format: ctx.gfx.surface_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

fn create_msaa_depth(ctx: &Context) -> wgpu::Texture {
    let device = &ctx.gfx.device;
    let (w, h) = ctx.gfx.drawable_size();
    let (w, h) = (w.max(1.0) as u32, h.max(1.0) as u32);
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("msaa depth"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: MSAA_SAMPLES,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

impl event::EventHandler for MainState {
    fn update(&mut self, ctx: &mut Context) -> GameResult {
        // ---- 烘焙：rayon 后台并行处理全部待处理瓦片，主线程结算 ----
        // 编辑/新版本把受影响瓦片入队后，线程池并行烘焙；scope 返回时全部
        // 完成，bake 结束后内容即完整。主线程仅做入队/结算，不参与烘焙。
        let snap = self.model.snapshot();
        let summary = self.cache.bake(&self.model, &snap);
        let baked = summary.mode != BakeMode::Noop;
        if baked {
            self.last_bake = summary;
        }
        if summary.rebaked > 0 {
            self.rebuild_gpu(ctx);
        }

        // 第一人称 WASD 移动：仅在已捕获鼠标时响应。
        if self.captured {
            let pressed = |code: KeyCode| ctx.keyboard.is_key_down(code);

            let dt = ctx.time.delta_secs();
            // 相机坐标系放大 CAMERA_SCALE 倍，移动速度同比例（保持 12 方块/秒观感）。
            const SPEED: f32 = 12.0 * CAMERA_SCALE;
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

        // 有烘焙结果或整数 FPS 变化时才更新标题；空闲帧不覆盖最近一次烘焙摘要。
        let fps = ctx.time.fps().round() as u32;
        if baked || fps != self.title_fps {
            self.title_fps = fps;
            let s = self.last_bake;
            ctx.gfx.window.set_title(&format!(
                "{TITLE} | {fps} FPS | v{} | {:?}: {} rebaked / {} dirty | \
                 {} 瓦片（待烘焙 {}）/ {} quad（{} opaque + {} transp）",
                self.cache.baked_version(),
                s.mode,
                s.rebaked,
                s.dirty,
                self.cache.tile_count(),
                self.cache.pending_tiles(),
                self.opaque_quads + self.transp_quads,
                self.opaque_quads,
                self.transp_quads,
            ));
        }
        Ok(())
    }

    fn draw(&mut self, ctx: &mut Context) -> GameResult {
        // ---- 第一人称相机 ----
        let eye = self.cam_pos;
        let view = look_at_mat4(eye, eye + self.forward(), Vec3::Z);
        let far = (eye.distance(self.scene_center) + self.scene_radius) * 2.0;
        let proj = directx::perspective(70f32.to_radians(), self.aspect, far, 0.1);
        let view_proj = proj * view;

        // frame uniform：列主序 mat4x4 + camera_pos。
        let mut frame_data = [0.0f32; 20];
        frame_data[..16].copy_from_slice(&view_proj.to_cols_array());
        frame_data[16..19].copy_from_slice(&eye.to_array());
        ctx.gfx
            .queue
            .write_buffer(&self.frame_buf, 0, bytemuck::cast_slice(&frame_data));

        // ---- 体素渲染 pass：MSAA → resolve 到 1 采样 frame ----
        let frame = ctx.gfx.acquire_frame()?;
        let msaa_color = self
            .msaa_color
            .create_view(&wgpu::TextureViewDescriptor::default());
        let msaa_depth = self
            .msaa_depth
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut enc = ctx
            .gfx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("voxel pass"),
            });
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("voxel pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &msaa_color,
                    depth_slice: None,
                    resolve_target: Some(frame.view()),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.05,
                            g: 0.06,
                            b: 0.10,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Discard,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &msaa_depth,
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
            let wire = self.wireframe;
            let bg1 = self
                .bind_group1
                .as_ref()
                .expect("rebuild_gpu 后必有 group1");

            // ---- opaque 桶：全部瓦片（cull Back）----
            for blk in self.block_gpus.values() {
                if let Some(g) = &blk.opaque {
                    let (pipe, ib, n) = if wire {
                        (&self.pipeline_opaque_wire, &g.ib_wire, g.wire_indices)
                    } else {
                        (&self.pipeline_opaque, &g.ib, g.fill_indices)
                    };
                    pass.set_pipeline(pipe);
                    pass.set_bind_group(1, bg1, &[blk.offset_o]);
                    pass.set_vertex_buffer(0, g.vb.slice(..));
                    pass.set_vertex_buffer(1, g.vb.slice(..));
                    pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..n, 0, 0..1);
                }
            }
            // ---- transp 桶（alpha 混合、cull none）----
            for blk in self.block_gpus.values() {
                if let Some(g) = &blk.transp {
                    let (pipe, ib, n) = if wire {
                        (&self.pipeline_transp_wire, &g.ib_wire, g.wire_indices)
                    } else {
                        (&self.pipeline_transp, &g.ib, g.fill_indices)
                    };
                    pass.set_pipeline(pipe);
                    pass.set_bind_group(1, bg1, &[blk.offset_t]);
                    pass.set_vertex_buffer(0, g.vb.slice(..));
                    pass.set_vertex_buffer(1, g.vb.slice(..));
                    pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..n, 0, 0..1);
                }
            }
        }
        let submission = ctx.gfx.queue.submit([enc.finish()]);
        if submission.is_none() && ctx.gfx.adapter_info.backend != wgpu::Backend::BrowserWebGpu {
            return Err(BootError::Generic(
                "wgpu rejected voxel draw submission".into(),
            ));
        }
        frame.present();
        Ok(())
    }

    fn resize_event(&mut self, ctx: &mut Context, width: f32, height: f32) -> GameResult {
        self.aspect = width / height.max(1.0);
        self.msaa_color = create_msaa_color(ctx);
        self.msaa_depth = create_msaa_depth(ctx);
        Ok(())
    }

    /// L 键切换线框；T 放置方块（材质轮换）；G 删除相机前方方块；Esc 释放鼠标。
    fn key_down_event(
        &mut self,
        ctx: &mut Context,
        input: KeyEvent,
        _repeated: bool,
    ) -> GameResult {
        match &input.logical_key {
            Key::Character(c) if c.eq_ignore_ascii_case("l") => {
                self.wireframe = !self.wireframe;
            }
            // 放置：相机前方 5 方块（放大坐标系 5*CAMERA_SCALE），材质轮换。
            Key::Character(c) if c.eq_ignore_ascii_case("t") => {
                let pos = self.aim_pos(5.0 * CAMERA_SCALE);
                let mat = match self.cache.baked_version() % 4 {
                    0 => MAT_DIRT,
                    1 => MAT_STONE,
                    2 => MAT_LOG,
                    _ => MAT_LEAVES,
                };
                self.edit_voxel(ctx, pos, sym(Shape::Full, mat));
            }
            // 删除：相机前方 5 方块（该格非空气才删）。
            Key::Character(c) if c.eq_ignore_ascii_case("g") => {
                let pos = self.aim_pos(5.0 * CAMERA_SCALE);
                if !self.model.symbol_at(pos).is_air() {
                    self.edit_voxel(ctx, pos, Symbol::AIR);
                }
            }
            Key::Named(NamedKey::Escape) if self.captured => {
                self.captured = false;
                ctx.gfx.window.set_cursor_grab(CursorGrabMode::None)?;
                ctx.gfx.window.set_cursor_visible(true);
            }
            _ => {}
        }
        Ok(())
    }

    /// 点左键进入第一人称：锁定并隐藏光标。
    fn mouse_button_down_event(
        &mut self,
        ctx: &mut Context,
        button: MouseButton,
        _x: f32,
        _y: f32,
    ) -> GameResult {
        if button == MouseButton::Left && !self.captured {
            self.captured = true;
            ctx.gfx.window.set_cursor_grab(CursorGrabMode::Locked)?;
            ctx.gfx.window.set_cursor_visible(false);
        }
        Ok(())
    }

    /// 鼠标位移旋转视角（设备原始位移，光标锁定后仍持续上报）。
    fn raw_mouse_motion_event(&mut self, _ctx: &mut Context, dx: f64, dy: f64) -> GameResult {
        if self.captured {
            const SENS: f32 = 0.0032;
            self.cam_yaw -= dx as f32 * SENS;
            self.cam_pitch = (self.cam_pitch - dy as f32 * SENS).clamp(-1.55, 1.55);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::{sync::mpsc, time::Duration};

    use bootstarp_render::{GraphicsOptions, OffscreenDevice};

    use super::generate_mipmaps;

    #[test]
    #[ignore = "requires the physical Vulkan adapter; use scripts/run-with-vulkan.sh"]
    fn vulkan_mip_blit_preserves_array_layers() {
        let gpu = OffscreenDevice::new_blocking(GraphicsOptions::strict_vulkan())
            .expect("mip blit test requires a physical Vulkan adapter");
        let (device, queue) = (&gpu.device, &gpu.queue);
        let extent = wgpu::Extent3d {
            width: 2,
            height: 2,
            depth_or_array_layers: 2,
        };
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mip blit regression array"),
            size: extent,
            mip_level_count: 2,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2Array),
        });
        let colors = [[255u8, 0, 0, 255], [0, 0, 255, 255]];
        let texels = colors.map(|color| [color; 4]);
        queue.write_texture(
            tex.as_image_copy(),
            bytemuck::cast_slice(&texels),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(extent.width * 4),
                rows_per_image: Some(extent.height),
            },
            extent,
        );
        generate_mipmaps(
            device,
            queue,
            &tex,
            extent.depth_or_array_layers,
            2,
            "regression",
        )
        .expect("wgpu rejected the Vulkan mip blit submission");

        let pitch = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("read back both mip 1 layers"),
            size: u64::from(pitch) * u64::from(extent.depth_or_array_layers),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                mip_level: 1,
                ..tex.as_image_copy()
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(pitch),
                    rows_per_image: Some(1),
                },
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                ..extent
            },
        );
        let submission = queue
            .submit([encoder.finish()])
            .expect("wgpu rejected the Vulkan mip 1 readback submission");
        let slice = readback.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        let timeout = Duration::from_secs(10);
        device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: Some(timeout),
            })
            .expect("Vulkan mip 1 readback did not complete");
        rx.recv_timeout(timeout)
            .expect("no map callback for mip 1 readback")
            .expect("failed to map mip 1 readback");
        let data = slice
            .get_mapped_range()
            .expect("failed to read mip 1 bytes");
        for (layer, color) in colors.iter().enumerate() {
            let offset = layer * pitch as usize;
            assert_eq!(&data[offset..offset + 4], color, "mip 1 layer {layer}");
        }
        drop(data);
        readback.unmap();
    }
}

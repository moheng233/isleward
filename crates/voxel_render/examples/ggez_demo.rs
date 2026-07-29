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
use ggez::{Context, GameResult};
use std::sync::Arc;
use voxel_render::encode::{WORDS_PER_QUAD, quad_index_buffer};
use voxel_render::input::{GeoSource, Input};
use voxel_render::mesher::{Aabb, MeshMaker};
use voxel_render::shader;
use voxel_render::uniforms;
use wgpu::util::DeviceExt;

fn main() -> GameResult {
    let cb = ggez::ContextBuilder::new("voxel_render_demo", "isleward")
        .window_setup(ggez::conf::WindowSetup::default().title("voxel_render demo"))
        .window_mode(ggez::conf::WindowMode::default().dimensions(1024.0, 768.0))
        .backend(ggez::conf::Backend::Vulkan);
    let (mut ctx, event_loop) = cb.build()?;
    let state = MainState::new(&mut ctx);
    event::run(ctx, event_loop, state)
}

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

// ---------------------------------------------------------------------------
// 体素世界（照搬 lib.rs 测试的 World 约定：含 1 体素 halo，Z 连续存储）
// ---------------------------------------------------------------------------

/// 逻辑尺寸（不含 halo）。
const WORLD_X: i32 = 3;
const WORLD_Y: i32 = 3;
const WORLD_Z: i32 = 16;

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

    /// 构造演示场景：起伏地形 + 玻璃/邻接石 + 植物 + slab/slope。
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

        // 起伏地形：高度 2..=4，z=1..=h 填满泥土，表层点缀石头。
        // 实心几何显式写 Geom::Solid(2)。
        const SOLID: u8 = 2;
        for x in 1..=WORLD_X {
            for y in 1..=WORLD_Y {
                let h = 2 + ((x * 7 + y * 13) % 3);
                for z in 1..=h {
                    let bt = if z == h && (x + y) % 5 == 0 {
                        BT_STONE
                    } else {
                        BT_DIRT
                    };
                    w.set(x, y, z, bt, SOLID);
                }
            }
        }

        // 玻璃块（Transp，几何字节 = Geom::Transp(3)）+ 邻接石头：
        // 验证"与 solid 邻接的面不剔除、同类型互遮剔除"。
        w.set(5, 5, 5, BT_GLASS, 3);
        w.set(6, 5, 5, BT_STONE, SOLID);

        // 植物（Geom::CrossedPair(10)）立在山顶。
        w.set(10, 10, 4, BT_PLANT, 10);

        // slab 与斜坡：Geom::SlabUpper(4) / Geom::FloorSlopeNorthIsTop(6)。
        w.set(12, 3, 5, BT_STONE, 4);
        w.set(13, 3, 5, BT_STONE, 6);

        w
    }

    /// 网格化，按"Transp 体素的面"分桶。返回 (不透明 quad 字, 透明 quad 字, 场景 AABB)。
    fn mesh(&self) -> (Vec<u32>, Vec<u32>, Aabb) {
        let input = Input {
            blocktype: &self.bt,
            geo: GeoSource::Voxel(&self.geo),
            ..Input::new(&self.bt)
        };
        let range = (1, 1, 1, WORLD_X + 1, WORLD_Y + 1, WORLD_Z + 1);
        let mut mm = MeshMaker::new(input, range, self.x_stride, self.y_stride)
            .expect("world dimensions within limits");

        let mut opaque: Vec<u32> = Vec::new();
        let mut transp: Vec<u32> = Vec::new();
        mm.for_each_quad(|q| {
            if self.quad_is_transp(&q) {
                transp.extend_from_slice(&q.words);
            } else {
                opaque.extend_from_slice(&q.words);
            }
        });

        let bounds = mm.bounds().expect("demo scene is not empty");
        (opaque, transp, bounds)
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
        (1..=WORLD_X).contains(&x)
            && (1..=WORLD_Y).contains(&y)
            && (1..=WORLD_Z).contains(&z)
            && self.geo_at(x, y, z) == 3
    }
}

// ---------------------------------------------------------------------------
// 程序化纹理（16×16 RGBA 纹理数组）
// ---------------------------------------------------------------------------

/// 纹理层边长（纹素）。
const TEX_SIZE: u32 = 16;
/// tex_array1 层数：0 占位 / 1 泥土 / 2 石头 / 3 玻璃 / 4 植物。
const TEX1_LAYERS: u32 = 5;
/// tex_array2 层数：0 必须全透明（alpha 合成 `mix(tex1, tex2, tex2.a)` 的缺省行为）。
const TEX2_LAYERS: u32 = 1;

/// 确定性伪随机（xorshift32），避免引入 rand 依赖。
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

/// 生成一层 16×16 RGBA 像素。`base` 为基础色，`noise` 为亮度抖动幅度，
/// `alpha_fn` 决定每纹素 alpha（植物层用它抠出透明孔）。
fn make_layer(base: [u8; 3], noise: u8, seed: u32, alpha_fn: impl Fn(u32, u32) -> u8) -> Vec<u8> {
    let mut rng = Rng(seed | 1);
    let mut px = Vec::with_capacity((TEX_SIZE * TEX_SIZE * 4) as usize);
    for y in 0..TEX_SIZE {
        for x in 0..TEX_SIZE {
            let jitter = (rng.next() % (u32::from(noise) * 2 + 1)) as i32 - i32::from(noise);
            for c in base {
                px.push(c.saturating_add(jitter as u8));
            }
            px.push(alpha_fn(x, y));
        }
    }
    px
}

/// 植物纹理：绿色竖条 + 顶部叶冠图案，背景全透明（CrossedPair 镂空）。
fn plant_alpha(x: u32, y: u32) -> u8 {
    let stem = (6..=9).contains(&x) && y >= 4;
    let crown = (3..=12).contains(&x) && (1..=5).contains(&y);
    if stem || crown { 255 } else { 0 }
}

/// 组装两张纹理数组的像素数据（层顺序连续拼接）。
fn texture_bytes() -> (Vec<u8>, Vec<u8>) {
    let opaque = |x: u32, y: u32| {
        let _ = (x, y);
        255u8
    };
    let tex1 = [
        make_layer([0, 0, 0], 0, 1, opaque), // 层 0：占位（不会被采样）
        make_layer([122, 85, 52], 24, 2, opaque), // 层 1：泥土（棕底噪点）
        make_layer([128, 128, 132], 20, 3, opaque), // 层 2：石头（灰底噪点）
        make_layer([170, 220, 235], 6, 4, |x, y| {
            // 层 3：玻璃（淡蓝半透明，边缘略亮模拟边框）
            if x == 0 || y == 0 || x == TEX_SIZE - 1 || y == TEX_SIZE - 1 {
                200
            } else {
                90
            }
        }),
        make_layer([58, 148, 52], 18, 5, plant_alpha), // 层 4：植物（带透明孔）
    ]
    .concat();
    let tex2 = make_layer([0, 0, 0], 0, 6, |x, y| {
        let _ = (x, y);
        0u8 // 层 0 全透明：alpha 合成时 albedo = tex1
    });
    (tex1, tex2)
}

// ---------------------------------------------------------------------------
// ggez 状态
// ---------------------------------------------------------------------------

/// 片元 WGSL 组装：在 `combine_fragment` 基础上把三个静态表合并为单 storage。
///
/// ggez 将 `max_storage_buffers_per_shader_stage` 硬编码为 2，而 crate 的片元
/// WGSL 用 3 个 storage（texgen/color_table/texscale）。此处文本替换合并：
/// `table[0..64]=texgen`、`[64..128]=color_table`、`[128..256]=texscale`，
/// 顶点 `normal_table` 保持独立（vertex 阶段 1 个 storage，不超限）。
fn merged_table_fragment() -> String {
    shader::combine_fragment(shader::DEFAULT_LIGHTING_WGSL, shader::DEFAULT_FOG_WGSL)
        // 三表声明合并为一个
        .replace(
            "@group(0) @binding(3) var<storage, read> texgen: array<vec4f, 64>;\n\
             @group(0) @binding(4) var<storage, read> color_table: array<vec4f, 64>;\n\
             @group(0) @binding(5) var<storage, read> texscale: array<vec4f, 128>;",
            "@group(0) @binding(3) var<storage, read> table: array<vec4f, 256>;",
        )
        // texgen[…] → table[…]（texgen 在 [0,64)，偏移 0）
        .replace("texgen[", "table[")
        // color_table[…] → table[64u + …]
        .replace(
            "color_table[color_id & 63u]",
            "table[64u + (color_id & 63u)]",
        )
        // texscale[…] → table[128u + …]
        .replace("texscale[tex1_id & 127u]", "table[128u + (tex1_id & 127u)]")
        .replace("texscale[tex2_id & 127u]", "table[128u + (tex2_id & 127u)]")
}

struct MainState {
    // CPU 侧统计（HUD 显示）
    opaque_quads: usize,
    transp_quads: usize,
    bounds: Aabb,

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
    depth: graphics::ScreenImage,

    // 相机
    center: Vec3,
    aspect: f32,
}

impl MainState {
    fn new(ctx: &mut Context) -> MainState {
        let world = World::demo();
        let (opaque, transp, bounds) = world.mesh();
        let opaque_quads = opaque.len() / WORDS_PER_QUAD;
        let transp_quads = transp.len() / WORDS_PER_QUAD;
        println!(
            "meshed: {opaque_quads} opaque quads, {transp_quads} transp quads, \
             bounds = {:?} .. {:?}",
            bounds.min, bounds.max,
        );

        let device = &ctx.gfx.wgpu().device;
        let queue = &ctx.gfx.wgpu().queue;

        // ---- 着色器（vs/fs 各自 module：两者含同名 FrameUniforms 结构体，
        // 合并在同一 module 会触发 WGSL 重定义错误）----
        let vs_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("voxel vs"),
            source: wgpu::ShaderSource::Wgsl(shader::VERTEX_WGSL.into()),
        });
        // ggez 把 max_storage_buffers_per_shader_stage 硬编码为 2，而 crate 的片元
        // WGSL 用 3 个 storage（texgen/color_table/texscale）。此处把三表合并为单个
        // storage buffer 规避：table[0..64]=texgen、[64..128]=color_table、[128..256]=texscale。
        let fs_wgsl = merged_table_fragment();
        let fs_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("voxel fs"),
            source: wgpu::ShaderSource::Wgsl(fs_wgsl.into()),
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

        // ---- 纹理数组（单次 write：wgpu 29 create_texture_with_data 不支持多层）----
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
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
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
            tex.create_view(&wgpu::TextureViewDescriptor {
                label: Some(label),
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            })
        };
        let tex1_view = make_tex(TEX1_LAYERS, &tex1_bytes, "tex_array1");
        let tex2_view = make_tex(TEX2_LAYERS, &tex2_bytes, "tex_array2");
        let _ = layer_bytes;

        // 采样器：edge clamp 依赖 Repeat 寻址（fract 后 wrap 语义），线性过滤。
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("tex sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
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
        let make_pipeline =
            |label: &str, cull: Option<wgpu::Face>, blend: Option<wgpu::BlendState>| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&layout),
                    vertex: wgpu::VertexState {
                        module: &vs_module,
                        entry_point: Some("vs_main"),
                        compilation_options: Default::default(),
                        buffers: &vertex_layouts,
                    },
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        strip_index_format: None,
                        front_face: wgpu::FrontFace::Ccw,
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
                    multisample: wgpu::MultisampleState::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: &fs_module,
                        entry_point: Some("fs_main"),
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
        // 体素 quad 的绕序：透视投影（proj 翻转 Y）+ look_at 之后正面呈顺时针，
        // 故剔除 Front 才是正确的背面剔除（若改投影/视图需复核绕序方向）。
        let pipeline_opaque = make_pipeline("opaque", Some(wgpu::Face::Front), None);
        let pipeline_transp = make_pipeline("transp", None, Some(wgpu::BlendState::ALPHA_BLENDING));

        let depth = graphics::ScreenImage::new_depth(ctx);
        let (w, h) = ctx.gfx.drawable_size();
        let center = Vec3::new(
            (bounds.min[0] + bounds.max[0]) * 0.5,
            (bounds.min[1] + bounds.max[1]) * 0.5,
            (bounds.min[2] + bounds.max[2]) * 0.5,
        );

        MainState {
            opaque_quads,
            transp_quads,
            bounds,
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
            depth,
            center,
            aspect: w / h.max(1.0),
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
    fn update(&mut self, _ctx: &mut Context) -> GameResult {
        Ok(())
    }

    fn draw(&mut self, ctx: &mut Context) -> GameResult {
        // ---- 相机：绕场景中心缓慢旋转（Z-up 世界）----
        let t = ctx.time.time_since_start().as_secs_f32() * 0.4;
        let eye = self.center + Vec3::new(t.cos() * 26.0, t.sin() * 26.0, 16.0);
        let view = Mat4::look_at_rh(eye, self.center, Vec3::Z);
        // reverse-Z：perspective_rh 交换 near/far（ggez cube.rs 范式）。
        let proj = Mat4::perspective_rh(60f32.to_radians(), self.aspect, 100.0, 0.1);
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
            let depth = self.depth.image(ctx);
            let cmd = ctx.gfx.commands().expect("frame in progress");
            let mut pass = cmd.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("voxel pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: frame.wgpu(),
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.05,
                            g: 0.06,
                            b: 0.10,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth.wgpu(),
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

            pass.set_pipeline(&self.pipeline_opaque);
            pass.set_vertex_buffer(0, self.vb_opaque.slice(..));
            pass.set_vertex_buffer(1, self.vb_opaque.slice(..));
            pass.set_index_buffer(self.ib_opaque.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..self.opaque_indices, 0, 0..1);

            if let (Some(vb), Some(ib)) = (&self.vb_transp, &self.ib_transp) {
                pass.set_pipeline(&self.pipeline_transp);
                pass.set_vertex_buffer(0, vb.slice(..));
                pass.set_vertex_buffer(1, vb.slice(..));
                pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..self.transp_indices, 0, 0..1);
            }
        }

        // ---- HUD（ggez 2D，覆盖在体素画面之上；ggez 负责 present）----
        let mut canvas = graphics::Canvas::from_frame(ctx, None);
        canvas.draw(
            &graphics::Text::new(format!(
                "voxel_render demo | {} opaque + {} transp quads | bounds {:?}..{:?} | {:.0} FPS",
                self.opaque_quads,
                self.transp_quads,
                self.bounds.min.map(|v| v as i32),
                self.bounds.max.map(|v| v as i32),
                ctx.time.fps(),
            )),
            Vec3::new(10.0, 10.0, 0.0).truncate(),
        );
        canvas.finish(ctx)
    }

    fn resize_event(&mut self, _ctx: &mut Context, width: f32, height: f32) -> GameResult {
        self.aspect = width / height.max(1.0);
        Ok(())
    }
}

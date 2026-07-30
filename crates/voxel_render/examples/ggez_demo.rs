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
use voxel_render::input::{GeoSource, Input};
use voxel_render::mesher::{Aabb, MeshMaker};
use voxel_render::shader;
use voxel_render::uniforms;
use wgpu::util::DeviceExt;

fn main() -> GameResult {
    let cb = ggez::ContextBuilder::new("voxel_render_demo", "isleward")
        .window_setup(ggez::conf::WindowSetup::default().title("voxel_render demo").vsync(true))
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

// ---------------------------------------------------------------------------
// 体素世界（照搬 lib.rs 测试的 World 约定：含 1 体素 halo，Z 连续存储）
// ---------------------------------------------------------------------------

/// 逻辑尺寸（不含 halo）。
const WORLD_X: i32 = 126;
const WORLD_Y: i32 = 126;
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
// mip 链生成（远处纹理消 moiré）
// ---------------------------------------------------------------------------

/// 每 quad 的线框线索引：两个三角形 [0,1,2]/[0,2,3] 的全部边（去重）。
/// LineList 拓扑下每 quad 10 索引：[0,1],[1,2],[0,2],[2,3],[3,0]。
fn quad_wire_index_buffer(quad_count: usize) -> Vec<u32> {
    let mut idx = Vec::with_capacity(quad_count * 10);
    for q in 0..quad_count as u32 {
        let b = q * 4;
        idx.extend_from_slice(&[
            b, b + 1, // 边 0-1
            b + 1, b + 2, // 边 1-2
            b, b + 2, // 对角 0-2
            b + 2, b + 3, // 边 2-3
            b + 3, b, // 边 3-0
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
    // MSAA 渲染目标（颜色 + 深度均为 MSAA_SAMPLES 采样），resolve 到 1 采样 frame。
    msaa_color: graphics::ScreenImage,
    msaa_depth: graphics::ScreenImage,
    // 线框调试（按键 L 切换）：LineList 管线 + 每 quad 三角形边线索引。
    pipeline_opaque_wire: wgpu::RenderPipeline,
    pipeline_transp_wire: wgpu::RenderPipeline,
    ib_opaque_wire: wgpu::Buffer,
    ib_transp_wire: Option<wgpu::Buffer>,
    wireframe: bool,

    // 相机（轨道模型：目标点 + 球坐标 yaw/pitch/dist）
    aspect: f32,
    /// 观察目标点（中键拖动平移改变）。
    cam_target: Vec3,
    /// 相机轨道半径（滚轮缩放，对数步进）。
    cam_dist: f32,
    /// 轨道水平角（弧度，左键拖动或自动旋转改变）。
    cam_yaw: f32,
    /// 轨道俯仰角（弧度，左键拖动改变，clamp 防翻转）。
    cam_pitch: f32,
    /// 自动旋转开关（空格切换）。
    auto_rotate: bool,
    /// 左键拖动旋转中。
    dragging_rotate: bool,
    /// 中键拖动平移中。
    dragging_pan: bool,
    /// 场景包围球半径（new 时由 bounds 对角线算一次），用于远平面自适应。
    scene_radius: f32,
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
            Some(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("transp wire indices"),
                contents: bytemuck::cast_slice(&idx),
                usage: wgpu::BufferUsages::INDEX,
            }))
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

        // 采样器：edge clamp 依赖 Repeat 寻址（fract 后 wrap 语义），线性过滤。
        // 片元用 textureSample 隐式梯度，本管线可安全开启 MSAA（sample_count > 1）。
        // 三线性过滤（min/mag/mipmap 全 Linear）+ mip 链：远处自动选低级 mip 消 moiré。
        // 各向异性不可用：ggez 用 DeviceDescriptor::default() 未请求 ANISOTROPIC_FILTERING。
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
        let make_pipeline =
            |label: &str,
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
        // 体素 quad 的绕序：透视投影（proj 翻转 Y）+ look_at 之后正面呈顺时针，
        // 故剔除 Front 才是正确的背面剔除（若改投影/视图需复核绕序方向）。
        let pipeline_opaque =
            make_pipeline("opaque", Some(wgpu::Face::Front), None, wgpu::PrimitiveTopology::TriangleList);
        let pipeline_transp =
            make_pipeline("transp", None, Some(wgpu::BlendState::ALPHA_BLENDING), wgpu::PrimitiveTopology::TriangleList);
        // 线框：LineList 拓扑，不剔除（线段无正反面），透明线段也带混合。
        let pipeline_opaque_wire =
            make_pipeline("opaque wire", None, None, wgpu::PrimitiveTopology::LineList);
        let pipeline_transp_wire =
            make_pipeline("transp wire", None, Some(wgpu::BlendState::ALPHA_BLENDING), wgpu::PrimitiveTopology::LineList);

        // MSAA 颜色/深度目标（MSAA_SAMPLES 采样）；颜色格式对齐 frame（Bgra8UnormSrgb）。
        // ggez 的 ScreenImage::new_depth 硬编码 1 采样，不能用于 MSAA，须自建 raw 深度。
        let msaa_color =
            graphics::ScreenImage::new(ctx, 1., 1., MSAA_SAMPLES);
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
            msaa_color,
            msaa_depth,
            pipeline_opaque_wire,
            pipeline_transp_wire,
            ib_opaque_wire,
            ib_transp_wire,
            wireframe: false,
            aspect: w / h.max(1.0),
            cam_target: center,
            cam_dist: 26.0,
            cam_yaw: 0.0,
            // 原高度比 d*0.62 → 俯仰角 atan(0.62) ≈ 0.554 rad
            cam_pitch: 0.62f32.atan(),
            auto_rotate: true,
            dragging_rotate: false,
            dragging_pan: false,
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
        // 自动旋转：匀速推进轨道水平角（空格可暂停）。
        if self.auto_rotate {
            self.cam_yaw += ctx.time.delta().as_secs_f32() * 0.4;
        }
        Ok(())
    }

    fn draw(&mut self, ctx: &mut Context) -> GameResult {
        // ---- 轨道相机：目标点 + 球坐标（yaw/pitch/dist）----
        let d = self.cam_dist;
        let (sy, cy) = self.cam_yaw.sin_cos();
        let (sp, cp) = self.cam_pitch.sin_cos();
        // 球坐标：yaw 绕 Z（Z-up），pitch 为仰角。
        let eye = self.cam_target + Vec3::new(cy * cp * d, sy * cp * d, sp * d);
        let view = Mat4::look_at_rh(eye, self.cam_target, Vec3::Z);
        // reverse-Z：perspective_rh 交换 near/far（ggez cube.rs 范式）。
        // 远平面随相机距离自适应：覆盖「轨道半径 + 场景半径」并留 2x 余量，
        // 防滚轮拉远后远处体素被远平面截断（看不见）。近平面保持 0.1。
        let far = (d + self.scene_radius) * 2.0;
        let proj = Mat4::perspective_rh(60f32.to_radians(), self.aspect, far, 0.1);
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
                (&self.pipeline_opaque_wire, &self.ib_opaque_wire, (self.opaque_quads * 10) as u32)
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
        canvas.draw(
            &graphics::Text::new(format!(
                "voxel_render demo | {} opaque + {} transp quads | bounds {:?}..{:?} | {:.0} FPS | \
                 [L]线框:{} [空格]旋转:{} [左键]旋转 [中键]平移 [滚轮]缩放:{:.0}",
                self.opaque_quads,
                self.transp_quads,
                self.bounds.min.map(|v| v as i32),
                self.bounds.max.map(|v| v as i32),
                ctx.time.fps(),
                if self.wireframe { "开" } else { "关" },
                if self.auto_rotate { "开" } else { "停" },
                self.cam_dist,
            )),
            Vec3::new(10.0, 10.0, 0.0).truncate(),
        );
        canvas.finish(ctx)
    }

    fn resize_event(&mut self, _ctx: &mut Context, width: f32, height: f32) -> GameResult {
        self.aspect = width / height.max(1.0);
        Ok(())
    }

    /// L 键切换线框模式；空格切换自动旋转。
    fn key_down_event(
        &mut self,
        _ctx: &mut Context,
        input: KeyInput,
        _repeated: bool,
    ) -> GameResult {
        // 空格实测为 Named(Space)（本 ggez 锁定的 winit 版本仍含 NamedKey::Space）；
        // L 为 Character("l")。NamedKey 经 ggez re-export 的 winit 导入。
        use ggez::winit::keyboard::NamedKey;
        match &input.event.logical_key {
            Key::Character(c) if c.eq_ignore_ascii_case("l") => {
                self.wireframe = !self.wireframe;
            }
            Key::Named(NamedKey::Space) => {
                self.auto_rotate = !self.auto_rotate;
            }
            _ => {}
        }
        Ok(())
    }

    /// 左键按下开始拖动旋转、中键按下开始平移；均锁定并隐藏光标。
    fn mouse_button_down_event(
        &mut self,
        ctx: &mut Context,
        button: MouseButton,
        _x: f32,
        _y: f32,
    ) -> GameResult {
        match button {
            MouseButton::Left => self.dragging_rotate = true,
            MouseButton::Middle => self.dragging_pan = true,
            _ => {}
        }
        if self.dragging_rotate || self.dragging_pan {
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

    /// 松开左/中键结束拖动；无拖动时释放捕获并显示光标。
    fn mouse_button_up_event(
        &mut self,
        ctx: &mut Context,
        button: MouseButton,
        _x: f32,
        _y: f32,
    ) -> GameResult {
        match button {
            MouseButton::Left => self.dragging_rotate = false,
            MouseButton::Middle => self.dragging_pan = false,
            _ => {}
        }
        if !self.dragging_rotate && !self.dragging_pan {
            ctx.gfx
                .window()
                .set_cursor_grab(ggez::winit::window::CursorGrabMode::None)
                .map_err(|e| ggez::GameError::WindowError(e.to_string()))?;
            mouse::set_cursor_hidden(ctx, false);
        }
        Ok(())
    }

    /// 拖动位移（设备原始位移，光标锁定后仍持续上报，边缘不断）。
    /// 左键旋转（yaw/pitch）、中键平移（沿相机右/上方向移动目标点）。
    fn raw_mouse_motion_event(&mut self, _ctx: &mut Context, dx: f64, dy: f64) -> GameResult {
        let (dx, dy) = (dx as f32, dy as f32);
        if self.dragging_rotate {
            // 旋转：水平 dx → yaw，垂直 dy → pitch（取反使上拖抬头）。灵敏度与距离无关。
            const ROT_SPEED: f32 = 0.005;
            self.cam_yaw -= dx * ROT_SPEED;
            self.cam_pitch = (self.cam_pitch + dy * ROT_SPEED).clamp(-1.5, 1.5);
        }
        if self.dragging_pan {
            // 平移：屏幕 dx/dy 映射到相机右/上方向，按距离缩放（远时移得快）。
            let (sy, cy) = self.cam_yaw.sin_cos();
            let (sp, cp) = self.cam_pitch.sin_cos();
            let forward = Vec3::new(-cy * cp, -sy * cp, -sp).normalize();
            let right = forward.cross(Vec3::Z).normalize();
            let up = right.cross(forward).normalize();
            let scale = self.cam_dist * 0.0016; // 每像素世界位移
            self.cam_target += (-dx * right + dy * up) * scale;
        }
        Ok(())
    }

    /// 滚轮缩放相机轨道半径（对数步进，拉近/推远）。
    fn mouse_wheel_event(&mut self, _ctx: &mut Context, _x: f32, y: f32) -> GameResult {
        // y>0 滚远（推远镜头）→ 乘 1.1；y<0 拉近 → 除 1.1。限制在 [4, 400]。
        let factor = 1.1f32.powf(-y);
        self.cam_dist = (self.cam_dist * factor).clamp(4.0, 400.0);
        Ok(())
    }
}

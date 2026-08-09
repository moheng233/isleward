//! rect_demo.rs —— Phase D 切片 D4：骨架前置最小矩形 demo。
//!
//! 消费 v2 新架构链路：
//!
//! ```text
//! 编辑 → snapshot → journal → rect_cache → region_surface → encode
//!     → GpuEntityBuffers → rect_pull（Vertex Pulling）→ GBuffer → resolve
//! ```
//!
//! 渲染 bootstarp_demo 场景的**矩形可见子集**（山丘 + 6 棵树 + 远距高塔 +
//! 玻璃；斜坡模板面在 Phase D 最小 demo 无模板渲染，属既定行为）。场景范围
//! 收窄到单 merge 区域（Profile256 下 x/y/z ∈ [0, 128]），区域局部坐标即
//! 世界坐标，`rect_pull.wgsl` 无需 per-region transform。
//!
//! 启动时先落地 Phase C 结算豁免的「骨架数据链路断言」（PLAN §15 Phase D）：
//! 增量 rect_cache 结算与全量 oracle（`cpu::oracle::build_region_surface`）
//! 逐字节对照，断言通过才进入渲染循环。
//!
//! 渲染为双 pass：
//!   1. GBuffer pass：`RectDrawPipeline` 无顶点缓冲 Vertex Pulling 写三附件
//!      （albedo 材质哈希色 / 世界法线 / aux）+ 反向深度（Greater + clear 0）；
//!   2. resolve pass：程序化全屏三角形采样 GBuffer A 输出到 surface
//!      （Phase D 最小 demo 不做纹理采样，片元即材质哈希色）。
//!
//! 运行：`cargo run -p voxel_render --example rect_demo`
//!
//! 操作：LMB 捕获鼠标 → WASD 移动、Space/Shift 升降、鼠标视角；Esc 释放。

use std::sync::Arc;

use bootstarp_render::event;
use bootstarp_render::winit::event::{KeyEvent, MouseButton};
use bootstarp_render::winit::keyboard::{Key, KeyCode, NamedKey};
use bootstarp_render::winit::window::CursorGrabMode;
use bootstarp_render::{Context, ContextBuilder, EventHandler, GameResult, WindowMode};
use glam::Vec3;
use glam::camera::rh::view::look_at_mat4;
use voxel::surface_ir::codec::RecordWords;
use voxel::surface_ir::merge::MergeMode;
use voxel::surface_ir::region::CpuFaceGeometry;
use voxel::{
    Chunk, I3, MergeProfile, ModelVersion, Shape, StorageKind, Symbol, VoxelModel,
};
use voxel_render::cpu::{
    build_region_surface, build_render_dirty_journal, build_template_mesh, BuildToken,
    CpuRectCache,
};
use voxel_render::gpu::{merge_regions_for_aabb, GBuffer, GpuEntityBuffers, RectDrawPipeline};

fn main() -> GameResult {
    let (conf, event_loop) = ContextBuilder::new("rect_demo", "isleward")
        .window_mode(
            WindowMode::default()
                .dimensions(1024.0, 768.0)
                .title("rect_demo（v2 骨架：journal → rect_cache → rect_pull → GBuffer）"),
        )
        .build()?;
    event::run(conf, event_loop, RectState::new)
}

/// 相机放置缩放：方块视觉尺寸缩小 8 倍（同 bootstarp_demo：矩形/模板保持
/// 体素坐标，相机坐标系 × 8）。
const CAMERA_SCALE: f32 = 8.0;

// ---------------------------------------------------------------------------
// 材质号（与 bootstarp_demo 一致；rect_pull 片元 = 材质哈希色，无纹理数组）
// ---------------------------------------------------------------------------

/// 泥土（Full 方块）。
const MAT_DIRT: u8 = 1;
/// 石头（Full 方块）。
const MAT_STONE: u8 = 2;
/// 玻璃（Full 方块；Phase D 最小 demo 无透明排序，按不透明渲染）。
const MAT_GLASS: u8 = 3;
/// 原木（Full 方块，树干）。
const MAT_LOG: u8 = 5;
/// 树叶（Full 方块，树冠）。
const MAT_LEAVES: u8 = 7;

// ---------------------------------------------------------------------------
// 场景构建（VoxelModel；范围 [0, TERRAIN]² 单 merge 区域）
// ---------------------------------------------------------------------------

/// 地形范围：区块循环 `0..=TERRAIN/32`（TERRAIN=128 → bx/by ∈ 0..=4），
/// 实际覆盖 x,y ∈ [0, 160)（跨度 160 → Profile256，全部落在区域 (0,0,0)，
/// 区域局部坐标 == 世界坐标）。
const TERRAIN: i32 = 256;

/// 平滑山丘高度（2..=10，与 bootstarp_demo 同一正弦叠加）。
fn hill_height(x: i32, y: i32) -> i32 {
    let fx = x as f32;
    let fy = y as f32;
    let h = (fx * 0.11).sin() * (fy * 0.13).cos() * 3.0
        + (fx * 0.05 + 1.7).sin() * (fy * 0.06 + 0.4).sin() * 4.0
        + (fx * 0.23 + fy * 0.19).sin() * 1.5;
    (6.0 + h).round().clamp(2.0, 10.0) as i32
}

/// 固定树位（保证间距与场景边界；确定性，不引入 rand）。
const TREE_SPOTS: [(i32, i32); 6] = [
    (24, 24),
    (56, 40),
    (88, 76),
    (108, 28),
    (40, 100),
    (76, 110),
];

/// 符号构造（shape + material）。
fn sym(shape: Shape, material: u8) -> Symbol {
    Symbol::new(shape as u8, material)
}

/// 在 (x,y) 的表面种一棵树（事务内编辑：树干竖列 + 松散树冠，避开山丘体素）。
fn add_tree(e: &mut voxel::ModelEdit<'_>, x: i32, y: i32) {
    let base = hill_height(x, y);
    let trunk_h = 3;
    // 裸露树干：base+1 ..= base+trunk_h。
    for z in (base + 1)..=(base + trunk_h) {
        let _ = e.set(I3::new(x, y, z), sym(Shape::Full, MAT_LOG));
    }
    let canopy_base = base + trunk_h + 1;
    let canopy_center = canopy_base + 2;
    // 树冠内部树干：canopy_base ..= canopy_center+1。
    for z in canopy_base..=(canopy_center + 1) {
        let _ = e.set(I3::new(x, y, z), sym(Shape::Full, MAT_LOG));
    }
    // 树冠：以 canopy_center 为中心的近似球（Chebyshev 裁剪），落到空气格。
    for dz in -2i32..=2 {
        for dx in -2i32..=2 {
            for dy in -2i32..=2 {
                let corner = dx.abs() == 2 && dy.abs() == 2 && dz.abs() == 2;
                let hollow = dx.abs() > 1 && dy.abs() > 1;
                let is_trunk = dx == 0 && dy == 0 && dz < 2;
                if corner || hollow || is_trunk {
                    continue;
                }
                let (lx, ly, lz) = (x + dx, y + dy, canopy_center + dz);
                if lz >= 2 && e.get(I3::new(lx, ly, lz)).is_air() {
                    let _ = e.set(I3::new(lx, ly, lz), sym(Shape::Full, MAT_LEAVES));
                }
            }
        }
    }
}

/// 构建演示场景（单事务发布 = 模型版本 1）：
/// 山丘地形 + 玻璃/邻接石 + 6 棵树 + 远距高塔。
fn build_world() -> VoxelModel {
    let mut model = VoxelModel::empty();
    {
        let mut e = model.begin_edit();

        // ---- 山丘：逐区块 Chunk::from_fn（表层 2 格泥土，其余地下石头）----
        let bmax = TERRAIN / 32;
        for bx in 0..=bmax {
            for by in 0..=bmax {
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
                        sym(Shape::Full, if z > h - 2 { MAT_DIRT } else { MAT_STONE })
                    } else {
                        Symbol::AIR
                    }
                })
                .expect("2 种符号不触发 TableFull");
                e.set_block(I3::new(bx, by, 0), chunk).unwrap();
            }
        }

        // ---- 玻璃块 + 邻接石头（与实体邻接的面被遮挡）----
        let gh = hill_height(5, 5);
        let _ = e.set(I3::new(5, 5, gh + 1), sym(Shape::Full, MAT_GLASS));
        let _ = e.set(I3::new(6, 5, gh + 1), sym(Shape::Full, MAT_STONE));

        // ---- 6 棵树（固定位置）----
        for &(tx, ty) in &TREE_SPOTS {
            add_tree(&mut e, tx, ty);
        }

        // ---- 远距高塔：跨区块（触发多区块平面投影 + 展示区块平移）----
        for z in 1..=12 {
            let _ = e.set(I3::new(125, 8, z), sym(Shape::Full, MAT_STONE));
        }

        e.publish();
    }
    model
}

// ---------------------------------------------------------------------------
// 骨架数据链路断言（Phase C 结算豁免 → Phase D 落地）
// ---------------------------------------------------------------------------

/// 骨架数据链路断言：`journal → rect_cache → region_surface` 的增量结算与
/// 全量 oracle（`build_region_surface`）逐字节对照。
///
/// 对每个 merge 区域断言 `CpuRegionSurface`（region/target_revision/key_table/
/// faces/templates 全字段）一致；不一致即 panic（不静默降级）。
fn assert_skeleton_data_link(cache: &CpuRectCache, snapshot: &Arc<ModelVersion>, label: &str) {
    let profile = cache.profile;
    let aabb = snapshot.aabb().expect("场景必有内容");
    let regions = merge_regions_for_aabb(&aabb, profile);
    let n = regions.len();
    assert!(n > 0, "{label}：无 merge 区域");
    for region in regions {
        let surface = cache.region_surface(region);
        let oracle = build_region_surface(snapshot, profile, region, MergeMode::CanonicalGreedy)
            .expect("oracle 构建必须成功");
        assert_eq!(
            surface, oracle,
            "{label}：merge 区域 {region:?} 增量结算 ≠ 全量 oracle（骨架数据链路不一致）"
        );
    }
    println!("[{label}] 骨架数据链路断言通过：{n} 个 merge 区域与全量 oracle 逐字节一致");
}

/// 构建场景并执行骨架数据链路断言（v1 全量 + v2 增量两轮）。
///
/// 返回（最终快照、缓存、profile、提交 token）供渲染侧结算 GPU 数据。
fn build_scene_and_verify() -> (Arc<ModelVersion>, CpuRectCache, MergeProfile, BuildToken) {
    let mut model = build_world();

    let profile = {
        let aabb = model.aabb().expect("场景必有内容");
        MergeProfile::from_aabb(aabb, StorageKind::RegionTable)
    };
    println!("场景构建完成：profile={profile:?}，aabb={:?}", model.aabb());

    // v1：全量 journal → 全量重建 → 与全量 oracle 对照。
    let snap1 = model.snapshot();
    let journal1 = build_render_dirty_journal(&model, None, snap1.clone(), 1);
    let mut cache = CpuRectCache::new(profile);
    cache
        .rebuild_journal(&journal1, &snap1)
        .expect("v1 全量重建必须成功");
    assert_skeleton_data_link(&cache, &snap1, "v1 全量");

    // v2：单格编辑 → 直接前驱 journal（精确 local_aabb）→ 增量重建 → 对照。
    {
        let mut e = model.begin_edit();
        let v = I3::new(10, 10, hill_height(10, 10) + 1);
        e.set(v, sym(Shape::Full, MAT_STONE))
            .expect("v2 编辑必须成功");
        e.publish();
    }
    let snap2 = model.snapshot();
    let journal2 = build_render_dirty_journal(&model, Some(snap1.as_ref()), snap2.clone(), 1);
    let delta = cache
        .rebuild_journal(&journal2, &snap2)
        .expect("v2 增量重建必须成功");
    println!(
        "v2 增量重建：{} 平面重建 / {} 矩形 / {} 模板",
        delta.rebuilt_planes, delta.rect_count, delta.template_count
    );
    assert_skeleton_data_link(&cache, &snap2, "v2 增量");

    (snap2, cache, profile, journal2.token)
}

// ---------------------------------------------------------------------------
// resolve pass（全屏三角形采样 GBuffer A）
// ---------------------------------------------------------------------------

/// resolve pass 全屏三角形着色器：采样 GBuffer A（材质哈希色）输出到 surface。
/// 无深度测试；`@builtin(vertex_index)` 程序化 3 顶点覆盖全屏（UV 修正 Y 翻转）。
const RESOLVE_WGSL: &str = r#"
@group(0) @binding(0) var gbuf_a: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;

struct VsOut {
    @builtin(position) clip_pos: vec4f,
    @location(0) uv: vec2f,
};

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VsOut {
    var out: VsOut;
    // 经典全屏三角形：vi 0..2 → uv (0,0)/(2,0)/(0,2) → clip 覆盖整个视口。
    let uv = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u));
    out.clip_pos = vec4f(uv * 2.0 - 1.0, 0.0, 1.0);
    // Y 翻转：NDC 底部（y=-1）应对应纹理底部（v=1）。
    out.uv = vec2f(uv.x, 1.0 - uv.y);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4f {
    return textureSample(gbuf_a, samp, in.uv);
}
"#;

/// 创建 resolve 管线（采样器 + GBuffer A 纹理绑定；格式 = surface format）。
fn create_resolve_pipeline(
    device: &wgpu::Device,
    surface_format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("resolve shader"),
        source: wgpu::ShaderSource::Wgsl(RESOLVE_WGSL.into()),
    });
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("resolve group0"),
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
        label: Some("resolve layout"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("resolve pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: surface_format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

/// 创建 resolve bind group（GBuffer A 视图 + 采样器；布局取自管线）。
fn create_resolve_bind_group(
    device: &wgpu::Device,
    pipeline: &wgpu::RenderPipeline,
    gbuf_a: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("resolve bind group"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(gbuf_a),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

/// 反向深度透视投影（配合 `CompareFunction::Greater` + clear 0.0）。
///
/// wgpu 30 的 clip 深度域为 [0,1]（Vulkan 风格）。反向深度约定：近面
/// （z_view=-near）→ z_ndc=1、远面（z_view=-far）→ z_ndc=0，`Greater` 下
/// 近处通过、远处（clear 0）被遮——与 `rect_pull` 的 GBuffer 深度一致
/// （`draw_rect` 测试的 `reverse_z_ortho` 为同约定正交版）。
fn reverse_z_perspective(fov_y: f32, aspect: f32, far: f32, near: f32) -> glam::Mat4 {
    let f = 1.0 / (fov_y * 0.5).tan();
    // 列主序（`from_cols_array`）：col2 行 2 = near/(far-near) 反向深度缩放、
    // col3 行 2 = near*far/(far-near)、col2 行 3 = -1（w = -z_view）。
    glam::Mat4::from_cols_array(&[
        f / aspect,
        0.0,
        0.0,
        0.0,
        0.0,
        f,
        0.0,
        0.0,
        0.0,
        0.0,
        near / (far - near),
        -1.0,
        0.0,
        0.0,
        near * far / (far - near),
        0.0,
    ])
}

// ---------------------------------------------------------------------------
// bootstarp 状态
// ---------------------------------------------------------------------------

struct RectState {
    // GPU 管线与实体数据（单 merge 区域单实体）
    pipeline: RectDrawPipeline,
    entity: GpuEntityBuffers,
    bind_group: wgpu::BindGroup,
    frame_buf: wgpu::Buffer,
    // GBuffer + resolve（双 pass）
    gb: GBuffer,
    resolve_pipeline: wgpu::RenderPipeline,
    resolve_bind_group: wgpu::BindGroup,
    sampler: wgpu::Sampler,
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

impl RectState {
    fn new(ctx: &mut Context) -> RectState {
        let device = &ctx.gfx.device;
        let queue = &ctx.gfx.queue;

        // ---- 场景 + 骨架数据链路断言（失败即 panic，不进入渲染）----
        let (snapshot, cache, profile, token) = build_scene_and_verify();

        // ---- GPU 数据：缓存结算 → 编码 → GpuEntityBuffers ----
        let aabb = snapshot.aabb().expect("场景必有内容");
        let regions = merge_regions_for_aabb(&aabb, profile);
        assert_eq!(regions.len(), 1, "Phase D 最小 demo 应为单 merge 区域");
        let region = regions[0];
        let surface = cache.region_surface(region);
        let rects: Vec<RecordWords> = surface
            .faces
            .iter()
            .filter_map(|f| match &f.geometry {
                CpuFaceGeometry::FullRect(rec) => {
                    Some((*rec).encode(profile).expect("区域记录必须可编码"))
                }
                CpuFaceGeometry::Template(_) => None,
            })
            .collect();
        let template = build_template_mesh(&surface.templates);
        let entity = GpuEntityBuffers::build(
            device,
            queue,
            &rects,
            &template,
            &surface.key_table,
            token,
        );
        println!(
            "GPU 上传：{} 矩形 / {} 模板顶点 / {} 模板索引 / {} 键",
            rects.len(),
            template.vertices.len(),
            template.indices.len(),
            surface.key_table.len()
        );

        // ---- 管线与绑定（frame_buf 内容每帧 write_buffer 更新）----
        let pipeline = RectDrawPipeline::new(device);
        let frame_buf =
            RectDrawPipeline::create_frame_uniform_buffer(device, [[0.0; 4]; 4], [0.0; 4]);
        let bind_group = pipeline.create_bind_group(device, &frame_buf, &entity);

        // ---- GBuffer + resolve ----
        let (w, h) = ctx.gfx.drawable_size();
        let (w, h) = (w.max(1.0) as u32, h.max(1.0) as u32);
        let gb = GBuffer::new(device, w, h);
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("resolve sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let resolve_pipeline = create_resolve_pipeline(device, ctx.gfx.surface_format);
        let resolve_bind_group =
            create_resolve_bind_group(device, &resolve_pipeline, gb.color_views()[0], &sampler);

        // ---- 相机（坐标系放大 CAMERA_SCALE 倍，同 bootstarp_demo）----
        let (mut scene_center, mut scene_radius, mut cam_pos) = (Vec3::ZERO, 10.0f32, Vec3::ZERO);
        if let Some(aabb) = snapshot.aabb() {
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

        let (w, h) = ctx.gfx.drawable_size();
        let (w, h) = (w.max(1.0) as u32, h.max(1.0) as u32);
        let aspect = w as f32 / h.max(1) as f32;

        RectState {
            pipeline,
            entity,
            bind_group,
            frame_buf,
            gb,
            resolve_pipeline,
            resolve_bind_group,
            sampler,
            aspect,
            cam_pos,
            cam_yaw: std::f32::consts::PI,
            cam_pitch: -0.35,
            captured: false,
            scene_center,
            scene_radius,
        }
    }

    /// 水平朝向单位向量（yaw 绕 Z，Z-up）。
    fn forward(&self) -> Vec3 {
        let (sy, cy) = self.cam_yaw.sin_cos();
        let (sp, cp) = self.cam_pitch.sin_cos();
        Vec3::new(cy * cp, sy * cp, sp)
    }
}

impl EventHandler for RectState {
    fn update(&mut self, ctx: &mut Context) -> GameResult {
        // 第一人称 WASD 移动：仅在已捕获鼠标时响应。
        if self.captured {
            let pressed = |code: KeyCode| ctx.keyboard.is_key_down(code);

            let dt = ctx.time.delta_secs();
            // 相机坐标系放大 CAMERA_SCALE 倍，移动速度同比例（12 方块/秒观感）。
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
        Ok(())
    }

    fn draw(&mut self, ctx: &mut Context) -> GameResult {
        // ---- 第一人称相机（反向深度透视，配合 GBuffer 深度约定）----
        let eye = self.cam_pos;
        let view = look_at_mat4(eye, eye + self.forward(), Vec3::Z);
        let far = (eye.distance(self.scene_center) + self.scene_radius) * 2.0;
        let proj = reverse_z_perspective(70f32.to_radians(), self.aspect, far, 0.1);
        let view_proj = proj * view;

        // frame uniform：列主序 mat4x4 + camera_pos（80B，与 rect_pull.wgsl 一致）。
        let mut frame_data = [0.0f32; 20];
        frame_data[..16].copy_from_slice(&view_proj.to_cols_array());
        frame_data[16..19].copy_from_slice(&eye.to_array());
        ctx.gfx
            .queue
            .write_buffer(&self.frame_buf, 0, bytemuck::cast_slice(&frame_data));

        let mut enc = ctx
            .gfx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rect demo encoder"),
            });

        // ---- pass 1：GBuffer（矩形 Vertex Pulling 写三附件 + 反向深度）----
        {
            let color_attachments = self.gb.color_attachments(wgpu::Color::BLACK);
            let depth_attachment = self.gb.depth_attachment();
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("rect gbuffer pass"),
                color_attachments: &color_attachments,
                depth_stencil_attachment: Some(depth_attachment),
                occlusion_query_set: None,
                timestamp_writes: None,
                multiview_mask: None,
            });
            self.pipeline
                .draw(&mut pass, &self.bind_group, &self.entity);
        }

        // ---- pass 2：resolve（全屏三角形采样 GBuffer A → surface）----
        let frame = ctx.gfx.acquire_frame()?;
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("rect resolve pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: frame.view(),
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
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.resolve_pipeline);
            pass.set_bind_group(0, &self.resolve_bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        ctx.gfx.queue.submit([enc.finish()]);
        frame.present();
        Ok(())
    }

    fn resize_event(&mut self, ctx: &mut Context, width: f32, height: f32) -> GameResult {
        self.aspect = width / height.max(1.0);
        let (w, h) = ctx.gfx.drawable_size();
        let (w, h) = (w.max(1.0) as u32, h.max(1.0) as u32);
        // GBuffer 重建（尺寸变化时才重建）→ resolve bind group 引用新视图。
        self.gb.resize(&ctx.gfx.device, w, h);
        self.resolve_bind_group = create_resolve_bind_group(
            &ctx.gfx.device,
            &self.resolve_pipeline,
            self.gb.color_views()[0],
            &self.sampler,
        );
        Ok(())
    }

    /// Esc 释放鼠标捕获。
    fn key_down_event(
        &mut self,
        ctx: &mut Context,
        input: KeyEvent,
        _repeated: bool,
    ) -> GameResult {
        if let Key::Named(NamedKey::Escape) = &input.logical_key
            && self.captured
        {
            self.captured = false;
            ctx.gfx.window.set_cursor_grab(CursorGrabMode::None)?;
            ctx.gfx.window.set_cursor_visible(true);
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

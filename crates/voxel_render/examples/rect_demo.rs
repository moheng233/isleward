//! rect_demo.rs —— Phase D 切片 D4：骨架前置最小矩形 demo（异步烘焙版）。
//!
//! 消费 v2 新架构链路：
//!
//! ```text
//! 编辑 → snapshot → journal → rect_cache → region_surface → encode
//!     → GpuEntityBuffers → rect_pull（Vertex Pulling）→ GBuffer → resolve
//! ```
//!
//! 启动烘焙为**异步**：worker 线程执行全部 CPU 烘焙（场景构建 + 骨架数据
//! 链路断言 + 逐区域编码），主线程在事件循环中经 `std::sync::mpsc` 通道
//! 逐区域收取结果，在收到时创建 GPU 资源并即时加入渲染（**逐区域渐进显示**）。
//! 这是 wgpu 30 线程限制下的唯一分工：`wgpu::Device/Queue/Buffer/BindGroup`
//! 不可 move 进 worker 线程（bootstarp_render `#[cfg(not(target_thread_local))]`
//! 门控），故 worker 只做纯 CPU 计算，所有 GPU 对象只在主线程创建。
//!
//! ```text
//!                    worker 线程（bake_worker）
//!   build_world → profile → TERRAIN 契约断言 → v1 全量 journal/rebuild
//!      → [Meta] → v1 逐区域 region_surface → encode → [Region{replace:false}]
//!      → v2 单格编辑 → 增量 journal/rebuild → 全量 oracle 断言
//!      → 逐区域编码 diff → [Region{replace:true}]（内容变化区域）→ [Done]
//!                              │ mpsc（tx → rx）
//!                    ▼
//!   主线程（RectState::update 先 drain）：
//!      [Meta] → scene_center/scene_radius/region_total 派生 + 标题进度；
//!      [Region] → frame uniform + GpuEntityBuffers::build + bind group
//!                 → 即时入渲染（v1 首推 / v2 按 region 坐标原位替换）；
//!      [Done] → 标题恢复；断开且未 Done → join + resume_unwind 传导 panic。
//!      （worker 断言失败直接 panic，不静默吞掉；主线程 join 后
//!        `std::panic::resume_unwind` 重新抛出。）
//! ```
//!
//! 渲染 bootstarp_demo 场景的**可见子集**（山丘 + 6 棵树 + 远距高塔 + 玻璃
//! 的矩形，以及斜坡/角形的模板三角形——Phase E 起模板管线接入，视觉 parity）。
//! 场景覆盖
//! **多个 merge 区域**（TERRAIN=256 下区块循环 `0..=TERRAIN/32` 覆盖
//! x/y ∈ [0, 288)，Profile256 划分 4 区域），**逐区域**构建独立实体：
//!
//! ```text
//! 每区域：region_surface → 编码区域局部矩形 → GpuEntityBuffers
//!     → 该区域独立 frame uniform + bind group → draw 逐区域提交
//! ```
//!
//! 坐标链路（世界定位）：`rect_pull.wgsl` 解码 `SurfaceRecord` 得到的是
//! **区域局部坐标**（相对区域原点 `region × voxels_axis`，见 rect_builder /
//! codec.rs），本 demo 在渲染时把**区域原点平移合入每区域的 view_proj**
//! （`view_proj · T(region_origin) · pos_local = view_proj · pos_world`，见
//! `RectState::draw` 区域偏移注释），因此 `rect_pull.wgsl` 保持区域局部
//! 坐标解码不变、无需 per-region transform。区域原点世界偏移由 worker 在
//! 烘焙时算好（`region × voxels_axis`）并随 `Region` 消息携带。
//!
//! 骨架数据链路断言（PLAN §15 Phase D 落地）在 worker 线程执行：增量
//! rect_cache 结算与全量 oracle（`cpu::oracle::build_region_surface`）
//! 逐字节对照，v1/v2 各跑一轮全量对照；断言失败即 panic，经主线程
//! join + `resume_unwind` 传导——**不削弱、不跳步、不加 feature 门控**。
//!
//! 渲染为三 pass（Phase F 起）：
//!   0. compute cull pass：`RectCullPipeline` 逐区域 dispatch（视锥/背面/
//!      渲染类剔除），产出该区域可见矩形列表 + `DrawIndirectArgs`；
//!   1. GBuffer pass：矩形 `RectDrawPipeline` 无顶点缓冲 Vertex Pulling，
//!      改用 `draw_indirect` 消费该区域 indirect args（模板
//!      `TemplateDrawPipeline` 三角形 VBO/IBO 路径不变），写三附件（albedo
//!      材质哈希色 / 世界法线 / aux）+ 反向深度（Greater + clear 0）；
//!   2. resolve pass：程序化全屏三角形采样 GBuffer A 输出到 surface
//!      （Phase D 最小 demo 不做纹理采样，片元即材质哈希色）。
//!
//! 可选线框叠加 pass（GBuffer 与 resolve 之间）：仅 L 键开启
//! （`RectState::wireframe`）时插入。矩形 `RectDrawPipeline::wireframe`
//! （亮黄）+ 模板 `TemplateDrawPipeline::wireframe`（亮品红）以
//! `PolygonMode::Line` 重绘，三附件与深度 `LoadOp::Load` 保留填充 pass
//! 结果（深度只读 + `GreaterEqual`，与填充共面同深度）；关闭时零开销
//! （不建 pass 不画）。
//!
//! 启动表现：窗口立即可见（标题带「烘焙中…」后缀）→ Meta 到达后标题显示
//! 区域进度 → v1 各区域到达即渲染（逐区域渐进铺开）→ v2 受影响区域热替换
//! → Done 后标题恢复完整。
//!
//! 运行：`cargo run -p voxel_render --example rect_demo`
//!
//! 操作：LMB 捕获鼠标 → WASD 移动、Space/Shift 升降、鼠标视角；L 切换
//! 线框叠加显示；Esc 释放。

use std::sync::Arc;
use std::sync::mpsc;

use bootstarp_render::event;
use bootstarp_render::winit::event::{KeyEvent, MouseButton};
use bootstarp_render::winit::keyboard::{Key, KeyCode, NamedKey};
use bootstarp_render::winit::window::CursorGrabMode;
use bootstarp_render::{Context, ContextBuilder, EventHandler, GameResult, WindowMode};
use glam::Vec3;
use glam::camera::rh::view::look_at_mat4;
use voxel::surface_ir::codec::{KeyTable, RecordWords};
use voxel::surface_ir::merge::MergeMode;
use voxel::surface_ir::region::{CpuFaceGeometry, CpuRegionSurface};
use voxel::{Chunk, I3, MergeProfile, ModelVersion, Shape, StorageKind, Symbol, VoxelModel};
use voxel_render::cpu::{
    BuildToken, CpuRectCache, CpuTemplateMesh, TemplateVertex, build_region_surface,
    build_render_dirty_journal, build_template_mesh,
};
use voxel_render::gpu::{
    GBuffer, GpuEntityBuffers, RectCullFrame, RectCullPipeline, RectDrawPipeline,
    TemplateDrawPipeline, merge_regions_for_aabb,
};

fn main() -> GameResult {
    let (conf, event_loop) = ContextBuilder::new("rect_demo", "isleward")
        .window_mode(
            WindowMode::default()
                .dimensions(1024.0, 768.0)
                .title("rect_demo（烘焙中…）"),
        )
        .build()?;
    event::run(conf, event_loop, RectState::new)
}

const CAMERA_SCALE: f32 = 1.0;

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
/// 斜坡/角形模板面（Phase E 模板渲染视觉 parity；模板三角形片元色）。
const MAT_RAMP: u8 = 8;

// ---------------------------------------------------------------------------
// 场景构建（VoxelModel；范围 [0, TERRAIN]² 单 merge 区域）
// ---------------------------------------------------------------------------

/// 地形范围：区块循环 `0..=TERRAIN/32`（**含端点**），实际覆盖
/// x/y ∈ [0, (TERRAIN/32 + 1)*32)。
/// - TERRAIN=256 → bx/by ∈ 0..=8 → x/y ∈ [0, 288)（Profile256 下跨区域），
///   merge 区域网格为 (0,0,0)/(1,0,0)/(0,1,0)/(1,1,0) 共 4 个——多区域场景，
///   逐区域实体 + 区域原点平移定位（见 `RectState::new` / `RectState::draw`）。
/// - TERRAIN=128 → bx/by ∈ 0..=4 → x/y ∈ [0, 160)，单 merge 区域 (0,0,0)
///   （区域原点即世界原点）——单区域回归路径。
///
/// `build_scene_and_verify` 以运行期断言锁定该语义（场景实际 AABB 的 x/y
/// 跨度必须与 `[0, (TERRAIN/32+1)*32)` 一致），防止注释与实现漂移。
const TERRAIN: i32 = 128;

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

        // ---- Phase E 模板渲染视觉 parity：斜坡/角形模板几何集群 ----
        // 放在树群附近、相机初始视野中央（注视 (80,64,10) 稍下方）的开阔地表：
        // 每个模板体素坐在地形表面上一层（z = hill_height+1，底面与泥土顶面
        // 无缝贴合，斜边/顶面朝上可见），互不重叠、不与树重叠；worker 烘焙按
        // shape 产出模板网格（VBO/IBO），主线程 TemplateDrawPipeline 绘制，
        // 验证斜坡/角形在 demo 中真实可见。
        let _ = e.set(
            I3::new(76, 56, hill_height(76, 56) + 1),
            sym(Shape::RampUpYPos, MAT_RAMP),
        );
        let _ = e.set(
            I3::new(80, 56, hill_height(80, 56) + 1),
            sym(Shape::RampUpXPos, MAT_RAMP),
        );
        let _ = e.set(
            I3::new(76, 60, hill_height(76, 60) + 1),
            sym(Shape::OuterCornerUpXPosYPos, MAT_RAMP),
        );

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

// ---------------------------------------------------------------------------
// 异步烘焙：worker 线程（场景构建 + 骨架断言 + 逐区域编码）
// ---------------------------------------------------------------------------

/// worker → 主线程的烘焙消息（仅携带 CPU 数据；GPU 对象只在主线程创建）。
enum BakeMsg {
    /// 场景构建完成：aabb（远平面派生）、merge 区域总数（标题进度）。
    Meta {
        aabb_min: I3,
        aabb_max: I3,
        region_total: usize,
    },
    /// 一个 merge 区域烘焙完成（区域局部矩形 + 键表 + 区域原点世界偏移 +
    /// token）。
    ///
    /// `replace=false` 表示 v1 首次（新增）；`replace=true` 表示 v2 受影响
    /// 区域重发（主线程按 `region` 坐标原位替换实体）。
    Region {
        region: I3,
        origin: glam::Vec3,
        rects: Vec<RecordWords>,
        template_vertices: Vec<TemplateVertex>,
        template_indices: Vec<u32>,
        key_table: KeyTable,
        token: BuildToken,
        replace: bool,
        /// 已产出区域数（含本条），供标题进度。
        done_count: usize,
    },
    /// 全部烘焙完成（v1 全区域 + v2 受影响区域均已发出）。
    Done,
}

/// 编码区域全部 FullRect 面片为 64 位矩形记录（模板面不参与矩形编码）。
fn encode_full_rects(surface: &CpuRegionSurface, profile: MergeProfile) -> Vec<RecordWords> {
    surface
        .faces
        .iter()
        .filter_map(|f| match &f.geometry {
            CpuFaceGeometry::FullRect(rec) => {
                Some((*rec).encode(profile).expect("区域记录必须可编码"))
            }
            CpuFaceGeometry::Template(_) => None,
        })
        .collect()
}

/// worker 本地留存 v1 已发送副本（供 v2 编码 diff 判定受影响区域）。
struct V1RegionCoded {
    rects: Vec<RecordWords>,
    template: CpuTemplateMesh,
    key_table: KeyTable,
}

/// worker 线程入口：在后台执行全部 CPU 烘焙（场景构建 + 骨架数据链路断言 +
/// 逐区域编码），结果经 `tx` 发送给主线程。
///
/// wgpu 30 线程限制：`wgpu::Device/Queue/Buffer/BindGroup` 不可 move 进
/// worker 线程，故本函数只做纯 CPU 计算，不创建任何 GPU 对象（GPU 资源由
/// 主线程在收到消息时创建）。
///
/// 断言语义与同步版一致（不削弱、不跳步、不加 feature 门控）：TERRAIN 契约
/// 断言、v1/v2 两轮「与全量 oracle 逐字节一致」全量对照；任何失败直接
/// panic!（不 catch），由主线程 `join` + `resume_unwind` 传导。
fn bake_worker(tx: mpsc::Sender<BakeMsg>) {
    let mut model = build_world();

    let profile = {
        let aabb = model.aabb().expect("场景必有内容");
        MergeProfile::from_aabb(aabb, StorageKind::RegionTable)
    };
    println!("场景构建完成：profile={profile:?}，aabb={:?}", model.aabb());

    // TERRAIN 语义契约（与常量注释一致，防止漂移）：区块循环 `0..=TERRAIN/32`
    // （含端点）覆盖 x/y ∈ [0, (TERRAIN/32+1)*32)，min.x/min.y == 0。z 上界
    // 由树冠决定，不断言具体值；min.z 为地形底层（z ≥ 1）。
    {
        let aabb = model.aabb().expect("场景必有内容");
        let covered = (TERRAIN / 32 + 1) * 32;
        assert_eq!(aabb.min.x, 0, "地形应从 x=0 起始（TERRAIN 注释契约）");
        assert_eq!(aabb.min.y, 0, "地形应从 y=0 起始（TERRAIN 注释契约）");
        assert_eq!(
            aabb.max.x,
            covered - 1,
            "地形 x 跨度必须覆盖末区块（TERRAIN 注释契约）：区块循环 0..=TERRAIN/32 含端点"
        );
        assert_eq!(
            aabb.max.y,
            covered - 1,
            "地形 y 跨度必须覆盖末区块（TERRAIN 注释契约）：区块循环 0..=TERRAIN/32 含端点"
        );
        assert!(aabb.max.z >= 1, "地形 z ≥ 1（山丘底层），AABB 高度异常");
    }

    // v1：全量 journal → 全量重建 → 与全量 oracle 对照（全量断言一次）。
    let snap1 = model.snapshot();
    let journal1 = build_render_dirty_journal(&model, None, snap1.clone(), 1);
    let mut cache = CpuRectCache::new(profile);
    cache
        .rebuild_journal(&journal1, &snap1)
        .expect("v1 全量重建必须成功");
    assert_skeleton_data_link(&cache, &snap1, "v1 全量");

    // Meta：aabb + merge 区域总数（主线程据此派生远平面/标题进度）。
    let aabb1 = snap1.aabb().expect("场景必有内容");
    let regions = merge_regions_for_aabb(&aabb1, profile);
    let region_total = regions.len();
    tx.send(BakeMsg::Meta {
        aabb_min: aabb1.min,
        aabb_max: aabb1.max,
        region_total,
    })
    .expect("Meta 发送失败（主线程已关闭）");

    // v1 逐区域编码发送（replace=false；token = journal1.token）。
    let voxels_axis = profile.voxels_axis() as f32;
    let mut v1_coded: Vec<(I3, V1RegionCoded)> = Vec::with_capacity(region_total);
    for (idx, region) in regions.iter().copied().enumerate() {
        let surface = cache.region_surface(region);
        let rects = encode_full_rects(&surface, profile);
        let template = build_template_mesh(&surface.templates);
        let key_table = surface.key_table.clone();
        tx.send(BakeMsg::Region {
            region,
            origin: region.as_vec3() * voxels_axis,
            rects: rects.clone(),
            template_vertices: template.vertices.clone(),
            template_indices: template.indices.clone(),
            key_table: key_table.clone(),
            token: journal1.token,
            replace: false,
            done_count: idx + 1,
        })
        .expect("v1 Region 发送失败（主线程已关闭）");
        println!(
            "[v1] merge 区域 {region:?}：{} 矩形 / {} 模板顶点 / {} 模板索引 / {} 键",
            rects.len(),
            template.vertices.len(),
            template.indices.len(),
            key_table.len()
        );
        v1_coded.push((
            region,
            V1RegionCoded {
                rects,
                template,
                key_table,
            },
        ));
    }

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
    // v2 后对全部区域再跑一轮全量 oracle 断言（cache 与 snap2 已是 v2 态）。
    assert_skeleton_data_link(&cache, &snap2, "v2 增量");

    // v2 受影响区域：编码 diff —— 重算全部区域，与 v1 已发送副本逐字节比较
    // （rects / template / key_table），内容变化（或 v1 中不存在，防御新增）
    // 的区域重发 `Region{replace:true}`（token = journal2.token）。
    let aabb2 = snap2.aabb().expect("场景必有内容");
    let regions2 = merge_regions_for_aabb(&aabb2, profile);
    let mut changed_regions = 0usize;
    for (idx, region) in regions2.iter().copied().enumerate() {
        let surface = cache.region_surface(region);
        let rects = encode_full_rects(&surface, profile);
        let template = build_template_mesh(&surface.templates);
        let key_table = surface.key_table.clone();
        let changed = match v1_coded.iter().find(|(r, _)| *r == region) {
            Some((_, prev)) => {
                prev.rects != rects || prev.template != template || prev.key_table != key_table
            }
            None => true,
        };
        if changed {
            changed_regions += 1;
            tx.send(BakeMsg::Region {
                region,
                origin: region.as_vec3() * voxels_axis,
                rects: rects.clone(),
                template_vertices: template.vertices.clone(),
                template_indices: template.indices.clone(),
                key_table: key_table.clone(),
                token: journal2.token,
                replace: true,
                done_count: idx + 1,
            })
            .expect("v2 Region 发送失败（主线程已关闭）");
            println!(
                "[v2] merge 区域 {region:?} 内容变化，重发：{} 矩形 / {} 模板顶点 / {} 键",
                rects.len(),
                template.vertices.len(),
                key_table.len()
            );
        }
    }
    println!("v2 受影响区域：{changed_regions} 个（编码 diff）");

    tx.send(BakeMsg::Done)
        .expect("Done 发送失败（主线程已关闭）");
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

/// 一个 merge 区域的渲染实体（主线程收到 `BakeMsg::Region` 后构建）。
struct RegionEntry {
    /// merge 区域坐标（v2 热替换按此定位）。
    region: I3,
    /// 区域原点世界偏移（`region × voxels_axis`，烘焙时算好随消息携带）。
    origin: Vec3,
    /// 该区域实体（矩形/模板/键表缓冲）。
    entity: GpuEntityBuffers,
    /// 该区域独立 frame uniform（draw 逐帧写入平移后的 view_proj）。
    frame_buf: wgpu::Buffer,
    /// 该区域矩形 bind group（frame + rects + key_table + visible_ids 四项
    /// 布局；visible_ids 为 cull 产出的可见列表，indirect 经其实例重映射）。
    bind_group: wgpu::BindGroup,
    /// 该区域模板 bind group（frame + key_table 两项布局；模板与矩形共享同一
    /// frame_buf，但 bind group 布局不同，必须各自建）。
    template_bind_group: wgpu::BindGroup,
    /// 该区域剔除帧缓冲（visible_ids + indirect args + params uniform；Phase F）。
    /// 空区域（`entity.rect_count == 0`）为 `None`——cull 绑定 size-0 storage
    /// buffer 属 wgpu 校验非法（见 `cull.rs`），渲染侧跳过该区域，与 direct
    /// 路径对空实体的行为一致。
    cull_frame: Option<RectCullFrame>,
    /// 该区域 cull bind group（frame + rects + key_table + cull frame；空区域
    /// 为 `None`）。
    cull_bind_group: Option<wgpu::BindGroup>,
}

struct RectState {
    // GPU 管线（设备级资源，跨区域共享）
    pipeline: RectDrawPipeline,
    /// 矩形线框调试管线（`PolygonMode::Line` + 深度只读 + `fs_wireframe`
    /// 亮黄；`GreaterEqual` 与填充共面同深度，L 键叠加 pass 用）。
    wire_rect_pipeline: RectDrawPipeline,
    template_pipeline: TemplateDrawPipeline,
    /// 模板线框调试管线（`PolygonMode::Line` + 深度只读 + `fs_wireframe`
    /// 亮品红；与矩形线框同一叠加 pass）。
    wire_template_pipeline: TemplateDrawPipeline,
    /// 矩形级 compute 剔除管线（Phase F：视锥/背面/渲染类剔除 → indirect args）。
    cull_pipeline: RectCullPipeline,
    /// 每 merge 区域一项，按烘焙到达顺序入列（worker 按网格行序发送；
    /// draw 按 vec 顺序逐区域提交即呈现行序渐进铺开）。
    regions: Vec<RegionEntry>,
    // 异步烘焙（worker 线程 → mpsc → 主线程）
    /// 烘焙结果接收端。
    rx: mpsc::Receiver<BakeMsg>,
    /// worker 线程句柄（Done 后 join 一次；panic 经 resume_unwind 传导）。
    bake_handle: Option<std::thread::JoinHandle<()>>,
    /// 是否已收到 `BakeMsg::Done`（Done 后通道断开属正常，不误判为 panic）。
    bake_done: bool,
    /// 已产出区域数（v1 到达数；标题进度分子）。
    bake_arrived: usize,
    /// merge 区域总数（`Meta` 到达后可知）。
    region_total: usize,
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
    /// 线框叠加开关（L 键切换；false 时零开销——不建叠加 pass 不画）。
    wireframe: bool,
    /// 场景中心（`Meta` 到达后由内容 AABB 算出），仅用于远平面自适应——
    /// 不作机位基准（AABB 中心随 TERRAIN 外移且对离群内容敏感）。Meta 未
    /// 到达时用默认值。
    scene_center: Vec3,
    /// 场景包围球半径，用于远平面自适应。
    scene_radius: f32,
}

impl RectState {
    fn new(ctx: &mut Context) -> RectState {
        let device = &ctx.gfx.device;

        // ---- 异步烘焙：spawn worker 线程（窗口创建前同步路径只能立即返回，
        // 全部 CPU 烘焙移入后台线程）----
        // wgpu 30 线程限制：Device/Queue/Buffer/BindGroup 不可 move 进
        // worker 线程，故 worker 只做纯 CPU 计算，GPU 对象全部在主线程经
        // mpsc 收到消息后创建。
        let (tx, rx) = mpsc::channel();
        let bake_handle = std::thread::Builder::new()
            .name("rect_demo bake".to_string())
            .spawn(move || bake_worker(tx))
            .expect("烘焙 worker 线程启动失败");

        let pipeline = RectDrawPipeline::new(device);
        let wire_rect_pipeline = RectDrawPipeline::wireframe(device);
        let template_pipeline = TemplateDrawPipeline::new(device);
        let wire_template_pipeline = TemplateDrawPipeline::wireframe(device);
        let cull_pipeline = RectCullPipeline::new(device);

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
        // scene_center/scene_radius 由 `Meta` 消息的 AABB 派生（见
        // `drain_bake_messages`），仅服务远平面自适应（`RectState::draw` 的
        // far 计算），**不作机位基准**：AABB 中心随 TERRAIN 线性外移且对
        // 离群内容敏感（大场景下被拉到空旷区上空）。Meta 未到达前用默认值。
        let (scene_center, scene_radius) = (Vec3::ZERO, 10.0f32);
        // 初始机位锚定固定视觉主体（树群 + 远距塔所在的原点侧区域），与
        // TERRAIN 解耦：站位 (72,-56,44) 体素，注视 (80,64,10) 体素
        // （树群中心略偏 +x，让右侧高塔 (125,8) 保持入镜）；yaw/pitch 由
        // 站位→注视向量反推，调机位只改这两个常量。
        const CAM_EYE_VOXELS: Vec3 = Vec3::new(72.0, -56.0, 44.0);
        const CAM_TARGET_VOXELS: Vec3 = Vec3::new(80.0, 64.0, 10.0);
        let cam_pos = CAM_EYE_VOXELS * CAMERA_SCALE;
        let look = (CAM_TARGET_VOXELS - CAM_EYE_VOXELS).normalize();
        let cam_yaw = look.y.atan2(look.x);
        let cam_pitch = look.z.asin();

        let (w, h) = ctx.gfx.drawable_size();
        let (w, h) = (w.max(1.0) as u32, h.max(1.0) as u32);
        let aspect = w as f32 / h.max(1) as f32;

        RectState {
            pipeline,
            wire_rect_pipeline,
            template_pipeline,
            wire_template_pipeline,
            cull_pipeline,
            regions: Vec::new(),
            rx,
            bake_handle: Some(bake_handle),
            bake_done: false,
            bake_arrived: 0,
            region_total: 0,
            gb,
            resolve_pipeline,
            resolve_bind_group,
            sampler,
            aspect,
            cam_pos,
            cam_yaw,
            cam_pitch,
            captured: false,
            wireframe: false,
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

    /// 收取烘焙结果（每帧在 WASD 逻辑前调用）。
    ///
    /// - `Meta`：派生 scene_center/scene_radius/region_total，更新标题进度；
    /// - `Region{replace:false}`：创建 GPU 资源（frame uniform + 实体 +
    ///   bind group）并入列（**逐区域渐进显示**）；
    /// - `Region{replace:true}`：按 region 坐标原位替换（v2 热替换）；
    /// - `Done`：标记完成，标题恢复正常；
    /// - 通道断开且未收到 Done：join worker，若 panic 则 `resume_unwind`
    ///   传导（worker 断言失败不静默吞掉）。
    fn drain_bake_messages(&mut self, ctx: &mut Context) {
        loop {
            match self.rx.try_recv() {
                Ok(BakeMsg::Meta {
                    aabb_min,
                    aabb_max,
                    region_total,
                }) => {
                    self.region_total = region_total;
                    // 远平面派生（逻辑同原 new 末尾的 AABB 派生代码）。
                    self.scene_center = Vec3::new(
                        (aabb_min.x + aabb_max.x) as f32 * 0.5,
                        (aabb_min.y + aabb_max.y) as f32 * 0.5,
                        (aabb_min.z + aabb_max.z) as f32 * 0.5,
                    ) * CAMERA_SCALE;
                    let d = Vec3::new(
                        (aabb_max.x - aabb_min.x) as f32,
                        (aabb_max.y - aabb_min.y) as f32,
                        (aabb_max.z - aabb_min.z) as f32,
                    ) * CAMERA_SCALE;
                    self.scene_radius = d.length() * 0.5;
                    if !self.bake_done {
                        ctx.gfx.window.set_title(&format!(
                            "rect_demo 烘焙中 {}/{}",
                            self.bake_arrived, self.region_total
                        ));
                    }
                }
                Ok(BakeMsg::Region {
                    region,
                    origin,
                    rects,
                    template_vertices,
                    template_indices,
                    key_table,
                    token,
                    replace,
                    done_count,
                }) => {
                    let device = &ctx.gfx.device;
                    let queue = &ctx.gfx.queue;
                    let template = CpuTemplateMesh {
                        vertices: template_vertices,
                        indices: template_indices,
                    };
                    let entity = GpuEntityBuffers::build(
                        device, queue, &rects, &template, &key_table, token,
                    );
                    let frame_buf = RectDrawPipeline::create_frame_uniform_buffer(
                        device,
                        [[0.0; 4]; 4],
                        [0.0; 4],
                    );
                    // Phase F：该区域剔除帧（非空区域才建——cull 绑定 size-0
                    // storage buffer 属 wgpu 校验非法；空区域由渲染侧跳过，
                    // 与 direct 路径对空实体的行为一致）。rect_count 在区域
                    // 生命周期内不变（v2 热替换重建本帧），创建时一次性上传
                    // params，每帧渲染仅 dispatch。
                    let (cull_frame, cull_bind_group) = if entity.rect_count > 0 {
                        let mut frame =
                            RectCullPipeline::create_frame_buffers(device, entity.rect_count);
                        frame.set_rect_count(queue, entity.rect_count);
                        let bind_group = self
                            .cull_pipeline
                            .create_bind_group(device, &frame_buf, &entity, &frame);
                        (Some(frame), Some(bind_group))
                    } else {
                        (None, None)
                    };
                    // 矩形 draw bind group：非空区域消费该区域 cull 产出的
                    // visible_buffer（Phase F 遗留缺口①修复：indirect 经
                    // visible_ids 实例重映射，只绘制可见矩形，与可见集合是否
                    // 前缀无关）；空区域用恒等占位 buffer（该区域本就不绘制，
                    // 仅需绑定合法）。visible_buffer 容量 == rect_count，
                    // indirect 的 instance_count ≤ rect_count 永不越界。
                    let identity_visible =
                        RectDrawPipeline::create_identity_visible_buffer(device, queue, 0);
                    let visible_ids = match &cull_frame {
                        Some(frame) => &frame.visible_buffer,
                        None => &identity_visible,
                    };
                    let bind_group =
                        self.pipeline
                            .create_bind_group(device, &frame_buf, &entity, visible_ids);
                    // 模板与矩形共享同一 frame_buf（区域原点平移已合入），但
                    // bind group 布局不同（模板 = frame + key_table 两项），
                    // 须经模板管线各自的布局单独建。
                    let template_bind_group = self
                        .template_pipeline
                        .create_bind_group(device, &frame_buf, &entity);
                    println!(
                        "GPU 上传（merge 区域 {region:?}）：{} 矩形 / {} 模板顶点 / {} 模板索引 / {} 键",
                        rects.len(),
                        template.vertices.len(),
                        template.indices.len(),
                        key_table.len()
                    );
                    if replace {
                        // v2 受影响区域：按 region 坐标原位替换。
                        if let Some(entry) = self.regions.iter_mut().find(|e| e.region == region) {
                            entry.origin = origin;
                            entry.entity = entity;
                            entry.frame_buf = frame_buf;
                            entry.bind_group = bind_group;
                            entry.template_bind_group = template_bind_group;
                            entry.cull_frame = cull_frame;
                            entry.cull_bind_group = cull_bind_group;
                        } else {
                            // 防御：v1 缺失的 region 按新增处理。
                            self.regions.push(RegionEntry {
                                region,
                                origin,
                                entity,
                                frame_buf,
                                bind_group,
                                template_bind_group,
                                cull_frame,
                                cull_bind_group,
                            });
                        }
                    } else {
                        self.regions.push(RegionEntry {
                            region,
                            origin,
                            entity,
                            frame_buf,
                            bind_group,
                            template_bind_group,
                            cull_frame,
                            cull_bind_group,
                        });
                        self.bake_arrived = done_count;
                    }
                    if !self.bake_done {
                        ctx.gfx.window.set_title(&format!(
                            "rect_demo 烘焙中 {}/{}",
                            self.bake_arrived, self.region_total
                        ));
                    }
                }
                Ok(BakeMsg::Done) => {
                    self.bake_done = true;
                    ctx.gfx.window.set_title(
                        "rect_demo（v2 骨架：journal → rect_cache → rect_pull → GBuffer）",
                    );
                }
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    // 通道断开：worker 已退出。Done 前断开即异常（panic），
                    // join 并 resume_unwind 传导；Done 后断开属正常。
                    if !self.bake_done
                        && let Some(handle) = self.bake_handle.take()
                    {
                        match handle.join() {
                            Ok(()) => {}
                            Err(payload) => std::panic::resume_unwind(payload),
                        }
                    }
                    break;
                }
            }
        }
    }
}

impl EventHandler for RectState {
    fn on_error(
        &mut self,
        _ctx: &mut Context,
        origin: bootstarp_render::ErrorOrigin,
        error: bootstarp_render::BootError,
    ) -> bool {
        if origin == bootstarp_render::ErrorOrigin::Draw
            && matches!(
                error,
                bootstarp_render::BootError::Wgpu(
                    bootstarp_render::error::WgpuError::SurfaceOccluded
                )
            )
        {
            return false;
        }
        eprintln!("rect_demo {origin} failed: {error:?}");
        true
    }

    fn update(&mut self, ctx: &mut Context) -> GameResult {
        // 先收取烘焙结果（WASD 逻辑之前）：区域到达即建 GPU 资源入渲染。
        self.drain_bake_messages(ctx);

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
        // 区域世界定位：矩形编码为区域局部坐标，每区域把区域原点平移合入
        // view_proj（clip = view_proj · T(region_origin) · pos_local =
        // view_proj · pos_world），`rect_pull.wgsl` 无需 per-region transform。
        // 区域原点世界偏移由 worker 烘焙时算好并随 `Region` 消息携带。
        // camera_pos 传**区域局部**相机位置（eye - origin）：cull 的背面剔除
        // （camera_pos - aabb_center）与 AABB 视锥测试同在区域局部空间
        // （view_proj 已含 origin 平移）；rect_pull/模板不消费 camera_pos，
        // 无兼容影响。
        for entry in &self.regions {
            let origin = entry.origin;
            let view_proj_region = view_proj * glam::Mat4::from_translation(origin);
            let mut frame_data = [0.0f32; 20];
            frame_data[..16].copy_from_slice(&view_proj_region.to_cols_array());
            frame_data[16..19].copy_from_slice(&(eye - origin).to_array());
            ctx.gfx
                .queue
                .write_buffer(&entry.frame_buf, 0, bytemuck::cast_slice(&frame_data));
        }

        let mut enc = ctx
            .gfx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rect demo encoder"),
            });

        // ---- pass 0：compute 剔除（逐区域 dispatch，产出可见列表 + indirect args）----
        // cull 与 GBuffer 共享同一 frame_buf（上一循环已写入最新 view_proj/
        // camera_pos），同 encoder 提交顺序保证 GPU 侧先剔除后绘制。
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rect cull pass"),
                timestamp_writes: None,
            });
            for entry in &self.regions {
                if let Some(cg) = &entry.cull_bind_group {
                    self.cull_pipeline
                        .run(&mut pass, cg, entry.entity.rect_count);
                }
            }
        }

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
            // 逐区域提交：矩形改用该区域 cull 产出的 indirect args（Phase F：
            // 只绘制可见矩形；instance_count==0 时空操作）。模板三角形仍直接
            // draw（模板无 cull，预展开三角形已在 CPU 侧保证非退化）。
            for entry in &self.regions {
                if let Some(cull_frame) = &entry.cull_frame {
                    self.pipeline.draw_indirect(
                        &mut pass,
                        &entry.bind_group,
                        &cull_frame.indirect_buffer,
                        0,
                    );
                }
            }
            // 模板三角形（斜坡/半格/角形）与矩形共享同一 GBuffer pass 与深度缓冲，
            // 深度天然排序（反向深度 Greater）；复用同一 frame_buf（区域原点
            // 平移已合入 view_proj）。
            for entry in &self.regions {
                self.template_pipeline
                    .draw(&mut pass, &entry.template_bind_group, &entry.entity);
            }
        }

        // ---- pass 1.5：线框叠加（可选，仅 L 键开启时执行）----
        // 线框管线 `PolygonMode::Line` + 深度只读（`depth_write_enabled:
        // false`）+ `GreaterEqual`：与填充 pass 共面（同深度），相等深度
        // 通过即全部真实几何边保留。三附件与深度均 `LoadOp::Load` 保留
        // 填充 pass 结果（gbuffer.rs 仅提供 Clear 变体，此处手动构造
        // Load 附件）；矩形 wire 与模板 wire 复用填充管线同一 bind group
        // （bind group layout 一致），零额外 GPU 资源。
        if self.wireframe {
            let color_attachments: [Option<wgpu::RenderPassColorAttachment<'_>>; 3] =
                std::array::from_fn(|i| {
                    Some(wgpu::RenderPassColorAttachment {
                        view: self.gb.color_views()[i],
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })
                });
            let depth_attachment = wgpu::RenderPassDepthStencilAttachment {
                view: self.gb.depth_view(),
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            };
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("rect wireframe overlay pass"),
                color_attachments: &color_attachments,
                depth_stencil_attachment: Some(depth_attachment),
                occlusion_query_set: None,
                timestamp_writes: None,
                multiview_mask: None,
            });
            // 逐区域矩形线框：与填充 pass 同循环结构、同 cull indirect args（被
            // 剔除矩形经 visible_ids 实例重映射自然不画线框）。
            for entry in &self.regions {
                if let Some(cull_frame) = &entry.cull_frame {
                    self.wire_rect_pipeline.draw_indirect(
                        &mut pass,
                        &entry.bind_group,
                        &cull_frame.indirect_buffer,
                        0,
                    );
                }
            }
            // 逐区域模板线框：同填充 pass 直接 draw（模板无 cull）。
            for entry in &self.regions {
                self.wire_template_pipeline.draw(
                    &mut pass,
                    &entry.template_bind_group,
                    &entry.entity,
                );
            }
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
        ctx.gfx.queue.submit([enc.finish()]).ok_or_else(|| {
            bootstarp_render::BootError::Generic("rect demo frame submission failed".into())
        })?;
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

    /// L 切换线框叠加显示；Esc 释放鼠标捕获。
    fn key_down_event(
        &mut self,
        ctx: &mut Context,
        input: KeyEvent,
        _repeated: bool,
    ) -> GameResult {
        // L 键：切换线框叠加（wireframe=true 时在 GBuffer 与 resolve 之间
        // 插入叠加 pass，矩形亮黄 + 模板亮品红；false 时零开销）。
        if let Key::Character(c) = &input.logical_key
            && c.eq_ignore_ascii_case("l")
        {
            self.wireframe = !self.wireframe;
            return Ok(());
        }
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

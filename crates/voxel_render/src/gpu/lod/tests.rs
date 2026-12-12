//! `gpu::lod` 测试（PLAN §Phase G 工作项 2）。
//!
//! 纯 Rust 部分（4 测试）：LodSelector 边界值、hysteresis 防抖、首次选择
//! 确定性、参数校验 panic。headless 集成部分（2 测试）：LOD1 以 2× 缩放
//! 绘制与 LOD0 同位置（GBuffer A/B + 深度逐像素断言）、同场景 LOD1 矩形数
//! 显著收缩。headless 测试遵循 `test_support::headless` 的 skip 惯例：无 GPU
//! 环境打印原因后 return（不 panic 套件）。

use super::*;

use std::sync::Arc;

use crate::cpu::lod1_profile;
use crate::cpu::oracle::build_region_surface;
use crate::cpu::{BuildToken, CpuTemplateMesh, build_lod1_region_surface};
use crate::gpu::draw_rect::RectDrawPipeline;
use crate::gpu::entity_buffers::GpuEntityBuffers;
use crate::gpu::gbuffer::{GBUFFER_FORMAT_DEPTH, GBuffer};
use crate::gpu::test_support::headless::HeadlessContext;
use voxel::surface_ir::codec::RecordWords;
use voxel::surface_ir::merge::MergeMode;
use voxel::surface_ir::region::{CpuFaceGeometry, CpuRegionSurface};
use voxel::{MergeProfile, ModelVersion, Symbol, VoxelModel};

// ---------------------------------------------------------------------------
// 纯 Rust：LodSelector 状态机与边界
// ---------------------------------------------------------------------------

/// 瞬时选择边界：恰等于 enter 仍 Lod0（严格大于才切）、略大即 Lod1、
/// exit 不影响瞬时选择、距离 0 与极大距离落定；`region_center`/`distance`
/// helper 冒烟。
#[test]
fn lod_selector_instant_thresholds() {
    let sel = LodSelector::new(100.0, DEFAULT_HYSTERESIS_RATIO);
    // enter = 100.0，exit = 100.0 / 1.5 ≈ 66.67。
    assert_eq!(sel.enter_lod1, 100.0);
    assert!(
        (sel.exit_lod1 - 100.0 / DEFAULT_HYSTERESIS_RATIO).abs() < 1e-6,
        "exit 必须由 enter/ratio 派生"
    );

    assert_eq!(sel.select_instant(0.0), LodLevel::Lod0, "距离 0");
    assert_eq!(
        sel.select_instant(sel.exit_lod1),
        LodLevel::Lod0,
        "恰等于 exit 仍 Lod0（exit 只影响 Lod1→Lod0 升级）"
    );
    assert_eq!(
        sel.select_instant(sel.enter_lod1),
        LodLevel::Lod0,
        "恰等于 enter 仍 Lod0（严格大于才降级）"
    );
    assert_eq!(
        sel.select_instant(sel.enter_lod1 + 1e-3),
        LodLevel::Lod1,
        "略大于 enter 切 Lod1"
    );
    assert_eq!(
        sel.select_instant(sel.enter_lod1 - 1e-3),
        LodLevel::Lod0,
        "略小于 enter 仍 Lod0"
    );
    assert_eq!(sel.select_instant(1e9), LodLevel::Lod1, "极大距离");

    // 纯 Rust helper 冒烟（region_center 世界坐标、distance 欧氏距离、
    // 负区域 floor 语义）。
    assert_eq!(region_center(I3::new(1, 2, 3), 256), [384.0, 640.0, 896.0]);
    assert_eq!(
        region_center(I3::new(-1, 0, 0), 256),
        [-128.0, 128.0, 128.0]
    );
    assert_eq!(distance([0.0, 0.0, 0.0], [3.0, 4.0, 0.0]), 5.0);
    assert_eq!(distance([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]), 0.0);
}

/// 带宽防抖：相机在阈值附近往复只切换 2 次（越出带宽才切），带宽内保持
/// 当前级、无逐帧抖动。
#[test]
fn lod_selector_hysteresis_no_oscillation() {
    let sel = LodSelector::new(100.0, DEFAULT_HYSTERESIS_RATIO);
    let exit = sel.exit_lod1;
    let enter = sel.enter_lod1;

    // 序列：近→远（跨 enter）→回落带宽内→逼近 exit（切回）→带宽内回升。
    // 断言整个往复只切换 2 次。
    let seq = [
        10.0, 50.0, 90.0,  // Lod0（< enter）
        110.0, // > enter → 切 Lod1（第 1 次）
        105.0, 95.0, 85.0, 70.0, 68.0, // 带宽 (exit, enter) 内保持 Lod1
        66.0, // < exit → 切 Lod0（第 2 次）
        60.0, 65.0, 67.0, 80.0, 95.0, // < enter 保持 Lod0
    ];
    let mut current = LodLevel::Lod0;
    let mut switches = 0usize;
    for d in seq {
        let next = sel.select(current, d);
        if next != current {
            switches += 1;
        }
        current = next;
    }
    assert_eq!(switches, 2, "整个往复序列只应切换 2 次（越出带宽才切）");

    // 带宽区间 [exit, enter]：无论当前是哪级都保持（防抖核心）。
    for d in [exit + 0.1, (enter + exit) * 0.5, enter - 0.1] {
        assert_eq!(
            sel.select(LodLevel::Lod0, d),
            LodLevel::Lod0,
            "带宽内 Lod0 必须保持（d={d}）"
        );
        assert_eq!(
            sel.select(LodLevel::Lod1, d),
            LodLevel::Lod1,
            "带宽内 Lod1 必须保持（d={d}）"
        );
    }
}

/// 首次选择确定：不依赖历史，任意距离第一次选择结果 == 瞬时规则
/// （调用方把 current 当 Lod0 起点即可）。
#[test]
fn lod_selector_first_selection_deterministic() {
    let sel = LodSelector::new(100.0, DEFAULT_HYSTERESIS_RATIO);
    for d in [0.0, 30.0, 66.7, 99.9, 100.0, 100.1, 500.0, 1e6] {
        let instant = sel.select_instant(d);
        let from_zero = sel.select(LodLevel::Lod0, d);
        assert_eq!(
            instant, from_zero,
            "首次选择（current=Lod0）必须与瞬时规则一致（d={d}）"
        );
    }
    // 首次选择本身确定：同输入同输出，无隐藏状态。
    for d in [10.0, 200.0] {
        assert_eq!(sel.select_instant(d), sel.select_instant(d), "d={d}");
    }
}

/// 参数校验：`enter_lod1 <= 0` 必须 panic。
#[test]
#[should_panic(expected = "enter_lod1 必须为正")]
fn lod_selector_new_validates_enter_positive() {
    let _ = LodSelector::new(0.0, DEFAULT_HYSTERESIS_RATIO);
}

/// 参数校验：`bandwidth_ratio <= 1.0` 必须 panic（否则带宽区间不成立）。
#[test]
#[should_panic(expected = "bandwidth_ratio 必须大于 1")]
fn lod_selector_new_validates_ratio_above_one() {
    let _ = LodSelector::new(100.0, 1.0);
}

// ---------------------------------------------------------------------------
// 场景与 GPU 集成测试公共辅助
// ---------------------------------------------------------------------------

/// 便捷符号（Full 形状 + 材质）。
fn sym(shape: u8, material: u8) -> Symbol {
    Symbol::new(shape, material)
}

/// 非对称场景（256³ 域，merge 区域 0）：
/// - **实心盒** x∈[10,74)、y∈[10,74)、z∈[10,74)，材质 5——偏区域一角，
///   屏幕投影非对称（避免对称性掩盖缩放/平移错误）；边界为偶数 ⇒ LOD1
///   矩形坐标 ×2 后与 LOD0 世界坐标逐点精确重合；
/// - **1 体素厚墙** x=120、y∈[20,100)、z∈[150,230)，y-z 棋盘双材质
///   （7/8）——LOD1 2×2×2 膨胀取首非空气后合并为单材质，矩形数显著收缩
///   （[`lod1_rect_count_smaller_than_lod0`] 断言）。墙位于相机可视范围外，
///   不干扰盒体逐像素比较。
fn build_scene() -> Arc<ModelVersion> {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    edit.fill(I3::new(10, 10, 10), I3::new(73, 73, 73), sym(1, 5))
        .expect("盒体填充必须成功");
    for y in 20..100i32 {
        for z in 150..230i32 {
            let material = if (y + z) % 2 == 0 { 7 } else { 8 };
            edit.set(I3::new(120, y, z), sym(1, material))
                .expect("墙体逐体素设置必须成功");
        }
    }
    edit.publish();
    model.snapshot()
}

/// 提取区域全部 FullRect 面片的 64 位矩形记录（模板面不参与矩形编码）。
fn encode_full_rects(surface: &CpuRegionSurface, profile: MergeProfile) -> Vec<RecordWords> {
    surface
        .faces
        .iter()
        .filter_map(|f| match &f.geometry {
            CpuFaceGeometry::FullRect(rec) => {
                Some(rec.encode(profile).expect("区域记录必须可编码"))
            }
            CpuFaceGeometry::Template(_) => None,
        })
        .collect()
}

/// 上传一个区域表面为 [`GpuEntityBuffers`]（空模板网格；键表取表面规范表；
/// token 取快照版本，测试内不被消费）。
fn build_entity(
    ctx: &HeadlessContext,
    surface: &CpuRegionSurface,
    profile: MergeProfile,
    snapshot: &Arc<ModelVersion>,
) -> GpuEntityBuffers {
    let rects = encode_full_rects(surface, profile);
    let template = CpuTemplateMesh::default();
    let token = BuildToken {
        source_id: 1,
        target_revision: snapshot.version(),
        dependency_revision: 0,
        build_epoch: 0,
    };
    GpuEntityBuffers::build(
        &ctx.device,
        &ctx.queue,
        &rects,
        &template,
        &surface.key_table,
        token,
    )
}

/// 无 GPU 环境跳过并打印原因（headless 基建的降级约定）。
fn headless_or_skip() -> Option<HeadlessContext> {
    match HeadlessContext::create() {
        Ok(ctx) => Some(ctx),
        Err(e) => {
            eprintln!(
                "[gpu::lod] 跳过测试：headless 设备不可用（{e:?}）——环境无物理 GPU，测试视为受限跳过"
            );
            None
        }
    }
}

/// 反向深度正交投影（配合 `CompareFunction::Greater` + clear 0.0；与
/// draw_rect 测试同式）。
fn reverse_z_ortho(
    left: f32,
    right: f32,
    bottom: f32,
    top: f32,
    near: f32,
    far: f32,
) -> glam::Mat4 {
    // 列主序：col0/col1 为 x/y 缩放与平移，col2 为反向深度 z，col3 平移+1。
    glam::Mat4::from_cols_array(&[
        2.0 / (right - left),
        0.0,
        0.0,
        0.0,
        0.0,
        2.0 / (top - bottom),
        0.0,
        0.0,
        0.0,
        0.0,
        1.0 / (far - near),
        0.0,
        -(right + left) / (right - left),
        -(top + bottom) / (top - bottom),
        far / (far - near),
        1.0,
    ])
}

/// 盒体顶面相机：eye=(42,90,42)、target=(42,42,42)、up=Z 垂直俯视；正交
/// 覆盖世界 x/z∈[0,84]（view 空间 [-42,42]²，128px/84 单位 ≈ 1.52px/体素），
/// 近/远 0.1/100。盒体顶面（y=74，x/z∈[10,74)）投影为屏幕中央 ~97×97
/// 像素。返回 `(view_proj, eye)`。
fn box_top_view_proj() -> (glam::Mat4, glam::Vec3) {
    let eye = glam::Vec3::new(42.0, 90.0, 42.0);
    let target = glam::Vec3::new(42.0, 42.0, 42.0);
    let up = glam::Vec3::Z;
    let view = glam::camera::rh::view::look_at_mat4(eye, target, up);
    let proj = reverse_z_ortho(-42.0, 42.0, -42.0, 42.0, 0.1, 100.0);
    (proj * view, eye)
}

/// direct 路径的 bind group 便捷组装：恒等可见列表（`visible_ids[i]=i`）。
fn create_direct_bind_group(
    ctx: &HeadlessContext,
    pipeline: &RectDrawPipeline,
    frame_buf: &wgpu::Buffer,
    entity: &GpuEntityBuffers,
) -> wgpu::BindGroup {
    let visible = RectDrawPipeline::create_identity_visible_buffer(
        &ctx.device,
        &ctx.queue,
        entity.rect_count,
    );
    pipeline.create_bind_group(&ctx.device, frame_buf, entity, &visible)
}

/// 渲染一帧：clear → `pipeline.draw`（direct 路径，不跑 cull——剔除链路
/// 集成属 Phase H）→ submit（读回断言前调用）。
fn render_entity(
    ctx: &HeadlessContext,
    gb: &GBuffer,
    pipeline: &RectDrawPipeline,
    bind_group: &wgpu::BindGroup,
    entity: &GpuEntityBuffers,
    depth_view: &wgpu::TextureView,
    label: &str,
) {
    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    {
        let color_attachments = gb.color_attachments(wgpu::Color::BLACK);
        let depth_attachment = wgpu::RenderPassDepthStencilAttachment {
            view: depth_view,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(0.0),
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(label),
            color_attachments: &color_attachments,
            depth_stencil_attachment: Some(depth_attachment),
            occlusion_query_set: None,
            timestamp_writes: None,
            multiview_mask: None,
        });
        pipeline.draw(&mut pass, bind_group, entity);
    }
    ctx.submit([encoder.finish()]);
}

/// 查询设备是否支持深度纹理读回（`DEPTH_TEXTURE_AND_BUFFER_COPIES`）。
///
/// llvmpipe/GL 等软件后端不支持该 downlevel flag，`copy_texture_to_buffer`
/// 读回深度会触发 validation error；按 cull.rs 既有惯例探测（headless 基建
/// 只暴露 device，需重新请求 adapter 查询）。
fn supports_depth_texture_copy() -> bool {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        match instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                compatible_surface: None,
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await
        {
            Ok(adapter) => adapter
                .get_downlevel_capabilities()
                .flags
                .contains(wgpu::DownlevelFlags::DEPTH_TEXTURE_AND_BUFFER_COPIES),
            Err(_) => false,
        }
    })
}

/// 读回附件 A（albedo）/B（法线）+ 独立深度纹理。
///
/// `depth` 读回仅在设备支持 `DEPTH_TEXTURE_AND_BUFFER_COPIES` 时执行
/// （`Some`）；否则 `None`（调用方打印降级原因并跳过 depth 断言，color/
/// 法线断言不受影响——cull.rs 先例）。
struct GbufferReadback {
    a: Vec<u8>,
    b: Vec<u8>,
    depth: Option<Vec<u8>>,
}

fn read_gbuffer(ctx: &HeadlessContext, gb: &GBuffer, depth_tex: &wgpu::Texture) -> GbufferReadback {
    let size = gb.size();
    let mut a = ctx
        .read_back_texture(gb.color_textures()[0], size, 4)
        .expect("读回附件 A 必须成功");
    a.truncate((size.width * size.height * 4) as usize);
    let mut b = ctx
        .read_back_texture(gb.color_textures()[1], size, 8)
        .expect("读回附件 B 必须成功");
    b.truncate((size.width * size.height * 8) as usize);
    let depth = if supports_depth_texture_copy() {
        let mut d = ctx
            .read_back_texture(depth_tex, size, 4)
            .expect("读回深度附件必须成功");
        d.truncate((size.width * size.height * 4) as usize);
        Some(d)
    } else {
        None
    };
    GbufferReadback { a, b, depth }
}

/// 附件 A 覆盖掩码：非背景色（clear = `[0,0,0,255]`，Rgba8Unorm alpha=255）
/// 即命中。
fn coverage_mask(albedo: &[u8]) -> Vec<bool> {
    albedo
        .as_chunks::<4>()
        .0
        .iter()
        .map(|px| *px != [0, 0, 0, 255])
        .collect()
}

/// Chebyshev 形态学膨胀（半径 `radius` 像素；越界像素保持 false）。
fn chebyshev_dilate(mask: &[bool], w: usize, h: usize, radius: usize) -> Vec<bool> {
    let mut out = vec![false; mask.len()];
    let r = radius as i32;
    for y in 0..h {
        for x in 0..w {
            if mask[y * w + x] {
                for dy in -r..=r {
                    for dx in -r..=r {
                        let ny = y as i32 + dy;
                        let nx = x as i32 + dx;
                        if (0..h as i32).contains(&ny) && (0..w as i32).contains(&nx) {
                            out[ny as usize * w + nx as usize] = true;
                        }
                    }
                }
            }
        }
    }
    out
}

/// Chebyshev 形态学腐蚀（半径 `radius` 像素）：只保留距边界 > radius 的
/// 内部像素 = `mask ∧ ¬dilate(¬mask)`。
fn chebyshev_erode(mask: &[bool], w: usize, h: usize, radius: usize) -> Vec<bool> {
    let inverted: Vec<bool> = mask.iter().map(|&b| !b).collect();
    let dil_inverted = chebyshev_dilate(&inverted, w, h, radius);
    mask.iter()
        .zip(dil_inverted)
        .map(|(&m, d)| m && !d)
        .collect()
}

// ---------------------------------------------------------------------------
// headless 集成：LOD1 2× 缩放绘制 == LOD0 同位置
// ---------------------------------------------------------------------------

/// 端到端：同一非对称场景分别走 LOD0（全量 oracle）与 LOD1（降采样 + 全量
/// 矩形化），各自上传 [`GpuEntityBuffers`] 并以 CPU 侧合成的 view_proj 渲染
/// 到同一 GBuffer 相机，断言两路输出在盒体覆盖区一致：
///
/// - 覆盖掩码：LOD1 覆盖 LOD0 内部（不缺面），且不超出 LOD0 膨胀容差范围
///   （不错位/不多画）；
/// - 附件 A（albedo）：盒体内部两路逐像素相等（同世界位置同材质）；
/// - 附件 B（法线）：盒体正面（PosY）两路逐像素相等且为 (0,1,0) 的 f16 位
///   模式（S(2.0) 均匀缩放不改法线方向）；
/// - 深度：盒体正面中心像素两路一致（反向深度，小 epsilon）；设备不支持
///   `DEPTH_TEXTURE_AND_BUFFER_COPIES` 时按 cull.rs 惯例降级跳过（打印原因）。
///
/// # 变换构造（缩放走 CPU 侧合成，rect_pull.wgsl 零改动）
///
/// 矩形编码为区域局部坐标，区域原点平移合入 view_proj：
///
/// ```text
/// LOD0：clip = view_proj · T(origin) · pos_lod0        （camera_pos = eye - origin）
/// LOD1：clip = view_proj · T(origin) · S(2.0) · pos_lod1 （camera_pos = (eye - origin) · 2.0）
/// ```
///
/// LOD1 矩形坐标经 2×2×2 降采样天然为 LOD0 世界坐标的 ½，`S(2.0)` 精确
/// 还原世界位置（整数 ×2 在 f32 精确）；merge 区域 0 ⇒ origin = 0。
/// `camera_pos` 本测试不消费（direct 路径不经 cull，背面剔除由光栅化
/// `cull_mode: Back` 承担），取值按策划定案传入；cull 链路集成属 Phase H。
///
/// # 容差策略
///
/// 掩码比较用 Chebyshev 半径 `TOL = 3` 像素：投影比例 128px/84 世界单位 ≈
/// 1.52px/体素，`TOL = ceil(1.52) + 1` 覆盖 (a) 两路矩阵合成/光栅化的像素
/// 边界取整差异（≤1px）、(b) LOD1 边缘 1 体素膨胀（≈1.52px，场景盒体边界
/// 为偶数不触发，墙在可视范围外）。(a)(b) 均 ≤ 2px < 3px。
#[test]
fn lod1_scaled_render_matches_lod0_position() {
    let Some(ctx) = headless_or_skip() else {
        return;
    };

    // 场景 + 两路表面。
    let snapshot = build_scene();
    let profile = MergeProfile::Profile256;
    let merge_region = I3::ZERO;
    let lod0 = build_region_surface(&snapshot, profile, merge_region, MergeMode::CanonicalGreedy)
        .expect("LOD0 oracle 构建必须成功");
    let lod1 =
        build_lod1_region_surface(&snapshot, profile, merge_region).expect("LOD1 全量构建必须成功");
    assert!(
        lod0.templates.is_empty(),
        "场景全 Full 形状，LOD0 模板必须为空"
    );
    assert!(lod1.templates.is_empty(), "boxify 后 LOD1 模板必须为空");

    // GPU 缓冲与渲染管线。
    let entity_lod0 = build_entity(&ctx, &lod0, profile, &snapshot);
    let entity_lod1 = build_entity(&ctx, &lod1, lod1_profile(profile), &snapshot);
    let pipeline = RectDrawPipeline::new(&ctx.device);

    // CPU 侧合成 view_proj（见函数文档的变换说明）。
    let origin = merge_region.as_vec3() * profile.voxels_axis() as f32;
    let (view_proj, eye) = box_top_view_proj();
    let vp0 = (view_proj * glam::Mat4::from_translation(origin)).to_cols_array_2d();
    let vp1 = (view_proj
        * glam::Mat4::from_translation(origin)
        * glam::Mat4::from_scale(glam::Vec3::splat(2.0)))
    .to_cols_array_2d();
    let cam0 = [eye.x - origin.x, eye.y - origin.y, eye.z - origin.z, 1.0];
    let cam1 = [
        (eye.x - origin.x) * 2.0,
        (eye.y - origin.y) * 2.0,
        (eye.z - origin.z) * 2.0,
        1.0,
    ];
    let frame_buf0 = RectDrawPipeline::create_frame_uniform_buffer(&ctx.device, vp0, cam0);
    let frame_buf1 = RectDrawPipeline::create_frame_uniform_buffer(&ctx.device, vp1, cam1);
    let bind0 = create_direct_bind_group(&ctx, &pipeline, &frame_buf0, &entity_lod0);
    let bind1 = create_direct_bind_group(&ctx, &pipeline, &frame_buf1, &entity_lod1);

    // GBuffer + 独立深度纹理（GBuffer 无 `depth_texture()` 访问器，Phase D
    // 遗留缺口；以同格式同 clear 约定读回，cull.rs 先例）。
    let gb = GBuffer::new(&ctx.device, 128, 128);
    let size = gb.size();
    let depth_tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("lod e2e depth"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: GBUFFER_FORMAT_DEPTH,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        texture_binding_view_dimension: None,
        view_formats: &[],
    });
    let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

    // 两 pass（同一 GBuffer/深度纹理，逐 pass clear）。
    render_entity(
        &ctx,
        &gb,
        &pipeline,
        &bind0,
        &entity_lod0,
        &depth_view,
        "lod0 pass",
    );
    let r0 = read_gbuffer(&ctx, &gb, &depth_tex);
    render_entity(
        &ctx,
        &gb,
        &pipeline,
        &bind1,
        &entity_lod1,
        &depth_view,
        "lod1 pass",
    );
    let r1 = read_gbuffer(&ctx, &gb, &depth_tex);

    // --- 断言 ---
    const TOL: usize = 3; // ceil(128px/84 单位 ≈ 1.52px/体素) + 1，见函数文档容差策略
    let (w, h) = (size.width as usize, size.height as usize);
    let m0 = coverage_mask(&r0.a);
    let m1 = coverage_mask(&r1.a);
    let interior = chebyshev_erode(&m0, w, h, TOL);
    let m0_dilated = chebyshev_dilate(&m0, w, h, TOL);

    // 1. 覆盖掩码：LOD1 覆盖 LOD0 内部（不得缺面），且不得超出 LOD0 膨胀
    //    容差范围（不得整区错位/多画）。
    let mut interior_px = 0usize;
    for (i, &in_box) in interior.iter().enumerate() {
        if in_box {
            interior_px += 1;
            assert!(
                m1[i],
                "LOD1 必须覆盖 LOD0 内部像素 ({}, {})：LOD1 该处为背景",
                i % w,
                i / w
            );
        }
    }
    assert!(interior_px > 100, "盒体内部像素过少：{interior_px}");
    for (i, &in_lod1) in m1.iter().enumerate() {
        if in_lod1 {
            assert!(
                m0_dilated[i],
                "LOD1 像素 ({}, {}) 超出 LOD0 膨胀范围（容差 {TOL}px）：LOD1 在 LOD0 未覆盖处绘制",
                i % w,
                i / w
            );
        }
    }

    // 2. 附件 A：盒体内部材质两路逐像素相等（同世界位置同材质）。
    for (i, &in_box) in interior.iter().enumerate() {
        if in_box {
            let px = i * 4;
            assert_eq!(
                &r0.a[px..px + 4],
                &r1.a[px..px + 4],
                "盒体内部材质必须两路一致（像素 ({}, {})）",
                i % w,
                i / w
            );
        }
    }

    // 3. 附件 B：盒体正面（PosY）法线两路一致且为 (0,1,0) 的 f16 位模式
    //    （S(2.0) 均匀缩放不改法线方向）。
    let pos_y_normal: [u8; 8] = [0x00, 0x00, 0x00, 0x3C, 0x00, 0x00, 0x00, 0x00];
    for (i, &in_box) in interior.iter().enumerate() {
        if in_box {
            let px = i * 8;
            assert_eq!(
                &r0.b[px..px + 8],
                &r1.b[px..px + 8],
                "盒体正面法线必须两路一致（像素 ({}, {})）",
                i % w,
                i / w
            );
            assert_eq!(
                &r0.b[px..px + 8],
                &pos_y_normal[..],
                "盒体正面法线必须为 (0,1,0) 的 f16 编码（像素 ({}, {})）",
                i % w,
                i / w
            );
        }
    }

    // 4. 深度：盒体正面中心像素两路一致（反向深度，小 epsilon）；设备不支持
    //    DEPTH_TEXTURE_AND_BUFFER_COPIES 时按 cull.rs 惯例降级（color/法线
    //    断言不受影响）。
    match (&r0.depth, &r1.depth) {
        (Some(d0), Some(d1)) => {
            let f0: &[f32] = bytemuck::cast_slice(d0);
            let f1: &[f32] = bytemuck::cast_slice(d1);
            let center = 64 * w + 64; // 盒体顶面中心像素（世界 (42,74,42)）
            let (a, b) = (f0[center], f1[center]);
            assert!(
                a > 0.0 && b > 0.0,
                "盒体中心深度必须已写入（非 clear 0）：LOD0={a} LOD1={b}"
            );
            assert!(
                (a - b).abs() < 1e-3,
                "盒体正面中心深度必须两路一致：LOD0={a} LOD1={b}"
            );
        }
        _ => {
            eprintln!(
                "[gpu::lod] 跳过 depth 读回断言：设备不支持 DEPTH_TEXTURE_AND_BUFFER_COPIES \
（llvmpipe/GL 软件后端）——color/法线断言不受影响"
            );
        }
    }
}

/// 同场景 LOD1 RecordWords 数 < LOD0 且 > 0（PLAN 退出条件「远处 LOD1 矩形
/// 数显著减少」的冒烟级证据；精确性能基准留 Phase H）。棋盘双材质墙在
/// LOD0 逐格拆分（每面 6400 条），LOD1 2×2×2 取首非空气合并为单材质后
/// 整面合并（6 条），矩形数收缩 >1000×。
#[test]
fn lod1_rect_count_smaller_than_lod0() {
    let snapshot = build_scene();
    let profile = MergeProfile::Profile256;
    let merge_region = I3::ZERO;
    let lod0 = build_region_surface(&snapshot, profile, merge_region, MergeMode::CanonicalGreedy)
        .expect("LOD0 oracle 构建必须成功");
    let lod1 =
        build_lod1_region_surface(&snapshot, profile, merge_region).expect("LOD1 全量构建必须成功");

    let n0 = encode_full_rects(&lod0, profile).len();
    let n1 = encode_full_rects(&lod1, lod1_profile(profile)).len();
    assert!(n1 > 0, "LOD1 矩形数必须 > 0（场景非空）");
    assert!(
        n1 < n0,
        "LOD1 矩形数必须少于 LOD0：LOD0={n0} LOD1={n1}（棋盘墙 LOD1 合并为单材质）"
    );
    assert!(
        n0 >= n1 * 10,
        "LOD1 矩形数应显著收缩（≥10×）：LOD0={n0} LOD1={n1}"
    );
}

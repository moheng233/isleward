//! `cpu::lod` 单元测试（PLAN §Phase G 工作项 1）。
//!
//! 覆盖：profile 半档映射、薄墙膨胀保留、实心盒矩形数收缩与坐标×2 对应、
//! 无裂缝超集不变量、首非空气材质选取、空区域、同快照确定性。

use super::*;

use voxel::surface_ir::codec::SurfaceRecord;
use voxel::surface_ir::family::SurfaceFamily;
use voxel::surface_ir::region::CpuFaceGeometry;

/// 便捷符号构造。
fn sym(shape: u8, material: u8) -> Symbol {
    Symbol::new(shape, material)
}

/// 提取指定 family + layer 的 FullRect 记录（面片声明族 = 记录族不变量，
/// 仅按声明族 + 内嵌记录层筛）。
fn full_rects(surface: &CpuRegionSurface, family: SurfaceFamily, layer: i16) -> Vec<SurfaceRecord> {
    surface
        .faces
        .iter()
        .filter_map(|f| match &f.geometry {
            CpuFaceGeometry::FullRect(rec) if f.family == family && rec.layer == layer => {
                Some(*rec)
            }
            _ => None,
        })
        .collect()
}

/// LOD1 矩形相对 LOD0 同族矩形的坐标×2 断言（覆盖同一世界面）。
fn assert_rect_scaled(lod1: &SurfaceRecord, lod0: &SurfaceRecord) {
    assert_eq!(
        i32::from(lod1.layer) * 2,
        i32::from(lod0.layer),
        "layer 缩放：LOD1 {:?} vs LOD0 {:?}",
        lod1,
        lod0
    );
    assert_eq!(
        i32::from(lod1.row) * 2,
        i32::from(lod0.row),
        "row 缩放：LOD1 {:?} vs LOD0 {:?}",
        lod1,
        lod0
    );
    assert_eq!(
        i32::from(lod1.start) * 2,
        i32::from(lod0.start),
        "start 缩放：LOD1 {:?} vs LOD0 {:?}",
        lod1,
        lod0
    );
    assert_eq!(
        i32::from(lod1.width) * 2,
        i32::from(lod0.width),
        "width 缩放：LOD1 {:?} vs LOD0 {:?}",
        lod1,
        lod0
    );
    assert_eq!(
        i32::from(lod1.height) * 2,
        i32::from(lod0.height),
        "height 缩放：LOD1 {:?} vs LOD0 {:?}",
        lod1,
        lod0
    );
}

/// 四档 profile 的 LOD1 映射（256→128、128→64、64→32、32→32 不降级）。
#[test]
fn lod1_profile_downgrades() {
    assert_eq!(
        lod1_profile(MergeProfile::Profile256),
        MergeProfile::Profile128
    );
    assert_eq!(
        lod1_profile(MergeProfile::Profile128),
        MergeProfile::Profile64
    );
    assert_eq!(
        lod1_profile(MergeProfile::Profile64),
        MergeProfile::Profile32
    );
    assert_eq!(
        lod1_profile(MergeProfile::Profile32),
        MergeProfile::Profile32
    );
    // 半档后的区域边长逐档减半；Profile32 不降级（32 已是 1 区块）。
    assert_eq!(lod1_profile(MergeProfile::Profile256).voxels_axis(), 128);
    assert_eq!(lod1_profile(MergeProfile::Profile128).voxels_axis(), 64);
    assert_eq!(lod1_profile(MergeProfile::Profile64).voxels_axis(), 32);
    assert_eq!(lod1_profile(MergeProfile::Profile32).voxels_axis(), 32);
}

/// 1 体素厚薄墙必须经 2×2×2 膨胀保留（禁止多数票）：256³ 域 x=10 的整面
/// y-z 墙 → LOD1（Profile128）在 x=5 处仍有 PosX/NegX 族矩形覆盖墙面。
#[test]
fn thin_wall_survives_downsample() {
    let mut model = VoxelModel::empty();
    let mut e = model.begin_edit();
    e.fill(I3::new(10, 0, 0), I3::new(10, 63, 63), sym(1, 5))
        .unwrap();
    e.publish();
    let snapshot = model.snapshot();

    // 降采样占据核验：源 x=10 的墙在 LOD1 落于 t.x=5（邻域 x∈{10,11}）。
    let lod1 = downsample_model_2x(&snapshot, MergeProfile::Profile256, I3::ZERO);
    assert!(
        !lod1.symbol_at(I3::new(5, 31, 31)).is_air(),
        "1 体素厚薄墙必须经膨胀保留（禁止多数票）"
    );

    let surface = build_lod1_region_surface(&snapshot, MergeProfile::Profile256, I3::ZERO)
        .expect("LOD1 全量构建");
    assert!(!surface.faces.is_empty(), "薄墙 LOD1 必须仍有矩形");
    // 墙面在 LOD1 域 x=5：NegX 面层 = 5（体素层），PosX 面层 = 6（体素层 + 1）。
    let neg = full_rects(&surface, SurfaceFamily::NegX, 5);
    let pos = full_rects(&surface, SurfaceFamily::PosX, 6);
    assert_eq!(neg.len(), 1, "NegX 面应恰好 1 个矩形");
    assert_eq!(pos.len(), 1, "PosX 面应恰好 1 个矩形");
    // 源墙 64×64 → LOD1 32×32（半开域 [0,32)）。
    assert_eq!(neg[0].row, 0);
    assert_eq!(neg[0].start, 0);
    assert_eq!(neg[0].width, 32);
    assert_eq!(neg[0].height, 32);
    assert_eq!(pos[0].row, 0);
    assert_eq!(pos[0].start, 0);
    assert_eq!(pos[0].width, 32);
    assert_eq!(pos[0].height, 32);
    // 薄墙双面都发射（无裂缝前提）；boxify 后模板自然为空。
    assert!(surface.templates.is_empty(), "boxify 后模板自然为空");
}

/// 实心大盒：LOD1 矩形数显著收缩、模板为空；且 LOD1 六面矩形经 2× 缩放
/// 与 LOD0 对应面覆盖同一世界面（坐标×2 断言）。
#[test]
fn solid_box_rect_count_shrinks() {
    // 子场景 A：64³ 单材质实心盒——坐标×2 对应 + 模板为空。
    let mut model = VoxelModel::empty();
    let mut e = model.begin_edit();
    for by in 0..2i32 {
        for bz in 0..2i32 {
            for bx in 0..2i32 {
                e.set_block_uniform(I3::new(bx, by, bz), sym(1, 5)).unwrap();
            }
        }
    }
    e.publish();
    let snapshot = model.snapshot();

    let lod0 = build_region_surface(
        &snapshot,
        MergeProfile::Profile256,
        I3::ZERO,
        MergeMode::CanonicalGreedy,
    )
    .expect("LOD0 oracle");
    let lod1 = build_lod1_region_surface(&snapshot, MergeProfile::Profile256, I3::ZERO)
        .expect("LOD1 全量构建");

    assert!(lod1.templates.is_empty(), "boxify 后模板自然为空");
    // 六轴面一一对应且坐标 ×2（正方向面层 = 体素层 + 1，缩放后仍成立）。
    for (family, layer0, layer1) in [
        (SurfaceFamily::NegX, 0, 0),
        (SurfaceFamily::PosX, 64, 32),
        (SurfaceFamily::NegY, 0, 0),
        (SurfaceFamily::PosY, 64, 32),
        (SurfaceFamily::NegZ, 0, 0),
        (SurfaceFamily::PosZ, 64, 32),
    ] {
        let r0 = full_rects(&lod0, family, layer0);
        let r1 = full_rects(&lod1, family, layer1);
        assert_eq!(r0.len(), 1, "{family:?} LOD0 应恰好 1 个矩形");
        assert_eq!(r1.len(), 1, "{family:?} LOD1 应恰好 1 个矩形");
        assert_rect_scaled(&r1[0], &r0[0]);
    }

    // 子场景 B：32³ 材质交替盒（每 y 层交替材质 5/6）——LOD0 每侧面按材质
    // 分成多条 1 行高矩形；LOD1 膨胀 + 首非空气统一材质 → 每面 1 个矩形，
    // 总矩形数显著减少（实心大盒矩形收缩断言）。
    let mut model_b = VoxelModel::empty();
    let mut eb = model_b.begin_edit();
    let boxed = Chunk::from_fn(|_x, y, _z| {
        let m = if y % 2 == 0 { 5 } else { 6 };
        sym(1, m)
    })
    .expect("交替材质块");
    eb.set_block(I3::ZERO, boxed).unwrap();
    eb.publish();
    let snapshot_b = model_b.snapshot();

    let lod0_b = build_region_surface(
        &snapshot_b,
        MergeProfile::Profile256,
        I3::ZERO,
        MergeMode::CanonicalGreedy,
    )
    .expect("LOD0 oracle");
    let lod1_b = build_lod1_region_surface(&snapshot_b, MergeProfile::Profile256, I3::ZERO)
        .expect("LOD1 全量构建");
    assert!(
        lod1_b.faces.len() < lod0_b.faces.len(),
        "LOD1 矩形数必须显著少于 LOD0：{} vs {}",
        lod1_b.faces.len(),
        lod0_b.faces.len()
    );
    assert!(lod1_b.templates.is_empty(), "boxify 后模板自然为空");
    // 膨胀填平 + 统一材质后每面恰好 1 个矩形（六轴面）。
    assert_eq!(lod1_b.faces.len(), 6, "LOD1 每面应恰好 1 个矩形");
}

/// 无裂缝超集不变量：混合场景（薄墙/斜坡/孤立体素/小盒）下，∀ 源体素非空
/// ⟹ 其所在 2×2×2 块的 LOD1 体素非空（LOD1 占据 ⊇ LOD0 占据的 2× 缩放
/// 意义，几何上保证 LOD1 不欠面）；LOD1 表面模板为空。
#[test]
fn no_cracks_superset_property() {
    // Profile64 域（64³）混合场景，覆盖多种占据形态。
    let mut model = VoxelModel::empty();
    let mut e = model.begin_edit();
    // 薄墙：x=20，y/z ∈ [8, 39]，1 体素厚整面。
    e.fill(I3::new(20, 8, 8), I3::new(20, 39, 39), sym(1, 3))
        .unwrap();
    // 斜坡（RampUpXPos，shape=2；voxel 半格形态代表）。
    e.set(I3::new(40, 30, 10), sym(2, 4)).unwrap();
    // 孤立体素。
    e.set(I3::new(50, 20, 50), sym(1, 6)).unwrap();
    // 3×3×3 小实心盒。
    e.fill(I3::new(2, 2, 2), I3::new(4, 4, 4), sym(1, 7))
        .unwrap();
    e.publish();
    let snapshot = model.snapshot();

    let lod1 = downsample_model_2x(&snapshot, MergeProfile::Profile64, I3::ZERO);
    // 膨胀安全：遍历全部源体素。
    for x in 0..64i32 {
        for y in 0..64i32 {
            for z in 0..64i32 {
                if !snapshot.symbol_at(I3::new(x, y, z)).is_air() {
                    assert!(
                        !lod1.symbol_at(I3::new(x / 2, y / 2, z / 2)).is_air(),
                        "源体素 ({x},{y},{z}) 占据但 LOD1 对应体素为空（膨胀不变量破坏）"
                    );
                }
            }
        }
    }
    // LOD1 全 boxify：无模板，且全部面为 FullRect。
    let surface = build_lod1_region_surface(&snapshot, MergeProfile::Profile64, I3::ZERO)
        .expect("LOD1 全量构建");
    assert!(surface.templates.is_empty(), "LOD1 全 boxify 模板自然为空");
    assert!(
        surface
            .faces
            .iter()
            .all(|f| matches!(&f.geometry, CpuFaceGeometry::FullRect(_))),
        "LOD1 表面必须全部为 FullRect"
    );
    assert!(!surface.faces.is_empty(), "混合场景 LOD1 必须有面");
}

/// 材质取 2×2×2 内首个非空气体素（遍历顺序 z 最慢、x 最快），形状 boxify。
#[test]
fn material_taken_from_first_occupied() {
    // 场景 1：材质 5 在 (0,0,0)、材质 6 在 (0,0,1) → 首个采样点 (0,0,0)=5。
    let mut model = VoxelModel::empty();
    let mut e = model.begin_edit();
    e.set(I3::new(0, 0, 0), sym(1, 5)).unwrap();
    e.set(I3::new(0, 0, 1), sym(1, 6)).unwrap();
    e.publish();
    let snapshot = model.snapshot();
    let lod1 = downsample_model_2x(&snapshot, MergeProfile::Profile32, I3::ZERO);
    let t = lod1.symbol_at(I3::new(0, 0, 0));
    assert_eq!(t, sym(1, 5), "首个非空气（x 最快遍历）材质应为 5");
    assert_eq!(t.shape(), 1, "占据体素 boxify 为 Full 形状");
    // (0,0,1) 的源邻域 z∈{2,3} 无内容 → 空气。
    assert!(lod1.symbol_at(I3::new(0, 0, 1)).is_air());

    // 场景 2：材质 6 在 (0,0,0)、材质 5 在 (1,0,0) → 仍取 (0,0,0)=6。
    let mut model2 = VoxelModel::empty();
    let mut e2 = model2.begin_edit();
    e2.set(I3::new(0, 0, 0), sym(1, 6)).unwrap();
    e2.set(I3::new(1, 0, 0), sym(1, 5)).unwrap();
    e2.publish();
    let snapshot2 = model2.snapshot();
    let lod1_2 = downsample_model_2x(&snapshot2, MergeProfile::Profile32, I3::ZERO);
    assert_eq!(lod1_2.symbol_at(I3::new(0, 0, 0)), sym(1, 6));
}

/// 空区域 → LOD1 面片为空（faces/templates/key_table 全空）。
#[test]
fn empty_region_yields_empty_surface() {
    let model = VoxelModel::empty();
    let snapshot = model.snapshot();
    for profile in [
        MergeProfile::Profile256,
        MergeProfile::Profile64,
        MergeProfile::Profile32,
    ] {
        let surface =
            build_lod1_region_surface(&snapshot, profile, I3::ZERO).expect("LOD1 全量构建");
        assert!(
            surface.faces.is_empty(),
            "{profile:?} 空区域 faces 必须为空"
        );
        assert!(
            surface.templates.is_empty(),
            "{profile:?} 空区域 templates 必须为空"
        );
        assert!(
            surface.key_table.is_empty(),
            "{profile:?} 空区域键表必须为空"
        );
    }
}

/// 同快照两次独立 LOD1 构建逐字节一致（固定遍历顺序 + oracle 确定性）。
#[test]
fn deterministic_same_snapshot() {
    let mut model = VoxelModel::empty();
    let mut e = model.begin_edit();
    e.fill(I3::new(10, 0, 0), I3::new(10, 63, 63), sym(1, 5))
        .unwrap();
    e.set(I3::new(40, 30, 10), sym(2, 4)).unwrap();
    e.set(I3::new(200, 100, 50), sym(1, 6)).unwrap();
    e.fill(I3::new(128, 128, 128), I3::new(130, 130, 130), sym(1, 7))
        .unwrap();
    e.publish();
    let snapshot = model.snapshot();

    let a =
        build_lod1_region_surface(&snapshot, MergeProfile::Profile256, I3::ZERO).expect("构建 A");
    let b =
        build_lod1_region_surface(&snapshot, MergeProfile::Profile256, I3::ZERO).expect("构建 B");
    // 两条独立全量构建路径：region/target_revision/key_table/faces/templates
    // 全部确定性可复现（key_table 为各自批内 canonical 表，逐字节一致）。
    assert_eq!(a, b, "同快照两次 LOD1 构建必须逐字节一致");
    assert_eq!(a.target_revision, b.target_revision);
}

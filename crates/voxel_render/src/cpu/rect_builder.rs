//! 直接矩形生成：AABB 编辑 → 四态遮挡 → 区域局部矩形与模板（PLAN §7.2 参考骨架）。
//!
//! ## 流程（每 `(merge_region, family, layer)` 平面）
//!
//! 1. [`PlaneReader`] 一次性预取平面切向区块与法线轴 ±1 层 halo 槽位
//!    （[`PlaneReader::prefetch`]，遮挡查询需要法线轴邻居体素）；
//! 2. 空平面检查：主带各区块槽的法线层全空则整平面跳过键矩阵构建；
//! 3. 键矩阵构建：逐格 [`voxel::surface_ir::family::SurfaceFamilyInfo::project`]
//!    映射回体素 → 槽位读取 → 四态遮挡分流：
//!    - `None` 覆盖 + `AxisCoverage::Full` → 完整格面键（[`merge_key`]）；
//!    - `Full` 遮挡 → 跳过（键空）；
//!    - `Partial`/`Complementary` → 互补判定：同区块互补且
//!      [`complementary_can_upgrade`] → 升整格参与合并（仅 +axis 侧发射）；
//!      否则写模板候选（键空）；
//!    - `AxisCoverage::Half` → 模板候选；
//!    - 非轴面（[`voxel::ShapeFaces::non_axis_mask`] ≠ 0）→ 模板候选簇位；
//! 4. 合并：行 RLE 预压缩（同键连续段，合并以段为单位）→ row→start 扫描锚点
//!    → 行扩展 → 列扩展（整行段键相同且未用）→ 标记已用 → [`SurfaceRecord`]。
//!    输出顺序 = `CanonicalGreedy` 锚点发现顺序（row→column 升序），与
//!    [`voxel::surface_ir::merge::merge_plane`] 的逐矩形语义对齐；
//! 5. 批次键表 [`voxel::surface_ir::codec::KeyTable::canonicalize`] 排序去重
//!    分配 ID，重编码所有记录/模板的 `key_id`。
//!
//! 依赖边界：只使用 `voxel` 共享逻辑层 + `rayon`（平面级并行）+ `smallvec`
//! （槽位栈数组），不依赖 wgpu。
//!
//! ## 与 v1 条带管线的关系
//!
//! 本模块是 v2 Phase A 的直接矩形生成器（消费 [`RectBuildTask`]），v1
//! [`crate::cpu::strips`] 条带管线将在 Phase T3 删除；二者共享四态遮挡分流
//! 语义（本模块的 `visit` 分流即 strips.rs 的 `visit_cell` 移植）。斜面族
//! （8 个）**不**构建键矩阵——斜面/角形几何由轴向族平面扫描时的
//! `non_axis_mask` 模板位承载（与 v1 一致）。

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use rayon::prelude::*;
use smallvec::SmallVec;

use voxel::model::{Aabb, I3, I3Ops};
use voxel::shape::{AxisCoverage, FaceOcclusion};
use voxel::surface_ir::codec::{
    KeyTable, MergeKey, MergeKeyId, RecordError, RenderClass, SurfaceRecord,
};
use voxel::surface_ir::family::{SurfaceFamily, SurfaceFamilyInfo};
use voxel::surface_ir::template::{complementary_can_upgrade, TemplateInstance};
use voxel::{
    BLOCK_SIZE, MergeProfile, ModelVersion, Slot, Symbol, ADJACENCY, SHAPE_FACES,
};

use crate::cpu::journal::{is_axial_family, BuildToken, PlaneKey};

/// 存储层每轴区域体素数（256³，journal 投影坐标域；仅用于换算）。
const STORAGE_REGION_VOXELS: i32 = voxel::STORAGE_REGION_BLOCKS_AXIS as i32 * BLOCK_SIZE as i32;

/// 矩形平面键：合并区域 + 族 + 层（区域局部，按 profile 收窄）。
///
/// `Ord` 派生使 `BTreeMap`/`BTreeSet` 迭代顺序确定（与 `HashMap` 迭代顺序
/// 无关——PLAN §5.1 纪律）。
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct RectPlaneKey {
    /// 渲染合并区域（区块坐标按 `profile.region_shift()` 右移；非存储层
    /// `RegionKey` 语义）。用 `[i32; 3]` 以取得 `Ord`（glam 整型向量不实现
    /// `Ord`），需要 `I3` 处用 `I3::from_array` 还原。
    pub merge_region: [i32; 3],
    /// 表面族。
    pub family: SurfaceFamily,
    /// 面层（merge 区域局部，按 [`MergeProfile`] 收窄；轴向族正方向面 =
    /// 体素层 + 1）。
    pub layer: i16,
}

/// 保留矩形（半开区间 `[u0,u1) × [v0,v1)`，平面局部 u/v 坐标）。
///
/// 增量重建时用于把已缓存矩形视为"已覆盖"：合并锚点落在任一保留矩形内即
/// 跳过。当前 [`rebuild_journal`](crate::cpu::rect_cache::CpuRectCache::rebuild_journal)
/// 对受影响平面采用**完整重建**（covered 为空），本类型保留为未来细粒度
/// 增量与测试入口。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PlaneRect {
    /// u 轴半开下界。
    pub u0: u16,
    /// u 轴半开上界。
    pub u1: u16,
    /// v 轴半开下界。
    pub v0: u16,
    /// v 轴半开上界。
    pub v1: u16,
}

/// 矩形构建任务：只读快照 + 区块 + 精确范围（PLAN §7.1 契约）。
#[derive(Clone, Debug)]
pub struct RectBuildTask {
    /// 不可变快照（任务只读，可并行共享）。
    pub snapshot: Arc<ModelVersion>,
    /// 构建令牌。
    pub token: BuildToken,
    /// 运行期合并 profile。
    pub profile: MergeProfile,
    /// 中心区块（存储区块坐标）。
    pub block: I3,
    /// 扩张后的块内局部 AABB（含边界，clamp 到 `[0, 31]`）。
    pub local_aabb: Aabb,
    /// 受影响平面（族 + **存储区域局部**面层，排序去重；由
    /// [`crate::cpu::journal::build_render_dirty_journal`] 投影）。
    pub affected_planes: Vec<PlaneKey>,
    /// 保留矩形（见 [`PlaneRect`]；增量细分用，全量/当前路径传空）。
    pub covered: SmallVec<[PlaneRect; 4]>,
}

/// 单平面产出。
#[derive(Clone, Debug)]
pub struct RectPlaneOutput {
    /// 平面键（merge 区域 + 族 + 层）。
    pub plane: RectPlaneKey,
    /// 完整格面矩形（`key` 为本批次 [`RectBuildBatch::key_table`] 的 ID）。
    pub rects: Vec<SurfaceRecord>,
    /// 模板候选（`key` 同样为本批次键表 ID）。
    pub templates: Vec<TemplateInstance>,
}

/// 单平面内部构建结果（含批次内临时键表，重映射后丢弃）。
#[derive(Clone, Debug)]
struct PlaneBuildResult {
    /// 平面键。
    plane: RectPlaneKey,
    /// 完整格面矩形（`key` = 临时 ID，下标索引 `merge_keys`）。
    rects: Vec<SurfaceRecord>,
    /// 模板候选（`key` = 临时 ID）。
    templates: Vec<TemplateInstance>,
    /// 临时 ID → MergeKey（本平面收集的键）。
    merge_keys: Vec<MergeKey>,
}

/// 矩形构建批次（一次任务的全部产出）。
#[derive(Clone, Debug)]
pub struct RectBuildBatch {
    /// 构建令牌。
    pub token: BuildToken,
    /// 运行期合并 profile。
    pub profile: MergeProfile,
    /// 平面产出（按 `RectPlaneKey` 字典序）。
    pub planes: Vec<RectPlaneOutput>,
    /// 规范合并键表（本批次全部 [`MergeKey`] 排序去重后按下标分配 ID）。
    pub key_table: KeyTable,
}

/// 矩形构建错误。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RectBuildError {
    /// 任务 AABB 越出区块范围（调用方契约破坏）。
    AabbOutOfBlock,
    /// 记录编码失败（坐标越界等；防御分支，正常数据不应触达）。
    RecordEncode(RecordError),
    /// 构建令牌与缓存状态不匹配（拒绝提交，见
    /// [`crate::cpu::rect_cache::CpuRectCache::rebuild_journal`]）。
    TokenMismatch {
        /// 拒绝的 journal 令牌。
        journal: BuildToken,
        /// 缓存已记录的 source_id（`None` = 缓存为空，尚未建立来源）。
        cache_source_id: Option<u64>,
        /// 缓存目标版本。
        cache_target_revision: u64,
    },
}

/// 体素符号 → 合并键（Phase 2：材质 + Opaque；材质属性表 Phase 3+）。
///
/// 与 v1 [`crate::cpu::strips`] 的 `merge_key` 语义对齐：render_class 固定
/// Opaque，其余字段为 0。
#[inline]
fn merge_key(sym: Symbol) -> MergeKey {
    MergeKey {
        material: sym.material(),
        render_class: RenderClass::Opaque,
        family_variant: 0,
        uv_mode: 0,
        uv_flags: 0,
        geometry_flags: 0,
        sample_flags: 0,
    }
}

/// 正方向面（面层 = 体素层 + 1）。
#[inline]
fn is_pos_face(family: SurfaceFamily) -> bool {
    matches!(
        family,
        SurfaceFamily::PosX | SurfaceFamily::PosY | SurfaceFamily::PosZ
    )
}

/// 轴向族 → voxel 面位（`FACE_NEG_X`..`FACE_POS_Z`）。
#[inline]
fn face_bit_for(family: SurfaceFamily) -> u8 {
    use voxel::{FACE_NEG_X, FACE_NEG_Y, FACE_NEG_Z, FACE_POS_X, FACE_POS_Y, FACE_POS_Z};
    match family {
        SurfaceFamily::NegX => FACE_NEG_X,
        SurfaceFamily::PosX => FACE_POS_X,
        SurfaceFamily::NegY => FACE_NEG_Y,
        SurfaceFamily::PosY => FACE_POS_Y,
        SurfaceFamily::NegZ => FACE_NEG_Z,
        SurfaceFamily::PosZ => FACE_POS_Z,
        _ => unreachable!("rect_builder 只处理轴向族"),
    }
}

/// 轴向族 → 法线方向单位增量（区域/实体局部坐标）。
#[inline]
fn normal_dir_for(family: SurfaceFamily) -> I3 {
    match family {
        SurfaceFamily::NegX => I3::new(-1, 0, 0),
        SurfaceFamily::PosX => I3::new(1, 0, 0),
        SurfaceFamily::NegY => I3::new(0, -1, 0),
        SurfaceFamily::PosY => I3::new(0, 1, 0),
        SurfaceFamily::NegZ => I3::new(0, 0, -1),
        SurfaceFamily::PosZ => I3::new(0, 0, 1),
        _ => unreachable!("rect_builder 只处理轴向族"),
    }
}

/// 斜面簇的水平法线归属轴面位（`FACE_NEG_X..FACE_POS_Y`），无归属返回 `None`。
///
/// 方案 B：斜面簇只在其**水平法线分量指向的那个轴面平面**发射一次，消除
/// 「6 个轴面平面各自 OR `non_axis_mask` 导致的同 pos 跨平面重复发射」
/// （共面三角形 z-fight → 满屏沙纹）。归属规则：取簇法线的水平分量
/// （`nx`/`ny`），绝对值大的轴为主轴，符号定正负向，映射到 `FACE_NEG_X/POS_X/
/// NEG_Y/POS_Y`；垂直分量（z）不产生归属——斜坡的顶/底面由各平面半格位
/// 正常处理。水平两分量均 ≈0（纯垂直斜面，本形状系统不存在）时返回 `None`
/// （防御：不发射）。
#[inline]
fn slope_owner_face_bit(nx: f32, ny: f32) -> Option<u8> {
    use voxel::{FACE_NEG_X, FACE_NEG_Y, FACE_POS_X, FACE_POS_Y};
    let (ax, ay) = (nx.abs(), ny.abs());
    const EPS: f32 = 1e-3;
    if ax >= ay && ax > EPS {
        Some(if nx > 0.0 { FACE_POS_X } else { FACE_NEG_X })
    } else if ay > EPS {
        Some(if ny > 0.0 { FACE_POS_Y } else { FACE_NEG_Y })
    } else {
        None
    }
}

/// journal 平面键 → merge profile 平面键（设计决策 5：层坐标换算）。
///
/// - `merge_region = block >> profile.region_shift()`
/// - merge 区域原点（体素）= `merge_region * profile.voxels_axis()`
/// - 存储区域原点（体素）= `block.region() * 256`
/// - merge 区域局部层 = 存储区域局部层 + 存储区域原点[axis] − merge 区域原点[axis]
///
/// 用 `family.valid_layer_in(merge_layer, profile.voxels_axis())` 过滤界外
/// 平面（Profile256 恒等映射走自然相等路径：merge 区域原点 == 存储区域原点）。
pub(crate) fn convert_plane(
    pk: &PlaneKey,
    block: I3,
    profile: MergeProfile,
) -> Option<(RectPlaneKey, i16)> {
    let m = pk.family.mapping();
    let axis = m.normal_axis as usize;
    let voxels_axis = profile.voxels_axis() as i32;
    let region_shift = profile.region_shift() as i32;
    let merge_region = block >> I3::splat(region_shift);
    let merge_origin = merge_region * I3::splat(voxels_axis);
    let storage_origin = block.region() * I3::splat(STORAGE_REGION_VOXELS);
    let merge_layer = pk.layer as i32
        + [storage_origin.x, storage_origin.y, storage_origin.z][axis]
        - [merge_origin.x, merge_origin.y, merge_origin.z][axis];
    if !m.valid_layer_in(merge_layer as i16, profile.voxels_axis() as i16) {
        return None;
    }
    let rk = RectPlaneKey {
        merge_region: merge_region.to_array(),
        family: pk.family,
        layer: merge_layer as i16,
    };
    Some((rk, merge_layer as i16))
}

/// 区块贡献的 14 族面层（存储区域局部，256³ 域；整块投影）。
///
/// 与 [`crate::cpu::journal`] 的 `render_change_for` 整块投影（`whole_block`
/// AABB）同构：轴向族每族 `[0..32]`（正方向面 +1）层，斜面族同范围。
pub(crate) fn block_plane_layers(block: I3, family: SurfaceFamily) -> Vec<i16> {
    let m = family.mapping();
    let n = m.normal_axis as usize;
    let offset = i32::from(is_pos_face(family));
    let block_base = block * BLOCK_SIZE as i32;
    let region_origin = block.region() * I3::splat(STORAGE_REGION_VOXELS);
    let lo = block_base[n] + offset - region_origin[n];
    let hi = block_base[n] + (BLOCK_SIZE as i32 - 1) + offset - region_origin[n];
    let mut out = Vec::new();
    for layer in lo..=hi {
        let layer = layer as i16;
        if family.valid_layer(layer) {
            out.push(layer);
        }
    }
    out
}

/// 区块内某法线层是否有非空格（空平面跳过：`plane_summary`/`row_mask` 路径）。
#[inline]
fn chunk_layer_nonempty(c: &voxel::Chunk, n_axis: usize, local_layer: usize) -> bool {
    match n_axis {
        0 => {
            // 法线 X：遍历 y,z 查行掩码的 x 位。
            for z in 0..BLOCK_SIZE {
                for y in 0..BLOCK_SIZE {
                    if c.row_mask_xy(y, z) & (1 << local_layer) != 0 {
                        return true;
                    }
                }
            }
            false
        }
        1 => {
            // 法线 Y：该 y 层存在非空行。
            for z in 0..BLOCK_SIZE {
                if c.row_mask_xy(local_layer, z) != 0 {
                    return true;
                }
            }
            false
        }
        2 => c.plane_nonempty(local_layer),
        _ => unreachable!("轴越界"),
    }
}

/// 槽位在指定法线层是否有非空格。
#[inline]
fn slot_layer_nonempty(slot: &Slot, n_axis: usize, local_layer: usize) -> bool {
    match slot {
        Slot::Empty => false,
        Slot::Uniform(_) => true,
        Slot::Chunk(c) => chunk_layer_nonempty(c, n_axis, local_layer),
    }
}

/// 平面读取器（PLAN §7.1 契约）：按 `(family, layer)` 一次性预取平面切向
/// 区块与法线轴 ±1 层 halo 槽位，区域局部坐标读取。
///
/// 槽位按**法线层带**组织：主带（体素层 `voxel_layer`）的 `blocks_axis²`
/// 切向区块 + 法线轴相邻带（`voxel_layer ± 1` 跨区块带时）。法线轴邻居
/// 可能位于**相邻 merge 区域**（区域边界遮挡查询），`block_slot` 按世界
/// 区块坐标查槽与 merge 区域边界无关，天然覆盖。
pub struct PlaneReader<'a> {
    profile: MergeProfile,
    /// 法线轴。
    n_axis: usize,
    /// 平面内 u 轴。
    u_axis: usize,
    /// 平面内 v 轴。
    v_axis: usize,
    /// merge 区域体素原点（世界坐标）。
    region_origin: I3,
    /// 每轴切向区块数（= `blocks_axis`）。
    blocks_axis: i32,
    /// 主带法线体素层（merge 区域局部）。
    voxel_layer: i32,
    /// 槽位数组（按带组织；索引 = 带基址 + u 局部 * blocks_axis + v 局部）。
    slots: SmallVec<[Option<&'a Slot>; 81]>,
    /// 带 → 数组基址（rel = 世界法线区块 − 主带区块 + 1；0=下带 1=主带 2=上带）。
    band_base: [Option<usize>; 3],
    /// 主带法线层世界区块坐标。
    n_main: i32,
    /// 平面是否全空（主带各区块槽的法线层全空）。
    empty: bool,
}

impl<'a> PlaneReader<'a> {
    /// 一次性预取（见类型文档）。
    pub fn prefetch(
        snapshot: &'a ModelVersion,
        profile: MergeProfile,
        merge_region: I3,
        family: SurfaceFamily,
        layer: i16,
    ) -> Self {
        let m = family.mapping();
        let n_axis = m.normal_axis as usize;
        let u_axis = m.u_axis as usize;
        let v_axis = m.v_axis as usize;
        let blocks_axis = profile.blocks_axis() as i32;
        let voxels_axis = profile.voxels_axis() as i32;
        let region_origin = merge_region * I3::splat(voxels_axis);
        let voxel_layer = layer as i32 - i32::from(is_pos_face(family));
        let n_main = (region_origin[n_axis] + voxel_layer) >> voxel::BLOCK_SHIFT;
        // 注意：`tangent_origin` 按下标 0/1/2 对应 X/Y/Z 轴逐轴存放（数组
        // 下标 = 坐标轴），后续访问一律 `tangent_origin[某轴]`。不得按
        // `(u_axis, v_axis, n_axis)` 顺序写入——那会轴置换：对非零原点在
        // 非切向轴的 merge 区域（如 Profile32 区域 [1,0,0] 的 X 法线族）
        // 把区块基址错到相邻存储区块，主带读错槽导致平面误判为空。
        let tangent_origin = [
            region_origin[0] >> voxel::BLOCK_SHIFT,
            region_origin[1] >> voxel::BLOCK_SHIFT,
            region_origin[2] >> voxel::BLOCK_SHIFT,
        ];
        // 法线轴 halo 带：voxel_layer ± 1 跨区块带时才需要填充。
        let need_lower =
            ((region_origin[n_axis] + voxel_layer - 1) >> voxel::BLOCK_SHIFT) == n_main - 1;
        let need_upper =
            ((region_origin[n_axis] + voxel_layer + 1) >> voxel::BLOCK_SHIFT) == n_main + 1;
        let mut slots: SmallVec<[Option<&'a Slot>; 81]> = SmallVec::new();
        let mut band_base = [None; 3];
        let mut empty = true;
        // 填充顺序固定（主带 → 下带 → 上带），保证槽位索引确定。
        for (rel, need) in [(1usize, true), (0, need_lower), (2, need_upper)] {
            if !need {
                continue;
            }
            band_base[rel] = Some(slots.len());
            let bn = n_main + rel as i32 - 1;
            for bu in 0..blocks_axis {
                for bv in 0..blocks_axis {
                    let mut b = [0i32; 3];
                    b[u_axis] = tangent_origin[u_axis] + bu;
                    b[v_axis] = tangent_origin[v_axis] + bv;
                    b[n_axis] = bn;
                    let slot = snapshot.block_slot(I3::from_array(b));
                    if rel == 1
                        && let Some(s) = slot
                    {
                        let local_layer =
                            (region_origin[n_axis] + voxel_layer) & (BLOCK_SIZE as i32 - 1);
                        if slot_layer_nonempty(s, n_axis, local_layer as usize) {
                            empty = false;
                        }
                    }
                    slots.push(slot);
                }
            }
        }
        Self {
            profile,
            n_axis,
            u_axis,
            v_axis,
            region_origin,
            blocks_axis,
            voxel_layer,
            slots,
            band_base,
            n_main,
            empty,
        }
    }

    /// 平面是否全空（可跳过键矩阵构建）。
    #[inline]
    pub fn is_empty_plane(&self) -> bool {
        self.empty
    }

    /// 主带法线体素层（merge 区域局部）。
    #[inline]
    pub fn voxel_layer(&self) -> i32 {
        self.voxel_layer
    }

    /// 读取区域局部坐标 `(u, v, n_layer)` 处的符号。
    ///
    /// `n_layer` 允许越出 `[0, voxels_axis)`（法线轴 halo：区域边界遮挡查询
    /// 需要读相邻 merge 区域的一格体素；越出 `voxel_layer ± 1` 防御返回空气）。
    pub fn read(&self, u: u16, v: u16, n_layer: i32) -> Symbol {
        let axis = self.profile.voxels_axis() as i32;
        if u as i32 >= axis || v as i32 >= axis {
            return Symbol::AIR;
        }
        // 防御：只允许法线轴 halo 一格。
        if n_layer < self.voxel_layer - 1 || n_layer > self.voxel_layer + 1 {
            return Symbol::AIR;
        }
        let mut coord = [0i32; 3];
        coord[self.u_axis] = self.region_origin[self.u_axis] + u as i32;
        coord[self.v_axis] = self.region_origin[self.v_axis] + v as i32;
        coord[self.n_axis] = self.region_origin[self.n_axis] + n_layer;
        let world = I3::from_array(coord);
        let block = world.block();
        let rel = block[self.n_axis] - self.n_main + 1;
        if !(0..=2).contains(&rel) {
            return Symbol::AIR;
        }
        let base = match self.band_base[rel as usize] {
            Some(b) => b,
            None => return Symbol::AIR,
        };
        let bu = block[self.u_axis] - (self.region_origin[self.u_axis] >> voxel::BLOCK_SHIFT);
        let bv = block[self.v_axis] - (self.region_origin[self.v_axis] >> voxel::BLOCK_SHIFT);
        if bu < 0 || bu >= self.blocks_axis || bv < 0 || bv >= self.blocks_axis {
            return Symbol::AIR;
        }
        let idx = base + bu as usize * self.blocks_axis as usize + bv as usize;
        let slot = self.slots[idx];
        let local = world.in_block();
        match slot {
            None | Some(Slot::Empty) => Symbol::AIR,
            Some(Slot::Uniform(s)) => *s,
            Some(Slot::Chunk(c)) => {
                c.symbol(local.x as usize, local.y as usize, local.z as usize)
            }
        }
    }

    /// 整行符号切片 + 左右端点（`u ∈ [-1, voxels_axis]`，两端点为区域外
    /// 空气；`out.len() == voxels_axis + 2`）。
    ///
    /// 当前键矩阵构建走逐格 [`PlaneReader::read`]；本方法保留为行级稀疏
    /// 扫描契约（u 轴 == X 时可换 `Chunk::row` 切片路径，Phase B 优化）。
    pub fn read_row_with_halo(&self, v: u16, n_layer: i32) -> SmallVec<[u16; 258]> {
        let axis = self.profile.voxels_axis();
        let mut out = SmallVec::with_capacity(axis as usize + 2);
        for u in -1i32..=axis as i32 {
            let sym = if u < 0 || u >= axis as i32 {
                Symbol::AIR
            } else {
                self.read(u as u16, v, n_layer)
            };
            out.push(sym.0);
        }
        out
    }
}

/// 模板候选（键矩阵扫描期收集；key 为批次内临时 MergeKey）。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct TemplateCell {
    /// 体素位置（merge 区域局部 `[u16; 3]`）。
    position: [u16; 3],
    /// 形状号（`template_id` 直用形状号）。
    shape: u8,
    /// 可见面掩码（位 0..=5 轴面半格位，位 6.. 非轴面簇位）。
    mask: u16,
    /// 合并键（批次内临时）。
    key: MergeKey,
}

/// 单平面键矩阵扫描（四态遮挡分流，v1 `visit_cell` 语义移植）。
///
/// 返回：`(键矩阵, 模板候选, 本平面 MergeKey 集)`。键矩阵行主序
/// `voxels_axis²`，`None` = 无面/隐藏。模板候选按体素位置字典序稳定。
#[allow(clippy::too_many_arguments)]
fn scan_plane_keys(
    reader: &PlaneReader,
    family: SurfaceFamily,
    layer: i16,
    axis: usize,
    axis_idx: usize,
    is_pos: bool,
) -> (Vec<Option<MergeKey>>, Vec<TemplateCell>, BTreeSet<MergeKey>) {
    let n = axis;
    let mut keys = vec![None; n * n];
    let mut key_set = BTreeSet::new();
    let mut template_map: BTreeMap<[u16; 3], TemplateCell> = BTreeMap::new();
    let normal = normal_dir_for(family);
    let voxel_layer = layer as i32 - i32::from(is_pos);
    let n_axis = reader.n_axis;
    let u_axis = reader.u_axis;
    let v_axis = reader.v_axis;
    for v in 0..n as u16 {
        for u in 0..n as u16 {
            let c = reader.read(u, v, voxel_layer);
            if c.is_air() {
                continue;
            }
            let faces = &SHAPE_FACES[c.shape() as usize];
            let coverage = AxisCoverage::from_area(faces.axis_face_area(axis_idx));
            let mut mask = 0u16;
            let mut cell_key: Option<MergeKey> = None;
            if coverage != AxisCoverage::None {
                let key = merge_key(c);
                key_set.insert(key);
                let n_sym = reader.read(u, v, voxel_layer + normal[n_axis]);
                let occ = if is_pos {
                    ADJACENCY.occlusion_four_state(c.shape(), n_sym.shape(), n_axis)
                } else {
                    ADJACENCY.occlusion_four_state_neg(c.shape(), n_sym.shape(), n_axis)
                };
                match (coverage, occ) {
                    // 完全遮挡 → 隐藏。
                    (_, FaceOcclusion::Full) => {}
                    // 完整格面完全可见 / 部分遮挡（过渡近似）→ 完整格面键。
                    (AxisCoverage::Full, FaceOcclusion::None)
                    | (AxisCoverage::Full, FaceOcclusion::Partial) => {
                        keys[v as usize * n + u as usize] = Some(key);
                    }
                    // 半格面完全可见 / 部分遮挡 → 模板（轴面半格位）。
                    (AxisCoverage::Half, FaceOcclusion::None)
                    | (AxisCoverage::Half, FaceOcclusion::Partial) => {
                        mask |= 1u16 << axis_idx;
                        cell_key = Some(key);
                    }
                    // 互补半格：可升 + 同区块 → +axis 侧发射完整格面；否则各发模板。
                    (_, FaceOcclusion::Complementary) => {
                        let n_key = merge_key(n_sym);
                        let occ_neighbor = if is_pos {
                            ADJACENCY
                                .occlusion_four_state_neg(n_sym.shape(), c.shape(), n_axis)
                        } else {
                            ADJACENCY.occlusion_four_state(n_sym.shape(), c.shape(), n_axis)
                        };
                        let can = complementary_can_upgrade(occ, occ_neighbor, key, n_key);
                        let same_block = same_storage_block(reader, voxel_layer, normal[n_axis]);
                        if can && same_block {
                            if is_pos {
                                keys[v as usize * n + u as usize] = Some(key);
                            }
                            // -axis 侧由 +axis 侧覆盖，跳过。
                        } else {
                            mask |= 1u16 << axis_idx;
                            cell_key = Some(key);
                        }
                    }
                    (AxisCoverage::None, _) => {}
                }
            }
            // 非轴面（斜面/角形）模板簇位：方案 B —— 逐簇按其水平法线归属，
            // 只在归属轴面平面发射该簇（其余平面不 OR），消除同 pos 跨平面
            // 重复发射导致的共面 z-fight。当前平面的轴面位 == 簇归属位时才
            // OR 该簇的 mask_bit。
            let current_face_bit = face_bit_for(family);
            for surf in &faces.non_axis {
                if slope_owner_face_bit(surf.normal.x, surf.normal.y) == Some(current_face_bit) {
                    mask |= surf.mask_bit;
                    cell_key.get_or_insert_with(|| merge_key(c));
                }
            }
            if mask != 0 {
                let mut pos = [0u16; 3];
                pos[n_axis] = voxel_layer as u16;
                pos[u_axis] = u;
                pos[v_axis] = v;
                let shape = c.shape();
                template_map
                    .entry(pos)
                    .or_insert_with(|| TemplateCell {
                        position: pos,
                        shape,
                        mask: 0,
                        key: cell_key.unwrap(),
                    })
                    .mask |= mask;
            }
        }
    }
    let templates = template_map.into_values().collect();
    (keys, templates, key_set)
}

/// 中心体素与法线轴邻居是否在同一存储区块（互补升整格的区块级判定）。
///
/// v1 条带以区块为最小单位，互补升整格只在同区块内进行（跨区块互补保留
/// 为模板）；v2 矩形虽可跨区块表达，但本任务保持 v1 语义（测试锁定：
/// "互补同区块升整格、跨区块互补不升"）。
#[inline]
fn same_storage_block(reader: &PlaneReader, voxel_layer: i32, normal_dir: i32) -> bool {
    let world = reader.region_origin[reader.n_axis] + voxel_layer;
    let world1 = world + normal_dir;
    (world >> voxel::BLOCK_SHIFT) == (world1 >> voxel::BLOCK_SHIFT)
}

/// 行 RLE 段（同键极大连续段；空键不产生段）。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Seg {
    /// u 轴半开下界。
    start: usize,
    /// u 轴半开上界。
    end: usize,
    /// 段键（批次内临时 `MergeKeyId.0`）。
    key: u16,
}

/// 行 RLE 预压缩（设计决策 3：合并以段为单位）。
fn build_segments(keys: &[MergeKeyId], n: usize) -> Vec<Vec<Seg>> {
    let mut segments = Vec::with_capacity(n);
    for row in 0..n {
        let mut segs = Vec::new();
        let mut col = 0usize;
        while col < n {
            let key = keys[row * n + col];
            if key == MergeKeyId::EMPTY {
                col += 1;
                continue;
            }
            let start = col;
            while col < n && keys[row * n + col] == key {
                col += 1;
            }
            segs.push(Seg {
                start,
                end: col,
                key: key.0,
            });
        }
        segments.push(segs);
    }
    segments
}

/// 二维贪婪合并（`CanonicalGreedy` 语义，PLAN §8.2）。
///
/// 锚点 = 每行首个未覆盖且非空格的格（row→column 升序）；先向 u 方向求
/// 最大宽度（同键连续段 ∩ 未覆盖跨度），固定宽度后向 v 方向求最大高度；
/// 输出顺序 = 锚点发现顺序。行 RLE 段用于跳空/跳已覆盖段，**不改变**与
/// 逐格参照（`voxel::surface_ir::merge::merge_plane`）的矩形选择语义。
fn merge_greedy(
    n: usize,
    keys: &[MergeKeyId],
    family: SurfaceFamily,
    layer: i16,
    covered: &[PlaneRect],
) -> Vec<SurfaceRecord> {
    // 覆盖位图（逐格；保留矩形预置）。
    let mut cov = vec![false; n * n];
    for r in covered {
        let (u0, u1) = (r.u0 as usize, r.u1 as usize);
        let (v0, v1) = (r.v0 as usize, r.v1 as usize);
        for v in v0..v1.min(n) {
            for u in u0..u1.min(n) {
                cov[v * n + u] = true;
            }
        }
    }
    let segments = build_segments(keys, n);
    let mut records = Vec::new();
    for row in 0..n {
        for seg in &segments[row] {
            let mut column = seg.start;
            while column < seg.end {
                if cov[row * n + column] {
                    column += 1;
                    continue;
                }
                let key = seg.key;
                // 行扩展：同键连续段内未覆盖跨度（段内 key 唯一，宽度受段尾
                // 与 covered 双约束——与逐格 `min(free_span, same_key_span)` 一致）。
                let mut width = 1;
                while column + width < seg.end && !cov[row * n + column + width] {
                    width += 1;
                }
                // 列扩展：下一行 `[column, column+width)` 内全同键且未覆盖。
                let mut height = 1;
                while row + height < n {
                    let mut ok = true;
                    for c in column..column + width {
                        let idx = (row + height) * n + c;
                        if cov[idx] || keys[idx] != MergeKeyId(key) {
                            ok = false;
                            break;
                        }
                    }
                    if !ok {
                        break;
                    }
                    height += 1;
                }
                // 标记已用。
                for v in row..row + height {
                    for u in column..column + width {
                        cov[v * n + u] = true;
                    }
                }
                records.push(SurfaceRecord {
                    family,
                    layer,
                    row: row as u16,
                    start: column as u16,
                    width: width as u16,
                    height: height as u16,
                    key: MergeKeyId(key),
                });
                column += width;
            }
        }
    }
    records
}

/// 单平面构建（prefetch → 空平面检查 → 键矩阵 → 贪婪合并）。
fn build_one_plane(
    snapshot: &Arc<ModelVersion>,
    profile: MergeProfile,
    plane: RectPlaneKey,
    merge_layer: i16,
    covered: &[PlaneRect],
) -> Result<PlaneBuildResult, RectBuildError> {
    let reader = PlaneReader::prefetch(
        snapshot,
        profile,
        I3::from_array(plane.merge_region),
        plane.family,
        merge_layer,
    );
    if reader.is_empty_plane() {
        return Ok(PlaneBuildResult {
            plane,
            rects: Vec::new(),
            templates: Vec::new(),
            merge_keys: Vec::new(),
        });
    }
    let family = plane.family;
    let axis = profile.voxels_axis() as usize;
    let axis_idx = face_bit_for(family).trailing_zeros() as usize;
    let is_pos = is_pos_face(family);
    let (keys, templates, _key_set) = scan_plane_keys(
        &reader,
        family,
        merge_layer,
        axis,
        axis_idx,
        is_pos,
    );
    // MergeKey 矩阵 → 批次临时 ID 矩阵（HashMap 仅用于临时相等性查找，最终
    // ID 由 KeyTable::canonicalize 决定——见 build_rects）。
    let mut temp_ids: HashMap<MergeKey, u16> = HashMap::new();
    let mut merge_keys: Vec<MergeKey> = Vec::new();
    let mut id_of = |key: MergeKey| -> u16 {
        if let Some(&id) = temp_ids.get(&key) {
            return id;
        }
        let id = merge_keys.len() as u16;
        merge_keys.push(key);
        temp_ids.insert(key, id);
        id
    };
    let mut key_matrix = vec![MergeKeyId::EMPTY; axis * axis];
    for (i, k) in keys.into_iter().enumerate() {
        if let Some(k) = k {
            key_matrix[i] = MergeKeyId(id_of(k));
        }
    }
    let records = merge_greedy(axis, &key_matrix, family, merge_layer, covered);
    // 模板（临时键 → 输出时重映射）。
    let mut template_insts: Vec<(TemplateInstance, MergeKey)> = templates
        .into_iter()
        .map(|tc| {
            let t = TemplateInstance {
                template_id: tc.shape as u16,
                shape: tc.shape,
                visible_face_mask: tc.mask,
                position: tc.position,
                key: MergeKeyId(id_of(tc.key)),
                flags: 0,
            };
            (t, tc.key)
        })
        .collect();
    template_insts.sort_unstable_by_key(|(t, _)| t.sort_key());
    let mut result = PlaneBuildResult {
        plane,
        rects: records,
        templates: Vec::with_capacity(template_insts.len()),
        merge_keys,
    };
    for (t, _) in template_insts {
        result.templates.push(t);
    }
    // 编码校验（width/height/坐标在 profile 域内；防御分支）。
    for rec in &result.rects {
        rec.encode(profile).map_err(RectBuildError::RecordEncode)?;
    }
    Ok(result)
}

/// 从任务构建矩形批次（PLAN §7.1 推荐接口）。
///
/// - 同一快照 + 同一任务重复调用得到逐字节相同的矩形与模板序列（平面级
///   `par_iter` 保持输入顺序，键表 `KeyTable::canonicalize` 确定，禁止
///   `HashMap` 迭代顺序参与输出）。
/// - 斜面族平面被 [`crate::cpu::journal::is_axial_family`] 过滤：斜面/角形
///   几何由轴向族扫描的模板位承载，不产出独立斜面平面。
pub fn build_rects(task: RectBuildTask) -> Result<RectBuildBatch, RectBuildError> {
    if task.local_aabb.is_empty() {
        return Err(RectBuildError::AabbOutOfBlock);
    }
    // 换算 affected_planes（存储区域局部）→ (merge_region, family, layer)。
    let mut planes: BTreeMap<RectPlaneKey, i16> = BTreeMap::new();
    for pk in &task.affected_planes {
        if let Some((rk, ml)) = convert_plane(pk, task.block, task.profile) {
            planes.insert(rk, ml);
        }
    }
    // 平面级并行（par_iter 保持 BTreeMap 迭代顺序 = RectPlaneKey 字典序）。
    let plane_list: Vec<(RectPlaneKey, i16)> = planes
        .into_iter()
        .filter(|(rk, _)| is_axial_family(rk.family))
        .collect();
    let outputs: Vec<PlaneBuildResult> = plane_list
        .par_iter()
        .map(|&(rk, ml)| build_one_plane(&task.snapshot, task.profile, rk, ml, &task.covered))
        .collect::<Result<Vec<_>, RectBuildError>>()?;
    // 收集本批次全部 MergeKey → 规范键表（排序去重 → 按下标分配 ID）。
    let mut all_keys: Vec<MergeKey> = Vec::new();
    for o in &outputs {
        all_keys.extend(o.merge_keys.iter().copied());
    }
    let key_table = KeyTable::canonicalize(all_keys);
    // 重编码：临时 ID → 批次规范 ID。
    let mut planes_out = Vec::with_capacity(outputs.len());
    for mut o in outputs {
        for rec in &mut o.rects {
            let mk = o.merge_keys[rec.key.0 as usize];
            rec.key = key_table
                .id(mk)
                .expect("本批次键必在规范表内");
        }
        for t in &mut o.templates {
            let mk = o.merge_keys[t.key.0 as usize];
            t.key = key_table
                .id(mk)
                .expect("本批次键必在规范表内");
        }
        planes_out.push(RectPlaneOutput {
            plane: o.plane,
            rects: o.rects,
            templates: o.templates,
        });
    }
    Ok(RectBuildBatch {
        token: task.token,
        profile: task.profile,
        planes: planes_out,
        key_table,
    })
}

#[cfg(test)]
mod tests;

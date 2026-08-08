//! 区块独立条带生成：不可变快照 -> 区块条带 / 模板（PLAN §7）。
//!
//! ## 任务边界（PLAN §7.1）
//!
//! [`StripeTask`] 只持有不可变快照（`Arc<ModelVersion>`）+ 区块 + 精确范围，
//! 不接触 `&mut VoxelModel`。任务可并行（rayon `par_iter`）。
//!
//! ## 面分类顺序（PLAN §7.2）
//!
//! 1. 从 `Slot`/符号判断空气；`Chunk` 走掩码层稀疏扫描（u 轴 == X 的行按
//!    行掩码跳空 + 64B 行切片，其余轴面逐列块内读；中心/邻居槽位按 plane
//!    各预取一次，无逐列模型级查找）。
//! 2. 从 [`SHAPE_FACES`] 读取轴面覆盖（完整格面 / 半格 / 无覆盖）。
//! 3. 从中心区块读取邻接体素的形状；邻居跨块时只读一格边界光晕
//!    （[`ModelVersion::symbol_at`] 天然满足）。
//! 4. 使用有方向的覆盖查询：正向面用
//!    [`voxel::ShapeAdjacency::occlusion_four_state`]，负向面用
//!    [`voxel::ShapeAdjacency::occlusion_four_state_neg`]。
//! 5. 完整格面写入对应族的扫描线键；半格面写入模板候选；互补半格只有在
//!    覆盖、材质、采样和几何标志全部匹配时才能升整格。
//! 6. 运行长度编码，仅把相同 `MergeKey` 的连续完整面压成一维极大段。
//!
//! ## 发射矩阵（Phase 2 过渡口径，PLAN 允许"先实现轴向面和 RunMerge"）
//!
//! | 覆盖 | 遮挡 | 发射 |
//! |---|---|---|
//! | Full | None / Partial | 轴向族条带完整记录（Partial 过渡近似，Phase 3 裁剪） |
//! | Full / Half | Full | 隐藏 |
//! | Half | None / Partial | 模板（轴面半格位） |
//! | Half | Complementary（可升 + 同区块） | +axis 侧条带完整记录 / -axis 侧跳过 |
//! | Half | Complementary（不可升 / 跨区块） | 模板（轴面半格位） |
//! | 非轴面（斜面/角形） | — | 模板（非轴面位，Phase 2 孤立可见过渡） |
//!
//! 记录坐标为**区域局部**（`row` = 区域局部 v、`start` = 区域局部 u），
//! RLE 在**区块 32 列内**一维合并——区块边界不成为条带之外的二维合并边界
//! （相邻区块记录首尾相接，Phase 3 平面展开无缝合并）。
//!
//! ## 模板位约定（Phase 2）
//!
//! `visible_face_mask`：位 0..=5 = 6 个轴面半格可见位；位 6.. = 非轴面簇
//! （[`voxel::ShapeFaces::non_axis`] 掩码）。`template_id` v1 简化 = 形状号。

use std::collections::BTreeMap;
use std::sync::Arc;

use voxel::model::{Aabb, I3, I3Ops, RegionKey};
use voxel::shape::AxisCoverage;
use voxel::surface_ir::codec::{
    KeyTable, MergeKey, RecordError, RecordWords, RenderClass, SurfaceRecord,
};
use voxel::surface_ir::family::{SurfaceFamily, SurfaceFamilyInfo};
use voxel::surface_ir::template::TemplateInstance;
use voxel::{
    ModelVersion, SHAPE_FACES, Symbol, ADJACENCY,
};

use crate::cpu::journal::{is_axial_family, PlaneKey, AXIAL_FAMILIES};

/// 当前区域 profile 的每轴体素数（记录半开区间上界；与 journal 共享定义）。
pub use crate::cpu::journal::REGION_VOXELS;

/// CPU 条带构建错误。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CpuBuildError {
    /// 记录编码失败（坐标越界等；防御分支，正常数据不应触达）。
    RecordEncode(RecordError),
    /// 任务 AABB 越出区块范围（调用方契约破坏）。
    AabbOutOfBlock,
}

/// 条带来源元数据（PLAN §5.3）。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct StripeSource {
    /// 来源区块（记录坐标为区域局部，但来源划分按区块）。
    pub owner_block: I3,
    /// 该区块最后一次变化对应的模型版本号。
    pub block_revision: u64,
    /// 构建依赖版本（上次已构建版本）。
    pub dependency_revision: u64,
    /// 来源区域（存储层 `RegionKey`）。
    pub region: RegionKey,
    /// 来源纪元（构建批次标识）。
    pub source_epoch: u64,
}

/// 一条扫描线的条带（RLE 段；`records` 为空 = 该行无面）。
#[derive(Clone, Debug)]
pub struct StripeLine {
    /// 来源。
    pub source: StripeSource,
    /// 表面族（Phase 2：轴向族）。
    pub family: SurfaceFamily,
    /// 面层（区域局部）。
    pub layer: i16,
    /// 行坐标（区域局部 v 轴）。
    pub row: u16,
    /// RLE 记录（`RecordWords` 编码；空 = 无面）。
    pub records: Vec<RecordWords>,
}

/// 区块条带批次（一次任务的全部产出）。
#[derive(Clone, Debug)]
pub struct StripeBatch {
    /// 来源。
    pub source: StripeSource,
    /// 扫描线（按 `family -> layer -> row` 规范序；含空行，供缓存销行）。
    pub lines: Vec<StripeLine>,
    /// 模板实例（区域局部位置）。
    pub templates: Vec<TemplateInstance>,
    /// 规范合并键表。
    pub key_table: KeyTable,
    /// 模板重建范围（块内体素 AABB；缓存侧删除该范围内旧模板）。
    pub template_scope: Aabb,
}

/// 条带任务：只读快照 + 区块 + 精确范围（PLAN §7.1）。
#[derive(Clone, Debug)]
pub struct StripeTask {
    /// 不可变快照（任务只读，可并行共享）。
    pub snapshot: Arc<ModelVersion>,
    /// 构建令牌。
    pub token: crate::cpu::journal::BuildToken,
    /// 中心区块。
    pub block: I3,
    /// 扩张后的块内局部 AABB（含边界，clamp 到 `[0, 31]`）。
    pub local_aabb: Aabb,
    /// 受影响平面（族 + 面层，区域局部；排序去重）。
    pub affected_planes: Vec<PlaneKey>,
}

/// 从任务构建区块条带（PLAN §7.1 推荐接口）。
///
/// 同一快照 + 同一任务重复调用得到逐字节相同的条带与模板序列（确定性；
/// 桶用 `BTreeMap`，排序固定，禁止 `HashMap` 迭代顺序参与输出）。
pub fn build_stripes(task: StripeTask) -> Result<StripeBatch, CpuBuildError> {
    if task.local_aabb.is_empty() {
        return Err(CpuBuildError::AabbOutOfBlock);
    }
    let snapshot = &task.snapshot;
    let source = StripeSource {
        owner_block: task.block,
        block_revision: task.token.target_revision,
        dependency_revision: task.token.dependency_revision,
        region: RegionKey::encode(task.block.region()),
        source_epoch: task.token.build_epoch,
    };
    // IR 坐标为**区域局部**（PLAN §4.2/§5.2）：区域原点 = 实体局部 - 区域起点。
    let region_origin = task.block.region() * REGION_VOXELS;
    let bin = task.block.in_region();
    // 行桶：key = (family, layer, row) → 每列 `Option<MergeKey>`（None = 无面）。
    let mut buckets: BTreeMap<(SurfaceFamily, i16, u16), [Option<MergeKey>; voxel::BLOCK_SIZE]> =
        BTreeMap::new();
    // 模板收集：体素（区域局部 xyz）→ (掩码, MergeKey)；同体素多面合并。
    // 键用元组（I3 无 Ord），输出前按 (x, y, z) 字典序稳定排序。
    let mut template_cells: BTreeMap<(i32, i32, i32), (u16, MergeKey)> = BTreeMap::new();

    for plane in &task.affected_planes {
        let (family, layer) = (plane.family, plane.layer);
        // 斜面/角形几何由模板池承载；其 PlaneKey 仍在 RenderDirtyJournal 中，
        // 以便 Phase 3 之后的区域平面任务消费。本阶段不允许把斜面伪装为
        // 轴向完整格条带。
        if !is_axial_family(family) {
            continue;
        }
        let m = family.mapping();
        let n = m.normal_axis as usize;
        let u_axis = m.u_axis as usize;
        let v_axis = m.v_axis as usize;
        // 面层（区域局部）→ 区域局部体素层（正方向面 = 体素层 + 1）。
        let voxel_layer = layer as i32 - i32::from(is_pos_face(family));
        // 只处理本区块的层（plane 的层可能来自扩张后投影、覆盖邻居区块层）。
        let bin_n = [bin.x, bin.y, bin.z][n] * voxel::BLOCK_SIZE as i32;
        if !(bin_n..=bin_n + voxel::BLOCK_SIZE as i32 - 1).contains(&voxel_layer) {
            continue;
        }
        // 行范围（区域局部 v）＝ 任务 AABB（块内局部）映射到区域局部。
        let bin_v = [bin.x, bin.y, bin.z][v_axis] * voxel::BLOCK_SIZE as i32;
        let row_lo = bin_v + task.local_aabb.min[v_axis];
        let row_hi = bin_v + task.local_aabb.max[v_axis];
        if row_lo > row_hi {
            continue;
        }
        // 列基（区域局部 u）。
        let bin_u = [bin.x, bin.y, bin.z][u_axis] * voxel::BLOCK_SIZE as i32;
        let face_bit = face_bit_for(family);
        let axis_idx = face_bit.trailing_zeros() as usize;
        let normal_dir = normal_dir_for(family);
        let is_pos = is_pos_face(family);

        // 块内法线坐标（本 plane 固定）。
        let local_n = (voxel_layer - bin_n) as usize;
        // 邻居格相对中心块的块内法线坐标（越界 = 跨块到邻居槽）。
        let local_n1 = local_n as i32 + normal_dir[n];
        // 邻居格是否仍在中心块内（互补升整格的同区块判定）。
        let same_block = (0..voxel::BLOCK_SIZE as i32).contains(&local_n1);
        // 邻居格在其所在块内的法线坐标：同块时 = local_n1（已在 0..32）；
        // 跨块时 -1 → 31（负向族）或 32 → 0（正向族）。
        let neighbor_n = if same_block {
            local_n1 as usize
        } else if normal_dir[n] < 0 {
            voxel::BLOCK_SIZE - 1
        } else {
            0
        };

        // ---- 每 plane 一次槽位预取（替代逐列模型级 symbol_at）----
        let center: CenterSlotRef<'_> = match snapshot.block_slot(task.block) {
            None | Some(voxel::Slot::Empty) => CenterSlotRef::Empty,
            Some(voxel::Slot::Uniform(s)) => CenterSlotRef::Uniform(*s),
            Some(voxel::Slot::Chunk(c)) => CenterSlotRef::Chunk(c.as_ref()),
        };
        let neighbor: NeighborSlotRef<'_> = match snapshot.block_slot(task.block + normal_dir) {
            None | Some(voxel::Slot::Empty) => NeighborSlotRef::Empty,
            Some(voxel::Slot::Uniform(s)) => NeighborSlotRef::Uniform(*s),
            Some(voxel::Slot::Chunk(c)) => NeighborSlotRef::Chunk(c.as_ref()),
        };
        // u 轴 == X 时位 i = 列 i 非空：行掩码跳空 + 行切片直接可用。
        let use_row_slices = u_axis == 0;

        for row in row_lo..=row_hi {
            let mut cells = [None; voxel::BLOCK_SIZE];
            let local_v = (row - bin_v) as usize;

            // 行级邻居符号源（法线方向整行同源：同块读中心块，跨块读邻居槽）。
            let n_src = if same_block {
                match &center {
                    CenterSlotRef::Empty => NeighborSource::Const(Symbol::AIR),
                    CenterSlotRef::Uniform(s) => NeighborSource::Const(*s),
                    CenterSlotRef::Chunk(c) => {
                        neighbor_source_for(c, neighbor_n, v_axis, local_v, use_row_slices)
                    }
                }
            } else {
                match &neighbor {
                    NeighborSlotRef::Empty => NeighborSource::Const(Symbol::AIR),
                    NeighborSlotRef::Uniform(s) => NeighborSource::Const(*s),
                    NeighborSlotRef::Chunk(nc) => {
                        neighbor_source_for(nc, neighbor_n, v_axis, local_v, use_row_slices)
                    }
                }
            };
            let read_n_sym = |col: usize| -> Symbol {
                match &n_src {
                    NeighborSource::Const(s) => *s,
                    NeighborSource::Row(r) => Symbol(r[col]),
                    NeighborSource::Cells(nc, nn) => {
                        let (x, y, z) = plane_xyz(n, u_axis, v_axis, *nn, col, local_v);
                        nc.symbol(x, y, z)
                    }
                }
            };

            match &center {
                CenterSlotRef::Empty => {}
                CenterSlotRef::Uniform(sym0) => {
                    // Uniform 快速路径：中心符号 / 面覆盖 / 键只算一次。
                    let faces = &SHAPE_FACES[sym0.shape() as usize];
                    let coverage = AxisCoverage::from_area(faces.axis_face_area(axis_idx));
                    if coverage != AxisCoverage::None {
                        for col in 0..voxel::BLOCK_SIZE {
                            let local =
                                plane_local(col, bin_u, row, n, u_axis, v_axis, voxel_layer);
                            visit_cell(
                                col, local, *sym0, read_n_sym(col), axis_idx, n, is_pos,
                                same_block, &mut cells, &mut template_cells,
                            );
                        }
                    }
                    // 覆盖为 None：与逐列 continue 等价，整行空。
                }
                CenterSlotRef::Chunk(c) => {
                    if use_row_slices {
                        // 行掩码稀疏跳空 + 行切片（64B 对齐单缓存线）。
                        let (my, mz) = plane_mask_yz(v_axis, local_v, local_n);
                        let mask = c.row_mask_xy(my, mz);
                        if mask != 0 {
                            let center_row = c.row(voxel::row_index(my, mz));
                            let mut m = mask;
                            while m != 0 {
                                let col = m.trailing_zeros() as usize;
                                m &= m - 1;
                                let sym = Symbol(center_row[col]);
                                let local =
                                    plane_local(col, bin_u, row, n, u_axis, v_axis, voxel_layer);
                                visit_cell(
                                    col, local, sym, read_n_sym(col), axis_idx, n, is_pos,
                                    same_block, &mut cells, &mut template_cells,
                                );
                            }
                        }
                    } else {
                        // u 轴 == Y（NegX/PosX）：逐列块内坐标读。
                        for col in 0..voxel::BLOCK_SIZE {
                            let (x, y, z) = plane_xyz(n, u_axis, v_axis, local_n, col, local_v);
                            let sym = c.symbol(x, y, z);
                            let local =
                                plane_local(col, bin_u, row, n, u_axis, v_axis, voxel_layer);
                            visit_cell(
                                col, local, sym, read_n_sym(col), axis_idx, n, is_pos,
                                same_block, &mut cells, &mut template_cells,
                            );
                        }
                    }
                }
            }

            buckets.insert((family, layer, row as u16), cells);
        }
    }

    // 规范键表（收集行 + 模板全部 MergeKey → 排序去重 → ID）。
    let all_keys: Vec<MergeKey> = {
        let mut keys: Vec<MergeKey> = Vec::new();
        for cells in buckets.values() {
            for key in cells.iter().flatten() {
                keys.push(*key);
            }
        }
        keys.extend(template_cells.values().map(|&(_, k)| k));
        keys
    };
    let key_table = KeyTable::canonicalize(all_keys);

    // RLE：每桶 → 扫描线（规范序由 BTreeMap 保证）。
    let mut lines = Vec::new();
    for ((family, layer, row), cells) in buckets {
        let records = rle_line(&cells, family, layer, row, task.block, &key_table)?;
        lines.push(StripeLine {
            source,
            family,
            layer,
            row,
            records,
        });
    }

    // 模板实例（按体素坐标字典序稳定输出；键 = 区域局部）。
    let mut templates = Vec::with_capacity(template_cells.len());
    for ((lx, ly, lz), (mask, key)) in template_cells {
        if mask == 0 {
            continue;
        }
        let local = I3::new(lx, ly, lz);
        let v = region_origin + local;
        let sym = snapshot.symbol_at(v);
        templates.push(TemplateInstance {
            template_id: sym.shape() as u16,
            shape: sym.shape(),
            visible_face_mask: mask,
            position: [local.x as u16, local.y as u16, local.z as u16],
            key: key_table.id(key).expect("模板键必在规范表内"),
            flags: 0,
        });
    }

    Ok(StripeBatch {
        source,
        lines,
        templates,
        key_table,
        template_scope: task.local_aabb,
    })
}

/// 中心槽位三态（plane 级一次解析，替代逐列模型级 `symbol_at`）。
enum CenterSlotRef<'a> {
    /// 空气（槽位缺失 / `Slot::Empty`）：整块无面。
    Empty,
    /// 均匀符号（整块同一非空气符号，无 `Chunk` 对象）。
    Uniform(Symbol),
    /// 已发布不可变区块快照。
    Chunk(&'a voxel::Chunk),
}

/// 邻居槽位三态（法线方向跨块读数源）。
enum NeighborSlotRef<'a> {
    Empty,
    Uniform(Symbol),
    Chunk(&'a voxel::Chunk),
}

/// 行级邻居符号源：法线方向只跨一格，同一行所有列共享同源。
enum NeighborSource<'a> {
    /// 恒等于该符号（中心均匀 / 邻居空气 / 邻居均匀）。
    Const(Symbol),
    /// u 轴 == X：整行切片（64B 对齐单缓存线）。
    Row(&'a [u16; voxel::BLOCK_SIZE]),
    /// u 轴 == Y：逐列坐标读；`usize` = 邻居格块内法线坐标。
    Cells(&'a voxel::Chunk, usize),
}

/// 平面轴映射：`(法线轴, u 轴, v 轴)` 块内局部坐标 → `(x, y, z)`。
#[inline(always)]
fn plane_xyz(
    n: usize,
    u_axis: usize,
    v_axis: usize,
    n_v: usize,
    u: usize,
    v: usize,
) -> (usize, usize, usize) {
    let mut c = [0usize; 3];
    c[n] = n_v;
    c[u_axis] = u;
    c[v_axis] = v;
    (c[0], c[1], c[2])
}

/// u 轴 == X 时的行 `(y, z)`（非 X 两轴恰为 v 与 n）。
#[inline(always)]
fn plane_mask_yz(v_axis: usize, local_v: usize, n_v: usize) -> (usize, usize) {
    (
        if v_axis == 1 { local_v } else { n_v },
        if v_axis == 2 { local_v } else { n_v },
    )
}

/// 区域局部体素坐标（模板键 / 邻接判定；与原逐列构造逐字节一致）。
#[inline(always)]
fn plane_local(
    col: usize,
    bin_u: i32,
    row: i32,
    n: usize,
    u_axis: usize,
    v_axis: usize,
    voxel_layer: i32,
) -> I3 {
    let mut coord = [0i32; 3];
    coord[n] = voxel_layer;
    coord[u_axis] = bin_u + col as i32;
    coord[v_axis] = row;
    I3::from_array(coord)
}

/// 邻居块行源：u 轴 == X 取行切片，否则逐列坐标读。
#[inline(always)]
fn neighbor_source_for<'a>(
    c: &'a voxel::Chunk,
    neighbor_n: usize,
    v_axis: usize,
    local_v: usize,
    use_row_slices: bool,
) -> NeighborSource<'a> {
    if use_row_slices {
        let (ny, nz) = plane_mask_yz(v_axis, local_v, neighbor_n);
        NeighborSource::Row(c.row(voxel::row_index(ny, nz)))
    } else {
        NeighborSource::Cells(c, neighbor_n)
    }
}

/// 单列判定：中心/邻居符号 + 邻接关系 → `cells` / `template_cells`。
///
/// 语义与原逐列 `symbol_at` 版本**逐字节一致**；`Complementary` 分支移到
/// 冷路径（`#[cold]` 提示编译器布局，不改语义）。
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn visit_cell(
    col: usize,
    local: I3,
    sym: Symbol,
    n_sym: Symbol,
    axis_idx: usize,
    n: usize,
    is_pos: bool,
    same_block: bool,
    cells: &mut [Option<MergeKey>; voxel::BLOCK_SIZE],
    template_cells: &mut BTreeMap<(i32, i32, i32), (u16, MergeKey)>,
) {
    if sym.is_air() {
        return;
    }
    let faces = &SHAPE_FACES[sym.shape() as usize];
    let coverage = AxisCoverage::from_area(faces.axis_face_area(axis_idx));
    if coverage == AxisCoverage::None {
        return;
    }
    let key = merge_key(sym);
    let occ = if is_pos {
        ADJACENCY.occlusion_four_state(sym.shape(), n_sym.shape(), n)
    } else {
        ADJACENCY.occlusion_four_state_neg(sym.shape(), n_sym.shape(), n)
    };
    match (coverage, occ) {
        // 完全遮挡 → 隐藏。
        (_, voxel::shape::FaceOcclusion::Full) => {}
        // 完整格面完全可见 / 部分遮挡（过渡近似）→ 条带完整记录。
        (AxisCoverage::Full, voxel::shape::FaceOcclusion::None)
        | (AxisCoverage::Full, voxel::shape::FaceOcclusion::Partial) => {
            cells[col] = Some(key);
        }
        // 半格面完全可见 / 部分遮挡 → 模板（轴面半格位）。
        (AxisCoverage::Half, voxel::shape::FaceOcclusion::None)
        | (AxisCoverage::Half, voxel::shape::FaceOcclusion::Partial) => {
            template_cells
                .entry((local.x, local.y, local.z))
                .or_insert_with(|| (0, key))
                .0 |= 1u16 << axis_idx;
        }
        // 互补半格：可升 + 同区块 → +axis 侧发射完整格面；否则各发模板。
        (_, voxel::shape::FaceOcclusion::Complementary) => complementary_cell(
            col,
            local,
            sym,
            n_sym,
            key,
            occ,
            axis_idx,
            n,
            is_pos,
            same_block,
            cells,
            template_cells,
        ),
        // 无覆盖（AxisCoverage::None 已提前返回，防御分支）。
        (AxisCoverage::None, _) => {}
    }
    // 非轴面（斜面/角形）模板位：Phase 2 孤立可见过渡。
    let non_axis_mask = faces.non_axis_mask();
    if non_axis_mask != 0 {
        template_cells
            .entry((local.x, local.y, local.z))
            .or_insert_with(|| (0, key))
            .0 |= non_axis_mask;
    }
}

/// 互补半格分支（冷路径）。
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn complementary_cell(
    col: usize,
    local: I3,
    sym: Symbol,
    n_sym: Symbol,
    key: MergeKey,
    occ: voxel::shape::FaceOcclusion,
    axis_idx: usize,
    n: usize,
    is_pos: bool,
    same_block: bool,
    cells: &mut [Option<MergeKey>; voxel::BLOCK_SIZE],
    template_cells: &mut BTreeMap<(i32, i32, i32), (u16, MergeKey)>,
) {
    let n_key = merge_key(n_sym);
    let occ_neighbor = if is_pos {
        ADJACENCY.occlusion_four_state_neg(n_sym.shape(), sym.shape(), n)
    } else {
        ADJACENCY.occlusion_four_state(n_sym.shape(), sym.shape(), n)
    };
    let can_upgrade =
        voxel::surface_ir::template::complementary_can_upgrade(occ, occ_neighbor, key, n_key);
    if can_upgrade && same_block {
        if is_pos {
            cells[col] = Some(key);
        }
        // -axis 侧由 +axis 侧覆盖，跳过。
    } else {
        template_cells
            .entry((local.x, local.y, local.z))
            .or_insert_with(|| (0, key))
            .0 |= 1u16 << axis_idx;
    }
}

/// 行内 RLE：连续同 `MergeKey` 的完整面压成一维极大段（区块 32 列内）。
fn rle_line(
    cells: &[Option<MergeKey>],
    family: SurfaceFamily,
    layer: i16,
    row: u16,
    block: I3,
    key_table: &KeyTable,
) -> Result<Vec<RecordWords>, CpuBuildError> {
    let m = family.mapping();
    // start 为**区域局部** u（区块内列基 = 区块区域局部 u 起点）。
    let bin = block.in_region();
    let block_u_min = [bin.x, bin.y, bin.z][m.u_axis as usize] * voxel::BLOCK_SIZE as i32;
    let mut records = Vec::new();
    let mut i = 0usize;
    while i < cells.len() {
        let Some(key) = cells[i] else {
            i += 1;
            continue;
        };
        let mut end = i + 1;
        while end < cells.len() && cells[end] == Some(key) {
            end += 1;
        }
        let record = SurfaceRecord {
            family,
            layer,
            row,
            start: (block_u_min + i as i32) as u16,
            width: (end - i) as u16,
            height: 1,
            key: key_table.id(key).expect("行键必在规范表内"),
        };
        records.push(record.encode().map_err(CpuBuildError::RecordEncode)?);
        i = end;
    }
    Ok(records)
}

/// 体素符号 → 合并键（Phase 2：材质 + Opaque；材质属性表 Phase 3+）。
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
        _ => unreachable!("Phase 2 只处理轴向族"),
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
        _ => unreachable!("Phase 2 只处理轴向族"),
    }
}

/// 正方向面（面层 = 体素层 + 1）。
#[inline]
pub(crate) fn is_pos_face(family: SurfaceFamily) -> bool {
    matches!(
        family,
        SurfaceFamily::PosX | SurfaceFamily::PosY | SurfaceFamily::PosZ
    )
}

/// 轴向族列表（条带只发射轴向族；斜面面走模板）。
pub(crate) const AXIAL: [SurfaceFamily; 6] = AXIAL_FAMILIES;

/// 断言：轴向族 6 个（与 [`AXIAL_FAMILIES`] 一致）。
const _: () = assert!(AXIAL.len() == 6);

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use voxel::surface_ir::codec::SurfaceRecord;
    use voxel::{Symbol, VoxelModel};

    fn sym(shape: u8, material: u8) -> Symbol {
        Symbol::new(shape, material)
    }

    /// 全量任务（所有非空区块整块重建）。
    fn full_tasks(snapshot: &Arc<ModelVersion>) -> Vec<StripeTask> {
        let token = crate::cpu::journal::BuildToken {
            source_id: 1,
            target_revision: snapshot.version(),
            dependency_revision: 0,
            build_epoch: 0,
        };
        crate::cpu::cache::full_stripe_tasks(Arc::clone(snapshot), token)
    }

    /// 全量构建缓存。
    fn build_cache(snapshot: &Arc<ModelVersion>) -> crate::cpu::cache::CpuStripeCache {
        let mut cache = crate::cpu::cache::CpuStripeCache::new();
        cache
            .rebuild_dirty_lines(full_tasks(snapshot))
            .expect("全量条带构建");
        cache
    }

    /// 解码一行记录。
    fn decode_line(line: &crate::cpu::cache::CachedLine) -> Vec<SurfaceRecord> {
        line.records
            .iter()
            .map(|w| SurfaceRecord::decode(*w).expect("记录解码"))
            .collect()
    }

    /// 收集某族某层的记录（按行 → 记录），解码。
    fn collect_records(
        cache: &crate::cpu::cache::CpuStripeCache,
        family: SurfaceFamily,
        layer: i16,
    ) -> BTreeMap<u16, Vec<SurfaceRecord>> {
        let mut out: BTreeMap<u16, Vec<SurfaceRecord>> = BTreeMap::new();
        for (key, line) in &cache.lines {
            if key.family == family && key.layer == layer {
                out.entry(key.row).or_default().extend(decode_line(line));
            }
        }
        out
    }

    /// 同一快照重复构建得到逐字节相同的条带和模板序列（CPU 确定性，退出条件）。
    #[test]
    fn same_snapshot_has_byte_identical_stripes() {
        let mut model = VoxelModel::empty();
        {
            let mut e = model.begin_edit();
            // 混合内容：方块墙（材质 5）+ 斜坡（材质 7）+ 外凸角 + 内凹角。
            e.fill(I3::new(0, 0, 0), I3::new(63, 15, 15), sym(1, 5)).unwrap();
            e.set(I3::new(70, 5, 5), sym(2, 7)).unwrap(); // RampUpXPos
            e.set(I3::new(72, 5, 5), sym(10, 7)).unwrap(); // OuterCornerUpXPosYPos
            e.set(I3::new(74, 5, 5), sym(18, 7)).unwrap(); // InnerCornerUpXPosYPos
            e.publish();
        }
        let snapshot = model.snapshot();
        let a = build_cache(&snapshot);
        let b = build_cache(&snapshot);
        assert_eq!(a.lines.len(), b.lines.len(), "扫描线数不一致");
        for ((ka, la), (kb, lb)) in a.lines.iter().zip(b.lines.iter()) {
            assert_eq!(ka, kb, "扫描线键不一致");
            assert_eq!(la.records, lb.records, "扫描线记录逐字节不一致");
            assert_eq!(la.source, lb.source, "来源元数据不一致");
        }
        assert_eq!(a.templates, b.templates, "模板实例不一致");
        assert!(!a.lines.is_empty(), "墙应有扫描线");
    }

    /// 区块边界不分割平面：相邻区块的记录首尾相接（V2，PLAN §14.2）。
    #[test]
    fn block_boundary_does_not_split_plane() {
        let mut model = VoxelModel::empty();
        // 跨区块 (0,0,0)+(1,0,0) 的墙：x∈[0,64), y∈[0,32), z∈[0,32)。
        {
            let mut e = model.begin_edit();
            e.fill(I3::new(0, 0, 0), I3::new(63, 31, 31), sym(1, 5)).unwrap();
            e.publish();
        }
        let snapshot = model.snapshot();
        let cache = build_cache(&snapshot);
        // +Y 面（层 32 = 体素 y=31 的 +1），行 = z ∈ 0..32。
        let rows = collect_records(&cache, SurfaceFamily::PosY, 32);
        assert_eq!(rows.len(), 32, "行数应为 z 0..31");
        for (row, mut records) in rows {
            assert_eq!(records.len(), 2, "行 {row} 应为 2 条记录（每区块 1 条）");
            records.sort_unstable_by_key(|r| r.start);
            assert_eq!(records[0].start, 0);
            assert_eq!(records[0].width, 32);
            // 首尾相接：下一条 start == 上一条 start + width。
            assert_eq!(records[1].start, records[0].start + records[0].width);
            assert_eq!(records[1].width, 32);
        }
    }

    /// 区域边界是硬边界：跨区域墙在区域边界处截断，不跨越（V2）。
    #[test]
    fn region_boundary_is_hard() {
        let mut model = VoxelModel::empty();
        // 跨区域边界 x=256 的墙：x∈[224,288) → 区块 (7,0,0) 与 (8,0,0)。
        {
            let mut e = model.begin_edit();
            e.fill(I3::new(224, 0, 0), I3::new(287, 31, 31), sym(1, 5)).unwrap();
            e.publish();
        }
        let snapshot = model.snapshot();
        let cache = build_cache(&snapshot);
        // 区域 (0,0,0)：区块 (7,0,0) 的 +Y 面层 32 → 记录 [224, 256)。
        // RegionKey::encode 接受区域坐标，不能对其再次调用 block -> region 换算。
        let region0 = RegionKey::encode(I3::new(0, 0, 0));
        let rows0: BTreeMap<u16, Vec<SurfaceRecord>> = cache
            .lines
            .iter()
            .filter(|(k, l)| {
                k.family == SurfaceFamily::PosY
                    && k.layer == 32
                    && l.source.region == region0
            })
            .map(|(k, l)| (k.row, decode_line(l)))
            .collect();
        assert_eq!(rows0.len(), 32);
        for records in rows0.values() {
            assert_eq!(records.len(), 1, "区域 0 每行 1 条记录");
            assert_eq!(records[0].start, 224, "区域 0 记录起点");
            assert_eq!(records[0].start + records[0].width, 256, "区域边界 = 硬边界");
        }
        // 区域 (1,0,0)：区块 (8,0,0) → 记录从区域原点 0 开始。
        let region1 = RegionKey::encode(I3::new(1, 0, 0));
        let rows1: BTreeMap<u16, Vec<SurfaceRecord>> = cache
            .lines
            .iter()
            .filter(|(k, l)| {
                k.family == SurfaceFamily::PosY
                    && k.layer == 32
                    && l.source.region == region1
            })
            .map(|(k, l)| (k.row, decode_line(l)))
            .collect();
        assert_eq!(rows1.len(), 32);
        for records in rows1.values() {
            assert_eq!(records.len(), 1);
            assert_eq!(records[0].start, 0, "区域 1 记录从区域原点开始");
            assert_eq!(records[0].width, 32);
        }
    }

    /// 跨 8 区块的墙：每行 RLE 在区块 32 列内（每区块 1 条记录，首尾相接），
    /// 覆盖整行 [0, 256)（V1 条带层形态；Phase 3 二维合并成 1 个矩形）。
    #[test]
    fn wall_crossing_eight_by_eight_blocks() {
        let mut model = VoxelModel::empty();
        // 8×8 区块的墙：x∈[0,256), y∈[0,32), z∈[0,32)。
        {
            let mut e = model.begin_edit();
            e.fill(I3::new(0, 0, 0), I3::new(255, 31, 31), sym(1, 5)).unwrap();
            e.publish();
        }
        let snapshot = model.snapshot();
        let cache = build_cache(&snapshot);
        let rows = collect_records(&cache, SurfaceFamily::PosY, 32);
        assert_eq!(rows.len(), 32, "行数 = z 0..31");
        let mut total = 0usize;
        for (row, mut records) in rows {
            assert_eq!(records.len(), 8, "行 {row} 应为 8 条记录（每区块 1 条）");
            records.sort_unstable_by_key(|r| r.start);
            // 首尾相接覆盖 [0, 256)。
            let mut cursor = 0u16;
            for r in &records {
                assert_eq!(r.start, cursor, "行 {row} 记录不连续");
                assert_eq!(r.width, 32);
                cursor += r.width;
            }
            assert_eq!(cursor, 256);
            total += records.len();
        }
        assert_eq!(total, 32 * 8, "总记录数 = 行数 × 区块数");
    }

    /// 斜坡侧壁（半格轴面）走模板；互补升整格同区块生效。
    #[test]
    fn ramp_half_walls_emit_templates() {
        let mut model = VoxelModel::empty();
        {
            let mut e = model.begin_edit();
            // 孤立斜坡（RampUpXPos）＋ 支撑方块。
            e.set(I3::new(10, 10, 10), sym(2, 7)).unwrap(); // RampUpXPos
            e.set(I3::new(11, 10, 10), sym(1, 7)).unwrap(); // Full 支撑
            e.publish();
        }
        let snapshot = model.snapshot();
        let cache = build_cache(&snapshot);
        // 斜坡有非轴面模板（顶面斜面）。
        assert!(
            cache.templates.iter().any(|(_, t)| t.shape == 2 && t.visible_face_mask != 0),
            "斜坡应有模板实例"
        );
        // 方块（Full）无模板。
        assert!(
            cache.templates.iter().all(|(_, t)| t.shape != 1),
            "完整方块不应有模板实例"
        );
    }
}

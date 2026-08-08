//! CPU 区域平面 oracle（PLAN §8 / Phase 3 T2）。
//!
//! 把 [`PlaneSource`] 引用的不可变条带段展开为 [`PlaneGrid`]，检测并暴露
//! 重复写入的完整来源信息（[`OracleConflict`]），再用 [`merge_plane`]
//! 构造 [`CpuRegionSurface`]（模板独立池，不映射为单族 face）。
//!
//! 依赖边界：只使用 `voxel` 共享逻辑层与 `cpu::{cache, source_arena}`，
//! 不引入任何 Cargo 依赖，不调用 wgpu。确定性顺序只由 `(family, layer)`、
//! packed segment order、row-table order、record index 与 `canonicalize()`
//! 决定；不使用 `HashMap`。

use rayon::prelude::*;

use voxel::model::{RegionKey, I3};
use voxel::surface_ir::codec::{MergeKeyId, RecordError, RecordWords, SurfaceRecord};
use voxel::surface_ir::family::SurfaceFamily;
use voxel::surface_ir::merge::{merge_plane, CellConflict, MergeMode, PlaneCellError, PlaneGrid};
use voxel::surface_ir::region::{CpuFaceGeometry, CpuRegionFace, CpuRegionSurface};

use crate::cpu::cache::{unpack_plane_segment, CpuStripeCache, PlaneSource};
use crate::cpu::source_arena::{SegmentId, StripeSourceArena};

/// 平面级并行阈值：平面数 ≥ 此值才走 rayon `par_iter`。
///
/// 单个 `(family, layer)` 平面的 [`expand_plane`] + [`merge_plane`] 是纯
/// 函数（只读 `&StripeSourceArena` 与 `&PlaneSource`，无共享可变状态），
/// 平面间互不依赖，可并行产出各自的 `Vec<CpuRegionFace>`，再按原顺序拼接
/// （`par_iter` 保持输入顺序），最后由 `canonicalize()` 终局排序。
///
/// 阈值取 16：参照 Phase 2 `PARALLEL_TASK_THRESHOLD` 实测——rayon 全局池
/// 对微小批量的 dispatch/join 固定开销（~9ms）压倒并行收益（稀疏 8 任务
/// 并行退化 +182%）。高频局部编辑/稀疏区域只重建少数非空平面（通常
/// < 16 平面），走串行零开销路径；全量构建一个区域有数百非空平面，走
/// 并行路径。
const PARALLEL_PLANE_THRESHOLD: usize = 16;

/// 单个打包行记录的来源信息。
///
/// 主索引是 packed row 记录切片中的 0-based 下标（[`RecordProvenance::record_index`]），
/// 不把易变的物理 pool offset 当作主索引。
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct RecordProvenance {
    /// 来源段。
    pub segment: SegmentId,
    /// 来源区块。
    pub owner_block: I3,
    /// 表面族。
    pub family: SurfaceFamily,
    /// 面层（区域局部）。
    pub layer: i16,
    /// 行坐标（区域局部 v 轴）。
    pub row: u16,
    /// 该 packed-row 记录切片中的 0-based 下标。
    pub record_index: usize,
}

/// 重复写入诊断：冲突单元 + 首写来源 + 被拒来源。
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct OracleConflict {
    /// 冲突单元（行/列/首写键/被拒键）。
    pub cell: CellConflict,
    /// 首次写入的来源（首写保留，不被覆盖）。
    pub previous: RecordProvenance,
    /// 被拒绝的第二次写入来源。
    pub attempted: RecordProvenance,
}

/// 单平面展开结果：完整网格 + 冲突诊断。
///
/// 冲突是诊断信息：重复写入时 `expand_plane` **成功返回** `ExpandedPlane`，
/// 由调用方决定是否升级为错误（`build_region_surface` 拒绝有冲突的输入）。
#[derive(Clone, Debug)]
pub struct ExpandedPlane {
    /// 展开后的平面网格（首写保留）。
    pub grid: PlaneGrid,
    /// 重复写入冲突（按发生顺序）。
    pub conflicts: Vec<OracleConflict>,
}

/// oracle 输入/展开错误（结构化；不静默忽略或截断任何不一致）。
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum OracleError {
    /// source region 与请求 region 不匹配。
    SourceRegionMismatch {
        source: RegionKey,
        requested: RegionKey,
    },
    /// source `target_revision` 与 cache baked revision 不匹配。
    RevisionMismatch { source: u64, cache: u64 },
    /// `stripe_segments` 与 `stripe_line_sources` 外层长度不匹配。
    SidecarLengthMismatch { segments: usize, sidecars: usize },
    /// 缺失 arena segment。
    MissingSegment(SegmentId),
    /// packed segment 无法解包。
    UnpackFailed(SegmentId),
    /// 解包行数与 line source 数不匹配。
    RowCountMismatch {
        segment: SegmentId,
        unpacked: usize,
        sidecar: usize,
    },
    /// 某 pair 的 packed row 与 sidecar row 不匹配。
    RowMismatch {
        segment: SegmentId,
        packed: u16,
        sidecar: u16,
    },
    /// 某 pair 的记录数与 sidecar `record_count` 不匹配。
    RecordCountMismatch {
        segment: SegmentId,
        packed: usize,
        sidecar: u16,
    },
    /// [`RecordWords`] 解码失败。
    RecordDecode {
        segment: SegmentId,
        index: usize,
        error: RecordError,
    },
    /// 解码记录与 source / packed row 不一致。
    RecordMismatch {
        segment: SegmentId,
        index: usize,
        record_family: SurfaceFamily,
        source_family: SurfaceFamily,
        record_layer: i16,
        source_layer: i16,
        record_row: u16,
        expected_row: u16,
    },
    /// 记录高度 != 1（非条带输入）。
    NonStripeHeight {
        segment: SegmentId,
        index: usize,
        height: u16,
    },
    /// 非空 `template_segments`：本阶段不支持段化模板输入，明确拒绝而非
    /// 静默丢弃。
    TemplateSegmentsUnsupported { segments: Vec<SegmentId> },
    /// 重复 plane key（同 family/layer）：拒绝把不完整 source 隐式拼接成真值。
    DuplicatePlaneKey { family: SurfaceFamily, layer: i16 },
    /// 单元重复写入冲突（完整来源信息在冲突向量中）。
    Conflicts(Vec<OracleConflict>),
    /// 平面单元写入失败（防御分支；正常数据不应触达）。
    CellWrite(PlaneCellError),
}

/// 把单个平面来源展开为 [`PlaneGrid`]。
///
/// - 按 `stripe_segments` 的输入顺序与每个 packed row-table 的顺序遍历；
/// - 对每个已解码条带记录，沿 `[start, start+width)` 写入；整段为空走
///   批量路径（`keys`/占用位图/来源索引段批量填充，不逐格函数调用），
///   有占用走逐格 [`PlaneGrid::set_cell_unchecked`] 收集冲突；记录高度必须
///   为 1；
/// - 额外校验记录 `family/layer/row` 与 [`PlaneSource`] / packed row 一致；
/// - 来源平行表压缩为 `u32` 索引（指向 `plane_sources` 登记表下标，内存
///   由每格 ~32B 缩减为 4B/格）：首写保存来源下标；重复写入保留首写并
///   生成 [`OracleConflict`]，**成功返回** `ExpandedPlane`（供诊断）。
pub fn expand_plane(
    arena: &StripeSourceArena<RecordWords>,
    source: &PlaneSource,
) -> Result<ExpandedPlane, OracleError> {
    if source.stripe_segments.len() != source.stripe_line_sources.len() {
        return Err(OracleError::SidecarLengthMismatch {
            segments: source.stripe_segments.len(),
            sidecars: source.stripe_line_sources.len(),
        });
    }
    let mut grid = PlaneGrid::new(source.family, source.layer);
    // 来源索引表：与 `grid.keys` 同大小（`AXIS_LEN²`），`u32::MAX` 表示空，
    // 非空值指向 `plane_sources` 下标。压缩为 4B/项（65536×4B = 256 KiB），
    // 替代每格 ~32B 的 `Option<RecordProvenance>`（≈ 2 MiB/平面）。
    let mut provenance: Vec<u32> = vec![u32::MAX; PlaneGrid::AXIS_LEN * PlaneGrid::AXIS_LEN];
    // 本平面内实际出现过的来源（首写登记一次；同一条记录的所有格子共享
    // 同一个下标，不逐格 push）。
    let mut plane_sources: Vec<RecordProvenance> = Vec::new();
    let mut conflicts: Vec<OracleConflict> = Vec::new();

    for (segment, line_sources) in source
        .stripe_segments
        .iter()
        .zip(&source.stripe_line_sources)
    {
        let segment_data = arena
            .get(*segment)
            .ok_or(OracleError::MissingSegment(*segment))?;
        let rows =
            unpack_plane_segment(&segment_data.data).ok_or(OracleError::UnpackFailed(*segment))?;
        if rows.len() != line_sources.len() {
            return Err(OracleError::RowCountMismatch {
                segment: *segment,
                unpacked: rows.len(),
                sidecar: line_sources.len(),
            });
        }
        for ((packed_row, records), sidecar) in rows.iter().zip(line_sources) {
            if *packed_row != sidecar.row {
                return Err(OracleError::RowMismatch {
                    segment: *segment,
                    packed: *packed_row,
                    sidecar: sidecar.row,
                });
            }
            if records.len() as u16 != sidecar.record_count {
                return Err(OracleError::RecordCountMismatch {
                    segment: *segment,
                    packed: records.len(),
                    sidecar: sidecar.record_count,
                });
            }
            for (record_index, words) in records.iter().enumerate() {
                let record =
                    SurfaceRecord::decode(*words).map_err(|error| OracleError::RecordDecode {
                        segment: *segment,
                        index: record_index,
                        error,
                    })?;
                if record.height != 1 {
                    return Err(OracleError::NonStripeHeight {
                        segment: *segment,
                        index: record_index,
                        height: record.height,
                    });
                }
                if record.family != source.family
                    || record.layer != source.layer
                    || record.row != *packed_row
                {
                    return Err(OracleError::RecordMismatch {
                        segment: *segment,
                        index: record_index,
                        record_family: record.family,
                        source_family: source.family,
                        record_layer: record.layer,
                        source_layer: source.layer,
                        record_row: record.row,
                        expected_row: *packed_row,
                    });
                }
                let attempted = RecordProvenance {
                    segment: *segment,
                    owner_block: sidecar.owner_block,
                    family: record.family,
                    layer: record.layer,
                    row: record.row,
                    record_index,
                };
                let key = record.key;
                if key == MergeKeyId::EMPTY {
                    // 记录级空键防御：旧逐格 `set_cell` 在 EmptyKey 前置检查
                    // 上拒绝；热路径批量写不逐格检查，这里以记录级同代价检查
                    // 保留该语义，绝不静默写入空键破坏占用不变量。
                    return Err(OracleError::CellWrite(PlaneCellError::EmptyKey));
                }
                // 行段范围（半开）：`decode` + `validate_bounds` 保证
                // `start + width ≤ REGION_VOXELS`、`row < AXIS_LEN`，切片在界内。
                let start = record.start as usize;
                let end = start + record.width as usize;
                let row_base = record.row as usize * PlaneGrid::AXIS_LEN;
                let row_start = row_base + start;
                let row_end = row_base + end;
                if grid.keys[row_start..row_end]
                    .iter()
                    .all(|&cell| cell == MergeKeyId::EMPTY)
                {
                    // 正常路径（最常见）：整段为空，批量写入，不逐格函数调用。
                    let current_prov_idx = plane_sources.len() as u32;
                    plane_sources.push(attempted.clone());
                    grid.keys[row_start..row_end].fill(key);
                    grid.occupied.as_mut_bitslice()[row_start..row_end].fill(true);
                    provenance[row_start..row_end].fill(current_prov_idx);
                } else {
                    // 冲突路径：逐格走 `set_cell_unchecked` 收集冲突，保持首写
                    // 保留语义；本记录来源在首次成功写入时登记一次，后续格子
                    // 复用同一下标。
                    let mut current_prov_idx: Option<u32> = None;
                    for column in record.start..record.start + record.width {
                        let index = PlaneGrid::index(record.row, column);
                        match grid.set_cell_unchecked(record.row, column, key) {
                            Ok(()) => {
                                let prov_idx = match current_prov_idx {
                                    Some(idx) => idx,
                                    None => {
                                        let idx = plane_sources.len() as u32;
                                        plane_sources.push(attempted.clone());
                                        current_prov_idx = Some(idx);
                                        idx
                                    }
                                };
                                provenance[index] = prov_idx;
                            }
                            Err(PlaneCellError::AlreadyOccupied) => {
                                let previous =
                                    plane_sources[provenance[index] as usize].clone();
                                conflicts.push(OracleConflict {
                                    cell: CellConflict {
                                        row: record.row,
                                        column,
                                        previous: grid.keys[index],
                                        attempted: key,
                                    },
                                    previous,
                                    attempted: attempted.clone(),
                                });
                            }
                            Err(other) => return Err(OracleError::CellWrite(other)),
                        }
                    }
                }
            }
        }
    }
    Ok(ExpandedPlane { grid, conflicts })
}

/// 大批量路径：排序后平面数 ≥ [`PARALLEL_PLANE_THRESHOLD`] 时的并行
/// expand + merge 实现。
///
/// 抽为独立 `#[inline(never)]` 函数：把 rayon 调度机制代码隔离在自身
/// 符号内，避免其内联膨胀 `build_region_surface` 并扰动该函数的代码生成
/// 与最终二进制布局（基准 `merge_plane_run_merge` 的紧循环对函数布局
/// 高度敏感——`voxel` 侧 `merge_plane` 未重编译、机器码逐字节相同，但
/// 链接后绝对地址/对齐移位即可造成显著扰动）。语义与串行路径逐字节
/// 一致：`par_iter` 保持输入顺序；错误在收集后按 `ordered` 顺序串行
/// 回放（取第一个 `Err`），重复 plane key 前置校验已在调用前完成。
#[inline(never)]
fn build_plane_faces_parallel(
    arena: &StripeSourceArena<RecordWords>,
    ordered: &[&PlaneSource],
    region: RegionKey,
    mode: MergeMode,
) -> Result<Vec<CpuRegionFace>, OracleError> {
    // 并行 expand + merge 每个平面（par_iter 保持输入顺序），串行回放
    // 错误与拼接（按 ordered 序取第一个 Err，与串行路径一致）。
    let plane_faces: Vec<Result<Vec<CpuRegionFace>, OracleError>> = ordered
        .par_iter()
        .map(|source| {
            let expanded = expand_plane(arena, source)?;
            if !expanded.conflicts.is_empty() {
                return Err(OracleError::Conflicts(expanded.conflicts));
            }
            let mut plane_faces: Vec<CpuRegionFace> = Vec::new();
            for record in merge_plane(&expanded.grid, mode) {
                plane_faces.push(CpuRegionFace {
                    region,
                    family: record.family,
                    geometry: CpuFaceGeometry::FullRect(record),
                    key: record.key,
                });
            }
            Ok(plane_faces)
        })
        .collect();
    let mut faces: Vec<CpuRegionFace> = Vec::new();
    for plane_faces in plane_faces {
        faces.extend(plane_faces?);
    }
    Ok(faces)
}

/// 小批量路径：排序后平面数 < [`PARALLEL_PLANE_THRESHOLD`] 时的串行
/// expand + merge 实现。
///
/// 与 [`build_plane_faces_parallel`] 对称地抽为独立 `#[inline(never)]`
/// 符号：把串行循环体隔离在自身符号内，避免其内联膨胀
/// `build_region_surface` 并扰动该函数的代码生成与最终二进制布局（基准
/// `merge_plane_run_merge` 的紧循环对函数布局高度敏感，见并行路径注释）。
/// 零 rayon 调度；按 `ordered` 顺序逐平面 expand + merge，首个错误短路
/// 返回。语义与并行路径逐字节一致：空平面数返回空 `Vec`；错误类型/值
/// 相同（同一 `expand_plane`/`merge_plane` 与错误回放顺序）；faces 拼接
/// 顺序完全相同（循环顺序即 `ordered` 顺序，与并行路径回放顺序一致）。
/// 重复 plane key 前置校验已在调用前完成。
#[inline(never)]
fn build_plane_faces_serial(
    arena: &StripeSourceArena<RecordWords>,
    ordered: &[&PlaneSource],
    region: RegionKey,
    mode: MergeMode,
) -> Result<Vec<CpuRegionFace>, OracleError> {
    // 串行 expand + merge 每个平面（零 rayon 调度），首个错误短路返回。
    let mut faces: Vec<CpuRegionFace> = Vec::new();
    for source in ordered {
        let expanded = expand_plane(arena, source)?;
        if !expanded.conflicts.is_empty() {
            return Err(OracleError::Conflicts(expanded.conflicts));
        }
        for record in merge_plane(&expanded.grid, mode) {
            faces.push(CpuRegionFace {
                region,
                family: record.family,
                geometry: CpuFaceGeometry::FullRect(record),
                key: record.key,
            });
        }
    }
    Ok(faces)
}

/// 为区域构建 CPU 区域面片（PLAN §5.5 / Phase 3 T2）。
///
/// - 校验每个 source：region 匹配请求、`target_revision` 匹配
///   `cache.baked_revision()`；非空 `template_segments` 直接拒绝；
/// - 按 `(family, layer)` 排序并拒绝重复 plane key，避免把"不完整 source"
///   隐式拼接成真值；
/// - 逐 source [`expand_plane`]；有冲突返回 [`OracleError::Conflicts`]，
///   不产生错误的 [`CpuRegionSurface`]；
/// - 每个 `SurfaceRecord` 组装为 `CpuRegionFace::FullRect`；
/// - `key_table` 取缓存规范表；模板独立池 `templates_for_region`；完成后
///   `canonicalize()`；
/// - 空 source 列表合法：返回该区域的空面片集合与区域模板。
///
/// # 并行化（Phase 5）
///
/// 两条路径各抽独立 `#[inline(never)]` 符号：平面数 ≥
/// [`PARALLEL_PLANE_THRESHOLD`] 时走 [`build_plane_faces_parallel`]，
/// < 阈值时走 [`build_plane_faces_serial`]，本函数主体只做校验/排序/分支
/// 选择，不再内联任一展开循环。并行路径中各 `(family, layer)` 平面的
/// `expand_plane` + `merge_plane` 互不依赖（纯函数，只读
/// `&StripeSourceArena` 与 `&PlaneSource`），用 `rayon::par_iter` 并行产出
/// 每平面的 `Vec<CpuRegionFace>`，再按原 `(family, layer)` 顺序串行拼接
/// （`par_iter` 保持输入顺序），最后由 `canonicalize()` 终局排序。重复
/// plane key 前置校验与平面展开错误回放保持串行，保证两条路径输出逐字节
/// 一致。
pub fn build_region_surface(
    cache: &CpuStripeCache,
    arena: &StripeSourceArena<RecordWords>,
    region: RegionKey,
    sources: &[PlaneSource],
    mode: MergeMode,
) -> Result<CpuRegionSurface, OracleError> {
    for source in sources {
        if source.region != region {
            return Err(OracleError::SourceRegionMismatch {
                source: source.region,
                requested: region,
            });
        }
        if source.target_revision != cache.baked_revision() {
            return Err(OracleError::RevisionMismatch {
                source: source.target_revision,
                cache: cache.baked_revision(),
            });
        }
        if !source.template_segments.is_empty() {
            return Err(OracleError::TemplateSegmentsUnsupported {
                segments: source.template_segments.clone(),
            });
        }
    }
    let mut ordered: Vec<&PlaneSource> = sources.iter().collect();
    ordered.sort_unstable_by_key(|s| (s.family, s.layer));
    // 重复 plane key 前置校验：依赖前一个 source 的 key（不可并行），必须在
    // 并行展开之前串行完成，保证两条路径对重复 key 的拒绝行为一致。
    let mut previous_key: Option<(SurfaceFamily, i16)> = None;
    for source in &ordered {
        let key = (source.family, source.layer);
        if previous_key == Some(key) {
            return Err(OracleError::DuplicatePlaneKey {
                family: source.family,
                layer: source.layer,
            });
        }
        previous_key = Some(key);
    }
    let faces: Vec<CpuRegionFace> = if ordered.len() >= PARALLEL_PLANE_THRESHOLD {
        // 大批量：并行路径抽到 `build_plane_faces_parallel`（`#[inline(never)]`
        // 独立符号），保持本函数主体接近串行版本，隔离 rayon 机制代码对
        // 二进制布局的扰动。
        build_plane_faces_parallel(arena, &ordered, region, mode)?
    } else {
        // 小批量：串行路径独立成 `build_plane_faces_serial` 符号，与并行
        // 路径对称，零 rayon 调度。
        build_plane_faces_serial(arena, &ordered, region, mode)?
    };
    let mut surface = CpuRegionSurface {
        region,
        target_revision: cache.baked_revision(),
        key_table: cache.key_table.clone(),
        faces,
        templates: cache.templates_for_region(region),
    };
    surface.canonicalize();
    Ok(surface)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::cache::{
        full_stripe_tasks, journal_to_tasks, CpuStripeCache, PlaneLineSource, PlaneSurface,
    };
    use crate::cpu::journal::{build_render_dirty_journal, BuildToken};
    use std::sync::Arc;
    use voxel::surface_ir::codec::MergeKeyId;
    use voxel::surface_ir::family::SurfaceFamilyInfo;
    use voxel::{ModelVersion, Symbol, VoxelModel};

    fn sym(shape: u8, material: u8) -> Symbol {
        Symbol::new(shape, material)
    }

    /// 从快照全量构建缓存（对照神谕）。
    fn build_cache(snapshot: &Arc<ModelVersion>) -> CpuStripeCache {
        let token = BuildToken {
            source_id: 1,
            target_revision: snapshot.version(),
            dependency_revision: 0,
            build_epoch: 0,
        };
        let mut cache = CpuStripeCache::new();
        cache
            .rebuild_dirty_lines(full_stripe_tasks(Arc::clone(snapshot), token))
            .expect("全量条带构建");
        cache
    }

    /// 把区域平面表面发布到竞技场（返回 `PlaneSource` 列表）。
    fn publish_sources(
        cache: &CpuStripeCache,
        arena: &mut StripeSourceArena<RecordWords>,
        region: RegionKey,
    ) -> Vec<PlaneSource> {
        cache
            .plane_surfaces(region)
            .iter()
            .map(|surface| arena.insert_plane_surface(surface, region, cache.baked_revision()))
            .collect()
    }

    /// 构造一条合法的 PosY/layer=32 记录词（row/start 由调用方给定）。
    fn row_record(row: u16, start: u16, width: u16, key: u16) -> RecordWords {
        SurfaceRecord {
            family: SurfaceFamily::PosY,
            layer: 32,
            row,
            start,
            width,
            height: 1,
            key: MergeKeyId(key),
        }
        .encode()
        .unwrap()
    }

    /// 基准合法单行平面表面：行表 1 行（row=0，1 条记录）+ 索引对齐侧车。
    fn base_surface(record: RecordWords) -> PlaneSurface {
        PlaneSurface {
            family: SurfaceFamily::PosY,
            layer: 32,
            rows: vec![(0, vec![record])],
            line_sources: vec![PlaneLineSource {
                owner_block: I3::new(1, 0, 0),
                row: 0,
                record_count: 1,
            }],
            target_revision: 1,
        }
    }

    /// 提取指定 family/layer 的 FullRect 记录（按 face 声明族 + 内嵌记录层筛）。
    fn full_rects(
        surface: &CpuRegionSurface,
        family: SurfaceFamily,
        layer: i16,
    ) -> Vec<SurfaceRecord> {
        surface
            .faces
            .iter()
            .filter_map(|f| {
                if f.family != family {
                    return None;
                }
                match &f.geometry {
                    CpuFaceGeometry::FullRect(rec) if rec.layer == layer => Some(*rec),
                    _ => None,
                }
            })
            .collect()
    }

    /// PosY 顶面跨 8×8 区块（区域 `[0,256)²`）：CanonicalGreedy 输出单个
    /// `256×256` 矩形，不能按区块切分。
    #[test]
    fn one_material_wall_across_8x8_blocks_is_one_rect() {
        let mut model = VoxelModel::empty();
        {
            let mut e = model.begin_edit();
            // 1 体素高平顶墙：x∈[0,256)、z∈[0,256)、y=0 单层。
            e.fill(I3::new(0, 0, 0), I3::new(255, 0, 255), sym(1, 5))
                .unwrap();
            e.publish();
        }
        let snapshot = model.snapshot();
        let cache = build_cache(&snapshot);
        let mut arena = StripeSourceArena::new();
        let region = RegionKey::encode(I3::new(0, 0, 0));
        let sources = publish_sources(&cache, &mut arena, region);
        assert!(!sources.is_empty(), "墙面必须产生平面来源");
        let surface =
            build_region_surface(&cache, &arena, region, &sources, MergeMode::CanonicalGreedy)
                .expect("区域表面构建");
        // PosY 顶面（y=0 层体素上缘，layer 1）必须唯一 256×256 矩形。
        let rects = full_rects(&surface, SurfaceFamily::PosY, 1);
        assert_eq!(rects.len(), 1, "同区域单材质墙必须合并为一个矩形");
        assert_eq!((rects[0].start, rects[0].row), (0, 0));
        assert_eq!((rects[0].width, rects[0].height), (256, 256));
    }

    /// 同区域 PosY 面跨 32-block 边界：输出单矩形（64×32），区块边界
    /// 不是矩形边界。
    #[test]
    fn block_boundary_is_not_a_rect_boundary() {
        let mut model = VoxelModel::empty();
        {
            let mut e = model.begin_edit();
            // 墙 x∈[0,64)、z∈[0,32)（跨 x=32 区块边界），y=0 单层。
            e.fill(I3::new(0, 0, 0), I3::new(63, 0, 31), sym(1, 5))
                .unwrap();
            e.publish();
        }
        let snapshot = model.snapshot();
        let cache = build_cache(&snapshot);
        let mut arena = StripeSourceArena::new();
        let region = RegionKey::encode(I3::new(0, 0, 0));
        let sources = publish_sources(&cache, &mut arena, region);
        let surface =
            build_region_surface(&cache, &arena, region, &sources, MergeMode::CanonicalGreedy)
                .expect("区域表面构建");
        let rects = full_rects(&surface, SurfaceFamily::PosY, 1);
        assert_eq!(rects.len(), 1, "跨区块边界不得切断矩形");
        assert_eq!((rects[0].width, rects[0].height), (64, 32));
    }

    /// 墙跨两个相邻渲染区域：各区域独立输出自己的 256×256 矩形，绝不跨
    /// region 合并。
    #[test]
    fn region_boundary_is_a_hard_boundary() {
        let mut model = VoxelModel::empty();
        {
            let mut e = model.begin_edit();
            // x∈[0,512)（区域 0 与区域 1 各 256），y=0 单层，z∈[0,256)。
            e.fill(I3::new(0, 0, 0), I3::new(511, 0, 255), sym(1, 5))
                .unwrap();
            e.publish();
        }
        let snapshot = model.snapshot();
        let cache = build_cache(&snapshot);
        let mut arena = StripeSourceArena::new();
        let region0 = RegionKey::encode(I3::new(0, 0, 0));
        let region1 = RegionKey::encode(I3::new(1, 0, 0));
        let sources0 = publish_sources(&cache, &mut arena, region0);
        let sources1 = publish_sources(&cache, &mut arena, region1);
        let surface0 = build_region_surface(
            &cache,
            &arena,
            region0,
            &sources0,
            MergeMode::CanonicalGreedy,
        )
        .expect("区域 0 表面构建");
        let surface1 = build_region_surface(
            &cache,
            &arena,
            region1,
            &sources1,
            MergeMode::CanonicalGreedy,
        )
        .expect("区域 1 表面构建");
        assert_eq!(surface0.region, region0);
        assert_eq!(surface1.region, region1);
        assert!(surface0.faces.iter().all(|f| f.region == region0));
        assert!(surface1.faces.iter().all(|f| f.region == region1));
        let rects0 = full_rects(&surface0, SurfaceFamily::PosY, 1);
        let rects1 = full_rects(&surface1, SurfaceFamily::PosY, 1);
        assert_eq!(rects0.len(), 1, "区域 0 顶面必须是一个矩形");
        assert_eq!(rects1.len(), 1, "区域 1 顶面必须是一个矩形");
        assert_eq!((rects0[0].width, rects0[0].height), (256, 256));
        assert_eq!((rects1[0].width, rects1[0].height), (256, 256));
    }

    /// 增量 cache 与同目标 revision 全量 cache 构建的 CanonicalGreedy 区域
    /// 表面完全相等（字段及顺序）。
    #[test]
    fn incremental_region_surface_equals_full_rebuild() {
        let mut model = VoxelModel::empty();
        {
            let mut e = model.begin_edit();
            e.fill(I3::new(0, 0, 0), I3::new(127, 31, 31), sym(1, 5))
                .unwrap();
            e.publish();
        }
        let v0 = model.snapshot();
        let mut cache = build_cache(&v0);

        // 编辑：在区块 (3,0,0)/(4,0,0) 边界（x=128）添加相邻墙（材质 6），
        // 覆盖跨区块边界的增量路径。
        {
            let mut e = model.begin_edit();
            e.fill(I3::new(128, 0, 0), I3::new(159, 31, 31), sym(1, 6))
                .unwrap();
            e.publish();
        }
        let v1 = model.snapshot();
        let journal = build_render_dirty_journal(&model, Some(&v0), Arc::clone(&v1), 1);
        let tasks = journal_to_tasks(&journal, Arc::clone(&v1));
        cache.rebuild_dirty_lines(tasks).expect("增量条带重建");
        assert_eq!(
            cache.baked_revision(),
            v1.version(),
            "增量缓存必须结算到目标版本"
        );

        // 同目标快照的全量 cache（对照神谕）。
        let full = build_cache(&v1);
        let mut arena_inc = StripeSourceArena::new();
        let mut arena_full = StripeSourceArena::new();
        let region = RegionKey::encode(I3::new(0, 0, 0));
        let sources_inc = publish_sources(&cache, &mut arena_inc, region);
        let sources_full = publish_sources(&full, &mut arena_full, region);
        let surface_inc = build_region_surface(
            &cache,
            &arena_inc,
            region,
            &sources_inc,
            MergeMode::CanonicalGreedy,
        )
        .expect("增量区域表面构建");
        let surface_full = build_region_surface(
            &full,
            &arena_full,
            region,
            &sources_full,
            MergeMode::CanonicalGreedy,
        )
        .expect("全量区域表面构建");
        assert_eq!(surface_inc, surface_full, "增量与全量区域表面必须完全一致");
    }

    /// 完整格与半格/斜坡模板的池分流：模板只进 `CpuRegionSurface.templates`
    /// （与 `cache.templates_for_region` 按 sort_key 对照相等且非空）；full
    /// stripe 只以 `CpuFaceGeometry::FullRect` 出现在 faces（不生成 Template
    /// 几何面），且 full rect 集合非空。
    #[test]
    fn stripe_pool_and_template_pool_partition_surface_set() {
        let mut model = VoxelModel::empty();
        {
            let mut e = model.begin_edit();
            // 完整格墙（full stripe 来源）。
            e.fill(I3::new(0, 0, 0), I3::new(95, 31, 31), sym(1, 5))
                .unwrap();
            // 斜坡（RampUpXPos，shape 2）＋ 支撑方块：沿用
            // `strips::ramp_half_walls_emit_templates` 的 shape 选择。
            e.set(I3::new(200, 10, 10), sym(2, 7)).unwrap();
            e.set(I3::new(201, 10, 10), sym(1, 7)).unwrap();
            e.publish();
        }
        let snapshot = model.snapshot();
        let cache = build_cache(&snapshot);
        let mut arena = StripeSourceArena::new();
        let region = RegionKey::encode(I3::new(0, 0, 0));
        let sources = publish_sources(&cache, &mut arena, region);
        let surface =
            build_region_surface(&cache, &arena, region, &sources, MergeMode::CanonicalGreedy)
                .expect("区域表面构建");

        // 模板池非空，且与缓存区域模板（sort_key 对照）相等。
        let mut expected_templates = cache.templates_for_region(region);
        assert!(!expected_templates.is_empty(), "斜坡场景必须产生模板");
        expected_templates.sort_unstable_by_key(|t| t.sort_key());
        assert_eq!(
            surface.templates, expected_templates,
            "模板池必须与缓存区域模板一致"
        );

        // 面片非空且全部为 FullRect（模板几何不得进入 faces）。
        assert!(!surface.faces.is_empty(), "完整格墙必须产生 full rect");
        assert!(
            surface
                .faces
                .iter()
                .all(|f| matches!(f.geometry, CpuFaceGeometry::FullRect(_))),
            "faces 不得包含 Template 几何"
        );
    }

    /// 非平凡双材质平面：手工 `expand_plane` + `merge_plane(CanonicalGreedy)`
    /// 组装并 canonicalize 的期望表面，与 `build_region_surface` 输出做全
    /// 结构相等比较（字段与排序，不只是面积覆盖）。
    #[test]
    fn canonical_greedy_matches_cpu_oracle_rect_by_rect() {
        let mut model = VoxelModel::empty();
        {
            let mut e = model.begin_edit();
            // 两个材质：x∈[0,128) 材质 5、x∈[128,256) 材质 6。
            e.fill(I3::new(0, 0, 0), I3::new(127, 0, 31), sym(1, 5))
                .unwrap();
            e.fill(I3::new(128, 0, 0), I3::new(255, 0, 31), sym(1, 6))
                .unwrap();
            e.publish();
        }
        let snapshot = model.snapshot();
        let cache = build_cache(&snapshot);
        let mut arena = StripeSourceArena::new();
        let region = RegionKey::encode(I3::new(0, 0, 0));
        let sources = publish_sources(&cache, &mut arena, region);

        // 手工期望表面。
        let mut faces = Vec::new();
        for source in &sources {
            let expanded = expand_plane(&arena, source).expect("手工展开");
            assert!(expanded.conflicts.is_empty(), "无冲突场景不得报告冲突");
            for record in merge_plane(&expanded.grid, MergeMode::CanonicalGreedy) {
                faces.push(CpuRegionFace {
                    region,
                    family: record.family,
                    geometry: CpuFaceGeometry::FullRect(record),
                    key: record.key,
                });
            }
        }
        let mut expected = CpuRegionSurface {
            region,
            target_revision: cache.baked_revision(),
            key_table: cache.key_table.clone(),
            faces,
            templates: cache.templates_for_region(region),
        };
        expected.canonicalize();

        let actual =
            build_region_surface(&cache, &arena, region, &sources, MergeMode::CanonicalGreedy)
                .expect("区域表面构建");
        assert_eq!(actual, expected, "oracle 输出必须与手工展开+合并完全一致");
    }

    /// 重复写入：两个不同 owner_block 的段在同一 cell 重叠，`expand_plane`
    /// 成功返回并暴露完整来源（cell 键与 previous/attempted 的
    /// segment/owner_block/family/layer/row/record_index）；`build_region_surface`
    /// 对同源返回 `OracleError::Conflicts`，不产生输出。
    #[test]
    fn duplicate_plane_write_reports_full_provenance() {
        // 真实 cache（baked_revision == 1）满足 revision 校验。
        let mut model = VoxelModel::empty();
        {
            let mut e = model.begin_edit();
            e.set(I3::new(0, 0, 0), sym(1, 5)).unwrap();
            e.publish();
        }
        let snapshot = model.snapshot();
        let cache = build_cache(&snapshot);
        assert_eq!(cache.baked_revision(), 1);

        // 人工构造两个段：仅 cell (0,3) 重叠。
        let rec = |start: u16, width: u16, key: u16| -> RecordWords {
            SurfaceRecord {
                family: SurfaceFamily::PosY,
                layer: 32,
                row: 0,
                start,
                width,
                height: 1,
                key: MergeKeyId(key),
            }
            .encode()
            .unwrap()
        };
        let surface1 = PlaneSurface {
            family: SurfaceFamily::PosY,
            layer: 32,
            rows: vec![(0, vec![rec(0, 4, 5)])], // cell (0,0..3)
            line_sources: vec![PlaneLineSource {
                owner_block: I3::new(1, 0, 0),
                row: 0,
                record_count: 1,
            }],
            target_revision: 1,
        };
        let surface2 = PlaneSurface {
            family: SurfaceFamily::PosY,
            layer: 32,
            rows: vec![(0, vec![rec(3, 2, 6)])], // cell (0,3..4)
            line_sources: vec![PlaneLineSource {
                owner_block: I3::new(2, 0, 0),
                row: 0,
                record_count: 1,
            }],
            target_revision: 1,
        };
        let mut arena = StripeSourceArena::new();
        let region = RegionKey::encode(I3::new(0, 0, 0));
        let s1 = arena.insert_plane_surface(&surface1, region, 1);
        let s2 = arena.insert_plane_surface(&surface2, region, 1);
        let source = PlaneSource {
            region,
            family: SurfaceFamily::PosY,
            layer: 32,
            stripe_segments: vec![s1.stripe_segments[0], s2.stripe_segments[0]],
            stripe_line_sources: vec![
                s1.stripe_line_sources[0].clone(),
                s2.stripe_line_sources[0].clone(),
            ],
            template_segments: Vec::new(),
            target_revision: 1,
        };

        // expand_plane 成功返回，暴露恰好一个冲突（cell (0,3)）。
        let expanded = expand_plane(&arena, &source).expect("展开应成功返回（冲突是诊断）");
        assert_eq!(expanded.conflicts.len(), 1, "应恰好一个重叠 cell");
        let conflict = &expanded.conflicts[0];
        assert_eq!(conflict.cell.row, 0);
        assert_eq!(conflict.cell.column, 3);
        assert_eq!(conflict.cell.previous, MergeKeyId(5), "首写键必须保留");
        assert_eq!(conflict.cell.attempted, MergeKeyId(6));
        // previous = 段 1 / owner (1,0,0)。
        assert_eq!(conflict.previous.segment, s1.stripe_segments[0]);
        assert_eq!(conflict.previous.owner_block, I3::new(1, 0, 0));
        assert_eq!(conflict.previous.family, SurfaceFamily::PosY);
        assert_eq!(conflict.previous.layer, 32);
        assert_eq!(conflict.previous.row, 0);
        assert_eq!(conflict.previous.record_index, 0);
        // attempted = 段 2 / owner (2,0,0)。
        assert_eq!(conflict.attempted.segment, s2.stripe_segments[0]);
        assert_eq!(conflict.attempted.owner_block, I3::new(2, 0, 0));
        assert_eq!(conflict.attempted.family, SurfaceFamily::PosY);
        assert_eq!(conflict.attempted.layer, 32);
        assert_eq!(conflict.attempted.row, 0);
        assert_eq!(conflict.attempted.record_index, 0);

        // build_region_surface 对冲突来源返回 Conflicts 错误，不产生输出。
        let err = build_region_surface(
            &cache,
            &arena,
            region,
            &[source],
            MergeMode::CanonicalGreedy,
        );
        match err {
            Err(OracleError::Conflicts(conflicts)) => {
                assert_eq!(conflicts.len(), 1, "冲突必须原样上报")
            }
            other => panic!("期望 Conflicts 错误，实际 {other:?}"),
        }
    }

    /// 批量写入正常路径：同一平面的两条不同行记录各自首写成功（整段为空，
    /// 走批量 `fill` 路径），无冲突；网格键与占用位图必须与逐格 `set_cell`
    /// 参考实现完全一致，两种合并模式的输出逐矩形等价。
    #[test]
    fn bulk_row_write_matches_cell_by_cell_reference() {
        let surface = PlaneSurface {
            family: SurfaceFamily::PosY,
            layer: 32,
            rows: vec![
                (0, vec![row_record(0, 0, 256, 5)]), // 全行批量
                (7, vec![row_record(7, 64, 128, 6)]), // 中段批量
            ],
            line_sources: vec![
                PlaneLineSource {
                    owner_block: I3::new(1, 0, 0),
                    row: 0,
                    record_count: 1,
                },
                PlaneLineSource {
                    owner_block: I3::new(2, 0, 0),
                    row: 7,
                    record_count: 1,
                },
            ],
            target_revision: 1,
        };
        let mut arena = StripeSourceArena::new();
        let region = RegionKey::encode(I3::new(0, 0, 0));
        let source = arena.insert_plane_surface(&surface, region, 1);

        let expanded = expand_plane(&arena, &source).expect("批量写入展开");
        assert!(expanded.conflicts.is_empty(), "无重叠行段不得产生冲突");

        // 逐格参考实现。
        let mut reference = PlaneGrid::new(SurfaceFamily::PosY, 32);
        for column in 0..256u16 {
            reference
                .set_cell(0, column, MergeKeyId(5))
                .expect("首写应成功");
        }
        for column in 64..192u16 {
            reference
                .set_cell(7, column, MergeKeyId(6))
                .expect("首写应成功");
        }
        assert_eq!(expanded.grid.keys, reference.keys, "批量写入必须与逐格一致");
        assert_eq!(
            expanded.grid.occupied.as_raw_slice(),
            reference.occupied.as_raw_slice(),
            "占用位图必须与逐格一致"
        );
        // 合并输出等价（覆盖与字段）。
        assert_eq!(
            merge_plane(&expanded.grid, MergeMode::CanonicalGreedy),
            merge_plane(&reference, MergeMode::CanonicalGreedy)
        );
        assert_eq!(
            merge_plane(&expanded.grid, MergeMode::RunMerge),
            merge_plane(&reference, MergeMode::RunMerge)
        );
    }

    /// 冲突路径：后写记录与首写记录完全重叠（整段无成功格，本记录来源
    /// 不登记进来源表），逐格 `set_cell_unchecked` 全部收集为冲突；首写键
    /// 保持；每个冲突的 `previous`/`attempted` 都是完整来源（段/区块/族/
    /// 层/行/下标）。
    #[test]
    fn fully_overlapping_record_reports_all_cells_as_conflicts() {
        let surface1 = PlaneSurface {
            family: SurfaceFamily::PosY,
            layer: 32,
            rows: vec![(0, vec![row_record(0, 0, 4, 5)])],
            line_sources: vec![PlaneLineSource {
                owner_block: I3::new(1, 0, 0),
                row: 0,
                record_count: 1,
            }],
            target_revision: 1,
        };
        let surface2 = PlaneSurface {
            family: SurfaceFamily::PosY,
            layer: 32,
            rows: vec![(0, vec![row_record(0, 0, 4, 6)])],
            line_sources: vec![PlaneLineSource {
                owner_block: I3::new(2, 0, 0),
                row: 0,
                record_count: 1,
            }],
            target_revision: 1,
        };
        let mut arena = StripeSourceArena::new();
        let region = RegionKey::encode(I3::new(0, 0, 0));
        let s1 = arena.insert_plane_surface(&surface1, region, 1);
        let s2 = arena.insert_plane_surface(&surface2, region, 1);
        let source = PlaneSource {
            region,
            family: SurfaceFamily::PosY,
            layer: 32,
            stripe_segments: vec![s1.stripe_segments[0], s2.stripe_segments[0]],
            stripe_line_sources: vec![
                s1.stripe_line_sources[0].clone(),
                s2.stripe_line_sources[0].clone(),
            ],
            template_segments: Vec::new(),
            target_revision: 1,
        };

        let expanded = expand_plane(&arena, &source).expect("展开应成功返回（冲突是诊断）");
        assert_eq!(expanded.conflicts.len(), 4, "4 个重叠格必须全部上报");
        for (i, conflict) in expanded.conflicts.iter().enumerate() {
            let column = i as u16;
            assert_eq!((conflict.cell.row, conflict.cell.column), (0, column));
            assert_eq!(conflict.cell.previous, MergeKeyId(5), "首写键必须保留");
            assert_eq!(conflict.cell.attempted, MergeKeyId(6));
            assert_eq!(conflict.previous.segment, s1.stripe_segments[0]);
            assert_eq!(conflict.previous.owner_block, I3::new(1, 0, 0));
            assert_eq!(conflict.previous.family, SurfaceFamily::PosY);
            assert_eq!(conflict.previous.layer, 32);
            assert_eq!(conflict.previous.row, 0);
            assert_eq!(conflict.previous.record_index, 0);
            assert_eq!(conflict.attempted.segment, s2.stripe_segments[0]);
            assert_eq!(conflict.attempted.owner_block, I3::new(2, 0, 0));
            assert_eq!(conflict.attempted.family, SurfaceFamily::PosY);
            assert_eq!(conflict.attempted.layer, 32);
            assert_eq!(conflict.attempted.row, 0);
            assert_eq!(conflict.attempted.record_index, 0);
        }
        // keys 全部保持首写；冲突段外单元保持空。
        for column in 0..4u16 {
            assert_eq!(
                expanded.grid.cell(0, column),
                Some(MergeKeyId(5)),
                "冲突不得改写首写键"
            );
        }
        assert_eq!(expanded.grid.cell(0, 4), Some(MergeKeyId::EMPTY));
        assert_eq!(expanded.grid.cell(1, 0), Some(MergeKeyId::EMPTY));
    }

    /// 空键记录（`key == MergeKeyId::EMPTY`）在记录级防御拒绝：返回
    /// `CellWrite(EmptyKey)`，与旧逐格 `set_cell` 的 EmptyKey 语义等价，
    /// 不静默写入空键。
    #[test]
    fn empty_key_record_is_rejected() {
        let rec = SurfaceRecord {
            family: SurfaceFamily::PosY,
            layer: 32,
            row: 0,
            start: 0,
            width: 4,
            height: 1,
            key: MergeKeyId::EMPTY,
        }
        .encode()
        .expect("EMPTY key 记录必须能编码");
        let surface = base_surface(rec);
        let mut arena = StripeSourceArena::new();
        let region = RegionKey::encode(I3::new(0, 0, 0));
        let source = arena.insert_plane_surface(&surface, region, 1);
        match expand_plane(&arena, &source) {
            Err(OracleError::CellWrite(PlaneCellError::EmptyKey)) => {}
            other => panic!("期望 CellWrite(EmptyKey)，实际 {other:?}"),
        }
    }

    /// malformed sidecar 结构化拒绝：段数与侧车外层长度不匹配、解包行数与
    /// sidecar 行数不匹配均返回对应错误变体。
    #[test]
    fn malformed_sidecar_is_rejected() {
        let surface = PlaneSurface {
            family: SurfaceFamily::PosY,
            layer: 32,
            rows: vec![(
                0,
                vec![SurfaceRecord {
                    family: SurfaceFamily::PosY,
                    layer: 32,
                    row: 0,
                    start: 0,
                    width: 32,
                    height: 1,
                    key: MergeKeyId(5),
                }
                .encode()
                .unwrap()],
            )],
            line_sources: vec![PlaneLineSource {
                owner_block: I3::new(1, 0, 0),
                row: 0,
                record_count: 1,
            }],
            target_revision: 1,
        };
        let mut arena = StripeSourceArena::new();
        let region = RegionKey::encode(I3::new(0, 0, 0));
        let source = arena.insert_plane_surface(&surface, region, 1);

        // 段数与侧车外层长度不匹配。
        let mut bad_len = source.clone();
        bad_len.stripe_line_sources.clear();
        assert!(matches!(
            expand_plane(&arena, &bad_len),
            Err(OracleError::SidecarLengthMismatch { .. })
        ));

        // 解包行数（1）与 sidecar 行数（0）不匹配。
        let mut bad_rows = source.clone();
        bad_rows.stripe_line_sources = vec![Vec::new()];
        assert!(matches!(
            expand_plane(&arena, &bad_rows),
            Err(OracleError::RowCountMismatch { .. })
        ));
    }

    /// sidecar `row` 与 packed 行表 row 不一致 → `RowMismatch`（合法基准
    /// 发布后单点破坏侧车字段，避免多因素混叠）。
    #[test]
    fn row_mismatch_is_rejected() {
        let surface = base_surface(row_record(0, 0, 32, 5));
        let mut arena = StripeSourceArena::new();
        let region = RegionKey::encode(I3::new(0, 0, 0));
        let source = arena.insert_plane_surface(&surface, region, 1);

        let mut bad = source.clone();
        bad.stripe_line_sources[0][0].row = 5; // packed 行表 row = 0。
        match expand_plane(&arena, &bad) {
            Err(OracleError::RowMismatch {
                packed: 0,
                sidecar: 5,
                ..
            }) => {}
            other => panic!("期望 RowMismatch，实际 {other:?}"),
        }
    }

    /// sidecar `record_count` 与实际记录数不一致 → `RecordCountMismatch`。
    #[test]
    fn record_count_mismatch_is_rejected() {
        let surface = base_surface(row_record(0, 0, 32, 5));
        let mut arena = StripeSourceArena::new();
        let region = RegionKey::encode(I3::new(0, 0, 0));
        let source = arena.insert_plane_surface(&surface, region, 1);

        let mut bad = source.clone();
        bad.stripe_line_sources[0][0].record_count = 2; // 实际记录数 = 1。
        match expand_plane(&arena, &bad) {
            Err(OracleError::RecordCountMismatch {
                packed: 1,
                sidecar: 2,
                ..
            }) => {}
            other => panic!("期望 RecordCountMismatch，实际 {other:?}"),
        }
    }

    /// 记录 `height != 1`（非条带输入）→ `NonStripeHeight`。记录经
    /// `encode()` 合法（row+height 半开区间 ≤ REGION_VOXELS）但语义不符。
    #[test]
    fn non_stripe_height_is_rejected() {
        let rec = SurfaceRecord {
            family: SurfaceFamily::PosY,
            layer: 32,
            row: 0,
            start: 0,
            width: 32,
            height: 2, // 合法编码，但条带高度必须为 1。
            key: MergeKeyId(5),
        }
        .encode()
        .expect("height=2 记录必须能编码");
        let surface = base_surface(rec);
        let mut arena = StripeSourceArena::new();
        let region = RegionKey::encode(I3::new(0, 0, 0));
        let source = arena.insert_plane_surface(&surface, region, 1);

        match expand_plane(&arena, &source) {
            Err(OracleError::NonStripeHeight {
                height: 2,
                index: 0,
                ..
            }) => {}
            other => panic!("期望 NonStripeHeight，实际 {other:?}"),
        }
    }

    /// 解码记录与 source 的 family/layer/row 不一致 → `RecordMismatch`
    /// （记录 `layer=33` 对 PosY 合法编码，但 source layer 为 32）。
    #[test]
    fn record_family_layer_row_mismatch_is_rejected() {
        let rec = SurfaceRecord {
            family: SurfaceFamily::PosY,
            layer: 33, // 与 source layer=32 不符。
            row: 0,
            start: 0,
            width: 32,
            height: 1,
            key: MergeKeyId(5),
        }
        .encode()
        .expect("layer=33 记录必须能编码");
        let surface = base_surface(rec);
        let mut arena = StripeSourceArena::new();
        let region = RegionKey::encode(I3::new(0, 0, 0));
        let source = arena.insert_plane_surface(&surface, region, 1);

        match expand_plane(&arena, &source) {
            Err(OracleError::RecordMismatch {
                record_layer: 33,
                source_layer: 32,
                ..
            }) => {}
            other => panic!("期望 RecordMismatch，实际 {other:?}"),
        }
    }

    /// 同 region/family/layer 的两个 `PlaneSource` → `DuplicatePlaneKey`
    /// （在展开之前被拒绝，不把不完整 source 隐式拼接）。
    #[test]
    fn duplicate_plane_key_is_rejected() {
        // 真实 cache（baked_revision == 1）满足 revision 校验。
        let mut model = VoxelModel::empty();
        {
            let mut e = model.begin_edit();
            e.set(I3::new(0, 0, 0), sym(1, 5)).unwrap();
            e.publish();
        }
        let snapshot = model.snapshot();
        let cache = build_cache(&snapshot);
        assert_eq!(cache.baked_revision(), 1);

        // 同 family/layer、不同行与 owner_block 的两个来源。
        let surface1 = PlaneSurface {
            family: SurfaceFamily::PosY,
            layer: 32,
            rows: vec![(0, vec![row_record(0, 0, 32, 5)])],
            line_sources: vec![PlaneLineSource {
                owner_block: I3::new(1, 0, 0),
                row: 0,
                record_count: 1,
            }],
            target_revision: 1,
        };
        let surface2 = PlaneSurface {
            family: SurfaceFamily::PosY,
            layer: 32,
            rows: vec![(7, vec![row_record(7, 0, 32, 6)])],
            line_sources: vec![PlaneLineSource {
                owner_block: I3::new(2, 0, 0),
                row: 7,
                record_count: 1,
            }],
            target_revision: 1,
        };
        let mut arena = StripeSourceArena::new();
        let region = RegionKey::encode(I3::new(0, 0, 0));
        let s1 = arena.insert_plane_surface(&surface1, region, 1);
        let s2 = arena.insert_plane_surface(&surface2, region, 1);

        match build_region_surface(&cache, &arena, region, &[s1, s2], MergeMode::CanonicalGreedy) {
            Err(OracleError::DuplicatePlaneKey {
                family: SurfaceFamily::PosY,
                layer: 32,
            }) => {}
            other => panic!("期望 DuplicatePlaneKey，实际 {other:?}"),
        }
    }

    /// 非空 `template_segments` → `TemplateSegmentsUnsupported`（本阶段明确
    /// 拒绝段化模板输入，而非静默丢弃）。
    #[test]
    fn template_segments_unsupported_is_rejected() {
        let mut model = VoxelModel::empty();
        {
            let mut e = model.begin_edit();
            e.set(I3::new(0, 0, 0), sym(1, 5)).unwrap();
            e.publish();
        }
        let snapshot = model.snapshot();
        let cache = build_cache(&snapshot);

        let surface = base_surface(row_record(0, 0, 32, 5));
        let mut arena = StripeSourceArena::new();
        let region = RegionKey::encode(I3::new(0, 0, 0));
        let source = arena.insert_plane_surface(&surface, region, 1);

        let mut bad = source.clone();
        bad.template_segments = vec![SegmentId(99)]; // 非空即拒绝（不必真实存在于 arena）。
        match build_region_surface(&cache, &arena, region, &[bad], MergeMode::CanonicalGreedy) {
            Err(OracleError::TemplateSegmentsUnsupported { .. }) => {}
            other => panic!("期望 TemplateSegmentsUnsupported，实际 {other:?}"),
        }
    }

    /// source `region` 与请求 region 不一致 → `SourceRegionMismatch`。
    #[test]
    fn source_region_mismatch_is_rejected() {
        let mut model = VoxelModel::empty();
        {
            let mut e = model.begin_edit();
            e.set(I3::new(0, 0, 0), sym(1, 5)).unwrap();
            e.publish();
        }
        let snapshot = model.snapshot();
        let cache = build_cache(&snapshot);

        let surface = base_surface(row_record(0, 0, 32, 5));
        let mut arena = StripeSourceArena::new();
        let region = RegionKey::encode(I3::new(0, 0, 0));
        let source = arena.insert_plane_surface(&surface, region, 1);

        let mut bad = source.clone();
        bad.region = RegionKey::encode(I3::new(1, 0, 0)); // 请求 region = (0,0,0)。
        match build_region_surface(&cache, &arena, region, &[bad], MergeMode::CanonicalGreedy) {
            Err(OracleError::SourceRegionMismatch {
                source: actual,
                requested,
            }) => {
                assert_eq!(actual, RegionKey::encode(I3::new(1, 0, 0)));
                assert_eq!(requested, region);
            }
            other => panic!("期望 SourceRegionMismatch，实际 {other:?}"),
        }
    }

    /// 负区域（区域键为负）的 `plane_surfaces` → `expand_plane` →
    /// `build_region_surface` 全链路：负区域正确识别、无冲突、输出
    /// `CpuRegionSurface.region` 等于负区域键。IR 坐标为区域局部（层 ∈
    /// [0, REGION_VOXELS]），负区域不产生负层——只有区域键为负。
    #[test]
    fn negative_region_plane_expands_correctly() {
        let mut model = VoxelModel::empty();
        {
            let mut e = model.begin_edit();
            // 负区域 (-1,-1,-1) 内一个实心区块：世界体素 [-256, -225]³。
            e.fill(
                I3::new(-256, -256, -256),
                I3::new(-225, -225, -225),
                sym(1, 5),
            )
            .unwrap();
            e.publish();
        }
        let snapshot = model.snapshot();
        let cache = build_cache(&snapshot);
        let mut arena = StripeSourceArena::new();
        let region = RegionKey::encode(I3::new(-1, -1, -1));
        let sources = publish_sources(&cache, &mut arena, region);
        assert!(!sources.is_empty(), "负区域必须产生平面来源");
        for source in &sources {
            assert_eq!(source.region, region, "来源区域必须与请求区域一致");
            assert!(
                source.layer >= 0 && source.layer <= 256,
                "负区域不得产生负层或越界层：{source:?}"
            );
            assert!(
                source.family.valid_layer(source.layer),
                "面层越出族范围：{source:?}"
            );
            let expanded = expand_plane(&arena, source).expect("负区域平面展开");
            assert!(expanded.conflicts.is_empty(), "单区块负区域不得有冲突");
        }
        let surface = build_region_surface(
            &cache,
            &arena,
            region,
            &sources,
            MergeMode::CanonicalGreedy,
        )
        .expect("负区域表面构建");
        assert_eq!(surface.region, region, "输出区域键必须等于负区域键");
        assert!(!surface.faces.is_empty(), "负区域必须产出面片");
        assert!(
            surface.faces.iter().all(|f| f.region == region),
            "面片区域必须全部等于负区域键"
        );
    }
}

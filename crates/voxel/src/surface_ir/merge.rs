//! 平面合并：CPU 区域面片 oracle 的共享核心（PLAN §8）。
//!
//! 本模块实现固定渲染区域的单平面工作区 [`PlaneGrid`] 与两种合并规则
//! （[`MergeMode::RunMerge`]、[`MergeMode::CanonicalGreedy`]），输出
//! 可直接编码的 [`SurfaceRecord`] 序列，供 `voxel_render` 的 CPU oracle
//! 与 GPU 逐矩形对照消费。
//!
//! 依赖边界：只使用 `voxel` 现有模块、标准库与 bitvec；**不依赖**
//! wgpu/rayon/serde；覆盖位图用 `bitvec::BitVec<u64, Lsb0>` 表达。
//!
//! 确定性纪律：所有扫描固定为 `row -> column` 顺序，不引入 `HashMap`
//! 迭代顺序；[`MergeKeyId::EMPTY`] 表示空单元。区域边长从
//! [`RegionProfile`] 常量推导，禁止硬编码 256 或位移量。

use bitvec::prelude::*;
use crate::consts::{DefaultRegionProfile, RegionProfile};
use crate::surface_ir::codec::{MergeKeyId, SurfaceRecord};
use crate::surface_ir::family::SurfaceFamily;

/// 当前默认区域 profile 的每轴体素数（平面边长）。
///
/// 由 [`RegionProfile`] 推导（PLAN §8.1 的 `REGION_VOXELS`），**禁止**
/// 硬编码 256。编码位段只支持 1..=256（`width_minus_one`/`height_minus_one`
/// 各 8 位），编译期断言锁定。
pub const REGION_VOXELS: usize = <DefaultRegionProfile as RegionProfile>::VOXELS_AXIS;

const _: () = assert!(
    REGION_VOXELS >= 1 && REGION_VOXELS <= 256,
    "平面边长必须落在 SurfaceRecord 编码位段 1..=256 内"
);

/// 平面单元写入错误。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PlaneCellError {
    /// 行或列越出区域范围。
    OutOfBounds,
    /// 目标单元已占用：保留首次写入并记录冲突（不是"后写覆盖"）。
    AlreadyOccupied,
    /// 拒绝写入 [`MergeKeyId::EMPTY`]；空状态请用 [`PlaneGrid::clear`]。
    EmptyKey,
}

/// 平面单元重复写入诊断（PLAN §8.1：重复写入是错误，不是合法更新机制）。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct CellConflict {
    /// 冲突单元的行坐标。
    pub row: u16,
    /// 冲突单元的列坐标。
    pub column: u16,
    /// 首次写入的键（保留不变）。
    pub previous: MergeKeyId,
    /// 被拒绝的第二次写入键。
    pub attempted: MergeKeyId,
}

/// 固定渲染区域的单平面工作区（PLAN §8.1）。
///
/// - `family` / `layer`：本平面所属表面族与层。
/// - `keys`：行主序 `REGION_VOXELS²` 个单元的 [`MergeKeyId`]，空单元为
///   [`MergeKeyId::EMPTY`]。
/// - `occupied`：来源占用位图（与 `keys != EMPTY` 一一对应）。
/// - `conflict_count`：重复写入次数；`conflicts()` 给出每次冲突详情。
///
/// 用法：`clear()` 清空工作区 → `set_cell` 逐单元展开 → `merge_plane`
/// 合并。重复写入返回 [`PlaneCellError::AlreadyOccupied`]，保留首次写入，
/// **不**后写覆盖。
#[derive(Clone, Debug)]
pub struct PlaneGrid {
    /// 表面族。
    pub family: SurfaceFamily,
    /// 族相关有符号层。
    pub layer: i16,
    /// 行主序面键网格（长度 `AXIS_LEN²`）。
    pub keys: Vec<MergeKeyId>,
    /// 来源占用位图（与 `keys != EMPTY` 一一对应），用 bitvec 表达。
    pub occupied: BitVec<u64, Lsb0>,
    /// 重复写入次数（诊断）。
    pub conflict_count: u32,
    /// 重复写入详情（按发生顺序；首写保持不变）。
    conflicts: Vec<CellConflict>,
}

impl PlaneGrid {
    /// 平面边长（每轴体素数），由 [`REGION_VOXELS`] 推导。
    pub const AXIS_LEN: usize = REGION_VOXELS;

    /// 新建空平面工作区（keys 全 [`MergeKeyId::EMPTY`]）。
    pub fn new(family: SurfaceFamily, layer: i16) -> Self {
        let n = Self::AXIS_LEN;
        Self {
            family,
            layer,
            keys: vec![MergeKeyId::EMPTY; n * n],
            occupied: BitVec::<u64, Lsb0>::repeat(false, n * n),
            conflict_count: 0,
            conflicts: Vec::new(),
        }
    }

    /// 行主序单元索引（`row * AXIS_LEN + column`）。
    #[inline]
    pub const fn index(row: u16, column: u16) -> usize {
        row as usize * Self::AXIS_LEN + column as usize
    }

    /// 写入一个非空面键（目标单元必须为空）。
    ///
    /// 越界返回 [`PlaneCellError::OutOfBounds`]；写入
    /// [`MergeKeyId::EMPTY`] 返回 [`PlaneCellError::EmptyKey`]（空状态由
    /// [`PlaneGrid::clear`] 统一管理）；目标已占用返回
    /// [`PlaneCellError::AlreadyOccupied`]，保留首次写入并记录冲突。
    pub fn set_cell(
        &mut self,
        row: u16,
        column: u16,
        key: MergeKeyId,
    ) -> Result<(), PlaneCellError> {
        if row as usize >= Self::AXIS_LEN || column as usize >= Self::AXIS_LEN {
            return Err(PlaneCellError::OutOfBounds);
        }
        if key == MergeKeyId::EMPTY {
            return Err(PlaneCellError::EmptyKey);
        }
        self.set_cell_unchecked(row, column, key)
    }

    /// 写入一个非空面键（热路径版本：跳过越界与 [`MergeKeyId::EMPTY`]
    /// 前置检查，保留已占用检查与冲突记录）。
    ///
    /// **调用方责任**：行/列必须落在 `[0, AXIS_LEN)` 内且 `key` 非空；
    /// 违反前置条件会导致越界 panic 或破坏 `keys != EMPTY` 占用不变量，
    /// 本方法不校验。目标已占用返回 [`PlaneCellError::AlreadyOccupied`]，
    /// 保留首写并记录冲突——与 [`PlaneGrid::set_cell`] 完全一致。纯安全
    /// Rust，不使用 unsafe。
    #[inline]
    pub fn set_cell_unchecked(
        &mut self,
        row: u16,
        column: u16,
        key: MergeKeyId,
    ) -> Result<(), PlaneCellError> {
        let index = Self::index(row, column);
        let previous = self.keys[index];
        if previous != MergeKeyId::EMPTY {
            self.conflict_count += 1;
            self.conflicts.push(CellConflict {
                row,
                column,
                previous,
                attempted: key,
            });
            return Err(PlaneCellError::AlreadyOccupied);
        }
        self.keys[index] = key;
        self.occupied.set(index, true);
        Ok(())
    }

    /// 清空整个工作区（keys、占用位图与冲突诊断）。
    ///
    /// 工作区按固定波次复用（PLAN §8.1）：展开新来源段前必须先清空。
    pub fn clear(&mut self) {
        self.keys.fill(MergeKeyId::EMPTY);
        self.occupied.fill(false);
        self.conflict_count = 0;
        self.conflicts.clear();
    }

    /// 读取单元键（越界返回 `None`；空单元为 `Some(MergeKeyId::EMPTY)`）。
    pub fn cell(&self, row: u16, column: u16) -> Option<MergeKeyId> {
        if row as usize >= Self::AXIS_LEN || column as usize >= Self::AXIS_LEN {
            return None;
        }
        Some(self.keys[Self::index(row, column)])
    }

    /// 单元是否被来源占用（越界视为未占用）。
    #[inline]
    pub fn is_occupied(&self, row: u16, column: u16) -> bool {
        matches!(self.cell(row, column), Some(k) if k != MergeKeyId::EMPTY)
    }

    /// 冲突诊断列表（按发生顺序）。
    #[inline]
    pub fn conflicts(&self) -> &[CellConflict] {
        &self.conflicts
    }
}

/// 平面合并模式（PLAN §8.2）。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MergeMode {
    /// 行内极大段 + 相邻行完全相同段纵向合并；输出稳定确定，适合 GPU
    /// 并行与实时降级。
    RunMerge,
    /// 逐锚点最大矩形（先宽后高）；GPU 逐矩形对照标准。
    CanonicalGreedy,
}

/// 按指定模式合并平面，输出规范顺序的 [`SurfaceRecord`] 列表。
///
/// 记录满足编码约束（`width`/`height` 1..=256、半开区间不越界）；空平面
/// 返回空列表。`CanonicalGreedy` 输出顺序 = 锚点发现顺序（`row -> column`
/// 升序）；`RunMerge` 输出按 `(row, start)` 升序。
pub fn merge_plane(grid: &PlaneGrid, mode: MergeMode) -> Vec<SurfaceRecord> {
    match mode {
        MergeMode::CanonicalGreedy => canonical_greedy(grid),
        MergeMode::RunMerge => run_merge(grid),
    }
}

/// [`MergeMode::CanonicalGreedy`]：`row -> column` 找首个未覆盖单元为锚点，
/// 先向 u 方向求最大宽度，固定宽度后向 v 方向求最大高度；输出顺序 =
/// 锚点发现顺序（PLAN §8.2）。
fn canonical_greedy(grid: &PlaneGrid) -> Vec<SurfaceRecord> {
    let n = PlaneGrid::AXIS_LEN;
    let mut records = Vec::new();
    let mut covered = BitVec::<u64, Lsb0>::repeat(false, n * n);
    for row in 0..n {
        for column in 0..n {
            let index = row * n + column;
            if covered[index] || grid.keys[index] == MergeKeyId::EMPTY {
                continue;
            }
            let key = grid.keys[index];
            // 先求最大宽度（u 方向）。
            let mut width = 1;
            while column + width < n
                && !covered[row * n + column + width]
                && grid.keys[row * n + column + width] == key
            {
                width += 1;
            }
            // 固定宽度求最大高度（v 方向）。
            let mut height = 1;
            'height: while row + height < n {
                for c in column..column + width {
                    let i = (row + height) * n + c;
                    if covered[i] || grid.keys[i] != key {
                        break 'height;
                    }
                }
                height += 1;
            }
            // 标记覆盖，输出记录。
            for r in row..row + height {
                for c in column..column + width {
                    covered.set(r * n + c, true);
                }
            }
            records.push(SurfaceRecord {
                family: grid.family,
                layer: grid.layer,
                row: row as u16,
                start: column as u16,
                width: width as u16,
                height: height as u16,
                key,
            });
        }
    }
    records
}

/// [`MergeMode::RunMerge`]：先做行内相同 key 的极大连续段，再把相邻行中
/// `start/width/key/family/layer` 完全相同的段纵向合并；输出稳定确定
/// （PLAN §8.2）。
fn run_merge(grid: &PlaneGrid) -> Vec<SurfaceRecord> {
    let n = PlaneGrid::AXIS_LEN;
    // 1. 每行按 u 顺序生成极大连续段 (row, start, width, key)。
    let mut segments: Vec<(u16, u16, u16, MergeKeyId)> = Vec::new();
    for row in 0..n {
        let mut column = 0;
        while column < n {
            let key = grid.keys[row * n + column];
            if key == MergeKeyId::EMPTY {
                column += 1;
                continue;
            }
            let start = column;
            let mut end = column + 1;
            while end < n && grid.keys[row * n + end] == key {
                end += 1;
            }
            segments.push((row as u16, start as u16, (end - start) as u16, key));
            column = end;
        }
    }
    // 2. 按 (start, key, width, row) 排序后纵向合并连续段：相同
    //    start/width/key 且行连续的段合并为一个矩形。
    segments.sort_by_key(|&(row, start, width, key)| (start, key, width, row));
    let mut records: Vec<SurfaceRecord> = Vec::new();
    for (row, start, width, key) in segments {
        let mut extended = false;
        if let Some(last) = records.last_mut()
            && last.key == key
            && last.start == start
            && last.width == width
            && last.row as u32 + last.height as u32 == row as u32
        {
            last.height += 1;
            extended = true;
        }
        if !extended {
            records.push(SurfaceRecord {
                family: grid.family,
                layer: grid.layer,
                row,
                start,
                width,
                height: 1,
                key,
            });
        }
    }
    // 3. 按 (row, start) 稳定排序输出（规范对照顺序）。
    records.sort_by_key(|r| (r.row, r.start));
    records
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::surface_ir::codec::RecordWords;

    const AXIS: usize = PlaneGrid::AXIS_LEN;

    fn key(id: u16) -> MergeKeyId {
        MergeKeyId(id)
    }

    fn fill(grid: &mut PlaneGrid, cells: &[(u16, u16, MergeKeyId)]) {
        for &(row, column, k) in cells {
            grid.set_cell(row, column, k).expect("测试单元应可写入");
        }
    }

    /// 把记录栅格化回行主序键数组；同时校验每条记录可编码、不越界、无重叠。
    fn rasterize(records: &[SurfaceRecord]) -> Vec<MergeKeyId> {
        let mut keys = vec![MergeKeyId::EMPTY; AXIS * AXIS];
        for record in records {
            record.encode().expect("记录必须可编码");
            assert!(
                record.start as usize + record.width as usize <= AXIS
                    && record.row as usize + record.height as usize <= AXIS,
                "矩形越出区域: {record:?}"
            );
            for row in record.row..record.row + record.height {
                for column in record.start..record.start + record.width {
                    let index = row as usize * AXIS + column as usize;
                    assert_eq!(keys[index], MergeKeyId::EMPTY, "矩形重叠: {record:?}");
                    keys[index] = record.key;
                }
            }
        }
        keys
    }

    /// 断言合并输出精确覆盖网格（覆盖与字段等价）。
    fn assert_coverage_matches(grid: &PlaneGrid, records: &[SurfaceRecord]) {
        assert_eq!(rasterize(records), grid.keys, "合并输出必须精确覆盖网格");
    }

    /// 3x3 多键图案（左上角）：
    ///
    /// ```text
    /// A A B
    /// A B B
    /// A A B
    /// ```
    fn sample_grid() -> PlaneGrid {
        let mut grid = PlaneGrid::new(SurfaceFamily::PosX, 2);
        let a = key(1);
        let b = key(2);
        fill(
            &mut grid,
            &[
                (0, 0, a),
                (0, 1, a),
                (0, 2, b),
                (1, 0, a),
                (1, 1, b),
                (1, 2, b),
                (2, 0, a),
                (2, 1, a),
                (2, 2, b),
            ],
        );
        grid
    }

    #[test]
    fn plane_dimension_comes_from_profile() {
        assert_eq!(
            PlaneGrid::AXIS_LEN,
            <DefaultRegionProfile as RegionProfile>::VOXELS_AXIS,
            "平面边长必须来自 profile 常量，禁止硬编码"
        );
        assert_eq!(REGION_VOXELS, PlaneGrid::AXIS_LEN);
        assert!((1..=256).contains(&PlaneGrid::AXIS_LEN));
        assert!(PlaneGrid::AXIS_LEN as u16 <= 256, "编码位段上界 256");
    }

    #[test]
    fn full_plane_canonical_is_single_region_rect() {
        let mut grid = PlaneGrid::new(SurfaceFamily::PosY, 0);
        let k = key(3);
        for row in 0..AXIS as u16 {
            for column in 0..AXIS as u16 {
                grid.set_cell(row, column, k).expect("单元应可写入");
            }
        }
        let records = merge_plane(&grid, MergeMode::CanonicalGreedy);
        assert_eq!(records.len(), 1, "满平面应合并为单个矩形");
        let r = records[0];
        assert_eq!(r.family, SurfaceFamily::PosY);
        assert_eq!(r.layer, 0);
        assert_eq!((r.row, r.start), (0, 0));
        assert_eq!((r.width, r.height), (AXIS as u16, AXIS as u16));
        assert_eq!(r.key, k);
        r.encode().expect("满平面矩形必须可编码");
    }

    #[test]
    fn full_plane_run_merge_is_single_region_rect() {
        let mut grid = PlaneGrid::new(SurfaceFamily::NegZ, 5);
        let k = key(7);
        for row in 0..AXIS as u16 {
            for column in 0..AXIS as u16 {
                grid.set_cell(row, column, k).expect("单元应可写入");
            }
        }
        let records = merge_plane(&grid, MergeMode::RunMerge);
        assert_eq!(records.len(), 1, "满平面 RunMerge 也应合并为单个矩形");
        let r = records[0];
        assert_eq!((r.width, r.height), (AXIS as u16, AXIS as u16));
        assert_eq!(r.key, k);
        r.encode().expect("满平面矩形必须可编码");
    }

    #[test]
    fn empty_plane_yields_no_records() {
        let grid = PlaneGrid::new(SurfaceFamily::NegZ, 5);
        assert!(merge_plane(&grid, MergeMode::CanonicalGreedy).is_empty());
        assert!(merge_plane(&grid, MergeMode::RunMerge).is_empty());
    }

    #[test]
    fn canonical_greedy_output_order_is_anchor_discovery_order() {
        let grid = sample_grid();
        let records = merge_plane(&grid, MergeMode::CanonicalGreedy);
        // 锚点发现顺序（row -> column 升序）：逐行逐列找首个未覆盖单元。
        let expected: Vec<SurfaceRecord> = [
            // (row, start, width, height, key)
            (0, 0, 2, 1, 1),
            (0, 2, 1, 3, 2),
            (1, 0, 1, 2, 1),
            (1, 1, 1, 1, 2),
            (2, 1, 1, 1, 1),
        ]
        .into_iter()
        .map(|(row, start, width, height, k)| SurfaceRecord {
            family: grid.family,
            layer: grid.layer,
            row,
            start,
            width,
            height,
            key: key(k),
        })
        .collect();
        assert_eq!(records, expected, "CanonicalGreedy 必须按锚点发现顺序输出");
    }

    #[test]
    fn run_merge_output_is_row_major_and_vertical_merged() {
        let grid = sample_grid();
        let records = merge_plane(&grid, MergeMode::RunMerge);
        let expected: Vec<SurfaceRecord> = [
            // 行内段 + 纵向完全同段合并：(row, start, width, height, key)
            (0, 0, 2, 1, 1),
            (0, 2, 1, 1, 2),
            (1, 0, 1, 1, 1),
            (1, 1, 2, 1, 2),
            (2, 0, 2, 1, 1),
            (2, 2, 1, 1, 2),
        ]
        .into_iter()
        .map(|(row, start, width, height, k)| SurfaceRecord {
            family: grid.family,
            layer: grid.layer,
            row,
            start,
            width,
            height,
            key: key(k),
        })
        .collect();
        assert_eq!(records, expected, "RunMerge 必须稳定按 (row, start) 输出");
    }

    #[test]
    fn run_merge_merges_identical_adjacent_row_segments() {
        // 垂直条纹：每行 (r, 0, 2, A) / (r, 2, 1, B)，纵向完全同段应合并。
        let mut grid = PlaneGrid::new(SurfaceFamily::PosZ, 0);
        let a = key(1);
        let b = key(2);
        for row in 0..4 {
            fill(
                &mut grid,
                &[
                    (row, 0, a),
                    (row, 1, a),
                    (row, 2, b),
                ],
            );
        }
        let records = merge_plane(&grid, MergeMode::RunMerge);
        assert_eq!(
            records.len(),
            2,
            "相同段纵向应合并为 2 个矩形（A 高 4 + B 高 4）"
        );
        assert_eq!((records[0].row, records[0].start), (0, 0));
        assert_eq!((records[0].width, records[0].height), (2, 4));
        assert_eq!(records[0].key, a);
        assert_eq!((records[1].row, records[1].start), (0, 2));
        assert_eq!((records[1].width, records[1].height), (1, 4));
        assert_eq!(records[1].key, b);
    }

    #[test]
    fn run_merge_and_canonical_coverage_and_fields_match() {
        let grid = sample_grid();
        let canonical = merge_plane(&grid, MergeMode::CanonicalGreedy);
        let runs = merge_plane(&grid, MergeMode::RunMerge);
        assert_coverage_matches(&grid, &canonical);
        assert_coverage_matches(&grid, &runs);
        for r in canonical.iter().chain(runs.iter()) {
            assert_eq!(r.family, SurfaceFamily::PosX);
            assert_eq!(r.layer, 2);
            assert_ne!(r.key, MergeKeyId::EMPTY);
        }
    }

    #[test]
    fn run_merge_and_canonical_rect_counts_may_differ() {
        // 同一图案：覆盖与字段等价，但矩形数允许不同（5 vs 6）。
        let grid = sample_grid();
        let canonical = merge_plane(&grid, MergeMode::CanonicalGreedy);
        let runs = merge_plane(&grid, MergeMode::RunMerge);
        assert_coverage_matches(&grid, &canonical);
        assert_coverage_matches(&grid, &runs);
        assert_eq!(canonical.len(), 5);
        assert_eq!(runs.len(), 6);
    }

    #[test]
    fn duplicate_write_keeps_first_and_diagnoses() {
        let mut grid = PlaneGrid::new(SurfaceFamily::PosZ, 3);
        let first = key(10);
        let second = key(11);
        grid.set_cell(4, 7, first).expect("首次写入应成功");
        let err = grid.set_cell(4, 7, second).expect_err("重复写入应失败");
        assert_eq!(err, PlaneCellError::AlreadyOccupied);
        assert_eq!(grid.cell(4, 7), Some(first), "重复写入必须保留首次");
        assert!(grid.is_occupied(4, 7));
        assert_eq!(grid.conflict_count, 1);
        assert_eq!(
            grid.conflicts(),
            &[CellConflict {
                row: 4,
                column: 7,
                previous: first,
                attempted: second,
            }]
        );
        // 无冲突单元不受影响。
        assert_eq!(grid.cell(4, 8), Some(MergeKeyId::EMPTY));
        assert_eq!(grid.cell(3, 7), Some(MergeKeyId::EMPTY));
    }

    #[test]
    fn clear_resets_workspace_and_conflicts() {
        let mut grid = PlaneGrid::new(SurfaceFamily::PosY, 0);
        grid.set_cell(0, 0, key(1)).expect("首次写入应成功");
        grid.set_cell(1, 1, key(2)).expect("首次写入应成功");
        let _ = grid.set_cell(0, 0, key(3)); // 记录一次冲突
        grid.clear();
        assert_eq!(grid.conflict_count, 0);
        assert!(grid.conflicts().is_empty());
        assert!(grid.keys.iter().all(|&k| k == MergeKeyId::EMPTY));
        assert_eq!(grid.cell(0, 0), Some(MergeKeyId::EMPTY));
        assert!(!grid.is_occupied(0, 0));
        // 清空后可再次展开。
        grid.set_cell(0, 0, key(4)).expect("清空后应可重新写入");
        assert_eq!(grid.cell(0, 0), Some(key(4)));
    }

    #[test]
    fn set_cell_rejects_out_of_bounds_and_empty_key() {
        let mut grid = PlaneGrid::new(SurfaceFamily::PosY, 0);
        assert_eq!(
            grid.set_cell(AXIS as u16, 0, key(1)).unwrap_err(),
            PlaneCellError::OutOfBounds
        );
        assert_eq!(
            grid.set_cell(0, AXIS as u16, key(1)).unwrap_err(),
            PlaneCellError::OutOfBounds
        );
        assert_eq!(
            grid.set_cell(0, 0, MergeKeyId::EMPTY).unwrap_err(),
            PlaneCellError::EmptyKey
        );
        assert_eq!(grid.cell(AXIS as u16, 0), None);
        assert_eq!(grid.cell(0, AXIS as u16), None);
        assert!(!grid.is_occupied(AXIS as u16, 0));
        assert_eq!(grid.conflict_count, 0);
        assert!(grid.conflicts().is_empty());
    }

    /// `set_cell_unchecked` 与 `set_cell` 在合法输入上行为一致：满平面首写
    /// 成功、重复写入保留首写并记录相同冲突。
    #[test]
    fn set_cell_unchecked_agrees_with_set_cell_on_valid_input() {
        let mut via_checked = PlaneGrid::new(SurfaceFamily::PosY, 1);
        let mut via_unchecked = PlaneGrid::new(SurfaceFamily::PosY, 1);
        let k = key(9);
        for row in 0..AXIS as u16 {
            for column in 0..AXIS as u16 {
                via_checked.set_cell(row, column, k).expect("单元应可写入");
                via_unchecked
                    .set_cell_unchecked(row, column, k)
                    .expect("单元应可写入");
            }
        }
        assert_eq!(via_checked.keys, via_unchecked.keys);
        assert_eq!(
            via_checked.occupied.as_raw_slice(),
            via_unchecked.occupied.as_raw_slice()
        );
        assert_eq!(via_checked.conflict_count, via_unchecked.conflict_count);

        // 重复写入：两条路径都返回 AlreadyOccupied、保留首写、冲突详情一致。
        let first = key(10);
        let second = key(11);
        let mut g_checked = PlaneGrid::new(SurfaceFamily::PosY, 1);
        let mut g_unchecked = PlaneGrid::new(SurfaceFamily::PosY, 1);
        g_checked.set_cell(2, 3, first).expect("首写应成功");
        g_unchecked
            .set_cell_unchecked(2, 3, first)
            .expect("首写应成功");
        assert_eq!(
            g_checked.set_cell(2, 3, second).unwrap_err(),
            PlaneCellError::AlreadyOccupied
        );
        assert_eq!(
            g_unchecked
                .set_cell_unchecked(2, 3, second)
                .unwrap_err(),
            PlaneCellError::AlreadyOccupied
        );
        assert_eq!(g_checked.cell(2, 3), Some(first));
        assert_eq!(g_unchecked.cell(2, 3), Some(first));
        assert_eq!(g_checked.conflicts(), g_unchecked.conflicts());
    }

    #[test]
    fn merge_output_is_byte_deterministic() {
        let grid = sample_grid();
        let bytes = |mode| -> Vec<RecordWords> {
            merge_plane(&grid, mode)
                .into_iter()
                .map(|r| r.encode().expect("记录必须可编码"))
                .collect()
        };
        assert_eq!(
            bytes(MergeMode::CanonicalGreedy),
            bytes(MergeMode::CanonicalGreedy),
            "CanonicalGreedy 重复执行必须字节级一致"
        );
        assert_eq!(
            bytes(MergeMode::RunMerge),
            bytes(MergeMode::RunMerge),
            "RunMerge 重复执行必须字节级一致"
        );
    }

    #[test]
    fn bitvec_word_layout_matches_axis() {
        let mut bits = BitVec::<u64, Lsb0>::repeat(false, AXIS * AXIS);
        assert_eq!(bits.len(), AXIS * AXIS);
        assert_eq!(bits.as_raw_slice().len(), (AXIS * AXIS).div_ceil(64));
        assert!(!bits[0]);
        bits.set(AXIS * AXIS - 1, true);
        assert!(bits[AXIS * AXIS - 1]);
        bits.fill(false);
        assert!(!bits[AXIS * AXIS - 1]);
    }
}

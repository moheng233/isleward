//! 平面合并：CPU 区域面片 oracle 的共享核心（PLAN §8）。
//!
//! 本模块实现按编译期区域 profile 参数化的单平面工作区 [`PlaneGrid<P>`] 与
//! 两种合并规则（[`MergeMode::RunMerge`]、[`MergeMode::CanonicalGreedy`]），
//! 输出可直接编码的 [`SurfaceRecord`] 序列，供 `voxel_render` 的 CPU oracle
//! 与 GPU 逐矩形对照消费。
//!
//! 依赖边界：只使用 `voxel` 现有模块、标准库与 bitvec；**不依赖**
//! wgpu/rayon/serde；覆盖位图用 `bitvec::BitVec<u64, Lsb0>` 表达。
//!
//! 确定性纪律：所有扫描固定为 `row -> column` 顺序，不引入 `HashMap`
//! 迭代顺序；[`MergeKeyId::EMPTY`] 表示空单元。区域边长从
//! [`RegionProfile`]（`PlaneGrid<P>` 的类型参数 `P`）常量推导，禁止硬编码
//! 256 或位移量。
//!
//! Phase 4 性能实现（仅 `CanonicalGreedy`）：覆盖位图用 u64 行掩码（宽度
//! `trailing_zeros` 一次算跨度、覆盖按 word 批量置位，无 unsafe），锚点
//! 循环用 `covered` 掩码跳过已覆盖段、`keys == EMPTY` 直接跳空列段；不改
//! 变锚点发现顺序与矩形选择语义，输出与逐格参照逐字节一致（测试锁定）。
//! 粗格位图整块跳空与高度跳跃表曾实验（2026-08-08 基准）为净负优化已
//! 移除——固定开销（O(n²/64) 重建 / O(n²) 预计算）超出稀疏跳空收益。

use bitvec::prelude::*;
use crate::consts::{DefaultRegionProfile, RegionProfile};
use crate::surface_ir::codec::{MergeKeyId, SurfaceRecord};
use crate::surface_ir::family::SurfaceFamily;

/// 最大/默认区域 profile 的每轴体素数（平面边长）。
///
/// 由 [`DefaultRegionProfile`] 推导（= 256³），语义为**最大/默认区域域**
/// （64 位位段上界 256），供 journal/oracle 过渡期使用；**禁止**在需要按
/// 当前 profile 参数化的路径上硬编码它——那里应使用 `PlaneGrid<P>::AXIS_LEN`
/// 或 `P::VOXELS_AXIS`。
pub const REGION_VOXELS: usize = <DefaultRegionProfile as RegionProfile>::VOXELS_AXIS;

const _: () = assert!(
    REGION_VOXELS >= 1 && REGION_VOXELS <= 256,
    "平面边长必须落在 SurfaceRecord 编码位段 1..=256 内"
);
// Phase 4 `canonical_greedy` 的隐藏对齐假设，编译期锁定：
// `covered_row`/`set_span`/`covered_free_span`/`covered_skip_span` 把每行
// 覆盖位图按整 u64 word 切片（`row * words_per_row`），要求行掩码恰好占
// 整数个字。该性质对任意边长都成立（`words_per_row = div_ceil(n, 64)`，
// 行间不共享 word）；32 对齐是比 64 更宽的保险——32/64/128/256 均为
// 32 的倍数且 32 ≤ 64 时每行恰 1 个 word，故从 64 放宽到 32（PLAN §4.1
// 新增 Profile1=32³ 后原 64 断言会误伤）。
const _: () = assert!(
    REGION_VOXELS.is_multiple_of(32),
    "u64 行掩码对齐：AXIS_LEN 必须是 32 的倍数（covered 行掩码按整 word 切行）"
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

/// 按编译期区域 profile 参数化的单平面工作区（PLAN §8.1）。
///
/// - `P`：区域 profile 类型（[`RegionProfile`]），决定平面边长
///   `AXIS_LEN = P::VOXELS_AXIS`（32/64/128/256）。
/// - `family` / `layer`：本平面所属表面族与层。
/// - `keys`：行主序 `AXIS_LEN²` 个单元的 [`MergeKeyId`]，空单元为
///   [`MergeKeyId::EMPTY`]。
/// - `occupied`：来源占用位图（与 `keys != EMPTY` 一一对应）。
/// - `conflict_count`：重复写入次数；`conflicts()` 给出每次冲突详情。
///
/// 用法：`clear()` 清空工作区 → `set_cell` 逐单元展开 → `merge_plane`
/// 合并。重复写入返回 [`PlaneCellError::AlreadyOccupied`]，保留首次写入，
/// **不**后写覆盖。类型参数默认 [`DefaultRegionProfile`]（= 256³），但该
/// 默认仅对**类型位置**生效；表达式路径（如 `PlaneGrid::new(..)`、
/// `PlaneGrid::AXIS_LEN`）无法省略类型参数，必须显式标注
/// （`PlaneGrid::<P>::new(..)`）或经由类型别名
/// （`type Grid = PlaneGrid<DefaultRegionProfile>`）。
#[derive(Clone, Debug)]
pub struct PlaneGrid<P: RegionProfile = DefaultRegionProfile> {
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
    /// 类型参数见证（`P` 不直接出现在字段中）。
    _marker: core::marker::PhantomData<P>,
}

impl<P: RegionProfile> PlaneGrid<P> {
    /// 平面边长（每轴体素数），由 `P::VOXELS_AXIS` 推导。
    pub const AXIS_LEN: usize = P::VOXELS_AXIS;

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
            _marker: core::marker::PhantomData,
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
/// 记录满足编码约束（`width`/`height` 1..=`P::VOXELS_AXIS`、半开区间不越界）；
/// 空平面返回空列表。`CanonicalGreedy` 输出顺序 = 锚点发现顺序（`row -> column`
/// 升序）；`RunMerge` 输出按 `(row, start)` 升序。`P` 决定区域边长。
pub fn merge_plane<P: RegionProfile>(grid: &PlaneGrid<P>, mode: MergeMode) -> Vec<SurfaceRecord> {
    match mode {
        MergeMode::CanonicalGreedy => canonical_greedy(grid),
        MergeMode::RunMerge => run_merge(grid),
    }
}

/// [`MergeMode::CanonicalGreedy`]：`row -> column` 找首个未覆盖单元为锚点，
/// 先向 u 方向求最大宽度，固定宽度后向 v 方向求最大高度；输出顺序 =
/// 锚点发现顺序（PLAN §8.2）。
///
/// Phase 4 性能实现（语义与逐格参照完全一致，测试锁定）：
/// - **u64 行掩码 covered**：局部覆盖位图按行存 `Vec<u64>`（每行
///   `AXIS_LEN.div_ceil(64)` 字），宽度/跳进用 `trailing_zeros` 一次算跨度、
///   覆盖标记按 word 批量置位（纯安全 Rust，无 unsafe）；
/// - **锚点跳进**：已覆盖格用 `covered` 行掩码一次跳到下一个未覆盖格
///   （`covered_skip_span`），空单元用 `keys == EMPTY` 列循环跳过整段；
///   锚点发现矩形后直接 `column += width` 跳过已覆盖段，不再逐格前进。
///
/// 设计取舍（2026-08-08 基准）：粗格位图整块跳空与高度跳跃表在基准负载
/// （连续大矩形）下固定开销（O(n²/64) 位图重建 / O(n²) 预计算）超出稀疏
/// 跳空收益，已移除；高度探测回归逐行扫描——连续大矩形下一次到顶，每行
/// O(width) 判 keys 连续，与旧实现一致。
fn canonical_greedy<P: RegionProfile>(grid: &PlaneGrid<P>) -> Vec<SurfaceRecord> {
    let n = P::VOXELS_AXIS;
    let words_per_row = n.div_ceil(64);
    // 覆盖位图（行存 u64，每行 `words_per_row` 字；位 (r,c) = covered[r*wpr+c/64] 位 c%64）。
    let mut covered: Vec<u64> = vec![0; n * words_per_row];

    let mut records = Vec::new();
    for row in 0..n {
        let mut column = 0;
        while column < n {
            let row_words = covered_row(&covered, row, words_per_row);
            // 已覆盖段：u64 行掩码一次跳到下一个未覆盖格。
            if row_words[column / 64] & (1u64 << (column % 64)) != 0 {
                column += covered_skip_span(row_words, column, n);
                continue;
            }
            let index = row * n + column;
            // 空段：`keys == EMPTY` 列循环跳过（空段通常短；稀疏场景整行跳过）。
            if grid.keys[index] == MergeKeyId::EMPTY {
                while column < n && grid.keys[row * n + column] == MergeKeyId::EMPTY {
                    column += 1;
                }
                continue;
            }
            let key = grid.keys[index];
            // 宽度：covered 约束（u64 行掩码 `trailing_zeros` 跨度）与
            // keys 连续跨度联立取 min（锚点本身未覆盖且 key 相同，≥ 1）。
            let free_span = covered_free_span(row_words, column, n);
            let mut same_key_span = 0;
            while column + same_key_span < n
                && grid.keys[row * n + column + same_key_span] == key
            {
                same_key_span += 1;
            }
            let width = free_span.min(same_key_span);
            // 高度：逐行向下，先 u64 行掩码判 covered 停（O(1)），再逐列判
            // keys 连续（连续大矩形一次到顶，每行 O(width)）。
            let mut height = 1;
            'height: while row + height < n {
                let next_row_words = covered_row(&covered, row + height, words_per_row);
                if row_span_has_covered(next_row_words, column, width) {
                    break;
                }
                for c in column..column + width {
                    if grid.keys[(row + height) * n + c] != key {
                        break 'height;
                    }
                }
                height += 1;
            }
            // 覆盖标记（按 word 批量置位）。
            for r in row..row + height {
                let words = &mut covered[(r * words_per_row)..((r + 1) * words_per_row)];
                set_span(words, column, width);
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
            // 锚点推进：`[column, column+width)` 已全部标记覆盖，直接跳到段末。
            column += width;
        }
    }
    records
}

/// `[bit, bit+width)` 的 u64 位掩码（`width ∈ 1..=64`、`bit+width ≤ 64`）。
#[inline]
fn span_mask(bit: usize, width: usize) -> u64 {
    debug_assert!((1..=64).contains(&width) && bit + width <= 64);
    if width == 64 {
        u64::MAX
    } else {
        ((1u64 << width) - 1) << bit
    }
}

/// 第 `row` 行的 u64 行掩码切片（每行 `words_per_row` 字）。
#[inline]
fn covered_row(covered: &[u64], row: usize, words_per_row: usize) -> &[u64] {
    &covered[row * words_per_row..(row + 1) * words_per_row]
}

/// covered 约束下从 `column` 起的最大连续未覆盖跨度：先看锚点所在 word，
/// 用 `(!covered).trailing_zeros` 一次算到首个已覆盖位，填满当前 word 后
/// 继续扫后续 word。返回 ≤ `n - column`。
#[inline]
fn covered_free_span(row_words: &[u64], column: usize, n: usize) -> usize {
    let w0 = column / 64;
    let b = column % 64;
    let first_word_free = 64 - b;
    // 锚点位未覆盖（调用方保证），`span0 >= 1`；若 b..63 全未覆盖则 = 64。
    let span0 = (row_words[w0] >> b).trailing_zeros() as usize;
    if span0 < first_word_free {
        return span0;
    }
    // 第一个 word 从位 b 起全未覆盖，继续扫后续 word（word 全 0 时
    // trailing_zeros = 64；累计跨度超过 `n - column` 前必然退出，不越界）。
    let mut free = first_word_free;
    let mut w = w0 + 1;
    while free < n - column {
        let span = row_words[w].trailing_zeros() as usize;
        free += span;
        if span < 64 {
            break;
        }
        w += 1;
    }
    free.min(n - column)
}

/// covered 约束下从 `column` 起（该处**已覆盖**，调用方保证）到下一个未
/// 覆盖格（或行末）的距离：先看锚点所在 word，用 `(!covered).trailing_zeros`
/// 一次算到首个未覆盖位，填满当前 word 后继续扫后续 word。返回 ≤ `n - column`
/// 且 ≥ 1。
#[inline]
fn covered_skip_span(row_words: &[u64], column: usize, n: usize) -> usize {
    let w0 = column / 64;
    let b = column % 64;
    // 从位 b 起第一个未覆盖位（`!covered` 的 1 位）的偏移；若 b..63 全覆盖则
    // = 64 - b（`!w >> b` 全 0 时 trailing_zeros = 64），继续扫后续 word。
    let span0 = (!row_words[w0] >> b).trailing_zeros() as usize;
    if span0 < 64 - b {
        return span0;
    }
    // 当前 word 从位 b 起全覆盖，继续扫后续 word（word 全覆盖时 trailing_zeros
    // = 64；累计跨度到达 `n - column` 前必然退出——行末全覆盖时 free 恰好
    // 到达 `n - column`，不越界）。
    let mut free = 64 - b;
    let mut w = w0 + 1;
    while free < n - column {
        let span = (!row_words[w]).trailing_zeros() as usize;
        free += span;
        if span < 64 {
            break;
        }
        w += 1;
    }
    free.min(n - column)
}

/// 行内 `[column, column+width)` 是否存在任何已覆盖位。
#[inline]
fn row_span_has_covered(row_words: &[u64], column: usize, width: usize) -> bool {
    let w0 = column / 64;
    let b0 = column % 64;
    let w1 = (column + width - 1) / 64;
    if w0 == w1 {
        return row_words[w0] & span_mask(b0, width) != 0;
    }
    if row_words[w0] & (u64::MAX << b0) != 0 {
        return true;
    }
    if row_words[w0 + 1..w1].iter().any(|&w| w != 0) {
        return true;
    }
    let last_bits = column + width - w1 * 64;
    row_words[w1] & span_mask(0, last_bits) != 0
}

/// 把行内 `[column, column+width)` 标记为已覆盖（按 word 批量置位）。
#[inline]
fn set_span(row_words: &mut [u64], column: usize, width: usize) {
    let w0 = column / 64;
    let b0 = column % 64;
    let w1 = (column + width - 1) / 64;
    if w0 == w1 {
        row_words[w0] |= span_mask(b0, width);
        return;
    }
    row_words[w0] |= u64::MAX << b0;
    row_words[w0 + 1..w1].fill(u64::MAX);
    let last_bits = column + width - w1 * 64;
    row_words[w1] |= span_mask(0, last_bits);
}

/// [`MergeMode::RunMerge`]：先做行内相同 key 的极大连续段，再把相邻行中
/// `start/width/key/family/layer` 完全相同的段纵向合并；输出稳定确定
/// （PLAN §8.2）。
fn run_merge<P: RegionProfile>(grid: &PlaneGrid<P>) -> Vec<SurfaceRecord> {
    let n = P::VOXELS_AXIS;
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
    use crate::consts::{MergeProfile, Profile1, Profile2, Profile4, Profile8};
    use crate::surface_ir::codec::RecordWords;

    /// 测试模块统一的默认 profile 平面别名：表达式路径（`new`/`AXIS_LEN`）
    /// 不享受默认类型参数，统一经此别名使用 `DefaultRegionProfile`。
    type Grid = PlaneGrid<DefaultRegionProfile>;

    const AXIS: usize = Grid::AXIS_LEN;

    fn key(id: u16) -> MergeKeyId {
        MergeKeyId(id)
    }

    fn fill<P: RegionProfile>(grid: &mut PlaneGrid<P>, cells: &[(u16, u16, MergeKeyId)]) {
        for &(row, column, k) in cells {
            grid.set_cell(row, column, k).expect("测试单元应可写入");
        }
    }

    /// 把记录栅格化回 `axis` 边长的主序键数组；同时校验每条记录按 `profile`
    /// 可编码、不越界、无重叠。
    fn rasterize(
        records: &[SurfaceRecord],
        axis: usize,
        profile: MergeProfile,
    ) -> Vec<MergeKeyId> {
        let mut keys = vec![MergeKeyId::EMPTY; axis * axis];
        for record in records {
            record.encode(profile).expect("记录必须可编码");
            assert!(
                record.start as usize + record.width as usize <= axis
                    && record.row as usize + record.height as usize <= axis,
                "矩形越出区域: {record:?}"
            );
            for row in record.row..record.row + record.height {
                for column in record.start..record.start + record.width {
                    let index = row as usize * axis + column as usize;
                    assert_eq!(keys[index], MergeKeyId::EMPTY, "矩形重叠: {record:?}");
                    keys[index] = record.key;
                }
            }
        }
        keys
    }

    /// 断言合并输出精确覆盖网格（覆盖与字段等价）。
    fn assert_coverage_matches<P: RegionProfile>(
        grid: &PlaneGrid<P>,
        records: &[SurfaceRecord],
        profile: MergeProfile,
    ) {
        let axis = P::VOXELS_AXIS;
        assert_eq!(
            rasterize(records, axis, profile),
            grid.keys,
            "合并输出必须精确覆盖网格"
        );
    }

    /// 3x3 多键图案（左上角）：
    ///
    /// ```text
    /// A A B
    /// A B B
    /// A A B
    /// ```
    fn sample_grid() -> PlaneGrid {
        let mut grid = Grid::new(SurfaceFamily::PosX, 2);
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
            Grid::AXIS_LEN,
            <DefaultRegionProfile as RegionProfile>::VOXELS_AXIS,
            "平面边长必须来自 profile 常量，禁止硬编码"
        );
        assert_eq!(REGION_VOXELS, Grid::AXIS_LEN);
        assert!((1..=256).contains(&Grid::AXIS_LEN));
        assert!(Grid::AXIS_LEN as u16 <= 256, "编码位段上界 256");
        // 各 profile 的平面边长均来自 P::VOXELS_AXIS（32³/64³/128³/256³）。
        assert_eq!(PlaneGrid::<Profile1>::AXIS_LEN, 32);
        assert_eq!(PlaneGrid::<Profile2>::AXIS_LEN, 64);
        assert_eq!(PlaneGrid::<Profile4>::AXIS_LEN, 128);
        assert_eq!(PlaneGrid::<Profile8>::AXIS_LEN, 256);
    }

    #[test]
    fn full_plane_canonical_is_single_region_rect() {
        let mut grid = Grid::new(SurfaceFamily::PosY, 0);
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
        r.encode(MergeProfile::Profile256)
            .expect("满平面矩形必须可编码");
    }

    #[test]
    fn full_plane_run_merge_is_single_region_rect() {
        let mut grid = Grid::new(SurfaceFamily::NegZ, 5);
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
        r.encode(MergeProfile::Profile256)
            .expect("满平面矩形必须可编码");
    }

    #[test]
    fn empty_plane_yields_no_records() {
        let grid = Grid::new(SurfaceFamily::NegZ, 5);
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
        let mut grid = Grid::new(SurfaceFamily::PosZ, 0);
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
        assert_coverage_matches(&grid, &canonical, MergeProfile::Profile256);
        assert_coverage_matches(&grid, &runs, MergeProfile::Profile256);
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
        assert_coverage_matches(&grid, &canonical, MergeProfile::Profile256);
        assert_coverage_matches(&grid, &runs, MergeProfile::Profile256);
        assert_eq!(canonical.len(), 5);
        assert_eq!(runs.len(), 6);
    }

    #[test]
    fn duplicate_write_keeps_first_and_diagnoses() {
        let mut grid = Grid::new(SurfaceFamily::PosZ, 3);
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
        let mut grid = Grid::new(SurfaceFamily::PosY, 0);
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
        let mut grid = Grid::new(SurfaceFamily::PosY, 0);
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
        let mut via_checked = Grid::new(SurfaceFamily::PosY, 1);
        let mut via_unchecked = Grid::new(SurfaceFamily::PosY, 1);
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
        let mut g_checked = Grid::new(SurfaceFamily::PosY, 1);
        let mut g_unchecked = Grid::new(SurfaceFamily::PosY, 1);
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
                .map(|r| r.encode(MergeProfile::Profile256).expect("记录必须可编码"))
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

    // ------------------------------------------------------------------
    // Phase 4：u64 行掩码 / 锚点跳进（跳过已覆盖段与空段）的针对性测试。
    // 核心等价判据：优化版输出与逐格参照实现逐字段相等（SurfaceRecord
    // derive PartialEq/Debug），即字节级等价；另用 rasterize 对照神谕。
    // ------------------------------------------------------------------

    use std::cmp::Ordering;

    /// Phase 4 之前的逐格 `canonical_greedy` 参照实现（测试基准）。优化版
    /// 必须与它在任意网格上产生完全相同的记录序列。
    fn naive_canonical_greedy<P: RegionProfile>(grid: &PlaneGrid<P>) -> Vec<SurfaceRecord> {
        let n = P::VOXELS_AXIS;
        let mut records = Vec::new();
        let mut covered = BitVec::<u64, Lsb0>::repeat(false, n * n);
        for row in 0..n {
            for column in 0..n {
                let index = row * n + column;
                if covered[index] || grid.keys[index] == MergeKeyId::EMPTY {
                    continue;
                }
                let key = grid.keys[index];
                let mut width = 1;
                while column + width < n
                    && !covered[row * n + column + width]
                    && grid.keys[row * n + column + width] == key
                {
                    width += 1;
                }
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

    /// 确定性 LCG（无 rand 依赖，测试可复现）。
    fn lcg(seed: &mut u64) -> u64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *seed
    }

    /// 确定性随机填充：每格以千分之 `filled_per_mille` 概率写入从
    /// `key_count` 个键中随机选的键（每格至多写一次，无冲突）。
    fn fill_random<P: RegionProfile>(
        grid: &mut PlaneGrid<P>,
        filled_per_mille: u32,
        key_count: u64,
        seed: &mut u64,
    ) {
        assert!(filled_per_mille <= 1000 && key_count >= 1);
        let axis = P::VOXELS_AXIS as u16;
        for row in 0..axis {
            for column in 0..axis {
                if lcg(seed) % 1000 < filled_per_mille as u64 {
                    let k = MergeKeyId((lcg(seed) % key_count) as u16);
                    grid.set_cell(row, column, k).expect("随机填充应可写入");
                }
            }
        }
    }

    /// 稀疏网格锚点跳进：跳过已覆盖段（`covered_skip_span`）与空段
    /// （`keys == EMPTY`）不改变锚点发现顺序（row→column 升序），输出记录
    /// 与逐格参照完全一致，栅格化精确覆盖。
    #[test]
    fn sparse_anchor_skip_matches_naive_and_is_ordered() {
        let mut seed = 0x5EED_CAFE_u64;
        for _ in 0..4 {
            let mut grid = Grid::new(SurfaceFamily::PosX, 7);
            // 千分之 3 填充 → 绝大多数区域全空，跳空段路径被大量触发。
            fill_random(&mut grid, 3, 3, &mut seed);
            let optimized = merge_plane(&grid, MergeMode::CanonicalGreedy);
            assert_eq!(
                optimized,
                naive_canonical_greedy(&grid),
                "稀疏网格输出必须与逐格参照完全一致"
            );
            assert_coverage_matches(&grid, &optimized, MergeProfile::Profile256);
            // 锚点发现顺序 = (row, start) 升序。
            for pair in optimized.windows(2) {
                assert_ne!(
                    (&pair[0].row, &pair[0].start).cmp(&(&pair[1].row, &pair[1].start)),
                    Ordering::Greater,
                    "锚点必须按 (row, start) 升序发现"
                );
            }
        }
        // 全空平面：keys 全 EMPTY → 锚点循环整行跳空，无记录。
        let empty = Grid::new(SurfaceFamily::PosX, 7);
        assert!(merge_plane(&empty, MergeMode::CanonicalGreedy).is_empty());
    }

    /// u64 行掩码宽度扫描与覆盖标记在跨 word（列 63/64、127/128）边界正确：
    /// 矩形可以跨 word 生长、覆盖标记跨 word 置位后后续锚点不受影响。
    #[test]
    fn word_boundary_width_and_cover_are_correct() {
        let mut grid = Grid::new(SurfaceFamily::PosY, 0);
        let a = key(1);
        let b = key(2);
        // 行 0..3 列 62..67 全 A（宽度 5，横跨 word 62/63 → 64..66）。
        for row in 0..4 {
            for column in 62..67 {
                grid.set_cell(row, column, a).expect("写入应成功");
            }
        }
        // 行 2 列 67..70 是 b（紧邻 A 段右侧，检验锚点推进与覆盖标记交互）。
        for column in 67..70 {
            grid.set_cell(2, column, b).expect("写入应成功");
        }
        let optimized = merge_plane(&grid, MergeMode::CanonicalGreedy);
        assert_eq!(
            optimized,
            naive_canonical_greedy(&grid),
            "跨 word 网格输出必须与逐格参照完全一致"
        );
        assert_coverage_matches(&grid, &optimized, MergeProfile::Profile256);
        // 满平面 + 棋盘图案同样跨 word：宽度/高度扫描与覆盖标记跨 word 正确。
        let mut full = Grid::new(SurfaceFamily::PosY, 0);
        for row in 0..AXIS as u16 {
            for column in 0..AXIS as u16 {
                full.set_cell(row, column, key(3)).expect("写入应成功");
            }
        }
        assert_eq!(
            merge_plane(&full, MergeMode::CanonicalGreedy),
            naive_canonical_greedy(&full)
        );
        let mut chess = Grid::new(SurfaceFamily::PosX, 1);
        for row in 0..AXIS as u16 {
            for column in 0..AXIS as u16 {
                chess
                    .set_cell(row, column, key(((row + column) % 2) + 1))
                    .expect("写入应成功");
            }
        }
        assert_eq!(
            merge_plane(&chess, MergeMode::CanonicalGreedy),
            naive_canonical_greedy(&chess),
            "棋盘图案（全平面 1×1 锚点）必须与逐格参照一致"
        );
    }

    /// 高度探测：纵向连续 key 一次探到区域底（逐行向下）；高度探测受
    /// covered 逐行判停约束（不越过已覆盖行）。
    #[test]
    fn height_probe_matches_naive() {
        // 每列一个 key（纵向条纹）：锚点 (0, col) 宽度 1、高度 = AXIS。
        let mut grid = Grid::new(SurfaceFamily::PosZ, 0);
        for row in 0..AXIS as u16 {
            for column in 0..AXIS as u16 {
                grid.set_cell(row, column, key((column % 3) + 1))
                    .expect("写入应成功");
            }
        }
        let records = merge_plane(&grid, MergeMode::CanonicalGreedy);
        assert_eq!(records, naive_canonical_greedy(&grid));
        // 每列一个 key 的纵向条纹：256 列各自是一条 1×AXIS 高矩形。
        assert_eq!(records.len(), AXIS, "每列应是一条高矩形");
        for (r, col) in records.iter().zip(0..AXIS as u16) {
            assert_eq!((r.width, r.row), (1, 0));
            assert_eq!(r.start, col);
            assert_eq!(r.height, AXIS as u16, "纵向连续 key 应一次探到区域底");
        }
        assert_coverage_matches(&grid, &records, MergeProfile::Profile256);

        // 高度必须停在已覆盖行：行 0..2 列 0..2 = A（矩形高 3），行 3 列 0
        // 仍是 A（key 连续）但行 3 列 1..2 是 b → key_limit 停在高 3。
        let mut grid = Grid::new(SurfaceFamily::PosY, 0);
        let a = key(1);
        let b = key(2);
        for row in 0..3 {
            for column in 0..3 {
                grid.set_cell(row, column, a).expect("写入应成功");
            }
        }
        grid.set_cell(3, 0, a).expect("写入应成功");
        grid.set_cell(3, 1, b).expect("写入应成功");
        grid.set_cell(3, 2, b).expect("写入应成功");
        let records = merge_plane(&grid, MergeMode::CanonicalGreedy);
        assert_eq!(records, naive_canonical_greedy(&grid));
        let first = &records[0];
        assert_eq!(
            (first.row, first.start, first.width, first.height),
            (0, 0, 3, 3),
            "A 矩形必须停在行 3（跳跃表 + covered 联立）"
        );
        assert_coverage_matches(&grid, &records, MergeProfile::Profile256);
    }

    /// 优化版与逐格参照在代表性图案与随机网格上完全一致（字节级等价）。
    #[test]
    fn canonical_matches_naive_reference_on_many_grids() {
        // 样例图案（既有测试锁定 5 矩形）。
        let sample = sample_grid();
        assert_eq!(
            merge_plane(&sample, MergeMode::CanonicalGreedy),
            naive_canonical_greedy(&sample)
        );
        // 随机网格：多种密度与键数（含近空、近满、单键满平面）。
        let mut seed = 0xC0FFEE_u64;
        for (density, key_count) in [(1, 3), (7, 5), (200, 7), (800, 4), (1000, 1)] {
            let mut grid = Grid::new(SurfaceFamily::PosY, 4);
            fill_random(&mut grid, density, key_count, &mut seed);
            let optimized = merge_plane(&grid, MergeMode::CanonicalGreedy);
            assert_eq!(
                optimized,
                naive_canonical_greedy(&grid),
                "随机网格（千分密度 {density}、{key_count} 键）必须与逐格参照完全一致"
            );
            assert_coverage_matches(&grid, &optimized, MergeProfile::Profile256);
        }
    }

    /// `PlaneGrid<Profile1>`（32×32）合并 smoke：与逐格参照一致、覆盖精确、
    /// 记录可按 Profile32 编码；越界写入被拒（AXIS_LEN = 32）。
    #[test]
    fn profile1_grid_merge_smoke() {
        let mut grid = PlaneGrid::<Profile1>::new(SurfaceFamily::PosX, 1);
        assert_eq!(PlaneGrid::<Profile1>::AXIS_LEN, 32);
        let a = key(1);
        let b = key(2);
        // 左上 8×8 全 A。
        for row in 0..8u16 {
            for column in 0..8u16 {
                grid.set_cell(row, column, a).expect("写入应成功");
            }
        }
        // 右下 4×4 全 B。
        for row in 24..28u16 {
            for column in 24..28u16 {
                grid.set_cell(row, column, b).expect("写入应成功");
            }
        }
        for mode in [MergeMode::CanonicalGreedy, MergeMode::RunMerge] {
            let records = merge_plane(&grid, mode);
            assert_eq!(
                records,
                naive_canonical_greedy(&grid),
                "32×32 网格输出必须与逐格参照完全一致"
            );
            assert_coverage_matches(&grid, &records, MergeProfile::Profile32);
        }
        // 越界（AXIS_LEN=32）写入被拒。
        assert_eq!(
            grid.set_cell(32, 0, a).unwrap_err(),
            PlaneCellError::OutOfBounds
        );
        assert_eq!(
            grid.set_cell(0, 32, a).unwrap_err(),
            PlaneCellError::OutOfBounds
        );
    }
}

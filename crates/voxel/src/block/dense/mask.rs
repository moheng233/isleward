//! 行掩码层：区块的稀疏索引结构。
//!
//! 这是区块性能模型里最关键的一笔附加投资：**4 KiB 的行掩码层**，外加两级汇总：
//!
//! - **行掩码**：1024 个 32 位掩码，与主体中的 1024 行一一对应。第 `x` 位为 1
//!   当且仅当该行第 `x` 个体素不是空气。独立存放在元数据组里，不与主体混排
//!   （主体保持纯粹的流式布局，掩码是索引结构，两者访问模式不同）。
//! - **平面汇总**：32 位整数，位 `z` 记录"平面 z 是否存在任何非空行"。
//! - **非空行列表**：紧凑定长数组，存放所有非空行的行号（`row = y + 32·z`，
//!   即（平面号, 平面内行号）编码对），外加计数。无序，删除用交换弹出，
//!   插入与删除均 O(1)。
//!
//! 这三层让区块上几乎所有内核的工作量从"正比于 32768 个体素"变为
//! "正比于实际内容"。
//!
//! ## 更新纪律
//!
//! 行掩码与主体在**同一个事务内**增量维护（见 [`super::edit`]）：写入体素 →
//! 改主体单元 → 按新符号是否为零置位/清除行掩码 → 行发生"空↔非空"转变则
//! 更新非空行列表 → 平面发生转变则更新平面汇总。全部 O(1)，从不扫描。

use crate::consts::*;

/// 非空行列表：所有非空行的行号（`row = y + 32·z`），无序，交换弹出删除。
///
/// 每行在 `pos` 数组中记录其在 `rows` 内的下标，`u16::MAX` 为"不在列表中"哨兵；
/// 因此 `contains`/插入/删除全部 O(1)。
#[derive(Clone, PartialEq, Eq)]
pub struct NonEmptyRows {
    rows: [u16; ROWS],
    pos: [u16; ROWS],
    len: u16,
}

impl Default for NonEmptyRows {
    fn default() -> Self {
        Self::new()
    }
}

impl NonEmptyRows {
    /// 空列表。
    pub const fn new() -> Self {
        Self {
            rows: [0; ROWS],
            pos: [u16::MAX; ROWS],
            len: 0,
        }
    }

    /// 非空行数。
    #[inline]
    pub fn len(&self) -> usize {
        self.len as usize
    }

    /// 是否为空（无任何非空行）。
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// 行号是否在列表中（该行是否非空）。
    #[inline]
    pub fn contains(&self, row: usize) -> bool {
        self.pos[row] != u16::MAX
    }

    /// 迭代所有非空行的行号。
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        self.rows[..self.len as usize].iter().map(|&r| r as usize)
    }

    /// 追加（调用方保证该行不在列表中）。
    #[inline]
    pub(crate) fn push(&mut self, row: usize) {
        debug_assert!((self.len as usize) < ROWS, "非空行列表溢出");
        let i = self.len as usize;
        self.rows[i] = row as u16;
        self.pos[row] = i as u16;
        self.len += 1;
    }

    /// 交换弹出移除（调用方保证该行在列表中）。
    #[inline]
    pub(crate) fn remove(&mut self, row: usize) {
        debug_assert!(self.contains(row), "移除不在列表中的行");
        let i = self.pos[row] as usize;
        let last = (self.len - 1) as usize;
        let moved = self.rows[last] as usize;
        self.rows[i] = moved as u16;
        self.pos[moved] = i as u16;
        self.pos[row] = u16::MAX;
        self.len -= 1;
    }
}

impl core::fmt::Debug for NonEmptyRows {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("NonEmptyRows")
            .field("len", &self.len())
            .field("rows", &self.iter().collect::<Vec<_>>())
            .finish()
    }
}

/// 行掩码层：1024 行掩码 + 平面汇总 + 非空行列表 + 每平面非空行计数。
///
/// `plane_count` 是平面汇总的 O(1) 记账手段（行"空↔非空"转变时同步增删，
/// 计数在 0↔1 边界翻转平面汇总位），不属于外部可见语义。
#[derive(Clone, PartialEq, Eq)]
pub struct RowMaskLayer {
    rows: [u32; ROWS],
    plane_summary: u32,
    nonempty: NonEmptyRows,
    plane_count: [u8; PLANES],
}

impl Default for RowMaskLayer {
    fn default() -> Self {
        Self {
            rows: [0; ROWS],
            plane_summary: 0,
            nonempty: NonEmptyRows::new(),
            plane_count: [0; PLANES],
        }
    }
}

impl RowMaskLayer {
    /// 行掩码（行号 `row = y + 32·z`）。
    #[inline]
    pub fn row_mask(&self, row: usize) -> u32 {
        self.rows[row]
    }

    /// 行掩码（按坐标）。
    #[inline]
    pub fn row_mask_xy(&self, y: usize, z: usize) -> u32 {
        self.rows[row_index(y, z)]
    }

    /// 平面汇总：位 `z` = 平面 z 是否存在任何非空行。
    #[inline]
    pub fn plane_summary(&self) -> u32 {
        self.plane_summary
    }

    /// 平面 z 是否非空。
    #[inline]
    pub fn plane_nonempty(&self, z: usize) -> bool {
        (self.plane_summary >> z) & 1 != 0
    }

    /// 非空行列表。
    #[inline]
    pub fn nonempty_rows(&self) -> &NonEmptyRows {
        &self.nonempty
    }

    /// 整块是否全为空气。
    #[inline]
    pub fn all_empty(&self) -> bool {
        self.plane_summary == 0
    }

    /// 写入单个位：置位/清除行掩码 + 行空↔非空转变时维护非空行列表与平面汇总。
    /// 全部 O(1)。供编辑事务调用（与主体写入同一事务内）。
    #[inline]
    pub(crate) fn write_bit(&mut self, row: usize, x: usize, set: bool) {
        let bit = 1u32 << x;
        let was_nonempty = self.rows[row] != 0;
        if set {
            self.rows[row] |= bit;
        } else {
            self.rows[row] &= !bit;
        }
        let now_nonempty = self.rows[row] != 0;
        if was_nonempty != now_nonempty {
            let plane = row_plane(row);
            if now_nonempty {
                self.nonempty.push(row);
                self.plane_count[plane] += 1;
                if self.plane_count[plane] == 1 {
                    self.plane_summary |= 1u32 << plane;
                }
            } else {
                self.nonempty.remove(row);
                self.plane_count[plane] -= 1;
                if self.plane_count[plane] == 0 {
                    self.plane_summary &= !(1u32 << plane);
                }
            }
        }
    }

    /// 初始构建路径：直接以整行掩码标记一行非空（内部记账一步到位）。
    #[inline]
    pub(crate) fn mark_row_nonempty(&mut self, row: usize, mask: u32) {
        debug_assert!(mask != 0);
        self.rows[row] = mask;
        self.nonempty.push(row);
        let plane = row_plane(row);
        self.plane_count[plane] += 1;
        self.plane_summary |= 1u32 << plane;
    }
}

impl core::fmt::Debug for RowMaskLayer {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("RowMaskLayer")
            .field("plane_summary", &format_args!("{:#010x}", self.plane_summary))
            .field("nonempty_rows", &self.nonempty.len())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fresh_layer_is_empty() {
        let l = RowMaskLayer::default();
        assert!(l.all_empty());
        assert_eq!(l.plane_summary(), 0);
        assert!(l.nonempty_rows().is_empty());
        for row in 0..ROWS {
            assert_eq!(l.row_mask(row), 0);
        }
    }

    #[test]
    fn write_bit_tracks_lists() {
        let mut l = RowMaskLayer::default();
        // 行 0 = (y=0, z=0)，x=3。
        l.write_bit(0, 3, true);
        assert_eq!(l.row_mask(0), 1 << 3);
        assert!(l.nonempty_rows().contains(0));
        assert!(l.plane_nonempty(0));
        assert_eq!(l.nonempty_rows().len(), 1);

        // 同 x 重复置位：幂等。
        l.write_bit(0, 3, true);
        assert_eq!(l.nonempty_rows().len(), 1);

        // 另一行：平面 5。
        l.write_bit(row_index(2, 5), 0, true);
        assert!(l.plane_nonempty(5));
        assert_eq!(l.nonempty_rows().len(), 2);

        // 清掉第一行最后一个位 → 行变空，从列表移除；平面 0 汇总清位。
        l.write_bit(0, 3, false);
        assert_eq!(l.row_mask(0), 0);
        assert!(!l.nonempty_rows().contains(0));
        assert!(!l.plane_nonempty(0));
        assert_eq!(l.nonempty_rows().len(), 1);

        // 平面 5 仍有行，汇总位保留。
        assert!(l.plane_nonempty(5));
    }

    #[test]
    fn swap_removal_in_nonempty_list() {
        let mut l = RowMaskLayer::default();
        for (y, z) in [(0, 0), (1, 0), (2, 0), (3, 0)] {
            l.write_bit(row_index(y, z), 0, true);
        }
        assert_eq!(l.nonempty_rows().len(), 4);
        // 移除中间行 (1,0)：交换弹出移动末尾行 (3,0) 到其位置。
        l.write_bit(row_index(1, 0), 0, false);
        assert!(!l.nonempty_rows().contains(row_index(1, 0)));
        assert!(l.nonempty_rows().contains(row_index(3, 0)));
        assert!(l.nonempty_rows().contains(row_index(0, 0)));
        assert!(l.nonempty_rows().contains(row_index(2, 0)));
        assert_eq!(l.nonempty_rows().len(), 3);
    }
}

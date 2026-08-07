//! 不可变源段与延迟回收（PLAN §7.4）。
//!
//! GPU 上传使用不可变源段：新段发布后旧段数据**不被覆盖**（旧段仍可被
//! 引用），回收由真实 submission 完成序号驱动（Phase 2 用 CPU completion
//! 模拟）。碎片整理只改变物理段地址，不改变逻辑顺序、记录内容和版本。

use std::collections::BTreeMap;
use std::sync::Arc;

/// 段 ID（单调递增分配）。
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct SegmentId(pub u32);

/// GPU submission 完成序号（延迟回收基准；Phase 2 CPU 模拟）。
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct SubmissionId(pub u64);

/// 不可变源段：发布后数据不再变动。
#[derive(Clone, Debug)]
pub struct ImmutableSegment<T> {
    /// 段 ID。
    pub id: SegmentId,
    /// 段数据（不可变）。
    pub data: Arc<[T]>,
    /// 逻辑顺序（插入序；碎片整理后保持不变）。
    pub logical_order: u64,
    /// 创建时版本。
    pub created_revision: u64,
    /// 标记在指定 submission 完成后可回收（`None` = 尚未标记）。
    pub retire_after: Option<SubmissionId>,
}

/// 源段竞技场：插入 / 引用 / 延迟回收 / 碎片整理。
pub struct StripeSourceArena<T> {
    /// 段表（按 ID）。
    pub segments: BTreeMap<SegmentId, ImmutableSegment<T>>,
    next_id: u32,
    next_logical_order: u64,
}

impl<T> Default for StripeSourceArena<T> {
    fn default() -> Self {
        Self {
            segments: BTreeMap::new(),
            next_id: 0,
            next_logical_order: 0,
        }
    }
}

/// 碎片整理报告。
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct CompactReport {
    /// 整理前段数。
    pub segments_before: usize,
    /// 整理后段数。
    pub segments_after: usize,
    /// 被合并的旧段数。
    pub merged: usize,
}

impl<T> StripeSourceArena<T> {
    /// 空竞技场。
    pub fn new() -> Self {
        Self::default()
    }

    /// 插入不可变段（返回新段 ID；旧段不受影响）。
    pub fn insert(&mut self, data: Arc<[T]>, created_revision: u64) -> SegmentId {
        let id = SegmentId(self.next_id);
        self.next_id += 1;
        let order = self.next_logical_order;
        self.next_logical_order += 1;
        self.segments.insert(
            id,
            ImmutableSegment {
                id,
                data,
                logical_order: order,
                created_revision,
                retire_after: None,
            },
        );
        id
    }

    /// 按 ID 取段（不存在 → `None`）。
    #[inline]
    pub fn get(&self, id: SegmentId) -> Option<&ImmutableSegment<T>> {
        self.segments.get(&id)
    }

    /// 标记段在指定 submission 完成后可回收。
    ///
    /// 只影响回收时机，**不**改变段内容或逻辑顺序；新段发布后旧段仍可被
    /// 引用（PLAN Phase 2 退出条件：旧段不在逻辑上被覆盖）。
    pub fn retire_after(&mut self, id: SegmentId, after: SubmissionId) -> bool {
        match self.segments.get_mut(&id) {
            Some(seg) => {
                seg.retire_after = Some(after);
                true
            }
            None => false,
        }
    }

    /// 回收 `completed` 及更早 submission 标记的段（返回被回收的 ID）。
    ///
    /// Phase 2 CPU 模拟：调用方以 CPU completion 序号驱动；GPU 就绪后由
    /// 真实 submission 完成序号驱动。
    pub fn collect_retired(&mut self, completed: SubmissionId) -> Vec<SegmentId> {
        let mut ids = Vec::new();
        self.segments.retain(|id, seg| {
            let retire = match seg.retire_after {
                Some(a) => a <= completed,
                None => false,
            };
            if retire {
                ids.push(*id);
            }
            !retire
        });
        ids
    }

    /// 碎片整理：段数或碎片率超过阈值时，按逻辑顺序把段合并为新的连续段。
    ///
    /// 只改变物理段地址（新 ID），**不改变**逻辑顺序、记录内容和版本；旧段
    /// 标记为可立即回收（CPU 模拟——真实路径应等 GPU submission 完成）。
    /// 阈值语义：`segments.len() > max(2, threshold * 元素总数)` 时整理。
    pub fn compact(&mut self, threshold: f32) -> CompactReport
    where
        T: Clone,
    {
        let segments_before = self.segments.len();
        if segments_before < 2 {
            return CompactReport {
                segments_before,
                segments_after: segments_before,
                merged: 0,
            };
        }
        let total_elements: usize = self.segments.values().map(|s| s.data.len()).sum();
        let threshold_count = (threshold * total_elements as f32).max(2.0) as usize;
        if segments_before <= threshold_count {
            return CompactReport {
                segments_before,
                segments_after: segments_before,
                merged: 0,
            };
        }
        // 按逻辑顺序合并为一个大段。
        let mut sorted: Vec<ImmutableSegment<T>> = self.segments.values().cloned().collect();
        sorted.sort_by_key(|s| s.logical_order);
        let old_count = sorted.len();
        let mut merged_data: Vec<T> = Vec::with_capacity(total_elements);
        let revision = sorted.last().map_or(0, |s| s.created_revision);
        for seg in &sorted {
            merged_data.extend(seg.data.iter().cloned());
        }
        let new_id = self.insert(Arc::from(merged_data), revision);
        // 旧段标记为可回收（CPU 模拟）。
        for seg in sorted {
            if seg.id != new_id {
                self.retire_after(seg.id, SubmissionId(0));
            }
        }
        CompactReport {
            segments_before,
            segments_after: self.segments.len(),
            merged: old_count,
        }
    }

    /// 段数。
    #[inline]
    pub fn len(&self) -> usize {
        self.segments.len()
    }

    /// 是否空。
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.segments.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 旧段不会在逻辑上被覆盖；新段发布后旧段仍可被引用（退出条件）。
    #[test]
    fn old_segments_not_overwritten() {
        let mut arena = StripeSourceArena::<u32>::new();
        let id1 = arena.insert(Arc::from([1u32, 2, 3]), 1);
        let id2 = arena.insert(Arc::from([4u32, 5]), 1);
        // 新段发布后旧段内容不变（不被覆盖）。
        assert_eq!(arena.get(id1).unwrap().data.as_ref(), &[1, 2, 3]);
        assert_eq!(arena.get(id2).unwrap().data.as_ref(), &[4, 5]);
        // 逻辑顺序递增（插入序）。
        assert!(arena.get(id1).unwrap().logical_order < arena.get(id2).unwrap().logical_order);
        assert_eq!(arena.get(id1).unwrap().created_revision, 1);
        // 未达 submission 不回收。
        arena.retire_after(id1, SubmissionId(5));
        assert!(arena.collect_retired(SubmissionId(4)).is_empty());
        assert!(arena.get(id1).is_some());
        // 到达 submission 回收。
        assert_eq!(arena.collect_retired(SubmissionId(5)), vec![id1]);
        assert!(arena.get(id1).is_none());
        assert!(arena.get(id2).is_some());
        // 未标记的段永不回收（即使 submission 很大）。
        assert!(arena.collect_retired(SubmissionId(u64::MAX)).is_empty());
        assert!(arena.get(id2).is_some());
    }

    /// 碎片整理：按逻辑顺序合并为连续段，旧段延迟回收。
    #[test]
    fn compact_merges_small_segments_by_logical_order() {
        let mut arena = StripeSourceArena::<u32>::new();
        let ids: Vec<SegmentId> = (0..5u32)
            .map(|i| arena.insert(Arc::from([i * 10, i * 10 + 1]), 1))
            .collect();
        let report = arena.compact(0.01);
        assert_eq!(report.merged, 5, "全部旧段被合并");
        assert_eq!(report.segments_before, 5);
        // 新段包含全部数据（按逻辑顺序），内容不变。
        let live_data: Vec<u32> = arena
            .segments
            .values()
            .filter(|s| s.retire_after.is_none())
            .map(|s| s.data.to_vec())
            .next()
            .expect("合并后 1 个存活段");
        assert_eq!(
            live_data,
            (0..5).flat_map(|i| [i * 10, i * 10 + 1]).collect::<Vec<_>>(),
            "合并段内容 = 全部旧段按逻辑顺序拼接"
        );
        // 旧段标记回收（CPU 模拟：SubmissionId(0)），回收顺序 = 段 ID 序。
        let retired = arena.collect_retired(SubmissionId(0));
        assert_eq!(retired, ids);
        assert_eq!(arena.len(), 1);
    }

    /// 低碎片率不触发整理。
    #[test]
    fn compact_skips_low_fragmentation() {
        let mut arena = StripeSourceArena::<u32>::new();
        arena.insert(Arc::from([1u32; 100]), 1);
        arena.insert(Arc::from([2u32; 100]), 1);
        // 2 段 / 200 元素，阈值 0.5 → 2 <= 100 → 不整理。
        let report = arena.compact(0.5);
        assert_eq!(report.segments_before, 2);
        assert_eq!(arena.len(), 2, "低碎片率不应整理");
    }
}

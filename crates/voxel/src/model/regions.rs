//! 大实体容器：**区域哈希表 + 平铺区域瓦片**（设计报告 §3）。
//!
//! ```text
//! RegionTable
//! ├─ 哈希表: RegionCoord → Region      ← 粒度 8 区块（256 体素）
//! │    RegionCoord 保留完整坐标，不使用对外兼容编码 RegionKey
//! ├─ 非空区块总数（occupied_blocks）
//! └─ Region（仅非全空区域才实例化）
//!      ├─ 槽位数组: Box<[Slot; 512]>   ← 8×8×8 平铺，纯下标寻址
//!      └─ 非空槽计数（occupied；0 = 整区域折叠移除）
//! ```
//!
//! 哈希只发生在区域级（条目少、粒度粗）；区域内零哈希——槽位下标 = 三次
//! 移位。空区域折叠（§3.1）：区域内 512 槽全空时整个 `Region` 从表移除，
//! 判定由 `occupied` 计数 O(1) 完成。

use core::hash::{BuildHasherDefault, Hash, Hasher};
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::sync::Arc;

use crate::STORAGE_REGION_BLOCKS_AXIS;
use crate::model::Storage;
use crate::model::coord::{I3, MixHasher, mix};
use crate::model::slot::Slot;

/// 区域每轴区块数（8）。
pub(crate) const REGION_BLOCKS: i32 = STORAGE_REGION_BLOCKS_AXIS as i32;
/// 区域槽位数（8³ = 512）。
pub(crate) const REGION_SLOTS: usize =
    STORAGE_REGION_BLOCKS_AXIS * STORAGE_REGION_BLOCKS_AXIS * STORAGE_REGION_BLOCKS_AXIS;

/// 平铺区域瓦片：8×8×8 = 512 槽，纯下标寻址。
#[derive(Clone, Debug)]
pub(crate) struct Region {
    /// 槽位数组（行主序 x 最快）。
    slots: Box<[Slot; REGION_SLOTS]>,
    /// 非空槽计数（0 = 整区域可折叠移除）。
    occupied: u16,
}

impl Region {
    /// 全空区域。
    pub(crate) fn empty() -> Self {
        Self {
            slots: Box::new(core::array::from_fn(|_| Slot::Empty)),
            occupied: 0,
        }
    }

    /// 区域内槽位下标（`local` 须已 `& 7`）。
    #[inline]
    pub(crate) fn slot_index(local: I3) -> usize {
        (local.x as usize)
            + REGION_BLOCKS as usize
                * ((local.y as usize) + REGION_BLOCKS as usize * (local.z as usize))
    }

    /// 槽位引用。
    #[inline]
    pub(crate) fn slot(&self, local: I3) -> &Slot {
        &self.slots[Self::slot_index(local)]
    }

    /// 槽位可变引用。
    #[inline]
    pub(crate) fn slot_mut(&mut self, local: I3) -> &mut Slot {
        let i = Self::slot_index(local);
        &mut self.slots[i]
    }

    /// 重扫 512 槽，返回非空槽计数（consolidate 时调用）。
    pub(crate) fn recount(&mut self) -> u16 {
        let n = self.slots.iter().filter(|s| !s.is_empty()).count();
        self.occupied = n as u16;
        self.occupied
    }
}

/// 区域表内部键；相等性比较完整的三个有符号坐标。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RegionCoord(I3);

impl Hash for RegionCoord {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        let [x, y, z] = self.0.to_array().map(|axis| u64::from(axis as u32));
        // 先混合 x/y 的全部位，再纳入 z；MixHasher 对结果做最终混合。
        state.write_u64(mix((x << 32) | y) ^ z);
    }
}

/// 区域哈希表（两级稀疏结构的第一级）。
///
/// 区域以 `Arc<Region>` 共享（设计报告 §3.1"读者快照的是 Arc 引用"）：
/// 未编辑区域在版本间零拷贝共享；编辑走 `Arc::make_mut`（首次 touch 时
/// 深拷贝 8.2 KiB，之后独占修改）。
#[derive(Clone, Debug)]
pub(crate) struct RegionTable {
    /// 区域键 → 区域（仅非全空区域实例化；`Arc` 跨版本共享）。
    regions: HashMap<RegionCoord, Arc<Region>, BuildHasherDefault<MixHasher>>,
    /// 本事务 touch 过的区域键（consolidate 的重扫范围）。
    touched: Vec<RegionCoord>,
    /// 非空区块总数（发布时由 [`Self::consolidate`] 重算）。
    occupied_blocks: u32,
}

impl RegionTable {
    /// 空工作表：`occupied_blocks` 继承 base（consolidate 会重算）。
    pub(crate) fn from_storage(base: &Storage) -> Self {
        Self {
            regions: HashMap::default(),
            touched: Vec::new(),
            occupied_blocks: base.occupied_blocks(),
        }
    }

    /// 非空区块总数。
    #[inline]
    pub(crate) fn occupied_blocks(&self) -> u32 {
        self.occupied_blocks
    }

    /// 区域引用（不存在返回 `None`）。
    #[inline]
    pub(crate) fn region(&self, coord: I3) -> Option<&Region> {
        self.regions.get(&RegionCoord(coord)).map(Arc::as_ref)
    }

    /// 区域数（调试/剪枝；当前仅测试与诊断使用）。
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn region_count(&self) -> usize {
        self.regions.len()
    }

    /// 区域槽位可变引用：**懒拷贝 COW**——首次 touch 时把 base 区域以
    /// `Arc` 引入（未编辑区域跨版本共享），再 `make_mut` 独占（首次编辑
    /// 深拷贝 8.2 KiB）；后续编辑零拷贝。
    pub(crate) fn region_mut(&mut self, coord: I3, base: &Storage) -> &mut Region {
        let rk = RegionCoord(coord);
        let arc = match self.regions.entry(rk) {
            Entry::Occupied(e) => e.into_mut(),
            Entry::Vacant(e) => {
                let arc = match base {
                    Storage::RegionTable(rt) => rt
                        .regions
                        .get(&rk)
                        .cloned()
                        .unwrap_or_else(|| Arc::new(Region::empty())),
                    _ => Arc::new(Region::empty()),
                };
                self.touched.push(rk);
                e.insert(arc)
            }
        };
        Arc::make_mut(arc)
    }

    /// 发布前合并：把 base 中**本事务未 touch** 的区域以 `Arc` 共享并入
    /// 工作表（O(区域数) 的 Arc 克隆，内容零拷贝）——保证新版本是完整表。
    pub(crate) fn merge_base(&mut self, base: &Storage) {
        if let Storage::RegionTable(base_rt) = base {
            for (rk, region) in &base_rt.regions {
                if !self.regions.contains_key(rk) {
                    self.regions.insert(*rk, Arc::clone(region));
                }
            }
        }
    }

    /// 发布结算：重扫 touched 区域（`make_mut` 独占后 recount）、折叠空
    /// 区域、全量求和校正总数。未 touch 区域已由 [`Self::merge_base`] 并入
    /// 且 occupied 为 base 值，直接计入。
    pub(crate) fn consolidate(&mut self) {
        for rk in self.touched.drain(..) {
            let empty = {
                let region = match self.regions.get_mut(&rk) {
                    Some(r) => r,
                    None => continue,
                };
                let region = Arc::make_mut(region);
                region.recount();
                region.occupied == 0
            };
            if empty {
                self.regions.remove(&rk);
            }
        }
        self.occupied_blocks = self.regions.values().map(|r| u32::from(r.occupied)).sum();
    }

    /// 顺序遍历非空槽（区域迭代 + 区域内顺序扫；回调 `(区块坐标, &Slot)`）。
    pub(crate) fn for_each_block(&self, mut f: impl FnMut(I3, &Slot)) {
        for (rk, region) in &self.regions {
            let base = rk.0 * REGION_BLOCKS;
            for (i, slot) in region.slots.iter().enumerate() {
                if !slot.is_empty() {
                    let local = I3::new(
                        (i & (REGION_BLOCKS as usize - 1)) as i32,
                        ((i >> 3) & (REGION_BLOCKS as usize - 1)) as i32,
                        (i >> 6) as i32,
                    );
                    f(base + local, slot);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 单元测试
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Storage;
    use crate::model::coord::Aabb;
    use crate::model::slab::Slab;
    use crate::model::slot::Slot;
    use crate::symbol::FullSymbol;
    use core::hash::BuildHasher;

    #[test]
    fn region_hash_mixes_all_axes_and_legacy_period_bits() {
        let hasher = BuildHasherDefault::<MixHasher>::default();
        let hash = |p| hasher.hash_one(RegionCoord(p));
        let base = I3::new(-12, 34, -56);
        let h = hash(base);
        for axis in [I3::X, I3::Y, I3::Z] {
            assert_ne!(h, hash(base + axis));
            assert_ne!(h, hash(base - axis * (1 << 21)));
        }
    }

    #[test]
    fn region_slot_index_row_major() {
        assert_eq!(Region::slot_index(I3::new(0, 0, 0)), 0);
        assert_eq!(Region::slot_index(I3::new(7, 0, 0)), 7);
        assert_eq!(Region::slot_index(I3::new(0, 1, 0)), 8);
        assert_eq!(Region::slot_index(I3::new(0, 0, 1)), 64);
        assert_eq!(Region::slot_index(I3::new(7, 7, 7)), 511);
    }

    #[test]
    fn region_recount_and_empty() {
        let mut r = Region::empty();
        assert_eq!(r.occupied, 0);
        *r.slot_mut(I3::new(0, 0, 0)) = Slot::Uniform(FullSymbol::with_material(1));
        *r.slot_mut(I3::new(7, 7, 7)) = Slot::Uniform(FullSymbol::with_material(2));
        assert_eq!(r.recount(), 2);
        // 清空 → 0（折叠判定）。
        *r.slot_mut(I3::new(0, 0, 0)) = Slot::Empty;
        *r.slot_mut(I3::new(7, 7, 7)) = Slot::Empty;
        assert_eq!(r.recount(), 0);
    }

    /// 构造测试用区域表（base 只读借用）。
    fn table_with(base: &Storage) -> RegionTable {
        RegionTable::from_storage(base)
    }

    #[test]
    fn lazy_region_clone_from_base() {
        // base：区域 (0,0,0) 有两个槽。
        let mut base_region = Region::empty();
        *base_region.slot_mut(I3::new(1, 0, 0)) = Slot::Uniform(FullSymbol::with_material(1));
        let mut base_rt = RegionTable::from_storage(&Storage::Slab(Slab::empty()));
        base_rt
            .regions
            .insert(RegionCoord(I3::ZERO), Arc::new(base_region));
        base_rt.occupied_blocks = 1;
        let base = Storage::RegionTable(base_rt);

        let mut work = table_with(&base);
        // 懒克隆：touch 已存在的区域 → 内容继承。
        let rk = I3::ZERO;
        {
            let r = work.region_mut(rk, &base);
            assert!(matches!(r.slot(I3::new(1, 0, 0)), Slot::Uniform(_)));
            *r.slot_mut(I3::new(1, 0, 0)) = Slot::Empty; // 修改不波及 base
        }
        assert!(work.regions.contains_key(&RegionCoord(rk)));
        // base 未受影响。
        if let Storage::RegionTable(rt) = &base {
            assert!(matches!(
                rt.region(rk).unwrap().slot(I3::new(1, 0, 0)),
                Slot::Uniform(_)
            ));
        }
        // 新增区域：base 无 → 空区域。
        let rk2 = I3::new(1, 0, 0);
        assert!(work.region_mut(rk2, &base).occupied == 0);
    }

    #[test]
    fn consolidate_incremental_delta() {
        // base：区域 A 有 2 槽、区域 B 有 1 槽；总数 3。
        let mut base_rt = RegionTable::from_storage(&Storage::Slab(Slab::empty()));
        let mut a = Region::empty();
        *a.slot_mut(I3::new(0, 0, 0)) = Slot::Uniform(FullSymbol::with_material(1));
        *a.slot_mut(I3::new(1, 0, 0)) = Slot::Uniform(FullSymbol::with_material(1));
        a.occupied = 2;
        let mut b = Region::empty();
        *b.slot_mut(I3::new(0, 0, 0)) = Slot::Uniform(FullSymbol::with_material(2));
        b.occupied = 1;
        base_rt.regions.insert(RegionCoord(I3::ZERO), Arc::new(a));
        base_rt
            .regions
            .insert(RegionCoord(I3::new(1, 0, 0)), Arc::new(b));
        base_rt.occupied_blocks = 3;
        let base = Storage::RegionTable(base_rt);

        let mut work = table_with(&base);
        // touch 区域 A：清空 2 槽 → occupied 0 → 折叠移除；delta = -2。
        let rk_a = I3::ZERO;
        {
            let r = work.region_mut(rk_a, &base);
            *r.slot_mut(I3::new(0, 0, 0)) = Slot::Empty;
            *r.slot_mut(I3::new(1, 0, 0)) = Slot::Empty;
        }
        // touch 区域 B：加 1 槽 → occupied 2；delta = +1。
        let rk_b = I3::new(1, 0, 0);
        {
            let r = work.region_mut(rk_b, &base);
            *r.slot_mut(I3::new(1, 0, 0)) = Slot::Uniform(FullSymbol::with_material(2));
        }
        work.merge_base(&base);
        work.consolidate();
        assert_eq!(
            work.occupied_blocks(),
            2,
            "A 折叠（-2）、B 加一（+1）→ 3-2+1"
        );
        assert!(
            !work.regions.contains_key(&RegionCoord(rk_a)),
            "空区域必须折叠"
        );
        assert!(work.regions.contains_key(&RegionCoord(rk_b)));
    }

    #[test]
    fn traversal_and_aabb_from_slab_migration_shape() {
        // 构造一个"迁移后的"区域表：一个区域含两个均匀槽。
        let mut rt = RegionTable::from_storage(&Storage::Slab(Slab::empty()));
        let rk = RegionCoord(I3::ZERO);
        let mut region = Region::empty();
        *region.slot_mut(I3::new(0, 0, 0)) = Slot::Uniform(FullSymbol::with_material(1));
        *region.slot_mut(I3::new(5, 3, 2)) = Slot::Uniform(FullSymbol::with_material(2));
        region.occupied = 2;
        rt.regions.insert(rk, Arc::new(region));
        let storage = Storage::RegionTable(rt);

        // 遍历。
        let mut found: Vec<(I3, u32)> = Vec::new();
        storage.for_each_block(|b, s| found.push((b, s.occupied_voxels())));
        assert_eq!(found.len(), 2);
        assert!(found.contains(&(I3::new(0, 0, 0), 32_768)));
        assert!(found.contains(&(I3::new(5, 3, 2), 32_768)));

        // 区域表遍历的 AABB（供扫描重算）：均匀槽 = 整块。
        let mut acc: Option<Aabb> = None;
        storage.for_each_block(|b, s| {
            let ba = s.block_aabb(b);
            acc = Some(match acc {
                None => ba,
                Some(a) => a.union(ba),
            });
        });
        assert_eq!(
            acc,
            Some(Aabb {
                min: I3::new(0, 0, 0),
                max: I3::new(5 * 32 + 31, 3 * 32 + 31, 2 * 32 + 31),
            })
        );

        // 占位 slab 引用（防未使用警告）。
        let _ = Slab::empty();
    }
}

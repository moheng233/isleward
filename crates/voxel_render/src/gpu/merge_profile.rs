//! Merge 区域 profile 选择与区域划分（Phase C 第一切片）。
//!
//! 本模块是渲染侧入口：把空间实体的内容 AABB 变成合并 profile（薄封装
//! [`voxel::MergeProfile::from_aabb`]，实体级、内容无关），再把实体体素域
//! 划分成对齐 profile 边界的 merge 区域网格。
//!
//! **坐标系**：merge 区域坐标 = 体素坐标 `>> (BLOCK_SHIFT + region_shift)`，
//! 即 `floor(体素 / voxels_axis)`；对负坐标保持算术右移（floor）语义。这是
//! 渲染 profile 的区域换算，**不借用**存储层固定的 8 区块/区域换算
//! （PLAN §4.1：渲染代码使用 `MergeProfile`，不得使用 `I3Ops::region()`）。
//! 区域边界即合并硬边界（PLAN §7.2）。

use voxel::{Aabb, BLOCK_SHIFT, I3, MergeProfile, StorageKind};

/// 按实体内容 AABB 选择合并 profile（渲染层入口）。
///
/// 薄封装 [`voxel::MergeProfile::from_aabb`]；规则（按最大轴跨度选能容纳的
/// 最小 profile、`storage_kind` 当前不降级）见 voxel 侧文档。
#[inline]
pub fn select_profile(aabb: &Aabb, storage_kind: StorageKind) -> MergeProfile {
    MergeProfile::from_aabb(*aabb, storage_kind)
}

/// 把实体体素域按 `profile` 划分成 merge 区域网格。
///
/// 返回覆盖 `aabb` 全部体素的区域坐标集（区域坐标 = 体素坐标
/// `>> (BLOCK_SHIFT + region_shift)`，负坐标算术右移 floor）。首末区域由
/// `aabb.min/max` 直接推出，因此网格对齐 profile 边界且区域数量最小；各
/// 区域互不重叠，并集恰好覆盖 `aabb`。空盒返回空集。
pub fn merge_regions_for_aabb(aabb: &Aabb, profile: MergeProfile) -> Vec<I3> {
    if aabb.is_empty() {
        return Vec::new();
    }
    // 体素 → merge 区域总移位 = BLOCK_SHIFT（体素→区块）+ region_shift
    // （区块→区域）；等价于 floor(体素 / voxels_axis)。
    let shift = BLOCK_SHIFT as i32 + profile.region_shift() as i32;
    let splat = I3::splat(shift);
    let first = aabb.min >> splat;
    let last = aabb.max >> splat;
    let count = (last.x - first.x + 1) * (last.y - first.y + 1) * (last.z - first.z + 1);
    // Phase C 遗留风险①：count 为 i32 三轴乘积，超大实体（每轴 > 46340 体素）
    // 理论溢出为负值，`with_capacity(负值)` 会 panic。debug 构建下尽早捕获：
    // 1_000_000 区域 ≈ 每轴 100 区域（Profile32 下约 3200 体素/轴）已远超正常
    // 实体规模，超大实体应在 profile 选择层（`MergeProfile::from_aabb` 恒定
    // Profile256）就触发更早的防御。
    debug_assert!(
        (0..=1_000_000).contains(&count),
        "merge_regions_for_aabb：区域网格 {count}（first={first:?} last={last:?}）超出合理上界，疑似 i32 溢出"
    );
    let mut regions = Vec::with_capacity(count as usize);
    for z in first.z..=last.z {
        for y in first.y..=last.y {
            for x in first.x..=last.x {
                regions.push(I3::new(x, y, z));
            }
        }
    }
    regions
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 薄封装：`select_profile` 与 voxel 侧 `from_aabb` 结果一致。
    #[test]
    fn select_profile_delegates_to_voxel_rule() {
        // 跨度 (128, 16, 16) → 边界 128 → Profile128。
        let aabb = Aabb {
            min: I3::new(-10, -10, -10),
            max: I3::new(117, 5, 5),
        };
        assert_eq!(
            select_profile(&aabb, StorageKind::Slab),
            MergeProfile::from_aabb(aabb, StorageKind::Slab)
        );
        assert_eq!(
            select_profile(&aabb, StorageKind::Slab),
            MergeProfile::Profile128
        );
    }

    /// 小实体单区域：10³ 实体在 Profile32（区域边长 32 体素）下恰为一个区域。
    #[test]
    fn small_entity_is_single_region() {
        let aabb = Aabb {
            min: I3::new(0, 0, 0),
            max: I3::new(9, 9, 9),
        };
        let regions = merge_regions_for_aabb(&aabb, MergeProfile::Profile32);
        assert_eq!(regions, vec![I3::new(0, 0, 0)]);
    }

    /// 巨型实体多区域：300³ 实体在 Profile256（区域边长 256）下拆成 2×2×2
    /// 个区域，首尾区域为 (0,0,0) 与 (1,1,1)。
    #[test]
    fn huge_entity_splits_into_multiple_regions() {
        let aabb = Aabb {
            min: I3::ZERO,
            max: I3::new(299, 299, 299),
        };
        let regions = merge_regions_for_aabb(&aabb, MergeProfile::Profile256);
        assert_eq!(regions.len(), 8);
        assert!(regions.contains(&I3::ZERO));
        assert!(regions.contains(&I3::new(1, 1, 1)));
        // 无重复（区域坐标即体素 >> shift 的商，互异）。
        let mut seen = std::collections::HashSet::new();
        assert!(regions.iter().all(|r| seen.insert(*r)));
    }

    /// 跨区域边界：Profile64（区域边长 64）下体素 x=63 与 x=64 分属区域
    /// x=0 与 x=1，实体横跨边界时拆为多个区域且对齐 profile 边界。
    #[test]
    fn crossing_region_boundary_splits_region() {
        let aabb = Aabb {
            min: I3::new(63, 0, 0),
            max: I3::new(64, 0, 0),
        };
        let regions = merge_regions_for_aabb(&aabb, MergeProfile::Profile64);
        assert_eq!(regions, vec![I3::new(0, 0, 0), I3::new(1, 0, 0)]);
    }

    /// 负坐标区域：算术右移即 floor 除法，-1 >> 6 == -1（-1 体素落在区域
    /// -1，而非向零取整的 0）；(-1,-1,-1)..=(0,0,0) 覆盖 2×2×2 区域。
    #[test]
    fn negative_coordinates_floor_correctly() {
        let aabb = Aabb {
            min: I3::new(-1, -1, -1),
            max: I3::new(0, 0, 0),
        };
        let regions = merge_regions_for_aabb(&aabb, MergeProfile::Profile64);
        assert_eq!(regions.len(), 8);
        assert!(regions.contains(&I3::new(-1, -1, -1)));
        assert!(regions.contains(&I3::new(0, 0, 0)));
    }

    /// 空盒返回空集。
    #[test]
    fn empty_aabb_yields_no_regions() {
        assert!(merge_regions_for_aabb(&Aabb::EMPTY, MergeProfile::Profile256).is_empty());
    }

    /// 不变量（全遍历小实体）：区域互不重叠、每个区域与 aabb 相交、并集
    /// 恰好覆盖 aabb 的全部体素。
    #[test]
    fn regions_cover_aabb_exactly() {
        let cases = [
            (
                Aabb {
                    min: I3::new(-3, 2, -40),
                    max: I3::new(20, 30, 10),
                },
                MergeProfile::Profile32,
            ),
            (
                Aabb {
                    min: I3::new(-33, 0, -65),
                    max: I3::new(0, 63, 63),
                },
                MergeProfile::Profile64,
            ),
            (
                Aabb {
                    min: I3::new(64, 64, 64),
                    max: I3::new(191, 191, 191),
                },
                MergeProfile::Profile256,
            ),
        ];
        for (aabb, profile) in cases {
            let regions = merge_regions_for_aabb(&aabb, profile);
            let shift = BLOCK_SHIFT as i32 + profile.region_shift() as i32;
            let splat = I3::splat(shift);
            let side = profile.voxels_axis() as i32;

            // 无重复区域。
            let mut seen = std::collections::HashSet::new();
            assert!(regions.iter().all(|r| seen.insert(*r)), "存在重复区域");

            // 每个区域都触及 aabb（由 min/max 直接推出，必然相交）。
            for &r in &regions {
                let lo = r << splat;
                let hi = lo + I3::splat(side - 1);
                assert!(
                    hi.cmpge(aabb.min).all() && lo.cmple(aabb.max).all(),
                    "区域 {r:?} 体素域 [{lo:?}, {hi:?}] 与 aabb 不相交"
                );
            }

            // 并集覆盖：aabb 内每个体素都落在某个区域（体素 → 区域商唯一）。
            for z in aabb.min.z..=aabb.max.z {
                for y in aabb.min.y..=aabb.max.y {
                    for x in aabb.min.x..=aabb.max.x {
                        let r = I3::new(x, y, z) >> splat;
                        assert!(
                            regions.contains(&r),
                            "体素 ({x},{y},{z}) 未被任何区域覆盖（应属区域 {r:?}）"
                        );
                    }
                }
            }
        }
    }
}

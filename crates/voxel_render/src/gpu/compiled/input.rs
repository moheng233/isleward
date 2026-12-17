//! 权威 CPU 快照到 GPU Chunk8 编译输入。只组织原始符号、类别与变更范围。

use std::collections::{BTreeMap, BTreeSet};

use voxel::{BLOCK_SIZE, I3, ModelVersion, Slot, VoxelModel};

#[cfg(any(test, feature = "benchmarks"))]
pub(super) mod raw;
#[cfg(test)]
pub(super) use raw::build_batch;

const CHUNK_EDGE: i32 = 8;
const LAST: I3 = I3::splat(BLOCK_SIZE as i32 - 1);
pub(super) const PAGE_CHUNKS: i32 = 4;
const _: () = assert!(PAGE_CHUNKS * CHUNK_EDGE == BLOCK_SIZE as i32);

/// 页网格坐标，一个页恰是一个权威存储槽（32³ 体素）。
pub(super) type PageKey = [i32; 3];

/// 只枚举已存在的非空槽及其中有内容的 Chunk8，不展开模型 AABB。
/// 每页最多 64 个键，页内键为资产局部 Chunk8 网格坐标，x 最快。
pub(super) fn all_pages(snapshot: &ModelVersion) -> BTreeMap<PageKey, Vec<I3>> {
    let mut pages = BTreeMap::new();
    snapshot.for_each_block(|block, slot| {
        pages.insert(block.to_array(), chunks_in_slot(block, slot));
    });
    pages
}

/// 用于局部更新；空结果也有意义：该页应从候选快照移除。
pub(super) fn page_chunks(snapshot: &ModelVersion, page: PageKey) -> Vec<I3> {
    let block = I3::from_array(page);
    snapshot
        .block_slot(block)
        .map_or_else(Vec::new, |slot| chunks_in_slot(block, slot))
}

fn chunks_in_slot(block: I3, slot: &Slot) -> Vec<I3> {
    let mut mask = match slot {
        Slot::Empty => 0,
        Slot::Uniform(_) => u64::MAX,
        Slot::Chunk(dense) if dense.occupied() == BLOCK_SIZE.pow(3) as u32 => u64::MAX,
        Slot::Chunk(dense) => {
            // 每个 8×8 YZ 区带对应四个 Chunk8。只读已有占据掩码，不扫描主体。
            let mut mask = 0;
            for row in dense.nonempty_rows().iter() {
                let y = row % BLOCK_SIZE / CHUNK_EDGE as usize;
                let z = row / (BLOCK_SIZE * CHUNK_EDGE as usize);
                let shift = 4 * y + 16 * z;
                if (mask >> shift) & 0xf != 0xf {
                    let xs = dense.row_mask(row).to_le_bytes();
                    let group = u64::from(xs[0] != 0)
                        | (u64::from(xs[1] != 0) << 1)
                        | (u64::from(xs[2] != 0) << 2)
                        | (u64::from(xs[3] != 0) << 3);
                    mask |= group << shift;
                    if mask == u64::MAX {
                        break;
                    }
                }
            }
            mask
        }
    };
    let base = block * PAGE_CHUNKS;
    let mut chunks = Vec::with_capacity(mask.count_ones() as usize);
    while mask != 0 {
        let i = mask.trailing_zeros() as i32;
        chunks.push(base + I3::new(i & 3, (i >> 2) & 3, i >> 4));
        mask &= mask - 1;
    }
    chunks
}

/// 同一逻辑资产版本链上的页级变更。`None` 表示无法证明增量完整，须全量重建。
/// 本页无论新旧是否有内容都保留；编译只依赖轴邻，边角邻页无需连带重建。
pub(super) fn dirty_pages(
    model: &VoxelModel,
    snapshot: &ModelVersion,
    from: u64,
) -> Option<BTreeSet<PageKey>> {
    let mut pages = BTreeSet::new();
    let target = snapshot.version();
    if from == target {
        return Some(pages);
    }
    if from > target || target > model.version() {
        return None;
    }
    let journal = snapshot.journal();
    if from.checked_add(1) == Some(target) && journal.source_revision == from {
        return Some(journal_pages(snapshot));
    } else {
        // 版本环只保留块级并集，没有体素 AABB；每个变更块按整块保守传播。
        for block in model.dirty_blocks_between(from, snapshot)? {
            include_dirty(&mut pages, block, I3::ZERO, LAST);
        }
    }
    Some(pages)
}

pub(super) fn journal_pages(snapshot: &ModelVersion) -> BTreeSet<PageKey> {
    let mut pages = BTreeSet::new();
    for change in &snapshot.journal().changes {
        let (lo, hi) = if change.whole_block {
            (I3::ZERO, LAST)
        } else {
            (change.local_aabb.min, change.local_aabb.max)
        };
        include_dirty(&mut pages, change.block, lo, hi);
    }
    pages
}

/// Compare real symbols, not the volume of the journal's bounding box. A change
/// participates in the six axial neighbour reads, never a diagonal dependency.
pub(super) fn changed_chunks(base: &ModelVersion, next: &ModelVersion) -> BTreeSet<[i32; 3]> {
    let mut keys = BTreeSet::new();
    for change in &next.journal().changes {
        let origin = change.block * BLOCK_SIZE as i32;
        let lo = change.local_aabb.min;
        let hi = change.local_aabb.max;
        for z in lo.z..=hi.z {
            for y in lo.y..=hi.y {
                for x in lo.x..=hi.x {
                    let p = origin + I3::new(x, y, z);
                    if base.symbol_at(p) == next.symbol_at(p) {
                        continue;
                    }
                    let c = p >> I3::splat(3);
                    keys.insert(c.to_array());
                    for axis in 0..3 {
                        let side = match p[axis] & 7 {
                            0 => -1,
                            7 => 1,
                            _ => continue,
                        };
                        let mut neighbour = c.to_array();
                        neighbour[axis] += side;
                        keys.insert(neighbour);
                    }
                }
            }
        }
    }
    keys
}

fn include_dirty(pages: &mut BTreeSet<PageKey>, block: I3, lo: I3, hi: I3) {
    pages.insert(block.to_array());
    for axis in 0..3 {
        if lo[axis] == 0 {
            let mut neighbor = block.to_array();
            neighbor[axis] -= 1;
            pages.insert(neighbor);
        }
        if hi[axis] == LAST[axis] {
            let mut neighbor = block.to_array();
            neighbor[axis] += 1;
            pages.insert(neighbor);
        }
    }
}

#[cfg(test)]
mod tests;

//! 权威 CPU 快照到 GPU Chunk8 编译输入。只组织原始符号、类别与变更范围。

use std::collections::{BTreeMap, BTreeSet};

use voxel::surface_ir::codec::RenderClass;
use voxel::{BLOCK_SIZE, Chunk, I3, ModelVersion, Slot, Symbol, VoxelModel};

use super::super::scene_shared::mesh::{HALO_WORDS, cell_word, octant_word};

const CHUNK_EDGE: i32 = 8;
const HALO_EDGE: usize = 10;
const NODE_EDGE: i32 = 16;
const LAST: I3 = I3::splat(BLOCK_SIZE as i32 - 1);
pub(super) const PAGE_CHUNKS: i32 = 4;
const _: () = assert!(PAGE_CHUNKS * CHUNK_EDGE == BLOCK_SIZE as i32);
const _: () = assert!(HALO_WORDS == 1 + HALO_EDGE.pow(3));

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

#[derive(Default)]
pub(super) struct RawBatch {
    /// 每个 Chunk8 连续 `HALO_WORDS` 字：Node16 偏移头 + x-fast 10³ 样本。
    pub(super) halo: Vec<u32>,
    /// 每个记录的 Node16 原点，前三项是资产局部体素坐标，第四项为零。
    pub(super) origins: Vec<[i32; 4]>,
}

/// 调用方切分有界批次；记录和原点严格按传入的 Chunk8 网格键排列。
#[cfg(test)]
pub(super) fn build_batch(
    snapshot: &ModelVersion,
    chunks: &[I3],
    classes: &[RenderClass; 256],
) -> RawBatch {
    let mut batch = RawBatch::default();
    batch.refill(snapshot, chunks, classes);
    batch
}

impl RawBatch {
    /// 复用上一批的缓冲区。按页相邻排列的键共享本批至多 27 个槽查询结果。
    pub(super) fn refill(
        &mut self,
        snapshot: &ModelVersion,
        chunks: &[I3],
        classes: &[RenderClass; 256],
    ) {
        let words = chunks
            .len()
            .checked_mul(HALO_WORDS)
            .expect("Chunk8 batch input length overflow");
        self.halo.resize(words, 0);
        self.origins.clear();
        self.origins.reserve(chunks.len());
        let mut inputs = Neighborhood::new(snapshot, classes);
        let (records, remainder) = self.halo.as_chunks_mut::<HALO_WORDS>();
        debug_assert!(remainder.is_empty());
        for (&chunk, words) in chunks.iter().zip(records) {
            // 编译器的紧凑坐标已含 octant 的 0/8 偏移，因此给绘制的是 Node16 原点。
            let [x, y, z] = ((chunk >> I3::ONE) * NODE_EDGE).to_array();
            self.origins.push([x, y, z, 0]);
            words[0] = octant_word(chunk.to_array());
            inputs.write(chunk, &mut words[1..]);
        }
    }
}

#[derive(Clone, Copy)]
enum Samples<'a> {
    Flat(u32),
    Dense(&'a Chunk),
}

struct Neighborhood<'a> {
    snapshot: &'a ModelVersion,
    class_words: [u32; 256],
    page: Option<I3>,
    slots: [Option<Samples<'a>>; 27],
}

impl<'a> Neighborhood<'a> {
    fn new(snapshot: &'a ModelVersion, classes: &[RenderClass; 256]) -> Self {
        Self {
            snapshot,
            class_words: classes.map(|class| cell_word(Symbol::AIR, class)),
            page: None,
            slots: [None; 27],
        }
    }

    fn source(&mut self, page: I3, offset: I3) -> Samples<'a> {
        let index = (13 + offset.x + 3 * offset.y + 9 * offset.z) as usize;
        if let Some(samples) = self.slots[index] {
            return samples;
        }
        let samples = match self.snapshot.block_slot(page + offset) {
            // 这里只读 CPU 权威快照；缺槽确认是空气，不是尚未驻留的 GPU 数据。
            None | Some(Slot::Empty) => Samples::Flat(self.class_words[0]),
            Some(Slot::Uniform(full)) => Samples::Flat(pack(full.symbol().0, &self.class_words)),
            Some(Slot::Chunk(dense)) => Samples::Dense(dense),
        };
        self.slots[index] = Some(samples);
        samples
    }

    fn write(&mut self, chunk: I3, output: &mut [u32]) {
        let page = chunk >> I3::splat(2);
        if self.page != Some(page) {
            self.page = Some(page);
            self.slots = [None; 27];
        }
        let [x, y, z] = (chunk & I3::splat(PAGE_CHUNKS - 1)).to_array();
        let center = self.source(page, I3::ZERO);
        let background = match center {
            Samples::Flat(value) => {
                output.fill(value);
                Some(value)
            }
            Samples::Dense(_) => None,
        };
        for &z in SPANS[z as usize] {
            for &y in SPANS[y as usize] {
                for &x in SPANS[x as usize] {
                    let offset = I3::new(x.block, y.block, z.block);
                    let samples = if offset == I3::ZERO {
                        center
                    } else {
                        self.source(page, offset)
                    };
                    match samples {
                        Samples::Flat(value) if background == Some(value) => (),
                        Samples::Flat(value) => {
                            for dz in z.dst..z.dst + z.len {
                                for dy in y.dst..y.dst + y.len {
                                    let start = halo_offset(x.dst, dy, dz);
                                    output[start..start + x.len].fill(value);
                                }
                            }
                        }
                        Samples::Dense(dense) => {
                            for dz in 0..z.len {
                                for dy in 0..y.len {
                                    let row = (z.src + dz) * BLOCK_SIZE + y.src + dy;
                                    let start = halo_offset(x.dst, y.dst + dy, z.dst + dz);
                                    encode_row(
                                        &dense.row(row)[x.src..x.src + x.len],
                                        &mut output[start..start + x.len],
                                        &self.class_words,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Span {
    block: i32,
    src: usize,
    dst: usize,
    len: usize,
}

const fn span(block: i32, src: usize, dst: usize, len: usize) -> Span {
    Span {
        block,
        src,
        dst,
        len,
    }
}

// 任选一轴：页内 Chunk8 索引 → halo 在 Block32 中的一到两段连续区间。
const SPANS: [&[Span]; PAGE_CHUNKS as usize] = [
    &[span(-1, 31, 0, 1), span(0, 0, 1, 9)],
    &[span(0, 7, 0, 10)],
    &[span(0, 15, 0, 10)],
    &[span(0, 23, 0, 9), span(1, 0, 9, 1)],
];

#[inline]
fn halo_offset(x: usize, y: usize, z: usize) -> usize {
    x + HALO_EDGE * (y + HALO_EDGE * z)
}

#[inline]
fn pack(raw: u16, class_words: &[u32; 256]) -> u32 {
    // 保留 Symbol 全部 16 位；材质 0 并不等于空气。
    u32::from(raw) | class_words[usize::from(Symbol(raw).material())]
}

#[inline]
fn encode_row(src: &[u16], dst: &mut [u32], class_words: &[u32; 256]) {
    let first = src[0];
    // 岛屿地层和墙体在 x 向常是等值段；只做一次分类并连续填充。
    if src[1..].iter().all(|&raw| raw == first) {
        dst.fill(pack(first, class_words));
    } else {
        for (out, &raw) in dst.iter_mut().zip(src) {
            *out = pack(raw, class_words);
        }
    }
}

#[cfg(test)]
mod tests;

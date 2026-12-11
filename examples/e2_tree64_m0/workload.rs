//! M0：调用方传入种子 24301 的默认岛地形快照（实体 1，不含载具）。
//! 每对事务从整岛所有非空 Brick4 中无放回抽样，每砖再随机选一个原非空体素。
//! 相邻事务先删后恢复；反序校验只颠倒单笔的写入顺序，复用同一份带和指纹。

use glam::IVec3;
use std::collections::HashMap;
use voxel::{BLOCK_SIZE, FullSymbol, ModelVersion, Slot, Symbol};

pub const COUNTS: [usize; 4] = [1, 4, 16, 256];
pub const WARMUP: usize = 24;
pub const SAMPLES: usize = 400;

const SEED: u64 = 24_301;
const EDGE: i32 = 4;
const BRICKS_PER_AXIS: usize = BLOCK_SIZE / EDGE as usize;
const BRICKS_PER_BLOCK: usize = BRICKS_PER_AXIS.pow(3);
const VOXELS_PER_BRICK: usize = (EDGE as usize).pow(3);

pub struct Tape {
    pub edits: Vec<Vec<(IVec3, Symbol)>>,
    pub fingerprint: u64,
    /// 删除事务中，原内容为同一完整方块符号的 Brick4 次数（含预热）。
    pub uniform_bricks: usize,
    /// 删除事务中，其余非空 Brick4 次数（含预热）。
    pub mixed_bricks: usize,
}

/// SplitMix64。种子为 `24301 ^ ((count as u64) << 32)`，不依赖存储顺序或哈希种子。
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, bound: usize) -> usize {
        let bound = bound as u64;
        let threshold = bound.wrapping_neg() % bound;
        loop {
            let product = u128::from(self.next()) * u128::from(bound);
            if product as u64 >= threshold {
                return (product >> 64) as usize;
            }
        }
    }
}

fn offset(index: usize, edge: usize) -> IVec3 {
    IVec3::new(
        (index % edge) as i32,
        (index / edge % edge) as i32,
        (index / edge / edge) as i32,
    )
}

fn pick_voxel(slot: &Slot, origin: IVec3, rng: &mut Rng) -> Option<(IVec3, Symbol, bool)> {
    if let Slot::Uniform(sym) = slot {
        let local = offset(rng.below(VOXELS_PER_BRICK), EDGE as usize);
        return Some((local, sym.symbol(), true));
    }
    let first = slot.read(origin);
    let mut uniform = FullSymbol::new(first).is_some();
    let mut occupied = [(IVec3::ZERO, Symbol::AIR); VOXELS_PER_BRICK];
    let mut len = 0;
    for i in 0..VOXELS_PER_BRICK {
        let local = offset(i, EDGE as usize);
        let symbol = slot.read(origin + local);
        uniform &= symbol == first;
        if !symbol.is_air() {
            occupied[len] = (local, symbol);
            len += 1;
        }
    }
    if len == 0 {
        return None;
    }
    let (local, symbol) = occupied[rng.below(len)];
    Some((local, symbol, uniform))
}

/// FNV-1a 64：先写档位、预热数、正式样本数；每笔先写长度，再依次写 x/y/z 和符号。
/// 计数及长度为 u32，坐标为 i32，符号为 u16，均按小端字节编码。
fn fingerprint(edits: &[Vec<(IVec3, Symbol)>], count: usize) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let mut write = |bytes: &[u8]| {
        for &byte in bytes {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
        }
    };
    for n in [count, WARMUP, SAMPLES] {
        write(&(n as u32).to_le_bytes());
    }
    for edit in edits {
        write(&(edit.len() as u32).to_le_bytes());
        for &(point, symbol) in edit {
            for axis in point.to_array() {
                write(&axis.to_le_bytes());
            }
            write(&symbol.0.to_le_bytes());
        }
    }
    hash
}

pub fn tape(source: &ModelVersion, count: usize) -> Tape {
    assert!(COUNTS.contains(&count), "不支持的 Brick4 档位：{count}");
    assert!(WARMUP.is_multiple_of(2) && SAMPLES.is_multiple_of(2));

    let mut blocks = Vec::with_capacity(source.occupied_blocks() as usize);
    source.for_each_block(|block, _| blocks.push(block));
    blocks.sort_unstable_by_key(|block| block.to_array());
    let blocks: Vec<_> = blocks
        .into_iter()
        .map(|block| (block * BLOCK_SIZE as i32, source.block_slot(block).unwrap()))
        .collect();

    let mut rng = Rng(SEED ^ ((count as u64) << 32));
    let mut edits = Vec::with_capacity(WARMUP + SAMPLES);
    let mut uniform_bricks = 0;
    let mut swaps = HashMap::new();
    for _ in 0..(WARMUP + SAMPLES) / 2 {
        // 候选索引按排序后的块、每块内 x 最快的 Brick4 坐标展开。
        // 稀疏 Fisher–Yates 只记录实际交换，拒绝空砖；不展开整岛候选表。
        swaps.clear();
        let mut remaining = blocks.len() * BRICKS_PER_BLOCK;
        let mut restore = Vec::with_capacity(count);
        while restore.len() < count {
            assert!(remaining != 0, "源模型不足 {count} 个非空 Brick4");
            let draw = rng.below(remaining);
            let index = swaps.remove(&draw).unwrap_or(draw);
            remaining -= 1;
            if draw != remaining {
                let tail = swaps.remove(&remaining).unwrap_or(remaining);
                swaps.insert(draw, tail);
            }

            let (base, slot) = blocks[index / BRICKS_PER_BLOCK];
            let origin = offset(index % BRICKS_PER_BLOCK, BRICKS_PER_AXIS) * EDGE;
            if let Some((local, symbol, uniform)) = pick_voxel(slot, origin, &mut rng) {
                restore.push((base + origin + local, symbol));
                uniform_bricks += usize::from(uniform);
            }
        }
        restore.sort_unstable_by_key(|&(point, _)| point.to_array());
        edits.push(
            restore
                .iter()
                .map(|&(point, _)| (point, Symbol::AIR))
                .collect(),
        );
        edits.push(restore);
    }
    Tape {
        fingerprint: fingerprint(&edits, count),
        uniform_bricks,
        mixed_bricks: edits.len() / 2 * count - uniform_bricks,
        edits,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use voxel::VoxelModel;

    #[test]
    fn paired_tapes_are_deterministic_and_reversible() {
        let mut model = VoxelModel::empty();
        let symbol = FullSymbol::with_material(20).symbol();
        let mut init = model.begin_edit();
        init.fill(IVec3::splat(-32), IVec3::splat(-1), symbol)
            .unwrap();
        init.fill(IVec3::ZERO, IVec3::new(31, 31, 2), symbol)
            .unwrap();
        init.publish();
        let source = model.snapshot();

        for count in COUNTS {
            let first = tape(&source, count);
            let second = tape(&source, count);
            assert_eq!(first.fingerprint, second.fingerprint);
            assert_eq!(first.edits, second.edits);
            assert_eq!(first.edits.len(), WARMUP + SAMPLES);
            assert_eq!(
                first.uniform_bricks + first.mixed_bricks,
                first.edits.len() / 2 * count
            );
            assert!(first.uniform_bricks > 0 && first.mixed_bricks > 0);
            for pair in first.edits.chunks_exact(2) {
                let mut bricks = HashSet::new();
                assert_eq!(pair[0].len(), count);
                assert_eq!(pair[1].len(), count);
                for (&(removed, air), &(restored, original)) in pair[0].iter().zip(&pair[1]) {
                    assert_eq!(removed, restored);
                    assert!(air.is_air());
                    assert!(!original.is_air());
                    assert_eq!(source.symbol_at(restored), original);
                    assert!(bricks.insert(removed.to_array().map(|axis| axis.div_euclid(EDGE))));
                }
            }
            let mut forward = model.clone();
            let mut reverse = model.clone();
            for writes in &first.edits[..2] {
                let mut a = forward.begin_edit();
                let mut b = reverse.begin_edit();
                for &(p, value) in writes {
                    a.set(p, value).unwrap();
                }
                for &(p, value) in writes.iter().rev() {
                    b.set(p, value).unwrap();
                }
                a.publish();
                b.publish();
                for &(p, value) in writes {
                    assert_eq!(forward.symbol_at(p), value);
                    assert_eq!(reverse.symbol_at(p), value);
                }
            }
            assert_eq!(forward.occupied_voxels(), source.occupied_voxels());
            assert_eq!(reverse.occupied_voxels(), source.occupied_voxels());
        }
    }
}

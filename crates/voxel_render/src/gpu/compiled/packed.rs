//! 无几何的 Chunk8 输入：批内共享原始 Brick4，设备端装配一格邻域。

use voxel::{BLOCK_SIZE, Chunk, I3, ModelVersion, Slot, Symbol, surface_ir::codec::RenderClass};

use super::{CompiledSceneError, draw::Draw};
use crate::gpu::scene_shared::mesh::cell_word;

const MACRO_CHUNKS: I3 = I3::new(16, 16, 8);
const BRICK_EDGE: usize = 4;
const SLOT_BRICKS: i32 = (BLOCK_SIZE / BRICK_EDGE) as i32;
const COVER_EDGE: i32 = 4; // Chunk8 占两砖，正负各多一砖（含棱角）。
const DENSE_WORDS: usize = BRICK_EDGE.pow(3) / 2;
const HEADER_WORDS: usize = 4;
pub(super) const DIRECTORY_START: usize = HEADER_WORDS + 256;
const DENSE_TAG: u32 = 1 << 31;
const UNRESIDENT: u32 = u32::MAX;
const NEEDED: u32 = 1 << 16; // 只在 CPU 标记覆盖，既非 u16 也非有效 payload 引用。
const _: () =
    assert!(DIRECTORY_START + 34 * 34 * 18 * (1 + DENSE_WORDS) < (DENSE_TAG - 1) as usize);

#[derive(Default)]
pub(super) struct PackedBatch {
    /// 尺寸和目录字数、按材质的类别位、x-fast 目录、稠密砖 payload。
    pub(super) words: Vec<u32>,
    /// Node16 体素原点，w = Chunk8 起始砖的目录索引 << 3 | octant。
    pub(super) origins: Vec<[i32; 4]>,
}

impl PackedBatch {
    /// Page-independent inputs use disjoint 4³ brick tiles. Only the directory
    /// coordinates are virtual; the asset's Node16 origin stays unchanged.
    pub(super) fn tiled<'a>(
        &mut self,
        input: impl Iterator<Item = (&'a ModelVersion, I3)>,
        n: usize,
        classes: &[RenderClass; 256],
    ) -> Result<(), CompiledSceneError> {
        let size = I3::new(
            n.min(8) as i32,
            n.div_ceil(8).min(8) as i32,
            n.div_ceil(64) as i32,
        ) * 4;
        let grid = Grid {
            base: I3::ZERO,
            size,
        };
        self.words.clear();
        self.origins.clear();
        self.words
            .resize(DIRECTORY_START + grid.count(), UNRESIDENT);
        self.words[..4].copy_from_slice(&[
            size.x as u32,
            size.y as u32,
            size.z as u32,
            grid.count() as u32,
        ]);
        for (dst, &class) in self.words[4..DIRECTORY_START].iter_mut().zip(classes) {
            *dst = cell_word(Symbol::AIR, class);
        }
        let mut previous: Option<(&ModelVersion, I3, I3)> = None;
        for (i, (snapshot, chunk)) in input.enumerate() {
            Draw::chunk_origin(chunk.to_array())
                .map_err(|e| CompiledSceneError::new(e.to_string()))?;
            let tile = I3::new((i % 8) as i32, (i / 8 % 8) as i32, (i / 64) as i32) * 4;
            let center = tile + I3::ONE;
            let [x, y, z] = (chunk.div_euclid(I3::splat(2)) * 16).to_array();
            let [a, b, c] = chunk.rem_euclid(I3::splat(2)).to_array();
            self.origins.push([
                x,
                y,
                z,
                ((grid.index(center) as i32) << 3) | a | b << 1 | c << 2,
            ]);
            let source = chunk * 2 - I3::ONE;
            // A seam often dirties adjacent tiles. Only share their common bricks within the same snapshot.
            let neighbor = previous.filter(|&(model, _, _)| std::ptr::eq(model, snapshot));
            previous = Some((snapshot, source, tile));
            for z in 0..4 {
                for y in 0..4 {
                    for x in 0..4 {
                        let d = I3::new(x, y, z);
                        let brick = source + d;
                        let index = DIRECTORY_START + grid.index(tile + d);
                        if let Some((_, base, prior)) = neighbor {
                            let offset = brick - base;
                            if offset.as_uvec3().max_element() < COVER_EDGE as u32 {
                                self.words[index] =
                                    self.words[DIRECTORY_START + grid.index(prior + offset)];
                                continue;
                            }
                        }
                        let slot = brick.div_euclid(I3::splat(SLOT_BRICKS));
                        let word = match Source::lookup(snapshot, slot) {
                            Source::Inline(sym) => u32::from(sym),
                            Source::Dense(dense) => write_dense(
                                dense,
                                (brick - slot * SLOT_BRICKS).to_array().map(|n| n as usize),
                                &mut self.words,
                            ),
                        };
                        self.words[index] = word;
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) fn refill(
        &mut self,
        snapshot: &ModelVersion,
        chunks: &[I3],
        classes: &[RenderClass; 256],
    ) -> Result<(), CompiledSceneError> {
        self.words.clear();
        self.origins.clear();
        let Some(grid) = Grid::new(chunks)? else {
            return Ok(());
        };

        self.words
            .resize(DIRECTORY_START + grid.count(), UNRESIDENT);
        let [sx, sy, sz] = grid.size.to_array().map(|n| n as u32);
        self.words[..HEADER_WORDS].copy_from_slice(&[sx, sy, sz, grid.count() as u32]);
        for (word, &class) in self.words[HEADER_WORDS..DIRECTORY_START]
            .iter_mut()
            .zip(classes)
        {
            *word = cell_word(Symbol::AIR, class);
        }
        self.origins.reserve(chunks.len());

        let directory = &mut self.words[DIRECTORY_START..];
        for &chunk in chunks {
            let center = chunk * 2 - grid.base;
            let start = center - I3::ONE;
            for z in start.z..start.z + COVER_EDGE {
                for y in start.y..start.y + COVER_EDGE {
                    let row = grid.index(I3::new(start.x, y, z));
                    directory[row..row + COVER_EDGE as usize].fill(NEEDED);
                }
            }

            let [x, y, z] = (chunk.div_euclid(I3::splat(2)) * 16).to_array();
            let [ox, oy, oz] = chunk.rem_euclid(I3::splat(2)).to_array();
            let octant = ox | oy << 1 | oz << 2;
            self.origins
                .push([x, y, z, ((grid.index(center) as i32) << 3) | octant]);
        }

        let lo = grid.base.div_euclid(I3::splat(SLOT_BRICKS));
        let hi = (grid.base + grid.size - I3::ONE).div_euclid(I3::splat(SLOT_BRICKS));
        for z in lo.z..=hi.z {
            for y in lo.y..=hi.y {
                for x in lo.x..=hi.x {
                    write_slot(snapshot, grid, I3::new(x, y, z), &mut self.words);
                }
            }
        }
        Ok(())
    }

    /// 仅稠密砖的尾部 payload，不含头、材质表、目录或 origins。
    pub(super) fn payload_bytes(&self) -> u64 {
        self.words.get(3).map_or(0, |&count| {
            (self.words.len() - DIRECTORY_START - count as usize) as u64 * size_of::<u32>() as u64
        })
    }
}

/// 波次预算：每个请求最多贡献 4³ 个稠密砖，重叠只会减小实际尺寸。
/// 不含 origins；无输入为零，无效网格不可用于分配。
pub(super) fn max_words(chunks: &[I3]) -> usize {
    let grid = match Grid::new(chunks) {
        Ok(Some(grid)) => grid,
        Ok(None) => return 0,
        Err(_) => return usize::MAX,
    };
    let count = grid.count();
    let coverage = count.min(chunks.len().saturating_mul((COVER_EDGE as usize).pow(3)));
    DIRECTORY_START + count + coverage * DENSE_WORDS
}

#[derive(Clone, Copy)]
struct Grid {
    base: I3, // 绝对 Brick4 坐标，不乘为可能超出 i32 的体素位置。
    size: I3,
}

impl Grid {
    fn new(chunks: &[I3]) -> Result<Option<Self>, CompiledSceneError> {
        let Some((&first, tail)) = chunks.split_first() else {
            return Ok(None);
        };
        let mut lo = first;
        let mut hi = first;
        for &chunk in tail {
            lo = lo.min(chunk);
            hi = hi.max(chunk);
        }
        if lo.div_euclid(MACRO_CHUNKS) != hi.div_euclid(MACRO_CHUNKS) {
            return Err(CompiledSceneError::new(
                "packed batch crosses a macro-page boundary",
            ));
        }
        // 极值同时约束每个键的 Node16 原点和最大几何端点；随后可安全用 i32 算砖坐标。
        for chunk in [lo, hi] {
            Draw::chunk_origin(chunk.to_array())
                .map_err(|err| CompiledSceneError::new(err.to_string()))?;
        }
        Ok(Some(Self {
            base: lo * 2 - I3::ONE,
            size: (hi - lo) * 2 + I3::splat(COVER_EDGE),
        }))
    }

    fn count(self) -> usize {
        (self.size.x * self.size.y * self.size.z) as usize
    }

    fn index(self, p: I3) -> usize {
        (p.x + self.size.x * (p.y + self.size.y * p.z)) as usize
    }
}

#[derive(Clone, Copy)]
enum Source<'a> {
    Inline(u16),
    Dense(&'a Chunk),
}

impl<'a> Source<'a> {
    fn lookup(snapshot: &'a ModelVersion, block: I3) -> Self {
        const LOW: i32 = i32::MIN.div_euclid(BLOCK_SIZE as i32);
        const HIGH: i32 = i32::MAX.div_euclid(BLOCK_SIZE as i32);
        if block.cmplt(I3::splat(LOW)).any() || block.cmpgt(I3::splat(HIGH)).any() {
            // 外侧砖没有任何有效 i32 体素；不拿越界槽去查询可折叠的 RegionKey。
            return Self::Inline(Symbol::AIR.0);
        }
        match snapshot.block_slot(block) {
            None | Some(Slot::Empty) => Self::Inline(Symbol::AIR.0),
            Some(Slot::Uniform(full)) => Self::Inline(full.symbol().0),
            Some(Slot::Chunk(dense)) => Self::Dense(dense),
        }
    }
}

fn write_slot(snapshot: &ModelVersion, grid: Grid, block: I3, words: &mut Vec<u32>) {
    let base = block * SLOT_BRICKS - grid.base;
    let start = base.max(I3::ZERO);
    let end = (base + I3::splat(SLOT_BRICKS)).min(grid.size);
    let mut source = None;
    for z in start.z..end.z {
        for y in start.y..end.y {
            let row = DIRECTORY_START + grid.index(I3::new(0, y, z));
            for x in start.x..end.x {
                let index = row + x as usize;
                if words[index] != NEEDED {
                    continue;
                }
                // 空洞保留非法标记，只有实际覆盖的砖才查询一次源槽并读取一次主体。
                let entry = match *source.get_or_insert_with(|| Source::lookup(snapshot, block)) {
                    Source::Inline(raw) => u32::from(raw),
                    Source::Dense(dense) => {
                        let local = (I3::new(x, y, z) - base).to_array().map(|n| n as usize);
                        write_dense(dense, local, words)
                    }
                };
                words[index] = entry;
            }
        }
    }
}

fn write_dense(dense: &Chunk, [bx, by, bz]: [usize; 3], words: &mut Vec<u32>) -> u32 {
    let [x, y, z] = [bx * BRICK_EDGE, by * BRICK_EDGE, bz * BRICK_EDGE];
    const MASK: u32 = (1 << BRICK_EDGE) - 1;
    if dense.occupied() != BLOCK_SIZE.pow(3) as u32
        && (dense.plane_summary() & (MASK << z) == 0
            || !(z..z + BRICK_EDGE)
                .any(|z| (y..y + BRICK_EDGE).any(|y| dense.row_mask_xy(y, z) & (MASK << x) != 0)))
    {
        return 0;
    }

    let mut payload = [0; DENSE_WORDS];
    for (row, packed) in payload.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let yz = (z + row / BRICK_EDGE) * BLOCK_SIZE + y + row % BRICK_EDGE;
        let [a, b, c, d] = dense.row(yz).as_chunks::<BRICK_EDGE>().0[bx];
        // 保留全部 16 位（含非法符号）；仍由 GPU 对实际邻域按原规则校验。
        *packed = [
            u32::from(a) | u32::from(b) << 16,
            u32::from(c) | u32::from(d) << 16,
        ];
    }
    let first = payload[0] as u16;
    if payload == [u32::from(first) * 0x0001_0001; DENSE_WORDS] {
        return u32::from(first);
    }
    let offset = words.len() as u32;
    words.extend_from_slice(&payload);
    DENSE_TAG | offset
}

#[cfg(test)]
mod tests;

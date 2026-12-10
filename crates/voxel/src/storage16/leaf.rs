use std::borrow::Borrow;
use std::sync::Arc;
use std::time::Instant;

use super::{EditMetrics16, LeafLayout};
use crate::{Chunk, FullSymbol, I3, Symbol, row_index};

pub(super) const FAN: usize = 64;
pub(super) type Brick = [u16; FAN];
pub(super) type Body = [Brick; FAN];
const _: () = assert!(size_of::<Brick>() == 128 && size_of::<Body>() == 8192);

/// 三轴的低两位。既用于 4×4×4 子项，也用于 4³ 砖中 X 连续的体素。
#[inline]
pub(super) fn index4(p: I3) -> usize {
    ((p.x & 3) + ((p.y & 3) << 2) + ((p.z & 3) << 4)) as usize
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Flat {
    Empty,
    Solid(FullSymbol),
}

impl Flat {
    pub(super) fn of(s: Symbol) -> Option<Self> {
        if s.is_air() {
            Some(Self::Empty)
        } else {
            FullSymbol::new(s).map(Self::Solid)
        }
    }

    #[inline]
    pub(super) fn symbol(self) -> Symbol {
        match self {
            Self::Empty => Symbol::AIR,
            Self::Solid(s) => s.symbol(),
        }
    }
}

/// `occupied = solid | mixed`；一个拥有者，一个变长数据段，没有小砖 Arc。
/// data 首先是按置位序存放的实心砖符号，随后是按置位序连续存放的混合砖。
pub(super) struct Sparse {
    pub(super) occupied: u64,
    pub(super) solid: u64,
    pub(super) data: Box<[u16]>,
}

impl Sparse {
    #[inline]
    pub(super) fn mixed(&self) -> u64 {
        self.occupied & !self.solid
    }

    #[inline]
    fn brick(&self, b: usize) -> BrickView<'_> {
        let bit = 1u64 << b;
        if self.occupied & bit == 0 {
            return BrickView::Constant(0);
        }
        if self.solid & bit != 0 {
            let rank = (self.solid & (bit - 1)).count_ones() as usize;
            return BrickView::Constant(self.data[rank]);
        }
        let rank = (self.mixed() & (bit - 1)).count_ones() as usize;
        let offset = self.solid.count_ones() as usize + rank * FAN;
        BrickView::Data(self.data[offset..offset + FAN].try_into().unwrap())
    }

    fn pack(body: &Body) -> Self {
        let mut occupied = 0u64;
        let mut solid = 0u64;
        for (b, brick) in body.iter().enumerate() {
            let bit = 1u64 << b;
            match flat_brick(brick) {
                Some(Flat::Empty) => continue,
                Some(Flat::Solid(_)) => solid |= bit,
                None => {}
            }
            occupied |= bit;
        }
        let mixed = occupied & !solid;
        let mut data =
            Vec::with_capacity(solid.count_ones() as usize + FAN * mixed.count_ones() as usize);
        for b in bits(solid) {
            data.push(body[b][0]);
        }
        for b in bits(mixed) {
            data.extend_from_slice(&body[b]);
        }
        Self {
            occupied,
            solid,
            data: data.into_boxed_slice(),
        }
    }
}

#[inline]
pub(super) fn bits(mut mask: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if mask == 0 {
            return None;
        }
        let b = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        Some(b)
    })
}

pub(super) fn flat_brick(brick: &Brick) -> Option<Flat> {
    let s = Flat::of(Symbol(brick[0]))?;
    brick.iter().all(|&v| v == brick[0]).then_some(s)
}

#[derive(Clone)]
pub(super) enum Leaf {
    Flat(Flat),
    Dense(Arc<Body>),
    Sparse(Arc<Sparse>),
}

impl Leaf {
    pub(super) const EMPTY: Self = Self::Flat(Flat::Empty);

    /// 密铺事务直接交出工作 Arc，导入则只为真正混合的结果分配一次。
    pub(super) fn seal<D: Borrow<Body> + Into<Arc<Body>>>(layout: LeafLayout, source: D) -> Self {
        let body = source.borrow();
        let first = body[0][0];
        if let Some(f) = Flat::of(Symbol(first))
            && body.iter().flatten().all(|&v| v == first)
        {
            return Self::Flat(f);
        }
        match layout {
            LeafLayout::DenseBrickMajor => Self::Dense(source.into()),
            LeafLayout::SparseBricks => Self::Sparse(Arc::new(Sparse::pack(body))),
        }
    }

    pub(super) fn from_octant(layout: LeafLayout, chunk: &Chunk, octant: I3) -> Self {
        let [ox, oy, oz] = octant.to_array().map(|v| v as usize * 16);
        // 完全空的八分体连 8 KiB 砖主序暂存都不必填。其余读取旧块连续的 4 格行段。
        let xmask = 0xffff_u32 << ox;
        if !(oz..oz + 16).any(|z| (oy..oy + 16).any(|y| chunk.row_mask_xy(y, z) & xmask != 0)) {
            return Self::EMPTY;
        }
        let mut body = [[0; FAN]; FAN];
        for (b, brick) in body.iter_mut().enumerate() {
            let x = ox + (b & 3) * 4;
            let y = oy + ((b >> 2) & 3) * 4;
            let z = oz + (b >> 4) * 4;
            for (r, dst) in brick.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                dst.copy_from_slice(&chunk.row(row_index(y + (r & 3), z + (r >> 2)))[x..x + 4]);
            }
        }
        Self::seal(layout, body)
    }

    #[inline]
    pub(super) fn view(&self) -> View<'_> {
        match self {
            Self::Flat(f) => View::Flat(*f),
            Self::Dense(d) => View::Dense(d),
            Self::Sparse(s) => View::Sparse(s),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum View<'a> {
    Flat(Flat),
    Dense(&'a Body),
    Sparse(&'a Sparse),
}

impl<'a> View<'a> {
    #[inline]
    pub(super) fn brick(self, b: usize) -> BrickView<'a> {
        match self {
            Self::Flat(f) => BrickView::Constant(f.symbol().0),
            Self::Dense(d) => BrickView::Data(&d[b]),
            Self::Sparse(s) => s.brick(b),
        }
    }

    #[inline]
    pub(super) fn get(self, b: usize, i: usize) -> Symbol {
        Symbol(self.brick(b).get(i))
    }

    pub(super) fn payload_bytes(self) -> usize {
        match self {
            Self::Flat(_) => 0,
            Self::Dense(_) => size_of::<Body>(),
            Self::Sparse(s) => s.mixed().count_ones() as usize * size_of::<Brick>(),
        }
    }

    pub(super) fn expand(self, metrics: &mut EditMetrics16) -> Arc<Body> {
        let start = Instant::now();
        let result = match self {
            Self::Flat(f) => Arc::new([[f.symbol().0; FAN]; FAN]),
            Self::Dense(d) => Arc::new(*d),
            Self::Sparse(s) => Arc::new(std::array::from_fn(|b| match s.brick(b) {
                BrickView::Constant(v) => [v; FAN],
                BrickView::Data(d) => *d,
            })),
        };
        metrics.expand_time += start.elapsed();
        metrics.expanded_chunks += 1;
        metrics.workspace_bytes += size_of::<Body>();
        metrics.copied_payload_bytes += self.payload_bytes();
        result
    }

    /// OR 的是候选；只在有实际不同符号的砖上留下置位。
    pub(super) fn net(self, target: View<'_>, candidates: u64) -> u64 {
        if let (Self::Flat(a), View::Flat(b)) = (self, target) {
            return if a == b { 0 } else { candidates };
        }
        bits(candidates).fold(0, |mask, b| {
            if self.brick(b).same(target.brick(b)) {
                mask
            } else {
                mask | (1 << b)
            }
        })
    }
}

#[derive(Clone, Copy)]
pub(super) enum BrickView<'a> {
    Constant(u16),
    Data(&'a Brick),
}

impl BrickView<'_> {
    #[inline]
    pub(super) fn get(self, i: usize) -> u16 {
        match self {
            Self::Constant(v) => v,
            Self::Data(d) => d[i],
        }
    }

    fn same(self, other: BrickView<'_>) -> bool {
        match (self, other) {
            (Self::Constant(a), BrickView::Constant(b)) => a == b,
            (Self::Data(a), BrickView::Data(b)) => a == b,
            (Self::Constant(v), BrickView::Data(d)) | (Self::Data(d), BrickView::Constant(v)) => {
                d.iter().all(|&x| x == v)
            }
        }
    }
}

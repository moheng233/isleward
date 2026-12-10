use std::sync::Arc;

use super::EditMetrics16;
use super::leaf::{FAN, Flat, Leaf, View, index4};
use crate::I3;

/// 64 个子槽只有在内容不同质时才有一份共享分配。此类型用于两个目录层，
/// 同一个全空/同一完整符号的 Region 或 Sector 不需要其下任何分配。
#[derive(Clone)]
pub(super) enum Node<T> {
    Flat(Flat),
    Branch(Arc<[T; FAN]>),
}

pub(super) type Region = Node<Leaf>;
pub(super) type Sector = Node<Region>;

#[derive(Clone)]
pub(super) struct SectorEntry {
    pub(super) key: [i32; 3],
    pub(super) sector: Sector,
}

/// 排序后的 Sector 表；按完整三轴二分查找，不截断坐标，也不估算哈希表容量。
pub(super) type Roots = Option<Arc<[SectorEntry]>>;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Path {
    sector: [i32; 3],
    region: usize,
    chunk: usize,
}

impl Path {
    pub(super) fn new(chunk: I3) -> Self {
        Self {
            sector: (chunk >> 4i32).to_array(),
            region: index4(chunk >> 2),
            chunk: index4(chunk),
        }
    }
}

#[inline]
pub(super) fn view(roots: &[SectorEntry], path: Path) -> View<'_> {
    let Ok(i) = roots.binary_search_by_key(&path.sector, |e| e.key) else {
        return View::Flat(Flat::Empty);
    };
    match &roots[i].sector {
        Node::Flat(f) => View::Flat(*f),
        Node::Branch(regions) => match &regions[path.region] {
            Node::Flat(f) => View::Flat(*f),
            Node::Branch(leaves) => leaves[path.chunk].view(),
        },
    }
}

pub(super) struct Patch {
    pub(super) path: Path,
    pub(super) leaf: Leaf,
}

pub(super) trait Child: Clone {
    fn flat(&self) -> Option<Flat>;
    fn from_flat(f: Flat) -> Self;
}

impl Child for Leaf {
    fn flat(&self) -> Option<Flat> {
        if let Self::Flat(f) = self {
            Some(*f)
        } else {
            None
        }
    }
    fn from_flat(f: Flat) -> Self {
        Self::Flat(f)
    }
}

impl<T: Clone> Child for Node<T> {
    fn flat(&self) -> Option<Flat> {
        if let Self::Flat(f) = self {
            Some(*f)
        } else {
            None
        }
    }
    fn from_flat(f: Flat) -> Self {
        Self::Flat(f)
    }
}

impl<T: Child> Node<T> {
    fn children(&self) -> [T; FAN] {
        match self {
            Self::Flat(f) => std::array::from_fn(|_| T::from_flat(*f)),
            Self::Branch(a) => (**a).clone(),
        }
    }

    fn fold(children: [T; FAN]) -> Self {
        if let Some(f) = children[0].flat()
            && children[1..].iter().all(|child| child.flat() == Some(f))
        {
            Self::Flat(f)
        } else {
            Self::Branch(Arc::new(children))
        }
    }
}

/// 已全覆盖的同值子树可直接换成实心/空；不必先增减每个旧子 Arc。
fn whole_override(patches: &[Patch], count: usize) -> Option<Flat> {
    if patches.len() != count {
        return None;
    }
    let f = patches[0].leaf.flat()?;
    patches[1..]
        .iter()
        .all(|p| p.leaf.flat() == Some(f))
        .then_some(f)
}

fn region(old: &Region, patches: &mut [Patch], metrics: &mut EditMetrics16) -> Region {
    if let Some(f) = whole_override(patches, FAN) {
        return Node::Flat(f);
    }
    metrics.region_copies += 1;
    let mut leaves = old.children();
    for p in patches {
        leaves[p.path.chunk] = std::mem::replace(&mut p.leaf, Leaf::EMPTY);
    }
    Node::fold(leaves)
}

fn sector(old: &Sector, patches: &mut [Patch], metrics: &mut EditMetrics16) -> Sector {
    if let Some(f) = whole_override(patches, FAN * FAN) {
        return Node::Flat(f);
    }
    metrics.sector_copies += 1;
    let mut regions = old.children();
    for group in patches.chunk_by_mut(|a, b| a.path.region == b.path.region) {
        let idx = group[0].path.region;
        regions[idx] = region(&regions[idx], group, metrics);
    }
    Node::fold(regions)
}

/// 一次线性归并重建根；所有有共同父级的 replacement 只物化一次该父级。
pub(super) fn rebuild(
    base: &[SectorEntry],
    mut patches: Vec<Patch>,
    metrics: &mut EditMetrics16,
) -> Roots {
    if patches.is_empty() {
        debug_assert!(base.is_empty(), "空编辑由调用方直接共享旧根");
        return None;
    }
    metrics.root_copies += 1;
    patches.sort_unstable_by_key(|p| p.path);
    debug_assert!(patches.windows(2).all(|p| p[0].path != p[1].path));
    let mut out = Vec::with_capacity(base.len());
    let mut old = base.iter().peekable();
    for group in patches.chunk_by_mut(|a, b| a.path.sector == b.path.sector) {
        let key = group[0].path.sector;
        while old.peek().is_some_and(|e| e.key < key) {
            out.push(old.next().unwrap().clone());
        }
        let before = old
            .next_if(|e| e.key == key)
            .map_or(&Node::Flat(Flat::Empty), |e| &e.sector);
        let value = sector(before, group, metrics);
        if !matches!(value, Node::Flat(Flat::Empty)) {
            out.push(SectorEntry { key, sector: value });
        }
    }
    out.extend(old.cloned());
    (!out.is_empty()).then(|| Arc::from(out))
}

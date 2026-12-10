use std::alloc::Layout;
use std::collections::HashSet;
use std::sync::Arc;

use super::Snapshot16;
use super::directory::{Node, Region, Sector};
use super::leaf::{FAN, Flat, Leaf, flat_brick};

/// 实体内容计数，与叶布局无关。折叠父节点按实际代表的逻辑规模展开计数；
/// 不计无限空气。冷路径：密铺叶为分类砖和非空气格而扫描载荷。
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Census16 {
    pub sectors: usize,
    pub regions: usize,
    pub occupied_chunks: usize,
    pub uniform_chunks: usize,
    pub mixed_chunks: usize,
    pub uniform_bricks: usize,
    pub mixed_bricks: usize,
    pub occupied_voxels: usize,
}

impl Census16 {
    fn solid_chunks(&mut self, n: usize) {
        self.occupied_chunks += n;
        self.uniform_chunks += n;
        self.uniform_bricks += n * FAN;
        self.occupied_voxels += n * FAN * FAN;
    }

    fn leaf(&mut self, l: &Leaf) {
        match l {
            Leaf::Flat(Flat::Empty) => return,
            Leaf::Flat(Flat::Solid(_)) => return self.solid_chunks(1),
            Leaf::Dense(body) => {
                for brick in body.iter() {
                    match flat_brick(brick) {
                        Some(Flat::Empty) => {}
                        Some(Flat::Solid(_)) => {
                            self.uniform_bricks += 1;
                            self.occupied_voxels += FAN;
                        }
                        None => {
                            self.mixed_bricks += 1;
                            self.occupied_voxels += brick.iter().filter(|&&v| v != 0).count();
                        }
                    }
                }
            }
            Leaf::Sparse(s) => {
                let solids = s.solid.count_ones() as usize;
                self.uniform_bricks += solids;
                self.mixed_bricks += s.mixed().count_ones() as usize;
                self.occupied_voxels +=
                    solids * FAN + s.data[solids..].iter().filter(|&&v| v != 0).count();
            }
        }
        self.mixed_chunks += 1;
        self.occupied_chunks += 1;
    }

    fn region(&mut self, r: &Region) {
        match r {
            Node::Flat(Flat::Empty) => return,
            Node::Flat(Flat::Solid(_)) => self.solid_chunks(FAN),
            Node::Branch(leaves) => leaves.iter().for_each(|l| self.leaf(l)),
        }
        self.regions += 1;
    }

    fn sector(&mut self, s: &Sector) {
        match s {
            Node::Flat(Flat::Empty) => unreachable!("根表不含空 Sector"),
            Node::Flat(Flat::Solid(_)) => {
                self.regions += FAN;
                self.solid_chunks(FAN * FAN);
            }
            Node::Branch(regions) => regions.iter().for_each(|r| self.region(r)),
        }
        self.sectors += 1;
    }
}

/// 活快照共同持有的堆分配请求布局。不是 allocator usable size、RSS 或历史峰值。
/// Arc 按两个 `usize` 计数和实际类型布局（含对齐）建模；Box 按切片确切长度。
/// 不含调用方的快照句柄/Vec、diff、私有事务工作区和本次统计临时集合。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Retained16 {
    pub allocations: usize,
    pub requested_bytes: usize,
    /// 包括实体 revision 时钟、根表、Sector/Region 的子项表。
    pub directory_bytes: usize,
    pub directory_allocations: usize,
    /// 所有混合叶拥有的堆请求（含头、掩码、均质符号与纯载荷）。
    pub leaf_bytes: usize,
    pub leaf_allocations: usize,
    /// 密铺叶 8192 字节，或稀疏叶 128 字节 × 混合砖数。
    pub mixed_payload_bytes: usize,
    /// 稀疏叶数据段内的均质砖符号，不含目录内联的均质块/子树标签。
    pub uniform_symbol_bytes: usize,
}

#[derive(Default)]
struct Counter {
    seen: HashSet<usize>,
    total: Retained16,
}

impl Counter {
    fn arc<T: ?Sized>(&mut self, arc: &Arc<T>, directory: bool) -> bool {
        let addr = Arc::as_ptr(arc) as *const () as usize;
        if !self.seen.insert(addr) {
            return false;
        }
        let (layout, _) = Layout::new::<[usize; 2]>()
            .extend(Layout::for_value(&**arc))
            .unwrap();
        let bytes = layout.pad_to_align().size();
        if directory {
            self.total.directory_allocations += 1;
            self.total.directory_bytes += bytes;
        } else {
            self.total.leaf_allocations += 1;
            self.total.leaf_bytes += bytes;
        }
        true
    }

    fn leaf(&mut self, leaf: &Leaf) {
        match leaf {
            Leaf::Dense(d) if self.arc(d, false) => {
                self.total.mixed_payload_bytes += size_of_val(&**d)
            }
            Leaf::Sparse(s) if self.arc(s, false) => {
                // 此 Box 只能由这个 Sparse 拥有，已在其 Arc 身份上去重。
                let bytes = size_of_val(&*s.data);
                self.total.leaf_allocations += usize::from(bytes != 0);
                self.total.leaf_bytes += bytes;
                self.total.mixed_payload_bytes += leaf.view().payload_bytes();
                self.total.uniform_symbol_bytes += s.solid.count_ones() as usize * size_of::<u16>();
            }
            _ => {}
        }
    }

    fn snapshot(&mut self, s: &Snapshot16) {
        self.arc(&s.clock, true);
        let Some(root) = &s.roots else {
            return;
        };
        if !self.arc(root, true) {
            return;
        }
        for entry in root.iter() {
            let Node::Branch(regions) = &entry.sector else {
                continue;
            };
            if !self.arc(regions, true) {
                continue;
            }
            for r in regions.iter() {
                let Node::Branch(leaves) = r else { continue };
                if self.arc(leaves, true) {
                    leaves.iter().for_each(|l| self.leaf(l));
                }
            }
        }
    }
}

impl Snapshot16 {
    pub fn census(&self) -> Census16 {
        let mut total = Census16::default();
        for e in self.roots.as_deref().unwrap_or_default() {
            total.sector(&e.sector);
        }
        total
    }

    /// 对同时存活的版本求并集，同一根、子表、叶或时钟都只记一次。
    pub fn retained(snapshots: &[Self]) -> Retained16 {
        let mut c = Counter::default();
        for s in snapshots {
            c.snapshot(s);
        }
        c.total.allocations = c.total.directory_allocations + c.total.leaf_allocations;
        c.total.requested_bytes = c.total.directory_bytes + c.total.leaf_bytes;
        c.total
    }
}

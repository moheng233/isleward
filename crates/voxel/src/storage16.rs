//! 旁路 CPU 存储：实体局部 `Sector256 → Region64 → Chunk16 → Brick4`。
//!
//! 一次 [`Edit16::publish`] 返回一个实体的完整不可变目标及相对起点的净差。
//! 调用方（逻辑世界）负责选择、安装当前版本，分配实体/generation/事务 ID；
//! 这里不发布跨实体成员关系，不管理渲染驻留，也不取代 [`crate::VoxelModel`]。

use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use std::time::Duration;

use crate::{FullSymbol, I3, ModelVersion, Slot, Symbol};

mod directory;
mod edit;
mod leaf;
mod stats;
#[cfg(test)]
mod tests;

use directory::{Patch, Path, Roots};
pub use edit::Edit16;
use leaf::{Flat, Leaf, View, index4};
pub use stats::{Census16, Retained16};

/// 两种持久化物理布局的逻辑内容、目录、事务粒度和差分协议完全相同。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeafLayout {
    DenseBrickMajor,
    SparseBricks,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub struct Entity16 {
    pub id: u64,
    pub generation: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChunkKind16 {
    Empty,
    UniformSolid(FullSymbol),
    Mixed,
}

/// 一个实体的一条增量；`chunks` 按 `(x,y,z)` 排序，没有零掩码或重复坐标。
/// 不包含目录升降态；拆合、销毁、挂接等跨成员操作属于外层事务。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Diff16 {
    pub entity: Entity16,
    pub transaction_id: u64,
    pub base_revision: u64,
    pub target_revision: u64,
    pub chunks: Vec<ChunkDelta16>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkDelta16 {
    /// Chunk16 坐标，不是体素坐标。
    pub chunk: I3,
    /// `bx + 4*by + 16*bz`；置位当且仅当该砖至少有一个 `u16` 不同于基线。
    pub dirty_brick_mask: u64,
}

#[derive(Default, Clone, Debug, PartialEq, Eq)]
pub struct EditMetrics16 {
    /// 首次产生 8 KiB 可写体的块数（整块空气/实心覆盖可为零）。
    pub expanded_chunks: usize,
    /// 展开时从旧混合载荷复制的字节；均质填充不冒充载荷复制。
    pub copied_payload_bytes: usize,
    /// 这些工作体的累计纯载荷；不含分配头、簿记、封存及目录。
    pub workspace_bytes: usize,
    /// 净差检查候选砖数（不是实际变更砖数，回改也在此计入）。
    pub compared_bricks: usize,
    /// 确实有净改动且被封存的 Chunk16 数，包括折叠为空/均质。
    pub sealed_chunks: usize,
    /// 封存出的纯混合载荷，密铺 8192、稀疏 128×混合砖数；不是又复制了一次。
    pub sealed_payload_bytes: usize,
    /// 稀疏封存实际写到连续编码段的字节（含两字节的均质砖符号）。
    /// 密铺封存直接交出私有 Arc，故此项为零。
    pub packed_bytes: usize,
    /// 重建的根表及物化的 64 槽父表数；覆盖一整均质子树可跳过中间表。
    pub root_copies: usize,
    pub sector_copies: usize,
    pub region_copies: usize,
    /// 只计首次工作体分配及复制/重复填充。
    pub expand_time: Duration,
    /// 发布时的净差、叶分类/编码及其临时工作释放，不含目录更新。
    pub seal_time: Duration,
    /// 净改非空时的路径分组、根表及祖先重建。不是整笔事务的墙钟。
    pub directory_time: Duration,
}

pub struct Publish16 {
    pub snapshot: Snapshot16,
    pub diff: Diff16,
    pub metrics: EditMetrics16,
}

/// 克隆仅增加共享计数。版本号在同一次 `empty` / `from_model` 建立的谱系内
/// 唯一，包括从保留的旧版分叉；生产调用应只有逻辑世界安装权威版本。
#[derive(Clone)]
pub struct Snapshot16 {
    entity: Entity16,
    layout: LeafLayout,
    revision: u64,
    clock: Arc<AtomicU64>,
    roots: Roots,
}

impl Snapshot16 {
    pub fn empty(entity: Entity16, layout: LeafLayout) -> Self {
        Self {
            entity,
            layout,
            revision: 0,
            clock: Arc::new(AtomicU64::new(0)),
            roots: None,
        }
    }

    /// 从模型非空 32³ 槽导入；保留源 revision，不构造“从空气填起”的伪日志。
    /// 每个实块只定位一次，最多读取八个 16³ 八分体的块内数据，不作逐格树查询。
    pub fn from_model(entity: Entity16, layout: LeafLayout, model: &ModelVersion) -> Self {
        let mut patches = Vec::new();
        model.for_each_block(|b, slot| {
            let flat = match slot {
                Slot::Empty => return,
                Slot::Uniform(full) => Some(*full),
                Slot::Chunk(chunk)
                    if chunk.occupied() as usize == crate::VOXELS && chunk.slots().len() == 1 =>
                {
                    chunk.symbol_of_slot(0).and_then(FullSymbol::new)
                }
                Slot::Chunk(_) => None,
            };
            for i in 0..8 {
                let octant = I3::new(i & 1, (i >> 1) & 1, i >> 2);
                let leaf = match (flat, slot) {
                    (Some(s), _) => Leaf::Flat(Flat::Solid(s)),
                    (None, Slot::Chunk(chunk)) => Leaf::from_octant(layout, chunk, octant),
                    _ => unreachable!("只有真实区块需读载荷"),
                };
                if !matches!(leaf, Leaf::Flat(Flat::Empty)) {
                    patches.push(Patch {
                        path: Path::new(b * 2 + octant),
                        leaf,
                    });
                }
            }
        });
        let roots = directory::rebuild(&[], patches, &mut EditMetrics16::default());
        let revision = model.version();
        Self {
            entity,
            layout,
            revision,
            clock: Arc::new(AtomicU64::new(revision)),
            roots,
        }
    }

    #[inline]
    pub fn get(&self, p: I3) -> Symbol {
        self.view(p >> 4).get(index4(p >> 2), index4(p))
    }

    /// Chunk16 坐标。均质扇出从父级继承，不要求存在叶分配。
    pub fn chunk_kind(&self, chunk: I3) -> ChunkKind16 {
        match self.view(chunk) {
            View::Flat(Flat::Empty) => ChunkKind16::Empty,
            View::Flat(Flat::Solid(s)) => ChunkKind16::UniformSolid(s),
            _ => ChunkKind16::Mixed,
        }
    }

    /// 仅供同时存活的快照诊断共享；不是持久 ID，释放后地址可复用。
    pub fn chunk_identity(&self, chunk: I3) -> Option<usize> {
        match self.view(chunk) {
            View::Flat(_) => None,
            View::Dense(d) => Some(std::ptr::from_ref(d) as usize),
            View::Sparse(s) => Some(std::ptr::from_ref(s) as usize),
        }
    }

    pub const fn revision(&self) -> u64 {
        self.revision
    }
    pub const fn entity(&self) -> Entity16 {
        self.entity
    }
    pub const fn layout(&self) -> LeafLayout {
        self.layout
    }

    pub fn begin_edit(&self, transaction_id: u64) -> Edit16 {
        Edit16::new(self.clone(), transaction_id)
    }

    #[inline]
    fn view(&self, chunk: I3) -> View<'_> {
        directory::view(self.roots.as_deref().unwrap_or_default(), Path::new(chunk))
    }
}

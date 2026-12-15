//! GS2 的 CPU 内容差分与一跳面邻接候选，不依赖 GPU 树或编译后端。
//!
//! 源自 M2 的 `tree64_pool::image`（砖差分）和 `e2_m1::affected`（分组）。
//! 纯改色也是内容变化，但未必需要几何重建；调用方仍需比较 shape、渲染类别
//! 及实际边界遮挡。这里不求拓扑依赖闭包，也不负责材质、光照或同代发布。

use std::collections::BTreeSet;

use voxel::{BLOCK_SIZE, Chunk, I3, ModelVersion, Slot, Symbol};

const BRICK_SHIFT: i32 = 2;
const BRICK_EDGE: usize = 1 << BRICK_SHIFT;
const CHUNK_SHIFT: i32 = 3;
const CHUNK_MASK: i32 = (1 << CHUNK_SHIFT) - 1;

/// 同一资产的两个 CPU 快照之间的原始 Symbol 差分。
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct BrickDiff {
    /// journal 圈出的候选数，未按内容过滤。
    pub candidate_bricks: usize,
    /// 新旧 Symbol 至少一处不同的 4³ 砖；坐标是对齐的资产局部体素原点，不是砖索引。
    pub changed_origins: Vec<I3>,
}

/// 输入不是同一快照，也不符合目标 journal 的直接前驱版本号。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RevisionMismatch {
    pub base: u64,
    pub target: u64,
    pub journal_base: u64,
}

/// journal 只限制候选范围；实际变化以不可变 CPU 快照中的旧、新 Symbol 为准。
/// `whole_block` 扫描整块，但仅报告内容真正变化的砖。
///
/// 调用方必须保证两者来自同一资产版本链；版本号不能证明资产身份。
/// 传入同一快照时返回空差分。除同一快照外，仅接受直接前驱；跳代由调用方
/// 选用其他差分或全编路径，不可将其视为空差分。
pub fn diff_bricks(
    base: &ModelVersion,
    target: &ModelVersion,
) -> Result<BrickDiff, RevisionMismatch> {
    if std::ptr::eq(base, target) {
        return Ok(BrickDiff::default());
    }
    let journal = target.journal();
    if journal.source_revision != base.version()
        || base.version().checked_add(1) != Some(target.version())
    {
        return Err(RevisionMismatch {
            base: base.version(),
            target: target.version(),
            journal_base: journal.source_revision,
        });
    }

    let mut diff = BrickDiff::default();
    for change in &journal.changes {
        let (lo, hi) = if change.whole_block {
            (I3::ZERO, I3::splat((BLOCK_SIZE / BRICK_EDGE) as i32 - 1))
        } else {
            (
                change.local_aabb.min >> BRICK_SHIFT,
                change.local_aabb.max >> BRICK_SHIFT,
            )
        };
        let origin = change.block * BLOCK_SIZE as i32;
        let old = Samples::from_slot(base.block_slot(change.block));
        let new = Samples::from_slot(target.block_slot(change.block));
        // journal 每个 Block32 至多一项，且块内砖互斥，故原点天然不重复。
        for z in lo.z..=hi.z {
            for y in lo.y..=hi.y {
                for x in lo.x..=hi.x {
                    let local = I3::new(x, y, z) * BRICK_EDGE as i32;
                    diff.candidate_bricks += 1;
                    if !old.brick_eq(new, local) {
                        diff.changed_origins.push(origin + local);
                    }
                }
            }
        }
    }
    Ok(diff)
}

#[derive(Clone, Copy)]
enum Samples<'a> {
    Flat(u16),
    Dense(&'a Chunk),
}

impl<'a> Samples<'a> {
    fn from_slot(slot: Option<&'a Slot>) -> Self {
        match slot {
            None | Some(Slot::Empty) => Self::Flat(Symbol::AIR.0),
            Some(Slot::Uniform(full)) => Self::Flat(full.symbol().0),
            Some(Slot::Chunk(chunk)) => Self::Dense(chunk),
        }
    }

    fn brick_eq(self, other: Self, local: I3) -> bool {
        let [x, y, z] = local.to_array().map(|p| p as usize);
        let rows = || {
            (z..z + BRICK_EDGE).flat_map(|z| (y..y + BRICK_EDGE).map(move |y| y + BLOCK_SIZE * z))
        };
        let cols = x..x + BRICK_EDGE;
        match (self, other) {
            (Self::Flat(a), Self::Flat(b)) => a == b,
            (Self::Dense(a), Self::Dense(b)) => {
                std::ptr::eq(a, b)
                    || rows().all(|i| a.row(i)[cols.clone()] == b.row(i)[cols.clone()])
            }
            (Self::Dense(chunk), Self::Flat(symbol)) | (Self::Flat(symbol), Self::Dense(chunk)) => {
                rows().all(|i| chunk.row(i)[cols.clone()] == [symbol; BRICK_EDGE])
            }
        }
    }
}

/// 各集合均为对应网格的有符号索引，而非体素原点；按字典序排序、去重。
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct AffectedChunks {
    /// 含真实脏砖的 Chunk8；内容变化不等于几何变化。
    pub changed_chunks: Vec<[i32; 3]>,
    /// 直接变化的 Chunk8 与可能受其边界影响的面邻 Chunk8。
    pub candidate_chunks: Vec<[i32; 3]>,
    /// 候选 Chunk8 所属的 Node16，只用于存储分组，不派发其未变化的子流。
    pub node16: Vec<[i32; 3]>,
}

/// 将真实脏砖原点（4³ 对齐，见 [`BrickDiff::changed_origins`]）投影到候选 Chunk8。
///
/// 与 M2 对整个 Chunk8 扩六面不同，仅纳入脏砖触及的 Chunk8 外侧面邻（每砖三面）。
/// 这仍是保守上界：变化体素可能不在该外侧面，或没有改变实际遮挡。不会检查
/// 邻居占用，也不会向对角或第二跳扩散；候选坐标不是为全空气分配子流的指令。
pub fn affected(origins: &[I3]) -> AffectedChunks {
    let mut changed = BTreeSet::new();
    let mut candidates = BTreeSet::new();
    for &origin in origins {
        // 有符号右移是 floor 除法；掩码取块内偏移（负坐标同样成立）。
        let chunk = (origin >> CHUNK_SHIFT).to_array();
        changed.insert(chunk);
        candidates.insert(chunk);
        for (axis, p) in origin.to_array().into_iter().enumerate() {
            debug_assert_eq!(p & (BRICK_EDGE as i32 - 1), 0);
            let mut neighbor = chunk;
            neighbor[axis] += if p & CHUNK_MASK == 0 { -1 } else { 1 };
            candidates.insert(neighbor);
        }
    }
    let nodes = candidates
        .iter()
        .map(|chunk| chunk.map(|p| p >> 1))
        .collect::<BTreeSet<_>>();
    AffectedChunks {
        changed_chunks: changed.into_iter().collect(),
        candidate_chunks: candidates.into_iter().collect(),
        node16: nodes.into_iter().collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use voxel::{MaterialId, STATE_GEOMETRY, StateId, VoxelModel};

    #[test]
    fn journal_candidates_are_filtered_by_raw_symbols() {
        let mut model = VoxelModel::empty();
        let a = I3::new(-31, 1, 1);
        let b = I3::new(-18, 1, 1);
        let solid = Symbol::from_geometry(1, 7);
        let mut edit = model.begin_edit();
        edit.set(a, solid).unwrap();
        edit.set(b, solid).unwrap();
        edit.publish();
        let before = model.snapshot();

        let mut edit = model.begin_edit();
        edit.set(a, Symbol::from_geometry(1, 8)).unwrap(); // 仅换色
        edit.set(b, Symbol::from_geometry(2, 7)).unwrap(); // 仅换形状
        edit.publish();
        let diff = diff_bricks(&before, &model.snapshot()).unwrap();
        assert_eq!(diff.candidate_bricks, 4);
        assert_eq!(
            diff.changed_origins,
            [I3::new(-32, 0, 0), I3::new(-20, 0, 0)]
        );
    }

    #[test]
    fn changing_only_state_still_marks_the_brick() {
        let (first, second) = (1..STATE_GEOMETRY.len())
            .find_map(|b| {
                (1..b)
                    .find(|&a| STATE_GEOMETRY[a] == STATE_GEOMETRY[b])
                    .map(|a| (a, b))
            })
            .expect("states share a geometry");
        let symbol = |id| Symbol::new(StateId::from_u8(id).unwrap(), MaterialId(255));
        let (first, second) = (symbol(first as u8), symbol(second as u8));
        assert_eq!(first.shape(), second.shape());
        assert_ne!(first, second);
        let mut model = VoxelModel::empty();
        let cell = I3::new(-1, 3, 7);
        let mut edit = model.begin_edit();
        edit.set(cell, first).unwrap();
        edit.publish();
        let before = model.snapshot();
        let mut edit = model.begin_edit();
        edit.set(cell, second).unwrap();
        edit.publish();
        let after = model.snapshot();
        assert_eq!(before.symbol_at(cell), first);
        assert_eq!(after.symbol_at(cell), second);
        assert_eq!(
            diff_bricks(&before, &after).unwrap().changed_origins,
            [I3::new(-4, 0, 4)]
        );
    }

    #[test]
    fn whole_block_checks_uniform_dense_and_clear_without_inventing_changes() {
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        edit.fill(I3::ZERO, I3::splat(31), Symbol::from_geometry(1, 7))
            .unwrap();
        edit.publish();
        let uniform = model.snapshot();
        assert!(matches!(
            uniform.block_slot(I3::ZERO),
            Some(Slot::Uniform(_))
        ));

        let mut edit = model.begin_edit();
        edit.set(I3::splat(15), Symbol::AIR).unwrap();
        edit.publish();
        let dense = model.snapshot();
        let diff = diff_bricks(&uniform, &dense).unwrap();
        assert_eq!(diff.candidate_bricks, 512);
        assert_eq!(diff.changed_origins, [I3::splat(12)]);

        let mut edit = model.begin_edit();
        edit.fill(I3::ZERO, I3::splat(31), Symbol::AIR).unwrap();
        edit.publish();
        let diff = diff_bricks(&dense, &model.snapshot()).unwrap();
        assert_eq!(diff.candidate_bricks, 512);
        assert_eq!(diff.changed_origins.len(), 512);
    }

    #[test]
    fn same_snapshot_is_empty_and_revision_gap_is_not() {
        let mut model = VoxelModel::empty();
        let before = model.snapshot();
        assert_eq!(diff_bricks(&before, &before), Ok(BrickDiff::default()));
        for x in 0..2 {
            let mut edit = model.begin_edit();
            edit.set(I3::new(x, 0, 0), Symbol::from_geometry(1, 7))
                .unwrap();
            edit.publish();
        }
        assert_eq!(
            diff_bricks(&before, &model.snapshot()),
            Err(RevisionMismatch {
                base: 0,
                target: 2,
                journal_base: 1
            })
        );
    }

    #[test]
    fn dirty_nodes_include_inside_and_outside_face_neighbors() {
        let a = I3::new(-4, 16, 4);
        let b = I3::new(-8, 20, 0);
        let dirty = affected(&[a, b, a]);
        assert_eq!(dirty.changed_chunks, [[-1, 2, 0]]);
        assert_eq!(
            dirty.candidate_chunks,
            [
                [-2, 2, 0],
                [-1, 1, 0],
                [-1, 2, -1],
                [-1, 2, 0],
                [-1, 2, 1],
                [-1, 3, 0],
                [0, 2, 0]
            ]
        );
        assert_eq!(
            dirty.node16,
            [[-1, 0, 0], [-1, 1, -1], [-1, 1, 0], [0, 1, 0]]
        );
    }

    #[test]
    fn one_brick_only_projects_the_faces_it_touches() {
        let dirty = affected(&[I3::new(12, 0, 4)]);
        assert_eq!(dirty.changed_chunks, [[1, 0, 0]]);
        assert_eq!(
            dirty.candidate_chunks,
            [[1, -1, 0], [1, 0, 0], [1, 0, 1], [2, 0, 0]]
        );
        assert_eq!(dirty.node16, [[0, -1, 0], [0, 0, 0], [1, 0, 0]]);
        assert_eq!(affected(&[]), AffectedChunks::default());
    }
}

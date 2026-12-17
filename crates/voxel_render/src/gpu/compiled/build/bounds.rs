//! 由源槽推导编译流容量；不读邻域、不判定某个面是否可见。

use super::{Capacity, I3, MAX_QUADS, MAX_SLOPES, ModelVersion, RenderClass, WorkspaceMode};
use voxel::{BLOCK_SIZE, Slot, Symbol, shape::Shape};

const CELLS: u32 = 8 * 8 * 8;
const SLOT_CELLS: u32 = BLOCK_SIZE.pow(3) as u32;
const _: () = assert!(BLOCK_SIZE == 32 && MAX_SLOPES.is_multiple_of(CELLS));

pub(super) fn worst_case(n: u32) -> Capacity {
    Capacity {
        quads: n * MAX_QUADS,
        slopes: n * MAX_SLOPES,
    }
}

pub(super) fn capacity(
    mode: WorkspaceMode,
    snapshot: &ModelVersion,
    chunks: &[I3],
    classes: &[RenderClass; 256],
) -> Capacity {
    match mode {
        WorkspaceMode::Bounded => bounded(snapshot, chunks, classes),
        #[cfg(any(test, feature = "benchmarks"))]
        WorkspaceMode::WorstCase => worst_case(chunks.len() as u32),
    }
}

fn bounded(snapshot: &ModelVersion, chunks: &[I3], classes: &[RenderClass; 256]) -> Capacity {
    // plan 每槽只枚举一次非空掩码。批界可落在槽内；整槽的符号数仍是子集上界。
    let slot_key = |c: I3| c >> I3::splat(2);
    let mut sum = Capacity::default();
    for group in chunks.chunk_by(|a, b| slot_key(*a) == slot_key(*b)) {
        let n = group.len() as u32;
        let Some(slot) = snapshot.block_slot(slot_key(group[0])) else {
            return worst_case(chunks.len() as u32);
        };
        let part = slot_capacity(slot, n, classes);
        sum.quads += part.quads;
        sum.slopes += part.slopes;
    }
    sum
}

fn slot_capacity(slot: &Slot, n: u32, classes: &[RenderClass; 256]) -> Capacity {
    let opaque_full = |sym: Symbol| {
        sym.shape() == Shape::Full.as_u8()
            && classes[sym.material() as usize] == RenderClass::Opaque
    };
    let mut only_opaque_full = true;
    let mut template_cells = 0;
    match slot {
        Slot::Empty => return Capacity::default(),
        Slot::Uniform(full) => only_opaque_full = opaque_full(full.symbol()),
        Slot::Chunk(chunk) => {
            let table = chunk.slots();
            for i in 0..u16::try_from(table.len()).expect("Block32 symbol slot count fits u16") {
                let sym = table.symbol_of(i).expect("live symbol slot");
                only_opaque_full &= opaque_full(sym);
                // 与 mesh.wgsl 的 slope_mask 同步；含斜面和半覆盖轴面。
                if sym.shape() > Shape::Full as u8 {
                    template_cells += u32::from(table.count_of(i));
                }
            }
        }
    }
    let occupied = slot.occupied_voxels();
    let mut quads = (6 * occupied).min(MAX_QUADS * n);
    if only_opaque_full {
        // 每轴 64 行，8 格最多 4 段，每段至多 2 个端面。另按整槽计：
        // 一个 Chunk8 至多贴槽的三面，槽内露面必邻空气，即使邻块不在本批
        // 也由同快照的 halo 遮挡。每个空格至多贡献 6 面，材质切分不增加单位面。
        let exterior = (3 * 8 * 8 * n).min(6 * BLOCK_SIZE.pow(2) as u32);
        quads = quads
            .min(3 * 64 * 8 * n)
            .min(exterior + 6 * (SLOT_CELLS - occupied));
    }
    Capacity {
        quads,
        slopes: template_cells.min(CELLS * n) * (MAX_SLOPES / CELLS),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use voxel::VoxelModel;

    #[test]
    fn missing_slot_falls_back_for_the_whole_bounded_batch() {
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        edit.set_block_uniform(I3::ZERO, Symbol::from_geometry(1, 0))
            .unwrap();
        edit.publish();
        let source = model.snapshot();
        let classes = [RenderClass::Opaque; 256];
        let reserve = |mode, chunks: &[I3]| capacity(mode, &source, chunks, &classes);
        let keys = [I3::ZERO, I3::new(4, 0, 0)];
        assert!(source.block_slot(I3::X).is_none());
        assert_ne!(reserve(WorkspaceMode::Bounded, &keys[..1]), worst_case(1));
        assert_eq!(reserve(WorkspaceMode::WorstCase, &keys[..1]), worst_case(1));
        assert_eq!(reserve(WorkspaceMode::Bounded, &keys), worst_case(2));
    }

    #[test]
    fn only_opaque_full_cells_bound_internal_endpoints() {
        let mut classes = [RenderClass::Opaque; 256];
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        edit.fill(I3::ZERO, I3::splat(31), Symbol::from_geometry(1, 0))
            .unwrap();
        edit.publish();
        let source = model.snapshot();
        let slot = source.block_slot(I3::ZERO).unwrap();
        assert_eq!(
            slot_capacity(slot, 1, &classes),
            Capacity {
                quads: 192,
                slopes: 0
            }
        );
        for class in [RenderClass::Blend, RenderClass::Masked] {
            classes[0] = class;
            assert_eq!(
                slot_capacity(slot, 1, &classes),
                Capacity {
                    quads: MAX_QUADS,
                    slopes: 0
                }
            );
        }
    }

    #[test]
    fn slot_boundary_and_internal_holes_bound_even_partial_batches() {
        let classes = [RenderClass::Opaque; 256];
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        edit.fill(I3::ZERO, I3::splat(31), Symbol::from_geometry(1, 255))
            .unwrap();
        edit.set(I3::splat(8), Symbol::AIR).unwrap();
        edit.publish();
        let source = model.snapshot();
        let slot = source.block_slot(I3::ZERO).unwrap();
        assert_eq!(slot_capacity(slot, 1, &classes).quads, 3 * 64 + 6);
        assert_eq!(slot_capacity(slot, 64, &classes).quads, 6 * 32 * 32 + 6);
    }

    #[test]
    fn split_negative_slot_bounds_template_occurrences_not_palette_size() {
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        for x in [-32, -31, -1] {
            edit.set(
                I3::new(x, 0, 0),
                Symbol::from_geometry(Shape::RampUpXPos as u8, 255),
            )
            .unwrap();
        }
        edit.publish();
        let source = model.snapshot();
        let classes = [RenderClass::Opaque; 256];
        let chunks = [I3::new(-4, 0, 0), I3::new(-1, 0, 0)];
        for group in [&chunks[..1], &chunks[1..], &chunks[..]] {
            let cap = capacity(WorkspaceMode::Bounded, &source, group, &classes);
            assert_eq!((cap.quads, cap.slopes), (18, 48));
        }
    }

    #[test]
    fn wide_slot_counts_template_after_all_256_full_materials() {
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        for m in 0u8..=255 {
            let p = I3::new(i32::from(m % 8), i32::from(m / 8 % 8), i32::from(m / 64));
            edit.set(p, Symbol::from_geometry(1, m)).unwrap();
        }
        edit.set(I3::new(0, 0, 4), Symbol::from_geometry(61, 255))
            .unwrap();
        edit.publish();
        let snapshot = model.snapshot();
        let classes = [RenderClass::Opaque; 256];
        let cap = capacity(WorkspaceMode::Bounded, &snapshot, &[I3::ZERO], &classes);
        assert_eq!((cap.quads, cap.slopes), (6 * 257, MAX_SLOPES / CELLS));
    }
}

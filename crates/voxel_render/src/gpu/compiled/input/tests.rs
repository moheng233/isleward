use super::*;
use voxel::{Symbol, VoxelModel};

#[test]
fn sparse_pages_list_only_occupied_chunk8_keys() {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    edit.fill(I3::splat(-32), I3::splat(-1), Symbol::from_geometry(1, 0))
        .unwrap();
    for p in [
        I3::new(0, 0, 0),
        I3::new(7, 1, 0), // 同一个 Chunk8，不新增键。
        I3::new(9, 0, 0),
        I3::new(26, 7, 0),
        I3::new(17, 31, 31),
        I3::new(4097, -3073, 65),
    ] {
        edit.set(p, Symbol::from_geometry(2, 0)).unwrap();
    }
    edit.publish();

    let snapshot = model.snapshot();
    let pages = all_pages(&snapshot);
    assert_eq!(pages.len(), 3);
    assert_eq!(pages[&[-1; 3]].len(), 64);
    assert_eq!(pages[&[-1; 3]][0], I3::splat(-4));
    assert_eq!(pages[&[-1; 3]][63], I3::splat(-1));
    assert_eq!(
        pages[&[0; 3]],
        [I3::ZERO, I3::X, I3::new(3, 0, 0), I3::new(2, 3, 3)]
    );
    assert_eq!(pages[&[128, -97, 2]], [I3::new(512, -385, 8)]);
    assert_eq!(pages[&[0; 3]], page_chunks(&snapshot, [0; 3]));
    assert!(page_chunks(&snapshot, [10, 10, 10]).is_empty());
}

#[test]
fn removing_last_voxel_drops_its_page_and_invalidates_only_axial_halo_reads() {
    let mut model = VoxelModel::empty();
    let left = I3::new(-1, 4, 7);
    let right = I3::new(0, 4, 7);
    let solid = Symbol::cube(0);
    let mut edit = model.begin_edit();
    edit.set(left, solid).unwrap();
    edit.set(right, Symbol::from_geometry(2, 1)).unwrap();
    edit.publish();
    let before = model.snapshot();

    let mut edit = model.begin_edit();
    edit.set(left, Symbol::AIR).unwrap();
    edit.publish();
    let after = model.snapshot();

    assert_eq!(
        changed_chunks(&before, &after),
        BTreeSet::from([[-1, 0, 0], [0, 0, 0], [-1, 0, 1]])
    );
    assert!(page_chunks(&after, [-1, 0, 0]).is_empty());
    assert_eq!(page_chunks(&after, [0; 3]), [I3::ZERO]);
    assert_eq!(before.symbol_at(left), solid);
}

#[test]
fn exact_dirtiness_does_not_expand_to_the_journal_aabb() {
    let mut model = VoxelModel::empty();
    let solid = Symbol::cube(0);
    let mut edit = model.begin_edit();
    edit.set(I3::new(11, 1, 1), solid).unwrap();
    edit.publish();
    let before = model.snapshot();

    let mut edit = model.begin_edit();
    edit.set(I3::new(1, 1, 1), solid).unwrap();
    edit.set(I3::new(17, 1, 1), solid).unwrap();
    edit.publish();
    let after = model.snapshot();
    assert_eq!(
        changed_chunks(&before, &after),
        BTreeSet::from([[0, 0, 0], [2, 0, 0]])
    );
}

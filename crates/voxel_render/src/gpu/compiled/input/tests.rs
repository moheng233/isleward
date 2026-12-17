use super::*;
use crate::gpu::scene_shared::mesh::HALO_WORDS;
use raw::halo_offset;
use voxel::{Symbol, surface_ir::codec::RenderClass};

const OPAQUE: [RenderClass; 256] = [RenderClass::Opaque; 256];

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
fn halos_preserve_negative_octants_cross_slot_samples_and_material_zero() {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    edit.fill(I3::splat(-32), I3::splat(-1), Symbol::from_geometry(1, 0))
        .unwrap();
    for i in 1..8 {
        let p = I3::new(i & 1, (i >> 1) & 1, i >> 2) - I3::ONE;
        edit.set(p, Symbol::from_geometry(2, i as u8)).unwrap();
    }
    edit.set(I3::X, Symbol::from_geometry(3, 0)).unwrap();
    edit.publish();

    let snapshot = model.snapshot();
    let mut classes = OPAQUE;
    classes[0] = RenderClass::Masked;
    classes[7] = RenderClass::Blend;
    let chunks = [I3::splat(-1), I3::ZERO, I3::splat(-4), I3::new(-3, -2, -3)];
    let batch = build_batch(&snapshot, &chunks, &classes);
    assert_eq!(batch.halo.len(), chunks.len() * HALO_WORDS);
    assert_eq!(
        batch.origins,
        [
            [-16, -16, -16, 0],
            [0; 4],
            [-32, -32, -32, 0],
            [-32, -16, -32, 0]
        ]
    );
    let (records, remainder) = batch.halo.as_chunks::<HALO_WORDS>();
    assert!(remainder.is_empty());
    for ((chunk, words), octant) in chunks.into_iter().zip(records).zip([0x888, 0, 0, 0x808]) {
        assert_eq!(words[0], octant);
        for (offset, &word) in words[1..].iter().enumerate() {
            let offset = offset as i32;
            let p = chunk * 8 + I3::new(offset % 10, (offset / 10) % 10, offset / 100) - I3::ONE;
            let symbol = snapshot.symbol_at(p);
            let class = classes[symbol.material() as usize];
            assert_eq!(word, u32::from(symbol.0) | (class as u32) << 16, "{p:?}");
        }
    }
}

#[test]
fn removing_last_voxel_drops_its_page_and_updates_the_face_halo() {
    let mut model = VoxelModel::empty();
    let left = I3::new(-1, 4, 7);
    let right = I3::new(0, 4, 7);
    let solid = Symbol::from_geometry(1, 0);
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
        dirty_pages(&model, &after, before.version()).unwrap(),
        BTreeSet::from([[-1, 0, 0], [0; 3]])
    );
    assert!(page_chunks(&after, [-1, 0, 0]).is_empty());
    assert_eq!(page_chunks(&after, [0; 3]), [I3::ZERO]);
    let mut batch = build_batch(&before, &[I3::ZERO], &OPAQUE);
    let border_sample = 1 + halo_offset(0, 5, 8);
    assert_eq!(batch.halo[border_sample], u32::from(solid.0));
    batch.refill(&after, &[I3::ZERO], &OPAQUE);
    assert_eq!(batch.halo[border_sample], 0);
    assert_eq!(before.symbol_at(left), solid);
}

#[test]
fn journal_limits_fast_path_to_touched_faces_and_falls_back_when_evicted() {
    let mut model = VoxelModel::with_history_capacity(2);
    let mut edit = model.begin_edit();
    edit.set(I3::new(-28, 28, 8), Symbol::from_geometry(1, 0))
        .unwrap();
    edit.publish();
    let first = model.version();

    let mut edit = model.begin_edit();
    edit.set(I3::new(-32, 31, 7), Symbol::from_geometry(2, 0))
        .unwrap();
    edit.publish();
    let second = model.snapshot();
    assert_eq!(
        dirty_pages(&model, &second, first).unwrap(),
        BTreeSet::from([[-1, 0, 0], [-2, 0, 0], [-1, 1, 0]])
    );

    let mut edit = model.begin_edit();
    edit.fill(I3::splat(64), I3::splat(95), Symbol::from_geometry(1, 8))
        .unwrap();
    edit.publish();
    let third = model.snapshot();
    let whole_page = BTreeSet::from([
        [2, 2, 2],
        [1, 2, 2],
        [3, 2, 2],
        [2, 1, 2],
        [2, 3, 2],
        [2, 2, 1],
        [2, 2, 3],
    ]);
    assert_eq!(
        dirty_pages(&model, &third, second.version()).unwrap(),
        whole_page
    );
    let mut combined = whole_page;
    combined.extend([
        [-1, 0, 0],
        [-2, 0, 0],
        [0, 0, 0],
        [-1, -1, 0],
        [-1, 1, 0],
        [-1, 0, -1],
        [-1, 0, 1],
    ]);
    assert_eq!(dirty_pages(&model, &third, first).unwrap(), combined);
    assert_eq!(dirty_pages(&model, &third, 0), None);
    assert_eq!(dirty_pages(&model, &third, third.version() + 1), None);
    assert!(
        dirty_pages(&model, &third, third.version())
            .unwrap()
            .is_empty()
    );
}

#[test]
fn batch_storage_scales_with_requested_keys_and_can_be_reused() {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    edit.fill(I3::ZERO, I3::new(63, 31, 31), Symbol::from_geometry(1, 0))
        .unwrap();
    edit.publish();
    let snapshot = model.snapshot();
    let first = page_chunks(&snapshot, [0; 3]);
    let second = page_chunks(&snapshot, [1, 0, 0]);
    let mut batch = build_batch(&snapshot, &first, &OPAQUE);
    let halo = batch.halo.as_ptr();
    let origins = batch.origins.as_ptr();
    assert_eq!(batch.halo.len(), 64 * HALO_WORDS);
    assert_eq!(batch.origins.len(), 64);
    batch.refill(&snapshot, &second[..1], &OPAQUE);
    assert_eq!(batch.halo.as_ptr(), halo);
    assert_eq!(batch.origins.as_ptr(), origins);
    assert_eq!(batch.halo.len(), HALO_WORDS);
    assert_eq!(batch.origins, [[32, 0, 0, 0]]);
    batch.refill(&snapshot, &[], &OPAQUE);
    assert!(batch.halo.is_empty() && batch.origins.is_empty());
}

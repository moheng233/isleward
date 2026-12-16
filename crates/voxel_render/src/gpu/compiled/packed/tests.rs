use std::sync::Arc;

use voxel::{MaterialId, StateId, VoxelModel};

use super::*;

const OPAQUE: [RenderClass; 256] = [RenderClass::Opaque; 256];
const FULL_0: Symbol = Symbol::from_geometry(1, 0);
const FULL_255: Symbol = Symbol::from_geometry(1, 255);
const SLOPE_255: Symbol = Symbol::from_geometry(2, 255);

// 独立按设备端 ABI 解码，而非调用打包器的 Grid 寻址。
fn entry(words: &[u32], [x, y, z]: [i32; 3]) -> u32 {
    let [sx, sy, sz] = std::array::from_fn(|axis| words[axis] as i32);
    assert!((0..sx).contains(&x) && (0..sy).contains(&y) && (0..sz).contains(&z));
    words[260 + (x + sx * (y + sy * z)) as usize]
}

fn sample(batch: &PackedBatch, chunk: usize, delta: I3) -> Option<Symbol> {
    let [sx, sy] = [batch.words[0] as i32, batch.words[1] as i32];
    let center = batch.origins[chunk][3] >> 3;
    let start = I3::new(center % sx, center / sx % sy, center / (sx * sy));
    let brick = start + delta.div_euclid(I3::splat(4));
    let desc = entry(&batch.words, brick.to_array());
    if desc == u32::MAX {
        return None;
    }
    if desc >> 31 == 0 {
        return Some(Symbol(u16::try_from(desc).unwrap()));
    }
    let [x, y, z] = delta.rem_euclid(I3::splat(4)).to_array();
    let cell = x + 4 * (y + 4 * z);
    let base = (desc & 0x7fff_ffff) as usize;
    Some(Symbol(
        (batch.words[base + cell as usize / 2] >> ((cell & 1) * 16)) as u16,
    ))
}

fn assert_halos(
    batch: &PackedBatch,
    snapshot: &ModelVersion,
    chunks: &[I3],
    classes: &[RenderClass; 256],
) {
    assert_eq!(batch.origins.len(), chunks.len());
    for (index, &key) in chunks.iter().enumerate() {
        let center = key * 8;
        let [x, y, z] = (center & I3::splat(!15)).to_array();
        let [ox, oy, oz] = ((center - I3::new(x, y, z)) / 8).to_array();
        let origin = batch.origins[index];
        assert_eq!(
            (&origin[..3], origin[3] & 7),
            (&[x, y, z][..], ox + 2 * oy + 4 * oz)
        );
        for z in -1..=8 {
            for y in -1..=8 {
                for x in -1..=8 {
                    let delta = I3::new(x, y, z);
                    let p = center + delta;
                    let raw = sample(batch, index, delta).expect("requested halo must be resident");
                    let expected = snapshot.symbol_at(p);
                    let cell = u32::from(raw.0) | batch.words[4 + usize::from(raw.material())];
                    assert_eq!(
                        cell,
                        cell_word(expected, classes[usize::from(expected.material())]),
                        "{p:?}"
                    );
                }
            }
        }
    }
}

fn mixed_block() -> Chunk {
    Chunk::from_fn(|x, _, _| if x & 1 == 0 { FULL_0 } else { FULL_255 }).unwrap()
}

#[test]
fn tiled_neighbors_share_dense_bricks_only_within_the_same_snapshot() {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    edit.set_block(I3::ZERO, Arc::new(mixed_block())).unwrap();
    edit.publish();
    let source = model.snapshot();
    let mut batch = PackedBatch::default();
    for axis in [I3::X, I3::Y, I3::Z] {
        let keys = [I3::ONE + axis, I3::ONE];
        batch
            .tiled(keys.into_iter().map(|k| (source.as_ref(), k)), 2, &OPAQUE)
            .unwrap();
        assert_halos(&batch, &source, &keys, &OPAQUE);
        assert_eq!(batch.payload_bytes(), (64 + 32) * 128);
    }

    let mut other = VoxelModel::empty();
    let mut edit = other.begin_edit();
    edit.set(I3::new(16, 8, 8), SLOPE_255).unwrap();
    edit.publish();
    let sibling = other.snapshot();
    assert_eq!(source.version(), sibling.version());
    let tiles = [
        (source.as_ref(), I3::ONE),
        (sibling.as_ref(), I3::ONE + I3::X),
    ];
    batch
        .tiled(tiles.into_iter(), tiles.len(), &OPAQUE)
        .unwrap();
    assert_eq!(batch.payload_bytes(), (64 + 1) * 128);
    assert_eq!(sample(&batch, 0, I3::X * 8), Some(FULL_0));
    assert_eq!(sample(&batch, 1, I3::ZERO), Some(SLOPE_255));
}

#[test]
fn uniform_and_air_are_inline_even_at_a_negative_page_corner() {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    edit.set_block_uniform(I3::splat(-1), FULL_0).unwrap();
    edit.set_block_uniform(I3::ZERO, FULL_255).unwrap();
    edit.publish();
    let snapshot = model.snapshot();
    let mut classes = std::array::from_fn(|i| match i % 3 {
        0 => RenderClass::Masked,
        1 => RenderClass::Blend,
        _ => RenderClass::Opaque,
    });
    classes[255] = RenderClass::Blend;
    let mut batch = PackedBatch::default();
    let keys = [I3::splat(-1)];
    batch.refill(&snapshot, &keys, &classes).unwrap();

    assert_eq!(&batch.words[..4], &[4, 4, 4, 64]);
    assert_eq!(batch.origins, [[-16, -16, -16, (21 << 3) | 7]]);
    assert_eq!(
        &batch.words[4..260],
        &classes.map(|class| (class as u32) << 16)
    );
    assert_eq!(batch.words.len(), 260 + 64);
    assert_eq!(batch.payload_bytes(), 0);
    assert_eq!(entry(&batch.words, [0, 0, 0]), u32::from(FULL_0.0));
    assert_eq!(entry(&batch.words, [3, 3, 3]), u32::from(FULL_255.0));
    assert_eq!(entry(&batch.words, [3, 0, 0]), 0);
    assert_halos(&batch, &snapshot, &keys, &classes);
}

#[test]
fn mixed_payload_is_shared_and_keeps_all_raw_bits_in_order() {
    let high_material = Symbol::from_geometry(1, 224);
    let high_geometry = Symbol::from_geometry(61, 128);
    let high_state = Symbol::new(StateId::from_u8(73).unwrap(), MaterialId(254));
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    edit.fill(I3::new(8, 0, 0), I3::new(11, 3, 3), SLOPE_255)
        .unwrap();
    for (p, s) in [
        (I3::new(4, 0, 0), FULL_0),
        (I3::new(5, 0, 0), FULL_255),
        (I3::new(6, 0, 0), high_material),
        (I3::new(7, 0, 0), high_geometry),
        (I3::new(4, 1, 0), high_state),
        (I3::new(4, 0, 1), SLOPE_255),
    ] {
        edit.set(p, s).unwrap();
    }
    edit.publish();
    let snapshot = model.snapshot();
    // 乱序请求；一个异质源砖在两份覆盖中，只能附加一次。
    let keys = [I3::X, I3::ZERO];
    let mut batch = PackedBatch::default();
    batch.refill(&snapshot, &keys, &OPAQUE).unwrap();

    assert_eq!(&batch.words[..4], &[6, 4, 4, 96]);
    assert_eq!(
        batch.origins,
        [[0, 0, 0, (33 << 3) | 1], [0, 0, 0, 31 << 3]]
    );
    let offset = 260 + 96;
    assert_eq!(entry(&batch.words, [2, 1, 1]), 0x8000_0000 | offset as u32);
    assert_eq!(entry(&batch.words, [3, 1, 1]), u32::from(SLOPE_255.0));
    assert_eq!(batch.words.len(), offset + 32);
    assert_eq!(batch.payload_bytes(), 128);
    assert_eq!(
        batch.words[offset],
        u32::from(FULL_0.0) | u32::from(FULL_255.0) << 16
    );
    assert_eq!(
        batch.words[offset + 1],
        u32::from(high_material.0) | u32::from(high_geometry.0) << 16
    );
    assert_eq!(batch.words[offset + 2], u32::from(high_state.0));
    assert_eq!(batch.words[offset + 8], u32::from(SLOPE_255.0));
    assert_halos(&batch, &snapshot, &keys, &OPAQUE);
}

#[test]
fn all_halo_faces_edges_and_corners_cross_actual_macro_pages() {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    let symbols = [FULL_0, FULL_255, SLOPE_255, Symbol::from_geometry(3, 37)];
    let coords = [-9, -8, -5, -1, 0, 1, 4, 7, 8];
    for (iz, &z) in coords.iter().enumerate() {
        for (iy, &y) in coords.iter().enumerate() {
            for (ix, &x) in coords.iter().enumerate() {
                let s = symbols[(ix + 2 * iy + 3 * iz) % symbols.len()];
                edit.set(I3::new(x, y, z), s).unwrap();
            }
        }
    }
    edit.publish();
    let snapshot = model.snapshot();
    let mut batch = PackedBatch::default();
    let mut classes = OPAQUE;
    classes[0] = RenderClass::Blend;
    classes[255] = RenderClass::Masked;
    for keys in [
        [I3::new(-1, -2, -1), I3::splat(-1), I3::new(-2, -1, -1)],
        [I3::Y, I3::ZERO, I3::Z],
    ] {
        batch.refill(&snapshot, &keys, &classes).unwrap();
        assert_halos(&batch, &snapshot, &keys, &classes);
        assert!(batch.words.len() <= max_words(&keys));
    }
}

#[test]
fn sparse_batch_does_not_read_dense_content_inside_uncovered_aabb() {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    edit.set_block(I3::ONE, mixed_block()).unwrap();
    edit.set(I3::ZERO, FULL_0).unwrap();
    edit.set(I3::new(120, 120, 56), FULL_255).unwrap();
    edit.publish();
    let snapshot = model.snapshot();
    assert_eq!(snapshot.symbol_at(I3::splat(32)), FULL_0);
    assert_eq!(snapshot.symbol_at(I3::new(33, 32, 32)), FULL_255);

    let keys = [I3::ZERO, I3::new(15, 15, 7)];
    let mut batch = PackedBatch::default();
    batch.refill(&snapshot, &keys, &OPAQUE).unwrap();
    assert_eq!(&batch.words[..4], &[34, 34, 18, 20_808]);
    assert_eq!(entry(&batch.words, [9, 9, 9]), u32::MAX);
    let directory = &batch.words[260..260 + 20_808];
    assert_eq!(directory.iter().filter(|&&d| d != u32::MAX).count(), 2 * 64);
    assert_eq!(directory.iter().filter(|&&d| d == 0).count(), 2 * 64 - 2);
    assert_eq!(batch.payload_bytes(), 2 * 128);
    assert_eq!(max_words(&keys), 260 + 20_808 + 2 * 64 * 32);
    assert_halos(&batch, &snapshot, &keys, &OPAQUE);
}

#[test]
fn dense_1024_chunk_wave_can_reach_the_exact_word_budget() {
    let dense = Arc::new(mixed_block());
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    for bz in -1..=2 {
        for by in -1..=4 {
            for bx in -1..=4 {
                edit.set_block(I3::new(bx, by, bz), Arc::clone(&dense))
                    .unwrap();
            }
        }
    }
    edit.publish();
    let snapshot = model.snapshot();

    // 每轴每隔两块及末块就覆盖整个扩边盒；再添加不同的键至真实波次上限。
    let (mut keys, extra): (Vec<_>, Vec<_>) = (0..8)
        .flat_map(|z| (0..16).flat_map(move |y| (0..16).map(move |x| I3::new(x, y, z))))
        .partition(|p| {
            (p.x % 2 == 0 || p.x == 15) && (p.y % 2 == 0 || p.y == 15) && (p.z % 2 == 0 || p.z == 7)
        });
    keys.extend(extra.into_iter().take(1024 - keys.len()));
    let mut batch = PackedBatch::default();
    batch.refill(&snapshot, &keys, &OPAQUE).unwrap();

    assert_eq!(&batch.words[..4], &[34, 34, 18, 20_808]);
    assert_eq!(max_words(&keys), 686_924);
    assert_eq!(batch.words.len(), max_words(&keys));
    assert_eq!(batch.origins.len(), 1024);
    assert_eq!(batch.payload_bytes(), 20_808 * 128);
    let payload = 260 + 20_808;
    let mut offsets: Vec<_> = batch.words[260..payload]
        .iter()
        .map(|&d| {
            assert!(d != u32::MAX && d >> 31 == 1);
            (d & 0x7fff_ffff) as usize
        })
        .collect();
    offsets.sort_unstable();
    assert!(
        offsets
            .into_iter()
            .eq((payload..batch.words.len()).step_by(32))
    );
}

#[test]
fn signed_minimum_negative_neighbor_is_air_not_the_opposite_edge() {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    edit.set_block_uniform(I3::new(i32::MIN / 32, 0, 0), FULL_0)
        .unwrap();
    edit.set_block_uniform(I3::new(i32::MAX / 32, 0, 0), FULL_255)
        .unwrap();
    edit.publish();
    let snapshot = model.snapshot();
    assert_eq!(snapshot.symbol_at(I3::new(i32::MIN, 0, 0)), FULL_0);
    assert_eq!(snapshot.symbol_at(I3::new(i32::MAX, 0, 0)), FULL_255);

    let keys = [I3::new(i32::MIN / 8, 0, 0)];
    let mut batch = PackedBatch::default();
    batch.refill(&snapshot, &keys, &OPAQUE).unwrap();
    assert_eq!(batch.origins, [[i32::MIN, 0, 0, 21 << 3]]);
    assert_eq!(sample(&batch, 0, I3::ZERO), Some(FULL_0));
    assert_eq!(sample(&batch, 0, -I3::X), Some(Symbol::AIR));
    assert_eq!(sample(&batch, 0, I3::new(-4, 3, 3)), Some(Symbol::AIR));
}

#[test]
fn refill_reuses_storage_and_rejects_invalid_grids() {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    edit.set_block(I3::ZERO, mixed_block()).unwrap();
    edit.publish();
    let snapshot = model.snapshot();
    let mut batch = PackedBatch::default();
    batch
        .refill(&snapshot, &[I3::ZERO, I3::X], &OPAQUE)
        .unwrap();
    let storage = (batch.words.as_ptr(), batch.origins.as_ptr());
    assert!(batch.payload_bytes() > 0);

    let empty = VoxelModel::empty().snapshot();
    batch.refill(&empty, &[I3::ZERO], &OPAQUE).unwrap();
    assert_eq!(storage, (batch.words.as_ptr(), batch.origins.as_ptr()));
    assert_eq!(batch.words.len(), 260 + 64);
    assert_eq!(batch.payload_bytes(), 0);
    assert!(batch.words[260..].iter().all(|&d| d == 0));
    batch.refill(&snapshot, &[], &OPAQUE).unwrap();
    assert!(batch.words.is_empty() && batch.origins.is_empty());
    assert_eq!(max_words(&[]), 0);
    assert_eq!(batch.payload_bytes(), 0);
    for keys in [
        [-I3::X, I3::ZERO],
        [I3::splat(i32::MIN); 2],
        [I3::new(i32::MAX / 8, 0, 0); 2],
    ] {
        assert_eq!(max_words(&keys), usize::MAX);
        assert!(batch.refill(&snapshot, &keys, &OPAQUE).is_err());
        assert!(batch.words.is_empty() && batch.origins.is_empty());
    }
}

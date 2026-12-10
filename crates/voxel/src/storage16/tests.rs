use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use super::directory::{Node, Region, Sector};
use super::leaf::Body;
use super::*;
use crate::{Aabb, Chunk, Shape, VoxelModel};

const LAYOUTS: [LeafLayout; 2] = [LeafLayout::DenseBrickMajor, LeafLayout::SparseBricks];
const ENTITY: Entity16 = Entity16 {
    id: 49,
    generation: 3,
};
const A: Symbol = Symbol::new(Shape::Full.as_u8(), 11);
const B: Symbol = Symbol::new(Shape::Full.as_u8(), 19);
const RAMP: Symbol = Symbol::new(Shape::RampUpXNeg.as_u8(), 11);

fn bbox(min: I3, max: I3) -> Aabb {
    Aabb { min, max }
}
fn cube(edge: i32) -> Aabb {
    bbox(I3::ZERO, I3::splat(edge - 1))
}

#[test]
fn floor_keys_and_dirty_bits_cover_full_signed_domain_without_alias() {
    for layout in LAYOUTS {
        let base = Snapshot16::empty(ENTITY, layout);
        let mut ed = base.begin_edit(708);
        let mut truth = BTreeMap::<[i32; 3], u64>::new();
        let mut points = Vec::new();
        for (i, c) in [
            i32::MIN,
            -257,
            -256,
            -65,
            -64,
            -17,
            -16,
            -5,
            -4,
            -1,
            0,
            3,
            4,
            15,
            16,
            63,
            64,
            255,
            256,
            1 << 25,
            i32::MAX,
        ]
        .into_iter()
        .enumerate()
        {
            let p = I3::new(c, c.saturating_add(3), c.saturating_sub(29));
            let v = Symbol::new(1, i as u8);
            let key = p.to_array().map(|q| q.div_euclid(16));
            let [x, y, z] = p.to_array().map(|q| q.rem_euclid(16) / 4);
            *truth.entry(key).or_default() |= 1 << (x + 4 * y + 16 * z);
            ed.set(p, v);
            assert_eq!(ed.get(p), v);
            assert_eq!(base.get(p), Symbol::AIR);
            points.push((p, v));
        }
        let out = ed.publish();
        assert_eq!((out.diff.entity, out.diff.transaction_id), (ENTITY, 708));
        assert_eq!((out.diff.base_revision, out.diff.target_revision), (0, 1));
        assert_eq!(
            out.diff
                .chunks
                .iter()
                .map(|c| (c.chunk.to_array(), c.dirty_brick_mask))
                .collect::<Vec<_>>(),
            truth.into_iter().collect::<Vec<_>>()
        );
        for (p, v) in points {
            assert_eq!(out.snapshot.get(p), v);
        }

        // 夹取盒角再减块原点，不能因溢出得到负的局部下标。
        let mut e = out.snapshot.begin_edit(709);
        for lo in [i32::MIN, i32::MAX - 3] {
            e.fill(bbox(I3::splat(lo), I3::splat(lo + 3)), RAMP);
            assert_eq!(e.get(I3::splat(lo + 2)), RAMP);
        }
        assert_eq!(e.publish().diff.chunks.len(), 2);
    }
}

#[test]
fn empty_noop_and_slope_fill_are_not_solid_or_air() {
    for layout in LAYOUTS {
        let base = Snapshot16::empty(ENTITY, layout);
        let mut e = base.begin_edit(1);
        e.set(I3::splat(-1), Symbol::AIR);
        e.fill(cube(64), Symbol::AIR);
        e.fill(Aabb::EMPTY, A);
        let noop = e.publish();
        assert!(noop.diff.chunks.is_empty());
        assert_eq!(noop.snapshot.revision(), 0);
        assert_eq!(noop.metrics, EditMetrics16::default());
        assert_eq!(noop.snapshot.census(), Census16::default());
        assert_eq!(Snapshot16::retained(&[noop.snapshot]).leaf_bytes, 0);

        let mut e = base.begin_edit(2);
        e.fill(cube(16), RAMP);
        let r = e.publish();
        assert_eq!(
            r.diff.chunks,
            [ChunkDelta16 {
                chunk: I3::ZERO,
                dirty_brick_mask: u64::MAX
            }]
        );
        assert_eq!(r.snapshot.chunk_kind(I3::ZERO), ChunkKind16::Mixed);
        assert_eq!(r.snapshot.census().mixed_bricks, 64);
        assert_eq!(r.snapshot.census().occupied_voxels, 4096);
        assert_eq!(r.metrics.sealed_payload_bytes, 8192);
        assert_eq!(r.snapshot.get(I3::splat(15)), RAMP);
        let mut e = r.snapshot.begin_edit(3);
        e.fill(cube(16), RAMP);
        let repeat = e.publish();
        assert_eq!(repeat.metrics.expanded_chunks, 0);
        assert!(repeat.diff.chunks.is_empty());
        let mut e = r.snapshot.begin_edit(4);
        e.fill(cube(16), A);
        let full = e.publish();
        assert_eq!(full.metrics.expanded_chunks, 0);
        assert_eq!(
            full.snapshot.chunk_kind(I3::ZERO),
            ChunkKind16::UniformSolid(FullSymbol::new(A).unwrap())
        );
        assert_eq!(full.snapshot.census().uniform_bricks, 64);
        // 几何依旧完整，但换一个材质 ID 已不是均质叶，也只改变一个砖。
        let mut e = full.snapshot.begin_edit(5);
        e.set(I3::splat(15), B);
        let mixed = e.publish();
        assert_eq!(mixed.diff.chunks[0].dirty_brick_mask, 1 << 63);
        assert_eq!(mixed.snapshot.chunk_kind(I3::ZERO), ChunkKind16::Mixed);
        assert_eq!(mixed.snapshot.census().occupied_voxels, 4096);
        assert_eq!(r.snapshot.get(I3::splat(15)), RAMP);
    }
}

#[test]
fn layout_capacity_keeps_inline_tags_and_one_contiguous_mixed_brick_stream() {
    for layout in LAYOUTS {
        let mut e = Snapshot16::empty(ENTITY, layout).begin_edit(1);
        e.fill(cube(4), A); // 一砖同一 FullSymbol。
        e.fill(bbox(I3::new(4, 0, 0), I3::new(7, 3, 3)), RAMP); // 整砖同一斜面仍为 mixed。
        e.set(I3::splat(15), B); // 最末砖只有一格。
        let p = e.publish();
        let c = p.snapshot.census();
        assert_eq!(
            (c.uniform_bricks, c.mixed_bricks, c.occupied_voxels),
            (1, 2, 129)
        );
        let r = Snapshot16::retained(std::slice::from_ref(&p.snapshot));
        assert_eq!(r.requested_bytes, r.leaf_bytes + r.directory_bytes);
        assert_eq!(r.allocations, r.leaf_allocations + r.directory_allocations);
        match layout {
            LeafLayout::DenseBrickMajor => {
                assert_eq!(
                    (
                        r.mixed_payload_bytes,
                        r.uniform_symbol_bytes,
                        r.leaf_allocations
                    ),
                    (8192, 0, 1)
                );
                assert_eq!(p.metrics.packed_bytes, 0);
            }
            LeafLayout::SparseBricks => {
                assert_eq!(
                    (
                        r.mixed_payload_bytes,
                        r.uniform_symbol_bytes,
                        r.leaf_allocations
                    ),
                    (256, 2, 2)
                );
                assert_eq!(p.metrics.packed_bytes, 258);
            }
        }
        assert_eq!(Snapshot16::retained(&[p.snapshot.clone(), p.snapshot]), r);
    }
}

#[test]
fn per_leaf_scratch_is_reused_across_fills_and_only_net_bricks_are_published() {
    for layout in LAYOUTS {
        let mut seed = Snapshot16::empty(ENTITY, layout).begin_edit(1);
        seed.fill(cube(4), A);
        let old_point = I3::new(5, 0, 0);
        seed.set(old_point, B);
        let base = seed.publish().snapshot;
        let mut e = base.begin_edit(2);
        e.set(I3::ZERO, Symbol::AIR);
        e.fill(cube(16), B);
        e.fill(cube(16), Symbol::AIR);
        e.fill(cube(4), A);
        e.set(old_point, B);
        let q = I3::new(15, 2, 9); // 3 + 4×0 + 16×2
        for i in 0..1025 {
            e.set(q, if i % 2 == 0 { RAMP } else { A });
        }
        assert_eq!(e.get(q), RAMP);
        let out = e.publish();
        assert_eq!(out.metrics.expanded_chunks, 1);
        assert_eq!(out.metrics.workspace_bytes, size_of::<Body>());
        assert_eq!(
            out.metrics.copied_payload_bytes,
            if layout == LeafLayout::DenseBrickMajor {
                8192
            } else {
                128
            }
        );
        assert_eq!(
            out.diff.chunks,
            [ChunkDelta16 {
                chunk: I3::ZERO,
                dirty_brick_mask: 1 << 35
            }]
        );
        let mut undo_inside = out.snapshot.begin_edit(3);
        undo_inside.set(q, Symbol::AIR);
        undo_inside.set(q, RAMP);
        let same = undo_inside.publish();
        assert_eq!(same.metrics.expanded_chunks, 1);
        assert_eq!(same.metrics.compared_bricks, 1);
        assert_eq!(
            (
                same.metrics.sealed_chunks,
                same.metrics.root_copies,
                same.metrics.directory_time
            ),
            (0, 0, Duration::ZERO)
        );
        assert!(same.diff.chunks.is_empty());
        assert_eq!(same.snapshot.revision(), out.snapshot.revision());
        assert!(Arc::ptr_eq(
            same.snapshot.roots.as_ref().unwrap(),
            out.snapshot.roots.as_ref().unwrap()
        ));
        assert_eq!(base.get(q), Symbol::AIR);
        assert_eq!(out.snapshot.get(q), RAMP);
    }
}

#[test]
fn uniform_sector_replaces_descendants_and_collapses_after_hole_repair() {
    let mut e = Snapshot16::empty(ENTITY, LeafLayout::SparseBricks).begin_edit(1);
    // 物理上没有任何混合叶，本测试仅生成 4096 个强制对外报告的块记录。
    e.fill(cube(256), A);
    let filled = e.publish();
    assert_eq!(filled.diff.chunks.len(), 4096);
    assert_eq!(
        (
            filled.metrics.expanded_chunks,
            filled.metrics.region_copies,
            filled.metrics.sector_copies
        ),
        (0, 0, 0)
    );
    assert_eq!(filled.snapshot.census().uniform_chunks, 4096);
    assert!(matches!(
        filled.snapshot.roots.as_ref().unwrap()[0].sector,
        Node::Flat(Flat::Solid(_))
    ));
    let point = I3::splat(65);
    let mut e = filled.snapshot.begin_edit(2);
    e.set(point, Symbol::AIR);
    let hole = e.publish();
    assert_eq!(
        hole.diff.chunks,
        [ChunkDelta16 {
            chunk: I3::splat(4),
            dirty_brick_mask: 1
        }]
    );
    assert_eq!(
        (
            hole.metrics.root_copies,
            hole.metrics.sector_copies,
            hole.metrics.region_copies
        ),
        (1, 1, 1)
    );
    assert_eq!(hole.snapshot.census().occupied_voxels, 256usize.pow(3) - 1);
    let mut e = hole.snapshot.begin_edit(3);
    e.set(point, A);
    let fixed = e.publish();
    assert_eq!(fixed.diff.chunks[0].dirty_brick_mask, 1);
    assert!(matches!(
        fixed.snapshot.roots.as_ref().unwrap()[0].sector,
        Node::Flat(Flat::Solid(_))
    ));
    assert_eq!(
        Snapshot16::retained(std::slice::from_ref(&fixed.snapshot)).leaf_allocations,
        0
    );
    let mut e = fixed.snapshot.begin_edit(4);
    e.fill(cube(256), Symbol::AIR);
    let clear = e.publish();
    assert!(clear.snapshot.roots.is_none());
    assert_eq!(clear.snapshot.census(), Census16::default());
    assert_eq!(filled.snapshot.get(point), A);
    assert_eq!(hole.snapshot.get(point), Symbol::AIR);
}

fn regions(s: &Snapshot16, sector_index: usize) -> &Arc<[Region; 64]> {
    let Sector::Branch(r) = &s.roots.as_ref().unwrap()[sector_index].sector else {
        panic!("应为混合 Sector")
    };
    r
}

#[test]
fn only_changed_ancestors_are_copied_and_old_allocations_live_until_last_reader() {
    for layout in LAYOUTS {
        let mut e = Snapshot16::empty(ENTITY, layout).begin_edit(1);
        for x in [0, 16, 64, 256] {
            e.set(I3::new(x, 0, 0), A);
        }
        let old = e.publish().snapshot;
        let old_root = Arc::downgrade(old.roots.as_ref().unwrap());
        let old_region = match &regions(&old, 0)[0] {
            Node::Branch(n) => n,
            _ => unreachable!(),
        };
        let alive: Box<dyn Fn() -> bool> = match &old_region[0] {
            Leaf::Dense(n) => {
                let w = Arc::downgrade(n);
                Box::new(move || w.upgrade().is_some())
            }
            Leaf::Sparse(n) => {
                let w = Arc::downgrade(n);
                Box::new(move || w.upgrade().is_some())
            }
            _ => unreachable!(),
        };
        let mut e = old.begin_edit(2);
        e.set(I3::ZERO, B);
        e.set(I3::new(4, 0, 0), RAMP);
        let p = e.publish();
        let new = p.snapshot;
        assert_eq!(
            (
                p.metrics.root_copies,
                p.metrics.sector_copies,
                p.metrics.region_copies
            ),
            (1, 1, 1)
        );
        assert!(!Arc::ptr_eq(regions(&old, 0), regions(&new, 0)));
        assert!(Arc::ptr_eq(regions(&old, 1), regions(&new, 1)));
        let (Node::Branch(r0), Node::Branch(r1)) = (&regions(&old, 0)[1], &regions(&new, 0)[1])
        else {
            unreachable!()
        };
        assert!(Arc::ptr_eq(r0, r1));
        assert_ne!(old.chunk_identity(I3::ZERO), new.chunk_identity(I3::ZERO));
        assert_eq!(old.chunk_identity(I3::X), new.chunk_identity(I3::X));
        let a = Snapshot16::retained(std::slice::from_ref(&old));
        let b = Snapshot16::retained(std::slice::from_ref(&new));
        let union = Snapshot16::retained(&[old.clone(), new.clone(), old.clone()]);
        assert!(union.requested_bytes > a.requested_bytes.max(b.requested_bytes));
        assert!(union.requested_bytes < a.requested_bytes + b.requested_bytes);
        assert_eq!(
            union.leaf_allocations,
            if layout == LeafLayout::DenseBrickMajor {
                5
            } else {
                10
            }
        );
        let reader = old.clone();
        drop(old);
        assert!(alive() && old_root.upgrade().is_some());
        std::thread::spawn(move || assert_eq!(reader.get(I3::ZERO), A))
            .join()
            .unwrap();
        assert!(!alive() && old_root.upgrade().is_none());
        assert_eq!(new.get(I3::ZERO), B);
    }
}

#[test]
fn blockwise_import_matches_every_old_voxel_including_all_slope_and_empty_octants() {
    let mut m = VoxelModel::empty();
    let mut e = m.begin_edit();
    e.set_block_uniform(I3::splat(-1), A).unwrap();
    e.fill(I3::ZERO, I3::splat(31), RAMP).unwrap();
    e.set_block(
        I3::new(9, -1, 0),
        Chunk::from_fn(|x, y, z| {
            if y < 16 && z < 16 {
                Symbol::AIR
            } else if x < 16 && z >= 16 {
                B
            } else if (x + y + z) % 5 == 0 {
                RAMP
            } else {
                A
            }
        })
        .unwrap(),
    )
    .unwrap();
    e.publish();
    let src = m.snapshot();
    let dense = Snapshot16::from_model(ENTITY, LAYOUTS[0], &src);
    let sparse = Snapshot16::from_model(ENTITY, LAYOUTS[1], &src);
    assert_eq!(dense.revision(), src.version());
    assert_eq!(dense.census(), sparse.census());
    assert_eq!(dense.census().occupied_voxels as u64, src.occupied_voxels());
    src.for_each_block(|b, slot| {
        for z in 0..32 {
            for y in 0..32 {
                for x in 0..32 {
                    let local = I3::new(x, y, z);
                    let p = b * 32 + local;
                    let expected = slot.read(local);
                    assert_eq!(dense.get(p), expected);
                    assert_eq!(sparse.get(p), expected);
                }
            }
        }
    });
    let mut e = sparse.begin_edit(40);
    e.set(I3::splat(12), B);
    let out = e.publish();
    assert_eq!(out.diff.base_revision, src.version());
    assert_eq!(out.diff.target_revision, src.version() + 1);
    assert_eq!(src.symbol_at(I3::splat(12)), RAMP);
}

#[test]
fn sibling_revisions_do_not_alias_and_discard_has_no_side_effects() {
    let base = Snapshot16::empty(ENTITY, LAYOUTS[0]);
    let mut stale = base.begin_edit(7);
    let mut live = base.begin_edit(8);
    stale.set(I3::ZERO, RAMP);
    live.set(I3::ZERO, A);
    let a = live.publish();
    let b = stale.publish();
    assert_eq!(a.diff.base_revision, b.diff.base_revision);
    assert_ne!(a.snapshot.revision(), b.snapshot.revision());
    assert_eq!((a.diff.transaction_id, b.diff.transaction_id), (8, 7));
    let mut discard = a.snapshot.begin_edit(9);
    discard.set(I3::ZERO, B);
    drop(discard);
    assert_eq!(a.snapshot.get(I3::ZERO), A);
    assert_eq!(b.snapshot.get(I3::ZERO), RAMP);
    assert_eq!(base.get(I3::ZERO), Symbol::AIR);
}

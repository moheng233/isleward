use super::*;
use crate::{
    Pose,
    geometry::{cell_colliders, contact::Response},
};
use glam::DQuat;
use voxel::{Shape, VoxelModel};

const GRID: GridKey = GridKey(97);
const MOTION: Generation = Generation(41);

fn density(_: voxel::MaterialId) -> f64 {
    1.
}

fn source(cell: IVec3, piece: u32) -> SourceKey {
    SourceKey::Cell {
        grid: GRID,
        cell,
        piece,
    }
}

fn part(part: u64, piece: u32) -> SourceKey {
    SourceKey::Part { part, piece }
}

fn cube(cell: IVec3) -> Collider {
    let min = cell.as_dvec3() * CELL;
    Collider::cuboid(min, min + CELL)
}

fn point(p: DVec3) -> Aabb {
    Aabb { min: p, max: p }
}

fn voxels(geometry: &Geometry, version: u64, prior: Option<&LocalTree>) -> LocalTree {
    geometry.sourced_tree(
        GRID,
        Revision::new(version),
        MOTION,
        [],
        prior.map(|tree| (tree, &[][..])),
    )
}

fn members(view: View<'_>, leaf: Merged, query: Aabb) -> Vec<Raw> {
    let mut result = Vec::new();
    assert!(!view.visit_members(leaf, query, |raw| {
        result.push(raw);
        false
    }));
    result.sort_unstable();
    result
}

fn assert_full(model: &VoxelModel, geometry: &Geometry, tree: &LocalTree) {
    let full = Geometry::compile(&model.snapshot(), None, density);
    let reference = voxels(&full, tree.snapshot().unwrap().revision.config(), None);
    assert_eq!(full.mass(), geometry.mass());
    assert_eq!(reference.colliders(), tree.colliders());
    assert_eq!(reference.surface().colliders(), tree.surface().colliders());
    for (i, c) in tree.colliders().iter().enumerate() {
        let raw = Raw(i);
        let span = tree.source_span(raw).unwrap();
        assert_eq!(reference.source_span(raw), Some(span));
        assert_eq!(tree.raw_for(span.key_at(c.min)), Some(raw));
        assert_eq!(tree.raw_for(span.key_at(c.max)), Some(raw));
        let mut hits = 0;
        tree.visit_merged(raw, |leaf| {
            assert!(members(View::Tree(tree), leaf, c.into()).contains(&raw));
            hits += 1;
            false
        });
        assert!(hits > 0);
    }
    for (i, c) in tree.surface().colliders().iter().enumerate() {
        let leaf = Merged(i);
        assert_eq!(
            members(View::Tree(tree), leaf, c.into()),
            members(View::Tree(&reference), leaf, c.into())
        );
    }
}

#[test]
fn half_open_uniform_and_declared_corner_pieces_survive_sorting() {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    edit.set_block_uniform(IVec3::new(-2, -1, 0), Symbol::cube(1))
        .unwrap();
    let mut expected = Vec::new();
    for (i, shape) in Shape::inner_corners().into_iter().enumerate() {
        let cell = IVec3::new(-32, i as i32, -32);
        let symbol = Symbol::from_geometry(shape as u8, 1);
        edit.set(cell, symbol).unwrap();
        for (j, c) in cell_colliders(cell, symbol).into_iter().enumerate() {
            expected.push((source(cell, j as u32), c));
        }
    }
    edit.publish();
    let g = Geometry::compile(&model.snapshot(), None, density);
    let tree = voxels(&g, 1, None);
    let view = View::Tree(&tree);
    assert_eq!(g.voxel_count(), 1 + expected.len());
    let span = SourceSpan::Cells {
        grid: GRID,
        lo: I64Vec3::new(-64, -32, 0),
        hi_exclusive: I64Vec3::new(-32, 0, 32),
    };
    assert_eq!(view.source_span(Raw(0)), Some(span));
    assert_eq!(
        span.key_at(view.raw(Raw(0)).max),
        source(IVec3::new(-33, -1, 31), 0)
    );
    for cell in [IVec3::new(-64, -32, 0), IVec3::new(-33, -1, 31)] {
        assert_eq!(view.raw_for(source(cell, 0)), Some(Raw(0)));
        assert_eq!(view.raw_for(source(cell, 1)), None);
        assert_eq!(
            view.raw_for(SourceKey::Cell {
                grid: GridKey(0),
                cell,
                piece: 0
            }),
            None
        );
    }
    for (key, expected) in expected {
        let raw = view.raw_for(key).unwrap();
        assert_eq!(view.raw(raw), &expected);
        assert_eq!(view.source_span(raw), Some(SourceSpan::One(key)));
    }
    let edge = cube(IVec3::splat(i32::MAX));
    let last = SourceSpan::cells(GRID, &edge);
    assert_eq!(last.key_at(edge.max), source(IVec3::splat(i32::MAX), 0));
    assert!(last.contains(source(IVec3::splat(i32::MAX), 0)));
}

#[test]
fn identical_parts_are_distinct_and_voxel_attachment_never_joins_them() {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    edit.set(IVec3::ZERO, Symbol::cube(1)).unwrap();
    edit.publish();
    let geometry = Geometry::compile(&model.snapshot(), None, density);
    for g in [&Geometry::default(), &geometry] {
        let parts = [
            (77, 2, cube(IVec3::X)),
            (77, 1, cube(2 * IVec3::X)),
            (90, 0, cube(4 * IVec3::X)),
            (85, 0, cube(4 * IVec3::X)),
        ];
        let tree = g.sourced_tree(GRID, Revision::new(7), MOTION, parts.clone(), None);
        let start = g.voxel_count();
        let view = View::Tree(&tree);
        assert_eq!(tree.surface().colliders().len(), start + 3);
        assert_eq!(tree.debug_colliders(start).filter(|(_, p)| *p).count(), 3);
        assert_eq!(view.raw_for(part(77, 1)), Some(Raw(start)));
        assert_eq!(view.raw_for(part(77, 2)), Some(Raw(start + 1)));
        let first = Merged(start);
        assert_eq!(view.leaf(first).min, IVec3::X.as_dvec3() * CELL);
        assert_eq!(
            members(view, first, view.leaf(first).into()),
            [Raw(start), Raw(start + 1)]
        );
        let query = point(DVec3::new(4.5, 0.5, 0.5) * CELL);
        let mut raw_hits = Vec::new();
        view.visit_raw(query, |raw, _| {
            raw_hits.push(view.source_span(raw).unwrap());
            false
        });
        assert_eq!(raw_hits.len(), 2);
        for key in [part(85, 0), part(90, 0)] {
            assert!(raw_hits.contains(&SourceSpan::One(key)));
        }
        let mut hits = 0;
        assert!(view.visit_raw(query, |_, _| {
            hits += 1;
            true
        }));
        assert_eq!(hits, 1);
        let swapped = g.sourced_tree(
            GRID,
            Revision::new(8),
            MOTION,
            parts.into_iter().rev(),
            Some((&tree, &[85, 90])),
        );
        let delta = swapped.snapshot().unwrap().change.unwrap();
        assert!(delta.old.is_empty() && delta.new.is_empty() && delta.reindex.is_empty());
        assert_eq!(swapped.colliders(), tree.colliders());
        let next = g.sourced_tree(
            GRID,
            Revision::new(9),
            MOTION,
            [
                (10, 0, cube(-IVec3::X)),
                (77, 2, cube(IVec3::X)),
                (77, 1, cube(2 * IVec3::X)),
                (90, 0, cube(4 * IVec3::X)),
            ],
            Some((&swapped, &[85, 10, 10])),
        );
        let delta = next.snapshot().unwrap().change.unwrap();
        assert_eq!(delta.old, [Aabb::from(&cube(4 * IVec3::X))]);
        assert_eq!(delta.new, [Aabb::from(&cube(-IVec3::X))]);
        assert!(delta.reindex.contains(&SourceSpan::One(part(90, 0))));
        assert_eq!(next.raw_for(part(85, 0)), None);
        assert_eq!(next.raw_for(part(77, 1)), Some(Raw(start + 1)));
    }
}

#[test]
fn whole_block_journal_reindexes_the_long_plate_but_only_wakes_the_hole() {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    for x in -5..5 {
        edit.set_block_uniform(IVec3::new(x, 0, 0), Symbol::cube(1))
            .unwrap();
    }
    edit.publish();
    let long = SourceSpan::Cells {
        grid: GRID,
        lo: I64Vec3::new(-160, 0, 0),
        hi_exclusive: I64Vec3::new(160, 32, 32),
    };
    let mut g = Geometry::compile(&model.snapshot(), None, density);
    let mut tree = voxels(&g, 1, None);
    let hole = IVec3::new(-1, 9, 31);
    let small = Aabb::from(&cube(hole));
    assert_eq!(tree.colliders().len(), 10);
    assert_eq!(tree.surface().colliders().len(), 1);
    assert_eq!(
        members(View::Tree(&tree), Merged(0), point(small.min + 0.5 * CELL)),
        [Raw(4)]
    );
    for (index, symbol) in [
        Symbol::AIR,
        Symbol::cube(1),
        Symbol::from_geometry(Shape::RampUpXPos as u8, 1),
    ]
    .into_iter()
    .enumerate()
    {
        let mut edit = model.begin_edit();
        edit.set(hole, symbol).unwrap();
        edit.publish();
        if index == 0 {
            assert!(model.snapshot().journal().changes[0].whole_block);
        }
        let new_g = Geometry::compile(&model.snapshot(), Some(&g), density);
        let next = voxels(&new_g, index as u64 + 2, Some(&tree));
        let delta = next.snapshot().unwrap().change.unwrap();
        assert_eq!(delta.base, tree.snapshot().unwrap().revision);
        assert_eq!(delta.next, next.snapshot().unwrap().revision);
        assert_eq!(
            delta.old,
            if index == 1 {
                &[][..]
            } else {
                std::slice::from_ref(&small)
            }
        );
        assert_eq!(
            delta.new,
            if index == 0 {
                &[][..]
            } else {
                std::slice::from_ref(&small)
            }
        );
        assert!(delta.reindex.contains(&long));
        assert!(delta.reindex.len() < 32);
        assert_eq!(next.raw_for(source(hole, 0)).is_some(), index != 0);
        assert_full(&model, &new_g, &next);
        g = new_g;
        tree = next;
    }
}

#[test]
fn sparse_changes_do_not_wake_the_journal_interior_or_material_only_cells() {
    let mut model = VoxelModel::empty();
    let cells = [IVec3::ZERO, IVec3::splat(15), IVec3::splat(31)];
    let mut edit = model.begin_edit();
    for cell in cells {
        edit.set(cell, Symbol::cube(1)).unwrap();
    }
    edit.publish();
    let g = Geometry::compile(&model.snapshot(), None, density);
    let tree = voxels(&g, 1, None);
    let mut edit = model.begin_edit();
    edit.set(cells[0], Symbol::AIR).unwrap();
    edit.set(cells[1], Symbol::cube(2)).unwrap();
    edit.set(cells[2], Symbol::AIR).unwrap();
    edit.publish();
    let next = Geometry::compile(&model.snapshot(), Some(&g), density);
    let changed = voxels(&next, 2, Some(&tree));
    let delta = changed.snapshot().unwrap().change.unwrap();
    assert_eq!(
        delta.old,
        [Aabb::from(&cube(cells[0])), Aabb::from(&cube(cells[2]))]
    );
    assert!(delta.new.is_empty());
    assert!(
        !delta
            .reindex
            .iter()
            .any(|s| s.contains(source(cells[1], 0)))
    );
    assert_eq!(changed.raw_for(source(cells[1], 0)), Some(Raw(0)));
    assert_full(&model, &next, &changed);
}

#[test]
fn edit_bounds_follow_added_and_retracted_supports_without_distant_members() {
    let geometry = Geometry::default();
    let parts = |ids: &[u64]| {
        ids.iter()
            .map(|&id| (id, 0, cube(3 * id as i32 * IVec3::X)))
            .collect::<Vec<_>>()
    };
    let mut tree = geometry.sourced_tree(GRID, Revision::new(0), MOTION, parts(&[7000]), None);
    let states = [
        (&[1, 7000][..], 1, true),
        (&[1, 2, 7000], 2, true),
        (&[2, 7000], 1, false),
        (&[7000], 2, false),
    ];
    for (i, (ids, id, added)) in states.into_iter().enumerate() {
        let version = i as u64 + 1;
        let next = geometry.sourced_tree(
            GRID,
            Revision::new(version),
            MOTION,
            parts(ids),
            Some((&tree, &[id])),
        );
        let delta = next.snapshot().unwrap().change.unwrap();
        let bounds = Aabb::from(&cube(3 * id as i32 * IVec3::X));
        let (active, inactive) = if added {
            (delta.new, delta.old)
        } else {
            (delta.old, delta.new)
        };
        assert_eq!(active, [bounds]);
        assert!(inactive.is_empty());
        assert_eq!(delta.reindex, [SourceSpan::One(part(id, 0))]);
        assert_eq!(tree.raw_for(part(id, 0)).is_some(), !added);
        assert_eq!(next.raw_for(part(id, 0)).is_some(), added);
        assert_eq!(next.raw_for(part(7000, 0)), Some(Raw(ids.len() - 1)));
        tree = next;
    }
}

#[test]
fn clearing_the_last_uniform_block_publishes_one_old_span_and_no_new_leaves() {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    let block = IVec3::new(-2, -1, 1);
    edit.set_block_uniform(block, Symbol::cube(1)).unwrap();
    edit.publish();
    let g = Geometry::compile(&model.snapshot(), None, density);
    let old = voxels(&g, 1, None);
    let mut edit = model.begin_edit();
    edit.clear_block(block).unwrap();
    edit.publish();
    let next_g = Geometry::compile(&model.snapshot(), Some(&g), density);
    let new = voxels(&next_g, 2, Some(&old));
    let change = new.snapshot().unwrap().change.unwrap();
    assert_eq!(
        change.old,
        [Aabb {
            min: block.as_dvec3() * 4.,
            max: (block + IVec3::ONE).as_dvec3() * 4.
        }]
    );
    assert!(change.new.is_empty());
    assert_eq!(change.reindex, [old.source_span(Raw(0)).unwrap()]);
    assert!(new.bounds().is_none());
    assert!(new.surface().colliders().is_empty());
    assert_full(&model, &next_g, &new);
}

#[test]
fn exact_snapshot_reuses_tree_but_skipped_or_forked_changes_are_cold() {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    edit.set(IVec3::ZERO, Symbol::cube(1)).unwrap();
    edit.publish();
    let mut fork = model.clone();
    let g = Geometry::compile(&model.snapshot(), None, density);
    let revision = Revision::new(1);
    let tree = g.sourced_tree(GRID, revision, MOTION, [(5, 0, cube(IVec3::X))], None);
    let same = Geometry::compile(&model.snapshot(), Some(&g), density);
    let unchanged = same.sourced_tree(
        GRID,
        revision,
        MOTION,
        std::iter::from_fn(|| panic!("同版不应进入部件迭代器")),
        Some((&tree, &[])),
    );
    assert!(Arc::ptr_eq(tree.colliders(), unchanged.colliders()));
    assert!(Arc::ptr_eq(
        tree.surface().colliders(),
        unchanged.surface().colliders()
    ));
    assert!(Arc::ptr_eq(
        tree.sources.as_ref().unwrap(),
        unchanged.sources.as_ref().unwrap()
    ));
    for (grid, motion, version) in [
        (GRID, MOTION, 1),
        (GRID, MOTION, 3),
        (GridKey(3), MOTION, 2),
        (GRID, Generation(9), 2),
    ] {
        let cold = g.sourced_tree(grid, Revision::new(version), motion, [], Some((&tree, &[])));
        assert!(cold.snapshot().unwrap().change.is_none());
        assert_eq!(cold.raw_for(part(5, 0)), None);
    }
    for world in [&mut model, &mut fork] {
        let mut edit = world.begin_edit();
        edit.set(IVec3::Y, Symbol::cube(1)).unwrap();
        edit.publish();
    }
    let sibling = Geometry::compile(&fork.snapshot(), Some(&g), density);
    let sibling_tree = voxels(&sibling, 1, None);
    let mut edit = model.begin_edit();
    edit.set(-IVec3::X, Symbol::cube(1)).unwrap();
    edit.publish();
    let newer = Geometry::compile(&model.snapshot(), Some(&sibling), density);
    for prior in [&tree, &sibling_tree] {
        let cold = voxels(&newer, 2, Some(prior));
        assert!(cold.snapshot().unwrap().change.is_none());
        assert_full(&model, &newer, &cold);
    }
    let no_keys = LocalTree::new(tree.colliders().clone());
    assert!(no_keys.snapshot().is_none());
    assert_eq!(View::Tree(&no_keys).source_span(Raw(0)), None);
    assert_eq!(View::Tree(&no_keys).raw_for(part(5, 0)), None);
}

#[test]
fn backing_cut_belongs_to_both_prisms_only_inside_its_actual_half() {
    let ramp = |p| cell_colliders(p, Symbol::from_geometry(Shape::RampUpXPos as u8, 1)).remove(0);
    let tree = LocalTree::new(
        [
            cube(IVec3::ZERO),
            ramp(IVec3::X),
            ramp(IVec3::Z),
            cube(IVec3::new(6, 0, 0)),
        ]
        .into(),
    );
    let view = View::Tree(&tree);
    let mut owners = Vec::new();
    tree.visit_merged(Raw(0), |leaf| {
        owners.push(leaf);
        false
    });
    assert_eq!(owners.len(), 2);
    let mut selected = Vec::new();
    for d in [0.25, 0.75] {
        let query = point(DVec3::new(d, 0.5, d) * CELL);
        let current: Vec<_> = owners
            .iter()
            .copied()
            .filter(|&leaf| members(view, leaf, query) == [Raw(0)])
            .collect();
        assert_eq!(current.len(), 1);
        selected.push(current[0]);
    }
    assert_ne!(selected[0], selected[1]);
    assert_eq!(
        members(view, selected[1], view.leaf(selected[1]).into()),
        [Raw(0), Raw(1), Raw(2)]
    );
    assert_eq!(
        members(view, selected[0], view.leaf(selected[0]).into()),
        [Raw(0)]
    );
    let mut count = 0;
    assert!(
        view.visit_members(selected[1], view.leaf(selected[1]).into(), |_| {
            count += 1;
            true
        })
    );
    assert_eq!(count, 1);
}

#[test]
fn member_coverage_matches_raw_truth_on_both_sides_of_holes_and_steps() {
    let mut colliders = Vec::new();
    for x in -35..36 {
        for y in -2..3 {
            if (x, y) != (0, 0) {
                colliders.push(cube(IVec3::new(x, y, 0)));
            }
            if (x, y) == (32, 0) {
                colliders.push(cube(IVec3::new(x, y, 1)));
            }
        }
    }
    colliders.reverse();
    let tree = LocalTree::new(colliders.into());
    let view = View::Tree(&tree);
    for x in -36..37 {
        for y in -3..4 {
            for z in 0..2 {
                let p = (IVec3::new(x, y, z).as_dvec3() + 0.5) * CELL;
                let query = point(p);
                let expected: Vec<_> = tree
                    .colliders()
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| c.min.cmplt(p).all() && c.max.cmpgt(p).all())
                    .map(|(i, _)| Raw(i))
                    .collect();
                let mut actual = Vec::new();
                tree.surface().any(query, |i| {
                    actual.extend(members(view, Merged(i), query));
                    false
                });
                assert_eq!(actual, expected, "{p:?}");
            }
        }
    }
}

fn corner_bounds(c: &Collider, pose: Pose) -> Aabb {
    let mut min = DVec3::splat(f64::INFINITY);
    let mut max = DVec3::splat(f64::NEG_INFINITY);
    for x in [c.min.x, c.max.x] {
        for y in [c.min.y, c.max.y] {
            for z in [c.min.z, c.max.z] {
                let corner = pose.point(DVec3::new(x, y, z));
                min = min.min(corner);
                max = max.max(corner);
            }
        }
    }
    Aabb { min, max }
}

#[test]
fn relative_candidates_match_corner_enumeration_including_sparse_remaps_and_parts() {
    let mut raw: Vec<_> = (0..1024).map(|i| cube((3 * i - 900) * IVec3::X)).collect();
    raw.extend([cube(IVec3::X), cube(11 * IVec3::X)]);
    raw.reverse();
    let deck = LocalTree::new(raw.into())
        .with_parts([cube(-IVec3::Y), cube(-IVec3::Y + IVec3::X)].into_iter());
    let probe = LocalTree::new((0..13).map(|i| cube((3 * i - 18) * IVec3::X)).collect());
    let single = cube(IVec3::ZERO);
    let empty = LocalTree::default();
    let views = [
        View::One(&single),
        View::Tree(&deck),
        View::Tree(&probe),
        View::Tree(&empty),
    ];
    let pose = Pose {
        translation: DVec3::new(0.013, -0.041, 0.017),
        rotation: DQuat::from_rotation_z(0.37) * DQuat::from_rotation_x(0.26),
    };
    let count = |view: View<'_>| match view {
        View::One(_) => 1,
        View::Tree(t) => t.surface().colliders().len(),
    };
    for [a, b] in [[0, 0], [0, 1], [1, 0], [1, 2], [2, 1], [2, 3], [3, 1]] {
        let pair = PairView::new([views[a], views[b]], [Pose::IDENTITY, pose], Response(0));
        let margin = 0.0123;
        let mut expected = Vec::new();
        for j in 0..count(views[b]) {
            let bound = corner_bounds(views[b].leaf(Merged(j)), pose).expanded(margin);
            for i in 0..count(views[a]) {
                if bound.intersects(Aabb::from(views[a].leaf(Merged(i)))) {
                    expected.push([Merged(i), Merged(j)]);
                }
            }
        }
        let mut actual = Vec::new();
        candidates(&pair, margin, |leaves| actual.push(leaves));
        expected.sort_unstable();
        actual.sort_unstable();
        assert_eq!(actual, expected, "{a},{b}");
    }
    let all = deck.bounds().unwrap();
    for i in 0..deck.colliders().len() {
        let mut calls = 0;
        deck.visit_merged(Raw(i), |leaf| {
            assert!(members(View::Tree(&deck), leaf, all).contains(&Raw(i)));
            calls += 1;
            false
        });
        assert_eq!(calls, 1);
    }
}

#[test]
fn column_pages_follow_interleaved_z_blocks_and_share_untouched_leaves() {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    let corner = Shape::inner_corners().into_iter().next().unwrap();
    let mut truth = Vec::new();
    for (x, y) in [(-33, 34), (-31, -33), (1, 3), (2, 4)] {
        for z in (-128..128).step_by(4) {
            let cell = IVec3::new(x, y, z);
            let symbol = match z.rem_euclid(12) {
                0 => Symbol::cube(1),
                4 => Symbol::from_geometry(corner as u8, 1),
                _ => Symbol::from_geometry(Shape::RampUpXPos as u8, 1),
            };
            edit.set(cell, symbol).unwrap();
            for (piece, shape) in cell_colliders(cell, symbol).into_iter().enumerate() {
                truth.push((source(cell, piece as u32), shape));
            }
        }
    }
    edit.publish();
    let previous = Geometry::compile(&model.snapshot(), None, density);
    assert!(previous.local.get().is_none());
    assert_eq!(previous.voxel_count(), truth.len());
    assert!(previous.columns.0.iter().count() * 4 < truth.len());
    let old = voxels(&previous, 1, None);
    let far = cube(IVec3::new(2, 4, 120));
    let key = crate::geometry::column_key(&far);
    let saved = previous.columns.0.get(&key).unwrap();
    let mut edit = model.begin_edit();
    for cell in [IVec3::new(-31, -33, -128), IVec3::new(1, 3, -4)] {
        edit.set(cell, Symbol::AIR).unwrap();
        truth.retain(|(key, _)| !matches!(key, SourceKey::Cell {cell:p, ..} if *p == cell));
    }
    for cell in [IVec3::new(-35, -35, -67), IVec3::new(-33, 34, -33 * 32)] {
        edit.set(cell, Symbol::cube(1)).unwrap();
        truth.push((source(cell, 0), cube(cell)));
    }
    edit.publish();
    let geometry = Geometry::compile(&model.snapshot(), Some(&previous), density);
    assert!(std::ptr::eq(saved, geometry.columns.0.get(&key).unwrap()));
    let next = voxels(&geometry, 2, Some(&old));
    let cold = Geometry::compile(&model.snapshot(), None, density);
    assert_eq!(cold.mass(), geometry.mass());
    assert_eq!(cold.colliders(), geometry.colliders());
    truth.sort_by(|(_, a), (_, b)| {
        a.min
            .to_array()
            .into_iter()
            .chain(a.max.to_array())
            .zip(b.min.to_array().into_iter().chain(b.max.to_array()))
            .map(|(a, b)| a.total_cmp(&b))
            .find(|o| o.is_ne())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    assert_eq!(truth.len(), geometry.voxel_count());
    let mut envelope: Option<Aabb> = None;
    for (i, (key, expected)) in truth.iter().enumerate() {
        let raw = Raw(i);
        assert_eq!(&next.colliders()[i], expected);
        assert_eq!(next.raw_for(*key), Some(raw));
        assert!(next.source_span(raw).unwrap().contains(*key));
        assert_eq!(geometry.columns.select(i).unwrap().0, expected);
        let bounds = Aabb::from(expected);
        envelope = Some(envelope.map_or(bounds, |e| e.union(bounds)));
        let mut hits = Vec::new();
        next.any(bounds, |j| {
            hits.push(j);
            false
        });
        hits.sort_unstable();
        let full: Vec<_> = truth
            .iter()
            .enumerate()
            .filter(|(_, (_, c))| bounds.intersects(Aabb::from(c)))
            .map(|(i, _)| i)
            .collect();
        assert_eq!(hits, full);
    }
    assert_eq!(envelope, next.bounds());
    assert_eq!(old.colliders().len(), previous.voxel_count());
    assert_eq!(old.raw_for(source(IVec3::new(-35, -35, -67), 0)), None);
    assert!(geometry.columns.select(truth.len()).is_none());
}

#[test]
fn sparse_page_surface_patch_and_parts_preserve_real_subshape_ranks() {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    for i in -512..512 {
        edit.set(IVec3::new(i * 2, 0, 0), Symbol::cube(1)).unwrap();
    }
    edit.set(IVec3::new(31, 0, 0), Symbol::cube(1)).unwrap();
    edit.publish();
    let geometry = Geometry::compile(&model.snapshot(), None, density);
    let parts = [
        (45, 0, cube(IVec3::new(30, 2, 0))),
        (45, 1, cube(IVec3::new(31, 2, 0))),
    ];
    let tree = geometry.sourced_tree(GRID, Revision::new(1), MOTION, parts, None);
    let view = View::Tree(&tree);
    assert_eq!(tree.colliders().len(), 1026);
    assert_eq!(tree.surface().colliders().len(), 1024);
    let probe = Collider::cuboid(DVec3::ZERO, DVec3::splat(CELL * 0.5));
    for (cell, keys) in [
        (IVec3::new(31, 0, 0), vec![source(IVec3::new(31, 0, 0), 0)]),
        (IVec3::new(33, 0, 0), vec![]),
        (IVec3::new(31, 2, 0), vec![part(45, 1)]),
        (
            IVec3::new(-1024, 0, 0),
            vec![source(IVec3::new(-1024, 0, 0), 0)],
        ),
    ] {
        let center = (cell.as_dvec3() + 0.5) * CELL;
        let pose = Pose {
            translation: center - 0.25 * CELL,
            ..Pose::IDENTITY
        };
        let mut actual = Vec::new();
        let pair = PairView::new(
            [view, View::One(&probe)],
            [Pose::IDENTITY, pose],
            Response(0),
        );
        candidates(&pair, 0., |[leaf, index]| {
            assert_eq!(index, Merged(0));
            for raw in members(view, leaf, point(center)) {
                actual.push(tree.source_span(raw).unwrap().key_at(center));
            }
        });
        assert_eq!(actual, keys);
    }
}

fn compare_box_cover(g: &Geometry, tree: &LocalTree) {
    let raw = g.colliders();
    let ordinary = crate::geometry::surface::compile(&raw);
    let expected = ordinary.as_ref().map_or(raw.as_slice(), |s| &s.colliders);
    assert_eq!(tree.surface_len(), expected.len());
    let view = View::Tree(tree);
    for (i, c) in expected.iter().enumerate() {
        let leaf = Merged(i);
        assert_eq!(tree.leaf(leaf), c);
        let mut owned = Vec::new();
        for (j, inner) in raw.iter().enumerate() {
            if c.min.cmple(inner.min).all() && c.max.cmpge(inner.max).all() {
                owned.push(Raw(j));
                let mut leaves = Vec::new();
                tree.visit_merged(Raw(j), |m| {
                    leaves.push(m);
                    false
                });
                assert_eq!(leaves, [leaf]);
            }
        }
        assert!(!owned.is_empty());
        assert_eq!(members(view, leaf, c.into()), owned);
        for corner in [c.min, c.max, (c.min + c.max) * 0.5] {
            let truth: Vec<_> = owned
                .iter()
                .copied()
                .filter(|r| {
                    let b = &raw[r.0];
                    b.min.cmple(corner).all() && b.max.cmpge(corner).all()
                })
                .collect();
            assert_eq!(members(view, leaf, point(corner)), truth);
        }
    }
}

#[test]
fn box_cover_follows_three_axis_splits_tips_and_plugs_across_zero() {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    for x in -2..2 {
        for y in -1..2 {
            for z in -2..1 {
                edit.set_block_uniform(IVec3::new(x, y, z), Symbol::cube(1))
                    .unwrap();
            }
        }
    }
    edit.publish();
    let mut g = Geometry::compile(&model.snapshot(), None, density);
    let mut tree = voxels(&g, 1, None);
    let original = tree.clone();
    assert_eq!((tree.len(), tree.surface_len()), (36, 1));
    compare_box_cover(&g, &tree);
    let holes = [
        IVec3::splat(-1),
        IVec3::new(-64, -32, -64),
        IVec3::new(63, 63, 31),
        IVec3::new(0, 31, -32),
    ];
    for (i, j) in [0, 1, 2, 3, 1, 3, 0, 2].into_iter().enumerate() {
        let cell = holes[j];
        let plug = i >= 4;
        let mut edit = model.begin_edit();
        edit.set(cell, if plug { Symbol::cube(1) } else { Symbol::AIR })
            .unwrap();
        edit.publish();
        let next_g = Geometry::compile(&model.snapshot(), Some(&g), density);
        let next = voxels(&next_g, i as u64 + 2, Some(&tree));
        compare_box_cover(&next_g, &next);
        assert_full(&model, &next_g, &next);
        let d = next.snapshot().unwrap().change.unwrap();
        let changed = Aabb::from(&cube(cell));
        let (old, new) = if plug { (d.new, d.old) } else { (d.old, d.new) };
        assert_eq!(old, [changed]);
        assert!(new.is_empty());
        assert!(d.reindex.iter().any(|s| s.contains(source(cell, 0))));
        for p in holes {
            let center = point((p.as_dvec3() + 0.5) * CELL);
            let occupied = !model.snapshot().symbol_at(p).is_air();
            assert_eq!(next.visit_surface(center, |_| true), occupied);
            assert_eq!(next.visit_raw(center, |_| true), occupied);
            assert!(original.visit_surface(center, |_| true));
        }
        g = next_g;
        tree = next;
    }
    assert_eq!(tree.surface_len(), 1);
    assert_eq!(tree.leaf(Merged(0)), original.leaf(Merged(0)));
}

#[test]
fn merged_plate_never_acquires_a_coincident_part_as_a_member() {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    for i in -4..4 {
        edit.set_block_uniform(IVec3::X * i, Symbol::cube(1))
            .unwrap();
    }
    edit.publish();
    let g = Geometry::compile(&model.snapshot(), None, density);
    let plate = Collider::cuboid(DVec3::new(-16., 0., 0.), DVec3::new(16., 4., 4.));
    let t = g.sourced_tree(
        GRID,
        Revision::new(1),
        MOTION,
        [(5, 0, plate.clone()), (7, 0, plate.clone())],
        None,
    );
    assert_eq!(t.surface_len(), 3);
    let view = View::Tree(&t);
    let at_seam = point(DVec3::new(0., 0.5, 0.5));
    assert_eq!(members(view, Merged(0), at_seam), [Raw(3), Raw(4)]);
    for i in 0..2 {
        let m = Merged(i + 1);
        assert_eq!(t.leaf(m), &plate);
        assert_eq!(members(view, m, at_seam), [Raw(8 + i)]);
        let mut leaves = Vec::new();
        t.visit_merged(Raw(8 + i), |leaf| {
            leaves.push(leaf);
            false
        });
        assert_eq!(leaves, [m]);
    }
}

#[test]
fn batches_of_reordered_blocks_match_uncompressed_cover_and_prior_snapshots() {
    let mut model = VoxelModel::empty();
    let mut g = Geometry::compile(&model.snapshot(), None, density);
    let mut tree = voxels(&g, 1, None);
    let mut fixtures = Vec::new();
    let mut state = 0x5291_785f_u32;
    for version in 2..42 {
        let mut edit = model.begin_edit();
        for _ in 0..8 {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let block = IVec3::new(
                (state >> 28) as i32 % 5 - 2,
                (state >> 26) as i32 % 3 - 1,
                (state >> 23) as i32 % 3 - 1,
            );
            if state & 0x1000 == 0 {
                edit.clear_block(block).unwrap();
            } else {
                edit.set_block_uniform(block, Symbol::cube(1)).unwrap();
            }
        }
        edit.publish();
        let next_g = Geometry::compile(&model.snapshot(), Some(&g), density);
        let next = voxels(&next_g, version, Some(&tree));
        compare_box_cover(&next_g, &next);
        if version % 8 == 0 {
            fixtures.push((g, tree));
        }
        g = next_g;
        tree = next;
    }
    for (g, t) in fixtures {
        compare_box_cover(&g, &t);
        t.assert_unexported();
    }
}

#[test]
fn slope_in_a_seam_preserves_the_ordinary_cover_then_restores_box_runs() {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    for x in -34..34 {
        for y in -2..3 {
            edit.set(IVec3::new(x, y, 0), Symbol::cube(1)).unwrap();
        }
    }
    edit.publish();
    let mut g = Geometry::compile(&model.snapshot(), None, density);
    let mut t = voxels(&g, 1, None);
    let original = t.clone();
    assert_eq!(original.surface_len(), 1);
    for (i, shape) in [Shape::RampUpXPos, Shape::Full].into_iter().enumerate() {
        let mut edit = model.begin_edit();
        for y in -2..3 {
            edit.set(IVec3::new(31, y, 0), Symbol::from_geometry(shape as u8, 1))
                .unwrap();
        }
        edit.publish();
        let next_g = Geometry::compile(&model.snapshot(), Some(&g), density);
        let next = voxels(&next_g, i as u64 + 2, Some(&t));
        let raw = next_g.colliders();
        let reference = crate::geometry::surface::compile(&raw).unwrap();
        assert_eq!(reference.colliders.len(), next.surface_len());
        for (j, c) in reference.colliders.iter().enumerate() {
            assert_eq!(next.leaf(Merged(j)), c);
        }
        assert_eq!(next_g.boxes.certified(&next_g.blocks).is_some(), i == 1);
        assert_eq!(
            (0..next.surface_len()).any(|j| next.leaf(Merged(j)).hull.is_some()),
            i == 0
        );
        assert_full(&model, &next_g, &next);
        g = next_g;
        t = next;
    }
    assert_eq!(t.surface_len(), 1);
    assert_eq!(t.leaf(Merged(0)), original.leaf(Merged(0)));
}

#[test]
fn long_plate_bore_plug_and_tip_pay_for_changed_runs_not_plate_length() {
    use crate::geometry::surface::scans;
    let mut reference = Vec::new();
    for n in [8, 8192] {
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        for x in -n / 2..n / 2 {
            edit.set_block_uniform(IVec3::X * x, Symbol::cube(1))
                .unwrap();
        }
        edit.publish();
        let mut g = Geometry::compile(&model.snapshot(), None, density);
        let mut tree = voxels(&g, 1, None);
        let original = tree.clone();
        assert_eq!(tree.len(), n as usize);
        assert_eq!(tree.surface_len(), 1);
        let center = IVec3::splat(16);
        let tip = IVec3::new(n * 16 - 1, 16, 16);
        let whole = SourceSpan::Cells {
            grid: GRID,
            lo: I64Vec3::new(-16 * n as i64, 0, 0),
            hi_exclusive: I64Vec3::new(16 * n as i64, 32, 32),
        };
        for (k, cell) in [center, center, tip, tip].into_iter().enumerate() {
            let plug = k % 2 == 1;
            let mut edit = model.begin_edit();
            edit.set(cell, if plug { Symbol::cube(1) } else { Symbol::AIR })
                .unwrap();
            edit.publish();
            scans::take();
            let next_g = Geometry::compile(&model.snapshot(), Some(&g), density);
            let next = voxels(&next_g, k as u64 + 2, Some(&tree));
            let work = scans::take();
            eprintln!("plate blocks={n} edit={k} work={work:?}");
            assert_eq!((work.cold, work.generic), (0, 0));
            assert!(work.pages > 0 && work.net > 0);
            let intrinsic = scans::Work {
                nodes: 0,
                leaf_tests: 0,
                ..work
            };
            if n == 8 {
                reference.push(intrinsic);
            } else {
                assert_eq!(intrinsic, reference[k]);
            }
            let change = next.snapshot().unwrap().change.unwrap();
            let (one, zero) = if plug {
                (change.new, change.old)
            } else {
                (change.old, change.new)
            };
            assert_eq!(one, [Aabb::from(&cube(cell))]);
            assert!(zero.is_empty());
            assert!(change.reindex.contains(&whole));
            let hole = point((cell.as_dvec3() + 0.5) * CELL);
            assert_eq!(next.visit_surface(hole, |_| true), plug);
            assert_eq!(next.raw_for(source(cell, 0)).is_some(), plug);
            assert_eq!(tree.visit_surface(hole, |_| true), !plug);
            assert!(original.visit_surface(hole, |_| true));
            assert_eq!(next.surface_len() == 1, plug);
            let far = IVec3::new(-n * 16 + 4, 4, 4);
            let p = point((far.as_dvec3() + 0.5) * CELL);
            scans::take();
            let mut found = Vec::new();
            next.visit_surface(p, |m| {
                found.extend(members(View::Tree(&next), m, p));
                false
            });
            let lookup = scans::take();
            assert_eq!(found, [Raw(0)]);
            assert!(next.source_span(found[0]).unwrap().contains(source(far, 0)));
            assert!(lookup.leaf_tests <= next.surface_len() + 1, "{lookup:?}");
            next.assert_unexported();
            original.assert_unexported();
            g = next_g;
            tree = next;
        }
    }
}

#[test]
fn changing_a_tooth_does_not_enumerate_every_box_touching_the_shared_plate() {
    use crate::geometry::surface::scans;
    let mut reference = None;
    for teeth in [1, 255, 256] {
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        for x in 0..33 {
            edit.set_block_uniform(IVec3::X * x, Symbol::cube(1))
                .unwrap();
            if x == 0 {
                continue;
            }
            for i in 0..teeth {
                let cell = IVec3::new(32 * x + 2 * (i % 16) + 1, 2 * (i / 16) + 1, 32);
                edit.set(cell, Symbol::cube(1)).unwrap();
            }
        }
        edit.set(IVec3::new(24, 24, 32), Symbol::cube(1)).unwrap();
        edit.publish();
        let g = Geometry::compile(&model.snapshot(), None, density);
        let tree = voxels(&g, 1, None);
        let cell = IVec3::new(8, 8, 32);
        let mut edit = model.begin_edit();
        edit.set(cell, Symbol::cube(1)).unwrap();
        edit.publish();
        scans::take();
        let next_g = Geometry::compile(&model.snapshot(), Some(&g), density);
        let next = voxels(&next_g, 2, Some(&tree));
        let work = scans::take();
        eprintln!("teeth raw={} work={work:?}", next.len());
        assert_eq!(next.len(), (35 + 32 * teeth) as usize);
        assert_eq!(next.surface_len(), next.len() - 32);
        assert_eq!((work.cold, work.generic, work.dirty_raw), (0, 0, 3));
        assert_eq!((work.net, work.pages, work.prior_page_leaves), (1, 1, 1));
        if let Some(previous) = reference {
            assert_eq!(work, previous);
        }
        reference = Some(work);
        let change = next.snapshot().unwrap().change.unwrap();
        assert!(change.old.is_empty());
        assert_eq!(change.new, [Aabb::from(&cube(cell))]);
        assert_eq!(change.reindex.len(), 2);
        next.assert_unexported();
        tree.assert_unexported();
    }

    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    for x in 0..33 {
        edit.set_block_uniform(IVec3::X * x, Symbol::cube(1))
            .unwrap();
    }
    edit.set(IVec3::new(24, 24, 32), Symbol::cube(1)).unwrap();
    for x in 1..33 {
        for i in 0..256 {
            let cell = IVec3::new(32 * x + 2 * (i % 16) + 1, 2 * (i / 16) + 1, 32);
            edit.set(cell, Symbol::cube(1)).unwrap();
        }
    }
    edit.publish();
    let g = Geometry::compile(&model.snapshot(), None, |_| 512.);
    let tree = g.sourced_tree(GridKey(11), Revision::new(1), Generation(1), [], None);
    let cell = IVec3::new(8, 8, 32);
    let mut edit = model.begin_edit();
    edit.set(cell, Symbol::cube(1)).unwrap();
    edit.publish();
    scans::take();
    let next_g = Geometry::compile(&model.snapshot(), Some(&g), |_| 512.);
    let next = next_g.sourced_tree(
        GridKey(11),
        Revision::new(2),
        Generation(1),
        [],
        Some((&tree, &[])),
    );
    let work = scans::take();
    eprintln!("teeth density=512 raw={} work={work:?}", next.len());
    assert_eq!(
        (tree.len(), next.len(), next.surface_len()),
        (8226, 8227, 8195)
    );
    assert_eq!(Some(work), reference);
    let change = next.snapshot().unwrap().change.unwrap();
    assert!(change.old.is_empty());
    assert_eq!(change.new, [Aabb::from(&cube(cell))]);
    assert_eq!(change.reindex.len(), 2);
    next.assert_unexported();
    tree.assert_unexported();
}

fn check_mixed_surface(g: &Geometry, t: &LocalTree) {
    let raw = g.colliders();
    let ordinary = crate::geometry::surface::compile(&raw);
    let expected = ordinary
        .as_ref()
        .map_or(raw.as_slice(), |s| s.colliders.as_ref());
    assert_eq!((t.len(), t.surface_len()), (raw.len(), expected.len()));
    for (i, c) in raw.iter().enumerate() {
        assert_eq!(t.raw(Raw(i)), c);
    }
    let view = View::Tree(t);
    for (i, c) in expected.iter().enumerate() {
        let m = Merged(i);
        assert_eq!(t.leaf(m), c);
        let truth: Vec<_> = match &ordinary {
            Some(s) => s.members.get(i).iter().copied().map(Raw).collect(),
            None => vec![Raw(i)],
        };
        assert_eq!(members(view, m, c.into()), truth);
        for raw in truth {
            let span = t.source_span(raw).unwrap();
            assert_eq!(t.raw_for(span.key_at(t.raw(raw).min)), Some(raw));
            assert!(t.visit_merged(raw, |j| j == m));
        }
    }
    t.assert_unexported();
}

fn plate_with_slope(n: i32, actions: &[(bool, bool)]) {
    use crate::geometry::surface::scans;
    let slope = Symbol::from_geometry(Shape::RampUpXPos as u8, 1);
    let far = IVec3::new(n * 16 - 8, 4, 32);
    let hole = IVec3::splat(16);
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    for x in -n / 2..n / 2 {
        edit.set_block_uniform(IVec3::X * x, Symbol::cube(1))
            .unwrap();
    }
    let initially_sloped = actions[0] != (true, true);
    if initially_sloped {
        edit.set(far, slope).unwrap();
    }
    edit.publish();
    let mut g = Geometry::compile(&model.snapshot(), None, |_| 512.);
    let mut tree = voxels(&g, 1, None);
    check_mixed_surface(&g, &tree);
    let saved = tree.clone();
    for (k, &(ramp, add)) in actions.iter().enumerate() {
        let cell = if ramp { far } else { hole };
        let symbol = match (ramp, add) {
            (_, false) => Symbol::AIR,
            (true, true) => slope,
            (false, true) => Symbol::cube(1),
        };
        let mut edit = model.begin_edit();
        edit.set(cell, symbol).unwrap();
        edit.publish();
        scans::take();
        let next_g = Geometry::compile(&model.snapshot(), Some(&g), |_| 512.);
        let compile = scans::take();
        let next = voxels(&next_g, k as u64 + 2, Some(&tree));
        let bind = scans::take();
        eprintln!("mixed blocks={n} slope={ramp} add={add} compile={compile:?} bind={bind:?}");
        let change = next.snapshot().unwrap().change.unwrap();
        let (changed, other) = if add {
            (change.new, change.old)
        } else {
            (change.old, change.new)
        };
        assert_eq!(changed, [Aabb::from(&cube(cell))]);
        assert!(other.is_empty());
        assert_eq!(next.raw_for(source(cell, 0)).is_some(), add);
        assert_eq!(tree.raw_for(source(cell, 0)).is_some(), !add);
        assert!(change.reindex.iter().any(|s| s.contains(source(cell, 0))));
        assert_eq!(saved.raw_for(source(far, 0)).is_some(), initially_sloped);
        assert!(saved.raw_for(source(hole, 0)).is_some());
        check_mixed_surface(&next_g, &next);
        let cold = Geometry::compile(&model.snapshot(), None, |_| 512.);
        let rebuilt = voxels(&cold, k as u64 + 2, None);
        check_mixed_surface(&cold, &rebuilt);
        assert_eq!(next_g.mass(), cold.mass());
        assert_eq!(compile.cold + bind.cold, 0, "连续版不重建远区整盒目录");
        assert_eq!(compile.generic + bind.generic, 0, "无关坡不扫描整件原叶");
        assert_eq!(compile.fallback_checks + bind.fallback_checks, 0);
        assert_eq!(
            compile.hull_checks + bind.hull_checks,
            usize::from(ramp && add)
        );
        if !ramp {
            assert!(
                std::ptr::eq(tree.leaf(Merged(0)), next.leaf(Merged(0))),
                "远坡求解叶应跨版借用"
            );
        }
        g = next_g;
        tree = next;
    }
}

#[test]
fn remote_slope_does_not_rescan_all_raw_leaves_when_boring_a_plate() {
    for n in [8192, 8] {
        plate_with_slope(n, &[(false, false), (false, true)]);
    }
}

#[test]
fn removing_the_last_slope_reuses_the_existing_box_runs() {
    for n in [8192, 8] {
        plate_with_slope(n, &[(true, false)]);
    }
}

#[test]
fn adding_the_first_slope_keeps_the_existing_box_runs() {
    for n in [8192, 8] {
        plate_with_slope(n, &[(true, true)]);
    }
}

#[test]
fn remote_extrusion_can_reorder_box_joins_without_waking_the_l_shape() {
    let p = IVec3::new(31, 31, 0);
    let far = IVec3::new(-96, 0, 64);
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    for cell in [p, p + IVec3::X, p + IVec3::Y] {
        edit.set(cell, Symbol::cube(1)).unwrap();
    }
    edit.publish();
    let mut g = Geometry::compile(&model.snapshot(), None, density);
    let mut tree = voxels(&g, 1, None);
    let joined = |axis: IVec3| SourceSpan::Cells {
        grid: GRID,
        lo: p.as_i64vec3(),
        hi_exclusive: (p + axis + IVec3::ONE).as_i64vec3(),
    };
    for (k, symbol) in [
        Symbol::from_geometry(Shape::RampUpXPos as u8, 1),
        Symbol::AIR,
    ]
    .into_iter()
    .enumerate()
    {
        let mut edit = model.begin_edit();
        edit.set(far, symbol).unwrap();
        edit.publish();
        let ng = Geometry::compile(&model.snapshot(), Some(&g), density);
        let nt = voxels(&ng, k as u64 + 2, Some(&tree));
        check_mixed_surface(&ng, &nt);
        let change = nt.snapshot().unwrap().change.unwrap();
        assert_eq!(
            change
                .old
                .iter()
                .chain(change.new)
                .copied()
                .collect::<Vec<_>>(),
            [Aabb::from(&cube(far))]
        );
        for d in [IVec3::X, IVec3::Y] {
            assert!(
                change.reindex.contains(&joined(d)),
                "missing {d:?} in {:?}",
                change.reindex
            );
        }
        g = ng;
        tree = nt;
    }
}

#[test]
fn adding_and_removing_a_cross_block_backing_preserves_both_prism_owners() {
    use crate::geometry::surface::scans;
    let p = IVec3::new(31, 3, 31);
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    for cell in [p + IVec3::X, p + IVec3::Z] {
        edit.set(cell, Symbol::from_geometry(Shape::RampUpXPos as u8, 1))
            .unwrap();
    }
    for cell in [p + IVec3::X * 6, IVec3::NEG_X, IVec3::ZERO] {
        edit.set(cell, Symbol::cube(1)).unwrap();
    }
    edit.publish();
    let mut g = Geometry::compile(&model.snapshot(), None, density);
    let mut tree = voxels(&g, 1, None);
    assert!(g.boxes.certified(&g.blocks).is_some());
    let original = tree.clone();
    for (k, add) in [true, false, true].into_iter().enumerate() {
        let mut edit = model.begin_edit();
        edit.set(p, if add { Symbol::cube(1) } else { Symbol::AIR })
            .unwrap();
        edit.publish();
        scans::take();
        let ng = Geometry::compile(&model.snapshot(), Some(&g), density);
        let nt = voxels(&ng, k as u64 + 2, Some(&tree));
        let work = scans::take();
        eprintln!("backing add={add} work={work:?}");
        assert_eq!(work.cold, 0);
        assert_eq!(work.generic, if add { nt.len() } else { 0 });
        assert_eq!(ng.boxes.certified(&ng.blocks).is_some(), !add);
        assert!(original.raw_for(source(p, 0)).is_none());
        let change = nt.snapshot().unwrap().change.unwrap();
        let (one, zero) = if add {
            (change.new, change.old)
        } else {
            (change.old, change.new)
        };
        assert_eq!(one, [Aabb::from(&cube(p))]);
        assert!(zero.is_empty());
        for cell in [p, p + IVec3::X, p + IVec3::Z] {
            assert!(change.reindex.iter().any(|s| s.contains(source(cell, 0))));
        }
        let (backed, open) = if add { (&nt, &tree) } else { (&tree, &nt) };
        assert!(open.raw_for(source(p, 0)).is_none());
        let back = backed.raw_for(source(p, 0)).unwrap();
        let mut leaves = Vec::new();
        backed.visit_merged(back, |m| {
            leaves.push(m);
            false
        });
        assert_eq!(leaves.len(), 2);
        let halves = [0.25, 0.75].map(|d| {
            let bounds = point((p.as_dvec3() + DVec3::new(d, 0.5, d)) * CELL);
            let selected: Vec<_> = leaves
                .iter()
                .filter(|&&m| members(View::Tree(backed), m, bounds) == [back])
                .collect();
            assert_eq!(selected.len(), 1);
            *selected[0]
        });
        assert_ne!(halves[0], halves[1]);
        check_mixed_surface(&ng, &nt);
        assert_full(&model, &ng, &nt);
        g = ng;
        tree = nt;
    }
}

#[test]
fn replacing_one_prism_with_a_two_piece_corner_keeps_the_original_keys() {
    let mut model = VoxelModel::empty();
    let p = IVec3::new(-1, 0, 3);
    let ramp = Symbol::from_geometry(Shape::RampUpXPos as u8, 1);
    let corner = Symbol::from_geometry(Shape::inner_corners().into_iter().next().unwrap() as u8, 1);
    let mut edit = model.begin_edit();
    for cell in [IVec3::NEG_X, IVec3::ZERO] {
        edit.set(cell, Symbol::cube(1)).unwrap();
    }
    edit.set(p, ramp).unwrap();
    edit.publish();
    let mut g = Geometry::compile(&model.snapshot(), None, density);
    let mut tree = voxels(&g, 1, None);
    let original = tree.clone();
    for (k, symbol) in [corner, ramp, Symbol::AIR].into_iter().enumerate() {
        let mut edit = model.begin_edit();
        edit.set(p, symbol).unwrap();
        edit.publish();
        let ng = Geometry::compile(&model.snapshot(), Some(&g), density);
        let nt = voxels(&ng, k as u64 + 2, Some(&tree));
        let change = nt.snapshot().unwrap().change.unwrap();
        assert_eq!(change.old, [Aabb::from(&cube(p))]);
        assert_eq!(change.new.is_empty(), symbol.is_air());
        assert!(change.reindex.contains(&SourceSpan::One(source(p, 0))));
        assert_eq!(
            change.reindex.contains(&SourceSpan::One(source(p, 1))),
            k < 2
        );
        for (view, s) in [
            (&original, ramp),
            (&tree, [ramp, corner, ramp][k]),
            (&nt, symbol),
        ] {
            let pieces = cell_colliders(p, s);
            assert_eq!(view.raw_for(source(p, pieces.len() as u32)), None);
            for (i, piece) in pieces.iter().enumerate() {
                let raw = view.raw_for(source(p, i as u32)).unwrap();
                assert_eq!(view.raw(raw), piece);
                assert!(view.visit_merged(raw, |m| {
                    members(View::Tree(view), m, piece.into()).contains(&raw)
                }));
            }
        }
        check_mixed_surface(&ng, &nt);
        assert_full(&model, &ng, &nt);
        g = ng;
        tree = nt;
    }
}

#[test]
fn a_remote_part_extrusion_reindexes_the_other_part_joins_but_not_their_wake_bounds() {
    let g = Geometry::default();
    let p = IVec3::new(31, 31, 0);
    let far = IVec3::new(-96, 0, 64);
    let part_id = |span: &SourceSpan| match span {
        SourceSpan::One(SourceKey::Part { part, piece: 0 }) => *part,
        _ => panic!("unexpected {span:?}"),
    };
    let pieces = || {
        vec![
            (1, 0, cube(p)),
            (2, 0, cube(p + IVec3::X)),
            (3, 0, cube(p + IVec3::Y)),
        ]
    };
    let joined = |tree: &LocalTree| {
        let view = View::Tree(tree);
        let raw = tree.raw_for(part(1, 0)).unwrap();
        let mut result = Vec::new();
        tree.visit_merged(raw, |m| {
            let bounds = Aabb::from(view.leaf(m));
            let mut owners = members(view, m, bounds)
                .into_iter()
                .map(|r| tree.source_span(r).unwrap())
                .collect::<Vec<_>>();
            owners.sort_unstable_by_key(part_id);
            result.push((m, bounds, owners));
            false
        });
        assert_eq!(result.len(), 1);
        result.pop().unwrap()
    };
    let t1 = g.sourced_tree(GRID, Revision::new(1), MOTION, pieces(), None);
    let before = joined(&t1);
    let mut with_slope = pieces();
    let ramp = cell_colliders(far, Symbol::from_geometry(Shape::RampUpXPos as u8, 1)).remove(0);
    with_slope.push((4, 0, ramp));
    let t2 = g.sourced_tree(
        GRID,
        Revision::new(2),
        MOTION,
        with_slope,
        Some((&t1, &[4])),
    );
    let with = joined(&t2);
    let t3 = g.sourced_tree(GRID, Revision::new(3), MOTION, pieces(), Some((&t2, &[4])));
    let after = joined(&t3);
    let added = t2.snapshot().unwrap().change.unwrap();
    let removed = t3.snapshot().unwrap().change.unwrap();
    let normalized = |change: Change<'_>| {
        let mut spans = change.reindex.to_vec();
        spans.sort_unstable_by_key(part_id);
        spans.dedup();
        spans
    };
    eprintln!("L before={before:?} with={with:?} after={after:?}");
    eprintln!(
        "L add old={:?} new={:?} reindex={:?}",
        added.old, added.new, added.reindex
    );
    eprintln!(
        "L remove old={:?} new={:?} reindex={:?}",
        removed.old, removed.new, removed.reindex
    );
    assert_eq!(joined(&t1), before);
    assert_eq!(joined(&t2), with);
    let one = |i| SourceSpan::One(part(i, 0));
    let rect = |d: IVec3| Aabb {
        min: p.as_dvec3() * CELL,
        max: (p + IVec3::ONE + d).as_dvec3() * CELL,
    };
    assert_eq!(before.1, rect(IVec3::X));
    assert_eq!(before.2, [one(1), one(2)]);
    assert_eq!(with.1, rect(IVec3::Y));
    assert_eq!(with.2, [one(1), one(3)]);
    assert_eq!(after.1, before.1);
    assert_eq!(after.2, before.2);
    assert!(added.old.is_empty());
    assert_eq!(added.new, [Aabb::from(&cube(far))]);
    assert_eq!(removed.old, [Aabb::from(&cube(far))]);
    assert!(removed.new.is_empty());
    let expected = vec![one(1), one(2), one(3), one(4)];
    assert_eq!(
        [normalized(added), normalized(removed)],
        [expected.clone(), expected]
    );
}

#[test]
fn coincident_part_slopes_and_split_backing_keep_each_source_in_both_directions() {
    let p = IVec3::new(31, -1, 31);
    let slope =
        |d| cell_colliders(p + d, Symbol::from_geometry(Shape::RampUpXPos as u8, 1)).remove(0);
    let parts = [
        (90, 2, slope(IVec3::X)),
        (20, 5, cube(p)),
        (47, 3, slope(IVec3::Z)),
        (11, 1, slope(IVec3::X)),
    ];
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    for cell in [IVec3::NEG_X, IVec3::ZERO] {
        edit.set(cell, Symbol::cube(1)).unwrap();
    }
    edit.publish();
    let g = Geometry::compile(&model.snapshot(), None, density);
    let first = g.sourced_tree(GRID, Revision::new(1), MOTION, parts.clone(), None);
    let removed = g.sourced_tree(
        GRID,
        Revision::new(2),
        MOTION,
        parts[..3].iter().cloned(),
        Some((&first, &[11])),
    );
    let restored = g.sourced_tree(
        GRID,
        Revision::new(3),
        MOTION,
        parts.iter().rev().cloned(),
        Some((&removed, &[11])),
    );
    for (tree, duplicate) in [(&first, true), (&removed, false), (&restored, true)] {
        let view = View::Tree(tree);
        assert_eq!(tree.surface_len(), 1 + if duplicate { 3 } else { 1 });
        for &(id, piece, ref c) in &parts {
            let key = part(id, piece);
            if id == 11 && !duplicate {
                assert_eq!(tree.raw_for(key), None);
                continue;
            }
            let raw = tree.raw_for(key).unwrap();
            assert_eq!(tree.raw(raw), c);
            assert_eq!(tree.source_span(raw), Some(SourceSpan::One(key)));
            let mut leaves = Vec::new();
            tree.visit_merged(raw, |m| {
                assert!(members(view, m, c.into()).contains(&raw));
                leaves.push(m);
                false
            });
            assert_eq!(leaves.len(), if id == 20 && duplicate { 2 } else { 1 });
        }
        for x in [0.125, 0.625, 1.125, 1.625] {
            for z in [0.25, 0.75, 1.25, 1.75] {
                let query = point((p.as_dvec3() + DVec3::new(x, 0.5, z)) * CELL);
                let mut actual = Vec::new();
                tree.visit_surface(query, |m| {
                    for raw in members(view, m, query) {
                        let span = view.source_span(raw).unwrap();
                        let key = span.key_at(query.min);
                        assert_eq!(tree.raw_for(key), Some(raw));
                        assert!(tree.visit_merged(raw, |leaf| leaf == m));
                        actual.push(key);
                    }
                    false
                });
                let expected = if x + z > 2. {
                    vec![]
                } else if x > 1. {
                    if duplicate {
                        vec![part(11, 1), part(90, 2)]
                    } else {
                        vec![part(90, 2)]
                    }
                } else if z > 1. {
                    vec![part(47, 3)]
                } else {
                    vec![part(20, 5)]
                };
                actual.sort_unstable_by_key(|key| match key {
                    SourceKey::Part { part, piece } => (*part, *piece),
                    SourceKey::Cell { .. } => panic!("unexpected {key:?}"),
                });
                assert_eq!(actual, expected, "duplicate={duplicate} x={x} z={z}");
            }
        }
    }
    for (tree, added) in [(&removed, false), (&restored, true)] {
        let change = tree.snapshot().unwrap().change.unwrap();
        let (active, empty) = if added {
            (change.new, change.old)
        } else {
            (change.old, change.new)
        };
        assert_eq!(active, [Aabb::from(&parts[3].2)]);
        assert!(empty.is_empty());
        for &(id, piece, _) in &parts {
            assert!(change.reindex.contains(&SourceSpan::One(part(id, piece))));
        }
    }
}

#[test]
fn part_rank_moves_do_not_invalidate_unchanged_remote_joins_or_singletons() {
    let g = Geometry::default();
    for joined in [false, true] {
        let mut parts = vec![
            (70, 1, cube(-8 * IVec3::X)),
            (23, 0, cube(8 * IVec3::X)),
            (2, 3, cube(IVec3::ZERO)),
        ];
        if joined {
            parts.push((46, 2, cube(7 * IVec3::X)));
        }
        let t1 = g.sourced_tree(GRID, Revision::new(1), MOTION, parts.clone(), None);
        let t2 = g.sourced_tree(
            GRID,
            Revision::new(2),
            MOTION,
            parts.iter().cloned().chain([(1, 4, cube(IVec3::X))]),
            Some((&t1, &[1])),
        );
        let t3 = g.sourced_tree(GRID, Revision::new(3), MOTION, parts, Some((&t2, &[1])));
        assert_eq!(t1.raw_for(part(23, 0)), Some(Raw(1)));
        assert_eq!(t2.raw_for(part(23, 0)), Some(Raw(2)));
        assert_eq!(t3.raw_for(part(23, 0)), Some(Raw(1)));
        for tree in [&t2, &t3] {
            let d = tree.snapshot().unwrap().change.unwrap();
            assert_eq!(d.reindex.len(), 2, "{d:?}");
            assert!(d.reindex.contains(&SourceSpan::One(part(1, 4))));
            assert!(d.reindex.contains(&SourceSpan::One(part(2, 3))));
        }
    }
}

#[test]
fn coincident_part_deletion_queries_each_version_once_and_keeps_every_source() {
    let mut counts = Vec::new();
    for anchor in [false, true] {
        let mut model = VoxelModel::empty();
        if anchor {
            let mut edit = model.begin_edit();
            edit.set(IVec3::splat(-41), Symbol::cube(1)).unwrap();
            edit.publish();
        }
        let g = Geometry::compile(&model.snapshot(), None, |_| 512.);
        let grid = GridKey(11);
        let motion = Generation(1);
        let id = |i: usize| (i as u64 + 1) * 17;
        let shape = Collider::cuboid(DVec3::ZERO, DVec3::ONE);
        let bounds = Aabb::from(&shape);
        for n in [8, 64, 256] {
            let parts = |delete: bool| {
                (0..n)
                    .rev()
                    .filter(move |&i| !delete || i != n / 2)
                    .map(|i| (id(i), 0, shape.clone()))
            };
            let base = Revision::new(1);
            let next = Revision::new(2);
            let old = g.sourced_tree(grid, base, motion, parts(false), None);
            let offset = usize::from(anchor);
            assert_eq!(old.surface_len(), n + offset);
            REGION_VISITS.take();
            let hot = g.sourced_tree(grid, next, motion, parts(true), Some((&old, &[id(n / 2)])));
            let work = REGION_VISITS.take();
            let change = hot.snapshot().unwrap().change.unwrap();
            assert_eq!((change.base, change.next), (base, next));
            assert_eq!(change.old, [bounds]);
            assert!(change.new.is_empty());
            assert_eq!(change.reindex.len(), n);
            let expected: HashSet<_> = (0..n).map(|i| SourceSpan::One(part(id(i), 0))).collect();
            assert_eq!(
                change.reindex.iter().copied().collect::<HashSet<_>>(),
                expected
            );
            let cold = Geometry::compile(&model.snapshot(), None, |_| 512.).sourced_tree(
                grid,
                next,
                motion,
                parts(true),
                None,
            );
            assert!(old.snapshot().unwrap().change.is_none());
            assert!(cold.snapshot().unwrap().change.is_none());
            for (tree, deleted) in [(&old, false), (&hot, true), (&cold, true)] {
                let mut rank = offset;
                for i in 0..n {
                    let key = part(id(i), 0);
                    if deleted && i == n / 2 {
                        assert_eq!(tree.raw_for(key), None);
                        continue;
                    }
                    let raw = Raw(rank);
                    assert_eq!(tree.raw_for(key), Some(raw));
                    assert_eq!(tree.source_span(raw), Some(SourceSpan::One(key)));
                    assert_eq!(tree.raw(raw), &shape);
                    let mut matches = 0;
                    tree.visit_merged(raw, |j| {
                        assert_eq!(j, Merged(rank));
                        assert_eq!(tree.leaf(j), &shape);
                        assert_eq!(members(View::Tree(tree), j, bounds), [raw]);
                        matches += 1;
                        false
                    });
                    assert_eq!(matches, 1);
                    rank += 1;
                }
                assert_eq!((tree.len(), tree.surface_len()), (rank, rank));
            }
            eprintln!("coincident n={n} anchor={anchor} visits={work:?}");
            assert_eq!(work.seeds, [1, 1]);
            assert_eq!(work.seed_hits, [n, n - 1]);
            assert_eq!(work.processed, [n, n - 1]);
            assert_eq!(work.repeated, work.interior_hits);
            counts.push((work.interior, work.interior_hits));
        }
    }
    assert_eq!(counts, [([0; 2], [0; 2]); 6]);
}

#[test]
fn region_queries_keep_both_directions_across_distinct_bounds_and_stop_at_tangency() {
    let g = Geometry::default();
    let start = cube(IVec3::ZERO);
    let end = cube(IVec3::new(24, 0, 0));
    let parts = |moved: Collider| {
        let mut entries = vec![(1, 0, moved)];
        for i in 1..=12 {
            let min = DVec3::X * (0.75 * CELL * i as f64);
            entries.push((i + 1, 0, Collider::cuboid(min, min + CELL)));
        }
        let edge = DVec3::X * (10. * CELL);
        entries.push((
            14,
            0,
            Collider::cuboid(edge, edge + DVec3::new(1., 2., 1.) * CELL),
        ));
        entries
    };
    let t1 = g.sourced_tree(GRID, Revision::new(1), MOTION, parts(start.clone()), None);
    REGION_VISITS.take();
    let t2 = g.sourced_tree(
        GRID,
        Revision::new(2),
        MOTION,
        parts(end.clone()),
        Some((&t1, &[1])),
    );
    let work = REGION_VISITS.take();
    assert_eq!(work.seeds, [2, 2]);
    assert_eq!(work.processed, [13, 13]);
    let change = t2.snapshot().unwrap().change.unwrap();
    assert_eq!(change.old, [Aabb::from(&start)]);
    assert_eq!(change.new, [Aabb::from(&end)]);
    assert_eq!(change.reindex.len(), 13);
    for i in 1..=13 {
        assert!(change.reindex.contains(&SourceSpan::One(part(i, 0))));
    }
    let slope = cell_colliders(
        IVec3::new(24, 0, 0),
        Symbol::from_geometry(Shape::RampUpXPos as u8, 1),
    )
    .remove(0);
    let t3 = g.sourced_tree(
        GRID,
        Revision::new(3),
        MOTION,
        parts(slope.clone()),
        Some((&t2, &[1])),
    );
    let shape_change = t3.snapshot().unwrap().change.unwrap();
    assert_eq!(shape_change.old, [Aabb::from(&end)]);
    assert_eq!(shape_change.new, shape_change.old);
    assert_eq!(shape_change.reindex, [SourceSpan::One(part(1, 0))]);
    for (tree, expected) in [(&t1, &start), (&t2, &end), (&t3, &slope)] {
        let raw = tree.raw_for(part(1, 0)).unwrap();
        assert_eq!(tree.raw(raw), expected);
        assert_eq!(tree.source_span(raw), Some(SourceSpan::One(part(1, 0))));
    }
}

#[test]
fn coincident_non_seed_regions_are_queried_once_per_target_beyond_inline_capacity() {
    const GROUPS: usize = 17;
    let g = Geometry::default();
    let mut parts = Vec::new();
    let mut removed = Vec::new();
    for i in 0..GROUPS {
        let id = 4 * i as u64 + 1;
        let start = (i as f64 - 8.) * 4.;
        let min = DVec3::X * start;
        parts.push((id, 0, Collider::cuboid(min, min + 1.)));
        removed.push(id);
        for j in 1..=3 {
            let min = DVec3::new(start + 0.5, if j == 2 { -0. } else { 0. }, 0.);
            parts.push((id + j, 0, Collider::cuboid(min, min + 1.)));
        }
    }
    let old = g.sourced_tree(GRID, Revision::new(1), MOTION, parts.clone(), None);
    assert_eq!(old.surface_len(), 4 * GROUPS);
    REGION_VISITS.take();
    let hot = g.sourced_tree(
        GRID,
        Revision::new(2),
        MOTION,
        parts.into_iter().rev().filter(|(id, _, _)| id % 4 != 1),
        Some((&old, &removed)),
    );
    let work = REGION_VISITS.take();
    eprintln!("coincident non-seed groups={GROUPS} visits={work:?}");
    assert_eq!(work.seeds, [GROUPS; 2]);
    assert_eq!(work.interior, [GROUPS; 2]);
    assert_eq!(work.processed, [4 * GROUPS, 3 * GROUPS]);
    assert_eq!(work.seed_hits, work.processed);
    assert_eq!(work.interior_hits, work.processed);
    assert_eq!(work.repeated, work.interior_hits);
    let change = hot.snapshot().unwrap().change.unwrap();
    assert_eq!(change.old.len(), GROUPS);
    assert!(change.new.is_empty());
    assert_eq!(change.reindex.len(), 4 * GROUPS);
    for i in 0..4 * GROUPS {
        let key = part(i as u64 + 1, 0);
        assert!(change.reindex.contains(&SourceSpan::One(key)));
        assert_eq!(old.raw_for(key), Some(Raw(i)));
        assert_eq!(hot.raw_for(key).is_some(), i % 4 != 0);
    }
}

#[test]
fn a_disconnected_row_does_not_recompile_the_plate_or_either_remote_leaf() {
    use crate::geometry::surface::scans;

    eprintln!(
        "row block_summary_bytes={} region_queries_bytes={}",
        size_of::<crate::geometry::BlockSummary>(),
        size_of::<RegionQueries>()
    );
    let grid = GridKey(11);
    let motion = Generation(1);
    let key = |cell| SourceKey::Cell {
        grid,
        cell,
        piece: 0,
    };
    let solve = |tree: &LocalTree, cell| {
        let raw = tree.raw_for(key(cell)).unwrap();
        let mut found = None;
        tree.visit_merged(raw, |m| {
            assert!(found.replace(m).is_none());
            assert_eq!(members(View::Tree(tree), m, tree.raw(raw).into()), [raw]);
            false
        });
        found.unwrap()
    };
    let hole = IVec3::splat(16);
    let mut results = Vec::new();
    for n in [8, 8192] {
        let far = IVec3::new(n * 16 - 8, 4, 32);
        for other in [IVec3::Y * 64, IVec3::Z * 64] {
            let mut model = VoxelModel::empty();
            let mut edit = model.begin_edit();
            for x in -n / 2..n / 2 {
                edit.set_block_uniform(IVec3::X * x, Symbol::cube(1))
                    .unwrap();
            }
            edit.set(far, Symbol::from_geometry(Shape::RampUpXPos as u8, 1))
                .unwrap();
            edit.set(other, Symbol::cube(1)).unwrap();
            edit.publish();
            let mut g = Geometry::compile(&model.snapshot(), None, |_| 512.);
            let mut tree = g.sourced_tree(grid, Revision::new(1), motion, [], None);
            assert_eq!(tree.surface_len(), 3);
            check_mixed_surface(&g, &tree);
            let first = tree.clone();
            for plug in [false, true] {
                let mut edit = model.begin_edit();
                edit.set(hole, if plug { Symbol::cube(1) } else { Symbol::AIR })
                    .unwrap();
                edit.publish();
                let snapshot = model.snapshot();
                let revision = Revision::new(2 + u64::from(plug));
                scans::take();
                let ng = Geometry::compile(&snapshot, Some(&g), |_| 512.);
                let next = ng.sourced_tree(grid, revision, motion, [], Some((&tree, &[])));
                assert_eq!(next.surface_len(), if plug { 3 } else { 10 });
                let hot = scans::take();
                let cold = Geometry::compile(&snapshot, None, |_| 512.);
                let rebuilt = cold.sourced_tree(grid, revision, motion, [], None);
                assert_eq!(next.surface_len(), rebuilt.surface_len());
                let full = scans::take();
                assert_eq!(ng.mass(), cold.mass());
                assert_eq!(next.len(), n as usize + if plug { 2 } else { 7 });
                assert_eq!(hot.cold, 0);
                assert_eq!(full.cold, next.len());
                assert_eq!(full.fallback_checks, 0);
                let change = next.snapshot().unwrap().change.unwrap();
                assert_eq!(change.reindex.len(), 9);
                let (active, empty) = if plug {
                    (change.new, change.old)
                } else {
                    (change.old, change.new)
                };
                assert_eq!(active, [Aabb::from(&cube(hole))]);
                assert!(empty.is_empty());
                assert!(first.raw_for(key(hole)).is_some());
                assert_eq!(tree.raw_for(key(hole)).is_some(), !plug);
                assert_eq!(next.raw_for(key(hole)).is_some(), plug);
                let shared = [far, other].map(|cell| {
                    assert!(change.reindex.iter().all(|s| !s.contains(key(cell))));
                    let a = tree.raw(tree.raw_for(key(cell)).unwrap());
                    let b = next.raw(next.raw_for(key(cell)).unwrap());
                    assert!(std::ptr::eq(a, b));
                    std::ptr::eq(tree.leaf(solve(&tree, cell)), next.leaf(solve(&next, cell)))
                });
                eprintln!(
                    "row n={n} other={other:?} plug={plug} shared={shared:?} hot={hot:?} cold={full:?}"
                );
                results.push((hot.generic, hot.fallback_checks, full.generic, shared));
                check_mixed_surface(&ng, &next);
                check_mixed_surface(&cold, &rebuilt);
                g = ng;
                tree = next;
            }
        }
    }
    assert_eq!(results, [(0, 0, 0, [true; 2]); 8]);
}

#[test]
fn first_and_last_opposing_block_faces_select_the_exact_extrusion_order() {
    use crate::geometry::surface::scans;

    for (w, shape) in [Shape::RampUpYPos, Shape::RampUpXPos, Shape::RampXYXPosYPos]
        .into_iter()
        .enumerate()
    {
        let axis = IVec3::AXES[w];
        let across = IVec3::AXES[usize::from(w == 0)];
        for seam in [-1, 0] {
            let mut p = IVec3::splat(4);
            p[w] = seam * 32 - 1;
            p[usize::from(w == 0)] = 31;
            let adjacent = p + axis;
            let local = p + 4 * across;
            let collision = adjacent + 8 * 32 * axis;
            let mut model = VoxelModel::empty();
            let mut edit = model.begin_edit();
            edit.set(IVec3::splat(-99), Symbol::from_geometry(shape as u8, 1))
                .unwrap();
            for cell in [p, p + across] {
                edit.set(cell, Symbol::cube(1)).unwrap();
            }
            edit.publish();
            let mut g = Geometry::compile(&model.snapshot(), None, density);
            let mut tree = voxels(&g, 1, None);
            check_mixed_surface(&g, &tree);
            let original = tree.clone();
            let wider = adjacent + IVec3::AXES[if w == 2 { 1 } else { 2 }];
            let steps: &[(&[IVec3], bool, bool)] = &[
                (&[adjacent], true, true),
                (&[local], true, true),
                (&[adjacent], false, false),
                (&[local], false, false),
                (&[adjacent, wider], true, true),
                (&[adjacent, wider], false, false),
                (&[collision], true, true),
                (&[collision], false, false),
                (&[local], true, false),
            ];
            for (step, &(cells, add, opposing)) in steps.iter().enumerate() {
                let mut edit = model.begin_edit();
                for &cell in cells {
                    edit.set(cell, if add { Symbol::cube(1) } else { Symbol::AIR })
                        .unwrap();
                }
                edit.publish();
                scans::take();
                let ng = Geometry::compile(&model.snapshot(), Some(&g), density);
                let next = voxels(&ng, step as u64 + 2, Some(&tree));
                let work = scans::take();
                let fallback = w != 0 && opposing;
                assert_eq!(
                    work.generic,
                    if fallback { next.len() } else { 0 },
                    "w={w} seam={seam} step={step} {work:?}"
                );
                assert_eq!(work.cold, 0);
                let change = next.snapshot().unwrap().change.unwrap();
                let (active, empty) = if add {
                    (change.new, change.old)
                } else {
                    (change.old, change.new)
                };
                let bounds = cells
                    .iter()
                    .map(|&p| Aabb::from(&cube(p)))
                    .reduce(Aabb::union)
                    .unwrap();
                assert_eq!(active, [bounds]);
                assert!(empty.is_empty());
                for &cell in cells {
                    assert_eq!(tree.raw_for(source(cell, 0)).is_some(), !add);
                    assert_eq!(next.raw_for(source(cell, 0)).is_some(), add);
                    assert!(change.reindex.iter().any(|s| s.contains(source(cell, 0))));
                }
                assert!(original.raw_for(source(adjacent, 0)).is_none());
                let joined = if step < 2 { axis } else { across };
                let first = next.raw_for(source(p, 0)).unwrap();
                let partner = next.raw_for(source(p + joined, 0)).unwrap();
                assert!(next.visit_merged(first, |m| next.visit_merged(partner, |n| n == m)));
                check_mixed_surface(&ng, &next);
                assert_full(&model, &ng, &next);
                g = ng;
                tree = next;
            }
        }
    }
}

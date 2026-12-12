use super::*;
use std::collections::BTreeMap;

const DOMAIN: Domain = Domain { asset: 4, lod: 0 };
type Catalog = BTreeMap<ChunkKey, Vec<Input>>;

fn quad(source: Point, dir: u8, width: u8, height: u8) -> Primitive {
    Primitive {
        source,
        shape: Shape::Quad { dir, width, height },
    }
}

fn template(source: Point, points: LocalTriangle) -> Primitive {
    Primitive {
        source,
        shape: Shape::Template(points),
    }
}

fn insert(c: &mut Catalog, domain: Domain, primitive: Primitive) -> PrimitiveKey {
    let owner = ChunkKey {
        domain,
        at: primitive.source.map(|x| x.div_euclid(8)),
    };
    let entries = c.entry(owner).or_default();
    let local = entries.len() as u32;
    entries.push(Input { local, primitive });
    PrimitiveKey { owner, local }
}

fn updates(c: &Catalog) -> Vec<ChunkUpdate<'_>> {
    c.iter()
        .map(|(&owner, primitives)| ChunkUpdate { owner, primitives })
        .collect()
}

fn index(c: &Catalog) -> EdgeIndex {
    EdgeIndex::from_chunks(&updates(c)).unwrap()
}

#[test]
fn only_collinear_edges_in_the_same_domain_supply_cuts() {
    let mut c = Catalog::new();
    let long = insert(&mut c, DOMAIN, quad([0, -1, -1], 5, 8, 1));
    let short = insert(&mut c, DOMAIN, quad([0, 0, -1], 5, 2, 1));
    let fold = insert(&mut c, DOMAIN, quad([2, -1, 0], 3, 1, 2));
    let axis_t = [[0, 0, 0], [1, 0, 0], [0, 1, 1]];
    let sloped = insert(&mut c, DOMAIN, template([4, 0, 0], axis_t));
    let point = insert(&mut c, DOMAIN, quad([6, 0, 0], 0, 1, 1));
    let diagonal = insert(
        &mut c,
        DOMAIN,
        template([7, 0, 0], [[0, 0, 0], [1, 1, 0], [1, 0, 1]]),
    );
    let next_band = insert(&mut c, DOMAIN, quad([8, 0, -1], 5, 2, 1));
    let other_asset = insert(
        &mut c,
        Domain { asset: 5, ..DOMAIN },
        quad([6, 0, -1], 5, 1, 1),
    );
    let other_level = insert(
        &mut c,
        Domain { lod: 1, ..DOMAIN },
        quad([6, 0, -1], 5, 1, 1),
    );

    let ix = index(&c);
    assert_eq!(
        ix.triangulation(long).unwrap().masks().0,
        [0, 0, 0, (1 << 2) | (1 << 4) | (1 << 5)]
    );
    for key in [
        short,
        fold,
        sloped,
        point,
        diagonal,
        next_band,
        other_asset,
        other_level,
    ] {
        assert_eq!(ix.triangulation(key).unwrap().masks(), EdgeMasks::NONE);
    }
    assert_eq!(
        ix.triangulation(sloped)
            .unwrap()
            .triangles()
            .collect::<Vec<_>>(),
        [axis_t]
    );
}

#[test]
fn negative_cross_node16_edit_invalidates_an_unchanged_neighbor_only_when_cuts_change() {
    let mut c = Catalog::new();
    let long = insert(&mut c, DOMAIN, quad([-17, -8, -17], 5, 1, 6));
    let face = insert(&mut c, DOMAIN, quad([-16, -8, -17], 5, 1, 3));
    // Another witness in the opposite Chunk8 quadrant on the same line.
    let opposite = insert(&mut c, DOMAIN, quad([-16, -5, -16], 0, 3, 1));
    let far = insert(&mut c, DOMAIN, quad([-17, -17, -17], 5, 1, 1));
    assert_eq!(long.owner.at.map(|i| i.div_euclid(2)), [-2, -1, -2]);
    assert_eq!(face.owner.at.map(|i| i.div_euclid(2)), [-1, -1, -2]);
    assert_eq!(opposite.owner.at.map(|i| i.div_euclid(2)), [-1, -1, -1]);

    let mut incremental = index(&c);
    let with_cut = incremental.triangulation(long).unwrap();
    assert_eq!(with_cut.masks().0, [0, 1 << 3, 0, 0]);
    assert!(
        (0..with_cut.triangle_count())
            .flat_map(|i| with_cut.absolute_triangle_at(i).unwrap())
            .any(|p| p == [-16, -5, -16])
    );

    // The remaining opposite witness keeps the cut.
    let remove = |owner| ChunkUpdate {
        owner,
        primitives: &[],
    };
    c.remove(&face.owner);
    let delta = incremental.replace_chunks(&[remove(face.owner)]).unwrap();
    assert_eq!(delta.geometry_changed, [face]);
    assert!(delta.masks_changed.is_empty());
    assert_eq!(delta.dirty_owners, [face.owner]);
    assert_eq!(incremental.triangulation(long), Some(with_cut));

    // Apply both base changes in one batch: only the surviving long face
    // needs a mask-only invalidation across Node16, without remeshing it.
    assert_eq!(insert(&mut c, DOMAIN, quad([-16, -8, -17], 5, 1, 6)), face);
    c.remove(&opposite.owner);
    let replacement = ChunkUpdate {
        owner: face.owner,
        primitives: &c[&face.owner],
    };
    let delta = incremental
        .replace_chunks(&[remove(opposite.owner), replacement])
        .unwrap();
    assert_eq!(delta.geometry_changed, [face, opposite]);
    assert_eq!(delta.masks_changed, [long]);
    assert_eq!(delta.dirty_owners, [long.owner, face.owner, opposite.owner]);
    let without_cut = incremental.triangulation(long).unwrap();
    assert_eq!(without_cut.primitive(), with_cut.primitive());
    assert_eq!(without_cut.masks(), EdgeMasks::NONE);
    assert_eq!(without_cut.triangle_count(), 2);
    let fresh = index(&c);
    for key in [long, face, opposite, far] {
        assert_eq!(incremental.triangulation(key), fresh.triangulation(key));
    }
    assert_eq!(
        incremental.replace_chunks(&updates(&c)).unwrap(),
        Rebuild::default()
    );
}

#[test]
fn invalid_replacement_batch_does_not_mutate_the_index() {
    let mut c = Catalog::new();
    let existing = insert(&mut c, DOMAIN, quad([0, 0, 0], 4, 8, 8));
    let mut ix = index(&c);
    let old = ix.triangulation(existing);
    let other = ChunkKey {
        at: [1, 0, 0],
        ..existing.owner
    };
    let removal = ChunkUpdate {
        owner: existing.owner,
        primitives: &[],
    };
    let bad = ChunkUpdate {
        owner: other,
        primitives: &[Input {
            local: 5,
            primitive: quad([8, 7, 0], 4, 1, 2),
        }],
    };
    assert!(matches!(
        ix.replace_chunks(&[removal, bad]),
        Err(IndexError::Geometry(_, GeometryError::QuadCrossesChunk8))
    ));
    assert_eq!(
        ix.replace_chunks(&[removal, removal]),
        Err(IndexError::DuplicateChunk(existing.owner))
    );
    let entry = c[&existing.owner][0];
    assert_eq!(
        ix.replace_chunks(&[ChunkUpdate {
            owner: other,
            primitives: &[entry]
        }]),
        Err(IndexError::WrongOwner(PrimitiveKey {
            owner: other,
            local: entry.local
        })),
    );
    assert_eq!(
        ix.replace_chunks(&[ChunkUpdate {
            owner: existing.owner,
            primitives: &[entry; 2]
        }]),
        Err(IndexError::DuplicatePrimitive(existing)),
    );
    assert_eq!(ix.triangulation(existing), old);
    assert_eq!(ix.replace_chunks(&updates(&c)).unwrap(), Rebuild::default());
}

#[test]
fn rejects_invalid_primitives_and_noninterior_masks() {
    use GeometryError::*;
    for (p, m, err) in [
        (
            quad([i32::MAX, 0, 0], 1, 1, 1),
            EdgeMasks::NONE,
            CoordinateOverflow,
        ),
        (quad([0; 3], 6, 1, 1), EdgeMasks::NONE, Direction),
        (quad([0; 3], 0, 0, 1), EdgeMasks::NONE, QuadExtent),
        (quad([0; 3], 0, 1, 1), EdgeMasks([1, 0, 0, 0]), InvalidMask),
        (
            template([0; 3], [[0, 0, 0], [1, 0, 0], [1, 0, 0]]),
            EdgeMasks::NONE,
            DegenerateTemplate,
        ),
        (
            template([0; 3], [[0, 0, 0], [1, 0, 0], [1, 0, 2]]),
            EdgeMasks::NONE,
            TemplateVertex,
        ),
    ] {
        assert_eq!(p.triangulate(m), Err(err));
    }
}

type Uv = [u8; 2];

// Independent verifier: winding and area agree, internal edges cancel once
// each way, and the remaining directed perimeter is exactly the requested
// sites plus the original unsplit diagonal.
fn verify_half(tris: &[[Uv; 3]], [a, b, c]: [Uv; 3], [ab, bc]: [u8; 2], sign: i32) {
    fn cross([a, b, c]: [Uv; 3]) -> i32 {
        let d = |p: Uv, i: usize| i32::from(p[i]) - i32::from(a[i]);
        d(b, 0) * d(c, 1) - d(b, 1) * d(c, 0)
    }
    let mut area = 0;
    let mut observed = Vec::with_capacity(3 * tris.len());
    for &[x, y, z] in tris {
        let twice_area = cross([x, y, z]);
        assert!(
            twice_area * sign > 0,
            "wrong winding or zero area: {x:?}, {y:?}, {z:?}"
        );
        area += twice_area;
        for (p, q) in [(x, y), (y, z), (z, x)] {
            observed.push((p.min(q), p.max(q), p < q));
        }
    }
    assert_eq!(area, cross([a, b, c]) * sign);
    observed.sort_unstable();
    let mut boundary = Vec::new();
    for group in observed.chunk_by(|a, b| (a.0, a.1) == (b.0, b.1)) {
        match *group {
            [(p, q, forward)] => boundary.push(if forward { (p, q) } else { (q, p) }),
            [(_, _, false), (_, _, true)] => {}
            _ => panic!("edge did not cancel pairwise: {group:?}"),
        }
    }

    let mut expected = Vec::new();
    let mut add = |p, q| expected.push(if sign > 0 { (p, q) } else { (q, p) });
    for (p, q, mask) in [(a, b, ab), (b, c, bc), (c, a, 0)] {
        let dim = usize::from(p[0] == q[0]);
        let lo = p[dim].min(q[dim]);
        let hi = p[dim].max(q[dim]);
        let mut sites = (lo + 1..hi).filter(|&k| mask & (1 << (k - lo)) != 0);
        let mut prev = p;
        while let Some(k) = if p[dim] < q[dim] {
            sites.next()
        } else {
            sites.next_back()
        } {
            let mut next = p;
            next[dim] = k;
            add(prev, next);
            prev = next;
        }
        add(prev, q);
    }
    boundary.sort_unstable();
    expected.sort_unstable();
    assert_eq!(boundary, expected);
}

#[test]
fn all_half_masks_preserve_perimeter_winding_area_and_diagonal() {
    for w in 1..=8 {
        for h in 1..=8 {
            let [a, b, c, d] = [[0, 0], [w, 0], [w, h], [0, h]];
            let horizontal = 1u8 << (w - 1);
            let vertical = 1u8 << (h - 1);
            for bottom in 0..horizontal {
                for right in 0..vertical {
                    // Complementary masks enumerate all pairs in both halves
                    // while distinguishing opposing sides of the parent quad.
                    let top = (horizontal - 1 - bottom) << 1;
                    let left = (vertical - 1 - right) << 1;
                    let (bottom, right) = (bottom << 1, right << 1);
                    let masks = EdgeMasks([left, right, bottom, top]);
                    let split = 1 + bottom.count_ones() as usize + right.count_ones() as usize;
                    for dir in [4, 5] {
                        let plan = quad([-16, -8, -17], dir, w, h).triangulate(masks).unwrap();
                        let tris: Vec<_> = plan
                            .triangles()
                            .map(|t| {
                                t.map(|[x, y, z]| {
                                    assert!(x <= w && y <= h && z == dir & 1);
                                    [x, y]
                                })
                            })
                            .collect();
                        assert_eq!(
                            tris.len(),
                            split + 1 + left.count_ones() as usize + top.count_ones() as usize
                        );
                        let (first, second) = tris.split_at(split);
                        let sign = if dir == 5 { 1 } else { -1 };
                        verify_half(first, [a, b, c], [bottom, right], sign);
                        verify_half(second, [c, d, a], [top, left], sign);
                    }
                }
            }
        }
    }
}

#[test]
fn base_vertices_stay_in_order_and_all_sides_can_split() {
    for dir in 0..6 {
        let p = quad([-16, -8, 8], dir, 8, 8);
        let axis = usize::from(dir / 2);
        for (i, t) in p
            .triangulate(EdgeMasks::NONE)
            .unwrap()
            .triangles()
            .enumerate()
        {
            let mut expected = [[[0, 0], [8, 0], [8, 8]], [[0, 0], [8, 8], [0, 8]]][i];
            if dir & 1 == 0 {
                expected.swap(1, 2);
            }
            assert_eq!(t.map(|v| [v[(axis + 1) % 3], v[(axis + 2) % 3]]), expected);
            assert!(t.iter().all(|v| v[axis] == dir & 1));
        }
        let full = p.triangulate(EdgeMasks([0xfe; 4])).unwrap();
        assert_eq!(full.triangles().len(), 30);
        assert!(full.triangle_at(29).is_some());
        assert!(full.triangle_at(30).is_none());
    }
}

struct Segment {
    key: PrimitiveKey,
    side: Option<usize>,
    axis: usize,
    lo: Point,
    hi: Point,
}

// Check endpoint containment pairwise in full coordinates, without bands or a line index.
fn oracle(c: &Catalog) -> BTreeMap<PrimitiveKey, EdgeMasks> {
    let mut masks = BTreeMap::new();
    let mut segments = Vec::new();
    for (&owner, entries) in c {
        for &Input {
            local,
            primitive: p,
        } in entries
        {
            let key = PrimitiveKey { owner, local };
            masks.insert(key, EdgeMasks::NONE);
            let mut push = |side, a: Point, b: Point| {
                let mut axes = (0..3).filter(|&i| a[i] != b[i]);
                if let (Some(axis), None) = (axes.next(), axes.next()) {
                    segments.push(Segment {
                        key,
                        side,
                        axis,
                        lo: a.min(b),
                        hi: a.max(b),
                    });
                }
            };
            match p.shape {
                Shape::Quad { dir, width, height } => {
                    let mut a = p.source;
                    let axis = usize::from(dir / 2);
                    a[axis] += i32::from(dir % 2);
                    let mut b = a;
                    b[(axis + 1) % 3] += i32::from(width);
                    let mut d = a;
                    d[(axis + 2) % 3] += i32::from(height);
                    let mut c = b;
                    c[(axis + 2) % 3] = d[(axis + 2) % 3];
                    for (side, (a, b)) in [(a, d), (b, c), (a, b), (d, c)].into_iter().enumerate() {
                        push(Some(side), a, b);
                    }
                }
                Shape::Template(t) => {
                    let [a, b, c] =
                        t.map(|v| std::array::from_fn(|i| p.source[i] + i32::from(v[i])));
                    for (a, b) in [(a, b), (b, c), (c, a)] {
                        push(None, a, b);
                    }
                }
            }
        }
    }
    for e in &segments {
        let Some(side) = e.side else { continue };
        for neighbor in &segments {
            if e.key.owner.domain != neighbor.key.owner.domain || e.axis != neighbor.axis {
                continue;
            }
            for p in [neighbor.lo, neighbor.hi] {
                if (0..3).all(|i| {
                    if i == e.axis {
                        e.lo[i] < p[i] && p[i] < e.hi[i]
                    } else {
                        e.lo[i] == p[i]
                    }
                }) {
                    masks.get_mut(&e.key).unwrap().0[side] |= 1 << (p[e.axis] - e.lo[e.axis]);
                }
            }
        }
    }
    masks
}

#[test]
fn full_and_incremental_match_pairwise_oracle_under_permutation() {
    let mut seed = 0x9e37_79b9u32;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    for _ in 0..10 {
        let mut c = Catalog::new();
        // Partial overlaps in two negative bands around a four-quadrant line.
        for band in [-2, -1] {
            for _ in 0..24 {
                let n = (next() % 8) as i32;
                let x = band * 8 + n;
                let extent = 1 + (next() % (8 - n) as u32) as u8;
                let domain = Domain {
                    lod: (next() % 2) as u8,
                    ..DOMAIN
                };
                let p = match next() % 5 {
                    0 => quad([x, -1, -1], 5, extent, 1),
                    1 => quad([x, 0, -1], 5, extent, 1),
                    2 => quad([x, -1, -1], 3, 1, extent),
                    3 => quad([x, 0, 0], 4, extent, 1),
                    _ => template([x, 0, 0], [[0, 0, 0], [1, 0, 0], [0, 1, 1]]),
                };
                insert(&mut c, domain, p);
            }
        }
        let mut shuffled = c.clone();
        shuffled.values_mut().for_each(|es| es.reverse());
        let mut reversed = updates(&shuffled);
        reversed.reverse();
        let mut a = index(&c);
        let mut b = EdgeIndex::from_chunks(&reversed).unwrap();
        for (key, expect) in oracle(&c) {
            let actual = a.triangulation(key).unwrap();
            assert_eq!(actual.masks(), expect, "{key:?}");
            assert_eq!(b.triangulation(key), Some(actual));
        }

        let edited = *c.keys().nth((next() as usize) % c.len()).unwrap();
        let mut post = c.clone();
        post.get_mut(&edited).unwrap().retain(|e| e.local % 2 != 0);
        let updates = [ChunkUpdate {
            owner: edited,
            primitives: &post[&edited],
        }];
        assert_eq!(
            a.replace_chunks(&updates).unwrap(),
            b.replace_chunks(&updates).unwrap()
        );
        let fresh = index(&post);
        for (key, expect) in oracle(&post) {
            let actual = a.triangulation(key).unwrap();
            assert_eq!(actual.masks(), expect, "{key:?}");
            assert_eq!(b.triangulation(key), Some(actual));
            assert_eq!(fresh.triangulation(key), Some(actual));
        }
        for e in c[&edited].iter().filter(|e| e.local % 2 == 0) {
            let key = PrimitiveKey {
                owner: edited,
                local: e.local,
            };
            assert!(a.triangulation(key).is_none());
            assert!(b.triangulation(key).is_none());
        }
    }
}

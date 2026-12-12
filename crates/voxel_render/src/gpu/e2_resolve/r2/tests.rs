use super::*;
use std::collections::{BTreeMap, BTreeSet};

const DOMAIN: Domain = Domain { entity: 4, lod: 0 };
const POLICIES: [Policy; 3] = [
    Policy::Demand,
    Policy::ForceSharedCross8,
    Policy::ForceAnyBoundary8,
];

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

type Catalog = BTreeMap<ChunkKey, Vec<Input>>;

fn insert(c: &mut Catalog, domain: Domain, primitive: Primitive) -> PrimitiveKey {
    let owner = ChunkKey {
        domain,
        at: primitive.source.map(|x| x.div_euclid(8)),
    };
    let entries = c.entry(owner).or_default();
    let local = entries.iter().map(|p| p.local).max().map_or(0, |n| n + 1);
    entries.push(Input { local, primitive });
    PrimitiveKey { owner, local }
}

fn updates(c: &Catalog) -> Vec<ChunkUpdate<'_>> {
    c.iter()
        .map(|(&owner, primitives)| ChunkUpdate { owner, primitives })
        .collect()
}

fn index(c: &Catalog, policy: Policy) -> EdgeIndex {
    EdgeIndex::from_chunks(policy, &updates(c)).unwrap()
}

fn masks(index: &EdgeIndex, key: PrimitiveKey) -> [u8; 4] {
    let m = index.triangulation(key).unwrap().masks();
    assert_eq!(EdgeMasks::from_word(m.word()), m);
    m.0
}

type Uv = [u8; 2];

// Independent verifier: collect canonical undirected edge pairs with their
// direction. Internal pairs must occur once each way; singletons are exactly
// the requested oriented boundary including the untouched original diagonal.
fn verify_half(tris: &[[Uv; 3]], [a, b, c]: [Uv; 3], [ab, bc]: [u8; 2], positive: bool) {
    fn cross([a, b, c]: [Uv; 3]) -> i32 {
        let d = |p: Uv, i: usize| i32::from(p[i]) - i32::from(a[i]);
        d(b, 0) * d(c, 1) - d(b, 1) * d(c, 0)
    }
    fn segments(a: Uv, b: Uv, mask: u8) -> Vec<(Uv, Uv)> {
        let mut out = Vec::new();
        if a[0] != b[0] && a[1] != b[1] {
            assert_eq!(mask, 0);
            out.push((a, b));
            return out;
        }
        let d = usize::from(a[0] == b[0]);
        let low = a[d].min(b[d]);
        let mut p = a;
        while p != b {
            let mut next = p;
            if a[d] < b[d] {
                next[d] += 1;
            } else {
                next[d] -= 1;
            }
            while next != b && (mask & (1 << (next[d] - low))) == 0 {
                if a[d] < b[d] {
                    next[d] += 1;
                } else {
                    next[d] -= 1;
                }
            }
            out.push((p, next));
            p = next;
        }
        out
    }

    let sign = if positive { 1 } else { -1 };
    let ideal = cross([a, b, c]);
    let mut area = 0;
    let mut observed = Vec::with_capacity(3 * tris.len());
    for &[x, y, z] in tris {
        let twice_area = cross([x, y, z]);
        assert!(
            twice_area * sign > 0,
            "zero area or wrong winding: {:?}",
            [x, y, z]
        );
        area += twice_area;
        for (p, q) in [(x, y), (y, z), (z, x)] {
            observed.push((p.min(q), p.max(q), p < q));
        }
    }
    assert_eq!(area, ideal * sign);
    observed.sort_unstable();
    let mut boundary = Vec::new();
    for group in observed.chunk_by(|l, r| (l.0, l.1) == (r.0, r.1)) {
        match group {
            &[(p, q, into_positive)] => boundary.push(if into_positive { (p, q) } else { (q, p) }),
            &[(_, _, false), (_, _, true)] => {}
            _ => panic!("edge did not cancel pairwise: {group:?}"),
        }
    }
    let mut expected: Vec<_> = segments(a, b, ab)
        .into_iter()
        .chain(segments(b, c, bc))
        .chain(segments(c, a, 0))
        .map(|(p, q)| if positive { (p, q) } else { (q, p) })
        .collect();
    boundary.sort_unstable();
    expected.sort_unstable();
    assert_eq!(
        boundary, expected,
        "bad directed perimeter for {a:?}, {b:?}, {c:?}"
    );
}

#[test]
fn exhaustive_half_masks_preserve_winding_perimeter_area_and_diagonal() {
    for w in 1..=8 {
        for h in 1..=8 {
            let [a, b, c, d] = [[0, 0], [w, 0], [w, h], [0, h]];
            for first in [true, false] {
                for mb in 0..(1u8 << (w - 1)) {
                    for mc in 0..(1u8 << (h - 1)) {
                        let (mb, mc) = (mb << 1, mc << 1);
                        let (cuts, n_first) = if first {
                            (
                                [0, mc, mb, 0],
                                1 + mb.count_ones() as usize + mc.count_ones() as usize,
                            )
                        } else {
                            ([mc, 0, 0, mb], 1)
                        };
                        for dir in [4, 5] {
                            let p = quad([-16, -8, -17], dir, w, h);
                            let plan = p.triangulate(EdgeMasks(cuts)).unwrap();
                            let expect = 2 + mb.count_ones() + mc.count_ones();
                            assert_eq!(u32::from(plan.triangle_count()), expect);
                            let tris: Vec<_> = plan
                                .triangles()
                                .map(|t| {
                                    t.map(|[x, y, z]| {
                                        assert!(x <= w && y <= h && z == dir & 1);
                                        [x, y]
                                    })
                                })
                                .collect();
                            let (low, high) = tris.split_at(n_first);
                            let positive = dir == 5;
                            verify_half(
                                low,
                                [a, b, c],
                                if first { [mb, mc] } else { [0; 2] },
                                positive,
                            );
                            verify_half(
                                high,
                                [c, d, a],
                                if first { [0; 2] } else { [mb, mc] },
                                positive,
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn original_vertices_face_uv_and_max_sparse_token() {
    for dir in 0..6 {
        let p = quad([-16, -8, 8], dir, 8, 8);
        let base = p.triangulate(EdgeMasks::NONE).unwrap();
        let pos = [[[0, 0], [8, 0], [8, 8]], [[0, 0], [8, 8], [0, 8]]];
        for (i, t) in base.triangles().enumerate() {
            let mut ideal = pos[i];
            if dir & 1 == 0 {
                ideal.swap(1, 2);
            }
            assert_eq!(t.map(|v| p.face_uv(v).unwrap()), ideal);
            assert!(t.iter().all(|v| v[usize::from(dir / 2)] == dir % 2));
        }
        let full = p.triangulate(EdgeMasks([0xfe; 4])).unwrap();
        let out: Vec<_> = full.tagged(TOKEN_ORDINAL_CAPACITY - 1).unwrap().collect();
        assert_eq!(out.len(), 30);
        assert_ne!(out[16].1, out[0].1);
        assert_eq!(out.last().unwrap().0.local(), 29);
        assert!(full.triangle_at(30).is_none());
        assert!(full.tagged(TOKEN_ORDINAL_CAPACITY).is_none());
        for (i, (token, triangle)) in out.into_iter().enumerate() {
            assert_eq!(token.ordinal(), TOKEN_ORDINAL_CAPACITY - 1);
            assert_eq!(Some(token), RasterToken::from_word(token.word()));
            assert_eq!(Some(triangle), full.triangle_at(i as u8));
        }
    }
    assert_eq!(RasterToken::new(0, 30), None);
    assert_eq!(RasterToken::from_word(31), None);
    assert_eq!(RasterToken::new(u32::MAX, 0), None);
    let limit = TOKEN_ORDINAL_CAPACITY as usize;
    let max = u64::from(u32::MAX) / 3;
    assert_eq!(sparse_vertex_count(limit, max), Some(u32::MAX));
    assert_eq!(sparse_vertex_count(limit + 1, 1), None);
    assert_eq!(sparse_vertex_count(limit, max + 1), None);
    assert_eq!(sparse_vertex_count(1, u64::MAX), None);
}

#[test]
fn folds_template_and_point_only_keep_the_expected_parent() {
    let mut c = Catalog::new();
    let long = insert(&mut c, DOMAIN, quad([0, -1, -1], 5, 8, 1));
    let horizontal = insert(&mut c, DOMAIN, quad([0, 0, -1], 5, 2, 1));
    let fold = insert(&mut c, DOMAIN, quad([2, -1, 0], 3, 1, 2));
    let axis_t = [[0, 0, 0], [1, 0, 0], [0, 1, 1]];
    let sloped = insert(&mut c, DOMAIN, template([4, 0, 0], axis_t));
    let point = insert(&mut c, DOMAIN, quad([6, 0, 0], 0, 1, 1));
    let diagonal_point = insert(
        &mut c,
        DOMAIN,
        template([7, 0, 0], [[0, 0, 0], [1, 1, 0], [1, 0, 1]]),
    );
    let index = index(&c, Policy::Demand);
    assert_eq!(
        masks(&index, long),
        [0, 0, 0, (1 << 2) | (1 << 4) | (1 << 5)]
    );
    for key in [horizontal, fold, sloped, point, diagonal_point] {
        assert_eq!(masks(&index, key), [0; 4]);
    }
    let slope = index.triangulation(sloped).unwrap();
    assert_eq!(slope.triangles().collect::<Vec<_>>(), [axis_t]);
    assert_eq!(slope.primitive().source, [4, 0, 0]);
    assert_eq!(slope.primitive().face_uv(axis_t[0]), None);
    let draw_order = [(42, horizontal), (99, long), (103, sloped)];
    let out: Vec<_> = draw_order
        .into_iter()
        .flat_map(|(id, k)| index.triangulation(k).unwrap().tagged(id).unwrap())
        .map(|(token, _)| (token.ordinal(), token.local()))
        .collect();
    assert_eq!(
        out,
        [
            (42, 0),
            (42, 1),
            (99, 0),
            (99, 1),
            (99, 2),
            (99, 3),
            (99, 4),
            (103, 0)
        ]
    );
}

#[test]
fn shared_force_closes_per_site_not_entire_collinear_component() {
    let mut c = Catalog::new();
    let long = insert(&mut c, DOMAIN, quad([-16, -1, -1], 5, 6, 1));
    let cross = insert(&mut c, DOMAIN, quad([-16, 0, -1], 5, 2, 1));
    let fold = insert(&mut c, DOMAIN, quad([-13, -1, -1], 3, 1, 5));
    let point_only_next_band = insert(&mut c, DOMAIN, quad([-8, 0, -1], 5, 1, 1));
    let other_lod = insert(
        &mut c,
        Domain { lod: 1, ..DOMAIN },
        quad([-11, 0, -1], 5, 1, 1),
    );
    let other_entity = insert(
        &mut c,
        Domain {
            entity: 8,
            ..DOMAIN
        },
        quad([-12, 0, -1], 5, 1, 1),
    );

    let demand = index(&c, Policy::Demand);
    assert_eq!(masks(&demand, long)[3], (1 << 2) | (1 << 3));
    assert_eq!(masks(&demand, fold)[1], 1 << 3);
    let mut shared = index(&c, Policy::ForceSharedCross8);
    assert_eq!(masks(&shared, long)[3], 0b11_1110);
    assert_eq!(masks(&shared, cross)[2], 0b10);
    // The fold has no positive overlap with the cross-owner edge, but still
    // inherits sites at -12 and -11. -9 is not contained by the seeded edge.
    assert_eq!(masks(&shared, fold)[1], 0b1110);
    for key in [point_only_next_band, other_lod, other_entity] {
        assert_eq!(masks(&shared, key), [0; 4]);
    }
    let boundary = index(&c, Policy::ForceAnyBoundary8);
    assert_eq!(masks(&boundary, fold)[1], 0b1_1110);

    let r = shared
        .replace_chunks(&[ChunkUpdate {
            owner: cross.owner,
            primitives: &[],
        }])
        .unwrap();
    assert_eq!(masks(&shared, long)[3], 1 << 3);
    assert_eq!(masks(&shared, fold)[1], 1 << 3);
    assert_eq!(r.masks_changed, [long, fold]);
    assert_eq!(r.scanned_owners, [long.owner]);
    assert_eq!(r.geometry_changed, [cross]);
    c.remove(&cross.owner);
    let fresh = index(&c, Policy::ForceSharedCross8);
    assert_eq!(fresh.stats(), shared.stats());
    for key in [long, fold, point_only_next_band] {
        assert_eq!(fresh.triangulation(key), shared.triangulation(key));
    }
}

#[test]
fn negative_cross_node16_and_chunk_edge_neighbor_invalidations() {
    let mut c = Catalog::new();
    let long = insert(&mut c, DOMAIN, quad([-17, -8, -17], 5, 1, 6));
    let face = insert(&mut c, DOMAIN, quad([-16, -8, -17], 5, 1, 3));
    // Opposite Chunk8 quadrant on the same axis line, as well as a fold.
    let opposite = insert(&mut c, DOMAIN, quad([-16, -5, -16], 0, 3, 1));
    let far = insert(&mut c, DOMAIN, quad([-17, -17, -17], 5, 1, 1));
    let mut incremental = index(&c, Policy::Demand);
    assert_eq!(masks(&incremental, long)[1], 1 << 3);
    let plan = incremental.triangulation(long).unwrap();
    assert!(
        (0..plan.triangle_count())
            .flat_map(|local| plan.absolute_triangle_at(local).unwrap())
            .any(|p| p == [-16, -5, -16])
    );
    assert_eq!(long.owner.at.map(|i| i.div_euclid(2)), [-2, -1, -2]);
    assert_eq!(opposite.owner.at.map(|i| i.div_euclid(2)), [-1, -1, -1]);

    // The same endpoint has two witnesses; removing one alone is insufficient
    // to change the long quad. Still inspect the affected owners, only publish
    // changed geometry/masks, and retain the opposite quadrant's witness.
    c.remove(&face.owner);
    let r = incremental
        .replace_chunks(&[ChunkUpdate {
            owner: face.owner,
            primitives: &[],
        }])
        .unwrap();
    assert_eq!(r.geometry_changed, [face]);
    assert_eq!(r.scanned_owners, [long.owner, opposite.owner]);
    assert!(r.masks_changed.is_empty());
    assert_eq!(masks(&incremental, long)[1], 1 << 3);
    assert_eq!(r.dirty_owners, [face.owner]);

    // Delete the last witness, as well as stage a real change to a face owner.
    let new_face = insert(&mut c, DOMAIN, quad([-16, -8, -17], 5, 1, 6));
    assert_eq!(new_face, face);
    c.remove(&opposite.owner);
    let r = incremental
        .replace_chunks(&[
            ChunkUpdate {
                owner: opposite.owner,
                primitives: &[],
            },
            ChunkUpdate {
                owner: face.owner,
                primitives: &c[&face.owner],
            },
        ])
        .unwrap();
    assert_eq!(r.geometry_changed, [face, opposite]);
    assert_eq!(r.masks_changed, [long]);
    assert_eq!(r.dirty_owners, [long.owner, face.owner, opposite.owner]);
    assert!(!r.scanned_owners.contains(&far.owner));
    assert_eq!(masks(&incremental, long), [0; 4]);
    assert!(incremental.triangulation(opposite).is_none());
    assert_eq!(index(&c, Policy::Demand).stats(), incremental.stats());
    assert_eq!(
        incremental.replace_chunks(&updates(&c)).unwrap(),
        Rebuild::default()
    );
}

#[test]
fn rejects_invalid_batch_without_partial_mutation() {
    let mut c = Catalog::new();
    let existing = insert(&mut c, DOMAIN, quad([0, 0, 0], 4, 8, 8));
    let mut ix = index(&c, Policy::Demand);
    let old = ix.stats();
    let other = ChunkKey {
        at: [1, 0, 0],
        ..existing.owner
    };
    let inputs = [Input {
        local: 5,
        primitive: quad([8, 7, 0], 4, 1, 2),
    }];
    let removal = ChunkUpdate {
        owner: existing.owner,
        primitives: &[],
    };
    let replacement = ChunkUpdate {
        owner: other,
        primitives: &inputs,
    };
    assert!(matches!(
        ix.replace_chunks(&[removal, replacement]),
        Err(IndexError::Geometry(_, GeometryError::QuadCrossesChunk8))
    ));
    assert_eq!(ix.stats(), old);
    assert!(ix.triangulation(existing).is_some());
    assert!(
        matches!(ix.replace_chunks(&[removal, removal]), Err(IndexError::DuplicateChunk(k)) if k == existing.owner)
    );
    assert!(matches!(
        ix.replace_chunks(&[ChunkUpdate {
            owner: other,
            primitives: &c[&existing.owner]
        }]),
        Err(IndexError::WrongOwner(_))
    ));
    assert!(
        matches!(ix.replace_chunks(&[ChunkUpdate { owner: existing.owner, primitives: &[c[&existing.owner][0]; 2] }]), Err(IndexError::DuplicatePrimitive(k)) if k == existing)
    );
    assert_eq!(
        quad([i32::MAX, 0, 0], 1, 1, 1).triangulate(EdgeMasks::NONE),
        Err(GeometryError::CoordinateOverflow)
    );
    assert_eq!(
        quad([0; 3], 6, 1, 1).triangulate(EdgeMasks::NONE),
        Err(GeometryError::Direction)
    );
    assert_eq!(
        quad([0; 3], 0, 0, 1).triangulate(EdgeMasks::NONE),
        Err(GeometryError::QuadExtent)
    );
    assert_eq!(
        quad([0; 3], 0, 1, 1).triangulate(EdgeMasks([1, 0, 0, 0])),
        Err(GeometryError::InvalidMask)
    );
    assert_eq!(
        template([0; 3], [[0, 0, 0], [1, 0, 0], [1, 0, 0]]).triangulate(EdgeMasks::NONE),
        Err(GeometryError::DegenerateTemplate)
    );
    assert_eq!(
        template([0; 3], [[0, 0, 0], [1, 0, 0], [1, 0, 2]]).triangulate(EdgeMasks::NONE),
        Err(GeometryError::TemplateVertex)
    );
    assert_eq!(ix.stats(), old);
}

#[derive(Clone, Copy)]
struct SimpleEdge {
    key: PrimitiveKey,
    side: Option<usize>,
    a: Point,
    b: Point,
    varying: usize,
}

impl SimpleEdge {
    fn new(key: PrimitiveKey, side: Option<usize>, a: Point, b: Point) -> Option<Self> {
        match (0..3)
            .filter(|&i| a[i] != b[i])
            .collect::<Vec<_>>()
            .as_slice()
        {
            &[varying] => Some(Self {
                key,
                side,
                a: a.min(b),
                b: a.max(b),
                varying,
            }),
            _ => None,
        }
    }

    fn contains_site(self, p: Point) -> bool {
        (0..3).all(|i| {
            if i == self.varying {
                self.a[i] < p[i] && p[i] < self.b[i]
            } else {
                self.a[i] == p[i]
            }
        })
    }

    fn overlaps(self, o: Self) -> bool {
        self.key.owner.domain == o.key.owner.domain
            && self.varying == o.varying
            && (0..3).all(|i| {
                if i == self.varying {
                    self.a[i].max(o.a[i]) < self.b[i].min(o.b[i])
                } else {
                    self.a[i] == o.a[i]
                }
            })
    }

    fn sites(self) -> impl Iterator<Item = Point> {
        let d = self.varying;
        (self.a[d] + 1..self.b[d]).map(move |x| {
            let mut p = self.a;
            p[d] = x;
            p
        })
    }
}

// Deliberately use full cell coordinates, pairwise interval overlap and an
// iterative closure instead of the cache's band encoding or bitset union.
fn oracle(c: &Catalog, policy: Policy) -> BTreeMap<PrimitiveKey, EdgeMasks> {
    let mut all = BTreeMap::new();
    let mut edges = Vec::new();
    for (&owner, entries) in c {
        for &Input {
            local,
            primitive: p,
        } in entries
        {
            let key = PrimitiveKey { owner, local };
            all.insert(key, EdgeMasks::NONE);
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
                    c[(axis + 2) % 3] += i32::from(height);
                    for (i, (a, b)) in [(a, d), (b, c), (a, b), (d, c)].into_iter().enumerate() {
                        edges.push(SimpleEdge::new(key, Some(i), a, b).unwrap());
                    }
                }
                Shape::Template(t) => {
                    let [a, b, c]: [Point; 3] =
                        t.map(|v| std::array::from_fn(|i| p.source[i] + i32::from(v[i])));
                    edges.extend(
                        [(a, b), (b, c), (c, a)]
                            .into_iter()
                            .filter_map(|(a, b)| SimpleEdge::new(key, None, a, b)),
                    );
                }
            }
        }
    }
    let mut points = vec![BTreeSet::new(); edges.len()];
    for (i, &e) in edges.iter().enumerate() {
        if policy == Policy::ForceAnyBoundary8 && (0..3).any(|d| d != e.varying && e.a[d] % 8 == 0)
        {
            points[i].extend(e.sites());
        }
        for &o in &edges {
            if o.key == e.key || !e.overlaps(o) {
                continue;
            }
            points[i].extend([o.a, o.b].into_iter().filter(|&p| e.contains_site(p)));
            if policy == Policy::ForceSharedCross8 && o.key.owner != e.key.owner {
                points[i].extend(e.sites());
            }
        }
    }
    loop {
        let prev = points.clone();
        for (i, &e) in edges.iter().enumerate() {
            for (j, &o) in edges.iter().enumerate() {
                if e.overlaps(o) {
                    points[i].extend(prev[j].iter().copied().filter(|&p| e.contains_site(p)));
                }
            }
        }
        if points == prev {
            break;
        }
    }
    for (edge, sites) in edges.into_iter().zip(points) {
        if let Some(side) = edge.side {
            for p in sites {
                all.get_mut(&edge.key).unwrap().0[side] |=
                    1 << (p[edge.varying] - edge.a[edge.varying]);
            }
        }
    }
    all
}

#[test]
fn batch_and_incremental_match_pairwise_oracle_under_permutation() {
    let mut seed = 0x9e37_79b9u32;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    for _ in 0..10 {
        let mut c = Catalog::new();
        // Concentrate on two negative Chunk8 axis bands and a four-quadrant
        // boundary with partial overlap, non-axis template edges and domains.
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
        let edited = *c.keys().nth((next() as usize) % c.len()).unwrap();
        let mut post = c.clone();
        post.get_mut(&edited).unwrap().retain(|e| e.local % 2 != 0);
        for policy in POLICIES {
            let mut a = index(&c, policy);
            let mut b = EdgeIndex::from_chunks(policy, &reversed).unwrap();
            for (key, expect) in oracle(&c, policy) {
                let ia = a.triangulation(key).unwrap();
                assert_eq!(ia.masks(), expect, "{policy:?} {key:?}");
                assert_eq!(Some(ia), b.triangulation(key));
            }
            let u = [ChunkUpdate {
                owner: edited,
                primitives: &post[&edited],
            }];
            let ra = a.replace_chunks(&u).unwrap();
            let rb = b.replace_chunks(&u).unwrap();
            assert_eq!(ra, rb);
            let fresh = index(&post, policy);
            assert_eq!(a.stats(), fresh.stats());
            for (key, expect) in oracle(&post, policy) {
                let ia = a.triangulation(key).unwrap();
                assert_eq!(ia.masks(), expect);
                assert_eq!(Some(ia), b.triangulation(key));
                assert_eq!(Some(ia), fresh.triangulation(key));
            }
        }
    }
}

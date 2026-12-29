use super::*;
use crate::geometry::cell_colliders;
use glam::IVec3;
use voxel::{Shape, Symbol};

fn contains(c: &Collider, p: DVec3) -> bool {
    if p.cmplt(c.min).any() || p.cmpgt(c.max).any() {
        return false;
    }
    c.hull.as_ref().is_none_or(|h| {
        h.normals
            .iter()
            .all(|n| h.vertices.iter().any(|v| n.dot(*v - p) >= 0.))
    })
}

#[test]
fn prisms_preserve_the_exact_slope_and_missing_cells_in_every_axis() {
    let slope = Symbol::from_geometry(Shape::RampUpXPos as u8, 1);
    for w in 0..3 {
        let axis = Axis::new(w);
        for (u, v) in [(1., 1.), (1., -1.), (-1., 1.), (-1., -1.)] {
            let orient = |p: DVec3| {
                let mut q = DVec3::ZERO;
                q[axis.u] = p.x * u;
                q[axis.v] = p.z * v;
                q[w] = p.y;
                q
            };
            for (thin, missing) in [
                (false, None),
                (true, None),
                (true, Some(1)),
                (true, Some(2)),
            ] {
                let mut input = Vec::new();
                for x in 0..5 {
                    let top = 4 - x;
                    for z in 0..=top {
                        if (thin && z < top - 1) || (x == 2 && missing == Some(z)) {
                            continue;
                        }
                        for y in -2..2 {
                            let s = if z == top { slope } else { Symbol::cube(1) };
                            let mut c = cell_colliders(IVec3::new(x, y, z), s).pop().unwrap();
                            let (lo, hi) = (orient(c.min), orient(c.max));
                            c.min = lo.min(hi);
                            c.max = lo.max(hi);
                            if let Some(h) = &mut c.hull {
                                let h = Arc::make_mut(h);
                                for p in h.vertices.iter_mut().chain(h.normals.iter_mut()) {
                                    *p = orient(*p);
                                }
                            }
                            input.push(c);
                        }
                    }
                }
                let merged = compile(&input).expect("跨格拼坡应当合并").colliders;
                input.reverse();
                assert_eq!(compile(&input).unwrap().colliders, merged);
                if !thin {
                    assert_eq!(merged.len(), 1);
                }
                for i in -1..21 {
                    for j in -1..21 {
                        for y in [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5] {
                            let p = DVec3::new((i as f64 + 0.25) / 4., y, (j as f64 + 0.5) / 4.);
                            let expected = y.abs() < 2.
                                && p.x >= 0.
                                && p.z >= 0.
                                && p.x + p.z <= 5.
                                && (!thin || p.x.floor() + p.z.floor() >= 3.)
                                && !(p.x.floor() == 2. && missing == Some(p.z.floor() as i32));
                            let count = merged
                                .iter()
                                .filter(|c| contains(c, orient(p) * CELL))
                                .count();
                            assert_eq!(
                                count,
                                usize::from(expected),
                                "{w} {u} {v} {thin} {missing:?} {p}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn equal_area_cannot_pay_for_a_hole_with_a_duplicate_piece() {
    let a = Section {
        lo: [0, 0],
        hi: [1, 1],
        cut: [0, 0],
    };
    let b = Section {
        lo: [2, 0],
        hi: [3, 1],
        ..a
    };
    assert!(convex_section(&[a, a, b]).is_none());
}

#[test]
fn interval_keys_split_and_join_without_wrapping_at_both_signed_extremes() {
    for w in 0..3 {
        let axis = Axis::new(w);
        let mut lo = [-1, i32::MIN, -32];
        let mut hi = [0, i32::MAX, 31];
        lo[w] = i32::MIN;
        hi[w] = i32::MAX;
        let full = CellBox { lo, hi };
        assert_eq!(CellBox::from(&full.collider()), full);
        let mut middle = full;
        middle.lo[w] = -32;
        middle.hi[w] = 31;
        let mut index = BoxRuns::default();
        let mut edits = Vec::new();
        index.apply(w, full, 1, &mut edits);
        index.apply(w, middle, -1, &mut edits);
        let left = index.axes[w].predecessor(&middle.key(axis)).unwrap();
        let right = index.axes[w].successor(&middle.key(axis)).unwrap();
        assert_eq!(*left.1, -33);
        assert_eq!(middle.neighbor(axis, right.0, *right.1).unwrap().lo[w], 32);
        index.apply(w, middle, 1, &mut edits);
        assert_eq!(index.axes[w].summary(), Some(&1));
        assert_eq!(index.axes[w].get(&full.key(axis)), Some(&i32::MAX));
        assert_eq!(edits.last().unwrap().shape, full);
        index.apply(w, full, -1, &mut edits);
        assert!(index.axes[w].root().is_none());
    }
}

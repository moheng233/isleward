use super::*;
use std::{cell::Cell, collections::BTreeMap};

thread_local! {
    static JOINS: Cell<usize> = const { Cell::new(0) };
}

struct Value(usize);

#[derive(Debug, PartialEq)]
struct Aggregate {
    weight: usize,
    order: u64,
}

fn put<const N: usize>(tree: &mut Pages<N, Value, Aggregate>, key: [u8; N], weight: usize) {
    tree.insert(
        key,
        Value(weight),
        Aggregate {
            weight,
            order: weight as u64,
        },
    );
}

impl Summary for Aggregate {
    fn join(left: &Self, right: &Self) -> Self {
        JOINS.update(|n| n + 1);
        Self {
            weight: left.weight + right.weight,
            order: left
                .order
                .rotate_left(3)
                .wrapping_add(right.order.rotate_left(21)),
        }
    }

    fn weight(&self) -> usize {
        self.weight
    }
}

type Directory = Pages<2, Value, Aggregate>;

#[test]
fn strict_neighbors_cross_compressed_prefixes_and_zero_weight_pages() {
    use std::ops::Bound::{Excluded, Unbounded};

    let keys = [0, 1, 31, 32, 68, 128, 130, 253];
    for mask in 0u16..256 {
        let mut tree = Pages::<1, Value, Aggregate>::default();
        let mut reference = BTreeMap::new();
        for (i, k) in keys.into_iter().enumerate() {
            if mask & (1 << i) != 0 {
                put(&mut tree, [k], i);
                reference.insert([k], i);
            }
        }
        for k in 0..=u8::MAX {
            let key = [k];
            assert_eq!(
                tree.predecessor(&key).map(|(k, v)| (k, &v.0)),
                reference.range(..key).next_back()
            );
            assert_eq!(
                tree.successor(&key).map(|(k, v)| (k, &v.0)),
                reference.range((Excluded(key), Unbounded)).next()
            );
        }
    }
}

#[test]
fn variable_page_weights_shift_ranks_without_rewriting_remote_values() {
    let mut tree = Directory::default();
    assert!(tree.select(0).is_none());
    assert!(tree.rank(&[1, 2]).is_none());
    put(&mut tree, [255, 255], 2);
    put(&mut tree, [0, 1], 3);
    put(&mut tree, [128, 0], 0);
    let saved = tree.clone();
    let far = saved.get(&[255, 255]).unwrap();
    put(&mut tree, [1, 2], 9);
    assert_eq!(saved.rank(&[255, 255]), Some(3));
    assert_eq!(tree.rank(&[255, 255]), Some(12));
    assert_eq!(tree.rank(&[128, 0]), Some(12));
    assert_eq!(tree.rank(&[128, 1]), None);
    let (key, value, offset) = tree.select(12).unwrap();
    assert_eq!((*key, offset), ([255, 255], 0));
    assert!(std::ptr::eq(value, far));
    assert_eq!(tree.select(13).unwrap().2, 1);
    assert!(tree.select(14).is_none());
    assert!(tree.select(usize::MAX).is_none());
    assert_eq!(saved.select(4).unwrap().2, 1);
    assert!(saved.select(5).is_none());
}

#[test]
fn full_length_order_key_retains_every_split_bit() {
    let mut tree = Pages::<49, Value, Aggregate>::default();
    put(&mut tree, [0; 49], 0);
    for bit in 0..392 {
        let mut key = [0; 49];
        key[bit / 8] = 128 >> (bit % 8);
        put(&mut tree, key, bit + 1);
    }
    let saved = tree.clone();
    JOINS.set(0);
    put(&mut tree, [0; 49], 1);
    assert_eq!(JOINS.get(), 392);
    assert!(tree.remove(&[0; 49]));
    assert!(tree.get(&[0; 49]).is_none());
    assert_eq!(saved.get(&[0; 49]).unwrap().0, 0);
    assert!(tree.iter().map(|(_, v)| v.0).eq((1..=392).rev()));
    assert_eq!(
        tree.summary().unwrap().weight,
        saved.summary().unwrap().weight
    );
}

#[test]
fn paired_cursors_prune_disjoint_subtrees_from_two_snapshots() {
    struct Interval {
        lo: u16,
        hi: u16,
        count: usize,
    }
    impl Interval {
        fn leaf(value: &u16) -> Self {
            Self {
                lo: *value,
                hi: *value,
                count: 1,
            }
        }
    }
    impl Summary for Interval {
        fn join(a: &Self, b: &Self) -> Self {
            Self {
                lo: a.lo.min(b.lo),
                hi: a.hi.max(b.hi),
                count: a.count + b.count,
            }
        }
        fn weight(&self) -> usize {
            self.count
        }
    }
    type At<'a> = Cursor<'a, 2, u16, Interval>;
    fn visit(a: At<'_>, b: At<'_>, output: &mut Vec<(u16, u16)>, nodes: &mut usize) {
        *nodes += 1;
        if a.summary().hi < b.summary().lo || b.summary().hi < a.summary().lo {
            return;
        }
        match (a.node(), b.node()) {
            (Node::Leaf(x, v), Node::Leaf(y, w)) => {
                assert_eq!(v, w);
                output.push((u16::from_be_bytes(*x), u16::from_be_bytes(*y)));
            }
            (Node::Branch(left, right), _) => {
                visit(left, b, output, nodes);
                visit(right, b, output, nodes);
            }
            (_, Node::Branch(left, right)) => {
                visit(a, left, output, nodes);
                visit(a, right, output, nodes);
            }
        }
    }
    let mut pages = Pages::<2, u16, Interval>::default();
    for i in 0u16..1024 {
        pages.insert(i.to_be_bytes(), i, Interval::leaf(&i));
    }
    let old = pages.clone();
    for i in 0u16..1024 {
        pages.insert(i.to_be_bytes(), i + 1022, Interval::leaf(&(i + 1022)));
    }
    let mut pairs = Vec::new();
    let mut nodes = 0;
    visit(
        old.root().unwrap(),
        pages.root().unwrap(),
        &mut pairs,
        &mut nodes,
    );
    assert_eq!(pairs, [(1022, 0), (1023, 1)]);
    assert!(nodes < 80);
}

#[test]
fn compression_handles_skipped_bits_and_leaf_replacement() {
    let mut tree = Directory::default();
    assert!(tree.summary().is_none());
    assert!(!tree.remove(&[0, 0]));
    let keys = [
        0x80ffu16, 0x8000, 0, 0xffff, 0x8080, 0x8081, 1, 0x8001, 0xff00,
    ];
    for (i, k) in keys.into_iter().enumerate() {
        put(&mut tree, k.to_be_bytes(), i);
    }
    let saved = tree.clone();
    for k in keys {
        put(&mut tree, k.to_be_bytes(), 17);
    }
    assert_eq!(tree.summary().unwrap().weight, keys.len() * 17);
    for (i, k) in keys.into_iter().enumerate() {
        let key = k.to_be_bytes();
        assert_eq!(saved.get(&key).unwrap().0, i);
        assert!(tree.remove(&key));
        assert!(tree.get(&key).is_none());
        assert!(!tree.remove(&key));
    }
    assert!(tree.summary().is_none());
    assert_eq!(tree.iter().count(), 0);
    assert_eq!(saved.iter().count(), keys.len());
}

#[test]
fn shared_edits_only_recompute_the_search_path() {
    let mut tree = Directory::default();
    for i in 0u16..8192 {
        put(&mut tree, (i * 2).to_be_bytes(), 1);
    }
    let saved = tree.clone();
    let far = saved.get(&[0, 0]).unwrap();
    let unchanged = |after: &Directory| {
        assert!(std::ptr::eq(far, after.get(&[0, 0]).unwrap()));
        assert_eq!(saved.summary().unwrap().weight, 8192);
    };
    JOINS.set(0);
    assert!(!tree.remove(&[63, 255]));
    assert!(Arc::ptr_eq(
        tree.root.as_ref().unwrap(),
        saved.root.as_ref().unwrap()
    ));
    assert_eq!(JOINS.get(), 0);
    put(&mut tree, [63, 255], 3);
    assert_eq!(JOINS.replace(0), 14);
    assert_eq!(tree.summary().unwrap().weight, 8195);
    unchanged(&tree);
    let with_tip = tree.clone();
    assert!(tree.remove(&[63, 255]));
    assert_eq!(JOINS.replace(0), 13);
    assert_eq!(tree.summary(), saved.summary());
    assert_eq!(with_tip.get(&[63, 255]).unwrap().0, 3);
    unchanged(&tree);
    put(&mut tree, [63, 254], 0);
    assert_eq!(JOINS.get(), 13);
    assert_eq!(tree.summary().unwrap().weight, 8191);
    unchanged(&tree);
}

#[test]
fn edits_match_ordered_map_and_reverse_cold_build() {
    let mut tree = Directory::default();
    let mut reference = BTreeMap::new();
    let mut state = 123u32;
    for round in 0..48 {
        for _ in 0..100 {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let k = ((state >> 16) as u16 & 0xd39b).to_be_bytes();
            if state & 7 < 3 {
                assert_eq!(tree.remove(&k), reference.remove(&k).is_some());
            } else {
                let weight = (state as usize >> 4) % 9;
                put(&mut tree, k, weight);
                reference.insert(k, weight);
            }
        }
        assert!(
            tree.iter().map(|(k, v)| (k, &v.0)).eq(reference.iter()),
            "round {round}"
        );
        let mut cold = Directory::default();
        for (&k, &v) in reference.iter().rev() {
            put(&mut cold, k, v);
        }
        assert_eq!(tree.summary(), cold.summary());
        let mut rank = 0;
        for (key, &weight) in &reference {
            assert_eq!(tree.rank(key), Some(rank));
            for offset in 0..weight {
                let (found, value, slot) = tree.select(rank + offset).unwrap();
                assert_eq!((found, value.0, slot), (key, weight, offset));
            }
            rank += weight;
        }
        assert!(tree.select(rank).is_none());
    }
}

#[test]
fn leaf_summary_is_independent_of_stored_value() {
    let mut pages = Pages::<1, _, usize>::default();
    pages.insert([0], "abc", 2);
    pages.insert([1], "d", 5);
    let old = pages.clone();
    pages.insert([0], "abc", 3);
    assert_eq!(old.rank(&[1]), Some(2));
    assert_eq!(pages.rank(&[1]), Some(3));
    assert_eq!(pages.summary(), Some(&8));
    assert_eq!(old.summary(), Some(&7));
    assert!(std::ptr::eq(
        old.get(&[1]).unwrap(),
        pages.get(&[1]).unwrap()
    ));
}

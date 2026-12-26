use super::Aabb;
use crate::CELL;
use glam::DVec3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Leaf(usize);

#[derive(Clone, Copy)]
enum Kind<K> {
    Leaf(K),
    Branch([usize; 2]),
}

#[derive(Clone, Copy)]
struct Node<K> {
    parent: Option<usize>,
    bounds: Aabb,
    mask: u8,
    oversized: u8,
    height: u32,
    kind: Kind<K>,
}

#[derive(Clone)]
pub struct DynamicTree<K> {
    root: Option<usize>,
    nodes: Vec<Node<K>>,
    free: Vec<usize>,
}

impl<K> Default for DynamicTree<K> {
    fn default() -> Self {
        Self {
            root: None,
            nodes: Vec::new(),
            free: Vec::new(),
        }
    }
}

impl<K: Copy> DynamicTree<K> {
    pub(super) fn translate(&mut self, delta: DVec3) {
        for node in &mut self.nodes {
            node.bounds.min += delta;
            node.bounds.max += delta;
        }
    }

    fn allocate(&mut self, node: Node<K>) -> usize {
        if let Some(i) = self.free.pop() {
            self.nodes[i] = node;
            return i;
        }
        self.nodes.push(node);
        self.nodes.len() - 1
    }

    pub fn insert(&mut self, bounds: Aabb, key: K, mask: u8) -> Leaf {
        let bounds = bounds.expanded(CELL);
        let leaf = self.allocate(Node {
            parent: None,
            bounds,
            mask,
            oversized: 0,
            height: 0,
            kind: Kind::Leaf(key),
        });
        let Some(mut sibling) = self.root else {
            self.root = Some(leaf);
            return Leaf(leaf);
        };
        while let Kind::Branch([a, b]) = self.nodes[sibling].kind {
            let cost = |i: usize| {
                let n = &self.nodes[i];
                (n.bounds.union(bounds).area() - n.bounds.area(), n.height)
            };
            sibling = if cost(a) <= cost(b) { a } else { b };
        }
        let parent = self.nodes[sibling].parent;
        let join = self.allocate(Node {
            parent,
            bounds,
            mask,
            oversized: 0,
            height: 1,
            kind: Kind::Branch([sibling, leaf]),
        });
        self.replace(parent, sibling, join);
        self.nodes[leaf].parent = Some(join);
        self.nodes[sibling].parent = Some(join);
        self.refit(Some(join));
        Leaf(leaf)
    }

    pub fn remove(&mut self, Leaf(i): Leaf) {
        debug_assert!(matches!(self.nodes[i].kind, Kind::Leaf(_)));
        self.free.push(i);
        let Some(parent) = self.nodes[i].parent else {
            self.root = None;
            return;
        };
        let [a, b] = self.children(parent);
        let sibling = if i == a { b } else { a };
        let grand = self.nodes[parent].parent;
        self.replace(grand, parent, sibling);
        self.nodes[sibling].parent = grand;
        self.free.push(parent);
        self.refit(grand);
    }

    pub fn update(&mut self, leaf: &mut Leaf, bounds: Aabb, key: K, mask: u8) -> bool {
        self.refresh(leaf, bounds, key, mask, 1)
    }

    pub(super) fn update_sweep(&mut self, leaf: &mut Leaf, bounds: Aabb, key: K, mask: u8) -> bool {
        // 瞬时、短余程、瞬时可能夹在两次整段扫掠之间，不能因此来回重插。
        self.refresh(leaf, bounds, key, mask, 4)
    }

    fn refresh(
        &mut self,
        leaf: &mut Leaf,
        bounds: Aabb,
        key: K,
        mask: u8,
        shrink_after: u8,
    ) -> bool {
        let node = &mut self.nodes[leaf.0];
        let required = bounds.max - bounds.min + 2. * CELL;
        let slack = (required * 0.5).max(DVec3::splat(4. * CELL));
        let size = node.bounds.max - node.bounds.min;
        node.oversized = if size.cmpgt(required + slack).any() {
            node.oversized + 1
        } else {
            0
        };
        if !node.bounds.contains(bounds) || node.oversized >= shrink_after {
            self.remove(*leaf);
            *leaf = self.insert(bounds, key, mask);
            return true;
        }
        node.kind = Kind::Leaf(key);
        if node.mask != mask {
            node.mask = mask;
            let parent = node.parent;
            self.refit(parent);
        }
        false
    }

    fn children(&self, i: usize) -> [usize; 2] {
        let Kind::Branch(children) = self.nodes[i].kind else {
            unreachable!()
        };
        children
    }

    fn replace(&mut self, parent: Option<usize>, old: usize, new: usize) {
        if let Some(p) = parent {
            let mut children = self.children(p);
            children[usize::from(children[1] == old)] = new;
            self.nodes[p].kind = Kind::Branch(children);
        } else {
            self.root = Some(new);
        }
    }

    fn merge(&mut self, i: usize, a: usize, b: usize) {
        let (left, right) = (self.nodes[a], self.nodes[b]);
        let n = &mut self.nodes[i];
        n.bounds = left.bounds.union(right.bounds);
        n.height = 1 + left.height.max(right.height);
        n.mask = left.mask | right.mask;
        n.kind = Kind::Branch([a, b]);
    }

    fn refit(&mut self, mut at: Option<usize>) {
        while let Some(i) = at {
            at = self.nodes[i].parent;
            let [mut a, mut b] = self.children(i);
            if self.nodes[a].height > self.nodes[b].height {
                std::mem::swap(&mut a, &mut b);
            }
            if self.nodes[b].height <= self.nodes[a].height + 1 {
                self.merge(i, a, b);
                continue;
            }
            // 提升较高分支；同高时让与 a 合并代价较小的一支留在下层。
            let [mut c, mut d] = self.children(b);
            let cost = |j: usize| {
                let n = &self.nodes[j];
                (n.height, n.bounds.union(self.nodes[a].bounds).area())
            };
            if cost(c) > cost(d) {
                std::mem::swap(&mut c, &mut d);
            }
            self.replace(at, i, b);
            self.nodes[b].parent = at;
            self.nodes[i].parent = Some(b);
            self.nodes[c].parent = Some(i);
            self.merge(i, a, c);
            self.merge(b, i, d);
        }
    }

    pub fn any(&self, bounds: Aabb, mask: u8, visit: impl FnMut(K) -> bool) -> bool {
        self.query(mask, |a| a.intersects(bounds), visit)
    }

    pub fn query(
        &self,
        mask: u8,
        intersects: impl Fn(Aabb) -> bool,
        mut visit: impl FnMut(K) -> bool,
    ) -> bool {
        self.root
            .is_some_and(|i| self.search(i, mask, &intersects, &mut visit))
    }

    fn search(
        &self,
        i: usize,
        mask: u8,
        intersects: &impl Fn(Aabb) -> bool,
        visit: &mut impl FnMut(K) -> bool,
    ) -> bool {
        let n = &self.nodes[i];
        if n.mask & mask == 0 || !intersects(n.bounds) {
            return false;
        }
        match n.kind {
            Kind::Leaf(key) => visit(key),
            Kind::Branch([a, b]) => {
                self.search(a, mask, intersects, visit) || self.search(b, mask, intersects, visit)
            }
        }
    }

    pub(super) fn pairs(&self, moving: u8, visit: &mut impl FnMut(K, K)) -> usize {
        self.root
            .map_or(0, |root| self.descend(root, moving, visit))
    }

    fn descend(&self, i: usize, moving: u8, visit: &mut impl FnMut(K, K)) -> usize {
        let n = &self.nodes[i];
        if n.mask & moving == 0 {
            return 0;
        }
        let Kind::Branch([a, b]) = n.kind else {
            return 0;
        };
        self.descend(a, moving, visit)
            + self.descend(b, moving, visit)
            + self.cross(a, b, moving, visit)
    }

    fn cross(&self, a: usize, b: usize, moving: u8, visit: &mut impl FnMut(K, K)) -> usize {
        let (left, right) = (&self.nodes[a], &self.nodes[b]);
        if (left.mask | right.mask) & moving == 0 {
            return 0;
        }
        if !left.bounds.intersects(right.bounds) {
            return 1;
        }
        if let (Kind::Leaf(x), Kind::Leaf(y)) = (left.kind, right.kind) {
            visit(x, y);
            return 1;
        }
        let (branch, other) = if left.height >= right.height {
            (a, b)
        } else {
            (b, a)
        };
        let [x, y] = self.children(branch);
        1 + self.cross(x, other, moving, visit) + self.cross(y, other, moving, visit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn verify(tree: &DynamicTree<usize>, i: usize, parent: Option<usize>) -> usize {
        let n = tree.nodes[i];
        assert_eq!(n.parent, parent);
        let Kind::Branch([a, b]) = n.kind else {
            assert_eq!(n.height, 0);
            return 1;
        };
        let (x, y) = (tree.nodes[a], tree.nodes[b]);
        assert_eq!(n.mask, x.mask | y.mask);
        assert_eq!(n.bounds, x.bounds.union(y.bounds));
        assert_eq!(n.height, x.height.max(y.height) + 1);
        assert!(x.height.abs_diff(y.height) <= 1);
        verify(tree, a, Some(i)) + verify(tree, b, Some(i))
    }

    #[test]
    fn committed_geometry_tightens_on_a_single_edit_without_chasing_small_changes() {
        let mut tree = DynamicTree::default();
        let bounds = |end: f64| Aabb {
            min: DVec3::ZERO,
            max: DVec3::ONE.with_x(end),
        };
        let mut leaf = tree.insert(bounds(500.), 1, 1);
        tree.insert(bounds(2.), 2, 1);
        assert!(tree.update(&mut leaf, bounds(1.), 1, 1));
        let far = Aabb {
            min: DVec3::splat(0.5).with_x(40.),
            max: DVec3::ONE.with_x(41.),
        };
        assert!(!tree.any(far, 1, |_| true));
        for _ in 0..8 {
            assert!(!tree.update(&mut leaf, bounds(0.8), 1, 1));
            assert!(!tree.update(&mut leaf, bounds(1.), 1, 1));
        }
        assert_eq!(verify(&tree, tree.root.unwrap(), None), 2);
    }

    #[test]
    fn rotations_refit_parents_and_recycle_nodes_under_ordered_churn() {
        let mut tree = DynamicTree::default();
        let bounds = |x: usize| {
            let min = DVec3::X * (x as f64 * 5.);
            Aabb {
                min,
                max: min + DVec3::ONE,
            }
        };
        let mut handles: Vec<_> = (0..2048).map(|i| tree.insert(bounds(i), i, 1)).collect();
        assert_eq!(verify(&tree, tree.root.unwrap(), None), 2048);
        for (i, leaf) in handles.iter_mut().enumerate().step_by(2) {
            assert!(tree.update(leaf, bounds(i + 2048), i, 2));
            assert!(!tree.any(bounds(i), u8::MAX, |_| true));
            assert!(tree.any(bounds(i + 2048), 2, |j| j == i));
        }
        assert_eq!(verify(&tree, tree.root.unwrap(), None), 2048);
        assert_eq!(tree.nodes.len(), 4095);
        for (i, leaf) in handles.into_iter().enumerate() {
            tree.remove(leaf);
            if i % 37 == 0 {
                assert_eq!(verify(&tree, tree.root.unwrap(), None), 2047 - i);
            }
        }
        assert_eq!(tree.root, None);
        assert_eq!(tree.free.len(), tree.nodes.len());
    }
}

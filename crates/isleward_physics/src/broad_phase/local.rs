use std::{
    collections::BTreeMap,
    sync::{Arc, OnceLock},
};

use super::{Aabb, Pair, Stats, bounds::Sweep};
use crate::{CELL, Collider};
use glam::IVec3;

const SMALL: usize = 4;

#[derive(Clone, Default)]
pub struct LocalTree {
    colliders: Arc<[Collider]>,
    root: Option<Arc<Node>>,
}

struct Node {
    bounds: Aabb,
    kind: Kind,
}

pub(crate) struct BlockTree(Arc<Node>);

enum Kind {
    Branch([Arc<Node>; 2]),
    Block {
        root: Arc<Node>,
        indices: Box<[usize]>,
    },
    Leaves(Box<[usize]>),
}

#[derive(Clone, Copy)]
struct Cursor<'a> {
    node: &'a Node,
    indices: Option<&'a [usize]>,
}

impl<'a> Cursor<'a> {
    fn at(node: &'a Node, parent: Option<&'a [usize]>) -> Self {
        if let Kind::Block { root, indices } = &node.kind {
            return Self {
                node: root,
                indices: Some(indices),
            };
        }
        Self {
            node,
            indices: parent,
        }
    }

    fn index(self, i: usize) -> usize {
        self.indices.map_or(i, |map| map[i])
    }

    fn visit(self, query: Aabb, shapes: &[Collider], f: &mut impl FnMut(usize) -> bool) -> bool {
        if !self.node.bounds.intersects(query) {
            return false;
        }
        match &self.node.kind {
            Kind::Branch(children) => children
                .iter()
                .any(|c| Self::at(c, self.indices).visit(query, shapes, f)),
            Kind::Leaves(indices) => indices.iter().any(|&j| {
                let i = self.index(j);
                query.intersects(Aabb::from(&shapes[i])) && f(i)
            }),
            Kind::Block { .. } => unreachable!(),
        }
    }
}

fn partition<T>(items: &mut [T], center: impl Fn(&T) -> glam::DVec3) -> (&mut [T], &mut [T]) {
    let bounds = items
        .iter()
        .map(|v| {
            let p = center(v);
            Aabb { min: p, max: p }
        })
        .reduce(Aabb::union)
        .unwrap();
    let span = bounds.max - bounds.min;
    let axis = if span.x >= span.y && span.x >= span.z {
        0
    } else if span.y >= span.z {
        1
    } else {
        2
    };
    let mid = items.len() / 2;
    items.select_nth_unstable_by(mid, |a, b| center(a)[axis].total_cmp(&center(b)[axis]));
    items.split_at_mut(mid)
}

impl Node {
    fn join(a: Arc<Self>, b: Arc<Self>) -> Arc<Self> {
        Arc::new(Self {
            bounds: a.bounds.union(b.bounds),
            kind: Kind::Branch([a, b]),
        })
    }

    fn directory(blocks: &mut [Arc<Self>]) -> Arc<Self> {
        if blocks.len() == 1 {
            return blocks[0].clone();
        }
        let (a, b) = partition(blocks, |n| n.bounds.center());
        Self::join(Self::directory(a), Self::directory(b))
    }

    fn build(bounds: impl Fn(usize) -> Aabb + Copy, indices: &mut [usize]) -> Arc<Self> {
        if indices.len() <= SMALL {
            let bounds = indices
                .iter()
                .copied()
                .map(bounds)
                .reduce(Aabb::union)
                .unwrap();
            return Arc::new(Self {
                bounds,
                kind: Kind::Leaves(indices.into()),
            });
        }
        let (a, b) = partition(indices, |&i| bounds(i).center());
        Self::join(Self::build(bounds, a), Self::build(bounds, b))
    }
}

fn block_of(c: &Collider) -> IVec3 {
    (c.min / (voxel::BLOCK_SIZE as f64 * CELL))
        .floor()
        .as_ivec3()
}

impl LocalTree {
    pub(crate) fn from_blocks<'a>(
        colliders: Arc<[Collider]>,
        cache: impl Fn(IVec3) -> &'a OnceLock<BlockTree>,
    ) -> Self {
        if colliders.is_empty() {
            return Self {
                colliders,
                root: None,
            };
        }
        // 全局叶序可因别的块增删而交错，只有块内相对次序随 BlockGeometry 一起复用。
        let mut groups = BTreeMap::<[i32; 3], Vec<usize>>::new();
        for (i, shape) in colliders.iter().enumerate() {
            groups
                .entry(block_of(shape).to_array())
                .or_default()
                .push(i);
        }
        let mut blocks: Vec<_> = groups
            .into_iter()
            .map(|(key, indices)| {
                let tree = cache(IVec3::from_array(key)).get_or_init(|| {
                    let mut relative: Vec<_> = (0..indices.len()).collect();
                    BlockTree(Node::build(
                        |i| (&colliders[indices[i]]).into(),
                        &mut relative,
                    ))
                });
                Arc::new(Node {
                    bounds: tree.0.bounds,
                    kind: Kind::Block {
                        root: tree.0.clone(),
                        indices: indices.into(),
                    },
                })
            })
            .collect();
        let root = Some(Node::directory(&mut blocks));
        Self { colliders, root }
    }

    pub fn new(colliders: Arc<[Collider]>) -> Self {
        if colliders.is_empty() {
            return Self {
                colliders,
                root: None,
            };
        }
        let mut indices: Vec<_> = (0..colliders.len()).collect();
        let bounds = |i: usize| Aabb::from(&colliders[i]);
        let root = if indices.len() <= SMALL {
            Node::build(bounds, &mut indices)
        } else {
            let block = |i: &usize| block_of(&colliders[*i]).to_array();
            indices.sort_unstable_by_key(block);
            let mut blocks: Vec<_> = indices
                .chunk_by_mut(|a, b| block(a) == block(b))
                .map(|group| Node::build(bounds, group))
                .collect();
            Node::directory(&mut blocks)
        };
        Self {
            colliders,
            root: Some(root),
        }
    }

    pub(crate) fn with_parts(&self, mut parts: impl Iterator<Item = Collider>) -> Self {
        let Some(first) = parts.next() else {
            return self.clone();
        };
        let mut shapes = self.colliders.to_vec();
        shapes.push(first);
        shapes.extend(parts);
        let mut indices: Vec<_> = (self.colliders.len()..shapes.len()).collect();
        let parts = Node::build(|i| Aabb::from(&shapes[i]), &mut indices);
        let root = match &self.root {
            Some(voxels) => Node::join(voxels.clone(), parts),
            None => parts,
        };
        Self {
            colliders: shapes.into(),
            root: Some(root),
        }
    }

    pub fn colliders(&self) -> &Arc<[Collider]> {
        &self.colliders
    }

    pub fn bounds(&self) -> Option<Aabb> {
        self.root.as_ref().map(|r| r.bounds)
    }

    pub fn any(&self, query: Aabb, mut visit: impl FnMut(usize) -> bool) -> bool {
        self.root
            .as_ref()
            .is_some_and(|r| Cursor::at(r, None).visit(query, &self.colliders, &mut visit))
    }

    pub(crate) fn ordered(&self, query: Aabb, start: usize, result: &mut Vec<usize>) {
        result.clear();
        self.any(query, |i| {
            if i >= start {
                result.push(i);
            }
            false
        });
        result.sort_unstable_by(|a, b| b.cmp(a));
    }
}

pub(super) struct Traversal<'a> {
    pub trees: [&'a LocalTree; 2],
    pub sweeps: [&'a Sweep; 2],
    pub bodies: (usize, usize),
    pub stats: &'a mut Stats,
    pub output: &'a mut Vec<Pair>,
}

impl Traversal<'_> {
    pub fn run(&mut self) {
        let [a, b] = self
            .trees
            .map(|t| Cursor::at(t.root.as_deref().unwrap(), None));
        self.cross(a, b);
    }

    fn cross(&mut self, a: Cursor, b: Cursor) {
        match (&a.node.kind, &b.node.kind) {
            (Kind::Leaves(left), Kind::Leaves(right)) => {
                let [ta, tb] = self.trees;
                for &i in left {
                    let ca = a.index(i);
                    let first = self.sweeps[0].leaf((&ta.colliders[ca]).into());
                    for &j in right {
                        let cb = b.index(j);
                        self.stats.leaf_tests += 1;
                        let second = self.sweeps[1].leaf((&tb.colliders[cb]).into());
                        if first.intersects(second) {
                            let (a, b) = self.bodies;
                            self.output.push(Pair { a, b, ca, cb });
                        }
                    }
                }
            }
            (Kind::Branch(children), Kind::Leaves(_)) => self.open(children, a.indices, b, 0),
            (Kind::Branch(children), _) if a.node.bounds.area() >= b.node.bounds.area() => {
                self.open(children, a.indices, b, 0)
            }
            (_, Kind::Branch(children)) => self.open(children, b.indices, a, 1),
            _ => unreachable!(),
        }
    }

    fn open(
        &mut self,
        children: &[Arc<Node>; 2],
        indices: Option<&[usize]>,
        other: Cursor,
        side: usize,
    ) {
        let fixed = self.sweeps[1 - side].node(other.node.bounds);
        for n in children {
            self.stats.local_node_tests += 1;
            if !self.sweeps[side].node(n.bounds).intersects(fixed) {
                continue;
            }
            let n = Cursor::at(n, indices);
            if side == 0 {
                self.cross(n, other);
            } else {
                self.cross(other, n);
            }
        }
    }
}

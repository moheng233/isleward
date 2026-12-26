use std::{
    collections::BTreeMap,
    sync::{Arc, OnceLock},
};

use super::{
    Aabb, Pair, Stats,
    bounds::{Sweep, Window},
};
use crate::{CELL, Collider, geometry::surface};
use glam::IVec3;

const SMALL: usize = 4;

#[derive(Clone, Default)]
pub struct LocalTree {
    colliders: Arc<[Collider]>,
    root: Option<Arc<Node>>,
    surface: Option<Arc<SurfaceView>>,
    remap: Option<Arc<[usize]>>,
}

#[derive(Default)]
struct SurfaceView {
    voxels: Option<LocalTree>,
    tree: OnceLock<Option<LocalTree>>,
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

    fn visit(self, query: Aabb, tree: &LocalTree, f: &mut impl FnMut(usize) -> bool) -> bool {
        if !self.node.bounds.intersects(query) {
            return false;
        }
        match &self.node.kind {
            Kind::Branch(children) => children
                .iter()
                .any(|c| Self::at(c, self.indices).visit(query, tree, f)),
            Kind::Leaves(indices) => indices.iter().any(|&j| {
                let i = tree.slot(self.index(j));
                i != usize::MAX && query.intersects(Aabb::from(&tree.colliders[i])) && f(i)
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
    fn raw(colliders: Arc<[Collider]>, root: Arc<Node>) -> Self {
        Self {
            surface: (colliders.len() > 1).then(Arc::default),
            colliders,
            root: Some(root),
            remap: None,
        }
    }

    fn slot(&self, i: usize) -> usize {
        self.remap.as_ref().map_or(i, |map| map[i])
    }

    fn patched(&self, colliders: Arc<[Collider]>, mut patch: surface::LeafPatch) -> Self {
        // 原树仅保留范围未变的叶。合并后的形状可能越过原节点边界，必须独立入树。
        let start = patch.retained.len();
        patch.retained.append(&mut patch.added);
        let mut indices: Vec<_> = (start..patch.retained.len()).collect();
        let branch = Node::build(|i| (&colliders[patch.retained[i]]).into(), &mut indices);
        Self {
            colliders,
            root: Some(Node::join(self.root.clone().unwrap(), branch)),
            remap: Some(patch.retained.into()),
            surface: None,
        }
    }

    pub(crate) fn surface(&self) -> &Self {
        let Some(cache) = &self.surface else {
            return self;
        };
        cache
            .tree
            .get_or_init(|| {
                if let Some(voxels) = &cache.voxels {
                    let view = voxels.surface();
                    let parts = &self.colliders[voxels.colliders.len()..];
                    let merged = surface::compile(parts);
                    if std::ptr::eq(view, voxels) && merged.is_none() {
                        return None;
                    }
                    let shapes = merged.as_ref().map_or(parts, |s| &s.colliders);
                    return Some(view.attach(shapes.iter().cloned()));
                }
                let surface = surface::compile(&self.colliders)?;
                Some(match surface.patch {
                    Some(patch) => self.patched(surface.colliders, patch),
                    None => Self::new(surface.colliders),
                })
            })
            .as_ref()
            .unwrap_or(self)
    }

    pub(crate) fn from_blocks<'a>(
        colliders: Arc<[Collider]>,
        cache: impl Fn(IVec3) -> &'a OnceLock<BlockTree>,
    ) -> Self {
        if colliders.is_empty() {
            return Self {
                colliders,
                ..Self::default()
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
        Self::raw(colliders, Node::directory(&mut blocks))
    }

    pub fn new(colliders: Arc<[Collider]>) -> Self {
        if colliders.is_empty() {
            return Self {
                colliders,
                ..Self::default()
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
        Self::raw(colliders, root)
    }

    pub(crate) fn with_parts(&self, mut parts: impl Iterator<Item = Collider>) -> Self {
        let Some(first) = parts.next() else {
            return self.clone();
        };
        let mut tree = self.attach(std::iter::once(first).chain(parts));
        tree.surface = (self.surface.is_some() || tree.colliders.len() > self.colliders.len() + 1)
            .then(|| {
                Arc::new(SurfaceView {
                    voxels: self.root.as_ref().map(|_| self.clone()),
                    tree: OnceLock::new(),
                })
            });
        tree
    }

    fn attach(&self, parts: impl Iterator<Item = Collider>) -> Self {
        let mut shapes = self.colliders.to_vec();
        shapes.extend(parts);
        let start = self
            .remap
            .as_ref()
            .map_or(self.colliders.len(), |m| m.len());
        let mut indices: Vec<_> = (start..start + shapes.len() - self.colliders.len()).collect();
        let parts = Node::build(
            |i| Aabb::from(&shapes[i - start + self.colliders.len()]),
            &mut indices,
        );
        let remap = self.remap.as_ref().map(|m| {
            m.iter()
                .copied()
                .chain(self.colliders.len()..shapes.len())
                .collect()
        });
        let root = match &self.root {
            Some(voxels) => Node::join(voxels.clone(), parts),
            None => parts,
        };
        Self {
            colliders: shapes.into(),
            root: Some(root),
            remap,
            surface: None,
        }
    }

    pub fn colliders(&self) -> &Arc<[Collider]> {
        &self.colliders
    }

    pub fn bounds(&self) -> Option<Aabb> {
        self.root.as_ref().map(|r| r.bounds)
    }

    pub fn debug_colliders(
        &self,
        raw_parts_start: usize,
    ) -> impl Iterator<Item = (&Collider, bool)> {
        let tree = self.surface();
        let parts_start = if std::ptr::eq(self, tree) {
            raw_parts_start
        } else if let Some(voxels) = self.surface.as_ref().and_then(|view| view.voxels.as_ref()) {
            voxels.surface().colliders.len()
        } else {
            usize::MAX
        };
        // 稀疏换版只重映射旧树叶；当前碰撞体目录本身已紧凑化。
        tree.colliders
            .iter()
            .enumerate()
            .map(move |(i, c)| (c, i >= parts_start))
    }

    pub fn any(&self, query: Aabb, mut visit: impl FnMut(usize) -> bool) -> bool {
        self.root
            .as_ref()
            .is_some_and(|r| Cursor::at(r, None).visit(query, self, &mut visit))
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
    pub fn run(&mut self, window: Window) {
        let [a, b] = self
            .trees
            .map(|t| Cursor::at(t.root.as_deref().unwrap(), None));
        self.cross(a, b, window);
    }

    fn cross(&mut self, a: Cursor, b: Cursor, window: Window) {
        match (&a.node.kind, &b.node.kind) {
            (Kind::Leaves(left), Kind::Leaves(right)) => {
                let [ta, tb] = self.trees;
                for &i in left {
                    let ca = ta.slot(a.index(i));
                    if ca == usize::MAX {
                        continue;
                    }
                    let x = (&ta.colliders[ca]).into();
                    let first = self.sweeps[0].leaf(x);
                    for &j in right {
                        let cb = tb.slot(b.index(j));
                        if cb == usize::MAX {
                            continue;
                        }
                        self.stats.leaf_tests += 1;
                        let y = (&tb.colliders[cb]).into();
                        let second = self.sweeps[1].leaf(y);
                        if !first.intersects(second) {
                            continue;
                        }
                        if window
                            .intersect(self.sweeps, [x, y], [first, second])
                            .is_none()
                        {
                            self.stats.pruned_leaves += 1;
                            continue;
                        }
                        let (a, b) = self.bodies;
                        self.output.push(Pair { a, b, ca, cb });
                    }
                }
            }
            (Kind::Branch(children), Kind::Leaves(_)) => {
                self.open(children, a.indices, b, 0, window)
            }
            (Kind::Branch(children), _) if a.node.bounds.area() >= b.node.bounds.area() => {
                self.open(children, a.indices, b, 0, window)
            }
            (_, Kind::Branch(children)) => self.open(children, b.indices, a, 1, window),
            _ => unreachable!(),
        }
    }

    fn open(
        &mut self,
        children: &[Arc<Node>; 2],
        indices: Option<&[usize]>,
        other: Cursor,
        side: usize,
        window: Window,
    ) {
        let fixed = self.sweeps[1 - side].node(other.node.bounds);
        for n in children {
            self.stats.local_node_tests += 1;
            let swept = self.sweeps[side].node(n.bounds);
            if !swept.intersects(fixed) {
                continue;
            }
            let Some(child) = window.intersect(
                [self.sweeps[side], self.sweeps[1 - side]],
                [n.bounds, other.node.bounds],
                [swept, fixed],
            ) else {
                self.stats.pruned_nodes += 1;
                continue;
            };
            let n = Cursor::at(n, indices);
            if side == 0 {
                self.cross(n, other, child);
            } else {
                self.cross(other, n, child);
            }
        }
    }
}

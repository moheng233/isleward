use std::sync::{Arc, OnceLock};

use super::{
    Aabb, Pair, Stats,
    bounds::{Sweep, Window},
};
use crate::{
    CELL, Collider, Pose,
    geometry::{
        BlockCursor, BlockGeometry, Blocks, Columns,
        boundary::{Membership, Merged, Raw, Sources, View},
        storage, surface,
    },
};
use glam::IVec3;

const SMALL: usize = 4;

#[derive(Clone, Default)]
pub struct LocalTree {
    colliders: Leaves,
    root: Option<Arc<Node>>,
    surface: Option<Arc<SurfaceView>>,
    remap: Option<Arc<[usize]>>,
    checked: OnceLock<surface::Checked>,
    pub(crate) sources: Option<Arc<Sources>>,
}

#[derive(Clone)]
enum Leaves {
    Flat(Arc<[Collider]>),
    Shared(Arc<Shared>),
}

struct Shared {
    len: usize,
    layout: Layout,
    export: OnceLock<Arc<[Collider]>>,
}

enum Layout {
    Columns(Columns),
    Cover { hulls: Columns, boxes: Columns },
    Joined { base: Leaves, parts: Arc<LocalTree> },
}

impl Default for Leaves {
    fn default() -> Self {
        Self::Flat(Arc::default())
    }
}

impl Leaves {
    fn shared(len: usize, layout: Layout) -> Self {
        Self::Shared(Arc::new(Shared {
            len,
            layout,
            export: OnceLock::new(),
        }))
    }

    fn len(&self) -> usize {
        match self {
            Self::Flat(flat) => flat.len(),
            Self::Shared(shared) => shared.len,
        }
    }

    fn attached_parts(&self) -> Option<&Arc<LocalTree>> {
        let Self::Shared(shared) = self else {
            return None;
        };
        match &shared.layout {
            Layout::Joined { parts, .. } => Some(parts),
            _ => None,
        }
    }

    fn iter(&self) -> impl ExactSizeIterator<Item = &Collider> {
        (0..self.len()).map(|i| &self[i])
    }
}

impl std::ops::Index<usize> for Leaves {
    type Output = Collider;

    fn index(&self, i: usize) -> &Collider {
        match self {
            Self::Flat(flat) => &flat[i],
            Self::Shared(shared) => match &shared.layout {
                Layout::Columns(columns) => columns.select(i).unwrap().0,
                Layout::Cover { hulls, boxes } => match i.checked_sub(hulls.len()) {
                    Some(j) => boxes.select(j).unwrap().0,
                    None => hulls.select(i).unwrap().0,
                },
                Layout::Joined { base, parts } => match i.checked_sub(base.len()) {
                    Some(j) => parts.raw(Raw(j)),
                    None => &base[i],
                },
            },
        }
    }
}

impl std::fmt::Debug for LocalTree {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LocalTree")
            .field("leaves", &self.len())
            .field("bounds", &self.bounds())
            .field("version", &self.snapshot().map(|s| (s.motion, s.revision)))
            .finish()
    }
}

#[derive(Default)]
struct SurfaceView {
    voxels: Option<LocalTree>,
    tree: OnceLock<Option<Compiled>>,
    checked: OnceLock<surface::Checked>,
}

struct Compiled {
    tree: LocalTree,
    members: Option<surface::Members>,
}

struct Node {
    bounds: Aabb,
    kind: Kind,
}

pub(crate) struct BlockTree(Option<Arc<Node>>);

impl BlockTree {
    pub(crate) fn new(colliders: &[Collider]) -> Self {
        if colliders.len() == 1 {
            return Self(None);
        }
        let mut indices: Vec<_> = (0..colliders.len()).collect();
        Self(Some(Node::build(
            |i| Aabb::from(&colliders[i]),
            &mut indices,
        )))
    }

    pub(crate) fn bounds(&self, colliders: &[Collider]) -> Aabb {
        self.0
            .as_ref()
            .map_or_else(|| (&colliders[0]).into(), |node| node.bounds)
    }

    pub(crate) fn at_cell(
        &self,
        colliders: &[Collider],
        center: glam::DVec3,
        matches: impl Fn(&Collider) -> bool,
    ) -> bool {
        fn visit(
            node: &Node,
            shapes: &[Collider],
            point: Aabb,
            f: &impl Fn(&Collider) -> bool,
        ) -> bool {
            #[cfg(test)]
            surface::scans::record(|s| s.hull_nodes += 1);
            if !node.bounds.intersects(point) {
                return false;
            }
            match &node.kind {
                Kind::Branch(children) => children.iter().any(|c| visit(c, shapes, point, f)),
                Kind::Leaves(indices) => indices
                    .iter()
                    .any(|&i| point.intersects((&shapes[i]).into()) && f(&shapes[i])),
                _ => unreachable!(),
            }
        }
        let point = Aabb {
            min: center,
            max: center,
        };
        match &self.0 {
            Some(node) => visit(node, colliders, point, &matches),
            None => {
                #[cfg(test)]
                surface::scans::record(|s| s.hull_nodes += 1);
                point.intersects((&colliders[0]).into()) && matches(&colliders[0])
            }
        }
    }
}

enum Kind {
    Branch([Arc<Node>; 2]),
    Parts {
        tree: Arc<LocalTree>,
        offset: usize,
    },
    Pages {
        blocks: Blocks,
        columns: Columns,
    },
    Cover {
        blocks: surface::CoverBlocks,
        order: Arc<Shared>,
    },
    #[cfg(test)]
    Block {
        root: Arc<Node>,
        indices: Box<[usize]>,
    },
    Leaves(Box<[usize]>),
}

#[derive(Clone, Copy)]
enum Origin<'a> {
    Direct,
    Parts(&'a LocalTree, usize),
    #[cfg(test)]
    Indices(&'a [usize]),
    Block(&'a Columns, &'a BlockGeometry),
    Cover(&'a Shared, &'a BlockGeometry),
}

#[derive(Clone, Copy)]
struct Address<'a>(Origin<'a>, usize);

impl Address<'_> {
    fn rank(self) -> usize {
        match self.0 {
            Origin::Direct => self.1,
            Origin::Parts(tree, offset) => tree.slot(self.1).saturating_add(offset),
            #[cfg(test)]
            Origin::Indices(map) => map[self.1],
            Origin::Block(columns, block) => columns.rank(block, self.1),
            Origin::Cover(order, block) => match &order.layout {
                Layout::Columns(columns) => columns.rank(block, self.1),
                Layout::Cover { hulls, .. } if block.colliders[self.1].hull.is_some() => {
                    hulls.rank(block, self.1)
                }
                Layout::Cover { hulls, boxes } => hulls.len() + boxes.rank(block, self.1),
                Layout::Joined { .. } => unreachable!(),
            },
        }
    }
}

#[derive(Clone, Copy)]
enum Cursor<'a> {
    Local(&'a Node, Origin<'a>),
    Pages(BlockCursor<'a>, &'a Columns),
    Cover(surface::CoverCursor<'a>, &'a Shared),
}

impl<'a> Cursor<'a> {
    fn at(node: &'a Node, parent: Origin<'a>) -> Self {
        match &node.kind {
            Kind::Pages { blocks, columns } => Self::page(blocks.root().unwrap(), columns),
            Kind::Cover { blocks, order } => Self::cover(blocks.root().unwrap(), order),
            Kind::Parts { tree, offset } => {
                Self::Local(tree.root.as_deref().unwrap(), Origin::Parts(tree, *offset))
            }
            #[cfg(test)]
            Kind::Block { root, indices } => Self::Local(root, Origin::Indices(indices)),
            _ => Self::Local(node, parent),
        }
    }

    fn page(page: BlockCursor<'a>, columns: &'a Columns) -> Self {
        if let storage::Node::Leaf(_, block) = page.node()
            && let Some(root) = &block.tree.get().unwrap().0
        {
            return Self::Local(root, Origin::Block(columns, block));
        }
        Self::Pages(page, columns)
    }

    fn cover(page: surface::CoverCursor<'a>, order: &'a Shared) -> Self {
        if let storage::Node::Leaf(_, block) = page.node()
            && let Some(root) = &block.tree.get().unwrap().0
        {
            return Self::Local(root, Origin::Cover(order, block));
        }
        Self::Cover(page, order)
    }

    fn bounds(self) -> Aabb {
        match self {
            Self::Local(node, _) => node.bounds,
            Self::Pages(page, _) => page.summary().bounds,
            Self::Cover(page, _) => page.summary().bounds,
        }
    }

    fn children(self) -> Option<[Self; 2]> {
        match self {
            Self::Local(node, origin) => match &node.kind {
                Kind::Branch(children) => Some(children.each_ref().map(|n| Self::at(n, origin))),
                Kind::Leaves(_) => None,
                _ => unreachable!(),
            },
            Self::Pages(page, columns) => {
                let storage::Node::Branch(left, right) = page.node() else {
                    return None;
                };
                Some([left, right].map(|c| Self::page(c, columns)))
            }
            Self::Cover(page, order) => {
                let storage::Node::Branch(left, right) = page.node() else {
                    return None;
                };
                Some([left, right].map(|c| Self::cover(c, order)))
            }
        }
    }

    fn leaves(self, tree: &LocalTree, mut visit: impl FnMut(Address<'a>, Aabb) -> bool) -> bool {
        let (indices, origin): (&[usize], _) = match self {
            Self::Local(node, origin) => {
                let Kind::Leaves(indices) = &node.kind else {
                    unreachable!()
                };
                (indices, origin)
            }
            Self::Pages(page, columns) => {
                let storage::Node::Leaf(_, block) = page.node() else {
                    unreachable!()
                };
                debug_assert_eq!(block.colliders.len(), 1);
                (&[0], Origin::Block(columns, block))
            }
            Self::Cover(page, order) => {
                let storage::Node::Leaf(_, block) = page.node() else {
                    unreachable!()
                };
                debug_assert_eq!(block.colliders.len(), 1);
                (&[0], Origin::Cover(order, block))
            }
        };
        indices.iter().any(|&i| {
            #[cfg(test)]
            surface::scans::record(|s| s.leaf_tests += 1);
            let address = Address(origin, i);
            if let Origin::Block(_, block) | Origin::Cover(_, block) = origin
                && tree.remap.is_none()
            {
                return visit(address, (&block.colliders[i]).into());
            }
            let i = match origin {
                Origin::Parts(..) => address.rank(),
                _ => tree.slot(address.rank()),
            };
            i != usize::MAX && visit(Address(Origin::Direct, i), (&tree.colliders[i]).into())
        })
    }

    fn visit(self, query: Aabb, tree: &LocalTree, f: &mut impl FnMut(usize) -> bool) -> bool {
        #[cfg(test)]
        surface::scans::record(|s| s.nodes += 1);
        if !self.bounds().intersects(query) {
            return false;
        }
        if let Some(children) = self.children() {
            return children.into_iter().any(|c| c.visit(query, tree, f));
        }
        self.leaves(tree, |address, bounds| {
            query.intersects(bounds) && f(address.rank())
        })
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
    fn with_root(colliders: Leaves, root: Arc<Node>) -> Self {
        Self {
            surface: (colliders.len() > 1).then(Arc::default),
            colliders,
            root: Some(root),
            remap: None,
            checked: OnceLock::new(),
            sources: None,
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
            colliders: Leaves::Flat(colliders),
            root: Some(Node::join(self.root.clone().unwrap(), branch)),
            remap: Some(patch.retained.into()),
            surface: None,
            checked: OnceLock::new(),
            sources: None,
        }
    }

    fn compiled(&self) -> Option<&Compiled> {
        let cache = self.surface.as_ref()?;
        cache
            .tree
            .get_or_init(|| {
                if let Some(voxels) = &cache.voxels {
                    let view = voxels.surface();
                    let parts = self.colliders.attached_parts().unwrap();
                    let merged = parts.surface();
                    let unchanged = std::ptr::eq(merged, parts.as_ref());
                    if std::ptr::eq(view, voxels) && unchanged {
                        return None;
                    }
                    let shapes = if unchanged {
                        parts.clone()
                    } else {
                        Arc::new(merged.clone())
                    };
                    let mut tree = view.attach(shapes);
                    tree.checked = OnceLock::from(self.check_parts(voxels));
                    return Some(Compiled {
                        tree,
                        members: None,
                    });
                }
                let surface = match &self.colliders {
                    Leaves::Flat(flat) => surface::compile(flat),
                    Leaves::Shared(shared) => match &shared.layout {
                        Layout::Columns(columns) => {
                            surface::compile_iter(shared.len, || columns.iter())
                        }
                        Layout::Cover { .. } | Layout::Joined { .. } => unreachable!(),
                    },
                }?;
                let tree = match surface.patch {
                    Some(patch) => self.patched(surface.colliders, patch),
                    None => Self::new(surface.colliders),
                };
                Some(Compiled {
                    tree,
                    members: Some(surface.members),
                })
            })
            .as_ref()
    }

    pub(crate) fn surface(&self) -> &Self {
        self.compiled().map_or(self, |compiled| &compiled.tree)
    }

    pub(crate) fn voxel_partition(&self, raw: usize) -> (usize, bool) {
        let Some(view) = &self.surface else {
            return (raw, false);
        };
        if let Some(base) = &view.voxels {
            return base.voxel_partition(raw);
        }
        match self.compiled() {
            Some(c) => (c.tree.len(), c.members.is_some()),
            None => (raw, true),
        }
    }

    pub(crate) fn membership(&self, merged: usize) -> Membership<'_> {
        let Some(compiled) = self.compiled() else {
            return Membership::Single(merged);
        };
        if let Some(voxels) = self
            .surface
            .as_ref()
            .and_then(|cache| cache.voxels.as_ref())
        {
            let split = voxels.surface_len();
            if merged < split {
                return voxels.membership(merged);
            }
            let parts = self.colliders.attached_parts().unwrap();
            return match parts.membership(merged - split) {
                Membership::Single(i) => Membership::Single(voxels.len() + i),
                Membership::Indexed(start, group) => {
                    Membership::Indexed(voxels.len() + start, group)
                }
                Membership::Cover(_) => unreachable!(),
            };
        }
        match &compiled.members {
            Some(members) => Membership::Indexed(0, members.get(merged)),
            None if compiled.tree.colliders[merged].hull.is_some() => {
                let Leaves::Shared(raw) = &self.colliders else {
                    unreachable!()
                };
                let Layout::Columns(columns) = &raw.layout else {
                    unreachable!()
                };
                Membership::Single(columns.single_rank(&compiled.tree.colliders[merged]))
            }
            None => Membership::Cover(self.len()),
        }
    }

    pub(crate) fn from_voxels(
        blocks: Blocks,
        columns: Columns,
        boxes: Option<&surface::BoxRuns>,
    ) -> Self {
        let Some(summary) = blocks.summary() else {
            return Self::default();
        };
        let bounds = summary.bounds;
        let mut tree = Self::with_root(
            Leaves::shared(summary.leaves, Layout::Columns(columns.clone())),
            Arc::new(Node {
                bounds,
                kind: Kind::Pages { blocks, columns },
            }),
        );
        let Some(cover) = boxes else { return tree };
        tree.checked = OnceLock::from(cover.checked());
        let hulls = cover.hulls.as_deref();
        let len = cover.columns.len() + hulls.map_or(0, |h| h.columns.len());
        tree.surface = (len < tree.len()).then(|| {
            let layout = match hulls {
                Some(h) => Layout::Cover {
                    hulls: h.columns.clone(),
                    boxes: cover.columns.clone(),
                },
                None => Layout::Columns(cover.columns.clone()),
            };
            let order = Arc::new(Shared {
                len,
                layout,
                export: OnceLock::new(),
            });
            let root = |pages: &surface::CoverBlocks| {
                Arc::new(Node {
                    bounds: pages.summary().unwrap().bounds,
                    kind: Kind::Cover {
                        blocks: pages.clone(),
                        order: order.clone(),
                    },
                })
            };
            let mut root_node = root(&cover.blocks);
            if let Some(h) = hulls {
                root_node = Node::join(root_node, root(&h.blocks));
            }
            let surface = Self {
                colliders: Leaves::Shared(order),
                root: Some(root_node),
                remap: None,
                surface: None,
                checked: tree.checked.clone(),
                sources: None,
            };
            Arc::new(SurfaceView {
                voxels: None,
                checked: tree.checked.clone(),
                tree: OnceLock::from(Some(Compiled {
                    tree: surface,
                    members: None,
                })),
            })
        });
        tree
    }

    #[cfg(test)]
    pub(crate) fn from_blocks<'a>(
        colliders: Arc<[Collider]>,
        cache: impl Fn(IVec3) -> &'a OnceLock<BlockTree>,
    ) -> Self {
        if colliders.is_empty() {
            return Self {
                colliders: Leaves::Flat(colliders),
                ..Self::default()
            };
        }
        // 全局叶序可因别的块增删而交错，只有块内相对次序随 BlockGeometry 一起复用。
        let mut groups = std::collections::BTreeMap::<[i32; 3], Vec<usize>>::new();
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
                    BlockTree(Some(Node::build(
                        |i| (&colliders[indices[i]]).into(),
                        &mut relative,
                    )))
                });
                let root = tree.0.as_ref().unwrap();
                Arc::new(Node {
                    bounds: root.bounds,
                    kind: Kind::Block {
                        root: root.clone(),
                        indices: indices.into(),
                    },
                })
            })
            .collect();
        Self::with_root(Leaves::Flat(colliders), Node::directory(&mut blocks))
    }

    pub fn new(colliders: Arc<[Collider]>) -> Self {
        if colliders.is_empty() {
            return Self {
                colliders: Leaves::Flat(colliders),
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
        Self::with_root(Leaves::Flat(colliders), root)
    }

    pub(crate) fn with_parts(&self, mut parts: impl Iterator<Item = Collider>) -> Self {
        let Some(first) = parts.next() else {
            return self.clone();
        };
        let shapes = std::iter::once(first).chain(parts).collect();
        self.with_part_tree(Arc::new(Self::new(shapes)))
    }

    pub(crate) fn reuse_parts(&self, previous: &Self) -> Self {
        match previous.colliders.attached_parts() {
            Some(parts) => self.with_part_tree(parts.clone()),
            None => self.clone(),
        }
    }

    fn with_part_tree(&self, parts: Arc<LocalTree>) -> Self {
        let mut tree = self.attach(parts);
        if self.surface.is_some() || tree.len() > self.len() + 1 {
            tree.surface = Some(Arc::new(SurfaceView {
                voxels: Some(self.clone()),
                ..SurfaceView::default()
            }));
        } else {
            tree.checked = OnceLock::from(tree.check_parts(self));
        }
        tree
    }

    fn attach(&self, parts: Arc<LocalTree>) -> Self {
        let branch = Arc::new(Node {
            bounds: parts.bounds().unwrap(),
            kind: Kind::Parts {
                tree: parts.clone(),
                offset: self.len(),
            },
        });
        let root = match &self.root {
            Some(voxels) => Node::join(voxels.clone(), branch),
            None => branch,
        };
        Self {
            colliders: Leaves::shared(
                self.len() + parts.len(),
                Layout::Joined {
                    base: self.colliders.clone(),
                    parts,
                },
            ),
            root: Some(root),
            remap: self.remap.clone(),
            surface: None,
            checked: OnceLock::new(),
            sources: None,
        }
    }

    pub fn colliders(&self) -> &Arc<[Collider]> {
        self.export_colliders()
    }

    pub fn export_colliders(&self) -> &Arc<[Collider]> {
        match &self.colliders {
            Leaves::Flat(flat) => flat,
            Leaves::Shared(shared) => shared
                .export
                .get_or_init(|| self.colliders.iter().cloned().collect()),
        }
    }

    #[cfg(test)]
    pub(crate) fn assert_unexported(&self) {
        let mut leaves = &self.colliders;
        while let Leaves::Shared(shared) = leaves {
            assert!(shared.export.get().is_none(), "分页几何发生整表导出");
            let Layout::Joined { base, parts } = &shared.layout else {
                break;
            };
            parts.assert_unexported();
            leaves = base;
        }
        if let Some(cache) = &self.surface {
            if let Some(base) = &cache.voxels {
                base.assert_unexported();
            }
            if let Some(Some(compiled)) = cache.tree.get() {
                compiled.tree.assert_unexported();
            }
        }
    }

    pub fn matches(&self, raw: &Arc<[Collider]>) -> bool {
        match &self.colliders {
            Leaves::Flat(flat) => Arc::ptr_eq(flat, raw),
            Leaves::Shared(shared) => shared
                .export
                .get()
                .is_some_and(|flat| Arc::ptr_eq(flat, raw)),
        }
    }

    pub fn same(&self, other: &Self) -> bool {
        match (&self.sources, &other.sources) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => match (&self.colliders, &other.colliders) {
                (Leaves::Flat(a), Leaves::Flat(b)) => Arc::ptr_eq(a, b),
                (Leaves::Shared(a), Leaves::Shared(b)) => Arc::ptr_eq(a, b),
                _ => false,
            },
            _ => false,
        }
    }

    pub fn len(&self) -> usize {
        self.colliders.len()
    }

    pub fn is_empty(&self) -> bool {
        self.root.is_none()
    }

    pub fn raw(&self, Raw(index): Raw) -> &Collider {
        &self.colliders[index]
    }

    pub fn leaf(&self, Merged(index): Merged) -> &Collider {
        &self.surface().colliders[index]
    }

    pub fn surface_len(&self) -> usize {
        self.surface().len()
    }

    fn check_parts(&self, base: &Self) -> surface::Checked {
        let parts = self.colliders.attached_parts().unwrap();
        Ok(base.checked_surface()?.min(parts.checked_surface()?))
    }

    fn checked_surface(&self) -> surface::Checked {
        let slot = self
            .surface
            .as_ref()
            .map_or(&self.checked, |cache| &cache.checked);
        slot.get_or_init(|| {
            if let Some(base) = self
                .surface
                .as_ref()
                .and_then(|cache| cache.voxels.as_ref())
            {
                return self.check_parts(base);
            }
            // 仅裸数组和未通过局部证明的通用挤出在此首次检查；认证分页树已有摘要。
            let solved = self.surface();
            match &solved.colliders {
                Leaves::Flat(leaves) => surface::check(leaves.iter()),
                Leaves::Shared(shared) => match &shared.layout {
                    Layout::Columns(columns) => surface::check(columns.iter()),
                    Layout::Joined { .. } | Layout::Cover { .. } => unreachable!(),
                },
            }
        })
        .clone()
    }

    pub(crate) fn validate_surface(&self) -> Result<(), String> {
        self.checked_surface()
            .map(|_| ())
            .map_err(|e| e.to_string())
    }

    pub(crate) fn ccd_thickness(&self) -> f64 {
        self.checked_surface().expect("validated collision surface")
    }

    pub fn visit_raw(&self, bounds: Aabb, mut visit: impl FnMut(Raw) -> bool) -> bool {
        self.any(bounds, |i| visit(Raw(i)))
    }

    pub fn visit_surface(&self, bounds: Aabb, mut visit: impl FnMut(Merged) -> bool) -> bool {
        self.surface().any(bounds, |i| visit(Merged(i)))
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
            .is_some_and(|r| Cursor::at(r, Origin::Direct).visit(query, self, &mut visit))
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

    pub(crate) fn visit_surface_pairs(
        sides: [View<'_>; 2],
        b_in_a: Pose,
        margin: f64,
        mut visit: impl FnMut([Merged; 2]),
    ) {
        let [Some(a), Some(b)] = sides.map(Subtree::new) else {
            return;
        };
        a.overlaps(b, b_in_a, margin, &mut visit);
    }
}

#[derive(Clone, Copy)]
enum Subtree<'a> {
    One(&'a Collider),
    Tree(&'a LocalTree, Cursor<'a>),
}

impl<'a> Subtree<'a> {
    fn new(side: View<'a>) -> Option<Self> {
        match side {
            View::One(c) => Some(Self::One(c)),
            View::Tree(raw) => {
                let tree = raw.surface();
                Some(Self::Tree(
                    tree,
                    Cursor::at(tree.root.as_deref()?, Origin::Direct),
                ))
            }
        }
    }

    fn bounds(self) -> Aabb {
        match self {
            Self::One(c) => Aabb::from(c),
            Self::Tree(_, cursor) => cursor.bounds(),
        }
    }

    fn children(self) -> Option<[Self; 2]> {
        let Self::Tree(tree, cursor) = self else {
            return None;
        };
        Some(cursor.children()?.map(|child| Self::Tree(tree, child)))
    }

    fn leaves(self, mut visit: impl FnMut(Address<'a>, Aabb)) {
        match self {
            Self::One(c) => visit(Address(Origin::Direct, 0), c.into()),
            Self::Tree(tree, cursor) => {
                cursor.leaves(tree, |address, bounds| {
                    visit(address, bounds);
                    false
                });
            }
        }
    }

    fn overlaps(self, other: Self, pose: Pose, margin: f64, visit: &mut impl FnMut([Merged; 2])) {
        let a = self.bounds();
        let b = other.bounds();
        if !a.intersects(b.world(pose).expanded(margin)) {
            return;
        }
        let left = self.children();
        let right = other.children();
        if let Some(children) = left
            && (right.is_none() || a.area() >= b.area())
        {
            for child in children {
                child.overlaps(other, pose, margin, visit);
            }
        } else if let Some(children) = right {
            for child in children {
                self.overlaps(child, pose, margin, visit);
            }
        } else {
            other.leaves(|j, y| {
                let query = y.world(pose).expanded(margin);
                self.leaves(|i, x| {
                    if x.intersects(query) {
                        visit([Merged(i.rank()), Merged(j.rank())]);
                    }
                });
            });
        }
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
            .map(|t| Cursor::at(t.root.as_deref().unwrap(), Origin::Direct));
        self.cross(a, b, window);
    }

    fn cross(&mut self, a: Cursor, b: Cursor, window: Window) {
        let left = a.children();
        let right = b.children();
        if let Some(children) = left
            && (right.is_none() || a.bounds().area() >= b.bounds().area())
        {
            return self.open(children, b, 0, window);
        }
        if let Some(children) = right {
            return self.open(children, a, 1, window);
        }
        let [ta, tb] = self.trees;
        a.leaves(ta, |i, x| {
            let first = self.sweeps[0].leaf(x);
            b.leaves(tb, |j, y| {
                self.stats.leaf_tests += 1;
                let second = self.sweeps[1].leaf(y);
                if !first.intersects(second) {
                    return false;
                }
                if window
                    .intersect(self.sweeps, [x, y], [first, second])
                    .is_none()
                {
                    self.stats.pruned_leaves += 1;
                    return false;
                }
                let (a, b) = self.bodies;
                self.output.push(Pair {
                    a,
                    b,
                    ca: i.rank(),
                    cb: j.rank(),
                });
                false
            })
        });
    }

    fn open(&mut self, children: [Cursor; 2], other: Cursor, side: usize, window: Window) {
        let fixed = self.sweeps[1 - side].node(other.bounds());
        for n in children {
            self.stats.local_node_tests += 1;
            let swept = self.sweeps[side].node(n.bounds());
            if !swept.intersects(fixed) {
                continue;
            }
            let Some(child) = window.intersect(
                [self.sweeps[side], self.sweeps[1 - side]],
                [n.bounds(), other.bounds()],
                [swept, fixed],
            ) else {
                self.stats.pruned_nodes += 1;
                continue;
            };
            if side == 0 {
                self.cross(n, other, child);
            } else {
                self.cross(other, n, child);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{
        Geometry,
        boundary::{Generation, GridKey, Revision, SourceKey, SourceSpan},
        cell_colliders,
        surface::LEAF_CHECKS,
    };
    use glam::DVec3;
    use voxel::{Shape, Symbol, VoxelModel};

    fn assert_binding(tree: &LocalTree, expected: f64) {
        tree.validate_surface().unwrap();
        assert_eq!(tree.ccd_thickness(), expected);
        let reference = (0..tree.surface_len()).fold(f64::MAX, |min, i| {
            let (_, shape) = crate::solver::leaf(tree.leaf(Merged(i))).unwrap();
            min.min(shape.ccd_thickness())
        });
        assert_eq!(tree.ccd_thickness(), reference);
        assert_eq!(tree.surface().ccd_thickness(), reference);
        tree.assert_unexported();
    }

    #[test]
    fn binding_uses_effective_leaves_and_actual_convex_thickness() {
        assert_binding(&LocalTree::default(), f64::MAX);
        let slab = |x: f64| Collider::cuboid(DVec3::X * x, DVec3::new(x + 0.25, 2., 2.));
        let board = LocalTree::new((0..8).map(|i| slab(i as f64 * 0.25)).collect());
        let before_first_check = board.clone();
        assert_eq!(board.surface_len(), 1);
        LEAF_CHECKS.take();
        board.validate_surface().unwrap();
        assert_eq!(board.ccd_thickness(), 1.);
        assert_eq!(before_first_check.ccd_thickness(), 1.);
        assert_eq!(LEAF_CHECKS.take(), 1);
        assert_binding(&board, 1.);
        let mut slope = cell_colliders(
            IVec3::new(0, -8, 32),
            Symbol::from_geometry(Shape::RampUpXPos as u8, 1),
        )
        .remove(0);
        slope.min -= DVec3::splat(0.25);
        slope.max += DVec3::splat(0.25);
        let mixed = board.with_parts(std::iter::once(slope));
        assert_binding(&mixed, CELL * 0.5);
        assert_binding(&board, 1.);
        LEAF_CHECKS.take();
        for _ in 0..8 {
            mixed.validate_surface().unwrap();
            assert_eq!(mixed.clone().ccd_thickness(), CELL * 0.5);
        }
        assert_eq!(LEAF_CHECKS.take(), 0);
    }

    #[test]
    fn invalid_bounds_and_convex_inputs_are_rejected_before_reuse_and_recover() {
        let g = Geometry::default();
        let valid = Collider::cuboid(DVec3::ZERO, DVec3::ONE);
        let mut zero = valid.clone();
        zero.min.x = 1.;
        let mut nan = valid.clone();
        nan.min.x = f64::NAN;
        let mut bad_vertex = cell_colliders(
            IVec3::splat(20),
            Symbol::from_geometry(Shape::RampUpXPos as u8, 1),
        )
        .remove(0);
        let mut degenerate = bad_vertex.clone();
        Arc::make_mut(bad_vertex.hull.as_mut().unwrap()).vertices[0].z = f64::INFINITY;
        Arc::make_mut(degenerate.hull.as_mut().unwrap()).vertices = vec![DVec3::X, DVec3::Y].into();
        for (invalid, message) in [
            (zero, "invalid collider bounds"),
            (nan, "invalid collider bounds"),
            (bad_vertex, "non-finite convex collider"),
            (degenerate, "degenerate convex collider"),
        ] {
            let raw = LocalTree::new([invalid.clone(), valid.clone()].into());
            assert_eq!(raw.validate_surface().unwrap_err(), message);
            let source = |r, items: Vec<_>, old| {
                g.sourced_tree(GridKey(4), Revision::new(r), Generation(1), items, old)
            };
            let base = (8, 1, valid.clone());
            let old = source(1, vec![base.clone()], None);
            assert_binding(&old, 0.5);
            let bad = source(2, vec![base.clone(), (9, 1, invalid)], Some((&old, &[9])));
            assert_eq!(bad.validate_surface().unwrap_err(), message);
            let restored = source(3, vec![base], Some((&bad, &[9])));
            assert_binding(&restored, 0.5);
            LEAF_CHECKS.take();
            assert_eq!(bad.validate_surface().unwrap_err(), message);
            assert_eq!(raw.validate_surface().unwrap_err(), message);
            assert_eq!(old.ccd_thickness(), 0.5);
            assert_eq!(LEAF_CHECKS.take(), 0);
        }
    }

    #[test]
    fn same_part_key_and_bounds_do_not_reuse_a_replaced_convex_check() {
        let key = SourceKey::Part { part: 9, piece: 1 };
        let slope = cell_colliders(
            IVec3::ZERO,
            Symbol::from_geometry(Shape::RampUpXPos as u8, 1),
        )
        .remove(0);
        let bounds = Aabb::from(&slope);
        let mut thin = slope.clone();
        for v in &mut Arc::make_mut(thin.hull.as_mut().unwrap()).vertices {
            *v *= 0.25;
        }
        let mut invalid = thin.clone();
        Arc::make_mut(invalid.hull.as_mut().unwrap()).vertices[1].x = f64::INFINITY;

        for blocks in [1, 2] {
            let mut model = VoxelModel::empty();
            let mut edit = model.begin_edit();
            for x in 0..blocks {
                edit.set_block_uniform(IVec3::new(x, 3, 0), Symbol::cube(1))
                    .unwrap();
            }
            edit.publish();
            let g = Geometry::compile(&model.snapshot(), None, |_| 1.);
            let bind = |r, shape: &Collider, previous: Option<&LocalTree>| {
                g.sourced_tree(
                    GridKey(4),
                    Revision::new(r),
                    Generation(1),
                    [(9, 1, shape.clone())],
                    previous.map(|tree| (tree, &[9][..])),
                )
            };
            let first = bind(1, &slope, None);
            assert_binding(&first, CELL * 0.5);
            LEAF_CHECKS.take();
            let second = bind(2, &thin, Some(&first));
            assert_binding(&second, CELL * 0.125);
            assert_eq!(LEAF_CHECKS.take(), 1);
            let bad = bind(3, &invalid, Some(&second));
            let error = "non-finite convex collider";
            assert_eq!(bad.validate_surface().unwrap_err(), error);
            assert_eq!(LEAF_CHECKS.take(), 1);
            let restored = bind(4, &slope, Some(&bad));
            assert_binding(&restored, CELL * 0.5);
            assert_eq!(LEAF_CHECKS.take(), 1);
            for tree in [&second, &bad, &restored] {
                assert_eq!(tree.bounds(), first.bounds());
                assert_eq!(tree.raw_for(key), first.raw_for(key));
                assert_eq!(tree.surface_len(), 2);
                let change = tree.snapshot().unwrap().change.unwrap();
                assert_eq!(change.old, &[bounds]);
                assert_eq!(change.new, &[bounds]);
                assert_eq!(change.reindex, &[SourceSpan::One(key)]);
                tree.assert_unexported();
            }
            assert_eq!(first.ccd_thickness(), CELL * 0.5);
            assert_eq!(second.ccd_thickness(), CELL * 0.125);
            assert_eq!(bad.validate_surface().unwrap_err(), error);
            assert_eq!(restored.ccd_thickness(), first.ccd_thickness());
            assert_eq!(LEAF_CHECKS.take(), 0);
            assert_binding(&bind(2, &thin, None), CELL * 0.125);
        }
    }

    #[test]
    fn ccd_and_validation_update_only_the_replaced_pages_with_shared_parts() {
        for n in [8, 8192] {
            let mut model = VoxelModel::empty();
            let mut edit = model.begin_edit();
            for i in 0..n {
                let x = 3 * (i / 2) + i % 2;
                edit.set_block_uniform(IVec3::X * x, Symbol::cube(1))
                    .unwrap();
            }
            edit.publish();
            let grid = GridKey(3);
            let motion = Generation(1);
            let parts = || {
                [0, 1].map(|i| {
                    let min = DVec3::new(3. * i as f64, 12., 0.);
                    (5, i, Collider::cuboid(min, min + 3.))
                })
            };
            LEAF_CHECKS.take();
            let mut g = Geometry::compile(&model.snapshot(), None, |_| 1.);
            let mut tree = g.sourced_tree(grid, Revision::new(1), motion, parts(), None);
            assert_eq!(tree.surface_len(), n as usize / 2 + 1);
            tree.validate_surface().unwrap();
            assert_eq!(tree.ccd_thickness(), 1.5);
            let cold_checks = LEAF_CHECKS.take();
            assert_eq!(cold_checks, tree.surface_len());
            let saved = tree.clone();
            let p = IVec3::new(-2, 64, 3);
            let ramp = Symbol::from_geometry(Shape::RampUpXPos as u8, 1);
            for (step, symbol) in [Symbol::cube(1), ramp, Symbol::AIR].into_iter().enumerate() {
                let mut edit = model.begin_edit();
                edit.set(p, symbol).unwrap();
                edit.publish();
                let version = model.snapshot();
                let revision = Revision::new(step as u64 + 2);
                LEAF_CHECKS.take();
                let next_g = Geometry::compile(&version, Some(&g), |_| 1.);
                let next = next_g.sourced_tree(
                    grid,
                    revision,
                    motion,
                    std::iter::from_fn(|| panic!("unchanged parts")),
                    Some((&tree, &[])),
                );
                let expected = if symbol.is_air() { 1.5 } else { CELL * 0.5 };
                next.validate_surface().unwrap();
                assert_eq!(next.ccd_thickness(), expected);
                let changed = LEAF_CHECKS.take();
                eprintln!("binding n={n} step={step} cold_checks={cold_checks} changed={changed}");
                assert_eq!(changed, usize::from(!symbol.is_air()));
                assert_eq!(saved.ccd_thickness(), 1.5);
                assert_eq!(next.clone().ccd_thickness(), expected);
                next.validate_surface().unwrap();
                assert_eq!(LEAF_CHECKS.take(), 0);
                let cold = Geometry::compile(&version, None, |_| 1.).sourced_tree(
                    grid,
                    revision,
                    motion,
                    parts(),
                    None,
                );
                assert_binding(&next, expected);
                assert_binding(&cold, expected);
                tree = next;
                g = next_g;
            }
        }
    }

    #[test]
    fn page_access_and_attachment_do_not_export_or_rebuild_the_other_partition() {
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        for x in -8..8 {
            edit.set_block_uniform(IVec3::new(x, 0, 0), Symbol::cube(1))
                .unwrap();
        }
        edit.publish();
        let g = Geometry::compile(&model.snapshot(), None, |_| 1.);
        let piece = |x: f64| Collider::cuboid(DVec3::new(x, 0., 7.), DVec3::new(x + 1., 1., 8.));
        let source = SourceKey::Part { part: 9, piece: 1 };
        let first = g.sourced_tree(
            GridKey(1),
            Revision::new(1),
            Generation(2),
            [(9, 0, piece(0.)), (9, 1, piece(1.))],
            None,
        );
        let other: Arc<[Collider]> = [piece(0.)].into();
        let raw = LocalTree::new(other.clone());
        assert!(raw.same(&LocalTree::new(other.clone())));
        assert!(raw.matches(&other));
        assert!(!first.matches(&other));
        assert!(first.same(&first.clone()));
        assert!(!first.same(&raw));
        assert!(format!("{first:?}").contains("leaves: 18"));
        first.assert_unexported();
        assert!(first.surface.as_ref().unwrap().tree.get().is_none());
        assert_eq!(first.surface_len(), 2);
        assert_eq!(first.raw_for(source), Some(Raw(17)));
        assert_eq!(first.raw(Raw(17)), &piece(1.));
        assert_eq!(first.leaf(Merged(1)).max, piece(1.).max);
        assert!(first.visit_surface(Aabb::from(&piece(1.)), |m| m == Merged(1)));
        assert!(matches!(first.colliders, Leaves::Shared(_)));
        first.assert_unexported();
        let mut edit = model.begin_edit();
        edit.set(IVec3::new(-1, 2, 31), Symbol::AIR).unwrap();
        edit.publish();
        let next_g = Geometry::compile(&model.snapshot(), Some(&g), |_| 1.);
        let next = next_g.sourced_tree(
            GridKey(1),
            Revision::new(2),
            Generation(2),
            std::iter::from_fn(|| panic!("未变部件不应重读")),
            Some((&first, &[])),
        );
        assert!(!first.same(&next));
        assert!(Arc::ptr_eq(
            first.colliders.attached_parts().unwrap(),
            next.colliders.attached_parts().unwrap()
        ));
        assert_eq!(next.raw(next.raw_for(source).unwrap()), &piece(1.));
        assert!(next.surface_len() > first.surface_len());
        first.assert_unexported();
        next.assert_unexported();
        let exported = next.export_colliders().clone();
        assert!(next.matches(&exported));
        assert!(!first.matches(&exported));
        assert!(Arc::ptr_eq(&exported, next.export_colliders()));
        assert_eq!(exported.len(), next.len());
        for (i, c) in exported.iter().enumerate() {
            assert_eq!(c, next.raw(Raw(i)));
        }
        next.surface().assert_unexported();
    }
}

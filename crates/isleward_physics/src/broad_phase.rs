use std::collections::HashMap;

#[cfg(test)]
use crate::Body;
use crate::{
    BodyGeometry, BodyOf, Collider,
    geometry::{boundary::Raw, contact::Exclusion},
    solver::articulation::Ship,
};
use bounds::{Sweep, Window};
use glam::DVec3;
use local::Traversal;
use std::sync::Arc;

mod bounds;
mod local;
#[cfg(test)]
mod tests;
mod tree;

pub use bounds::Aabb;
pub(crate) use local::BlockTree;
pub use local::LocalTree;
pub use tree::{DynamicTree, Leaf};

const PRESCRIBED: u8 = 1;
const ACTIVE: u8 = 2;
const STABLE: u8 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Pair {
    pub a: usize,
    pub b: usize,
    pub ca: usize,
    pub cb: usize,
}

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepStats {
    pub contact_queries: usize,
    pub sweep_queries: usize,
}

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct IslandStats {
    pub common_translation: bool,
    pub groups: usize,
    pub local_body_steps: usize,
    pub retries: usize,
    pub tasks: usize,
    pub restored_rows: usize,
    pub fixed_rows: usize,
    pub isolated_substeps: usize,
}

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stats {
    pub proxies: usize,
    pub leaves: usize,
    pub root_tests: usize,
    pub world_node_tests: usize,
    pub local_node_tests: usize,
    pub leaf_tests: usize,
    pub local_builds: usize,
    pub inserts: usize,
    pub reinserts: usize,
    pub removals: usize,
    pub candidates: usize,
    pub pruned_roots: usize,
    pub pruned_nodes: usize,
    pub pruned_leaves: usize,
}

#[derive(Clone, Copy)]
enum Motion {
    Segment(f64),
    CharacterPrediction(f64),
}

struct Proxy {
    id: u64,
    local: LocalTree,
    sweep: Sweep,
    bounds: Option<Aabb>,
    mask: u8,
    root_is_leaf: bool,
    leaf: Option<Leaf>,
    reach: Option<(DVec3, f64)>,
}

impl Proxy {
    fn update(&mut self, body: &BodyOf<impl BodyGeometry>, motion: Motion) {
        self.mask = if body.prescribed {
            PRESCRIBED
        } else if body.sleeping {
            STABLE
        } else {
            ACTIVE
        };
        self.sweep = match motion {
            Motion::Segment(dt) => Sweep::new(body, body.linear, dt),
            Motion::CharacterPrediction(dt) => Sweep::prediction(body, dt),
        };
        self.root_is_leaf = matches!(motion, Motion::Segment(_)) && body.colliders.len() == 1;
        self.bounds = if self.root_is_leaf {
            Some(self.sweep.leaf(body.colliders.raw(Raw(0)).into()))
        } else {
            self.local.bounds().map(|b| self.sweep.node(b))
        };
    }

    fn publish(&mut self, index: usize, tree: &mut DynamicTree<usize>, stats: &mut Stats) {
        match (&mut self.leaf, self.bounds) {
            (Some(handle), Some(bounds)) => {
                stats.reinserts += usize::from(tree.update_sweep(handle, bounds, index, self.mask));
            }
            (None, Some(bounds)) => {
                self.leaf = Some(tree.insert(bounds, index, self.mask));
                stats.inserts += 1;
            }
            (Some(handle), None) => {
                tree.remove(*handle);
                self.leaf = None;
                stats.removals += 1;
            }
            (None, None) => {}
        }
    }
}

enum MountVersion {
    Raw(Arc<[Collider]>),
    Compiled(LocalTree),
}

impl MountVersion {
    fn from_geometry(geometry: &impl BodyGeometry) -> Self {
        match geometry.local_tree() {
            Some(tree) => Self::Compiled(tree.clone()),
            None => Self::Raw(geometry.raw_arc().expect("raw geometry").clone()),
        }
    }

    fn matches(&self, tree: &LocalTree) -> bool {
        match self {
            Self::Raw(raw) => tree.snapshot().is_none() && tree.matches(raw),
            Self::Compiled(current) => tree.same(current),
        }
    }
}

struct Mount {
    parent: u64,
    versions: [MountVersion; 2],
    exclusion: Exclusion,
}

#[derive(Default)]
pub struct BroadPhase {
    spatial_only: bool,
    proxies: Vec<Proxy>,
    mounts: HashMap<u64, Mount>,
    spatial_trees: HashMap<u64, LocalTree>,
    tree: DynamicTree<usize>,
    indexed: bool,
    roots: Vec<(usize, usize)>,
    pairs: Vec<Pair>,
    stats: Stats,
    pub(crate) step_stats: StepStats,
    pub(crate) islands: IslandStats,
    pub(crate) executor: Option<bootstarp_tasks::TaskExecutor>,
    pub(crate) solver: Option<Box<crate::solver::small_steps::SmallSteps>>,
}

impl BroadPhase {
    pub fn bp2() -> Self {
        Self {
            spatial_only: true,
            ..Self::default()
        }
    }

    pub fn step_stats(&self) -> StepStats {
        self.step_stats
    }

    pub fn island_stats(&self) -> IslandStats {
        self.islands
    }

    pub fn set_executor(&mut self, executor: Option<bootstarp_tasks::TaskExecutor>) {
        self.executor = executor;
    }

    pub fn executor(&self) -> Option<&bootstarp_tasks::TaskExecutor> {
        self.executor.as_ref()
    }

    pub fn stats(&self) -> Stats {
        self.stats
    }

    pub fn root_pairs(&self) -> &[(usize, usize)] {
        &self.roots
    }

    pub fn set_mounts<G: BodyGeometry>(&mut self, ships: &[Ship<G>]) {
        self.mounts.clear();
        for (pair, housing, head_local) in ships.iter().flat_map(Ship::mount_pairs) {
            let mount = Mount {
                parent: pair[0].id,
                versions: pair.map(|b| MountVersion::from_geometry(&b.colliders)),
                exclusion: Exclusion {
                    parent: 0,
                    housing,
                    head_local,
                },
            };
            self.mounts.insert(pair[1].id, mount);
        }
    }

    pub(crate) fn clear_mounts(&mut self) {
        self.mounts.clear();
    }

    pub(crate) fn exclusion(&self, slots: [usize; 2]) -> Option<Exclusion> {
        let pair = slots.map(|i| &self.proxies[i]);
        (0..2).find_map(|parent| {
            let child = 1 - parent;
            let mount = self.mounts.get(&pair[child].id)?;
            (mount.parent == pair[parent].id
                && mount.versions[0].matches(&pair[parent].local)
                && mount.versions[1].matches(&pair[child].local))
            .then_some(Exclusion {
                parent,
                ..mount.exclusion
            })
        })
    }

    pub fn set_local(&mut self, id: u64, local: Option<LocalTree>) {
        if let Some(local) = local {
            self.spatial_trees.insert(id, local);
        } else {
            self.spatial_trees.remove(&id);
        }
    }

    fn retire(&mut self, proxy: Proxy) {
        if let Some(leaf) = proxy.leaf {
            self.tree.remove(leaf);
            self.stats.removals += 1;
        }
    }

    fn align(&mut self, bodies: &[BodyOf<impl BodyGeometry>]) {
        let prefix = self
            .proxies
            .iter()
            .zip(bodies)
            .take_while(|(p, b)| p.id == b.id)
            .count();
        if prefix == self.proxies.len() && prefix == bodies.len() {
            return;
        }
        let mut moved = HashMap::new();
        while self.proxies.len() > prefix {
            let old = self.proxies.pop().unwrap();
            if let Some(previous) = moved.insert(old.id, old) {
                self.retire(previous);
            }
        }
        self.proxies.reserve(bodies.len() - prefix);
        for b in &bodies[prefix..] {
            self.proxies
                .push(moved.remove(&b.id).unwrap_or_else(|| Proxy {
                    id: b.id,
                    local: LocalTree::default(),
                    sweep: Sweep::new(b, b.linear, 0.),
                    bounds: None,
                    mask: 0,
                    root_is_leaf: false,
                    leaf: None,
                    reach: None,
                }));
        }
        for old in moved.into_values() {
            self.retire(old);
        }
    }

    fn prepare(&mut self, bodies: &[BodyOf<impl BodyGeometry>], motion: Motion) {
        self.stats = Stats::default();
        self.roots.clear();
        self.pairs.clear();
        self.indexed = false;
        self.align(bodies);
        for (p, b) in self.proxies.iter_mut().zip(bodies) {
            if let Some(tree) = b.colliders.local_tree() {
                if !p.local.same(tree) {
                    p.reach = None;
                    p.local = tree.clone();
                }
            } else if let Some(raw) = b.colliders.raw_arc()
                && (!p.local.matches(raw) || p.local.snapshot().is_some())
            {
                p.reach = None;
                p.local = match self
                    .spatial_trees
                    .get(&b.id)
                    .filter(|t| t.matches(raw) && t.snapshot().is_none())
                {
                    Some(local) => local.clone(),
                    None => {
                        self.stats.local_builds += usize::from(!raw.is_empty());
                        LocalTree::new(raw.clone())
                    }
                };
            }
            p.update(b, motion);
            self.stats.proxies += usize::from(p.bounds.is_some());
            self.stats.leaves += b.colliders.len();
        }
    }

    fn publish(&mut self) {
        for (index, p) in self.proxies.iter_mut().enumerate() {
            p.publish(index, &mut self.tree, &mut self.stats);
        }
        self.indexed = true;
    }

    pub fn sync(&mut self, bodies: &[BodyOf<impl BodyGeometry>], dt: f64) {
        self.prepare(bodies, Motion::Segment(dt));
        self.publish();
    }

    pub(crate) fn predict(&mut self, bodies: &[BodyOf<impl BodyGeometry>], dt: f64) {
        self.prepare(bodies, Motion::CharacterPrediction(dt));
        self.publish();
    }

    pub(crate) fn repredict(&mut self, i: usize, b: &BodyOf<impl BodyGeometry>, dt: f64) {
        let p = &mut self.proxies[i];
        p.update(b, Motion::CharacterPrediction(dt));
        p.publish(i, &mut self.tree, &mut self.stats);
    }

    pub(crate) fn orbital_radius(&mut self, i: usize, center: DVec3) -> f64 {
        let p = &mut self.proxies[i];
        if let Some((old, r)) = p.reach
            && old == center
        {
            return r;
        }
        let mut radius = 0.0_f64;
        if let Some(bounds) = p.local.bounds() {
            p.local.visit_raw(bounds, |raw| {
                radius = radius.max(Aabb::from(p.local.raw(raw)).radius(center));
                false
            });
        }
        p.reach = Some((center, radius));
        radius
    }

    pub(crate) fn local(&self, i: usize) -> &LocalTree {
        &self.proxies[i].local
    }

    pub(crate) fn any(&self, query: Aabb, mut visit: impl FnMut(usize) -> bool) -> bool {
        debug_assert!(self.indexed);
        self.tree.any(query, u8::MAX, |i| {
            self.proxies[i].bounds.unwrap().intersects(query) && visit(i)
        })
    }

    pub fn pairs(&mut self, bodies: &[BodyOf<impl BodyGeometry>], dt: f64) -> &[Pair] {
        self.sync(bodies, dt);
        self.query_pairs()
    }

    pub fn query_pairs(&mut self) -> &[Pair] {
        self.find_roots();
        self.expand(|tree| tree, !self.spatial_only)
    }

    #[cfg(test)]
    fn contact_pairs(&mut self, bodies: &[Body], dt: f64) -> &[Pair] {
        self.sync(bodies, dt);
        self.find_roots();
        self.expand(LocalTree::surface, !self.spatial_only)
    }

    #[cfg(test)]
    fn for_each_contact_pair(
        &mut self,
        bodies: &[Body],
        dt: f64,
        mut visit: impl FnMut(Pair, &LocalTree, &LocalTree),
    ) {
        self.contact_pairs(bodies, dt);
        for &pair in &self.pairs {
            visit(
                pair,
                self.local(pair.a).surface(),
                self.local(pair.b).surface(),
            );
        }
    }

    // 中途改轨只使相邻扫掠失效。瞬时求解由窄相命中向可写邻居扩展，规定基座不传递依赖。
    #[cfg(test)]
    fn visit_active(
        &mut self,
        active: &mut [bool],
        mut visit: impl FnMut(Pair, &LocalTree, &LocalTree) -> bool,
    ) {
        debug_assert!(self.indexed && active.len() == self.proxies.len());
        let mut queue: Vec<_> = (0..active.len()).filter(|&i| active[i]).collect();
        let mut visited = vec![false; active.len()];
        while let Some(i) = queue.pop() {
            visited[i] = true;
            let Some(bounds) = self.proxies[i].bounds else {
                continue;
            };
            self.roots.clear();
            self.tree.any(bounds, u8::MAX, |j| {
                if !visited[j] && self.proxies[j].bounds.unwrap().intersects(bounds) {
                    self.roots.push((i.min(j), i.max(j)));
                }
                false
            });
            self.expand(LocalTree::surface, !self.spatial_only);
            for &pair in &self.pairs {
                let j = if pair.a == i { pair.b } else { pair.a };
                let hit = visit(
                    pair,
                    self.local(pair.a).surface(),
                    self.local(pair.b).surface(),
                );
                if hit && !active[j] && self.proxies[j].mask != PRESCRIBED {
                    active[j] = true;
                    queue.push(j);
                }
            }
        }
    }

    fn find_roots(&mut self) {
        self.find_roots_with(ACTIVE | STABLE);
    }

    fn find_roots_with(&mut self, moving: u8) {
        if !self.indexed {
            self.publish();
        }
        self.roots.clear();
        self.stats.root_tests = 0;
        self.stats.world_node_tests = self.tree.pairs(moving, &mut |i, j| {
            self.stats.root_tests += 1;
            if self.proxies[i]
                .bounds
                .unwrap()
                .intersects(self.proxies[j].bounds.unwrap())
            {
                self.roots.push((i.min(j), i.max(j)));
            }
        });
        self.roots.sort_unstable();
        self.roots.dedup();
    }

    pub fn pairs_linear(&mut self, bodies: &[BodyOf<impl BodyGeometry>], dt: f64) -> &[Pair] {
        self.prepare(bodies, Motion::Segment(dt));
        for (i, a) in self.proxies.iter().enumerate() {
            let Some(left) = a.bounds else { continue };
            if a.mask == PRESCRIBED {
                continue;
            }
            for (j, b) in self.proxies.iter().enumerate() {
                if j <= i && b.mask != PRESCRIBED {
                    continue;
                }
                let Some(right) = b.bounds else { continue };
                self.stats.root_tests += 1;
                if left.intersects(right) {
                    self.roots.push((i.min(j), i.max(j)));
                }
            }
        }
        self.roots.sort_unstable();
        self.expand(|tree| tree, false)
    }

    fn expand(&mut self, view: impl Fn(&LocalTree) -> &LocalTree, timed: bool) -> &[Pair] {
        self.pairs.clear();
        self.stats.local_node_tests = 0;
        self.stats.leaf_tests = 0;
        self.stats.pruned_roots = 0;
        self.stats.pruned_nodes = 0;
        self.stats.pruned_leaves = 0;
        self.pairs.reserve(self.roots.len());
        let mut kept = 0;
        for i in 0..self.roots.len() {
            let (a, b) = self.roots[i];
            let (x, y) = (&self.proxies[a], &self.proxies[b]);
            let sweeps = [&x.sweep, &y.sweep];
            let mut window = Window::root(timed, &x.sweep, &y.sweep);
            if !matches!(window, Window::Spatial) {
                let Some(common) = window.intersect(
                    sweeps,
                    [x.local.bounds().unwrap(), y.local.bounds().unwrap()],
                    [x.bounds.unwrap(), y.bounds.unwrap()],
                ) else {
                    self.stats.pruned_roots += 1;
                    continue;
                };
                window = common;
            }
            self.roots[kept] = (a, b);
            kept += 1;
            if x.root_is_leaf && y.root_is_leaf {
                self.pairs.push(Pair { a, b, ca: 0, cb: 0 });
                continue;
            }
            let start = self.pairs.len();
            Traversal {
                trees: [view(&x.local), view(&y.local)],
                sweeps,
                bodies: (a, b),
                stats: &mut self.stats,
                output: &mut self.pairs,
            }
            .run(window);
            // 根对已按 (a,b) 排序，只需恢复这一对内部的叶序。
            self.pairs[start..].sort_unstable_by_key(|p| (p.ca, p.cb));
        }
        self.roots.truncate(kept);
        self.pairs.dedup();
        self.stats.candidates = self.pairs.len();
        &self.pairs
    }
}

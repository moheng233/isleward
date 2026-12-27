use std::{collections::HashMap, sync::Arc};

use crate::Body;
use bounds::{Sweep, Window};
use glam::DVec3;
use local::Traversal;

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
    Neighbourhood { margin: f64, duration: f64 },
}

pub(crate) struct Coverage {
    radius: f64,
    remaining: f64,
}

impl Coverage {
    fn new(body: &Body, local: &LocalTree, margin: f64, duration: f64) -> Self {
        let radius = local.bounds().map_or(0., |bb| bb.radius(body.mass.center));
        let mut coverage = Self {
            radius,
            remaining: margin,
        };
        coverage.remaining += coverage.travel(body, duration);
        coverage
    }

    fn travel(&self, b: &Body, dt: f64) -> f64 {
        (b.linear.abs().max_element() + self.radius * b.angular.length()) * dt
    }

    pub(crate) fn covers(&self, b: &Body, dt: f64) -> bool {
        self.travel(b, dt) + crate::precision::RIGID_CONTACT_M <= self.remaining
    }

    pub(crate) fn advance(&mut self, b: &Body, dt: f64) -> bool {
        self.remaining -= self.travel(b, dt);
        self.remaining >= crate::precision::RIGID_CONTACT_M
    }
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
    fn update(&mut self, body: &Body, motion: Motion) {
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
            Motion::Neighbourhood { margin, duration } => Sweep::neighbourhood(
                body,
                Coverage::new(body, &self.local, margin, duration).remaining,
            ),
        };
        self.root_is_leaf = matches!(motion, Motion::Segment(_)) && body.colliders.len() == 1;
        self.bounds = if self.root_is_leaf {
            Some(self.sweep.leaf((&body.colliders[0]).into()))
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

#[derive(Default)]
pub struct BroadPhase {
    spatial_only: bool,
    proxies: Vec<Proxy>,
    compiled: HashMap<u64, LocalTree>,
    tree: DynamicTree<usize>,
    indexed: bool,
    roots: Vec<(usize, usize)>,
    pairs: Vec<Pair>,
    stats: Stats,
    pub(crate) step_stats: StepStats,
    pub(crate) islands: IslandStats,
    pub(crate) executor: Option<bootstarp_tasks::TaskExecutor>,
    pub(crate) substep_dt: f64,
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

    pub(crate) fn segment_bounds(&self, i: usize, body: &Body, dt: f64) -> Option<Aabb> {
        let bounds = self.local(i).surface().bounds()?;
        Some(Sweep::new(body, body.linear, dt).node(bounds))
    }

    pub fn stats(&self) -> Stats {
        self.stats
    }

    pub fn root_pairs(&self) -> &[(usize, usize)] {
        &self.roots
    }

    pub fn set_local(&mut self, id: u64, local: Option<LocalTree>) {
        if let Some(local) = local {
            self.compiled.insert(id, local);
        } else {
            self.compiled.remove(&id);
        }
    }

    fn retire(&mut self, proxy: Proxy) {
        if let Some(leaf) = proxy.leaf {
            self.tree.remove(leaf);
            self.stats.removals += 1;
        }
    }

    fn align(&mut self, bodies: &[Body]) {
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

    fn prepare(&mut self, bodies: &[Body], motion: Motion) {
        self.stats = Stats::default();
        self.roots.clear();
        self.pairs.clear();
        self.indexed = false;
        self.align(bodies);
        for (p, b) in self.proxies.iter_mut().zip(bodies) {
            if !Arc::ptr_eq(p.local.colliders(), &b.colliders) {
                p.reach = None;
                p.local = match self
                    .compiled
                    .get(&b.id)
                    .filter(|t| Arc::ptr_eq(t.colliders(), &b.colliders))
                {
                    Some(local) => local.clone(),
                    None => {
                        self.stats.local_builds += usize::from(!b.colliders.is_empty());
                        LocalTree::new(b.colliders.clone())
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

    pub fn sync(&mut self, bodies: &[Body], dt: f64) {
        self.prepare(bodies, Motion::Segment(dt));
        self.publish();
    }

    // 校正仅用世界树筛选，叶对在实际位姿上重新计算。子步内身份与形状不变。
    pub(crate) fn sync_corrections(&mut self, bodies: &[Body]) {
        if !self.indexed || self.proxies.len() != bodies.len() {
            self.sync(bodies, 0.);
            return;
        }
        for (i, (p, b)) in self.proxies.iter_mut().zip(bodies).enumerate() {
            debug_assert_eq!(p.id, b.id);
            debug_assert!(Arc::ptr_eq(p.local.colliders(), &b.colliders));
            if b.sleeping && p.mask == STABLE && p.sweep.covers_pose(b) {
                continue;
            }
            p.update(b, Motion::Segment(0.));
            p.publish(i, &mut self.tree, &mut self.stats);
        }
    }

    pub(crate) fn translate_index(&mut self, delta: DVec3) {
        self.islands.common_translation = true;
        self.shift_index(delta);
    }

    pub(crate) fn shift_index(&mut self, delta: DVec3) {
        if delta != DVec3::ZERO {
            // 仅平移松包围盒。刻末按实际位姿重建紧界并逐叶校验包含关系。
            self.tree.translate(delta);
            self.indexed = false;
        }
    }

    pub(crate) fn separated_drift(
        &mut self,
        bodies: &[Body],
        dt: f64,
        steps: usize,
        prediction: f64,
    ) -> Option<DVec3> {
        let mut sum = DVec3::ZERO;
        for b in bodies {
            if b.sleeping || b.angular != DVec3::ZERO || !b.prescribed && b.gravity != DVec3::ZERO {
                return None;
            }
            sum += b.linear;
        }
        let frame = sum / bodies.len() as f64;
        let shift = frame * dt;
        if !shift.is_finite() {
            return None;
        }
        // 在同一平移参考系内包住每体整刻的相对轨迹，另计逐子步在世界坐标上累加的舍入。
        let mut drift = 0_f64;
        let roundoff = 8. * f64::EPSILON * (steps as f64 + 1.);
        for b in bodies {
            let travel = (b.linear - frame).abs().max_element() * dt;
            let scale = (b.pose.translation.abs() + b.linear.abs() * dt)
                .max_element()
                .max(1.);
            drift = drift.max(travel + roundoff * scale);
        }
        if drift > crate::CELL {
            return None;
        }
        self.prepare(
            bodies,
            Motion::Neighbourhood {
                margin: prediction + drift,
                duration: 0.,
            },
        );
        self.publish();
        for (i, p) in self.proxies.iter().enumerate() {
            if let Some(bounds) = p.bounds
                && self.any(bounds, |j| j != i)
            {
                return None;
            }
        }
        Some(shift)
    }

    pub(crate) fn predict(&mut self, bodies: &[Body], dt: f64) {
        self.prepare(bodies, Motion::CharacterPrediction(dt));
        self.publish();
    }

    pub(crate) fn repredict(&mut self, i: usize, b: &Body, dt: f64) {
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
        let radius = p
            .local
            .colliders()
            .iter()
            .map(|c| Aabb::from(c).radius(center))
            .fold(0., f64::max);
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

    pub fn pairs(&mut self, bodies: &[Body], dt: f64) -> &[Pair] {
        self.sync(bodies, dt);
        self.query_pairs()
    }

    pub fn query_pairs(&mut self) -> &[Pair] {
        self.find_roots();
        self.expand(|tree| tree, !self.spatial_only)
    }

    pub(crate) fn contact_pairs(&mut self, bodies: &[Body], dt: f64) -> &[Pair] {
        self.sync(bodies, dt);
        self.find_roots();
        self.expand(LocalTree::surface, !self.spatial_only)
    }

    pub(crate) fn nearby_pairs(
        &mut self,
        bodies: &[Body],
        distance: f64,
        duration: f64,
        coverage: &mut Vec<Coverage>,
        reuse_sleeping: bool,
    ) -> (&[Pair], bool) {
        let margin = 0.5 * distance;
        let motion = Motion::Neighbourhood { margin, duration };
        if reuse_sleeping && self.indexed && coverage.len() == bodies.len() {
            // 覆盖记录只在同一刻内有效。中途重查或校正可能把邻域换成瞬时界。
            self.stats = Stats::default();
            for (i, (b, p)) in bodies.iter().zip(&mut self.proxies).enumerate() {
                debug_assert_eq!(b.id, p.id);
                debug_assert!(Arc::ptr_eq(p.local.colliders(), &b.colliders));
                coverage[i] = Coverage::new(b, &p.local, margin, duration);
                if !b.sleeping
                    || p.mask != STABLE
                    || p.root_is_leaf
                    || !p.sweep.same_neighbourhood(b, coverage[i].remaining)
                {
                    p.update(b, motion);
                    p.publish(i, &mut self.tree, &mut self.stats);
                }
                self.stats.proxies += usize::from(p.bounds.is_some());
                self.stats.leaves += b.colliders.len();
            }
        } else {
            self.prepare(bodies, motion);
            coverage.clear();
            coverage.extend(
                bodies
                    .iter()
                    .zip(&self.proxies)
                    .map(|(b, p)| Coverage::new(b, &p.local, margin, duration)),
            );
        }
        if reuse_sleeping {
            self.find_roots_with(ACTIVE);
            if self
                .roots
                .iter()
                .all(|&(a, b)| !bodies[a].sleeping && !bodies[b].sleeping)
            {
                self.islands.isolated_substeps += 1;
                return (self.expand(LocalTree::surface, false), true);
            }
        }
        self.find_roots();
        (self.expand(LocalTree::surface, false), false)
    }

    pub(crate) fn activation_pairs(
        &mut self,
        bodies: &[Body],
        distance: f64,
        reuse_sleeping: bool,
    ) -> impl Iterator<Item = (Pair, &LocalTree, &LocalTree)> {
        self.prepare(
            bodies,
            Motion::Neighbourhood {
                margin: distance * 0.5,
                duration: 0.,
            },
        );
        self.find_roots_with(if reuse_sleeping {
            ACTIVE
        } else {
            ACTIVE | STABLE
        });
        self.expand(LocalTree::surface, false);
        self.pairs
            .iter()
            .map(|&p| (p, self.local(p.a).surface(), self.local(p.b).surface()))
    }

    pub(crate) fn for_each_contact_pair(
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
    pub(crate) fn visit_active(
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

    // 只扩展已承压两体的局部查询，不改变世界树的接触带。
    pub(crate) fn support_pairs(
        &self,
        bodies: &[Body],
        [a, b]: [usize; 2],
        limit: f64,
    ) -> Vec<Pair> {
        let mut pairs = Vec::new();
        let x = Sweep::neighbourhood(&bodies[a], limit);
        let y = Sweep::new(&bodies[b], DVec3::ZERO, 0.);
        Traversal {
            trees: [self.local(a).surface(), self.local(b).surface()],
            sweeps: [&x, &y],
            bodies: (0, 1),
            stats: &mut Stats::default(),
            output: &mut pairs,
        }
        .run(Window::Spatial);
        pairs
    }

    // 此时世界树对应刻末。只扫校正路径，不把真实速度再积分一次。
    pub(crate) fn correction_pairs(
        &self,
        bodies: &[Body],
        indices: &[usize],
        paths: &[Body],
        other_motion: f64,
    ) -> Vec<Pair> {
        let mut pairs = Vec::new();
        let mut stats = Stats::default();
        for (&a, path) in indices.iter().zip(paths) {
            if path.prescribed {
                continue;
            }
            let x = Sweep::new(path, path.linear, 1.);
            let tree = self.local(a).surface();
            let query = x.node(tree.bounds().unwrap()).expanded(other_motion);
            self.any(query, |b| {
                let y = match indices.binary_search(&b) {
                    Ok(i) if !paths[i].prescribed && b <= a => return false,
                    Ok(i) => Sweep::new(&paths[i], paths[i].linear, 1.),
                    Err(_) => Sweep::new(&bodies[b], DVec3::ZERO, 0.),
                };
                Traversal {
                    trees: [tree, self.local(b).surface()],
                    sweeps: [&x, &y],
                    bodies: (a, b),
                    stats: &mut stats,
                    output: &mut pairs,
                }
                .run(Window::Spatial);
                false
            });
        }
        pairs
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

    pub fn pairs_linear(&mut self, bodies: &[Body], dt: f64) -> &[Pair] {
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

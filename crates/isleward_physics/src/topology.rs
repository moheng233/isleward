use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

use glam::IVec3;
use voxel::{BLOCK_SIZE, ModelVersion, Slot, Symbol, model::I3Ops};

type Coord = [i32; 3];
const N: i32 = BLOCK_SIZE as i32;
const AXES: [IVec3; 3] = [IVec3::X, IVec3::Y, IVec3::Z];

const DIRECTIONS: [IVec3; 6] = [
    IVec3::new(-1, 0, 0),
    IVec3::new(1, 0, 0),
    IVec3::new(0, -1, 0),
    IVec3::new(0, 1, 0),
    IVec3::new(0, 0, -1),
    IVec3::new(0, 0, 1),
];

struct LocalComponent {
    root: IVec3,
    cells: Vec<u16>,
}

struct BlockCache {
    slot: Slot,
    labels: Box<[u16]>,
    components: Vec<LocalComponent>,
}

impl BlockCache {
    fn label(&self, local: IVec3) -> Option<u16> {
        if self.labels.is_empty() {
            return Some(0);
        }
        let label = self.labels[local_index(local)];
        (label != u16::MAX).then_some(label)
    }
}

struct Group {
    root: Coord,
    count: usize,
    nodes: Vec<(Coord, usize)>,
}

type Seams = BTreeMap<(Coord, usize), Arc<[(u16, u16)]>>;

#[derive(Default)]
struct Graph {
    blocks: BTreeMap<Coord, Arc<BlockCache>>,
    seams: Seams,
    offsets: BTreeMap<Coord, usize>,
    group_index: Vec<usize>,
    groups: Vec<Group>,
}

pub enum Piece<'a> {
    Block(IVec3, &'a Slot),
    Cell(IVec3, Symbol),
}

#[derive(Clone)]
pub struct Topology {
    model: Arc<ModelVersion>,
    graph: Arc<Graph>,
}

impl Topology {
    pub fn compile(model: &Arc<ModelVersion>, previous: Option<&Topology>) -> Topology {
        if let Some(old) = previous.filter(|old| Arc::ptr_eq(model, &old.model)) {
            return old.clone();
        }
        let mut graph = Graph::default();
        let mut dirty = BTreeSet::new();
        if let Some(old) = previous.filter(|old| model.follows(&old.model)) {
            graph.blocks = old.graph.blocks.clone();
            graph.seams = old.graph.seams.clone();
            for coord in model.dirty_blocks() {
                let key = coord.to_array();
                graph.blocks.remove(&key);
                if let Some(slot) = model.block_slot(coord).filter(|s| !s.is_empty()) {
                    graph.blocks.insert(key, Arc::new(build_block(slot)));
                }
                for (axis, dir) in AXES.iter().enumerate() {
                    dirty.insert((key, axis));
                    dirty.insert(((coord - *dir).to_array(), axis));
                }
            }
        } else {
            model.for_each_block(|coord, slot| {
                if !slot.is_empty() {
                    graph
                        .blocks
                        .insert(coord.to_array(), Arc::new(build_block(slot)));
                    dirty.extend((0..3).map(|axis| (coord.to_array(), axis)));
                }
            });
        }
        for (key, axis) in dirty {
            graph.seams.remove(&(key, axis));
            let neighbor = (IVec3::from(key) + AXES[axis]).to_array();
            if let (Some(a), Some(b)) = (graph.blocks.get(&key), graph.blocks.get(&neighbor)) {
                let edges = seam(a, b, axis);
                if !edges.is_empty() {
                    graph.seams.insert((key, axis), edges.into());
                }
            }
        }
        graph.link();
        Self {
            model: model.clone(),
            graph: Arc::new(graph),
        }
    }

    pub fn len(&self) -> usize {
        self.graph.groups.len()
    }

    pub fn is_empty(&self) -> bool {
        self.graph.groups.is_empty()
    }

    pub fn count(&self, index: usize) -> usize {
        self.graph.groups[index].count
    }

    pub fn cell_count(&self) -> usize {
        self.graph.groups.iter().map(|g| g.count).sum()
    }

    pub fn component(&self, cell: IVec3) -> Option<usize> {
        let key = cell.block().to_array();
        let label = self.graph.blocks.get(&key)?.label(cell.in_block())?;
        Some(self.graph.group_index[self.graph.offsets[&key] + label as usize])
    }

    pub fn root(&self, index: usize) -> IVec3 {
        self.graph.groups[index].root.into()
    }

    pub fn visit(&self, index: usize, mut f: impl FnMut(IVec3, Symbol)) {
        for &(key, local) in &self.graph.groups[index].nodes {
            let block = &self.graph.blocks[&key];
            let base = IVec3::from(key) * N;
            if let Slot::Uniform(full) = block.slot {
                for i in 0..BLOCK_SIZE.pow(3) {
                    f(base + from_local_index(i), full.symbol());
                }
            } else {
                for &i in &block.components[local].cells {
                    let cell = from_local_index(i as usize);
                    f(base + cell, block.slot.read(cell));
                }
            }
        }
    }

    pub fn try_visit_pieces<E>(
        &self,
        index: usize,
        mut visit: impl FnMut(Piece<'_>) -> Result<(), E>,
    ) -> Result<(), E> {
        for &(key, local) in &self.graph.groups[index].nodes {
            let block = &self.graph.blocks[&key];
            let coord = IVec3::from(key);
            if block.components.len() == 1 {
                visit(Piece::Block(coord, &block.slot))?;
                continue;
            }
            for &i in &block.components[local].cells {
                let cell = from_local_index(i as usize);
                visit(Piece::Cell(coord * N + cell, block.slot.read(cell)))?;
            }
        }
        Ok(())
    }
}

pub fn connected(a: Symbol, b: Symbol, offset: IVec3) -> bool {
    if a.is_air() || b.is_air() || !a.is_valid() || !b.is_valid() {
        return false;
    }
    let Some(face) = DIRECTIONS.iter().position(|&d| d == offset) else {
        return false;
    };
    a.state().geometry().axis_sectors()[face] & b.state().geometry().axis_sectors()[face ^ 1] != 0
}

fn build_block(slot: &Slot) -> BlockCache {
    if matches!(slot, Slot::Uniform(_)) {
        return BlockCache {
            slot: slot.clone(),
            labels: Box::default(),
            components: vec![LocalComponent {
                root: IVec3::ZERO,
                cells: Vec::new(),
            }],
        };
    }
    let mut labels = vec![u16::MAX; BLOCK_SIZE.pow(3)];
    let mut components = Vec::new();
    let mut queue = VecDeque::new();
    for start in 0..labels.len() {
        if labels[start] != u16::MAX || slot.read(from_local_index(start)).is_air() {
            continue;
        }
        let component_id = components.len() as u16;
        queue.push_back(start);
        labels[start] = component_id;
        let mut cells = Vec::new();
        let mut root = from_local_index(start).to_array();
        while let Some(index) = queue.pop_front() {
            cells.push(index as u16);
            let local = from_local_index(index);
            root = root.min(local.to_array());
            let symbol = slot.read(local);
            for direction in DIRECTIONS {
                let next = local + direction;
                if next.min_element() < 0 || next.max_element() >= N {
                    continue;
                }
                let next_index = local_index(next);
                if labels[next_index] == u16::MAX && connected(symbol, slot.read(next), direction) {
                    labels[next_index] = component_id;
                    queue.push_back(next_index);
                }
            }
        }
        components.push(LocalComponent {
            root: root.into(),
            cells,
        });
    }
    BlockCache {
        slot: slot.clone(),
        labels: labels.into_boxed_slice(),
        components,
    }
}

fn seam(a: &BlockCache, b: &BlockCache, axis: usize) -> Vec<(u16, u16)> {
    let mut edges = Vec::new();
    for u in 0..N {
        for v in 0..N {
            let r = AXES[(axis + 1) % 3] * u + AXES[(axis + 2) % 3] * v;
            let l = r + AXES[axis] * (N - 1);
            if let (Some(i), Some(j)) = (a.label(l), b.label(r))
                && connected(a.slot.read(l), b.slot.read(r), AXES[axis])
            {
                edges.push((i, j));
                if a.components.len() == 1 && b.components.len() == 1 {
                    return edges;
                }
            }
        }
    }
    edges.sort_unstable();
    edges.dedup();
    edges
}

impl Graph {
    fn link(&mut self) {
        let mut n = 0;
        for (&key, block) in &self.blocks {
            self.offsets.insert(key, n);
            n += block.components.len();
        }
        let mut parent: Vec<_> = (0..n).collect();
        for (&(key, axis), edges) in &self.seams {
            let a = self.offsets[&key];
            let b = self.offsets[&(IVec3::from(key) + AXES[axis]).to_array()];
            for &(i, j) in &**edges {
                union(&mut parent, a + i as usize, b + j as usize);
            }
        }
        let mut groups = BTreeMap::new();
        for (&key, block) in &self.blocks {
            for (i, component) in block.components.iter().enumerate() {
                let root = (IVec3::from(key) * N + component.root).to_array();
                let id = find(&mut parent, self.offsets[&key] + i);
                let g = groups.entry(id).or_insert_with(|| Group {
                    root,
                    count: 0,
                    nodes: Vec::new(),
                });
                g.root = g.root.min(root);
                g.nodes.push((key, i));
                g.count += if block.labels.is_empty() {
                    BLOCK_SIZE.pow(3)
                } else {
                    component.cells.len()
                };
            }
        }
        self.groups = groups.into_values().collect();
        self.groups.sort_unstable_by_key(|g| g.root);
        self.group_index.resize(n, 0);
        for (index, g) in self.groups.iter().enumerate() {
            for &(key, i) in &g.nodes {
                self.group_index[self.offsets[&key] + i] = index;
            }
        }
    }
}

fn union(parent: &mut [usize], a: usize, b: usize) {
    let a = find(parent, a);
    let b = find(parent, b);
    if a != b {
        parent[b] = a;
    }
}

fn find(parent: &mut [usize], mut index: usize) -> usize {
    while parent[index] != index {
        parent[index] = parent[parent[index]];
        index = parent[index];
    }
    index
}

fn local_index(local: IVec3) -> usize {
    local.x as usize + BLOCK_SIZE * (local.y as usize + BLOCK_SIZE * local.z as usize)
}

fn from_local_index(index: usize) -> IVec3 {
    let x = index % BLOCK_SIZE;
    let y = (index / BLOCK_SIZE) % BLOCK_SIZE;
    let z = index / (BLOCK_SIZE * BLOCK_SIZE);
    IVec3::new(x as i32, y as i32, z as i32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;
    use voxel::{Face, MaterialId, Ramp, SHAPE_FACES, STATE_COUNT, Spin, VoxelModel};

    fn covers(s: Symbol, face: usize, sample: Vec3) -> bool {
        SHAPE_FACES[s.shape() as usize].axis[face]
            .iter()
            .any(|tri| {
                let [a, b, c] = tri.vertices;
                let n = (b - a).cross(c - a);
                [(a, b), (b, c), (c, a)]
                    .iter()
                    .all(|&(u, v)| (v - u).cross(sample - u).dot(n) > 0.)
            })
    }

    fn shared_face(a: Symbol, b: Symbol, face: usize) -> bool {
        let n = DIRECTIONS[face].as_vec3();
        let center = Vec3::splat(0.5) + n * 0.5;
        DIRECTIONS.iter().any(|dir| {
            let edge = dir.as_vec3();
            let p = center + 0.375 * edge;
            edge.dot(n) == 0. && covers(a, face, p) && covers(b, face ^ 1, p - n)
        })
    }

    #[test]
    fn every_oriented_pair_matches_triangle_interiors() {
        for a in 0..STATE_COUNT {
            for b in 0..STATE_COUNT {
                let a = Symbol::try_from_raw(a as u16).unwrap();
                let b = Symbol::try_from_raw(b as u16).unwrap();
                for (face, dir) in DIRECTIONS.into_iter().enumerate() {
                    assert_eq!(
                        connected(a, b, dir),
                        shared_face(a, b, face),
                        "{a:?} {b:?} {dir}"
                    );
                }
            }
        }
    }

    fn reference(cells: &BTreeMap<Coord, Symbol>) -> Vec<BTreeSet<Coord>> {
        let mut unseen: BTreeSet<_> = cells.keys().copied().collect();
        let mut groups = Vec::new();
        while let Some(start) = unseen.pop_first() {
            let mut group = BTreeSet::from([start]);
            let mut queue = vec![start];
            while let Some(p) = queue.pop() {
                for (face, dir) in DIRECTIONS.iter().enumerate() {
                    let next = (IVec3::from(p) + *dir).to_array();
                    if unseen.contains(&next) && shared_face(cells[&p], cells[&next], face) {
                        unseen.remove(&next);
                        group.insert(next);
                        queue.push(next);
                    }
                }
            }
            groups.push(group);
        }
        groups
    }

    #[test]
    fn incremental_seams_agree_with_cell_flood_after_changes_and_history_gaps() {
        let mut cells = BTreeMap::new();
        let mut model = VoxelModel::empty();
        let mut last = None;
        let mut seed = 0x91ade44_u32;
        for pass in 0..9 {
            let mut edit = model.begin_edit();
            for x in -36..-27 {
                for y in -4..5 {
                    for z in 29..35 {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        if pass != 0 && seed % 7 != 0 {
                            continue;
                        }
                        let id = if seed & 8 == 0 {
                            (seed >> 10) as usize % STATE_COUNT
                        } else {
                            (seed & 1) as usize
                        };
                        let s = Symbol::try_from_raw(id as u16).unwrap();
                        let p = [x, y, z];
                        edit.set(p.into(), s).unwrap();
                        if s.is_air() {
                            cells.remove(&p);
                        } else {
                            cells.insert(p, s);
                        }
                    }
                }
            }
            edit.publish();
            let version = model.snapshot();
            let graph = Topology::compile(&version, last.as_ref());
            let expected = reference(&cells);
            assert_eq!(graph.len(), expected.len());
            assert_eq!(graph.cell_count(), cells.len());
            for (i, positions) in expected.iter().enumerate() {
                assert_eq!(graph.root(i).to_array(), *positions.first().unwrap());
                let mut actual = BTreeSet::new();
                graph.visit(i, |p, s| {
                    assert_eq!(graph.component(p), Some(i));
                    assert_eq!(s, cells[&p.to_array()]);
                    assert!(actual.insert(p.to_array()));
                });
                assert_eq!(&actual, positions);
            }
            if pass != 4 {
                last = Some(graph);
            }
        }
    }

    fn model_with(points: &[(IVec3, Symbol)]) -> VoxelModel {
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        for &(point, symbol) in points {
            edit.set(point, symbol).unwrap();
        }
        edit.publish();
        model
    }

    #[test]
    fn connected_uses_four_sector_positive_area() {
        let cube = Symbol::cube(1);
        let ramp = Symbol::new(
            Ramp::builder()
                .base(Face::NegX)
                .spin(Spin::Deg0)
                .build()
                .id(),
            MaterialId(1),
        );
        assert!(connected(cube, cube, IVec3::X));
        assert!(!connected(cube, cube, IVec3::new(1, 1, 0)));
        assert!(!connected(ramp, ramp, IVec3::X));
    }

    #[test]
    fn block_cache_handles_negative_coordinates_and_cross_block_split() {
        let cube = Symbol::cube(1);
        let points = [
            (IVec3::new(-33, 0, 0), cube),
            (IVec3::new(-32, 0, 0), cube),
            (IVec3::new(-1, 0, 0), cube),
            (IVec3::new(0, 0, 0), cube),
        ];
        let mut model = model_with(&points);
        let first = model.snapshot();
        let initial = Topology::compile(&first, None);
        assert_eq!(initial.len(), 2);
        assert_eq!(initial.cell_count(), 4);
        {
            let mut edit = model.begin_edit();
            edit.set(IVec3::new(-32, 0, 0), Symbol::AIR).unwrap();
            edit.publish();
        }
        let second = model.snapshot();
        let incremental = Topology::compile(&second, Some(&initial));
        let full = Topology::compile(&second, None);
        assert_eq!(incremental.len(), full.len());
        assert_eq!(incremental.cell_count(), full.cell_count());
        assert_eq!(incremental.root(0), full.root(0));
        assert_eq!(incremental.root(1), full.root(1));
        assert_eq!(incremental.component(IVec3::new(-33, 0, 0)), Some(0));
        assert_eq!(incremental.component(IVec3::new(-1, 0, 0)), Some(1));
    }

    #[test]
    fn block_cache_keeps_local_components_and_visit_symbols() {
        let cube = Symbol::cube(1);
        let model = model_with(&[
            (IVec3::new(31, 0, 0), cube),
            (IVec3::new(32, 0, 0), cube),
            (IVec3::new(31, 1, 0), cube),
        ]);
        let topology = Topology::compile(&model.snapshot(), None);
        assert_eq!(topology.len(), 1);
        assert_eq!(topology.count(0), 3);
        let mut cells = Vec::new();
        topology.visit(0, |cell, symbol| cells.push((cell, symbol)));
        cells.sort_unstable_by_key(|(cell, _)| cell.to_array());
        assert_eq!(cells.len(), 3);
        assert!(cells.iter().all(|(_, symbol)| *symbol == cube));
    }
}

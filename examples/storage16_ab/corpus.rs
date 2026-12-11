//! 均为实体局部坐标。真值只来自旧 ModelVersion，不调用 storage16。
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use voxel::{Aabb, I3, ModelVersion, Shape, Symbol, VoxelModel};

pub const SEED: u32 = 24301;
pub const ENTITIES: usize = 5;
pub const NAMES: [&str; 4] = [
    "scatter_hole",
    "same_leaf_brush",
    "runway_3782",
    "batch_build",
];
pub const SCANS: [&str; 2] = ["six_neighbors", "wide_x_major"];
pub const BASIS: u64 = 0xcbf29ce484222325;
pub const fn word(h: u64, w: u64) -> u64 {
    (h ^ w).wrapping_mul(0x100000001b3)
}
pub fn xyz(mut h: u64, p: I3) -> u64 {
    for n in p.to_array() {
        h = word(h, n as u32 as u64);
    }
    h
}
fn full(material: u8) -> Symbol {
    Symbol::new(Shape::Full as u8, material)
}

pub fn box_points(b: Aabb, mut f: impl FnMut(I3)) {
    for z in b.min.z..=b.max.z {
        for y in b.min.y..=b.max.y {
            for x in b.min.x..=b.max.x {
                f(I3::new(x, y, z));
            }
        }
    }
}
pub fn chunk_key(p: I3, edge: i32) -> [i32; 3] {
    p.to_array().map(|n| n.div_euclid(edge))
}
fn brick_bit(p: I3) -> u64 {
    let [x, y, z] = p.to_array().map(|n| n.rem_euclid(16) / 4);
    1 << (x + 4 * y + 16 * z)
}

pub enum Commands {
    Set(Vec<(I3, Symbol)>),
    Fill(Aabb, Symbol),
}
impl Commands {
    pub fn visit(&self, mut f: impl FnMut(I3, Symbol)) {
        match self {
            Self::Set(points) => {
                for &(p, s) in points {
                    f(p, s);
                }
            }
            Self::Fill(b, s) => box_points(*b, |p| f(p, *s)),
        }
    }
    pub fn digest(&self, mut read: impl FnMut(I3) -> Symbol) -> u64 {
        let mut h = BASIS;
        self.visit(|p, _| h = word(h, read(p).0 as u64));
        h
    }
    pub fn apply32(&self, e: &mut voxel::ModelEdit<'_>) {
        match self {
            Self::Set(writes) => {
                for &(p, s) in writes {
                    e.set(p, s).expect("真实负载超过旧模型符号表");
                }
            }
            Self::Fill(b, s) => e.fill(b.min, b.max, *s).expect("真实填充超过旧模型符号表"),
        }
    }
}

pub struct Request {
    pub round: usize,
    pub kind: usize,
    pub entity: usize,
    pub tx: u64,
    pub cmds: Commands,
    pub base: u64,
    pub target: u64,
    pub old_hash: u64,
    pub new_hash: u64,
    pub input_hash: u64,
    pub writes: usize,
    pub dirty: Vec<([i32; 3], u64)>,
    pub dirty32: Vec<[i32; 3]>,
}

struct Rng(u32);
impl Rng {
    fn range(&mut self, low: i32, high_exclusive: i32) -> i32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        low + ((u64::from(self.0) * (high_exclusive - low) as u64) >> 32) as i32
    }
}

// 每次挖一个尚未挖过的固定种子坐标；由真实旧模型拒绝采样到空气的点。
fn scatter(rng: &mut Rng, source: &ModelVersion, used: &mut BTreeSet<[i32; 3]>) -> Commands {
    loop {
        let p = I3::new(
            rng.range(-1810, 1811),
            rng.range(-1360, 1361),
            rng.range(-10, 11),
        );
        if (p.x.abs() > 128 || p.y.abs() > 128)
            && !source.symbol_at(p).is_air()
            && used.insert(p.to_array())
        {
            return Commands::Set(vec![(p, Symbol::AIR)]);
        }
    }
}
// 一个飞机 Chunk16 内的 64 个独立砖，各取一点；8 遍反复覆盖，共 512 次 set。
fn brush(round: usize) -> Commands {
    let mut writes = Vec::with_capacity(512);
    for pass in 0..8 {
        for i in 0..64 {
            let p = I3::new(
                -16 + 4 * (i % 4) + (i / 16) % 4,
                -16 + 4 * ((i / 4) % 4) + i % 4,
                4 * (i / 16) + (i / 4) % 4,
            );
            let mat = if (pass + round / 4) % 2 == 0 { 29 } else { 30 };
            writes.push((p, full(mat)));
        }
    }
    Commands::Set(writes)
}

pub struct Corpus {
    pub requests: Vec<Request>,
    pub input_hash: u64,
    pub neighbors: Vec<(usize, I3)>,
    pub scan_answers: [(usize, u64); 2],
}

impl Corpus {
    pub fn build(source: &[VoxelModel; ENTITIES], rounds: usize) -> Self {
        let mut models = source.clone(); // VoxelModel 克隆共享不可变根；编辑使用原来的 32³ CoW。
        let original_island = source[0].snapshot();
        let mut requests = Vec::with_capacity(rounds * NAMES.len());
        let mut rng = Rng(SEED);
        let mut used = BTreeSet::new();
        let mut input = BASIS;
        for round in 0..rounds {
            let patch = Aabb {
                min: I3::new(-31, -30, 23),
                max: I3::new(30, 30, 23),
            };
            let batch = Aabb {
                min: I3::new(256, -288, 64),
                max: I3::new(319, -241, 79),
            };
            let entries = [
                (0, scatter(&mut rng, &original_island, &mut used)),
                (1 + round % 4, brush(round)),
                (
                    0,
                    Commands::Fill(patch, full(if round % 2 == 0 { 31 } else { 23 })),
                ),
                (
                    0,
                    Commands::Fill(batch, full(if round % 2 == 0 { 26 } else { 27 })),
                ),
            ];
            for (kind, (entity, cmds)) in entries.into_iter().enumerate() {
                let tx = requests.len() as u64 + 1;
                let old = models[entity].snapshot();
                let mut e = models[entity].begin_edit();
                cmds.apply32(&mut e);
                e.publish();
                let new = models[entity].snapshot();
                let mut bits = BTreeMap::<[i32; 3], u64>::new();
                let mut blocks = BTreeSet::new();
                let (mut old_hash, mut new_hash) = (BASIS, BASIS);
                let mut input_hash = word(word(BASIS, entity as u64), tx);
                let mut writes = 0;
                cmds.visit(|p, s| {
                    let (a, b) = (old.symbol_at(p), new.symbol_at(p));
                    writes += 1;
                    input_hash = word(xyz(input_hash, p), u64::from(s.0));
                    old_hash = word(old_hash, a.0 as u64);
                    new_hash = word(new_hash, b.0 as u64);
                    if a != b {
                        *bits.entry(chunk_key(p, 16)).or_default() |= brick_bit(p);
                        blocks.insert(chunk_key(p, 32));
                    }
                });
                assert!(
                    !bits.is_empty() && new.version() == old.version() + 1,
                    "负载退化为无净变化 {tx}"
                );
                if kind == 2 {
                    assert_eq!(writes, 3782);
                    assert_eq!(bits.len(), 16);
                    assert_eq!(bits.values().map(|m| m.count_ones()).sum::<u32>(), 256);
                    assert_eq!(blocks.len(), 4);
                }
                if kind == 1 {
                    assert_eq!((writes, bits.len()), (512, 1));
                }
                if kind == 3 {
                    assert_eq!((writes, bits.len()), (49152, 12));
                }
                input = word(input, input_hash);
                requests.push(Request {
                    round,
                    kind,
                    entity,
                    tx,
                    cmds,
                    base: old.version(),
                    target: new.version(),
                    old_hash,
                    new_hash,
                    input_hash,
                    writes,
                    dirty: bits.into_iter().collect(),
                    dirty32: blocks.into_iter().collect(),
                });
            }
        }
        let mut nrng = Rng(SEED ^ 0xa1f04c);
        let neighbors = (0..8192)
            .map(|i| {
                let entity = if i % 4 == 0 { 1 + (i / 4) % 4 } else { 0 };
                let p = if entity == 0 {
                    I3::new(
                        nrng.range(-1900, 1901),
                        nrng.range(-1380, 1381),
                        nrng.range(-64, 56),
                    )
                } else {
                    I3::new(nrng.range(-36, 37), nrng.range(-41, 49), nrng.range(-8, 15))
                };
                (entity, p)
            })
            .collect::<Vec<_>>();
        let final32 = models.each_ref().map(|m| m.snapshot());
        let scan_answers =
            [0, 1].map(|kind| run_scan(kind, &neighbors, |i, p| final32[i].symbol_at(p)));
        Self {
            requests,
            input_hash: input,
            neighbors,
            scan_answers,
        }
    }
}

pub fn run_scan(
    kind: usize,
    neighbors: &[(usize, I3)],
    mut at: impl FnMut(usize, I3) -> Symbol,
) -> (usize, u64) {
    let (mut count, mut digest) = (0, BASIS);
    let mut visit = |i, p| {
        digest = word(digest, at(i, p).0 as u64);
        count += 1;
    };
    if kind == 0 {
        for &(i, p) in neighbors {
            for d in [I3::X, -I3::X, I3::Y, -I3::Y, I3::Z, -I3::Z] {
                visit(i, p + d);
            }
        }
    } else {
        // 稠密连续扫描，不用步长冒充全扫描；岛窗口跨 Sector/Region，包含跑道与塔。
        for i in 0..ENTITIES {
            let b = if i == 0 {
                Aabb {
                    min: I3::new(-256, -128, 8),
                    max: I3::new(255, 127, 31),
                }
            } else {
                Aabb {
                    min: I3::new(-36, -48, -8),
                    max: I3::new(35, 47, 15),
                }
            };
            box_points(b, |p| visit(i, p));
        }
    }
    (count, digest)
}

// 按每个非空旧块的 8 个八分体各取 2 个不对称点；先排序，绝不把哈希表迭代顺序当回放输入。
pub fn probe_source(source: &ModelVersion, mut read: impl FnMut(I3) -> Symbol) -> u64 {
    let mut keys = Vec::new();
    source.for_each_block(|b, _| keys.push(b.to_array()));
    keys.sort_unstable();
    let mut h = BASIS;
    for key in keys {
        let base = I3::from_array(key) * 32;
        h = xyz(h, base);
        for z in [0, 16] {
            for y in [0, 16] {
                for x in [0, 16] {
                    let start = base + I3::new(x, y, z);
                    for d in [I3::new(1, 5, 11), I3::new(14, 10, 2)] {
                        let p = start + d;
                        let value = read(p);
                        assert_eq!(value, source.symbol_at(p), "真实 fixture 导入错位于 {p:?}");
                        h = word(h, value.0 as u64);
                    }
                }
            }
        }
    }
    h
}

pub fn legacy_leases<'a>(roots: impl IntoIterator<Item = &'a Arc<ModelVersion>>) -> (usize, usize) {
    let mut unique = std::collections::HashMap::new();
    for root in roots {
        root.for_each_block(|_, s| {
            if let Some(id) = s.chunk_lease_identity() {
                unique.entry(id).or_insert_with(|| s.retained_chunk_bytes());
            }
        });
    }
    (unique.len(), unique.values().sum())
}

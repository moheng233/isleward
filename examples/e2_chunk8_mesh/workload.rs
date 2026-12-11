//! 默认岛和机械回放实体 0 的固定 CPU halo。采样不使用 GPU 结果。
#[allow(dead_code, unused_imports)]
#[path = "../../crates/voxel_render/examples/mechanical_replay/workload.rs"]
mod frozen;

use glam::{DVec3, IVec3};
use std::collections::{HashMap, HashSet};
use voxel::{ModelVersion, SHAPE_TEMPLATES, Shape, Slot, Symbol};

pub const SEED: u32 = 24_301;
/// 中心 8³ 的非空气格数达到此值即为密集；不按表面或网格数分组。
pub const DENSE_MIN: u16 = 128;
pub const SAMPLE_RULE: &str = "按坐标排序非空32³存储块；岛取固定种子的无放回仿射排列前8192个Chunk8，船遍历全候选；主批保留XYZ跨Node16实心接触对与船体斜面，按密/稀尽量均衡填充，库存不足的一组取完后由另一组补足；独立子批在各组按同一排名取100，船体各组若有斜面则保留一个，子批不强制跨界";
const ISLAND_SEED: u64 = 0xbdea_ee04_715c_0000 ^ SEED as u64;
const SHIP_SEED: u64 = 0x9432_8ee1_fcd5_0000 ^ SEED as u64;
const SHIP_FIXTURE: u64 = 0x16aa_554d_a563_5d15;
const ISLAND_LIMIT: usize = 8192;
const FULL: u8 = Shape::Full as u8;
const OFFSETS: [usize; 3] = [1, 10, 100];
const AXES: [IVec3; 3] = [IVec3::X, IVec3::Y, IVec3::Z];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Density {
    Sparse,
    Dense,
}

impl Density {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sparse => "sparse",
            Self::Dense => "dense",
        }
    }
}

#[derive(Clone)]
pub struct Halo {
    pub coord: IVec3,
    /// 10³，索引 x+10*y+100*z，中心为每轴 [1,8]。
    pub raw: [u16; 1000],
    pub group: Density,
    pub occupancy: u16,
    /// 普查口径：Full 朝非 Full 的面数，方向为 -X,+X,-Y,+Y,-Z,+Z。
    pub axis_faces: [u16; 6],
    /// 同口径、同方向的贪婪 quad 数；u=(axis+1)%3，v=(axis+2)%3。
    pub axis_quads: [u16; 6],
    pub slope_voxels: u16,
    /// 所有中心非 Full 形状的未裁剪模板三角数，不代表精确可见轴面。
    pub template_triangles: u16,
}

pub struct Batch {
    pub id: &'static str,
    pub primary: bool,
    /// 船：冻结回放全世界 initial_hash；岛：种子、AABB、非空块数、占据数的 FNV-1a。
    pub fixture: u64,
    /// 按实际顺序，对每块 XYZ i32 LE 后接 1000 个 u16 LE 做 FNV-1a。
    pub fingerprint: u64,
    pub chunks: Vec<Halo>,
    pub seed: u32,
    pub sample_seed: u64,
    /// 私有候选排名的初始扫描数和其中表面、密集表面的数量；不含岛体额外配对邻居。
    pub candidate_count: usize,
    pub surface_candidates: usize,
    pub dense_candidates: usize,
    /// 按 X/Y/Z 计数。相邻已选表面块跨 Node16 且共享至少一对相邻 Full 体素。
    pub cross_node_pairs: [usize; 3],
}

fn require(ok: bool, message: impl FnOnce() -> String) -> crate::Result<()> {
    if ok { Ok(()) } else { Err(message().into()) }
}

struct Fnv(u64);
impl Fnv {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn add(&mut self, bytes: impl IntoIterator<Item = u8>) {
        for b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    fn grid(&mut self, p: IVec3) {
        for n in p.to_array() {
            self.add(n.to_le_bytes());
        }
    }
}

fn full(raw: u16) -> bool {
    Symbol(raw).shape() == FULL
}

fn local(coord: IVec3, snapshot: &ModelVersion) -> [u16; 1000] {
    // 10³ 盒至多跨八个旧 32³ 槽；每槽查询一次，循环只读槽内格。
    let origin = coord * 8 - IVec3::ONE;
    let span = IVec3::splat(32);
    let lo = origin.div_euclid(span);
    let hi = (origin + IVec3::splat(9)).div_euclid(span);
    let mut data = [0; 1000];
    for bz in lo.z..=hi.z {
        for by in lo.y..=hi.y {
            for bx in lo.x..=hi.x {
                let block = IVec3::new(bx, by, bz);
                let Some(slot) = snapshot.block_slot(block).filter(|s| !s.is_empty()) else {
                    continue;
                };
                let base = block * 32 - origin;
                let min = base.max(IVec3::ZERO);
                let max = (base + IVec3::splat(32)).min(IVec3::splat(10));
                for z in min.z..max.z {
                    for y in min.y..max.y {
                        for x in min.x..max.x {
                            data[(x + 10 * y + 100 * z) as usize] =
                                slot.read(IVec3::new(x, y, z) - base).0;
                        }
                    }
                }
            }
        }
    }
    data
}

fn greedy(mut bits: u64) -> u16 {
    let mut n = 0;
    while bits != 0 {
        let start = bits.trailing_zeros();
        let width = (bits >> start).trailing_ones().min(8 - start % 8);
        let mut run = ((1u64 << width) - 1) << start;
        while bits & run == run && run != 0 {
            bits &= !run;
            run <<= 8;
        }
        n += 1;
    }
    n
}

fn surface(snapshot: &ModelVersion, coord: IVec3, island: bool) -> Option<Halo> {
    let raw = local(coord, snapshot);
    for &r in &raw {
        let s = Symbol(r);
        assert!(
            s.is_air()
                || (r & 0xe000 == 0 && s.shape() != 0 && Shape::from_u8(s.shape()).is_some())
        );
        assert!(!island || s.is_air() || full(r));
    }
    let mut masks = [[0u64; 8]; 6];
    let (mut occupancy, mut slope_voxels, mut template_triangles) = (0, 0, 0);
    for z in 0..8 {
        for y in 0..8 {
            for x in 0..8 {
                let i = 111 + x + 10 * y + 100 * z;
                let s = Symbol(raw[i]);
                if s.is_air() {
                    continue;
                }
                occupancy += 1;
                if s.shape() != FULL {
                    slope_voxels += 1;
                    template_triangles +=
                        SHAPE_TEMPLATES[s.shape() as usize].triangles.len() as u16;
                    continue;
                }
                let xyz = [x, y, z];
                for (a, stride) in OFFSETS.into_iter().enumerate() {
                    let bit = 1u64 << (xyz[(a + 1) % 3] + 8 * xyz[(a + 2) % 3]);
                    for (sign, j) in [i - stride, i + stride].into_iter().enumerate() {
                        if !full(raw[j]) {
                            masks[2 * a + sign][xyz[a]] |= bit;
                        }
                    }
                }
            }
        }
    }
    if slope_voxels == 0 && masks.iter().flatten().all(|&m| m == 0) {
        return None;
    }
    Some(Halo {
        coord,
        raw,
        group: if occupancy >= DENSE_MIN {
            Density::Dense
        } else {
            Density::Sparse
        },
        occupancy,
        axis_faces: masks.map(|m| m.into_iter().map(|bits| bits.count_ones() as u16).sum()),
        axis_quads: masks.map(|m| m.into_iter().map(greedy).sum()),
        slope_voxels,
        template_triangles,
    })
}

fn contact(halo: &Halo, axis: usize) -> bool {
    // 低坐标块正边界的实心格和正侧 halo 同时为 Full。
    let step = OFFSETS[axis];
    let u = OFFSETS[(axis + 1) % 3];
    let v = OFFSETS[(axis + 2) % 3];
    (1..=8).any(|a| {
        (1..=8).any(|b| {
            let i = 8 * step + a * u + b * v;
            full(halo.raw[i]) && full(halo.raw[i + step])
        })
    })
}

struct Catalog {
    island: bool,
    seed: u64,
    fixture: u64,
    considered: usize,
    sampled_surface: usize,
    sampled_dense: usize,
    ranked: Vec<Halo>,
    forced: Vec<usize>,
}

fn source(snapshot: &ModelVersion, island: bool, fixture: u64) -> crate::Result<Catalog> {
    let seed = if island { ISLAND_SEED } else { SHIP_SEED };
    let mut blocks = Vec::new();
    snapshot.for_each_block(|p, slot| {
        if !slot.is_empty() {
            blocks.push(p);
            if island && let Slot::Chunk(chunk) = slot {
                for id in 0..=u8::MAX {
                    if let Some(s) = chunk.symbol_of_slot(id) {
                        assert!(s.is_air() || (s.0 & 0xe000 == 0 && s.shape() == FULL));
                    }
                }
            }
        }
    });
    blocks.sort_unstable_by_key(|p| p.to_array());
    let universe = blocks.len() * 64;
    let considered = if island {
        ISLAND_LIMIT.min(universe)
    } else {
        universe
    };
    let fixture = if island {
        let occupied = snapshot.occupied_voxels();
        let sectors = blocks
            .iter()
            .map(|p| p.div_euclid(IVec3::splat(8)))
            .collect::<HashSet<_>>();
        require(
            (occupied, blocks.len(), sectors.len()) == (355_311_360, 20_742, 316),
            || {
                format!(
                    "默认岛固定统计不匹配：体素 {occupied}、块 {}、Sector {}",
                    blocks.len(),
                    sectors.len()
                )
            },
        )?;
        let aabb = snapshot.aabb().unwrap();
        let mut h = Fnv::new();
        h.add(SEED.to_le_bytes());
        h.grid(aabb.min);
        h.grid(aabb.max);
        h.add((blocks.len() as u64).to_le_bytes());
        h.add(occupied.to_le_bytes());
        h.0
    } else {
        fixture
    };

    // 奇乘数和加数由不同 seed 半字及固定常量派生；2^k 上是一一映射。
    // 丢弃 padding 后取前 considered 个，始终无放回，且无哈希表遍历顺序依赖。
    let modulus = universe.next_power_of_two() as u64;
    let multiplier = seed.rotate_right(32) | 1;
    let increment = seed ^ 0x9e37_79b9_7f4a_7c15;
    let mut ranked = Vec::new();
    let mut index = HashMap::new();
    for i in (0..modulus)
        .map(|n| ((n.wrapping_mul(multiplier).wrapping_add(increment)) & (modulus - 1)) as usize)
        .filter(|&i| i < universe)
        .take(considered)
    {
        let sub = i % 64;
        let p = blocks[i / 64] * 4
            + IVec3::new((sub % 4) as i32, (sub / 4 % 4) as i32, (sub / 16) as i32);
        if let Some(h) = surface(snapshot, p, island) {
            index.insert(p, ranked.len());
            ranked.push(h);
        }
    }
    let sampled_surface = ranked.len();
    let sampled_dense = ranked.iter().filter(|h| h.group == Density::Dense).count();
    require(island || sampled_surface == 1138, || {
        format!("冻结船体表面 Chunk8 不等于 1138：{sampled_surface}")
    })?;

    // 按轴先保留真实相邻对。岛的配对邻居可在初始候选之外；最多再加入三个坐标。
    let mut forced = Vec::new();
    for (axis, d) in AXES.into_iter().enumerate() {
        let mut pair = None;
        for i in 0..sampled_surface {
            let a = &ranked[i];
            if a.coord[axis].rem_euclid(2) != 1 || !contact(a, axis) {
                continue;
            }
            let p = a.coord + d;
            if let Some(&j) = index.get(&p) {
                pair = Some((i, j));
                break;
            }
            if island && let Some(h) = surface(snapshot, p, true) {
                let j = ranked.len();
                index.insert(p, j);
                ranked.push(h);
                pair = Some((i, j));
                break;
            }
        }
        let (i, j) = pair.ok_or_else(|| {
            format!("找不到真实跨 Node16 实心接触对：island={island}, axis={axis}")
        })?;
        for k in [i, j] {
            if !forced.contains(&k) {
                forced.push(k);
            }
        }
    }
    if !island {
        let slope = ranked
            .iter()
            .position(|h| h.slope_voxels != 0)
            .ok_or("冻结船体无斜面")?;
        if !forced.contains(&slope) {
            forced.push(slope);
        }
    }
    Ok(Catalog {
        island,
        seed,
        fixture,
        considered,
        sampled_surface,
        sampled_dense,
        ranked,
        forced,
    })
}

impl Catalog {
    fn batch(&self, id: &'static str, n: usize, group: Option<Density>) -> crate::Result<Batch> {
        let mut selected = if let Some(group) = group {
            self.ranked
                .iter()
                .position(|h| h.group == group && h.slope_voxels != 0)
                .into_iter()
                .collect::<Vec<_>>()
        } else {
            self.forced.clone()
        };
        let count = |density| self.ranked.iter().filter(|h| h.group == density).count();
        let (dense, sparse) = (count(Density::Dense), count(Density::Sparse));
        let target_dense = match group {
            Some(Density::Dense) => n,
            Some(Density::Sparse) => 0,
            None => (n / 2).max(n.saturating_sub(sparse)).min(dense),
        };
        require(dense >= target_dense && sparse >= n - target_dense, || {
            format!(
                "{id} 候选不足：密 {dense}／稀 {sparse}，需密 {target_dense}／稀 {}",
                n - target_dense
            )
        })?;
        let mut remaining = [n - target_dense, target_dense];
        let mut seen = HashSet::new();
        for &i in &selected {
            remaining[self.ranked[i].group as usize] -= 1;
            seen.insert(i);
        }
        for (i, h) in self.ranked.iter().enumerate() {
            let count = &mut remaining[h.group as usize];
            if *count != 0 && seen.insert(i) {
                *count -= 1;
                selected.push(i);
            }
        }
        assert_eq!(remaining, [0, 0]);
        assert_eq!(selected.len(), n);
        let chunks = selected
            .into_iter()
            .map(|i| self.ranked[i].clone())
            .collect::<Vec<_>>();
        let coords = chunks.iter().map(|h| h.coord).collect::<HashSet<_>>();
        assert_eq!(coords.len(), n);
        let mut cross_node_pairs = [0; 3];
        let mut h = Fnv::new();
        for chunk in &chunks {
            h.grid(chunk.coord);
            for raw in chunk.raw {
                h.add(raw.to_le_bytes());
            }
            for (axis, d) in AXES.into_iter().enumerate() {
                if chunk.coord[axis].rem_euclid(2) == 1
                    && coords.contains(&(chunk.coord + d))
                    && contact(chunk, axis)
                {
                    cross_node_pairs[axis] += 1;
                }
            }
        }
        if group.is_none() {
            assert!(target_dense > 0 && target_dense < n);
            assert!(cross_node_pairs.into_iter().all(|c| c > 0));
            assert!(self.island || chunks.iter().any(|h| h.slope_voxels != 0));
        }
        Ok(Batch {
            id,
            primary: group.is_none(),
            fixture: self.fixture,
            fingerprint: h.0,
            chunks,
            seed: SEED,
            sample_seed: self.seed,
            candidate_count: self.considered,
            surface_candidates: self.sampled_surface,
            dense_candidates: self.sampled_dense,
            cross_node_pairs,
        })
    }
}

/// 四个主批在前，四个单密度诊断子批在后。子批并非与主批互斥的抽样。
pub fn real_batches() -> crate::Result<Vec<Batch>> {
    let island = isleward::demo::island::world(SEED, DVec3::ZERO)
        .entities
        .into_iter()
        .next()
        .ok_or("默认岛生成器未返回首实体")?
        .model
        .snapshot();
    let terrain = source(&island, true, 0)?;
    drop(island);
    let world = frozen::World::new(u64::from(SEED))?;
    let ship_hash = world.initial_hash();
    require(
        world.models.len() == 31 && ship_hash == SHIP_FIXTURE,
        || format!("冻结机械回放指纹不匹配：{ship_hash:016x}"),
    )?;
    let ship = source(&world.models[0].snapshot(), false, ship_hash)?;
    Ok(vec![
        terrain.batch("island-100", 100, None)?,
        terrain.batch("island-1000", 1000, None)?,
        ship.batch("ship-100", 100, None)?,
        ship.batch("ship-1000", 1000, None)?,
        terrain.batch("island-dense-100", 100, Some(Density::Dense))?,
        terrain.batch("island-sparse-100", 100, Some(Density::Sparse))?,
        ship.batch("ship-dense-100", 100, Some(Density::Dense))?,
        ship.batch("ship-sparse-100", 100, Some(Density::Sparse))?,
    ])
}

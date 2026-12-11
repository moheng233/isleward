//! 单写者、整数逻辑 tick 驱动的机械舱回放；模型坐标单位为格，位姿/相机单位为米。
//! 不持有渲染资源，不读取墙钟、帧率、可见性或 GPU 回执。
use crate::Result;
use glam::IVec3;
use voxel::{ModelEdit, Shape, Symbol, VoxelModel};

#[path = "workload/geometry.rs"]
mod geometry;
#[path = "workload/motion.rs"]
mod trajectory;
pub use trajectory::{FOV_Y_DEG, Motion, motion};

const ENTITIES: usize = 31;
const PIVOT: IVec3 = IVec3::splat(16);
type VoxelResult<T> = std::result::Result<T, voxel::EditError>;

pub struct World {
    pub models: Vec<VoxelModel>,
    seed: u64,
    initial: u64,
    panels: Vec<Panel>,
    // 三段连续池分别位于外舷/顶板、穿舱隔板、运动桁架。每批都从三段取样。
    exterior_end: usize,
    cabin_end: usize,
}

pub struct Edit {
    pub entities: Vec<usize>,
    /// 真实写事务中的实体、格、旧/新符号。用于逐字节公平性证明，不通过摘要反推。
    pub writes: Vec<(usize, IVec3, Symbol, Symbol)>,
    /// 去重净变化的 (entity, floor(local_voxel / 4)) 数，不是 32³ Cell 数。
    pub bricks: u32,
    /// 实际由非空气变空气、由空气变非空气的格数；换形不重复算入二者。
    pub removed: u32,
    pub placed: u32,
    /// 非空→不同非空，以及前/后至少一侧是 45° 坡的格数（每格最多计一次）。
    pub replaced: u32,
    pub slopes: u32,
    pub hash: u64,
}

/// 稳定的有序 word 哈希。按协议显式提供整数、带符号局部坐标和 IEEE 位，不依赖
/// HashMap 遍历顺序/平台 Hasher/地址。它是回放指纹，不是加密摘要。
struct Digest(u64);
impl Digest {
    fn new(tag: u64) -> Self {
        Self(0xcbf2_9ce4_8422_2325 ^ tag)
    }
    fn add(&mut self, word: u64) {
        self.0 = (self.0 ^ word).wrapping_mul(0x0000_0100_0000_01b3);
        self.0 ^= self.0 >> 32;
    }
    fn grid(&mut self, p: IVec3) {
        for c in p.to_array() {
            self.add(u64::from(c as u32));
        }
    }
}

/// 每个检修件占三个互异 Brick4：互斥的两条镶板，以及常驻的可替换斜面楔。
/// u/v 是两个正单位格向量，origin 的相应两轴都对齐 4；背后的结构是永久几何。
#[derive(Clone, Copy)]
struct Panel {
    entity: usize,
    origin: IVec3,
    u: IVec3,
    v: IVec3,
}
impl Panel {
    fn sites(self) -> impl Iterator<Item = (IVec3, usize, i32)> {
        (0..3).flat_map(move |brick| {
            (0..2).flat_map(move |v| {
                (0..3).map(move |u| {
                    (
                        self.origin + self.u * (brick as i32 * 4 + u) + self.v * v,
                        brick,
                        v,
                    )
                })
            })
        })
    }
    fn symbol(brick: usize, row: i32, right: bool) -> Symbol {
        if brick < 2 && brick != usize::from(right) {
            return Symbol::AIR;
        }
        // 装上的镶板同时有完整压条和真正的 45° 金色倒角；第三砖整个换形。
        let shape = if (brick == 2 && right) || (brick < 2 && row == 1) {
            Shape::RampUpXNeg
        } else {
            Shape::Full
        };
        Symbol::new(shape as u8, if brick == 2 { 4 } else { 5 })
    }
}

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut x = *state;
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn content_hash(models: &[VoxelModel]) -> u64 {
    let mut h = Digest::new(0x4d4f_4445_4c53);
    h.add(models.len() as u64);
    for (id, model) in models.iter().enumerate() {
        h.add(id as u64);
        let a = model.aabb().expect("生成的机械实体非空");
        h.grid(a.min);
        h.grid(a.max);
        // 冷路径，严格按局部 z/y/x 顺序访问真实内容。没有版本号，因此重放相同
        // 内容、但经历不同次数发布的模型也得到同一内容指纹。
        for z in a.min.z..=a.max.z {
            for y in a.min.y..=a.max.y {
                for x in a.min.x..=a.max.x {
                    let p = IVec3::new(x, y, z);
                    let s = model.symbol_at(p);
                    if !s.is_air() {
                        h.grid(p);
                        h.add(u64::from(s.0));
                    }
                }
            }
        }
    }
    h.0
}

impl World {
    pub fn new(seed: u64) -> Result<Self> {
        let (panels, exterior_end, cabin_end) = geometry::panels();
        let mut rng = seed ^ 0xc17d_482b_a625_61e3;
        let mut models = Vec::with_capacity(ENTITIES);
        for id in 0..ENTITIES {
            let mut model = VoxelModel::empty();
            let mut tx = model.begin_edit();
            geometry::build(id, &mut tx).map_err(|e| format!("实体 {id} 建模失败：{e:?}"))?;
            for panel in panels.iter().filter(|p| p.entity == id) {
                let right = splitmix(&mut rng) & 1 != 0;
                for (p, b, row) in panel.sites() {
                    tx.set(p, Panel::symbol(b, row, right))
                        .map_err(|e| format!("实体 {id} 检修件 {p:?} 初始化失败：{e:?}"))?;
                }
            }
            tx.publish();
            models.push(model);
        }
        let initial = content_hash(&models);
        Ok(Self {
            models,
            seed,
            initial,
            panels,
            exterior_end,
            cabin_end,
        })
    }

    pub fn initial_hash(&self) -> u64 {
        self.initial
    }

    fn selected(&self, i: u32) -> Vec<usize> {
        let mut rng = self.seed ^ u64::from(i / 3).wrapping_mul(0xd1b5_4a32_d192_ed03);
        let n = 4 + (splitmix(&mut rng) % 7) as usize;
        let mut result = Vec::with_capacity(n);
        for (pool, count) in [
            (0..self.exterior_end, n / 2),
            (self.exterior_end..self.cabin_end, n - n / 2 - 1),
            (self.cabin_end..self.panels.len(), 1),
        ] {
            let mut bag: Vec<_> = pool.collect();
            for _ in 0..count {
                let j = (splitmix(&mut rng) % bag.len() as u64) as usize;
                result.push(bag.swap_remove(j));
            }
        }
        // 稳定实体/面板顺序，与随机采样内部顺序解耦；每实体每批只发布一次。
        result.sort_unstable();
        result
    }

    pub fn edit(&mut self, i: u32) -> Result<Option<Edit>> {
        if i % 3 != 2 {
            return Ok(None);
        }
        let selected = self.selected(i);
        let mut h = Digest::new(0x4544_4954);
        h.add(u64::from(i));
        let mut edit = Edit {
            entities: Vec::new(),
            writes: Vec::with_capacity(selected.len() * 18),
            bricks: 0,
            removed: 0,
            placed: 0,
            replaced: 0,
            slopes: 0,
            hash: 0,
        };
        for group in selected.chunk_by(|a, b| self.panels[*a].entity == self.panels[*b].entity) {
            let id = self.panels[group[0]].entity;
            let mut tx = self.models[id].begin_edit();
            for &k in group {
                let panel = self.panels[k];
                // 直接读取当前模型，不维护影子开关。先前批次未选中的修改自然保留；
                // 被重访的检修件从其实际现状反向切换，永远不会盲写相同值。
                let was_right = tx.get(panel.origin).is_air();
                let mut last_key = None;
                for (p, b, row) in panel.sites() {
                    let before = tx.get(p);
                    let expected = Panel::symbol(b, row, was_right);
                    if before != expected {
                        return Err(format!(
                            "实体 {id} 检修件 {k} 格 {p:?}：现值 {before:?} 不等于 {expected:?}"
                        )
                        .into());
                    }
                    let after = Panel::symbol(b, row, !was_right);
                    tx.set(p, after)
                        .map_err(|e| format!("实体 {id} 编辑 {p:?} 失败：{e:?}"))?;
                    edit.writes.push((id, p, before, after));
                    let key = p.div_euclid(IVec3::splat(4));
                    // 每砖的格连续且每个检修件占用的 (id,key) 互斥，测试独立枚举核对。
                    if last_key != Some(key) {
                        edit.bricks += 1;
                        last_key = Some(key);
                    }
                    edit.removed += u32::from(after.is_air() && !before.is_air());
                    edit.placed += u32::from(before.is_air() && !after.is_air());
                    edit.replaced +=
                        u32::from(!before.is_air() && !after.is_air() && before != after);
                    let ramp = |s: Symbol| {
                        (Shape::RampUpXPos as u8..=Shape::RampDownYNeg as u8).contains(&s.shape())
                    };
                    edit.slopes += u32::from(before != after && (ramp(before) || ramp(after)));
                    h.add(id as u64);
                    h.grid(p);
                    h.add(u64::from(before.0) | (u64::from(after.0) << 16));
                }
            }
            tx.publish();
            edit.entities.push(id);
        }
        edit.hash = h.0;
        Ok(Some(edit))
    }
}

#[cfg(test)]
#[path = "workload/tests.rs"]
mod tests;
